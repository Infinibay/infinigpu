use crate::protocol::ClientWriter;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    BufferSize, SampleFormat, SampleRate, StreamConfig, SupportedBufferSize,
    SupportedStreamConfig, SupportedStreamConfigRange,
};
use infinigpu_proto::{now_us, AudioCodec, AudioPacket};
use log::{debug, info, warn};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Maximum buffered audio duration (~50ms) before oldest samples are trimmed down to
/// `TARGET_BUFFER_MS` to keep latency low without per-packet trim crackle.
const MAX_BUFFER_MS: usize = 50;
const TARGET_BUFFER_MS: usize = 30;
/// Native sample rate of PipeWire/PulseAudio and InfiniGPU audio streams.
const PREFERRED_SAMPLE_RATE: u32 = 48_000;
/// Preferred playback buffer size in frames.
///
/// Important Linux/ALSA caveat (`cpal` 0.15 `host/alsa`): `BufferSize::Fixed(v)`
/// configures ALSA with `period_size = v / 4` and `buffer_size = v`. Through
/// `pipewire-alsa`, `period_size` directly sets the PipeWire stream's `node.latency`
/// (and therefore can lower the *entire* host PipeWire graph quantum). Passing 256
/// forced `period_size = 64` (~1.33 ms at 48 kHz), causing severe XRUNs and breaking
/// host desktop audio (Discord, browsers, HDMI/USB/Bluetooth sinks). Using 2048
/// frames on Linux yields `period_size = 512` (~10.67 ms at 48 kHz) — an exact
/// power-of-two quantum that coexists cleanly with host audio while keeping VM audio
/// latency low (~32-42 ms).
#[cfg(target_os = "linux")]
const PREFERRED_OUTPUT_BUFFER_FRAMES: u32 = 2048;
#[cfg(not(target_os = "linux"))]
const PREFERRED_OUTPUT_BUFFER_FRAMES: u32 = 256;

/// Lists available audio output device names on the local host via `cpal`.
#[allow(dead_code)]
pub fn list_output_devices() -> Vec<String> {
    let host = cpal::default_host();
    let Ok(devices) = host.output_devices() else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for dev in devices {
        if let Ok(name) = dev.name() {
            if !name.is_empty() && !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

/// Lists available audio input (microphone) device names on the local host via `cpal`.
#[allow(dead_code)]
pub fn list_input_devices() -> Vec<String> {
    let host = cpal::default_host();
    let Ok(devices) = host.input_devices() else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for dev in devices {
        if let Ok(name) = dev.name() {
            if !name.is_empty() && !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

/// Low-latency cross-platform audio output player backed by `cpal`
/// (ALSA/PipeWire on Linux, WASAPI on Windows, CoreAudio on macOS).
pub struct AudioPlayer {
    ring: Arc<Mutex<VecDeque<f32>>>,
    muted: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    device_rate: Arc<AtomicU32>,
    device_channels: Arc<AtomicU16>,
    active: Arc<AtomicBool>,
    packets_received: Arc<AtomicU64>,
    desired_device: Arc<Mutex<Option<String>>>,
    device_version: Arc<AtomicU64>,
    handle: Option<JoinHandle<()>>,
}

impl AudioPlayer {
    /// Starts the background audio playback thread.
    /// If no audio output device is available (e.g. headless server), gracefully
    /// degrades to a no-op without failing the session.
    pub fn start(enabled: bool) -> Arc<Self> {
        let ring = Arc::new(Mutex::new(VecDeque::with_capacity(8192)));
        let muted = Arc::new(AtomicBool::new(!enabled));
        let stop = Arc::new(AtomicBool::new(false));
        let device_rate = Arc::new(AtomicU32::new(48_000));
        let device_channels = Arc::new(AtomicU16::new(2));
        let active = Arc::new(AtomicBool::new(false));
        let packets_received = Arc::new(AtomicU64::new(0));
        let desired_device = Arc::new(Mutex::new(None));
        let device_version = Arc::new(AtomicU64::new(0));

        let handle = if enabled {
            let ring_c = ring.clone();
            let muted_c = muted.clone();
            let stop_c = stop.clone();
            let rate_c = device_rate.clone();
            let ch_c = device_channels.clone();
            let active_c = active.clone();
            let dev_c = desired_device.clone();
            let ver_c = device_version.clone();
            thread::Builder::new()
                .name("infinigpu-audio".into())
                .spawn(move || {
                    run_audio_thread(ring_c, muted_c, stop_c, rate_c, ch_c, active_c, dev_c, ver_c);
                })
                .ok()
        } else {
            None
        };

        Arc::new(Self {
            ring,
            muted,
            stop,
            device_rate,
            device_channels,
            active,
            packets_received,
            desired_device,
            device_version,
            handle,
        })
    }

    /// Switches the active output device (`None` = system default) and rebuilds the
    /// `cpal` stream cleanly on the audio thread while preserving mute state.
    #[allow(dead_code)]
    pub fn set_output_device(&self, name: Option<String>) {
        let normalized = name.filter(|s| !s.trim().is_empty());
        if let Ok(mut guard) = self.desired_device.lock() {
            if *guard == normalized {
                return;
            }
            *guard = normalized;
        }
        self.device_version.fetch_add(1, Ordering::SeqCst);
    }

    /// Returns the currently selected output device name, or `None` for system default.
    #[allow(dead_code)]
    pub fn current_device_name(&self) -> Option<String> {
        self.desired_device.lock().ok().and_then(|g| g.clone())
    }

    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Relaxed)
    }

    pub fn toggle_mute(&self) -> bool {
        let prev = self.muted.fetch_xor(true, Ordering::Relaxed);
        let now_muted = !prev;
        if now_muted {
            if let Ok(mut q) = self.ring.lock() {
                q.clear();
            }
        }
        now_muted
    }

    #[allow(dead_code)]
    pub fn packets_received(&self) -> u64 {
        self.packets_received.load(Ordering::Relaxed)
    }

    pub fn push_packet(&self, pkt: &AudioPacket) {
        self.packets_received.fetch_add(1, Ordering::Relaxed);
        if self.muted.load(Ordering::Relaxed) || !self.active.load(Ordering::Relaxed) {
            return;
        }
        if pkt.codec != AudioCodec::PcmS16Le || pkt.channels == 0 || pkt.sample_rate == 0 {
            return;
        }
        let in_ch = pkt.channels as usize;
        let sample_count = pkt.data.len() / 2;
        if sample_count < in_ch {
            return;
        }
        let in_frames = sample_count / in_ch;

        let dev_rate = self.device_rate.load(Ordering::Relaxed).max(8000) as usize;
        let dev_ch = self.device_channels.load(Ordering::Relaxed).max(1) as usize;
        let src_rate = pkt.sample_rate as usize;

        // Frame-aligned bounds so trimming never splits a multi-channel sample frame
        // (which would swap L/R channels on odd sample rates like 44.1 kHz).
        let max_samples = ((dev_rate * MAX_BUFFER_MS) / 1000).max(1) * dev_ch;
        let target_samples = ((dev_rate * TARGET_BUFFER_MS) / 1000).max(1) * dev_ch;

        if src_rate == dev_rate && in_ch == dev_ch {
            // Fast path: no resampling or channel remapping needed (e.g. 48 kHz stereo).
            const INV_I16: f32 = 1.0 / 32768.0;
            if let Ok(mut q) = self.ring.lock() {
                for chunk in pkt.data.chunks_exact(2).take(in_frames * in_ch) {
                    q.push_back(i16::from_le_bytes([chunk[0], chunk[1]]) as f32 * INV_I16);
                }
                if q.len() > max_samples {
                    let excess = ((q.len() - target_samples) / dev_ch) * dev_ch;
                    q.drain(..excess);
                }
            }
            return;
        }

        // Decode interleaved S16LE -> f32 and convert channels + sample rate.
        let out_frames = ((in_frames as u64 * dev_rate as u64) / src_rate as u64).max(1) as usize;
        let mut converted = Vec::with_capacity(out_frames * dev_ch);
        let ratio = src_rate as f64 / dev_rate as f64;

        for out_f in 0..out_frames {
            let src_pos = out_f as f64 * ratio;
            let idx0 = (src_pos as usize).min(in_frames - 1);
            let idx1 = (idx0 + 1).min(in_frames - 1);
            let frac = (src_pos - idx0 as f64) as f32;

            for c in 0..dev_ch {
                let src_c = c.min(in_ch - 1);
                let s0 = read_i16_le(&pkt.data, idx0 * in_ch + src_c) as f32 / 32768.0;
                let s1 = read_i16_le(&pkt.data, idx1 * in_ch + src_c) as f32 / 32768.0;
                converted.push(s0 + (s1 - s0) * frac);
            }
        }

        if let Ok(mut q) = self.ring.lock() {
            q.extend(converted);
            if q.len() > max_samples {
                let excess = ((q.len() - target_samples) / dev_ch) * dev_ch;
                q.drain(..excess);
            }
        }
    }
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[inline]
fn read_i16_le(bytes: &[u8], sample_idx: usize) -> i16 {
    let off = sample_idx * 2;
    i16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn build_output_stream_for_format(
    device: &cpal::Device,
    config: &StreamConfig,
    sample_format: SampleFormat,
    ring: &Arc<Mutex<VecDeque<f32>>>,
    muted: &Arc<AtomicBool>,
) -> Result<cpal::Stream, cpal::BuildStreamError> {
    let err_fn = |err| debug!("InfiniGPU audio stream error: {err}");
    match sample_format {
        SampleFormat::F32 => {
            let r = ring.clone();
            let m = muted.clone();
            device.build_output_stream(
                config,
                move |data: &mut [f32], _| {
                    if m.load(Ordering::Relaxed) {
                        data.fill(0.0);
                        return;
                    }
                    if let Ok(mut q) = r.lock() {
                        for sample in data.iter_mut() {
                            *sample = q.pop_front().unwrap_or(0.0);
                        }
                    } else {
                        data.fill(0.0);
                    }
                },
                err_fn,
                None,
            )
        }
        SampleFormat::I16 => {
            let r = ring.clone();
            let m = muted.clone();
            device.build_output_stream(
                config,
                move |data: &mut [i16], _| {
                    if m.load(Ordering::Relaxed) {
                        data.fill(0);
                        return;
                    }
                    if let Ok(mut q) = r.lock() {
                        for sample in data.iter_mut() {
                            let f = q.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0);
                            *sample = (f * 32767.0) as i16;
                        }
                    } else {
                        data.fill(0);
                    }
                },
                err_fn,
                None,
            )
        }
        SampleFormat::U16 => {
            let r = ring.clone();
            let m = muted.clone();
            device.build_output_stream(
                config,
                move |data: &mut [u16], _| {
                    if m.load(Ordering::Relaxed) {
                        data.fill(u16::MAX / 2);
                        return;
                    }
                    if let Ok(mut q) = r.lock() {
                        for sample in data.iter_mut() {
                            let f = q.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0);
                            *sample = ((f * 0.5 + 0.5) * u16::MAX as f32) as u16;
                        }
                    } else {
                        data.fill(u16::MAX / 2);
                    }
                },
                err_fn,
                None,
            )
        }
        _ => Err(cpal::BuildStreamError::StreamConfigNotSupported),
    }
}

fn pick_preferred_config<I>(ranges: I) -> Option<SupportedStreamConfig>
where
    I: IntoIterator<Item = SupportedStreamConfigRange>,
{
    let mut supported: Vec<SupportedStreamConfigRange> = ranges
        .into_iter()
        .filter(|r| {
            matches!(
                r.sample_format(),
                SampleFormat::F32 | SampleFormat::I16 | SampleFormat::U16
            )
        })
        .collect();
    if supported.is_empty() {
        return None;
    }
    supported.sort_by(|a, b| a.cmp_default_heuristics(b));
    let best = supported.into_iter().last()?;
    let preferred_rate = SampleRate(PREFERRED_SAMPLE_RATE);
    if best.min_sample_rate() <= preferred_rate && preferred_rate <= best.max_sample_rate() {
        Some(best.with_sample_rate(preferred_rate))
    } else {
        Some(best.with_max_sample_rate())
    }
}

fn resolve_output_buffer_size(
    supported_buf: &SupportedBufferSize,
    env_override: Option<&str>,
) -> BufferSize {
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("default") {
            return BufferSize::Default;
        }
        if let Ok(frames) = trimmed.parse::<u32>() {
            if frames > 0 {
                return match *supported_buf {
                    SupportedBufferSize::Range { min, max } => {
                        BufferSize::Fixed(frames.clamp(min, max))
                    }
                    SupportedBufferSize::Unknown => BufferSize::Fixed(frames),
                };
            }
        }
        warn!(
            "InfiniGPU audio: ignoring invalid INFINIGPU_AUDIO_BUFFER_FRAMES='{trimmed}' \
             (expected positive integer or 'default')"
        );
    }

    match *supported_buf {
        SupportedBufferSize::Range { min, max } => {
            BufferSize::Fixed(PREFERRED_OUTPUT_BUFFER_FRAMES.clamp(min, max))
        }
        SupportedBufferSize::Unknown => BufferSize::Default,
    }
}

fn select_output_config(device: &cpal::Device) -> Result<SupportedStreamConfig, String> {
    #[cfg(target_os = "linux")]
    if let Ok(ranges) = device.supported_output_configs() {
        if let Some(cfg) = pick_preferred_config(ranges) {
            return Ok(cfg);
        }
    }
    device
        .default_output_config()
        .map_err(|e| format!("failed to query output config: {e}"))
}

fn select_input_config(device: &cpal::Device) -> Result<SupportedStreamConfig, String> {
    #[cfg(target_os = "linux")]
    if let Ok(ranges) = device.supported_input_configs() {
        if let Some(cfg) = pick_preferred_config(ranges) {
            return Ok(cfg);
        }
    }
    device
        .default_input_config()
        .map_err(|e| format!("failed to query input config: {e}"))
}

fn find_output_device(host: &cpal::Host, desired: Option<&str>) -> Option<cpal::Device> {
    if let Some(target) = desired {
        if let Ok(mut devs) = host.output_devices() {
            if let Some(dev) = devs.find(|d| d.name().ok().as_deref() == Some(target)) {
                return Some(dev);
            }
        }
        warn!("InfiniGPU audio: requested output device '{target}' not found; falling back to default");
    }
    host.default_output_device()
}

fn find_input_device(host: &cpal::Host, desired: Option<&str>) -> Option<cpal::Device> {
    if let Some(target) = desired {
        if let Ok(mut devs) = host.input_devices() {
            if let Some(dev) = devs.find(|d| d.name().ok().as_deref() == Some(target)) {
                return Some(dev);
            }
        }
        warn!("InfiniGPU mic: requested input device '{target}' not found; falling back to default");
    }
    host.default_input_device()
}

fn wait_for_stop_or_device_change(stop: &AtomicBool, device_version: &AtomicU64, seen: u64) {
    while !stop.load(Ordering::Relaxed) && device_version.load(Ordering::SeqCst) == seen {
        thread::sleep(Duration::from_millis(50));
    }
}

fn run_audio_thread(
    ring: Arc<Mutex<VecDeque<f32>>>,
    muted: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    device_rate: Arc<AtomicU32>,
    device_channels: Arc<AtomicU16>,
    active: Arc<AtomicBool>,
    desired_device: Arc<Mutex<Option<String>>>,
    device_version: Arc<AtomicU64>,
) {
    while !stop.load(Ordering::Relaxed) {
        let ver = device_version.load(Ordering::SeqCst);
        let target_name = desired_device.lock().ok().and_then(|g| g.clone());
        let host = cpal::default_host();
        let Some(device) = find_output_device(&host, target_name.as_deref()) else {
            warn!("InfiniGPU audio: no default output device available");
            wait_for_stop_or_device_change(&stop, &device_version, ver);
            continue;
        };
        let supported = match select_output_config(&device) {
            Ok(cfg) => cfg,
            Err(e) => {
                warn!("InfiniGPU audio: {e}");
                wait_for_stop_or_device_change(&stop, &device_version, ver);
                continue;
            }
        };

        let sample_format = supported.sample_format();
        let supported_buf = supported.buffer_size().clone();
        let mut config: StreamConfig = supported.into();
        let env_buf = std::env::var("INFINIGPU_AUDIO_BUFFER_FRAMES").ok();
        config.buffer_size = resolve_output_buffer_size(&supported_buf, env_buf.as_deref());
        device_rate.store(config.sample_rate.0, Ordering::Relaxed);
        device_channels.store(config.channels, Ordering::Relaxed);

        if !matches!(
            sample_format,
            SampleFormat::F32 | SampleFormat::I16 | SampleFormat::U16
        ) {
            warn!("InfiniGPU audio: unsupported sample format {sample_format:?}");
            wait_for_stop_or_device_change(&stop, &device_version, ver);
            continue;
        }

        let stream = build_output_stream_for_format(&device, &config, sample_format, &ring, &muted);

        let stream = match stream {
            Ok(s) => s,
            Err(e) if !matches!(config.buffer_size, BufferSize::Default) => {
                debug!("InfiniGPU audio: low-latency buffer_size {:?} rejected ({e}); retrying default", config.buffer_size);
                config.buffer_size = BufferSize::Default;
                match build_output_stream_for_format(&device, &config, sample_format, &ring, &muted)
                {
                    Ok(s) => s,
                    Err(e2) => {
                        warn!("InfiniGPU audio: failed to build output stream: {e2}");
                        wait_for_stop_or_device_change(&stop, &device_version, ver);
                        continue;
                    }
                }
            }
            Err(e) => {
                warn!("InfiniGPU audio: failed to build output stream: {e}");
                wait_for_stop_or_device_change(&stop, &device_version, ver);
                continue;
            }
        };

        if let Err(e) = stream.play() {
            warn!("InfiniGPU audio: failed to start output stream: {e}");
            wait_for_stop_or_device_change(&stop, &device_version, ver);
            continue;
        }

        active.store(true, Ordering::Relaxed);
        info!(
            "InfiniGPU audio output active ({}, {}ch, {}Hz, {:?}, buffer={:?})",
            device.name().unwrap_or_else(|_| "default".into()),
            config.channels,
            config.sample_rate.0,
            sample_format,
            config.buffer_size
        );

        wait_for_stop_or_device_change(&stop, &device_version, ver);

        active.store(false, Ordering::Relaxed);
        drop(stream);
        if let Ok(mut q) = ring.lock() {
            q.clear();
        }
    }
}

const CAPTURE_TARGET_RATE: u32 = 48_000;
const CAPTURE_TARGET_CHANNELS: u8 = 2;
/// 10ms of 48 kHz stereo S16LE = 480 frames * 2 ch * 2 bytes = 1920 bytes.
const CAPTURE_CHUNK_BYTES: usize = 480 * 2 * 2;

/// Cross-platform microphone capture backed by `cpal`, converting audio to
/// 48 kHz stereo PCM S16LE and streaming `MsgType::AudioInPacket` frames.
pub struct AudioCapture {
    enabled: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    desired_device: Arc<Mutex<Option<String>>>,
    device_version: Arc<AtomicU64>,
    handle: Option<JoinHandle<()>>,
}

impl AudioCapture {
    pub fn start(initially_enabled: bool, writer: ClientWriter) -> Arc<Self> {
        let enabled = Arc::new(AtomicBool::new(initially_enabled));
        let stop = Arc::new(AtomicBool::new(false));
        let desired_device = Arc::new(Mutex::new(None));
        let device_version = Arc::new(AtomicU64::new(0));
        let en_c = Arc::clone(&enabled);
        let stop_c = Arc::clone(&stop);
        let dev_c = Arc::clone(&desired_device);
        let ver_c = Arc::clone(&device_version);

        let handle = thread::Builder::new()
            .name("infinigpu-mic".into())
            .spawn(move || run_capture_thread(en_c, stop_c, writer, dev_c, ver_c))
            .ok();

        Arc::new(Self {
            enabled,
            stop,
            desired_device,
            device_version,
            handle,
        })
    }

    /// Switches the active microphone input device (`None` = system default) and rebuilds
    /// the capture stream cleanly if currently enabled.
    #[allow(dead_code)]
    pub fn set_input_device(&self, name: Option<String>) {
        let normalized = name.filter(|s| !s.trim().is_empty());
        if let Ok(mut guard) = self.desired_device.lock() {
            if *guard == normalized {
                return;
            }
            *guard = normalized;
        }
        self.device_version.fetch_add(1, Ordering::SeqCst);
    }

    /// Returns the currently selected input device name, or `None` for system default.
    #[allow(dead_code)]
    pub fn current_device_name(&self) -> Option<String> {
        self.desired_device.lock().ok().and_then(|g| g.clone())
    }

    #[allow(dead_code)]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub fn toggle(&self) -> bool {
        let prev = self.enabled.fetch_xor(true, Ordering::SeqCst);
        let now = !prev;
        info!("InfiniGPU microphone forwarding enabled={now}");
        now
    }
}

impl Drop for AudioCapture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Converts interleaved `f32` samples from `(src_rate, src_ch)` into 48 kHz stereo S16LE bytes.
fn resample_to_48k_stereo_s16le(samples: &[f32], src_rate: u32, src_ch: usize) -> Vec<u8> {
    if src_ch == 0 || src_rate == 0 || samples.len() < src_ch {
        return Vec::new();
    }
    let in_frames = samples.len() / src_ch;
    let target_rate = CAPTURE_TARGET_RATE as usize;
    let src_rate_usize = src_rate as usize;
    let out_frames = if src_rate_usize == target_rate {
        in_frames
    } else {
        ((in_frames as u64 * target_rate as u64) / src_rate_usize as u64).max(1) as usize
    };

    let mut out = Vec::with_capacity(out_frames * 4);
    let ratio = src_rate_usize as f64 / target_rate as f64;

    for out_f in 0..out_frames {
        let src_pos = if src_rate_usize == target_rate {
            out_f as f64
        } else {
            out_f as f64 * ratio
        };
        let idx0 = (src_pos as usize).min(in_frames - 1);
        let idx1 = (idx0 + 1).min(in_frames - 1);
        let frac = (src_pos - idx0 as f64) as f32;

        let (l, r) = if src_ch == 1 {
            let s0 = samples[idx0];
            let s1 = samples[idx1];
            let s = s0 + (s1 - s0) * frac;
            (s, s)
        } else {
            let l0 = samples[idx0 * src_ch];
            let l1 = samples[idx1 * src_ch];
            let r0 = samples[idx0 * src_ch + 1];
            let r1 = samples[idx1 * src_ch + 1];
            (l0 + (l1 - l0) * frac, r0 + (r1 - r0) * frac)
        };

        let li = (l.clamp(-1.0, 1.0) * 32767.0) as i16;
        let ri = (r.clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&li.to_le_bytes());
        out.extend_from_slice(&ri.to_le_bytes());
    }
    out
}

fn run_capture_thread(
    enabled: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    writer: ClientWriter,
    desired_device: Arc<Mutex<Option<String>>>,
    device_version: Arc<AtomicU64>,
) {
    while !stop.load(Ordering::Relaxed) {
        if !enabled.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(50));
            continue;
        }

        let ver = device_version.load(Ordering::SeqCst);
        let target_name = desired_device.lock().ok().and_then(|g| g.clone());
        let host = cpal::default_host();
        let Some(device) = find_input_device(&host, target_name.as_deref()) else {
            warn!("InfiniGPU mic: no default input device available");
            enabled.store(false, Ordering::Relaxed);
            continue;
        };
        let supported = match select_input_config(&device) {
            Ok(cfg) => cfg,
            Err(e) => {
                warn!("InfiniGPU mic: {e}");
                enabled.store(false, Ordering::Relaxed);
                continue;
            }
        };

        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();
        let src_rate = config.sample_rate.0;
        let src_ch = config.channels as usize;

        let (pcm_tx, pcm_rx) = mpsc::sync_channel::<Vec<u8>>(16);
        let err_fn = |err| debug!("InfiniGPU mic stream error: {err}");

        let stream = match sample_format {
            SampleFormat::F32 => {
                let tx = pcm_tx.clone();
                device.build_input_stream(
                    &config,
                    move |data: &[f32], _| {
                        let bytes = resample_to_48k_stereo_s16le(data, src_rate, src_ch);
                        if !bytes.is_empty() {
                            let _ = tx.try_send(bytes);
                        }
                    },
                    err_fn,
                    None,
                )
            }
            SampleFormat::I16 => {
                let tx = pcm_tx.clone();
                device.build_input_stream(
                    &config,
                    move |data: &[i16], _| {
                        let f32_buf: Vec<f32> = data.iter().map(|&s| s as f32 / 32768.0).collect();
                        let bytes = resample_to_48k_stereo_s16le(&f32_buf, src_rate, src_ch);
                        if !bytes.is_empty() {
                            let _ = tx.try_send(bytes);
                        }
                    },
                    err_fn,
                    None,
                )
            }
            SampleFormat::U16 => {
                let tx = pcm_tx.clone();
                device.build_input_stream(
                    &config,
                    move |data: &[u16], _| {
                        let f32_buf: Vec<f32> = data
                            .iter()
                            .map(|&s| (s as f32 / u16::MAX as f32) * 2.0 - 1.0)
                            .collect();
                        let bytes = resample_to_48k_stereo_s16le(&f32_buf, src_rate, src_ch);
                        if !bytes.is_empty() {
                            let _ = tx.try_send(bytes);
                        }
                    },
                    err_fn,
                    None,
                )
            }
            other => {
                warn!("InfiniGPU mic: unsupported sample format {other:?}");
                enabled.store(false, Ordering::Relaxed);
                continue;
            }
        };

        let stream = match stream {
            Ok(s) => s,
            Err(e) => {
                warn!("InfiniGPU mic: failed to build input stream: {e}");
                enabled.store(false, Ordering::Relaxed);
                continue;
            }
        };

        if let Err(e) = stream.play() {
            warn!("InfiniGPU mic: failed to start input stream: {e}");
            enabled.store(false, Ordering::Relaxed);
            continue;
        }

        info!(
            "InfiniGPU mic capture active ({}, {}ch, {}Hz, {:?} -> 2ch, 48000Hz S16LE)",
            device.name().unwrap_or_else(|_| "default".into()),
            config.channels,
            config.sample_rate.0,
            sample_format
        );

        let mut accum: Vec<u8> = Vec::with_capacity(CAPTURE_CHUNK_BYTES * 2);
        while !stop.load(Ordering::Relaxed)
            && enabled.load(Ordering::Relaxed)
            && device_version.load(Ordering::SeqCst) == ver
        {
            match pcm_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(chunk) => {
                    accum.extend_from_slice(&chunk);
                    while accum.len() >= CAPTURE_CHUNK_BYTES {
                        let data: Vec<u8> = accum.drain(..CAPTURE_CHUNK_BYTES).collect();
                        let pkt = AudioPacket {
                            codec: AudioCodec::PcmS16Le,
                            channels: CAPTURE_TARGET_CHANNELS,
                            sample_rate: CAPTURE_TARGET_RATE,
                            timestamp_us: now_us(),
                            data,
                        };
                        if let Err(e) = writer.send_audio_in(&pkt) {
                            debug!("InfiniGPU mic send error: {e}");
                            break;
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        drop(stream);
        info!("InfiniGPU mic capture paused/stopped");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_48khz_stereo_f32_over_44100() {
        let ranges = vec![
            SupportedStreamConfigRange::new(
                1,
                SampleRate(8_000),
                SampleRate(96_000),
                SupportedBufferSize::Range {
                    min: 64,
                    max: 65536,
                },
                SampleFormat::F32,
            ),
            SupportedStreamConfigRange::new(
                2,
                SampleRate(8_000),
                SampleRate(192_000),
                SupportedBufferSize::Range {
                    min: 64,
                    max: 65536,
                },
                SampleFormat::F32,
            ),
            SupportedStreamConfigRange::new(
                2,
                SampleRate(8_000),
                SampleRate(192_000),
                SupportedBufferSize::Range {
                    min: 64,
                    max: 65536,
                },
                SampleFormat::I16,
            ),
        ];

        let cfg = pick_preferred_config(ranges).expect("should select a config");
        assert_eq!(cfg.channels(), 2);
        assert_eq!(cfg.sample_format(), SampleFormat::F32);
        assert_eq!(cfg.sample_rate(), SampleRate(48_000));
    }

    #[test]
    fn linux_output_buffer_avoids_tiny_pipewire_quantum() {
        let range = SupportedBufferSize::Range {
            min: 64,
            max: 65536,
        };
        let resolved = resolve_output_buffer_size(&range, None);
        #[cfg(target_os = "linux")]
        assert_eq!(resolved, BufferSize::Fixed(2048));
        #[cfg(not(target_os = "linux"))]
        assert_eq!(resolved, BufferSize::Fixed(256));

        assert_eq!(
            resolve_output_buffer_size(&range, Some("default")),
            BufferSize::Default
        );
        assert_eq!(
            resolve_output_buffer_size(&range, Some("4096")),
            BufferSize::Fixed(4096)
        );
    }

    #[test]
    fn set_output_device_updates_name_and_preserves_mute() {
        let player = AudioPlayer::start(false);
        assert!(player.is_muted());
        assert_eq!(player.current_device_name(), None);

        player.set_output_device(Some("Headphones".into()));
        assert_eq!(player.current_device_name().as_deref(), Some("Headphones"));
        assert!(player.is_muted());

        player.set_output_device(Some("   ".into()));
        assert_eq!(player.current_device_name(), None);
        assert!(player.is_muted());

        player.toggle_mute();
        assert!(!player.is_muted());
        player.set_output_device(Some("Speakers".into()));
        assert!(!player.is_muted());
        assert_eq!(player.current_device_name().as_deref(), Some("Speakers"));
    }

    #[test]
    #[ignore = "opens the host default audio output device for 2 seconds"]
    fn live_audio_output_smoke() {
        let player = AudioPlayer::start(true);
        thread::sleep(Duration::from_secs(2));
        assert!(player.active.load(Ordering::Relaxed));
        drop(player);
    }
}
