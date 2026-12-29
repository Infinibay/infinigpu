use crate::protocol::ClientWriter;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    BufferSize, SampleFormat, SampleRate, StreamConfig, SupportedBufferSize,
    SupportedStreamConfig, SupportedStreamConfigRange,
};
use infinigpu_proto::{now_us, AudioCodec, AudioPacket};
use log::{debug, info, warn};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Pre-buffer target (~24 ms) before playback starts or resumes after an underrun.
/// Sized comfortably above Linux PipeWire's 512-frame (10.67 ms) ALSA callback period
/// so normal ~5-12 ms host/network scheduling jitter never triggers underrun stutter.
const PREBUFFER_MS: usize = 24;
/// Maximum buffered audio duration (~70ms) before oldest samples are trimmed down to
/// `TARGET_BUFFER_MS` to keep latency low without per-packet trim crackle.
const MAX_BUFFER_MS: usize = 70;
const TARGET_BUFFER_MS: usize = 36;
/// Fade-out length (samples) when an audio underrun occurs to avoid harsh clicks.
const UNDERRUN_FADE_SAMPLES: usize = 64;
/// Fixed capacity (power of two) for the lock-free SPSC sample ring buffers (~1.36s @ 48 kHz stereo).
const RING_CAPACITY: usize = 1 << 17; // 131072 f32 samples

/// Lock-free single-producer / single-consumer ring buffer for real-time audio callbacks.
/// Neither the audio output callback nor the microphone capture callback ever locks a mutex
/// or allocates on the heap.
struct SpscRing {
    buf: Box<[UnsafeCell<f32>]>,
    mask: usize,
    head: AtomicUsize, // consumer read index
    tail: AtomicUsize, // producer write index
    clear_req: AtomicBool,
}

unsafe impl Send for SpscRing {}
unsafe impl Sync for SpscRing {}

impl SpscRing {
    fn new(capacity_pow2: usize) -> Self {
        assert!(capacity_pow2.is_power_of_two() && capacity_pow2 >= 64);
        let mut v = Vec::with_capacity(capacity_pow2);
        for _ in 0..capacity_pow2 {
            v.push(UnsafeCell::new(0.0));
        }
        Self {
            buf: v.into_boxed_slice(),
            mask: capacity_pow2 - 1,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            clear_req: AtomicBool::new(false),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        let tail = self.tail.load(Ordering::Acquire);
        let head = self.head.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Requests the consumer to discard all queued samples on its next poll.
    fn request_clear(&self) {
        self.clear_req.store(true, Ordering::Release);
    }

    /// Resets indices directly when no consumer is active (e.g. stream stopped).
    fn reset_inactive(&self) {
        self.clear_req.store(false, Ordering::Release);
        self.head.store(0, Ordering::Release);
        self.tail.store(0, Ordering::Release);
    }

    /// Consumer-side helper: honors any pending clear request.
    #[inline]
    fn poll_clear(&self) -> bool {
        if self.clear_req.swap(false, Ordering::AcqRel) {
            let tail = self.tail.load(Ordering::Acquire);
            self.head.store(tail, Ordering::Release);
            true
        } else {
            false
        }
    }

    /// Producer-side push. Aligns the write length to `frame_align` (channel count) so ring
    /// overflow never writes a partial interleaved frame and swaps L/R stereo channels.
    fn push_slice(&self, src: &[f32], frame_align: usize) -> usize {
        let align = frame_align.max(1);
        let cap = self.capacity();
        let mut tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let avail = cap.saturating_sub(tail.wrapping_sub(head));
        let to_write = crate::dm_core::audio_align_down(src.len().min(avail), align);
        for &s in &src[..to_write] {
            unsafe {
                *self.buf[tail & self.mask].get() = s;
            }
            tail = tail.wrapping_add(1);
        }
        self.tail.store(tail, Ordering::Release);
        to_write
    }

    /// Consumer-side pop of one sample.
    #[inline]
    fn pop(&self) -> Option<f32> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let val = unsafe { *self.buf[head & self.mask].get() };
        self.head.store(head.wrapping_add(1), Ordering::Release);
        Some(val)
    }

    /// Consumer-side trim: advances `head` to leave at most `target` samples queued,
    /// aligned to `frame_align` samples so multi-channel L/R order is preserved.
    #[inline]
    fn trim_to(&self, max_samples: usize, target_samples: usize, frame_align: usize) {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let len = tail.wrapping_sub(head);
        if len > max_samples {
            let align = frame_align.max(1);
            let excess =
                crate::dm_core::audio_align_down(len.saturating_sub(target_samples), align);
            if excess > 0 {
                self.head.store(head.wrapping_add(excess), Ordering::Release);
            }
        }
    }

    /// Consumer-side drain up to `out.len()` samples.
    fn pop_into(&self, out: &mut Vec<f32>, max_count: usize) {
        let mut head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head).min(max_count);
        out.reserve(avail);
        for _ in 0..avail {
            let val = unsafe { *self.buf[head & self.mask].get() };
            out.push(val);
            head = head.wrapping_add(1);
        }
        self.head.store(head, Ordering::Release);
    }
}

/// Stateful linear resampler carrying fractional phase across consecutive packets.
struct PlaybackResampler {
    phase: f64,
    last_src_rate: usize,
    last_dev_rate: usize,
    last_in_ch: usize,
    last_frame: Vec<f32>,
}

impl PlaybackResampler {
    fn new() -> Self {
        Self {
            phase: 0.0,
            last_src_rate: 0,
            last_dev_rate: 0,
            last_in_ch: 0,
            last_frame: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.last_frame.clear();
    }
}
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

/// Returns `true` for raw ALSA virtual/plugin aliases on Linux that clutter the
/// device picker (resamplers, surround downmixers, null sink, duplicate `default`).
#[cfg(target_os = "linux")]
fn is_linux_alsa_noise_device(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "default"
            | "null"
            | "oss"
            | "jack"
            | "lavrate"
            | "samplerate"
            | "speexrate"
            | "upmix"
            | "vdownmix"
            | "speex"
    ) || lower.starts_with("surround")
        || lower.starts_with("iec958")
        || lower.starts_with("dmix:")
        || lower.starts_with("dsnoop:")
        || lower.starts_with("front:")
        || lower.starts_with("hw:")
        || lower.starts_with("plughw:")
        || lower.starts_with("usbstream:")
        || lower.starts_with("hdmi:")
}

#[cfg(not(target_os = "linux"))]
fn is_linux_alsa_noise_device(_name: &str) -> bool {
    false
}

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
            if !name.is_empty() && !is_linux_alsa_noise_device(&name) && !names.contains(&name) {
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
            if !name.is_empty() && !is_linux_alsa_noise_device(&name) && !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

/// Low-latency cross-platform audio output player backed by `cpal`
/// (ALSA/PipeWire on Linux, WASAPI on Windows, CoreAudio on macOS).
pub struct AudioPlayer {
    ring: Arc<SpscRing>,
    resampler: Mutex<PlaybackResampler>,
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
        let ring = Arc::new(SpscRing::new(RING_CAPACITY));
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
            resampler: Mutex::new(PlaybackResampler::new()),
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
            self.ring.request_clear();
            if let Ok(mut rs) = self.resampler.lock() {
                rs.reset();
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

        const INV_I16: f32 = 1.0 / 32768.0;
        if src_rate == dev_rate && in_ch == dev_ch {
            // Fast path: no resampling or channel remapping needed (e.g. 48 kHz stereo).
            let mut converted = Vec::with_capacity(in_frames * in_ch);
            for chunk in pkt.data.as_chunks::<2>().0.iter().take(in_frames * in_ch) {
                converted.push(i16::from_le_bytes(*chunk) as f32 * INV_I16);
            }
            self.ring.push_slice(&converted, dev_ch);
            return;
        }

        // Decode interleaved S16LE -> f32 and convert channels + sample rate with continuous phase.
        let mut rs = self.resampler.lock().unwrap_or_else(|p| p.into_inner());
        if rs.last_src_rate != src_rate || rs.last_dev_rate != dev_rate || rs.last_in_ch != in_ch {
            rs.reset();
            rs.last_src_rate = src_rate;
            rs.last_dev_rate = dev_rate;
            rs.last_in_ch = in_ch;
        }
        let step = src_rate as f64 / dev_rate as f64;
        let est_out = ((in_frames as f64 / step).ceil() as usize + 2) * dev_ch;
        let mut converted = Vec::with_capacity(est_out);

        let sample_at = |frame_idx: isize, c: usize, prev: &[f32]| -> f32 {
            if frame_idx < 0 {
                prev.get(c).copied().unwrap_or(0.0)
            } else {
                let idx = (frame_idx as usize).min(in_frames - 1);
                read_i16_le(&pkt.data, idx * in_ch + c) as f32 * INV_I16
            }
        };

        let mut pos = rs.phase;
        let limit = in_frames as f64;
        while pos < limit {
            let f0 = pos.floor() as isize;
            let f1 = f0 + 1;
            let frac = (pos - f0 as f64) as f32;
            for c in 0..dev_ch {
                let src_c = c.min(in_ch - 1);
                let s0 = sample_at(f0, src_c, &rs.last_frame);
                let s1 = if (f1 as usize) < in_frames {
                    sample_at(f1, src_c, &rs.last_frame)
                } else {
                    s0
                };
                converted.push(s0 + (s1 - s0) * frac);
            }
            pos += step;
        }
        rs.phase = pos - limit;
        rs.last_frame.clear();
        for c in 0..in_ch {
            rs.last_frame
                .push(read_i16_le(&pkt.data, (in_frames - 1) * in_ch + c) as f32 * INV_I16);
        }
        drop(rs);

        self.ring.push_slice(&converted, dev_ch);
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

/// Per-callback playback state implementing pre-buffer hysteresis and underrun fade-out
/// without locks or allocations on the real-time audio thread.
struct OutputCallbackState {
    primed: bool,
    last_sample: f32,
    fade_remaining: usize,
    prebuffer_samples: usize,
    max_samples: usize,
    target_samples: usize,
    channels: usize,
}

impl OutputCallbackState {
    fn new(rate: u32, channels: u16) -> Self {
        let ch = (channels as usize).max(1);
        Self {
            primed: false,
            last_sample: 0.0,
            fade_remaining: 0,
            prebuffer_samples: crate::dm_core::audio_ms_to_samples(
                rate,
                channels,
                PREBUFFER_MS as u64,
            ),
            max_samples: crate::dm_core::audio_ms_to_samples(rate, channels, MAX_BUFFER_MS as u64),
            target_samples: crate::dm_core::audio_ms_to_samples(
                rate,
                channels,
                TARGET_BUFFER_MS as u64,
            ),
            channels: ch,
        }
    }

    #[inline]
    fn fill_f32(&mut self, ring: &SpscRing, muted: &AtomicBool, out_len: usize, mut emit: impl FnMut(usize, f32)) {
        if ring.poll_clear() || muted.load(Ordering::Relaxed) {
            self.primed = false;
            self.last_sample = 0.0;
            self.fade_remaining = 0;
            for i in 0..out_len {
                emit(i, 0.0);
            }
            return;
        }
        ring.trim_to(self.max_samples, self.target_samples, self.channels);
        if !self.primed {
            if ring.len() < self.prebuffer_samples {
                for i in 0..out_len {
                    emit(i, 0.0);
                }
                return;
            }
            self.primed = true;
            self.fade_remaining = 0;
        }
        for i in 0..out_len {
            if let Some(s) = ring.pop() {
                self.last_sample = s;
                emit(i, s);
            } else {
                // Underrun: smoothly ramp down to 0 and re-enter pre-buffer hysteresis.
                if self.primed {
                    self.primed = false;
                    self.fade_remaining = UNDERRUN_FADE_SAMPLES;
                }
                let s = if self.fade_remaining > 0 {
                    let gain = self.fade_remaining as f32 / UNDERRUN_FADE_SAMPLES as f32;
                    self.fade_remaining -= 1;
                    self.last_sample * gain
                } else {
                    self.last_sample = 0.0;
                    0.0
                };
                emit(i, s);
            }
        }
    }
}

fn build_output_stream_for_format(
    device: &cpal::Device,
    config: &StreamConfig,
    sample_format: SampleFormat,
    ring: &Arc<SpscRing>,
    muted: &Arc<AtomicBool>,
) -> Result<cpal::Stream, cpal::BuildStreamError> {
    let err_fn = |err| debug!("InfiniGPU audio stream error: {err}");
    let rate = config.sample_rate.0;
    let channels = config.channels;
    match sample_format {
        SampleFormat::F32 => {
            let r = ring.clone();
            let m = muted.clone();
            let mut st = OutputCallbackState::new(rate, channels);
            device.build_output_stream(
                config,
                move |data: &mut [f32], _| {
                    let len = data.len();
                    st.fill_f32(&r, &m, len, |i, s| {
                        data[i] = s;
                    });
                },
                err_fn,
                None,
            )
        }
        SampleFormat::I16 => {
            let r = ring.clone();
            let m = muted.clone();
            let mut st = OutputCallbackState::new(rate, channels);
            device.build_output_stream(
                config,
                move |data: &mut [i16], _| {
                    let len = data.len();
                    st.fill_f32(&r, &m, len, |i, s| {
                        data[i] = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
                    });
                },
                err_fn,
                None,
            )
        }
        SampleFormat::U16 => {
            let r = ring.clone();
            let m = muted.clone();
            let mut st = OutputCallbackState::new(rate, channels);
            device.build_output_stream(
                config,
                move |data: &mut [u16], _| {
                    let len = data.len();
                    st.fill_f32(&r, &m, len, |i, s| {
                        data[i] = ((s.clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32) as u16;
                    });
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

fn is_supported_sample_format(fmt: SampleFormat) -> bool {
    matches!(fmt, SampleFormat::F32 | SampleFormat::I16 | SampleFormat::U16)
}

fn resolve_stream_config<I>(
    default_cfg: Result<SupportedStreamConfig, String>,
    supported_ranges: Option<I>,
    prefer_ranges_first: bool,
) -> Result<SupportedStreamConfig, String>
where
    I: IntoIterator<Item = SupportedStreamConfigRange>,
{
    if prefer_ranges_first {
        if let Some(ranges) = supported_ranges {
            if let Some(cfg) = pick_preferred_config(ranges) {
                return Ok(cfg);
            }
        }
        return default_cfg;
    }

    match default_cfg {
        Ok(cfg) if is_supported_sample_format(cfg.sample_format()) => Ok(cfg),
        Ok(unsupported) => {
            if let Some(ranges) = supported_ranges {
                if let Some(cfg) = pick_preferred_config(ranges) {
                    debug!(
                        "InfiniGPU audio: default sample format {:?} unsupported; falling back to {:?} {}ch {}Hz",
                        unsupported.sample_format(),
                        cfg.sample_format(),
                        cfg.channels(),
                        cfg.sample_rate().0
                    );
                    return Ok(cfg);
                }
            }
            Ok(unsupported)
        }
        Err(err) => {
            if let Some(ranges) = supported_ranges {
                if let Some(cfg) = pick_preferred_config(ranges) {
                    return Ok(cfg);
                }
            }
            Err(err)
        }
    }
}

fn select_output_config(device: &cpal::Device) -> Result<SupportedStreamConfig, String> {
    resolve_stream_config(
        device
            .default_output_config()
            .map_err(|e| format!("failed to query output config: {e}")),
        device.supported_output_configs().ok(),
        cfg!(target_os = "linux"),
    )
}

fn select_input_config(device: &cpal::Device) -> Result<SupportedStreamConfig, String> {
    resolve_stream_config(
        device
            .default_input_config()
            .map_err(|e| format!("failed to query input config: {e}")),
        device.supported_input_configs().ok(),
        cfg!(target_os = "linux"),
    )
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

#[allow(clippy::too_many_arguments)]
fn run_audio_thread(
    ring: Arc<SpscRing>,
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
        let supported_buf = *supported.buffer_size();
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
        ring.reset_inactive();
    }
}

const CAPTURE_TARGET_RATE: u32 = 48_000;
const CAPTURE_TARGET_CHANNELS: u8 = 2;
/// 10ms of 48 kHz stereo S16LE = 480 frames * 2 ch * 2 bytes = 1920 bytes.
const CAPTURE_CHUNK_BYTES: usize = 480 * 2 * 2;
/// Cap mic backlog at 80ms (8 chunks) so a stalled connection never causes unbounded growth.
const CAPTURE_MAX_ACCUM_BYTES: usize = CAPTURE_CHUNK_BYTES * 8;

/// Optional callback notified when microphone capture fails to initialize or disables itself.
pub type MicStatusCallback = Arc<dyn Fn(String) + Send + Sync>;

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
    #[allow(dead_code)]
    pub fn start(initially_enabled: bool, writer: ClientWriter) -> Arc<Self> {
        Self::start_with_status(initially_enabled, writer, None)
    }

    pub fn start_with_status(
        initially_enabled: bool,
        writer: ClientWriter,
        on_status: Option<MicStatusCallback>,
    ) -> Arc<Self> {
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
            .spawn(move || run_capture_thread(en_c, stop_c, writer, dev_c, ver_c, on_status))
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

/// Stateful linear resampler carrying fractional phase across packets so odd rates
/// (e.g. 44.1 kHz -> 48 kHz) produce glitch-free continuous audio without boundary clicks.
struct CaptureResampler {
    phase: f64,
    last_l: f32,
    last_r: f32,
}

impl CaptureResampler {
    fn new() -> Self {
        Self {
            phase: 0.0,
            last_l: 0.0,
            last_r: 0.0,
        }
    }

    fn resample_into(&mut self, samples: &[f32], src_rate: u32, src_ch: usize, out: &mut Vec<u8>) {
        if src_ch == 0 || src_rate == 0 || samples.len() < src_ch {
            return;
        }
        let in_frames = samples.len() / src_ch;
        let target_rate = CAPTURE_TARGET_RATE as usize;
        let src_rate_usize = src_rate as usize;

        if src_rate_usize == target_rate {
            out.reserve(in_frames * 4);
            for f in 0..in_frames {
                let (l, r) = if src_ch == 1 {
                    let s = samples[f];
                    (s, s)
                } else {
                    (samples[f * src_ch], samples[f * src_ch + 1])
                };
                let li = (l.clamp(-1.0, 1.0) * 32767.0) as i16;
                let ri = (r.clamp(-1.0, 1.0) * 32767.0) as i16;
                out.extend_from_slice(&li.to_le_bytes());
                out.extend_from_slice(&ri.to_le_bytes());
            }
            let last = in_frames - 1;
            self.last_l = samples[last * src_ch];
            self.last_r = if src_ch == 1 {
                self.last_l
            } else {
                samples[last * src_ch + 1]
            };
            self.phase = 0.0;
            return;
        }

        let step = src_rate_usize as f64 / target_rate as f64;
        let est_frames = (in_frames as f64 / step).ceil() as usize + 2;
        out.reserve(est_frames * 4);

        let frame_lr = |idx: isize, last_l: f32, last_r: f32| -> (f32, f32) {
            if idx < 0 {
                (last_l, last_r)
            } else {
                let i = (idx as usize).min(in_frames - 1);
                if src_ch == 1 {
                    let s = samples[i];
                    (s, s)
                } else {
                    (samples[i * src_ch], samples[i * src_ch + 1])
                }
            }
        };

        let mut pos = self.phase;
        let limit = in_frames as f64;
        while pos < limit {
            let f0 = pos.floor() as isize;
            let f1 = f0 + 1;
            let frac = (pos - f0 as f64) as f32;
            let (l0, r0) = frame_lr(f0, self.last_l, self.last_r);
            let (l1, r1) = if (f1 as usize) < in_frames {
                frame_lr(f1, self.last_l, self.last_r)
            } else {
                (l0, r0)
            };
            let l = l0 + (l1 - l0) * frac;
            let r = r0 + (r1 - r0) * frac;
            let li = (l.clamp(-1.0, 1.0) * 32767.0) as i16;
            let ri = (r.clamp(-1.0, 1.0) * 32767.0) as i16;
            out.extend_from_slice(&li.to_le_bytes());
            out.extend_from_slice(&ri.to_le_bytes());
            pos += step;
        }
        self.phase = pos - limit;
        let last = in_frames - 1;
        self.last_l = samples[last * src_ch];
        self.last_r = if src_ch == 1 {
            self.last_l
        } else {
            samples[last * src_ch + 1]
        };
    }
}

fn run_capture_thread(
    enabled: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    writer: ClientWriter,
    desired_device: Arc<Mutex<Option<String>>>,
    device_version: Arc<AtomicU64>,
    on_status: Option<MicStatusCallback>,
) {
    let notify_err = |msg: String| {
        warn!("InfiniGPU mic: {msg}");
        if let Some(cb) = &on_status {
            cb(format!("Microphone unavailable: {msg}"));
        }
    };

    while !stop.load(Ordering::Relaxed) {
        if !enabled.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(50));
            continue;
        }

        let ver = device_version.load(Ordering::SeqCst);
        let target_name = desired_device.lock().ok().and_then(|g| g.clone());
        let host = cpal::default_host();
        let Some(device) = find_input_device(&host, target_name.as_deref()) else {
            notify_err("no default input device available".into());
            enabled.store(false, Ordering::Relaxed);
            continue;
        };
        let supported = match select_input_config(&device) {
            Ok(cfg) => cfg,
            Err(e) => {
                notify_err(e);
                enabled.store(false, Ordering::Relaxed);
                continue;
            }
        };

        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();
        let src_rate = config.sample_rate.0;
        let src_ch = config.channels as usize;

        // Lock-free SPSC ring: RT callback only writes normalized f32 samples with zero locks
        // and zero heap allocations; resampling runs on this background thread.
        let capture_ring = Arc::new(SpscRing::new(RING_CAPACITY));
        let err_fn = |err| debug!("InfiniGPU mic stream error: {err}");

        let stream = match sample_format {
            SampleFormat::F32 => {
                let r = Arc::clone(&capture_ring);
                device.build_input_stream(
                    &config,
                    move |data: &[f32], _| {
                        r.push_slice(data, src_ch);
                    },
                    err_fn,
                    None,
                )
            }
            SampleFormat::I16 => {
                let r = Arc::clone(&capture_ring);
                let align = src_ch.max(1);
                let chunk_cap = ((512 / align) * align).max(align);
                device.build_input_stream(
                    &config,
                    move |data: &[i16], _| {
                        let mut tmp = [0.0f32; 512];
                        let step = chunk_cap.min(tmp.len());
                        for chunk in data.chunks(step) {
                            for (dst, &s) in tmp.iter_mut().zip(chunk.iter()) {
                                *dst = s as f32 * (1.0 / 32768.0);
                            }
                            r.push_slice(&tmp[..chunk.len()], align);
                        }
                    },
                    err_fn,
                    None,
                )
            }
            SampleFormat::U16 => {
                let r = Arc::clone(&capture_ring);
                let align = src_ch.max(1);
                let chunk_cap = ((512 / align) * align).max(align);
                device.build_input_stream(
                    &config,
                    move |data: &[u16], _| {
                        let mut tmp = [0.0f32; 512];
                        let step = chunk_cap.min(tmp.len());
                        for chunk in data.chunks(step) {
                            for (dst, &s) in tmp.iter_mut().zip(chunk.iter()) {
                                *dst = (s as f32 / u16::MAX as f32) * 2.0 - 1.0;
                            }
                            r.push_slice(&tmp[..chunk.len()], align);
                        }
                    },
                    err_fn,
                    None,
                )
            }
            other => {
                notify_err(format!("unsupported sample format {other:?}"));
                enabled.store(false, Ordering::Relaxed);
                continue;
            }
        };

        let stream = match stream {
            Ok(s) => s,
            Err(e) => {
                notify_err(format!("failed to build input stream: {e}"));
                enabled.store(false, Ordering::Relaxed);
                continue;
            }
        };

        if let Err(e) = stream.play() {
            notify_err(format!("failed to start input stream: {e}"));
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

        let mut resampler = CaptureResampler::new();
        let mut raw_f32: Vec<f32> = Vec::with_capacity(4096);
        let mut leftover_f32: Vec<f32> = Vec::new();
        let mut accum: Vec<u8> = Vec::with_capacity(CAPTURE_CHUNK_BYTES * 2);

        while !stop.load(Ordering::Relaxed)
            && enabled.load(Ordering::Relaxed)
            && device_version.load(Ordering::SeqCst) == ver
        {
            raw_f32.clear();
            if !leftover_f32.is_empty() {
                raw_f32.extend_from_slice(&leftover_f32);
                leftover_f32.clear();
            }
            capture_ring.pop_into(&mut raw_f32, 8192);
            if raw_f32.len() < src_ch {
                leftover_f32.extend_from_slice(&raw_f32);
                thread::sleep(Duration::from_millis(5));
                continue;
            }
            let aligned_len = (raw_f32.len() / src_ch) * src_ch;
            if aligned_len < raw_f32.len() {
                leftover_f32.extend_from_slice(&raw_f32[aligned_len..]);
            }
            resampler.resample_into(&raw_f32[..aligned_len], src_rate, src_ch, &mut accum);

            // Prevent unbounded growth if the network writer stalls or errors out.
            if accum.len() > CAPTURE_MAX_ACCUM_BYTES {
                let drop_bytes = ((accum.len() - CAPTURE_CHUNK_BYTES * 2) / 4) * 4;
                accum.drain(..drop_bytes);
            }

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
                    accum.clear();
                    break;
                }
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
    fn output_callback_survives_10ms_jitter_without_underrun() {
        let ring = SpscRing::new(RING_CAPACITY);
        let muted = AtomicBool::new(false);
        let mut cb = OutputCallbackState::new(48_000, 2);

        // Prime with 24 ms (1152 stereo frames = 2304 f32 samples).
        let prime_samples = vec![0.5f32; 1152 * 2];
        ring.push_slice(&prime_samples, 2);

        // First Linux PipeWire callback pulls 512 stereo frames (10.67 ms) -> stays primed
        // with ~13.3 ms (640 frames) headroom remaining!
        let mut out = vec![0.0f32; 512 * 2];
        cb.fill_f32(&ring, &muted, out.len(), |i, s| out[i] = s);
        assert!(cb.primed);
        assert!(out.iter().all(|&s| (s - 0.5).abs() < 1e-6));

        // Even if the next packet is delayed by 10 ms and a second 512-frame callback fires
        // BEFORE new data arrives, it still completes with zero underruns!
        cb.fill_f32(&ring, &muted, out.len(), |i, s| out[i] = s);
        assert!(cb.primed, "24ms prebuffer must absorb 10ms callback jitter without underrun");
        assert!(out.iter().all(|&s| (s - 0.5).abs() < 1e-6));
    }

    #[test]
    fn non_linux_config_falls_back_when_default_format_unsupported() {
        let unsupported_default = SupportedStreamConfig::new(
            2,
            SampleRate(48_000),
            SupportedBufferSize::Range {
                min: 64,
                max: 4096,
            },
            SampleFormat::I32,
        );
        let ranges = vec![
            SupportedStreamConfigRange::new(
                2,
                SampleRate(44_100),
                SampleRate(48_000),
                SupportedBufferSize::Range {
                    min: 64,
                    max: 4096,
                },
                SampleFormat::I32,
            ),
            SupportedStreamConfigRange::new(
                2,
                SampleRate(44_100),
                SampleRate(48_000),
                SupportedBufferSize::Range {
                    min: 64,
                    max: 4096,
                },
                SampleFormat::F32,
            ),
        ];

        // Windows/macOS path (`prefer_ranges_first = false`): unsupported I32 default falls back to F32.
        let picked = resolve_stream_config(Ok(unsupported_default), Some(ranges.clone()), false)
            .expect("must fall back to supported format");
        assert_eq!(picked.sample_format(), SampleFormat::F32);
        assert_eq!(picked.sample_rate(), SampleRate(48_000));

        // Supported default (I16) on Windows/macOS is kept verbatim.
        let supported_default = SupportedStreamConfig::new(
            2,
            SampleRate(44_100),
            SupportedBufferSize::Range {
                min: 64,
                max: 4096,
            },
            SampleFormat::I16,
        );
        let kept = resolve_stream_config(Ok(supported_default), Some(ranges), false)
            .expect("must keep supported default");
        assert_eq!(kept.sample_format(), SampleFormat::I16);
        assert_eq!(kept.sample_rate(), SampleRate(44_100));
    }

    #[test]
    fn spsc_ring_push_slice_frame_aligns_on_overflow_preserving_stereo_order() {
        let ring = SpscRing::new(64);
        // Push 31 stereo frames (62 samples), then pop 1 sample to simulate an odd-slot free edge
        // (avail = 3 samples) — stereo push of 4 samples must write only 2 (1 full frame), never 3!
        let mut init = Vec::with_capacity(62);
        for _ in 0..31 {
            init.push(-1.0); // L
            init.push(1.0); // R
        }
        assert_eq!(ring.push_slice(&init, 2), 62);
        assert_eq!(ring.pop(), Some(-1.0));
        // Ring now has 61 samples -> 3 free slots.
        let stereo_pair = [-0.25f32, 0.25, -0.75, 0.75];
        assert_eq!(
            ring.push_slice(&stereo_pair, 2),
            2,
            "stereo push must align down to 2 samples instead of splitting a frame at 3"
        );
        // Drain the leftover R of frame 0 + remaining 30 full frames + the 1 newly pushed stereo frame.
        assert_eq!(ring.pop(), Some(1.0));
        for _ in 0..30 {
            assert_eq!(ring.pop(), Some(-1.0));
            assert_eq!(ring.pop(), Some(1.0));
        }
        assert_eq!(ring.pop(), Some(-0.25));
        assert_eq!(ring.pop(), Some(0.25));
        assert_eq!(ring.pop(), None);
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
