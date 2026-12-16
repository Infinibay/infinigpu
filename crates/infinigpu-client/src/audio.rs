use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use infinigpu_proto::{AudioCodec, AudioPacket};
use log::{debug, info, warn};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Maximum buffered audio duration (~80ms) before oldest samples are dropped
/// to prevent latency drift.
const MAX_BUFFER_MS: usize = 80;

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

        let handle = if enabled {
            let ring_c = ring.clone();
            let muted_c = muted.clone();
            let stop_c = stop.clone();
            let rate_c = device_rate.clone();
            let ch_c = device_channels.clone();
            let active_c = active.clone();
            thread::Builder::new()
                .name("infinigpu-audio".into())
                .spawn(move || {
                    run_audio_thread(ring_c, muted_c, stop_c, rate_c, ch_c, active_c);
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
            handle,
        })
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

        // Decode interleaved S16LE -> f32 and convert channels + sample rate.
        let out_frames = if src_rate == dev_rate {
            in_frames
        } else {
            ((in_frames as u64 * dev_rate as u64) / src_rate as u64).max(1) as usize
        };

        let mut converted = Vec::with_capacity(out_frames * dev_ch);
        let ratio = src_rate as f64 / dev_rate as f64;

        for out_f in 0..out_frames {
            let src_pos = if src_rate == dev_rate {
                out_f as f64
            } else {
                out_f as f64 * ratio
            };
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

        let max_samples = (dev_rate * dev_ch * MAX_BUFFER_MS) / 1000;
        if let Ok(mut q) = self.ring.lock() {
            q.extend(converted);
            if q.len() > max_samples {
                let excess = q.len() - max_samples;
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

fn run_audio_thread(
    ring: Arc<Mutex<VecDeque<f32>>>,
    muted: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    device_rate: Arc<AtomicU32>,
    device_channels: Arc<AtomicU16>,
    active: Arc<AtomicBool>,
) {
    let host = cpal::default_host();
    let Some(device) = host.default_output_device() else {
        warn!("InfiniGPU audio: no default output device available");
        return;
    };
    let supported = match device.default_output_config() {
        Ok(cfg) => cfg,
        Err(e) => {
            warn!("InfiniGPU audio: failed to query output config: {e}");
            return;
        }
    };

    let sample_format = supported.sample_format();
    let config: StreamConfig = supported.into();
    device_rate.store(config.sample_rate.0, Ordering::Relaxed);
    device_channels.store(config.channels, Ordering::Relaxed);

    let err_fn = |err| debug!("InfiniGPU audio stream error: {err}");

    let stream = match sample_format {
        SampleFormat::F32 => {
            let r = ring.clone();
            let m = muted.clone();
            device.build_output_stream(
                &config,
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
                &config,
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
                &config,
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
        other => {
            warn!("InfiniGPU audio: unsupported sample format {other:?}");
            return;
        }
    };

    let stream = match stream {
        Ok(s) => s,
        Err(e) => {
            warn!("InfiniGPU audio: failed to build output stream: {e}");
            return;
        }
    };

    if let Err(e) = stream.play() {
        warn!("InfiniGPU audio: failed to start output stream: {e}");
        return;
    }

    active.store(true, Ordering::Relaxed);
    info!(
        "InfiniGPU audio output active ({}ch, {}Hz, {:?})",
        config.channels, config.sample_rate.0, sample_format
    );

    while !stop.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(50));
    }

    active.store(false, Ordering::Relaxed);
    drop(stream);
}
