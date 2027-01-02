//! Shared runtime session state and background worker threads (`network_worker`,
//! `input_sender_worker`) reused by both `gpui_viewer` (primary) and `gui` (winit fallback).

use crate::audio::{AudioCapture, AudioPlayer};
use crate::cli::ClientConfig;
use crate::clipboard::ClipboardSync;
use crate::decoder::{DecodedFrame, FrameDecoder};
use crate::files::{upload_path, DirShareWatcher};
use crate::protocol::{run_compute_verification, ClientConnection, ClientWriter, ServerEvent};
use crate::stats::{validate_video_packet, ComputeVerifyReport, SessionMetrics, SessionReport};
use crate::usb::{UsbRedirManager, MAX_USB_SLOTS};
use infinigpu_proto::{
    AuthAck, BitrateFeedback, CursorShapePacket, InputEvent, MonitorInfo, UsbRedirAction,
    VideoCodec,
};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub(crate) const LIBUSB_ACCESS_FRIENDLY_MSG: &str = "USB permission denied — run ./infinigpu/scripts/install-usb-udev-rules.sh once in your terminal, then click Connect again.";

pub(crate) fn format_status_notice(msg: String) -> String {
    if msg.contains("LIBUSB_ERROR_ACCESS") {
        LIBUSB_ACCESS_FRIENDLY_MSG.to_string()
    } else {
        msg
    }
}

/// Formats a measured live bitrate in kbps for HUD readouts.
///
/// - `0` kbps -> `"0.00 Mbps"`
/// - `1..100` kbps -> `"{kbps} kbps"` (e.g. `"48 kbps"`)
/// - `100..10_000` kbps -> `"{:.2} Mbps"` (e.g. `"0.40 Mbps"`, `"3.25 Mbps"`)
/// - `>= 10_000` kbps -> `"{:.1} Mbps"` (e.g. `"14.8 Mbps"`)
#[must_use]
pub(crate) fn format_live_bitrate(kbps: u32) -> String {
    if kbps >= 10_000 {
        format!("{:.1} Mbps", f64::from(kbps) / 1000.0)
    } else if kbps >= 100 {
        format!("{:.2} Mbps", f64::from(kbps) / 1000.0)
    } else if kbps > 0 {
        format!("{kbps} kbps")
    } else {
        "0.00 Mbps".to_string()
    }
}

const BITRATE_WINDOW: Duration = Duration::from_secs(1);
const BITRATE_BUCKET_MERGE: Duration = Duration::from_millis(25);
const BITRATE_PUBLISH_INTERVAL: Duration = Duration::from_millis(200);
const BITRATE_IDLE_TIMEOUT: Duration = Duration::from_millis(1500);
const BITRATE_MIN_RAMP_MS: u64 = 100;

/// Sliding-window wire-byte throughput meter computing live bitrate in kbps.
pub(crate) struct SlidingBitrateWindow {
    samples: VecDeque<(Instant, u64)>,
    window_bytes: u64,
    window: Duration,
    idle_timeout: Duration,
    started_at: Instant,
    last_activity_at: Option<Instant>,
}

impl SlidingBitrateWindow {
    pub(crate) fn new(now: Instant, window: Duration) -> Self {
        Self {
            samples: VecDeque::with_capacity(64),
            window_bytes: 0,
            window,
            idle_timeout: BITRATE_IDLE_TIMEOUT.max(window),
            started_at: now,
            last_activity_at: None,
        }
    }

    /// Records `delta_bytes` received at `now`, evicts samples outside `(now - window, now]`,
    /// and returns the current measured bitrate in kbps.
    pub(crate) fn record_and_compute(&mut self, now: Instant, delta_bytes: u64) -> u32 {
        if delta_bytes > 0 {
            let merged = self.samples.back_mut().is_some_and(|(ts, bytes)| {
                if now.saturating_duration_since(*ts) < BITRATE_BUCKET_MERGE {
                    *bytes = bytes.saturating_add(delta_bytes);
                    true
                } else {
                    false
                }
            });
            if !merged {
                self.samples.push_back((now, delta_bytes));
            }
            self.window_bytes = self.window_bytes.saturating_add(delta_bytes);
            self.last_activity_at = Some(now);
        }

        if let Some(cutoff) = now.checked_sub(self.window) {
            while let Some(&(ts, bytes)) = self.samples.front() {
                if ts <= cutoff {
                    self.samples.pop_front();
                    self.window_bytes = self.window_bytes.saturating_sub(bytes);
                } else {
                    break;
                }
            }
        }

        if self.window_bytes == 0 {
            return 0;
        }
        if self
            .last_activity_at
            .is_some_and(|t| now.saturating_duration_since(t) >= self.idle_timeout)
        {
            return 0;
        }

        let window_ms = (self.window.as_millis() as u64).max(1);
        let since_start_ms = now.saturating_duration_since(self.started_at).as_millis() as u64;
        let elapsed_ms = since_start_ms.clamp(BITRATE_MIN_RAMP_MS.min(window_ms), window_ms);
        let kbps = crate::dm_core::compute_bitrate_kbps(self.window_bytes, elapsed_ms);
        u32::try_from(kbps).unwrap_or(u32::MAX)
    }
}

#[derive(Debug, Clone)]
pub enum ViewerSignal {
    FrameReady,
    UpdateTitle(String),
    StatusNotice(String),
    ClearStatusNotice,
    CursorShape(CursorShapePacket),
    FileUploaded(String),
    SessionFinished,
    ReleaseGrab,
}

#[derive(Debug, Clone)]
pub(crate) enum UsbCommand {
    Attach { vid: u16, pid: u16 },
    DetachSlot(u8),
    DetachAll,
}

pub(crate) struct SharedGuiState {
    pub(crate) latest_frame: Mutex<Option<Arc<DecodedFrame>>>,
    pub(crate) writer: Arc<Mutex<Option<ClientWriter>>>,
    pub(crate) audio: Mutex<Option<Arc<AudioPlayer>>>,
    pub(crate) mic: Mutex<Option<Arc<AudioCapture>>>,
    pub(crate) active_usb: Mutex<Vec<(u8, u16, u16, String)>>,
    pub(crate) transfer_id: Arc<AtomicU32>,
    pub(crate) clipboard: Arc<ClipboardSync>,
    pub(crate) metrics: Mutex<SessionMetrics>,
    pub(crate) stream_size: Mutex<(u16, u16)>,
    pub(crate) gpu_name: Mutex<String>,
    pub(crate) live_fps_x10: AtomicU32,
    pub(crate) live_bitrate_kbps: AtomicU32,
    pub(crate) latest_rtt_us: AtomicU64,
    pub(crate) encode_us: AtomicU32,
    pub(crate) dropped_frames: AtomicU64,
    pub(crate) input_events_sent: AtomicU64,
    pub(crate) pings_sent: AtomicU64,
    pub(crate) frames_received: AtomicU64,
    pub(crate) tls_active: AtomicBool,
    pub(crate) codec_id: AtomicU8,
    pub(crate) monitors: Mutex<Vec<MonitorInfo>>,
    pub(crate) selected_monitor: AtomicU8,
    pub(crate) last_error: Mutex<Option<String>>,
    pub(crate) target_bitrate_kbps: AtomicU32,
    #[allow(dead_code)]
    pub(crate) relative_mouse: AtomicBool,
}

impl SharedGuiState {
    pub(crate) fn new(width: u16, height: u16) -> Self {
        Self {
            latest_frame: Mutex::new(None),
            writer: Arc::new(Mutex::new(None)),
            audio: Mutex::new(None),
            mic: Mutex::new(None),
            active_usb: Mutex::new(Vec::new()),
            transfer_id: Arc::new(AtomicU32::new(1)),
            clipboard: Arc::new(ClipboardSync::new()),
            metrics: Mutex::new(SessionMetrics::new()),
            stream_size: Mutex::new((width, height)),
            gpu_name: Mutex::new(String::new()),
            live_fps_x10: AtomicU32::new(0),
            live_bitrate_kbps: AtomicU32::new(0),
            latest_rtt_us: AtomicU64::new(0),
            encode_us: AtomicU32::new(0),
            dropped_frames: AtomicU64::new(0),
            input_events_sent: AtomicU64::new(0),
            pings_sent: AtomicU64::new(0),
            frames_received: AtomicU64::new(0),
            tls_active: AtomicBool::new(false),
            codec_id: AtomicU8::new(VideoCodec::H264 as u8),
            monitors: Mutex::new(Vec::new()),
            selected_monitor: AtomicU8::new(0),
            last_error: Mutex::new(None),
            target_bitrate_kbps: AtomicU32::new(0),
            relative_mouse: AtomicBool::new(false),
        }
    }

    pub(crate) fn codec_label(&self) -> &'static str {
        match VideoCodec::try_from(self.codec_id.load(Ordering::Relaxed)) {
            Ok(VideoCodec::H264) => "H.264",
            Ok(VideoCodec::Hevc) => "HEVC",
            Ok(VideoCodec::Av1) => "AV1",
            Ok(VideoCodec::RawBgra) => "Raw BGRA",
            Err(_) => "Unknown",
        }
    }
}

pub(crate) fn clamp_even_dimensions(w: u32, h: u32) -> (u16, u16) {
    (
        crate::dm_core::clamp_even_width(w),
        crate::dm_core::clamp_even_height(h),
    )
}

fn send_input_now(shared: &SharedGuiState, ev: &InputEvent) {
    let writer = shared.writer.lock().ok().and_then(|g| g.clone());
    if let Some(w) = writer {
        if w.send_input(ev).is_ok() {
            shared.input_events_sent.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Merges a newly coalesced mouse move `(x, y, absolute)` with any previously deferred
/// move so relative deltas are accumulated rather than overwritten during rate-limiting.
pub(crate) fn merge_deferred_move(
    deferred: &mut Option<(i32, i32, bool)>,
    x: i32,
    y: i32,
    absolute: bool,
) -> Option<(i32, i32, bool)> {
    match deferred.take() {
        None => {
            *deferred = Some((x, y, absolute));
            None
        }
        Some((dx, dy, false)) if !absolute => {
            *deferred = Some((dx.saturating_add(x), dy.saturating_add(y), false));
            None
        }
        Some((px, py, true)) if absolute => {
            let _ = (px, py);
            *deferred = Some((x, y, true));
            None
        }
        Some(prev) => {
            // Mode switch (relative <-> absolute): flush `prev` immediately and keep the new move.
            *deferred = Some((x, y, absolute));
            Some(prev)
        }
    }
}

pub(crate) fn input_sender_worker(
    rx: mpsc::Receiver<InputEvent>,
    shared: Arc<SharedGuiState>,
    stop_flag: Arc<AtomicBool>,
) {
    let mut pending: Option<InputEvent> = None;
    let mut deferred_move: Option<(i32, i32, bool)> = None;
    let mut last_sent_abs: Option<(i32, i32)> = None;
    let mut last_move_sent_at: Option<Instant> = None;

    let adaptive_interval = |x: i32, y: i32, absolute: bool, last: Option<(i32, i32)>| -> Duration {
        Duration::from_micros(crate::dm_core::adaptive_mouse_interval_us(
            x, y, absolute, last,
        ))
    };

    while !stop_flag.load(Ordering::Relaxed) {
        let wait_dur = if let Some((dx, dy, abs)) = deferred_move {
            let min_iv = adaptive_interval(dx, dy, abs, last_sent_abs);
            match last_move_sent_at {
                Some(t) => min_iv.saturating_sub(t.elapsed()),
                None => Duration::ZERO,
            }
        } else {
            Duration::from_millis(50)
        };

        let first = match pending.take() {
            Some(ev) => ev,
            None => match rx.recv_timeout(wait_dur) {
                Ok(ev) => ev,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some((x, y, absolute)) = deferred_move.take() {
                        if !absolute || last_sent_abs != Some((x, y)) {
                            send_input_now(&shared, &InputEvent::MouseMove { x, y, absolute });
                            if absolute {
                                last_sent_abs = Some((x, y));
                            }
                            last_move_sent_at = Some(Instant::now());
                        }
                    }
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            },
        };

        match first {
            InputEvent::MouseMove {
                mut x,
                mut y,
                mut absolute,
            } => {
                while let Ok(next) = rx.try_recv() {
                    if let InputEvent::MouseMove {
                        x: nx,
                        y: ny,
                        absolute: nabs,
                    } = next
                    {
                        if nabs {
                            x = nx;
                            y = ny;
                            absolute = true;
                        } else if !absolute {
                            x = x.saturating_add(nx);
                            y = y.saturating_add(ny);
                        } else {
                            x = nx;
                            y = ny;
                            absolute = false;
                        }
                    } else {
                        pending = Some(next);
                        break;
                    }
                }
                if let Some((fx, fy, fabs)) =
                    merge_deferred_move(&mut deferred_move, x, y, absolute)
                {
                    if !fabs || last_sent_abs != Some((fx, fy)) {
                        send_input_now(
                            &shared,
                            &InputEvent::MouseMove {
                                x: fx,
                                y: fy,
                                absolute: fabs,
                            },
                        );
                        if fabs {
                            last_sent_abs = Some((fx, fy));
                        }
                        last_move_sent_at = Some(Instant::now());
                    }
                }
                let Some((mx, my, mabs)) = deferred_move else {
                    continue;
                };
                if mabs && last_sent_abs == Some((mx, my)) {
                    deferred_move = None;
                    continue;
                }
                let min_iv = adaptive_interval(mx, my, mabs, last_sent_abs);
                let ready = last_move_sent_at.is_none_or(|t| t.elapsed() >= min_iv);
                if ready || pending.is_some() {
                    deferred_move = None;
                    send_input_now(
                        &shared,
                        &InputEvent::MouseMove {
                            x: mx,
                            y: my,
                            absolute: mabs,
                        },
                    );
                    if mabs {
                        last_sent_abs = Some((mx, my));
                    }
                    last_move_sent_at = Some(Instant::now());
                }
            }
            InputEvent::MouseWheel { mut dx, mut dy } => {
                if let Some((mx, my, mabs)) = deferred_move.take() {
                    if !mabs || last_sent_abs != Some((mx, my)) {
                        send_input_now(
                            &shared,
                            &InputEvent::MouseMove {
                                x: mx,
                                y: my,
                                absolute: mabs,
                            },
                        );
                        if mabs {
                            last_sent_abs = Some((mx, my));
                        }
                        last_move_sent_at = Some(Instant::now());
                    }
                }
                while let Ok(next) = rx.try_recv() {
                    if let InputEvent::MouseWheel { dx: ndx, dy: ndy } = next {
                        dx = dx.saturating_add(ndx);
                        dy = dy.saturating_add(ndy);
                    } else {
                        pending = Some(next);
                        break;
                    }
                }
                send_input_now(&shared, &InputEvent::MouseWheel { dx, dy });
            }
            other => {
                if let Some((mx, my, mabs)) = deferred_move.take() {
                    if !mabs || last_sent_abs != Some((mx, my)) {
                        send_input_now(
                            &shared,
                            &InputEvent::MouseMove {
                                x: mx,
                                y: my,
                                absolute: mabs,
                            },
                        );
                        if mabs {
                            last_sent_abs = Some((mx, my));
                        }
                        last_move_sent_at = Some(Instant::now());
                    }
                }
                send_input_now(&shared, &other);
            }
        }
    }
}

fn interruptible_sleep(total_ms: u64, stop_flag: &AtomicBool) {
    let mut remaining = total_ms;
    while remaining > 0 && !stop_flag.load(Ordering::Relaxed) {
        let step = remaining.min(25);
        thread::sleep(Duration::from_millis(step));
        remaining -= step;
    }
}

fn clear_live_session_handles(shared: &SharedGuiState) {
    shared.live_bitrate_kbps.store(0, Ordering::Relaxed);
    if let Ok(mut w) = shared.writer.lock() {
        *w = None;
    }
    if let Ok(mut a) = shared.audio.lock() {
        *a = None;
    }
    if let Ok(mut m) = shared.mic.lock() {
        *m = None;
    }
    if let Ok(mut u) = shared.active_usb.lock() {
        u.clear();
    }
}

fn sync_active_usb(
    shared: &SharedGuiState,
    active_slots: &[Option<(u16, u16, String)>; MAX_USB_SLOTS],
) {
    if let Ok(mut guard) = shared.active_usb.lock() {
        guard.clear();
        for (idx, entry) in active_slots.iter().enumerate() {
            if let Some((vid, pid, label)) = entry {
                guard.push((idx as u8, *vid, *pid, label.clone()));
            }
        }
    }
}

fn report_preselected_usb_attach_error(
    vid: u16,
    pid: u16,
    slot_idx: usize,
    err: &str,
    signal_fn: &(dyn Fn(ViewerSignal) + Send + Sync),
) {
    log::warn!("Failed to redirect USB {vid:04x}:{pid:04x} on slot {slot_idx}: {err}");
    signal_fn(ViewerSignal::StatusNotice(format!(
        "USB attach failed ({vid:04x}:{pid:04x}): {err}"
    )));
}

const DECODE_CHANNEL_CAPACITY: usize = 64;
const IDR_REQUEST_MIN_INTERVAL: Duration = Duration::from_millis(150);

enum DecodeJob {
    Frame(infinigpu_proto::VideoFramePacket),
    Reset,
}

fn send_immediate_idr_request(
    writer: &ClientWriter,
    last_sent: &mut Option<Instant>,
    shared: &SharedGuiState,
) {
    if last_sent.is_some_and(|t| t.elapsed() < IDR_REQUEST_MIN_INTERVAL) {
        return;
    }
    *last_sent = Some(Instant::now());
    let fb = BitrateFeedback {
        target_kbps: shared.target_bitrate_kbps.load(Ordering::Relaxed),
        dropped_frames: 1,
        rtt_us: shared.latest_rtt_us.load(Ordering::Relaxed),
    };
    let _ = writer.send_bitrate_feedback(&fb);
}

/// Prunes frame timestamps older than 1 second from `times` and returns the live FPS × 10.
/// Called both on every decoded frame AND on the periodic telemetry tick so a static screen
/// decays cleanly to `0.0 fps` instead of staying stuck at `1.0 fps`.
pub(crate) fn prune_and_compute_fps_x10(times: &mut VecDeque<Instant>, now: Instant) -> u32 {
    if let Some(cutoff) = now.checked_sub(Duration::from_secs(1)) {
        while times.front().is_some_and(|&t| t < cutoff) {
            times.pop_front();
        }
    }
    (times.len() as u32).saturating_mul(10)
}

pub(crate) fn network_worker(
    mut cfg: ClientConfig,
    shared: Arc<SharedGuiState>,
    stop_flag: Arc<AtomicBool>,
    signal_fn: Arc<dyn Fn(ViewerSignal) + Send + Sync>,
    usb_cmd_rx: mpsc::Receiver<UsbCommand>,
) -> SessionReport {
    let mut decoder = FrameDecoder::new();
    let frame_times = Arc::new(Mutex::new(VecDeque::<Instant>::with_capacity(128)));

    let cb_shared = Arc::clone(&shared);
    let cb_sig = Arc::clone(&signal_fn);
    let cb_times = Arc::clone(&frame_times);
    decoder.set_frame_callback(Arc::new(move |decoded| {
        let frame = Arc::new(decoded);
        let displaced = cb_shared
            .latest_frame
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .replace(frame);
        if let Some(old_arc) = displaced {
            if let Ok(old_frame) = Arc::try_unwrap(old_arc) {
                crate::decoder::recycle_bgra_buffer(old_frame.bgra);
            }
        }
        if let Ok(mut times) = cb_times.lock() {
            let now = Instant::now();
            times.push_back(now);
            let fps_x10 = prune_and_compute_fps_x10(&mut times, now);
            cb_shared.live_fps_x10.store(fps_x10, Ordering::Relaxed);
        }
        cb_sig(ViewerSignal::FrameReady);
    }));

    // Dedicated video decoder thread so H.264/HEVC/AV1 decode + color conversion NEVER
    // stalls network reads, Ping/Pong, CursorShape, Clipboard, or USB traffic.
    let (decode_tx, decode_rx) = mpsc::sync_channel::<DecodeJob>(DECODE_CHANNEL_CAPACITY);
    let dec_shared = Arc::clone(&shared);
    let decoder_handle = thread::Builder::new()
        .name("infinigpu-decoder".into())
        .spawn(move || {
            let mut last_err_idr_req: Option<Instant> = None;
            while let Ok(job) = decode_rx.recv() {
                match job {
                    DecodeJob::Reset => {
                        decoder.reset();
                        last_err_idr_req = None;
                    }
                    DecodeJob::Frame(pkt) => {
                        let (_, had_err) = decoder.decode_with_status(&pkt);
                        if had_err {
                            let writer = dec_shared.writer.lock().ok().and_then(|g| g.clone());
                            if let Some(w) = writer {
                                send_immediate_idr_request(&w, &mut last_err_idr_req, &dec_shared);
                            }
                        }
                    }
                }
            }
        })
        .expect("failed to spawn infinigpu-decoder thread");

    let mut last_ack: Option<AuthAck> = None;
    let mut compute_report: Option<ComputeVerifyReport> = None;
    let mut final_error: Option<String> = None;
    let mut dm_telemetry = crate::dm_core::ClientTelemetryTracker::new();
    let mut dm_pacer = crate::dm_core::VideoJitterPacer::new();
    let ping_interval = Duration::from_millis(cfg.ping_interval_ms);
    let mut initial_uploads_done = false;
    let mut dropped_offset: u64 = 0;
    // Persisted desired USB devices across reconnects (starts from CLI --usb and tracks mid-session changes).
    let mut desired_usb: Vec<(u16, u16)> = cfg
        .usb_devices
        .iter()
        .copied()
        .take(MAX_USB_SLOTS)
        .collect();
    if cfg.usb_devices.len() > MAX_USB_SLOTS {
        log::warn!(
            "Only the first {MAX_USB_SLOTS} --usb devices are redirected ({} requested)",
            cfg.usb_devices.len()
        );
    }

    // Start directory watcher once across the session lifetime; it reads the live writer dynamically.
    let _dir_watcher = cfg.share_dir.as_ref().map(|dir| {
        DirShareWatcher::start_with_shared_writer(
            dir.clone(),
            Arc::clone(&shared.transfer_id),
            Arc::clone(&shared.writer),
            |_| {},
        )
    });

    'outer: while !stop_flag.load(Ordering::Relaxed) {
        let mut conn = match ClientConnection::connect(&cfg) {
            Ok(c) => {
                dm_telemetry.reset_backoff();
                dm_pacer.reset();
                let _ = decode_tx.send(DecodeJob::Reset);
                if let Ok(mut err) = shared.last_error.lock() {
                    *err = None;
                }
                c
            }
            Err(e) => {
                let err_msg = e.to_string();
                if let Ok(mut err) = shared.last_error.lock() {
                    *err = Some(err_msg.clone());
                }
                if cfg.auto_reconnect && e.is_transient() && !stop_flag.load(Ordering::Relaxed) {
                    let backoff_ms = dm_telemetry.take_and_advance_backoff_ms();
                    log::warn!("connect failed ({err_msg}); retrying in {backoff_ms} ms");
                    if let Ok(mut m) = shared.metrics.lock() {
                        m.reconnects += 1;
                    }
                    signal_fn(ViewerSignal::UpdateTitle(format!(
                        "Infinibay Client - Reconnecting to {}...",
                        cfg.endpoint()
                    )));
                    interruptible_sleep(backoff_ms, &stop_flag);
                    continue 'outer;
                }
                signal_fn(ViewerSignal::UpdateTitle(format!(
                    "Infinibay Client - Connection failed: {err_msg}"
                )));
                final_error = Some(err_msg);
                break 'outer;
            }
        };

        let ack = conn.ack.clone();
        // Store opaque session_token so transient TCP drops can reconnect after the single-use ticket is consumed.
        if let Some(ref tok) = ack.session_token {
            if !tok.is_empty() {
                cfg.reconnect_token = Some(tok.clone());
            }
        }
        shared.tls_active.store(conn.tls_active, Ordering::Relaxed);
        shared.codec_id.store(ack.codec as u8, Ordering::Relaxed);
        if let Ok(mut g) = shared.gpu_name.lock() {
            *g = ack.gpu_name.clone();
        }
        last_ack = Some(ack.clone());
        if let Ok(mut sz) = shared.stream_size.lock() {
            *sz = (ack.width, ack.height);
        }
        if let Ok(mut w) = shared.writer.lock() {
            *w = Some(conn.writer.clone());
        }
        if let Ok(mut a) = shared.audio.lock() {
            *a = Some(conn.audio.clone());
        }

        let mic_sig = Arc::clone(&signal_fn);
        let mic_capture = AudioCapture::start_with_status(
            cfg.mic_enabled,
            conn.writer.clone(),
            Some(Arc::new(move |msg| {
                mic_sig(ViewerSignal::StatusNotice(msg));
            })),
        );
        if let Ok(mut m) = shared.mic.lock() {
            *m = Some(Arc::clone(&mic_capture));
        }

        let mut usb_mgr = UsbRedirManager::new();
        let mut active_usb_slots: [Option<(u16, u16, String)>; MAX_USB_SLOTS] = Default::default();
        for (idx, &(vid, pid)) in desired_usb.iter().take(MAX_USB_SLOTS).enumerate() {
            match usb_mgr.attach(idx as u8, vid, pid, conn.writer.clone()) {
                Ok(label) => {
                    log::info!("Redirecting USB {vid:04x}:{pid:04x} ({label}) on slot {idx}");
                    active_usb_slots[idx] = Some((vid, pid, label));
                }
                Err(e) => {
                    report_preselected_usb_attach_error(vid, pid, idx, &e, &*signal_fn);
                }
            }
        }
        sync_active_usb(&shared, &active_usb_slots);

        if !initial_uploads_done && !cfg.upload_paths.is_empty() {
            initial_uploads_done = true;
            let paths = cfg.upload_paths.clone();
            let writer = conn.writer.clone();
            let transfer_id = Arc::clone(&shared.transfer_id);
            let sig = Arc::clone(&signal_fn);
            let _ = thread::Builder::new()
                .name("infinigpu-cli-upload".into())
                .spawn(move || {
                    let mut total_files = 0usize;
                    for p in &paths {
                        match upload_path(p, None, &transfer_id, &writer) {
                            Ok(n) => total_files += n,
                            Err(e) => log::warn!("--upload '{}' failed: {e}", p.display()),
                        }
                    }
                    if total_files > 0 {
                        sig(ViewerSignal::StatusNotice(format!(
                            "Uploaded {total_files} file(s)"
                        )));
                    }
                });
        }

        signal_fn(ViewerSignal::UpdateTitle(format!(
            "Infinibay Client - {} ({:?} {}x{}@{}fps)",
            ack.gpu_name, ack.codec, ack.width, ack.height, ack.fps
        )));
        signal_fn(ViewerSignal::StatusNotice(
            "Shortcuts: Ctrl+Shift+M Mic · Ctrl+Shift+U USB · Ctrl+Shift+O Upload · Drag&Drop"
                .to_string(),
        ));

        if cfg.verify_compute && compute_report.is_none() {
            let mut local_metrics = shared
                .metrics
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            let cv = run_compute_verification(&conn, &mut local_metrics, cfg.preferred_gpu);
            *shared.metrics.lock().unwrap_or_else(|p| p.into_inner()) = local_metrics;
            compute_report = Some(cv);
        }

        if conn.writer.send_ping().is_ok() {
            shared.pings_sent.fetch_add(1, Ordering::Relaxed);
        }
        let mut last_ping = Instant::now();
        let mut last_bitrate_feedback = Instant::now();
        let mut last_feedback_dropped: u64 = 0;
        let mut last_rx_bytes = conn.rx_bytes_total.load(Ordering::Relaxed);
        let mut bitrate_window = SlidingBitrateWindow::new(Instant::now(), BITRATE_WINDOW);
        let mut last_bitrate_publish = Instant::now();
        let mut published_bitrate_kbps: u32 = 0;
        shared.live_bitrate_kbps.store(0, Ordering::Relaxed);
        let mut decoder_need_keyframe = false;
        let mut last_idr_request: Option<Instant> = None;

        loop {
            if stop_flag.load(Ordering::Relaxed) {
                conn.close();
                break 'outer;
            }

            while let Ok(cmd) = usb_cmd_rx.try_recv() {
                match cmd {
                    UsbCommand::Attach { vid, pid } => {
                        let already_attached = active_usb_slots
                            .iter()
                            .flatten()
                            .any(|(v, p, _)| *v == vid && *p == pid);
                        if already_attached {
                            signal_fn(ViewerSignal::StatusNotice(format!(
                                "USB {vid:04x}:{pid:04x} already attached"
                            )));
                        } else if let Some(slot_idx) =
                            active_usb_slots.iter().position(|s| s.is_none())
                        {
                            match usb_mgr.attach(slot_idx as u8, vid, pid, conn.writer.clone()) {
                                Ok(label) => {
                                    log::info!(
                                        "Attached USB {vid:04x}:{pid:04x} ({label}) mid-session on slot {slot_idx}"
                                    );
                                    active_usb_slots[slot_idx] = Some((vid, pid, label.clone()));
                                    if !desired_usb.contains(&(vid, pid)) {
                                        desired_usb.push((vid, pid));
                                    }
                                    sync_active_usb(&shared, &active_usb_slots);
                                    signal_fn(ViewerSignal::StatusNotice(format!(
                                        "USB attached: {label} (slot {slot_idx})"
                                    )));
                                }
                                Err(e) => {
                                    log::warn!(
                                        "Mid-session USB attach failed for {vid:04x}:{pid:04x}: {e}"
                                    );
                                    signal_fn(ViewerSignal::StatusNotice(format!(
                                        "USB attach failed: {e}"
                                    )));
                                }
                            }
                        } else {
                            signal_fn(ViewerSignal::StatusNotice(format!(
                                "All {MAX_USB_SLOTS} USB slots in use — detach one first"
                            )));
                        }
                    }
                    UsbCommand::DetachSlot(slot) => {
                        usb_mgr.detach(slot);
                        if (slot as usize) < MAX_USB_SLOTS {
                            if let Some((vid, pid, _)) = active_usb_slots[slot as usize].take() {
                                desired_usb.retain(|&(v, p)| !(v == vid && p == pid));
                            }
                        }
                        sync_active_usb(&shared, &active_usb_slots);
                        log::info!("Detached USB device on slot {slot} mid-session");
                        signal_fn(ViewerSignal::StatusNotice(format!(
                            "USB detached (slot {slot})"
                        )));
                    }
                    UsbCommand::DetachAll => {
                        usb_mgr.detach_all();
                        active_usb_slots = Default::default();
                        desired_usb.clear();
                        sync_active_usb(&shared, &active_usb_slots);
                        log::info!("Detached all active USB devices mid-session");
                        signal_fn(ViewerSignal::StatusNotice(
                            "All USB devices detached".to_string(),
                        ));
                    }
                }
            }

            if last_ping.elapsed() >= ping_interval {
                if conn.writer.send_ping().is_ok() {
                    shared.pings_sent.fetch_add(1, Ordering::Relaxed);
                }
                last_ping = Instant::now();
            }

            let conn_dropped = conn.dropped_frames.load(Ordering::Relaxed);
            shared
                .dropped_frames
                .store(dropped_offset.saturating_add(conn_dropped), Ordering::Relaxed);

            if last_bitrate_feedback.elapsed() >= Duration::from_millis(500) {
                let dropped_delta = conn_dropped
                    .saturating_sub(last_feedback_dropped)
                    .min(u32::MAX as u64) as u32;
                last_feedback_dropped = conn_dropped;
                let feedback = BitrateFeedback {
                    target_kbps: shared.target_bitrate_kbps.load(Ordering::Relaxed),
                    dropped_frames: dropped_delta,
                    rtt_us: shared.latest_rtt_us.load(Ordering::Relaxed),
                };
                let _ = conn.writer.send_bitrate_feedback(&feedback);
                last_bitrate_feedback = Instant::now();
            }

            let rx_now = conn.rx_bytes_total.load(Ordering::Relaxed);
            let rx_delta = rx_now.saturating_sub(last_rx_bytes);
            last_rx_bytes = rx_now;
            let now = Instant::now();
            let live_kbps = bitrate_window.record_and_compute(now, rx_delta);
            if (live_kbps > 0 && published_bitrate_kbps == 0)
                || now.saturating_duration_since(last_bitrate_publish) >= BITRATE_PUBLISH_INTERVAL
            {
                shared.live_bitrate_kbps.store(live_kbps, Ordering::Relaxed);
                if let Ok(mut times) = frame_times.lock() {
                    let fps_x10 = prune_and_compute_fps_x10(&mut times, now);
                    shared.live_fps_x10.store(fps_x10, Ordering::Relaxed);
                }
                published_bitrate_kbps = live_kbps;
                last_bitrate_publish = now;
            }

            match conn.recv_timeout(Duration::from_millis(50)) {
                Ok(ServerEvent::VideoFrame(pkt)) => {
                    let prev_q = conn.queued_video_frames.fetch_sub(1, Ordering::AcqRel);
                    let remaining_q = prev_q.saturating_sub(1) as u32;
                    shared.encode_us.store(pkt.encode_us, Ordering::Relaxed);
                    shared.codec_id.store(pkt.codec as u8, Ordering::Relaxed);
                    let _ = dm_telemetry.record_encode_us(pkt.encode_us);
                    let pacer_action = dm_pacer.on_packet_for_codec(
                        pkt.codec,
                        pkt.width,
                        pkt.height,
                        pkt.timestamp_us,
                        pkt.is_keyframe,
                        remaining_q,
                    );
                    let valid = validate_video_packet(&pkt).is_ok();
                    let frames_now = shared.frames_received.fetch_add(1, Ordering::Relaxed) + 1;
                    {
                        let mut m = shared.metrics.lock().unwrap_or_else(|p| p.into_inner());
                        m.record_frame(&pkt, valid);
                    }
                    if let Ok(mut sz) = shared.stream_size.lock() {
                        *sz = (pkt.width, pkt.height);
                    }
                    match pacer_action {
                        crate::dm_core::PacerAction::Decode => {
                            if pkt.is_keyframe || pkt.codec == VideoCodec::RawBgra {
                                decoder_need_keyframe = false;
                                let _ = decode_tx.send(DecodeJob::Frame(pkt));
                            } else if decoder_need_keyframe {
                                conn.dropped_frames.fetch_add(1, Ordering::Relaxed);
                            } else if let Err(mpsc::TrySendError::Full(_)) =
                                decode_tx.try_send(DecodeJob::Frame(pkt))
                            {
                                // Catastrophic 64-frame decode backlog (> 1s behind): request immediate IDR.
                                decoder_need_keyframe = true;
                                conn.dropped_frames.fetch_add(1, Ordering::Relaxed);
                                send_immediate_idr_request(
                                    &conn.writer,
                                    &mut last_idr_request,
                                    &shared,
                                );
                            }
                        }
                        crate::dm_core::PacerAction::DropWaitIdr => {
                            conn.dropped_frames.fetch_add(1, Ordering::Relaxed);
                            send_immediate_idr_request(&conn.writer, &mut last_idr_request, &shared);
                        }
                        crate::dm_core::PacerAction::DropStale
                        | crate::dm_core::PacerAction::DropInvalid => {}
                    }
                    if let Some(limit) = cfg.target_frames {
                        if frames_now >= limit {
                            conn.close();
                            break 'outer;
                        }
                    }
                }
                Ok(ServerEvent::CursorShape(pkt)) => {
                    signal_fn(ViewerSignal::CursorShape(pkt));
                }
                Ok(ServerEvent::ClipboardUpdate(text)) => {
                    shared.clipboard.apply_from_guest(text);
                }
                Ok(ServerEvent::ClipboardData(payload)) => {
                    shared.clipboard.apply_payload_from_guest(payload);
                }
                Ok(ServerEvent::MonitorLayout(layout)) => {
                    if let Ok(mut mons) = shared.monitors.lock() {
                        *mons = layout.monitors;
                        let current = shared.selected_monitor.load(Ordering::Relaxed);
                        if !mons.is_empty() && !mons.iter().any(|m| m.id == current) {
                            let fallback = mons
                                .iter()
                                .find(|m| m.primary)
                                .map(|m| m.id)
                                .unwrap_or(mons[0].id);
                            shared.selected_monitor.store(fallback, Ordering::Relaxed);
                        }
                    }
                }
                Ok(ServerEvent::FileTransferAck(ack)) => {
                    if ack.ok {
                        log::info!(
                            "File transfer #{} completed: {} ({})",
                            ack.transfer_id,
                            ack.guest_path.as_deref().unwrap_or("/mnt/client-share"),
                            ack.message
                        );
                        let short = ack
                            .guest_path
                            .as_deref()
                            .and_then(|p| p.rsplit('/').next())
                            .filter(|s| !s.is_empty())
                            .unwrap_or("file");
                        let guest_path = ack
                            .guest_path
                            .clone()
                            .unwrap_or_else(|| "/mnt/client-share".to_string());
                        signal_fn(ViewerSignal::FileUploaded(guest_path));
                        signal_fn(ViewerSignal::StatusNotice(format!("Uploaded {short}")));
                    } else if ack.message != "cancelled" {
                        log::warn!(
                            "File transfer #{} failed: {}",
                            ack.transfer_id,
                            ack.message
                        );
                        signal_fn(ViewerSignal::StatusNotice(format!(
                            "Upload error: {}",
                            ack.message
                        )));
                    }
                }
                Ok(ServerEvent::UsbRedirControl(ctrl)) => {
                    log::info!(
                        "USB redir control from host: slot={} action={:?} vid={:?} pid={:?} label={:?}",
                        ctrl.slot,
                        ctrl.action,
                        ctrl.vendor_id,
                        ctrl.product_id,
                        ctrl.label
                    );
                    if ctrl.action == UsbRedirAction::Detach && (ctrl.slot as usize) < MAX_USB_SLOTS
                    {
                        usb_mgr.detach(ctrl.slot);
                        if active_usb_slots[ctrl.slot as usize].take().is_some() {
                            sync_active_usb(&shared, &active_usb_slots);
                            signal_fn(ViewerSignal::StatusNotice(format!(
                                "Host detached USB slot {}",
                                ctrl.slot
                            )));
                        }
                    }
                }
                Ok(ServerEvent::UsbRedirData { slot, data }) => {
                    if !usb_mgr.handle_host_data(slot, &data)
                        && (slot as usize) < MAX_USB_SLOTS
                        && active_usb_slots[slot as usize].take().is_some()
                    {
                        sync_active_usb(&shared, &active_usb_slots);
                        signal_fn(ViewerSignal::StatusNotice(format!(
                            "USB slot {slot} detached (device queue overflow)"
                        )));
                    }
                }
                Ok(ServerEvent::Pong { pong, received_us }) => {
                    let rtt = received_us.saturating_sub(pong.client_ts_us);
                    let _ = dm_telemetry.record_rtt_us(rtt);
                    shared.latest_rtt_us.store(rtt, Ordering::Relaxed);
                    if let Ok(mut m) = shared.metrics.lock() {
                        m.record_rtt(rtt);
                    }
                }
                Ok(ServerEvent::GpuRpcResponse(_)) => {}
                Ok(ServerEvent::Disconnected(reason)) => {
                    dropped_offset =
                        dropped_offset.saturating_add(conn.dropped_frames.load(Ordering::Relaxed));
                    cfg.mic_enabled = mic_capture.is_enabled();
                    clear_live_session_handles(&shared);
                    usb_mgr.detach_all();
                    drop(mic_capture);
                    conn.close();
                    if stop_flag.load(Ordering::Relaxed) {
                        break 'outer;
                    }
                    if let Ok(mut err) = shared.last_error.lock() {
                        *err = Some(format!("Disconnected: {reason}"));
                    }
                    if cfg.auto_reconnect {
                        let backoff_ms = dm_telemetry.take_and_advance_backoff_ms();
                        log::warn!("disconnected ({reason}); reconnecting in {backoff_ms} ms");
                        if let Ok(mut m) = shared.metrics.lock() {
                            m.reconnects += 1;
                        }
                        signal_fn(ViewerSignal::UpdateTitle(format!(
                            "Infinibay Client - Reconnecting to {}...",
                            cfg.endpoint()
                        )));
                        interruptible_sleep(backoff_ms, &stop_flag);
                        continue 'outer;
                    }
                    final_error = Some(format!("disconnected: {reason}"));
                    break 'outer;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    dropped_offset =
                        dropped_offset.saturating_add(conn.dropped_frames.load(Ordering::Relaxed));
                    cfg.mic_enabled = mic_capture.is_enabled();
                    clear_live_session_handles(&shared);
                    usb_mgr.detach_all();
                    drop(mic_capture);
                    conn.close();
                    if stop_flag.load(Ordering::Relaxed) {
                        break 'outer;
                    }
                    if let Ok(mut err) = shared.last_error.lock() {
                        *err = Some("Connection closed".to_string());
                    }
                    if cfg.auto_reconnect {
                        let backoff_ms = dm_telemetry.take_and_advance_backoff_ms();
                        log::warn!("reader channel closed; reconnecting in {backoff_ms} ms");
                        if let Ok(mut m) = shared.metrics.lock() {
                            m.reconnects += 1;
                        }
                        signal_fn(ViewerSignal::UpdateTitle(format!(
                            "Infinibay Client - Reconnecting to {}...",
                            cfg.endpoint()
                        )));
                        interruptible_sleep(backoff_ms, &stop_flag);
                        continue 'outer;
                    }
                    final_error = Some("connection closed".to_string());
                    break 'outer;
                }
            }
        }
    }

    drop(decode_tx);
    let _ = decoder_handle.join();

    clear_live_session_handles(&shared);
    signal_fn(ViewerSignal::SessionFinished);

    let mut metrics = shared
        .metrics
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    metrics.input_events_sent = metrics
        .input_events_sent
        .saturating_add(shared.input_events_sent.load(Ordering::Relaxed));
    metrics.pings_sent = metrics
        .pings_sent
        .saturating_add(shared.pings_sent.load(Ordering::Relaxed));
    SessionReport::from_session(
        cfg.endpoint(),
        "gui",
        cfg.vm_id,
        last_ack.as_ref(),
        &metrics,
        compute_report,
        final_error,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_mouse_deltas_accumulate_without_overwriting() {
        let mut deferred = None;
        assert_eq!(merge_deferred_move(&mut deferred, 5, -3, false), None);
        assert_eq!(deferred, Some((5, -3, false)));

        // Subsequent relative moves must accumulate (+=) instead of overwriting.
        assert_eq!(merge_deferred_move(&mut deferred, 10, 7, false), None);
        assert_eq!(deferred, Some((15, 4, false)));

        // Switching to absolute flushes the accumulated relative delta and keeps the new absolute move.
        assert_eq!(
            merge_deferred_move(&mut deferred, 500, 300, true),
            Some((15, 4, false))
        );
        assert_eq!(deferred, Some((500, 300, true)));

        // Subsequent absolute moves overwrite cleanly.
        assert_eq!(merge_deferred_move(&mut deferred, 640, 360, true), None);
        assert_eq!(deferred, Some((640, 360, true)));
    }

    #[test]
    fn preselected_usb_attach_error_emits_toast_status_notice() {
        let captured = Arc::new(Mutex::new(Vec::<ViewerSignal>::new()));
        let cap_c = Arc::clone(&captured);
        let sig = move |s: ViewerSignal| {
            cap_c.lock().unwrap().push(s);
        };
        report_preselected_usb_attach_error(0x045e, 0x02ea, 0, "LIBUSB_ERROR_ACCESS", &sig);

        let events = captured.lock().unwrap();
        assert_eq!(events.len(), 1);
        match &events[0] {
            ViewerSignal::StatusNotice(msg) => {
                assert!(msg.contains("045e:02ea"));
                assert_eq!(format_status_notice(msg.clone()), LIBUSB_ACCESS_FRIENDLY_MSG);
            }
            other => panic!("expected StatusNotice toast, got {other:?}"),
        }
    }

    #[test]
    fn clamp_even_dimensions_format_notice_and_interruptible_sleep() {
        assert_eq!(clamp_even_dimensions(320, 200), (640, 480));
        assert_eq!(clamp_even_dimensions(1921, 1081), (1920, 1080));
        assert_eq!(clamp_even_dimensions(9000, 5000), (3840, 2160));

        assert_eq!(format_status_notice("Uploaded foo.txt".into()), "Uploaded foo.txt");
        assert_eq!(
            format_status_notice("USB failed: LIBUSB_ERROR_ACCESS".into()),
            LIBUSB_ACCESS_FRIENDLY_MSG
        );

        let shared = SharedGuiState::new(1280, 720);
        assert_eq!(*shared.stream_size.lock().unwrap(), (1280, 720));
        assert_eq!(shared.live_bitrate_kbps.load(Ordering::Relaxed), 0);

        // interruptible_sleep exits immediately when stop is already true
        let stop = AtomicBool::new(true);
        let t0 = Instant::now();
        interruptible_sleep(5000, &stop);
        assert!(t0.elapsed() < Duration::from_millis(200));
    }

    #[test]
    fn format_live_bitrate_ranges() {
        assert_eq!(format_live_bitrate(0), "0.00 Mbps");
        assert_eq!(format_live_bitrate(1), "1 kbps");
        assert_eq!(format_live_bitrate(48), "48 kbps");
        assert_eq!(format_live_bitrate(99), "99 kbps");
        assert_eq!(format_live_bitrate(100), "0.10 Mbps");
        assert_eq!(format_live_bitrate(400), "0.40 Mbps");
        assert_eq!(format_live_bitrate(1_250), "1.25 Mbps");
        assert_eq!(format_live_bitrate(9_990), "9.99 Mbps");
        assert_eq!(format_live_bitrate(10_000), "10.0 Mbps");
        assert_eq!(format_live_bitrate(14_800), "14.8 Mbps");
        assert_eq!(format_live_bitrate(125_400), "125.4 Mbps");
    }

    #[test]
    fn sliding_bitrate_window_steady_stream_and_idle_decay() {
        let t0 = Instant::now();
        let mut meter = SlidingBitrateWindow::new(t0, Duration::from_secs(1));

        // 125_000 bytes every 100 ms == 1_250_000 B/s == 10_000 kbps == 10.0 Mbps.
        for step in 1..=15u64 {
            let now = t0 + Duration::from_millis(step * 100);
            let kbps = meter.record_and_compute(now, 125_000);
            assert_eq!(kbps, 10_000, "steady 10 Mbps failed at step {step}");
        }

        // Idle for 500 ms -> half the 1 s window slides out (~5 Mbps).
        let kbps_half = meter.record_and_compute(t0 + Duration::from_millis(2_000), 0);
        assert_eq!(kbps_half, 5_000);

        // Idle beyond 1.5 s -> decays cleanly to 0 kbps (never stuck at old peak).
        let kbps_idle = meter.record_and_compute(t0 + Duration::from_millis(3_100), 0);
        assert_eq!(kbps_idle, 0);

        // Sparse idle screen update: 50_000 bytes once -> 400 kbps ("0.40 Mbps").
        let kbps_sparse = meter.record_and_compute(t0 + Duration::from_millis(3_200), 50_000);
        assert_eq!(kbps_sparse, 400);
        assert_eq!(format_live_bitrate(kbps_sparse), "0.40 Mbps");
    }

    #[test]
    fn sliding_bitrate_window_coalesces_bursts_and_clamps_startup_ramp() {
        let t0 = Instant::now();
        let mut meter = SlidingBitrateWindow::new(t0, Duration::from_secs(1));

        // Two packets within BITRATE_BUCKET_MERGE (25 ms) coalesce into a single bucket
        // and clamp startup elapsed_ms to >= 100 ms to avoid initial divide-by-tiny-dt spikes.
        let _ = meter.record_and_compute(t0 + Duration::from_millis(5), 25_000);
        let kbps = meter.record_and_compute(t0 + Duration::from_millis(10), 25_000);
        assert_eq!(meter.samples.len(), 1);
        assert_eq!(kbps, 4_000);
    }

    #[test]
    fn live_fps_window_decays_to_zero_when_stream_is_idle() {
        let t0 = Instant::now();
        let mut times = VecDeque::new();
        // 60 frames over 1 second -> 60.0 fps (600)
        for i in 0..60u64 {
            let ts = t0 + Duration::from_millis(i * 16);
            times.push_back(ts);
        }
        assert_eq!(
            prune_and_compute_fps_x10(&mut times, t0 + Duration::from_millis(950)),
            600
        );
        // After 1.1 seconds with no new frames, FPS must decay cleanly to 0 (never stuck at 1.0 fps)
        assert_eq!(
            prune_and_compute_fps_x10(&mut times, t0 + Duration::from_millis(2_100)),
            0
        );
        assert!(times.is_empty());
    }
}
