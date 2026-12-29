use crate::abr::{MAX_BITRATE_KBPS, MIN_BITRATE_KBPS};
use crate::vaapi_encoder::{
    detect_gpu_by_index, detect_gpu_vendor, is_vaapi_codec_available, GpuVendor,
    SoftwareX264Encoder, VaapiEncoder,
};
use gpu_video::parameters::{
    ColorRange, EncoderOutputParameters, EncoderParametersH264, EncoderParametersH265,
    EncoderPreset, EncoderUsage, ProfileH264, ProfileH265, RateControl, VideoDeviceDescriptor,
    VideoInstanceDescriptor, VideoParameters,
};
use gpu_video::{BytesEncoderH264, BytesEncoderH265, InputFrame, RawFrameRef, VideoInstance};
use infinigpu_proto::VideoCodec;
use log::{debug, info, warn};
use serde::Serialize;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EncoderError {
    #[error("failed to initialize hardware encoder: {0}")]
    Spawn(String),
    #[error("invalid frame size: expected {expected} bytes, got {actual}")]
    InvalidFrameSize { expected: usize, actual: usize },
    #[error("encoder write failed: {0}")]
    Write(String),
    #[error("encoder timed out waiting for output")]
    Timeout,
    #[error("encoder process exited unexpectedly")]
    ProcessExited,
}

/// Pixel byte order (in memory) of 32-bit packed frames stored in
/// `ExternalFrameSlot` and passed to `NvencEncoder`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FramePixelFormat {
    /// `[B, G, R, A/X]` (e.g. `DRM_FORMAT_XRGB8888`, `VK_FORMAT_B8G8R8A8_UNORM`).
    #[default]
    Bgra,
    /// `[R, G, B, A/X]` (e.g. `DRM_FORMAT_XBGR8888` / `XB24` `0x34324258`).
    Rgba,
}

impl FramePixelFormat {
    /// Maps a Vulkan `VkFormat` integer value to `FramePixelFormat`.
    pub fn from_vk_format(vk_format: i32) -> Self {
        match vk_format {
            // VK_FORMAT_R8G8B8A8_UNORM (37) .. VK_FORMAT_R8G8B8A8_SRGB (43)
            37..=43 => Self::Rgba,
            _ => Self::Bgra,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EncodedFrameMeta {
    pub frame_id: u64,
    pub codec: VideoCodec,
    pub width: u16,
    pub height: u16,
    pub encode_us: u32,
    pub is_keyframe: bool,
    pub using_nvenc: bool,
}

#[derive(Debug, Clone)]
pub struct EncodedFrame {
    pub frame_id: u64,
    pub codec: VideoCodec,
    pub width: u16,
    pub height: u16,
    pub encode_us: u32,
    pub is_keyframe: bool,
    pub using_nvenc: bool,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct EncoderStatsSnapshot {
    pub frames_encoded: u64,
    pub total_encode_us: u64,
    pub avg_encode_us: u64,
    pub bytes_encoded: u64,
    pub active_encoders: u32,
    pub nvenc_encoders: u32,
}

#[derive(Default)]
pub struct GlobalEncoderStats {
    inner: Mutex<GlobalStatsInner>,
    in_flight_frames: AtomicU32,
    last_encode_us: AtomicU32,
}

#[derive(Default)]
struct GlobalStatsInner {
    frames_encoded: u64,
    total_encode_us: u64,
    bytes_encoded: u64,
    active_encoders: u32,
    nvenc_encoders: u32,
}

struct EncodeInFlightGuard(Arc<GlobalEncoderStats>);

impl Drop for EncodeInFlightGuard {
    fn drop(&mut self) {
        self.0.in_flight_frames.fetch_sub(1, Ordering::AcqRel);
    }
}

impl GlobalEncoderStats {
    pub fn register_encoder(&self, using_nvenc: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.active_encoders += 1;
            if using_nvenc {
                g.nvenc_encoders += 1;
            }
        }
    }

    pub fn unregister_encoder(&self, using_nvenc: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.active_encoders = g.active_encoders.saturating_sub(1);
            if using_nvenc {
                g.nvenc_encoders = g.nvenc_encoders.saturating_sub(1);
            }
        }
    }

    fn enter_encode(stats: Arc<GlobalEncoderStats>) -> EncodeInFlightGuard {
        stats.in_flight_frames.fetch_add(1, Ordering::AcqRel);
        EncodeInFlightGuard(stats)
    }

    pub fn in_flight_frames(&self) -> u32 {
        self.in_flight_frames.load(Ordering::Acquire)
    }

    pub fn last_encode_us(&self) -> u32 {
        self.last_encode_us.load(Ordering::Relaxed)
    }

    pub fn record_frame(&self, encode_us: u32, bytes: usize) {
        self.last_encode_us.store(encode_us, Ordering::Relaxed);
        if let Ok(mut g) = self.inner.lock() {
            g.frames_encoded += 1;
            g.total_encode_us += encode_us as u64;
            g.bytes_encoded += bytes as u64;
        }
    }

    pub fn snapshot(&self) -> EncoderStatsSnapshot {
        let g = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return EncoderStatsSnapshot::default(),
        };
        let avg = g.total_encode_us.checked_div(g.frames_encoded).unwrap_or(0);
        EncoderStatsSnapshot {
            frames_encoded: g.frames_encoded,
            total_encode_us: g.total_encode_us,
            avg_encode_us: avg,
            bytes_encoded: g.bytes_encoded,
            active_encoders: g.active_encoders,
            nvenc_encoders: g.nvenc_encoders,
        }
    }
}

const MAX_RECYCLED_FRAME_BUFS: usize = 3;
const MAX_RECYCLED_FRAME_BYTES: usize = 64 * 1024 * 1024;

#[derive(Default)]
struct ExternalFrameInner {
    generation: u64,
    wake_epoch: u64,
    force_idr_epoch: u64,
    arbiter: crate::frame_arbiter::FrameSourceArbiter,
    recycle_pool: Vec<Vec<u8>>,
}

impl ExternalFrameInner {
    fn stash_buffer(&mut self, buf: Vec<u8>) {
        if self.recycle_pool.len() < MAX_RECYCLED_FRAME_BUFS
            && buf.capacity() <= MAX_RECYCLED_FRAME_BYTES
        {
            self.recycle_pool.push(buf);
        }
    }
}

/// Shared slot for externally pushed frames (desktop D-Bus DMA-BUF / RFB / `PresentFrame` and
/// zero-copy Helios HPRS GPU-resident frames), arbitrated by `FrameSourceArbiter`.
/// Supports both `Bgra` (default) and `Rgba` (`XB24`) frames without extra channel-swap passes,
/// plus optional buffer recycling via `acquire_buffer` / `recycle_arc`.
#[derive(Clone, Default)]
pub struct ExternalFrameSlot {
    inner: Arc<(Mutex<ExternalFrameInner>, Condvar)>,
}

impl ExternalFrameSlot {
    /// Returns a recycled buffer of `len` bytes if available, avoiding per-frame 8 MiB+ allocations.
    pub fn acquire_buffer(&self, len: usize) -> Vec<u8> {
        let (lock, _) = &*self.inner;
        let recycled = lock.lock().ok().and_then(|mut g| {
            let pos = g
                .recycle_pool
                .iter()
                .position(|b| b.len() == len)
                .or_else(|| g.recycle_pool.iter().position(|b| b.capacity() >= len))
                .or_else(|| {
                    if g.recycle_pool.is_empty() {
                        None
                    } else {
                        Some(0)
                    }
                });
            pos.map(|i| g.recycle_pool.swap_remove(i))
        });
        match recycled {
            Some(mut buf) => {
                if buf.len() != len {
                    buf.resize(len, 0);
                }
                buf
            }
            None => vec![0u8; len],
        }
    }

    /// Returns an `Arc<Vec<u8>>` to the slot's recycle pool if this is the sole remaining owner.
    /// If another holder (e.g. a producer's own `Arc` pool or the slot itself) still owns a clone,
    /// this simply drops our reference without touching the lock.
    pub fn recycle_arc(&self, buf: Arc<Vec<u8>>) {
        let Ok(vec) = Arc::try_unwrap(buf) else {
            return;
        };
        if vec.capacity() > MAX_RECYCLED_FRAME_BYTES {
            return;
        }
        let (lock, _) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            if guard.recycle_pool.len() < MAX_RECYCLED_FRAME_BUFS {
                guard.recycle_pool.push(vec);
                return;
            }
        }
        drop(vec);
    }

    pub fn push(&self, width: u16, height: u16, bgra: Vec<u8>) {
        self.push_with_format(width, height, FramePixelFormat::Bgra, bgra);
    }

    pub fn push_with_format(
        &self,
        width: u16,
        height: u16,
        format: FramePixelFormat,
        data: Vec<u8>,
    ) {
        self.push_arc_with_format(width, height, format, Arc::new(data));
    }

    pub fn push_arc(&self, width: u16, height: u16, bgra: Arc<Vec<u8>>) {
        self.push_arc_with_format(width, height, FramePixelFormat::Bgra, bgra);
    }

    pub fn push_arc_with_format(
        &self,
        width: u16,
        height: u16,
        format: FramePixelFormat,
        data: Arc<Vec<u8>>,
    ) {
        let (lock, cvar) = &*self.inner;
        let now = Instant::now();
        let (dropped_arc, dropped_hprs) = if let Ok(mut guard) = lock.lock() {
            let outcome = guard.arbiter.push_desktop(width, height, format, data, now);
            if outcome.request_idr {
                guard.force_idr_epoch = guard.force_idr_epoch.wrapping_add(1);
            }
            if outcome.published_to_viewers {
                guard.generation = guard.generation.wrapping_add(1);
                cvar.notify_all();
            }
            let leftover =
                outcome
                    .replaced_desktop
                    .and_then(|old_arc| match Arc::try_unwrap(old_arc) {
                        Ok(vec) => {
                            guard.stash_buffer(vec);
                            None
                        }
                        Err(still_shared) => Some(still_shared),
                    });
            #[cfg(unix)]
            let dropped_hprs = outcome.dropped_hprs;
            #[cfg(not(unix))]
            let dropped_hprs: Option<()> = None;
            (leftover, dropped_hprs)
        } else {
            (None, None)
        };
        // Drop any still-shared Arc or expired HPRS GpuFrameHandle strictly outside the mutex.
        drop(dropped_arc);
        drop(dropped_hprs);
    }

    /// Pushes an HPRS GPU-resident swapchain frame, activating/renewing the 250 ms rolling
    /// display override lease and waking all viewers immediately.
    #[cfg(unix)]
    pub fn push_hprs_gpu_frame(
        &self,
        handle: Arc<crate::helios_present::GpuFrameHandle>,
        force_idr: bool,
    ) {
        let (lock, cvar) = &*self.inner;
        let now = Instant::now();
        let replaced = if let Ok(mut guard) = lock.lock() {
            let outcome = guard.arbiter.push_hprs_gpu(handle, now);
            guard.generation = guard.generation.wrapping_add(1);
            if force_idr || outcome.request_idr {
                guard.force_idr_epoch = guard.force_idr_epoch.wrapping_add(1);
            }
            cvar.notify_all();
            outcome.replaced_hprs
        } else {
            None
        };
        // Drop any coalesced/superseded GpuFrameHandle outside the mutex so RAII timeline
        // signaling (`wait -> signal`) runs without holding the slot lock.
        drop(replaced);
    }

    /// Releases an active HPRS override (on `UnregisterSurface`, `PRESENT_FLAG_DEMOTE_DESKTOP`,
    /// or HPRS socket disconnect) and immediately restores the cached desktop frame with an IDR.
    pub fn release_hprs_override(&self, surface_key: Option<(u64, u64)>) {
        let (lock, cvar) = &*self.inner;
        let dropped = if let Ok(mut guard) = lock.lock() {
            let outcome = guard.arbiter.release_hprs_override(surface_key);
            if outcome.released {
                guard.force_idr_epoch = guard.force_idr_epoch.wrapping_add(1);
                if outcome.restored_desktop {
                    guard.generation = guard.generation.wrapping_add(1);
                } else {
                    guard.wake_epoch = guard.wake_epoch.wrapping_add(1);
                }
                cvar.notify_all();
            }
            #[cfg(unix)]
            let dropped = outcome.dropped_hprs;
            #[cfg(not(unix))]
            let dropped: Option<()> = None;
            dropped
        } else {
            None
        };
        drop(dropped);
    }

    /// Returns `true` if HPRS zero-copy currently owns the display override lease.
    pub fn is_hprs_override_active(&self) -> bool {
        let (lock, _) = &*self.inner;
        lock.lock()
            .map(|g| g.arbiter.is_hprs_override_active(Instant::now()))
            .unwrap_or(false)
    }

    /// Returns `true` when desktop capture can skip redundant GPU->CPU staging readback because
    /// HPRS owns the display AND a cached desktop frame is already held for instant restoration.
    pub fn should_skip_desktop_capture(&self) -> bool {
        let (lock, _) = &*self.inner;
        lock.lock()
            .map(|g| g.arbiter.should_skip_desktop_capture(Instant::now()))
            .unwrap_or(false)
    }

    pub fn generation(&self) -> u64 {
        let (lock, _) = &*self.inner;
        lock.lock().map(|g| g.generation).unwrap_or(0)
    }

    /// Wakes all threads blocked in `wait_for_*` without updating the frame or generation.
    pub fn notify_waiters(&self) {
        let (lock, cvar) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            guard.wake_epoch = guard.wake_epoch.wrapping_add(1);
            cvar.notify_all();
        }
    }

    pub fn latest(&self) -> Option<(u16, u16, Arc<Vec<u8>>)> {
        let (lock, _) = &*self.inner;
        lock.lock().ok().and_then(|g| {
            g.arbiter
                .cached_desktop()
                .map(|(w, h, _, d)| (*w, *h, d.clone()))
        })
    }

    /// Returns the latest cached desktop frame along with its monotonic generation counter
    /// and pixel format, plus whether an HPRS 3D override currently owns the display.
    pub fn latest_with_format(
        &self,
    ) -> Option<(u64, u16, u16, FramePixelFormat, Arc<Vec<u8>>, bool)> {
        let (lock, _) = &*self.inner;
        lock.lock().ok().and_then(|g| {
            let hprs_active = g.arbiter.is_hprs_override_active(Instant::now());
            let gen = g.generation;
            g.arbiter
                .cached_desktop()
                .map(|(w, h, fmt, d)| (gen, *w, *h, *fmt, d.clone(), hprs_active))
        })
    }

    /// Waits up to `timeout` for a frame payload (`CpuRgbx` or `GpuDirect`) newer than `last_gen`,
    /// automatically expiring any elapsed 250 ms HPRS override lease and restoring the cached
    /// desktop with an IDR bump.
    pub fn wait_for_payload(
        &self,
        last_gen: u64,
        timeout: Duration,
    ) -> Option<(u64, crate::frame_arbiter::FramePayload)> {
        let (lock, cvar) = &*self.inner;
        let (result, dropped_hprs) = {
            let mut guard = lock.lock().ok()?;
            let start_wake = guard.wake_epoch;
            let mut expired_handle = None;

            let check_lease =
                |g: &mut ExternalFrameInner, now: Instant, dropped_out: &mut Option<_>| {
                    let rel = g.arbiter.check_expiry(now);
                    if rel.released {
                        g.force_idr_epoch = g.force_idr_epoch.wrapping_add(1);
                        if rel.restored_desktop {
                            g.generation = g.generation.wrapping_add(1);
                        }
                        #[cfg(unix)]
                        {
                            *dropped_out = rel.dropped_hprs;
                        }
                    }
                };

            let now = Instant::now();
            check_lease(&mut guard, now, &mut expired_handle);

            if guard.generation == last_gen || guard.arbiter.active_payload(now).is_none() {
                let deadline = now + timeout;
                loop {
                    let cur = Instant::now();
                    check_lease(&mut guard, cur, &mut expired_handle);
                    if (guard.generation != last_gen && guard.arbiter.active_payload(cur).is_some())
                        || guard.wake_epoch != start_wake
                    {
                        break;
                    }
                    // Wake promptly at either the caller deadline or the HPRS lease expiry.
                    let target = match guard.arbiter.next_lease_expiry() {
                        Some(exp) if exp < deadline => exp,
                        _ => deadline,
                    };
                    let rem = target.saturating_duration_since(cur);
                    if rem.is_zero() {
                        if cur >= deadline {
                            break;
                        }
                        continue;
                    }
                    let (g, res) = cvar.wait_timeout(guard, rem).ok()?;
                    guard = g;
                    if res.timed_out() && Instant::now() >= deadline {
                        let cur2 = Instant::now();
                        check_lease(&mut guard, cur2, &mut expired_handle);
                        break;
                    }
                }
            }

            let final_now = Instant::now();
            check_lease(&mut guard, final_now, &mut expired_handle);
            let out = guard
                .arbiter
                .active_payload(final_now)
                .map(|payload| (guard.generation, payload));
            (out, expired_handle)
        };
        drop(dropped_hprs);
        result
    }

    /// Waits up to `timeout` for a frame newer than `last_gen` to arrive.
    /// Returns immediately if a newer frame is already present, or returns the
    /// latest cached frame (if any) on timeout so callers can send a heartbeat.
    pub fn wait_for_frame(
        &self,
        last_gen: u64,
        timeout: Duration,
    ) -> Option<(u64, u16, u16, Arc<Vec<u8>>)> {
        self.wait_for_frame_with_format(last_gen, timeout)
            .map(|(gen, w, h, _, d)| (gen, w, h, d))
    }

    /// Same as `wait_for_frame`, also returning the stored `FramePixelFormat`.
    #[allow(clippy::type_complexity)]
    pub fn wait_for_frame_with_format(
        &self,
        last_gen: u64,
        timeout: Duration,
    ) -> Option<(u64, u16, u16, FramePixelFormat, Arc<Vec<u8>>)> {
        let (lock, cvar) = &*self.inner;
        let mut guard = lock.lock().ok()?;
        let start_wake = guard.wake_epoch;
        if guard.generation == last_gen || guard.arbiter.cached_desktop().is_none() {
            let deadline = Instant::now() + timeout;
            while (guard.generation == last_gen || guard.arbiter.cached_desktop().is_none())
                && guard.wake_epoch == start_wake
            {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let (g, res) = cvar.wait_timeout(guard, rem).ok()?;
                guard = g;
                if res.timed_out() {
                    break;
                }
            }
        }
        guard
            .arbiter
            .cached_desktop()
            .map(|(w, h, fmt, data)| (guard.generation, *w, *h, *fmt, data.clone()))
    }

    pub fn take(&self) -> Option<(u16, u16, Vec<u8>)> {
        let (lock, _) = &*self.inner;
        lock.lock().ok().and_then(|mut g| {
            g.arbiter
                .take_desktop()
                .map(|(w, h, _, arc)| (w, h, Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone())))
        })
    }

    /// Signals viewers consuming this slot that an IDR keyframe was explicitly requested
    /// (for example via Helios `PRESENT_FLAG_FORCE_IDR`).
    pub fn request_force_idr(&self) {
        let (lock, cvar) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            guard.force_idr_epoch = guard.force_idr_epoch.wrapping_add(1);
            cvar.notify_all();
        }
    }

    pub fn force_idr_epoch(&self) -> u64 {
        let (lock, _) = &*self.inner;
        lock.lock().map(|g| g.force_idr_epoch).unwrap_or(0)
    }

    pub fn clear(&self) {
        let (lock, _) = &*self.inner;
        let (prev, hprs, pool) = lock
            .lock()
            .ok()
            .map(|mut guard| {
                let (prev, hprs) = guard.arbiter.clear();
                (prev, hprs, std::mem::take(&mut guard.recycle_pool))
            })
            .unwrap_or((None, None, Vec::new()));
        drop(prev);
        drop(hprs);
        drop(pool);
    }
}

/// Resolution-scaled target `(average_bps, max_bps)` shared across NVENC, Vulkan Video, and ABR.
fn target_bitrate_bps(width: u32, height: u32) -> (u32, u32) {
    let avg_kbps = crate::abr::AbrController::initial_bitrate_kbps(
        width.min(u16::MAX as u32) as u16,
        height.min(u16::MAX as u32) as u16,
    );
    let avg_bps = avg_kbps.saturating_mul(1_000);
    let max_bps = avg_bps.saturating_mul(3) / 2;
    (avg_bps, max_bps)
}

enum VulkanEncoderInner {
    H264(BytesEncoderH264),
    Hevc(BytesEncoderH265),
}

/// Native multi-vendor hardware encoder powered by `gpu-video`
/// (Vulkan Video on Linux/Windows for AMD, Intel, NVIDIA; VideoToolbox on macOS).
/// Used as the hardware fallback when NVIDIA NVENC is unavailable or on non-NVIDIA GPUs.
struct VulkanVideoEncoderWorker {
    encoder: VulkanEncoderInner,
    rx: Receiver<Vec<u8>>,
    nv12_buf: Vec<u8>,
    has_nv12_frame: bool,
    gpu_index: u32,
    width: u32,
    height: u32,
    fps: u16,
    codec: VideoCodec,
    active_bitrate_kbps: u32,
    pending_bitrate_kbps: u32,
    pts: u64,
    adapter_name: String,
}

impl VulkanVideoEncoderWorker {
    fn new(
        gpu_index: u32,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
    ) -> Result<Self, EncoderError> {
        let initial_kbps = crate::abr::AbrController::initial_bitrate_kbps(width, height);
        Self::with_bitrate(gpu_index, width, height, fps, codec, initial_kbps)
    }

    fn with_bitrate(
        gpu_index: u32,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
        bitrate_kbps: u32,
    ) -> Result<Self, EncoderError> {
        let w = width as u32;
        let h = height as u32;
        let w_nz = NonZeroU32::new(w).ok_or_else(|| EncoderError::Spawn("width is 0".into()))?;
        let h_nz = NonZeroU32::new(h).ok_or_else(|| EncoderError::Spawn("height is 0".into()))?;
        let fps_u32 = (fps.max(1)) as u32;
        let avg_kbps = bitrate_kbps.clamp(MIN_BITRATE_KBPS, MAX_BITRATE_KBPS);
        let avg_bps = (avg_kbps as u64).saturating_mul(1_000);
        let max_bps = avg_bps.saturating_mul(3) / 2;

        let instance = VideoInstance::new(&VideoInstanceDescriptor::default())
            .map_err(|e| EncoderError::Spawn(format!("Vulkan Video instance init failed: {e}")))?;

        let mut adapters: Vec<_> = instance
            .iter_adapters()
            .map_err(|e| EncoderError::Spawn(format!("Vulkan Video adapter enum failed: {e}")))?
            .filter(|a| {
                a.supports_encoding()
                    && match codec {
                        VideoCodec::H264 => a.info().encode_capabilities.h264.is_some(),
                        VideoCodec::Hevc => a.info().encode_capabilities.h265.is_some(),
                        VideoCodec::Av1 | VideoCodec::RawBgra => false,
                    }
            })
            .collect();

        if adapters.is_empty() {
            return Err(EncoderError::Spawn(format!(
                "no GPU adapter supports Vulkan Video {codec:?} encoding"
            )));
        }

        let idx = (gpu_index as usize).min(adapters.len() - 1);
        let adapter = adapters.swap_remove(idx);
        let info = adapter.info().clone();
        let adapter_name = format!("{} ({})", info.name, info.driver_name);

        let device = adapter
            .create_device(&VideoDeviceDescriptor::default())
            .map_err(|e| {
                EncoderError::Spawn(format!(
                    "Vulkan Video device init failed on {adapter_name}: {e}"
                ))
            })?;

        let input_parameters = VideoParameters {
            width: w_nz,
            height: h_nz,
            target_framerate: fps_u32.into(),
        };
        let idr_period = NonZeroU32::new(fps_u32.saturating_mul(2).max(30));
        let max_references = NonZeroU32::new(1);
        let rate_controls = [
            RateControl::VariableBitrate {
                average_bitrate: avg_bps,
                max_bitrate: max_bps,
                virtual_buffer_size: Duration::from_millis(100),
            },
            RateControl::ConstantBitrate {
                bitrate: avg_bps,
                virtual_buffer_size: Duration::from_millis(100),
            },
            RateControl::Disabled,
        ];

        let mut last_err = String::new();
        for rc in rate_controls {
            let (tx, rx) = mpsc::channel();
            let created = match codec {
                VideoCodec::H264 => {
                    let output_parameters = EncoderOutputParameters {
                        profile: ProfileH264::Baseline,
                        idr_period,
                        max_references,
                        rate_control: rc,
                        preset: EncoderPreset::LowLatency,
                        usage_flags: Some(EncoderUsage::Streaming),
                        inline_stream_params: Some(true),
                        color_space: None,
                        color_range: Some(ColorRange::Limited),
                    };
                    device
                        .create_bytes_encoder_h264(
                            EncoderParametersH264 {
                                input_parameters,
                                output_parameters,
                                max_in_flight_submissions: Some(0),
                            },
                            move |chunk| {
                                let _ = tx.send(chunk.data);
                            },
                        )
                        .map(VulkanEncoderInner::H264)
                }
                VideoCodec::Hevc => {
                    let output_parameters = EncoderOutputParameters {
                        profile: ProfileH265::Main,
                        idr_period,
                        max_references,
                        rate_control: rc,
                        preset: EncoderPreset::LowLatency,
                        usage_flags: Some(EncoderUsage::Streaming),
                        inline_stream_params: Some(true),
                        color_space: None,
                        color_range: Some(ColorRange::Limited),
                    };
                    device
                        .create_bytes_encoder_h265(
                            EncoderParametersH265 {
                                input_parameters,
                                output_parameters,
                                max_in_flight_submissions: Some(0),
                            },
                            move |chunk| {
                                let _ = tx.send(chunk.data);
                            },
                        )
                        .map(VulkanEncoderInner::Hevc)
                }
                VideoCodec::Av1 | VideoCodec::RawBgra => {
                    return Err(EncoderError::Spawn(format!(
                        "{codec:?} does not use Vulkan Video"
                    )));
                }
            };

            match created {
                Ok(encoder) => {
                    return Ok(Self {
                        encoder,
                        rx,
                        nv12_buf: vec![0u8; (w as usize) * (h as usize) * 3 / 2],
                        has_nv12_frame: false,
                        gpu_index,
                        width: w,
                        height: h,
                        fps,
                        codec,
                        active_bitrate_kbps: avg_kbps,
                        pending_bitrate_kbps: avg_kbps,
                        pts: 0,
                        adapter_name,
                    });
                }
                Err(e) => {
                    last_err = format!("{e}");
                }
            }
        }

        Err(EncoderError::Spawn(format!(
            "Vulkan Video {codec:?} encoder init failed on {adapter_name}: {last_err}"
        )))
    }

    fn set_target_bitrate_kbps(&mut self, kbps: u32) {
        self.pending_bitrate_kbps = kbps.clamp(MIN_BITRATE_KBPS, MAX_BITRATE_KBPS);
    }

    fn maybe_reconfigure_bitrate(&mut self, force_keyframe: bool) {
        if self.pending_bitrate_kbps == self.active_bitrate_kbps {
            return;
        }
        let diff = self.pending_bitrate_kbps.abs_diff(self.active_bitrate_kbps);
        let significant = force_keyframe
            || diff.saturating_mul(100) >= self.active_bitrate_kbps.saturating_mul(15);
        if !significant {
            return;
        }
        if let Ok(rebuilt) = Self::with_bitrate(
            self.gpu_index,
            self.width as u16,
            self.height as u16,
            self.fps,
            self.codec,
            self.pending_bitrate_kbps,
        ) {
            self.encoder = rebuilt.encoder;
            self.rx = rebuilt.rx;
            self.active_bitrate_kbps = rebuilt.active_bitrate_kbps;
            self.pts = 0;
        }
    }

    fn encode_into(
        &mut self,
        pixels: &[u8],
        format: FramePixelFormat,
        force_keyframe: bool,
        reuse_last_nv12: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), EncoderError> {
        self.maybe_reconfigure_bitrate(force_keyframe);
        if !(reuse_last_nv12 && self.has_nv12_frame) {
            rgbx_to_nv12(
                pixels,
                format,
                self.width as usize,
                self.height as usize,
                &mut self.nv12_buf,
            );
            self.has_nv12_frame = true;
        }
        let frame = InputFrame {
            data: RawFrameRef {
                frame: &self.nv12_buf,
                width: self.width,
                height: self.height,
            },
            pts: Some(self.pts),
        };
        self.pts = self.pts.wrapping_add(1);

        let res = match &mut self.encoder {
            VulkanEncoderInner::H264(enc) => enc.encode(&frame, force_keyframe),
            VulkanEncoderInner::Hevc(enc) => enc.encode(&frame, force_keyframe),
        };
        res.map_err(|e| EncoderError::Write(e.to_string()))?;

        let first = match self.rx.recv_timeout(Duration::from_millis(500)) {
            Ok(chunk) => chunk,
            Err(mpsc::RecvTimeoutError::Timeout) => return Err(EncoderError::Timeout),
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(EncoderError::ProcessExited),
        };
        out.clear();
        out.extend_from_slice(&first);
        while let Ok(chunk) = self.rx.try_recv() {
            out.extend_from_slice(&chunk);
        }
        Ok(())
    }
}

/// Fast parallel integer BGRA8/RGBA8 -> NV12 conversion directly into `dst`
/// (Y plane then interleaved UV). Uses BT.709 limited-range for HD (`height >= 720`)
/// and BT.601 limited-range for SD (`height < 720`) to match the client decoder.
fn rgbx_to_nv12_rows<const IS_RGBA: bool, const BT709: bool>(
    src_rows: &[u8],
    width: usize,
    y_rows: &mut [u8],
    uv_rows: &mut [u8],
) {
    let row_bytes = width * 4;
    let pair_rows = y_rows.len() / (width * 2);
    for pair in 0..pair_rows {
        let s_off = pair * 2 * row_bytes;
        let src0 = src_rows[s_off..s_off + row_bytes].as_chunks::<8>().0;
        let src1 = src_rows[s_off + row_bytes..s_off + 2 * row_bytes]
            .as_chunks::<8>()
            .0;
        let y_off = pair * 2 * width;
        let (y_r0, y_r1) = y_rows[y_off..y_off + 2 * width].split_at_mut(width);
        let y_row0 = y_r0.as_chunks_mut::<2>().0;
        let y_row1 = y_r1.as_chunks_mut::<2>().0;
        let uv_row = uv_rows[pair * width..(pair + 1) * width]
            .as_chunks_mut::<2>()
            .0;

        for ((((p0, p1), dy0), dy1), duv) in src0
            .iter()
            .zip(src1.iter())
            .zip(y_row0.iter_mut())
            .zip(y_row1.iter_mut())
            .zip(uv_row.iter_mut())
        {
            let (r00, g00, b00, r01, g01, b01) = if IS_RGBA {
                (
                    p0[0] as i32,
                    p0[1] as i32,
                    p0[2] as i32,
                    p0[4] as i32,
                    p0[5] as i32,
                    p0[6] as i32,
                )
            } else {
                (
                    p0[2] as i32,
                    p0[1] as i32,
                    p0[0] as i32,
                    p0[6] as i32,
                    p0[5] as i32,
                    p0[4] as i32,
                )
            };
            let (r10, g10, b10, r11, g11, b11) = if IS_RGBA {
                (
                    p1[0] as i32,
                    p1[1] as i32,
                    p1[2] as i32,
                    p1[4] as i32,
                    p1[5] as i32,
                    p1[6] as i32,
                )
            } else {
                (
                    p1[2] as i32,
                    p1[1] as i32,
                    p1[0] as i32,
                    p1[6] as i32,
                    p1[5] as i32,
                    p1[4] as i32,
                )
            };

            let r_avg = (r00 + r01 + r10 + r11 + 2) >> 2;
            let g_avg = (g00 + g01 + g10 + g11 + 2) >> 2;
            let b_avg = (b00 + b01 + b10 + b11 + 2) >> 2;

            if BT709 {
                dy0[0] = (((47 * r00 + 157 * g00 + 16 * b00 + 128) >> 8) + 16) as u8;
                dy0[1] = (((47 * r01 + 157 * g01 + 16 * b01 + 128) >> 8) + 16) as u8;
                dy1[0] = (((47 * r10 + 157 * g10 + 16 * b10 + 128) >> 8) + 16) as u8;
                dy1[1] = (((47 * r11 + 157 * g11 + 16 * b11 + 128) >> 8) + 16) as u8;
                duv[0] = (((-26 * r_avg - 86 * g_avg + 112 * b_avg + 128) >> 8) + 128) as u8;
                duv[1] = (((112 * r_avg - 102 * g_avg - 10 * b_avg + 128) >> 8) + 128) as u8;
            } else {
                dy0[0] = (((66 * r00 + 129 * g00 + 25 * b00 + 128) >> 8) + 16) as u8;
                dy0[1] = (((66 * r01 + 129 * g01 + 25 * b01 + 128) >> 8) + 16) as u8;
                dy1[0] = (((66 * r10 + 129 * g10 + 25 * b10 + 128) >> 8) + 16) as u8;
                dy1[1] = (((66 * r11 + 129 * g11 + 25 * b11 + 128) >> 8) + 16) as u8;
                duv[0] = (((-38 * r_avg - 74 * g_avg + 112 * b_avg + 128) >> 8) + 128) as u8;
                duv[1] = (((112 * r_avg - 94 * g_avg - 18 * b_avg + 128) >> 8) + 128) as u8;
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ConvertJob {
    generation: u64,
    src_ptr: usize,
    y_ptr: usize,
    uv_ptr: usize,
    width: usize,
    total_pairs: usize,
    chunks: usize,
    is_rgba: bool,
    is_bt709: bool,
}

struct ConvertPoolShared {
    state: Mutex<ConvertJob>,
    wake: Condvar,
    remaining: AtomicUsize,
    done_mu: Mutex<()>,
    done_cv: Condvar,
}

/// Persistent worker pool for CPU RGBx -> NV12 conversion (avoids per-frame OS thread
/// spawn/join overhead when `std::thread::scope` is invoked 60-240 times/sec).
struct ColorConvertPool {
    dispatch_lock: Mutex<()>,
    shared: Arc<ConvertPoolShared>,
    worker_count: usize,
}

struct WorkerDoneGuard<'a>(&'a ConvertPoolShared);

impl Drop for WorkerDoneGuard<'_> {
    fn drop(&mut self) {
        if self.0.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _g = self.0.done_mu.lock().unwrap_or_else(|p| p.into_inner());
            self.0.done_cv.notify_one();
        }
    }
}

/// Ensures the calling thread ALWAYS waits for all worker threads to finish accessing
/// borrowed caller slices before unwinding or returning (preventing UAF on panic).
struct WaitGuard<'a>(&'a ConvertPoolShared);

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        if self.0.remaining.load(Ordering::Acquire) != 0 {
            let mut g = self.0.done_mu.lock().unwrap_or_else(|p| p.into_inner());
            while self.0.remaining.load(Ordering::Acquire) != 0 {
                g = self.0.done_cv.wait(g).unwrap_or_else(|p| p.into_inner());
            }
        }
    }
}

unsafe fn run_convert_chunk(job: ConvertJob, chunk_idx: usize) {
    let pairs_per_chunk = job.total_pairs.div_ceil(job.chunks);
    let start_pair = chunk_idx * pairs_per_chunk;
    if start_pair >= job.total_pairs {
        return;
    }
    let count = (start_pair + pairs_per_chunk).min(job.total_pairs) - start_pair;
    let src_off = start_pair * 2 * job.width * 4;
    let y_off = start_pair * 2 * job.width;
    let uv_off = start_pair * job.width;

    // SAFETY: Caller holds `dispatch_lock` and blocks via `WaitGuard` until every worker finishes,
    // verified slice lengths cover `total_pairs`, and each `chunk_idx` operates on
    // strictly disjoint row-pair ranges.
    let src = std::slice::from_raw_parts(
        (job.src_ptr as *const u8).add(src_off),
        count * 2 * job.width * 4,
    );
    let y =
        std::slice::from_raw_parts_mut((job.y_ptr as *mut u8).add(y_off), count * 2 * job.width);
    let uv = std::slice::from_raw_parts_mut((job.uv_ptr as *mut u8).add(uv_off), count * job.width);

    match (job.is_rgba, job.is_bt709) {
        (true, true) => rgbx_to_nv12_rows::<true, true>(src, job.width, y, uv),
        (true, false) => rgbx_to_nv12_rows::<true, false>(src, job.width, y, uv),
        (false, true) => rgbx_to_nv12_rows::<false, true>(src, job.width, y, uv),
        (false, false) => rgbx_to_nv12_rows::<false, false>(src, job.width, y, uv),
    }
}

impl ColorConvertPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<ColorConvertPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let total = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 8))
                .unwrap_or(1);
            let worker_count = total.saturating_sub(1);
            let shared = Arc::new(ConvertPoolShared {
                state: Mutex::new(ConvertJob::default()),
                wake: Condvar::new(),
                remaining: AtomicUsize::new(0),
                done_mu: Mutex::new(()),
                done_cv: Condvar::new(),
            });
            let mut spawned = 0usize;
            for idx in 0..worker_count {
                let s = Arc::clone(&shared);
                let chunk_idx = spawned + 1;
                if std::thread::Builder::new()
                    .name(format!("nv12-cvt-{idx}"))
                    .spawn(move || {
                        let mut seen_gen = 0u64;
                        loop {
                            let job = {
                                let mut g = s.state.lock().unwrap_or_else(|p| p.into_inner());
                                while g.generation == seen_gen {
                                    g = s.wake.wait(g).unwrap_or_else(|p| p.into_inner());
                                }
                                *g
                            };
                            seen_gen = job.generation;
                            let _done = WorkerDoneGuard(&s);
                            if chunk_idx < job.chunks {
                                // Catch panics so worker threads never exit and deadlock future frames.
                                let _ =
                                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        // SAFETY: See `run_convert_chunk` and `dispatch`.
                                        unsafe { run_convert_chunk(job, chunk_idx) };
                                    }));
                            }
                        }
                    })
                    .is_ok()
                {
                    spawned += 1;
                }
            }
            Self {
                dispatch_lock: Mutex::new(()),
                shared,
                worker_count: spawned,
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        src: &[u8],
        width: usize,
        total_pairs: usize,
        y_plane: &mut [u8],
        uv_plane: &mut [u8],
        is_rgba: bool,
        is_bt709: bool,
    ) {
        assert!(src.len() >= total_pairs * 2 * width * 4);
        assert!(y_plane.len() >= total_pairs * 2 * width);
        assert!(uv_plane.len() >= total_pairs * width);

        let _dispatch = self.dispatch_lock.lock().unwrap_or_else(|p| p.into_inner());
        let total_threads = self.worker_count + 1;
        let chunks = total_threads.min(total_pairs.div_ceil(16)).max(1);

        self.shared
            .remaining
            .store(self.worker_count, Ordering::Release);
        let job = {
            let mut g = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
            g.generation = g.generation.wrapping_add(1);
            g.src_ptr = src.as_ptr() as usize;
            g.y_ptr = y_plane.as_mut_ptr() as usize;
            g.uv_ptr = uv_plane.as_mut_ptr() as usize;
            g.width = width;
            g.total_pairs = total_pairs;
            g.chunks = chunks;
            g.is_rgba = is_rgba;
            g.is_bt709 = is_bt709;
            *g
        };
        let _wait = WaitGuard(&self.shared);
        self.shared.wake.notify_all();

        // Calling thread processes chunk 0 directly; `_wait` guarantees workers complete
        // before returning or unwinding.
        // SAFETY: Disjoint slice, buffers remain live until after `_wait` drops.
        unsafe { run_convert_chunk(job, 0) };
    }
}

pub fn rgbx_to_nv12(
    src: &[u8],
    format: FramePixelFormat,
    width: usize,
    height: usize,
    dst: &mut [u8],
) {
    let is_rgba = matches!(format, FramePixelFormat::Rgba);
    let is_bt709 = height >= 720;
    let y_plane_len = width * height;
    let (y_plane, uv_plane) = dst.split_at_mut(y_plane_len);
    let total_pairs = height / 2;

    if width * height >= 640 * 480 && total_pairs >= 32 {
        let pool = ColorConvertPool::global();
        if pool.worker_count > 0 {
            pool.dispatch(
                src,
                width,
                total_pairs,
                y_plane,
                uv_plane,
                is_rgba,
                is_bt709,
            );
            return;
        }
    }

    match (is_rgba, is_bt709) {
        (true, true) => rgbx_to_nv12_rows::<true, true>(src, width, y_plane, uv_plane),
        (true, false) => rgbx_to_nv12_rows::<true, false>(src, width, y_plane, uv_plane),
        (false, true) => rgbx_to_nv12_rows::<false, true>(src, width, y_plane, uv_plane),
        (false, false) => rgbx_to_nv12_rows::<false, false>(src, width, y_plane, uv_plane),
    }
}

pub fn bgra_to_nv12(bgra: &[u8], width: usize, height: usize, dst: &mut [u8]) {
    rgbx_to_nv12(bgra, FramePixelFormat::Bgra, width, height, dst);
}

pub fn rgba_to_nv12(rgba: &[u8], width: usize, height: usize, dst: &mut [u8]) {
    rgbx_to_nv12(rgba, FramePixelFormat::Rgba, width, height, dst);
}

enum Nv12Staging {
    Pinned(rusty_nvenc::PinnedBuffer<u8>),
    Heap(Vec<u8>),
}

impl Nv12Staging {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Pinned(b) => b,
            Self::Heap(v) => v,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Pinned(b) => b,
            Self::Heap(v) => v,
        }
    }
}

/// Process-wide lifecycle lock for NVIDIA CUDA context / NVENC session creation and teardown.
///
/// Linux `libnvidia-encode.so.1` / `libnvcuvid.so.1` can wedge `nvEncLockBitstream` indefinitely
/// in `poll()` when another thread in the same process concurrently opens/destroys an NVENC
/// session or creates/destroys a dedicated CUDA context. Steady-state frame encoding acquires a
/// shared read lock so multiple VMs/viewers encode fully in parallel with zero contention, while
/// rare session/context init and drop paths acquire the exclusive write lock.
pub(crate) fn nvenc_lifecycle_lock() -> &'static std::sync::RwLock<()> {
    static LOCK: std::sync::OnceLock<std::sync::RwLock<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::RwLock::new(()))
}

/// Pure-Rust in-process NVIDIA NVENC hardware encoder (`libnvidia-encode.so.1` + CUDA via `dlopen`).
/// Eliminates the FFmpeg subprocess, OS pipes, and 32 KiB AVIO chunk splitting completely.
struct NativeNvencWorker {
    encoder: std::mem::ManuallyDrop<rusty_nvenc::Encoder>,
    nv12_buf: std::mem::ManuallyDrop<Nv12Staging>,
    has_nv12_frame: bool,
    width: u32,
    height: u32,
    fps: u32,
    pts: u64,
}

impl Drop for NativeNvencWorker {
    fn drop(&mut self) {
        let _guard = nvenc_lifecycle_lock()
            .write()
            .unwrap_or_else(|p| p.into_inner());
        // SAFETY: Both fields are dropped exactly once in reverse construction order
        // (pinned staging buffer before encoder/CUDA context teardown).
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.nv12_buf);
            std::mem::ManuallyDrop::drop(&mut self.encoder);
        }
    }
}

impl NativeNvencWorker {
    fn make_vbr(avg_bps: u32, max_bps: u32, fps: u32) -> rusty_nvenc::RateControl {
        let mut br = rusty_nvenc::Bitrate::new(avg_bps);
        br.max = Some(max_bps.max(avg_bps));
        br.vbv_buffer_size = br
            .one_frame_vbv((fps.max(1), 1))
            .map(|v| v.saturating_mul(2));
        br.vbv_initial_delay = br.vbv_buffer_size;
        rusty_nvenc::RateControl::Vbr(br)
    }

    fn new(
        gpu_index: u32,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
    ) -> Result<Self, EncoderError> {
        let w = width as u32;
        let h = height as u32;
        let fps_u32 = (fps.max(1)) as u32;
        let (avg_bps, max_bps) = target_bitrate_bps(w, h);

        let mut cfg = match codec {
            VideoCodec::H264 => rusty_nvenc::Config::h264(w, h),
            VideoCodec::Hevc => rusty_nvenc::Config::hevc(w, h),
            VideoCodec::Av1 => rusty_nvenc::Config::av1(w, h),
            VideoCodec::RawBgra => {
                return Err(EncoderError::Spawn("RawBgra does not use NVENC".into()));
            }
        };
        cfg.device = gpu_index;
        cfg.frame_rate = (fps_u32, 1);
        cfg.preset = rusty_nvenc::Preset::P1;
        cfg.tuning = rusty_nvenc::Tuning::UltraLowLatency;
        cfg.profile = match codec {
            VideoCodec::H264 => rusty_nvenc::Profile::H264Baseline,
            VideoCodec::Hevc => rusty_nvenc::Profile::HevcMain,
            VideoCodec::Av1 => rusty_nvenc::Profile::Av1Main,
            VideoCodec::RawBgra => rusty_nvenc::Profile::Auto,
        };
        cfg.b_frames = Some(0);
        cfg.zero_reorder_delay = Some(true);
        cfg.output_delay = Some(0);
        // Infinite GOP over reliable TCP eliminates periodic IDR bitrate/latency spikes;
        // each viewer session gets its own encoder (IDR on frame 0) and we explicitly force
        // IDR after any dropped frame. Note: rusty_nvenc 0.6 sets repeatSPSPPS=1 unconditionally.
        cfg.gop_length = Some(rusty_nvenc::Config::INFINITE_GOP);
        cfg.rate_control = Self::make_vbr(avg_bps, max_bps, fps_u32);

        let _lifecycle = nvenc_lifecycle_lock()
            .write()
            .unwrap_or_else(|p| p.into_inner());
        let encoder =
            rusty_nvenc::Encoder::new(&cfg).map_err(|e| EncoderError::Spawn(e.to_string()))?;
        let nv12_buf = match encoder.alloc_pinned_frame::<u8>() {
            Ok(pinned) => Nv12Staging::Pinned(pinned),
            Err(_) => Nv12Staging::Heap(vec![0u8; (w as usize) * (h as usize) * 3 / 2]),
        };

        Ok(Self {
            encoder: std::mem::ManuallyDrop::new(encoder),
            nv12_buf: std::mem::ManuallyDrop::new(nv12_buf),
            has_nv12_frame: false,
            width: w,
            height: h,
            fps: fps_u32,
            pts: 0,
        })
    }

    fn set_target_bitrate_kbps(&mut self, kbps: u32) {
        let avg_bps = kbps.saturating_mul(1_000);
        let max_bps = avg_bps.saturating_mul(3) / 2;
        let rc = Self::make_vbr(avg_bps, max_bps, self.fps);
        let _lifecycle = nvenc_lifecycle_lock()
            .read()
            .unwrap_or_else(|p| p.into_inner());
        if let Err(e) = self.encoder.reconfigure(rc) {
            debug!("Native NVENC dynamic bitrate reconfigure to {kbps} kbps failed: {e}");
        }
    }

    fn encode_into(
        &mut self,
        pixels: &[u8],
        format: FramePixelFormat,
        force_keyframe: bool,
        reuse_last_nv12: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), EncoderError> {
        if !(reuse_last_nv12 && self.has_nv12_frame) {
            rgbx_to_nv12(
                pixels,
                format,
                self.width as usize,
                self.height as usize,
                self.nv12_buf.as_mut_slice(),
            );
            self.has_nv12_frame = true;
        }
        let mut frame = rusty_nvenc::Frame::from_nv12(
            self.nv12_buf.as_slice(),
            self.width,
            self.height,
            self.pts,
        )
        .map_err(|e| EncoderError::Write(e.to_string()))?;
        if force_keyframe {
            frame.force_keyframe = true;
        }
        self.pts = self.pts.wrapping_add(1);

        let _lifecycle = nvenc_lifecycle_lock()
            .read()
            .unwrap_or_else(|p| p.into_inner());
        self.encoder
            .send_frame(&frame)
            .map_err(|e| EncoderError::Write(e.to_string()))?;
        let received = self
            .encoder
            .receive_packet_with(|p| {
                out.clear();
                out.extend_from_slice(p.data);
            })
            .map_err(|e| EncoderError::Write(e.to_string()))?;
        match received {
            Some(()) => Ok(()),
            None => Err(EncoderError::Timeout),
        }
    }
}

/// Active encoder backend.
/// - `NativeNvenc`: NVIDIA NVENC via `libnvidia-encode.so.1` + CUDA pinned memory.
/// - `VulkanVideo`: Multi-vendor Vulkan Video (AMD, Intel, NVIDIA) via `gpu-video`.
/// - `Vaapi`: AMD VCN / Intel QuickSync via `ffmpeg` VAAPI subprocess.
/// - `SoftwareX264`: Low-latency `ffmpeg -c:v libx264 -preset ultrafast -tune zerolatency`
///   software H.264 fallback before dropping to uncompressed `RawBgra`.
enum EncoderBackend {
    NativeNvenc(Box<NativeNvencWorker>),
    VulkanVideo(Box<VulkanVideoEncoderWorker>),
    Vaapi(Box<VaapiEncoder>),
    SoftwareX264(Box<SoftwareX264Encoder>),
}

impl EncoderBackend {
    fn is_native_nvenc(&self) -> bool {
        matches!(self, Self::NativeNvenc(_))
    }
}

/// Pre-resolved physical GPU metadata from `VulkanEngine::get_gpu_info` so hybrid GPU hosts
/// never probe the wrong `/dev/dri/renderD*` index or misclassify vendor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedGpuTarget {
    pub render_node: String,
    pub vendor_id: u32,
    pub pci_bus: String,
}

fn resolve_gpu_target(
    gpu_index: u32,
    target: Option<ResolvedGpuTarget>,
) -> (String, GpuVendor, String) {
    match target {
        Some(t) => {
            let vendor = match GpuVendor::from_pci_vendor_id(t.vendor_id) {
                GpuVendor::Unknown => detect_gpu_vendor(&t.render_node),
                known => known,
            };
            (t.render_node, vendor, t.pci_bus)
        }
        None => {
            let (render_node, vendor) = detect_gpu_by_index(gpu_index);
            (render_node, vendor, String::new())
        }
    }
}

fn try_spawn_software_x264(w: u16, h: u16, fps: u16) -> Option<EncoderBackend> {
    match SoftwareX264Encoder::new(w, h, fps) {
        Ok(sw) => {
            info!(
                "Spawned software libx264 H.264 fallback encoder ({}x{}@{}fps)",
                w, h, fps
            );
            Some(EncoderBackend::SoftwareX264(Box::new(sw)))
        }
        Err(e) => {
            warn!("Software libx264 fallback init failed ({e})");
            None
        }
    }
}

/// Returns the ordered codec preference list from `requested` down to H.264.
fn codec_fallback_chain(requested: VideoCodec) -> &'static [VideoCodec] {
    match requested {
        VideoCodec::Av1 => &[VideoCodec::Av1, VideoCodec::Hevc, VideoCodec::H264],
        VideoCodec::Hevc => &[VideoCodec::Hevc, VideoCodec::H264],
        VideoCodec::H264 => &[VideoCodec::H264],
        VideoCodec::RawBgra => &[],
    }
}

fn try_spawn_vaapi(
    render_node: &str,
    w: u16,
    h: u16,
    fps: u16,
    codec: VideoCodec,
) -> Option<EncoderBackend> {
    if !is_vaapi_codec_available(render_node, codec) {
        return None;
    }
    match VaapiEncoder::new(render_node.to_string(), w, h, fps, codec) {
        Ok(va) => {
            info!(
                "Spawned VAAPI {:?} encoder on {} ({}x{}@{}fps)",
                codec, render_node, w, h, fps
            );
            Some(EncoderBackend::Vaapi(Box::new(va)))
        }
        Err(e) => {
            warn!("VAAPI {:?} init failed on {} ({})", codec, render_node, e);
            None
        }
    }
}

fn try_spawn_hardware_backend(
    gpu_index: u32,
    render_node: &str,
    vendor: GpuVendor,
    w: u16,
    h: u16,
    fps: u16,
    codec: VideoCodec,
) -> Option<EncoderBackend> {
    match vendor {
        GpuVendor::Amd | GpuVendor::Intel => {
            if let Some(b) = try_spawn_vaapi(render_node, w, h, fps, codec) {
                return Some(b);
            }
            match VulkanVideoEncoderWorker::new(gpu_index, w, h, fps, codec) {
                Ok(vk) => {
                    info!(
                        "Spawned Vulkan Video {:?} encoder on {} ({}x{}@{}fps)",
                        codec, vk.adapter_name, w, h, fps
                    );
                    Some(EncoderBackend::VulkanVideo(Box::new(vk)))
                }
                Err(e) => {
                    debug!(
                        "Vulkan Video {:?} init failed on {:?}: {}",
                        codec, vendor, e
                    );
                    None
                }
            }
        }
        GpuVendor::Nvidia | GpuVendor::Unknown => {
            match NativeNvencWorker::new(gpu_index, w, h, fps, codec) {
                Ok(native) => {
                    info!(
                        "Spawned native Rust NVENC {:?} encoder on GPU {} ({}x{}@{}fps, zero-ffmpeg)",
                        codec, gpu_index, w, h, fps
                    );
                    return Some(EncoderBackend::NativeNvenc(Box::new(native)));
                }
                Err(native_err) => {
                    debug!(
                        "Native NVENC {:?} init failed on GPU {} ({})",
                        codec, gpu_index, native_err
                    );
                }
            }
            if let Ok(vk) = VulkanVideoEncoderWorker::new(gpu_index, w, h, fps, codec) {
                info!(
                    "Spawned Vulkan Video {:?} encoder on {} ({}x{}@{}fps)",
                    codec, vk.adapter_name, w, h, fps
                );
                return Some(EncoderBackend::VulkanVideo(Box::new(vk)));
            }
            try_spawn_vaapi(render_node, w, h, fps, codec)
        }
    }
}

pub struct NvencEncoder {
    gpu_index: u32,
    render_node: String,
    vendor: GpuVendor,
    pci_bus: String,
    width: u16,
    height: u16,
    fps: u16,
    codec: VideoCodec,
    target_bitrate_kbps: Option<u32>,
    frame_counter: u64,
    worker: Option<EncoderBackend>,
    using_nvenc: bool,
    stats: Option<Arc<GlobalEncoderStats>>,
}

impl NvencEncoder {
    pub fn new(
        gpu_index: u32,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
        stats: Option<Arc<GlobalEncoderStats>>,
    ) -> Result<Self, EncoderError> {
        Self::new_with_target(gpu_index, None, width, height, fps, codec, stats)
    }

    /// Initializes an encoder using pre-resolved `(render_node, vendor_id, pci_bus)` metadata
    /// from `VulkanEngine`, avoiding DRM node index mismatch on hybrid GPU hosts.
    pub fn new_with_target(
        gpu_index: u32,
        target: Option<ResolvedGpuTarget>,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
        stats: Option<Arc<GlobalEncoderStats>>,
    ) -> Result<Self, EncoderError> {
        // Ensure even dimensions for YUV 4:2:0 encoders.
        let w = (width.max(64)) & !1;
        let h = (height.max(64)) & !1;
        let fps = fps.clamp(1, 240);
        let (render_node, vendor, pci_bus) = resolve_gpu_target(gpu_index, target);

        let mut actual_codec = codec;
        let mut worker = None;
        let mut using_nvenc = false;

        if codec != VideoCodec::RawBgra {
            for &candidate in codec_fallback_chain(codec) {
                if let Some(backend) = try_spawn_hardware_backend(
                    gpu_index,
                    &render_node,
                    vendor,
                    w,
                    h,
                    fps,
                    candidate,
                ) {
                    if candidate != codec {
                        info!(
                            "Requested {:?} unavailable on GPU {} ({:?}); fell back to {:?}",
                            codec, gpu_index, vendor, candidate
                        );
                    }
                    actual_codec = candidate;
                    using_nvenc = backend.is_native_nvenc();
                    worker = Some(backend);
                    break;
                }
            }
            if worker.is_none() {
                if let Some(sw) = try_spawn_software_x264(w, h, fps) {
                    warn!(
                        "All hardware encoders failed for {:?} on GPU {} ({:?}, {}); falling back to software libx264 (H.264)",
                        codec, gpu_index, vendor, render_node
                    );
                    actual_codec = VideoCodec::H264;
                    using_nvenc = sw.is_native_nvenc();
                    worker = Some(sw);
                } else {
                    warn!(
                        "All hardware encoders and libx264 failed for {:?} on GPU {} ({:?}); falling back to RawBgra",
                        codec, gpu_index, vendor
                    );
                    actual_codec = VideoCodec::RawBgra;
                }
            }
        }

        if let Some(ref s) = stats {
            s.register_encoder(using_nvenc);
        }

        Ok(Self {
            gpu_index,
            render_node,
            vendor,
            pci_bus,
            width: w,
            height: h,
            fps,
            codec: actual_codec,
            target_bitrate_kbps: None,
            frame_counter: 0,
            worker,
            using_nvenc,
            stats,
        })
    }

    pub fn width(&self) -> u16 {
        self.width
    }

    pub fn height(&self) -> u16 {
        self.height
    }

    pub fn fps(&self) -> u16 {
        self.fps
    }

    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    pub fn using_nvenc(&self) -> bool {
        self.using_nvenc
    }

    pub fn gpu_vendor(&self) -> GpuVendor {
        self.vendor
    }

    pub fn render_node(&self) -> &str {
        &self.render_node
    }

    pub fn pci_bus(&self) -> &str {
        &self.pci_bus
    }

    pub fn target_bitrate_kbps(&self) -> Option<u32> {
        self.target_bitrate_kbps
    }

    /// Updates the target streaming bitrate in kbps.
    /// Applied dynamically on NVENC (via `reconfigure`), queued for VAAPI/libx264 on the next
    /// keyframe or large change, and stored for future reinitialization on Vulkan Video.
    pub fn set_target_bitrate_kbps(&mut self, kbps: u32) {
        let clamped = kbps.clamp(MIN_BITRATE_KBPS, MAX_BITRATE_KBPS);
        self.target_bitrate_kbps = Some(clamped);
        match self.worker.as_mut() {
            Some(EncoderBackend::NativeNvenc(native)) => native.set_target_bitrate_kbps(clamped),
            Some(EncoderBackend::Vaapi(va)) => va.set_target_bitrate_kbps(clamped),
            Some(EncoderBackend::VulkanVideo(vk)) => vk.set_target_bitrate_kbps(clamped),
            Some(EncoderBackend::SoftwareX264(sw)) => sw.set_target_bitrate_kbps(clamped),
            None => {}
        }
    }

    pub fn encode_frame(&mut self, bgra: &[u8]) -> Result<EncodedFrame, EncoderError> {
        let mut data = Vec::new();
        let meta = self.encode_frame_into(bgra, FramePixelFormat::Bgra, false, &mut data)?;
        Ok(EncodedFrame {
            frame_id: meta.frame_id,
            codec: meta.codec,
            width: meta.width,
            height: meta.height,
            encode_us: meta.encode_us,
            is_keyframe: meta.is_keyframe,
            using_nvenc: meta.using_nvenc,
            data,
        })
    }

    /// Encodes a 32-bit `Bgra` or `Rgba` frame directly into the caller-owned reusable `out`
    /// buffer, avoiding per-frame heap allocation of the encoded bitstream.
    pub fn encode_frame_into(
        &mut self,
        pixels: &[u8],
        format: FramePixelFormat,
        force_keyframe: bool,
        out: &mut Vec<u8>,
    ) -> Result<EncodedFrameMeta, EncoderError> {
        self.encode_frame_into_ex(pixels, format, force_keyframe, false, out)
    }

    /// Same as [`Self::encode_frame_into`], with `reuse_last_nv12` allowing static keepalive ticks
    /// to skip redundant CPU RGBx -> NV12 conversion when the framebuffer generation is unchanged.
    pub fn encode_frame_into_ex(
        &mut self,
        pixels: &[u8],
        format: FramePixelFormat,
        force_keyframe: bool,
        reuse_last_nv12: bool,
        out: &mut Vec<u8>,
    ) -> Result<EncodedFrameMeta, EncoderError> {
        let expected = (self.width as usize) * (self.height as usize) * 4;
        if pixels.len() != expected {
            return Err(EncoderError::InvalidFrameSize {
                expected,
                actual: pixels.len(),
            });
        }

        let _in_flight = self.stats.clone().map(GlobalEncoderStats::enter_encode);
        let t0 = Instant::now();
        let frame_id = self.frame_counter;
        self.frame_counter += 1;

        if self.codec == VideoCodec::RawBgra {
            out.clear();
            match format {
                FramePixelFormat::Bgra => out.extend_from_slice(pixels),
                FramePixelFormat::Rgba => {
                    out.resize(pixels.len(), 0);
                    for (sp, dp) in pixels
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(out.as_chunks_mut::<4>().0.iter_mut())
                    {
                        dp[0] = sp[2];
                        dp[1] = sp[1];
                        dp[2] = sp[0];
                        dp[3] = sp[3];
                    }
                }
            }
            let encode_us = t0.elapsed().as_micros() as u32;
            if let Some(ref s) = self.stats {
                s.record_frame(encode_us, out.len());
            }
            return Ok(EncodedFrameMeta {
                frame_id,
                codec: VideoCodec::RawBgra,
                width: self.width,
                height: self.height,
                encode_us,
                is_keyframe: true,
                using_nvenc: false,
            });
        }

        let want_idr = force_keyframe || frame_id == 0;
        match self.encode_via_worker_into(pixels, format, want_idr, reuse_last_nv12, out) {
            Ok(()) => {
                let encode_us = t0.elapsed().as_micros() as u32;
                let is_keyframe = detect_keyframe(out, self.codec);
                if let Some(ref s) = self.stats {
                    s.record_frame(encode_us, out.len());
                }
                Ok(EncodedFrameMeta {
                    frame_id,
                    codec: self.codec,
                    width: self.width,
                    height: self.height,
                    encode_us,
                    is_keyframe,
                    using_nvenc: self.using_nvenc,
                })
            }
            Err(err) if matches!(self.worker, Some(EncoderBackend::NativeNvenc(_))) => {
                warn!(
                    "Native NVENC encode failed on GPU {} ({}), falling back to Vulkan Video / VAAPI / libx264",
                    self.gpu_index, err
                );
                self.worker = None;
                let was_nvenc = self.using_nvenc;
                if let Ok(fallback) = VulkanVideoEncoderWorker::new(
                    self.gpu_index,
                    self.width,
                    self.height,
                    self.fps,
                    self.codec,
                ) {
                    info!(
                        "Switched to Vulkan Video {:?} encoder on {} ({}x{}@{}fps)",
                        self.codec, fallback.adapter_name, self.width, self.height, self.fps
                    );
                    self.worker = Some(EncoderBackend::VulkanVideo(Box::new(fallback)));
                } else if let Some(va) = try_spawn_vaapi(
                    &self.render_node,
                    self.width,
                    self.height,
                    self.fps,
                    self.codec,
                ) {
                    self.worker = Some(va);
                } else if let Some(sw) = try_spawn_software_x264(self.width, self.height, self.fps)
                {
                    self.codec = VideoCodec::H264;
                    self.worker = Some(sw);
                } else {
                    return Err(err);
                }
                self.using_nvenc = false;
                if was_nvenc {
                    if let Some(ref s) = self.stats {
                        s.unregister_encoder(true);
                        s.register_encoder(false);
                    }
                }

                let t1 = Instant::now();
                self.encode_via_worker_into(pixels, format, true, false, out)?;
                let encode_us = t1.elapsed().as_micros() as u32;
                let is_keyframe = detect_keyframe(out, self.codec);
                if let Some(ref s) = self.stats {
                    s.record_frame(encode_us, out.len());
                }
                Ok(EncodedFrameMeta {
                    frame_id,
                    codec: self.codec,
                    width: self.width,
                    height: self.height,
                    encode_us,
                    is_keyframe,
                    using_nvenc: self.using_nvenc,
                })
            }
            Err(err) => Err(err),
        }
    }

    fn encode_via_worker_into(
        &mut self,
        pixels: &[u8],
        format: FramePixelFormat,
        force_keyframe: bool,
        reuse_last_nv12: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), EncoderError> {
        let backend = self.worker.as_mut().ok_or(EncoderError::ProcessExited)?;
        match backend {
            EncoderBackend::NativeNvenc(native) => {
                native.encode_into(pixels, format, force_keyframe, reuse_last_nv12, out)
            }
            EncoderBackend::VulkanVideo(vk) => {
                vk.encode_into(pixels, format, force_keyframe, reuse_last_nv12, out)
            }
            EncoderBackend::Vaapi(va) => va.encode_into(pixels, format, force_keyframe, out),
            EncoderBackend::SoftwareX264(sw) => sw.encode_into(pixels, format, force_keyframe, out),
        }
    }
}

impl Drop for NvencEncoder {
    fn drop(&mut self) {
        if let Some(ref s) = self.stats {
            s.unregister_encoder(self.using_nvenc);
        }
    }
}

/// Generates an animated BGRA test frame with a smooth color gradient,
/// a moving horizontal progress bar, and a binary frame-counter indicator bar
/// so viewers can visually verify 60 FPS smoothness and frame continuity.
pub fn generate_test_frame_bgra(
    width: u16,
    height: u16,
    frame_index: u64,
    gpu_index: u32,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut buf = vec![0u8; w * h * 4];
    let phase = (frame_index.wrapping_mul(3) % 256) as u8;
    let bar_x = ((frame_index.wrapping_mul(8)) as usize) % w.max(1);
    let bar_w = (w / 10).max(16);
    let gpu_tint = ((gpu_index * 60) % 180) as u8;

    for y in 0..h {
        let row_off = y * w * 4;
        let y_grad = ((y * 255) / h.max(1)) as u8;

        // Top 16px: binary frame counter bar (16 bits across width).
        if y < 16 {
            for x in 0..w {
                let bit = (x * 16) / w.max(1);
                let on = ((frame_index >> bit) & 1) != 0;
                let off = row_off + x * 4;
                if on {
                    buf[off] = 0x20; // B
                    buf[off + 1] = 0xFF; // G
                    buf[off + 2] = 0x40; // R
                    buf[off + 3] = 0xFF; // A
                } else {
                    buf[off] = 0x28;
                    buf[off + 1] = 0x18;
                    buf[off + 2] = 0x18;
                    buf[off + 3] = 0xFF;
                }
            }
            continue;
        }

        // Moving 60 FPS motion bar near bottom.
        let in_motion_bar = y >= h.saturating_sub(48) && y < h.saturating_sub(16);
        for x in 0..w {
            let off = row_off + x * 4;
            if in_motion_bar && x >= bar_x && x < (bar_x + bar_w).min(w) {
                buf[off] = 0xFF;
                buf[off + 1] = 0xFF;
                buf[off + 2] = 0xFF;
                buf[off + 3] = 0xFF;
            } else {
                let x_grad = ((x * 255) / w.max(1)) as u8;
                buf[off] = x_grad.wrapping_add(phase); // B
                buf[off + 1] = y_grad; // G
                buf[off + 2] = gpu_tint.wrapping_add(phase / 2); // R
                buf[off + 3] = 0xFF; // A
            }
        }
    }
    buf
}

/// Scans Annex-B NAL unit header bytes in-place without heap allocation.
/// Returns `true` as soon as `predicate` matches a NAL header byte.
fn any_annexb_nal_header(data: &[u8], mut predicate: impl FnMut(u8) -> bool) -> bool {
    let mut i = 0;
    let n = data.len();
    while i + 3 < n {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                if predicate(data[i + 3]) {
                    return true;
                }
                i += 4;
                continue;
            } else if data[i + 2] == 0 && i + 4 < n && data[i + 3] == 1 {
                if predicate(data[i + 4]) {
                    return true;
                }
                i += 5;
                continue;
            }
        }
        i += 1;
    }
    false
}

/// Reads an unsigned LEB128 value from `data` starting at `pos`, returning `(value, bytes_read)`.
fn read_leb128(data: &[u8], pos: usize) -> Option<(usize, usize)> {
    let mut value: usize = 0;
    for i in 0..8 {
        let b = *data.get(pos + i)?;
        value |= ((b & 0x7F) as usize) << (i * 7);
        if (b & 0x80) == 0 {
            return Some((value, i + 1));
        }
    }
    None
}

/// Inspects an AV1 OBU bitstream for `OBU_SEQUENCE_HEADER` (1) or a `KEY_FRAME` header.
fn detect_av1_keyframe(data: &[u8]) -> bool {
    let mut pos = 0;
    while pos < data.len() {
        let hdr = data[pos];
        // Forbidden bit (MSB) must be 0 in valid AV1 OBUs.
        if (hdr & 0x80) != 0 {
            return false;
        }
        let obu_type = (hdr >> 3) & 0x0F;
        let has_ext = (hdr & 0x04) != 0;
        let has_size = (hdr & 0x02) != 0;
        pos += 1;
        if has_ext {
            pos += 1;
        }
        let payload_len = if has_size {
            match read_leb128(data, pos) {
                Some((len, consumed)) => {
                    pos += consumed;
                    Some(len)
                }
                None => return false,
            }
        } else {
            None
        };
        if obu_type == 1 {
            // OBU_SEQUENCE_HEADER always precedes a random-access keyframe.
            return true;
        }
        if matches!(obu_type, 3 | 6) {
            if let Some(&first) = data.get(pos) {
                // show_existing_frame == 0 (bit 7) and frame_type == KEY_FRAME (0, bits 6..5).
                if (first & 0xE0) == 0 {
                    return true;
                }
            }
        }
        match payload_len {
            Some(len) => match pos.checked_add(len) {
                Some(next) => pos = next,
                None => break,
            },
            None => break,
        }
    }
    false
}

/// Detects H.264 (IDR=5, SPS=7), HEVC (IDR_W_RADL=19, IDR_N_LP=20, VPS=32, SPS=33),
/// or AV1 (Sequence Header / KEY_FRAME OBU) keyframes.
pub fn detect_keyframe(data: &[u8], codec: VideoCodec) -> bool {
    match codec {
        VideoCodec::RawBgra => true,
        VideoCodec::H264 => any_annexb_nal_header(data, |h| {
            let nal_type = h & 0x1F;
            nal_type == 5 || nal_type == 7
        }),
        VideoCodec::Hevc => any_annexb_nal_header(data, |h| {
            let nal_type = (h >> 1) & 0x3F;
            matches!(nal_type, 19 | 20 | 32 | 33)
        }),
        VideoCodec::Av1 => detect_av1_keyframe(data),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvenc_h264_encodes_live_frames_with_keyframe() {
        let stats = Arc::new(GlobalEncoderStats::default());
        let mut enc = NvencEncoder::new(0, 640, 360, 60, VideoCodec::H264, Some(stats.clone()))
            .expect("NvencEncoder::new");

        let mut encoded_frames = Vec::new();
        for idx in 0..5u64 {
            let bgra = generate_test_frame_bgra(640, 360, idx, 0);
            let pkt = enc.encode_frame(&bgra).expect("encode_frame H264");
            assert!(!pkt.data.is_empty(), "frame {idx} must have encoded bytes");
            encoded_frames.push(pkt);
        }

        assert!(
            encoded_frames[0].is_keyframe,
            "first H.264 frame must contain SPS/IDR keyframe"
        );
        assert!(
            enc.using_nvenc(),
            "expected hardware h264_nvenc on RTX A5000 host"
        );
        let snap = stats.snapshot();
        assert_eq!(snap.frames_encoded, 5);
        assert!(snap.bytes_encoded > 0);
    }

    #[test]
    fn raw_bgra_passthrough_works() {
        let mut enc =
            NvencEncoder::new(0, 128, 128, 60, VideoCodec::RawBgra, None).expect("RawBgra encoder");
        let bgra = generate_test_frame_bgra(128, 128, 1, 0);
        let pkt = enc.encode_frame(&bgra).expect("passthrough");
        assert_eq!(pkt.data.len(), 128 * 128 * 4);
        assert!(pkt.is_keyframe);
    }

    #[test]
    fn vulkan_video_h264_encodes_live_frames() {
        let mut vk = match VulkanVideoEncoderWorker::new(0, 640, 360, 60, VideoCodec::H264) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("Skipping Vulkan Video encode test (no adapter): {e}");
                return;
            }
        };
        for idx in 0..3u64 {
            let bgra = generate_test_frame_bgra(640, 360, idx, 0);
            let t0 = Instant::now();
            let mut data = Vec::new();
            vk.encode_into(&bgra, FramePixelFormat::Bgra, idx == 0, false, &mut data)
                .expect("vulkan video encode");
            assert!(!data.is_empty(), "frame {idx} must be non-empty");
            if idx == 0 {
                assert!(
                    detect_keyframe(&data, VideoCodec::H264),
                    "first frame must be keyframe"
                );
            }
            eprintln!(
                "vk encode frame {idx}: {} bytes in {:?}",
                data.len(),
                t0.elapsed()
            );
        }
    }

    #[test]
    fn nvenc_to_vulkan_video_decode_zero_frame_delay() {
        let mut enc =
            NvencEncoder::new(0, 640, 360, 60, VideoCodec::H264, None).expect("NvencEncoder::new");

        let instance = VideoInstance::new(&VideoInstanceDescriptor::default()).unwrap();
        let adapter = match instance
            .iter_adapters()
            .unwrap()
            .find(|a| a.supports_decoding() && a.info().decode_capabilities.h264.is_some())
        {
            Some(a) => a,
            None => return,
        };
        let device = adapter
            .create_device(&VideoDeviceDescriptor::default())
            .unwrap();
        let (tx, rx) = mpsc::channel::<(u32, u32, usize)>();
        let mut dec = device
            .create_bytes_decoder_h264(
                gpu_video::parameters::DecoderParameters {
                    usage_flags: gpu_video::parameters::DecoderUsage::Streaming,
                    max_in_flight_submissions: 0,
                    ..Default::default()
                },
                move |out| {
                    let _ = tx.send((out.data.width, out.data.height, out.data.frame.len()));
                },
            )
            .expect("create_bytes_decoder_h264");

        for idx in 0..5u64 {
            let bgra = generate_test_frame_bgra(640, 360, idx, 0);
            let pkt = enc.encode_frame(&bgra).expect("encode_frame");
            let t0 = Instant::now();
            dec.process_event(gpu_video::DecoderEvent::DecodeChunk(
                gpu_video::EncodedInputChunk {
                    data: &pkt.data,
                    pts: Some(idx),
                },
            ))
            .expect("decode chunk");
            dec.process_event(gpu_video::DecoderEvent::SignalFrameEnd)
                .expect("signal frame end");
            let (w, h, len) = rx
                .recv_timeout(Duration::from_millis(200))
                .unwrap_or_else(|e| panic!("frame {idx} did not decode immediately: {e}"));
            assert_eq!((w, h), (640, 360));
            assert_eq!(len, 640 * 360 * 3 / 2);
            eprintln!(
                "nvenc->vk decode frame {idx}: encode={}us decode={:?}",
                pkt.encode_us,
                t0.elapsed()
            );
        }
    }

    #[test]
    fn nal_keyframe_detection_works() {
        let idr = [0u8, 0, 0, 1, 0x65, 0x88, 0x84];
        let sps = [0u8, 0, 0, 1, 0x67, 0x42, 0x00];
        let pslice = [0u8, 0, 0, 1, 0x41, 0x9A, 0x01];
        assert!(detect_keyframe(&idr, VideoCodec::H264));
        assert!(detect_keyframe(&sps, VideoCodec::H264));
        assert!(!detect_keyframe(&pslice, VideoCodec::H264));
    }

    #[test]
    fn rgba_and_bgra_to_nv12_match_single_and_pooled() {
        for &(w, h) in &[(64usize, 64usize), (640usize, 480usize)] {
            let bgra = generate_test_frame_bgra(w as u16, h as u16, 7, 1);
            let mut rgba = bgra.clone();
            for px in rgba.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
            let mut nv12_b = vec![0u8; w * h * 3 / 2];
            let mut nv12_r = vec![0u8; w * h * 3 / 2];
            bgra_to_nv12(&bgra, w, h, &mut nv12_b);
            rgba_to_nv12(&rgba, w, h, &mut nv12_r);
            assert_eq!(nv12_b, nv12_r, "NV12 mismatch at {w}x{h}");
        }
    }

    #[test]
    fn external_frame_slot_recycles_and_preserves_format() {
        let slot = ExternalFrameSlot::default();
        let buf = slot.acquire_buffer(16);
        let ptr = buf.as_ptr();
        slot.push_with_format(2, 2, FramePixelFormat::Rgba, buf);

        let (gen, w, h, fmt, arc) = slot
            .wait_for_frame_with_format(0, Duration::from_millis(50))
            .expect("frame present");
        assert_eq!((gen, w, h, fmt), (1, 2, 2, FramePixelFormat::Rgba));

        // Replace frame so `arc` becomes uniquely owned by consumer, then recycle it.
        slot.push(2, 2, vec![1u8; 16]);
        slot.recycle_arc(arc);
        let reused = slot.acquire_buffer(16);
        assert_eq!(reused.as_ptr(), ptr, "expected buffer allocation reuse");
    }

    #[test]
    fn av1_obu_keyframe_detection_and_bitrate_clamping() {
        // Temporal delimiter (type 2, size 0) followed by Sequence Header (type 1, size 2).
        let seq_hdr = [0x12u8, 0x00, 0x0A, 0x02, 0x00, 0x00];
        assert!(detect_keyframe(&seq_hdr, VideoCodec::Av1));
        // Frame OBU (type 6, size 1) with show_existing_frame=0, frame_type=KEY_FRAME (0x00).
        let key_frame = [0x32u8, 0x01, 0x00];
        assert!(detect_keyframe(&key_frame, VideoCodec::Av1));
        // Frame OBU (type 6, size 1) with show_existing_frame=0, frame_type=INTER_FRAME (1 -> 0x20).
        let inter_frame = [0x32u8, 0x01, 0x20];
        assert!(!detect_keyframe(&inter_frame, VideoCodec::Av1));
        // Forbidden bit set.
        assert!(!detect_keyframe(&[0x8Au8, 0x00], VideoCodec::Av1));

        let mut enc = NvencEncoder::new(0, 128, 128, 60, VideoCodec::RawBgra, None).unwrap();
        assert_eq!(enc.target_bitrate_kbps(), None);
        enc.set_target_bitrate_kbps(500);
        assert_eq!(enc.target_bitrate_kbps(), Some(MIN_BITRATE_KBPS));
        enc.set_target_bitrate_kbps(999_999);
        assert_eq!(enc.target_bitrate_kbps(), Some(MAX_BITRATE_KBPS));
    }

    #[test]
    fn codec_fallback_chain_orders_properly() {
        assert_eq!(
            codec_fallback_chain(VideoCodec::Av1),
            &[VideoCodec::Av1, VideoCodec::Hevc, VideoCodec::H264]
        );
        assert_eq!(
            codec_fallback_chain(VideoCodec::Hevc),
            &[VideoCodec::Hevc, VideoCodec::H264]
        );
        assert_eq!(codec_fallback_chain(VideoCodec::H264), &[VideoCodec::H264]);
        assert!(codec_fallback_chain(VideoCodec::RawBgra).is_empty());
    }

    #[test]
    fn resolved_gpu_target_overrides_drm_index_and_vendor() {
        let target = ResolvedGpuTarget {
            render_node: "/dev/dri/renderD129".into(),
            vendor_id: 0x1002,
            pci_bus: "0000:03:00.0".into(),
        };
        let (node, vendor, pci) = resolve_gpu_target(0, Some(target.clone()));
        assert_eq!(node, "/dev/dri/renderD129");
        assert_eq!(vendor, GpuVendor::Amd);
        assert_eq!(pci, "0000:03:00.0");

        let enc = NvencEncoder::new_with_target(
            0,
            Some(target),
            128,
            128,
            60,
            VideoCodec::RawBgra,
            None,
        )
        .expect("RawBgra with resolved target");
        assert_eq!(enc.render_node(), "/dev/dri/renderD129");
        assert_eq!(enc.gpu_vendor(), GpuVendor::Amd);
        assert_eq!(enc.pci_bus(), "0000:03:00.0");
        assert!(!enc.using_nvenc());
    }

    #[test]
    fn software_x264_fallback_activates_before_raw_bgra_and_sets_using_nvenc_false() {
        if !crate::vaapi_encoder::is_libx264_available() {
            return;
        }
        // Pass a nonexistent render node with AMD vendor and an out-of-range GPU index;
        // if Vulkan Video also happens to match adapter 0 on this host, still verify that
        // `using_nvenc` is strictly false for non-NVENC backends and `SoftwareX264` backend
        // directly reports `is_native_nvenc() == false`.
        let sw_backend = try_spawn_software_x264(320, 240, 30)
            .expect("libx264 software fallback must initialize");
        assert!(
            !sw_backend.is_native_nvenc(),
            "using_nvenc telemetry must be false for software libx264"
        );

        let stats = Arc::new(GlobalEncoderStats::default());
        let enc = NvencEncoder::new_with_target(
            99,
            Some(ResolvedGpuTarget {
                render_node: "/dev/dri/renderD_nonexistent_test".into(),
                vendor_id: 0x1002,
                pci_bus: "0000:fe:00.0".into(),
            }),
            320,
            240,
            30,
            VideoCodec::H264,
            Some(stats.clone()),
        )
        .expect("fallback encoder must succeed");
        assert_eq!(
            enc.codec(),
            VideoCodec::H264,
            "fallback must select H.264 (Vulkan Video or libx264) before dropping to RawBgra"
        );
        assert!(
            !enc.using_nvenc(),
            "using_nvenc must be false when NativeNvenc is not active"
        );
        assert_eq!(stats.snapshot().nvenc_encoders, 0);
    }
}
