//! Safe Rust bindings and stateful helpers backed by the formally verified Demantoid
//! `infinigpu-client-core` C-ABI library (`infinigpu/dm/infinigpu-client-core/src/ffi_exports.dm`).
//!
//! When built with the Demantoid compiler (`cfg(has_dm_core)`), all 29 hot-path kernels
//! execute inside the zero-runtime, `no_alloc`, `no_unwind` verified `libigpu_client_core.a`
//! archive compiled by `build.rs`. When `dm` is unavailable on a build machine, identical
//! pure-Rust fallbacks preserve full compatibility so builds remain green.

#![allow(dead_code)]

use infinigpu_proto::VideoCodec;

/// Expected ABI version exported by `igpu_client_abi_version` (`0x0001_0000`).
pub const EXPECTED_ABI_VERSION: u32 = 0x0001_0000;

/// Maximum valid decoded video width (`7680`, 8K UHD).
pub const MAX_VIDEO_WIDTH: u16 = 7680;
/// Maximum valid decoded video height (`4320`, 8K UHD).
pub const MAX_VIDEO_HEIGHT: u16 = 4320;
/// Maximum tracked RFC 3550 jitter in microseconds (`1s`).
pub const MAX_JITTER_US: u64 = 1_000_000;
/// Maximum EWMA RTT cap in microseconds (`10s`).
pub const MAX_EWMA_RTT_US: u64 = 10_000_000;
/// Maximum EWMA encode time cap in microseconds (`1s`).
pub const MAX_EWMA_ENCODE_US: u64 = 1_000_000;
/// Initial reconnect backoff in milliseconds.
pub const INITIAL_RECONNECT_BACKOFF_MS: u64 = 250;
/// Maximum reconnect backoff in milliseconds.
pub const MAX_RECONNECT_BACKOFF_MS: u64 = 5_000;
/// Maximum queued incoming `usbredir` bytes per USB slot (`8 MiB`).
pub const MAX_USB_READ_QUEUE_BYTES: u64 = 8 * 1024 * 1024;
/// Maximum cursor dimension in pixels (`256x256`).
pub const MAX_CURSOR_DIM: u16 = 256;
/// File transfer chunk size (`64 KiB`).
pub const FILE_CHUNK_SIZE: u64 = 64 * 1024;
/// Maximum shared directory file count (`500`).
pub const MAX_SHARE_FILES: u64 = 500;
/// Maximum shared directory byte budget (`512 MiB`).
pub const MAX_SHARE_TOTAL_BYTES: u64 = 512 * 1024 * 1024;
/// Minimum interval between file upload progress emissions (`100 ms`).
pub const FILE_PROGRESS_THROTTLE_MS: u64 = 100;

/// Hardware decode mode passed to `select_decoder_backend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DmHwDecMode {
    /// Default 0-frame delay OpenH264 software path for H.264 (`INFINIGPU_HWDEC=0`).
    Off = 0,
    /// Auto-select native/ffmpeg HW with OpenH264 fallback (`INFINIGPU_HWDEC=auto`).
    Auto = 1,
    /// Force hardware decoding first (`INFINIGPU_HWDEC=1`).
    Force = 2,
}

/// Decoder backend selected by the verified decoder policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DmDecoderBackend {
    None = 0,
    OpenH264 = 1,
    NativeHw = 2,
    FfmpegHw = 3,
    FfmpegSw = 4,
    RawBgra = 5,
}

impl DmDecoderBackend {
    #[inline]
    fn from_raw(code: u8) -> Self {
        match code {
            1 => Self::OpenH264,
            2 => Self::NativeHw,
            3 => Self::FfmpegHw,
            4 => Self::FfmpegSw,
            5 => Self::RawBgra,
            _ => Self::None,
        }
    }
}

#[inline]
fn codec_to_wire_id(codec: VideoCodec) -> u8 {
    match codec {
        VideoCodec::H264 => 0,
        VideoCodec::Hevc => 1,
        VideoCodec::RawBgra => 2,
        VideoCodec::Av1 => 3,
    }
}

#[cfg(has_dm_core)]
mod ffi {
    extern "C" {
        pub(super) fn igpu_client_abi_version() -> u32;
        pub(super) fn igpu_client_is_valid_video_dims(width: u16, height: u16) -> u8;
        pub(super) fn igpu_client_raw_bgra_bytes(width: u16, height: u16) -> u64;
        pub(super) fn igpu_client_select_decoder_backend(
            codec: u8,
            hwdec_mode: u8,
            native_hw_ok: u8,
            ffmpeg_hw_ok: u8,
            ffmpeg_sw_ok: u8,
            openh264_ok: u8,
        ) -> u8;
        pub(super) fn igpu_client_jitter_ewma_step(prev_jitter_us: u64, delta_us: u64) -> u64;
        pub(super) fn igpu_client_nv12_full_bt709_bgra(y: u8, u: u8, v: u8) -> u32;
        pub(super) fn igpu_client_has_valid_annex_b(ptr: *const u8, len: u64) -> u8;

        pub(super) fn igpu_client_ewma_u64(
            prev: u64,
            sample: u64,
            cap: u64,
            has_prev: u8,
        ) -> u64;
        pub(super) fn igpu_client_next_backoff_ms(cur_ms: u64) -> u64;
        pub(super) fn igpu_client_compute_fps_x10(frames: u64, elapsed_ms: u64) -> u64;
        pub(super) fn igpu_client_compute_bitrate_kbps(total_bytes: u64, elapsed_ms: u64) -> u64;

        pub(super) fn igpu_client_clamp_even_width(w: u32) -> u32;
        pub(super) fn igpu_client_clamp_even_height(h: u32) -> u32;
        pub(super) fn igpu_client_normalize_coord(
            px: i32,
            viewport_dim: u32,
            stream_dim: u16,
        ) -> u64;
        pub(super) fn igpu_client_clamp_mouse_delta(v: i32) -> i32;
        pub(super) fn igpu_client_clamp_wheel_delta(d: i16) -> i16;
        pub(super) fn igpu_client_clamp_stylus_pressure_q15(p: i32) -> i32;
        pub(super) fn igpu_client_clamp_stylus_tilt_q15(t: i32) -> i32;
        pub(super) fn igpu_client_adaptive_mouse_interval_us(
            x: i32,
            y: i32,
            absolute: u8,
            has_last_abs: u8,
            last_x: i32,
            last_y: i32,
        ) -> u64;
        pub(super) fn igpu_client_clamp_monitor_id(requested_id: u8, monitor_count: u8) -> u8;

        pub(super) fn igpu_client_audio_align_down(samples: u64, channels: u64) -> u64;
        pub(super) fn igpu_client_audio_ms_to_samples(
            sample_rate: u32,
            channels: u8,
            ms: u64,
        ) -> u64;
        pub(super) fn igpu_client_validate_cursor(
            width: u16,
            height: u16,
            hot_x: u16,
            hot_y: u16,
            rgba_len: u64,
            out_hot_x: *mut u16,
            out_hot_y: *mut u16,
        ) -> u8;
        pub(super) fn igpu_client_file_next_chunk_len(bytes_sent: u64, total_bytes: u64) -> u64;
        pub(super) fn igpu_client_file_progress_pct(bytes_sent: u64, total_bytes: u64) -> u64;
        pub(super) fn igpu_client_file_share_budget_ok(file_count: u64, total_bytes: u64) -> u8;
        pub(super) fn igpu_client_file_should_emit_progress(
            elapsed_ms: u64,
            new_pct: u64,
            last_pct: u64,
            bytes_sent: u64,
            total_bytes: u64,
        ) -> u8;
        pub(super) fn igpu_client_file_rel_path_safe(ptr: *const u8, len: u64) -> u8;
        pub(super) fn igpu_client_usb_rx_can_enqueue(queued: u64, incoming: u64) -> u8;
    }
}

/// Returns `true` when this binary is linked against the verified Demantoid C-ABI archive.
#[must_use]
#[inline]
pub const fn is_active() -> bool {
    cfg!(has_dm_core)
}

/// Returns the ABI version (`0x0001_0000`) reported by the linked Demantoid core (or fallback).
#[must_use]
#[inline]
pub fn abi_version() -> u32 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: `igpu_client_abi_version` is a pure `no_alloc`/`no_unwind` C-ABI function with no pointer args.
        unsafe { ffi::igpu_client_abi_version() }
    }
    #[cfg(not(has_dm_core))]
    {
        EXPECTED_ABI_VERSION
    }
}

/// Checks whether `(width, height)` is within verified decoded video bounds (`1..=7680` x `1..=4320`).
#[must_use]
#[inline]
pub fn is_valid_video_dims(width: u16, height: u16) -> bool {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_is_valid_video_dims(width, height) != 0 }
    }
    #[cfg(not(has_dm_core))]
    {
        width >= 1 && width <= MAX_VIDEO_WIDTH && height >= 1 && height <= MAX_VIDEO_HEIGHT
    }
}

/// Returns the exact expected BGRA byte size (`width * height * 4`), or `0` for invalid dimensions.
#[must_use]
#[inline]
pub fn raw_bgra_bytes(width: u16, height: u16) -> u64 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_raw_bgra_bytes(width, height) }
    }
    #[cfg(not(has_dm_core))]
    {
        if is_valid_video_dims(width, height) {
            (width as u64) * (height as u64) * 4
        } else {
            0
        }
    }
}

/// Selects the decoder backend according to the verified codec + `INFINIGPU_HWDEC` policy.
#[must_use]
#[inline]
pub fn select_decoder_backend(
    codec: VideoCodec,
    hwdec_mode: DmHwDecMode,
    native_hw_ok: bool,
    ffmpeg_hw_ok: bool,
    ffmpeg_sw_ok: bool,
    openh264_ok: bool,
) -> DmDecoderBackend {
    let codec_id = codec_to_wire_id(codec);
    let mode_id = hwdec_mode as u8;
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        let raw = unsafe {
            ffi::igpu_client_select_decoder_backend(
                codec_id,
                mode_id,
                u8::from(native_hw_ok),
                u8::from(ffmpeg_hw_ok),
                u8::from(ffmpeg_sw_ok),
                u8::from(openh264_ok),
            )
        };
        DmDecoderBackend::from_raw(raw)
    }
    #[cfg(not(has_dm_core))]
    {
        let raw = match codec_id {
            2 => 5,
            0 if mode_id == 0 => {
                if openh264_ok {
                    1
                } else if ffmpeg_sw_ok {
                    4
                } else {
                    0
                }
            }
            0 => {
                if native_hw_ok {
                    2
                } else if ffmpeg_hw_ok {
                    3
                } else if openh264_ok {
                    1
                } else if ffmpeg_sw_ok {
                    4
                } else {
                    0
                }
            }
            _ => {
                if mode_id != 0 && ffmpeg_hw_ok {
                    3
                } else if ffmpeg_sw_ok {
                    4
                } else {
                    0
                }
            }
        };
        DmDecoderBackend::from_raw(raw)
    }
}

/// Advances the RFC 3550-style integer EWMA jitter estimator (`J' = J + (|D| - J) / 16`).
#[must_use]
#[inline]
pub fn jitter_ewma_step(prev_jitter_us: u64, delta_us: u64) -> u64 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_jitter_ewma_step(prev_jitter_us, delta_us) }
    }
    #[cfg(not(has_dm_core))]
    {
        let prev = prev_jitter_us.min(MAX_JITTER_US);
        let capped_d = delta_us.min(MAX_JITTER_US);
        if capped_d >= prev {
            (prev + (capped_d - prev) / 16).min(MAX_JITTER_US)
        } else {
            prev - (prev - capped_d) / 16
        }
    }
}

/// Converts a single full-range BT.709 NV12 pixel `(y, u, v)` into packed opaque BGRA8 `0xFF_RR_GG_BB`.
#[must_use]
#[inline]
pub fn nv12_full_bt709_bgra(y: u8, u: u8, v: u8) -> u32 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_nv12_full_bt709_bgra(y, u, v) }
    }
    #[cfg(not(has_dm_core))]
    {
        let yi = i32::from(y);
        let ui = i32::from(u) - 128;
        let vi = i32::from(v) - 128;
        let b = (yi + ((475 * ui + 128) >> 8)).clamp(0, 255) as u32;
        let g = (yi + ((-48 * ui - 120 * vi + 128) >> 8)).clamp(0, 255) as u32;
        let r = (yi + ((403 * vi + 128) >> 8)).clamp(0, 255) as u32;
        0xFF00_0000 | (r << 16) | (g << 8) | b
    }
}

/// Validates that `data` contains an H.264/HEVC Annex-B start code followed by at least 1 NAL byte.
#[must_use]
#[inline]
pub fn has_valid_annex_b(data: &[u8]) -> bool {
    if data.len() < 4 {
        return false;
    }
    #[cfg(has_dm_core)]
    {
        // SAFETY: `data.as_ptr()` is valid for reads of `data.len()` bytes; the Demantoid C-ABI
        // function only performs bounded reads in `[0, min(len, 65536))` and never mutates or unwinds.
        unsafe { ffi::igpu_client_has_valid_annex_b(data.as_ptr(), data.len() as u64) != 0 }
    }
    #[cfg(not(has_dm_core))]
    {
        if data.len() >= 5 && data[0..4] == [0x00, 0x00, 0x00, 0x01] {
            return true;
        }
        if data[0..3] == [0x00, 0x00, 0x01] {
            return true;
        }
        let scan_max = data.len().min(65_536);
        let mut i = 0;
        while i + 4 <= scan_max {
            if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                return true;
            }
            if i + 5 <= scan_max
                && data[i] == 0
                && data[i + 1] == 0
                && data[i + 2] == 0
                && data[i + 3] == 1
            {
                return true;
            }
            i += 1;
        }
        false
    }
}

/// Overflow-safe 7/8 + 1/8 integer EWMA update clamped to `[0, cap]`.
#[must_use]
#[inline]
pub fn ewma_u64(prev: u64, sample: u64, cap: u64, has_prev: bool) -> u64 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_ewma_u64(prev, sample, cap, u8::from(has_prev)) }
    }
    #[cfg(not(has_dm_core))]
    {
        let eff_cap = cap.clamp(1, MAX_EWMA_RTT_US);
        let eff_prev = prev.min(eff_cap);
        let clamped = sample.min(eff_cap);
        if !has_prev {
            clamped
        } else {
            (eff_prev * 7 + clamped) / 8
        }
    }
}

/// Computes the next exponential reconnect backoff in `[250, 5000]` ms.
#[must_use]
#[inline]
pub fn next_backoff_ms(cur_ms: u64) -> u64 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_next_backoff_ms(cur_ms) }
    }
    #[cfg(not(has_dm_core))]
    {
        let clamped = cur_ms.clamp(INITIAL_RECONNECT_BACKOFF_MS, MAX_RECONNECT_BACKOFF_MS);
        (clamped * 2).min(MAX_RECONNECT_BACKOFF_MS)
    }
}

/// Zero-division-safe FPS * 10 calculation capped at `10_000` (1000.0 fps).
#[must_use]
#[inline]
pub fn compute_fps_x10(frames: u64, elapsed_ms: u64) -> u64 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_compute_fps_x10(frames, elapsed_ms) }
    }
    #[cfg(not(has_dm_core))]
    {
        if elapsed_ms == 0 || frames == 0 {
            return 0;
        }
        let f = frames.min(1_000_000);
        ((f * 10_000) / elapsed_ms).min(10_000)
    }
}

/// Zero-division-safe measured stream bitrate in kbps capped at `1_000_000`.
#[must_use]
#[inline]
pub fn compute_bitrate_kbps(total_bytes: u64, elapsed_ms: u64) -> u64 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_compute_bitrate_kbps(total_bytes, elapsed_ms) }
    }
    #[cfg(not(has_dm_core))]
    {
        if elapsed_ms == 0 || total_bytes == 0 {
            return 0;
        }
        let b = total_bytes.min(1_000_000_000_000);
        ((b * 8) / elapsed_ms).min(1_000_000)
    }
}

/// Clamps requested display width to `[640, 3840]` and rounds down to an even integer.
#[must_use]
#[inline]
pub fn clamp_even_width(w: u32) -> u16 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`); postcondition guarantees `<= 3840`.
        unsafe { ffi::igpu_client_clamp_even_width(w) as u16 }
    }
    #[cfg(not(has_dm_core))]
    {
        (w.clamp(640, 3840) & !1) as u16
    }
}

/// Clamps requested display height to `[480, 2160]` and rounds down to an even integer.
#[must_use]
#[inline]
pub fn clamp_even_height(h: u32) -> u16 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`); postcondition guarantees `<= 2160`.
        unsafe { ffi::igpu_client_clamp_even_height(h) as u16 }
    }
    #[cfg(not(has_dm_core))]
    {
        (h.clamp(480, 2160) & !1) as u16
    }
}

/// Maps viewport pixel `px` into stream pixel `[0, stream_dim)` with zero division-by-zero.
#[must_use]
#[inline]
pub fn normalize_coord(px: i32, viewport_dim: u32, stream_dim: u16) -> u64 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_normalize_coord(px, viewport_dim, stream_dim) }
    }
    #[cfg(not(has_dm_core))]
    {
        if viewport_dim == 0 || stream_dim == 0 || px <= 0 {
            return 0;
        }
        let vp = viewport_dim.min(16_384) as u64;
        let sd = stream_dim.min(MAX_VIDEO_WIDTH) as u64;
        let px_u64 = px as u64;
        if px_u64 >= vp {
            return sd - 1;
        }
        ((px_u64 * sd) / vp).min(sd - 1)
    }
}

/// Clamps coalesced mouse delta to `[-32767, 32767]`.
#[must_use]
#[inline]
pub fn clamp_mouse_delta(v: i32) -> i32 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_clamp_mouse_delta(v) }
    }
    #[cfg(not(has_dm_core))]
    {
        v.clamp(-32_767, 32_767)
    }
}

/// Clamps wheel delta to `[-1200, 1200]`.
#[must_use]
#[inline]
pub fn clamp_wheel_delta(d: i16) -> i16 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_clamp_wheel_delta(d) }
    }
    #[cfg(not(has_dm_core))]
    {
        d.clamp(-1_200, 1_200)
    }
}

/// Clamps stylus Q15 pressure to `[0, 32767]`.
#[must_use]
#[inline]
pub fn clamp_stylus_pressure_q15(p: i32) -> i32 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_clamp_stylus_pressure_q15(p) }
    }
    #[cfg(not(has_dm_core))]
    {
        p.clamp(0, 32_767)
    }
}

/// Clamps stylus Q15 tilt to `[-32767, 32767]`.
#[must_use]
#[inline]
pub fn clamp_stylus_tilt_q15(t: i32) -> i32 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_clamp_stylus_tilt_q15(t) }
    }
    #[cfg(not(has_dm_core))]
    {
        t.clamp(-32_767, 32_767)
    }
}

/// Returns adaptive mouse send cadence in microseconds (`1000` us for gaming/relative/normal motion,
/// `2000` us for fine micro-adjustments).
#[must_use]
#[inline]
pub fn adaptive_mouse_interval_us(
    x: i32,
    y: i32,
    absolute: bool,
    last_abs: Option<(i32, i32)>,
) -> u64 {
    let (has_last_abs, last_x, last_y) = match last_abs {
        Some((lx, ly)) => (1u8, lx, ly),
        None => (0u8, 0, 0),
    };
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe {
            ffi::igpu_client_adaptive_mouse_interval_us(
                x,
                y,
                u8::from(absolute),
                has_last_abs,
                last_x,
                last_y,
            )
        }
    }
    #[cfg(not(has_dm_core))]
    {
        if !absolute || has_last_abs == 0 {
            return 1_000;
        }
        let dx = (clamp_mouse_delta(x) - clamp_mouse_delta(last_x)).abs();
        let dy = (clamp_mouse_delta(y) - clamp_mouse_delta(last_y)).abs();
        if dx + dy >= 4 {
            1_000
        } else {
            2_000
        }
    }
}

/// Clamps requested monitor ID into `[0, monitor_count.clamp(1, 8))`.
#[must_use]
#[inline]
pub fn clamp_monitor_id(requested_id: u8, monitor_count: u8) -> u8 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_clamp_monitor_id(requested_id, monitor_count) }
    }
    #[cfg(not(has_dm_core))]
    {
        let mc = monitor_count.clamp(1, 8);
        if requested_id < mc {
            requested_id
        } else {
            0
        }
    }
}

/// Rounds `samples` down to the nearest multiple of `channels` (preserving L/R stereo alignment).
#[must_use]
#[inline]
pub fn audio_align_down(samples: usize, channels: usize) -> usize {
    let ch = channels.max(1);
    if ch <= 8 {
        #[cfg(has_dm_core)]
        {
            // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`); result `<= samples`.
            return unsafe { ffi::igpu_client_audio_align_down(samples as u64, ch as u64) as usize };
        }
    }
    (samples / ch) * ch
}

/// Converts a millisecond playout duration into a channel-aligned sample count.
#[must_use]
#[inline]
pub fn audio_ms_to_samples(sample_rate: u32, channels: u16, ms: u64) -> usize {
    let sr = sample_rate.max(8_000);
    let ch = channels.max(1);
    if sr <= 192_000 && ch <= 8 && ms <= 1_000 {
        #[cfg(has_dm_core)]
        {
            // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
            let raw = unsafe { ffi::igpu_client_audio_ms_to_samples(sr, ch as u8, ms) as usize };
            return raw.max(ch as usize);
        }
    }
    (((sr as usize) * (ms as usize)) / 1000).max(1) * (ch as usize)
}

/// Validates a cursor RGBA surface (`1..=256` x `1..=256`, exact `w * h * 4` length) and returns
/// clamped `(hotspot_x, hotspot_y)` on success.
#[must_use]
#[inline]
pub fn validate_cursor(
    width: u16,
    height: u16,
    hot_x: u16,
    hot_y: u16,
    rgba_len: usize,
) -> Option<(u16, u16)> {
    if width == 0 || height == 0 {
        return None;
    }
    #[cfg(has_dm_core)]
    {
        let mut out_hx: u16 = 0;
        let mut out_hy: u16 = 0;
        // SAFETY: `out_hx` and `out_hy` are valid, aligned, non-null stack pointers for `u16` writes;
        // `igpu_client_validate_cursor` is `no_alloc` and `no_unwind`.
        let ok = unsafe {
            ffi::igpu_client_validate_cursor(
                width,
                height,
                hot_x,
                hot_y,
                rgba_len as u64,
                &mut out_hx,
                &mut out_hy,
            )
        };
        if ok != 0 {
            Some((out_hx, out_hy))
        } else {
            None
        }
    }
    #[cfg(not(has_dm_core))]
    {
        if width == 0 || height == 0 || width > MAX_CURSOR_DIM || height > MAX_CURSOR_DIM {
            return None;
        }
        let expected = (width as usize) * (height as usize) * 4;
        if rgba_len != expected {
            return None;
        }
        Some((hot_x.min(width - 1), hot_y.min(height - 1)))
    }
}

/// Computes the next file-transfer chunk size (`<= 64 KiB`).
#[must_use]
#[inline]
pub fn file_next_chunk_len(bytes_sent: u64, total_bytes: u64) -> u64 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_file_next_chunk_len(bytes_sent, total_bytes) }
    }
    #[cfg(not(has_dm_core))]
    {
        total_bytes.saturating_sub(bytes_sent).min(FILE_CHUNK_SIZE)
    }
}

/// Computes integer upload progress percentage in `[0, 100]` without division-by-zero.
#[must_use]
#[inline]
pub fn file_progress_pct(bytes_sent: u64, total_bytes: u64) -> u64 {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_file_progress_pct(bytes_sent, total_bytes) }
    }
    #[cfg(not(has_dm_core))]
    {
        if total_bytes == 0 || bytes_sent >= total_bytes {
            return 100;
        }
        (bytes_sent.min(100_000_000_000).saturating_mul(100) / total_bytes).min(100)
    }
}

/// Checks whether `(file_count, total_bytes)` fits within the shared directory budget (`500` files / `512 MiB`).
#[must_use]
#[inline]
pub fn file_share_budget_ok(file_count: u64, total_bytes: u64) -> bool {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_file_share_budget_ok(file_count, total_bytes) != 0 }
    }
    #[cfg(not(has_dm_core))]
    {
        file_count <= MAX_SHARE_FILES && total_bytes <= MAX_SHARE_TOTAL_BYTES
    }
}

/// Determines whether a throttled upload progress update should be emitted.
#[must_use]
#[inline]
pub fn file_should_emit_progress(
    elapsed_ms: u64,
    new_pct: u64,
    last_pct: u64,
    bytes_sent: u64,
    total_bytes: u64,
) -> bool {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe {
            ffi::igpu_client_file_should_emit_progress(
                elapsed_ms,
                new_pct,
                last_pct,
                bytes_sent,
                total_bytes,
            ) != 0
        }
    }
    #[cfg(not(has_dm_core))]
    {
        elapsed_ms >= FILE_PROGRESS_THROTTLE_MS || new_pct > last_pct || bytes_sent >= total_bytes
    }
}

/// Validates a relative upload path against absolute prefixes, NUL/control bytes, backslashes,
/// drive colons, and `..` traversal segments.
#[must_use]
#[inline]
pub fn file_rel_path_safe(rel_path: &str) -> bool {
    let bytes = rel_path.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    #[cfg(has_dm_core)]
    {
        // SAFETY: `bytes.as_ptr()` is valid for reads of `bytes.len()` bytes; the Demantoid C-ABI
        // function performs bounded read-only byte inspection and never mutates or unwinds.
        unsafe { ffi::igpu_client_file_rel_path_safe(bytes.as_ptr(), bytes.len() as u64) != 0 }
    }
    #[cfg(not(has_dm_core))]
    {
        if bytes.len() > 4096 || bytes[0] == b'/' {
            return false;
        }
        if bytes.iter().any(|&b| b < 0x20 || b == b'\\' || b == b':') {
            return false;
        }
        !rel_path.split('/').any(|seg| seg == "..")
    }
}

/// Checks whether `incoming` bytes can be appended to a USB RX queue holding `queued` bytes
/// without exceeding the lossless 8 MiB framing cap.
#[must_use]
#[inline]
pub fn usb_rx_can_enqueue(queued: u64, incoming: u64) -> bool {
    #[cfg(has_dm_core)]
    {
        // SAFETY: Pure scalar C-ABI function (`no_alloc`, `no_unwind`).
        unsafe { ffi::igpu_client_usb_rx_can_enqueue(queued, incoming) != 0 }
    }
    #[cfg(not(has_dm_core))]
    {
        queued <= MAX_USB_READ_QUEUE_BYTES && incoming <= MAX_USB_READ_QUEUE_BYTES - queued
    }
}

/// Packet disposition returned by [`VideoJitterPacer::on_packet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacerAction {
    /// Decode and present this frame.
    Decode,
    /// Drop stale non-keyframe while queue is backlogged.
    DropStale,
    /// Drop non-keyframe while waiting for an IDR keyframe after reset/error/dimension change.
    DropWaitIdr,
    /// Drop malformed packet (invalid dimensions).
    DropInvalid,
}

/// Verified jitter-tracking and IDR keyframe-recovery controller powered by `dm_core`.
#[derive(Debug, Clone)]
pub struct VideoJitterPacer {
    last_ts_us: Option<u64>,
    last_interval_us: u64,
    jitter_us: u64,
    last_dims: (u16, u16),
    consecutive_decode_errs: u32,
    waiting_for_idr: bool,
    dropped_stale: u64,
    dropped_wait_idr: u64,
    decoded_frames: u64,
}

impl Default for VideoJitterPacer {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoJitterPacer {
    /// Creates a new pacer initialized in clean startup state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_ts_us: None,
            last_interval_us: 0,
            jitter_us: 0,
            last_dims: (0, 0),
            consecutive_decode_errs: 0,
            waiting_for_idr: false,
            dropped_stale: 0,
            dropped_wait_idr: 0,
            decoded_frames: 0,
        }
    }

    /// Resets pacing & recovery state on stream reconnect.
    pub fn reset(&mut self) {
        self.last_ts_us = None;
        self.last_interval_us = 0;
        self.jitter_us = 0;
        self.last_dims = (0, 0);
        self.consecutive_decode_errs = 0;
        self.waiting_for_idr = false;
    }

    /// Evaluates an incoming frame packet against verified dimension, jitter, and IDR invariants.
    ///
    /// For compressed inter-frame codecs (`H264`, `Hevc`, `Av1`), this NEVER returns
    /// `PacerAction::DropStale` on `queue_depth >= 2` because skipping a compressed P-frame
    /// corrupts the decoder's reference DPB for all subsequent frames until the next IDR.
    /// Stale-frame dropping is only applied to intra-only `RawBgra` frames; compressed codecs
    /// decode every packet in-order on the dedicated decoder thread and drop only at the
    /// decoded BGRA presentation slot.
    #[must_use]
    pub fn on_packet_for_codec(
        &mut self,
        codec: VideoCodec,
        width: u16,
        height: u16,
        timestamp_us: u64,
        is_keyframe: bool,
        queue_depth: u32,
    ) -> PacerAction {
        let effective_depth = if codec == VideoCodec::RawBgra {
            queue_depth
        } else {
            0
        };
        self.on_packet(width, height, timestamp_us, is_keyframe, effective_depth)
    }

    /// Evaluates an incoming frame packet against verified dimension, jitter, and IDR invariants.
    #[must_use]
    pub fn on_packet(
        &mut self,
        width: u16,
        height: u16,
        timestamp_us: u64,
        is_keyframe: bool,
        queue_depth: u32,
    ) -> PacerAction {
        if !is_valid_video_dims(width, height) {
            return PacerAction::DropInvalid;
        }
        if let Some(prev_ts) = self.last_ts_us {
            let interval = timestamp_us.saturating_sub(prev_ts);
            if self.last_interval_us > 0 {
                let delta = interval.abs_diff(self.last_interval_us);
                self.jitter_us = jitter_ewma_step(self.jitter_us, delta);
            }
            self.last_interval_us = interval;
        }
        self.last_ts_us = Some(timestamp_us);

        if self.last_dims != (0, 0) && self.last_dims != (width, height) && !is_keyframe {
            self.waiting_for_idr = true;
        }

        if is_keyframe {
            self.waiting_for_idr = false;
            self.consecutive_decode_errs = 0;
            self.last_dims = (width, height);
            self.decoded_frames = self.decoded_frames.saturating_add(1);
            return PacerAction::Decode;
        }

        if self.waiting_for_idr {
            self.dropped_wait_idr = self.dropped_wait_idr.saturating_add(1);
            return PacerAction::DropWaitIdr;
        }

        if queue_depth >= 2 {
            self.dropped_stale = self.dropped_stale.saturating_add(1);
            return PacerAction::DropStale;
        }

        self.last_dims = (width, height);
        self.decoded_frames = self.decoded_frames.saturating_add(1);
        PacerAction::Decode
    }

    /// Records a decode error; triggers IDR recovery after 15 consecutive decode failures.
    pub fn record_decode_error(&mut self) -> bool {
        self.consecutive_decode_errs = self.consecutive_decode_errs.saturating_add(1).min(64);
        if self.consecutive_decode_errs >= 15 {
            self.waiting_for_idr = true;
            true
        } else {
            false
        }
    }

    /// Returns current RFC 3550-style EWMA jitter in microseconds.
    #[must_use]
    pub const fn jitter_us(&self) -> u64 {
        self.jitter_us
    }

    /// Returns `true` while waiting for an IDR keyframe to recover decode state.
    #[must_use]
    pub const fn is_waiting_for_idr(&self) -> bool {
        self.waiting_for_idr
    }
}

/// Verified client telemetry & EWMA tracker powered by `dm_core`.
#[derive(Debug, Clone)]
pub struct ClientTelemetryTracker {
    encode_ewma_us: u64,
    has_encode: bool,
    rtt_ewma_us: u64,
    has_rtt: bool,
    backoff_ms: u64,
}

impl Default for ClientTelemetryTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ClientTelemetryTracker {
    /// Creates a new telemetry tracker with initial backoff (`250 ms`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            encode_ewma_us: 0,
            has_encode: false,
            rtt_ewma_us: 0,
            has_rtt: false,
            backoff_ms: INITIAL_RECONNECT_BACKOFF_MS,
        }
    }

    /// Updates encode latency EWMA via `dm_core::ewma_u64`.
    pub fn record_encode_us(&mut self, encode_us: u32) -> u64 {
        self.encode_ewma_us = ewma_u64(
            self.encode_ewma_us,
            u64::from(encode_us),
            MAX_EWMA_ENCODE_US,
            self.has_encode,
        );
        self.has_encode = true;
        self.encode_ewma_us
    }

    /// Updates RTT EWMA via `dm_core::ewma_u64`.
    pub fn record_rtt_us(&mut self, rtt_us: u64) -> u64 {
        self.rtt_ewma_us = ewma_u64(self.rtt_ewma_us, rtt_us, MAX_EWMA_RTT_US, self.has_rtt);
        self.has_rtt = true;
        self.rtt_ewma_us
    }

    /// Resets reconnect backoff after a successful connection.
    pub fn reset_backoff(&mut self) {
        self.backoff_ms = INITIAL_RECONNECT_BACKOFF_MS;
    }

    /// Returns the current backoff delay and advances it via `dm_core::next_backoff_ms`.
    pub fn take_and_advance_backoff_ms(&mut self) -> u64 {
        let cur = self.backoff_ms;
        self.backoff_ms = next_backoff_ms(cur);
        cur
    }

    /// Current EWMA encode latency in microseconds.
    #[must_use]
    pub const fn encode_ewma_us(&self) -> u64 {
        self.encode_ewma_us
    }

    /// Current EWMA RTT in microseconds.
    #[must_use]
    pub const fn rtt_ewma_us(&self) -> u64 {
        self.rtt_ewma_us
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dm_core_c_abi_is_active_and_exports_valid_version() {
        assert!(
            is_active(),
            "expected cfg(has_dm_core) to be active when built with Demantoid compiler"
        );
        assert_eq!(abi_version(), EXPECTED_ABI_VERSION);
    }

    #[test]
    fn video_policy_and_annex_b_round_trip_through_dm_core() {
        assert!(is_valid_video_dims(1920, 1080));
        assert!(is_valid_video_dims(7680, 4320));
        assert!(!is_valid_video_dims(0, 1080));
        assert!(!is_valid_video_dims(7681, 4320));
        assert_eq!(raw_bgra_bytes(1920, 1080), 1920 * 1080 * 4);
        assert_eq!(raw_bgra_bytes(0, 1080), 0);

        // OpenH264 0-frame delay default when HWDEC=Off; native HW when Force.
        assert_eq!(
            select_decoder_backend(VideoCodec::H264, DmHwDecMode::Off, true, true, true, true),
            DmDecoderBackend::OpenH264
        );
        assert_eq!(
            select_decoder_backend(VideoCodec::H264, DmHwDecMode::Force, true, true, true, true),
            DmDecoderBackend::NativeHw
        );
        assert_eq!(
            select_decoder_backend(VideoCodec::H264, DmHwDecMode::Force, false, true, true, true),
            DmDecoderBackend::FfmpegHw
        );
        assert_eq!(
            select_decoder_backend(VideoCodec::RawBgra, DmHwDecMode::Off, false, false, false, false),
            DmDecoderBackend::RawBgra
        );
        assert_eq!(
            select_decoder_backend(VideoCodec::Hevc, DmHwDecMode::Auto, false, true, true, false),
            DmDecoderBackend::FfmpegHw
        );

        assert!(has_valid_annex_b(&[0, 0, 0, 1, 0x67, 0x42]));
        assert!(has_valid_annex_b(&[0, 0, 1, 0x65]));
        assert!(has_valid_annex_b(&[0xFF, 0xAA, 0, 0, 0, 1, 0x65]));
        assert!(!has_valid_annex_b(&[0, 0, 0, 1]));
        assert!(!has_valid_annex_b(&[0xDE, 0xAD, 0xBE, 0xEF]));
        assert!(!has_valid_annex_b(&[]));

        // Pure white BT.709 full-range NV12 -> 0xFFFF_FFFF; pure black -> 0xFF00_0000.
        assert_eq!(nv12_full_bt709_bgra(255, 128, 128), 0xFFFF_FFFF);
        assert_eq!(nv12_full_bt709_bgra(0, 128, 128), 0xFF00_0000);
        assert_eq!(jitter_ewma_step(0, 1600), 100);
    }

    #[test]
    fn telemetry_input_audio_cursor_file_usb_all_call_dm_core() {
        // Telemetry / ABR / Backoff
        assert_eq!(ewma_u64(0, 1000, MAX_EWMA_RTT_US, false), 1000);
        assert_eq!(ewma_u64(1000, 1800, MAX_EWMA_RTT_US, true), 1100);
        assert_eq!(next_backoff_ms(250), 500);
        assert_eq!(next_backoff_ms(2500), 5000);
        assert_eq!(next_backoff_ms(4000), 5000);
        assert_eq!(compute_fps_x10(60, 1000), 600);
        assert_eq!(compute_fps_x10(60, 0), 0);
        assert_eq!(compute_bitrate_kbps(1_000_000, 1000), 8000);
        assert_eq!(compute_bitrate_kbps(1_000_000, 0), 0);

        // Input clamping & adaptive mouse interval
        assert_eq!(clamp_even_width(320), 640);
        assert_eq!(clamp_even_width(1921), 1920);
        assert_eq!(clamp_even_width(9000), 3840);
        assert_eq!(clamp_even_height(200), 480);
        assert_eq!(clamp_even_height(1081), 1080);
        assert_eq!(clamp_even_height(5000), 2160);
        assert_eq!(normalize_coord(-5, 1920, 1280), 0);
        assert_eq!(normalize_coord(960, 1920, 1280), 640);
        assert_eq!(normalize_coord(5000, 1920, 1280), 1279);
        assert_eq!(clamp_mouse_delta(99_999), 32_767);
        assert_eq!(clamp_mouse_delta(-99_999), -32_767);
        assert_eq!(clamp_wheel_delta(5000), 1200);
        assert_eq!(clamp_wheel_delta(-5000), -1200);
        assert_eq!(clamp_stylus_pressure_q15(-10), 0);
        assert_eq!(clamp_stylus_pressure_q15(40_000), 32_767);
        assert_eq!(clamp_stylus_tilt_q15(-50_000), -32_767);
        assert_eq!(adaptive_mouse_interval_us(1, 0, false, None), 1_000);
        assert_eq!(adaptive_mouse_interval_us(101, 101, true, Some((100, 100))), 2_000);
        assert_eq!(adaptive_mouse_interval_us(105, 100, true, Some((100, 100))), 1_000);
        assert_eq!(clamp_monitor_id(2, 3), 2);
        assert_eq!(clamp_monitor_id(5, 3), 0);

        // Audio
        assert_eq!(audio_align_down(515, 2), 514);
        assert_eq!(audio_ms_to_samples(48_000, 2, 24), 2304);
        assert_eq!(audio_ms_to_samples(48_000, 2, 36), 3456);
        assert_eq!(audio_ms_to_samples(48_000, 2, 70), 6720);

        // Cursor
        assert_eq!(validate_cursor(32, 32, 50, 10, 32 * 32 * 4), Some((31, 10)));
        assert_eq!(validate_cursor(0, 32, 0, 0, 0), None);
        assert_eq!(validate_cursor(257, 16, 0, 0, 257 * 16 * 4), None);
        assert_eq!(validate_cursor(16, 16, 0, 0, 100), None);

        // File transfer
        assert_eq!(file_next_chunk_len(0, 100_000), 65_536);
        assert_eq!(file_next_chunk_len(65_536, 100_000), 34_464);
        assert_eq!(file_progress_pct(50, 200), 25);
        assert_eq!(file_progress_pct(0, 0), 100);
        assert!(file_share_budget_ok(500, MAX_SHARE_TOTAL_BYTES));
        assert!(!file_share_budget_ok(501, 100));
        assert!(!file_share_budget_ok(1, MAX_SHARE_TOTAL_BYTES + 1));
        assert!(file_should_emit_progress(100, 10, 10, 100, 1000));
        assert!(file_should_emit_progress(10, 11, 10, 110, 1000));
        assert!(!file_should_emit_progress(10, 10, 10, 100, 1000));
        assert!(file_rel_path_safe("docs/report_2026.pdf"));
        assert!(!file_rel_path_safe("../etc/passwd"));
        assert!(!file_rel_path_safe("/abs/path"));
        assert!(!file_rel_path_safe("a\\b"));
        assert!(!file_rel_path_safe("C:foo"));

        // USB lossless 8 MiB queue cap
        assert!(usb_rx_can_enqueue(4096, 4096));
        assert!(usb_rx_can_enqueue(MAX_USB_READ_QUEUE_BYTES, 0));
        assert!(!usb_rx_can_enqueue(MAX_USB_READ_QUEUE_BYTES, 1));
    }

    #[test]
    fn video_jitter_pacer_and_telemetry_tracker_invariants() {
        let mut pacer = VideoJitterPacer::new();
        assert_eq!(pacer.on_packet(0, 720, 0, true, 0), PacerAction::DropInvalid);
        assert_eq!(pacer.on_packet(1280, 720, 16_666, true, 0), PacerAction::Decode);
        assert_eq!(pacer.on_packet(1280, 720, 33_332, false, 0), PacerAction::Decode);
        // Stale non-keyframe under backlog dropped for RawBgra; NEVER dropped for compressed codecs
        // (dropping compressed P-frames breaks H.264/HEVC/AV1 reference DPB until next IDR).
        assert_eq!(pacer.on_packet(1280, 720, 50_000, false, 2), PacerAction::DropStale);
        assert_eq!(
            pacer.on_packet_for_codec(VideoCodec::H264, 1280, 720, 52_000, false, 10),
            PacerAction::Decode
        );
        assert_eq!(
            pacer.on_packet_for_codec(VideoCodec::Hevc, 1280, 720, 54_000, false, 10),
            PacerAction::Decode
        );
        assert_eq!(
            pacer.on_packet_for_codec(VideoCodec::RawBgra, 1280, 720, 56_000, false, 2),
            PacerAction::DropStale
        );
        assert_eq!(pacer.on_packet(1280, 720, 66_666, true, 5), PacerAction::Decode);
        // Dimension change on non-keyframe enters IDR recovery until keyframe arrives.
        assert_eq!(pacer.on_packet(1920, 1080, 83_332, false, 0), PacerAction::DropWaitIdr);
        assert!(pacer.is_waiting_for_idr());
        assert_eq!(pacer.on_packet(1920, 1080, 100_000, true, 0), PacerAction::Decode);
        assert!(!pacer.is_waiting_for_idr());
        // 15 consecutive decode errors trigger IDR recovery.
        for i in 1..=15 {
            assert_eq!(pacer.record_decode_error(), i == 15);
        }
        assert!(pacer.is_waiting_for_idr());

        let mut tel = ClientTelemetryTracker::new();
        assert_eq!(tel.record_encode_us(1200), 1200);
        assert_eq!(tel.record_rtt_us(800), 800);
        assert_eq!(tel.take_and_advance_backoff_ms(), 250);
        assert_eq!(tel.take_and_advance_backoff_ms(), 500);
        assert_eq!(tel.take_and_advance_backoff_ms(), 1000);
        tel.reset_backoff();
        assert_eq!(tel.take_and_advance_backoff_ms(), 250);
    }

    #[test]
    fn end_to_end_rust_client_hot_paths_route_through_dm_core() {
        use crate::decoder::FrameDecoder;
        use crate::session::clamp_even_dimensions;
        use crate::stats::validate_video_packet;
        use crate::usb::{UsbHostRxBuffer, MAX_USB_READ_QUEUE_BYTES as USB_CAP};
        use infinigpu_proto::VideoFramePacket;

        assert!(is_active());

        // 1. Display resize clamping + viewport coordinate normalization
        let (cw, ch) = clamp_even_dimensions(1921, 1081);
        assert_eq!((cw, ch), (1920, 1080));
        assert_eq!(normalize_coord(960, 1920, cw), 960);
        assert_eq!(normalize_coord(540, 1080, ch), 540);

        // 2. Video packet validation (H.264 Annex-B + RawBgra) + FrameDecoder execution
        let h264_pkt = VideoFramePacket {
            frame_id: 1,
            timestamp_us: 16_666,
            encode_us: 900,
            width: 1280,
            height: 720,
            codec: VideoCodec::H264,
            is_keyframe: true,
            data: vec![0, 0, 0, 1, 0x67, 0x42, 0xC0, 0x1F, 0x00, 0x00, 0x00, 0x01, 0x65, 0x88],
        };
        assert!(validate_video_packet(&h264_pkt).is_ok());

        let mut pacer = VideoJitterPacer::new();
        assert_eq!(
            pacer.on_packet(
                h264_pkt.width,
                h264_pkt.height,
                h264_pkt.timestamp_us,
                h264_pkt.is_keyframe,
                0
            ),
            PacerAction::Decode
        );

        let raw_pkt = VideoFramePacket {
            frame_id: 2,
            timestamp_us: 33_332,
            encode_us: 100,
            width: 4,
            height: 2,
            codec: VideoCodec::RawBgra,
            is_keyframe: true,
            data: vec![0x20; raw_bgra_bytes(4, 2) as usize],
        };
        assert!(validate_video_packet(&raw_pkt).is_ok());
        let mut decoder = FrameDecoder::new();
        let decoded = decoder.decode(&raw_pkt).expect("RawBgra decoded via dm_core policy");
        assert_eq!((decoded.width, decoded.height), (4, 2));
        assert_eq!(decoded.bgra.len(), 32);
        assert_eq!(decoded.bgra[3], 0xFF);

        // 3. Lossless 8 MiB USB queue cap routed through dm_core
        let usb_rx = UsbHostRxBuffer::new(USB_CAP);
        assert!(usb_rx.push(&[0xAB; 1024]).is_ok());
        assert!(usb_rx_can_enqueue(1024, 1024));
        assert!(!usb_rx_can_enqueue(USB_CAP as u64, 1));
    }
}
