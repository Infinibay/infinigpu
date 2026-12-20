//! Additive-Increase / Multiplicative-Decrease (AIMD) adaptive bitrate controller.
//!
//! Adjusts the encoder's target bitrate (in kbps) based on periodic feedback from the
//! viewer (`dropped_frames` delta, `rtt_us`) and local socket queue pressure (`unsent_bytes`).

use std::time::Instant;

/// Minimum allowed streaming bitrate (1 Mbps).
pub const MIN_BITRATE_KBPS: u32 = 1_000;
/// Maximum allowed streaming bitrate (50 Mbps).
pub const MAX_BITRATE_KBPS: u32 = 50_000;
/// Reference starting bitrate for 1920x1080 (8 Mbps).
pub const BASE_1080P_BITRATE_KBPS: u32 = 8_000;
/// Additive ramp-up rate when the link is healthy (kbps per second).
pub const INCREASE_KBPS_PER_SEC: f64 = 250.0;
/// Multiplicative backoff factor applied on congestion.
pub const DECREASE_FACTOR: f64 = 0.75;
/// Socket backlog threshold (256 KiB) treated as congestion.
pub const CONGESTION_UNSENT_BYTES: usize = 256 * 1024;
/// RTT threshold (100 ms in microseconds) treated as congestion.
pub const CONGESTION_RTT_US: u64 = 100_000;

/// AIMD bitrate controller for a single viewer stream.
#[derive(Debug, Clone)]
pub struct AbrController {
    current_kbps: u32,
    max_kbps: u32,
    width: u16,
    height: u16,
    last_update: Instant,
    /// Fractional kbps accumulated during sub-kbps ramp-up intervals.
    frac_kbps: f64,
}

impl AbrController {
    /// Creates a controller initialized with a resolution-scaled starting bitrate
    /// and a per-resolution ceiling (`2.5x` initial, capped at `MAX_BITRATE_KBPS`).
    pub fn new(width: u16, height: u16) -> Self {
        Self::new_at(width, height, Instant::now())
    }

    /// Creates a controller with an explicit starting timestamp (useful for tests).
    pub fn new_at(width: u16, height: u16, now: Instant) -> Self {
        let initial = Self::initial_bitrate_kbps(width, height);
        Self {
            current_kbps: initial,
            max_kbps: Self::max_bitrate_kbps(width, height),
            width,
            height,
            last_update: now,
            frac_kbps: 0.0,
        }
    }

    /// Creates a controller starting at an explicit bitrate (clamped to `[MIN, MAX]`).
    pub fn with_initial_kbps(kbps: u32, now: Instant) -> Self {
        let clamped = kbps.clamp(MIN_BITRATE_KBPS, MAX_BITRATE_KBPS);
        Self {
            current_kbps: clamped,
            max_kbps: MAX_BITRATE_KBPS,
            width: 1920,
            height: 1080,
            last_update: now,
            frac_kbps: 0.0,
        }
    }

    /// Computes a resolution-scaled starting bitrate anchored at `8000` kbps for 1920x1080.
    pub fn initial_bitrate_kbps(width: u16, height: u16) -> u32 {
        let pixels = (width as u64) * (height as u64);
        if pixels == 0 {
            return BASE_1080P_BITRATE_KBPS;
        }
        const REF_PIXELS: u64 = 1920 * 1080;
        let scaled = ((BASE_1080P_BITRATE_KBPS as u64) * pixels + REF_PIXELS / 2) / REF_PIXELS;
        (scaled as u32).clamp(MIN_BITRATE_KBPS, MAX_BITRATE_KBPS)
    }

    /// Resolution-aware upper bitrate cap (`2.5x` initial bitrate, clamped to `[MIN, MAX]`).
    pub fn max_bitrate_kbps(width: u16, height: u16) -> u32 {
        let init = Self::initial_bitrate_kbps(width, height) as u64;
        ((init * 5) / 2).clamp(MIN_BITRATE_KBPS as u64, MAX_BITRATE_KBPS as u64) as u32
    }

    /// Returns `true` when `desired_kbps` differs from `applied_kbps` by at least 8%
    /// (preventing frequent hardware encoder reconfigurations on small ABR steps).
    pub fn should_reconfigure(applied_kbps: u32, desired_kbps: u32) -> bool {
        if desired_kbps == 0 {
            return false;
        }
        if applied_kbps == 0 {
            return true;
        }
        let diff = applied_kbps.abs_diff(desired_kbps) as u64;
        diff.saturating_mul(100) >= (applied_kbps as u64).saturating_mul(8)
    }

    /// Returns the current target bitrate in kbps.
    pub fn target_kbps(&self) -> u32 {
        self.current_kbps
    }

    /// Returns the active ceiling for the current resolution.
    pub fn max_kbps(&self) -> u32 {
        self.max_kbps
    }

    /// Updates the stream resolution and re-scales the target bitrate proportionally.
    pub fn on_resize(&mut self, width: u16, height: u16) {
        if width == 0 || height == 0 || (width == self.width && height == self.height) {
            return;
        }
        let new_max = Self::max_bitrate_kbps(width, height);
        let old_pixels = (self.width as u64) * (self.height as u64);
        let new_pixels = (width as u64) * (height as u64);
        if let Some(scaled) = ((self.current_kbps as u64) * new_pixels + old_pixels / 2)
            .checked_div(old_pixels)
        {
            self.current_kbps = (scaled as u32).clamp(MIN_BITRATE_KBPS, new_max);
        } else {
            self.current_kbps = Self::initial_bitrate_kbps(width, height);
        }
        self.max_kbps = new_max;
        self.width = width;
        self.height = height;
        self.frac_kbps = 0.0;
    }

    /// Processes a feedback sample using `Instant::now()` and returns the updated target bitrate.
    pub fn on_feedback(&mut self, dropped_frames: u32, rtt_us: u64, unsent_bytes: usize) -> u32 {
        self.on_feedback_at(dropped_frames, rtt_us, unsent_bytes, Instant::now())
    }

    /// Processes a protocol `BitrateFeedback` packet and local socket backlog in bytes.
    pub fn record_feedback(
        &mut self,
        fb: &infinigpu_proto::BitrateFeedback,
        unsent_bytes: usize,
    ) -> u32 {
        self.on_feedback(fb.dropped_frames, fb.rtt_us, unsent_bytes)
    }

    /// Processes a feedback sample at `now` and returns the updated target bitrate in kbps.
    ///
    /// - Congestion (`dropped_frames > 0`, `unsent_bytes > 256 KiB`, or `rtt_us > 100 ms`):
    ///   multiplicative decrease `current * 0.75`.
    /// - Healthy (`dropped_frames == 0`, `unsent_bytes == 0`, `rtt_us <= 100 ms`):
    ///   additive increase `+250 kbps/s`.
    /// - Moderate queue (`0 < unsent_bytes <= 256 KiB`, no drops, low RTT):
    ///   hold steady.
    pub fn on_feedback_at(
        &mut self,
        dropped_frames: u32,
        rtt_us: u64,
        unsent_bytes: usize,
        now: Instant,
    ) -> u32 {
        let elapsed_secs = now.saturating_duration_since(self.last_update).as_secs_f64();
        self.last_update = now;

        let congested = dropped_frames > 0
            || unsent_bytes > CONGESTION_UNSENT_BYTES
            || rtt_us > CONGESTION_RTT_US;

        if congested {
            let reduced = ((self.current_kbps as f64) * DECREASE_FACTOR).round() as u32;
            self.current_kbps = reduced.clamp(MIN_BITRATE_KBPS, self.max_kbps);
            self.frac_kbps = 0.0;
        } else if unsent_bytes == 0 {
            let delta = INCREASE_KBPS_PER_SEC * elapsed_secs + self.frac_kbps;
            let whole = delta.floor() as u32;
            self.frac_kbps = delta - (whole as f64);
            self.current_kbps = self
                .current_kbps
                .saturating_add(whole)
                .clamp(MIN_BITRATE_KBPS, self.max_kbps);
        }

        self.current_kbps
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn initial_bitrate_scales_with_resolution() {
        assert_eq!(AbrController::initial_bitrate_kbps(1920, 1080), 8_000);
        // 4K is 4x 1080p -> 32_000 kbps
        assert_eq!(AbrController::initial_bitrate_kbps(3840, 2160), 32_000);
        // 720p is ~0.444x 1080p -> ~3556 kbps
        let p720 = AbrController::initial_bitrate_kbps(1280, 720);
        assert!((3_400..=3_700).contains(&p720), "unexpected 720p: {p720}");
        // Very tiny resolution clamps to MIN_BITRATE_KBPS
        assert_eq!(AbrController::initial_bitrate_kbps(160, 120), MIN_BITRATE_KBPS);
        // Huge resolution clamps to MAX_BITRATE_KBPS
        assert_eq!(AbrController::initial_bitrate_kbps(7680, 4320), MAX_BITRATE_KBPS);
    }

    #[test]
    fn healthy_link_ramps_up_additively() {
        let t0 = Instant::now();
        let mut abr = AbrController::new_at(1920, 1080, t0);
        assert_eq!(abr.target_kbps(), 8_000);

        // +1s -> +250 kbps
        let br1 = abr.on_feedback_at(0, 15_000, 0, t0 + Duration::from_secs(1));
        assert_eq!(br1, 8_250);

        // Two 500ms ticks -> +125 kbps each
        let br2 = abr.on_feedback_at(0, 20_000, 0, t0 + Duration::from_millis(1500));
        assert_eq!(br2, 8_375);
        let br3 = abr.on_feedback_at(0, 10_000, 0, t0 + Duration::from_secs(2));
        assert_eq!(br3, 8_500);

        // Moderate unsent backlog (<= 256 KiB) holds steady without ramping up or down
        let br4 = abr.on_feedback_at(0, 10_000, 64 * 1024, t0 + Duration::from_secs(3));
        assert_eq!(br4, 8_500);
    }

    #[test]
    fn congestion_triggers_multiplicative_backoff() {
        let t0 = Instant::now();
        let mut abr = AbrController::with_initial_kbps(10_000, t0);

        // Dropped frame -> 10_000 * 0.75 = 7_500
        assert_eq!(
            abr.on_feedback_at(1, 10_000, 0, t0 + Duration::from_millis(500)),
            7_500
        );

        // High RTT (> 100 ms) -> 7_500 * 0.75 = 5_625
        assert_eq!(
            abr.on_feedback_at(0, 150_000, 0, t0 + Duration::from_secs(1)),
            5_625
        );

        // High unsent bytes (> 256 KiB) -> 5_625 * 0.75 = 4_218.75 -> 4_219
        assert_eq!(
            abr.on_feedback_at(0, 10_000, 300 * 1024, t0 + Duration::from_millis(1500)),
            4_219
        );
    }

    #[test]
    fn clamping_enforces_min_and_max_bounds() {
        let t0 = Instant::now();
        let mut abr = AbrController::with_initial_kbps(1_200, t0);

        // Repeated drops clamp at MIN_BITRATE_KBPS
        assert_eq!(
            abr.on_feedback_at(5, 200_000, 512 * 1024, t0 + Duration::from_secs(1)),
            MIN_BITRATE_KBPS
        );
        assert_eq!(
            abr.on_feedback_at(5, 200_000, 512 * 1024, t0 + Duration::from_secs(2)),
            MIN_BITRATE_KBPS
        );

        // Long healthy period clamps at MAX_BITRATE_KBPS
        let mut high = AbrController::with_initial_kbps(49_900, t0);
        assert_eq!(
            high.on_feedback_at(0, 5_000, 0, t0 + Duration::from_secs(10)),
            MAX_BITRATE_KBPS
        );
    }

    #[test]
    fn resize_scales_target_bitrate() {
        let t0 = Instant::now();
        let mut abr = AbrController::new_at(1920, 1080, t0);
        abr.on_resize(3840, 2160);
        assert_eq!(abr.target_kbps(), 32_000);
        abr.on_resize(1920, 1080);
        assert_eq!(abr.target_kbps(), 8_000);
    }
}
