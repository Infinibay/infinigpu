//! Deterministic frame-source arbitration between desktop capture (QEMU D-Bus DMA-BUF / RFB)
//! and Helios Present Zero-Copy (`HPRS`) GPU-resident frames.
//!
//! When an active 3D swapchain presents via HPRS, the arbiter grants a rolling 250 ms override
//! lease so desktop capture skips redundant GPU->CPU staging copies while the game owns the
//! display. On `UnregisterSurface`, `PRESENT_FLAG_DEMOTE_DESKTOP`, HPRS client disconnect, or
//! lease expiry, the arbiter immediately restores the last cached desktop frame and requests an
//! IDR keyframe so there is never a black screen or frozen frame.

use crate::nvenc_encoder::FramePixelFormat;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(unix)]
use crate::helios_present::GpuFrameHandle;

/// Crash-only watchdog timeout after which an HPRS override automatically yields back to the
/// desktop framebuffer if no HPRS presents arrive and the client failed to unregister.
///
/// Active surfaces release instantaneously (`< 1 ms`) on `UnregisterSurface`,
/// `PRESENT_FLAG_DEMOTE_DESKTOP`, or `SOCK_SEQPACKET` disconnect; keeping this watchdog at 10 s
/// prevents low-FPS game loading screens (`< 4 FPS`) from strobing back to the desktop.
pub const HPRS_OVERRIDE_LEASE: Duration = Duration::from_secs(10);

/// Active frame payload delivered by `ExternalFrameSlot::wait_for_payload`.
#[derive(Clone)]
pub enum FramePayload {
    /// CPU-resident packed 32-bit RGBX frame (desktop DMA-BUF / RFB / software scanout / fallback).
    CpuRgbx {
        width: u16,
        height: u16,
        format: FramePixelFormat,
        data: Arc<Vec<u8>>,
    },
    /// Zero-PCIe GPU-resident swapchain frame from HPRS.
    #[cfg(unix)]
    GpuDirect(Arc<GpuFrameHandle>),
}

/// Cached desktop frame retained across HPRS override periods for instant desktop restoration.
pub(crate) type DesktopFrame = (u16, u16, FramePixelFormat, Arc<Vec<u8>>);

#[cfg(unix)]
struct HprsOverrideState {
    surface_key: (u64, u64),
    expires_at: Instant,
    latest_frame: Arc<GpuFrameHandle>,
}

/// Outcome of pushing a desktop frame through [`FrameSourceArbiter`].
pub(crate) struct DesktopPushOutcome {
    /// `true` if desktop is currently the active visible source (generation should advance).
    pub published_to_viewers: bool,
    /// Previous cached desktop `Arc<Vec<u8>>` to recycle/drop outside the lock.
    pub replaced_desktop: Option<Arc<Vec<u8>>>,
    /// Expired HPRS handle dropped if an old lease elapsed on this push.
    #[cfg(unix)]
    pub dropped_hprs: Option<Arc<GpuFrameHandle>>,
    /// `true` if transitioning from expired HPRS back to desktop (caller should bump IDR).
    pub request_idr: bool,
}

/// Outcome of pushing an HPRS GPU frame through [`FrameSourceArbiter`].
#[cfg(unix)]
pub(crate) struct HprsPushOutcome {
    /// Previously queued unconsumed HPRS frame to drop OUTSIDE the lock (triggers RAII release).
    pub replaced_hprs: Option<Arc<GpuFrameHandle>>,
    /// `true` on `Desktop -> Hprs` transition or surface switch (caller should bump IDR).
    pub request_idr: bool,
}

/// Outcome of explicitly releasing or expiring an HPRS override.
pub(crate) struct ReleaseOutcome {
    /// `true` if an active HPRS override was cleared.
    pub released: bool,
    /// `true` if a cached desktop frame is available to restore immediately.
    pub restored_desktop: bool,
    /// Active HPRS handle to drop OUTSIDE the lock (triggers RAII timeline release).
    #[cfg(unix)]
    pub dropped_hprs: Option<Arc<GpuFrameHandle>>,
}

/// Pure, deterministic state machine embedded inside `ExternalFrameSlot`.
#[derive(Default)]
pub struct FrameSourceArbiter {
    cached_desktop: Option<DesktopFrame>,
    #[cfg(unix)]
    hprs: Option<HprsOverrideState>,
}

impl FrameSourceArbiter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if an HPRS override lease is currently active at `now`.
    #[inline]
    pub fn is_hprs_override_active(&self, now: Instant) -> bool {
        #[cfg(unix)]
        {
            self.hprs.as_ref().is_some_and(|h| now < h.expires_at)
        }
        #[cfg(not(unix))]
        {
            let _ = now;
            false
        }
    }

    /// Returns `true` when desktop capture can safely skip GPU->CPU staging readback:
    /// HPRS currently owns the display AND we already have a cached desktop frame to restore
    /// instantaneously when HPRS yields.
    #[inline]
    pub fn should_skip_desktop_capture(&self, now: Instant) -> bool {
        self.cached_desktop.is_some() && self.is_hprs_override_active(now)
    }

    /// Returns the expiry instant of the active HPRS override lease (if any) so waiters can
    /// wake promptly at the 250 ms boundary to restore the desktop.
    #[inline]
    pub fn next_lease_expiry(&self) -> Option<Instant> {
        #[cfg(unix)]
        {
            self.hprs.as_ref().map(|h| h.expires_at)
        }
        #[cfg(not(unix))]
        {
            None
        }
    }

    /// Pushes a desktop framebuffer update. Always refreshes the cached desktop frame; only
    /// marks it as published to viewers if no active HPRS override lease is in force.
    pub(crate) fn push_desktop(
        &mut self,
        width: u16,
        height: u16,
        format: FramePixelFormat,
        data: Arc<Vec<u8>>,
        now: Instant,
    ) -> DesktopPushOutcome {
        let mut request_idr = false;
        #[cfg(unix)]
        let mut dropped_hprs = None;

        #[cfg(unix)]
        if let Some(ref h) = self.hprs {
            if now >= h.expires_at {
                dropped_hprs = self.hprs.take().map(|old| old.latest_frame);
                request_idr = true;
            }
        }

        let replaced_desktop = self
            .cached_desktop
            .replace((width, height, format, data))
            .map(|(_, _, _, old)| old);

        let published_to_viewers = !self.is_hprs_override_active(now);
        DesktopPushOutcome {
            published_to_viewers,
            replaced_desktop,
            #[cfg(unix)]
            dropped_hprs,
            request_idr,
        }
    }

    /// Pushes an HPRS GPU-resident frame, activating or renewing the 250 ms rolling override lease.
    #[cfg(unix)]
    pub(crate) fn push_hprs_gpu(
        &mut self,
        handle: Arc<GpuFrameHandle>,
        now: Instant,
    ) -> HprsPushOutcome {
        let surface_key = handle.surface_key;
        let expires_at = now + HPRS_OVERRIDE_LEASE;
        let (request_idr, replaced_hprs) = match self.hprs.take() {
            Some(prev) => {
                let switched = prev.surface_key != surface_key || now >= prev.expires_at;
                (switched, Some(prev.latest_frame))
            }
            None => (true, None),
        };
        self.hprs = Some(HprsOverrideState {
            surface_key,
            expires_at,
            latest_frame: handle,
        });
        HprsPushOutcome {
            replaced_hprs,
            request_idr,
        }
    }

    /// Releases the HPRS override if active (and matching `surface_key` when `Some`).
    pub(crate) fn release_hprs_override(
        &mut self,
        surface_key: Option<(u64, u64)>,
    ) -> ReleaseOutcome {
        #[cfg(unix)]
        {
            let matches = match (&self.hprs, surface_key) {
                (Some(_), None) => true,
                (Some(h), Some(k)) => h.surface_key == k,
                (None, _) => false,
            };
            if !matches {
                return ReleaseOutcome {
                    released: false,
                    restored_desktop: false,
                    dropped_hprs: None,
                };
            }
            let dropped_hprs = self.hprs.take().map(|old| old.latest_frame);
            ReleaseOutcome {
                released: true,
                restored_desktop: self.cached_desktop.is_some(),
                dropped_hprs,
            }
        }
        #[cfg(not(unix))]
        {
            let _ = surface_key;
            ReleaseOutcome {
                released: false,
                restored_desktop: false,
            }
        }
    }

    /// Checks whether an active HPRS lease has expired at `now` and releases it if so.
    pub(crate) fn check_expiry(&mut self, now: Instant) -> ReleaseOutcome {
        #[cfg(unix)]
        {
            if self.hprs.as_ref().is_some_and(|h| now >= h.expires_at) {
                return self.release_hprs_override(None);
            }
            ReleaseOutcome {
                released: false,
                restored_desktop: false,
                dropped_hprs: None,
            }
        }
        #[cfg(not(unix))]
        {
            let _ = now;
            ReleaseOutcome {
                released: false,
                restored_desktop: false,
            }
        }
    }

    /// Returns the currently visible frame payload (`GpuDirect` when HPRS override is active,
    /// otherwise the latest cached `CpuRgbx` desktop frame).
    pub(crate) fn active_payload(&self, now: Instant) -> Option<FramePayload> {
        #[cfg(unix)]
        if let Some(ref h) = self.hprs {
            if now < h.expires_at {
                return Some(FramePayload::GpuDirect(Arc::clone(&h.latest_frame)));
            }
        }
        let _ = now;
        self.cached_desktop
            .as_ref()
            .map(|(w, h, fmt, data)| FramePayload::CpuRgbx {
                width: *w,
                height: *h,
                format: *fmt,
                data: Arc::clone(data),
            })
    }

    /// Returns the latest cached desktop frame (if any) for legacy `latest()` / `wait_for_frame*`
    /// callers.
    pub(crate) fn cached_desktop(&self) -> Option<&DesktopFrame> {
        self.cached_desktop.as_ref()
    }

    /// Takes the cached desktop frame (legacy `take()` support).
    pub(crate) fn take_desktop(&mut self) -> Option<DesktopFrame> {
        self.cached_desktop.take()
    }

    /// Clears all state and returns any retained handles to drop outside the mutex.
    pub(crate) fn clear(
        &mut self,
    ) -> (
        Option<DesktopFrame>,
        Option<Arc<dyn std::any::Any + Send + Sync>>,
    ) {
        let desktop = self.cached_desktop.take();
        #[cfg(unix)]
        let hprs: Option<Arc<dyn std::any::Any + Send + Sync>> = self
            .hprs
            .take()
            .map(|h| h.latest_frame as Arc<dyn std::any::Any + Send + Sync>);
        #[cfg(not(unix))]
        let hprs = None;
        (desktop, hprs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[cfg(unix)]
    fn make_hook(surface: (u64, u64), releases: &Arc<AtomicUsize>) -> Arc<GpuFrameHandle> {
        let ctr = Arc::clone(releases);
        Arc::new(GpuFrameHandle::new_test_hook(
            surface,
            1920,
            1080,
            1,
            2,
            Arc::new(move |_, _| {
                ctr.fetch_add(1, Ordering::SeqCst);
            }),
        ))
    }

    #[test]
    fn desktop_only_push_and_take_lifecycle() {
        let mut arb = FrameSourceArbiter::new();
        let t0 = Instant::now();
        assert!(!arb.is_hprs_override_active(t0));
        assert!(!arb.should_skip_desktop_capture(t0));
        assert!(arb.next_lease_expiry().is_none());
        assert!(arb.active_payload(t0).is_none());

        let d1 = Arc::new(vec![1u8; 16]);
        let out1 = arb.push_desktop(2, 2, FramePixelFormat::Bgra, Arc::clone(&d1), t0);
        assert!(out1.published_to_viewers);
        assert!(out1.replaced_desktop.is_none());
        assert!(!out1.request_idr);
        assert!(matches!(
            arb.active_payload(t0),
            Some(FramePayload::CpuRgbx {
                width: 2,
                height: 2,
                format: FramePixelFormat::Bgra,
                ..
            })
        ));

        let d2 = Arc::new(vec![2u8; 16]);
        let out2 = arb.push_desktop(2, 2, FramePixelFormat::Rgba, d2, t0);
        assert!(out2.published_to_viewers);
        assert!(out2.replaced_desktop.is_some());
        assert!(arb.cached_desktop().is_some());

        let taken = arb.take_desktop();
        assert!(taken.is_some());
        assert!(arb.cached_desktop().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn hprs_override_switch_release_expiry_and_clear() {
        let mut arb = FrameSourceArbiter::new();
        let t0 = Instant::now();
        let releases = Arc::new(AtomicUsize::new(0));

        // Seed desktop cache first
        arb.push_desktop(
            1280,
            720,
            FramePixelFormat::Bgra,
            Arc::new(vec![0xAA; 16]),
            t0,
        );

        // First HPRS push activates override and requests IDR
        let h1 = make_hook((1, 100), &releases);
        let p1 = arb.push_hprs_gpu(h1, t0);
        assert!(p1.request_idr);
        assert!(p1.replaced_hprs.is_none());
        assert!(arb.is_hprs_override_active(t0));
        assert!(arb.should_skip_desktop_capture(t0));
        assert_eq!(arb.next_lease_expiry(), Some(t0 + HPRS_OVERRIDE_LEASE));
        assert!(matches!(arb.active_payload(t0), Some(FramePayload::GpuDirect(_))));

        // Desktop push while HPRS active updates cache but does NOT publish to viewers
        let dp = arb.push_desktop(
            1280,
            720,
            FramePixelFormat::Bgra,
            Arc::new(vec![0xBB; 16]),
            t0 + Duration::from_millis(50),
        );
        assert!(!dp.published_to_viewers);
        assert!(!dp.request_idr);

        // Second push on SAME surface renews lease without requesting IDR and returns replaced handle
        let h2 = make_hook((1, 100), &releases);
        let p2 = arb.push_hprs_gpu(h2, t0 + Duration::from_millis(100));
        assert!(!p2.request_idr);
        assert!(p2.replaced_hprs.is_some());
        drop(p2.replaced_hprs);
        assert_eq!(releases.load(Ordering::SeqCst), 1);

        // Switching to a DIFFERENT surface requests IDR
        let h3 = make_hook((1, 200), &releases);
        let p3 = arb.push_hprs_gpu(h3, t0 + Duration::from_millis(200));
        assert!(p3.request_idr);
        drop(p3.replaced_hprs);
        assert_eq!(releases.load(Ordering::SeqCst), 2);

        // Releasing with non-matching surface key is a no-op
        let no_match = arb.release_hprs_override(Some((1, 100)));
        assert!(!no_match.released);
        assert!(!no_match.restored_desktop);

        // Releasing with matching surface key restores desktop immediately
        let rel = arb.release_hprs_override(Some((1, 200)));
        assert!(rel.released);
        assert!(rel.restored_desktop);
        drop(rel.dropped_hprs);
        assert_eq!(releases.load(Ordering::SeqCst), 3);
        assert!(!arb.is_hprs_override_active(t0 + Duration::from_millis(250)));
        assert!(matches!(
            arb.active_payload(t0 + Duration::from_millis(250)),
            Some(FramePayload::CpuRgbx { .. })
        ));

        // Lease expiry via check_expiry
        let h4 = make_hook((2, 300), &releases);
        arb.push_hprs_gpu(h4, t0);
        let not_yet = arb.check_expiry(t0 + HPRS_OVERRIDE_LEASE - Duration::from_millis(1));
        assert!(!not_yet.released);
        let expired = arb.check_expiry(t0 + HPRS_OVERRIDE_LEASE);
        assert!(expired.released);
        assert!(expired.restored_desktop);
        drop(expired.dropped_hprs);
        assert_eq!(releases.load(Ordering::SeqCst), 4);

        // Lease expiry during push_desktop requests IDR and drops stale HPRS handle
        let h5 = make_hook((2, 400), &releases);
        arb.push_hprs_gpu(h5, t0);
        let dp_exp = arb.push_desktop(
            1920,
            1080,
            FramePixelFormat::Bgra,
            Arc::new(vec![0xCC; 16]),
            t0 + HPRS_OVERRIDE_LEASE + Duration::from_millis(1),
        );
        assert!(dp_exp.published_to_viewers);
        assert!(dp_exp.request_idr);
        assert!(dp_exp.dropped_hprs.is_some());
        drop(dp_exp.dropped_hprs);
        assert_eq!(releases.load(Ordering::SeqCst), 5);

        // clear() drops both desktop and HPRS handles
        let h6 = make_hook((3, 500), &releases);
        arb.push_hprs_gpu(h6, t0);
        let (desk, hprs) = arb.clear();
        assert!(desk.is_some());
        assert!(hprs.is_some());
        drop(hprs);
        assert_eq!(releases.load(Ordering::SeqCst), 6);
    }
}
