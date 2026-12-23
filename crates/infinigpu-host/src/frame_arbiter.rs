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
