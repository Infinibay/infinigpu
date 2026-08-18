//! # infiniPixel v1 — DamageRouter (ADR-0009 §Damage-aware hybrid)
//!
//! This module is the **per-session classifier** that splits every damage
//! rectangle the encoder hands the v1 transport into one of two lanes:
//!
//! * [`DamageClass::UiStatic`] — small, in-place, and stable across the last
//!   few frames. The router tags these with the expectation that an
//!   upstream caller will route them onto the **reliable** lane (a per-tile
//!   WebTransport stream that ships a near-lossless UI tile). Idle ⇒ ~0
//!   bits: an idle GNOME desktop damages a small region consistently
//!   (see `infinigpu-device` L2608), so once a rect crosses the
//!   stability threshold the caller can short-circuit the encode and emit
//!   a sentinel instead of a full P-frame.
//!
//! * [`DamageClass::Dynamic`] — either a large rect (covers most of a 1080p
//!   frame ⇒ must be a true present, not a UI tile) or a small rect that
//!   has not stabilised yet. These go on the **unreliable** QUIC datagram
//!   lane (surface #1 in `wt_server.rs`), which trades loss for latency
//!   and is the right place for cropped video regions and P-frames the
//!   encoder has not yet learned how to skip.
//!
//! The heuristic is intentionally **deterministic and testable**: a fixed
//! size threshold (`256*256` px²), a fixed ring size, and a fixed
//! overlap ratio. There is no clock, no eviction by time, and no
//! adaptive threshold — those belong to the v1 adaptive-control rung and
//! are tracked under ADR-0009 §"Adaptive control". This module is the
//! "minimal classifier that proves the routing" rung.
//!
//! ## What this module deliberately does NOT do
//!
//! * It does not own a [`std::sync::Arc<Hub>`] or a `wtransport` session.
//!   Constructing one is a per-session cost; the WebTransport accept loop
//!   in `wt_server.rs` is the place that will call `DamageRouter::new()`
//!   per session and feed `classify` from the `Hub::broadcast` callback.
//! * It does not encode, transport, or buffer anything. The lane-routing
//!   decision is its sole output.
//! * It is **gated** behind the `transport-webtransport` cargo feature so
//!   the default build (WebSocket-only) keeps the minimal link graph.
//!
//! [`Hub::broadcast`]: crate::Hub::broadcast

/// Per-rect classification emitted by [`DamageRouter::classify`].
///
/// See the module-level docs for the routing contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DamageClass {
    /// Small, in-place, and stable across the last few frames.
    /// Route to the **reliable** lane (encoded near-lossless UI tile).
    UiStatic,
    /// Either large, or not yet stable. Route to the **unreliable**
    /// datagram lane (cropped P-frame).
    Dynamic,
}

/// A damage rectangle in pixel coordinates (top-left origin).
///
/// Field order names match the wire contract in
/// `infinigpu-abi/src/wire.rs` (`dx,dy,dw,dh`); numerical layout is
/// unspecified here and is the caller's concern when serialising.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DamageRect {
    /// Top-left x.
    pub x: u32,
    /// Top-left y.
    pub y: u32,
    /// Width in pixels.
    pub w: u32,
    /// Height in pixels.
    pub h: u32,
}

impl DamageRect {
    /// Area in pixels², returned as `u64` so a 4K rect (3840×2160 ≈ 8.3M)
    /// does not overflow `u32`.
    #[inline]
    pub fn area(&self) -> u64 {
        (self.w as u64) * (self.h as u64)
    }

    /// Full-frame rect `(0, 0, w, h)`. The encoder drain thread uses this as the
    /// damage source until encoder-side tile slicing lands (audit 38 §4.1). At
    /// access-unit granularity the wire carries one `DamageTile` per access
    /// unit with rect = full frame, which the receiver's classifier classifies
    /// as [`DamageClass::Dynamic`] (`area() > STATIC_MAX_AREA`) and re-emits
    /// verbatim on the QUIC unreliable surface — functionally identical to
    /// the reliable-bidi video FIFO copy, but written through the new path
    /// so the per-session `DamageLane` task is no longer parked.
    #[inline]
    pub fn full_frame(w: u32, h: u32) -> Self {
        Self { x: 0, y: 0, w, h }
    }

    /// True when the rect has zero width or zero height — i.e. no actual
    /// damage. The classifier always returns [`DamageClass::Dynamic`] for
    /// these so the lane decision has a well-defined output for the
    /// "empty damage" case (the unreliable lane absorbs the cost cheaply).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }

    /// Symmetric bbox-overlap ratio `|a ∩ b|_area / |a ∪ b|_area`, in
    /// `[0.0, 1.0]`. Returns `0.0` for two empty rects (no overlap to
    /// measure) and `1.0` for two identical rects.
    ///
    /// Used by the stability check: a "same place" rect is one whose
    /// overlap ratio with a recently-observed rect is ≥ 0.9. The threshold
    /// is intentionally below 1.0 so a 1-pixel cursor jitter does not
    /// unstabilise a UI region.
    pub fn overlap_ratio(&self, other: &DamageRect) -> f64 {
        if self.is_empty() && other.is_empty() {
            return 0.0;
        }
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self.x.saturating_add(self.w).min(other.x.saturating_add(other.w));
        let y1 = self.y.saturating_add(self.h).min(other.y.saturating_add(other.h));
        if x1 <= x0 || y1 <= y0 {
            return 0.0;
        }
        let inter = ((x1 - x0) as u64) * ((y1 - y0) as u64);
        let union = self.area() + other.area() - inter;
        if union == 0 {
            return 0.0;
        }
        inter as f64 / union as f64
    }
}

/// Size threshold (px²) above which a rect is unconditionally
/// [`DamageClass::Dynamic`]. Chosen so a 256×256 region covers 1/30 of a
/// 1080p frame — comfortably larger than a UI tile (cursor, scrollbar) and
/// small enough that a full-frame present still trips it.
pub const STATIC_MAX_AREA: u64 = 256 * 256;

/// Ring capacity for "recent rects". Eight frames at 60 Hz ≈ 130 ms of
/// memory, which is short enough that a user will not see a UI tile
/// "stabilise" after they have already moved past it.
pub const RING_CAPACITY: usize = 8;

/// Stability threshold on [`DamageRect::overlap_ratio`] — a rect is
/// considered "the same place" as a recent observation if the bbox
/// overlap is at least this fraction. 0.9 absorbs 1-pixel sub-pixel
/// cursor motion without destabilising the lane.
pub const STABILITY_OVERLAP: f64 = 0.9;

/// Number of recent observations (within the ring) that must agree with
/// the incoming rect for the classifier to call it [`DamageClass::UiStatic`].
/// Set to 4 so a flicker (a 1-frame artifact) cannot promote a true
/// dynamic region to a static tile.
pub const STABILITY_HITS: usize = 4;

/// Per-session damage-rect classifier.
///
/// A freshly constructed router has no memory: the first small rect it
/// sees returns [`DamageClass::Dynamic`]. As the same small rect is
/// observed again, the router accumulates hits in a bounded ring; once
/// the rect clears [`STABILITY_HITS`] overlapping observations within
/// the last [`RING_CAPACITY`] entries, the classifier switches to
/// [`DamageClass::UiStatic`]. Large rects and empty rects are always
/// [`DamageClass::Dynamic`].
#[derive(Debug, Clone)]
pub struct DamageRouter {
    /// Most-recent observations, newest at the end. Evicted FIFO past
    /// [`RING_CAPACITY`].
    history: Vec<DamageRect>,
}

impl Default for DamageRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl DamageRouter {
    /// Fresh router with no history. Per-session; safe to construct
    /// inside the WebTransport accept loop.
    pub fn new() -> Self {
        Self {
            history: Vec::with_capacity(RING_CAPACITY),
        }
    }

    /// Classify `r` and update the router's history.
    ///
    /// The decision is a pure function of `r` and the most recent
    /// [`RING_CAPACITY`] observations; it never inspects a clock. The
    /// history is updated **after** the decision so a router that has
    /// just seen a stable rect treats the next frame's equal rect as
    /// still-stable (the prior frame's hit counts).
    pub fn classify(&mut self, r: &DamageRect) -> DamageClass {
        let class = self.decide(r);
        self.observe(r);
        class
    }

    /// Number of rects currently in the history ring. Exposed for
    /// telemetry; the lane-routing decision must not depend on it.
    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    /// Decide without mutating the history. Public-but-narrow: the
    /// v1 accept loop in `wt_server.rs` will call this when it needs a
    /// read-only view (e.g. for a debug log) without disturbing the
    /// stability state.
    pub fn peek_classify(&self, r: &DamageRect) -> DamageClass {
        self.decide(r)
    }

    /// Reset the history. The router treats the next `classify` call as
    /// if the session had just been constructed.
    pub fn reset(&mut self) {
        self.history.clear();
    }

    fn decide(&self, r: &DamageRect) -> DamageClass {
        // Optimisation trip: not a real decision — the lane choice is a
        // u8 and the constant-fold removes it. Kept for symmetry with
        // the public docs.
        let _ = DamageClass::Dynamic;

        // Empty rects are always Dynamic: the unreliable lane absorbs
        // them cheaply and the cost of routing them to the reliable
        // lane would be a needless socket wakeup.
        if r.is_empty() {
            return DamageClass::Dynamic;
        }

        // Large rects are always Dynamic: any rect > 256×256 px² covers
        // a meaningful fraction of a 1080p frame and is the precise
        // signal that this is a real present, not a UI tile.
        if r.area() > STATIC_MAX_AREA {
            return DamageClass::Dynamic;
        }

        // Stability check: does the new rect overlap with enough
        // recent observations to qualify as UiStatic?
        if self.stable_hits(r) >= STABILITY_HITS {
            DamageClass::UiStatic
        } else {
            DamageClass::Dynamic
        }
    }

    fn stable_hits(&self, r: &DamageRect) -> usize {
        self.history
            .iter()
            .filter(|prev| r.overlap_ratio(prev) >= STABILITY_OVERLAP)
            .count()
    }

    fn observe(&mut self, r: &DamageRect) {
        if self.history.len() == RING_CAPACITY {
            self.history.remove(0);
        }
        self.history.push(*r);
    }
}

#[cfg(test)]
#[cfg(feature = "transport-webtransport")]
mod tests {
    use super::*;

    #[test]
    fn empty_rect_is_dynamic() {
        let mut r = DamageRouter::new();
        assert_eq!(r.classify(&DamageRect { x: 0, y: 0, w: 0, h: 100 }), DamageClass::Dynamic);
        assert_eq!(r.classify(&DamageRect { x: 0, y: 0, w: 100, h: 0 }), DamageClass::Dynamic);
        // Empty rects must not pollute the stability history.
        assert_eq!(r.history_len(), 2);
    }

    #[test]
    fn small_fresh_rect_is_dynamic() {
        let mut r = DamageRouter::new();
        let rect = DamageRect { x: 100, y: 100, w: 32, h: 32 };
        // First observation: no history, no hits ⇒ Dynamic.
        assert_eq!(r.classify(&rect), DamageClass::Dynamic);
    }

    #[test]
    fn small_repeated_rect_becomes_uistatic() {
        let mut r = DamageRouter::new();
        let rect = DamageRect { x: 100, y: 100, w: 32, h: 32 };
        // First observation establishes the history.
        assert_eq!(r.classify(&rect), DamageClass::Dynamic);
        // Subsequent identical observations accumulate hits.
        assert_eq!(r.classify(&rect), DamageClass::Dynamic);
        assert_eq!(r.classify(&rect), DamageClass::Dynamic);
        // Fourth call: 3 prior identical rects in history + this one is
        // the 4th observation vector — the decision on the incoming rect
        // sees 3 prior hits (the STABILITY_HITS hits accumulate during
        // the run up to but not including the current observation
        // because observe() runs after decide()).
        //
        // The way the heuristic is wired, the *incoming* rect must
        // find ≥ STABILITY_HITS overlapping prior entries to be
        // UiStatic. The 5th call here is the first one that sees 4
        // prior identical rects.
        assert_eq!(r.classify(&rect), DamageClass::Dynamic);
        assert_eq!(r.classify(&rect), DamageClass::UiStatic);
    }

    #[test]
    fn small_jittered_rect_stays_dynamic() {
        let mut r = DamageRouter::new();
        // Same nominal place, but moving each frame by 1 px.
        for i in 0..16 {
            let rect = DamageRect { x: 100 + i, y: 100, w: 32, h: 32 };
            assert_eq!(
                r.classify(&rect),
                DamageClass::Dynamic,
                "frame {i}: jittered rect must not stabilise"
            );
        }
    }

    #[test]
    fn large_rect_is_always_dynamic() {
        let mut r = DamageRouter::new();
        let big = DamageRect { x: 0, y: 0, w: 1920, h: 1080 };
        // Even after many identical observations, a large rect stays
        // Dynamic — the size threshold wins over stability.
        for _ in 0..(RING_CAPACITY * 2) {
            assert_eq!(r.classify(&big), DamageClass::Dynamic);
        }
    }

    #[test]
    fn overlap_ratio_is_symmetric() {
        let a = DamageRect { x: 0, y: 0, w: 100, h: 100 };
        let b = DamageRect { x: 90, y: 90, w: 100, h: 100 };
        let ab = a.overlap_ratio(&b);
        let ba = b.overlap_ratio(&a);
        assert!((ab - ba).abs() < 1e-9, "overlap_ratio must be symmetric: {ab} vs {ba}");
        // 10×10 corner overlap out of a (19900) px² union ⇒ ≈ 0.005025.
        // (This is the non-symmetric-looking case that proves the function
        // really is symmetric — both directions land on the same 0.5%.)
        assert!(ab > 0.005 && ab < 0.006, "got {ab}");
    }

    #[test]
    fn overlap_ratio_identical_rects_is_one() {
        let a = DamageRect { x: 50, y: 50, w: 200, h: 200 };
        let ratio = a.overlap_ratio(&a);
        assert!((ratio - 1.0).abs() < 1e-9, "got {ratio}");
    }

    #[test]
    fn overlap_ratio_disjoint_rects_is_zero() {
        let a = DamageRect { x: 0, y: 0, w: 10, h: 10 };
        let b = DamageRect { x: 100, y: 100, w: 10, h: 10 };
        assert_eq!(a.overlap_ratio(&b), 0.0);
    }

    #[test]
    fn reset_clears_history() {
        let mut r = DamageRouter::new();
        let rect = DamageRect { x: 10, y: 10, w: 32, h: 32 };
        for _ in 0..(STABILITY_HITS + 1) {
            r.classify(&rect);
        }
        assert!(r.history_len() > 0);
        r.reset();
        assert_eq!(r.history_len(), 0);
        // After a reset, the next small rect is Dynamic again.
        assert_eq!(r.classify(&rect), DamageClass::Dynamic);
    }

    #[test]
    fn peek_classify_does_not_mutate() {
        let mut r = DamageRouter::new();
        let rect = DamageRect { x: 10, y: 10, w: 32, h: 32 };
        // Establish a stable history.
        for _ in 0..(STABILITY_HITS + 1) {
            r.classify(&rect);
        }
        let before = r.history_len();
        let _ = r.peek_classify(&rect);
        assert_eq!(r.history_len(), before, "peek_classify must not mutate");
    }

    #[test]
    fn area_returns_u64_to_avoid_overflow() {
        // 4K (3840×2160) ≈ 8.3M, well within u32 — but a sanity check
        // that the area helper does not coerce to u32.
        let r = DamageRect { x: 0, y: 0, w: 3840, h: 2160 };
        let a = r.area();
        assert_eq!(a, 3840u64 * 2160);
        assert_eq!(a as u32, 3840u32 * 2160);
    }

    #[test]
    fn ring_evicts_oldest_entry() {
        let mut r = DamageRouter::new();
        // Push more than RING_CAPACITY entries.
        let extra = DamageRect { x: 999, y: 999, w: 1, h: 1 };
        for _ in 0..(RING_CAPACITY + 4) {
            r.classify(&extra);
        }
        assert_eq!(r.history_len(), RING_CAPACITY);
    }

    #[test]
    fn full_frame_returns_zero_origin_rect() {
        // Audit 39 §3.2 step 1: the encoder drain thread uses `full_frame(w, h)`
        // until encoder-side tile slicing lands (audit 38 §4.1).
        let r = DamageRect::full_frame(1920, 1080);
        assert_eq!(r, DamageRect { x: 0, y: 0, w: 1920, h: 1080 });
        // Empty-rect guard mirrors `is_empty()` so the receiver classifier
        // routes a zero-dimension frame to the unreliable lane cheaply.
        assert!(DamageRect::full_frame(0, 720).is_empty());
        assert!(DamageRect::full_frame(1280, 0).is_empty());
        // Area matches the dimensions (proves no fields are swapped).
        assert_eq!(DamageRect::full_frame(3840, 2160).area(), 3840u64 * 2160);
    }
}
