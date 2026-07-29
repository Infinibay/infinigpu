//! Opt-in per-submit latency profiling for the 3D hot path (env `INFINIGPU_PROFILE=1`).
//!
//! Zero-cost when off: the backend holds an `Option<SubmitProfiler>` that is `None` unless the
//! env var is set, so the hot path pays nothing (one `Option::is_some`-style branch) in
//! production. When on, each submit's per-hop durations are folded into fixed-boundary µs
//! histograms and p50/p99/p999 are logged periodically — the multi-VM **queue-tail** breakdown
//! the performance audit targets, reported as absolute µs *and* as a share of the frame budget
//! (env `INFINIGPU_FRAME_BUDGET_US`, default 16667 = one 60 Hz frame).
//!
//! Dependency-free by design (this crate stays lean): a coarse bucketed histogram, not HdrHistogram.
//! The device backend serves one VM on a single thread, so no locking is needed here.

use log::info;

/// Upper bounds (µs) of each histogram bucket; a sample lands in the first bucket whose bound is
/// `>= sample`. Anything larger falls in an implicit overflow bucket (reported via `max`). Chosen
/// dense around the 60/30 Hz frame budgets where the tail matters, out to the ~2 s cold-init case.
const BOUNDS_US: &[u64] = &[
    25, 50, 100, 200, 350, 500, 750, 1_000, 1_500, 2_000, 3_000, 4_000, 6_000, 8_000, 11_000,
    16_667, 22_000, 33_333, 50_000, 75_000, 100_000, 200_000, 350_000, 500_000, 1_000_000, 2_000_000,
];

#[derive(Clone)]
struct Histogram {
    /// `BOUNDS_US.len() + 1` counters (last = overflow).
    buckets: Vec<u64>,
    count: u64,
    sum_us: u128,
    max_us: u64,
}

impl Histogram {
    fn new() -> Self {
        Histogram { buckets: vec![0; BOUNDS_US.len() + 1], count: 0, sum_us: 0, max_us: 0 }
    }

    fn record(&mut self, us: u64) {
        let idx = BOUNDS_US.iter().position(|&b| us <= b).unwrap_or(BOUNDS_US.len());
        self.buckets[idx] += 1;
        self.count += 1;
        self.sum_us += us as u128;
        if us > self.max_us {
            self.max_us = us;
        }
    }

    /// Upper-bound estimate of the `p`-quantile (0.0..=1.0): the bound of the bucket that holds it.
    fn pct(&self, p: f64) -> u64 {
        if self.count == 0 {
            return 0;
        }
        let target = ((self.count as f64) * p).ceil() as u64;
        let mut acc = 0u64;
        for (i, &b) in self.buckets.iter().enumerate() {
            acc += b;
            if acc >= target {
                return BOUNDS_US.get(i).copied().unwrap_or(self.max_us);
            }
        }
        self.max_us
    }

    fn mean_us(&self) -> u64 {
        if self.count == 0 {
            0
        } else {
            (self.sum_us / self.count as u128) as u64
        }
    }
}

/// One submit's per-hop timing (µs). `wait`/`render` come from the broker's `RunStats`.
#[derive(Clone, Copy, Default)]
pub struct HopSample {
    pub decode_us: u64,
    pub wait_us: u64,
    pub render_us: u64,
    pub dma_us: u64,
    pub total_us: u64,
    /// The LOAD-segment preload: allocating + zeroing a whole-frame `Vec` and DMA-reading the render
    /// target out of guest RAM so the host can seed `LOAD_OP_LOAD`. Paid by every `first_in_pass`
    /// LOAD segment; ~8.3 MB of allocation + zero-fill + read at 1080p.
    pub preload_us: u64,
    /// Render-target geometry, so every hop can be attributed per WORKLOAD KIND — the compositor's
    /// jobs are distinguishable by size (1920x1080 = final composite, 1923x35 = top bar,
    /// 70x1051 = dock) and they do not cost the same.
    pub width: u32,
    pub height: u32,
    /// Forwarded payload size (SPIR-V + vertex + texture bytes) — the guest KMD DMA-allocates and
    /// copies this per submit, so it is a cost driver independent of the render-target size.
    pub payload_bytes: u64,
}

/// One presented frame's per-hop timing (µs) — the 2D scanout half of the pipeline, which the 3D
/// profiler never saw. All of it runs INLINE on the vfio-user callback thread with the guest vCPU
/// parked, so it is frame latency, not background work.
#[derive(Clone, Copy, Default)]
pub struct PresentSample {
    /// Time spent copying the frame out of the resident VkImage. Non-zero ⇒ this present did NOT read
    /// guest RAM, so `read_us` and `swizzle_us` are zero by construction rather than by luck.
    pub resident_us: u64,
    /// DMA-reading the damaged region (or the whole framebuffer) out of guest RAM.
    pub read_us: u64,
    /// Repacking those rows into the persistent BGRA surface the encoder consumes.
    pub swizzle_us: u64,
    /// `PixelStreamer::submit_bgra` on this thread: the full-frame dedup hash, the frame `to_vec`,
    /// and the mailbox hand-off (plus an inline ffmpeg respawn if one is due).
    pub encode_us: u64,
    pub total_us: u64,
    pub bytes_read: u64,
    pub full_frame: bool,
}

/// Cheap-to-count things that explain a stall.
#[derive(Clone, Copy, Default)]
pub struct Counters {
    pub submits: u64,
    pub segments_first: u64,
    pub segments_last: u64,
    pub elided: u64,
    pub zerocopy: u64,
    pub preloads: u64,
    /// Submits whose LOAD seed was read straight out of the guest's pages, and submits whose finished
    /// frame was written straight back into them. Separate counters because the two engage under
    /// different conditions and either can silently fall back to a copy.
    pub seed_zerocopy: u64,
    pub wb_zerocopy: u64,
    pub payload_bytes: u64,
    pub texture_bytes: u64,
    /// ABI 0.14 texture-by-reference pixels the segment referenced. These bytes used to be
    /// `resize`-with-zeroed **and** copied out of guest RAM into an owned `Vec` per segment (two full
    /// passes) before the resident-texture cache was consulted; they are now borrowed in place, so
    /// this counter measures the traffic that is NO LONGER paid on a cache hit. Report it next to
    /// `tex_cache=Nh/Mm` — hits × these bytes is the memcpy that stopped happening.
    pub tex_resid_bytes: u64,
    pub pipeline_hit: u64,
    pub pipeline_miss: u64,
    pub tex_hit: u64,
    pub tex_miss: u64,
    /// Identity-keyed textures whose pixels changed and were re-uploaded into the image the cache
    /// already held — the same window, one frame later. Every one of these was a full MISS before
    /// resident textures were keyed by their source buffer, so on a moving desktop this counter should
    /// hold nearly all of what `tex_miss` used to carry, and `tex_miss` should settle at the number of
    /// textures that genuinely appeared for the first time.
    pub tex_refresh: u64,
    /// Texture uploads (new or refreshed) whose pixels the GPU read straight out of the guest's own
    /// imported pages — no staging buffer and no host memcpy. Read it against `tex_miss + tex_refresh`:
    /// the importer degrades by falling back to the staged copy, so a number well short of that sum
    /// means most uploads are still paying the ~1.3 ms/8.3 MB copy this path exists to remove.
    pub tex_zerocopy: u64,
    /// Resident-texture uploads whose source bytes changed mid-staging and were therefore filed under
    /// an unreachable key rather than cached (see `HostGpu::resolve_frame_textures`). Must stay 0;
    /// non-zero means a guest is mutating a texture it is concurrently sampling.
    pub tex_volatile: u64,
    pub presents: u64,
    pub present_full: u64,
    /// Presents whose pixels came out of the resident VkImage instead of guest RAM — the whole point
    /// of the redesign. `present_resident / presents` is the hit rate to report.
    pub present_resident: u64,
    pub present_bytes: u64,
    /// ABI 0.24 SEGMENT BATCHING — the control counters for the win. `batched_segments / batches` is
    /// the batching factor; report it beside any per-segment latency, because it is what distinguishes
    /// "each segment got cheaper" from "there are fewer segments". A `submits` count that falls while
    /// `batched_segments` rises by the same amount means the SAME work arrived in fewer submissions,
    /// which is the whole intent — and reading a per-submit mean without it would over-claim.
    pub batches: u64,
    pub batched_segments: u64,
}

/// Per-workload-kind slot, keyed by the render target's geometry. Bounded: once full, further
/// geometries fold into a shared "other" row rather than growing without limit.
const MAX_KINDS: usize = 14;

struct Kind {
    w: u32,
    h: u32,
    total: Histogram,
    render: Histogram,
    dma: Histogram,
    preload: Histogram,
    payload_bytes: u64,
}

impl Kind {
    fn new(w: u32, h: u32) -> Self {
        Kind {
            w,
            h,
            total: Histogram::new(),
            render: Histogram::new(),
            dma: Histogram::new(),
            preload: Histogram::new(),
            payload_bytes: 0,
        }
    }
}

/// Accumulates per-hop histograms for one VM and flushes p50/p95/p99/p999 every `flush_every`
/// submits. Cumulative since process start, so the final line is a whole-run summary.
pub struct SubmitProfiler {
    vm_id: String,
    frame_budget_us: u64,
    flush_every: u64,
    since_flush: u64,
    decode: Histogram,
    wait: Histogram,
    render: Histogram,
    dma: Histogram,
    preload: Histogram,
    total: Histogram,
    kinds: Vec<Kind>,
    other: Kind,
    // 2D present half.
    p_resident: Histogram,
    p_read: Histogram,
    p_swizzle: Histogram,
    p_encode: Histogram,
    p_total: Histogram,
    counters: Counters,
}

impl SubmitProfiler {
    /// `Some` iff `INFINIGPU_PROFILE` is set. `INFINIGPU_PROFILE_EVERY` (default 300) sets the
    /// flush cadence; `INFINIGPU_FRAME_BUDGET_US` (default 16667) sets the % baseline.
    pub fn from_env(vm_id: &str) -> Option<Self> {
        // Profiling is opt-in: an unset `INFINIGPU_PROFILE` short-circuits the whole constructor to
        // `None`, which is what every caller reads as "no profiler on this build".
        std::env::var_os("INFINIGPU_PROFILE")?;
        let flush_every = std::env::var("INFINIGPU_PROFILE_EVERY")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(300);
        let frame_budget_us = std::env::var("INFINIGPU_FRAME_BUDGET_US")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(16_667);
        info!(
            "profile: per-submit latency profiling ON for vm={vm_id} (flush every {flush_every} submits, frame budget {frame_budget_us}µs)"
        );
        Some(SubmitProfiler {
            vm_id: vm_id.to_string(),
            frame_budget_us,
            flush_every,
            since_flush: 0,
            decode: Histogram::new(),
            wait: Histogram::new(),
            render: Histogram::new(),
            dma: Histogram::new(),
            preload: Histogram::new(),
            total: Histogram::new(),
            kinds: Vec::new(),
            other: Kind::new(0, 0),
            p_resident: Histogram::new(),
            p_read: Histogram::new(),
            p_swizzle: Histogram::new(),
            p_encode: Histogram::new(),
            p_total: Histogram::new(),
            counters: Counters::default(),
        })
    }

    pub fn record(&mut self, s: HopSample) {
        self.decode.record(s.decode_us);
        self.wait.record(s.wait_us);
        self.render.record(s.render_us);
        self.dma.record(s.dma_us);
        self.preload.record(s.preload_us);
        self.total.record(s.total_us);
        self.counters.submits += 1;
        self.counters.payload_bytes += s.payload_bytes;

        let k = match self.kinds.iter().position(|k| k.w == s.width && k.h == s.height) {
            Some(i) => &mut self.kinds[i],
            None if self.kinds.len() < MAX_KINDS => {
                self.kinds.push(Kind::new(s.width, s.height));
                self.kinds.last_mut().expect("just pushed")
            }
            None => &mut self.other,
        };
        k.total.record(s.total_us);
        k.render.record(s.render_us);
        k.dma.record(s.dma_us);
        k.preload.record(s.preload_us);
        k.payload_bytes += s.payload_bytes;

        self.since_flush += 1;
        if self.since_flush >= self.flush_every {
            self.flush();
        }
    }

    /// One presented frame (the 2D scanout half). Shares the flush cadence with the 3D submits so a
    /// report always covers the same interval on both halves.
    pub fn record_present(&mut self, s: PresentSample) {
        self.p_resident.record(s.resident_us);
        self.p_read.record(s.read_us);
        self.p_swizzle.record(s.swizzle_us);
        self.p_encode.record(s.encode_us);
        self.p_total.record(s.total_us);
        self.counters.presents += 1;
        self.counters.present_bytes += s.bytes_read;
        if s.full_frame {
            self.counters.present_full += 1;
        }
        if s.resident_us != 0 {
            self.counters.present_resident += 1;
        }
    }

    /// Mutable access to the counters so call sites can bump them without a method each.
    pub fn counters(&mut self) -> &mut Counters {
        &mut self.counters
    }

    /// Log cumulative p50/p99/p999 per hop. Histograms are cumulative since process start, so the
    /// final line is a whole-run summary (useful for a stable before/after Fix-A comparison).
    pub fn flush(&mut self) {
        self.since_flush = 0;
        let n = self.total.count;
        if n == 0 {
            return;
        }
        let fb = self.frame_budget_us as f64;
        let line = |name: &str, h: &Histogram| -> String {
            let p99 = h.pct(0.99);
            format!(
                "{name} n={} total={:.0}ms mean={}µs p50={}µs p95={}µs p99={}µs p999={}µs max={}µs \
                 (p99={:.1}% frame, {:.0}µs/submit)",
                h.count,
                h.sum_us as f64 / 1000.0,
                h.mean_us(),
                h.pct(0.50),
                h.pct(0.95),
                p99,
                h.pct(0.999),
                h.max_us,
                (p99 as f64) / fb * 100.0,
                h.sum_us as f64 / n as f64,
            )
        };
        info!("profile vm={} ===== {n} submits (cumulative) =====", self.vm_id);
        for (name, h) in [
            ("total    ", &self.total),
            ("decode   ", &self.decode),
            ("preload  ", &self.preload),
            ("runlockwt", &self.wait),
            ("render   ", &self.render),
            ("dma_write", &self.dma),
        ] {
            info!("profile vm={}   {}", self.vm_id, line(name, h));
        }
        if self.p_total.count > 0 {
            info!("profile vm={}   --- present/encode (2D scanout half) ---", self.vm_id);
            for (name, h) in [
                ("p_total  ", &self.p_total),
                ("p_resdnt ", &self.p_resident),
                ("p_read   ", &self.p_read),
                ("p_swizzle", &self.p_swizzle),
                ("p_encode ", &self.p_encode),
            ] {
                info!("profile vm={}   {}", self.vm_id, line(name, h));
            }
        }

        let c = &self.counters;
        info!(
            "profile vm={}   counters: submits={} first={} last={} elided={} zerocopy={} preloads={} \
             seed_zc={} wb_zc={} \
             payload={:.1}MiB tex={:.1}MiB tex_resid={:.1}MiB pipeline={}h/{}m tex_cache={}h/{}m/{}r/{}zc/{}vol \
             presents={} (full={} vram={}) present_read={:.1}MiB batches={} (segs={}, {:.2}/batch)",
            self.vm_id,
            c.submits,
            c.segments_first,
            c.segments_last,
            c.elided,
            c.zerocopy,
            c.preloads,
            c.seed_zerocopy,
            c.wb_zerocopy,
            c.payload_bytes as f64 / (1024.0 * 1024.0),
            c.texture_bytes as f64 / (1024.0 * 1024.0),
            c.tex_resid_bytes as f64 / (1024.0 * 1024.0),
            c.pipeline_hit,
            c.pipeline_miss,
            c.tex_hit,
            c.tex_miss,
            c.tex_refresh,
            c.tex_zerocopy,
            c.tex_volatile,
            c.presents,
            c.present_full,
            c.present_resident,
            c.present_bytes as f64 / (1024.0 * 1024.0),
            c.batches,
            c.batched_segments,
            if c.batches > 0 { c.batched_segments as f64 / c.batches as f64 } else { 0.0 },
        );

        info!("profile vm={}   --- per workload kind (render-target geometry) ---", self.vm_id);
        for k in self.kinds.iter().chain(std::iter::once(&self.other)) {
            if k.total.count == 0 {
                continue;
            }
            let label = if k.w == 0 { "(other)".to_string() } else { format!("{}x{}", k.w, k.h) };
            info!(
                "profile vm={}     {label:<12} n={:<6} total p50={}µs p95={}µs p99={}µs max={}µs | \
                 render p50={}µs p99={}µs | dma p50={}µs p99={}µs | preload p50={}µs p99={}µs | \
                 sum={:.0}ms payload={:.1}MiB",
                self.vm_id,
                k.total.count,
                k.total.pct(0.50),
                k.total.pct(0.95),
                k.total.pct(0.99),
                k.total.max_us,
                k.render.pct(0.50),
                k.render.pct(0.99),
                k.dma.pct(0.50),
                k.dma.pct(0.99),
                k.preload.pct(0.50),
                k.preload.pct(0.99),
                k.total.sum_us as f64 / 1000.0,
                k.payload_bytes as f64 / (1024.0 * 1024.0),
            );
        }
    }
}

impl Drop for SubmitProfiler {
    fn drop(&mut self) {
        // Final whole-run summary on VM teardown.
        self.flush();
    }
}
