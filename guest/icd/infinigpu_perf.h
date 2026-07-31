/*
 * Copyright 2026 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * Opt-in per-stage latency instrumentation for the GUEST ICD submit hot path.
 *
 * WHY THIS EXISTS (and why it is not just host-side profiling): the host device server already has
 * `INFINIGPU_PROFILE` (crates/infinigpu-device/src/profile.rs) and `INFINIGPU_BREAKDOWN`
 * (infinigpu-replay), but both start at the doorbell. Everything the guest does BEFORE the doorbell —
 * the vertex repack, the index-overrun scan, the texture pixel copies, the payload malloc + encode —
 * is invisible from the host, and that is exactly where a compositor's per-segment cost lives.
 *
 * Conversely the blocking `DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED` measured from HERE is the single most
 * honest number in the stack: the device server replays inline on the vfio-user callback thread while
 * the vCPU is parked, so the ioctl wall-clock IS the whole host round trip (doorbell + decode + GPU +
 * DMA writeback + retire) as the application actually experiences it. Measuring at the true boundary,
 * per the MICRO-OPT-PLAYBOOK.
 *
 * COST WHEN OFF: one predictable-branch load of a global bool per probe. `igpu_perf_on` is false
 * unless `INFINIGPU_ICD_PERF` is set in the environment, and every probe macro short-circuits on it
 * before calling `os_time_get_nano()`, so a production ICD pays a handful of never-taken branches per
 * submit and nothing else. No timer syscalls, no locking, no allocation.
 *
 * ENABLE:  INFINIGPU_ICD_PERF=1               — turn it on
 *          INFINIGPU_ICD_PERF_EVERY=<n>       — flush cadence in submits (default 300)
 *          INFINIGPU_ICD_PERF_BUDGET_US=<n>   — frame budget for the "% of frame" column (default 16667)
 *
 * OUTPUT: a block of lines on stderr (the journal, for gnome-shell) every `EVERY` submits and once at
 * exit. Each flush reports the WINDOW since the previous flush and then resets, so a report can be
 * correlated with what was on screen while it was collected (an idle desktop and a window drag are
 * different workloads and must not be averaged together).
 */

#ifndef INFINIGPU_PERF_H
#define INFINIGPU_PERF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "util/os_time.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Timed stages. Ordered roughly in pipeline order; the report prints them in this order. */
enum igpu_perf_stage {
   /* Whole vkQueueSubmit, entry to exit — everything below is inside it. */
   IGPU_PERF_SUBMIT = 0,
   /* Wall-clock gap between the END of one vkQueueSubmit and the START of the next. Together with
    * SUBMIT this is the application's real frame period: submit + gap = one frame. */
   IGPU_PERF_GAP,
   /* One forwarded render-pass SEGMENT, end to end (gather + serialize + ioctl + writeback). */
   IGPU_PERF_SEGMENT,
   /* infinigpu_load_pass: restoring a segment's captured state (8 memcpys + a draw-list memmove). */
   IGPU_PERF_LOADPASS,
   /* Vertex repack: the per-attribute x per-vertex memcpy loop that interleaves zink's separate
    * bindings into one packed buffer, plus its malloc+memset. */
   IGPU_PERF_VTXPACK,
   /* The fail-closed draw-overrun validation, which DECODES EVERY INDEX of every draw. O(indices). */
   IGPU_PERF_IDXCHK,
   /* Texture gather: format/mode decision, REGISTER_BLOB ioctls, and the inline pixel memcpys. */
   IGPU_PERF_TEXGATHER,
   /* Everything else in the segment build (draw array, UBO/SSBO resolve, payload malloc, EDS state). */
   IGPU_PERF_GATHER_OTHER,
   /* infinigpu_encode_forwarded_cmdlist: the pure wire serialize (~15 memcpys into the payload). */
   IGPU_PERF_SERIALIZE,
   /* THE HOST ROUND TRIP: DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED, blocking. Doorbell -> device-server
    * decode -> replay -> DMA writeback -> retire, all of it, as the app sees it. */
   IGPU_PERF_IOCTL,
   /* The sub-allocated-image detour ONLY (scratch BO alloc + map + LOAD pre-seed rows + post-render
    * rows back + unmap + close). Excludes the ioctl, which is timed as IGPU_PERF_IOCTL. */
   IGPU_PERF_SCRATCH,
   /* Deferred CPU work replayed at submit time. */
   IGPU_PERF_UPLOAD,
   IGPU_PERF_COPY,
   IGPU_PERF_IMGCOPY,
   /* A draw-less pass forwarded as a CLEAR-ONLY segment (encode + its share of the ioctl). */
   IGPU_PERF_CLEARSEG,
   IGPU_PERF_NSTAGES
};

/* Cheap-to-count things that explain a stall. */
enum igpu_perf_counter {
   IGPU_CNT_PASSES = 0,       /* guest render passes replayed */
   IGPU_CNT_SEGMENTS,         /* forwarded segments (= host submits) */
   IGPU_CNT_DRAWS,            /* draws inside those segments */
   IGPU_CNT_INDICES,          /* indices decoded by the overrun scan */
   IGPU_CNT_VTX_BYTES,        /* bytes written by the vertex repack */
   IGPU_CNT_PAYLOAD_BYTES,    /* bytes handed to the ioctl */
   IGPU_CNT_TEX_TOTAL,        /* texture slots forwarded */
   IGPU_CNT_TEX_INLINE,       /* ... as inline pixels (mode 1) */
   IGPU_CNT_TEX_RESID,        /* ... by res_id, zero-copy (mode 2) */
   IGPU_CNT_TEX_PLACEHOLDER,  /* ... degraded to the 1x1 placeholder (mode 0) */
   IGPU_CNT_TEX_BYTES,        /* bytes memcpy'd into the payload for inline textures */
   /* Bytes of by-resid texture the HOST must re-read out of guest RAM for this segment. Forwarding
    * by res_id keeps them off the wire, but the device server still materialises every one of them
    * into an owned Vec per submit (resolve_resid_textures -> read_resource_pixels: a resize-with-zero
    * plus a DmaTable::read, i.e. TWO full passes over the texture), so this is the real per-segment
    * texture bandwidth even though tex_bytes is 0. Counted guest-side because the guest is the only
    * place that knows the geometry without a host round trip. */
   IGPU_CNT_TEX_RESID_BYTES,
   /* SPIR-V re-serialized into the payload every segment (vs + fs). The host caches pipelines by
    * SPIR-V hash at ~99% hit, so after the first segment these bytes are pure waste: a guest malloc,
    * a memcpy, a KMD dma_alloc_coherent + copy, and a host decode, for a blob that is already
    * compiled on the other side. */
   IGPU_CNT_SPIRV_BYTES,
   IGPU_CNT_BLOB_REG,         /* REGISTER_BLOB ioctls (a resident-texture MISS) */
   IGPU_CNT_BLOB_HIT,         /* textures that reused a cached res_id (a resident-texture HIT) */
   IGPU_CNT_SCRATCH_PATH,     /* segments that took the sub-allocated scratch-BO detour */
   IGPU_CNT_DIRECT_PATH,      /* segments that forwarded straight into the image BO */
   IGPU_CNT_SEG_FIRST,        /* segments flagged first_in_pass */
   IGPU_CNT_SEG_LAST,         /* segments flagged last_in_pass (= host writes back) */
   /* ---- ABI 0.24 SEGMENT BATCHING (the control counters for the win) ------------------------- */
   /* Actual SUBMIT_FORWARDED ioctls issued. `segments / ioctls` is the batching factor, and it is the
    * number that decides whether a measured win is "each segment got cheaper" or "there are fewer
    * segments" — without it the two are indistinguishable in a per-segment mean. */
   IGPU_CNT_IOCTLS,
   IGPU_CNT_BATCHES,          /* ioctls that carried >1 segment */
   IGPU_CNT_BATCHED_SEGMENTS, /* segments that rode inside a batch (vs. forwarded alone) */
   /* Why a batch was cut short. BUDGET = the next segment's payload would not fit the byte budget
    * (so the KMD's contiguous dma_alloc stays sane); FULL = the segment cap was reached; BOUNDARY =
    * the pass ended / the target changed / a copy intervened, which is the CORRECT reason and the one
    * that should dominate. If BUDGET dominates, the byte budget is the limiter, not the design. */
   IGPU_CNT_BATCH_CUT_BUDGET,
   IGPU_CNT_BATCH_CUT_FULL,
   /* Payload COMPOSITION (what the ~400 KiB/segment is actually made of). Without these the payload
    * total is unattributable, and the batch byte budget cannot be reasoned about. */
   /* Index data actually forwarded: the SPAN `[min(first), max(first+count))` the segment's draws
    * touch. Read it next to IGPU_CNT_IDX_FULL_BYTES — the ratio is the whole point of the span. */
   IGPU_CNT_IDX_BYTES,
   /* What forwarding the WHOLE bound index buffer past its bind offset would have cost, i.e. what
    * this driver sent before the span existed. Measured at 1 MiB/segment (99.3% of the payload) on
    * the live compositor, because zink sub-allocates every draw inside one large streaming index
    * buffer. Keeping the counter makes the claim falsifiable and shows if a segment's span is ever
    * pathological (disjoint draw ranges ⇒ one min/max span covering the gap). */
   IGPU_CNT_IDX_FULL_BYTES,
   IGPU_CNT_UBO_BYTES,        /* uniform-block bytes (headers + data) */
   IGPU_CNT_SSBO_BYTES,       /* storage-buffer bytes */
   IGPU_CNT_NCOUNTERS
};

/* False unless INFINIGPU_ICD_PERF is set. Read directly by the probe macros so the disabled path is
 * a single load + predictable branch. */
extern bool igpu_perf_on;

/* Idempotent; safe to call from every vkCreateDevice. */
void igpu_perf_init(void);

void igpu_perf_record(enum igpu_perf_stage stage, uint64_t ns);
void igpu_perf_count(enum igpu_perf_counter c, uint64_t n);

/* Per-WORKLOAD-KIND attribution, keyed by the render target's geometry — the device log already
 * separates the compositor's jobs that way (1920x1080 = final composite, 1923x35 = top bar,
 * 70x1051 = dock), and the whole point is to know which of them costs the frame. */
void igpu_perf_kind(uint32_t width, uint32_t height, uint64_t segment_ns, uint64_t ioctl_ns,
                    uint64_t payload_bytes);

/* Called once per vkQueueSubmit with the number of segments it forwarded; drives the flush cadence
 * and the segments-per-submit distribution. */
void igpu_perf_submit_done(uint32_t segments);

void igpu_perf_flush(void);

/* Probe macros. `IGPU_PERF_T0` declares a timestamp variable; `IGPU_PERF_ADD` folds the elapsed time
 * into a stage. Both compile to nothing observable when the profiler is off. */
#define IGPU_PERF_T0(var) \
   uint64_t var = igpu_perf_on ? os_time_get_nano() : 0

#define IGPU_PERF_NOW() (igpu_perf_on ? os_time_get_nano() : 0)

#define IGPU_PERF_ADD(stage, var)                              \
   do {                                                        \
      if (igpu_perf_on)                                        \
         igpu_perf_record((stage), os_time_get_nano() - (var)); \
   } while (0)

/* Fold an already-computed [t0, t1) span into a stage (for spans whose end is reused elsewhere). */
#define IGPU_PERF_SPAN(stage, t0, t1)              \
   do {                                            \
      if (igpu_perf_on)                            \
         igpu_perf_record((stage), (t1) - (t0));   \
   } while (0)

#define IGPU_PERF_COUNT(c, n)        \
   do {                              \
      if (igpu_perf_on)              \
         igpu_perf_count((c), (n));  \
   } while (0)

#ifdef __cplusplus
}
#endif

#endif /* INFINIGPU_PERF_H */
