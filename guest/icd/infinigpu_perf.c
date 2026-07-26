/*
 * Copyright 2026 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * Guest-ICD per-stage latency instrumentation. See infinigpu_perf.h for the rationale, the enable
 * env vars and the cost-when-off argument.
 *
 * Dependency-free by design (coarse fixed-boundary histograms, not HdrHistogram) so it mirrors the
 * host's crates/infinigpu-device/src/profile.rs and the two reports can be read side by side. The
 * bucket bounds are in NANOseconds because the guest-side gather stages are µs-scale while the ioctl
 * is ms-scale; everything is REPORTED in µs so it lines up with the host tables.
 *
 * Locking: one mutex, taken only when the profiler is on. zink submits from the app thread but Mesa
 * may drive uploads from a second one, so the accumulators must not race; the mutex is uncontended in
 * practice and irrelevant when the profiler is off (it is never taken).
 */

#include "infinigpu_perf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c11/threads.h"

bool igpu_perf_on = false;

/* Upper bounds (ns) of each histogram bucket; a sample lands in the first bucket whose bound is
 * >= sample. Anything larger falls in an implicit overflow bucket (reported via max). Dense from
 * 0.5µs (a single memcpy) out to 1s (a wedged host), with extra resolution around the 60 Hz frame
 * budget (16.667 ms) where the tail decides whether the desktop feels fluid. */
static const uint64_t BOUNDS_NS[] = {
   500,          1000,         2000,         5000,         10000,
   20000,        50000,        100000,       200000,       350000,
   500000,       750000,       1000000,      1500000,      2000000,
   3000000,      4000000,      6000000,      8000000,      11000000,
   16667000,     22000000,     33333000,     50000000,     75000000,
   100000000,    200000000,    500000000,    1000000000,
};
#define NBOUNDS ((int)(sizeof(BOUNDS_NS) / sizeof(BOUNDS_NS[0])))

struct hist {
   uint64_t buckets[NBOUNDS + 1];   /* last = overflow */
   uint64_t count;
   uint64_t sum_ns;
   uint64_t max_ns;
};

static void
hist_record(struct hist *h, uint64_t ns)
{
   int i = NBOUNDS;
   for (int b = 0; b < NBOUNDS; b++) {
      if (ns <= BOUNDS_NS[b]) {
         i = b;
         break;
      }
   }
   h->buckets[i]++;
   h->count++;
   h->sum_ns += ns;
   if (ns > h->max_ns)
      h->max_ns = ns;
}

/* Upper-bound estimate of the p-quantile: the bound of the bucket that holds it. Conservative by
 * construction (never under-reports a tail), which is the right bias for a latency budget. */
static uint64_t
hist_pct(const struct hist *h, double p)
{
   if (h->count == 0)
      return 0;
   uint64_t target = (uint64_t)((double)h->count * p + 0.999999);
   uint64_t acc = 0;
   for (int i = 0; i <= NBOUNDS; i++) {
      acc += h->buckets[i];
      if (acc >= target)
         return (i < NBOUNDS) ? BOUNDS_NS[i] : h->max_ns;
   }
   return h->max_ns;
}

static uint64_t
hist_mean(const struct hist *h)
{
   return h->count ? h->sum_ns / h->count : 0;
}

/* Per-workload-kind slot, keyed by the render target's geometry. Bounded and fail-closed: once the
 * table is full every further geometry folds into the OTHER row rather than growing unboundedly. */
#define IGPU_PERF_MAX_KINDS 14
struct kind {
   uint32_t w, h;
   struct hist segment;
   struct hist ioctl;
   uint64_t payload_bytes;
};

/* Segments-per-submit is a small integer distribution; a dedicated bucket set reads far better than
 * abusing the ns histogram for it. */
static const uint32_t SEG_BOUNDS[] = { 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128 };
#define NSEGB ((int)(sizeof(SEG_BOUNDS) / sizeof(SEG_BOUNDS[0])))

static struct {
   mtx_t lock;
   bool inited;
   uint64_t flush_every;
   uint64_t budget_us;

   uint64_t submits;        /* since the last flush */
   uint64_t total_submits;  /* since process start */
   uint64_t window_start_ns;

   struct hist stage[IGPU_PERF_NSTAGES];
   uint64_t counter[IGPU_CNT_NCOUNTERS];

   uint64_t seg_buckets[NSEGB + 1];
   uint64_t seg_max;

   struct kind kinds[IGPU_PERF_MAX_KINDS];
   int kind_count;
   struct kind other;

   uint64_t last_submit_end_ns;
} P;

static const char *const STAGE_NAME[IGPU_PERF_NSTAGES] = {
   "submit(total)", "gap(idle)",  "segment",      "loadpass",  "vtxpack",
   "idxcheck",      "texgather",  "gather_other", "serialize", "IOCTL(host)",
   "scratch_bo",    "cpu_upload", "cpu_copy",     "cpu_imgcopy", "cpu_clear",
};

static const char *const COUNTER_NAME[IGPU_CNT_NCOUNTERS] = {
   "passes",       "segments",      "draws",        "indices_scanned", "vtx_bytes",
   "payload_bytes", "tex_slots",    "tex_inline",   "tex_by_resid",    "tex_placeholder",
   "tex_bytes",    "tex_resid_bytes", "spirv_bytes", "blob_register", "blob_cachehit",
   "scratch_path", "direct_path",   "seg_first",    "seg_last",
   "ioctls",       "batches",       "batched_segments",
   "batch_cut_budget", "batch_cut_full",
   "idx_bytes",    "idx_full_bytes", "ubo_bytes",    "ssbo_bytes",
};

static void
perf_reset_locked(void)
{
   memset(P.stage, 0, sizeof P.stage);
   memset(P.counter, 0, sizeof P.counter);
   memset(P.seg_buckets, 0, sizeof P.seg_buckets);
   P.seg_max = 0;
   for (int i = 0; i < P.kind_count; i++) {
      memset(&P.kinds[i].segment, 0, sizeof P.kinds[i].segment);
      memset(&P.kinds[i].ioctl, 0, sizeof P.kinds[i].ioctl);
      P.kinds[i].payload_bytes = 0;
   }
   memset(&P.other, 0, sizeof P.other);
   P.submits = 0;
   P.window_start_ns = os_time_get_nano();
}

static void perf_flush_locked(void);

static void
perf_atexit(void)
{
   if (igpu_perf_on)
      igpu_perf_flush();
}

void
igpu_perf_init(void)
{
   static once_flag once = ONCE_FLAG_INIT;
   /* C11 call_once needs a plain function; do the work inline behind a guard instead so this stays
    * readable and needs no extra trampoline. The guard itself is racy only on the very first two
    * concurrent vkCreateDevice calls, which Mesa does not do. */
   (void)once;
   if (P.inited)
      return;
   P.inited = true;

   const char *on = getenv("INFINIGPU_ICD_PERF");
   if (!on || !*on || on[0] == '0')
      return;

   if (mtx_init(&P.lock, mtx_plain) != thrd_success)
      return;

   P.flush_every = 300;
   const char *every = getenv("INFINIGPU_ICD_PERF_EVERY");
   if (every && *every) {
      long v = strtol(every, NULL, 10);
      if (v > 0)
         P.flush_every = (uint64_t)v;
   }
   P.budget_us = 16667;
   const char *budget = getenv("INFINIGPU_ICD_PERF_BUDGET_US");
   if (budget && *budget) {
      long v = strtol(budget, NULL, 10);
      if (v > 0)
         P.budget_us = (uint64_t)v;
   }
   P.window_start_ns = os_time_get_nano();
   igpu_perf_on = true;
   atexit(perf_atexit);
   fprintf(stderr,
           "[infinigpu-perf] guest ICD stage profiling ON (flush every %llu submits, "
           "frame budget %lluµs). Each report covers the WINDOW since the previous one.\n",
           (unsigned long long)P.flush_every, (unsigned long long)P.budget_us);
   fflush(stderr);
}

void
igpu_perf_record(enum igpu_perf_stage stage, uint64_t ns)
{
   if (!igpu_perf_on || stage >= IGPU_PERF_NSTAGES)
      return;
   mtx_lock(&P.lock);
   hist_record(&P.stage[stage], ns);
   mtx_unlock(&P.lock);
}

void
igpu_perf_count(enum igpu_perf_counter c, uint64_t n)
{
   if (!igpu_perf_on || c >= IGPU_CNT_NCOUNTERS)
      return;
   mtx_lock(&P.lock);
   P.counter[c] += n;
   mtx_unlock(&P.lock);
}

void
igpu_perf_kind(uint32_t width, uint32_t height, uint64_t segment_ns, uint64_t ioctl_ns,
               uint64_t payload_bytes)
{
   if (!igpu_perf_on)
      return;
   mtx_lock(&P.lock);
   struct kind *k = NULL;
   for (int i = 0; i < P.kind_count; i++) {
      if (P.kinds[i].w == width && P.kinds[i].h == height) {
         k = &P.kinds[i];
         break;
      }
   }
   if (!k) {
      if (P.kind_count < IGPU_PERF_MAX_KINDS) {
         k = &P.kinds[P.kind_count++];
         memset(k, 0, sizeof *k);
         k->w = width;
         k->h = height;
      } else {
         k = &P.other;
      }
   }
   hist_record(&k->segment, segment_ns);
   hist_record(&k->ioctl, ioctl_ns);
   k->payload_bytes += payload_bytes;
   mtx_unlock(&P.lock);
}

void
igpu_perf_submit_done(uint32_t segments)
{
   if (!igpu_perf_on)
      return;
   mtx_lock(&P.lock);
   int i = NSEGB;
   for (int b = 0; b < NSEGB; b++) {
      if (segments <= SEG_BOUNDS[b]) {
         i = b;
         break;
      }
   }
   P.seg_buckets[i]++;
   if (segments > P.seg_max)
      P.seg_max = segments;
   P.submits++;
   P.total_submits++;
   bool due = P.submits >= P.flush_every;
   if (due)
      perf_flush_locked();
   mtx_unlock(&P.lock);
}

void
igpu_perf_flush(void)
{
   if (!igpu_perf_on)
      return;
   mtx_lock(&P.lock);
   perf_flush_locked();
   mtx_unlock(&P.lock);
}

static void
print_hist(const char *label, const struct hist *h, uint64_t budget_us, double per_submit_scale)
{
   if (h->count == 0)
      return;
   const uint64_t p99 = hist_pct(h, 0.99);
   fprintf(stderr,
           "[infinigpu-perf]   %-14s n=%-7llu total=%8.1fms  mean=%8.1fµs p50=%8.1fµs "
           "p95=%8.1fµs p99=%8.1fµs max=%8.1fµs | p99=%5.1f%% frame | %6.1fµs/submit\n",
           label, (unsigned long long)h->count, (double)h->sum_ns / 1e6,
           (double)hist_mean(h) / 1e3, (double)hist_pct(h, 0.50) / 1e3,
           (double)hist_pct(h, 0.95) / 1e3, (double)p99 / 1e3, (double)h->max_ns / 1e3,
           (double)p99 / 1e3 / (double)budget_us * 100.0,
           per_submit_scale > 0.0 ? (double)h->sum_ns / 1e3 * per_submit_scale : 0.0);
}

static void
perf_flush_locked(void)
{
   const uint64_t now = os_time_get_nano();
   const double window_s = (double)(now - P.window_start_ns) / 1e9;
   const uint64_t n = P.submits;
   if (n == 0) {
      P.window_start_ns = now;
      return;
   }
   const double per_submit = 1.0 / (double)n;

   fprintf(stderr,
           "[infinigpu-perf] ===== window: %llu vkQueueSubmit in %.2fs = %.1f submits/s "
           "(%llu total since start) =====\n",
           (unsigned long long)n, window_s, window_s > 0 ? (double)n / window_s : 0.0,
           (unsigned long long)P.total_submits);

   for (int s = 0; s < IGPU_PERF_NSTAGES; s++)
      print_hist(STAGE_NAME[s], &P.stage[s], P.budget_us, per_submit);

   /* Segments per submit — the compositor's per-frame fan-out. One guest render pass split into N
    * state segments becomes N host submits, so this multiplies every per-segment cost above. */
   {
      char buf[512];
      size_t off = 0;
      for (int i = 0; i <= NSEGB; i++) {
         if (!P.seg_buckets[i])
            continue;
         int w;
         if (i < NSEGB)
            w = snprintf(buf + off, sizeof buf - off, " <=%u:%llu", SEG_BOUNDS[i],
                         (unsigned long long)P.seg_buckets[i]);
         else
            w = snprintf(buf + off, sizeof buf - off, " >%u:%llu", SEG_BOUNDS[NSEGB - 1],
                         (unsigned long long)P.seg_buckets[i]);
         if (w < 0 || (size_t)w >= sizeof buf - off)
            break;
         off += (size_t)w;
      }
      buf[off] = '\0';
      fprintf(stderr, "[infinigpu-perf]   segments/submit: max=%llu |%s\n",
              (unsigned long long)P.seg_max, buf);
   }

   fprintf(stderr, "[infinigpu-perf]   counters (per submit in parens):\n");
   for (int c = 0; c < IGPU_CNT_NCOUNTERS; c++) {
      if (!P.counter[c])
         continue;
      fprintf(stderr, "[infinigpu-perf]     %-16s %12llu  (%.2f)\n", COUNTER_NAME[c],
              (unsigned long long)P.counter[c], (double)P.counter[c] * per_submit);
   }

   fprintf(stderr, "[infinigpu-perf]   per workload kind (render-target geometry):\n");
   for (int i = 0; i <= P.kind_count; i++) {
      const struct kind *k = (i < P.kind_count) ? &P.kinds[i] : &P.other;
      if (k->segment.count == 0)
         continue;
      char label[32];
      if (i < P.kind_count)
         snprintf(label, sizeof label, "%ux%u", k->w, k->h);
      else
         snprintf(label, sizeof label, "(other)");
      fprintf(stderr,
              "[infinigpu-perf]     %-12s n=%-6llu seg p50=%7.1fµs p99=%8.1fµs | ioctl p50=%7.1fµs "
              "p95=%8.1fµs p99=%8.1fµs max=%8.1fµs | seg total=%7.1fms payload=%.1fMiB\n",
              label, (unsigned long long)k->segment.count,
              (double)hist_pct(&k->segment, 0.50) / 1e3, (double)hist_pct(&k->segment, 0.99) / 1e3,
              (double)hist_pct(&k->ioctl, 0.50) / 1e3, (double)hist_pct(&k->ioctl, 0.95) / 1e3,
              (double)hist_pct(&k->ioctl, 0.99) / 1e3, (double)k->ioctl.max_ns / 1e3,
              (double)k->segment.sum_ns / 1e6, (double)k->payload_bytes / (1024.0 * 1024.0));
   }
   fflush(stderr);

   perf_reset_locked();
}
