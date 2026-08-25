/*
 * Copyright 2026 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * Guest-side pipeline-statistics capabilities shared by the ICD and focused tests.
 */
#ifndef INFINIGPU_QUERY_MODEL_H
#define INFINIGPU_QUERY_MODEL_H

#include <stdbool.h>
#include <stdint.h>

/* Vulkan's core VkQueryPipelineStatisticFlagBits values, named locally so this pure predicate remains
 * independently testable without pulling Mesa's generated Vulkan include graph into the native test. */
#define INFINIGPU_QUERY_STAT_IA_PRIMITIVES UINT32_C(0x00000002)
#define INFINIGPU_QUERY_STAT_VERTEX_INVOCATIONS UINT32_C(0x00000004)
#define INFINIGPU_QUERY_STAT_GEOMETRY_INVOCATIONS UINT32_C(0x00000008)
#define INFINIGPU_QUERY_STAT_GEOMETRY_PRIMITIVES UINT32_C(0x00000010)
#define INFINIGPU_QUERY_STAT_CLIPPING_INVOCATIONS UINT32_C(0x00000020)
#define INFINIGPU_QUERY_STAT_CLIPPING_PRIMITIVES UINT32_C(0x00000040)
#define INFINIGPU_QUERY_STAT_TESS_CONTROL_PATCHES UINT32_C(0x00000100)
#define INFINIGPU_QUERY_STAT_TESS_EVALUATION_INVOCATIONS UINT32_C(0x00000200)

/* Primitive assembly gives exact input-assembly and clipping-invocation counts. Geometry and
 * tessellation stages are not exposed, so their counters are exactly zero. Clipping output depends
 * on host clip-stage results and therefore cannot be answered by the record-time model. */
#define INFINIGPU_QUERY_PIPELINE_STATS_SUPPORTED                                               \
   (INFINIGPU_QUERY_STAT_IA_PRIMITIVES | INFINIGPU_QUERY_STAT_GEOMETRY_INVOCATIONS |           \
    INFINIGPU_QUERY_STAT_GEOMETRY_PRIMITIVES | INFINIGPU_QUERY_STAT_CLIPPING_INVOCATIONS |     \
    INFINIGPU_QUERY_STAT_TESS_CONTROL_PATCHES |                                                \
    INFINIGPU_QUERY_STAT_TESS_EVALUATION_INVOCATIONS)

/* Vulkan's pipelineStatisticsQuery feature is all-or-nothing: true permits every core statistic,
 * including vertex, clipping-output, and fragment counters that this record-time model cannot know.
 * Keep the feature false while still allowing the exact internal subset above for zink's
 * primitives-generated fallback. */
#define INFINIGPU_QUERY_PIPELINE_STATISTICS_FEATURE false

static inline bool
infinigpu_query_pipeline_stats_supported(uint32_t stats)
{
   return stats != 0 && (stats & ~INFINIGPU_QUERY_PIPELINE_STATS_SUPPORTED) == 0;
}

/* The command buffer has one query accumulator. A second begin must not replace it, and an end may
 * publish that accumulator only when it exactly identifies the begin that opened it. Keeping this
 * predicate independent of Vulkan/Mesa types makes malformed lifecycle transitions directly testable. */
/* Query brackets belong to one command-buffer recording. Resetting or beginning a new recording
 * abandons an unmatched bracket rather than letting its pool pointer and tally leak into later draws.
 * Keep the complete reset in one macro so the real command-buffer state and the standalone model test
 * cannot accidentally omit a newly added accumulator field. */
#define INFINIGPU_QUERY_ACCUMULATOR_RESET(state) \
   do {                                          \
      (state)->query_pool = 0;                   \
      (state)->query_index = 0;                  \
      (state)->query_indexed = false;            \
      (state)->query_stream = 0;                 \
      (state)->query_prims = 0;                  \
   } while (0)

static inline bool
infinigpu_query_begin_allowed(bool active)
{
   return !active;
}

static inline bool
infinigpu_query_end_matches(bool active, bool pool_matches, uint32_t active_query,
                            uint32_t query, bool active_indexed, bool indexed,
                            uint32_t active_stream, uint32_t stream)
{
   return active && pool_matches && active_query == query && active_indexed == indexed &&
          active_stream == stream;
}

/* A command-buffer reset may touch any inactive pool/range, but must not invalidate the slot whose
 * accumulator is currently open on that command buffer. The subtraction form avoids first+count
 * overflow; callers separately validate that the reset range fits the pool. */
static inline bool
infinigpu_query_reset_allowed(bool active, bool pool_matches, uint32_t active_query,
                              uint32_t first, uint32_t count)
{
   return !active || !pool_matches || active_query < first || active_query - first >= count;
}

#endif /* INFINIGPU_QUERY_MODEL_H */
