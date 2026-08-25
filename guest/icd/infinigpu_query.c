/*
 * Copyright 2026 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * VkQueryPool, derived from the recorded command stream.
 *
 * WHY THIS EXISTS
 * ===============
 * GL 3.0 cannot be reached without EXT_transform_feedback — it is a literal conjunct of Mesa's
 * ver_3_0 expression (main/version.c) — and EXT_transform_feedback is the only gate on two
 * query targets: glBeginQuery(GL_PRIMITIVES_GENERATED) and
 * glBeginQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN) (main/queryobj.c:529-538). Unlike the
 * occlusion targets, neither is listed in query_type_is_dummy() (main/queryobj.c:134-150), so
 * st does not short-circuit them: begin_query calls pipe->create_query for real, and zink turns
 * that into vkCreateQueryPool. The crash is welded to the GL version we advertise — no
 * capability we could withhold avoids it, because the capability that opens it is the one
 * ver_3_0 demands.
 *
 * WHY THE POOL MUST SUCCEED, NOT FAIL CLEANLY
 * ===========================================
 * The obvious first move — implement the entrypoint, return an error, let the stack degrade —
 * was tried and MEASURED, and it does not work. zink's caller does not check:
 *
 *     struct zink_query_pool *pool = find_or_allocate_qp(ctx, q, pool_idx, &vkq_needs_reset);
 *     if (pool->last_range == NUM_QUERIES) {          <-- zink_query.c:481-482
 *
 * find_or_allocate_qp returns NULL when vkCreateQueryPool fails, and that `pool->last_range`
 * dereferences it immediately. Refusing therefore only MOVES the segfault from our NULL
 * dispatch slot into libgallium — verified live: same SIGSEGV, now on the gdrv0 thread, and it
 * reproduces with GALLIUM_THREAD=0 so it is not a threaded-context artifact. The deeper check
 * further up (st guards `if (q->pq)`, main/queryobj.c:238) never gets a chance to run.
 *
 * So there are exactly two options: implement query pools, or ship a known crash on a core
 * GL 3.0 path. This file implements them.
 *
 * WHERE THE NUMBERS COME FROM
 * ===========================
 * The counters are computed guest-side from the command stream between vkCmdBeginQuery and
 * vkCmdEndQuery, not measured on the host. For what GL 3.1 can actually ask, that is not an
 * approximation — it is the same arithmetic the hardware would do:
 *
 *   PIPELINE_STATISTICS / CLIPPING_INVOCATIONS  — the primitives assembled by the draws inside
 *       the query. Exact: primitive count is a function of topology and vertex count, both of
 *       which we record per draw.
 *   PIPELINE_STATISTICS / GEOMETRY_SHADER_*     — zero. Exact, and exact for a structural
 *       reason: geometry shaders are GL 3.2, this driver forwards no geometry stage, so no
 *       geometry-shader primitive can exist.
 *   TRANSFORM_FEEDBACK_STREAM / written         — the assembled primitive count, same as `needed`.
 *       ABI 0.34 made capture REAL, so the old answer here (a hardcoded zero, justified by the
 *       commands being no-ops) became the wrong one the moment the varyings started landing: it
 *       reported "nothing was captured" about a capture that happened. Written == needed is exact for
 *       this driver's feature level — every primitive a draw assembles is captured, because the one
 *       thing that could make the two differ is running out of buffer, and the guest ICD forwards the
 *       buffer's own size so the host never captures past it. If a partial capture ever becomes
 *       reachable, this has to read the host's counter instead of counting primitives.
 *   TRANSFORM_FEEDBACK_STREAM / needed          — the assembled primitive count, as above.
 *
 * The one type this cannot serve honestly is OCCLUSION, which is a rasterisation measurement
 * with no CPU-side answer. It is unreachable today — zink derives caps->occlusion_query from
 * occlusionQueryPrecise (zink_screen.c:864), we report false, and st therefore treats
 * GL_SAMPLES_PASSED as a dummy query — so nothing exercises the path. It is still answered
 * CONSERVATIVELY rather than left to chance: a non-zero sample count, which drives the usual
 * "cull when zero samples passed" idiom towards drawing something it might have skipped. Wrong
 * in the direction that shows too much, never in the direction that hides geometry, and it says
 * so out loud once per process. Backing it properly means wrapping the replayed draws in a real
 * host VkQueryPool and DMA-ing the counter back the way the SSBO readback already does; that is
 * a wire ABI change and belongs with the host-side query work.
 *
 * TIMING. Vulkan makes results available after execution; these are known at record time, so a
 * caller can never wait longer than the spec allows and VK_QUERY_RESULT_WAIT_BIT is satisfied
 * immediately. Availability still flips only at vkCmdEndQuery, so a query that was reset and
 * not yet ended reports unavailable exactly as it should.
 */

#include "infinigpu_private.h"

#include "infinigpu_copy_bounds.h"
#include "infinigpu_query_model.h"

#include "vk_alloc.h"
#include "vk_log.h"

#include <string.h>

/* Vulkan writes pipeline-statistics counters in ascending bit order, one uint64 per requested bit. Reject
 * every query shape that the record-time model cannot represent before deriving allocation dimensions. */
static bool
infinigpu_query_pool_shape_supported(const VkQueryPoolCreateInfo *info, uint32_t *words)
{
   if (!info || !words || info->flags != 0 || info->queryCount == 0)
      return false;

   switch (info->queryType) {
   case VK_QUERY_TYPE_OCCLUSION:
      if (info->pipelineStatistics != 0)
         return false;
      *words = 1;
      return true;
   case VK_QUERY_TYPE_PIPELINE_STATISTICS:
      if (!infinigpu_query_pipeline_stats_supported(info->pipelineStatistics))
         return false;
      *words = util_bitcount(info->pipelineStatistics);
      return true;
   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
      if (info->pipelineStatistics != 0)
         return false;
      *words = 2;   /* numPrimitivesWritten, numPrimitivesNeeded */
      return true;
   default:
      return false;
   }
}

/* Primitives assembled from `vertices` under `topo`. The adjacency topologies are GL 3.2+ and
 * unreachable here, but they are counted correctly rather than falling into a wrong default. */
static uint64_t
infinigpu_primitives(VkPrimitiveTopology topo, uint32_t vertices)
{
   switch (topo) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return vertices;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      return vertices / 2;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return vertices >= 2 ? vertices - 1 : 0;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      return vertices / 3;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return vertices >= 3 ? vertices - 2 : 0;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
      return vertices / 4;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      return vertices >= 4 ? vertices - 3 : 0;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
      return vertices / 6;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      return vertices >= 6 ? (vertices - 4) / 2 : 0;
   case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
   default:
      return 0;
   }
}

/* Called from infinigpu_record_draw for every draw recorded while a query is open. */
void
infinigpu_query_count_draw(struct infinigpu_cmd_buffer *cmd, VkPrimitiveTopology topo,
                           uint32_t vertices, uint32_t instances)
{
   if (!cmd->query_pool)
      return;
   cmd->query_prims +=
      infinigpu_query_instanced_primitives(infinigpu_primitives(topo, vertices), instances);
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateQueryPool(VkDevice _device, const VkQueryPoolCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator, VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);

   if (!pQueryPool)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   *pQueryPool = VK_NULL_HANDLE;

   uint32_t words = 0;
   size_t values_size = 0;
   size_t availability_size = 0;
   if (!infinigpu_query_pool_shape_supported(pCreateInfo, &words) ||
       !infinigpu_query_pool_allocation_sizes(pCreateInfo->queryCount, words,
                                              &values_size, &availability_size))
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   const uint32_t count = pCreateInfo->queryCount;
   struct infinigpu_query_pool *pool =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pool), VK_OBJECT_TYPE_QUERY_POOL);
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   pool->values = vk_zalloc2(&dev->vk.alloc, pAllocator, values_size, 8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   pool->available = vk_zalloc2(&dev->vk.alloc, pAllocator, availability_size, 8,
                                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pool->values || !pool->available) {
      vk_free2(&dev->vk.alloc, pAllocator, pool->values);
      vk_free2(&dev->vk.alloc, pAllocator, pool->available);
      vk_object_free(&dev->vk, pAllocator, pool);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pool->type = pCreateInfo->queryType;
   pool->stats = pCreateInfo->pipelineStatistics;
   pool->words = words;
   pool->count = count;

   if (pCreateInfo->queryType == VK_QUERY_TYPE_OCCLUSION)
      IGPU_UNIMPLEMENTED_ONCE("occlusion queries",
                              "the sample count is a conservative non-zero, so occlusion "
                              "culling draws more than it needs to instead of hiding geometry");

   IGPU_TRACE("CreateQueryPool: type=%d count=%u words=%u", (int)pool->type, count, words);
   *pQueryPool = infinigpu_query_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroyQueryPool(VkDevice _device, VkQueryPool _pool,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_query_pool, pool, _pool);

   if (!pool)
      return;
   vk_free2(&dev->vk.alloc, pAllocator, pool->values);
   vk_free2(&dev->vk.alloc, pAllocator, pool->available);
   vk_object_free(&dev->vk, pAllocator, pool);
}

static void
infinigpu_query_reset(struct infinigpu_query_pool *pool, uint32_t first, uint32_t count)
{
   if (!infinigpu_counted_range_fits(pool->count, first, count))
      return;
   memset(&pool->values[(size_t)first * pool->words], 0,
          (size_t)count * pool->words * sizeof(uint64_t));
   memset(&pool->available[first], 0, count * sizeof(bool));
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_ResetQueryPool(VkDevice _device, VkQueryPool _pool, uint32_t firstQuery,
                         uint32_t queryCount)
{
   VK_FROM_HANDLE(infinigpu_query_pool, pool, _pool);
   if (pool)
      infinigpu_query_reset(pool, firstQuery, queryCount);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool _pool,
                            uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(infinigpu_query_pool, pool, _pool);
   /* The results are produced at record time, so the reset takes effect at record time too —
    * the same point in the stream the GPU would have applied it. Do not clear the slot whose
    * accumulator is open: a later matching end must publish one coherent begin/end bracket. */
   if (cmd && pool &&
       infinigpu_query_reset_allowed(cmd->query_pool != NULL, cmd->query_pool == pool,
                                     cmd->query_index, firstQuery, queryCount))
      infinigpu_query_reset(pool, firstQuery, queryCount);
}

/* Begin/end shared by the plain entrypoints and the INDEXED pair from VK_EXT_transform_feedback.
 * `stream` is the xfb vertex stream the indexed form names; 0 for the plain form, which is the only
 * stream anything here can answer for (see the end helper). */
static void
infinigpu_query_begin(struct infinigpu_cmd_buffer *cmd, struct infinigpu_query_pool *pool,
                      uint32_t query, bool indexed, uint32_t stream)
{
   if (!cmd || !pool || query >= pool->count ||
       !infinigpu_query_begin_allowed(cmd->query_pool != NULL))
      return;
   cmd->query_pool = pool;
   cmd->query_index = query;
   cmd->query_indexed = indexed;
   cmd->query_stream = stream;
   cmd->query_prims = 0;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBeginQuery(VkCommandBuffer commandBuffer, VkQueryPool _pool, uint32_t query,
                        VkQueryControlFlags flags)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(infinigpu_query_pool, pool, _pool);
   infinigpu_query_begin(cmd, pool, query, false, 0);
}

/* VK_EXT_transform_feedback's indexed begin — what zink uses for xfb-stream and primitives-generated
 * queries. It used to be an empty body justified by "query pools cannot be created at all", which was
 * true when it was written and has not been since: infinigpu_CreateQueryPool returns VK_SUCCESS,
 * including for VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT. Only the plain CmdEndQuery ever set
 * `available`, so a query begun and ended through the indexed pair never became available and
 * GetQueryPoolResults reported NOT_READY forever — a spin for any caller that waits on it. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool _pool, uint32_t query,
                                  VkQueryControlFlags flags, uint32_t index)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(infinigpu_query_pool, pool, _pool);
   infinigpu_query_begin(cmd, pool, query, true, index);
}

static void
infinigpu_query_end(struct infinigpu_cmd_buffer *cmd, struct infinigpu_query_pool *pool,
                    uint32_t query, bool indexed, uint32_t stream)
{
   if (!cmd || !pool || query >= pool->count ||
       !infinigpu_query_end_matches(cmd->query_pool != NULL, cmd->query_pool == pool,
                                    cmd->query_index, query, cmd->query_indexed, indexed,
                                    cmd->query_stream, stream))
      return;

   uint64_t *out = &pool->values[(size_t)query * pool->words];
   const uint64_t prims = cmd->query_prims;

   switch (pool->type) {
   case VK_QUERY_TYPE_PIPELINE_STATISTICS: {
      /* Ascending bit order, one word per requested statistic. Only the counters this driver
       * can know are filled; the rest stay zero, which is their true value for a pipeline with
       * no geometry or tessellation stage. */
      uint32_t w = 0;
      for (uint32_t bit = 0; bit < 32; bit++) {
         const VkQueryPipelineStatisticFlags f = 1u << bit;
         if (!(pool->stats & f))
            continue;
         if (f == VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT ||
             f == VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT)
            out[w] = prims;
         w++;
      }
      break;
   }
   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
      /* ABI 0.34: `written` == `needed`. This used to be a hardcoded 0 on the grounds that capture
       * was a no-op — true then, and the wrong answer the moment the varyings started landing, since
       * it reported "nothing was captured" about a capture that happened. The two counts can only
       * diverge if a capture runs out of buffer, and they cannot here: the guest forwards each
       * buffer's own size and the host never captures past it. If a partial capture becomes
       * reachable, this must read the host's counter rather than counting primitives.
       *
       * Only stream 0 sees any: nothing here emits to a non-zero vertex stream (that takes a geometry
       * shader, which this driver does not remote), so zero is the true answer for those rather than
       * a stand-in. */
      out[0] = cmd->query_stream == 0 ? prims : 0;
      out[1] = out[0];
      break;
   case VK_QUERY_TYPE_OCCLUSION:
      /* Conservative: "something passed". See the header comment — this is the one type whose
       * honest answer needs the host, and it is answered in the safe direction until it has one. */
      out[0] = prims ? prims : 1;
      break;
   default:
      out[0] = prims;
      break;
   }

   pool->available[query] = true;
   cmd->query_pool = NULL;
   cmd->query_index = 0;
   cmd->query_indexed = false;
   cmd->query_prims = 0;
   cmd->query_stream = 0;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdEndQuery(VkCommandBuffer commandBuffer, VkQueryPool _pool, uint32_t query)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(infinigpu_query_pool, pool, _pool);
   infinigpu_query_end(cmd, pool, query, false, 0);
}

/* The indexed end — see infinigpu_CmdBeginQueryIndexedEXT. The pool, query, indexed form, and stream
 * must all match the active begin before its accumulator can be published. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool _pool, uint32_t query,
                                uint32_t index)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(infinigpu_query_pool, pool, _pool);
   infinigpu_query_end(cmd, pool, query, true, index);
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_GetQueryPoolResults(VkDevice _device, VkQueryPool _pool, uint32_t firstQuery,
                              uint32_t queryCount, size_t dataSize, void *pData,
                              VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_query_pool, pool, _pool);

   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   const bool w64 = (flags & VK_QUERY_RESULT_64_BIT) != 0;
   const size_t esz = w64 ? sizeof(uint64_t) : sizeof(uint32_t);
   const bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
   const size_t result_size = esz * (pool->words + (with_avail ? 1u : 0u));
   if (!pData || !infinigpu_query_result_span_fits(pool->count, firstQuery, queryCount,
                                                   dataSize, 0, stride, result_size))
      return vk_error(dev, VK_ERROR_UNKNOWN);

   VkResult ret = VK_SUCCESS;

   for (uint32_t i = 0; i < queryCount; i++) {
      const uint32_t q = firstQuery + i;
      char *dst = (char *)pData + (size_t)i * stride;

      const bool avail = pool->available[q];
      const bool partial = (flags & VK_QUERY_RESULT_PARTIAL_BIT) != 0;
      if (!avail && !partial) {
         /* Results are known at record time, so WAIT_BIT is already satisfied for anything that
          * was ended; an unavailable query here was never ended and waiting cannot change that.
          * WITH_AVAILABILITY still writes its status word below, but does not make counter bytes
          * writable or turn the aggregate host result into success. */
         ret = VK_NOT_READY;
      }

      if (infinigpu_query_result_values_writable(avail, partial)) {
         for (uint32_t w = 0; w < pool->words; w++) {
            const uint64_t v = avail ? pool->values[(size_t)q * pool->words + w] : 0;
            if (w64)
               memcpy(dst + (size_t)w * esz, &v, sizeof(uint64_t));
            else {
               const uint32_t v32 = (uint32_t)MIN2(v, (uint64_t)UINT32_MAX);
               memcpy(dst + (size_t)w * esz, &v32, sizeof(uint32_t));
            }
         }
      }
      if (with_avail) {
         const uint64_t a = avail ? 1 : 0;
         if (w64)
            memcpy(dst + (size_t)pool->words * esz, &a, sizeof(uint64_t));
         else {
            const uint32_t a32 = (uint32_t)a;
            memcpy(dst + (size_t)pool->words * esz, &a32, sizeof(uint32_t));
         }
      }
   }
   return ret;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer, VkQueryPool _pool,
                                  uint32_t firstQuery, uint32_t queryCount, VkBuffer _dst,
                                  VkDeviceSize dstOffset, VkDeviceSize stride,
                                  VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(infinigpu_query_pool, pool, _pool);
   VK_FROM_HANDLE(infinigpu_buffer, dst, _dst);

   /* This one MUST write: the destination is app-visible memory the app reads afterwards, so
    * leaving it untouched would be indistinguishable from a stale-data bug. Results are known at
    * record time, so the copy happens here — the same point in the stream the GPU would do it. */
   if (!pool || !dst || !dst->map)
      return;

   const bool w64 = (flags & VK_QUERY_RESULT_64_BIT) != 0;
   const size_t esz = w64 ? sizeof(uint64_t) : sizeof(uint32_t);
   const bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
   const uint32_t words = pool->words + (with_avail ? 1 : 0);
   const uint64_t result_size = (uint64_t)words * esz;
   if (!infinigpu_query_result_span_fits(pool->count, firstQuery, queryCount,
                                         dst->total_size, dstOffset, stride, result_size))
      return;

   for (uint32_t i = 0; i < queryCount; i++) {
      const uint32_t q = firstQuery + i;
      const uint64_t at = (uint64_t)dstOffset + (uint64_t)i * stride;
      char *out = (char *)dst->map + at;
      const bool avail = pool->available[q];
      const bool partial = (flags & VK_QUERY_RESULT_PARTIAL_BIT) != 0;

      if (infinigpu_query_result_values_writable(avail, partial)) {
         for (uint32_t w = 0; w < pool->words; w++) {
            const uint64_t v = avail ? pool->values[(size_t)q * pool->words + w] : 0;
            if (w64)
               memcpy(out + (size_t)w * esz, &v, sizeof(uint64_t));
            else {
               const uint32_t v32 = (uint32_t)MIN2(v, (uint64_t)UINT32_MAX);
               memcpy(out + (size_t)w * esz, &v32, sizeof(uint32_t));
            }
         }
      }
      if (with_avail) {
         const uint64_t a = avail ? 1 : 0;
         if (w64)
            memcpy(out + (size_t)pool->words * esz, &a, sizeof(uint64_t));
         else {
            const uint32_t a32 = (uint32_t)a;
            memcpy(out + (size_t)pool->words * esz, &a32, sizeof(uint32_t));
         }
      }
   }
}

/* Timestamps stay unimplemented on purpose and cannot be reached: timestampValidBits is 0 (see
 * infinigpu_GetPhysicalDeviceQueueFamilyProperties2), which is what keeps EXT_timer_query
 * unexposed, so no GL path produces one. The slots are filled rather than left NULL because
 * that reasoning depends on a limit we might raise. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdWriteTimestamp(VkCommandBuffer commandBuffer, VkPipelineStageFlagBits pipelineStage,
                            VkQueryPool queryPool, uint32_t query)
{
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdWriteTimestamp2(VkCommandBuffer commandBuffer, VkPipelineStageFlags2 stage,
                             VkQueryPool queryPool, uint32_t query)
{
}
