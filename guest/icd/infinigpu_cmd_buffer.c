/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * VkCommandBuffer — DIRECT-record model (not lavapipe's enqueue/replay). Cmd*
 * calls accumulate state (bound pipeline, color attachment, draw, deferred
 * copies) into infinigpu_cmd_buffer; the real GPU work happens synchronously in
 * infinigpu_queue_submit (infinigpu_sync.c) via DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED.
 * Cribbed from lavapipe (lvp_cmd_buffer.c). Cmd{SetViewport,SetScissor,
 * BeginRenderPass2,...} are left to vk_common backfills (lite runtime).
 */

#include "infinigpu_private.h"
#include "infinigpu_forwarded.h"

#include <string.h>

#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"

static void
infinigpu_cmd_reset_state(struct infinigpu_cmd_buffer *cmd)
{
   cmd->bound_pipeline = NULL;
   cmd->color_att = NULL;
   cmd->has_clear = false;
   cmd->draw_vertex_count = 0;
   cmd->draw_count = 0;
   cmd->vbuf = NULL;
   cmd->vbuf_offset = 0;
   memset(cmd->vbufs, 0, sizeof(cmd->vbufs));
   memset(cmd->vbuf_offsets, 0, sizeof(cmd->vbuf_offsets));
   memset(cmd->vbuf_strides, 0, sizeof(cmd->vbuf_strides));
   cmd->ibuf = NULL;
   cmd->ibuf_offset = 0;
   cmd->index_type = INFINIGPU_INDEX_TYPE_U16;
   cmd->has_dyn_viewport = false;
   cmd->has_dyn_scissor = false;
   cmd->dyn_set_mask = 0; /* EDS1 dynamic-state values are per-recording; drop them on reset */
   cmd->push_const_len = 0;
   memset(cmd->bound_desc_sets, 0, sizeof(cmd->bound_desc_sets));
   memset(&cmd->desc_snap, 0, sizeof(cmd->desc_snap));
   cmd->upload_count = 0;
   cmd->copy_count = 0;
   cmd->image_copy_count = 0;
   cmd->pass_count = 0;
   cmd->cur_pass_draw_start = 0;
   cmd->seg_open = false;
   cmd->pass_seg_first = 0;
   cmd->pass_first_pending = true;
   /* Pass residency defaults to "one submit IS the whole pass" — the pre-0.18 wire shape (the host
    * reads the target from guest RAM and writes it back on every submit). The no-recorded-pass submit
    * fallback rides on exactly this, so it must never be left unset. */
   cmd->first_in_pass = true;
   cmd->last_in_pass = true;
}

/* The viewport in effect for a draw: the last CmdSetViewport, else all-zero so the host falls back
 * to the full render target (its `viewport[2] == 0` convention). */
static void
infinigpu_current_viewport(const struct infinigpu_cmd_buffer *cmd, float out[4])
{
   if (cmd->has_dyn_viewport) {
      memcpy(out, cmd->dyn_viewport, sizeof(float) * 4);
   } else {
      out[0] = out[1] = out[2] = out[3] = 0.0f;
   }
}

/* The scissor in effect for a draw: the last CmdSetScissor, else all-zero so the host falls back to
 * the full render target (its `scissor[2] == 0` convention, mirroring the viewport's). */
static void
infinigpu_current_scissor(const struct infinigpu_cmd_buffer *cmd, int32_t out[4])
{
   if (cmd->has_dyn_scissor) {
      memcpy(out, cmd->dyn_scissor, sizeof(int32_t) * 4);
   } else {
      out[0] = out[1] = out[2] = out[3] = 0;
   }
}

static void
infinigpu_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd)
{
   struct infinigpu_cmd_buffer *cmd =
      container_of(vk_cmd, struct infinigpu_cmd_buffer, vk);
   vk_command_buffer_finish(&cmd->vk);
   vk_free(&cmd->vk.pool->alloc, cmd);
}

static VkResult
infinigpu_create_cmd_buffer(struct vk_command_pool *pool,
                            VkCommandBufferLevel level,
                            struct vk_command_buffer **cmd_buffer_out)
{
   struct infinigpu_device *device =
      container_of(pool->base.device, struct infinigpu_device, vk);
   struct infinigpu_cmd_buffer *cmd =
      vk_alloc(&pool->alloc, sizeof(*cmd), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (cmd == NULL)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result =
      vk_command_buffer_init(pool, &cmd->vk, &infinigpu_cmd_buffer_ops, level);
   if (result != VK_SUCCESS) {
      vk_free(&pool->alloc, cmd);
      return result;
   }
   cmd->device = device;
   infinigpu_cmd_reset_state(cmd);

   *cmd_buffer_out = &cmd->vk;
   return VK_SUCCESS;
}

static void
infinigpu_reset_cmd_buffer(struct vk_command_buffer *vk_cmd,
                           UNUSED VkCommandBufferResetFlags flags)
{
   struct infinigpu_cmd_buffer *cmd =
      container_of(vk_cmd, struct infinigpu_cmd_buffer, vk);
   infinigpu_cmd_reset_state(cmd);
   vk_command_buffer_reset(&cmd->vk);
}

const struct vk_command_buffer_ops infinigpu_cmd_buffer_ops = {
   .create = infinigpu_create_cmd_buffer,
   .reset = infinigpu_reset_cmd_buffer,
   .destroy = infinigpu_cmd_buffer_destroy,
};

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                             const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   infinigpu_cmd_reset_state(cmd);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   return vk_command_buffer_end(&cmd->vk);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBindPipeline(VkCommandBuffer commandBuffer,
                          VkPipelineBindPoint pipelineBindPoint, VkPipeline pipeline)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS)
      cmd->bound_pipeline = infinigpu_pipeline_from_handle(pipeline);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBeginRendering(VkCommandBuffer commandBuffer,
                            const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);

   cmd->render_area = pRenderingInfo->renderArea;
   cmd->color_att = NULL;
   cmd->has_clear = false;
   /* This pass's draws begin at the current tail of the shared draw list. */
   cmd->cur_pass_draw_start = cmd->draw_count;
   /* PASS RESIDENCY: this pass's segments begin at the current tail of passes[], and none has been
    * emitted yet — so the next segment opened is the one that seeds the host-resident target. */
   cmd->pass_seg_first = cmd->pass_count;
   cmd->pass_first_pending = true;

   if (pRenderingInfo->colorAttachmentCount >= 1) {
      const VkRenderingAttachmentInfo *att = &pRenderingInfo->pColorAttachments[0];
      cmd->color_att = infinigpu_image_view_from_handle(att->imageView);
      if (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         cmd->clear_value = att->clearValue.color;
         cmd->has_clear = true;
      }
   }
}

/* Resolve the currently bound descriptor sets into VALUES: the images/buffers they point at RIGHT NOW,
 * in the exact order the submit-time gather (infinigpu_sync.c) forwards them. Capturing the set
 * POINTERS is not enough — zink rewrites and recycles set objects between the record and the submit,
 * so a segment that only holds pointers gathers whatever those sets were rebuilt into later (see
 * struct infinigpu_desc_snapshot). Zeroed first so the whole struct — padding included — is
 * memcmp-able by infinigpu_state_differs. */
void
infinigpu_capture_bindings(const struct infinigpu_cmd_buffer *cmd,
                           struct infinigpu_desc_snapshot *snap)
{
   memset(snap, 0, sizeof(*snap));

   /* Textures: gather each set's image slots in set order (so the cap drops the same tail the gather
    * always dropped), then insertion-sort by (set, binding) — N <= 8. ORDERING IS THE CONTRACT: the
    * wire carries no per-texture (set, binding), so the host maps forwarded texture i onto the i-th
    * sampler its SPIR-V reflection finds in that same order. A slot with no view, or a view with no
    * image, is legal (a set zink is half-way through rebuilding) and is KEPT with a NULL image — it
    * forwards a placeholder at ITS index rather than shifting every later texture onto the wrong
    * sampler. */
   uint32_t n = 0;
   for (uint32_t s = 0; s < INFINIGPU_MAX_BOUND_SETS && n < INFINIGPU_MAX_SET_TEXTURES; s++) {
      const struct infinigpu_descriptor_set *ds = cmd->bound_desc_sets[s];
      if (!ds)
         continue;
      for (uint32_t i = 0; i < ds->texture_count && n < INFINIGPU_MAX_SET_TEXTURES; i++) {
         const struct infinigpu_desc_texture *t = &ds->textures[i];
         snap->textures[n].image = t->image ? t->image->image : NULL;
         snap->textures[n].sampler = t->sampler;
         snap->textures[n].set = s;
         snap->textures[n].binding = t->binding;
         n++;
      }
   }
   for (uint32_t i = 1; i < n; i++) {
      const struct infinigpu_bound_texture key = snap->textures[i];
      uint32_t j = i;
      while (j > 0 && (snap->textures[j - 1].set > key.set ||
                       (snap->textures[j - 1].set == key.set &&
                        snap->textures[j - 1].binding > key.binding))) {
         snap->textures[j] = snap->textures[j - 1];
         j--;
      }
      snap->textures[j] = key;
   }
   snap->texture_count = n;

   /* UBOs: flattened in (set index, slot) order, the same walk the gather did. Slots are copied
    * field-by-field (never a struct assignment — that would carry the source's padding into a buffer
    * we need to memcmp) and verbatim, INCLUDING an unwritten slot: submit still applies the same
    * map/offset/range validity, so an unusable one is skipped exactly where it always was. */
   for (uint32_t s = 0; s < INFINIGPU_MAX_BOUND_SETS && snap->ubo_count < INFINIGPU_MAX_SET_UBOS; s++) {
      const struct infinigpu_descriptor_set *ds = cmd->bound_desc_sets[s];
      if (!ds)
         continue;
      for (uint32_t i = 0; i < ds->ubo_count && snap->ubo_count < INFINIGPU_MAX_SET_UBOS; i++) {
         struct infinigpu_desc_ubo *u = &snap->ubos[snap->ubo_count++];
         u->buffer = ds->ubos[i].buffer;
         u->offset = ds->ubos[i].offset;
         u->range = ds->ubos[i].range;
         u->binding = ds->ubos[i].binding;
      }
   }

   /* SSBO: the wire carries exactly one, so the first bound set holding one wins (submit validates it,
    * as it did before — a set whose SSBO turns out unusable no longer lets a later set's take its
    * place, which is the price of resolving at record time). */
   for (uint32_t s = 0; s < INFINIGPU_MAX_BOUND_SETS; s++) {
      const struct infinigpu_descriptor_set *ds = cmd->bound_desc_sets[s];
      if (!ds || !ds->ssbo_buffer)
         continue;
      snap->ssbo_buffer = ds->ssbo_buffer;
      snap->ssbo_offset = ds->ssbo_offset;
      snap->ssbo_range = ds->ssbo_range;
      snap->ssbo_binding = ds->ssbo_binding;
      break;
   }
}

/* Capture the command buffer's CURRENT bound state into `p` (everything a forwarded submit needs
 * except the draw range, which the caller owns). Used to open a draw segment — see
 * `infinigpu_cmd_buffer::seg_state`. */
static void
infinigpu_capture_state(const struct infinigpu_cmd_buffer *cmd, struct infinigpu_render_pass *p)
{
   p->color_att = cmd->color_att;
   p->render_area = cmd->render_area;
   p->clear_value = cmd->clear_value;
   p->has_clear = cmd->has_clear;
   p->bound_pipeline = cmd->bound_pipeline;
   p->draw_vertex_count = cmd->draw_vertex_count;
   p->vbuf = cmd->vbuf;
   p->vbuf_offset = cmd->vbuf_offset;
   memcpy(p->vbufs, cmd->vbufs, sizeof(p->vbufs));
   memcpy(p->vbuf_offsets, cmd->vbuf_offsets, sizeof(p->vbuf_offsets));
   memcpy(p->vbuf_strides, cmd->vbuf_strides, sizeof(p->vbuf_strides));
   p->ibuf = cmd->ibuf;
   p->ibuf_offset = cmd->ibuf_offset;
   p->index_type = cmd->index_type;
   p->has_dyn_viewport = cmd->has_dyn_viewport;
   memcpy(p->dyn_viewport, cmd->dyn_viewport, sizeof(p->dyn_viewport));
   p->dyn_set_mask = cmd->dyn_set_mask;
   p->dyn_cull_mode = cmd->dyn_cull_mode;
   p->dyn_front_face = cmd->dyn_front_face;
   p->dyn_depth_test = cmd->dyn_depth_test;
   p->dyn_depth_write = cmd->dyn_depth_write;
   p->dyn_depth_compare = cmd->dyn_depth_compare;
   p->dyn_topology = cmd->dyn_topology;
   p->push_const_len = cmd->push_const_len;
   memcpy(p->push_const, cmd->push_const, sizeof(p->push_const));
   memcpy(p->bound_desc_sets, cmd->bound_desc_sets, sizeof(p->bound_desc_sets));
   /* ...and what those sets RESOLVE to right now. Submit reads this snapshot, not the sets. */
   infinigpu_capture_bindings(cmd, &p->desc_snap);
}

/* Does the live bound state differ from the open segment's captured state in any way that changes what
 * a forwarded submit would render? Compares exactly the fields the submit encoder reads: the pipeline
 * (shaders + static state), every vertex binding (buffer/offset/stride — this is what the top-bar bug
 * hinged on), the index buffer, EVERY bound descriptor set (textures/UBOs/SSBO — rebinding just the
 * sampler set between two draws has to split the segment), push constants and the EDS1 dynamic state.
 * The colour attachment/render area are per-pass and deliberately NOT compared. */
static bool
infinigpu_state_differs(const struct infinigpu_cmd_buffer *cmd,
                        const struct infinigpu_render_pass *p)
{
   if (cmd->bound_pipeline != p->bound_pipeline)
      return true;
   if (memcmp(cmd->bound_desc_sets, p->bound_desc_sets, sizeof(p->bound_desc_sets)) != 0)
      return true;
   /* Matching set POINTERS are NOT matching state: zink rewrites a set in place and rebinds the same
    * object for the next draw, so two draws can share every pointer and still resolve to different
    * textures. Compare what the sets resolve to NOW against what the open segment captured — this is
    * the split that keeps a later draw's atlas out of an earlier draw's quad. Both snapshots are fully
    * zeroed before being filled, so the memcmp over padding is well-defined. */
   struct infinigpu_desc_snapshot live;
   infinigpu_capture_bindings(cmd, &live);
   if (memcmp(&live, &p->desc_snap, sizeof(live)) != 0)
      return true;
   if (memcmp(cmd->vbufs, p->vbufs, sizeof(p->vbufs)) != 0 ||
       memcmp(cmd->vbuf_offsets, p->vbuf_offsets, sizeof(p->vbuf_offsets)) != 0 ||
       memcmp(cmd->vbuf_strides, p->vbuf_strides, sizeof(p->vbuf_strides)) != 0)
      return true;
   if (cmd->ibuf != p->ibuf || cmd->ibuf_offset != p->ibuf_offset ||
       cmd->index_type != p->index_type)
      return true;
   if (cmd->push_const_len != p->push_const_len ||
       memcmp(cmd->push_const, p->push_const, cmd->push_const_len) != 0)
      return true;
   if (cmd->dyn_set_mask != p->dyn_set_mask || cmd->dyn_cull_mode != p->dyn_cull_mode ||
       cmd->dyn_front_face != p->dyn_front_face || cmd->dyn_depth_test != p->dyn_depth_test ||
       cmd->dyn_depth_write != p->dyn_depth_write ||
       cmd->dyn_depth_compare != p->dyn_depth_compare || cmd->dyn_topology != p->dyn_topology)
      return true;
   if (cmd->has_dyn_viewport != p->has_dyn_viewport ||
       memcmp(cmd->dyn_viewport, p->dyn_viewport, sizeof(p->dyn_viewport)) != 0)
      return true;
   return false;
}

/* Close the open draw segment: append its captured state + draw range to passes[]. Fail-closed on
 * overflow so a runaway segment count fails the submit rather than silently dropping renders.
 *
 * PASS RESIDENCY: the appended segment carries the `first_in_pass` stamped when it was OPENED, and
 * `last_in_pass = false` — a closing segment is never the pass's last one from here (only
 * CmdEndRendering knows that, and it stamps the final entry). Fail-safe on the overflow path: the
 * segment is dropped and the submit already fails, so no half-stamped pass reaches the host. */
static void
infinigpu_close_segment(struct infinigpu_cmd_buffer *cmd)
{
   if (!cmd->seg_open)
      return;
   cmd->seg_open = false;
   if (cmd->pass_count >= INFINIGPU_MAX_RENDER_PASSES) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   struct infinigpu_render_pass *p = &cmd->passes[cmd->pass_count++];
   *p = cmd->seg_state;
   p->draw_count = cmd->draw_count - p->draw_start;
   p->last_in_pass = false;
   cmd->cur_pass_draw_start = cmd->draw_count;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdEndRendering(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);

   /* Close this pass's last open draw segment so submit forwards it to THIS pass's attachment,
    * independently of later passes in the same command buffer (a compositor renders several offscreen
    * FBOs then the scanout composite — each must land on its own image). */
   infinigpu_close_segment(cmd);

   /* A pass that only clears (no draws) still has to reach the host, or an FBO that content clears and
    * then samples keeps stale pixels. Emit a draw-less entry carrying just the clear. */
   if (cmd->has_clear) {
      if (cmd->pass_count >= INFINIGPU_MAX_RENDER_PASSES) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      struct infinigpu_render_pass *p = &cmd->passes[cmd->pass_count++];
      infinigpu_capture_state(cmd, p);
      p->draw_start = cmd->draw_count;
      p->draw_count = 0;
      /* A pass that still has a pending clear here had no segment to consume it, so this entry IS its
       * first segment. It is also its last, but the stamp below owns that (it is the one place that
       * decides which entry closes the pass, whatever produced it). */
      p->first_in_pass = cmd->pass_first_pending;
      p->last_in_pass = false;
      cmd->pass_first_pending = false;
   }

   /* PASS RESIDENCY: whichever segment landed last is the one that closes the pass — it is the only
    * submit that DMAs the finished target back into guest RAM. If this pass emitted no segment at all
    * (no draws, no clear) there is nothing to stamp and nothing to write back. */
   if (cmd->pass_count > cmd->pass_seg_first)
      cmd->passes[cmd->pass_count - 1].last_in_pass = true;
   cmd->pass_seg_first = cmd->pass_count;
   cmd->pass_first_pending = true;

   /* The next pass's draws start after this pass's; the per-pass clear is consumed. */
   cmd->cur_pass_draw_start = cmd->draw_count;
   cmd->has_clear = false;
}

/* Append a recorded draw to the multi-draw list (shared by CmdDraw + CmdDrawIndexed). Silently caps
 * at INFINIGPU_MAX_DRAWS — a command buffer with more draws than that overflows the static list; we
 * flag it so the submit fails closed rather than dropping geometry. */
static void
infinigpu_record_draw(struct infinigpu_cmd_buffer *cmd, uint32_t count,
                      uint32_t instance_count, uint32_t first, int32_t vertex_offset,
                      bool indexed)
{
   if (cmd->draw_count >= INFINIGPU_MAX_DRAWS) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   /* Segment on state change (item-6 gate 6): a draw is forwarded with the state it was RECORDED
    * under, not with whatever happened to be bound when the pass ended. If the live state no longer
    * matches the open segment's, close that segment first — its draws all shared the captured state.
    * The clear belongs to the FIRST segment of the pass only; later segments must preserve what the
    * earlier ones drew (the host is told via the load-op variant at submit). */
   if (cmd->seg_open && infinigpu_state_differs(cmd, &cmd->seg_state))
      infinigpu_close_segment(cmd);
   if (!cmd->seg_open) {
      infinigpu_capture_state(cmd, &cmd->seg_state);
      cmd->seg_state.draw_start = cmd->draw_count;
      cmd->seg_state.draw_count = 0;
      /* PASS RESIDENCY: the first segment opened after CmdBeginRendering is the one the host seeds
       * the resident target from (a full DMA read of the guest target when the pass LOADs); every
       * later one draws straight onto what its predecessors left there. `last_in_pass` can only be
       * known at CmdEndRendering, so it stays false until then. */
      cmd->seg_state.first_in_pass = cmd->pass_first_pending;
      cmd->seg_state.last_in_pass = false;
      cmd->pass_first_pending = false;
      cmd->seg_open = true;
      cmd->has_clear = false;   /* consumed by this segment; later ones load instead of clearing */
   }
   struct infinigpu_draw *d = &cmd->draws[cmd->draw_count++];
   d->count = count;
   d->instance_count = instance_count;
   d->first = first;
   d->vertex_offset = vertex_offset;
   d->indexed = indexed;
   infinigpu_current_viewport(cmd, d->viewport);
   /* Per-draw like the viewport (Cogl changes its clip rect between draws of one pass), so it is
    * sampled here and deliberately absent from infinigpu_state_differs — a new clip must not split
    * the segment. */
   infinigpu_current_scissor(cmd, d->scissor);
   /* Kept for the bufferless fallback (no vertex buffer bound): the last non-indexed vertexCount.
    * The segment captured its state BEFORE this draw was appended, so refresh its copy too — the
    * bufferless path must see THIS draw's vertex count, not the previous segment's. */
   if (!indexed) {
      cmd->draw_vertex_count = count;
      if (cmd->seg_open)
         cmd->seg_state.draw_vertex_count = count;
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
                  uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   /* Record the draw; a single forwarded submit replays the bound pipeline's shaders over the
    * bound vertex buffer (or SM-generated vertices if none) at submit time. */
   infinigpu_record_draw(cmd, vertexCount, instanceCount, firstVertex, 0, false);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                         uint32_t instanceCount, uint32_t firstIndex,
                         int32_t vertexOffset, uint32_t firstInstance)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   infinigpu_record_draw(cmd, indexCount, instanceCount, firstIndex, vertexOffset, true);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                                uint32_t bindingCount, const VkBuffer *pBuffers,
                                const VkDeviceSize *pOffsets, const VkDeviceSize *pSizes,
                                const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   /* Capture EVERY binding — the submit-time gather repacks them into the single interleaved wire buffer.
    * pStrides (EDS/VK_EXT_extended_dynamic_state) overrides the pipeline's static stride when present. */
   for (uint32_t i = 0; i < bindingCount; i++) {
      uint32_t b = firstBinding + i;
      if (b >= INFINIGPU_MAX_VBINDINGS)
         continue;
      cmd->vbufs[b] = pBuffers ? infinigpu_buffer_from_handle(pBuffers[i]) : NULL;
      cmd->vbuf_offsets[b] = pOffsets ? pOffsets[i] : 0;
      cmd->vbuf_strides[b] = pStrides ? (uint32_t)pStrides[i] : 0;
      if (b == 0) {
         cmd->vbuf = cmd->vbufs[0];         /* legacy binding-0 alias (trace + has-vbuf gate) */
         cmd->vbuf_offset = cmd->vbuf_offsets[0];
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBindIndexBuffer2(VkCommandBuffer commandBuffer, VkBuffer buffer,
                              VkDeviceSize offset, VkDeviceSize size, VkIndexType indexType)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   cmd->ibuf = infinigpu_buffer_from_handle(buffer);
   cmd->ibuf_offset = offset;
   cmd->index_type = (indexType == VK_INDEX_TYPE_UINT32) ? INFINIGPU_INDEX_TYPE_U32
                                                         : INFINIGPU_INDEX_TYPE_U16;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetViewport(VkCommandBuffer commandBuffer, uint32_t firstViewport,
                         uint32_t viewportCount, const VkViewport *pViewports)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   /* We forward a single viewport per draw; capture viewport 0. */
   if (firstViewport == 0 && viewportCount >= 1) {
      cmd->dyn_viewport[0] = pViewports[0].x;
      cmd->dyn_viewport[1] = pViewports[0].y;
      cmd->dyn_viewport[2] = pViewports[0].width;
      cmd->dyn_viewport[3] = pViewports[0].height;
      cmd->has_dyn_viewport = true;
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetViewportWithCount(VkCommandBuffer commandBuffer, uint32_t viewportCount,
                                  const VkViewport *pViewports)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (viewportCount >= 1) {
      cmd->dyn_viewport[0] = pViewports[0].x;
      cmd->dyn_viewport[1] = pViewports[0].y;
      cmd->dyn_viewport[2] = pViewports[0].width;
      cmd->dyn_viewport[3] = pViewports[0].height;
      cmd->has_dyn_viewport = true;
   }
}

/* Extended-dynamic-state (EDS1, core Vulkan 1.3) setters. Each records the value + marks it set in
 * dyn_set_mask; at submit the resolver (infinigpu_sync.c) consults these ONLY for the states the bound
 * pipeline declared dynamic. DXVK/VKD3D drive real cull/front-face/depth/topology through these — the
 * pipelines leave the static fields at defaults, so without these the forwarded state would be wrong. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetCullMode(VkCommandBuffer commandBuffer, VkCullModeFlags cullMode)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   cmd->dyn_cull_mode = cullMode;
   cmd->dyn_set_mask |= INFINIGPU_DYN_CULL_MODE;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetFrontFace(VkCommandBuffer commandBuffer, VkFrontFace frontFace)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   cmd->dyn_front_face = frontFace;
   cmd->dyn_set_mask |= INFINIGPU_DYN_FRONT_FACE;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetDepthTestEnable(VkCommandBuffer commandBuffer, VkBool32 depthTestEnable)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   cmd->dyn_depth_test = depthTestEnable;
   cmd->dyn_set_mask |= INFINIGPU_DYN_DEPTH_TEST;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetDepthWriteEnable(VkCommandBuffer commandBuffer, VkBool32 depthWriteEnable)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   cmd->dyn_depth_write = depthWriteEnable;
   cmd->dyn_set_mask |= INFINIGPU_DYN_DEPTH_WRITE;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetDepthCompareOp(VkCommandBuffer commandBuffer, VkCompareOp depthCompareOp)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   cmd->dyn_depth_compare = depthCompareOp;
   cmd->dyn_set_mask |= INFINIGPU_DYN_DEPTH_COMPARE;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetPrimitiveTopology(VkCommandBuffer commandBuffer, VkPrimitiveTopology primitiveTopology)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   cmd->dyn_topology = primitiveTopology;
   cmd->dyn_set_mask |= INFINIGPU_DYN_TOPOLOGY;
}

/* Scissor (ABI 0.17). We forward a single clip rect per draw, so capture scissor 0 — the same shape as
 * CmdSetViewport above. This used to be a no-op on the theory that the host renders to the full target
 * anyway; it isn't harmless. Cogl enables GL_SCISSOR_TEST for EVERY non-empty clip stack, and its
 * bounding box is always correct even when the region additionally needs stencil
 * (mutter cogl-clip-stack-gl.c), so with the rect dropped every clipped GNOME Shell element painted
 * outside its clip rectangle (item-6). A VkRect2D offset is signed; the extent is unsigned but bounded
 * by the framebuffer, so it fits int32 with room to spare. */
static void
infinigpu_set_scissor(struct infinigpu_cmd_buffer *cmd, const VkRect2D *r)
{
   const uint32_t w = r->extent.width, h = r->extent.height;
   cmd->dyn_scissor[0] = r->offset.x;
   cmd->dyn_scissor[1] = r->offset.y;
   cmd->dyn_scissor[2] = (int32_t)(w > 0x7fffffffu ? 0x7fffffffu : w);
   cmd->dyn_scissor[3] = (int32_t)(h > 0x7fffffffu ? 0x7fffffffu : h);
   cmd->has_dyn_scissor = true;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetScissor(VkCommandBuffer commandBuffer, uint32_t firstScissor,
                        uint32_t scissorCount, const VkRect2D *pScissors)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (firstScissor == 0 && scissorCount >= 1 && pScissors)
      infinigpu_set_scissor(cmd, &pScissors[0]);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetScissorWithCount(VkCommandBuffer commandBuffer, uint32_t scissorCount,
                                 const VkRect2D *pScissors)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (scissorCount >= 1 && pScissors)
      infinigpu_set_scissor(cmd, &pScissors[0]);
}

/* Remaining core-1.3 dynamic-state setters (EDS1/EDS2 + base). A general GL/zink pipeline reports the
 * device as 1.3 and drives these dynamically, so an unimplemented slot is a call through a NULL
 * dispatch pointer (SIGSEGV) the moment zink records a draw. We already CAPTURE the states our
 * forwarded-draw path remotes (cull/front-face/depth test·write·compare/topology/viewport/scissor). The
 * rest are states this driver does not yet remote — stencil, depth-bias, depth-bounds, blend constants,
 * line width, rasterizer-discard/primitive-restart enables. Accept them as no-ops: the host renders
 * opaque geometry to the full target, so for content that doesn't depend on these they are benign, and
 * they keep zink's dynamic-state stream from hitting a NULL entrypoint. Forwarding any of them
 * faithfully (e.g. stencil) is follow-up work in the wire + replay. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetDepthBoundsTestEnable(VkCommandBuffer commandBuffer, VkBool32 depthBoundsTestEnable) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetStencilTestEnable(VkCommandBuffer commandBuffer, VkBool32 stencilTestEnable) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetStencilOp(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask,
                          VkStencilOp failOp, VkStencilOp passOp, VkStencilOp depthFailOp,
                          VkCompareOp compareOp) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetStencilCompareMask(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask,
                                   uint32_t compareMask) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetStencilWriteMask(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask,
                                 uint32_t writeMask) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetStencilReference(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask,
                                 uint32_t reference) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetDepthBias(VkCommandBuffer commandBuffer, float depthBiasConstantFactor,
                          float depthBiasClamp, float depthBiasSlopeFactor) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetDepthBounds(VkCommandBuffer commandBuffer, float minDepthBounds,
                            float maxDepthBounds) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetBlendConstants(VkCommandBuffer commandBuffer, const float blendConstants[4]) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetLineWidth(VkCommandBuffer commandBuffer, float lineWidth) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetRasterizerDiscardEnable(VkCommandBuffer commandBuffer,
                                        VkBool32 rasterizerDiscardEnable) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetDepthBiasEnable(VkCommandBuffer commandBuffer, VkBool32 depthBiasEnable) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetPrimitiveRestartEnable(VkCommandBuffer commandBuffer,
                                       VkBool32 primitiveRestartEnable) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBindDescriptorSets(VkCommandBuffer commandBuffer,
                               VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout,
                               uint32_t firstSet, uint32_t descriptorSetCount,
                               const VkDescriptorSet *pDescriptorSets,
                               uint32_t dynamicOffsetCount, const uint32_t *pDynamicOffsets)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS)
      return;
   /* Record each set in ITS OWN slot, keyed by the set number it is bound at (firstSet + i) — the same
    * shape as CmdBindVertexBuffers2's per-binding capture. This used to collapse every set into one
    * pointer, which zink defeats: it binds the push set (set 0, the MVP uniform block) and the sampler
    * set (set 2, its combined image samplers) in SEPARATE calls, so last-bound-wins silently threw one
    * of them away on every textured draw. A set now owns its slot, so an EMPTY set is recorded too —
    * it can no longer displace another set's resources, and binding an empty set must be able to UNBIND
    * what that slot held. Sets past the advertised maxBoundDescriptorSets are dropped (fail-closed:
    * the sum is computed in 64 bits so a bogus firstSet cannot wrap into a valid slot). */
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      const uint64_t s = (uint64_t)firstSet + i;
      if (s >= INFINIGPU_MAX_BOUND_SETS)
         continue;
      struct infinigpu_descriptor_set *set =
         infinigpu_descriptor_set_from_handle(pDescriptorSets[i]);
      cmd->bound_desc_sets[s] = set;
      IGPU_TRACE("bindsets first=%u i=%u set=%p ntex=%u nubo=%u", firstSet, i, (void *)set,
                 set ? set->texture_count : 0u, set ? set->ubo_count : 0u);
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdPushConstants(VkCommandBuffer commandBuffer, VkPipelineLayout layout,
                           VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size,
                           const void *pValues)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   /* Place the bytes at their declared offset; the host applies the whole block at offset 0 to
    * VERTEX|FRAGMENT. Bound to the 256 B hardware max (the host rejects anything larger). */
   uint64_t end = (uint64_t)offset + size;
   if (end > INFINIGPU_MAX_PUSH_CONST) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   memcpy(cmd->push_const + offset, pValues, size);
   if (end > cmd->push_const_len)
      cmd->push_const_len = (uint32_t)end;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                              const VkDependencyInfo *pDependencyInfo)
{
   /* Synchronous single-submit driver: the blocking ioctl serializes everything,
    * so there is nothing to order here. (Required non-NULL so render-pass
    * emulation's implicit layout transitions don't hit a NULL dispatch slot.) */
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdCopyImage2(VkCommandBuffer commandBuffer, const VkCopyImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_image *src = infinigpu_image_from_handle(pInfo->srcImage);
   struct infinigpu_image *dst = infinigpu_image_from_handle(pInfo->dstImage);

   /* Defer to submit, run AFTER the draw (like image->buffer copies): the source image's guest
    * memory only holds the host DMA-writeback once its forwarded render has completed. zink emits
    * vkCmdCopyImage for texture/resource copies (e.g. a rendered surface into a sampled texture);
    * without this the destination stays zero and the composite samples black. */
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      if (cmd->image_copy_count >= INFINIGPU_MAX_IMAGE_COPIES) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      const VkImageCopy2 *r = &pInfo->pRegions[i];
      struct infinigpu_pending_image_copy *pc = &cmd->image_copies[cmd->image_copy_count++];
      pc->src = src;
      pc->dst = dst;
      pc->src_offset = r->srcOffset;
      pc->dst_offset = r->dstOffset;
      pc->extent = r->extent;
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                                const VkCopyImageToBufferInfo2 *pInfo)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_image *src = infinigpu_image_from_handle(pInfo->srcImage);
   struct infinigpu_buffer *dst = infinigpu_buffer_from_handle(pInfo->dstBuffer);

   /* Defer each region to submit — the host must render into the image first. */
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      if (cmd->copy_count >= INFINIGPU_MAX_COPIES) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      const VkBufferImageCopy2 *r = &pInfo->pRegions[i];
      struct infinigpu_pending_copy *pc = &cmd->copies[cmd->copy_count++];
      pc->src = src;
      pc->dst = dst;
      pc->buffer_offset = r->bufferOffset;
      pc->buffer_row_length = r->bufferRowLength;
      pc->image_offset = r->imageOffset;
      pc->image_extent = r->imageExtent;
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                               const VkCopyBufferToImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_buffer *src = infinigpu_buffer_from_handle(pInfo->srcBuffer);
   struct infinigpu_image *dst = infinigpu_image_from_handle(pInfo->dstImage);

   /* Defer each region to submit; uploads run BEFORE the forwarded draw so a staged texture is in
    * the image's LINEAR-packed memory when the draw samples it. */
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      if (cmd->upload_count >= INFINIGPU_MAX_UPLOADS) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      const VkBufferImageCopy2 *r = &pInfo->pRegions[i];
      struct infinigpu_pending_upload *pu = &cmd->uploads[cmd->upload_count++];
      pu->src = src;
      pu->dst = dst;
      pu->buffer_offset = r->bufferOffset;
      pu->buffer_row_length = r->bufferRowLength;
      pu->image_offset = r->imageOffset;
      pu->image_extent = r->imageExtent;
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                         const VkCopyBufferInfo2 *pInfo)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_buffer *src = infinigpu_buffer_from_handle(pInfo->srcBuffer);
   struct infinigpu_buffer *dst = infinigpu_buffer_from_handle(pInfo->dstBuffer);

   /* Buffer→buffer copy. Both operands are host-visible, host-coherent DRM dumb buffers
    * (buffer->map is the persistent mapping recorded at BindBufferMemory2), so the copy is
    * a plain CPU memcpy — no host GPU round-trip. It is done EAGERLY at record time rather
    * than deferred: zink's staging pattern (map+write staging → CmdCopyBuffer2 → submit)
    * has the source fully populated before the copy is recorded, and this driver's submit is
    * synchronous, so eager and submit-time execution are equivalent for it. This was a hard
    * NULL-dispatch crash before: zink hits it at zink_context_create() (a 4-byte init write
    * routed through a staging buffer), and vk_common_CmdCopyBuffer delegates to this
    * CmdCopyBuffer2 hook — an unimplemented slot is a call through NULL. Guard on both maps. */
   if (!src || !dst || !src->map || !dst->map)
      return;
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkBufferCopy2 *r = &pInfo->pRegions[i];
      /* Skip an out-of-bounds region rather than corrupt host memory. */
      if (r->srcOffset + r->size > src->total_size ||
          r->dstOffset + r->size > dst->total_size)
         continue;
      memcpy((char *)dst->map + r->dstOffset,
             (const char *)src->map + r->srcOffset, r->size);
   }
}

/* zink issues mid-render-pass attachment clears (glClear that can't be a loadOp) through
 * CmdClearAttachments (zink_clear.c). It is core VK 1.0 but weak/undefined in BOTH this ICD
 * and Mesa vk_common (no alias-merge), so leaving it NULL is a call-through-NULL SIGSEGV the
 * moment a GL app clears inside a pass — the immediate-mode glClear+glBegin/glEnd crash. We fold
 * a COLOR clear into the SAME has_clear/clear_value path CmdBeginRendering's loadOp=CLEAR uses,
 * so the forwarded draw's background is the requested colour. This is EXACT for the dominant case
 * (clear before any draw is recorded). A clear issued AFTER a draw is a true mid-pass wipe the
 * single-forwarded-draw wire can't express, so we only fold when no draw is pending yet and
 * otherwise leave the recorded geometry intact (best-effort, never a crash). DEPTH/STENCIL aspects
 * are intentionally ignored — run_clear (infinigpu_sync.c) packs 4-bpp RGBA8 only, so a depth
 * clear would silently no-op; honest to skip rather than pretend. Full-target clear (pRects is the
 * common full-framebuffer rect; a partial rect over-clears, acceptable for now). */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdClearAttachments(VkCommandBuffer commandBuffer, uint32_t attachmentCount,
                              const VkClearAttachment *pAttachments, UNUSED uint32_t rectCount,
                              UNUSED const VkClearRect *pRects)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   for (uint32_t i = 0; i < attachmentCount; i++) {
      const VkClearAttachment *a = &pAttachments[i];
      if (!(a->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT))
         continue;
      if (cmd->draw_count == 0) {
         cmd->clear_value = a->clearValue.color;
         cmd->has_clear = true;
      }
   }
}

/* Fill a host-coherent dumb buffer with a repeated 32-bit pattern (zink clears buffers this way,
 * zink_clear.c). Eager CPU write like CmdCopyBuffer2; unimplemented slot = call-through-NULL. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                        VkDeviceSize dstOffset, VkDeviceSize size, uint32_t data)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   (void)cmd;
   struct infinigpu_buffer *dst = infinigpu_buffer_from_handle(dstBuffer);
   if (!dst || !dst->map || dstOffset > dst->total_size)
      return;
   uint64_t end = (size == VK_WHOLE_SIZE) ? dst->total_size : dstOffset + size;
   if (end > dst->total_size)
      end = dst->total_size;
   /* Vulkan requires dstOffset + fill size to be 4-byte multiples; write whole 32-bit words. */
   uint32_t *p = (uint32_t *)((char *)dst->map + dstOffset);
   for (uint64_t w = 0, n = (end - dstOffset) / 4; w < n; w++)
      p[w] = data;
}

/* Small inline buffer update (zink uses it for tiny host→buffer writes). Eager memcpy over the
 * persistent host-coherent map, bounds-guarded like CmdCopyBuffer2. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                         VkDeviceSize dstOffset, VkDeviceSize dataSize, const void *pData)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   (void)cmd;
   struct infinigpu_buffer *dst = infinigpu_buffer_from_handle(dstBuffer);
   if (!dst || !dst->map || !pData || dstOffset + dataSize > dst->total_size)
      return;
   memcpy((char *)dst->map + dstOffset, pData, dataSize);
}

/* --- VK_EXT_transform_feedback command entrypoints ---------------------------------------------
 * We advertise VK_EXT_transform_feedback (infinigpu_physical_device.c) purely to satisfy the ES 3.0
 * version gate: zink turns have_EXT_transform_feedback into GL_EXT_transform_feedback, which Mesa's
 * compute_version_es2 REQUIRES for ver_3_0. The device extension carries these six command
 * entrypoints; they MUST be non-NULL or zink hits a NULL dispatch slot the instant it records any
 * transform-feedback (the exact SIGSEGV eglinfo triggered once the extension was advertised).
 *
 * They are safe no-ops for now — the same "accept-as-no-op so the stream never NULL-derefs" contract
 * the dynamic-state stubs above use. Actual xfb capture (binding the counter/output buffers, wrapping
 * the draw in vkCmdBegin/EndTransformFeedbackEXT host-side, DMA-ing the varyings back like the SSBO
 * path already does) is a wire+replay follow-up. This is deliberate and low-risk for the desktop goal:
 * compositors (mutter/gnome-shell) and virtually all GL content never invoke transform feedback, so
 * the version unblocks with no regression; only an app that actually streams out vertices would see
 * empty feedback until the capture path is wired. Fail-safe, not fail-loud, matching the driver's
 * documented "advertise the cap, forward the state later" pattern (independentBlend, customBorderColor,
 * depthClipEnable). */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBindTransformFeedbackBuffersEXT(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                                             uint32_t bindingCount, const VkBuffer *pBuffers,
                                             const VkDeviceSize *pOffsets, const VkDeviceSize *pSizes) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBeginTransformFeedbackEXT(VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
                                       uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
                                       const VkDeviceSize *pCounterBufferOffsets) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdEndTransformFeedbackEXT(VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
                                     uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
                                     const VkDeviceSize *pCounterBufferOffsets) { }

/* The indexed-query pair belongs to VK_EXT_transform_feedback (xfb stream queries). This driver
 * implements no query pools, so — like the transform-feedback commands — accept them as no-ops
 * rather than leave a NULL dispatch slot zink can call. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                                  uint32_t query, VkQueryControlFlags flags, uint32_t index) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                                uint32_t query, uint32_t index) { }

/* An xfb-counter-driven draw (glDrawTransformFeedback). Without the captured counter we cannot know
 * the vertex count, so this records nothing — the same fail-safe no-op. A real implementation reads
 * the counter buffer to derive vertexCount = counterValue / vertexStride and forwards a draw. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdDrawIndirectByteCountEXT(VkCommandBuffer commandBuffer, uint32_t instanceCount,
                                      uint32_t firstInstance, VkBuffer counterBuffer,
                                      VkDeviceSize counterBufferOffset, uint32_t counterOffset,
                                      uint32_t vertexStride) { }
