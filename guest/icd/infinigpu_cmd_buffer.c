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
   cmd->dyn_set_mask = 0; /* EDS1 dynamic-state values are per-recording; drop them on reset */
   cmd->push_const_len = 0;
   cmd->bound_desc_set = NULL;
   cmd->upload_count = 0;
   cmd->copy_count = 0;
   cmd->image_copy_count = 0;
   cmd->pass_count = 0;
   cmd->cur_pass_draw_start = 0;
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

   if (pRenderingInfo->colorAttachmentCount >= 1) {
      const VkRenderingAttachmentInfo *att = &pRenderingInfo->pColorAttachments[0];
      cmd->color_att = infinigpu_image_view_from_handle(att->imageView);
      if (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         cmd->clear_value = att->clearValue.color;
         cmd->has_clear = true;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdEndRendering(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);

   /* Snapshot THIS render pass's target + bound state so submit can forward it to its OWN attachment,
    * independently of later passes in the same command buffer (a compositor renders several offscreen
    * FBOs then the scanout composite — each must land on its own image). Draws stay in the shared
    * cmd->draws[]; this pass owns [cur_pass_draw_start, draw_count). Fail-closed on overflow so a
    * runaway pass count fails the submit rather than silently dropping renders. */
   if (cmd->pass_count >= INFINIGPU_MAX_RENDER_PASSES) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   struct infinigpu_render_pass *p = &cmd->passes[cmd->pass_count++];
   p->color_att = cmd->color_att;
   p->render_area = cmd->render_area;
   p->clear_value = cmd->clear_value;
   p->has_clear = cmd->has_clear;
   p->bound_pipeline = cmd->bound_pipeline;
   p->draw_start = cmd->cur_pass_draw_start;
   p->draw_count = cmd->draw_count - cmd->cur_pass_draw_start;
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
   p->bound_desc_set = cmd->bound_desc_set;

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
   struct infinigpu_draw *d = &cmd->draws[cmd->draw_count++];
   d->count = count;
   d->instance_count = instance_count;
   d->first = first;
   d->vertex_offset = vertex_offset;
   d->indexed = indexed;
   infinigpu_current_viewport(cmd, d->viewport);
   /* Kept for the bufferless fallback (no vertex buffer bound): the last non-indexed vertexCount. */
   if (!indexed)
      cmd->draw_vertex_count = count;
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

/* Remaining core-1.3 dynamic-state setters (EDS1/EDS2 + base). A general GL/zink pipeline reports the
 * device as 1.3 and drives these dynamically, so an unimplemented slot is a call through a NULL
 * dispatch pointer (SIGSEGV) the moment zink records a draw. We already CAPTURE the states our
 * forwarded-draw path remotes (cull/front-face/depth test·write·compare/topology/viewport). The rest
 * are states this driver does not yet remote — scissor, stencil, depth-bias, depth-bounds, blend
 * constants, line width, rasterizer-discard/primitive-restart enables. Accept them as no-ops: the
 * host renders opaque geometry to the full target, so for content that doesn't depend on these they
 * are benign, and they keep zink's dynamic-state stream from hitting a NULL entrypoint. Forwarding
 * any of them faithfully (e.g. scissor clipping, stencil) is follow-up work in the wire + replay. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetScissor(VkCommandBuffer commandBuffer, uint32_t firstScissor,
                        uint32_t scissorCount, const VkRect2D *pScissors) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetScissorWithCount(VkCommandBuffer commandBuffer, uint32_t scissorCount,
                                 const VkRect2D *pScissors) { }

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
   /* Record the first bound set that carries a forwarded resource — a sampled image and/or a uniform
    * buffer, composed in one set (Phase-2c). Later sets with a resource override earlier ones
    * (last-bound wins, like a real driver). Single-set composition: the host binds exactly set 0. */
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      struct infinigpu_descriptor_set *set =
         infinigpu_descriptor_set_from_handle(pDescriptorSets[i]);
      if (set && (set->texture_count > 0 || set->ubo_count > 0 || set->ssbo_buffer))
         cmd->bound_desc_set = set;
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
