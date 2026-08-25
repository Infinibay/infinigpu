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
#include "infinigpu_copy_bounds.h"
#include "infinigpu_query_model.h"

#include <string.h>

#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_format.h"

static void
infinigpu_cmd_reset_state(struct infinigpu_cmd_buffer *cmd)
{
   cmd->bound_pipeline = NULL;
   cmd->color_att = NULL;
   cmd->extra_color_count = 0;
   /* Zeroed as well as counted: `infinigpu_state_differs` memcmps the WHOLE array, so a stale tail
    * left by a previous pass would make two identical passes look different (or, worse, two
    * different ones look identical if the stale bytes happened to agree). */
   memset(cmd->extra_color, 0, sizeof cmd->extra_color);
   cmd->has_clear = false;
   memset(&cmd->clear_rect, 0, sizeof(cmd->clear_rect));   /* zero extent ⇒ the whole render area */
   /* DEPTH RESIDENCY (ABI 0.21): no pass is open, so nothing wants depth preserved. False ⇒ the wire's
    * depth_flags::LOAD stays clear ⇒ the host clears depth, which is the pre-0.21 behaviour and the
    * fail-safe default for every path that never opens a render pass. */
   cmd->depth_load = false;
   /* STENCIL RESIDENCY (ABI 0.33), same reasoning: no pass is open, so nothing wants stencil
    * preserved, and false ⇒ the host clears — the pre-0.33 behaviour and the fail-safe default. */
   cmd->stencil_load = false;
   /* TRANSFORM FEEDBACK (ABI 0.34): no bracket open, no buffers bound, no counter-driven draws.
    * Cleared per RECORDING rather than per bracket because a bind legitimately outlives one
    * Begin/End pair, but nothing survives vkBeginCommandBuffer. */
   cmd->xfb_active = false;
   cmd->xfb_captured = false;
   cmd->xfb_indirect_count = 0;
   memset(cmd->xfb_buffers, 0, sizeof cmd->xfb_buffers);
   memset(cmd->xfb_counters, 0, sizeof cmd->xfb_counters);
   memset(cmd->xfb_indirect, 0, sizeof cmd->xfb_indirect);
   /* Query brackets are recording-local too. In particular, beginning a re-record implicitly resets
    * the command buffer in Vulkan; an unmatched old begin must not keep counting new draws or block
    * the first query begin in this recording. */
   INFINIGPU_QUERY_ACCUMULATOR_RESET(cmd);
   memset(cmd->dyn_blend_constants, 0, sizeof(cmd->dyn_blend_constants));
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
   cmd->dyn_depth_range[0] = 0.0f;
   cmd->dyn_depth_range[1] = 1.0f;   /* the Vulkan/GL default, used until a viewport is set */
   cmd->has_dyn_scissor = false;
   cmd->dyn_set_mask = 0; /* EDS1 dynamic-state values are per-recording; drop them on reset */
   cmd->push_const_len = 0;
   memset(cmd->bound_desc_sets, 0, sizeof(cmd->bound_desc_sets));
   memset(&cmd->desc_snap, 0, sizeof(cmd->desc_snap));
   cmd->upload_count = 0;
   cmd->copy_count = 0;
   cmd->image_copy_count = 0;
   cmd->op_count = 0;
   cmd->pass_count = 0;
   cmd->cur_pass_draw_start = 0;
   cmd->rendering_active = false;
   cmd->seg_open = false;
   cmd->pass_seg_first = 0;
   cmd->pass_first_pending = true;
   /* Pass residency defaults to "one submit IS the whole pass" — the pre-0.18 wire shape (the host
    * reads the target from guest RAM and writes it back on every submit). The no-recorded-pass submit
    * fallback rides on exactly this, so it must never be left unset. */
   cmd->first_in_pass = true;
   cmd->last_in_pass = true;
}

/* Make room for one more entry in a per-command-buffer recording array, growing it if needed.
 *
 * These arrays used to be fixed inline ceilings, and crossing one made `vkEndCommandBuffer` fail with
 * VK_ERROR_OUT_OF_HOST_MEMORY — which zink answers by discarding the frame. A legal command buffer is
 * never refused for being large: the array doubles instead, and only a genuine allocation failure
 * (which IS an out-of-host-memory condition) sets the error.
 *
 * Capacity is KEPT across `vkResetCommandBuffer`, so a command buffer re-recorded every frame pays
 * its allocations once and then never again — the steady state is one compare and an increment, the
 * same cost the fixed ceilings had. `vk_realloc` on the POOL's allocator, so an app-supplied
 * allocator still sees every byte this driver takes.
 *
 * Returns false with the command buffer's error already set, so the caller only has to bail out. */
static bool
infinigpu_recording_reserve(struct infinigpu_cmd_buffer *cmd, void **arr, uint32_t *cap,
                            uint32_t count, uint32_t first, size_t elem)
{
   if (count < *cap)
      return true;
   /* Double, starting from the documented first size. `count` can only be *cap here, so one doubling
    * is always enough. */
   uint32_t want = *cap ? *cap * 2u : first;
   /* Guard the multiply itself: at u32 the doubling would wrap long before malloc refused, and a
    * wrapped capacity is a heap overflow, not an allocation failure. */
   if (want <= count || (size_t)want > SIZE_MAX / elem) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }
   void *grown = vk_realloc(&cmd->vk.pool->alloc, *arr, (size_t)want * elem, 8,
                            VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (grown == NULL) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }
   *arr = grown;
   *cap = want;
   return true;
}

/* Reserve one entry in `field` of `cmd`, naming its count/cap/first-size by convention. Expands to a
 * plain bool so it reads as the cap test it replaces. */
#define IGPU_RESERVE(cmd, field, count, first)                                                     \
   infinigpu_recording_reserve((cmd), (void **)&(cmd)->field, &(cmd)->field##_cap, (cmd)->count,   \
                               (first), sizeof *(cmd)->field)

/* Append one deferred operation to the RECORD-ORDER list submit replays (see `struct infinigpu_op`).
 * Called immediately after — and only after — the operation itself was appended to its own array, so
 * `index` always names a live entry. The list grows with the arrays it indexes, so the only way this
 * fails is a real allocation failure — flagged on the recording so vkEndCommandBuffer returns it,
 * rather than silently dropping an operation. */
static void
infinigpu_record_op(struct infinigpu_cmd_buffer *cmd, enum infinigpu_op_kind kind, uint32_t index)
{
   if (!IGPU_RESERVE(cmd, ops, op_count, INFINIGPU_INIT_OPS))
      return;
   struct infinigpu_op *op = &cmd->ops[cmd->op_count++];
   op->index = index;
   op->kind = (uint8_t)kind;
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

/* The depth range in effect for a draw (ABI 0.22) — the last CmdSetViewport's minDepth/maxDepth.
 * Returns false when no viewport has been set, and the wire field is then left ABSENT so the host
 * applies (0.0, 1.0). Kept SEPARATE from the rect above on purpose: `viewport[2] == 0` means "no rect,
 * use the full render target", which is an independent fact from whether a depth range is known, and a
 * full-frame draw with a custom range is well-formed. */
static bool
infinigpu_current_depth_range(const struct infinigpu_cmd_buffer *cmd, float out[2])
{
   if (!cmd->has_dyn_viewport)
      return false;
   out[0] = cmd->dyn_depth_range[0];
   out[1] = cmd->dyn_depth_range[1];
   return true;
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
   /* The grown recording arrays (see infinigpu_recording_reserve) are the command buffer's own
    * allocations — they survive resets, so this is the only place they are released. */
   const VkAllocationCallbacks *alloc = &cmd->vk.pool->alloc;
   vk_free(alloc, cmd->draws);
   vk_free(alloc, cmd->uploads);
   vk_free(alloc, cmd->copies);
   vk_free(alloc, cmd->image_copies);
   vk_free(alloc, cmd->ops);
   vk_free(alloc, cmd->passes);
   vk_command_buffer_finish(&cmd->vk);
   vk_free(alloc, cmd);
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
   /* The recording arrays start EMPTY and are grown on first use — `vk_alloc` does not zero, and
    * `infinigpu_cmd_reset_state` deliberately leaves capacity alone (it runs on every reset, where
    * throwing the allocations away is exactly the wrong thing). */
   cmd->draws = NULL;
   cmd->draws_cap = 0;
   cmd->uploads = NULL;
   cmd->uploads_cap = 0;
   cmd->copies = NULL;
   cmd->copies_cap = 0;
   cmd->image_copies = NULL;
   cmd->image_copies_cap = 0;
   cmd->ops = NULL;
   cmd->ops_cap = 0;
   cmd->passes = NULL;
   cmd->passes_cap = 0;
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
   if (!infinigpu_command_buffer_finalization_allowed(cmd->rendering_active,
                                                       cmd->xfb_active,
                                                       cmd->query_pool != NULL)) {
      IGPU_TRACE("EndCommandBuffer: lifecycle bracket remains open");
      return VK_ERROR_UNKNOWN;
   }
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
   if (!infinigpu_rendering_lifecycle_transition_allowed(cmd->rendering_active, true)) {
      IGPU_TRACE("CmdBeginRendering: rendering is already active — failing the submit");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }
   if (!pRenderingInfo ||
       !infinigpu_counted_payload_valid(pRenderingInfo->colorAttachmentCount,
                                        pRenderingInfo->pColorAttachments != NULL) ||
       !infinigpu_counted_range_fits(INFINIGPU_MAX_COLOR_ATT, 0,
                                     pRenderingInfo->colorAttachmentCount))
      return;

   cmd->rendering_active = true;
   cmd->render_area = pRenderingInfo->renderArea;
   cmd->color_att = NULL;
   cmd->extra_color_count = 0;
   /* Zeroed as well as counted: `infinigpu_state_differs` memcmps the WHOLE array, so a stale tail
    * left by a previous pass would make two identical passes look different (or, worse, two
    * different ones look identical if the stale bytes happened to agree). */
   memset(cmd->extra_color, 0, sizeof cmd->extra_color);
   cmd->has_clear = false;
   /* A loadOp clear covers the WHOLE render area; the zero rect spells exactly that (ABI 0.20), so a
    * pass that never calls vkCmdClearAttachments forwards a zero-filled clear_* and is unchanged. */
   memset(&cmd->clear_rect, 0, sizeof(cmd->clear_rect));
   /* This pass's draws begin at the current tail of the shared draw list. */
   cmd->cur_pass_draw_start = cmd->draw_count;
   /* PASS RESIDENCY: this pass's segments begin at the current tail of passes[], and none has been
    * emitted yet — so the next segment opened is the one that seeds the host-resident target. */
   cmd->pass_seg_first = cmd->pass_count;
   cmd->pass_first_pending = true;

   /* DEPTH RESIDENCY (ABI 0.21) — the depth half of the colour load-op, and the reason cross-pass depth
    * comparison can work at all.
    *
    * pDepthAttachment was previously IGNORED outright, so the host cleared depth at the start of every
    * forwarded submit. That is survivable while a whole frame is one render pass; it is fatal for Cogl,
    * which flushes its journal per state batch and therefore opens a NEW render pass at every
    * depth-state change (cogl-framebuffer-gl.c). The draw that should be occluded and the draw that
    * should occlude it land in two different passes, each one "first", each one clearing depth first —
    * so `depth-test` could never pass no matter how correct depth_flags itself was.
    *
    * CLEAR ⇒ clear (the pre-0.21 behaviour). LOAD ⇒ preserve. DONT_CARE ⇒ preserve as well: the app has
    * declared the previous contents irrelevant, so keeping them is spec-legal AND cheaper than a clear
    * the app did not ask for. A pass with no depth attachment leaves this false; the flag is inert then
    * anyway, since the host only builds a depth attachment when depth_flags carries TEST|WRITE. */
   cmd->depth_load = pRenderingInfo->pDepthAttachment != NULL &&
                     pRenderingInfo->pDepthAttachment->imageView != VK_NULL_HANDLE &&
                     pRenderingInfo->pDepthAttachment->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR;
   /* STENCIL RESIDENCY (ABI 0.33), read from pStencilAttachment on the same rule — and read
    * SEPARATELY, because that is the whole point: Cogl draws a clip shape into the stencil buffer in
    * one batch and tests every later batch against it, and those later batches routinely clear depth
    * while needing the stencil intact. Reusing depth's answer would erase the clip. */
   cmd->stencil_load = pRenderingInfo->pStencilAttachment != NULL &&
                       pRenderingInfo->pStencilAttachment->imageView != VK_NULL_HANDLE &&
                       pRenderingInfo->pStencilAttachment->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR;

   /* ATTACHMENT 0 is special, and stays special (ABI 0.32). It is the one target the SUBMIT PATH can
    * name: the ioctl carries a single `bo_handle`, the KMD patches a single `scanout_addr`, and the
    * host holds and writes back a single resident colour image keyed on it. Attachments 1..N-1 are
    * captured just below and ride the wire by `REGISTER_BLOB` res_id instead, which is what let MRT
    * land without touching the DRM uAPI at all.
    *
    * The advertised maxColorAttachments was never lowered to 1 to match the old single-target wire —
    * GL 3.1+ is this stack's target and 8 is on its requirement list, so the gap closed by BUILDING
    * MRT (docs/CODE-QUALITY-AUDIT.md A063). */
   if (pRenderingInfo->colorAttachmentCount >= 1) {
      const VkRenderingAttachmentInfo *att = &pRenderingInfo->pColorAttachments[0];
      struct infinigpu_image_view *iv = infinigpu_image_view_from_handle(att->imageView);
      /* MIP / ARRAY LEVEL 0 ONLY. An infinigpu VkImage is one packed-linear level-0 plane: CreateImage
       * sizes it `row_pitch * height * arrayLayers` (mipLevels is not in the formula), the forwarded
       * submit takes its render extent from `img->vk.extent` (the LEVEL-0 size) and the KMD DMAs the
       * host's result back to the BO BASE. So a pass whose attachment view selects level N > 0 does not
       * render "into level N" — it renders into LEVEL 0, at level 0's full extent, with the level's
       * smaller viewport, and OVERWRITES the real image.
       *
       * That is not hypothetical on this desktop: the wallpaper is the one texture Cogl mipmaps
       * (meta-background-content.c:567 selects LINEAR_MIPMAP_NEAREST, meta-background.c:633
       * LINEAR_MIPMAP_LINEAR for the pre-render), which makes _cogl_texture_2d_pre_paint call
       * glGenerateMipmap (cogl-texture-driver-gl.c:459-478) on a screen-sized texture. zink turns that
       * into a chain of draw-based blits, one render pass per level — every one of which used to land
       * on level 0 and scribble nested downscaled copies of the wallpaper over it. (Notably the GDM
       * greeter never does this: it creates no BackgroundManager at all, layout.js:543-560.)
       *
       * DROPPING the pass is strictly better than aliasing it: we have no storage for level N, so its
       * contents are unavailable either way — but level 0 is what every sampler actually reads (the
       * texture wire carries one level, sized from `vk.extent`), so leaving it INTACT is the difference
       * between "mipmaps are absent" and "the base image is destroyed". Same argument for a non-zero
       * base array layer, which the render path also folds onto layer 0.
       *
       * A NULL color_att makes the whole segment a no-op at submit (infinigpu_forward_current_pass
       * requires it), and the clear is dropped with it so it cannot clear level 0 either. */
      if (iv && (iv->vk.base_mip_level != 0 || iv->vk.base_array_layer != 0)) {
         IGPU_TRACE("BeginRendering: DROPPING pass — attachment view is mip %u / layer %u, and this "
                    "driver only backs level 0 (rendering it would overwrite the base image)",
                    iv->vk.base_mip_level, iv->vk.base_array_layer);
         iv = NULL;
      }
      cmd->color_att = iv;
      if (iv && att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         cmd->clear_value = att->clearValue.color;
         cmd->has_clear = true;
      }
   }

   /* ABI 0.32 MULTIPLE RENDER TARGETS — attachments 1..N-1.
    *
    * They are captured with the SAME rules attachment 0 gets, because they are the same kind of
    * thing: a level-0/layer-0 view of a guest image, with its own load-op. What they cannot share is
    * the writeback channel — the submit ioctl carries one `bo_handle` — so at submit each is
    * registered as a blob and rides the wire by res_id.
    *
    * A view this driver cannot back (mip or array level above 0, for the reason spelled out above)
    * DROPS THE WHOLE PASS rather than just that attachment. Rendering the rest would put the app in
    * exactly the position MRT was built to end: told the write succeeded while one of its targets
    * keeps stale pixels. `color_att = NULL` makes the segment a no-op at submit. */
   cmd->extra_color_count = 0;
   for (uint32_t i = 1; i < pRenderingInfo->colorAttachmentCount; i++) {
      if (i >= INFINIGPU_MAX_COLOR_ATT) {
         /* Checked FIRST, so the array bound holds no matter what the checks below do. Unreachable
          * through a conforming app — maxColorAttachments is what this driver advertises — so it is
          * a refusal, not a clamp. Clamping would silently drop a target. */
         IGPU_REFUSE(cmd->device, VK_ERROR_UNKNOWN,
                     "render pass has %u colour attachments; this driver advertises %u",
                     pRenderingInfo->colorAttachmentCount, INFINIGPU_MAX_COLOR_ATT);
         cmd->color_att = NULL;
         cmd->extra_color_count = 0;
         return;
      }
      const VkRenderingAttachmentInfo *att = &pRenderingInfo->pColorAttachments[i];
      struct infinigpu_image_view *iv = infinigpu_image_view_from_handle(att->imageView);
      if (!iv || !iv->image) {
         /* A NULL/unused attachment entry is legal Vulkan (the fragment output at that location is
          * discarded). It occupies its index in the shader's output map, so it cannot be squeezed
          * out of the array — but this wire has no way to say "discard location i", so a pass that
          * uses one is refused rather than renumbered onto a different target. */
         IGPU_TRACE("BeginRendering: DROPPING pass — colour attachment %u is unused/NULL and this "
                    "wire cannot express a discarded fragment output", i);
         cmd->color_att = NULL;
         cmd->extra_color_count = 0;
         return;
      }
      if (iv->vk.base_mip_level != 0 || iv->vk.base_array_layer != 0) {
         IGPU_TRACE("BeginRendering: DROPPING pass — colour attachment %u is mip %u / layer %u, and "
                    "this driver only backs level 0", i, iv->vk.base_mip_level,
                    iv->vk.base_array_layer);
         cmd->color_att = NULL;
         cmd->extra_color_count = 0;
         return;
      }
      struct infinigpu_extra_color_att *e = &cmd->extra_color[cmd->extra_color_count++];
      memset(e, 0, sizeof *e);
      e->view = iv;
      if (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         e->clear_value = att->clearValue.color;
         e->has_clear = true;
      }
      /* The per-attachment blend equation and write mask are filled at submit from the bound
       * pipeline, which is where attachment 0's come from too — a pass may be opened before any
       * pipeline is bound, and zink rebinds between draws. */
   }
}

/* Slice an ALREADY-RESOLVED descriptor range down to the bytes this bind actually names, or NULL when
 * it names none. Shared by the UBO and SSBO walks, which differ only in their wire cap.
 *
 * Pure arithmetic on values `base`/`avail`/`range` that vkUpdateDescriptorSets resolved while the
 * buffer was guaranteed alive. Nothing here dereferences a buffer, an image or a descriptor — that is
 * the whole point, and `struct infinigpu_desc_ubo` records the two crashes that made it one.
 *
 * `dyn_off` is the per-bind offset a DYNAMIC descriptor adds on top of the write's base; it is zero
 * for every static binding, so this is the identity for a layout with no dynamic descriptors. An
 * offset that runs off the end of the buffer yields no bytes rather than a wild pointer.
 *
 * The clamp is not cosmetic: a non-conformant app can bind an explicit range that overruns the buffer,
 * and forwarding it verbatim would read past the guest's own mapping. */
static const uint8_t *
infinigpu_slice_resolved(const uint8_t *base, uint32_t avail, uint32_t range, uint32_t dyn_off,
                         uint32_t max_bytes, uint32_t *len_out)
{
   *len_out = 0;
   if (!base || !infinigpu_descriptor_slice_fits(avail, range, dyn_off,
                                                 max_bytes, len_out))
      return NULL;
   return base + dyn_off;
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

   /* THE FILTER EVERY WALK BELOW APPLIES. Only slots the bound pipeline's SPIR-V declares a
    * descriptor at are gathered — see `infinigpu_pipeline::decl_descs`. This is a crash fix: a bound
    * set legally holds descriptors naming resources the app has already destroyed, at bindings no
    * pipeline reads, and touching those is a use-after-free that killed a live GNOME session twice.
    * It also removes, by construction, the class of bug where a slot left over from an earlier
    * pipeline was forwarded and sampled as if it belonged to this draw. */
   const struct infinigpu_pipeline *pipe = cmd->bound_pipeline;

   /* Textures: gather each set's image slots in set order (so the cap drops the same tail the gather
    * always dropped), then insertion-sort by (set, binding) — N <= 8. Since ABI 0.19 the (set, binding)
    * captured here RIDES THE WIRE (TextureDescWire.set/.binding + DESC_IDENTITY) and the host binds each
    * texture at that identity, so the sort is no longer load-bearing — it is kept because a stable,
    * deterministic order makes the journal diffable and makes the cap drop a predictable tail. It USED
    * to be the entire contract (forwarded texture i → the i-th reflected sampler), which broke whenever
    * the two lists weren't in bijection: zink leaves sets bound across draws, so one forwarded texture
    * the pipeline never samples shifted every later one onto the wrong sampler — the item-6 wallpaper
    * quad rendering the 48x48 icon atlas blown up to 1920x1080.
    * A slot with no view, or a view with no image, is legal (a set zink is half-way through rebuilding)
    * and is KEPT with a NULL image — it forwards a 1x1 white placeholder at its own (set, binding), so
    * the shader samples a benign default there rather than the host's stale descriptor memory. */
   uint32_t n = 0;
   for (uint32_t s = 0; s < INFINIGPU_MAX_BOUND_SETS && n < INFINIGPU_MAX_SET_TEXTURES; s++) {
      const struct infinigpu_descriptor_set *ds = cmd->bound_desc_sets[s];
      if (!ds)
         continue;
      for (uint32_t i = 0; i < ds->texture_count && n < INFINIGPU_MAX_SET_TEXTURES; i++) {
         const struct infinigpu_desc_texture *t = &ds->textures[i];
         if (!infinigpu_pipeline_declares_descriptor(pipe, s, t->binding)) {
            /* Said out loud because a WRONG drop is invisible otherwise: the host seals a declared
             * binding the wire did not carry with its 1x1 default, so a texture dropped in error does
             * not fail — it renders flat, which is the exact "plausible wrong pixels" this audit
             * exists to catch. Traces the pipeline's whole declared list so the two can be compared. */
            if (igpu_trace_enabled()) {
               char decl[256];
               size_t at = 0;
               const uint32_t n_decl = pipe ? pipe->decl_desc_count : 0u;
               for (uint32_t d = 0; d < n_decl && at + 16 < sizeof decl; d++)
                  at += (size_t)snprintf(decl + at, sizeof decl - at, "%s%u.%u",
                                         at ? "," : "", pipe->decl_descs[d].set,
                                         pipe->decl_descs[d].binding);
               decl[at] = '\0';
               IGPU_TRACE("drop tex set=%u bind=%u: pipeline declares [%s]", s, t->binding, decl);
            }
            continue;
         }
         snap->textures[n].image = t->image ? t->image->image : NULL;
         snap->textures[n].sampler = t->sampler;
         snap->textures[n].set = s;
         snap->textures[n].binding = t->binding;
         /* ABI 0.35: which element of `binding`'s array this is. Carried alongside the binding
          * because a descriptor array puts several textures there and the host writes each at its
          * own `dstArrayElement`. */
         snap->textures[n].element = t->element;
         /* ABI 0.20: the VIEW's component mapping. Resolved here for the same reason the image is —
          * the snapshot must hold VALUES, since zink rewrites and recycles the set object before
          * submit. An image-less slot swizzles nothing (it forwards a 1x1 white placeholder). */
         snap->textures[n].swizzle = t->image ? t->image->swizzle : 0u;
         n++;
      }
   }
   for (uint32_t i = 1; i < n; i++) {
      const struct infinigpu_bound_texture key = snap->textures[i];
      uint32_t j = i;
      while (j > 0 && (snap->textures[j - 1].set > key.set ||
                       (snap->textures[j - 1].set == key.set &&
                        (snap->textures[j - 1].binding > key.binding ||
                         (snap->textures[j - 1].binding == key.binding &&
                          snap->textures[j - 1].element > key.element))))) {
         snap->textures[j] = snap->textures[j - 1];
         j--;
      }
      snap->textures[j] = key;
   }
   snap->texture_count = n;

   /* UBOs: flattened in (set index, slot) order, the same walk the gather did, and sliced to BYTES
    * here from what the descriptor write already resolved. A slot that cannot yield bytes is dropped
    * rather than recorded: submit skipped it anyway, and dropping it keeps the snapshot's contract
    * that every entry it carries is directly copyable. */
   for (uint32_t s = 0; s < INFINIGPU_MAX_BOUND_SETS && snap->ubo_count < INFINIGPU_MAX_SET_UBOS; s++) {
      const struct infinigpu_descriptor_set *ds = cmd->bound_desc_sets[s];
      if (!ds)
         continue;
      for (uint32_t i = 0; i < ds->ubo_count && snap->ubo_count < INFINIGPU_MAX_SET_UBOS; i++) {
         const struct infinigpu_desc_ubo *src = &ds->ubos[i];
         if (!infinigpu_pipeline_declares_descriptor(pipe, s, src->binding))
            continue;
         /* A DYNAMIC uniform buffer reads at the write's base PLUS the offset its bind supplied —
          * that is the whole point of the type, and it is applied here because the offset belongs to
          * the bind while the base belongs to the set. */
         uint32_t len;
         const uint8_t *data = infinigpu_slice_resolved(src->base, src->avail, src->range,
                                                        cmd->bound_dyn_ubo_off[s][i], 65536u, &len);
         if (!data)
            continue;
         struct infinigpu_snap_ubo *u = &snap->ubos[snap->ubo_count++];
         u->data = data;
         u->len = len;
         u->binding = src->binding;
         /* The set index the flatten is walking — the one piece of the identity the flattened array
          * would otherwise destroy, and the one the host needs to route by (ABI 0.31). */
         u->set = s;
      }
   }

   /* SSBO: the wire carries exactly one, so the first bound set holding one wins. Sliced here for the
    * same reason as the UBOs. A set whose SSBO turns out unusable no longer lets a later set's take its
    * place — that was already true when the resolve moved to record time, and it stays true. */
   for (uint32_t s = 0; s < INFINIGPU_MAX_BOUND_SETS; s++) {
      const struct infinigpu_descriptor_set *ds = cmd->bound_desc_sets[s];
      if (!ds || !ds->ssbo_base)
         continue;
      if (!infinigpu_pipeline_declares_descriptor(pipe, s, ds->ssbo_binding))
         continue;
      /* Matches the host's MAX_SSBO_BYTES; maxStorageBufferRange is >= 128 MiB, so this is the wire's
       * cap and not the API's. Same per-bind dynamic offset the UBOs get above. */
      snap->ssbo_data = infinigpu_slice_resolved(ds->ssbo_base, ds->ssbo_avail, ds->ssbo_range,
                                                 cmd->bound_dyn_ssbo_off[s], 16u * 1024u * 1024u,
                                                 &snap->ssbo_len);
      snap->ssbo_binding = snap->ssbo_data ? ds->ssbo_binding : 0u;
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
   /* ABI 0.32: the segment inherits the OPEN pass's attachment set. Copied rather than pointed at
    * because a segment outlives the recording state it was cut from — the same reason every other
    * field here is a copy. */
   p->extra_color_count = cmd->extra_color_count;
   memcpy(p->extra_color, cmd->extra_color, sizeof p->extra_color);
   p->render_area = cmd->render_area;
   p->clear_value = cmd->clear_value;
   p->has_clear = cmd->has_clear;
   p->clear_rect = cmd->clear_rect;   /* ABI 0.20: zero extent ⇒ the whole render area */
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
   p->dyn_primitive_restart = cmd->dyn_primitive_restart;
   memcpy(p->dyn_blend_constants, cmd->dyn_blend_constants, sizeof(p->dyn_blend_constants));
   p->dyn_stencil_test = cmd->dyn_stencil_test;
   p->dyn_stencil_front = cmd->dyn_stencil_front;
   p->dyn_stencil_back = cmd->dyn_stencil_back;
   p->dyn_raster_discard = cmd->dyn_raster_discard;
   /* DEPTH RESIDENCY (ABI 0.21): whether THIS segment must preserve the depth attachment. Latched true
    * for a pass's second and later segments by infinigpu_record_draw, so a pass whose loadOp cleared
    * depth clears it exactly once — on its first segment. */
   p->depth_load = cmd->depth_load;
   p->stencil_load = cmd->stencil_load;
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
   /* ABI 0.32: the colour attachment SET is state. Two passes that draw with everything else
    * identical but render into different targets must not share a segment — the segment carries one
    * attachment array to the host, so folding them would send the second pass's draws into the
    * first pass's buffers. `extra_color` is fully zeroed at capture, so the memcmp over its unused
    * tail (and over padding) is well-defined. */
   if (cmd->extra_color_count != p->extra_color_count ||
       memcmp(cmd->extra_color, p->extra_color, sizeof p->extra_color) != 0)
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
       cmd->dyn_depth_compare != p->dyn_depth_compare || cmd->dyn_topology != p->dyn_topology ||
       cmd->dyn_primitive_restart != p->dyn_primitive_restart ||
       cmd->dyn_stencil_test != p->dyn_stencil_test ||
       cmd->dyn_raster_discard != p->dyn_raster_discard)
      return true;
   /* ABI 0.33: one stencil block per submit, so an app that changes the compare mask, the reference or
    * the ops between two draws — which is exactly what a nested clip stack does — must split the
    * segment, or the later draws would test against the earlier clip. memcmp is exact: the struct is
    * seven u32 with no padding. */
   if (memcmp(&cmd->dyn_stencil_front, &p->dyn_stencil_front, sizeof(p->dyn_stencil_front)) != 0 ||
       memcmp(&cmd->dyn_stencil_back, &p->dyn_stencil_back, sizeof(p->dyn_stencil_back)) != 0)
      return true;
   /* ABI 0.21: the wire carries ONE set of blend constants per submit, so a glBlendColor change between
    * two draws has to split the segment — otherwise the later draws would blend with the earlier
    * value. memcmp is exact here (both are plain float[4], no padding); a NaN constant compares
    * unequal to itself bitwise only if the bits differ, which is the behaviour we want. */
   if (memcmp(cmd->dyn_blend_constants, p->dyn_blend_constants, sizeof(p->dyn_blend_constants)) != 0)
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
   if (!IGPU_RESERVE(cmd, passes, pass_count, INFINIGPU_INIT_RENDER_PASSES))
      return;
   struct infinigpu_render_pass *p = &cmd->passes[cmd->pass_count++];
   *p = cmd->seg_state;
   p->draw_count = cmd->draw_count - p->draw_start;
   p->last_in_pass = false;
   infinigpu_record_op(cmd, INFINIGPU_OP_PASS, cmd->pass_count - 1);
   cmd->cur_pass_draw_start = cmd->draw_count;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdEndRendering(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (!infinigpu_rendering_end_allowed(cmd->rendering_active, cmd->xfb_active)) {
      IGPU_TRACE("CmdEndRendering: rendering is inactive or transform feedback is still active — "
                 "failing the submit");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }
   cmd->rendering_active = false;

   /* Close this pass's last open draw segment so submit forwards it to THIS pass's attachment,
    * independently of later passes in the same command buffer (a compositor renders several offscreen
    * FBOs then the scanout composite — each must land on its own image). */
   infinigpu_close_segment(cmd);

   /* A pass that only clears (no draws) still has to reach the host, or an FBO that content clears and
    * then samples keeps stale pixels. Emit a draw-less entry carrying just the clear; submit forwards
    * it as a CLEAR-ONLY SEGMENT — a real forwarded submit with a rect clear and no draws. */
   if (cmd->has_clear) {
      if (!IGPU_RESERVE(cmd, passes, pass_count, INFINIGPU_INIT_RENDER_PASSES))
         return;
      struct infinigpu_render_pass *p = &cmd->passes[cmd->pass_count++];
      infinigpu_capture_state(cmd, p);
      /* ABI 0.20: the clear-only segment clears the entry's `render_area`, so a scissored clear that
       * reached the end of the pass with no draw to carry it must narrow that area to its own rect. A
       * zero clear_rect (a loadOp clear, or any pre-0.20 recording) leaves the render area alone. */
      if (cmd->clear_rect.extent.width != 0 && cmd->clear_rect.extent.height != 0)
         p->render_area = cmd->clear_rect;
      p->draw_start = cmd->draw_count;
      p->draw_count = 0;
      /* A pass that still has a pending clear here had no segment to consume it, so this entry IS its
       * first segment. It is also its last, but the stamp below owns that (it is the one place that
       * decides which entry closes the pass, whatever produced it). */
      p->first_in_pass = cmd->pass_first_pending;
      p->last_in_pass = false;
      infinigpu_record_op(cmd, INFINIGPU_OP_PASS, cmd->pass_count - 1);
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

/* Append a recorded draw to the multi-draw list (shared by CmdDraw + CmdDrawIndexed). The list grows
 * as needed, so a draw is only ever refused when the allocation itself fails — flagged so the submit
 * fails closed rather than dropping geometry. */
static void
infinigpu_record_draw(struct infinigpu_cmd_buffer *cmd, uint32_t count,
                      uint32_t instance_count, uint32_t first, uint32_t first_instance,
                      int32_t vertex_offset, bool indexed)
{
   if (!IGPU_RESERVE(cmd, draws, draw_count, INFINIGPU_INIT_DRAWS))
      return;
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
      /* DEPTH RESIDENCY (ABI 0.21): the pass's depth clear belongs to its FIRST segment, exactly like
       * its colour clear on the line above. Every later segment must LOAD, or it would wipe the depth
       * the earlier segments of this same pass just wrote. `capture_state` already copied this
       * segment's value, so latching it here only affects the segments that follow. */
      cmd->depth_load = true;
      /* ...and the same for stencil: a pass's stencil clear belongs to its first segment, or a later
       * one would wipe the clip the earlier segments just wrote. */
      cmd->stencil_load = true;
   }
   struct infinigpu_draw *d = &cmd->draws[cmd->draw_count++];
   /* ABI 0.34: a draw recorded inside a vkCmdBegin/EndTransformFeedbackEXT bracket CAPTURES. Latched
    * at submit level because a bracket can open and close inside one segment, and the wire carries
    * the capture per submit — a segment containing any captured draw must forward its buffers. */
   if (cmd->xfb_active)
      cmd->xfb_captured = true;
   d->indirect_byte_count = false;
   d->count = count;
   d->instance_count = instance_count;
   d->first = first;
   d->first_instance = first_instance;
   d->vertex_offset = vertex_offset;
   d->indexed = indexed;
   infinigpu_current_viewport(cmd, d->viewport);
   /* ABI 0.22: sampled per draw, like the viewport rect and scissor around it. The RANGE is deliberately
    * NOT compared by infinigpu_state_differs (the rect is, and splits — that is pre-existing and stays),
    * so a bare glDepthRange between two draws does not cut a segment and both can ride one submit with
    * different ranges. That is exactly why the pair lives in DrawCmdWire and not in the tail. */
   d->has_depth_range = infinigpu_current_depth_range(cmd, d->depth_range);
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
   /* Feed any open vkCmdBeginQuery..vkCmdEndQuery pair. Counting HERE rather than at submit is
    * what makes the tally exact: it sees precisely the draws recorded between the pair, with the
    * topology each one was recorded under. */
   if (cmd->query_pool)
      infinigpu_query_count_draw(cmd, cmd->dyn_topology, count, instance_count);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
                  uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   /* Record the draw; a single forwarded submit replays the bound pipeline's shaders over the
    * bound vertex buffer (or SM-generated vertices if none) at submit time. */
   infinigpu_record_draw(cmd, vertexCount, instanceCount, firstVertex, firstInstance, 0, false);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                         uint32_t instanceCount, uint32_t firstIndex,
                         int32_t vertexOffset, uint32_t firstInstance)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   infinigpu_record_draw(cmd, indexCount, instanceCount, firstIndex, firstInstance, vertexOffset, true);
}

/* ---------------------------------------------------------------- dispatch (compute)
 *
 * No compute pipeline can be created (infinigpu_CreateComputePipelines refuses), and a dispatch
 * is only legal with one bound, so none of these can legally execute. They are defined anyway
 * because CmdDispatchBase is the target of a SECOND-ORDER null jump, which is the failure mode a
 * dispatch-slot audit misses: vkCmdDispatch has no infinigpu_ implementation, so the runtime
 * backfills it with vk_common_CmdDispatch — and that function's whole body is
 * `disp->CmdDispatchBase(commandBuffer, 0, 0, 0, x, y, z)` (vk_command_buffer.c:188). The slot
 * looks covered by the common runtime and is in fact a jump to address 0 one hop later.
 *
 * Recording nothing is the correct body: with no compute on the wire there is no work to
 * forward, and a dispatch that reached here would have been rejected upstream. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseGroupX, uint32_t baseGroupY,
                          uint32_t baseGroupZ, uint32_t groupCountX, uint32_t groupCountY,
                          uint32_t groupCountZ)
{
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset)
{
}

/* ---------------------------------------------------------------- indirect draws
 *
 * These had to be implemented rather than left NULL, and they are the sharpest instance of
 * the problem: zink sets caps->draw_indirect = true unconditionally (zink_screen.c:778 — a
 * hardcoded `true`, not derived from anything we report), so st exposes ARB_draw_indirect on
 * this driver at every GL version, and glDrawArraysIndirect / glDrawElementsIndirect reach
 * VKCTX(CmdDrawIndirect) / VKCTX(CmdDrawIndexedIndirect) (zink_draw.cpp:907,942) with no
 * capability check at the call site. Both return void. There is no VkResult for zink to
 * inspect and no way to decline, so an empty dispatch slot here is not a degraded feature —
 * it is an unconditional jump to address 0 with no diagnostic anywhere.
 *
 * WHY READING THE BUFFER ON THE CPU IS CORRECT, not a shortcut. The parameters are read here,
 * at RECORD time, which snapshots them at the point in the command stream where the draw
 * sits. That is precisely the value a barrier-ordered GPU read would observe at execution
 * time: an app that rewrites the indirect buffer between two draws gets the old parameters
 * for the first and the new ones for the second, exactly as Vulkan specifies. (A submit-time
 * read would be the wrong one — it would give both draws the LAST value written.)
 *
 * The one case this cannot serve is a producer that writes the indirect buffer from the GPU
 * inside the same command buffer, because then no correct value exists on the CPU yet. At GL
 * 3.1 there is no such producer: the buffer can only be filled by glBufferData /
 * glBufferSubData / a mapping — all CPU — since compute shaders are GL 4.3 and this driver's
 * transform feedback is a no-op. When either of those becomes real, the read must move to the
 * host and be fed from the replayed buffer rather than from guest memory.
 *
 * maxDrawIndirectCount is 1 and multiDrawIndirect is not advertised, so drawCount is 0 or 1 by
 * contract and st splits multi-draws for us. Reject an unsupported batch atomically rather than
 * partially recording it: command-buffer state cannot represent rollback after an earlier draw. */
static void
infinigpu_record_indirect(struct infinigpu_cmd_buffer *cmd, VkBuffer _buffer,
                          VkDeviceSize offset, uint32_t drawCount, uint32_t stride,
                          bool indexed)
{
   VK_FROM_HANDLE(infinigpu_buffer, buf, _buffer);

   /* Unmapped or unbound memory: fail the command buffer rather than record a draw built from
    * whatever happened to be at address zero. The submit then fails closed. */
   if (!buf || !buf->map) {
      IGPU_TRACE("CmdDraw%sIndirect: indirect buffer has no host mapping — failing the submit",
                 indexed ? "Indexed" : "");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   const size_t elem = indexed ? sizeof(VkDrawIndexedIndirectCommand)
                               : sizeof(VkDrawIndirectCommand);
   if (!infinigpu_indirect_draw_span_fits(buf->total_size, offset, drawCount, stride,
                                          elem, 1)) {
      IGPU_TRACE("CmdDraw%sIndirect: invalid count/stride or batch exceeds the %llu-byte buffer — "
                 "failing the submit", indexed ? "Indexed" : "",
                 (unsigned long long)buf->total_size);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   for (uint32_t i = 0; i < drawCount; i++) {
      const uint64_t at = offset + (uint64_t)i * stride;
      const void *src = (const char *)buf->map + at;
      if (indexed) {
         VkDrawIndexedIndirectCommand c;
         memcpy(&c, src, sizeof(c));   /* the buffer carries no alignment guarantee */
         infinigpu_record_draw(cmd, c.indexCount, c.instanceCount, c.firstIndex,
                               c.firstInstance, c.vertexOffset, true);
      } else {
         VkDrawIndirectCommand c;
         memcpy(&c, src, sizeof(c));
         infinigpu_record_draw(cmd, c.vertexCount, c.instanceCount, c.firstVertex,
                               c.firstInstance, 0, false);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
                          uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   infinigpu_record_indirect(cmd, buffer, offset, drawCount, stride, false);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                                 VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   infinigpu_record_indirect(cmd, buffer, offset, drawCount, stride, true);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                                uint32_t bindingCount, const VkBuffer *pBuffers,
                                const VkDeviceSize *pOffsets, const VkDeviceSize *pSizes,
                                const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (!infinigpu_counted_payload_valid(bindingCount, pBuffers != NULL) ||
       !infinigpu_counted_payload_valid(bindingCount, pOffsets != NULL) ||
       !infinigpu_counted_range_fits(INFINIGPU_MAX_VBINDINGS, firstBinding, bindingCount))
      return;

   /* Capture EVERY binding — the submit-time gather repacks them into the single interleaved wire buffer.
    * pSizes and pStrides are optional; pStrides (EDS/VK_EXT_extended_dynamic_state) overrides the
    * pipeline's static stride when present. */
   for (uint32_t i = 0; i < bindingCount; i++) {
      const uint32_t b = firstBinding + i;
      cmd->vbufs[b] = infinigpu_buffer_from_handle(pBuffers[i]);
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
   if (!infinigpu_counted_payload_valid(viewportCount, pViewports != NULL) ||
       !infinigpu_counted_range_fits(1, firstViewport, viewportCount))
      return;
   /* We advertise and forward a single viewport per draw; capture viewport 0. */
   if (viewportCount >= 1) {
      cmd->dyn_viewport[0] = pViewports[0].x;
      cmd->dyn_viewport[1] = pViewports[0].y;
      cmd->dyn_viewport[2] = pViewports[0].width;
      cmd->dyn_viewport[3] = pViewports[0].height;
      /* ABI 0.22: the depth range rides the same VkViewport. Dropping it here is where glDepthRange
       * used to die — the host then hardcoded 0..1 and every non-default range silently changed which
       * fragments won the depth test (Cogl's depth-test range case). */
      cmd->dyn_depth_range[0] = pViewports[0].minDepth;
      cmd->dyn_depth_range[1] = pViewports[0].maxDepth;
      cmd->has_dyn_viewport = true;
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetViewportWithCount(VkCommandBuffer commandBuffer, uint32_t viewportCount,
                                  const VkViewport *pViewports)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (!infinigpu_counted_payload_valid(viewportCount, pViewports != NULL) ||
       !infinigpu_counted_range_fits(1, 0, viewportCount))
      return;
   if (viewportCount >= 1) {
      cmd->dyn_viewport[0] = pViewports[0].x;
      cmd->dyn_viewport[1] = pViewports[0].y;
      cmd->dyn_viewport[2] = pViewports[0].width;
      cmd->dyn_viewport[3] = pViewports[0].height;
      /* ABI 0.22: the depth range rides the same VkViewport. Dropping it here is where glDepthRange
       * used to die — the host then hardcoded 0..1 and every non-default range silently changed which
       * fragments won the depth test (Cogl's depth-test range case). */
      cmd->dyn_depth_range[0] = pViewports[0].minDepth;
      cmd->dyn_depth_range[1] = pViewports[0].maxDepth;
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
   if (!infinigpu_counted_payload_valid(scissorCount, pScissors != NULL) ||
       !infinigpu_counted_range_fits(1, firstScissor, scissorCount))
      return;
   if (scissorCount >= 1)
      infinigpu_set_scissor(cmd, &pScissors[0]);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetScissorWithCount(VkCommandBuffer commandBuffer, uint32_t scissorCount,
                                 const VkRect2D *pScissors)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (!infinigpu_counted_payload_valid(scissorCount, pScissors != NULL) ||
       !infinigpu_counted_range_fits(1, 0, scissorCount))
      return;
   if (scissorCount >= 1)
      infinigpu_set_scissor(cmd, &pScissors[0]);
}

/* Remaining core-1.3 dynamic-state setters (EDS1/EDS2 + base). A general GL/zink pipeline reports the
 * device as 1.3 and drives these dynamically, so an unimplemented slot is a call through a NULL
 * dispatch pointer (SIGSEGV) the moment zink records a draw.
 *
 * ABI 0.33 CLOSED THE STENCIL AND RASTERIZER-DISCARD HALF OF THIS BLOCK. What used to be here was a
 * comment claiming the whole set was "benign" no-ops; two of them never were. Stencil is how Cogl,
 * Skia and Firefox express a NON-rectangular clip — the shape is drawn into the stencil buffer and
 * every later draw is tested against it — so dropping it made those draws paint over the whole render
 * target, and the scissor covers only the rectangular subset. rasterizerDiscardEnable(VK_TRUE) means
 * "produce no fragments at all", so ignoring it rasterized geometry the app had explicitly asked to be
 * discarded. Both were silent wrong pixels, not missing features, and both now ride the wire.
 *
 * What is still accepted-and-dropped below is genuinely state the RESULT does not depend on at this
 * driver's feature level: depth-bias (no polygon-offset path — nothing here draws coplanar geometry
 * that needs it), depth-bounds (.depthBounds is advertised FALSE, so a conformant app never sets it),
 * and line width (.wideLines is advertised FALSE, so the only legal width is 1.0 and the host's
 * default already IS 1.0). Each says so at its own definition; none of them is a capability this ICD
 * claims to have. */
/* Resolve a VkStencilFaceFlags into the command buffer's face slots (ABI 0.33). Returns how many of
 * `out` were filled — 0 for an empty mask, which is legal and means the call changes nothing. */
static uint32_t
infinigpu_stencil_faces(struct infinigpu_cmd_buffer *cmd, VkStencilFaceFlags faceMask,
                        struct infinigpu_stencil_face *out[2])
{
   uint32_t n = 0;
   if (faceMask & VK_STENCIL_FACE_FRONT_BIT)
      out[n++] = &cmd->dyn_stencil_front;
   if (faceMask & VK_STENCIL_FACE_BACK_BIT)
      out[n++] = &cmd->dyn_stencil_back;
   return n;
}

/* .depthBounds is advertised FALSE (infinigpu_physical_device.c), so a conformant app never enables
 * the depth-bounds test and this can only ever be called with VK_FALSE — which is the host's own
 * default. Accepting it is what keeps zink's dynamic-state stream off a NULL entrypoint. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetDepthBoundsTestEnable(VkCommandBuffer commandBuffer, VkBool32 depthBoundsTestEnable) { }

/* ABI 0.33 stencil. Each setter records into the command buffer and marks its own INFINIGPU_DYN_*
 * bit; the submit resolver takes a dynamic value only where the bound pipeline ALSO declared that
 * state dynamic, exactly as cull/front-face/depth already work. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetStencilTestEnable(VkCommandBuffer commandBuffer, VkBool32 stencilTestEnable)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   cmd->dyn_stencil_test = stencilTestEnable;
   cmd->dyn_set_mask |= INFINIGPU_DYN_STENCIL_TEST;
}

/* faceMask selects which face(s) the value applies to. GL only ever drives both together
 * (glStencilOp has no face argument; glStencilOpSeparate exists but zink still emits FRONT_AND_BACK
 * for the common path), but Vulkan lets them differ and this honours that — writing only the named
 * face leaves the other's captured state intact, which is the whole point of the parameter. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetStencilOp(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask,
                          VkStencilOp failOp, VkStencilOp passOp, VkStencilOp depthFailOp,
                          VkCompareOp compareOp)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_stencil_face *faces[2];
   const uint32_t n = infinigpu_stencil_faces(cmd, faceMask, faces);
   for (uint32_t i = 0; i < n; i++) {
      faces[i]->fail_op = (uint32_t)failOp & INFINIGPU_STENCIL_OP_MAX;
      faces[i]->pass_op = (uint32_t)passOp & INFINIGPU_STENCIL_OP_MAX;
      faces[i]->depth_fail_op = (uint32_t)depthFailOp & INFINIGPU_STENCIL_OP_MAX;
      faces[i]->compare_op = (uint32_t)compareOp & INFINIGPU_DEPTH_CMP_ALWAYS;
   }
   if (n)
      cmd->dyn_set_mask |= INFINIGPU_DYN_STENCIL_OP;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetStencilCompareMask(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask,
                                   uint32_t compareMask)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_stencil_face *faces[2];
   const uint32_t n = infinigpu_stencil_faces(cmd, faceMask, faces);
   for (uint32_t i = 0; i < n; i++)
      faces[i]->compare_mask = compareMask;
   if (n)
      cmd->dyn_set_mask |= INFINIGPU_DYN_STENCIL_COMPARE_MASK;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetStencilWriteMask(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask,
                                 uint32_t writeMask)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_stencil_face *faces[2];
   const uint32_t n = infinigpu_stencil_faces(cmd, faceMask, faces);
   for (uint32_t i = 0; i < n; i++)
      faces[i]->write_mask = writeMask;
   if (n)
      cmd->dyn_set_mask |= INFINIGPU_DYN_STENCIL_WRITE_MASK;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetStencilReference(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask,
                                 uint32_t reference)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_stencil_face *faces[2];
   const uint32_t n = infinigpu_stencil_faces(cmd, faceMask, faces);
   for (uint32_t i = 0; i < n; i++)
      faces[i]->reference = reference;
   if (n)
      cmd->dyn_set_mask |= INFINIGPU_DYN_STENCIL_REFERENCE;
}

/* Depth bias (glPolygonOffset). Accepted and dropped: the wire has no bias field and nothing this
 * driver renders needs one — polygon offset exists to separate COPLANAR geometry (decals, wireframe
 * over solid, shadow-map acne), and neither a compositor nor a 2D toolkit draws that. It is dropped
 * rather than refused because zink calls it unconditionally on any pipeline that declares the state,
 * including ones that then draw nothing coplanar. If a real user appears, the fields go in
 * raster_flags2's spare bits plus three floats, the same shape as the 0.21 blend constants. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetDepthBias(VkCommandBuffer commandBuffer, float depthBiasConstantFactor,
                          float depthBiasClamp, float depthBiasSlopeFactor) { }

/* Paired with CmdSetDepthBoundsTestEnable above: .depthBounds is advertised FALSE, so the range these
 * values would bound is never tested against. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetDepthBounds(VkCommandBuffer commandBuffer, float minDepthBounds,
                            float maxDepthBounds) { }

/* ABI 0.21 — no longer a no-op. The host has honoured the FULL blend equation since ABI 0.15, with the
 * VkBlendFactor values stored verbatim on the wire, and that includes VK_BLEND_FACTOR_CONSTANT_COLOR /
 * CONSTANT_ALPHA and their ONE_MINUS_ siblings. With this entry point empty and the constants on no
 * wire at all, the host blended against a never-written (0,0,0,0) and every CONSTANT_* factor collapsed
 * to zero — Cogl's blend-strings case forwards raster_flags 0x401400ac (srcColor CONSTANT_COLOR,
 * dstColor ZERO) and produced #000000 where #404040 was expected. Advertise == implement.
 *
 * zink declares VK_DYNAMIC_STATE_BLEND_CONSTANTS on EVERY graphics pipeline (zink_pipeline.c:208/522)
 * and pushes glBlendColor through here (zink_draw.cpp CmdSetBlendConstants), so for a GL app this is
 * the ONLY place the value ever appears — the pipeline's static blendConstants are spec-ignored
 * placeholders. Recorded like the other EDS values and resolved at submit against the bound pipeline's
 * dynamic_mask. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetBlendConstants(VkCommandBuffer commandBuffer, const float blendConstants[4])
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (!blendConstants)
      return;
   memcpy(cmd->dyn_blend_constants, blendConstants, sizeof(cmd->dyn_blend_constants));
   cmd->dyn_set_mask |= INFINIGPU_DYN_BLEND_CONSTANTS;
}

/* .wideLines is advertised FALSE, so the only width a conformant app may set is 1.0 — which is the
 * host's default and Vulkan's required minimum. Honouring a value we do not accept would mean
 * advertising wideLines, and that is a capability decision, not a plumbing one. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetLineWidth(VkCommandBuffer commandBuffer, float lineWidth) { }

/* ABI 0.33 — no longer a no-op. VK_TRUE means "produce no fragments at all", so an empty body here
 * did not lose a feature: it RASTERIZED geometry the app had explicitly asked to be discarded, over
 * whatever the target already held. It is also how a vertex-stage-only pass is expressed. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetRasterizerDiscardEnable(VkCommandBuffer commandBuffer,
                                        VkBool32 rasterizerDiscardEnable)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   cmd->dyn_raster_discard = rasterizerDiscardEnable;
   cmd->dyn_set_mask |= INFINIGPU_DYN_RASTER_DISCARD;
}

/* Paired with CmdSetDepthBias above — the enable for a bias this driver does not carry. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetDepthBiasEnable(VkCommandBuffer commandBuffer, VkBool32 depthBiasEnable) { }

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdSetPrimitiveRestartEnable(VkCommandBuffer commandBuffer,
                                       VkBool32 primitiveRestartEnable)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   cmd->dyn_primitive_restart = primitiveRestartEnable;
   cmd->dyn_set_mask |= INFINIGPU_DYN_PRIMITIVE_RESTART;
}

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

   /* Preflight the COMPLETE call before changing any slot. Dynamic offsets form one flat counted array
    * across every set/layout in bind order; accepting a short array as implicit zero used to shift or
    * erase later bindings, while mutating early sets before discovering malformed later input made the
    * call non-atomic. Null sets consume no offsets, matching the fail-closed tolerated-handle path. */
   uint32_t required_dynamic_count = 0;
   if (descriptorSetCount > 0 && !pDescriptorSets)
      return;
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      struct infinigpu_descriptor_set *set =
         infinigpu_descriptor_set_from_handle(pDescriptorSets[i]);
      const struct infinigpu_descriptor_set_layout *lay = set ? set->layout : NULL;
      for (uint32_t d = 0; lay && d < lay->dynamic_count; d++) {
         if (!infinigpu_descriptor_bind_dynamic_count_add(&required_dynamic_count,
                                                          lay->dynamic[d].count))
            return;
      }
   }
   if (!infinigpu_descriptor_bind_arrays_valid(descriptorSetCount, pDescriptorSets != NULL,
                                                required_dynamic_count, dynamicOffsetCount,
                                                pDynamicOffsets != NULL))
      return;

   /* Record each set in ITS OWN slot, keyed by the set number it is bound at (firstSet + i) — the same
    * shape as CmdBindVertexBuffers2's per-binding capture. This used to collapse every set into one
    * pointer, which zink defeats: it binds the push set (set 0, the MVP uniform block) and the sampler
    * set (set 2, its combined image samplers) in SEPARATE calls, so last-bound-wins silently threw one
    * of them away on every textured draw. A set now owns its slot, so an EMPTY set is recorded too —
    * it can no longer displace another set's resources, and binding an empty set must be able to UNBIND
    * what that slot held. Sets past the advertised maxBoundDescriptorSets are dropped (fail-closed:
    * the sum is computed in 64 bits so a bogus firstSet cannot wrap into a valid slot). */
   /* `pDynamicOffsets` is ONE flat run across every set in this call, consumed in set order and then
    * ascending binding number (then array element). The order comes from each set's LAYOUT, not from
    * what was written into it — a declared-but-unwritten dynamic binding still eats its offsets — so
    * the cursor advances over the layout even for sets this driver drops. Getting that wrong does not
    * lose an offset, it shifts every later one onto the wrong buffer. */
   uint32_t dyn_used = 0;
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      const uint64_t s = (uint64_t)firstSet + i;
      struct infinigpu_descriptor_set *set =
         infinigpu_descriptor_set_from_handle(pDescriptorSets[i]);
      const bool in_range = s < INFINIGPU_MAX_BOUND_SETS;

      if (in_range) {
         cmd->bound_desc_sets[s] = set;
         memset(cmd->bound_dyn_ubo_off[s], 0, sizeof cmd->bound_dyn_ubo_off[s]);
         cmd->bound_dyn_ssbo_off[s] = 0;
      }

      const struct infinigpu_descriptor_set_layout *lay = set ? set->layout : NULL;
      for (uint32_t d = 0; lay && d < lay->dynamic_count; d++) {
         const struct infinigpu_layout_dynamic *dyn = &lay->dynamic[d];
         /* Element 0's offset is the one that can land: the wire holds one record per binding, so a
          * dynamic ARRAY has nowhere to put elements 1..n — already reported by the descriptor-array
          * path in infinigpu_descriptor.c. The cursor still steps over all of them. */
         const uint32_t off = pDynamicOffsets[dyn_used];
         /* The complete layout-derived sum was proved representable and exactly equal to the input
          * count above, so this cursor cannot wrap or walk beyond pDynamicOffsets. */
         dyn_used += dyn->count;
         if (!in_range)
            continue;
         if (dyn->ssbo) {
            if (set->ssbo_base && set->ssbo_dynamic && set->ssbo_binding == dyn->binding)
               cmd->bound_dyn_ssbo_off[s] = off;
         } else {
            for (uint32_t k = 0; k < set->ubo_count; k++) {
               if (set->ubos[k].dynamic && set->ubos[k].binding == dyn->binding) {
                  cmd->bound_dyn_ubo_off[s][k] = off;
                  break;
               }
            }
         }
      }

      IGPU_TRACE("bindsets first=%u i=%u set=%p ntex=%u nubo=%u ndyn=%u", firstSet, i, (void *)set,
                 set ? set->texture_count : 0u, set ? set->ubo_count : 0u,
                 lay ? lay->dynamic_count : 0u);
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdPushConstants(VkCommandBuffer commandBuffer, VkPipelineLayout layout,
                           VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size,
                           const void *pValues)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   /* Place the bytes at their declared offset; the host applies the whole block at offset 0 to
    * VERTEX|FRAGMENT. Preflight the complete payload before changing either bytes or captured length. */
   uint32_t end = 0;
   if (!infinigpu_push_constant_update_fits(INFINIGPU_MAX_PUSH_CONST, offset, size,
                                            pValues != NULL, &end)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   if (size > 0)
      memcpy(cmd->push_const + offset, pValues, size);
   if (end > cmd->push_const_len)
      cmd->push_const_len = end;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                              const VkDependencyInfo *pDependencyInfo)
{
   /* Synchronous single-submit driver: the blocking ioctl serializes everything, and submit replays
    * this command buffer's deferred operations in RECORD ORDER (`struct infinigpu_op`), so a barrier
    * between a copy and the pass that samples its result is already honoured by construction — there
    * is nothing left to order here. (It used to be a no-op over a THREE-PHASE replay, where it was
    * the app's only way to express an ordering we then ignored.) Required non-NULL so render-pass
    * emulation's implicit layout transitions don't hit a NULL dispatch slot. */
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdCopyImage2(VkCommandBuffer commandBuffer, const VkCopyImageInfo2 *pInfo)
{
   if (!pInfo || !infinigpu_counted_payload_valid(pInfo->regionCount, pInfo->pRegions != NULL))
      return;

   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_image *src = infinigpu_image_from_handle(pInfo->srcImage);
   struct infinigpu_image *dst = infinigpu_image_from_handle(pInfo->dstImage);

   /* Defer to submit and run IN RECORD ORDER: the source image's guest memory only holds the host
    * DMA-writeback once its forwarded render has completed, and a render recorded LATER in this same
    * command buffer may in turn sample the destination. zink emits vkCmdCopyImage for texture/resource
    * copies (e.g. a rendered surface into a sampled texture); without this the destination stays zero
    * and the composite samples black.
    *
    * Preflight the COMPLETE list before reserving or recording anything. Both images have one packed
    * level-0 layer and run_image_copy addresses only x/y rows; accepting another mip/layer/aspect or an
    * out-of-bounds rectangle would alias the base image, while rejecting it after earlier regions would
    * leave a partially recorded Vulkan command. */
   if (!src || !dst)
      return;
   const uint32_t src_aspects = vk_format_aspects(src->vk.format);
   const uint32_t dst_aspects = vk_format_aspects(dst->vk.format);
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkImageCopy2 *r = &pInfo->pRegions[i];
      if (!infinigpu_image_copy_subresource_supported(
             r->srcSubresource.aspectMask, src_aspects, r->srcSubresource.mipLevel,
             r->srcSubresource.baseArrayLayer, r->srcSubresource.layerCount) ||
          !infinigpu_image_copy_subresource_supported(
             r->dstSubresource.aspectMask, dst_aspects, r->dstSubresource.mipLevel,
             r->dstSubresource.baseArrayLayer, r->dstSubresource.layerCount) ||
          !infinigpu_image_copy_rectangle_fits(
             src->vk.extent.width, src->vk.extent.height,
             r->srcOffset.x, r->srcOffset.y, r->srcOffset.z,
             r->extent.width, r->extent.height, r->extent.depth) ||
          !infinigpu_image_copy_rectangle_fits(
             dst->vk.extent.width, dst->vk.extent.height,
             r->dstOffset.x, r->dstOffset.y, r->dstOffset.z,
             r->extent.width, r->extent.height, r->extent.depth)) {
         IGPU_TRACE("CopyImage2: rejecting unsupported region %u", i);
         return;
      }
   }

   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      if (!IGPU_RESERVE(cmd, image_copies, image_copy_count, INFINIGPU_INIT_IMAGE_COPIES))
         return;
      const VkImageCopy2 *r = &pInfo->pRegions[i];
      struct infinigpu_pending_image_copy *pc = &cmd->image_copies[cmd->image_copy_count++];
      pc->src = src;
      pc->dst = dst;
      pc->src_offset = r->srcOffset;
      pc->dst_offset = r->dstOffset;
      pc->extent = r->extent;
      pc->src_extent = r->extent;   /* a copy never scales */
      pc->filter_linear = false;
      infinigpu_record_op(cmd, INFINIGPU_OP_IMAGE_COPY, cmd->image_copy_count - 1);
   }
}

/* vkCmdResolveImage2 — the MULTISAMPLE RESOLVE, and a hard requirement of ABI 0.25's 4x sample counts.
 *
 * THIS ENTRYPOINT IS NOT OPTIONAL ONCE framebufferColorSampleCounts CARRIES A BIT ABOVE 1x. zink's
 * blit path calls it directly for exactly the shape a GL MSAA resolve produces — `src.nr_samples > 1 &&
 * dst.nr_samples <= 1` (zink_blit.c:393-395 → blit_resolve() → VKCTX(CmdResolveImage) at :148), with no
 * feature check and no null-check of the dispatch slot. Advertising 4x while leaving this NULL would
 * therefore be the classic advertise-without-implement failure of this driver: Mesa's
 * vk_common_CmdResolveImage forwards into the CmdResolveImage2 slot and the client jumps to 0. An app
 * doing the single most ordinary thing you can do with a multisampled framebuffer — glBlitFramebuffer
 * from it — would SIGSEGV.
 *
 * WHY A PLAIN COPY IS THE CORRECT IMPLEMENTATION HERE, not a shortcut. In this driver a multisampled
 * image's guest memory never holds per-sample data: the sample count rides the wire
 * (ForwardedCmdListTail::raster_samples) and the HOST rasterizes at N samples into a transient
 * multisample image whose subpass names the guest's ordinary single-sample target as its RESOLVE
 * attachment. The resolve therefore already happened on the A5000, at EndRenderPass, before these bytes
 * were ever DMA'd back. What this guest image contains is resolved pixels — so resolving it again is a
 * copy, and doing anything else (averaging, decimating) would corrupt already-correct output.
 *
 * That is also precisely why the ICD keeps every sampledImage*SampleCounts at 1x: with no per-sample
 * texels retained there is no honest way to back a sampler2DMS, so GL is never allowed to create a
 * multisample TEXTURE (see infinigpu_get_properties). The pair of decisions is what makes this a
 * complete implementation of EXT_framebuffer_multisample rather than a partial one of
 * ARB_texture_multisample.
 *
 * Deferred to submit in record order and run by the same runner as CmdCopyImage2, for the same reason:
 * the source's host DMA-writeback has to have landed first. Scaling is impossible by spec (a resolve
 * region has one extent), so src_extent == extent and filtering is off. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdResolveImage2(VkCommandBuffer commandBuffer, const VkResolveImageInfo2 *pInfo)
{
   if (!pInfo || !infinigpu_counted_payload_valid(pInfo->regionCount, pInfo->pRegions != NULL))
      return;

   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_image *src = infinigpu_image_from_handle(pInfo->srcImage);
   struct infinigpu_image *dst = infinigpu_image_from_handle(pInfo->dstImage);

   /* Validate the COMPLETE resolve before reserving command storage. The row runner addresses one
    * packed level-0 layer and cannot encode aspects, while Vulkan resolve semantics require a
    * multisampled source, a single-sampled destination, and matching formats. Rejecting a malformed
    * late region only after earlier regions were recorded would leave a partial command behind. */
   if (!src || !dst || src->vk.format != dst->vk.format ||
       !infinigpu_image_resolve_sample_roles_supported(src->vk.samples, dst->vk.samples)) {
      IGPU_TRACE("ResolveImage2: rejecting incompatible images or sample counts");
      return;
   }
   const uint32_t src_aspects = vk_format_aspects(src->vk.format);
   const uint32_t dst_aspects = vk_format_aspects(dst->vk.format);
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkImageResolve2 *r = &pInfo->pRegions[i];
      if (!infinigpu_image_copy_subresource_supported(
             r->srcSubresource.aspectMask, src_aspects, r->srcSubresource.mipLevel,
             r->srcSubresource.baseArrayLayer, r->srcSubresource.layerCount) ||
          !infinigpu_image_copy_subresource_supported(
             r->dstSubresource.aspectMask, dst_aspects, r->dstSubresource.mipLevel,
             r->dstSubresource.baseArrayLayer, r->dstSubresource.layerCount) ||
          !infinigpu_image_copy_rectangle_fits(
             src->vk.extent.width, src->vk.extent.height,
             r->srcOffset.x, r->srcOffset.y, r->srcOffset.z,
             r->extent.width, r->extent.height, r->extent.depth) ||
          !infinigpu_image_copy_rectangle_fits(
             dst->vk.extent.width, dst->vk.extent.height,
             r->dstOffset.x, r->dstOffset.y, r->dstOffset.z,
             r->extent.width, r->extent.height, r->extent.depth)) {
         IGPU_TRACE("ResolveImage2: rejecting unsupported region %u", i);
         return;
      }
   }

   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      if (!IGPU_RESERVE(cmd, image_copies, image_copy_count, INFINIGPU_INIT_IMAGE_COPIES))
         return;
      const VkImageResolve2 *r = &pInfo->pRegions[i];
      struct infinigpu_pending_image_copy *pc = &cmd->image_copies[cmd->image_copy_count++];
      pc->src = src;
      pc->dst = dst;
      pc->src_offset = r->srcOffset;
      pc->dst_offset = r->dstOffset;
      pc->extent = r->extent;
      pc->src_extent = r->extent;   /* a resolve never scales — one extent covers both sides */
      pc->filter_linear = false;
      infinigpu_record_op(cmd, INFINIGPU_OP_IMAGE_COPY, cmd->image_copy_count - 1);
   }
}

/* vkCmdBlitImage2 — vkCmdCopyImage2 plus a resample. Deferred to submit in record order for exactly
 * the same reason (the source's host DMA-writeback has to have landed), and executed by the same
 * runner; the only difference on the wire is a source extent that may not equal the destination's.
 *
 * WHY THIS EXISTS AT ALL, given no format here reports VK_FORMAT_FEATURE_BLIT_DST_BIT and zink
 * therefore never issues a blit: GTK4 does. gsk_vulkan_image_flags_for_features
 * (gsk/gpu/gskvulkanimage.c:176-178) sets GSK_GPU_IMAGE_BLIT from BLIT_SRC ALONE, and gsk_vulkan_
 * device_supports_format (:242-245) then derives GSK_GPU_IMAGE_CAN_MIPMAP from BLIT|FILTERABLE|
 * RENDERABLE. Both directions of that were fatal for us:
 *   - WITH BLIT_SRC and no entrypoint, gsk_gpu_blit_op / gsk_gpu_mipmap_op call vkCmdBlitImage
 *     (gskgpublitop.c:98, gskgpumipmapop.c:96), Mesa's vk_common_CmdBlitImage forwards into the NULL
 *     CmdBlitImage2 slot, and the client dies on a jump to 0 — `nautilus: segfault at 0 ip 0x0`.
 *   - WITHOUT BLIT_SRC there is no CAN_MIPMAP, so gsk_vulkan_device_check_format (:293-317) rejects
 *     EVERY format and every fallback whenever GSK asks for a mipmappable offscreen; the image
 *     constructor returns NULL, gsk_gpu_copy_image uses it unchecked, and the client dies on a NULL
 *     deref inside libgtk-4 instead — `nautilus: segfault at fffffffffffffff0`. GTK has no path that
 *     copes with a Vulkan driver that cannot blit; both were confirmed live, and bisected with
 *     GSK_GPU_DISABLE=mipmap (the only value that kept nautilus alive).
 * So the blit has to be real. It is: two LINEAR, host-mapped images and a resampling row copy.
 *
 * What is deliberately NOT backed, fail-closed and consistent with the rest of the driver:
 *   - Any mip level or array layer other than 0 is rejected: an infinigpu image is one packed-linear
 *     level-0 plane, and addressing another subresource through level 0's stride would corrupt it.
 *   - Mirrored, empty, out-of-bounds, or non-2D regions are rejected rather than silently transformed.
 *   - Format conversion and multisample blits are rejected because the runner only resamples raw texels.
 * The complete list is preflighted before reservation so an invalid late region cannot leave a partial
 * command behind. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBlitImage2(VkCommandBuffer commandBuffer, const VkBlitImageInfo2 *pInfo)
{
   if (!pInfo || !infinigpu_counted_payload_valid(pInfo->regionCount, pInfo->pRegions != NULL))
      return;

   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_image *src = infinigpu_image_from_handle(pInfo->srcImage);
   struct infinigpu_image *dst = infinigpu_image_from_handle(pInfo->dstImage);

   if (!src || !dst || src->vk.format != dst->vk.format ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT || dst->vk.samples != VK_SAMPLE_COUNT_1_BIT) {
      IGPU_TRACE("BlitImage2: rejecting incompatible images, formats, or sample counts");
      return;
   }

   const uint32_t src_aspects = vk_format_aspects(src->vk.format);
   const uint32_t dst_aspects = vk_format_aspects(dst->vk.format);
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkImageBlit2 *r = &pInfo->pRegions[i];
      if (!infinigpu_image_copy_subresource_supported(
             r->srcSubresource.aspectMask, src_aspects, r->srcSubresource.mipLevel,
             r->srcSubresource.baseArrayLayer, r->srcSubresource.layerCount) ||
          !infinigpu_image_copy_subresource_supported(
             r->dstSubresource.aspectMask, dst_aspects, r->dstSubresource.mipLevel,
             r->dstSubresource.baseArrayLayer, r->dstSubresource.layerCount) ||
          !infinigpu_image_blit_rectangle_fits(
             src->vk.extent.width, src->vk.extent.height,
             r->srcOffsets[0].x, r->srcOffsets[0].y, r->srcOffsets[0].z,
             r->srcOffsets[1].x, r->srcOffsets[1].y, r->srcOffsets[1].z) ||
          !infinigpu_image_blit_rectangle_fits(
             dst->vk.extent.width, dst->vk.extent.height,
             r->dstOffsets[0].x, r->dstOffsets[0].y, r->dstOffsets[0].z,
             r->dstOffsets[1].x, r->dstOffsets[1].y, r->dstOffsets[1].z)) {
         IGPU_TRACE("BlitImage2: rejecting unsupported region %u", i);
         return;
      }
   }

   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      if (!IGPU_RESERVE(cmd, image_copies, image_copy_count, INFINIGPU_INIT_IMAGE_COPIES))
         return;
      const VkImageBlit2 *r = &pInfo->pRegions[i];
      struct infinigpu_pending_image_copy *pc = &cmd->image_copies[cmd->image_copy_count++];
      pc->src = src;
      pc->dst = dst;
      pc->src_offset = (VkOffset3D){ r->srcOffsets[0].x, r->srcOffsets[0].y, 0 };
      pc->dst_offset = (VkOffset3D){ r->dstOffsets[0].x, r->dstOffsets[0].y, 0 };
      pc->src_extent = (VkExtent3D){ (uint32_t)(r->srcOffsets[1].x - r->srcOffsets[0].x),
                                     (uint32_t)(r->srcOffsets[1].y - r->srcOffsets[0].y), 1 };
      pc->extent     = (VkExtent3D){ (uint32_t)(r->dstOffsets[1].x - r->dstOffsets[0].x),
                                     (uint32_t)(r->dstOffsets[1].y - r->dstOffsets[0].y), 1 };
      pc->filter_linear = (pInfo->filter == VK_FILTER_LINEAR);
      infinigpu_record_op(cmd, INFINIGPU_OP_IMAGE_COPY, cmd->image_copy_count - 1);
   }
}

/* Validate the buffer side of a deferred buffer<->image copy while both Vulkan objects are still
 * live. Submit performs a CPU row walk over the persistent mapping, so recording a range outside the
 * logical VkBuffer would otherwise let malformed regions read or overwrite adjacent guest memory. */
static bool
infinigpu_buffer_image_region_fits(const struct infinigpu_buffer *buf,
                                   const struct infinigpu_image *img,
                                   const VkBufferImageCopy2 *region)
{
   if (!buf || !buf->map || !img || !region)
      return false;

   /* Mirror `infinigpu_run_copy/upload`: compressed formats count bytes per block and block rows,
    * while uncompressed formats naturally have a 1x1 block. This validates the exact image plane and
    * mapped-buffer walk that submit will perform rather than a pixel-sized approximation. */
   const uint32_t bytes_per_block = vk_format_get_blocksize(img->vk.format);
   const uint32_t block_width = vk_format_get_blockwidth(img->vk.format);
   const uint32_t block_height = vk_format_get_blockheight(img->vk.format);
   return infinigpu_buffer_image_copy_region_fits(
      vk_format_aspects(img->vk.format), region->imageSubresource.aspectMask,
      region->imageSubresource.mipLevel, region->imageSubresource.baseArrayLayer,
      region->imageSubresource.layerCount, img->vk.extent.width, img->vk.extent.height,
      region->imageOffset.x, region->imageOffset.y, region->imageOffset.z,
      region->imageExtent.width, region->imageExtent.height, region->imageExtent.depth,
      buf->total_size, region->bufferOffset, bytes_per_block,
      block_width ? block_width : 1, block_height ? block_height : 1,
      region->bufferRowLength, region->bufferImageHeight);
}

/* Can the buffer<->image region `(offset, row_length, img_off, img_ext)` be folded into the region
 * `prev` describes, giving EXACTLY the same bytes in exactly the same places?
 *
 * The second half of the old "coalesce adjacent copy boxes" TODO. A compositor emits damage as a run
 * of boxes that are frequently vertically adjacent with the same x and width — mutter tracks damage
 * in row bands, and zink logs "> 100 copy boxes" on a busy frame. Two such regions describe precisely
 * the bytes one taller region does, so folding them removes a submit-time row loop and a wire record
 * per box at zero semantic cost.
 *
 * Only an EXACT union merges, and that restriction is the whole point: a general rect merge would
 * read or write pixels the app never named — into a buffer the APP owns, on the image→buffer side —
 * which is corruption dressed as an optimization. So all of these must hold: same row length, same
 * column span, same slice, the new box starting exactly where the previous one ended, and the two
 * buffer ranges being contiguous at the image's own row stride. */
static bool
infinigpu_region_extends(const struct infinigpu_image *img, uint64_t prev_offset,
                         uint32_t prev_row_length, VkOffset3D prev_off, VkExtent3D prev_ext,
                         uint64_t offset, uint32_t row_length, VkOffset3D off, VkExtent3D ext)
{
   if (img == NULL || img->vk.extent.width == 0 || prev_row_length != row_length)
      return false;
   if (prev_off.x != off.x || prev_off.z != off.z || prev_ext.width != ext.width ||
       prev_ext.depth != ext.depth || prev_ext.depth != 1)
      return false;
   /* Vertically adjacent, in that order. `int64_t` so a huge extent cannot wrap the sum into a match. */
   if ((int64_t)prev_off.y + (int64_t)prev_ext.height != (int64_t)off.y)
      return false;
   /* Bytes per pixel, derived from the image's own linear stride rather than a format table — and
    * REFUSED when the two disagree, which is what a block-compressed image looks like here (its
    * row_pitch counts block rows, so `pitch / width` is not a pixel size and the arithmetic below
    * would be wrong by the block factor). */
   const uint32_t bpp = img->row_pitch / img->vk.extent.width;
   if (bpp == 0 || bpp * img->vk.extent.width != img->row_pitch)
      return false;
   const uint64_t row_bytes = (uint64_t)(row_length ? row_length : ext.width) * bpp;
   return offset == prev_offset + (uint64_t)prev_ext.height * row_bytes;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                                const VkCopyImageToBufferInfo2 *pInfo)
{
   if (!pInfo || !infinigpu_counted_payload_valid(pInfo->regionCount, pInfo->pRegions != NULL))
      return;

   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_image *src = infinigpu_image_from_handle(pInfo->srcImage);
   struct infinigpu_buffer *dst = infinigpu_buffer_from_handle(pInfo->dstBuffer);

   /* Validate the complete list before touching copy/op state. A malformed late region must not leave
    * an earlier destination write queued or folded into the preceding command. This is the download-side
    * mirror of the upload preflight below. */
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      if (!infinigpu_buffer_image_region_fits(dst, src, &pInfo->pRegions[i])) {
         IGPU_TRACE("CopyImageToBuffer2: rejecting unsupported region %u", i);
         return;
      }
   }

   /* Defer each region to submit, in record order — the host must render into the image first. */
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkBufferImageCopy2 *r = &pInfo->pRegions[i];
      /* Fold into the previous copy when the two are one taller box (infinigpu_region_extends). The
       * previous copy must also be the LAST operation recorded: the op list is the record ORDER, and
       * folding across an intervening draw would move this copy back before it. */
      if (cmd->copy_count > 0 && cmd->op_count > 0 &&
          cmd->ops[cmd->op_count - 1].kind == (uint8_t)INFINIGPU_OP_COPY &&
          cmd->ops[cmd->op_count - 1].index == cmd->copy_count - 1) {
         struct infinigpu_pending_copy *prev = &cmd->copies[cmd->copy_count - 1];
         if (prev->src == src && prev->dst == dst &&
             infinigpu_region_extends(src, prev->buffer_offset, prev->buffer_row_length,
                                      prev->image_offset, prev->image_extent, r->bufferOffset,
                                      r->bufferRowLength, r->imageOffset, r->imageExtent)) {
            prev->image_extent.height += r->imageExtent.height;
            continue;
         }
      }
      if (!IGPU_RESERVE(cmd, copies, copy_count, INFINIGPU_INIT_COPIES))
         return;
      struct infinigpu_pending_copy *pc = &cmd->copies[cmd->copy_count++];
      pc->src = src;
      pc->dst = dst;
      pc->buffer_offset = r->bufferOffset;
      pc->buffer_row_length = r->bufferRowLength;
      pc->image_offset = r->imageOffset;
      pc->image_extent = r->imageExtent;
      infinigpu_record_op(cmd, INFINIGPU_OP_COPY, cmd->copy_count - 1);
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                               const VkCopyBufferToImageInfo2 *pInfo)
{
   if (!pInfo || !infinigpu_counted_payload_valid(pInfo->regionCount, pInfo->pRegions != NULL))
      return;

   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   struct infinigpu_buffer *src = infinigpu_buffer_from_handle(pInfo->srcBuffer);
   struct infinigpu_image *dst = infinigpu_image_from_handle(pInfo->dstImage);

   /* Validate the complete list before touching upload/op state. In particular, a malformed late
    * region must not leave an earlier upload appended or folded into the preceding command. The shared
    * predicate proves the exact level-0/single-layer aspect, bounded 2D image rectangle, and complete
    * mapped-buffer row walk that submit will use. */
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      if (!infinigpu_buffer_image_region_fits(src, dst, &pInfo->pRegions[i])) {
         IGPU_TRACE("CopyBufferToImage2: rejecting unsupported region %u", i);
         return;
      }
   }

   /* Defer each region to submit, in record order: an upload runs before every draw recorded AFTER
    * it, so a staged texture is in the image's LINEAR-packed memory when the draw samples it. (It no
    * longer jumps ahead of draws recorded BEFORE it — a texture re-uploaded mid-frame must not be
    * seen by the earlier passes that sampled the old contents.) */
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkBufferImageCopy2 *r = &pInfo->pRegions[i];
      /* Same fold as the image→buffer path above, mirrored: a glyph/texture upload split into row
       * bands is one upload. Same "must be the last op" rule, for the same reason. */
      if (cmd->upload_count > 0 && cmd->op_count > 0 &&
          cmd->ops[cmd->op_count - 1].kind == (uint8_t)INFINIGPU_OP_UPLOAD &&
          cmd->ops[cmd->op_count - 1].index == cmd->upload_count - 1) {
         struct infinigpu_pending_upload *prev = &cmd->uploads[cmd->upload_count - 1];
         if (prev->src == src && prev->dst == dst &&
             infinigpu_region_extends(dst, prev->buffer_offset, prev->buffer_row_length,
                                      prev->image_offset, prev->image_extent, r->bufferOffset,
                                      r->bufferRowLength, r->imageOffset, r->imageExtent)) {
            prev->image_extent.height += r->imageExtent.height;
            continue;
         }
      }
      if (!IGPU_RESERVE(cmd, uploads, upload_count, INFINIGPU_INIT_UPLOADS))
         return;
      struct infinigpu_pending_upload *pu = &cmd->uploads[cmd->upload_count++];
      pu->src = src;
      pu->dst = dst;
      pu->buffer_offset = r->bufferOffset;
      pu->buffer_row_length = r->bufferRowLength;
      pu->image_offset = r->imageOffset;
      pu->image_extent = r->imageExtent;
      infinigpu_record_op(cmd, INFINIGPU_OP_UPLOAD, cmd->upload_count - 1);
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                         const VkCopyBufferInfo2 *pInfo)
{
   /* No command buffer needed: the copy below runs EAGERLY (see the note), so nothing is recorded. */
   (void)commandBuffer;
   if (!pInfo ||
       !infinigpu_counted_payload_valid(pInfo->regionCount, pInfo->pRegions != NULL))
      return;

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

   /* Preflight the complete command before its first eager write. Vulkan forbids overlap between the
    * union of source ranges and the union of destination ranges. Check allocation-relative spans when
    * both buffers alias one allocation, including overlap between different region indices; rejecting
    * it also keeps every subsequent memcpy within its non-overlap contract. */
   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkBufferCopy2 *src_region = &pInfo->pRegions[i];
      if (!infinigpu_buffer_copy_region_fits(src->total_size, dst->total_size,
                                             src_region->srcOffset, src_region->dstOffset,
                                             src_region->size))
         return;

      if (src->mem == dst->mem) {
         for (uint32_t j = 0; j < pInfo->regionCount; j++) {
            const VkBufferCopy2 *dst_region = &pInfo->pRegions[j];
            if (!infinigpu_buffer_copy_ranges_disjoint(src->offset, src_region->srcOffset,
                                                       src_region->size, dst->offset,
                                                       dst_region->dstOffset,
                                                       dst_region->size))
               return;
         }
      }
   }

   for (uint32_t i = 0; i < pInfo->regionCount; i++) {
      const VkBufferCopy2 *r = &pInfo->pRegions[i];
      memcpy((char *)dst->map + r->dstOffset,
             (const char *)src->map + r->srcOffset, (size_t)r->size);
   }
}

/* The render area this pass actually covers, with the "zero extent means the whole image" convention
 * infinigpu_run_clear already uses resolved into real numbers so rects can be intersected against it. */
static VkRect2D
infinigpu_effective_render_area(const struct infinigpu_cmd_buffer *cmd)
{
   VkRect2D a = cmd->render_area;
   const struct infinigpu_image *img = cmd->color_att ? cmd->color_att->image : NULL;
   if (a.extent.width == 0 || a.extent.height == 0) {
      a.offset.x = 0;
      a.offset.y = 0;
      a.extent.width = img ? img->vk.extent.width : 0;
      a.extent.height = img ? img->vk.extent.height : 0;
   }
   if (a.offset.x < 0) a.offset.x = 0;
   if (a.offset.y < 0) a.offset.y = 0;
   return a;
}

/* Intersect two rects into `out`; false ⇒ empty (nothing to clear). Arithmetic is done in int64 so a
 * guest-supplied VkOffset2D near INT32_MAX cannot wrap the right/bottom edge. */
static bool
infinigpu_rect_intersect(const VkRect2D *a, const VkRect2D *b, VkRect2D *out)
{
   int64_t ax0 = a->offset.x, ay0 = a->offset.y;
   int64_t bx0 = b->offset.x, by0 = b->offset.y;
   int64_t x0 = ax0 > bx0 ? ax0 : bx0;
   int64_t y0 = ay0 > by0 ? ay0 : by0;
   int64_t ax1 = ax0 + (int64_t)a->extent.width, ay1 = ay0 + (int64_t)a->extent.height;
   int64_t bx1 = bx0 + (int64_t)b->extent.width, by1 = by0 + (int64_t)b->extent.height;
   int64_t x1 = ax1 < bx1 ? ax1 : bx1;
   int64_t y1 = ay1 < by1 ? ay1 : by1;
   if (x0 < 0) x0 = 0;
   if (y0 < 0) y0 = 0;
   if (x1 <= x0 || y1 <= y0)
      return false;
   out->offset.x = (int32_t)x0;
   out->offset.y = (int32_t)y0;
   out->extent.width = (uint32_t)(x1 - x0);
   out->extent.height = (uint32_t)(y1 - y0);
   return true;
}

/* Does `outer` cover every pixel of `inner`? (Both already clamped into the render area.) */
static bool
infinigpu_rect_covers(const VkRect2D *outer, const VkRect2D *inner)
{
   return outer->offset.x <= inner->offset.x && outer->offset.y <= inner->offset.y &&
          (int64_t)outer->offset.x + outer->extent.width >=
             (int64_t)inner->offset.x + inner->extent.width &&
          (int64_t)outer->offset.y + outer->extent.height >=
             (int64_t)inner->offset.y + inner->extent.height;
}

/* The pending clear's rect resolved against the render area ("zero extent means the whole area"). */
static VkRect2D
infinigpu_pending_clear_rect(const struct infinigpu_cmd_buffer *cmd, const VkRect2D *area)
{
   if (cmd->clear_rect.extent.width == 0 || cmd->clear_rect.extent.height == 0)
      return *area;
   return cmd->clear_rect;
}

/* Realise the CURRENTLY PENDING clear as a draw-less pass entry, recorded in the ordered op list so it
 * runs exactly where the app issued it. Submit forwards it as a CLEAR-ONLY SEGMENT (see
 * infinigpu_forward_clear_only): a real forwarded submit carrying a rect clear and no draws.
 *
 * Used when a clear cannot ride a segment: the wire carries ONE clear rect per segment, so a second,
 * non-overlapping clear arriving before any draw has to flush the first. GSK paints its opaque fills
 * as vkCmdClearAttachments and issues several per frame, which is exactly this case, every frame.
 *
 * This was a CPU fill of the attachment's host-mapped memory, and it was WRONG — not slow, wrong. A
 * fill writes guest RAM, so it is invisible to the host's resident render target: whatever the pass
 * did afterwards was written back over it. Two of every GTK4 frame's fills were lost that way (A119:
 * the window body and the headerbar background), and the price of hiding it was closing the host's
 * resident window around each fill — an extra write-back plus re-seed per clear. Forwarding the clear
 * costs neither, and it keeps the clear in the same order and on the same device as everything else. */
static void
infinigpu_flush_pending_clear(struct infinigpu_cmd_buffer *cmd, const VkRect2D *area)
{
   if (!IGPU_RESERVE(cmd, passes, pass_count, INFINIGPU_INIT_RENDER_PASSES))
      return;
   struct infinigpu_render_pass *p = &cmd->passes[cmd->pass_count++];
   infinigpu_capture_state(cmd, p);
   p->render_area = *area;          /* the CLEAR's rect, which is what the segment clears */
   p->has_clear = true;
   p->draw_start = cmd->draw_count;
   p->draw_count = 0;
   /* Stamped like any other segment of this pass: it forwards, so the host reads these. `last_in_pass`
    * belongs to CmdEndRendering, the one place that decides which entry closes the pass. */
   p->first_in_pass = cmd->pass_first_pending;
   p->last_in_pass = false;
   cmd->pass_first_pending = false;
   infinigpu_record_op(cmd, INFINIGPU_OP_PASS, cmd->pass_count - 1);
   cmd->has_clear = false;
}

/* zink issues mid-render-pass attachment clears (glClear that can't be deferred to a loadOp) through
 * CmdClearAttachments (zink_clear.c: clear_in_rp, and zink_clear_texture_dynamic's partial-box clear).
 * It is core VK 1.0 but weak/undefined in BOTH this ICD and Mesa vk_common (no alias-merge), so leaving
 * it NULL is a call-through-NULL SIGSEGV the moment a GL app clears inside a pass.
 *
 * There are three shapes, and this now services all three RATHER THAN DROPPING TWO OF THEM:
 *
 *   1. Whole render area, before any draw of this pass — the pass's clear. Folded into the same
 *      has_clear/clear_value the loadOp=CLEAR path uses, so the host does a real GPU LOAD_OP_CLEAR.
 *      Unchanged, and still the dominant case.
 *   2. A SCISSORED rect (pRects smaller than the render area). The load-op is all-or-nothing, so
 *      folding this into it would clear the WHOLE target. The rect is recorded as the pending clear's
 *      rect and rides the wire (ABI 0.20 `ForwardedCmdListTail.clear_*`); the host replays it as the
 *      vkCmdClearAttachments it is, inside the render pass, with the LOAD variant so everything
 *      outside the rectangle survives. Not a corner case: zink turns every glScissor+glClear into
 *      this, and zink_clear_texture_dynamic clears a sub-box with loadOp=LOAD (`if (!full_clear)`).
 *   3. A clear issued AFTER draws in the same pass. Previously discarded outright — and the gate was
 *      the whole COMMAND BUFFER's draw count, so any earlier pass having drawn dropped it too. Now the
 *      open segment is CLOSED here, which is the exact semantics: the draws recorded before the clear
 *      forward without it, and the clear rides the next segment, so it wipes what came before and not
 *      what comes after. No CPU fill, no pass-residency break — the host clears inside the target it
 *      already owns.
 *
 * A clear is PENDING until a segment consumes it, and the wire carries one per submit. A second clear
 * arriving before any draw is therefore resolved here: if it covers the pending one it simply replaces
 * it (exact), and otherwise the pending one is flushed as a draw-less CPU clear first (also exact, at
 * the cost of one write-back + preload). Ordering is preserved either way, including the
 * loadOp-clear-then-scissored-clear case, where the loadOp clear is the one that gets flushed —
 * in Vulkan it happens at CmdBeginRendering, i.e. first.
 *
 * NOT handled, deliberately and without pretending otherwise:
 *   - colorAttachment != 0. This driver forwards a single colour attachment (cmd->color_att), so a
 *     clear aimed at attachment 1+ has no target here at all; skipping it is the same policy the pass
 *     capture already applies to those attachments.
 *   - A NULL color_att — a pass CmdBeginRendering dropped because its view selects mip/array level
 *     N > 0 (this driver only backs level 0). The clear is dropped WITH the pass, exactly as
 *     CmdBeginRendering drops the loadOp clear, so it cannot scribble on level 0 either.
 *   - baseArrayLayer != 0: an infinigpu image is one packed level-0 plane, and every render path folds
 *     onto layer 0; clearing layer 0 for a rect that names a different layer would corrupt the image.
 *   - DEPTH/STENCIL aspects. Not a silent drop in effect: the guest has no depth storage at all, and
 *     the host allocates + clears a fresh depth attachment for every forwarded segment that enables
 *     depth, so depth is already cleared at least as often as the app asks. Stencil is unimplemented
 *     driver-wide. Neither can be expressed by run_clear (it packs 4-bpp colour). */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdClearAttachments(VkCommandBuffer commandBuffer, uint32_t attachmentCount,
                              const VkClearAttachment *pAttachments, uint32_t rectCount,
                              const VkClearRect *pRects)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (!infinigpu_counted_payload_valid(attachmentCount, pAttachments != NULL) ||
       !infinigpu_counted_payload_valid(rectCount, pRects != NULL))
      return;
   if (!cmd->color_att)
      return;
   const VkRect2D area = infinigpu_effective_render_area(cmd);
   if (area.extent.width == 0 || area.extent.height == 0)
      return;

   /* Validate the complete cross product before closing or appending any segment. A malformed late
    * attachment/rectangle must not preserve clears recorded from earlier pairs. */
   for (uint32_t i = 0; i < attachmentCount; i++) {
      for (uint32_t r = 0; r < rectCount; r++) {
         if (!infinigpu_clear_attachment_pair_supported(
                pAttachments[i].aspectMask, pAttachments[i].colorAttachment,
                pRects[r].baseArrayLayer, pRects[r].layerCount,
                VK_IMAGE_ASPECT_COLOR_BIT))
            return;
      }
   }

   for (uint32_t i = 0; i < attachmentCount; i++) {
      const VkClearAttachment *a = &pAttachments[i];
      for (uint32_t r = 0; r < rectCount; r++) {
         const VkClearRect *cr = &pRects[r];
         VkRect2D hit;
         if (!infinigpu_rect_intersect(&cr->rect, &area, &hit))
            continue;   /* fully scissored away — clearing nothing IS the correct result */
         /* THE CLEAR APPLIES TO WHAT COMES AFTER IT, NOT WHAT CAME BEFORE. Closing the open segment
          * is the whole fix for the post-draw case: those draws forward with the state (and load-op)
          * they were recorded under, and this clear becomes the next segment's. */
         infinigpu_close_segment(cmd);
         /* One pending clear at a time (one rect per submit on the wire). A new clear that covers the
          * pending one overwrites it outright — drop it. Otherwise flush the pending one first so both
          * happen, in order. */
         if (cmd->has_clear) {
            const VkRect2D pending = infinigpu_pending_clear_rect(cmd, &area);
            if (infinigpu_rect_covers(&hit, &pending))
               cmd->has_clear = false;
            else
               infinigpu_flush_pending_clear(cmd, &pending);
         }
         cmd->clear_value = a->clearValue.color;
         cmd->clear_rect = hit;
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
   uint64_t fill_size = 0;
   if (!dst || !dst->map ||
       !infinigpu_fill_buffer_range_fits(dst->total_size, dstOffset, size,
                                         size == VK_WHOLE_SIZE, &fill_size))
      return;
   uint32_t *p = (uint32_t *)((char *)dst->map + dstOffset);
   for (uint64_t w = 0, n = fill_size / 4; w < n; w++)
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
   if (!dst || !dst->map ||
       !infinigpu_update_buffer_range_fits(dst->total_size, dstOffset, dataSize,
                                            pData != NULL))
      return;
   memcpy((char *)dst->map + dstOffset, pData, dataSize);
}

/* --- VK_EXT_transform_feedback command entrypoints ---------------------------------------------
 * We advertise VK_EXT_transform_feedback (infinigpu_physical_device.c) to satisfy the ES 3.0 version
 * gate: zink turns have_EXT_transform_feedback into GL_EXT_transform_feedback, which Mesa's
 * compute_version_es2 REQUIRES for ver_3_0.
 *
 * ABI 0.34 MADE THAT ADVERTISEMENT TRUE. What was here was six empty bodies and a comment calling
 * them "safe no-ops ... fail-safe, not fail-loud", on the grounds that compositors never stream out
 * vertices. That reasoning covered the desktop and nothing else: an app that DID stream out got
 * untouched feedback buffers plus a success return, and infinigpu_query.c reported "primitives
 * written = 0" as if it were a measurement. Silence about a wrong answer is not fail-safe.
 *
 * The capture now rides the wire: the bound output and counter buffers go as REGISTER_BLOB res_ids
 * (the same channel MRT's extra attachments use), the host wraps the segment's draws in
 * vkCmdBegin/EndTransformFeedbackEXT, and the varyings land in the guest's OWN pages — capture is
 * the first thing on this wire the host writes rather than reads, and reaching the guest pages
 * directly is what makes the result visible without a return channel.
 *
 * The one thing that cannot be resolved here is vkCmdDrawIndirectByteCountEXT's vertex count: it is
 * counterValue / vertexStride, and the counter was written BY THE GPU. So that draw is forwarded
 * whole and the host, where the counter is live, issues the real command. */

/* Resolve a VkBuffer into the memory identity a capture needs. The BUFFER POINTER is deliberately
 * not retained — A114 proved a guest object named by a command buffer can be destroyed before submit
 * — so what is recorded is the GEM handle + offset, which outlive the VkBuffer because the MEMORY
 * does. Returns false for an unbound or NULL buffer, which the caller reports rather than captures
 * into nothing. */
static bool
infinigpu_xfb_slot(struct infinigpu_xfb_buffer *slot, VkBuffer _buf, VkDeviceSize offset,
                   VkDeviceSize size)
{
   VK_FROM_HANDLE(infinigpu_buffer, buf, _buf);
   if (!buf || !buf->mem)
      return false;
   /* VK_WHOLE_SIZE means "to the end of the buffer" — resolve it HERE, where the buffer is still
    * alive to answer, rather than sending a sentinel the host would have to interpret without it. */
   const uint64_t avail = (buf->total_size > offset) ? (buf->total_size - offset) : 0;
   const uint64_t want = (size == VK_WHOLE_SIZE) ? avail : size;
   const uint64_t len = (want < avail) ? want : avail;
   if (len == 0 ||
       !infinigpu_buffer_u32_wire_range_fits(buf->offset, offset, len))
      return false;
   slot->gem_handle = buf->mem->gem_handle;
   slot->mem_offset = (uint32_t)buf->offset;
   slot->offset = (uint32_t)offset;
   slot->size = (uint32_t)len;
   slot->res_id = 0;   /* registered lazily at submit, then cached on the slot */
   return true;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBindTransformFeedbackBuffersEXT(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                                             uint32_t bindingCount, const VkBuffer *pBuffers,
                                             const VkDeviceSize *pOffsets, const VkDeviceSize *pSizes)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (!infinigpu_counted_payload_valid(bindingCount, pBuffers != NULL) ||
       !infinigpu_counted_payload_valid(bindingCount, pOffsets != NULL))
      return;

   /* Resolve every slot into scratch storage before touching cmd state. A later invalid buffer must
    * not leave the earlier bindings from the same Vulkan command installed. */
   struct infinigpu_xfb_buffer staged[INFINIGPU_MAX_XFB_BUFFERS];
   if (!infinigpu_counted_range_fits(INFINIGPU_MAX_XFB_BUFFERS, firstBinding, bindingCount)) {
      IGPU_TRACE("CmdBindTransformFeedbackBuffers: range [%u, +%u) exceeds advertised "
                 "maxTransformFeedbackBuffers=%u — failing the submit", firstBinding, bindingCount,
                 INFINIGPU_MAX_XFB_BUFFERS);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }

   for (uint32_t i = 0; i < bindingCount; i++) {
      const VkDeviceSize size = pSizes ? pSizes[i] : VK_WHOLE_SIZE;
      if (!infinigpu_xfb_slot(&staged[i], pBuffers[i], pOffsets[i], size)) {
         IGPU_TRACE("CmdBindTransformFeedbackBuffers: binding %u has no valid bound range — failing "
                    "the submit rather than capturing nowhere", firstBinding + i);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         return;
      }
   }

   for (uint32_t i = 0; i < bindingCount; i++)
      cmd->xfb_buffers[firstBinding + i] = staged[i];
}

/* Open the capture bracket. The counter buffers are OPTIONAL in Vulkan (pCounterBuffers may be NULL,
 * meaning "start every stream at offset 0"), and a NULL entry inside a non-NULL array is legal too —
 * both are recorded as an empty slot rather than as an error. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdBeginTransformFeedbackEXT(VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
                                       uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
                                       const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (!infinigpu_xfb_begin_allowed(cmd->rendering_active, cmd->xfb_active)) {
      IGPU_TRACE("CmdBeginTransformFeedback: rendering must be active and capture inactive — failing "
                 "the submit");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }
   if (!infinigpu_counted_range_fits(INFINIGPU_MAX_XFB_BUFFERS, firstCounterBuffer,
                                     counterBufferCount)) {
      IGPU_TRACE("CmdBeginTransformFeedback: counter range [%u, +%u) exceeds capacity %u",
                 firstCounterBuffer, counterBufferCount, INFINIGPU_MAX_XFB_BUFFERS);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }

   struct infinigpu_xfb_buffer staged[INFINIGPU_MAX_XFB_BUFFERS];
   bool replace[INFINIGPU_MAX_XFB_BUFFERS] = { false };
   if (pCounterBuffers) {
      for (uint32_t i = 0; i < counterBufferCount; i++) {
         if (pCounterBuffers[i] == VK_NULL_HANDLE)
            continue;
         const VkDeviceSize off = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0;
         /* A counter is one uint32. Sizing it exactly is what lets the host bounds-check the write it
          * makes at End without trusting a length the guest chose. */
         if (!infinigpu_xfb_slot(&staged[i], pCounterBuffers[i], off, 4)) {
            IGPU_TRACE("CmdBeginTransformFeedback: counter %u has no valid bound range — failing the "
                       "submit", firstCounterBuffer + i);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            return;
         }
         replace[i] = true;
      }
   }

   for (uint32_t i = 0; i < counterBufferCount; i++) {
      if (replace[i])
         cmd->xfb_counters[firstCounterBuffer + i] = staged[i];
   }
   cmd->xfb_active = true;
}

/* Close the bracket. The counter buffers named here are the ones the host writes the final byte
 * count into; Vulkan allows a different set from Begin's, so they are merged into the same slots
 * rather than replacing them — a slot named by either call must reach the host. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdEndTransformFeedbackEXT(VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
                                     uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
                                     const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   if (!infinigpu_xfb_lifecycle_transition_allowed(cmd->xfb_active, false)) {
      IGPU_TRACE("CmdEndTransformFeedback: capture is not active — failing the submit");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }
   if (!infinigpu_counted_range_fits(INFINIGPU_MAX_XFB_BUFFERS, firstCounterBuffer,
                                     counterBufferCount)) {
      IGPU_TRACE("CmdEndTransformFeedback: counter range [%u, +%u) exceeds capacity %u",
                 firstCounterBuffer, counterBufferCount, INFINIGPU_MAX_XFB_BUFFERS);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }

   struct infinigpu_xfb_buffer staged[INFINIGPU_MAX_XFB_BUFFERS];
   bool replace[INFINIGPU_MAX_XFB_BUFFERS] = { false };
   if (pCounterBuffers) {
      for (uint32_t i = 0; i < counterBufferCount; i++) {
         const uint32_t c = firstCounterBuffer + i;
         if (pCounterBuffers[i] == VK_NULL_HANDLE || cmd->xfb_counters[c].gem_handle != 0)
            continue;   /* already named at Begin — same buffer, keep the slot */
         const VkDeviceSize off = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0;
         if (!infinigpu_xfb_slot(&staged[i], pCounterBuffers[i], off, 4)) {
            IGPU_TRACE("CmdEndTransformFeedback: counter %u has no valid bound range — failing the "
                       "submit", c);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            return;
         }
         replace[i] = true;
      }
   }

   for (uint32_t i = 0; i < counterBufferCount; i++) {
      if (replace[i])
         cmd->xfb_counters[firstCounterBuffer + i] = staged[i];
   }
   cmd->xfb_active = false;
}

/* The indexed-query pair (VK_EXT_transform_feedback xfb-stream queries) lives in infinigpu_query.c
 * with the rest of the query state, and shares the plain pair's recorder. */

/* An xfb-counter-driven draw (glDrawTransformFeedback). ABI 0.34: no longer a no-op.
 *
 * The vertex count is counterValue / vertexStride and the counter was written by the GPU at the end
 * of a previous capture, so no correct CPU-side value exists at record time — which is why this is
 * forwarded whole instead of being resolved into an ordinary draw the way vkCmdDrawIndirect is. A
 * DrawCmdWire is recorded with a zero count and the INDIRECT_BYTE_COUNT flag, and its real
 * parameters ride the side array; the host issues the true vkCmdDrawIndirectByteCountEXT. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_CmdDrawIndirectByteCountEXT(VkCommandBuffer commandBuffer, uint32_t instanceCount,
                                      uint32_t firstInstance, VkBuffer counterBuffer,
                                      VkDeviceSize counterBufferOffset, uint32_t counterOffset,
                                      uint32_t vertexStride)
{
   VK_FROM_HANDLE(infinigpu_cmd_buffer, cmd, commandBuffer);
   /* A zero stride would make the host divide by zero. It is a guest bug, not a wire ambiguity, so
    * it fails here where the message can name the call. */
   if (vertexStride == 0) {
      IGPU_TRACE("CmdDrawIndirectByteCountEXT: vertexStride is 0 — the vertex count would be a "
                 "division by zero; failing the submit");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }
   if (cmd->xfb_indirect_count >= INFINIGPU_MAX_XFB_BUFFERS) {
      IGPU_TRACE("CmdDrawIndirectByteCountEXT: more than %u counter-driven draws in one recording — "
                 "failing the submit", INFINIGPU_MAX_XFB_BUFFERS);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }
   /* The counter this draw reads has to reach the host as a counter buffer even if no
    * Begin/EndTransformFeedback in THIS recording named it — the capture that filled it may have
    * been a previous submit entirely, which is the normal glDrawTransformFeedback shape. Find its
    * slot or claim a free one. */
   VK_FROM_HANDLE(infinigpu_buffer, counter_buf, counterBuffer);
   uint64_t forwarded_size;
   if (!counter_buf ||
       !infinigpu_buffer_relative_range_fits(counter_buf->total_size, counterBufferOffset,
                                             counterOffset, sizeof(uint32_t), &forwarded_size)) {
      IGPU_TRACE("CmdDrawIndirectByteCountEXT: counterBufferOffset + counterOffset + 4 is outside "
                 "the counter buffer — failing the submit");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }

   struct infinigpu_xfb_buffer probe;
   memset(&probe, 0, sizeof probe);
   /* The resource begins at counterBufferOffset, while Vulkan applies counterOffset inside it. The
    * forwarded span must therefore include both the skipped prefix and the four-byte counter. */
   if (!infinigpu_xfb_slot(&probe, counterBuffer, counterBufferOffset, forwarded_size)) {
      IGPU_TRACE("CmdDrawIndirectByteCountEXT: the counter buffer has no bound memory or its range "
                 "cannot be forwarded — failing the submit rather than drawing an arbitrary vertex "
                 "count");
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }
   uint32_t idx = UINT32_MAX;
   bool claim_slot = false;
   for (uint32_t i = 0; i < INFINIGPU_MAX_XFB_BUFFERS; i++) {
      if (cmd->xfb_counters[i].gem_handle == probe.gem_handle &&
          cmd->xfb_counters[i].mem_offset == probe.mem_offset &&
          cmd->xfb_counters[i].offset == probe.offset) {
         idx = i;
         break;
      }
   }
   if (idx == UINT32_MAX) {
      for (uint32_t i = 0; i < INFINIGPU_MAX_XFB_BUFFERS; i++) {
         if (cmd->xfb_counters[i].gem_handle == 0) {
            idx = i;
            claim_slot = true;
            break;
         }
      }
   }
   if (idx == UINT32_MAX) {
      IGPU_TRACE("CmdDrawIndirectByteCountEXT: no free counter slot (all %u in use) — failing the "
                 "submit", INFINIGPU_MAX_XFB_BUFFERS);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }
   /* Record the draw itself with a zero vertex count: the count is the one thing that does NOT come
    * from here. `infinigpu_record_draw` stamps the per-draw viewport/scissor/depth-range exactly as
    * it does for any other draw, so a counter-driven draw is clipped and transformed like its
    * neighbours. Resolve the counter slot first, but do not claim or grow it until recording
    * succeeds: an overflowing draw list must not leave unrelated transform-feedback state changed. */
   const uint32_t at = cmd->draw_count;
   infinigpu_record_draw(cmd, 0, instanceCount, 0, firstInstance, 0, false);
   if (cmd->draw_count == at)
      return;   /* the recorder refused it (overflow) and has already failed the buffer */

   if (claim_slot) {
      cmd->xfb_counters[idx] = probe;
   } else if (cmd->xfb_counters[idx].size < probe.size) {
      /* Begin/End may have registered only the first uint32 at this base. Grow the slot so this
       * draw's relative counter read remains inside the host-visible VkBuffer. */
      cmd->xfb_counters[idx].size = probe.size;
   }
   cmd->draws[at].indirect_byte_count = true;
   struct infinigpu_xfb_indirect *ind = &cmd->xfb_indirect[cmd->xfb_indirect_count++];
   ind->draw_index = at;
   ind->counter_index = idx;
   ind->counter_offset = counterOffset;
   ind->vertex_stride = vertexStride;
}
