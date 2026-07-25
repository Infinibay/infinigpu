/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * Phase-1 own-remoting Vulkan ICD for the "infinigpu" remote GPU.
 * Based in part on Mesa's lavapipe and venus drivers.
 *
 * The driver never compiles shaders. It captures the app's SPIR-V + draw state
 * and forwards it, over the DRM render node (DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED),
 * to the host, which replays it on a real GPU and DMA-writes the result into a
 * DRM dumb buffer that backs the color image's VkDeviceMemory.
 */

#ifndef INFINIGPU_PRIVATE_H
#define INFINIGPU_PRIVATE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Set INFINIGPU_DEBUG=1 to trace ICD bring-up (host smoke + real guest VM boot).
 * Off by default; never fires in production. Shared by every TU. */
#define IGPU_TRACE(...) do { \
   if (getenv("INFINIGPU_DEBUG")) { \
      fprintf(stderr, "[infinigpu] " __VA_ARGS__); fputc('\n', stderr); \
   } } while (0)

#include "c11/threads.h"
#include "util/list.h"

#include "vk_buffer.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_descriptor_set_layout.h"
#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_image.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_pipeline_layout.h"
#include "vk_queue.h"
#include "vk_sampler.h"
#include "vk_shader_module.h"
#include "vk_sync.h"
#include "vk_sync_timeline.h"

/* Mesa's common WSI layer (VK_KHR_surface/swapchain + headless/display present).
 * Provides `struct wsi_device` and the three wsi_*_entrypoints tables we merge
 * into our dispatch tables. Header comes in via idep_vulkan_wsi (meson). */
#include "wsi_common.h"

/* Generated (vk_entrypoints_gen.py --prefix infinigpu --proto --weak):
 * declares infinigpu_{instance,physical_device,device}_entrypoints tables and
 * VKAPI_ATTR prototypes for every infinigpu_* entrypoint. */
#include "infinigpu_entrypoints.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Advertised device apiVersion (physical device). */
#define INFINIGPU_API_VERSION VK_API_VERSION_1_3

/* A graphics pipeline forwards at most a vertex + fragment stage for now. */
#define INFINIGPU_MAX_STAGES 2

/* Phase-2b recording limits. The wire is single-binding (interleaved binding 0), but real apps —
 * and zink, which maps each GL attribute to its OWN Vulkan binding — bind attributes across many
 * bindings/buffers, so we capture the layout of up to this many bindings and gather them into one
 * packed vertex buffer at submit (infinigpu_sync.c). We capture at most this many vertex-input
 * attributes and draws per command buffer, and cap push constants at the Vulkan maximum (256 B). */
#define INFINIGPU_MAX_ATTRS 16
#define INFINIGPU_MAX_VBINDINGS 16
/* A real compositor (mutter) records FAR more draws/copies per command buffer than a triangle test:
 * a damage-heavy frame issues one copy per damage box (zink logs "> 100 copy boxes") plus many draws.
 * The old caps (DRAWS 512, COPIES 4, UPLOADS 8) overflowed -> vkEndCommandBuffer returned
 * VK_ERROR_OUT_OF_HOST_MEMORY -> zink discarded the frame -> black screen. Sized generously to clear a
 * 4K compositor frame; still a fixed ceiling (a frame beyond it fails closed rather than corrupting).
 * TODO(perf): make these grow dynamically + coalesce adjacent copy boxes, and cap present to ~60fps in
 * the device server so the forwarded copy volume is bounded regardless of compositor repaint rate. */
#define INFINIGPU_MAX_DRAWS 4096
#define INFINIGPU_MAX_PUSH_CONST 256

/* How many descriptor sets a command buffer tracks — MUST match the maxBoundDescriptorSets we advertise
 * (infinigpu_physical_device.c), or an app binding a set we told it was legal would be silently dropped.
 * A set is recorded in ITS OWN slot, keyed by the `firstSet` index it was bound at: zink splits its
 * resources across sets (the push set 0 carries the MVP uniform block, set 2 the combined image
 * samplers) and binds them in SEPARATE vkCmdBindDescriptorSets calls, so collapsing them into one
 * pointer discarded whichever was bound first — the textured composite then forwarded either no UBO or
 * no texture (item-6 black desktop). At submit every occupied slot is gathered. */
#define INFINIGPU_MAX_BOUND_SETS 8

struct infinigpu_instance {
   struct vk_instance vk;
};

struct infinigpu_physical_device {
   struct vk_physical_device vk;

   /* Open fd of /dev/dri/renderD128 whose drm name == "infinigpu". */
   int drm_fd;

   /* Mesa common-WSI state. Embedded (not a pointer): wsi_device_init fills it,
    * pdev->vk.wsi_device points at it, wsi_device_finish tears it down. Software
    * present path (sw + wants_linear) — see infinigpu_wsi.c. */
   struct wsi_device wsi_device;

   /* CPU binary sync (+ an emulated timeline built on it) registered as the
    * device's supported sync types — see infinigpu_sync.c. */
   const struct vk_sync_type *sync_types[3];
   struct vk_sync_timeline_type sync_timeline_type;
};

/* WSI bring-up/teardown (infinigpu_wsi.c). Called from physical-device
 * init/destroy. init_wsi advertises nothing itself — the surface/swapchain
 * extension entries live in the instance/device extension tables. */
VkResult infinigpu_init_wsi(struct infinigpu_physical_device *pdev);
void infinigpu_finish_wsi(struct infinigpu_physical_device *pdev);

struct infinigpu_queue {
   struct vk_queue vk;
   struct infinigpu_device *device;
};

struct infinigpu_device {
   struct vk_device vk;
   struct infinigpu_physical_device *physical_device;
   struct infinigpu_queue queue;
};

/* ---- VkDeviceMemory: a DRM dumb buffer + its persistent host mmap ---- */
struct infinigpu_device_memory {
   struct vk_device_memory vk;   /* runtime base; auto-parses the alloc pNext */
   uint32_t gem_handle;          /* DRM_IOCTL_MODE_CREATE_DUMB result */
   void *map;                    /* mmap of the dumb buffer, kept for its lifetime */
   uint64_t map_size;            /* actual (page/stride-rounded) mapped bytes */
};

/* ---- VkImage: a single-plane LINEAR R8G8B8A8-style image ---- */
struct infinigpu_image {
   struct vk_image vk;           /* base, filled by vk_image_init */
   uint64_t size;                /* total linear allocation in bytes */
   uint32_t row_pitch;           /* linear row stride = width * blocksize (packed) */
   uint32_t alignment;           /* memory-requirements alignment */
   struct infinigpu_device_memory *mem;  /* bound backing (NULL until BindImageMemory2) */
   uint64_t mem_offset;          /* VkBindImageMemoryInfo::memoryOffset */
   uint32_t res_id;              /* host blob res_id for texture-by-reference (0 = not registered);
                                  * lazily set on first sampled use, released in vkDestroyImage */
};

struct infinigpu_image_view {
   struct vk_image_view vk;      /* base, filled by vk_image_view_init */
   struct infinigpu_image *image;/* the image this view targets (path to bound memory) */
};

struct infinigpu_buffer {
   struct vk_buffer vk;          /* base, filled by vk_buffer_init */
   struct infinigpu_device_memory *mem;
   uint64_t offset;
   void *map;                    /* mem->map + offset, set in BindBufferMemory2 */
   uint64_t total_size;
};

/* ---- VkPipeline: captured forwarding state (never compiled) ---- */
struct infinigpu_pipeline_stage {
   VkShaderStageFlagBits stage;
   char *entrypoint;             /* strdup of VkPipelineShaderStageCreateInfo::pName */
   uint32_t *spirv;              /* memdup of the SPIR-V words */
   uint32_t spirv_size;          /* bytes */
};

/* One captured vertex-input attribute, pre-mapped to a wire `vk_vformat`. `offset` is the attribute's
 * offset WITHIN its source binding's stride (VkVertexInputAttributeDescription.offset); `binding` is the
 * source binding index. The submit-time gather (infinigpu_sync.c) reads this attribute from binding
 * `binding`'s bound buffer and repacks all attributes into one interleaved single-binding wire buffer. */
struct infinigpu_vertex_attr {
   uint32_t location;
   uint32_t format;   /* infinigpu_abi vk_vformat (INFINIGPU_VFORMAT_*) */
   uint32_t offset;
   uint32_t binding;
};

struct infinigpu_pipeline {
   struct vk_object_base base;
   VkPipelineBindPoint bind_point;
   VkPrimitiveTopology topology;
   uint32_t stage_count;
   struct infinigpu_pipeline_stage stages[INFINIGPU_MAX_STAGES];

   /* Phase-2b vertex-input capture. `vertex_stride` is binding 0's stride and gates the vertex path
    * (0 ⇒ the pipeline reads no vertex buffer, so submit uses the bufferless FORWARDED path). Attributes
    * are captured across ALL bindings (each carries its `.binding`); `binding_stride[b]` is binding b's
    * stride (0 ⇒ that binding is unused, or its stride is dynamic and comes from CmdBindVertexBuffers2).
    * At submit the gather reads each attribute from its binding's buffer and repacks them interleaved. */
   uint32_t vertex_stride;
   uint32_t attr_count;
   struct infinigpu_vertex_attr attrs[INFINIGPU_MAX_ATTRS];
   uint32_t binding_stride[INFINIGPU_MAX_VBINDINGS];
   /* Phase-2d depth-test state, pre-packed as a ForwardedCmdListTail.depth_flags bitfield (0 ⇒ none). */
   uint32_t depth_flags;
   /* Phase-2d-A5 static rasterization+blend state, pre-packed as a ForwardedCmdListTail.raster_flags
    * bitfield (cull mode | front-face-CW? | blend?); 0 ⇒ cull NONE / CCW / blend off (the default). */
   uint32_t raster_flags;
   /* ABI 0.17: attachment 0's colorWriteMask, pre-packed as a ForwardedCmdListTail.color_write_mask
    * bitfield (INFINIGPU_COLOR_WRITE_SET | R|G|B|A). 0 ⇒ RGBA — the value the host hardcoded before,
    * so a pipeline that never set it is unchanged. It could not live in raster_flags: that word has no
    * free bit left, and the mask matters with blending off too. */
   uint32_t color_write_mask;
   /* Extended-dynamic-state (EDS1, core Vulkan 1.3) mask: which of the states this driver forwards the
    * pipeline declared DYNAMIC via pDynamicState (INFINIGPU_DYN_*). For each set bit the static field
    * above is IGNORED per spec and the app supplies the value with a vkCmdSet* — resolved at submit from
    * the command buffer's dynamic values (infinigpu_sync.c). 0 ⇒ everything is static (the common path). */
   uint32_t dynamic_mask;
};

/* A dummy pipeline cache (we never cache — SPIR-V is forwarded, not compiled). */
struct infinigpu_pipeline_cache {
   struct vk_object_base base;
};

/* ---- Descriptors (Phase-2c textures/UBO) — the guest half of forwarded textures ----
 * The ICD doesn't run shaders, so a descriptor set is just a capture of the resources bound to it
 * (a sampled image + sampler for now). At submit, the bound set's image RGBA8 pixels are read from
 * its host-mapped memory and forwarded in the command list; the host binds them through its own
 * descriptor set. Descriptor-set LAYOUTs (runtime `vk_descriptor_set_layout`) and samplers carry no
 * driver state beyond the sampler's filter/address mode. */
struct infinigpu_sampler {
   struct vk_sampler vk;   /* MUST be first (runtime base) */
   bool linear;            /* magFilter == VK_FILTER_LINEAR */
   bool repeat;            /* addressModeU == VK_SAMPLER_ADDRESS_MODE_REPEAT */
   bool clamp_to_border;   /* addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER (ABI 0.15) */
   uint32_t border;        /* INFINIGPU_SAMPLER_BORDER_* preset (ABI 0.15) */
};

struct infinigpu_descriptor_set_layout {
   struct vk_descriptor_set_layout vk;  /* MUST be first (runtime base, ref-counted) */
};

struct infinigpu_descriptor_pool {
   struct vk_object_base base;
   struct list_head sets;   /* infinigpu_descriptor_set::link — freed on reset/destroy */
};

/* One uniform buffer bound in a descriptor set: the buffer + write offset/range + the dstBinding. A set
 * carries SEVERAL (e.g. zink's fixed-function VS reads an MVP matrix at binding 0 and the FS a colour
 * block at binding 4) — keeping only one collapses gl_Position, so they are stored per-binding. */
#define INFINIGPU_MAX_SET_UBOS 8
struct infinigpu_desc_ubo {
   struct infinigpu_buffer *buffer;
   uint64_t offset;
   uint64_t range;
   uint32_t binding;
};

/* One sampled texture bound in a descriptor set: its image + sampler + the dstBinding the sampled image
 * was written at (image@binding, sampler@binding+1). A real material shader binds several. */
#define INFINIGPU_MAX_SET_TEXTURES 8
struct infinigpu_desc_texture {
   struct infinigpu_image_view *image;
   struct infinigpu_sampler *sampler;
   uint32_t binding;
};

struct infinigpu_descriptor_set {
   struct vk_object_base base;
   struct list_head link;                 /* in its pool's `sets` list */
   struct infinigpu_descriptor_pool *pool;
   /* Phase-2c multi-texture: the sampled images bound here (empty ⇒ untextured). Each carries its own
    * dstBinding; at submit they are sorted by binding and forwarded as texture i at tex_binding + 2i. */
   struct infinigpu_desc_texture textures[INFINIGPU_MAX_SET_TEXTURES];
   uint32_t texture_count;
   /* Phase-2c uniform buffers bound here (ubo_count == 0 ⇒ none). Each is keyed by its dstBinding so a
    * VS-UBO (MVP@0) and an FS-UBO (colour@4) both survive; `range == VK_WHOLE_SIZE` ⇒ resolve to
    * total_size - offset at submit. All are forwarded (ABI 0.14 multi-UBO). */
   struct infinigpu_desc_ubo ubos[INFINIGPU_MAX_SET_UBOS];
   uint32_t ubo_count;
   /* Phase-2c read-only storage buffer bound here (NULL ⇒ none). Composes with the UBO + textures in the
    * same set at a distinct binding. Same clamp/resolve rules as the UBO; forwarded as bytes (no writeback). */
   struct infinigpu_buffer *ssbo_buffer;
   uint64_t ssbo_offset;
   uint64_t ssbo_range;
   uint32_t ssbo_binding;                 /* dstBinding the SSBO was written at */
};

/* ---- What a draw segment's bound sets RESOLVED to (item-6 gate 6, texture aliasing) ----
 * A segment captures its state when it OPENS (record time), but the texture/UBO/SSBO gather ran at
 * SUBMIT time by walking `bound_desc_sets` and reading each set's CURRENT contents. A set POINTER is a
 * MUTABLE reference: zink rewrites and recycles set objects aggressively (measured live: 1852 binds
 * over 304 distinct set pointers, one pointer reused 40 times), so by submit a set may already have
 * been rebuilt for a LATER draw — the segment then gathered someone else's resources. That is how the
 * wallpaper's full-screen quad came to sample the 512x512 icon atlas (a magnified Firefox icon over the
 * whole screen). A segment therefore snapshots VALUES here: the images/buffers the sets pointed at when
 * the segment opened, in the exact order submit forwards them. */
struct infinigpu_bound_texture {
   struct infinigpu_image *image;      /* the view's image, resolved at capture; NULL ⇒ image-less slot */
   struct infinigpu_sampler *sampler;  /* NULL ⇒ the host's default sampler state */
   uint32_t set;                       /* the (set, binding) this array index reflects back onto */
   uint32_t binding;
};

struct infinigpu_desc_snapshot {
   /* The sampled images across every bound set, ALREADY sorted by (set, binding) — the ordering the
    * host reflects forwarded texture i onto the i-th shader-declared sampler with. An image-less slot
    * KEEPS its index (it forwards a placeholder); dropping it would shift every later texture. */
   struct infinigpu_bound_texture textures[INFINIGPU_MAX_SET_TEXTURES];
   uint32_t texture_count;
   /* The uniform buffers across every bound set, flattened in (set index, slot) order — the order the
    * gather walked them in. Slots are copied verbatim (an unwritten one has buffer == NULL); submit
    * applies the same map/offset/range validity it always did. */
   struct infinigpu_desc_ubo ubos[INFINIGPU_MAX_SET_UBOS];
   uint32_t ubo_count;
   /* The wire carries exactly ONE storage buffer, so the first bound set holding one wins. */
   struct infinigpu_buffer *ssbo_buffer;
   uint64_t ssbo_offset;
   uint64_t ssbo_range;
   uint32_t ssbo_binding;
};

/* A deferred image->buffer copy, executed at submit AFTER the draw so the host
 * writeback is already in the image's memory. Supports the common readback case. */
#define INFINIGPU_MAX_COPIES 4096   /* was 4 — a compositor damages hundreds of boxes per frame */
struct infinigpu_pending_copy {
   struct infinigpu_image *src;
   struct infinigpu_buffer *dst;
   uint64_t buffer_offset;
   uint32_t buffer_row_length;  /* in texels; 0 => tightly packed (== image width) */
   VkOffset3D image_offset;
   VkExtent3D image_extent;
};

/* A deferred buffer->image copy (texture UPLOAD), executed at submit BEFORE the draw so a sampled
 * texture staged in a buffer is present in the image's (LINEAR-packed) memory when the forwarded
 * draw reads it. The mirror of infinigpu_pending_copy. */
#define INFINIGPU_MAX_UPLOADS 1024   /* was 8 — compositor texture/glyph uploads per frame */
struct infinigpu_pending_upload {
   struct infinigpu_buffer *src;
   struct infinigpu_image *dst;
   uint64_t buffer_offset;
   uint32_t buffer_row_length;  /* in texels; 0 => tightly packed (== image width) */
   VkOffset3D image_offset;
   VkExtent3D image_extent;
};

/* A deferred image->image copy (vkCmdCopyImage2), executed at submit AFTER the draw. The common
 * compositor pattern is "render X → copy X→Y → sample Y later", so X's guest memory must already
 * hold the host DMA-writeback before the copy reads it. A CPU blit between two LINEAR images'
 * host-mapped rows. Without this the destination texture stays ZERO and the composite samples black
 * (item-6 gate 6). */
#define INFINIGPU_MAX_IMAGE_COPIES 256
struct infinigpu_pending_image_copy {
   struct infinigpu_image *src;
   struct infinigpu_image *dst;
   VkOffset3D src_offset;
   VkOffset3D dst_offset;
   VkExtent3D extent;
};

/* One recorded draw (CmdDraw / CmdDrawIndexed) with the dynamic viewport + scissor in effect. Both are
 * PER-DRAW state (a clip rect changes between draws of one pass), so they are captured here rather than
 * in the segment snapshot — they must never split a segment. */
struct infinigpu_draw {
   uint32_t count;            /* vertexCount (non-indexed) or indexCount (indexed) */
   uint32_t instance_count;
   uint32_t first;           /* firstVertex or firstIndex */
   int32_t vertex_offset;    /* CmdDrawIndexed vertexOffset (0 for non-indexed) */
   bool indexed;
   float viewport[4];        /* (x,y,w,h); w == 0 ⇒ host uses the full render target */
   /* (x,y,w,h) clip rect; w == 0 ⇒ NO scissor, host clips to the full render target — the same
    * "zero means full frame" convention viewport[2] uses, so an unset rect is today's behaviour.
    * Cogl enables GL_SCISSOR_TEST for every non-empty clip stack and its bounding box is correct even
    * when the region also needs stencil, so dropping it let clipped content bleed (item-6). */
   int32_t scissor[4];
};

/* A snapshot of ONE render pass's forward-relevant state, captured at CmdEndRendering. A command
 * buffer can contain many render passes (a compositor renders each offscreen FBO — the dock, the top
 * bar, a window — then the final scanout composite, all in ONE cmdbuf). The old model kept only the
 * LAST color attachment + all draws mashed together, so every offscreen render was silently dropped
 * and the composite sampled empty textures (item-6 black desktop). Each pass now snapshots its own
 * target + bound state; draws stay in the shared cmd->draws[] and are referenced by [draw_start,
 * +draw_count). At submit, each pass is forwarded to its OWN attachment in record order, so an
 * offscreen FBO is rendered + DMA'd back to guest RAM BEFORE the composite that samples it. */
#define INFINIGPU_MAX_RENDER_PASSES 512
struct infinigpu_render_pass {
   struct infinigpu_image_view *color_att;
   VkRect2D render_area;
   VkClearColorValue clear_value;
   bool has_clear;
   /* PASS RESIDENCY (ABI 0.18) — where this SEGMENT sits inside the guest render pass it was cut out
    * of. A pass is split on every state change, so the segment count tracks STATE CHANGES, not damage
    * (the top bar is 11 draws in one pass ⇒ 11 submits). Telling the host the boundaries lets it keep
    * ONE resident target for the whole pass: read the target out of guest RAM only at `first_in_pass`,
    * DMA it back only at `last_in_pass`. A pass forwarded as a single segment sets BOTH, which is the
    * pre-0.18 shape (read + write back every submit) — the fail-safe default everywhere.
    * They are deliberately NOT part of infinigpu_state_differs: position is not bound state, and a
    * segment must never split because of it. */
   bool first_in_pass;
   bool last_in_pass;
   struct infinigpu_pipeline *bound_pipeline;
   uint32_t draw_start;                          /* first draw's index into cmd->draws[] */
   uint32_t draw_count;                          /* draws belonging to this pass */
   uint32_t draw_vertex_count;
   struct infinigpu_buffer *vbuf;
   uint64_t vbuf_offset;
   struct infinigpu_buffer *vbufs[INFINIGPU_MAX_VBINDINGS];
   uint64_t vbuf_offsets[INFINIGPU_MAX_VBINDINGS];
   uint32_t vbuf_strides[INFINIGPU_MAX_VBINDINGS];
   struct infinigpu_buffer *ibuf;
   uint64_t ibuf_offset;
   uint32_t index_type;
   bool has_dyn_viewport;
   float dyn_viewport[4];
   uint32_t dyn_set_mask;
   uint32_t dyn_cull_mode;
   VkFrontFace dyn_front_face;
   VkBool32 dyn_depth_test;
   VkBool32 dyn_depth_write;
   VkCompareOp dyn_depth_compare;
   VkPrimitiveTopology dyn_topology;
   uint32_t push_const_len;
   uint8_t push_const[INFINIGPU_MAX_PUSH_CONST];
   struct infinigpu_descriptor_set *bound_desc_sets[INFINIGPU_MAX_BOUND_SETS];
   /* What those sets resolved to WHEN THIS SEGMENT WAS CAPTURED — the resources submit actually
    * forwards. The set pointers above are kept for the load-pass/trace paths, but they are a reference
    * to state that moves; this is the value. */
   struct infinigpu_desc_snapshot desc_snap;
};

/* ---- VkCommandBuffer: direct-record model (no enqueue/replay) ---- */
struct infinigpu_cmd_buffer {
   struct vk_command_buffer vk;  /* MUST be first */
   struct infinigpu_device *device;

   /* accumulated recording state */
   struct infinigpu_pipeline *bound_pipeline;   /* CmdBindPipeline */
   struct infinigpu_image_view *color_att;      /* CmdBeginRendering color attachment 0 */
   VkRect2D render_area;
   VkClearColorValue clear_value;               /* pColorAttachments[0].clearValue (LOAD_OP_CLEAR) */
   bool has_clear;
   /* The pass-position of the segment currently LOADED for submit (infinigpu_load_pass copies them out
    * of the recorded segment; infinigpu_forward_current_pass stamps them onto the wire). Both start
    * true so the no-recorded-pass fallback path — which never loads a segment — forwards its single
    * submit as a whole pass, i.e. exactly today's read-and-write-back-every-submit behaviour. */
   bool first_in_pass;
   bool last_in_pass;
   uint32_t draw_vertex_count;                  /* last CmdDraw vertexCount (bufferless fallback path) */
   uint32_t draw_count;                         /* number of draws recorded (entries in draws[]) */

   /* Phase-2b bound geometry + the multi-draw list. Vertex buffers are captured per binding (zink binds
    * each GL attribute to its own binding), then gathered at submit. `vbuf`/`vbuf_offset` alias binding 0
    * so the trace + the has-vertex-buffer decision keep reading it. `vbuf_strides[b]` is the dynamic
    * per-binding stride from CmdBindVertexBuffers2's pStrides (0 ⇒ use the pipeline's binding_stride[b]). */
   struct infinigpu_buffer *vbuf;               /* CmdBindVertexBuffers2 binding 0 (alias of vbufs[0]) */
   uint64_t vbuf_offset;
   struct infinigpu_buffer *vbufs[INFINIGPU_MAX_VBINDINGS];
   uint64_t vbuf_offsets[INFINIGPU_MAX_VBINDINGS];
   uint32_t vbuf_strides[INFINIGPU_MAX_VBINDINGS];
   struct infinigpu_buffer *ibuf;               /* CmdBindIndexBuffer2 */
   uint64_t ibuf_offset;
   uint32_t index_type;                         /* INFINIGPU_INDEX_TYPE_U16 / _U32 */
   bool has_dyn_viewport;
   float dyn_viewport[4];                       /* last CmdSetViewport viewport 0 (x,y,w,h) */
   /* Last CmdSetScissor scissor 0 (x,y,w,h). Sampled into each recorded draw (like the viewport), NOT
    * into the segment snapshot: it is per-draw state and must not force a segment split. */
   bool has_dyn_scissor;
   int32_t dyn_scissor[4];

   /* Extended-dynamic-state values the app set via vkCmdSet* (EDS1, core 1.3). `dyn_set_mask` is which
    * (INFINIGPU_DYN_*) have been set on this recording; the values are consulted at submit ONLY for the
    * states the bound pipeline declared dynamic (pipeline->dynamic_mask). Reset in CmdBufferBegin. */
   uint32_t dyn_set_mask;
   uint32_t dyn_cull_mode;                      /* VkCullModeFlags from vkCmdSetCullMode */
   VkFrontFace dyn_front_face;                  /* vkCmdSetFrontFace */
   VkBool32 dyn_depth_test;                     /* vkCmdSetDepthTestEnable */
   VkBool32 dyn_depth_write;                    /* vkCmdSetDepthWriteEnable */
   VkCompareOp dyn_depth_compare;               /* vkCmdSetDepthCompareOp */
   VkPrimitiveTopology dyn_topology;            /* vkCmdSetPrimitiveTopology */

   struct infinigpu_draw draws[INFINIGPU_MAX_DRAWS];
   uint32_t push_const_len;                      /* highest push-constant byte written */
   uint8_t push_const[INFINIGPU_MAX_PUSH_CONST]; /* CmdPushConstants payload (offset-placed) */

   /* Phase-2c: the descriptor sets bound on this recording, indexed BY SET NUMBER (the `firstSet` the
    * app bound them at). NULL ⇒ that slot is unbound. Submit gathers textures/UBOs/SSBO across every
    * occupied slot — see INFINIGPU_MAX_BOUND_SETS. */
   struct infinigpu_descriptor_set *bound_desc_sets[INFINIGPU_MAX_BOUND_SETS];

   /* The resolved bindings the submit-time gather reads (infinigpu_sync.c). Loaded from the pass being
    * forwarded by infinigpu_load_pass; the no-render-pass fallback resolves the live sets into it. */
   struct infinigpu_desc_snapshot desc_snap;

   /* Texture uploads (buffer->image), run BEFORE the forwarded draw. */
   struct infinigpu_pending_upload uploads[INFINIGPU_MAX_UPLOADS];
   uint32_t upload_count;

   struct infinigpu_pending_copy copies[INFINIGPU_MAX_COPIES];
   uint32_t copy_count;

   /* Image->image copies (vkCmdCopyImage2), run AFTER the draw. */
   struct infinigpu_pending_image_copy image_copies[INFINIGPU_MAX_IMAGE_COPIES];
   uint32_t image_copy_count;

   /* The render passes recorded in THIS command buffer (one per CmdBeginRendering/EndRendering pair),
    * each forwarded to its own attachment at submit. `cur_pass_draw_start` marks where the in-progress
    * pass's draws begin in the shared draws[] list. Reset in BeginCommandBuffer. */
   struct infinigpu_render_pass passes[INFINIGPU_MAX_RENDER_PASSES];
   uint32_t pass_count;
   uint32_t cur_pass_draw_start;

   /* PASS RESIDENCY bookkeeping (ABI 0.18), both reset at every CmdBeginRendering:
    *   `pass_seg_first` — the passes[] index where THIS guest pass's segments begin, so
    *      CmdEndRendering can find the segment it just closed and stamp it `last_in_pass`;
    *   `pass_first_pending` — no segment of this pass has been emitted yet, so the next one opened
    *      is its FIRST (the one that reads the target out of guest RAM). */
   uint32_t pass_seg_first;
   bool pass_first_pending;

   /* Per-DRAW state segmentation (item-6 gate 6). Real content rebinds state between draws — GNOME's
    * top bar is 11 draws in ONE pass, each with its own vertex buffer + glyph atlas. Snapshotting once
    * per pass (at CmdEndRendering = the LAST state) forwarded 10 of those 11 draws with the wrong
    * bindings, so their attributes gathered as zeros/garbage and the FBO came out a flat colour (the
    * black desktop). Instead, a pass's draws are split into SEGMENTS of consecutive draws that share
    * byte-identical bound state: `seg_state` is captured at the segment's FIRST draw — the state those
    * draws actually used — and is what the segment forwards. `seg_state.draw_start` marks the segment's
    * first draw; its draw_count is filled in when the segment closes. */
   bool seg_open;
   struct infinigpu_render_pass seg_state;
};

/* ---- The driver's CPU binary sync (infinigpu_sync.c) ---- */
struct infinigpu_sync {
   struct vk_sync base;
   mtx_t lock;
   cnd_t changed;
   bool signaled;
};

/* struct vk_*::base is the vk_object_base used by the casts. */
VK_DEFINE_HANDLE_CASTS(infinigpu_instance, vk.base, VkInstance,
                       VK_OBJECT_TYPE_INSTANCE)
VK_DEFINE_HANDLE_CASTS(infinigpu_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)
VK_DEFINE_HANDLE_CASTS(infinigpu_device, vk.base, VkDevice,
                       VK_OBJECT_TYPE_DEVICE)
VK_DEFINE_HANDLE_CASTS(infinigpu_queue, vk.base, VkQueue,
                       VK_OBJECT_TYPE_QUEUE)
VK_DEFINE_HANDLE_CASTS(infinigpu_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_device_memory, vk.base, VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_image, vk.base, VkImage,
                               VK_OBJECT_TYPE_IMAGE)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_image_view, vk.base, VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_buffer, vk.base, VkBuffer,
                               VK_OBJECT_TYPE_BUFFER)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_pipeline, base, VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_pipeline_cache, base, VkPipelineCache,
                               VK_OBJECT_TYPE_PIPELINE_CACHE)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_sampler, vk.base, VkSampler,
                               VK_OBJECT_TYPE_SAMPLER)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_descriptor_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_descriptor_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)

static inline struct infinigpu_sync *
infinigpu_sync_as(struct vk_sync *sync)
{
   return (struct infinigpu_sync *)sync;
}

/* Minimal supported-extension tables. */
extern const struct vk_instance_extension_table infinigpu_instance_extensions;
extern const struct vk_device_extension_table infinigpu_device_extensions;

/* The device's command-buffer vtable (infinigpu_cmd_buffer.c). */
extern const struct vk_command_buffer_ops infinigpu_cmd_buffer_ops;

/* infinigpu_cmd_buffer.c — resolve the currently bound descriptor sets into a VALUE snapshot (see
 * struct infinigpu_desc_snapshot). Used when a draw segment opens and by the submit path's
 * no-render-pass fallback, which has no captured segment to load. */
void infinigpu_capture_bindings(const struct infinigpu_cmd_buffer *cmd,
                                struct infinigpu_desc_snapshot *snap);

/* The driver's CPU binary sync type (infinigpu_sync.c). */
extern const struct vk_sync_type infinigpu_sync_type;

/* infinigpu_physical_device.c */
VkResult infinigpu_enumerate_physical_devices(struct vk_instance *vk_instance);
void infinigpu_physical_device_destroy(struct vk_physical_device *vk_pdev);

/* infinigpu_sync.c — the vk_queue.driver_submit hook. */
VkResult infinigpu_queue_submit(struct vk_queue *vk_queue,
                                struct vk_queue_submit *submit);

#ifdef __cplusplus
}
#endif

#endif /* INFINIGPU_PRIVATE_H */
