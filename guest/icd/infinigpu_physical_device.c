/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * VkPhysicalDevice: enumerate one device backed by the infinigpu PRIMARY node
 * (/dev/dri/card*, selected by drm name — NOT the render node, which forbids the
 * dumb-buffer ioctls our allocations need), fabricate properties, and answer the *2 property
 * queries.  Cribbed from lavapipe (lvp_physical_device_init /
 * lvp_enumerate_physical_devices / lvp_get_properties / the *2 getters).
 *
 * NOTE ON Properties2 / Features2: they are intentionally NOT hand-written.
 * The lite runtime ships GENERATED vk_common_GetPhysicalDeviceProperties2 /
 * vk_common_GetPhysicalDeviceFeatures2 (src/vulkan/util/
 * vk_physical_device_properties_gen.py / _features_gen.py) that copy from
 * pdevice->properties / pdevice->supported_features and walk the whole pNext
 * chain (incl. VkPhysicalDeviceDriverProperties / VkPhysicalDeviceVulkan1[123]
 * Properties, which is what surfaces driverID/driverName in vulkaninfo).
 * vk_physical_device_init() adds those common entrypoints to our dispatch
 * table (with overwrite=false), so we only fill the structs.  This is exactly
 * how lavapipe does it -- hand-writing Properties2 would be strictly worse.
 * Only QueueFamilyProperties2 and MemoryProperties2 have no vk_common *2
 * implementation, so those two we DO write. */

#include "infinigpu_private.h"

#include "infinigpu_copy_bounds.h" /* testable image usage/format-feature pairing */
#include "infinigpu_forwarded.h" /* shared wire-format color-target capability predicate */
#include "infinigpu_kmd.h"       /* infinigpu_get_abi_version — the ABI gate below */
#include "infinigpu_query_model.h" /* exact guest-side pipeline-statistics contract */

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <xf86drm.h>
#include <drm_fourcc.h>

#include "vk_alloc.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_util.h"

#define INFINIGPU_RENDER_NODE "/dev/dri/renderD128"
#define INFINIGPU_DRM_NAME    "infinigpu"

/* VK_KHR_swapchain: the device half of WSI. Advertised unconditionally because
 * the headless surface backend is always compiled in (non-Windows) and we always
 * initialize wsi_device. Its entrypoints (vkCreateSwapchainKHR / AcquireNextImage
 * / QueuePresentKHR / GetSwapchainImagesKHR) come from wsi_device_entrypoints,
 * merged into the device dispatch table in infinigpu_CreateDevice. */
const struct vk_device_extension_table infinigpu_device_extensions = {
   .KHR_swapchain = true,
   /* Zink selects a physical device by matching the DRM node major/minor it opened
    * against VkPhysicalDeviceDrmPropertiesEXT; without this extension (and the DRM
    * properties filled in infinigpu_get_properties) zink_get_display_device() matches
    * nothing and bails with "ZINK: failed to choose pdev". Pure pdev metadata reported
    * guest-side — the A5000/replay is not involved in device selection. */
   .EXT_physical_device_drm = true,

   /* --- OpenGL/Zink M1: the extension STRINGS zink hard-requires to stand up a real
    * (hardware) GL screen. zink_get_physical_device_info() marks these `required=True`
    * (zink_device_info.py) and does `goto fail` — which makes zink_internal_create_screen()
    * return NULL ("failed to create dri2 screen") — if any is absent from
    * vkEnumerateDeviceExtensionProperties. There is NO core-version fallback: zink matches
    * the STRING, not the promoted core version, so advertising the core-1.3 FEATURE is not
    * enough. All resolve to Mesa's generated vk_common_* device entrypoints (CreateRenderPass2,
    * CmdBeginRenderPass2, CreateFramebuffer[imageless], CreateDescriptorUpdateTemplate,
    * UpdateDescriptorSetWithTemplate, CmdBeginRendering) — vk_device_init() auto-merges
    * vk_common_device_entrypoints (overwrite=false), and those common impls delegate to the
    * driver hooks we already implement. No wire/replay work.
    *
    * VERSION NOTE: the required set GREW after the Mesa 25.0.7 this ICD builds against.
    * The guest's runtime zink is Mesa 26.0.3, which additionally marks VK_KHR_dynamic_rendering
    * required=True (zink_device_info.py:206). Its absence made zink_get_physical_device_info()
    * hit `debug_printf("ZINK: VK_KHR_dynamic_rendering required!")` — compiled OUT of a release
    * Mesa — then `goto fail`, so the DRI loader fell back to kms_swrast/llvmpipe with NO visible
    * error (the silent "creates screen? no → software" trap). Confirmed by extracting the exact
    * 26.0.3 source (apt-get source mesa) in the live guest. We already advertise the
    * dynamicRendering feature (infinigpu_get_features) and implement CmdBeginRendering. */
   .KHR_maintenance1              = true,
   .KHR_create_renderpass2        = true,
   .KHR_imageless_framebuffer     = true,
   .KHR_descriptor_update_template = true,
   .KHR_dynamic_rendering         = true,

   /* zink hard-requires a timeline semaphore (else "zink: KHR_timeline_semaphore is
    * required"). We satisfy it BOTH ways: the core-1.2 feature (VkPhysicalDeviceVulkan12
    * Features.timelineSemaphore, see infinigpu_get_features) AND this extension string.
    * The timeline is EMULATED guest-side on the binary sync (vk_sync_timeline over
    * infinigpu_sync_type); IMMEDIATE synchronous submit means every point is already
    * signalled when a submit returns, so the wire/replay never sees a timeline. */
   .KHR_timeline_semaphore        = true,

   /* THE fix for the glyph/text smear (item-6 follow-up). Without this string zink runs its
    * `ZINK_NO_DYNAMIC_STATE` path, which calls `vkCmdBindVertexBuffers2` with `pStrides == NULL`
    * (zink_draw.cpp `zink_bind_vertex_buffers`) and expects the stride baked into the bound pipeline
    * to be authoritative. But zink also REBINDS vertex buffers WITHOUT rebinding the pipeline: a
    * Cogl journal quad (`CoglVertexP3C4T2`, stride 32) and the very next pango glyph run
    * (`CoglVertexP2T2`, stride 16 — position vec2 at +0, texcoord vec2 at +8, both from one buffer)
    * were recorded under ONE `vkCmdBindPipeline`. With no stride on the wire the submit-time gather
    * fell back to the pipeline's baked 32, read every SECOND vertex, and forwarded exactly half the
    * run — while the draw list still indexed all of it. The host then fetched out-of-range vertices,
    * which Vulkan leaves undefined and which reached the screen as a washed-out horizontal smear that
    * grew with the text, never as an error.
    *
    * Advertising EDS1 moves zink onto the branch that passes REAL `pStrides`, which
    * `infinigpu_CmdBindVertexBuffers2` already records and the gather already prefers over the
    * pipeline's static stride — so the per-binding stride finally rides an explicit channel instead of
    * being inferred from a pipeline zink never promised was current.
    *
    * advertise==implement: all twelve EDS1 entrypoints are already implemented in
    * infinigpu_cmd_buffer.c (CmdSetCullMode/FrontFace/PrimitiveTopology/ViewportWithCount/
    * ScissorWithCount/BindVertexBuffers2/DepthTestEnable/DepthWriteEnable/DepthCompareOp/
    * DepthBoundsTestEnable/StencilTestEnable/StencilOp), and the states a pipeline declares dynamic
    * are resolved against the command buffer's `dyn_set_mask` at submit by
    * infinigpu_resolve_forwarded_state — the machinery this driver already built for DXVK/VKD3D. */
   .EXT_extended_dynamic_state    = true,

   /* zink_drm_create_screen() checks have_KHR_external_memory_fd AFTER a successful
    * internal create and, if false, destroys the screen and returns NULL — the DRM-path
    * gate the DRI2/DRI3/kopper loader always hits. The screen-creation gate only checks
    * the STRING is present (satisfied here). Real dmabuf export (vkGetMemoryFdKHR) is a
    * present-time concern (WSI/M2), not a screen-creation blocker. */
   .KHR_external_memory           = true,
   .KHR_external_memory_fd        = true,

   /* THE fix for the item-6 gate-5 compositor SIGSEGV. When zink scans a rendered
    * buffer out to KMS it attaches a per-export SIGNAL semaphore created with a
    * VkExportSemaphoreCreateInfo{SYNC_FD} (zink_create_exportable_semaphore). If we
    * do NOT advertise external_semaphore_fd, that vkCreateSemaphore returns NULL and
    * zink's submit_queue reads one semaphore per dmabuf export from an array it never
    * appended to → OOB → gnome-shell core-dumps a few frames into compositing. With
    * this advertised (and the SYNC_FD export/import callbacks on infinigpu_sync_type),
    * create succeeds; our synchronous submit means the exported fence is already
    * signalled, so vkGetSemaphoreFdKHR returns fd == -1 ("nothing to wait on"), which
    * KMS import tolerates. KHR_external_semaphore is core in 1.3 but advertised here
    * for the dependency, mirroring the KHR_external_memory pair above. */
   .KHR_external_semaphore        = true,
   .KHR_external_semaphore_fd     = true,

   /* M3 present path: the WSI DRM/display swapchain creates its images with the
    * dma-buf external handle type (wsi_configure_native_image passes
    * VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT), then exports each via
    * vkGetMemoryFdKHR and re-imports it (drmModeAddFB2) onto the infinigpu scanout.
    * The KMD is drm_gem_dma (DRM_CAP_PRIME EXPORT), so the export is a plain
    * drmPrimeHandleToFD (infinigpu_GetMemoryFdKHR). Advertising this makes the
    * DMA_BUF handle type valid; no modifier support is needed because the display
    * swapchain uses the legacy no-modifier "scanout" path (num_modifier_lists==0). */
   .EXT_external_memory_dma_buf   = true,

   /* THE gate that makes gbm allocate GPU buffers on us instead of falling back to
    * dumb (software) buffers — the exact reason the LIVE gnome-shell/mutter desktop
    * crashed. zink computes PIPE_CAP_DMABUF (pscreen->caps.dmabuf) as
    *   have_KHR_external_memory_fd && have_EXT_external_memory_dma_buf &&
    *   have_EXT_queue_family_foreign         (zink_screen.c:1179-1184)
    * and gbm's dri backend does `if (!has_dmabuf_export) return create_dumb(...)`
    * (gbm_dri.c:876), where has_dmabuf_export = caps.dmabuf & DRM_PRIME_CAP_EXPORT.
    * With this extension MISSING, caps.dmabuf==0, so every gbm_bo_create — the backing
    * for mutter's kopper scanout AND render buffers — took the create_dumb path, which
    * only accepts scanout/cursor formats on a KMS primary node and returns NULL for
    * everything else. kopper then NULL-derefs the missing image (kopper.c:210/221) and
    * the whole gnome-shell session dies. Advertising queue_family_foreign flips
    * caps.dmabuf on, so gbm routes buffer allocation through our zink→infinigpu DRI
    * createImage path (real GPU dma-buf buffers). SAFE to advertise: VK_EXT_queue_family_
    * foreign has NO command entrypoints and NO feature struct — it only introduces the
    * VK_QUEUE_FAMILY_FOREIGN_EXT constant for queue-family-ownership transfers in image/
    * buffer memory barriers, which our forwarded-submit replay treats as a no-op (a single
    * logical queue, no real ownership handoff). Reproduced in isolation via a ctypes
    * gbm_bo_create harness: all formats/flags returned NULL until this bit was set. */
   .EXT_queue_family_foreign      = true,

   /* THE fix that makes zink's gbm scanout buffer actually SCAN OUT (item 8) — the last
    * blocker for the desktop on the GPU. queue_family_foreign (above) made gbm allocate zink
    * GPU buffers, but zink could not then hand a KMS-scannable buffer to the compositor:
    * zink_resource_get_handle() only exports a buffer (dma-buf fd + PRIME-imported card0 GEM
    * handle) if the resource is `exportable`, and for a NON-natively-exportable image it must
    * REBIND it through the modifier path — which requires this extension (zink_resource.c
    * :1930-1935 returns false with "missing EXT_image_drm_format_modifier" otherwise). Without
    * it, gbm_bo_get_fd()==-1 and gbm_bo_get_handle()==0, so gnome-shell's drmModeAddFB fails
    * ("no buffer object handle for plane 0" → EINVAL) and the compositor never flips a
    * framebuffer → black screen (desktop only visible on llvmpipe's dumb buffers). Confirmed
    * with a ctypes gbm_bo_get_fd/drmModeAddFB harness. We support exactly ONE modifier —
    * DRM_FORMAT_MOD_LINEAR — because every infinigpu image is packed-linear anyway, which makes
    * the implementation tractable (mirrors lavapipe, another linear-only driver). Handled in:
    * GetPhysicalDeviceFormatProperties2 (report the LINEAR modifier), GetPhysicalDeviceImage
    * FormatProperties2 (accept DRM_FORMAT_MODIFIER tiling + report DMA_BUF exportable),
    * CreateImage (accept the tiling + modifier-list/explicit create infos, build it linear),
    * and the one command entrypoint GetImageDrmFormatModifierPropertiesEXT (returns LINEAR). */
   .EXT_image_drm_format_modifier = true,

   /* Mesa 26.0.3 zink adds a SECOND hard gate right after feature detection
    * (zink_screen.c:3459): `if (!screen->info.rb2_feats.nullDescriptor) { mesa_loge("Zink
    * requires the nullDescriptor feature of KHR/EXT robustness2."); goto fail; }`. So the
    * device must advertise VK_EXT_robustness2 AND report its nullDescriptor feature true
    * (set in infinigpu_get_features). robustness2 has no entrypoints — it is pure feature/
    * property metadata; Mesa's vk_common GetPhysicalDeviceFeatures2 surfaces nullDescriptor
    * from vk_features. nullDescriptor semantics (a VK_NULL_HANDLE descriptor reads 0 / writes
    * are discarded) are what zink relies on to bind unused slots; the forwarded-draw path
    * builds its descriptor set from the bound resources, so an unbound (null) slot is simply
    * absent — consistent with the promise. This was not a zink requirement in 25.0.7. */
   .EXT_robustness2               = true,

   /* OpenGL/Zink base requirements — the extension STRINGS zink matches to enable a hardware
    * GL screen (it checks the string, not just the promoted core version). The matching
    * features are set in infinigpu_get_features and the host device enables them.
    *  - EXT_scalar_block_layout: no entrypoints (pure feature/decoration); the SPIR-V carries
    *    the scalar layout, honoured on the host. Core in 1.2, but advertised as the string too.
    *  - EXT_custom_border_color / EXT_line_rasterization: advertised so zink stops falling back;
    *    the border-colour / line-mode STATE is a wire-forwarding follow-up (see the feature note).
    *    Neither adds an entrypoint the forwarded-draw path does not already service.
    *  - EXT_depth_clip_enable: WITHOUT it zink warns "Incorrect rendering will happen …" on EVERY
    *    3D context and assumes depth CLIPPING can't be toggled. The A5000 supports it; advertised
    *    (with the depthClipEnable feature) so zink builds correct pipelines and drops the warning.
    *    The clip-vs-clamp toggle is pipeline state — a wire-forwarding follow-up like the two above;
    *    the default (clip enabled) is what virtually all content wants, so no regression today. */
   .EXT_scalar_block_layout       = true,
   .EXT_custom_border_color       = true,
   .EXT_line_rasterization        = true,
   .EXT_depth_clip_enable         = true,

   /* The final two GLES3 (ver_3_0) gates — both are zink SCREEN caps keyed on the extension STRING
    * (zink_screen.c: caps->vertex_element_instance_divisor = have_EXT_vertex_attribute_divisor;
    * caps->max_stream_output_buffers = have_EXT_transform_feedback ? tf_props.maxTransformFeedbackBuffers
    * : 0), which st/mesa turns into GL_ARB_instanced_arrays + GL_EXT_transform_feedback — both REQUIRED by
    * compute_version_es2 ver_3_0 (version.c). The A5000 backs both fully.
    *  - EXT_vertex_attribute_divisor: NO command entrypoints (pure pipeline vertex-input state). Like
    *    independentBlend / customBorderColor above, the per-binding instance DIVISOR state is a wire
    *    follow-up; the host already replays instanced draws (DrawCmdWire.instance_count), so basic
    *    instancing works and only a non-default attribute divisor falls back to the default meanwhile.
    *  - EXT_transform_feedback: HAS command entrypoints (CmdBind/Begin/EndTransformFeedback, the indexed
    *    queries, DrawIndirectByteCount) — implemented in infinigpu_cmd_buffer.c so a call never hits a
    *    NULL dispatch (advertise==implement). Real xfb capture/writeback is a wire follow-up; compositors
    *    (mutter/gnome-shell) never invoke transform feedback, so the version unblocks with no regression. */
   .EXT_vertex_attribute_divisor  = true,
   .EXT_transform_feedback        = true,

   /* What makes the dedicated-allocation requirement we already REPORT actually bind. zink gates on
    * the extension STRING, not on the flags: zink_resource.c chains a VkMemoryDedicatedAllocateInfo
    * only `if (screen->info.have_KHR_dedicated_allocation && alloc_info->need_dedicated)`, and that
    * non-NULL `mai.pNext` is what selects ZINK_ALLOC_NO_SUBALLOC (zink_resource.c:1058).
    * `have_KHR_dedicated_allocation` comes solely from the enumerated device-extension list, so
    * without this line infinigpu_GetImageMemoryRequirements2's requiresDedicatedAllocation = true was
    * INERT for every zink image — read (get_image_memory_requirement) and then thrown away.
    *
    * Why it mattered here, and what changed: an image bound at mem_offset != 0 USED TO BE
    * unrenderable directly, because SUBMIT_FORWARDED DMA-wrote to the BO base and carried no sub-BO
    * offset. Every such submit allocated a scratch BO, forwarded into it, and CPU-blitted the result
    * over the image's rows — and worse under pass residency, the KMD pointed scanout_addr at that
    * ZEROED scratch, so the host's LOAD preload read zeros and the blit overwrote the segments the
    * pass had already drawn. Forcing NO_SUBALLOC was how that was avoided.
    *
    * The uAPI now carries `bo_offset` (A089), so a sub-allocated image renders into its own pixels
    * and none of the above applies. This line STAYS, because the extension is genuinely implemented
    * and zink asking for a dedicated allocation should get one — but it is no longer load-bearing for
    * correctness, and an image that does end up sub-allocated (another client, an older path) is now
    * fast rather than merely survivable.
    *
    * ADVERTISE == IMPLEMENT (this repo's hard rule): VK_KHR_dedicated_allocation adds NO entrypoints
    * — nothing can dispatch through a NULL slot. It adds exactly two structs, and we service both:
    *   - VkMemoryDedicatedRequirements chained onto vkGetImageMemoryRequirements2 — handled in
    *     infinigpu_image.c (the vk_foreach_struct that sets prefers/requiresDedicatedAllocation). zink
    *     chains it for IMAGES only; its buffer path leaves need_dedicated false, and the extension
    *     defines no dedicated requirement for a buffer we would have to invent.
    *   - VkMemoryDedicatedAllocateInfo on vkAllocateMemory — honoured by construction: every
    *     infinigpu VkDeviceMemory is its own DRM dumb BO of exactly allocationSize bytes, so an
    *     allocation "dedicated to" one image already backs only that image. vk_device_memory_create
    *     parses the pNext; nothing else is required of us. The ICD's own tests (coherency/tri/tex/
    *     mesh) already allocate through this struct today. */
   .KHR_dedicated_allocation      = true,

   /* THE gate that lets a GTK4 app take GDK's VULKAN renderer at all. GTK talks Vulkan DIRECTLY to
    * this ICD (it does not go through zink), and gdk_display_create_vulkan_device() hard-asserts the
    * implication DMABUF => YCBCR:
    *     gdk/gdkvulkancontext.c:1813  g_assert (features & GDK_VULKAN_FEATURE_YCBCR);
    * GDK_VULKAN_FEATURE_DMABUF is set when a device advertises KHR_external_memory_fd +
    * EXT_image_drm_format_modifier + EXT_external_memory_dma_buf (gdkvulkancontext.c:653-657) — all
    * three of which we advertise above and cannot drop (they are what makes gbm allocate real GPU
    * buffers and what makes zink's scanout buffer exportable — see those notes). GDK_VULKAN_FEATURE_
    * YCBCR is set when the device reports the samplerYcbcrConversion FEATURE *or* this extension
    * STRING (gdkvulkancontext.c:651-653). We reported neither, so every GTK4 app aborted with
    * "Bail out! Gdk:ERROR:…: assertion failed: (features & GDK_VULKAN_FEATURE_YCBCR)". GTK then
    * requests these four strings together at vkCreateDevice (gdkvulkancontext.c:1804-1809) and
    * KHR_image_format_list with the dmabuf block (:1820) — every one must be enumerable or
    * vkCreateDevice returns VK_ERROR_EXTENSION_NOT_PRESENT and GTK falls back to the (software) GL
    * renderer.
    *
    * ADVERTISE == IMPLEMENT, extension by extension:
    *  - KHR_bind_memory2 / KHR_get_memory_requirements2: core in 1.1 and ALREADY implemented here —
    *    infinigpu_BindImageMemory2 / infinigpu_BindBufferMemory2 (infinigpu_image.c:148/310) and
    *    infinigpu_Get{Image,Buffer}MemoryRequirements2 (:113/336). Pure string catch-up.
    *  - KHR_image_format_list: no entrypoints. It adds VkImageFormatListCreateInfo, a HINT listing the
    *    formats a MUTABLE_FORMAT image may be viewed as. We create every image as one packed-linear
    *    plane whose bytes-per-pixel is fixed by the create format and never re-interpret it, so the
    *    hint constrains nothing we do — ignoring it is the spec-conformant behaviour, not a shortcut.
    *  - KHR_sampler_ycbcr_conversion: core in 1.1, so with apiVersion 1.3 its two entrypoints are
    *    reachable through the core dispatch table whether or not the string is enumerated. They are
    *    NOT null: Mesa's runtime supplies vk_common_Create/DestroySamplerYcbcrConversion
    *    (src/vulkan/runtime/vk_ycbcr_conversion.c), auto-merged by vk_device_init. But vk_common's
    *    create accepts EVERY conversion and hands back an object this driver's sampler/image-view path
    *    would then silently ignore — a conversion that renders wrong colours, which is worse than a
    *    clean failure. So infinigpu_CreateSamplerYcbcrConversion (infinigpu_descriptor.c) overrides it
    *    and fails CLOSED on everything we cannot genuinely back; see the full argument there.
    *
    * Why claiming the feature is honest rather than a fake: a conversion may only be defined for a
    * format that reports VK_FORMAT_FEATURE_{COSITED,MIDPOINT}_CHROMA_SAMPLES_BIT (Vulkan 1.3 §12.4,
    * and exactly what GTK checks in gsk_vulkan_ycbcr_is_supported(), gskvulkanimage.c:118-127). This
    * driver reports NEITHER bit for ANY format (infinigpu_GetPhysicalDeviceFormatProperties2 below)
    * and enumerates no multi-planar or chroma-subsampled format at all, so the set of formats for
    * which an app may legally ask us for a conversion is EMPTY and truthfully reported as such. GTK
    * consults that report before every gsk_vulkan_ycbcr_get(), so it never asks. */
   .KHR_sampler_ycbcr_conversion  = true,
   .KHR_bind_memory2              = true,
   .KHR_get_memory_requirements2  = true,
   .KHR_image_format_list         = true,
};

/* Fill VkPhysicalDeviceDrmPropertiesEXT (mapped by Mesa's generated
 * GetPhysicalDeviceProperties2 into these flat vk_properties fields). Derived
 * DYNAMICALLY from the opened node — never hardcode renderD128; the render minor
 * must equal the node the guest GL loader actually stat()s, or zink still rejects
 * the pdev. The ICD opens the PRIMARY node (card*); its render sibling is found via
 * libdrm. Both are reported so zink can match on either. */
static void
infinigpu_fill_drm_properties(struct vk_properties *p, int drm_fd)
{
   struct stat st;

   if (drm_fd < 0)
      return;

   /* The opened fd is the primary (card*) node. */
   if (fstat(drm_fd, &st) == 0 && S_ISCHR(st.st_mode)) {
      p->drmHasPrimary = true;
      p->drmPrimaryMajor = major(st.st_rdev);
      p->drmPrimaryMinor = minor(st.st_rdev);
   }

   drmDevicePtr dev = NULL;
   if (drmGetDevice2(drm_fd, 0, &dev) == 0 && dev) {
      if ((dev->available_nodes & (1 << DRM_NODE_RENDER)) &&
          dev->nodes[DRM_NODE_RENDER]) {
         struct stat rst;
         if (stat(dev->nodes[DRM_NODE_RENDER], &rst) == 0 && S_ISCHR(rst.st_mode)) {
            p->drmHasRender = true;
            p->drmRenderMajor = major(rst.st_rdev);
            p->drmRenderMinor = minor(rst.st_rdev);
         }
      }
      if (!p->drmHasPrimary &&
          (dev->available_nodes & (1 << DRM_NODE_PRIMARY)) &&
          dev->nodes[DRM_NODE_PRIMARY]) {
         struct stat pst;
         if (stat(dev->nodes[DRM_NODE_PRIMARY], &pst) == 0 && S_ISCHR(pst.st_mode)) {
            p->drmHasPrimary = true;
            p->drmPrimaryMajor = major(pst.st_rdev);
            p->drmPrimaryMinor = minor(pst.st_rdev);
         }
      }
      drmFreeDevice(&dev);
   }
}

static void
infinigpu_get_properties(const struct infinigpu_physical_device *pdev,
                         struct vk_properties *p, int drm_fd)
{
   /* struct vk_properties is the flat Mesa properties struct (generated
    * src/vulkan/util/vk_physical_device_properties.h); designated init zeroes
    * every field we omit (UUIDs, limits, sparseProperties, ...). */
   *p = (struct vk_properties) {
      /* Vulkan 1.0 core */
      .apiVersion    = INFINIGPU_API_VERSION,
      .driverVersion = VK_MAKE_VERSION(0, 1, 0),
      .vendorID      = 0x0000F00F,        /* made-up */
      .deviceID      = 0x000A5000,        /* made-up */
      .deviceType    = VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU,

      /* A few nonzero limits so tools don't divide by zero; the rest are 0. */
      .maxImageDimension1D              = 16384,
      .maxImageDimension2D              = 16384,
      .maxImageDimension3D              = 2048,
      .maxImageDimensionCube            = 16384,
      .maxImageArrayLayers              = 2048,
      .maxMemoryAllocationCount         = 4096,
      .maxSamplerAllocationCount        = 4000,
      .bufferImageGranularity           = 64,
      .maxBoundDescriptorSets           = 8,
      .maxPushConstantsSize             = 256,
      .minMemoryMapAlignment            = 4096,
      .maxComputeSharedMemorySize       = 49152,
      .maxComputeWorkGroupCount         = { 65535, 65535, 65535 },
      .maxComputeWorkGroupInvocations   = 1024,
      .maxComputeWorkGroupSize          = { 1024, 1024, 64 },
      /* ONE viewport, because one is all we forward: CmdSetViewport/CmdSetViewportWithCount capture
       * viewport 0 and DrawCmdWire carries a single vp_x/y/w/h. Reporting 16 with multiViewport = false
       * was both a spec violation (maxViewports must be 1 when the feature is absent) and a live
       * advertise-without-implement: zink's `caps->max_viewports = MIN2(maxViewports, PIPE_MAX_VIEWPORTS)`
       * (zink_screen.c:1005-1006) does NOT consult the feature bit, so st/mesa was told GL_MAX_VIEWPORTS
       * = 16 — enough to expose ARB_viewport_array, emit SpvCapabilityMultiViewport, and call
       * CmdSetViewportWithCount with n > 1, of which we would silently honour only the first. */
      .maxViewports                     = 1,
      .maxViewportDimensions            = { 16384, 16384 },
      .viewportBoundsRange              = { -32768.0f, 32768.0f },

      /* Buffer/copy alignment + granularity. These were 0 (omitted) — harmless while only the
       * triangle path ran, but as zink activates UBO/SSBO/texel-buffer binding and its map/flush
       * math, a 0 offset-alignment trips zink's guest-side alignment/divide asserts and a 0
       * nonCoherentAtomSize can divide-by-zero in flush/invalidate. Report >= the A5000's real
       * alignments (256/32) so a forwarded UBO/SSBO offset stays valid on the host; the copy
       * alignments are byte-generic (run_copy is bpp-generic). timestampPeriod stays 1.0 rather than 0
       * only so zink's `ceil(timestampPeriod)` (caps->timer_resolution) is not a zero — it is
       * otherwise unread now that the queue reports timestampValidBits = 0. */
      .minUniformBufferOffsetAlignment  = 256,
      .minStorageBufferOffsetAlignment  = 32,
      .minTexelBufferOffsetAlignment    = 64,
      .nonCoherentAtomSize              = 64,
      .optimalBufferCopyOffsetAlignment = 1,
      .optimalBufferCopyRowPitchAlignment = 1,
      .timestampPeriod                  = 1.0f,

      /* Descriptor / attachment / vertex-input / framebuffer / sample limits that
       * zink reads to SIZE its resource usage. Leaving them zero (the old default)
       * makes zink clamp-to-zero, divide-by-zero, or hard-abort at context/pipeline
       * build — AFTER a non-NULL screen (the "screen succeeds, first context crashes"
       * trap). Values are generous, spec-compliant ceilings: the A5000 backs them and
       * SPIR-V is forwarded verbatim. Where the WIRE is structurally narrower we report
       * the honest cap (maxVertexInputAttributes == INFINIGPU_MAX_ATTRS; single-sample
       * framebuffers because the replay hardcodes VK_SAMPLE_COUNT_1_BIT), and that is now
       * true of the DESCRIPTOR limits too — see the block below. The two limits that used
       * to be listed here as "an M2 correctness matter" are closed: maxColorAttachments = 8
       * is implemented (ABI 0.32 carries a record per attachment beyond attachment 0), and
       * the texture/UBO counts are the wire's own, raised to clear OpenGL 3.1. */
      .maxTexelBufferElements               = 1u << 16,
      .maxUniformBufferRange                = 1u << 16,   /* zink asserts >= 16384 */
      .maxStorageBufferRange                = 1u << 30,   /* zink asserts >= 1<<27 */
      /* DESCRIPTOR LIMITS = WHAT THE WIRE HONOURS. These read 1024 across the board, which was a
       * number chosen to stop zink clamping to zero — and it was a promise nothing kept: the submit
       * gather forwards at most INFINIGPU_MAX_SET_TEXTURES sampled images and INFINIGPU_MAX_SET_UBOS
       * uniform buffers across every bound set, and truncates the rest with no diagnostic. A shader
       * told it could bind 1024 textures sampled white from the 9th on.
       *
       * The numbers below are the wire's real capacity, and the wire's capacity was RAISED to clear
       * OpenGL 3.1 rather than the advertisement lowered to match it (GL 3.1 is this stack's target,
       * so under-advertising forfeits it):
       *   - sampled images / samplers: GL 3.1 wants GL_MAX_TEXTURE_IMAGE_UNITS >= 16 per stage, so
       *     16 per stage and INFINIGPU_MAX_SET_TEXTURES (32) combined — vertex + fragment.
       *   - uniform buffers: GL 3.1 wants GL_MAX_*_UNIFORM_BLOCKS >= 12 per stage and st/mesa spends
       *     one binding on the default uniform block, so 16 per stage clears it with headroom.
       *   - storage buffers: the wire carries exactly ONE per draw. SSBOs are a GL 4.3 feature and
       *     appear nowhere on the GL 3.1 requirement list, so 1 is an ANNOUNCED limit, not a
       *     forfeited target — the one end state this audit accepts short of implementing.
       *   - storage images and input attachments: the wire carries NONE. Advertising them was the
       *     same defect one step further along, since an app that bound one would have had it
       *     dropped silently rather than being told the driver has no such thing. */
      .maxPerStageDescriptorSamplers        = INFINIGPU_MAX_SET_TEXTURES / 2,
      .maxPerStageDescriptorUniformBuffers  = INFINIGPU_MAX_SET_UBOS / 2,
      .maxPerStageDescriptorStorageBuffers  = 1,
      .maxPerStageDescriptorSampledImages   = INFINIGPU_MAX_SET_TEXTURES / 2,
      .maxPerStageDescriptorStorageImages   = 0,
      .maxPerStageDescriptorInputAttachments = 0,
      /* The sum a single stage can actually reach: its samplers + sampled images + uniform buffers +
       * the one storage buffer + the colour attachments it may write. Spelled as the sum so it cannot
       * drift away from the lines above. */
      .maxPerStageResources                 = INFINIGPU_MAX_SET_TEXTURES / 2 +
                                              INFINIGPU_MAX_SET_TEXTURES / 2 +
                                              INFINIGPU_MAX_SET_UBOS / 2 + 1 +
                                              INFINIGPU_MAX_COLOR_ATT,
      .maxDescriptorSetSamplers             = INFINIGPU_MAX_SET_TEXTURES,
      .maxDescriptorSetUniformBuffers       = INFINIGPU_MAX_SET_UBOS,
      .maxDescriptorSetUniformBuffersDynamic = INFINIGPU_MAX_SET_DYNAMIC_UBOS,
      .maxDescriptorSetStorageBuffers       = 1,
      .maxDescriptorSetStorageBuffersDynamic = INFINIGPU_MAX_SET_DYNAMIC_SSBOS,
      .maxDescriptorSetSampledImages        = INFINIGPU_MAX_SET_TEXTURES,
      .maxDescriptorSetStorageImages        = 0,
      .maxDescriptorSetInputAttachments     = 0,
      .maxVertexInputAttributes             = INFINIGPU_MAX_ATTRS,   /* 16 — wire cap */
      .maxVertexInputBindings               = INFINIGPU_MAX_ATTRS,
      .maxVertexInputAttributeOffset        = 2047,
      .maxVertexInputBindingStride          = 2048,
      .maxVertexOutputComponents            = 128,
      .maxFragmentInputComponents           = 128,
      .maxFragmentOutputAttachments         = 8,
      .maxFragmentDualSrcAttachments        = 1,
      .maxFragmentCombinedOutputResources   = 16,
      .maxColorAttachments                  = 8,
      .maxDrawIndexedIndexValue             = UINT32_MAX,
      .maxDrawIndirectCount                 = 1,
      .maxSamplerLodBias                    = 16.0f,
      .maxSamplerAnisotropy                 = 16.0f,
      .maxFramebufferWidth                  = 16384,
      .maxFramebufferHeight                 = 16384,
      .maxFramebufferLayers                 = 2048,
      /* MULTISAMPLE ATTACHMENTS up to 4x; multisample TEXTURES deliberately still 1x. The split is
       * exact and it is the whole reason desktop GL can leave 2.1.
       *
       * `MaxSamples >= 4` is a conjunct of Mesa's ver_3_0 gate (main/version.c:272, the 26.0.3 tree),
       * and because ver_3_1 = (ver_3_0 && ...) it transitively gates EVERY desktop version above 2.1 —
       * plus, per version.c:472-473, a CORE context of any version (core starts at 3.1). st computes it
       * by probing `is_format_supported(RGBA8/BGRA8/…, PIPE_TEXTURE_2D, N, N, PIPE_BIND_RENDER_TARGET)`
       * down from 16 (st_extensions.c:1407 + get_max_samples_for_formats), which zink answers from
       * `framebufferColorSampleCounts` (zink_screen.c:1326) AND `GetPhysicalDeviceImageFormatProperties2
       * ().sampleCounts` (zink_screen.c:1405) — so BOTH have to carry the bit, see the ImageFormatProps
       * handler below. zink never sets `fake_sw_msaa`, so there is no software escape hatch: a driver
       * that cannot do 4x on a plain 8888 RENDER TARGET is pinned at GL 2.1 for ever.
       *
       * WHAT IS PROMISED is the `EXT_framebuffer_multisample` shape — render into a 4x renderbuffer,
       * resolve out — and the GUEST half of it is complete: the pipeline's rasterizationSamples is
       * captured (infinigpu_pipeline.c), clamped to {1,2,4}, and forwarded as
       * `ForwardedCmdListTail::raster_samples` (ABI 0.25); and infinigpu_CmdResolveImage2 exists, which
       * is not optional — zink calls vkCmdResolveImage unconditionally for a `src.nr_samples > 1 &&
       * dst.nr_samples <= 1` blit (zink_blit.c:393-395), so without it the single most ordinary thing an
       * app does with an MSAA framebuffer would be a NULL-dispatch SIGSEGV.
       *
       * The HOST half is complete too, so this is honoured end to end and not an advertisement on
       * credit. infinigpu-replay threads the count through `effective_samples` -> `ScratchKey` ->
       * `build_render_pass` (MSAA colour as attachment 0, the ordinary single-sample target as its
       * `pResolveAttachments` entry, depth raised to the same count) -> `build_pipeline`
       * (.rasterization_samples) -> `build_sized_scratch` -> `ensure_framebuffer`, and the GPU resolves
       * at EndRenderPass so readback, residency, write-back and present never learn a pass was
       * multisampled. Two counts never share a surface because the sample count is part of the scratch
       * key; a PRELOADING segment is pinned to 1x because guest RAM carries no per-sample data to seed
       * an N-sample attachment from, and a CONTINUING segment inherits whatever count its pass already
       * established (see `resident_samples`) so one pass can never straddle two surfaces.
       * Proven by `forwarded_msaa_resolves_and_differs_from_single_sample_on_gpu`, which requires 4x to
       * produce DIFFERENT pixels from 1x on the same geometry — the present-vs-absent shape, because a
       * test that only checks "it still renders" cannot tell a decoded field from an honoured one.
       *
       * What it does NOT promise is a multisampled TEXTURE: `sampledImage*SampleCounts` stay 1x, so st's
       * MaxColorTextureSamples/MaxDepthTextureSamples/MaxIntegerSamples probes (st_extensions.c:1417+,
       * all PIPE_BIND_SAMPLER_VIEW) return 1 and GL refuses any glTexImage2DMultisample above 1 sample.
       * That is deliberate and load-bearing: our images are packed-LINEAR guest BOs, a sample-resolved
       * writeback has no per-sample data left in it, and `texelFetch(sampler2DMS, …, i)` could not be
       * honoured. Do not raise the sampledImage* masks without giving the wire per-sample storage.
       * (zink hardcodes caps->texture_multisample = true, so the ARB_texture_multisample STRING is
       * already exposed regardless — but with these masks at 1x no app can create a >1-sample texture
       * to use it on, and the extension is a ver_3_2 conjunct we do not claim to reach.)
       *
       * storageImageSampleCounts stays 1x for the same reason (shaderStorageImageMultisample is false). */
      /* 4x IS NOW HONOURED END TO END — and it is raised here ONLY because it is. Read this before
       * changing either half.
       *
       * The first time these carried 2|4 the host still hardcoded VK_SAMPLE_COUNT_1_BIT, on the
       * prediction that an unhonoured sample count would mean "correct pixels, no antialiasing". That
       * was wrong, and the way it was wrong generalizes: ADVERTISING A CAPABILITY DOES NOT LEAVE THE
       * CLIENT ON THE SAME CODE PATH. zink began REQUESTING multisampled attachments and issuing
       * render-to-MSAA + resolve; the guest's path diverged from the host's; the resolve read an image
       * nothing had written, and the live GNOME desktop composited BLACK (whole-frame mean 16.8, 199
       * distinct colours — wallpaper, dock icons and window content gone). An unhonoured advertisement
       * is not a no-op, it is a path change.
       *
       * What backs it now: `ForwardedCmdListTail::raster_samples` (ABI 0.25) carries the count, the
       * device clamps it to {1,2,4} at the trust boundary, and infinigpu-replay threads it through
       * `ScratchKey` -> `build_render_pass` (MSAA colour attachment 0 with the ordinary single-sample
       * target as its pResolveAttachments entry) -> `build_pipeline` (.rasterization_samples) ->
       * `build_sized_scratch` (the transient multisample image). The GPU resolves at EndRenderPass, so
       * the bytes written back to the guest are ordinary resolved pixels of exactly the same size and
       * layout as a single-sample pass. Gated by the GPU test
       * `forwarded_msaa_resolves_and_differs_from_single_sample_on_gpu`, which asserts 4x produces
       * DIFFERENT pixels from 1x — the only shape of test that can tell honouring a field from
       * decoding it. Do not raise these again without that test passing. */
      .framebufferColorSampleCounts         = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT |
                                              VK_SAMPLE_COUNT_4_BIT,
      .framebufferDepthSampleCounts         = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT |
                                              VK_SAMPLE_COUNT_4_BIT,
      .framebufferStencilSampleCounts       = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT |
                                              VK_SAMPLE_COUNT_4_BIT,
      .framebufferNoAttachmentsSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .sampledImageColorSampleCounts        = VK_SAMPLE_COUNT_1_BIT,
      .sampledImageIntegerSampleCounts      = VK_SAMPLE_COUNT_1_BIT,
      .sampledImageDepthSampleCounts        = VK_SAMPLE_COUNT_1_BIT,
      .sampledImageStencilSampleCounts      = VK_SAMPLE_COUNT_1_BIT,
      .storageImageSampleCounts             = VK_SAMPLE_COUNT_1_BIT,
      .maxSampleMaskWords                   = 1,
      .maxClipDistances                     = 8,
      .maxCullDistances                     = 8,
      .maxCombinedClipAndCullDistances      = 8,
      .pointSizeRange                       = { 1.0f, 64.0f },
      .lineWidthRange                       = { 1.0f, 1.0f },
      .pointSizeGranularity                 = (1.0f / 8.0f),
      .lineWidthGranularity                 = 0.0f,
      .maxTexelOffset                       = 7,
      .minTexelOffset                       = -8,
      .subPixelPrecisionBits                = 8,
      .subTexelPrecisionBits                = 8,
      .mipmapPrecisionBits                  = 8,

      /* Vulkan 1.1 */
      .deviceLUIDValid = false,
      .deviceNodeMask  = 0,

      /* Vulkan 1.2 -- VkPhysicalDeviceDriverProperties.  driverName (set below via snprintf) is what
       * makes vulkaninfo say "infinigpu"; the numeric driverID is a SEPARATE field zink gates on.
       *
       * Report VK_DRIVER_ID_MESA_NVK. This is a co-fix for the LIVE gnome-shell/mutter desktop on the
       * A5000 (item 6): mutter renders on zink→infinigpu and page-flips to the card0 KMS scanout; zink
       * backs each gbm scanout buffer by IMPORTING its dmabuf (zink_resource_from_handle). For an INVALID
       * (implicit) modifier dmabuf — which is what our no-modifier scanout BOs use (drm_gem_dma, wants_
       * linear WSI) — zink's import path bails to NULL unless driver_workarounds.can_do_invalid_linear_
       * modifier is set, and zink only sets that for driverID ∈ {LLVMPIPE, TURNIP, NVK} (zink_screen.c
       * :3029-3037). With driverID=0 zink refused the import, the drawable's framebuffer image came back
       * NULL, and driBindContext (during eglMakeCurrent for the scanout drawable) dereferenced it → SIGSEGV
       * in libgallium. NVK is the honest AND lowest-side-effect choice of the three: our backing IS an
       * NVIDIA A5000, and unlike LLVMPIPE, NVK does NOT pull in disable_optimized_compile (ships zink's
       * un-optimized SPIR-V to our host) or track_renderpasses (extra CPU work) — both real perf costs on
       * the forwarded hot path. NVK's only other workaround arm is general_depth_layout=true (use the
       * permissive VK_IMAGE_LAYOUT_GENERAL for depth), which is the SAFE direction for our forwarded-replay
       * model (host ignores fine-grained layout transitions). The VK_DRIVER_ID_NVIDIA_PROPRIETARY arms
       * (broken_l4a4 etc.) are keyed on the PROPRIETARY id, not MESA_NVK, so they don't apply. Until a real
       * "infinigpu" VkDriverId is registered with Khronos this is the correct value to expose. (Headless
       * offscreen rendering on renderD128 never hit this — no gbm scanout drawable to import; and the real
       * gate for GPU gbm buffers at all is EXT_queue_family_foreign, see the extension table above.) */
      .driverID = VK_DRIVER_ID_MESA_NVK,
      .conformanceVersion = (VkConformanceVersion){ 1, 3, 0, 0 },

      /* VK_EXT_vertex_attribute_divisor property (GL_ARB_instanced_arrays). The A5000 supports a
       * large divisor; report the Vulkan spec minimum guarantee, plenty for GL's per-instance step. */
      .maxVertexAttribDivisor = 0xFFFFFFFF,

      /* VK_EXT_transform_feedback properties. zink reads maxTransformFeedbackBuffers for
       * max_stream_output_buffers (>0 ⇒ GL_EXT_transform_feedback). The A5000's real limits are
       * larger; report GL-sufficient values (4 buffers / 1 stream, matching GL's MAX_TRANSFORM_
       * FEEDBACK_SEPARATE_ATTRIBS class). Single stream ⇒ no geometry-shader streams. */
      .maxTransformFeedbackStreams              = 1,
      .maxTransformFeedbackBuffers              = 4,
      .maxTransformFeedbackBufferSize           = 1ULL << 27,
      .maxTransformFeedbackStreamDataSize       = 512,
      .maxTransformFeedbackBufferDataSize       = 512,
      .maxTransformFeedbackBufferDataStride     = 512,
      .transformFeedbackQueries                 = VK_TRUE,
      .transformFeedbackStreamsLinesTriangles   = VK_TRUE,
      .transformFeedbackRasterizationStreamSelect = VK_FALSE,
      .transformFeedbackDraw                    = VK_TRUE,
   };

   snprintf(p->deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE,
            "infinigpu (A5000 remote)");
   snprintf(p->driverName, VK_MAX_DRIVER_NAME_SIZE, "infinigpu");
   snprintf(p->driverInfo, VK_MAX_DRIVER_INFO_SIZE, "infinigpu phase-0");
   /* pipelineCacheUUID / deviceUUID / driverUUID left all-zero. */

   /* VkPhysicalDeviceDrmPropertiesEXT — required for Zink to select this pdev. */
   infinigpu_fill_drm_properties(p, drm_fd);
}

/* Feature set. The forwarded-draw path uses dynamicRendering (CmdBeginRendering) +
 * synchronization2 (CmdPipelineBarrier2). The rest are the OpenGL/Zink M1 features:
 *   - timelineSemaphore: the ONE feature whose absence hard-fails zink screen creation
 *     (zink_screen.c:3451). Emulated on the binary sync (see the sync registration in
 *     infinigpu_physical_device_init) — IMMEDIATE synchronous submit resolves every
 *     point on return, so the wire/replay never sees a timeline.
 *   - imagelessFramebuffer: the feature behind VK_KHR_imageless_framebuffer; Mesa's
 *     common CreateFramebuffer honours the IMAGELESS flag only when this is enabled.
 * Both are backed entirely guest-side (metadata + Mesa common runtime); no replay work. */
static void
infinigpu_get_features(struct vk_features *f)
{
   *f = (struct vk_features){
      .dynamicRendering    = true,
      .synchronization2    = true,
      /* We really do index with full 32-bit values: infinigpu_CmdBindIndexBuffer2 maps
       * VK_INDEX_TYPE_UINT32 to the wire's INFINIGPU_INDEX_TYPE_U32, the encoder forwards the index
       * block verbatim, and the host replays it as VK_INDEX_TYPE_UINT32. The properties block already
       * reports maxDrawIndexedIndexValue = UINT32_MAX, which the spec only permits when this feature
       * is enabled (it must otherwise be 2^24-1) — so the pair was internally inconsistent, and in the
       * "advertise less than you implement" direction. Nothing in zink reads the bit (it enables
       * 32-bit index buffers unconditionally in zink_is_format_supported's PIPE_BIND_INDEX_BUFFER
       * arm), so this changes no behaviour; it makes the report honest and stops a validation layer
       * flagging the limit. */
      .fullDrawIndexUint32 = true,

      /* This Vulkan feature is all-or-nothing: true permits every core pipeline statistic. The guest
       * query model accepts only the exact record-time subset used by zink's primitives-generated
       * fallback, so advertising the full feature would expose counters it deliberately rejects. */
      .pipelineStatisticsQuery = INFINIGPU_QUERY_PIPELINE_STATISTICS_FEATURE,
      .timelineSemaphore   = true,
      .imagelessFramebuffer = true,
      /* VK_EXT_robustness2. nullDescriptor is hard-required by Mesa zink screen creation
       * (zink_screen.c); the other two are what make robust GL contexts possible at all.
       *
       * They WERE false, with the note "the wire does not enforce the tightened robustness2 bounds".
       * That reasoning was about the wire, and the wire is not what enforces them — the HOST DEVICE
       * is. Every forwarded shader is replayed there, so an out-of-range access is bounded by the
       * features that device enabled; `HostGpu::open` now enables VK_EXT_robustness2 with
       * robustBufferAccess2 + robustImageAccess2 precisely so this pair can be advertised truthfully.
       * The wire carries no bounds of its own either way, before or after.
       *
       * WHAT IT UNBLOCKS (A112). zink gates the gallium robust-buffer-access-behavior cap on core
       * robustBufferAccess AND robustImageAccess2 (zink_screen.c); Mesa's EGL turns that cap into
       * `disp->RobustBufferAccess`, and without it eglCreateContext REJECTS
       * EGL_CONTEXT_OPENGL_ROBUST_ACCESS_EXT with BAD_CONFIG while still advertising
       * EGL_EXT_create_context_robustness. Firefox asks for robust access on every context whenever
       * that extension is present, so it got no GL context, no WebRender, and a window with nothing
       * in it. Measured in the guest with an eglCreateContext probe, not inferred. */
      .robustBufferAccess2 = true,
      .robustImageAccess2  = true,
      .nullDescriptor      = true,

      /* Backs the VK_EXT_extended_dynamic_state string above (zink reads the feature bit as well as
       * the string). Every EDS1 state is either honoured verbatim or resolved at submit — see the
       * extension-table note; the one that matters here is the per-binding vertex stride, which is the
       * channel the glyph-run smear was missing. */
      .extendedDynamicState = true,

      /* OpenGL/Zink base requirements. zink_device_info.py marks these required for a
       * HARDWARE GL screen; without them zink either mis-renders ("Some incorrect
       * rendering might occur") or (kopper/DRI) falls back to kms_swrast/llvmpipe — the
       * root of "OpenGL runs on CPU". The host device enables the matching A5000 features
       * (infinigpu-replay open()), so these are backed by the real GPU:
       *  - logicOp / shaderClipDistance / shaderCullDistance: shader-level, carried by the
       *    verbatim-forwarded SPIR-V (clip/cull ride the vertex stage; logicOp is pipeline
       *    color-blend state) — fully honoured.
       *  - scalarBlockLayout: a descriptor-block layout DECORATION in the forwarded SPIR-V;
       *    the host compiles it with the extension enabled — fully honoured. Also core 1.2,
       *    but zink matches on the feature bit + the string (see the extension table). */
      .logicOp             = true,
      .shaderClipDistance  = true,
      .shaderCullDistance  = true,
      .scalarBlockLayout   = true,

      /* fillModeNonSolid — the LAST entry on zink's base-requirement list for this device, and it
       * stayed false until the wire could carry the mode. The live guest printed exactly:
       *   "WARNING: Some incorrect rendering might occur because the selected Vulkan device
       *    (infinigpu (A5000 remote)) doesn't support base Zink requirements: fillModeNonSolid"
       * with nothing else listed, so this single bit is the whole gap.
       *
       * Honoured end to end since ABI 0.28: infinigpu_pipeline.c captures
       * VkPipelineRasterizationStateCreateInfo::polygonMode, it rides as
       * ForwardedCmdListTail::polygon_mode (the VkPolygonMode values verbatim), and the host sets it
       * on the pipeline it builds. Without that channel the bit would have been the 0.25
       * raster_samples mistake again — zink would have started emitting LINE/POINT pipelines and the
       * host would have rasterized every one of them filled, which is silent wrongness, not a no-op.
       *
       * Line WIDTH is NOT promised: wideLines stays false, so the only legal width is 1.0 and no
       * channel is needed for it. */
      .fillModeNonSolid    = true,

      /* robustBufferAccess — TRUE because the guarantee is genuinely delivered, and leaving it false
       * was a dishonesty in the OTHER direction from the usual one: this driver fulfils the promise
       * and does not say so, which costs real applications their GL context.
       *
       * What it promises is that a shader read or write outside a bound buffer's range is
       * BOUNDS-CHECKED — it returns zeros or is discarded rather than being undefined behaviour. Every
       * forwarded draw is replayed on the host's real device, and that device is REQUIRED to report
       * and enable robustBufferAccess before this driver will use it at all: `HostGpu::open` refuses
       * a physical device that does not (crates/infinigpu-replay/src/lib.rs), because forwarded draw
       * parameters come off an untrusted wire and this feature is what stops an out-of-range one from
       * being undefined behaviour on a GPU shared between VMs. So the bound check is not merely
       * possible here, it is load-bearing and already on.
       *
       * WHAT IT UNBLOCKS (A112). zink turns this into the gallium robust-buffer-access cap, st/mesa
       * turns that into GL_KHR_robustness, and Mesa's EGL needs it to honour
       * EGL_CONTEXT_OPENGL_ROBUST_ACCESS_EXT. Without it the EGL extension string still advertised
       * EGL_EXT_create_context_robustness while eglCreateContext with robust access returned
       * BAD_CONFIG — measured in the guest — and Firefox, which requests robust access on EVERY
       * context whenever the extension is present, got no GL context, no WebRender, and an invisible
       * window. The extension string is Mesa's, not ours, so the honest fix is to make the capability
       * true rather than to stop advertising something we do not control.
       *
       * The robustness2 sub-features above promise the TIGHTENED form of the same rule (an
       * out-of-range access must return zero rather than any value within the buffer), and they are
       * true for the same reason and by the same mechanism: the host device enables
       * VK_EXT_robustness2 and refuses to open without it. */
      .robustBufferAccess  = true,

      /* independentBlend: THE single cap that lifts zink→infinigpu off GL 1.5. zink maps it to the
       * gallium `blend_equation_separate` cap (zink_screen.c: caps->blend_equation_separate =
       * feats.features.independentBlend), which st/mesa turns into GL_EXT_blend_equation_separate — and
       * Mesa's version compute gates BOTH desktop GL 2.0 (version.c compute_version ver_2_0) AND OpenGL
       * ES 2.0 (compute_version_es2) on that extension. Without it, compat GL is stuck at 1.5 and NO
       * GLES2-renderable EGL config exists, so mutter/gnome-shell + every GLES app fall back to llvmpipe.
       * The A5000 supports independentBlend; separate RGB/alpha blend equations are basic. Since ABI
       * 0.32 the per-attachment blend state is FULLY forwarded — each colour attachment beyond 0 rides
       * its own equation and write mask in its ColorAttachmentWire record, captured per attachment from
       * pColorBlendState->pAttachments[i] — so this cap is implemented, not merely advertised. */
      .independentBlend    = true,

      /* customBorderColor + lineRasterization: the remaining two zink base requirements.
       * Advertised (with the extension strings) so zink stops warning + mis-rendering and
       * uses the HW screen. The host enables the A5000 features; the sampler border colour /
       * line-rasterization MODE are pipeline/sampler state the wire does not yet forward, so
       * an app that actually uses a CUSTOM border colour or a non-default line mode gets the
       * default (opaque-black border / bresenham lines) until that state is forwarded — a
       * follow-up. Real GL content (desktops, glmark2, most games) uses neither, so this
       * unblocks the HW path today without a visible regression. */
      .customBorderColors  = true,
      .customBorderColorWithoutFormat = true,
      .rectangularLines    = true,
      .bresenhamLines      = true,

      /* depthClipEnable (VK_EXT_depth_clip_enable): pairs with the extension string above. Silences
       * zink's "Incorrect rendering will happen because the Vulkan device doesn't support the
       * 'VK_EXT_depth_clip_enable' feature" warning that fired on every 3D context, and lets zink map
       * glDepthClamp correctly. Backed by the A5000; the per-pipeline clip/clamp state is a wire
       * follow-up (default clip-enabled matches almost all content). */
      .depthClipEnable     = true,

      /* The two final GLES3 features (see the extension-table note). Both backed by the A5000.
       *  - vertexAttributeInstanceRateDivisor: lights up GL_ARB_instanced_arrays (zink
       *    vertex_element_instance_divisor). The zero-divisor variant is left false (an unusual case).
       *  - transformFeedback: lights up GL_EXT_transform_feedback (zink max_stream_output_buffers>0).
       *    geometryStreams stays false (single stream — no geometry-shader streams). */
      .vertexAttributeInstanceRateDivisor = true,
      .transformFeedback   = true,

      /* Pairs with the KHR_sampler_ycbcr_conversion string (see the extension-table note for the
       * whole argument). GTK reads the feature bit through the VkPhysicalDeviceSamplerYcbcrConversion
       * Features chained onto vkGetPhysicalDeviceFeatures2 (gdkvulkancontext.c:622-653) and then
       * ENABLES it in VkPhysicalDeviceVulkan11Features at vkCreateDevice (:1880) — Mesa's
       * vk_physical_device_check_device_features fails device creation with VK_ERROR_FEATURE_NOT_
       * PRESENT if a requested feature is not in this table, so the string alone would not be enough.
       * Honest because the promise is "the conversion API is supported for the formats that report
       * chroma-sample format features", and we report those for no format; the one conversion shape
       * we do accept — RGB_IDENTITY on a single-plane format with an identity mapping — is an exact
       * no-op, and every other shape is rejected with a real VkResult by
       * infinigpu_CreateSamplerYcbcrConversion. */
      .samplerYcbcrConversion = true,
   };
}

static VkResult
infinigpu_physical_device_init(struct infinigpu_physical_device *pdev,
                               struct infinigpu_instance *instance,
                               int drm_fd)
{
   struct vk_physical_device_dispatch_table dispatch_table;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &infinigpu_physical_device_entrypoints, true);
   /* Merge the common WSI surface-query entrypoints (GetPhysicalDeviceSurface*,
    * GetPhysicalDeviceDisplay*, …). overwrite=false: our own entries always win. */
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_physical_device_entrypoints, false);

   struct vk_properties properties;
   infinigpu_get_properties(pdev, &properties, drm_fd);
   struct vk_features features;
   infinigpu_get_features(&features);

   /* vk_physical_device_init: src/vulkan/runtime/vk_physical_device.h
    *   (pdev, instance, supported_extensions, supported_features,
    *    properties, dispatch_table). */
   IGPU_TRACE("pdev_init: calling vk_physical_device_init");
   VkResult result = vk_physical_device_init(&pdev->vk, &instance->vk,
                                             &infinigpu_device_extensions,
                                             &features,
                                             &properties,
                                             &dispatch_table);
   IGPU_TRACE("pdev_init: vk_physical_device_init -> %d", result);
   if (result != VK_SUCCESS)
      return result;

   /* GEM handle reference table (infinigpu_physical_device::gem_ref). Starts empty and grows on
    * first use; the lock is what makes AllocateMemory/FreeMemory safe to call concurrently. */
   pdev->gem_ref = NULL;
   pdev->gem_ref_cap = 0;
   if (mtx_init(&pdev->gem_ref_lock, mtx_plain) != thrd_success) {
      vk_physical_device_finish(&pdev->vk);
      return vk_errorf(&instance->vk, VK_ERROR_INITIALIZATION_FAILED,
                       "infinigpu: could not create the GEM reference lock");
   }

   /* Register the driver's binary CPU sync PLUS an emulated timeline built on top of
    * it (vk_sync_timeline over the binary type — the same construction lavapipe uses).
    * OpenGL/Zink hard-requires a working timeline VkSemaphore; emulating it guest-side
    * is free here because submit is IMMEDIATE and synchronous — driver_submit blocks on
    * the forwarded-draw ioctl, so every timeline point is already signalled when a
    * submit returns and the wire/replay never sees a timeline. The binary type exposes
    * exactly the features vk_sync_timeline needs (CPU_WAIT/SIGNAL/RESET + WAIT_PENDING,
    * see infinigpu_sync.c). */
   pdev->sync_timeline_type = vk_sync_timeline_get_type(&infinigpu_sync_type);
   pdev->sync_types[0] = &infinigpu_sync_type;
   pdev->sync_types[1] = &pdev->sync_timeline_type.sync;
   pdev->sync_types[2] = NULL;
   pdev->vk.supported_sync_types = pdev->sync_types;

   pdev->drm_fd = drm_fd;

   /* Bring up WSI (needs vk.instance + the handle + drm_fd — all set by now).
    * On failure, unwind the vk_physical_device so the caller frees cleanly. */
   result = infinigpu_init_wsi(pdev);
   if (result != VK_SUCCESS) {
      IGPU_TRACE("pdev_init: infinigpu_init_wsi -> %d", result);
      vk_physical_device_finish(&pdev->vk);
      return result;
   }

   return VK_SUCCESS;
}

void
infinigpu_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct infinigpu_physical_device *pdev =
      container_of(vk_pdev, struct infinigpu_physical_device, vk);

   /* Tear down WSI before closing drm_fd — wsi_device holds it as display_fd
    * (referenced, never owned) and must stop using it before we close it. */
   infinigpu_finish_wsi(pdev);
   mtx_destroy(&pdev->gem_ref_lock);
   free(pdev->gem_ref);
   if (pdev->drm_fd >= 0)
      close(pdev->drm_fd);   /* closing the fd releases every handle it still names */
   vk_physical_device_finish(&pdev->vk);
   vk_free(&pdev->vk.instance->alloc, pdev);
}

/* Open the infinigpu DRM node that backs allocations + submits.
 *
 * IMPORTANT: buffer storage is DRM "dumb" buffers (CREATE_DUMB/MAP_DUMB), and the
 * DRM core forbids those ioctls on RENDER nodes — they lack DRM_RENDER_ALLOW, so a
 * render-node fd gets EACCES. They ARE permitted on the PRIMARY node (card*) with no
 * DRM master, and our render-allowed ioctl (SUBMIT_FORWARDED) works there too. So we
 * bind the PRIMARY node, selected by DRM driver name — never the render node.
 *
 * Returns an fd (caller owns) or -1 if no infinigpu primary node is present. In smoke
 * mode, falls back to the render node so the bring-up path is still exercised. */
static int
infinigpu_open_node(bool smoke)
{
   for (int i = 0; i < 16; i++) {
      char path[32];
      snprintf(path, sizeof(path), "/dev/dri/card%d", i);
      int fd = open(path, O_RDWR | O_CLOEXEC);
      if (fd < 0)
         continue;
      /* drmGetVersion / drmFreeVersion: xf86drm.h (libdrm). ->name is NUL-term. */
      drmVersionPtr v = drmGetVersion(fd);
      const bool match = v && v->name && strcmp(v->name, INFINIGPU_DRM_NAME) == 0;
      if (v)
         drmFreeVersion(v);
      if (match) {
         IGPU_TRACE("open node: %s is the infinigpu primary node -> fd %d", path, fd);
         return fd;
      }
      close(fd);
   }
   if (smoke) {
      int fd = open(INFINIGPU_RENDER_NODE, O_RDWR | O_CLOEXEC);
      IGPU_TRACE("open node: smoke fallback open(%s) -> %d", INFINIGPU_RENDER_NODE, fd);
      return fd;
   }
   return -1;
}

/* THE ABI GATE — the one every "gate on `negotiated_minor >= N`" note on this wire is addressed to.
 *
 * Asks the KMD for the host's wire version and answers whether this ICD can encode for it. Returns
 * the host minor through `*minor` when it can.
 *
 * Refusing HERE, before the device is offered, is the whole point. The alternative is what used to
 * happen: the ICD encodes the wire it was built against, the host parses a 140-byte tail as 136,
 * every trailing section after it moves, the submit is refused, zink turns that into
 * VK_ERROR_DEVICE_LOST, and the user gets a permanently black window with nothing anywhere naming a
 * version. An unenumerated device instead sends the app to llvmpipe: slow, correct, and with one
 * line on stderr saying which two versions disagreed. The deployment guarantees this case exists —
 * the ICD ships prebuilt inside `source.tar.gz` and an installed VM keeps whatever it installed. */
static bool
infinigpu_abi_compatible(int fd, uint32_t *minor)
{
   uint32_t version = 0;
   int ret = infinigpu_get_abi_version(fd, &version);
   if (ret != 0) {
      /* -EINVAL is a KMD that predates the param — i.e. one that predates this gate, which is
       * itself an answer: it cannot be older than the ICD it shipped with and still be running
       * this ICD, so the only way to see it is a mismatched pair. */
      fprintf(stderr,
              "[infinigpu] cannot read the host wire version from the kernel driver (%s) — not "
              "offering the GPU rather than encoding %u.%u blind; the app falls back to software\n",
              strerror(-ret), INFINIGPU_ABI_MAJOR, INFINIGPU_ABI_MINOR);
      return false;
   }

   const uint32_t major = version >> 16;
   const uint32_t host_minor = version & 0xffff;
   if (major != INFINIGPU_ABI_MAJOR ||
       host_minor < INFINIGPU_ABI_MIN_COMPAT_MINOR ||
       host_minor > INFINIGPU_ABI_MINOR) {
      fprintf(stderr,
              "[infinigpu] host wire ABI %u.%u is outside this driver's %u.%u–%u.%u window — not "
              "offering the GPU. Nothing on this wire is self-describing, so encoding for it would "
              "misparse rather than fail; deploy the ICD and the host device server together\n",
              major, host_minor, INFINIGPU_ABI_MAJOR, INFINIGPU_ABI_MIN_COMPAT_MINOR,
              INFINIGPU_ABI_MAJOR, INFINIGPU_ABI_MINOR);
      return false;
   }

   *minor = host_minor;
   IGPU_TRACE("abi gate: host wire %u.%u accepted (this ICD encodes %u.%u)",
              major, host_minor, INFINIGPU_ABI_MAJOR, INFINIGPU_ABI_MINOR);
   return true;
}

VkResult
infinigpu_enumerate_physical_devices(struct vk_instance *vk_instance)
{
   struct infinigpu_instance *instance =
      container_of(vk_instance, struct infinigpu_instance, vk);

   /* INFINIGPU_SMOKE_ANY_NODE: dev/test escape hatch. The real infinigpu DRM
    * device only exists inside a guest VM; on a bare host card0 is the physical
    * GPU (e.g. nvidia, often not even group-openable). In smoke mode we (a) skip
    * the drm name check (accept the render node) and, (b) if no node can be opened
    * at all, fabricate a device with NO backing fd (drm_fd = -1) — Phase 0 renders
    * nothing, so the whole load -> enumerate -> CreateDevice -> property-query
    * path is exercised without a real device. Never set it in production. */
   const bool smoke = getenv("INFINIGPU_SMOKE_ANY_NODE") != NULL;
   IGPU_TRACE("enumerate: called (smoke=%d)", smoke);

   int fd = infinigpu_open_node(smoke);
   IGPU_TRACE("enumerate: node fd -> %d", fd);
   if (fd < 0 && !smoke)
      return VK_SUCCESS; /* no compatible device -> empty list */

   /* The version gate. Skipped only in smoke mode, where `fd` is a foreign node (or -1) and there
    * is no infinigpu KMD behind it to ask — smoke mode exists to exercise this path on a bare host
    * and renders nothing, so there is no payload whose layout could be misparsed. */
   uint32_t negotiated_minor = INFINIGPU_ABI_MINOR;
   if (fd >= 0 && !smoke && !infinigpu_abi_compatible(fd, &negotiated_minor)) {
      close(fd);
      return VK_SUCCESS; /* incompatible host -> empty list, and the app falls back to software */
   }

   struct infinigpu_physical_device *pdev =
      vk_zalloc2(&instance->vk.alloc, NULL, sizeof(*pdev), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!pdev) {
      close(fd);
      return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   VkResult result = infinigpu_physical_device_init(pdev, instance, fd);
   if (result != VK_SUCCESS) {
      vk_free(&instance->vk.alloc, pdev);
      if (fd >= 0)
         close(fd);
      return result;
   }

   pdev->negotiated_minor = negotiated_minor;
   /* Ask the KERNEL what it supports, once, while the node is open. Smoke mode has no node. */
   pdev->kmd_bo_offset = fd >= 0 && !smoke && infinigpu_kmd_honours_bo_offset(fd);
   IGPU_TRACE("enumerate: kernel bo_offset support = %d", (int)pdev->kmd_bo_offset);
   list_addtail(&pdev->vk.link, &instance->vk.physical_devices.list);
   IGPU_TRACE("enumerate: device added, returning VK_SUCCESS");
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice,
   uint32_t *pCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   IGPU_TRACE("GetQueueFamilyProperties2: count=%u props=%p", *pCount,
              (void *)pQueueFamilyProperties);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out,
                          pQueueFamilyProperties, pCount);

   vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p) {
      p->queueFamilyProperties = (VkQueueFamilyProperties) {
         .queueFlags = VK_QUEUE_GRAPHICS_BIT |
                       VK_QUEUE_COMPUTE_BIT |
                       VK_QUEUE_TRANSFER_BIT,
         .queueCount = 1,
         /* 0 = "this queue supports no timestamps", which is the honest answer: we implement NONE of
          * the query-pool entrypoints (vkCreateQueryPool, vkCmdResetQueryPool, vkCmdBeginQuery,
          * vkCmdEndQuery, vkCmdWriteTimestamp, vkGetQueryPoolResults, vkCmdCopyQueryPoolResults are
          * all NULL dispatch slots — and none of them has a vk_common fallback). Reporting 64 was an
          * advertise-without-implement with a direct crash path: zink derives
          * `caps->query_timestamp` / `caps->query_time_elapsed` / `query_timestamp_bits` straight from
          * timestampValidBits (zink_screen.c:870,966-968), which is what makes st/mesa expose
          * GL_ARB_timer_query / GL_EXT_disjoint_timer_query — and the first glQueryCounter lands in
          * zink_create_query_pool → VKSCR(CreateQueryPool) (zink_query.c:215) → jump to 0.
          * Costs nothing on the desktop path: this Cogl declares COGL_FEATURE_ID_TIMESTAMP_QUERY
          * (cogl/cogl/cogl-driver.h:141) but never implements or queries it, and GLES 3.0's version
          * gate does not include timer queries (only desktop GL 3.3 does, and that is already out of
          * reach — occlusionQueryPrecise is false, so ARB_occlusion_query isn't exposed either).
          * timestampPeriod stays 1.0f: with 0 valid bits it is simply unread. */
         .timestampValidBits = 0,
         .minImageTransferGranularity = (VkExtent3D){ 1, 1, 1 },
      };
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   IGPU_TRACE("GetMemoryProperties2");
   VkPhysicalDeviceMemoryProperties *m = &pMemoryProperties->memoryProperties;

   m->memoryHeapCount = 1;
   m->memoryHeaps[0] = (VkMemoryHeap) {
      .size = 16ULL * 1024 * 1024 * 1024, /* fabricated 16 GiB */
      .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
   };

   m->memoryTypeCount = 1;
   m->memoryTypes[0] = (VkMemoryType) {
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      .heapIndex = 0,
   };
}

/* The Vulkan-1.0 vk_common_GetPhysicalDevice{Format,ImageFormat,SparseImageFormat}Properties
 * wrappers (vk_physical_device.c) dispatch straight to these *2 entrypoints, and — unlike
 * Features2/Properties2 — there is NO generated vk_common *2 fallback, so a NULL here is a
 * hard crash under vulkaninfo. Phase 1 advertises the R8G8B8A8/B8G8R8A8 color formats the
 * forwarded-triangle path renders into (LINEAR, dumb-buffer-backed). */

/* The formats a forwarded draw can target: 32-bit RGBA/BGRA, LINEAR tiling. */
static bool
infinigpu_format_supported(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
      return true;
   default:
      return false;
   }
}

/* Depth/stencil formats. zink probes have_X8_D24_UNORM_PACK32 / have_D24_UNORM_S8_UINT /
 * have_D32_SFLOAT_S8_UINT at screen-create (zink_screen.c) to decide depth support, and the
 * DRI/GL frontend enumerates depth-buffered GLX/EGL framebuffer configs from these — with ZERO
 * depth support every 3D app that asks for a depth buffer is stuck (glGetString aside, no depth
 * test). REQUIRED for real 3D even though it is not, on its own, the zink screen-selection gate.
 * These land in the same dumb-buffer storage as color; the host replay already depth-tests
 * forwarded meshes, so a depth attachment is backed. LINEAR is honest (row-major, no tiling). */
static bool
infinigpu_depth_format_supported(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_D16_UNORM:
   case VK_FORMAT_X8_D24_UNORM_PACK32:
   case VK_FORMAT_D32_SFLOAT:
   case VK_FORMAT_D24_UNORM_S8_UINT:
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
   case VK_FORMAT_S8_UINT:
      return true;
   default:
      return false;
   }
}

/* Formats usable as a vertex-buffer attribute (the wire's `vk_vformat` set). An app / validation
 * layer checks bufferFeatures & VERTEX_BUFFER_BIT before building a vertex-input state, so these
 * must be advertised or a real mesh pipeline is rejected. */
static bool
infinigpu_vertex_format_supported(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32G32B32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R32_UINT:
      return true;
   default:
      return false;
   }
}

/* Sampled-ONLY non-RGBA8 formats (ABI 0.16): the GLES3 sampled-texture families the wire can now carry
 * (float / RG / single-channel — see the `tex_format` mirror in infinigpu_forwarded.h and the host's
 * map_tex_format). The host uploads + samples these on the A5000, so advertising SAMPLED for them lets
 * zink expose ARB_texture_float / ARB_texture_rg. Deliberately NOT COLOR_ATTACHMENT: a forwarded draw's
 * render target still goes through the RGBA8 path (no wire render-target format yet), so advertising
 * these as render targets would let zink pick a non-RGBA8 default framebuffer the host can't back
 * (the exact DEVICE_LOST that reverted the first attempt). Keep this set == the wire tex_format set
 * (advertise == implement). */
static bool
infinigpu_sampled_format_supported(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_R8G8_UNORM:
   case VK_FORMAT_R16_SFLOAT:
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
   /* Packed formats that unblock the last two GLES3 texture extensions:
    *   B10G11R11_UFLOAT_PACK32 == GL_R11F_G11F_B10F -> GL_EXT_color_buffer_float
    *   A2B10G10R10_UNORM_PACK32 == GL_RGB10_A2      -> GL_EXT_texture_type_2_10_10_10_REV
    * Both are renderable+sampled on the A5000; wire tags 10/11 carry them to the host. */
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   /* 16-bit-per-channel UNORM (ABI 0.21, wire tags 16/17/18) — the three formats
    * GL_EXT_texture_norm16 is made of. zink gates the extension on all three being sampled AND
    * renderable (zink_screen's format probe feeds st_extensions' EXT_texture_norm16), and Cogl asks for
    * COGL_PIXEL_FORMAT_RGBA_16161616 in offscreen-texture-formats: with the extension absent it fell
    * through cogl_driver_gles2_pixel_format_to_gl's switch into g_assert_not_reached() and aborted the
    * whole test binary.
    *
    * COLOR_ATTACHMENT is REQUIRED, not incidental: st_extensions.c lists EXT_texture_norm16 in
    * `rendertarget_mapping`, which is probed with PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW for
    * all three formats — advertise sampling alone and the extension stays hidden and Cogl still aborts.
    *
    * ADVERTISE == IMPLEMENT: all three are plain uncompressed UNORM formats the A5000 backs as SAMPLED
    * + COLOR_ATTACHMENT + BLEND + linear-filterable; the wire carries them
    * (infinigpu_vkformat_to_tex_format ↔ tex_format tags 16/17/18), the host uploads and samples them
    * through the same path as every other sampled format, and rendering INTO one takes the same
    * format-aware host executor (render_forwarded_format) every non-RGBA8/BGRA8 target has taken since
    * ABI 0.16 — with that path's existing limitation, unchanged and not extended here: it replays a
    * BUFFERLESS draw, so a vertex-buffered command list targeting a non-4-byte FBO renders flat.
    *
    * The ONE thing that had to be got right is the byte size — a mis-sized copy is the classic failure
    * for a new texture format, and it sizes BOTH the wire's pixel-region carve and the render-target
    * write-back. Both sides derive it from the same 2/4/8 table (tex_format::bytes_per_pixel on the
    * wire, vk_format_get_blocksize in the gather), and forwarded_norm16_textures_sample_on_gpu proves
    * the round trip on the A5000. */
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R16G16B16A16_UNORM:
      return true;
   default:
      return false;
   }
}

/* Linear filtering is honest for EVERY sampled format we advertise: the host sampler runs on the
 * A5000, which supports SAMPLED_IMAGE_FILTER_LINEAR on the 32-bit-float formats too (unlike the
 * commodity-HW assumption GL gates on). Advertising 32F linear is what exposes GL_OES_texture_float_linear,
 * the last of the three ES3 texture extensions. */
static bool
infinigpu_sampled_format_filter_linear(VkFormat format)
{
   (void)format;
   return true;
}

/* Sampled-ONLY formats (ABI 0.16, wire tags 12/13): the two remaining ES 3.0 texture families that are
 * NOT color-renderable on the A5000 — shared-exponent RGB9_E5 and RGBA8_SNORM. GL only needs them as
 * SAMPLER inputs (st_extensions texture_mapping: EXT_texture_shared_exponent / EXT_texture_snorm), so
 * advertise SAMPLED (+linear, the host sampler does bilinear) but deliberately NOT COLOR_ATTACHMENT:
 * neither is renderable in Vulkan on NVIDIA, so letting zink pick one as a render target would fail
 * render-pass creation host-side (DEVICE_LOST). Kept separate from the renderable set above. */
static bool
infinigpu_sampled_only_format_supported(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
      return !infinigpu_tex_format_is_color_target(
         INFINIGPU_TEX_FORMAT_E5B9G9R9_UFLOAT);
   case VK_FORMAT_R8G8B8A8_SNORM:
      return !infinigpu_tex_format_is_color_target(
         INFINIGPU_TEX_FORMAT_R8G8B8A8_SNORM);
   default:
      return false;
   }
}

/* PURE-INTEGER colour formats (ABI 0.25, wire tags 19/20) — SAMPLED **and** COLOR_ATTACHMENT.
 *
 * This is one of the three conjuncts that pin desktop GL at 2.1: `extensions->EXT_texture_integer`
 * (main/version.c:287). st turns it on from `rendertarget_mapping` (st_extensions.c:787), which lists
 * exactly R32G32B32A32_UINT **and** R32G32B32A32_SINT — both required, and probed with
 * `PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW` (st_extensions.c:1175-1177). So sampling alone is
 * not enough; the pair has to be renderable too, which is why they are NOT in the sampled-only set.
 *
 * Kept separate from infinigpu_sampled_format_supported() because integer formats must NOT claim the two
 * feature bits that set carries unconditionally:
 *   - SAMPLED_IMAGE_FILTER_LINEAR — Vulkan forbids linear filtering of a pure-integer format outright;
 *     a sampler with LINEAR on one is invalid usage, and GL's own rule is the same (integer textures are
 *     NEAREST-only). The wire's sampler_flags LINEAR bit is dropped for these in the gather.
 *   - COLOR_ATTACHMENT_BLEND — there is no blending of integers in Vulkan or GL; the host builds the
 *     forwarded pipeline with blend disabled whenever the target format is integer.
 * Both omissions are what let zink pick the right sampler/blend state instead of us lying and the host
 * failing pipeline creation.
 *
 * ADVERTISE == IMPLEMENT: 16 bytes/pixel, uncompressed, natively renderable+sampleable on the A5000; the
 * wire carries them (infinigpu_vkformat_to_tex_format ↔ tex_format tags 19/20) and the host's
 * format-aware executor renders into them — with one extra piece it needed and now has: an integer
 * attachment's clear value lives in the `uint32`/`int32` arm of VkClearColorValue, never the `float32`
 * arm, so the host converts the wire's f32 `bg` for these targets (a float32 clear on an integer
 * attachment is undefined behaviour, not a wrong colour). */
static bool
infinigpu_integer_format_supported(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
      return true;
   default:
      return false;
   }
}

/* BLOCK-COMPRESSED sampled formats (ABI 0.25, wire tags 21-24) — the four RGTC/BC4/BC5 families.
 *
 * The second of the three GL-2.1 pins: `extensions->ARB_texture_compression_rgtc` (main/version.c:281).
 * st takes it from `texture_mapping` (st_extensions.c:843), which needs ALL FOUR of RGTC1_UNORM,
 * RGTC1_SNORM, RGTC2_UNORM, RGTC2_SNORM — but only as `PIPE_BIND_SAMPLER_VIEW` (st_extensions.c:1185-
 * 1187), never as render targets. So: SAMPLED, and nothing that implies attachment usage.
 * (zink never reads `feats.features.textureCompressionBC` — it decides compressed support purely from
 * VkFormatProperties, so this table is the only thing standing between us and the extension.)
 *
 * BLIT_SRC is deliberately withheld even though the uncompressed sampled sets carry it: our
 * CmdBlitImage2 resamples linear images texel-by-texel and cannot decode a 4x4 BC block, so claiming a
 * compressed image is a general blit source would be exactly the advertise-without-implement the
 * BLIT_DST comment at the top of GetPhysicalDeviceFormatProperties2 warns about. TRANSFER_SRC/DST are
 * honest: those are byte copies, which is all an upload of pre-compressed blocks ever needs.
 *
 * THE THING TO GET RIGHT IS THE SIZE, and it is the one place these break the file's usual rule that a
 * format has a bytes-per-PIXEL. BC4 is 8 bytes per 4x4 block (0.5 B/px), BC5 is 16 (1 B/px), and the
 * image is stored as ceil(w/4)*ceil(h/4) blocks — so the wire sizes their pixel region with
 * tex_format::block_bytes()/block_extent() rather than bytes_per_pixel(), which returns 0 for these tags
 * precisely so a caller that used the old helper fails closed instead of carving a wrong-sized copy. */
static bool
infinigpu_compressed_format_supported(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_BC4_UNORM_BLOCK:   /* GL_COMPRESSED_RED_RGTC1 */
   case VK_FORMAT_BC4_SNORM_BLOCK:   /* GL_COMPRESSED_SIGNED_RED_RGTC1 */
   case VK_FORMAT_BC5_UNORM_BLOCK:   /* GL_COMPRESSED_RG_RGTC2 */
   case VK_FORMAT_BC5_SNORM_BLOCK:   /* GL_COMPRESSED_SIGNED_RG_RGTC2 */
      return true;
   default:
      return false;
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_GetPhysicalDeviceFormatProperties2(
   VkPhysicalDevice physicalDevice,
   VkFormat format,
   VkFormatProperties2 *pFormatProperties)
{
   VkFormatProperties *p = &pFormatProperties->formatProperties;
   *p = (VkFormatProperties){ 0 };

   /* BLIT_SRC IS REPORTED AND BACKED; BLIT_DST DELIBERATELY IS NOT. Read this before touching either
    * bit on any format below — the pair is not symmetric here, and both halves are load-bearing.
    *
    * BLIT_SRC is now honest because infinigpu_CmdBlitImage2 exists (infinigpu_cmd_buffer.c) and
    * really resamples between two linear host-mapped images. It has to be reported, not merely
    * tolerated: GTK4 talks Vulkan directly to this ICD and derives GSK_GPU_IMAGE_BLIT from BLIT_SRC
    * ALONE (gsk/gpu/gskvulkanimage.c:176-178), then GSK_GPU_IMAGE_CAN_MIPMAP from BLIT|FILTERABLE|
    * RENDERABLE (:242-245). Withholding BLIT_SRC does not make GTK take a software path — it makes
    * gsk_vulkan_device_check_format (:293-317) reject every format AND every fallback for any
    * mipmappable offscreen, return NULL, and let gsk_gpu_copy_image dereference it. Both failure
    * modes were observed live on nautilus: `segfault at 0 ip 0x0` with the bit and no entrypoint,
    * `segfault at fffffffffffffff0` inside libgtk-4 without the bit. There is no third option where
    * GTK copes; the entrypoint is the only way out.
    *
    * BLIT_DST stays off, and that is not an oversight. zink is the only other consumer of either bit
    * and its native-blit gate needs BOTH (`src->obj->vkfeats & BLIT_SRC && dst->obj->vkfeats &
    * BLIT_DST`, zink_blit.c:176-177), so with DST absent zink keeps using its draw-based
    * util_blitter path — the path the live desktop already renders through. Restoring BLIT_SRC
    * therefore changes nothing for zink. It is also the truthful answer: a blit DESTINATION here can
    * only be mip level 0 of a linear image (CmdBlitImage2 drops any higher level, as CmdCopyImage2
    * does), and VK_FILTER_LINEAR resolves to point sampling, so we should not claim every format is
    * a fully general blit target. Keep them asymmetric. */

   if (infinigpu_format_supported(format)) {
      /* A linear image is both the render target (host DMA-writes it) and the
       * copy/readback/sampled source. */
      const VkFormatFeatureFlags feats =
         VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
         VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
         /* the wire sampler already does bilinear (sampler_flags LINEAR) — advertise it so zink
          * exposes GL_LINEAR filtering / linear-filterable configs. */
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
         VK_FORMAT_FEATURE_BLIT_SRC_BIT |
         VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
         VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
      p->linearTilingFeatures = feats;
      p->optimalTilingFeatures = feats;
   }
   if (infinigpu_depth_format_supported(format)) {
      /* A depth/stencil image is a render target (host depth-tests into it) and a
       * sampled/transfer source (shadow maps, readback). No BLEND on depth. */
      const VkFormatFeatureFlags dfeats =
         VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
         VK_FORMAT_FEATURE_BLIT_SRC_BIT |
         VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
         VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
      p->optimalTilingFeatures |= dfeats;
      p->linearTilingFeatures |= dfeats;
   }
   if (infinigpu_sampled_format_supported(format)) {
      /* ABI 0.16 GLES3 formats — SAMPLED input AND (since the forwarded submit now carries a
       * render-target format and the host renders it via render_forwarded_format) a RENDER TARGET.
       * Advertising COLOR_ATTACHMENT here is what makes zink build the R8/R16/GR88/fp16 DRI configs
       * mutter's GLES3 gate demands ("No DRI config supports native format …"). Safe now: the host
       * actually backs the format (was the earlier DEVICE_LOST when it hardcoded RGBA8). */
      /* BLIT_SRC but never BLIT_DST, exactly as on the RGBA8 set — see the block comment at the top
       * of this function for the whole argument. The specific hazard on these formats: with BOTH
       * bits, zink's blit_native() (zink_blit.c:176-177) would start issuing vkCmdBlitImage on an
       * R8/RG8/fp16/fp32/packed texture for glBlitFramebuffer, glCopyTexSubImage, glGenerateMipmap
       * and st's always-on PIPE_TEXTURE_TRANSFER_BLIT upload/download path (zink_screen.c:986-994).
       * That would route the live desktop's texture traffic through the CPU blit instead of the
       * draw-based util_blitter path it renders through today — a change with no upside here. */
      VkFormatFeatureFlags sfeats =
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
         VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
         VK_FORMAT_FEATURE_BLIT_SRC_BIT |
         VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
         VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
      /* Linear filtering + colour blending are honest for the 8/16-bit float+unorm formats; the 32F
       * trio commonly lacks HW linear filter / blend, so leave those off it (still a valid render
       * target, just no GL_LINEAR / blending on 32F). */
      if (infinigpu_sampled_format_filter_linear(format))
         sfeats |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                   VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
      p->optimalTilingFeatures |= sfeats;
      p->linearTilingFeatures |= sfeats;
   }
   if (infinigpu_sampled_only_format_supported(format)) {
      /* SAMPLED input only (RGB9_E5 / RGBA8_SNORM) — no COLOR_ATTACHMENT (not renderable on the A5000).
       * Linear filtering is honest (host sampler does bilinear). This is what exposes the ES3
       * GL_EXT_texture_shared_exponent / GL_EXT_texture_snorm. */
      const VkFormatFeatureFlags ofeats =
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
         VK_FORMAT_FEATURE_BLIT_SRC_BIT |
         VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
         VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
      p->optimalTilingFeatures |= ofeats;
      p->linearTilingFeatures |= ofeats;
   }
   if (infinigpu_integer_format_supported(format)) {
      /* Pure-integer RGBA32 (see the predicate's comment): SAMPLED + COLOR_ATTACHMENT, and pointedly
       * NEITHER filter-linear NOR attachment-blend — both are invalid on an integer format, and zink
       * reads these bits to choose the sampler filter and the blend state it builds the pipeline with.
       * BLIT_SRC stays off too: st would only want it for glBlitFramebuffer between integer FBOs, which
       * must be a 1:1 copy anyway, and our CmdBlitImage2's LINEAR->point fallback has no meaning here. */
      const VkFormatFeatureFlags ifeats =
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
         VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
         VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
         VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
      p->optimalTilingFeatures |= ifeats;
      p->linearTilingFeatures |= ifeats;
   }
   if (infinigpu_compressed_format_supported(format)) {
      /* RGTC/BC4/BC5 (see the predicate's comment): SAMPLED only — never an attachment, never BLIT_SRC.
       * Linear filtering IS honest: the A5000 filters BC blocks in the texture unit, and GL expects
       * GL_LINEAR to work on a compressed texture (it is the default minification filter). */
      const VkFormatFeatureFlags cfeats =
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
         VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
         VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
      /* OPTIMAL only. A block-compressed image has no meaningful LINEAR-tiled layout to hand a CPU
       * mapper, and reporting one would invite a host-mapped upload path that cannot exist. */
      p->optimalTilingFeatures |= cfeats;
   }
   if (infinigpu_vertex_format_supported(format))
      p->bufferFeatures |= VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;

   /* VkFormatProperties3 (core 1.3 / VK_KHR_format_feature_flags2) carries the SAME
    * features as the 64-bit VkFormatFeatureFlags2. This is NOT optional metadata for us:
    * a consumer that sees apiVersion >= 1.3 reads its format features from THIS struct,
    * not the legacy 32-bit VkFormatProperties above. zink is exactly such a consumer —
    * zink_init_format_props() takes the `have_vulkan13` branch and caches
    * props3.optimalTilingFeatures. If we leave props3 zero, zink believes NO color format
    * can be a RENDER_TARGET, so dri_fill_in_modes builds ZERO GLX/EGL configs,
    * driCreateConfigs fails, the DRI screen is NULL, and GL silently falls back to
    * llvmpipe (the exact failure this fixes — found via a debug Mesa 26.0.3 build in the
    * guest). Because we override GetPhysicalDeviceFormatProperties2 (rather than deferring
    * to vk_common) WE own the pNext walk. The FeatureFlags2 bit values equal the legacy
    * FeatureFlags for every bit we set, so mirror the 32-bit masks widened to 64-bit. */
   vk_foreach_struct(ext, pFormatProperties->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3) {
         VkFormatProperties3 *p3 = (VkFormatProperties3 *)ext;
         p3->linearTilingFeatures  = p->linearTilingFeatures;
         p3->optimalTilingFeatures = p->optimalTilingFeatures;
         p3->bufferFeatures        = p->bufferFeatures;
      }
      /* VK_EXT_image_drm_format_modifier: we support exactly one modifier — LINEAR — because
       * every infinigpu image is packed-linear. Report it (single plane) with our tiling
       * features so zink's find_good_mod()/check_ici() accepts a LINEAR dma-buf scanout buffer.
       * Mirrors lavapipe (lvp_formats.c). Only advertise a modifier for formats we can actually
       * back as a color target — gate on optimalTilingFeatures being non-empty. */
      if (ext->sType == VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT) {
         VkDrmFormatModifierPropertiesListEXT *ml = (void *)ext;
         if (p->optimalTilingFeatures == 0) {
            ml->drmFormatModifierCount = 0;
         } else if (ml->pDrmFormatModifierProperties == NULL) {
            ml->drmFormatModifierCount = 1;       /* count query */
         } else if (ml->drmFormatModifierCount >= 1) {
            ml->drmFormatModifierCount = 1;
            ml->pDrmFormatModifierProperties[0] = (VkDrmFormatModifierPropertiesEXT){
               .drmFormatModifier               = DRM_FORMAT_MOD_LINEAR,
               .drmFormatModifierPlaneCount     = 1,   /* single-plane, packed linear */
               .drmFormatModifierTilingFeatures = p->optimalTilingFeatures,
            };
         }
      }
   }
}

bool
infinigpu_format_supports_image_usage(struct infinigpu_physical_device *pdev,
                                      VkFormat format, VkImageTiling tiling,
                                      VkImageUsageFlags usage)
{
   /* Vulkan ties these image usages directly to format features. Validate every requested mapped bit,
    * not merely attachments: an application may skip ImageFormatProperties2 and create directly, and
    * STORAGE in particular was previously accepted although this ICD advertises it for no format.
    * INPUT_ATTACHMENT and TRANSIENT_ATTACHMENT are handled below because either colour or depth/stencil
    * attachment capability satisfies them, unlike the one-to-one mappings in this table. */
   const VkImageUsageFlags supported_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_STORAGE_BIT |
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   if (!infinigpu_image_usage_mask_supported(usage, supported_usage))
      return false;

   static const uint64_t usage_feature_pairs[][2] = {
      { VK_IMAGE_USAGE_SAMPLED_BIT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT },
      { VK_IMAGE_USAGE_STORAGE_BIT, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT },
      { VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT },
      { VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT },
      { VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_FORMAT_FEATURE_TRANSFER_SRC_BIT },
      { VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_FORMAT_FEATURE_TRANSFER_DST_BIT },
   };

   VkFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
   };
   infinigpu_GetPhysicalDeviceFormatProperties2(
      infinigpu_physical_device_to_handle(pdev), format, &props);
   const VkFormatFeatureFlags features =
      tiling == VK_IMAGE_TILING_LINEAR
         ? props.formatProperties.linearTilingFeatures
         : props.formatProperties.optimalTilingFeatures;

   const VkFormatFeatureFlags attachment_features =
      VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
      VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
   return infinigpu_image_usage_feature_pairs_supported(
             usage, features, usage_feature_pairs, ARRAY_SIZE(usage_feature_pairs)) &&
          infinigpu_image_attachment_usage_supported(
             usage, features, VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
             VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT, attachment_features);
}

/* Sample counts offered for one concrete (format, tiling, usage) image shape. See the call site for why
 * this must agree with VkPhysicalDeviceLimits::framebuffer*SampleCounts rather than blanket-report. */
VkSampleCountFlags
infinigpu_image_sample_counts(VkFormat format, VkImageTiling tiling, VkImageUsageFlags usage)
{
   const VkImageUsageFlags attachment =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;

   if (tiling != VK_IMAGE_TILING_OPTIMAL)
      return VK_SAMPLE_COUNT_1_BIT;
   if (!(usage & attachment))
      return VK_SAMPLE_COUNT_1_BIT;
   /* SAMPLED used to disqualify an image here, and that refused essentially EVERY multisampled
    * attachment zink ever asks for: zink sets SAMPLED on almost every image it creates, whether or
    * not the app will ever sample it — the renderbuffers behind a WebGL canvas arrive as
    * usage=0x97 (INPUT_ATTACHMENT|COLOR_ATTACHMENT|SAMPLED|TRANSFER_DST|TRANSFER_SRC). So the
    * driver reported GL_MAX_SAMPLES = 4 and FULL_SUPPORT for RGBA8 / DEPTH_COMPONENT24 /
    * DEPTH24_STENCIL8 / STENCIL_INDEX8 through ARB_internalformat_query, and then declared every
    * 4x renderbuffer GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT. Bisected with a completeness probe: 0x
    * complete in every combination, 4x incomplete in every combination — the failing variable was
    * multisampling alone, not depth and not stencil. That is what Firefox reports as "your browser
    * does not support WebGL", and MaxSamples >= 4 is a conjunct of Mesa's ver_3_0, so withholding
    * the claim is not available either: it would drop desktop GL back to 2.1.
    *
    * Nothing else was missing. The wire has carried ForwardedCmdListTail::raster_samples since ABI
    * 0.25, the host resolves through effective_samples()/resident_samples(), and
    * vkCmdResolveImage2 is implemented precisely as that ABI's "hard requirement". The guest policy
    * was the only thing standing in front of a complete pipeline.
    *
    * The original concern was real but narrower than the test: a >1-sample image that a shader
    * SAMPLES is a sampler2DMS, and our resolve-on-writeback target keeps no per-sample texels. That
    * needs ARB_texture_multisample — GL 3.2, past what we advertise — and it is a property of how
    * the image is READ, which the usage bits cannot distinguish from "zink set SAMPLED out of
    * habit". Refusing on the bit traded a feature GL 3.0 requires for protection against a feature
    * GL 3.1 cannot reach. STORAGE still disqualifies: a multisampled storage image has no resolve
    * step at all, so there the objection holds. */
   if (usage & VK_IMAGE_USAGE_STORAGE_BIT)
      return VK_SAMPLE_COUNT_1_BIT;
   /* Compressed and sampled-only families are never attachments; integer colour targets ARE renderable
    * but multisampling one would need sampledImageIntegerSampleCounts to resolve anywhere useful. */
   if (infinigpu_compressed_format_supported(format) ||
       infinigpu_sampled_only_format_supported(format) ||
       infinigpu_integer_format_supported(format))
      return VK_SAMPLE_COUNT_1_BIT;

   /* Moves in lockstep with framebufferColorSampleCounts above — see the block comment there. Both
    * halves gate MaxSamples (zink re-asks here after checking the limits, zink_screen.c:1393-1406),
    * so both must move together or the report is incoherent and desktop GL silently stays at 2.1. */
   return VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_GetPhysicalDeviceImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
   VkImageFormatProperties2 *pImageFormatProperties)
{
   VK_FROM_HANDLE(infinigpu_physical_device, pdev, physicalDevice);
   bool sampled_only = infinigpu_sampled_only_format_supported(pImageFormatInfo->format) ||
                       infinigpu_compressed_format_supported(pImageFormatInfo->format);
   if (!infinigpu_image_tiling_supported(
          pImageFormatInfo->tiling, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TILING_LINEAR,
          VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   /* sparseProperties and sparse-image format properties are empty, images use one dedicated packed BO,
    * and the transport exposes neither protected storage nor cube layers/views. Keep this query aligned
    * exactly with vkCreateImage through the shared unsupported-mode mask. */
   if (!infinigpu_image_create_flags_supported(
          pImageFormatInfo->flags, INFINIGPU_UNSUPPORTED_IMAGE_CREATE_FLAGS))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* This transport's image-view descriptor never carries a view format, so MUTABLE_FORMAT is truthful
    * only when KHR_image_format_list explicitly narrows every legal view to the backing format itself.
    * Reject an absent/empty/different list, and reject list metadata on an ordinary immutable image. */
   const VkImageFormatListCreateInfo *format_list =
      vk_find_struct_const(pImageFormatInfo->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
   const VkPhysicalDeviceExternalImageFormatInfo *ext_info =
      vk_find_struct_const(pImageFormatInfo->pNext, PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);
   if (ext_info && !infinigpu_external_memory_handle_types_supported(
                      ext_info->handleType,
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   bool all_view_formats_exact = format_list && format_list->pViewFormats;
   if (all_view_formats_exact) {
      for (uint32_t i = 0; i < format_list->viewFormatCount; i++)
         all_view_formats_exact &= format_list->pViewFormats[i] == pImageFormatInfo->format;
   }
   if (!infinigpu_mutable_image_formats_supported(
          (pImageFormatInfo->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0,
          format_list != NULL, format_list ? format_list->viewFormatCount : 0,
          format_list && format_list->pViewFormats, all_view_formats_exact))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if ((!infinigpu_format_supported(pImageFormatInfo->format) &&
        !infinigpu_depth_format_supported(pImageFormatInfo->format) &&
        !infinigpu_sampled_format_supported(pImageFormatInfo->format) &&
        !infinigpu_integer_format_supported(pImageFormatInfo->format) &&
        !sampled_only) ||
       pImageFormatInfo->type != VK_IMAGE_TYPE_2D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   /* VkImageStencilUsageCreateInfo overrides the usage declaration for the stencil aspect. Resolve it
    * into the complete backing semantics before any mask/format/sample checks, so unsupported bits cannot
    * hide in pNext. The metadata is invalid for formats without a stencil aspect. */
   const VkImageStencilUsageCreateInfo *stencil_usage_info =
      vk_find_struct_const(pImageFormatInfo->pNext, IMAGE_STENCIL_USAGE_CREATE_INFO);
   uint64_t combined_usage_u64 = 0;
   if (!infinigpu_image_usage_with_stencil(
          pImageFormatInfo->usage, stencil_usage_info != NULL,
          stencil_usage_info ? stencil_usage_info->stencilUsage : 0,
          (vk_format_aspects(pImageFormatInfo->format) & VK_IMAGE_ASPECT_STENCIL_BIT) != 0,
          &combined_usage_u64))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   const VkImageUsageFlags combined_usage = (VkImageUsageFlags)combined_usage_u64;

   /* Enforce every usage-to-feature requirement reported by GetPhysicalDeviceFormatProperties2.
    * This covers sampled/storage/transfer support as well as colour/depth attachment domains. */
   if (!infinigpu_format_supports_image_usage(
          pdev, pImageFormatInfo->format, pImageFormatInfo->tiling,
          combined_usage))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* VK_EXT_image_drm_format_modifier: a modifier-tiling query is meaningful only when its required
    * VkPhysicalDeviceImageDrmFormatModifierInfoEXT names the modifier. We back exactly one — LINEAR —
    * so fail closed for absent metadata as well as any other modifier. Non-modifier tilings pass. */
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      const VkPhysicalDeviceImageDrmFormatModifierInfoEXT *modi =
         vk_find_struct_const(pImageFormatInfo->pNext,
                              PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT);
      if (!infinigpu_drm_modifier_query_supported(
             modi != NULL, modi ? modi->drmFormatModifier : 0,
             DRM_FORMAT_MOD_LINEAR))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   pImageFormatProperties->imageFormatProperties = (VkImageFormatProperties){
      .maxExtent = { INFINIGPU_MAX_IMAGE_DIMENSION_2D,
                     INFINIGPU_MAX_IMAGE_DIMENSION_2D, 1 },
      /* The packed backing and every remoting path represent level 0 only. Keep capability reporting
       * consistent with vkCreateImage rather than promising mip levels whose writes are discarded. */
      .maxMipLevels = INFINIGPU_MAX_IMAGE_MIP_LEVELS,
      /* All guest-to-host image paths carry one packed layer-0 plane: rendering, copies, clears, and
       * sampled TextureDescWire records have no layer selector. Do not advertise array storage that
       * cannot be addressed and whose writes would otherwise fold onto layer 0. */
      .maxArrayLayers = 1,
      /* The SECOND half of the MaxSamples >= 4 gate, and the one that is easy to miss: after zink has
       * checked framebufferColorSampleCounts it re-asks HERE and vetoes on
       * `!(sample_count & image_props.sampleCounts)` (zink_screen.c:1393-1406). Reporting 4x in
       * VkPhysicalDeviceLimits but 1x here leaves desktop GL at 2.1 with no diagnostic anywhere.
       *
       * Mirror the limits exactly rather than blanket-reporting 4x, so the answer stays truthful per
       * usage: multisampling is offered only for an ATTACHMENT (colour or depth/stencil) in OPTIMAL
       * tiling, and not for STORAGE or integer/sampled-only/compressed formats. A SAMPLED usage bit is
       * tolerated because zink adds it to ordinary renderbuffers; actual sampler2DMS reads remain outside
       * the advertised GL profile. LINEAR tiling is excluded because Vulkan has no multisample linear
       * images at all. */
      .sampleCounts = infinigpu_image_sample_counts(pImageFormatInfo->format,
                                                     pImageFormatInfo->tiling,
                                                     combined_usage),
      .maxResourceSize = INFINIGPU_MAX_IMAGE_RESOURCE_SIZE,
   };

   /* External-handle query: when zink (or the WSI) asks whether it can create an image whose memory is
    * shared as a dma-buf, it chains VkPhysicalDeviceExternalImageFormatInfo in and expects the matching
    * VkExternalImageFormatProperties filled with the EXPORTABLE|IMPORTABLE feature bits. We back dma-buf
    * via PRIME on the drm_gem_dma BO (infinigpu_GetMemoryFdKHR), so report both. Leaving this zero is
    * what made zink treat the buffer as non-exportable and refuse to hand the compositor a scanout FD. */
   VkExternalImageFormatProperties *ext_props =
      vk_find_struct(pImageFormatProperties->pNext, EXTERNAL_IMAGE_FORMAT_PROPERTIES);
   if (ext_info && ext_props) {
      VkExternalMemoryFeatureFlags feats = 0;
      VkExternalMemoryHandleTypeFlags handles = 0;
      if (infinigpu_external_memory_handle_types_supported(
             ext_info->handleType,
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)) {
         feats = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                 VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
         handles = ext_info->handleType;
      }
      ext_props->externalMemoryProperties = (VkExternalMemoryProperties){
         .externalMemoryFeatures        = feats,
         .exportFromImportedHandleTypes = handles,
         .compatibleHandleTypes         = handles,
      };
   }
   return VK_SUCCESS;
}

/* The BUFFER half of the query above, and it was a NULL dispatch slot — core Vulkan 1.1, so any app
 * may call it, and we advertise KHR_external_memory / KHR_external_memory_fd /
 * EXT_external_memory_dma_buf, which makes calling it the CORRECT thing for an app to do before it
 * imports or exports a dma-buf. `vulkaninfo --json` does exactly that and died with RIP=0 (while
 * --summary, which never asks, was fine).
 *
 * zink never calls it, which is why it survived a dispatch-slot audit triaged against zink: zink is
 * our main consumer, not our only one. Anything Vulkan running in the guest can reach this.
 *
 * The answer mirrors the image path above deliberately — same two handle types, same feature bits —
 * because it is backed by the same mechanism: PRIME on the drm_gem_dma BO, via
 * infinigpu_GetMemoryFdKHR for export and the ImportMemoryFdInfoKHR branch of AllocateMemory for
 * import (infinigpu_memory.c:74,228). Both types are in truth interchangeable here (each is a PRIME
 * fd through the same code), but compatibleHandleTypes reports only the queried one, matching the
 * image side; an app then simply will not mix them, which costs nothing and cannot mislead.
 *
 * Anything else — OPAQUE_WIN32, HOST_ALLOCATION, and the rest — gets all-zero, which is the spec's
 * way of saying "not supported" and is the honest answer rather than a silent success. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_GetPhysicalDeviceExternalBufferProperties(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceExternalBufferInfo *pExternalBufferInfo,
   VkExternalBufferProperties *pExternalBufferProperties)
{
   const VkExternalMemoryHandleTypeFlagBits ht = pExternalBufferInfo->handleType;
   const VkBufferUsageFlags2CreateInfo *usage2_info = vk_find_struct_const(
      pExternalBufferInfo->pNext, BUFFER_USAGE_FLAGS_2_CREATE_INFO);
   const VkBufferUsageFlags2 effective_usage = usage2_info
      ? usage2_info->usage
      : (VkBufferUsageFlags2)pExternalBufferInfo->usage;
   VkExternalMemoryFeatureFlags feats = 0;
   VkExternalMemoryHandleTypeFlags handles = 0;

   if (infinigpu_buffer_create_mode_supported(
          pExternalBufferInfo->flags, effective_usage,
          INFINIGPU_UNSUPPORTED_BUFFER_CREATE_FLAGS,
          INFINIGPU_UNSUPPORTED_BUFFER_USAGE) &&
       (ht == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT ||
        ht == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)) {
      feats = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
              VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
      handles = ht;
   }

   IGPU_TRACE("GetExternalBufferProperties: handleType=0x%x -> features=0x%x", ht, feats);
   pExternalBufferProperties->externalMemoryProperties = (VkExternalMemoryProperties){
      .externalMemoryFeatures        = feats,
      .exportFromImportedHandleTypes = handles,
      .compatibleHandleTypes         = handles,
   };
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_GetPhysicalDeviceSparseImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
   uint32_t *pPropertyCount,
   VkSparseImageFormatProperties2 *pProperties)
{
   *pPropertyCount = 0;
}
