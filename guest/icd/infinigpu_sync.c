/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * Synchronization + queue submit. The device runs in IMMEDIATE submit mode: a
 * binary CPU sync (infinigpu_sync, adapted from lavapipe's lvp_pipe_sync but
 * WITHOUT any async fence — DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED blocks until the
 * host GPU DMA-write completes, so a submit is fully done the instant the ioctl
 * returns). driver_submit honors waits, forwards each command buffer's recorded
 * draw + deferred copies, then signals every signal sync so WaitForFences returns.
 */

#include "infinigpu_private.h"
#include "infinigpu_forwarded.h"
#include "infinigpu_abi.h"    /* VertexAttrWire / DrawCmdWire — the cmdlist encoder's arrays */
#include "infinigpu_kmd.h"

#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <poll.h>

#include "util/os_time.h"
#include "util/timespec.h"
#include "util/format_srgb.h"
#include "vk_format.h"
#include "vk_log.h"

/* ------------------------------------------------------------------ sync type */

static VkResult
infinigpu_sync_init(UNUSED struct vk_device *vk_device, struct vk_sync *vk_sync,
                    uint64_t initial_value)
{
   struct infinigpu_sync *sync = infinigpu_sync_as(vk_sync);
   mtx_init(&sync->lock, mtx_plain);
   cnd_init(&sync->changed);
   sync->signaled = (initial_value != 0);
   return VK_SUCCESS;
}

static void
infinigpu_sync_finish(UNUSED struct vk_device *vk_device, struct vk_sync *vk_sync)
{
   struct infinigpu_sync *sync = infinigpu_sync_as(vk_sync);
   cnd_destroy(&sync->changed);
   mtx_destroy(&sync->lock);
}

static VkResult
infinigpu_sync_signal(UNUSED struct vk_device *vk_device, struct vk_sync *vk_sync,
                      UNUSED uint64_t value)
{
   struct infinigpu_sync *sync = infinigpu_sync_as(vk_sync);
   mtx_lock(&sync->lock);
   sync->signaled = true;
   cnd_broadcast(&sync->changed);
   mtx_unlock(&sync->lock);
   return VK_SUCCESS;
}

static VkResult
infinigpu_sync_reset(UNUSED struct vk_device *vk_device, struct vk_sync *vk_sync)
{
   struct infinigpu_sync *sync = infinigpu_sync_as(vk_sync);
   mtx_lock(&sync->lock);
   sync->signaled = false;
   cnd_broadcast(&sync->changed);
   mtx_unlock(&sync->lock);
   return VK_SUCCESS;
}

static VkResult
infinigpu_sync_wait(struct vk_device *vk_device, struct vk_sync *vk_sync,
                    UNUSED uint64_t wait_value, enum vk_sync_wait_flags wait_flags,
                    uint64_t abs_timeout_ns)
{
   struct infinigpu_sync *sync = infinigpu_sync_as(vk_sync);

   /* WAIT_ANY is a multi-wait concept; the runtime never passes it to a single
    * sync's wait. */
   assert(!(wait_flags & VK_SYNC_WAIT_ANY));

   mtx_lock(&sync->lock);

   uint64_t now_ns = os_time_get_nano();
   while (!sync->signaled) {
      if (now_ns >= abs_timeout_ns) {
         mtx_unlock(&sync->lock);
         return VK_TIMEOUT;
      }

      int ret;
      if (abs_timeout_ns >= INT64_MAX) {
         ret = cnd_wait(&sync->changed, &sync->lock);
      } else {
         /* C11 threads use CLOCK_REALTIME while our timeouts are CLOCK_MONOTONIC;
          * convert to a relative deadline and re-check now_ns after each wake. */
         uint64_t rel_ns = abs_timeout_ns - now_ns;
         struct timespec now_ts, abs_ts;
         timespec_get(&now_ts, TIME_UTC);
         if (timespec_add_nsec(&abs_ts, &now_ts, rel_ns))
            ret = cnd_wait(&sync->changed, &sync->lock);
         else
            ret = cnd_timedwait(&sync->changed, &sync->lock, &abs_ts);
      }
      if (ret == thrd_error) {
         mtx_unlock(&sync->lock);
         return vk_errorf(vk_device, VK_ERROR_UNKNOWN, "cnd_timedwait failed");
      }
      now_ns = os_time_get_nano();
   }

   mtx_unlock(&sync->lock);
   return VK_SUCCESS;
}

/* ---- exportable SYNC_FD support (VK_KHR_external_semaphore_fd) --------------
 *
 * zink scans out rendered dmabufs to KMS and attaches a per-export SIGNAL
 * semaphore to each (zink_create_exportable_semaphore → vkCreateSemaphore with a
 * VkExportSemaphoreCreateInfo{SYNC_FD} pNext). vk_common_CreateSemaphore only
 * accepts that export-ci if some supported vk_sync_type advertises the SYNC_FD
 * handle type, which (vk_semaphore.c: vk_sync_semaphore_{export,import}_types)
 * requires BOTH export_sync_file AND import_sync_file to be non-NULL. If create
 * returns NULL, zink's submit_queue appends nothing to bs->signal_semaphores yet
 * still reads sem[i++] once per dmabuf export (zink_batch.c) → out-of-bounds read
 * → the compositor SIGSEGVs a few frames into compositing. Providing these two
 * callbacks is what makes create succeed and keeps the two counts aligned.
 *
 * Our submit is IMMEDIATE/synchronous (SUBMIT_FORWARDED blocks until the host GPU
 * write completes — see the file header), so by the time GetSemaphoreFdKHR runs
 * post-submit the sync is already signalled with NO outstanding GPU work. */
static VkResult
infinigpu_sync_export_sync_file(UNUSED struct vk_device *vk_device,
                                UNUSED struct vk_sync *vk_sync, int *sync_file)
{
   /* fd == -1 is the canonical "already-signalled" sync_file: Vulkan explicitly
    * lets vkGetSemaphoreFdKHR return -1 for a SYNC_FD export whose payload has no
    * pending fence, and zink's importer tolerates it (DMA_BUF_IOCTL_IMPORT_SYNC_
    * FILE → EINVAL → treated as success). Honest, not a stub: a synchronous submit
    * genuinely leaves no work to fence. */
   *sync_file = -1;
   return VK_SUCCESS;
}

static VkResult
infinigpu_sync_import_sync_file(struct vk_device *vk_device,
                                struct vk_sync *vk_sync, int sync_file)
{
   /* Contract: after import the sync must signal when the file signals; sync_file
    * == -1 means "signal immediately". We cannot defer a foreign fence into our
    * CPU binary sync, so we resolve it HERE (best-effort, bounded poll) and then
    * mark signalled. Only zink's external-buffer acquire path
    * (zink_screen_export_dmabuf_semaphore) ever imports a real fd; the compositor
    * render→scanout submit only exports. vk_common owns and closes the fd. */
   if (sync_file >= 0) {
      struct pollfd pfd = { .fd = sync_file, .events = POLLIN };
      int r;
      do {
         r = poll(&pfd, 1, 1000 /* ms — bound so a stuck producer can't wedge us */);
      } while (r < 0 && errno == EINTR);
   }
   return infinigpu_sync_signal(vk_device, vk_sync, 0);
}

const struct vk_sync_type infinigpu_sync_type = {
   .size = sizeof(struct infinigpu_sync),
   .features = VK_SYNC_FEATURE_BINARY |
               VK_SYNC_FEATURE_GPU_WAIT |
               /* GPU_MULTI_WAIT is required of the point type by vk_sync_timeline
                * (vk_sync_timeline_type_validate) — the emulated timeline the ICD
                * registers for OpenGL/Zink is built on this binary type. Honest here:
                * queue submit honours all waits via vk_sync_wait_many (any count), and
                * IMMEDIATE synchronous submit means they are already signalled. */
               VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_PENDING,
   .init = infinigpu_sync_init,
   .finish = infinigpu_sync_finish,
   .signal = infinigpu_sync_signal,
   .reset = infinigpu_sync_reset,
   .wait = infinigpu_sync_wait,
   /* SYNC_FD export/import — advertises the SYNC_FD external-semaphore handle
    * type so zink's dmabuf-export signal semaphores create successfully. */
   .export_sync_file = infinigpu_sync_export_sync_file,
   .import_sync_file = infinigpu_sync_import_sync_file,
};

/* ------------------------------------------------------------ queue submit */

/* Execute one deferred image->buffer copy now that the host has DMA-written the
 * image's dumb buffer. Both memories are host-mapped, so this is a CPU blit. */
static void
infinigpu_run_copy(const struct infinigpu_pending_copy *pc)
{
   struct infinigpu_image *img = pc->src;
   struct infinigpu_buffer *buf = pc->dst;

   if (!img || !img->mem || !img->mem->map || !buf || !buf->mem || !buf->mem->map)
      return;

   const uint32_t bpp = vk_format_get_blocksize(img->vk.format);
   const uint32_t rows = pc->image_extent.height;
   const uint32_t w = pc->image_extent.width;
   const uint32_t dst_row_texels = pc->buffer_row_length ? pc->buffer_row_length : w;

   const char *src = (const char *)img->mem->map + img->mem_offset +
                     (uint64_t)pc->image_offset.y * img->row_pitch +
                     (uint64_t)pc->image_offset.x * bpp;
   char *dst = (char *)buf->mem->map + buf->offset + pc->buffer_offset;

   for (uint32_t y = 0; y < rows; y++)
      memcpy(dst + (uint64_t)y * dst_row_texels * bpp,
             src + (uint64_t)y * img->row_pitch, (size_t)w * bpp);
}

/* Execute one deferred buffer->image copy (texture upload) — the mirror of infinigpu_run_copy. Both
 * memories are host-mapped, so this is a CPU blit into the image's LINEAR-packed rows. */
static void
infinigpu_run_upload(const struct infinigpu_pending_upload *pu)
{
   struct infinigpu_buffer *buf = pu->src;
   struct infinigpu_image *img = pu->dst;

   if (!buf || !buf->mem || !buf->mem->map || !img || !img->mem || !img->mem->map)
      return;

   const uint32_t bpp = vk_format_get_blocksize(img->vk.format);
   const uint32_t rows = pu->image_extent.height;
   const uint32_t w = pu->image_extent.width;
   const uint32_t src_row_texels = pu->buffer_row_length ? pu->buffer_row_length : w;

   const char *src = (const char *)buf->mem->map + buf->offset + pu->buffer_offset;
   char *dst = (char *)img->mem->map + img->mem_offset +
               (uint64_t)pu->image_offset.y * img->row_pitch +
               (uint64_t)pu->image_offset.x * bpp;

   for (uint32_t y = 0; y < rows; y++)
      memcpy(dst + (uint64_t)y * img->row_pitch,
             src + (uint64_t)y * src_row_texels * bpp, (size_t)w * bpp);
}

/* Execute one deferred image->image copy (vkCmdCopyImage2) — a CPU blit between two LINEAR images'
 * host-mapped rows. Same bytes-per-pixel only; honours per-region src/dst offsets + extent. Run AFTER
 * the draw so the source image's host DMA-writeback is already in its guest memory. */
static void
infinigpu_run_image_copy(const struct infinigpu_pending_image_copy *pc)
{
   struct infinigpu_image *src = pc->src, *dst = pc->dst;
   if (!src || !src->mem || !src->mem->map || !dst || !dst->mem || !dst->mem->map)
      return;
   const uint32_t sbpp = vk_format_get_blocksize(src->vk.format);
   const uint32_t dbpp = vk_format_get_blocksize(dst->vk.format);
   if (sbpp == 0u || sbpp != dbpp || src->row_pitch == 0u || dst->row_pitch == 0u)
      return;
   const uint32_t w = pc->extent.width;
   const uint32_t rows = pc->extent.height;
   const char *s = (const char *)src->mem->map + src->mem_offset +
                   (uint64_t)pc->src_offset.y * src->row_pitch + (uint64_t)pc->src_offset.x * sbpp;
   char *d = (char *)dst->mem->map + dst->mem_offset +
             (uint64_t)pc->dst_offset.y * dst->row_pitch + (uint64_t)pc->dst_offset.x * dbpp;
   for (uint32_t y = 0; y < rows; y++)
      memcpy(d + (uint64_t)y * dst->row_pitch, s + (uint64_t)y * src->row_pitch, (size_t)w * sbpp);
}

/* Pack a float clear colour to a 4-byte RGBA/BGRA UNORM/SRGB texel (the formats zink uses for FBO
 * and swapchain colour). Vulkan specifies a clear value in linear space, so apply the sRGB transfer
 * for _SRGB formats (alpha stays linear). Returns false for any format we don't pack. */
static bool
infinigpu_pack_clear_rgba8(VkFormat fmt, const float f[4], uint8_t out[4])
{
   bool bgra, srgb;
   switch (fmt) {
   case VK_FORMAT_R8G8B8A8_UNORM: bgra = false; srgb = false; break;
   case VK_FORMAT_R8G8B8A8_SRGB:  bgra = false; srgb = true;  break;
   case VK_FORMAT_B8G8R8A8_UNORM: bgra = true;  srgb = false; break;
   case VK_FORMAT_B8G8R8A8_SRGB:  bgra = true;  srgb = true;  break;
   default: return false;
   }
   uint8_t c[4];
   for (int i = 0; i < 4; i++) {
      float v = f[i] < 0.0f ? 0.0f : (f[i] > 1.0f ? 1.0f : f[i]);
      if (srgb && i < 3)
         c[i] = util_format_linear_float_to_srgb_8unorm(v);
      else
         c[i] = (uint8_t)(v * 255.0f + 0.5f);
   }
   if (bgra) { out[0] = c[2]; out[1] = c[1]; out[2] = c[0]; out[3] = c[3]; }
   else      { out[0] = c[0]; out[1] = c[1]; out[2] = c[2]; out[3] = c[3]; }
   return true;
}

/* Apply a render-pass LOAD_OP_CLEAR to the colour attachment when a command buffer clears but records
 * NO draw (e.g. glClear followed by glReadPixels). The forwarded-draw path folds the clear into the
 * host render (bg[]), but a draw-less command buffer skips the ioctl entirely (see the comment in
 * infinigpu_replay_cmd_buffer) — so without this the image keeps its stale/zero contents and the
 * deferred image->buffer readback returns zeros. The attachment is a host-mapped, host-coherent dumb
 * buffer, so realise the clear as a CPU fill of the packed clear colour over the render area — no GPU
 * round-trip, and equivalent to a hardware clear for a synchronous single-submit driver. */
static void
infinigpu_run_clear(struct infinigpu_image *img, const VkClearColorValue *col,
                    const VkRect2D *area)
{
   if (!img || !img->mem || !img->mem->map)
      return;
   if (vk_format_get_blocksize(img->vk.format) != 4)
      return;   /* colour clear only — depth/stencil + non-32bpp are out of the readback path's scope */
   uint8_t px[4];
   if (!infinigpu_pack_clear_rgba8(img->vk.format, col->float32, px))
      return;

   /* Clamp the render area to the image. A zero-sized area (never set) means the whole image. */
   uint32_t x0 = area ? (uint32_t)area->offset.x : 0;
   uint32_t y0 = area ? (uint32_t)area->offset.y : 0;
   uint32_t w = (area && area->extent.width)  ? area->extent.width  : img->vk.extent.width;
   uint32_t h = (area && area->extent.height) ? area->extent.height : img->vk.extent.height;
   if (x0 >= img->vk.extent.width || y0 >= img->vk.extent.height)
      return;
   if (x0 + w > img->vk.extent.width)  w = img->vk.extent.width - x0;
   if (y0 + h > img->vk.extent.height) h = img->vk.extent.height - y0;

   char *base = (char *)img->mem->map + img->mem_offset;
   for (uint32_t y = 0; y < h; y++) {
      char *row = base + (uint64_t)(y0 + y) * img->row_pitch + (uint64_t)x0 * 4;
      for (uint32_t x = 0; x < w; x++)
         memcpy(row + (uint64_t)x * 4, px, 4);
   }
}

/* VkPrimitiveTopology -> the wire's vk_topology tag. Every topology the wire can name is mapped
 * explicitly; anything else degrades to TRIANGLE_LIST (the host does the same) rather than failing the
 * frame. Folding FAN into LIST used to be silent data loss: Clutter/Cogl draws every GNOME Shell
 * rectangle as a 4-vertex fan, so a full-screen background quad replayed as ONE triangle and the
 * desktop rendered as half a screen split along its diagonal (item-6). */
static uint32_t
infinigpu_wire_topology(VkPrimitiveTopology t)
{
   switch (t) {
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: return INFINIGPU_VK_TOPOLOGY_TRIANGLE_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:   return INFINIGPU_VK_TOPOLOGY_TRIANGLE_FAN;
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:     return INFINIGPU_VK_TOPOLOGY_POINT_LIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:      return INFINIGPU_VK_TOPOLOGY_LINE_LIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:     return INFINIGPU_VK_TOPOLOGY_LINE_STRIP;
   default:                                   return INFINIGPU_VK_TOPOLOGY_TRIANGLE_LIST;
   }
}

/* Forward an encoded draw payload to the host so the A5000 renders it into `img`'s pixels.
 *
 * The SUBMIT_FORWARDED uAPI DMA-writes the rendered RGBA8 to the target BO's BASE (the KMD patches
 * scanout_addr = the gem's dma_addr; there is NO sub-BO offset field). But zink sub-allocates: it
 * binds a colour image at img->mem_offset INSIDE a shared VkDeviceMemory whose base holds OTHER
 * resources. Rendering to the base would (a) land the pixels where the image ISN'T — the readback
 * then reads base+mem_offset and sees all zeros (the observed "black render"), and (b) clobber the
 * neighbour resource sitting at offset 0. So when the image is sub-allocated, render into a PRIVATE
 * scratch BO (offset 0) and CPU-blit the tightly-packed result into the image's real, row_pitch-
 * strided rows. A dedicated allocation (mem_offset == 0) keeps the direct, zero-copy path — and is
 * exactly the case the coherency regression test exercises, so that path is unchanged.
 *
 * TODO(perf): add a bo_offset field to drm_infinigpu_submit_forwarded so the KMD can patch
 * scanout_addr = dma_addr + mem_offset and the host writes straight to base+mem_offset — dropping the
 * scratch BO + per-draw blit. That is a uAPI+KMD change (needs a guest module reload/reboot). */
static VkResult
infinigpu_forward_to_image(struct infinigpu_device *dev, struct infinigpu_image *img,
                           uint32_t width, uint32_t height, const uint8_t *payload, uint32_t n)
{
   const int drm_fd = dev->physical_device->drm_fd;

   if (img->mem_offset == 0) {
      const int ret = infinigpu_submit_forwarded(drm_fd, img->mem->gem_handle, width, height,
                                                 payload, n);
      if (ret != 0) {
         IGPU_TRACE("SUBMIT_FORWARDED failed: errno=%d payload=%uB %ux%u gem=%u", ret, n, width,
                    height, img->mem->gem_handle);
         return vk_errorf(dev, VK_ERROR_DEVICE_LOST, "SUBMIT_FORWARDED failed (%d)", ret);
      }
      return VK_SUCCESS;
   }

   const uint64_t fb_bytes = (uint64_t)width * height * 4u;
   uint32_t sh = 0;
   uint64_t ssz = 0;
   if (infinigpu_dumb_alloc(drm_fd, fb_bytes, &sh, &ssz) != 0)
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY, "scratch render BO alloc failed");
   void *smap = infinigpu_dumb_map(drm_fd, sh, ssz);

   IGPU_TRACE("forward: scratch gem=%u (image gem=%u off=%llu) %ux%u", sh, img->mem->gem_handle,
              (unsigned long long)img->mem_offset, width, height);
   const int ret = infinigpu_submit_forwarded(drm_fd, sh, width, height, payload, n);
   if (ret == 0 && smap) {
      const char *src = (const char *)smap;                 /* tightly packed: width*4 per row */
      char *dst = (char *)img->mem->map + img->mem_offset;  /* image: row_pitch per row */
      const size_t rb = (size_t)width * 4u;
      for (uint32_t y = 0; y < height; y++)
         memcpy(dst + (uint64_t)y * img->row_pitch, src + (uint64_t)y * rb, rb);
   }
   if (smap)
      infinigpu_dumb_unmap(smap, ssz);
   infinigpu_gem_close(drm_fd, sh);

   if (ret != 0)
      return vk_errorf(dev, VK_ERROR_DEVICE_LOST, "SUBMIT_FORWARDED failed (%d)", ret);
   return VK_SUCCESS;
}

/* Byte size of one vertex-attribute element for a wire vk_vformat — the gather uses it to repack each
 * attribute tightly. Unknown maps to the widest (16 B) to match the host's fail-safe format mapping. */
static uint32_t
infinigpu_vformat_size(uint32_t fmt)
{
   switch (fmt) {
   case INFINIGPU_VFORMAT_R32_SFLOAT:          return 4;
   case INFINIGPU_VFORMAT_R32G32_SFLOAT:       return 8;
   case INFINIGPU_VFORMAT_R32G32B32_SFLOAT:    return 12;
   case INFINIGPU_VFORMAT_R32G32B32A32_SFLOAT: return 16;
   case INFINIGPU_VFORMAT_R8G8B8A8_UNORM:      return 4;
   case INFINIGPU_VFORMAT_R32_UINT:            return 4;
   default:                                    return 16;
   }
}

/* Map a guest texture's VkFormat → wire tex_format tag (ABI 0.16). Returns INFINIGPU_TEX_FORMAT_
 * UNSUPPORTED for a format the wire can't carry yet, so the caller forwards a placeholder rather than
 * mis-tagging the pixels. Mirrors infinigpu-replay's map_tex_format + the Rust tex_format module. */
static uint32_t
infinigpu_vkformat_to_tex_format(VkFormat f)
{
   switch (f) {
   case VK_FORMAT_R8G8B8A8_UNORM:       return INFINIGPU_TEX_FORMAT_RGBA8_UNORM;
   case VK_FORMAT_R8G8B8A8_SRGB:        return INFINIGPU_TEX_FORMAT_R8G8B8A8_SRGB;
   case VK_FORMAT_R8_UNORM:             return INFINIGPU_TEX_FORMAT_R8_UNORM;
   case VK_FORMAT_R8G8_UNORM:           return INFINIGPU_TEX_FORMAT_R8G8_UNORM;
   case VK_FORMAT_R16_SFLOAT:           return INFINIGPU_TEX_FORMAT_R16_SFLOAT;
   case VK_FORMAT_R16G16_SFLOAT:        return INFINIGPU_TEX_FORMAT_R16G16_SFLOAT;
   case VK_FORMAT_R16G16B16A16_SFLOAT:  return INFINIGPU_TEX_FORMAT_R16G16B16A16_SFLOAT;
   case VK_FORMAT_R32_SFLOAT:           return INFINIGPU_TEX_FORMAT_R32_SFLOAT;
   case VK_FORMAT_R32G32_SFLOAT:        return INFINIGPU_TEX_FORMAT_R32G32_SFLOAT;
   case VK_FORMAT_R32G32B32A32_SFLOAT:  return INFINIGPU_TEX_FORMAT_R32G32B32A32_SFLOAT;
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32:  return INFINIGPU_TEX_FORMAT_B10G11R11_UFLOAT;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return INFINIGPU_TEX_FORMAT_A2B10G10R10_UNORM;
   case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:   return INFINIGPU_TEX_FORMAT_E5B9G9R9_UFLOAT;
   case VK_FORMAT_R8G8B8A8_SNORM:           return INFINIGPU_TEX_FORMAT_R8G8B8A8_SNORM;
   case VK_FORMAT_B8G8R8A8_UNORM:           return INFINIGPU_TEX_FORMAT_B8G8R8A8_UNORM;
   case VK_FORMAT_B8G8R8A8_SRGB:            return INFINIGPU_TEX_FORMAT_B8G8R8A8_SRGB;
   default:                             return INFINIGPU_TEX_FORMAT_UNSUPPORTED;
   }
}

/* Render-target format tag for a forwarded submit's VulkanWorkload.color_format (ABI 0.16). Like the
 * texture mapper, but an unsupported format — notably the BGRA8/RGBA8 window scanout, which the host's
 * default path handles — maps to RGBA8_UNORM(0). So ONLY a genuine non-RGBA8 off-screen FBO target
 * (fp16/RG/…) sets a non-zero tag and takes the host's format-aware render path; everything else stays
 * on the untouched RGBA8 scanout/zero-copy path.
 *
 * BGRA8 (which Cogl uses for the window scanout and most FBOs) reports its REAL tag, not RGBA8: the
 * host's cached present renders the colour attachment in whatever 4-byte order this tag names, so the
 * readback bytes land in the guest's buffer already correct-way-round. Folding BGRA8 to RGBA8 instead
 * — as this did while the tag was UNSUPPORTED — swaps R and B in every scanned-out pixel, which is why
 * the desktop first came up with Ubuntu orange (#e95420) rendered as blue (#2054e9). */
static uint32_t
infinigpu_render_target_format(VkFormat f)
{
   uint32_t tag = infinigpu_vkformat_to_tex_format(f);
   return tag == INFINIGPU_TEX_FORMAT_UNSUPPORTED ? INFINIGPU_TEX_FORMAT_RGBA8_UNORM : tag;
}

/* Phase-2b/2c: forward a real mesh (bound vertex/index buffers + multi-draw) via the command-list
 * encoder. The bound pipeline captured a non-zero vertex stride, so the app reads a vertex buffer;
 * we GATHER every attribute (across all bindings zink split them into) into one interleaved buffer,
 * build the attr/draw wire arrays, and encode — plus a bound descriptor set's sampled texture (Phase-2c). */
static VkResult
infinigpu_replay_cmdlist(struct infinigpu_device *dev, struct infinigpu_cmd_buffer *cmd,
                         struct infinigpu_pipeline *p,
                         const struct infinigpu_pipeline_stage *vs,
                         const struct infinigpu_pipeline_stage *fs,
                         struct infinigpu_image *img)
{
   const uint32_t width = img->vk.extent.width;
   const uint32_t height = img->vk.extent.height;
   float bg[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
   if (cmd->has_clear)
      for (int c = 0; c < 4; c++)
         bg[c] = cmd->clear_value.float32[c];

   const uint32_t topo = infinigpu_wire_topology(p->topology);

   /* Vertex source: a MESH binds vertex buffer(s); a BUFFERLESS draw (attr_count==0, e.g. vkcube pulling
    * vertices from a UBO by gl_VertexIndex) binds none — vdata=NULL, vlen=0, and the shader reads the
    * forwarded UBO/SSBO captured below. The host's replay builds an empty vertex-input for stride==0.
    *
    * GATHER: zink maps each GL attribute to its own Vulkan binding (position→binding 0, colour→binding
    * 1, …), so we cannot forward "binding 0" and call it done — every other attribute would read zero.
    * Instead we repack ALL attributes from their source bindings/buffers into one tightly-interleaved
    * buffer with a synthesized layout the existing single-binding host replays unchanged. `packed_off[a]`
    * is attribute a's offset in the packed vertex; `packed_stride` is the packed vertex size. We gather
    * the most whole vertices EVERY referenced binding can supply (mirrors the old whole-buffer capture, so
    * any firstVertex / index / vertexOffset the draws use stays in range). A binding with no bound buffer
    * or a zero stride contributes a ZEROED attribute rather than failing the whole draw. */
   struct infinigpu_buffer *vb = cmd->vbuf;
   IGPU_TRACE("cmdlist: stride=%u vbuf=%p map=%p total=%llu voff=%llu attrs=%u vs=%uB fs=%uB draws=%u",
              p->vertex_stride, (void *)vb, vb ? vb->map : NULL,
              vb ? (unsigned long long)vb->total_size : 0ull,
              (unsigned long long)cmd->vbuf_offset, p->attr_count,
              vs->spirv_size, fs->spirv_size, cmd->draw_count);
   const uint8_t *vdata = NULL;
   uint32_t vlen = 0;
   uint32_t packed_stride = 0;
   uint8_t *packed = NULL;
   struct VertexAttrWire attrs[INFINIGPU_MAX_ATTRS];
   if (p->attr_count > 0) {
      uint32_t packed_off[INFINIGPU_MAX_ATTRS];
      uint32_t asize[INFINIGPU_MAX_ATTRS];
      for (uint32_t a = 0; a < p->attr_count; a++) {
         asize[a] = infinigpu_vformat_size(p->attrs[a].format);
         packed_off[a] = packed_stride;
         packed_stride += (asize[a] + 3u) & ~3u;   /* keep each attribute 4-aligned */
      }
      /* How many whole vertices each attribute can supply. The last vertex needs only
       * `offset + attr.offset + size` bytes, NOT a trailing full stride — a tightly-packed buffer ends
       * exactly at the last attribute's final byte, so counting whole strides would drop that vertex
       * (e.g. a colour binding at bind-offset 8, stride 20 in a 60 B buffer holds 3 vec3s, not 2).
       * An attribute whose binding is unbound/too small doesn't bound the count — it is zero-filled. */
      uint32_t max_vert = UINT32_MAX;
      bool any_valid = false;
      for (uint32_t a = 0; a < p->attr_count; a++) {
         uint32_t b = p->attrs[a].binding;
         struct infinigpu_buffer *bb = cmd->vbufs[b];
         uint32_t bstride = cmd->vbuf_strides[b] ? cmd->vbuf_strides[b] : p->binding_stride[b];
         if (!bb || !bb->map || bstride == 0)
            continue;
         uint64_t first_byte = (uint64_t)cmd->vbuf_offsets[b] + p->attrs[a].offset;
         if (first_byte + asize[a] > bb->total_size)
            continue;   /* not even one vertex of this attribute fits — zero-fill it */
         uint32_t vc = (uint32_t)((bb->total_size - first_byte - asize[a]) / bstride) + 1u;
         if (vc < max_vert)
            max_vert = vc;
         any_valid = true;
      }
      if (!any_valid || max_vert == 0)
         return vk_errorf(dev, VK_ERROR_UNKNOWN, "cmdlist draw without a valid vertex buffer");
      size_t total = (size_t)max_vert * packed_stride;
      packed = malloc(total ? total : 1);
      if (!packed)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      memset(packed, 0, total);   /* unbound / clamped attributes read as zero (fail-safe, never garbage) */
      for (uint32_t a = 0; a < p->attr_count; a++) {
         attrs[a].location = p->attrs[a].location;
         attrs[a].format = p->attrs[a].format;
         attrs[a].offset = packed_off[a];
         uint32_t b = p->attrs[a].binding;
         struct infinigpu_buffer *bb = cmd->vbufs[b];
         uint32_t bstride = cmd->vbuf_strides[b] ? cmd->vbuf_strides[b] : p->binding_stride[b];
         /* Traced BEFORE the zero-fill guard, so the journal shows the attributes that were left at
          * zero (buf=(nil) or bstride=0) as well as the ones that gathered — that is what settles "are
          * the texture coordinates actually zero?" without a screen. */
         IGPU_TRACE("attr%u loc=%u fmt=%u bind=%u buf=%p bstride=%u srcoff=%u size=%u packed_off=%u",
                    a, p->attrs[a].location, p->attrs[a].format, b, (void *)bb, bstride,
                    p->attrs[a].offset, asize[a], packed_off[a]);
         if (!bb || !bb->map || bstride == 0)
            continue;   /* attribute left zeroed */
         const uint8_t *base = (const uint8_t *)bb->map + cmd->vbuf_offsets[b];
         const uint8_t *bend = (const uint8_t *)bb->map + bb->total_size;
         for (uint32_t v = 0; v < max_vert; v++) {
            const uint8_t *src = base + (uint64_t)v * bstride + p->attrs[a].offset;
            if (src + asize[a] > bend)
               continue;   /* clamp: never read past the source buffer */
            memcpy(packed + (size_t)v * packed_stride + packed_off[a], src, asize[a]);
         }
      }
      vdata = packed;
      vlen = (uint32_t)total;
   }

   /* Index buffer: forwarded only if a draw is indexed (the host treats index presence as global,
    * so a command buffer must not mix indexed and non-indexed draws — content rarely does). */
   bool any_indexed = false;
   for (uint32_t i = 0; i < cmd->draw_count; i++)
      if (cmd->draws[i].indexed) {
         any_indexed = true;
         break;
      }
   const uint8_t *idata = NULL;
   uint32_t ilen = 0;
   if (any_indexed) {
      struct infinigpu_buffer *ib = cmd->ibuf;
      if (!ib || !ib->map || cmd->ibuf_offset >= ib->total_size) {
         free(packed);
         return vk_errorf(dev, VK_ERROR_UNKNOWN, "indexed draw without a valid index buffer");
      }
      uint32_t istride = (cmd->index_type == INFINIGPU_INDEX_TYPE_U32) ? 4u : 2u;
      idata = (const uint8_t *)ib->map + cmd->ibuf_offset;
      uint64_t iavail = ib->total_size - cmd->ibuf_offset;
      ilen = (uint32_t)((iavail / istride) * istride);
   }

   /* Wire arrays: `attrs` was synthesized by the gather above (packed layout); draws from the recorded list. */
   struct DrawCmdWire *draws = malloc(sizeof(*draws) * cmd->draw_count);
   if (!draws) {
      free(packed);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   for (uint32_t i = 0; i < cmd->draw_count; i++) {
      draws[i].count = cmd->draws[i].count;
      draws[i].instance_count = cmd->draws[i].instance_count;
      draws[i].first = cmd->draws[i].first;
      draws[i].vertex_offset = cmd->draws[i].vertex_offset;
      draws[i].vp_x = cmd->draws[i].viewport[0];
      draws[i].vp_y = cmd->draws[i].viewport[1];
      draws[i].vp_w = cmd->draws[i].viewport[2];
      draws[i].vp_h = cmd->draws[i].viewport[3];
      /* ABI 0.17 per-draw clip rect. Width 0 ⇒ no scissor (host uses the full render target), the same
       * convention vp_w already carries, so a draw recorded without a CmdSetScissor is unchanged. The
       * extents were clamped to int32 at record time; the offsets are signed by Vulkan definition. */
      draws[i].sc_x = cmd->draws[i].scissor[0];
      draws[i].sc_y = cmd->draws[i].scissor[1];
      draws[i].sc_w = (uint32_t)cmd->draws[i].scissor[2];
      draws[i].sc_h = (uint32_t)cmd->draws[i].scissor[3];
   }

   /* One line per occupied descriptor-set slot. This is how a human confirms from the journal alone that
    * BOTH of zink's sets reached the submit — the push set (set 0, carrying the MVP uniform block) and
    * the sampler set (set 2, carrying the combined image samplers) — instead of one having silently
    * overwritten the other on the way in. */
   for (uint32_t s = 0; s < INFINIGPU_MAX_BOUND_SETS; s++) {
      const struct infinigpu_descriptor_set *sds = cmd->bound_desc_sets[s];
      if (sds)
         IGPU_TRACE("cmdlist sets: [%u] tex=%u ubo=%u ssbo=%d", s, sds->texture_count,
                    sds->ubo_count, sds->ssbo_buffer ? 1 : 0);
   }

   /* Phase-2c multi-texture: forward the sampled images bound across EVERY bound descriptor set. A
    * single-set gather forwarded nothing at all for zink's textured draws — it declares its combined
    * image samplers in set 2 while the uniform block lives in the push set 0 (item-6 black desktop).
    *
    * The slots come from the segment's SNAPSHOT (cmd->desc_snap, resolved when the segment opened),
    * never from cmd->bound_desc_sets. Walking the live sets here read them long after the draws were
    * recorded, and zink recycles set objects between record and submit — so a segment could gather a
    * LATER draw's textures. That is the item-6 wallpaper defect: a full-screen quad reported
    * `tex0 set=2 bind=128 mode=2 512x512`, the icon atlas, and rendered one magnified icon.
    *
    * ORDERING IS THE ENTIRE CONTRACT. The wire carries no per-texture (set, binding), so the host
    * reflects the forwarded SPIR-V and maps forwarded texture i onto the i-th sampler the shader
    * declares, sorted by (set, binding). The snapshot is already in that order (see
    * infinigpu_capture_bindings): the index pairing is the only thing keeping the two sides in sync,
    * so BOTH must sort the same way. `tex_binding` still carries the first texture's binding for hosts
    * predating the reflection (they derived every binding from base + 2i); a reflecting host ignores it.
    *
    * Consequently EVERY gathered slot is forwarded, including one with no usable image: a NULL /
    * unmapped / non-tightly-packed image becomes a 1×1 white placeholder at ITS index rather than being
    * skipped, because skipping it would shift every later texture onto the wrong reflected sampler (a
    * silent colour scramble). The shader samples a benign default there, never someone else's texture.
    * More bound textures than the wire array holds ⇒ the tail is DROPPED, never written out of bounds.
    * `texpix` is malloc'd + freed. */
   struct TextureDescWire texs[INFINIGPU_MAX_SET_TEXTURES];
   uint8_t *texpix = NULL;
   uint32_t texpix_len = 0;
   uint32_t tex_count = 0;
   uint32_t tex_binding = 0;
   {
      const struct infinigpu_bound_texture *bt = cmd->desc_snap.textures;
      const uint32_t n = cmd->desc_snap.texture_count;
      if (n > 0) {
         /* ABI 0.16: forward a texture in its OWN format (float / RG / single-channel unlock the GLES3
          * sampled families), not only RGBA8. `fwd` iff the image is mapped, its VkFormat maps to a wire
          * tex_format tag, and it is tightly packed for that format's bytes-per-pixel; else a 1×1 RGBA8
          * white placeholder.
          *
          * ABI 0.14 texture-by-reference: a `fwd` texture backed by a real GEM buffer is registered ONCE
          * as a host blob (cached on the image) and forwarded by res_id — it contributes ZERO bytes to
          * texpix. This is what lets a compositor forward its window textures: an 8 MiB texture blows the
          * kernel's 1 MiB contiguous-DMA payload cap if inlined. Decide the mode per texture FIRST so the
          * size loop and the fill loop agree; fall back to inline on any registration failure. */
         const int drm_fd = dev->physical_device->drm_fd;
         struct infinigpu_image *timg[INFINIGPU_MAX_SET_TEXTURES];   /* NULL ⇒ image-less slot */
         uint32_t tfmt[INFINIGPU_MAX_SET_TEXTURES];                  /* wire tex_format tag */
         uint8_t mode[INFINIGPU_MAX_SET_TEXTURES];   /* 0 placeholder (4 B), 1 inline (w*h*bpp), 2 by-resid (0 B) */
         uint32_t rid[INFINIGPU_MAX_SET_TEXTURES];
         for (uint32_t i = 0; i < n; i++) {
            /* A slot with no image is legal — the set was half-written while zink rebuilt it when the
             * segment was captured. It degrades to the placeholder rather than dereferencing NULL. */
            struct infinigpu_image *ti = bt[i].image;
            uint32_t tag = ti ? infinigpu_vkformat_to_tex_format(ti->vk.format)
                              : INFINIGPU_TEX_FORMAT_UNSUPPORTED;
            uint32_t bpp = ti ? vk_format_get_blocksize(ti->vk.format) : 0u;
            bool fwd = ti && ti->mem && ti->mem->map && tag != INFINIGPU_TEX_FORMAT_UNSUPPORTED &&
                       bpp != 0u && ti->row_pitch == ti->vk.extent.width * bpp;
            timg[i] = ti;
            tfmt[i] = tag;
            mode[i] = fwd ? 1 : 0;
            rid[i] = 0;
            /* Register the texture's backing sub-region [mem_offset, +w*h*bpp) as a host blob (once),
             * unless it's SMOKE malloc memory (gem_handle 0) or an out-of-u32 bind offset. */
            if (fwd && drm_fd >= 0 && ti->mem->gem_handle != 0 && ti->mem_offset <= 0xffffffffull) {
               if (ti->res_id == 0) {
                  uint32_t bytes = ti->vk.extent.width * ti->vk.extent.height * bpp;
                  uint32_t got = 0;
                  if (infinigpu_register_blob(drm_fd, ti->mem->gem_handle,
                                              (uint32_t)ti->mem_offset, bytes, &got) == 0)
                     ti->res_id = got;
               }
               if (ti->res_id != 0) {
                  mode[i] = 2;
                  rid[i] = ti->res_id;
               }
            }
         }
         size_t total = 0;
         for (uint32_t i = 0; i < n; i++) {
            if (mode[i] == 1) {
               uint32_t bpp = vk_format_get_blocksize(timg[i]->vk.format);
               total += (size_t)timg[i]->vk.extent.width * timg[i]->vk.extent.height * bpp;
            } else if (mode[i] == 0) {
               total += 4u;   /* the 1×1 RGBA8 placeholder */
            }
         }
         texpix = malloc(total ? total : 1);
         if (texpix) {
            size_t off = 0;
            for (uint32_t i = 0; i < n; i++) {
               struct infinigpu_image *ti = timg[i];   /* NULL only in the placeholder branch */
               uint32_t tag = tfmt[i];
               if (mode[i] == 2) {
                  /* By-reference: no inline pixels — data_len carries the res_id, PIXELS_BY_RESID set. */
                  texs[i].width = ti->vk.extent.width;
                  texs[i].height = ti->vk.extent.height;
                  texs[i].data_len = rid[i];
                  texs[i].format = tag;
                  texs[i].sampler_flags = INFINIGPU_SAMPLER_PIXELS_BY_RESID;
               } else if (mode[i] == 1) {
                  uint32_t bpp = vk_format_get_blocksize(ti->vk.format);
                  uint32_t tw = ti->vk.extent.width;
                  uint32_t th = ti->vk.extent.height;
                  uint32_t bytes = tw * th * bpp;
                  memcpy(texpix + off, (const uint8_t *)ti->mem->map + ti->mem_offset, bytes);
                  off += bytes;
                  texs[i].width = tw;
                  texs[i].height = th;
                  texs[i].data_len = bytes;
                  texs[i].format = tag;
                  texs[i].sampler_flags = 0;
               } else {
                  /* 1×1 opaque-white RGBA8 placeholder — keeps this binding present in the host layout so
                   * an unsupported/non-tightly-packed map degrades to a default rather than mis-binding a
                   * later texture. */
                  texpix[off] = texpix[off + 1] = texpix[off + 2] = texpix[off + 3] = 255;
                  off += 4;
                  texs[i].width = 1;
                  texs[i].height = 1;
                  texs[i].data_len = 4;
                  texs[i].format = INFINIGPU_TEX_FORMAT_RGBA8_UNORM;
                  texs[i].sampler_flags = 0;
               }
               struct infinigpu_sampler *smp = bt[i].sampler;
               if (smp) {
                  if (smp->linear)
                     texs[i].sampler_flags |= INFINIGPU_SAMPLER_LINEAR;
                  if (smp->repeat)
                     texs[i].sampler_flags |= INFINIGPU_SAMPLER_REPEAT;
                  if (smp->clamp_to_border) {
                     texs[i].sampler_flags |= INFINIGPU_SAMPLER_CLAMP_TO_BORDER;
                     texs[i].sampler_flags |=
                        (smp->border & INFINIGPU_SAMPLER_BORDER_MASK)
                        << INFINIGPU_SAMPLER_BORDER_SHIFT;
                  }
               }
               /* The (set, binding) the host must reflect this array index back onto — the pairing that
                * keeps the two sides in sync, so it has to be readable from the journal. */
               IGPU_TRACE("tex%u set=%u bind=%u mode=%u %ux%u fmt=%u flags=0x%x", i, bt[i].set,
                          bt[i].binding, mode[i], texs[i].width, texs[i].height, texs[i].format,
                          texs[i].sampler_flags);
            }
            texpix_len = (uint32_t)total;
            tex_count = n;
            tex_binding = bt[0].binding;
         }
      }
   }

   /* Phase-2c multi-UBO (ABI 0.14): forward EVERY uniform buffer bound in EVERY bound set, each with its
    * own binding, so the host binds an MVP@0 for the VS AND a colour@4 for the FS — zink's fixed-function
    * path binds >=2 and dropping any collapses gl_Position. buf->map already includes the
    * BindBufferMemory bind offset, so add ONLY the write offset (never double-count). Like the textures,
    * the slots come from the segment's snapshot, already flattened in (set index, slot) order; the wire
    * has no set index, so two sets that bind a uniform block at the SAME binding number still collide on
    * the host — that needs a wire change and is out of scope here. The snapshot is capped at
    * INFINIGPU_MAX_SET_UBOS, so an overflowing bind drops the tail exactly as before. */
   struct ForwardedUbo ubos[INFINIGPU_MAX_SET_UBOS];
   uint32_t ubo_count = 0;
   size_t ubo_total_bytes = 0;
   for (uint32_t i = 0; i < cmd->desc_snap.ubo_count; i++) {
      const struct infinigpu_desc_ubo *du = &cmd->desc_snap.ubos[i];
      if (!du->buffer || !du->buffer->map || du->offset >= du->buffer->total_size)
         continue;
      /* Clamp the range to the bytes actually mapped past the write offset (a non-conformant app can
       * bind an explicit range that overruns the buffer → an OOB read of the guest's own memory).
       * VK_WHOLE_SIZE is already exactly the available bytes. */
      uint64_t uavail = du->buffer->total_size - du->offset;
      uint64_t range = (du->range == VK_WHOLE_SIZE) ? uavail : du->range;
      if (range > uavail)
         range = uavail;
      if (range == 0 || range > 65536)
         continue;
      ubos[ubo_count].data = (const uint8_t *)du->buffer->map + du->offset;
      ubos[ubo_count].len = (uint32_t)range;
      ubos[ubo_count].binding = du->binding;
      ubo_count++;
      ubo_total_bytes += 8u + (size_t)range;  /* wire record = [binding u32][len u32] + bytes */
   }

   /* Phase-2c storage buffer (SSBO): identical to the UBO capture but STORAGE_BUFFER and a far larger
    * cap (matches host MAX_SSBO_BYTES = 16 MiB; maxStorageBufferRange is >= 128 MiB). Read-only — the
    * host never writes it back. Same OOB-read clamp as the UBO (an app's explicit range may overrun).
    * The wire carries exactly ONE storage buffer; the snapshot already picked the first bound set that
    * had one, so a second one bound in a later set is dropped rather than silently replacing it. */
   const uint8_t *ssbo = NULL;
   uint32_t ssbo_len = 0;
   uint32_t ssbo_binding = 0;
   {
      const struct infinigpu_desc_snapshot *snap = &cmd->desc_snap;
      if (snap->ssbo_buffer && snap->ssbo_buffer->map &&
          snap->ssbo_offset < snap->ssbo_buffer->total_size) {
         uint64_t savail = snap->ssbo_buffer->total_size - snap->ssbo_offset;
         uint64_t range = (snap->ssbo_range == VK_WHOLE_SIZE) ? savail : snap->ssbo_range;
         if (range > savail)
            range = savail;
         if (range > 0 && range <= (16u * 1024u * 1024u)) {
            ssbo = (const uint8_t *)snap->ssbo_buffer->map + snap->ssbo_offset;
            ssbo_len = (uint32_t)range;
            ssbo_binding = snap->ssbo_binding;
         }
      }
   }

   const size_t cap = 256 + vs->spirv_size + fs->spirv_size +
                      strlen(vs->entrypoint) + 1 + strlen(fs->entrypoint) + 1 +
                      (size_t)p->attr_count * sizeof(struct VertexAttrWire) +
                      (size_t)cmd->draw_count * sizeof(struct DrawCmdWire) +
                      (size_t)tex_count * sizeof(struct TextureDescWire) +
                      vlen + ilen + cmd->push_const_len + ubo_total_bytes + ssbo_len + texpix_len;
   uint8_t *payload = malloc(cap);
   if (!payload) {
      free(draws);
      free(texpix);
      free(packed);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   /* EDS1 (core Vulkan 1.3): for each state the bound pipeline declared DYNAMIC *and* the app set via a
    * vkCmdSet*, override the pipeline's static capture with the command buffer's dynamic value. DXVK/
    * VKD3D leave the static pipeline fields at defaults and drive cull/front-face/depth/topology this
    * way, so this resolve is what makes their real state reach the host. Normalize the Vk enums to wire
    * form here; the pure resolver (tested in the conformance crate) does the mask-select + repack. */
   uint32_t raster_flags = 0, depth_flags = 0, topo_final = 0;
   infinigpu_resolve_forwarded_state(
      p->raster_flags, p->depth_flags, topo,
      p->dynamic_mask, cmd->dyn_set_mask,
      cmd->dyn_cull_mode & INFINIGPU_CULL_MASK,
      cmd->dyn_front_face == VK_FRONT_FACE_CLOCKWISE ? 1u : 0u,
      cmd->dyn_depth_test != VK_FALSE ? 1u : 0u,
      cmd->dyn_depth_write != VK_FALSE ? 1u : 0u,
      (uint32_t)cmd->dyn_depth_compare & 0x7u,
      infinigpu_wire_topology(cmd->dyn_topology),
      &raster_flags, &depth_flags, &topo_final);

   /* scanout_addr=0: the KMD overwrites it with the target BO's dma_addr. color_format from the
    * render-target image so an off-screen non-RGBA8 FBO (GLES3) is rendered in its own format. */
   const size_t n = infinigpu_encode_forwarded_cmdlist(
      payload, cap, width, height, bg, 0,
      infinigpu_render_target_format(img->vk.format),
      vs->spirv, vs->spirv_size / 4, fs->spirv, fs->spirv_size / 4,
      vs->entrypoint, fs->entrypoint,
      packed_stride, attrs, p->attr_count,
      vdata, vlen, idata, ilen, cmd->index_type,
      topo_final, depth_flags,
      cmd->push_const, cmd->push_const_len,
      ubos, ubo_count,
      ssbo, ssbo_len, ssbo_binding,
      draws, cmd->draw_count,
      tex_count ? texs : NULL, tex_count, tex_binding, texpix, texpix_len,
      raster_flags,
      /* ABI 0.17: attachment 0's colorWriteMask, captured statically on the pipeline (no core-1.3
       * dynamic state sets it, so it needs no EDS resolve). 0 ⇒ RGBA, the pre-0.17 host default. */
      p->color_write_mask);
   free(draws);
   free(texpix);
   free(packed);
   if (n == 0) {
      free(payload);
      return vk_errorf(dev, VK_ERROR_UNKNOWN, "cmdlist payload did not fit");
   }
   /* No clear to own ⇒ draw ON TOP of whatever the target already holds, don't wipe it. That covers the
    * later draw segments of a render pass (its clear belongs to the first segment) and any pass the app
    * opened with LOAD_OP_LOAD — both used to be flattened to a clear-to-`bg`, discarding earlier draws. */
   if (!cmd->has_clear)
      infinigpu_forwarded_set_load_op(payload, n);
   /* PASS RESIDENCY (ABI 0.18): tell the host where this segment sits inside its guest render pass, so
    * it holds ONE resident target for the whole pass instead of re-reading the guest target and DMA-ing
    * it back on every segment. Order-independent with set_load_op above (both preserve the other's
    * bits); (true,true) writes nothing, so a single-segment pass is byte-identical to before. */
   infinigpu_forwarded_set_pass_flags(payload, n, cmd->first_in_pass, cmd->last_in_pass);

   IGPU_TRACE("cmdlist: encoded payload=%zuB vlen=%u ilen=%u -> forward gem=%u off=%llu %ux%u",
              n, vlen, ilen, img->mem->gem_handle, (unsigned long long)img->mem_offset, width, height);
   VkResult fr = infinigpu_forward_to_image(dev, img, width, height, payload, (uint32_t)n);
   free(payload);
   IGPU_TRACE("cmdlist: forward ret=%d", (int)fr);
   return fr;
}

/* Forward the draw (or realise a draw-less clear) for the render pass currently loaded into `cmd`
 * (its color attachment + bound pipeline/geometry/state). Reads cmd->draws[0, draw_count) — the
 * per-pass loop below brings each pass's draws to the front before calling this. A pass with no draw
 * and no clear is a no-op. */
static VkResult
infinigpu_forward_current_pass(struct infinigpu_device *dev,
                               struct infinigpu_cmd_buffer *cmd)
{
   if (cmd->draw_count > 0 && cmd->color_att && cmd->bound_pipeline) {
      struct infinigpu_pipeline *p = cmd->bound_pipeline;
      const struct infinigpu_pipeline_stage *vs = NULL, *fs = NULL;
      for (uint32_t s = 0; s < p->stage_count; s++) {
         if (p->stages[s].stage == VK_SHADER_STAGE_VERTEX_BIT)
            vs = &p->stages[s];
         else if (p->stages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
            fs = &p->stages[s];
      }
      IGPU_TRACE("draw branch: vs=%p fs=%p stages=%u vertex_stride=%u vbuf=%p -> %s path",
                 (void *)vs, (void *)fs, p->stage_count, p->vertex_stride, (void *)cmd->vbuf,
                 (p->vertex_stride > 0 && cmd->vbuf) ? "cmdlist" : "bufferless");
      if (!vs || !fs)
         return vk_errorf(dev, VK_ERROR_UNKNOWN,
                          "forwarded draw needs a vertex + fragment stage");

      struct infinigpu_image *img = cmd->color_att->image;
      if (!img || !img->mem)
         return vk_errorf(dev, VK_ERROR_UNKNOWN,
                          "color attachment has no bound memory");

      /* The command-list path carries the full draw state (vertex buffer, UBO/SSBO, textures, dynamic
       * state). Take it for a real MESH (non-zero stride + a bound vertex buffer) OR for a BUFFERLESS
       * draw that still needs a UBO — a shader that pulls its vertices from a uniform block by
       * gl_VertexIndex (vkcube), which the Phase-1 bufferless path can't carry (it forwards no UBO).
       * Only a pipeline with neither a vertex buffer nor a UBO falls to the Phase-1 SM-generated path. */
      const bool has_vbuf = (p->vertex_stride > 0 && cmd->vbuf);
      /* A uniform block in ANY bound set counts: zink keeps its uniforms in the push set (set 0) while
       * the samplers live in set 2, so asking a single collapsed set missed it. Read from the segment's
       * snapshot (which flattens every set's slots) — the same values the gather forwards, so the path
       * decision cannot disagree with what a recycled set happens to hold by now. */
      const bool has_ubo = cmd->desc_snap.ubo_count > 0;
      if (has_vbuf || has_ubo) {
         VkResult r = infinigpu_replay_cmdlist(dev, cmd, p, vs, fs, img);
         if (r != VK_SUCCESS)
            return r;
      } else {
         const uint32_t width = img->vk.extent.width;
         const uint32_t height = img->vk.extent.height;
         float bg[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
         if (cmd->has_clear)
            for (int c = 0; c < 4; c++)
               bg[c] = cmd->clear_value.float32[c];

         const uint32_t topo = infinigpu_wire_topology(p->topology);

         const size_t cap = 128 + vs->spirv_size + fs->spirv_size +
                            strlen(vs->entrypoint) + 1 + strlen(fs->entrypoint) + 1;
         uint8_t *payload = malloc(cap);
         if (!payload)
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

         /* scanout_addr=0: the KMD overwrites it with the target BO's dma_addr. color_format from the
          * render-target image (0=RGBA8 scanout default; non-zero = off-screen non-RGBA8 FBO). */
         const size_t n = infinigpu_encode_forwarded(
            payload, cap, width, height, bg, 0,
            infinigpu_render_target_format(img->vk.format),
            cmd->draw_vertex_count, topo,
            vs->spirv, vs->spirv_size / 4, fs->spirv, fs->spirv_size / 4,
            vs->entrypoint, fs->entrypoint);
         if (n == 0) {
            free(payload);
            return vk_errorf(dev, VK_ERROR_UNKNOWN, "forwarded payload did not fit");
         }
         /* Deliberately NOT stamped with the pass-residency flags: this bufferless op has no LOAD
          * variant, so it always clears the target and always has to write its result back. Leaving
          * the bits clear is exactly that (they mean "first AND last"), i.e. the fail-safe default.
          * Teaching this path to load/keep a resident target is follow-up work in the wire. */

         VkResult fr = infinigpu_forward_to_image(dev, img, width, height, payload, (uint32_t)n);
         free(payload);
         if (fr != VK_SUCCESS)
            return fr;
      }
   } else if (cmd->has_clear && cmd->color_att && cmd->color_att->image) {
      /* Draw-less clear (glClear + readback): no forwarded submit runs, so realise the
       * LOAD_OP_CLEAR on the CPU into the host-mapped attachment before the readback copy. */
      IGPU_TRACE("draw-less clear -> CPU fill of color attachment");
      infinigpu_run_clear(cmd->color_att->image, &cmd->clear_value, &cmd->render_area);
   }
   return VK_SUCCESS;
}

/* Load one recorded render pass's snapshot back into `cmd`'s live draw-state fields so
 * infinigpu_forward_current_pass can forward it exactly as the single-pass path used to. The pass's
 * draws are brought to the front of the shared cmd->draws[] list: this is safe because passes are
 * processed in record order and each later pass's draw_start >= this pass's draw_count (draw ranges
 * are contiguous and non-overlapping), so writing [0, draw_count) never clobbers a later pass. */
static void
infinigpu_load_pass(struct infinigpu_cmd_buffer *cmd, const struct infinigpu_render_pass *p)
{
   cmd->color_att = p->color_att;
   cmd->render_area = p->render_area;
   cmd->clear_value = p->clear_value;
   cmd->has_clear = p->has_clear;
   cmd->first_in_pass = p->first_in_pass;
   cmd->last_in_pass = p->last_in_pass;
   cmd->bound_pipeline = p->bound_pipeline;
   cmd->draw_vertex_count = p->draw_vertex_count;
   cmd->vbuf = p->vbuf;
   cmd->vbuf_offset = p->vbuf_offset;
   memcpy(cmd->vbufs, p->vbufs, sizeof(cmd->vbufs));
   memcpy(cmd->vbuf_offsets, p->vbuf_offsets, sizeof(cmd->vbuf_offsets));
   memcpy(cmd->vbuf_strides, p->vbuf_strides, sizeof(cmd->vbuf_strides));
   cmd->ibuf = p->ibuf;
   cmd->ibuf_offset = p->ibuf_offset;
   cmd->index_type = p->index_type;
   cmd->has_dyn_viewport = p->has_dyn_viewport;
   memcpy(cmd->dyn_viewport, p->dyn_viewport, sizeof(cmd->dyn_viewport));
   cmd->dyn_set_mask = p->dyn_set_mask;
   cmd->dyn_cull_mode = p->dyn_cull_mode;
   cmd->dyn_front_face = p->dyn_front_face;
   cmd->dyn_depth_test = p->dyn_depth_test;
   cmd->dyn_depth_write = p->dyn_depth_write;
   cmd->dyn_depth_compare = p->dyn_depth_compare;
   cmd->dyn_topology = p->dyn_topology;
   cmd->push_const_len = p->push_const_len;
   memcpy(cmd->push_const, p->push_const, sizeof(cmd->push_const));
   memcpy(cmd->bound_desc_sets, p->bound_desc_sets, sizeof(cmd->bound_desc_sets));
   /* The resolved bindings this segment captured — what the gather actually forwards. The set pointers
    * above are restored too, but only the trace reads them; by now they may point at sets zink has
    * already rebuilt for a later draw. */
   cmd->desc_snap = p->desc_snap;
   if (p->draw_count > 0 && p->draw_start > 0)
      memmove(cmd->draws, &cmd->draws[p->draw_start],
              (size_t)p->draw_count * sizeof(cmd->draws[0]));
   cmd->draw_count = p->draw_count;
}

/* Forward one command buffer's recorded render passes to the host, then run its deferred copies. Each
 * render pass (one per CmdBeginRendering/EndRendering) is forwarded to ITS OWN color attachment in
 * record order — so a compositor's offscreen FBO renders (dock/top-bar/window) land on their target
 * images + DMA back to guest RAM BEFORE the final scanout composite that samples them (item-6: the
 * old model forwarded only the last attachment, dropping every offscreen render → black desktop). */
static VkResult
infinigpu_replay_cmd_buffer(struct infinigpu_device *dev,
                            struct infinigpu_cmd_buffer *cmd)
{
   IGPU_TRACE("submit cmdbuf: passes=%u total_draws=%u uploads=%u copies=%u image_copies=%u",
              cmd->pass_count, cmd->draw_count, cmd->upload_count, cmd->copy_count,
              cmd->image_copy_count);

   /* Texture uploads first, so a staged sampled texture is in the image's memory before any draw
    * (in this or a later command buffer) reads it. */
   for (uint32_t u = 0; u < cmd->upload_count; u++)
      infinigpu_run_upload(&cmd->uploads[u]);

   if (cmd->pass_count == 0) {
      /* No dynamic-rendering pass was recorded (e.g. a pure copy/clear cmdbuf, or a harness that
       * doesn't pair Begin/EndRendering): fall back to forwarding whatever single state is live. No
       * segment ever captured a snapshot, so resolve the live sets now — the gather reads only the
       * snapshot. */
      infinigpu_capture_bindings(cmd, &cmd->desc_snap);
      VkResult r = infinigpu_forward_current_pass(dev, cmd);
      if (r != VK_SUCCESS)
         return r;
   } else {
      for (uint32_t i = 0; i < cmd->pass_count; i++) {
         const struct infinigpu_render_pass *p = &cmd->passes[i];
         IGPU_TRACE("pass %u/%u: att=%p %ux%u draws=%u clear=%d", i + 1, cmd->pass_count,
                    (void *)(p->color_att ? p->color_att->image : NULL),
                    p->color_att && p->color_att->image ? p->color_att->image->vk.extent.width : 0,
                    p->color_att && p->color_att->image ? p->color_att->image->vk.extent.height : 0,
                    p->draw_count, p->has_clear);
         infinigpu_load_pass(cmd, p);
         VkResult r = infinigpu_forward_current_pass(dev, cmd);
         if (r != VK_SUCCESS)
            return r;
      }
   }

   for (uint32_t c = 0; c < cmd->copy_count; c++)
      infinigpu_run_copy(&cmd->copies[c]);

   /* Image->image copies last too: their source is either this cmdbuf's just-DMA'd render target or
    * a prior submit's, so its guest memory is populated by now. Fills sampled textures zink builds
    * via vkCmdCopyImage (item-6 gate 6 black-composite fix). */
   for (uint32_t c = 0; c < cmd->image_copy_count; c++)
      infinigpu_run_image_copy(&cmd->image_copies[c]);

   return VK_SUCCESS;
}

VkResult
infinigpu_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct infinigpu_queue *queue =
      container_of(vk_queue, struct infinigpu_queue, vk);
   struct infinigpu_device *dev = queue->device;

   /* 1. Honor waits. Synchronous driver => already signaled, returns at once. */
   VkResult result = vk_sync_wait_many(&dev->vk, submit->wait_count, submit->waits,
                                       VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
   if (result != VK_SUCCESS)
      return result;

   /* 2. Forward each command buffer's draw (blocking ioctl) + deferred copies. */
   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      struct infinigpu_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct infinigpu_cmd_buffer, vk);
      result = infinigpu_replay_cmd_buffer(dev, cmd);
      if (result != VK_SUCCESS)
         return result;
   }

   /* 3. Work is complete — signal all signal syncs (fences/semaphores). */
   for (uint32_t i = 0; i < submit->signal_count; i++) {
      result = vk_sync_signal(&dev->vk, submit->signals[i].sync,
                              submit->signals[i].signal_value);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}
