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

#include <assert.h>
#include "infinigpu_private.h"
#include "infinigpu_forwarded.h"
#include "infinigpu_abi.h"    /* VertexAttrWire / DrawCmdWire — the cmdlist encoder's arrays */
#include "infinigpu_copy_bounds.h"
#include "infinigpu_kmd.h"

#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <poll.h>
#include <xf86drm.h>
#include <linux/dma-buf.h>

#include "util/os_time.h"
#include "util/timespec.h"
#include "util/format_srgb.h"
#include "vk_format.h"
#include "vk_log.h"

#include "infinigpu_perf.h"

/* Segments forwarded by the vkQueueSubmit currently in flight — the compositor's per-frame fan-out
 * (one guest render pass split on every state change becomes N host submits). Reset at submit entry
 * and reported by igpu_perf_submit_done. Only written while the profiler is on. */
static uint32_t igpu_perf_segments_this_submit;
/* End timestamp of the previous vkQueueSubmit, so the next one can charge the idle gap. */
static uint64_t igpu_perf_last_submit_end_ns;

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
         return IGPU_REFUSE(vk_device, VK_ERROR_UNKNOWN, "cnd_timedwait failed");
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
/* A dma-buf that will never carry a pending fence, created once per device. Exporting a sync file
 * from a fence-less dma-buf makes the kernel hand back dma_fence_get_stub() — the permanently
 * signalled fence — wrapped in a real sync_file. That is exactly the payload we mean, and unlike
 * fd == -1 it is a thing every consumer can actually import. Returns -1 if the BO cannot be made,
 * in which case the caller degrades to -1 rather than failing the export. */
static int
infinigpu_signalled_fence_source(struct infinigpu_device *dev)
{
   int fd;

   mtx_lock(&dev->signalled_fence_mtx);
   if (dev->signalled_fence_dmabuf_fd < 0) {
      uint32_t handle = 0;
      uint64_t actual = 0;
      if (infinigpu_dumb_alloc(dev->physical_device->drm_fd, 4096, &handle, &actual) == 0) {
         int dmabuf = -1;
         if (infinigpu_prime_handle_to_fd(dev->physical_device->drm_fd, handle, &dmabuf) == 0) {
            /* Referenced like any other handle. This one is private, but its dma-buf is handed
             * out just above — and an import of that fd would resolve to THIS handle, so leaving
             * it untracked would let the importer's FreeMemory close the device's fence BO. */
            infinigpu_gem_ref(dev->physical_device, handle);
            dev->signalled_fence_bo = handle;
            dev->signalled_fence_dmabuf_fd = dmabuf;
         } else {
            infinigpu_gem_close(dev->physical_device->drm_fd, handle);
         }
      }
   }
   fd = dev->signalled_fence_dmabuf_fd;
   mtx_unlock(&dev->signalled_fence_mtx);
   return fd;
}

static VkResult
infinigpu_sync_export_sync_file(struct vk_device *vk_device,
                                UNUSED struct vk_sync *vk_sync, int *sync_file)
{
   struct infinigpu_device *dev =
      container_of(vk_device, struct infinigpu_device, vk);

   /* THE payload is "already signalled" — a synchronous submit genuinely leaves no work to fence by
    * the time anyone can call vkGetSemaphoreFdKHR. The question is only how to SAY that.
    *
    * This used to answer fd == -1. The spec does permit it (vkGetSemaphoreFdKHR may return -1 for a
    * SYNC_FD export whose payload has no pending work), but "permitted" is not "usable": -1 is only
    * meaningful to a consumer that special-cases it, and Mesa's own WSI does not. Its Wayland present
    * path calls wsi_signal_dma_buf_from_semaphore (src/vulkan/wsi/wsi_common_drm.c:156), which feeds
    * whatever fd we return straight into DMA_BUF_IOCTL_IMPORT_SYNC_FILE on the swapchain image's
    * dma-buf. The kernel's dma_buf_import_sync_file() does sync_file_get_fence(fd), gets NULL for -1
    * and returns EINVAL; wsi maps that (it is neither ENOTTY nor EBADF nor ENOSYS) to
    * VK_ERROR_OUT_OF_HOST_MEMORY and `goto fail_present`, so vkQueuePresentKHR FAILS. The visible
    * consequence: a GTK4 app on the Vulkan renderer created its swapchain, rendered a frame, and then
    * never reached wl_surface.attach — the toplevel stayed unmapped and the window never appeared,
    * with one "MESA: error: failed to import sync file 'Invalid argument'" as the only clue.
    * (Verified against the kernel directly: importing fd -1 into a dma-buf returns EINVAL, while
    * importing a stub fence exported from another dma-buf succeeds.)
    *
    * So return a REAL sync file carrying the kernel's permanently-signalled stub fence. It says the
    * same thing -1 said and every importer accepts it: wsi's present succeeds, zink's dmabuf-export
    * path (which previously relied on the EINVAL being harmless) now actually attaches a fence that
    * is already signalled, and KMS is unaffected. We fall back to -1 only if the source BO cannot be
    * created, which keeps the old behaviour rather than failing the export outright. */
   int src = infinigpu_signalled_fence_source(dev);
   if (src >= 0) {
      struct dma_buf_export_sync_file exp = {
         .flags = DMA_BUF_SYNC_RW,
         .fd = -1,
      };
      if (drmIoctl(src, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &exp) == 0) {
         *sync_file = exp.fd;
         return VK_SUCCESS;
      }
   }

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
         r = poll(&pfd, 1, INFINIGPU_IMPORT_FENCE_TIMEOUT_MS);
      } while (r < 0 && errno == EINTR);

      /* THE POLL RESULT IS THE ANSWER, so it is not discarded. This used to signal unconditionally,
       * which meant a timeout, a POLLERR and a real signal were indistinguishable: on timeout the
       * driver told Vulkan a foreign producer's work was complete when it demonstrably was not, and
       * the guest then sampled a half-written imported dma-buf and got torn or stale pixels with
       * nothing logged anywhere.
       *
       * It still signals afterwards, because it must: this is a CPU binary sync with no way to defer
       * a foreign fence, and leaving it unsignalled would hang every later wait on it rather than
       * degrade one frame. What changes is that the failure is now REPORTED instead of silently
       * indistinguishable from success — the difference between a frame that tears once and an
       * afternoon spent looking for the tear somewhere else. Once per process: a stuck producer
       * repeats every frame, and a log line per frame is its own outage. */
      if (r == 0 || (r > 0 && !(pfd.revents & POLLIN)))
         IGPU_IMPORTED_FENCE_UNRESOLVED(r == 0 ? "timed out" : "reported an error", pfd.revents);
      else if (r < 0)
         IGPU_IMPORTED_FENCE_UNRESOLVED("could not be polled", 0);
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

static void infinigpu_region_digest(const uint8_t *base, size_t bytes, char *out, size_t outlen);

/* Execute one deferred image->buffer copy now that the host has DMA-written the
 * image's dumb buffer. Both memories are host-mapped, so this is a CPU blit. */
static void
infinigpu_run_copy(const struct infinigpu_pending_copy *pc)
{
   struct infinigpu_image *img = pc->src;
   struct infinigpu_buffer *buf = pc->dst;

   if (!img || !img->mem || !img->mem->map || !buf || !buf->mem || !buf->mem->map)
      return;

   /* Block arithmetic, exactly as in `infinigpu_run_upload` — and mandatory here, not optional: the
    * image's `row_pitch` is now a row of BLOCKS, so walking `image_extent.height` rows of it would
    * run 4x past the end of a correctly-sized compressed image. blockwidth/blockheight are 1 for
    * every uncompressed format, so this is unchanged arithmetic for everything else. */
   const uint32_t bpb = vk_format_get_blocksize(img->vk.format);
   const uint32_t bw = MAX2(vk_format_get_blockwidth(img->vk.format), 1u);
   const uint32_t bh = MAX2(vk_format_get_blockheight(img->vk.format), 1u);

   const uint32_t w = pc->image_extent.width;
   const uint64_t block_rows = ((uint64_t)pc->image_extent.height + bh - 1u) / bh;
   const uint64_t row_bytes = (((uint64_t)w + bw - 1u) / bw) * bpb;
   const uint32_t dst_row_texels = pc->buffer_row_length ? pc->buffer_row_length : w;
   const uint64_t dst_row_bytes = (((uint64_t)dst_row_texels + bw - 1u) / bw) * bpb;
   uint64_t src_first, src_last, dst_first, dst_last;

   if (block_rows == 0 || row_bytes > SIZE_MAX || pc->image_offset.x < 0 ||
       pc->image_offset.y < 0 ||
       !infinigpu_buffer_2d_row_offset(img->mem->map_size, img->mem_offset,
                                      (uint32_t)pc->image_offset.x / bw, bpb,
                                      (uint32_t)pc->image_offset.y / bh, 0,
                                      img->row_pitch, row_bytes, &src_first) ||
       !infinigpu_buffer_2d_row_offset(img->mem->map_size, img->mem_offset,
                                      (uint32_t)pc->image_offset.x / bw, bpb,
                                      (uint32_t)pc->image_offset.y / bh, block_rows - 1u,
                                      img->row_pitch, row_bytes, &src_last) ||
       !infinigpu_buffer_2d_row_offset(buf->mem->map_size, buf->offset,
                                      pc->buffer_offset, 1, 0, 0,
                                      dst_row_bytes, row_bytes, &dst_first) ||
       !infinigpu_buffer_2d_row_offset(buf->mem->map_size, buf->offset,
                                      pc->buffer_offset, 1, 0, block_rows - 1u,
                                      dst_row_bytes, row_bytes, &dst_last)) {
      IGPU_TRACE("run_copy: region %ux%u at (%d,%d) does not fit its mapping — skipped",
                 w, pc->image_extent.height, pc->image_offset.x, pc->image_offset.y);
      return;
   }

   for (uint64_t y = 0; y < block_rows; y++) {
      uint64_t src_row, dst_row;
      if (!infinigpu_buffer_2d_row_offset(img->mem->map_size, img->mem_offset,
                                         (uint32_t)pc->image_offset.x / bw, bpb,
                                         (uint32_t)pc->image_offset.y / bh, y,
                                         img->row_pitch, row_bytes, &src_row) ||
          !infinigpu_buffer_2d_row_offset(buf->mem->map_size, buf->offset,
                                         pc->buffer_offset, 1, 0, y,
                                         dst_row_bytes, row_bytes, &dst_row))
         return;
      memcpy((char *)buf->mem->map + dst_row,
             (const char *)img->mem->map + src_row, (size_t)row_bytes);
   }

   const char *src = (const char *)img->mem->map + src_first;

   /* This copy is the LAST hop of a windowed present: Mesa's WSI renders into its own image and blits
    * into the buffer bound to the DRI3 dma-buf the compositor imports. Tracing what it moved — and
    * what the source actually held — is the only way to tell "the app drew nothing" apart from "the
    * copy ran too early / at the wrong stride". */
   if (igpu_trace_enabled()) {
      char dig[96];
      /* Digest exactly the bytes the walk above covers. `block_rows * row_pitch` would include the
       * padding past the LAST row, which is one row's stride beyond what was bounds-checked — a
       * debug aid must not be the thing that reads out of range. */
      infinigpu_region_digest((const uint8_t *)src,
                              (size_t)(src_last - src_first + row_bytes),
                              dig, sizeof dig);
      IGPU_TRACE("run_copy: img gem=%u %ux%u src_pitch=%u -> buf gem=%u off=%llu dst_pitch=%llu %s",
                 img->mem->gem_handle, w, pc->image_extent.height, img->row_pitch,
                 buf->mem->gem_handle, (unsigned long long)dst_first,
                 (unsigned long long)dst_row_bytes, dig);
   }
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

   /* Everything here counts in BLOCKS, not pixels. `vk_format_get_blocksize` is bytes per block and
    * blockwidth/blockheight are 1 for every uncompressed format, so an RGBA8 upload runs exactly the
    * arithmetic it always did; for the RGTC/BC4/BC5 families a 4x4 block means a row of `w` pixels is
    * ceil(w/4) blocks and `height` pixels are ceil(height/4) block-rows.
    *
    * Treating bytes-per-block as bytes-per-pixel here read width*height*blocksize bytes from a
    * staging buffer that only ever holds ceil(w/4)*ceil(h/4)*blocksize — a ~16x over-read past the
    * end of the guest's mapping, which faults the client or silently copies unrelated guest memory
    * into the texture. Vulkan requires `imageOffset` to be a multiple of the block extent, so the
    * offset divisions below are exact rather than rounded. */
   const uint32_t bpb = vk_format_get_blocksize(img->vk.format);
   const uint32_t bw = MAX2(vk_format_get_blockwidth(img->vk.format), 1u);
   const uint32_t bh = MAX2(vk_format_get_blockheight(img->vk.format), 1u);

   const uint32_t w = pu->image_extent.width;
   const uint64_t block_rows = ((uint64_t)pu->image_extent.height + bh - 1u) / bh;
   const uint64_t row_bytes = (((uint64_t)w + bw - 1u) / bw) * bpb;
   const uint32_t src_row_texels = pu->buffer_row_length ? pu->buffer_row_length : w;
   const uint64_t src_row_bytes = (((uint64_t)src_row_texels + bw - 1u) / bw) * bpb;
   uint64_t src_first, src_last, dst_first, dst_last;

   if (block_rows == 0 || row_bytes > SIZE_MAX || pu->image_offset.x < 0 ||
       pu->image_offset.y < 0 ||
       !infinigpu_buffer_2d_row_offset(buf->mem->map_size, buf->offset,
                                      pu->buffer_offset, 1, 0, 0,
                                      src_row_bytes, row_bytes, &src_first) ||
       !infinigpu_buffer_2d_row_offset(buf->mem->map_size, buf->offset,
                                      pu->buffer_offset, 1, 0, block_rows - 1u,
                                      src_row_bytes, row_bytes, &src_last) ||
       !infinigpu_buffer_2d_row_offset(img->mem->map_size, img->mem_offset,
                                      (uint32_t)pu->image_offset.x / bw, bpb,
                                      (uint32_t)pu->image_offset.y / bh, 0,
                                      img->row_pitch, row_bytes, &dst_first) ||
       !infinigpu_buffer_2d_row_offset(img->mem->map_size, img->mem_offset,
                                      (uint32_t)pu->image_offset.x / bw, bpb,
                                      (uint32_t)pu->image_offset.y / bh, block_rows - 1u,
                                      img->row_pitch, row_bytes, &dst_last)) {
      IGPU_TRACE("run_upload: region %ux%u at (%d,%d) does not fit its mapping — skipped",
                 w, pu->image_extent.height, pu->image_offset.x, pu->image_offset.y);
      return;
   }

   for (uint64_t y = 0; y < block_rows; y++) {
      uint64_t src_row, dst_row;
      if (!infinigpu_buffer_2d_row_offset(buf->mem->map_size, buf->offset,
                                         pu->buffer_offset, 1, 0, y,
                                         src_row_bytes, row_bytes, &src_row) ||
          !infinigpu_buffer_2d_row_offset(img->mem->map_size, img->mem_offset,
                                         (uint32_t)pu->image_offset.x / bw, bpb,
                                         (uint32_t)pu->image_offset.y / bh, y,
                                         img->row_pitch, row_bytes, &dst_row))
         return;
      memcpy((char *)img->mem->map + dst_row,
             (const char *)buf->mem->map + src_row, (size_t)row_bytes);
   }
}

/* Execute one deferred image->image copy (vkCmdCopyImage2) or blit (vkCmdBlitImage2) — a CPU transfer
 * between two LINEAR images' host-mapped rows. Same bytes-per-pixel only; honours per-region src/dst
 * offsets and extents. Run AFTER the passes recorded before it (record order), so the source image's
 * host DMA-writeback is already in its guest memory.
 *
 * When the source and destination extents match — always, for a copy — this is a straight row memcpy.
 * When they differ (a blit that scales) each destination texel takes the source texel its centre
 * lands on: point sampling.
 *
 * On VK_FILTER_LINEAR: it is resolved as point sampling, and that is bounded rather than glossed
 * over. For a 1:1 blit — the only level-0 blit anything here issues, and GTK asks for NEAREST on it
 * anyway (gsk_gpu_copy_image passes GSK_GPU_BLIT_NEAREST) — the two filters produce the SAME texels
 * by definition, so nothing is lost. The one caller that wants a genuinely filtered downscale is
 * gsk_gpu_mipmap_op, and every region it emits targets mip level >= 1, which infinigpu_CmdBlitImage2
 * drops before it ever reaches here (an image backs level 0 only). So there is currently no path in
 * which this substitution changes a pixel that is delivered; if one ever appears, the honest fix is a
 * real box filter here, not a wider promise in the format table. */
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
   const uint32_t sw = pc->src_extent.width;
   const uint32_t sh = pc->src_extent.height;
   if (w == 0u || rows == 0u || sw == 0u || sh == 0u ||
       pc->src_offset.x < 0 || pc->src_offset.y < 0 ||
       pc->dst_offset.x < 0 || pc->dst_offset.y < 0)
      return;

   const uint64_t src_row_bytes = (uint64_t)sw * sbpp;
   const uint64_t dst_row_bytes = (uint64_t)w * dbpp;
   uint64_t src_first, src_last, dst_first, dst_last;
   /* Resolve both rectangle endpoints before forming any mapped-memory pointer. This proves the
    * complete source and destination row walks, including memory suballocation bases, image offsets,
    * pitches, and final-row byte spans, without an unchecked intermediate sum. */
   if (!infinigpu_buffer_2d_row_offset(src->mem->map_size, src->mem_offset,
                                      (uint32_t)pc->src_offset.x, sbpp,
                                      (uint32_t)pc->src_offset.y, 0,
                                      src->row_pitch, src_row_bytes, &src_first) ||
       !infinigpu_buffer_2d_row_offset(src->mem->map_size, src->mem_offset,
                                      (uint32_t)pc->src_offset.x, sbpp,
                                      (uint32_t)pc->src_offset.y, sh - 1u,
                                      src->row_pitch, src_row_bytes, &src_last) ||
       !infinigpu_buffer_2d_row_offset(dst->mem->map_size, dst->mem_offset,
                                      (uint32_t)pc->dst_offset.x, dbpp,
                                      (uint32_t)pc->dst_offset.y, 0,
                                      dst->row_pitch, dst_row_bytes, &dst_first) ||
       !infinigpu_buffer_2d_row_offset(dst->mem->map_size, dst->mem_offset,
                                      (uint32_t)pc->dst_offset.x, dbpp,
                                      (uint32_t)pc->dst_offset.y, rows - 1u,
                                      dst->row_pitch, dst_row_bytes, &dst_last) ||
       src_last < src_first || dst_last < dst_first) {
      IGPU_TRACE("run_image_copy: %ux%u -> %ux%u does not fit its mapping — skipped", sw, sh, w, rows);
      return;
   }

   if (sw == w && sh == rows) {
      for (uint32_t y = 0; y < rows; y++) {
         uint64_t src_row, dst_row;
         if (!infinigpu_buffer_2d_row_offset(src->mem->map_size, src->mem_offset,
                                            (uint32_t)pc->src_offset.x, sbpp,
                                            (uint32_t)pc->src_offset.y, y,
                                            src->row_pitch, src_row_bytes, &src_row) ||
             !infinigpu_buffer_2d_row_offset(dst->mem->map_size, dst->mem_offset,
                                            (uint32_t)pc->dst_offset.x, dbpp,
                                            (uint32_t)pc->dst_offset.y, y,
                                            dst->row_pitch, dst_row_bytes, &dst_row))
            return;
         memcpy((char *)dst->mem->map + dst_row,
                (const char *)src->mem->map + src_row, (size_t)dst_row_bytes);
      }
      return;
   }

   for (uint32_t y = 0; y < rows; y++) {
      uint32_t sy;
      uint64_t src_row, dst_row;
      if (!infinigpu_scaled_coordinate(y, sh, rows, &sy) ||
          !infinigpu_buffer_2d_row_offset(src->mem->map_size, src->mem_offset,
                                         (uint32_t)pc->src_offset.x, sbpp,
                                         (uint32_t)pc->src_offset.y, sy,
                                         src->row_pitch, src_row_bytes, &src_row) ||
          !infinigpu_buffer_2d_row_offset(dst->mem->map_size, dst->mem_offset,
                                         (uint32_t)pc->dst_offset.x, dbpp,
                                         (uint32_t)pc->dst_offset.y, y,
                                         dst->row_pitch, dst_row_bytes, &dst_row))
         return;

      const char *srow = (const char *)src->mem->map + src_row;
      char *drow = (char *)dst->mem->map + dst_row;
      for (uint32_t x = 0; x < w; x++) {
         uint32_t sx;
         if (!infinigpu_scaled_coordinate(x, sw, w, &sx))
            return;
         memcpy(drow + (uint64_t)x * dbpp, srow + (uint64_t)sx * sbpp, sbpp);
      }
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

/* Can the host DMA its render straight into THIS image's pixels?
 *
 * Two conditions, and they are about different things. The row stride must be PACKED, because the
 * host writes width*height*bpp contiguous bytes and has no notion of a stride — a strided target
 * would get every row after the first placed wrong. And a SUB-ALLOCATED image (bound at an offset
 * inside a shared VkDeviceMemory, which is what zink does) needs a kernel that honours
 * SUBMIT_FORWARDED's `bo_offset`; without one the render lands at the buffer's base, which is both
 * the wrong place and on top of whatever neighbour sits there.
 *
 * When this answers false the caller takes the packed-scratch detour, which is correct for both
 * cases and costs two full-frame memcpys per segment. */
static bool
infinigpu_image_renders_direct(const struct infinigpu_device *dev,
                               const struct infinigpu_image *img, uint32_t width)
{
   const uint32_t bpp = vk_format_get_blocksize(img->vk.format);
   return bpp != 0 && (uint64_t)img->row_pitch == (uint64_t)width * bpp &&
          (img->mem_offset == 0 || dev->physical_device->kmd_bo_offset);
}

/* Forward an encoded draw payload to the host so the A5000 renders it into `img`'s pixels.
 *
 * SUBMIT_FORWARDED DMA-writes the rendered pixels to `bo_handle` + `bo_offset` (the KMD patches
 * scanout_addr = the gem's dma_addr + the offset, after checking the render fits from there). That
 * offset is what lets a SUB-ALLOCATED colour image — zink binds its colour images inside a shared
 * VkDeviceMemory at img->mem_offset — be rendered into directly, pixels landing exactly where the
 * image is.
 *
 * It did not always exist, and the detour it replaced is still here for the two cases that still
 * need it: a kernel module too old to honour the field (the module is DKMS-built inside the guest
 * and survives an ICD reinstall, so old-module/new-ICD is a real pairing, gated on
 * INFINIGPU_PARAM_SUBMIT_BO_OFFSET), and a target whose rows are not packed. Those render into a
 * PRIVATE scratch BO at offset 0 and CPU-blit the tightly-packed result into the image's real,
 * row_pitch-strided rows — correct, and two full-frame memcpys per segment more expensive, which is
 * precisely the cost `bo_offset` removes. */
static uint32_t infinigpu_vkformat_to_tex_format(VkFormat f);

static VkResult
infinigpu_forward_to_image(struct infinigpu_device *dev, struct infinigpu_image *img,
                           uint32_t width, uint32_t height, const uint8_t *payload, uint32_t n)
{
   const int drm_fd = dev->physical_device->drm_fd;
   const uint32_t target_tag = infinigpu_vkformat_to_tex_format(img->vk.format);
   const uint32_t tgt_bpp = vk_format_get_blocksize(img->vk.format);
   if (!infinigpu_tex_format_is_color_target(target_tag) || tgt_bpp == 0 ||
       vk_format_get_blockwidth(img->vk.format) != 1 ||
       vk_format_get_blockheight(img->vk.format) != 1)
      return IGPU_REFUSE(dev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "cannot render into format %d (not an uncompressed colour target)",
                         (int)img->vk.format);

   /* Compute the byte geometry before either direct or scratch submission. Besides protecting scratch
    * allocation and row copies, this keeps failure diagnostics from independently wrapping width ×
    * height × bytes-per-pixel after a KMD error. */
   size_t rb = 0;          /* packed bytes per row, both directions */
   uint64_t fb_bytes = 0;
   if (!infinigpu_framebuffer_size_fits(width, height, tgt_bpp, &rb, &fb_bytes))
      return IGPU_REFUSE(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                         "render target %ux%u format %d byte size overflows",
                         width, height, (int)img->vk.format);

   if (infinigpu_image_renders_direct(dev, img, width)) {
      IGPU_PERF_COUNT(IGPU_CNT_DIRECT_PATH, 1);
      IGPU_PERF_T0(t_ioctl);
      /* The LOAD case needs nothing extra here: the host preloads from the very address it is about
       * to render into, which is now the image's own pixels rather than a scratch full of zeros. */
      const int ret = infinigpu_submit_forwarded(drm_fd, img->mem->gem_handle, img->mem_offset,
                                                 width, height, payload, n);
      IGPU_PERF_ADD(IGPU_PERF_IOCTL, t_ioctl);
      if (ret != 0) {
         /* Print the target's FORMAT and both size figures, not just the errno. The KMD's -EINVAL is
          * ambiguous by itself — it fires for the payload cap, the geometry cap and the target-size
          * check alike — and the one that actually bites is the size check, whose `need` the KMD
          * computes as w*h*4 regardless of format. So a 1- or 2-byte-per-pixel target (WebRender's
          * R8 glyph atlas) is refused for being "too small" at exactly the right size. Naming the
          * format next to the two byte counts makes that visible in the first log line instead of
          * after an afternoon of bisection. Note the loss is not local: the ICD turns this into
          * DEVICE_LOST, so ONE refused submit blacks out every later frame in the process. */
         IGPU_TRACE("SUBMIT_FORWARDED failed: errno=%d payload=%uB %ux%u gem=%u fmt=%d bpp=%u "
                    "(target needs %llu B)",
                    ret, n, width, height, img->mem->gem_handle, (int)img->vk.format, tgt_bpp,
                    (unsigned long long)fb_bytes);
         return IGPU_REFUSE(dev, VK_ERROR_DEVICE_LOST, "SUBMIT_FORWARDED failed (%d)", ret);
      }
      return VK_SUCCESS;
   }

   /* THE DETOUR: a whole extra framebuffer round trip (scratch BO + two row-blit loops) wraps the
    * ioctl. Reached only when the direct path cannot be taken — a strided target, or a kernel module
    * too old to honour `bo_offset`. Timed separately from IGPU_PERF_IOCTL so its cost is
    * attributable — it is pure guest CPU + kernel, nothing to do with the GPU, and on a matched
    * ICD/module pair the counter should read zero. */
   IGPU_PERF_COUNT(IGPU_CNT_SCRATCH_PATH, 1);
   IGPU_PERF_T0(t_scratch);
   uint64_t igpu_perf_scratch_ns = 0;

   /* SIZE THE SCRATCH BY THE TARGET'S FORMAT, not by an assumed 4 bytes/pixel. Everything else on this
    * path has been format-aware since ABI 0.16 — the batch encoder, `infinigpu_render_target_format`,
    * and the KMD's `igpu_fwd_target_bpp`, whose comment records that assuming 4 "was wrong in both
    * directions". This scratch was the last place still assuming it, and it was wrong in both
    * directions here too: an fp16 FBO (8 bpp) got a half-sized scratch that the KMD then refused,
    * turning into a DEVICE_LOST that blacks out every later frame in the process; an R8 glyph atlas
    * (1 bpp — the exact WebRender case the KMD fix was written for) passed the KMD check and then had
    * `width*4` bytes memcpy'd into rows spaced `row_pitch ≈ width` apart on the way back, running past
    * the image into the neighbouring sub-allocations of the shared VkDeviceMemory.
    *
    * A zero blocksize (or a compressed format, whose blocksize counts a BLOCK rather than a pixel)
    * cannot be rasterized into and is refused rather than given a plausible byte count — the same
    * fail-closed rule `igpu_fwd_target_bpp` applies to the BC tags. */
   /* Preflight the COMPLETE target row walk before allocating or submitting. `row_pitch >= rb` alone
    * says nothing about whether mem_offset + (height - 1) * row_pitch + rb remains in the persistent
    * mapping; a hostile or stale layout could otherwise make LOAD read, or writeback overwrite, an
    * adjacent allocation. The same proof covers both directions because they touch identical rows. */
   if (!img->mem->map || !infinigpu_buffer_2d_span_fits(img->mem->map_size, img->mem_offset,
                                                        0, 0, 0, height,
                                                        img->row_pitch, rb))
      return IGPU_REFUSE(dev, VK_ERROR_DEVICE_LOST,
                         "scratch render target %ux%u does not fit its mapped backing", width, height);

   /* Take the device's CACHED scratch, growing it if this segment needs more. Held for the whole
    * submit so a concurrent submit cannot render into the same pixels — see
    * `infinigpu_device::fwd_scratch_bo` for why the churn this replaces mattered. */
   mtx_lock(&dev->fwd_scratch_mtx);
   if (dev->fwd_scratch_size < fb_bytes) {
      if (dev->fwd_scratch_map)
         infinigpu_dumb_unmap(dev->fwd_scratch_map, dev->fwd_scratch_size);
      if (dev->fwd_scratch_bo)
         infinigpu_gem_close(drm_fd, dev->fwd_scratch_bo);
      dev->fwd_scratch_map = NULL;
      dev->fwd_scratch_bo = 0;
      dev->fwd_scratch_size = 0;
      uint32_t nh = 0;
      uint64_t nsz = 0;
      if (infinigpu_dumb_alloc(drm_fd, fb_bytes, &nh, &nsz) != 0) {
         mtx_unlock(&dev->fwd_scratch_mtx);
         return IGPU_REFUSE(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY, "scratch render BO alloc failed");
      }
      void *nmap = infinigpu_dumb_map(drm_fd, nh, nsz);
      if (!nmap) {
         infinigpu_gem_close(drm_fd, nh);
         mtx_unlock(&dev->fwd_scratch_mtx);
         return IGPU_REFUSE(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY, "scratch render BO map failed");
      }
      dev->fwd_scratch_bo = nh;
      dev->fwd_scratch_map = nmap;
      dev->fwd_scratch_size = nsz;
   }
   const uint32_t sh = dev->fwd_scratch_bo;
   void *const smap = dev->fwd_scratch_map;
   /* Validate the actual mapped BO, not merely the requested size. This also keeps every later scratch
    * pointer derived through the same checked row resolver as the image pointer. */
   if (!smap || !infinigpu_buffer_2d_span_fits(dev->fwd_scratch_size, 0,
                                               0, 0, 0, height, rb, rb)) {
      mtx_unlock(&dev->fwd_scratch_mtx);
      return IGPU_REFUSE(dev, VK_ERROR_DEVICE_LOST,
                         "scratch render BO does not cover %llu bytes",
                         (unsigned long long)fb_bytes);
   }

   /* SEED THE SCRATCH when the payload LOADs. The host reads its preload from the BO it is told to
    * render into — which here is this freshly-allocated scratch, i.e. ZEROS — so a LOAD submit on a
    * sub-allocated image used to start from black and discard whatever the target already held. That is
    * exactly what a LOAD is for: the first segment of a pass opened with LOAD_OP_LOAD, and any segment
    * that follows a mid-pass clear the guest realised as a CPU fill of these very pixels. Copy the
    * image's current rows in (packed, matching the layout the host writes back) so the preload sees
    * them. Only pays the copy when the op actually loads; a CLEAR submit overwrites everything anyway. */
   uint32_t op_word = 0;
   if (n >= sizeof op_word && payload != NULL)
      memcpy(&op_word, payload, sizeof op_word);
   const bool loads = (op_word & ~(uint32_t)INFINIGPU_PASS_FLAG_MASK) ==
                      INFINIGPU_VK_OP_FORWARDED_CMDLIST_LOAD;
   if (loads) {
      for (uint32_t y = 0; y < height; y++) {
         uint64_t image_row, scratch_row;
         if (!infinigpu_buffer_2d_row_offset(img->mem->map_size, img->mem_offset,
                                             0, 0, 0, y, img->row_pitch, rb, &image_row) ||
             !infinigpu_buffer_2d_row_offset(dev->fwd_scratch_size, 0,
                                             0, 0, 0, y, rb, rb, &scratch_row)) {
            mtx_unlock(&dev->fwd_scratch_mtx);
            return IGPU_REFUSE(dev, VK_ERROR_DEVICE_LOST,
                               "scratch seed row %u escaped its mapped backing", y);
         }
         memcpy((char *)smap + scratch_row,
                (const char *)img->mem->map + image_row, rb);
      }
   }

   IGPU_TRACE("forward: scratch gem=%u (image gem=%u off=%llu) %ux%u load=%d", sh,
              img->mem->gem_handle, (unsigned long long)img->mem_offset, width, height, (int)loads);
   if (igpu_perf_on)
      igpu_perf_scratch_ns += os_time_get_nano() - t_scratch;
   IGPU_PERF_T0(t_ioctl2);
   const int ret = infinigpu_submit_forwarded(drm_fd, sh, 0, width, height, payload, n);
   IGPU_PERF_ADD(IGPU_PERF_IOCTL, t_ioctl2);
   IGPU_PERF_T0(t_scratch2);
   if (ret == 0) {
      for (uint32_t y = 0; y < height; y++) {
         uint64_t scratch_row, image_row;
         if (!infinigpu_buffer_2d_row_offset(dev->fwd_scratch_size, 0,
                                             0, 0, 0, y, rb, rb, &scratch_row) ||
             !infinigpu_buffer_2d_row_offset(img->mem->map_size, img->mem_offset,
                                             0, 0, 0, y, img->row_pitch, rb, &image_row)) {
            mtx_unlock(&dev->fwd_scratch_mtx);
            return IGPU_REFUSE(dev, VK_ERROR_DEVICE_LOST,
                               "scratch writeback row %u escaped its mapped backing", y);
         }
         memcpy((char *)img->mem->map + image_row,
                (const char *)smap + scratch_row, rb);
      }
   }
   /* The scratch is the DEVICE'S, not this submit's: it stays mapped and alive for reuse. Only the
    * lock is released here. */
   mtx_unlock(&dev->fwd_scratch_mtx);
   if (igpu_perf_on) {
      igpu_perf_scratch_ns += os_time_get_nano() - t_scratch2;
      igpu_perf_record(IGPU_PERF_SCRATCH, igpu_perf_scratch_ns);
   }

   if (ret != 0)
      return IGPU_REFUSE(dev, VK_ERROR_DEVICE_LOST, "SUBMIT_FORWARDED failed (%d)", ret);
   return VK_SUCCESS;
}


/* How far into each stream the recorded draws actually reach — and, in the same pass, the
 * fail-closed refusal when that is further than the bound buffers can supply.
 *
 * ONE scan, because sizing and validating are the same question. They used to be two: the packer
 * sized itself by the bound buffers' CAPACITY and a separate scan afterwards decoded every index
 * again to check the draws fit. That is O(indices) twice per segment on the hot path, asking the
 * same thing both times — and it made the packer repack whole streaming buffers for draws that read
 * a few hundred vertices.
 *
 * `*vert_need` / `*inst_need` come back as the highest element each stream is fetched at, so the
 * caller can size the packed stream to min(capacity, need). Refusing here rather than after the
 * packing also means an overrunning draw is caught before a single byte is copied.
 *
 * Cost of the inner loop matters — it is per index, per segment — so nothing loop-invariant is left
 * inside it: the forwarded-span clamp becomes a k range computed once per draw, and the 16- vs
 * 32-bit index width picks the loop instead of being re-tested per element. An indexed draw reaches
 * whatever its index VALUES say (biased by the signed vertexOffset); a non-indexed one reaches
 * first+count; the instance stream is firstInstance+instanceCount either way. Indices past the
 * forwarded span are skipped — the host cannot read those either. */
static VkResult
infinigpu_draw_stream_span(struct infinigpu_device *dev, const struct infinigpu_cmd_buffer *cmd,
                           const uint8_t *idata, uint32_t nfwd, uint32_t idx_lo, uint32_t istride,
                           bool restart_on, uint32_t vert_cap, uint32_t inst_cap,
                           uint64_t *vert_need, uint64_t *inst_need, uint64_t *scanned)
{
   uint64_t vmax = 0, imax = 0, nscan = 0;

   for (uint32_t i = 0; i < cmd->draw_count; i++) {
      const struct infinigpu_draw *d = &cmd->draws[i];
      uint64_t need = 0;

      if (d->indexed) {
         /* Use the same subtraction-safe intersection as wire encoding. This keeps the bytes scanned
          * and the first/count pair sent to the host identical even at the u32 boundaries. */
         uint32_t scan_first, scan_count;
         if (!infinigpu_u32_index_span_rebase(d->first, d->count, idx_lo, nfwd,
                                              &scan_first, &scan_count))
            return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN, "invalid indexed draw span outputs");

         if (scan_count > 0) {
            const int32_t voff = d->vertex_offset;
            nscan += scan_count;
            /* PRIMITIVE RESTART (ABI 0.30): the type's maximum index is a strip terminator, not a
             * vertex reference, so it must not enter the span. Counting it did not render anything
             * wrong — it made `need` 65536 (or 4294967296), blew the capacity check below and refused
             * the WHOLE submit, so a mesh drawn with restart produced no picture at all. The sentinel
             * is only special when restart is ON; with it off, 0xFFFF is an ordinary index and a draw
             * that really reaches that far must still be caught. */
            if (istride == 4u) {
               const uint32_t *p32 = (const uint32_t *)idata;
               for (uint32_t k = 0; k < scan_count; k++) {
                  const uint32_t raw = p32[scan_first + k];
                  if (restart_on && raw == 0xFFFFFFFFu)
                     continue;
                  const int64_t vi = (int64_t)raw + voff;
                  if (vi >= 0 && (uint64_t)vi + 1u > need)
                     need = (uint64_t)vi + 1u;
               }
            } else {
               const uint16_t *p16 = (const uint16_t *)idata;
               for (uint32_t k = 0; k < scan_count; k++) {
                  const uint16_t raw = p16[scan_first + k];
                  if (restart_on && raw == 0xFFFFu)
                     continue;
                  const int64_t vi = (int64_t)raw + voff;
                  if (vi >= 0 && (uint64_t)vi + 1u > need)
                     need = (uint64_t)vi + 1u;
               }
            }
         }
      } else {
         need = (uint64_t)d->first + d->count;
      }

      /* Fail closed. Forwarding a draw that reaches past the gathered stream makes the host fetch
       * out of range, and Vulkan leaves that undefined — undefined here does not look like an error
       * on screen, it looks like plausible geometry. That is how a truncated glyph run once rendered
       * as a washed-out smear that grew with the text while everything before the cut drew correctly,
       * with nothing anywhere reporting a fault. */
      if (vert_cap && need > vert_cap)
         return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                          "cmdlist draw %u overruns the gathered vertex stream: needs %llu vertices, "
                          "the bound buffers supply %u (%s count=%u first=%u)",
                          i, (unsigned long long)need, vert_cap,
                          d->indexed ? "indexed" : "non-indexed", d->count, d->first);
      if (need > vmax)
         vmax = need;

      const uint32_t ic = d->instance_count ? d->instance_count : 1u;
      const uint64_t ineed = (uint64_t)d->first_instance + ic;
      if (inst_cap && ineed > inst_cap)
         return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                          "cmdlist draw %u overruns the gathered instance stream: needs %llu "
                          "instances, the bound buffers supply %u (firstInstance=%u count=%u)",
                          i, (unsigned long long)ineed, inst_cap, d->first_instance,
                          d->instance_count);
      if (ineed > imax)
         imax = ineed;
   }

   *vert_need = vmax;
   *inst_need = imax;
   *scanned = nscan;
   return VK_SUCCESS;
}

/* Does this command buffer supply vertex input the cmdlist gather can actually read?
 *
 * ONE spelling of the question, deliberately, because the previous arrangement had two and they
 * drifted. infinigpu_forward_current_pass() decided WHETHER to run the gather using its own
 * predicate while infinigpu_replay_cmdlist() decided whether the gather SUCCEEDED using a
 * different one, and the routing side kept being wrong in a new way:
 *
 *   - originally `p->vertex_stride > 0 && cmd->vbuf`, which asks the pipeline for the stride.
 *     We advertise EXT_extended_dynamic_state, so zink declares
 *     VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE and that static field is ALWAYS zero; the
 *     live stride arrives per draw in vkCmdBindVertexBuffers2::pStrides. Decoded into
 *     cmd->vbuf_strides[] and honoured by the gather, but never by the gate that decides
 *     whether the gather runs.
 *   - then ABI 0.23 bolted on a per-instance-binding scan, because a pipeline whose only input
 *     is a per-instance binding also leaves binding 0's stride at zero (GSK's shape: the vertex
 *     shader derives quad corners from gl_VertexIndex and reads every real input per instance).
 *     That patched one symptom of the same wrong question.
 *
 * The consequence of getting it wrong is severe and silent: the draw falls to the Phase-1
 * bufferless op, which forwards no vertices, no descriptors and no texture, and unconditionally
 * clears the whole target. Mesa's u_blitter / util_gen_mipmap / format-conversion shaders bind a
 * SAMPLER and no uniform block, so on desktop GL — where Cogl lets the driver convert formats —
 * every converting upload landed as a flat clear.
 *
 * So the gate now asks the gather's own question: is there at least one attribute whose binding
 * has a bound, mapped buffer holding at least that attribute's first element? Stride does not
 * enter it. A stride-0 binding is a CONSTANT attribute, which supplies every element and is as
 * valid as any array. */
static bool
infinigpu_has_gatherable_vertex_input(const struct infinigpu_cmd_buffer *cmd,
                                      const struct infinigpu_pipeline *p)
{
   for (uint32_t a = 0; a < p->attr_count; a++) {
      /* Bounded at capture (infinigpu_pipeline.c drops attributes past INFINIGPU_MAX_VBINDINGS). */
      const uint32_t b = p->attrs[a].binding;
      const struct infinigpu_buffer *bb = cmd->vbufs[b];
      if (!bb || !bb->map)
         continue;
      uint64_t first_byte;
      if (!infinigpu_buffer_strided_relative_offset(bb->total_size, cmd->vbuf_offsets[b],
                                                     p->attrs[a].offset, 0, 0,
                                                     p->attrs[a].size, &first_byte))
         continue;   /* not even one element fits — the gather zero-fills it, it bounds nothing */
      return true;
   }
   return false;
}

/* DEBUG ONLY — summarise what a mapped guest region actually CONTAINS, so a trace can distinguish
 * "we forwarded the right buffer and it was blank" from "we forwarded the wrong buffer". Reading a
 * multi-megabyte texture in full on every draw would distort the very timings these traces explain,
 * so it walks a bounded, evenly spread sample (≤1024 words) and reports the first word, how many of
 * the sampled words are non-zero, and an order-sensitive xor. All-zero or a single repeated colour
 * are the two signatures worth telling apart, and both are visible in these three numbers.
 * Callers must gate on igpu_trace_enabled(); `base` may be NULL. */
static void
infinigpu_region_digest(const uint8_t *base, size_t bytes, char *out, size_t outlen)
{
   if (base == NULL || bytes < 4) {
      snprintf(out, outlen, "content=unmapped");
      return;
   }
   const size_t words = bytes / 4;
   const size_t step = words > 1024 ? words / 1024 : 1;
   uint32_t first = 0, nonzero = 0, sampled = 0, varied = 0, x = 0;
   memcpy(&first, base, sizeof first);
   for (size_t i = 0; i < words; i += step) {
      uint32_t w;
      memcpy(&w, base + i * 4, sizeof w);
      if (w != 0)
         nonzero++;
      /* `varied` is the one that separates "a solid fill" from "a rendered image". `nz` cannot: an
       * opaque buffer has a non-zero alpha byte in every pixel, so a window cleared to black and a
       * window full of gears both report nz = all. */
      if (w != first)
         varied++;
      x ^= w + (uint32_t)i;
      sampled++;
   }
   snprintf(out, outlen, "content=0x%08x nz=%u varied=%u/%u xor=0x%08x", first, nonzero, varied,
            sampled, x);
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
   /* 16-bit UNORM (ABI 0.21) — GL_EXT_texture_norm16's R16/RG16/RGBA16. The gather sizes its copy from
    * vk_format_get_blocksize (2/4/8 B), which agrees with tex_format::bytes_per_pixel by construction;
    * both sides must, or the texpix region and the host's read of it disagree. */
   case VK_FORMAT_R16_UNORM:                return INFINIGPU_TEX_FORMAT_R16_UNORM;
   case VK_FORMAT_R16G16_UNORM:             return INFINIGPU_TEX_FORMAT_R16G16_UNORM;
   case VK_FORMAT_R16G16B16A16_UNORM:       return INFINIGPU_TEX_FORMAT_R16G16B16A16_UNORM;
   /* ABI 0.25 — EXT_texture_integer (RGBA32 UINT/SINT, 16 B/px, renderable AND sampled) and
    * ARB_texture_compression_rgtc (BC4/BC5, sampled only, BLOCK-sized). See the tag definitions in
    * infinigpu_forwarded.h; the compressed four are the reason infinigpu_tex_format_image_bytes()
    * exists, since their byte size is not width*height*anything. */
   case VK_FORMAT_R32G32B32A32_UINT:        return INFINIGPU_TEX_FORMAT_R32G32B32A32_UINT;
   case VK_FORMAT_R32G32B32A32_SINT:        return INFINIGPU_TEX_FORMAT_R32G32B32A32_SINT;
   case VK_FORMAT_BC4_UNORM_BLOCK:          return INFINIGPU_TEX_FORMAT_BC4_UNORM;
   case VK_FORMAT_BC4_SNORM_BLOCK:          return INFINIGPU_TEX_FORMAT_BC4_SNORM;
   case VK_FORMAT_BC5_UNORM_BLOCK:          return INFINIGPU_TEX_FORMAT_BC5_UNORM;
   case VK_FORMAT_BC5_SNORM_BLOCK:          return INFINIGPU_TEX_FORMAT_BC5_SNORM;
   default:                             return INFINIGPU_TEX_FORMAT_UNSUPPORTED;
   }
}

/* Byte size of a `width` x `height` guest texture in wire-tag `tag`. Correct for the ABI 0.25
 * block-compressed tags AND every uncompressed one; `0` for an unknown tag (fail closed).
 *
 * This exists because the gather's usual sizing — `width * height * vk_format_get_blocksize(fmt)` — is
 * silently, catastrophically wrong for a compressed format: `vk_format_get_blocksize` returns the size
 * of a 4x4 BLOCK (8 or 16 B), not of a pixel, so that product overstates a BC4 image by 16x. It also
 * rounds UP to whole blocks, which a naive `w*h/16` would not: a 6x6 BC4 image is 2x2 blocks = 32 B.
 * Mirrors infinigpu_abi::wire::tex_format::image_bytes exactly — the two MUST agree or the texpix
 * region the guest carves and the region the host reads disagree. */
/* `true` for the ABI 0.25 block-compressed tags, whose rows are blocks rather than pixels. */
static bool
infinigpu_tex_format_is_block_compressed(uint32_t tag)
{
   return tag == INFINIGPU_TEX_FORMAT_BC4_UNORM || tag == INFINIGPU_TEX_FORMAT_BC4_SNORM ||
          tag == INFINIGPU_TEX_FORMAT_BC5_UNORM || tag == INFINIGPU_TEX_FORMAT_BC5_SNORM;
}

static uint64_t
infinigpu_tex_format_image_bytes(uint32_t tag, uint32_t width, uint32_t height)
{
   uint32_t block_bytes;
   switch (tag) {
   case INFINIGPU_TEX_FORMAT_BC4_UNORM:
   case INFINIGPU_TEX_FORMAT_BC4_SNORM: block_bytes = 8; break;
   case INFINIGPU_TEX_FORMAT_BC5_UNORM:
   case INFINIGPU_TEX_FORMAT_BC5_SNORM: block_bytes = 16; break;
   default: block_bytes = 0; break;
   }
   if (block_bytes != 0) {
      uint64_t bw = ((uint64_t)width + 3) / 4;
      uint64_t bh = ((uint64_t)height + 3) / 4;
      return bw * bh * block_bytes;
   }

   uint32_t bpp;
   switch (tag) {
   case INFINIGPU_TEX_FORMAT_R8_UNORM: bpp = 1; break;
   case INFINIGPU_TEX_FORMAT_R8G8_UNORM:
   case INFINIGPU_TEX_FORMAT_R16_SFLOAT:
   case INFINIGPU_TEX_FORMAT_R16_UNORM: bpp = 2; break;
   case INFINIGPU_TEX_FORMAT_RGBA8_UNORM:
   case INFINIGPU_TEX_FORMAT_R8G8B8A8_SRGB:
   case INFINIGPU_TEX_FORMAT_R32_SFLOAT:
   case INFINIGPU_TEX_FORMAT_R16G16_SFLOAT:
   case INFINIGPU_TEX_FORMAT_B10G11R11_UFLOAT:
   case INFINIGPU_TEX_FORMAT_A2B10G10R10_UNORM:
   case INFINIGPU_TEX_FORMAT_E5B9G9R9_UFLOAT:
   case INFINIGPU_TEX_FORMAT_R8G8B8A8_SNORM:
   case INFINIGPU_TEX_FORMAT_B8G8R8A8_UNORM:
   case INFINIGPU_TEX_FORMAT_B8G8R8A8_SRGB:
   case INFINIGPU_TEX_FORMAT_R16G16_UNORM: bpp = 4; break;
   case INFINIGPU_TEX_FORMAT_R16G16B16A16_SFLOAT:
   case INFINIGPU_TEX_FORMAT_R32G32_SFLOAT:
   case INFINIGPU_TEX_FORMAT_R16G16B16A16_UNORM: bpp = 8; break;
   case INFINIGPU_TEX_FORMAT_R32G32B32A32_SFLOAT:
   case INFINIGPU_TEX_FORMAT_R32G32B32A32_UINT:
   case INFINIGPU_TEX_FORMAT_R32G32B32A32_SINT: bpp = 16; break;
   default: return 0;
   }
   return (uint64_t)width * (uint64_t)height * bpp;
}

/* Bytes occupied by a `width` x `height` texture in wire-tag `tag` whose rows are `row_pitch` bytes
 * apart (ABI 0.27); `row_pitch == 0` ⇒ tightly packed, i.e. exactly infinigpu_tex_format_image_bytes.
 * `0` for an unknown tag (fail closed).
 *
 * The pitched size is what the guest must MEASURE — a padded texture occupies `pitch * rows`, which is
 * strictly more than the packed size, and registering the packed length as the host blob would leave
 * the host reading the last rows out of whatever follows the buffer. Mirrors
 * infinigpu_abi::wire::tex_format::image_bytes_pitched byte for byte. */
static uint64_t
infinigpu_tex_format_image_bytes_pitched(uint32_t tag, uint32_t width, uint32_t height,
                                         uint32_t row_pitch)
{
   if (row_pitch == 0)
      return infinigpu_tex_format_image_bytes(tag, width, height);
   /* An unknown tag has no size at all — keep failing closed rather than trusting a pitch for a
    * format neither side can name. */
   if (infinigpu_tex_format_image_bytes(tag, 1, 1) == 0)
      return 0;
   const uint64_t rows = infinigpu_tex_format_is_block_compressed(tag)
                            ? ((uint64_t)height + 3) / 4
                            : (uint64_t)height;
   return (uint64_t)row_pitch * rows;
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
   /* ABI 0.25: a BLOCK-COMPRESSED tag is now a real, mappable texture format, but it is NEVER a legal
    * render target — the ICD reports no COLOR_ATTACHMENT feature for the BC family precisely because
    * neither we nor the A5000 can rasterize into compressed blocks. Fold it to the default rather than
    * naming it here, so that even if some path reached this with a compressed image the host is asked
    * for a target it can actually create instead of failing render-pass creation (DEVICE_LOST). */
   if (!infinigpu_tex_format_is_color_target(tag))
      return INFINIGPU_TEX_FORMAT_RGBA8_UNORM;
   return tag;
}

/* ---- ABI 0.24 SEGMENT BATCHING -----------------------------------------------------------------
 *
 * ONE guest render pass = ONE ioctl, instead of one per state change.
 *
 * The ICD cuts a pass into a SEGMENT per state change (infinigpu_state_differs), and ABI 0.18 already
 * made the host keep that pass's colour target RESIDENT across them — so a mid-pass segment pays no
 * guest-RAM read and no write-back. What residency could not remove is that each segment was still its
 * own `DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED`: its own `dma_alloc_coherent` + `copy_from_user` in the
 * KMD, its own trapped doorbell with the vCPU parked, its own `vkQueueSubmit` on the host and its own
 * blocking fence wait. Measured live on this compositor that multiplier is ~8.7 segments per pass, and
 * the fixed cost it multiplies is ~0.9 ms of guest/KMD per-ioctl overhead plus ~0.7 ms of host
 * submit+fence — i.e. roughly half of a 1080p segment's cost is paid for BEING a separate submit.
 *
 * The accumulator below collects consecutive segments' already-encoded payloads into one batch buffer
 * and issues a single ioctl. Three invariants keep it sound, and each is enforced here rather than
 * assumed:
 *
 *  1. A BATCH NEVER SPANS A PASS BOUNDARY. The batch closes the moment a segment marked
 *     `last_in_pass` is committed, and it is flushed before anything else runs. Crossing the boundary
 *     would put pass A's write-back and pass B's guest-RAM preload in ONE command buffer, so B would
 *     preload bytes the host has not written back yet — stale pixels, silently.
 *  2. A BATCH NEVER SPANS AN INTERVENING OPERATION. `infinigpu_replay_cmd_buffer` flushes before every
 *     upload/copy/image-copy op, so the ordered replay's record order is preserved exactly. (A copy is
 *     illegal inside a dynamic-rendering pass, so this can only fire between passes anyway — but the
 *     flush is unconditional so the property does not depend on that argument staying true.)
 *  3. THE PAYLOAD STAYS INSIDE WHAT THE KMD CAN STAGE. The KMD copies the whole payload into ONE
 *     physically-contiguous `dma_alloc_coherent` capped at IGPU_FWD_MAX_PAYLOAD (4 MiB). A batch is
 *     cut whenever the next segment's WORST-CASE encoded size would cross `budget` — an upper bound is
 *     used deliberately, so the check can run before the encode and can never be wrong in the
 *     dangerous direction.
 *
 * Every segment's bytes are byte-for-byte the payload it would have sent alone (its own op word, its
 * own load-op, its own pass-residency bits, its own tail). Batching changes WHERE the bytes travel,
 * never what they say — which is why the fallback (send them one at a time) is exact, and why
 * `INFINIGPU_ICD_BATCH=0` is a true A/B rather than a different renderer. */

struct infinigpu_batch {
   uint8_t *buf;                 /* header + sub-payloads; grown, never shrunk, freed at cmdbuf end */
   size_t cap;                   /* allocated bytes */
   size_t len;                   /* bytes used; also the (4-aligned) offset of the next sub-payload */
   uint32_t seg_lens[INFINIGPU_MAX_BATCH_SEGMENTS];
   uint32_t seg_count;
   /* The target every segment in the batch shares. A batch is one residency window, so this is one
    * image by construction; it is still compared on every add (a mismatch flushes) because "by
    * construction" is exactly the kind of claim that decays. */
   struct infinigpu_image *img;
   uint32_t width, height;
   bool closed;                  /* the last committed segment ended its pass ⇒ take no more */
   /* Config, read once per cmdbuf replay (see infinigpu_batch_init). */
   bool enabled;
   size_t budget;
   uint32_t max_segs;
};

/* Batching is on by default; the two knobs exist so the owner can A/B it and tune the byte budget
 * against the KMD's contiguous-allocation reality without a rebuild.
 *   INFINIGPU_ICD_BATCH=0        — off: every segment ships alone (the exact ABI 0.23 wire)
 *   INFINIGPU_ICD_BATCH_BYTES=n  — byte budget for one batch payload (default 2 MiB)
 *   INFINIGPU_ICD_BATCH_MAX=n    — segment cap (default/ceiling INFINIGPU_MAX_BATCH_SEGMENTS)
 *
 * The default budget is 2 MiB, not the KMD's full 4 MiB cap: the KMD stages the payload in ONE
 * physically-contiguous coherent buffer, and a 4 MiB request is an order-10 allocation that a
 * long-uptime, fragmented guest can genuinely fail. 2 MiB is order-9 — the same order the ~1 MiB
 * single-segment payloads already round up to today — so batching does not raise the allocation order
 * this driver has been running at. */
static void
infinigpu_batch_init(struct infinigpu_batch *b)
{
   memset(b, 0, sizeof *b);
   const char *off = getenv("INFINIGPU_ICD_BATCH");
   b->enabled = !(off && off[0] == '0');
   b->budget = 2u * 1024u * 1024u;
   const char *bb = getenv("INFINIGPU_ICD_BATCH_BYTES");
   if (bb) {
      unsigned long v = strtoul(bb, NULL, 10);
      /* Clamp into [64 KiB, 3.5 MiB]: below the floor a batch can rarely hold two segments (all cost,
       * no win), and the ceiling keeps headroom under the KMD's 4 MiB IGPU_FWD_MAX_PAYLOAD for the
       * submit_cmd header the KMD prepends. */
      if (v >= 64u * 1024u && v <= 3584u * 1024u)
         b->budget = (size_t)v;
   }
   b->max_segs = INFINIGPU_MAX_BATCH_SEGMENTS;
   const char *ms = getenv("INFINIGPU_ICD_BATCH_MAX");
   if (ms) {
      unsigned long v = strtoul(ms, NULL, 10);
      if (v >= 1u && v <= INFINIGPU_MAX_BATCH_SEGMENTS)
         b->max_segs = (uint32_t)v;
   }
}

/* Ship whatever the batch holds. A batch of ONE segment is deliberately sent as its plain
 * single-segment payload (no batch header at all) — that is the pre-0.24 wire byte for byte, so the
 * overwhelmingly common "a pass is one segment" case never pays for a feature it does not use, and
 * never depends on the host's batch decoder being right. Empty ⇒ no-op. */
static VkResult
infinigpu_batch_flush(struct infinigpu_device *dev, struct infinigpu_batch *b)
{
   if (b->seg_count == 0)
      return VK_SUCCESS;
   struct infinigpu_image *img = b->img;
   const uint32_t width = b->width, height = b->height;
   const uint32_t seg_count = b->seg_count;
   const size_t body_len = b->len;

   /* Reset BEFORE forwarding so an error path cannot leave a half-shipped batch behind to be sent
    * twice (the buffer itself is reused; only the bookkeeping resets). */
   b->seg_count = 0;
   b->len = INFINIGPU_BATCH_DATA_OFFSET;
   b->img = NULL;
   b->closed = false;

   if (seg_count == 1) {
      const uint32_t n = b->seg_lens[0];
      IGPU_PERF_COUNT(IGPU_CNT_IOCTLS, 1);
      return infinigpu_forward_to_image(dev, img, width, height,
                                        b->buf + INFINIGPU_BATCH_DATA_OFFSET, n);
   }

   if (infinigpu_encode_batch_header(b->buf, b->cap, width, height,
                                     infinigpu_render_target_format(img->vk.format),
                                     b->seg_lens, seg_count) == 0)
      return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN, "batch header did not fit (%u segments)", seg_count);

   IGPU_TRACE("batch: %u segments, %zuB -> one ioctl gem=%u %ux%u", seg_count, body_len,
              img->mem->gem_handle, width, height);
   IGPU_PERF_COUNT(IGPU_CNT_IOCTLS, 1);
   IGPU_PERF_COUNT(IGPU_CNT_BATCHES, 1);
   IGPU_PERF_COUNT(IGPU_CNT_BATCHED_SEGMENTS, seg_count);
   return infinigpu_forward_to_image(dev, img, width, height, b->buf, (uint32_t)body_len);
}

/* Reserve `cap` bytes for the next segment's payload, flushing first if it cannot join the open
 * batch. Returns the write pointer, or NULL if this segment must not be batched at all (batching
 * disabled, an image the batch path does not cover, or the allocation failed) — the caller then
 * mallocs its own payload and forwards it alone, which is always correct.
 *
 * `*err` carries a FAILED FLUSH out to the caller. Falling back to the unbatched path there would be
 * silent data loss: the flush's segments are gone, and only the one segment being encoded now would
 * reach the host. The caller aborts the submit instead, which is what every other host-side failure
 * in this file already does.
 *
 * The excluded image is the one that takes the SCRATCH DETOUR, not the sub-allocated one. That
 * detour decides whether to pre-seed the scratch by reading the payload's leading op word — which for
 * a batch is the batch op, not a segment's LOAD op — so it only works on the single-segment wire it
 * was written for. The exclusion used to be spelled `mem_offset != 0`, which was the same set only
 * because a sub-allocated image had no way to be rendered into directly; `bo_offset` gave it one, and
 * with it a compositor's sub-allocated surfaces batch like any other. What stays excluded is a
 * strided target or an old kernel module — exactly `!infinigpu_image_renders_direct`. */
static uint8_t *
infinigpu_batch_reserve(struct infinigpu_device *dev, struct infinigpu_batch *b,
                        struct infinigpu_image *img, uint32_t width, uint32_t height, size_t cap,
                        VkResult *err)
{
   *err = VK_SUCCESS;
   if (!b->enabled || !infinigpu_image_renders_direct(dev, img, width)) {
      /* This segment ships alone — but anything ALREADY batched has to reach the host first, or a
       * segment recorded later would overtake segments recorded earlier. The eager flush at
       * `last_in_pass` normally means the batch is empty here, so this costs nothing in practice; it
       * is the ordering guarantee written down instead of argued for. */
      *err = infinigpu_batch_flush(dev, b);
      return NULL;
   }

   if (b->seg_count > 0) {
      const bool boundary = b->closed || b->img != img || b->width != width || b->height != height;
      const bool full = b->seg_count >= b->max_segs;
      size_t projected = 0;
      const bool over = !infinigpu_size_aligned_append(b->len, cap, &projected) ||
                        projected > b->budget;
      if (boundary || full || over) {
         if (!boundary) {
            /* Not a pass boundary — the batch is being cut by a LIMIT. Which one is the control
             * counter for "is the byte budget the thing standing between us and one ioctl per pass?" */
            IGPU_PERF_COUNT(full ? IGPU_CNT_BATCH_CUT_FULL : IGPU_CNT_BATCH_CUT_BUDGET, 1);
         }
         *err = infinigpu_batch_flush(dev, b);
         if (*err != VK_SUCCESS)
            return NULL;
      }
   }

   /* A single segment larger than the whole budget still has to ship; it just ships alone (the batch
    * is empty at this point, so `len` is the header only and one segment always fits). */
   const size_t base = b->seg_count == 0 ? INFINIGPU_BATCH_DATA_OFFSET : b->len;
   size_t need = 0;
   if (!infinigpu_size_aligned_append(base, cap, &need))
      return NULL;
   if (need > b->cap) {
      size_t want = 0;
      if (!infinigpu_size_growth_capacity(b->cap, 256u * 1024u, need, &want))
         return NULL;
      uint8_t *nb = realloc(b->buf, want);
      if (!nb)
         return NULL;
      b->buf = nb;
      b->cap = want;
   }
   if (b->seg_count == 0) {
      b->len = INFINIGPU_BATCH_DATA_OFFSET;
      b->img = img;
      b->width = width;
      b->height = height;
      b->closed = false;
   }
   return b->buf + b->len;
}

/* Record the segment just encoded at the reserved offset. `last_in_pass` closes the batch: the next
 * segment belongs to a different pass and must not share this command buffer (invariant 1 above). */
static bool
infinigpu_batch_commit(struct infinigpu_batch *b, size_t n, bool last_in_pass)
{
   size_t end = 0;
   if (b->seg_count >= INFINIGPU_MAX_BATCH_SEGMENTS || n > UINT32_MAX ||
       !infinigpu_size_aligned_append(b->len, n, &end) || end > b->cap)
      return false;

   b->seg_lens[b->seg_count++] = (uint32_t)n;
   /* Sub-payloads start 4-aligned so the host's zerocopy reads of each one's VulkanWorkload and tail
    * are aligned; a cmdlist payload's length is not a multiple of 4 in general (two NUL-terminated
    * entry-point names). The pad bytes are already zero-initialised only by luck, so they are left
    * as-is deliberately: the host never reads them (it walks by the length array). */
   b->len = end;
   if (last_in_pass)
      b->closed = true;
   return true;
}

/* Phase-2b/2c: forward a real mesh (bound vertex/index buffers + multi-draw) via the command-list
 * encoder. The bound pipeline captured a non-zero vertex stride, so the app reads a vertex buffer;
 * we GATHER every attribute (across all bindings zink split them into) into one interleaved buffer,
 * build the attr/draw wire arrays, and encode — plus a bound descriptor set's sampled texture (Phase-2c). */
/* Resolve one face's stencil state into its wire form (ABI 0.33), applying the EDS1 rule per state.
 *
 * `dyn_live` is `pipeline->dynamic_mask & cmd->dyn_set_mask` — the states the pipeline declared
 * dynamic AND the app actually set. Each of the four groups is selected independently because Vulkan
 * gives each its own VK_DYNAMIC_STATE_*, and zink drives them unevenly: it declares STENCIL_REFERENCE
 * and STENCIL_COMPARE_MASK on every pipeline (glStencilFunc changes both per draw) while leaving the
 * ops in the pipeline unless glStencilOp is in play. Selecting them as one block would let a
 * never-set dynamic value overwrite a real static one.
 *
 * The four ops are packed here rather than at capture because the dynamic setters update them
 * independently — packing early would cost a read-modify-write on every vkCmdSetStencil* call. */
static void
infinigpu_resolve_stencil_face(struct StencilFaceWire *out,
                               const struct infinigpu_stencil_face *stat,
                               const struct infinigpu_stencil_face *dyn,
                               uint32_t dyn_live)
{
   const struct infinigpu_stencil_face *ops = (dyn_live & INFINIGPU_DYN_STENCIL_OP) ? dyn : stat;
   out->ops = (ops->fail_op & INFINIGPU_STENCIL_OP_MAX)
              | ((ops->pass_op & INFINIGPU_STENCIL_OP_MAX) << INFINIGPU_STENCIL_PASS_SHIFT)
              | ((ops->depth_fail_op & INFINIGPU_STENCIL_OP_MAX)
                 << INFINIGPU_STENCIL_DEPTH_FAIL_SHIFT)
              | ((ops->compare_op & INFINIGPU_DEPTH_CMP_ALWAYS) << INFINIGPU_STENCIL_COMPARE_SHIFT);
   out->compare_mask =
      (dyn_live & INFINIGPU_DYN_STENCIL_COMPARE_MASK) ? dyn->compare_mask : stat->compare_mask;
   out->write_mask =
      (dyn_live & INFINIGPU_DYN_STENCIL_WRITE_MASK) ? dyn->write_mask : stat->write_mask;
   out->reference =
      (dyn_live & INFINIGPU_DYN_STENCIL_REFERENCE) ? dyn->reference : stat->reference;
}

static VkResult
infinigpu_replay_cmdlist(struct infinigpu_device *dev, struct infinigpu_cmd_buffer *cmd,
                         struct infinigpu_pipeline *p,
                         const struct infinigpu_pipeline_stage *vs,
                         const struct infinigpu_pipeline_stage *fs,
                         struct infinigpu_image *img,
                         struct infinigpu_batch *batch)
{
   /* One SEGMENT of one guest render pass, end to end. The sub-spans below (vtxpack / idxcheck /
    * texgather / serialize / IOCTL) are subtracted from the segment total to leave `gather_other`,
    * so the stages sum to the whole and nothing hides in the remainder. */
   IGPU_PERF_T0(t_seg);
   uint64_t perf_vtx_ns = 0, perf_idx_ns = 0, perf_tex_ns = 0, perf_ser_ns = 0;
   uint64_t perf_indices = 0;

   const uint32_t width = img->vk.extent.width;
   const uint32_t height = img->vk.extent.height;
   float bg[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
   if (cmd->has_clear)
      for (int c = 0; c < 4; c++)
         bg[c] = cmd->clear_value.float32[c];

   const uint32_t topo = infinigpu_wire_topology(p->topology);

   /* ABI 0.30 PRIMITIVE RESTART, resolved beside the topology it belongs with. Same EDS1 rule as every
    * state below — the dynamic value wins only where the pipeline declared it dynamic AND the app
    * actually set it — but the select is one line, so it stays out of the pure
    * infinigpu_resolve_forwarded_state (whose signature the off-VM conformance crate pins), exactly as
    * the blend constants do.
    *
    * It is resolved THIS EARLY because the index-span scan below needs it: with restart on, the
    * sentinel index is not a vertex reference, and counting it as one made every strip appear to need
    * 65536 (or 4294967296) vertices and refused the whole submit. */
   const bool restart_on =
      (p->dynamic_mask & cmd->dyn_set_mask & INFINIGPU_DYN_PRIMITIVE_RESTART)
         ? (cmd->dyn_primitive_restart != VK_FALSE)
         : p->primitive_restart;
   const uint32_t input_flags = restart_on ? INFINIGPU_INPUT_PRIMITIVE_RESTART : 0u;

   /* Vertex source: a MESH binds vertex buffer(s); a BUFFERLESS draw (attr_count==0, e.g. vkcube pulling
    * vertices from a UBO by gl_VertexIndex) binds none — vdata=NULL, vlen=0, and the shader reads the
    * forwarded UBO/SSBO captured below. The host's replay builds an empty vertex-input for stride==0.
    *
    * GATHER: zink maps each GL attribute to its own Vulkan binding (position→binding 0, colour→binding
    * 1, …), so we cannot forward "binding 0" and call it done — every other attribute would read zero.
    * Instead we repack ALL attributes from their source bindings/buffers into TWO tightly-interleaved
    * streams with a synthesized layout the host replays unchanged. `packed_off[a]` is attribute a's
    * offset inside ONE ELEMENT OF ITS STREAM; `packed_stride`/`inst_stride` are the two element sizes.
    * We gather the most whole elements EVERY referenced binding can supply (mirrors the old whole-buffer
    * capture, so any firstVertex / index / vertexOffset / firstInstance the draws use stays in range). A
    * binding with no bound buffer or a zero stride contributes a ZEROED attribute rather than failing
    * the whole draw.
    *
    * ---- TWO STREAMS: PER-VERTEX AND PER-INSTANCE (ABI 0.23) ------------------------------------
    *
    * An attribute's binding may be VK_VERTEX_INPUT_RATE_INSTANCE, in which case ONE element feeds a
    * whole instance and is selected by `firstInstance + instance`, not by the vertex index. Until GTK4
    * arrived nothing here ever produced that: zink emits per-vertex bindings only, so packing one
    * element per vertex was right for every client this driver had. GSK does the opposite — every
    * operation of a frame is
    *     vkCmdDraw(6, n_ops, 0, op_index)                  (gsk/gpu/gskgpushaderop.c:138)
    * with the operation's geometry in PER-INSTANCE attributes and firstInstance selecting the
    * operation. Packed per-vertex from element 0 the whole window collapses onto one operation's data.
    * Not GTK-specific either: zink maps glVertexAttribDivisor onto a per-instance binding too, and we
    * advertise EXT_vertex_attribute_divisor — so instanced arrays were advertised and silently corrupt.
    *
    * FLATTENING IS A DEAD END — DO NOT RE-TRY IT. The obvious trick is to erase instancing: emit
    * count*instance_count real vertices, each carrying its own per-vertex attributes plus its
    * instance's per-instance ones, and forward ONE non-instanced draw. For a LIST topology that
    * reproduces the same primitives, and GSK uses TRIANGLE_LIST — so it looks safe, and it was
    * implemented and measured. It is WRONG, because GSK derives the quad corner from the vertex index
    * itself:
    *     const vec2 offsets[6] = ...;
    *     vec2 pos = mix (rect_bounds(r).xy, rect_bounds(r).zw, offsets[GSK_VERTEX_INDEX]);
    *                                                       (gsk/gpu/shaders/common.glsl:45-63)
    * and border_get_position does GSK_VERTEX_INDEX / 6u and % 6u (:72-73). Vulkan gives every instance
    * the SAME gl_VertexIndex range (firstVertex .. firstVertex+count-1); flattening makes it run
    * continuously across instances, so offsets[] is indexed out of bounds for every instance after the
    * first. On screen: the first glyph of each label draws correctly and the rest come out as solid
    * blocks, and solid-colour fills collapse to nothing. For a NON-INDEXED draw the vertex-fetch offset
    * and gl_VertexIndex are THE SAME NUMBER in Vulkan, so no arrangement of one packed buffer can
    * separate them. The fix has to be — and now is — a real instanced draw on the host.
    *
    * So: attributes are partitioned by their binding's input rate, packed into their own stream, and
    * each VertexAttrWire carries INFINIGPU_ATTR_PER_INSTANCE to say which. A command list may have BOTH
    * streams, only the vertex one (every client before GTK4), or only the instance one (GSK, whose
    * vertex shader has no per-vertex inputs at all — then packed_stride/vlen are 0, which the wire
    * already spells as "no vertex buffer"). The instance stream is indexed ABSOLUTELY: element k is
    * instance k, so packing starts at 0 and firstInstance is forwarded verbatim. */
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
   /* ABI 0.23 per-INSTANCE stream, the exact mirror of the three above. All zero ⇒ no instance stream,
    * which is the pre-0.23 payload byte for byte. */
   const uint8_t *instdata = NULL;
   uint32_t instlen = 0;
   uint32_t inst_stride = 0;
   uint8_t *packed_inst = NULL;
   /* How many whole elements the gather could supply for each stream. 0 ⇒ that stream is absent (the
    * pipeline declares no attribute at that rate); the overrun checks below skip an absent stream. */
   uint32_t max_vert = 0;
   uint32_t max_inst = 0;
   /* INDEX SPAN, resolved BEFORE the vertex gather because the gather now needs it.
    *
    * It used to sit after the packing, which is why the vertex side never got the treatment the
    * index side did right below: with no index data in hand yet, the packer had nothing to bound
    * itself by and fell back to the bound buffers' capacity. Moving this up is the whole enabler.
    * Self-contained — it reads only cmd->draws / cmd->ibuf / cmd->index_type — so nothing it needs
    * is computed later, and at this point `packed`/`packed_inst` are still NULL, which is why its
    * error path no longer frees them. */
   bool any_indexed = false;
   for (uint32_t i = 0; i < cmd->draw_count; i++)
      if (cmd->draws[i].indexed) {
         any_indexed = true;
         break;
      }
   const uint8_t *idata = NULL;
   uint32_t ilen = 0;
   /* INDEX SPAN (perf): the element the forwarded index data STARTS at. Every indexed draw's wire
    * `first` is rebased by it, the overrun scan below addresses through it, and it is the ONE number
    * all three derive from — so the scan and the wire cannot disagree about which bytes were sent. */
   uint32_t idx_lo = 0;
   const uint32_t istride = (cmd->index_type == INFINIGPU_INDEX_TYPE_U32) ? 4u : 2u;
   if (any_indexed) {
      struct infinigpu_buffer *ib = cmd->ibuf;
      if (!ib || !ib->map || cmd->ibuf_offset >= ib->total_size) {
         return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN, "indexed draw without a valid index buffer");
      }
      const uint8_t *ibase = (const uint8_t *)ib->map + cmd->ibuf_offset;
      const uint64_t iavail = ib->total_size - cmd->ibuf_offset;
      const uint64_t navail = iavail / istride;   /* whole index elements the buffer can supply */

      /* FORWARD ONLY THE SPAN THE DRAWS TOUCH, not the whole bound buffer.
       *
       * This used to be `ilen = navail * istride` — every byte from the bind offset to the end of the
       * buffer, on EVERY segment, however few indices the draws read. zink hands out one large
       * streaming index buffer and sub-allocates draws inside it, so that was a measured **1 048 576 B
       * per segment — 99.3 % of the whole forwarded payload** — re-sent ~8× per render pass through a
       * guest malloc, the KMD's physically-contiguous `dma_alloc_coherent` + `copy_from_user`, and the
       * host decode. It also throttled ABI 0.24 segment batching to one segment per batch, because a
       * 1 MiB segment does not fit a 2 MiB batch twice.
       *
       * The span is `[min(first), max(first + count))` over the segment's INDEXED draws, in elements.
       * Nothing on the wire had to change: `DrawCmdWire::first` has always been an offset into the
       * forwarded index data, and that data simply used to start at element 0. The host binds the
       * forwarded buffer at offset 0 and passes `first` as `firstIndex`, so rebasing here is exactly
       * equivalent — and `vertex_offset` is untouched, because it biases the fetched VERTEX index, not
       * the position in the index buffer.
       *
       * A draw with `count == 0` is skipped (it reads nothing, and letting it drag `lo` down would
       * widen the span for no reason); its wire `first` is clamped below so the rebase cannot wrap.
       * Draws with disjoint ranges give one min/max span covering the gap — correct, never less than
       * what the draws need, and `idx_full_bytes` vs `idx_bytes` is the counter that says whether that
       * is ever pathological in practice. */
      uint64_t lo = UINT64_MAX, hi = 0;
      for (uint32_t i = 0; i < cmd->draw_count; i++) {
         const struct infinigpu_draw *d = &cmd->draws[i];
         if (!d->indexed || d->count == 0)
            continue;
         if (d->first < lo)
            lo = d->first;
         const uint64_t end = (uint64_t)d->first + d->count;
         if (end > hi)
            hi = end;
      }
      if (lo == UINT64_MAX)   /* every indexed draw is empty ⇒ nothing to forward */
         lo = hi = 0;
      /* Clamp into what the buffer actually holds: an index past it is unreadable by the host too, and
       * the overrun scan below stops at the same boundary (it reads through this very span). */
      if (lo > navail)
         lo = navail;
      if (hi > navail)
         hi = navail;
      if (hi < lo)
         hi = lo;
      size_t index_span_bytes;
      if (lo > UINT32_MAX ||
          !infinigpu_u32_wire_product_fits(hi - lo, istride, &index_span_bytes))
         return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                            "packed index span exceeds the u32 wire representation");

      idx_lo = (uint32_t)lo;
      idata = ibase + (size_t)lo * istride;
      ilen = (uint32_t)index_span_bytes;
      if (igpu_perf_on) {
         /* What the pre-span encoder would have sent, so the ratio is readable straight off the
          * report rather than inferred. */
         igpu_perf_count(IGPU_CNT_IDX_FULL_BYTES, navail * istride);
      }
   }

   struct VertexAttrWire attrs[INFINIGPU_MAX_ATTRS];
   if (p->attr_count > 0) {
      uint32_t packed_off[INFINIGPU_MAX_ATTRS];
      uint32_t asize[INFINIGPU_MAX_ATTRS];
      bool per_inst[INFINIGPU_MAX_ATTRS];
      uint32_t vert_attr_count = 0, inst_attr_count = 0;
      for (uint32_t a = 0; a < p->attr_count; a++) {
         /* The pipeline's captured VkVertexInputBindingDescription::inputRate — the fact this driver
          * used to read nowhere at all. */
         per_inst[a] = p->binding_instance_rate[p->attrs[a].binding];
         asize[a] = p->attrs[a].size;
         uint32_t next_stride;
         if (per_inst[a]) {
            if (!infinigpu_u32_aligned_stride_append(inst_stride, asize[a], &packed_off[a],
                                                      &next_stride))
               return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                                  "instance attribute layout exceeds the u32 wire stride");
            inst_stride = next_stride;
            inst_attr_count++;
         } else {
            if (!infinigpu_u32_aligned_stride_append(packed_stride, asize[a], &packed_off[a],
                                                      &next_stride))
               return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                                  "vertex attribute layout exceeds the u32 wire stride");
            packed_stride = next_stride;
            vert_attr_count++;
         }
      }

      /* How many whole elements each attribute can supply, minimised per STREAM. The last element needs
       * only `offset + attr.offset + size` bytes, NOT a trailing full stride — a tightly-packed buffer
       * ends exactly at the last attribute's final byte, so counting whole strides would drop that
       * element (e.g. a colour binding at bind-offset 8, stride 20 in a 60 B buffer holds 3 vec3s, not
       * 2). An attribute whose binding is unbound/too small doesn't bound the count — it is zero-filled.
       *
       * A stride-0 binding is NOT unbound: Vulkan defines `stride == 0` as a CONSTANT attribute —
       * every element fetches the same bytes at `bufferOffset + attr.offset`. zink emits exactly that
       * for a GL attribute with no per-vertex array behind it (`glVertexAttrib4f` / Cogl's constant
       * colour + point-size attributes: `zink_bind_vertex_buffers` binds the real buffer with
       * `pStrides[b] = 0`). Treating it as "unbound → zero-fill" made every such attribute arrive as
       * (0,0,0,0) — a black, zero-sized primitive — which is what the mutter Cogl conformance suite
       * caught in test-primitive / test-point-size / test-point-sprite / test-wrap-modes and friends.
       * Such a binding bounds NOTHING (it can supply any number of elements), so it must not enter the
       * min() below; it only has to fit its single element. */
      uint32_t stream_max[2] = { UINT32_MAX, UINT32_MAX };   /* [0] = per-vertex, [1] = per-instance */
      /* Same helper the routing gate used to get here, so "we chose this path" and "this path can
       * run" can never disagree again. The loop below only sizes the streams. */
      const bool any_valid = infinigpu_has_gatherable_vertex_input(cmd, p);
      for (uint32_t a = 0; a < p->attr_count; a++) {
         const int s = per_inst[a] ? 1 : 0;
         uint32_t b = p->attrs[a].binding;
         struct infinigpu_buffer *bb = cmd->vbufs[b];
         uint32_t bstride = cmd->vbuf_strides[b] ? cmd->vbuf_strides[b] : p->binding_stride[b];
         if (!bb || !bb->map)
            continue;
         uint64_t first_byte;
         if (!infinigpu_buffer_strided_relative_offset(bb->total_size, cmd->vbuf_offsets[b],
                                                        p->attrs[a].offset, 0, 0,
                                                        asize[a], &first_byte))
            continue;   /* not even one element of this attribute fits — zero-fill it */
         if (bstride == 0)
            continue;   /* constant attribute: supplies every element, bounds none */
         uint32_t vc = (uint32_t)((bb->total_size - first_byte - asize[a]) / bstride) + 1u;
         /* ATTRIBUTE DIVISOR (VK_EXT_vertex_attribute_divisor): an instance-rate binding with divisor
          * D advances one element every D instances, so E elements feed D*E INSTANCES — and this
          * capacity is counted in instances, the unit `firstInstance + instanceCount` is in. Without
          * the scale a perfectly valid divisor-4 draw looks like it overruns by 4x and is refused.
          * Divisor 0 (vertexAttributeInstanceRateZeroDivisor) means every instance reads element 0,
          * so one element feeds any number of them. Saturating: a large divisor must not wrap the
          * capacity down into "too small". */
         if (per_inst[a]) {
            const uint32_t div = p->binding_divisor[b];
            if (div == 0)
               vc = UINT32_MAX;
            else if (div > 1)
               vc = (vc > UINT32_MAX / div) ? UINT32_MAX : vc * div;
         }
         /* The inputs to the capacity, not just the result. When a draw is refused for overrunning a
          * stream, the only question that matters is whether the bound buffer is genuinely too small
          * or whether we mis-recorded its extent — and that is decided by these five numbers, which
          * are otherwise nowhere in the log. Traced for every attribute so the limiting one (the min
          * below) can be identified by inspection. */
         IGPU_TRACE("cap attr%u bind=%u rate=%s: buf_size=%llu vbuf_off=%llu attr_off=%u asize=%u "
                    "stride=%u -> supplies %u", a, b, s ? "instance" : "vertex",
                    (unsigned long long)bb->total_size,
                    (unsigned long long)cmd->vbuf_offsets[b], p->attrs[a].offset,
                    asize[a], bstride, vc);
         if (vc < stream_max[s])
            stream_max[s] = vc;
      }
      /* A stream nothing bounded (every attribute constant, or none of them bound) takes its element
       * count from the DRAWS — the highest element any draw reads. Indexed draws index the vertex
       * buffer with values we do not decode here; a constant attribute reads the same bytes for all of
       * them, so one packed element per recorded index is enough. The instance side is the same rule
       * one index space over: `firstInstance + instanceCount`. */
      if (stream_max[0] == UINT32_MAX) {
         uint64_t need = 0;
         for (uint32_t i = 0; i < cmd->draw_count; i++) {
            uint64_t hi = (uint64_t)cmd->draws[i].first + cmd->draws[i].count;
            if (hi > need)
               need = hi;
         }
         stream_max[0] = need ? (uint32_t)(need > UINT32_MAX ? UINT32_MAX : need) : 1u;
      }
      if (stream_max[1] == UINT32_MAX) {
         uint64_t need = 0;
         for (uint32_t i = 0; i < cmd->draw_count; i++) {
            /* instance_count 0 draws nothing, but the host normalizes it to 1 (a pre-0.23 convenience
             * for payloads that left the field zero), so size the stream for what the host will fetch. */
            const uint32_t ic = cmd->draws[i].instance_count ? cmd->draws[i].instance_count : 1u;
            uint64_t hi = (uint64_t)cmd->draws[i].first_instance + ic;
            if (hi > need)
               need = hi;
         }
         stream_max[1] = need ? (uint32_t)(need > UINT32_MAX ? UINT32_MAX : need) : 1u;
      }
      /* PACK ONLY THE ELEMENTS THE DRAWS TOUCH, not everything the bound buffers could supply.
       *
       * `stream_max` above is a CAPACITY — how many elements each bound buffer holds. Sizing the
       * packed stream by it meant repacking the whole vertex buffer on every segment however few
       * vertices the draws read, and zink hands out one large streaming buffer and sub-allocates
       * draws inside it. Measured on glxgears: 6 draws per submit reading ~220 indices each, and
       * 6 291 396 B of vtx_bytes per submit — a 1 MiB calloc + memcpy + serialize + DMA per segment
       * for ~7 KB of geometry, ~150x more work than the draws asked for. That is the whole reason
       * a 300x300 spinning gear ran at 20 fps: submit(total) mean 28.9 ms against a 350 µs idle gap,
       * i.e. the driver, not the app, owned the frame.
       *
       * This is EXACTLY the fix the index side already carries a few lines up (see its comment: the
       * same 1 MiB per segment, "99.3 % of the whole forwarded payload"). The vertex side simply
       * never got it, because the index span it needs to bound itself by was resolved after the
       * packing — which is why that block just moved above this one.
       *
       * The bound is the highest element any recorded draw can reach, computed by the same rules the
       * fail-closed overrun scan uses further down: a non-indexed draw touches [first, first+count),
       * an indexed one touches whatever its index VALUES say (biased by vertexOffset), and the
       * instance stream is [firstInstance, firstInstance+instanceCount). Taking the min with the
       * capacity keeps the scan's guarantee intact and unchanged: if the draws need more than the
       * buffers hold, max_vert stays at the capacity and the scan still refuses the submit. */

      uint64_t draw_vert_need = 0, draw_inst_need = 0;
      IGPU_PERF_T0(t_idx);
      {
         VkResult sr = infinigpu_draw_stream_span(dev, cmd, idata, idata ? ilen / istride : 0u,
                                                  idx_lo, istride, restart_on,
                                                  vert_attr_count ? stream_max[0] : 0u,
                                                  inst_attr_count ? stream_max[1] : 0u,
                                                  &draw_vert_need, &draw_inst_need, &perf_indices);
         if (sr != VK_SUCCESS)
            return sr;
      }
      if (igpu_perf_on) {
         perf_idx_ns = os_time_get_nano() - t_idx;
         igpu_perf_record(IGPU_PERF_IDXCHK, perf_idx_ns);
         igpu_perf_count(IGPU_CNT_INDICES, perf_indices);
         igpu_perf_count(IGPU_CNT_DRAWS, cmd->draw_count);
      }
      max_vert = vert_attr_count ? stream_max[0] : 0u;
      max_inst = inst_attr_count ? stream_max[1] : 0u;
      /* min(capacity, what the draws reach). The span scan already refused anything above capacity,
       * so this only ever shrinks — never below what a draw will fetch. */
      if (max_vert && draw_vert_need < max_vert)
         max_vert = (uint32_t)draw_vert_need;
      if (max_inst && draw_inst_need < max_inst)
         max_inst = (uint32_t)draw_inst_need;
      if (!any_valid || (vert_attr_count && max_vert == 0) || (inst_attr_count && max_inst == 0))
         return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN, "cmdlist draw without a valid vertex buffer");

      size_t total, itotal;
      if (!infinigpu_u32_wire_product_fits(max_vert, packed_stride, &total) ||
          !infinigpu_u32_wire_product_fits(max_inst, inst_stride, &itotal))
         return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                            "packed vertex stream exceeds allocation or u32 wire length");
      IGPU_PERF_T0(t_vtx);
      /* unbound / clamped attributes read as zero (fail-safe, never garbage) */
      if (total) {
         packed = calloc(1, total);
         if (!packed)
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      if (itotal) {
         packed_inst = calloc(1, itotal);
         if (!packed_inst) {
            free(packed);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
      }
      for (uint32_t a = 0; a < p->attr_count; a++) {
         attrs[a].location = p->attrs[a].location;
         attrs[a].format = p->attrs[a].format;
         attrs[a].offset = packed_off[a];
         /* ABI 0.23: which STREAM the host must fetch this attribute from. 0 ⇒ per-vertex binding 0,
          * the only thing this wire could express before, so a per-vertex-only list is unchanged. */
         attrs[a].flags = per_inst[a] ? INFINIGPU_ATTR_PER_INSTANCE : 0u;
         uint32_t b = p->attrs[a].binding;
         struct infinigpu_buffer *bb = cmd->vbufs[b];
         uint32_t bstride = cmd->vbuf_strides[b] ? cmd->vbuf_strides[b] : p->binding_stride[b];
         uint8_t *dst = per_inst[a] ? packed_inst : packed;
         const uint32_t nelem = per_inst[a] ? max_inst : max_vert;
         const uint32_t dstride = per_inst[a] ? inst_stride : packed_stride;
         /* Traced BEFORE the zero-fill guard, so the journal shows the attributes that were left at
          * zero (buf=(nil) or bstride=0) as well as the ones that gathered — that is what settles "are
          * the texture coordinates actually zero?" without a screen. `rate` is what proves an instanced
          * app's geometry took the instance stream rather than being read per vertex from element 0. */
         IGPU_TRACE("attr%u loc=%u fmt=%u bind=%u buf=%p bstride=%u srcoff=%u size=%u packed_off=%u rate=%s n=%u",
                    a, p->attrs[a].location, p->attrs[a].format, b, (void *)bb, bstride,
                    p->attrs[a].offset, asize[a], packed_off[a],
                    per_inst[a] ? "instance" : "vertex", nelem);
         if (!bb || !bb->map || !dst)
            continue;   /* attribute left zeroed */
         const uint8_t *map = (const uint8_t *)bb->map;
         /* ATTRIBUTE DIVISOR: the packed instance stream always holds ONE element per instance (that
          * is what the host binds it as), so the divisor is applied on the READ side — instance `e`
          * fetches source element `e / D`, which is exactly the fetch the GPU would have done. D == 0
          * pins every instance to element 0. Per-vertex attributes have no divisor and use `e`. */
         const uint32_t adiv = per_inst[a] ? p->binding_divisor[b] : 1u;
         /* bstride == 0 ⇒ constant attribute: `e * 0` keeps `src` pinned at the one element, which
          * replicates it into every packed element — exactly the fetch the GPU would have done. */
         for (uint32_t e = 0; e < nelem; e++) {
            const uint32_t se = (adiv == 0u) ? 0u : (adiv == 1u ? e : e / adiv);
            uint64_t src_offset;
            if (!infinigpu_buffer_strided_relative_offset(bb->total_size,
                                                           cmd->vbuf_offsets[b],
                                                           p->attrs[a].offset, se, bstride,
                                                           asize[a], &src_offset))
               continue;   /* clamp: never form or read an address past the source buffer */
            memcpy(dst + (size_t)e * dstride + packed_off[a], map + src_offset, asize[a]);
         }
         /* What the four corners of a composite quad ACTUALLY are, read back out of the packed
          * stream. A shader that derives its texture coordinates from the vertex position turns a
          * degenerate quad into a single-texel sample, which on screen is a flat rectangle — the same
          * picture a missing texture produces, and the only way to tell them apart is to look. */
         if (igpu_trace_enabled() && asize[a] == 8 && nelem <= 8) {
            char v[128];
            int off = 0;
            for (uint32_t e = 0; e < nelem && off < (int)sizeof v - 24; e++) {
               float xy[2] = { 0 };
               memcpy(xy, dst + (size_t)e * dstride + packed_off[a], sizeof xy);
               off += snprintf(v + off, sizeof v - off, "(%.1f,%.1f)", xy[0], xy[1]);
            }
            IGPU_TRACE("attr%u verts %s", a, v);
         }
      }
      vdata = packed;
      vlen = (uint32_t)total;
      instdata = packed_inst;
      instlen = (uint32_t)itotal;
      if (igpu_perf_on) {
         perf_vtx_ns = os_time_get_nano() - t_vtx;
         igpu_perf_record(IGPU_PERF_VTXPACK, perf_vtx_ns);
         igpu_perf_count(IGPU_CNT_VTX_BYTES, (uint64_t)vlen + instlen);
      }
   }

   /* Index buffer: forwarded only if a draw is indexed (the host treats index presence as global,
    * so a command buffer must not mix indexed and non-indexed draws — content rarely does). */

   /* The overrun scan that used to live here is gone: infinigpu_draw_stream_span above answers
    * the same question in the same pass that sizes the packed streams, and refuses before any
    * byte is copied rather than after. */

   /* Wire arrays: `attrs` was synthesized by the gather above (packed layout); draws from the recorded list. */
   struct DrawCmdWire *draws = malloc(sizeof(*draws) * cmd->draw_count);
   if (!draws) {
      free(packed);
      free(packed_inst);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   for (uint32_t i = 0; i < cmd->draw_count; i++) {
      draws[i].count = cmd->draws[i].count;
      draws[i].instance_count = cmd->draws[i].instance_count;
      /* INDEX SPAN: the host receives only `[idx_lo, hi)` of the index buffer and binds it at offset
       * 0, so an INDEXED draw's `firstIndex` must be rebased into that span. A NON-indexed draw's
       * `first` is a VERTEX index into the packed stream — a different index space entirely — so it
       * is forwarded verbatim; rebasing it would shift the geometry. `idx_lo` is 0 whenever nothing is
       * indexed, so a non-indexed segment is byte-identical to before either way.
       *
       * The clamp covers the one draw the span's min skips: a `count == 0` draw, whose `first` may sit
       * below `idx_lo`. It draws nothing, so any value is equivalent — but the subtraction must not
       * wrap into a huge firstIndex the host would then hand to the driver. */
      draws[i].first = cmd->draws[i].first;
      if (cmd->draws[i].indexed) {
         const uint32_t original_count = draws[i].count;
         const uint32_t nfwd = ilen / istride;
         if (!infinigpu_u32_index_span_rebase(cmd->draws[i].first, original_count,
                                              idx_lo, nfwd, &draws[i].first,
                                              &draws[i].count)) {
            free(draws);
            free(packed);
            free(packed_inst);
            return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN, "invalid indexed draw span outputs");
         }
         /* ...and `count` follows it into that span. The span above is clamped to what the bound
          * index buffer actually holds (`navail`), so an app that draws past the end of its own
          * index buffer — a Vulkan VU violation, but one robustness makes survivable — leaves the
          * wire asking for more indices than the payload carries. Nothing good can come of sending
          * that: the host cannot read them either, and a `firstIndex + indexCount` that overruns
          * the buffer it is bound against is exactly what the host's decoder now refuses, so the
          * un-clamped count would cost the whole command list rather than the tail of one draw.
          *
          * Clamping keeps the wire self-consistent — every draw asks for indices the payload
          * actually contains — and it is not a loss of fidelity: the indices past the end were
          * never readable. It IS reported, once, because a draw silently losing its tail is the
          * kind of thing that turns into an afternoon of bisection. */
         if (draws[i].count != original_count) {
            static bool reported = false;
            if (!reported) {
               reported = true;
               fprintf(stderr,
                       "[infinigpu] indexed draw reaches outside its own index buffer "
                       "(firstIndex=%u indexCount=%u, %u indices are readable) — "
                       "the draw is trimmed to what the buffer holds; the rest was never readable\n",
                       cmd->draws[i].first, original_count, draws[i].count);
            }
         }
      }
      draws[i].vertex_offset = cmd->draws[i].vertex_offset;
      /* ABI 0.23: vkCmdDraw's firstInstance, forwarded verbatim. It offsets the fetch from every
       * per-instance attribute AND is the base of gl_InstanceIndex, and GSK uses it as the INDEX OF THE
       * OPERATION being drawn — dropping it collapsed every operation in a frame onto the first. No
       * marker word: 0 is both what a zero-filled draw carries and the literal zero the host passed to
       * cmd_draw before the field existed, so absence and an explicit 0 are the same draw. */
      draws[i].first_instance = cmd->draws[i].first_instance;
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
      /* ABI 0.22 per-draw depth range (glDepthRange). The MARKER — not a zero pair — spells presence,
       * because (0.0, 1.0) is the legal default and must stay distinguishable from "this draw carries
       * no range". A draw recorded before any vkCmdSetViewport leaves all three words zero, which the
       * host reads as absent ⇒ (0.0, 1.0): pre-0.22 behaviour byte for byte. */
      draws[i].vp_min_depth = 0.0f;
      draws[i].vp_max_depth = 0.0f;
      draws[i].draw_flags = 0;
      if (cmd->draws[i].has_depth_range) {
         draws[i].vp_min_depth = cmd->draws[i].depth_range[0];
         draws[i].vp_max_depth = cmd->draws[i].depth_range[1];
         draws[i].draw_flags = INFINIGPU_DRAW_DEPTH_RANGE_SET;
      }
      /* ABI 0.34: a counter-driven draw's vertex count is NOT in `count` — the flag says so, and the
       * submit's XfbIndirectDrawWire array carries where it does come from. */
      if (cmd->draws[i].indirect_byte_count)
         draws[i].draw_flags |= INFINIGPU_DRAW_INDIRECT_BYTE_COUNT;
   }

   /* One line per occupied descriptor-set slot. This is how a human confirms from the journal alone that
    * BOTH of zink's sets reached the submit — the push set (set 0, carrying the MVP uniform block) and
    * the sampler set (set 2, carrying the combined image samplers) — instead of one having silently
    * overwritten the other on the way in. */
   for (uint32_t s = 0; s < INFINIGPU_MAX_BOUND_SETS; s++) {
      const struct infinigpu_descriptor_set *sds = cmd->bound_desc_sets[s];
      if (sds)
         IGPU_TRACE("cmdlist sets: [%u] tex=%u ubo=%u ssbo=%d", s, sds->texture_count,
                    sds->ubo_count, sds->ssbo_base ? 1 : 0);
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
    * IDENTITY IS THE CONTRACT (ABI 0.19). Every texdesc carries the (set, binding) it was bound at plus
    * INFINIGPU_SAMPLER_DESC_IDENTITY, and the host routes it to the sampler its SPIR-V reflection
    * declares at that exact identity. Until 0.19 the wire carried no identity and POSITION was the whole
    * contract — forwarded texture i went to the i-th declared sampler — which silently assumed the two
    * lists were in bijection. They are not: zink leaves descriptor sets bound across draws, so this
    * gather forwards textures the current pipeline never samples, and ONE such extra shifts every later
    * texture onto the wrong sampler. That is the item-6 desktop background: the wallpaper's full-screen
    * quad got the shell's 48x48 icon atlas magnified over 1920x1080, and the lock screen's date label
    * got a foreign glyph atlas and smeared. The skew is structural, not an off-by-one: zink_binding()
    * builds a combined-sampler binding as gl_shader_stage * PIPE_MAX_SAMPLERS + index (32 samplers per
    * stage), so a FRAGMENT sampler sits at 128 + index while anything vertex-stage sits at 0 + index —
    * and this array is sorted by (set, binding), so the low-binding texture always came first and the
    * fragment shader got it. The same encoding is what makes the identity a real key: no two samplers
    * in one pipeline can share a (set, binding). `tex_binding` still carries the first texture's binding for
    * hosts predating the reflection (they derived every binding from base + 2i); a reflecting host
    * ignores it, and a 0.19 host ignores the array order entirely.
    *
    * EVERY gathered slot is still forwarded, including one with no usable image: a NULL / unmapped /
    * non-tightly-packed image becomes a 1x1 white placeholder AT ITS OWN (set, binding) rather than
    * being skipped, so the shader samples a benign default there instead of whatever the host's recycled
    * descriptor memory last held. (Under positional routing skipping it also scrambled every later
    * texture; that hazard is gone, the placeholder is not.)
    * More bound textures than the wire array holds ⇒ the tail is DROPPED, never written out of bounds.
    * `texpix` is malloc'd + freed. */
   struct TextureDescWire texs[INFINIGPU_MAX_SET_TEXTURES];
   uint8_t *texpix = NULL;
   uint32_t texpix_len = 0;
   uint32_t tex_count = 0;
   uint32_t tex_binding = 0;
   IGPU_PERF_T0(t_tex);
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
         uint32_t pitch[INFINIGPU_MAX_SET_TEXTURES];   /* wire row_pitch (ABI 0.27); 0 = packed */
         size_t texture_bytes[INFINIGPU_MAX_SET_TEXTURES];
         for (uint32_t i = 0; i < n; i++) {
            /* A slot with no image is legal — the set was half-written while zink rebuilt it when the
             * segment was captured. It degrades to the placeholder rather than dereferencing NULL. */
            struct infinigpu_image *ti = bt[i].image;
            uint32_t tag = ti ? infinigpu_vkformat_to_tex_format(ti->vk.format)
                              : INFINIGPU_TEX_FORMAT_UNSUPPORTED;
            uint32_t bpp = ti ? vk_format_get_blocksize(ti->vk.format) : 0u;
            uint32_t packed_pitch = 0;
            size_t storage_bytes = 0;
            /* Validate the complete physical layout before it can influence an allocation, pointer,
             * memcpy length, blob registration, or u32 wire field. This is block-aware for RGTC and
             * counts padded final rows because ABI 0.27 forwards the physical image region verbatim. */
            const bool layout_ok =
               ti && ti->mem && ti->mem->map &&
               infinigpu_texture_layout_fits(
                  ti->mem->map_size, ti->mem_offset, bpp,
                  MAX2(vk_format_get_blockwidth(ti->vk.format), 1u),
                  MAX2(vk_format_get_blockheight(ti->vk.format), 1u),
                  ti->vk.extent.width, ti->vk.extent.height, ti->row_pitch,
                  &packed_pitch, &storage_bytes);
            /* ABI 0.27 — a PADDED row is now forwardable, and that is what unblocked accelerated
             * client windows. Requiring `row_pitch == packed_pitch` was never a property of the
             * texture, only of the wire: an image the guest imported is somebody else's DRM
             * allocation and allocators align the row, so a client's 300x300 window buffer arrives at
             * a 1280-byte pitch against a 1200-byte packed row. Every such texture fell to the 1x1
             * white placeholder below — which is exactly why every accelerated X11/Wayland client
             * composited as a blank white rectangle inside a correct frame.
             *
             * What still has to hold is that the pitch is EXPRESSIBLE: at least the packed row (a
             * shorter one would overlap rows) and a whole multiple of the block byte size, since the
             * host converts it to `VkBufferImageCopy::bufferRowLength`, which Vulkan counts in
             * TEXELS. Anything else degrades to the placeholder as before — visibly wrong beats
             * silently sheared. */
            bool fwd = tag != INFINIGPU_TEX_FORMAT_UNSUPPORTED && layout_ok;
            /* 0 on the wire means "tightly packed" — keep sending it for the common case so a payload
             * that could always be described stays byte-identical to its pre-0.27 self. */
            const uint32_t wire_pitch =
               (fwd && ti->row_pitch != packed_pitch) ? ti->row_pitch : 0u;
            pitch[i] = wire_pitch;
            texture_bytes[i] = fwd ? storage_bytes : 4u;
            timg[i] = ti;
            tfmt[i] = tag;
            mode[i] = fwd ? 1 : 0;
            rid[i] = 0;
            /* Register the texture's backing sub-region as a host blob (once), unless it's SMOKE
             * malloc memory (gem_handle 0) or an out-of-u32 bind offset. The length comes from
             * `infinigpu_tex_format_image_bytes_pitched`, which is block-aware — for BC4/BC5 that is
             * ceil(w/4)*ceil(h/4)*block_bytes, NOT w*h*bpp — and, since ABI 0.27, pitch-aware: a
             * padded texture spans `pitch * rows`, and registering only the packed length would leave
             * the host reading the tail rows out of whatever follows the buffer. */
            const uint64_t blob_bytes = fwd ? storage_bytes : 0;
            const bool blob_wire_ok =
               fwd && infinigpu_buffer_u32_wire_range_fits(ti->mem_offset, 0, blob_bytes);
            if (blob_wire_ok && drm_fd >= 0 && ti->mem->gem_handle != 0) {
               if (ti->res_id == 0) {
                  const uint32_t bytes = (uint32_t)blob_bytes;
                  uint32_t got = 0;
                  IGPU_PERF_COUNT(IGPU_CNT_BLOB_REG, 1);
                  if (infinigpu_register_blob(drm_fd, ti->mem->gem_handle,
                                              (uint32_t)ti->mem_offset, bytes, &got) == 0)
                     ti->res_id = got;
               } else {
                  IGPU_PERF_COUNT(IGPU_CNT_BLOB_HIT, 1);
               }
               if (ti->res_id != 0) {
                  mode[i] = 2;
                  rid[i] = ti->res_id;
               }
            }
         }
         size_t total = 0;
         for (uint32_t i = 0; i < n; i++) {
            const size_t bytes = mode[i] == 2 ? 0 : texture_bytes[i];
            if (bytes > UINT32_MAX - total) {
               free(draws);
               free(packed);
               free(packed_inst);
               return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                                  "sampled textures exceed allocation or u32 wire length");
            }
            total += bytes;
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
                  texs[i].row_pitch = pitch[i];
               } else if (mode[i] == 1) {
                  uint32_t tw = ti->vk.extent.width;
                  uint32_t th = ti->vk.extent.height;
                  /* Block-aware since ABI 0.25 — MUST match the size loop above and the host's read of
                   * this region byte for byte, or every later texture in the concatenation is skewed. */
                  uint32_t bytes = (uint32_t)texture_bytes[i];
                  memcpy(texpix + off, (const uint8_t *)ti->mem->map + ti->mem_offset, bytes);
                  off += bytes;
                  texs[i].width = tw;
                  texs[i].height = th;
                  texs[i].data_len = bytes;
                  texs[i].format = tag;
                  texs[i].sampler_flags = 0;
                  texs[i].row_pitch = pitch[i];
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
                  /* The placeholder is 1x1 and packed whatever the refused texture's layout was. */
                  texs[i].row_pitch = 0;
               }
               /* ABI 0.19 — the texture's IDENTITY, set for ALL THREE modes (placeholder / inline /
                * by-resid) because the host routes by it, not by this array index. A placeholder that
                * omitted it would leave its declared sampler unclaimed and let the host's 1x1-white
                * padding cover a slot the guest genuinely bound, which is the same class of wrong
                * pixels the identity exists to stop. `set 0, binding 0` is legal, so the FLAG (never a
                * zero pair) is what tells the host these two words are meaningful. */
               texs[i].set = bt[i].set;
               texs[i].binding = bt[i].binding;
               /* ABI 0.35 — the array element inside that binding, part of the same identity. Needs
                * no companion flag: it is meaningful exactly when the pair above is, and `0` is what
                * every pre-0.35 payload meant (one texture per binding IS element 0). */
               texs[i].element = bt[i].element;
               texs[i].sampler_flags |= INFINIGPU_SAMPLER_DESC_IDENTITY;
               /* ABI 0.20 — the sampled view's component mapping, captured at vkCreateImageView. Needs
                * no companion flag: the channel codes ARE VkComponentSwizzle values and IDENTITY is 0,
                * so the zero word this carries for an unswizzled texture (and for the placeholder,
                * which has no view) is already the exact pre-0.20 behaviour. Without it every
                * GL_ALPHA/GL_LUMINANCE texture sampled the wrong channels and every alpha-less one
                * sampled a junk alpha instead of 1.0. */
               texs[i].swizzle = (mode[i] == 0) ? 0u : bt[i].swizzle;
               struct infinigpu_sampler *smp = bt[i].sampler;
               if (smp) {
                  if (smp->linear)
                     texs[i].sampler_flags |= INFINIGPU_SAMPLER_LINEAR;
                  /* PER-FILTER SPLIT (ABI 0.29). FILTER_MIN rides UNCONDITIONALLY whenever a sampler
                   * exists, for the same reason WRAP_V does: it makes LINEAR_MIN authoritative, so
                   * "min is nearest" survives as itself instead of decaying to "min mirrors mag".
                   * Only an encoder that never learned the field leaves the marker clear, and the
                   * host then reads min = mag — the single filter this wire carried before. */
                  texs[i].sampler_flags |= INFINIGPU_SAMPLER_FILTER_MIN;
                  if (smp->linear_min)
                     texs[i].sampler_flags |= INFINIGPU_SAMPLER_LINEAR_MIN;
                  if (smp->repeat)
                     texs[i].sampler_flags |= INFINIGPU_SAMPLER_REPEAT;
                  if (smp->clamp_to_border)
                     texs[i].sampler_flags |= INFINIGPU_SAMPLER_CLAMP_TO_BORDER;
                  /* PER-AXIS WRAP (ABI 0.21). WRAP_V is set UNCONDITIONALLY whenever a sampler exists,
                   * so the V bits are always authoritative and "V clamps to edge" survives as itself
                   * rather than decaying to "V mirrors U". Only an encoder that never learned the field
                   * leaves the marker clear, and the host then reads V = U — the single mode this wire
                   * carried before. Without this the T axis inherited S's wrap and Cogl's wrap-modes
                   * case repeated a texture it had asked to clamp. */
                  texs[i].sampler_flags |= INFINIGPU_SAMPLER_WRAP_V;
                  if (smp->repeat_v)
                     texs[i].sampler_flags |= INFINIGPU_SAMPLER_REPEAT_V;
                  if (smp->clamp_to_border_v)
                     texs[i].sampler_flags |= INFINIGPU_SAMPLER_CLAMP_TO_BORDER_V;
                  /* One border colour per sampler in Vulkan, so the preset rides once and serves
                   * whichever axes clamp to border. */
                  if (smp->clamp_to_border || smp->clamp_to_border_v) {
                     texs[i].sampler_flags |=
                        (smp->border & INFINIGPU_SAMPLER_BORDER_MASK)
                        << INFINIGPU_SAMPLER_BORDER_SHIFT;
                     /* ABI 0.33: the CUSTOM preset says the colour is in these four floats rather than
                      * one of the three standard values. Copied only for CUSTOM so the field stays
                      * zero — and therefore ignorable — for every ordinary sampler. */
                     if (smp->border == INFINIGPU_SAMPLER_BORDER_CUSTOM)
                        memcpy(texs[i].border_color, smp->border_color,
                               sizeof texs[i].border_color);
                  }
               }
               /* The (set, binding) now ON THE WIRE — the host binds the texture there, so it has to be
                * readable from the journal to tell "the guest bound the wrong texture" apart from "the
                * host routed the right texture to the wrong sampler". */
               /* The digest covers modes 1 and 2 — both read the SAME guest bytes (inline copies
                * them, by-resid hands the host the pages), so a blank texture looks identical from
                * here either way, which is the point: it separates "the producer never wrote this
                * buffer" from "we sampled it wrong". */
               char dig[96] = "";
               if (igpu_trace_enabled() && mode[i] != 0)
                  infinigpu_region_digest((const uint8_t *)ti->mem->map + ti->mem_offset,
                                          infinigpu_tex_format_image_bytes_pitched(
                                             tag, texs[i].width, texs[i].height, pitch[i]),
                                          dig, sizeof dig);
               /* The backing GEM handle is what makes this trace comparable with the target side's
                * `forward gem=` — same number, same object, so "the producer wrote gem 5 and the
                * consumer sampled gem 9" is legible instead of inferred. */
               IGPU_TRACE("tex%u set=%u bind=%u mode=%u %ux%u fmt=%u flags=0x%x swz=0x%x gem=%u "
                          "off=%llu pitch=%u %s",
                          i, bt[i].set, bt[i].binding, mode[i], texs[i].width, texs[i].height,
                          texs[i].format, texs[i].sampler_flags, texs[i].swizzle,
                          (ti && ti->mem) ? ti->mem->gem_handle : 0u,
                          ti ? (unsigned long long)ti->mem_offset : 0ull, ti ? ti->row_pitch : 0u,
                          dig);
            }
            texpix_len = (uint32_t)total;
            tex_count = n;
            tex_binding = bt[0].binding;
         }
         /* Resident-texture accounting: mode 2 = the image already had a host blob res_id (a HIT — no
          * pixels on the wire at all), mode 1 = the whole texture is memcpy'd into the payload EVERY
          * segment (a MISS in the sense that matters for bandwidth), mode 0 = degraded to a 1x1 white
          * placeholder. The blob_register counter is the ioctl that promotes a texture from 1 to 2. */
         if (igpu_perf_on) {
            igpu_perf_count(IGPU_CNT_TEX_TOTAL, n);
            for (uint32_t i = 0; i < n; i++) {
               if (mode[i] == 2) {
                  igpu_perf_count(IGPU_CNT_TEX_RESID, 1);
                  /* What the host will pay to materialise it — see IGPU_CNT_TEX_RESID_BYTES. */
                  igpu_perf_count(IGPU_CNT_TEX_RESID_BYTES, texture_bytes[i]);
               } else if (mode[i] == 1)
                  igpu_perf_count(IGPU_CNT_TEX_INLINE, 1);
               else
                  igpu_perf_count(IGPU_CNT_TEX_PLACEHOLDER, 1);
            }
            igpu_perf_count(IGPU_CNT_TEX_BYTES, texpix_len);
         }
      }
   }
   if (igpu_perf_on) {
      perf_tex_ns = os_time_get_nano() - t_tex;
      igpu_perf_record(IGPU_PERF_TEXGATHER, perf_tex_ns);
   }

   /* Phase-2c multi-UBO (ABI 0.14): forward EVERY uniform buffer bound in EVERY bound set, each with its
    * own binding, so the host binds an MVP@0 for the VS AND a colour@4 for the FS — zink's fixed-function
    * path binds >=2 and dropping any collapses gl_Position. buf->map already includes the
    * BindBufferMemory bind offset, so add ONLY the write offset (never double-count). Like the textures,
    * the slots come from the segment's snapshot, already flattened in (set index, slot) order, and each
    * record carries that set index on the wire since ABI 0.31 — so two sets binding a uniform block at
    * the same binding number no longer collide on the host. The snapshot is capped at
    * INFINIGPU_MAX_SET_UBOS, so an overflowing bind drops the tail exactly as before. */
   struct ForwardedUbo ubos[INFINIGPU_MAX_SET_UBOS];
   uint32_t ubo_count = cmd->desc_snap.ubo_count;
   uint64_t ubo_total_bytes = 0;
   for (uint32_t i = 0; i < ubo_count; i++) {
      const struct infinigpu_snap_ubo *du = &cmd->desc_snap.ubos[i];
      /* Already resolved and clamped at capture time — the map/offset/range validity that used to live
       * here moved to infinigpu_resolve_bound_range, because it can only be answered while the buffer
       * is still alive. Nothing here dereferences a descriptor or a buffer object. */
      ubos[i].data = du->data;
      ubos[i].len = du->len;
      ubos[i].binding = du->binding;
      /* ABI 0.31: forward the SET too — without it the host received a binding NUMBER and routed it to
       * the lowest set declaring that binding, so zink's push set and material set (both binding 0)
       * collapsed onto one and a draw read another draw's matrices. */
      ubos[i].set = du->set;
      /* A draw whose shader DERIVES its texture coordinates (glamor's composite computes them from
       * the vertex position and a uniform transform, so the pipeline declares a single vec2
       * attribute) lives or dies by this block: a uniform that arrives zeroed collapses every
       * fragment onto one texel and the whole quad renders in a single flat colour. The first four
       * floats are enough to tell a plausible transform from a block of zeros. */
      if (igpu_trace_enabled()) {
         float f[4] = { 0 };
         memcpy(f, du->data, MIN2((size_t)du->len, sizeof f));
         IGPU_TRACE("ubo%u bind=%u len=%u f=[%.4f %.4f %.4f %.4f]", i, du->binding,
                    (unsigned)du->len, f[0], f[1], f[2], f[3]);
      }
      /* wire record = [set u32][binding u32][len u32] + bytes. The header grew to three words in ABI
       * 0.31 and this reservation kept counting two, so `cap` came out 4 bytes short PER UBO. The
       * encoder computes the same total honestly and refuses outright when it exceeds `cap`, so the
       * shortfall never overran anything — it silently DROPPED whole draw segments once the 256-byte
       * slack below stopped absorbing it, which for a compositor is a window that stops repainting. */
      ubo_total_bytes += 12u + (uint64_t)du->len;
   }

   /* Phase-2c storage buffer (SSBO): STORAGE_BUFFER, read-only — the host never writes it back. Like
    * the UBOs, resolved and clamped at capture time (16 MiB cap, matching the host's MAX_SSBO_BYTES).
    * The wire carries exactly ONE storage buffer; the snapshot already picked the first bound set that
    * had one, so a second one bound in a later set is dropped rather than silently replacing it. */
   const uint8_t *ssbo = cmd->desc_snap.ssbo_data;
   const uint32_t ssbo_len = cmd->desc_snap.ssbo_len;
   const uint32_t ssbo_binding = cmd->desc_snap.ssbo_binding;

   /* Payload COMPOSITION (ABI 0.24 instrumentation). `payload_bytes` alone cannot say whether a
    * ~400 KiB segment is geometry, indices or uniforms, and the batch byte budget is a decision about
    * exactly that. Note `ilen` is the WHOLE bound index buffer past its offset — the encoder forwards
    * it verbatim because it does not decode which indices the draws touch. */
   if (igpu_perf_on) {
      igpu_perf_count(IGPU_CNT_IDX_BYTES, ilen);
      igpu_perf_count(IGPU_CNT_UBO_BYTES, ubo_total_bytes);
      igpu_perf_count(IGPU_CNT_SSBO_BYTES, ssbo_len);
   }

   const uint64_t cap_parts[] = {
      256u,
      vs->spirv_size,
      fs->spirv_size,
      strlen(vs->entrypoint) + 1u,
      strlen(fs->entrypoint) + 1u,
      (uint64_t)p->attr_count * sizeof(struct VertexAttrWire),
      (uint64_t)cmd->draw_count * sizeof(struct DrawCmdWire),
      (uint64_t)tex_count * sizeof(struct TextureDescWire),
      /* ABI 0.32: the extra colour attachments are on the wire too. Omitting them left
       * `cap` short by one ColorAttachmentWire per extra target — the same silent-drop
       * hazard as the UBO header above, and MRT is what made it reachable. Counted off
       * the pass's attachments rather than the encoded `extra_count`, which is not
       * built until further down; it is an upper bound on it, and `cap` is a
       * worst case by contract. */
      (uint64_t)cmd->extra_color_count * sizeof(struct ColorAttachmentWire),
      /* ABI 0.34: the three transform-feedback arrays. Bounded by the advertised
       * maxTransformFeedbackBuffers rather than by a count computed below, for the
       * same reason the attachments above are — `cap` is a worst case by contract,
       * and a short one silently drops the tail of the payload. */
      3u * (uint64_t)INFINIGPU_MAX_XFB_BUFFERS * sizeof(struct XfbBufferWire),
      vlen,
      instlen,
      ilen,
      cmd->push_const_len,
      ubo_total_bytes,
      ssbo_len,
      texpix_len,
   };
   size_t cap = 0;
   if (!infinigpu_u32_wire_sum_fits(cap_parts, ARRAY_SIZE(cap_parts), &cap)) {
      free(draws);
      free(texpix);
      free(packed);
      free(packed_inst);
      return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN, "cmdlist payload exceeds the u32 wire size");
   }
   /* ABI 0.24: encode STRAIGHT INTO the open batch when this segment can join one, so batching costs
    * no second copy of a ~400 KiB payload. `infinigpu_batch_reserve` flushes the batch first if this
    * segment cannot join it, and returns NULL when the segment must ship alone — in which case we
    * malloc a private payload exactly as before. `cap` is a WORST-CASE size, so reserving against it
    * before the encode can never under-reserve. */
   uint8_t *owned = NULL;
   VkResult berr = VK_SUCCESS;
   uint8_t *payload =
      batch ? infinigpu_batch_reserve(dev, batch, img, width, height, cap, &berr) : NULL;
   if (berr != VK_SUCCESS) {
      /* A flush of ALREADY-ENCODED segments failed. Continuing would ship this segment alone and drop
       * theirs on the floor without a word — abort the submit instead. */
      free(draws);
      free(texpix);
      free(packed);
      free(packed_inst);
      return berr;
   }
   if (!payload) {
      owned = malloc(cap);
      payload = owned;
   }
   if (!payload) {
      free(draws);
      free(texpix);
      free(packed);
      free(packed_inst);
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

   /* ABI 0.21 BLEND CONSTANTS (glBlendColor). Resolved HERE rather than inside
    * infinigpu_resolve_forwarded_state: that function is a pure u32-in/u32-out resolver pinned by the
    * off-VM conformance crate, and four floats do not belong in its signature — while the select itself
    * is one line. Same EDS1 rule as every state above: the dynamic value wins only where the pipeline
    * declared it dynamic AND the app actually set it.
    *
    * `have_blend_constants` false ⇒ pass NULL ⇒ the wire field stays ABSENT (blend_flags 0) and the host
    * uses (0,0,0,0). That is the pre-0.21 render exactly, and it is why the marker bit exists at all:
    * an EXPLICIT (0,0,0,0) — a real, legal constant colour — must not be indistinguishable from a
    * pipeline that carried no blend state.
    *
    * For a GL app the dynamic branch is the only one that ever fires: zink declares
    * VK_DYNAMIC_STATE_BLEND_CONSTANTS on every graphics pipeline (zink_pipeline.c:208/522) and pushes
    * glBlendColor through vkCmdSetBlendConstants (zink_draw.cpp), leaving the static field a
    * spec-ignored placeholder. */
   float blend_constants[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
   bool have_blend_constants = false;
   if ((p->dynamic_mask & cmd->dyn_set_mask) & INFINIGPU_DYN_BLEND_CONSTANTS) {
      memcpy(blend_constants, cmd->dyn_blend_constants, sizeof blend_constants);
      have_blend_constants = true;
   } else if (p->has_blend_constants) {
      memcpy(blend_constants, p->blend_constants, sizeof blend_constants);
      have_blend_constants = true;
   }

   /* DEPTH RESIDENCY (ABI 0.21). Applied AFTER the resolver on purpose: the resolver rebuilds
    * depth_flags from its test/write/compare components whenever any of them is dynamic, which would
    * drop this bit — and rightly so, because it is PASS state, not pipeline state. The guard on a
    * non-zero depth_flags rides the resolver's own normalization: with depth fully disabled the host
    * builds no depth attachment, so asking it to preserve one is meaningless. */
   if (depth_flags != 0 && cmd->depth_load)
      depth_flags |= INFINIGPU_DEPTH_LOAD;

   /* ABI 0.33 STENCIL, resolved here for the same reason the blend constants are: the pure
    * infinigpu_resolve_forwarded_state is a u32-in/u32-out function whose signature the off-VM
    * conformance crate pins, and a seven-word-per-face block does not belong in it.
    *
    * Each of the five stencil states resolves INDEPENDENTLY — Vulkan gives each its own
    * VK_DYNAMIC_STATE_*, and zink uses them unevenly (STENCIL_REFERENCE and STENCIL_COMPARE_MASK on
    * every pipeline, because glStencilFunc changes both per draw; the ops only when glStencilOp is in
    * play). Resolving them as one block would let a never-set dynamic value overwrite a real static
    * one, which is the failure mode the per-state EDS rule exists to prevent. */
   const uint32_t dyn_live = p->dynamic_mask & cmd->dyn_set_mask;
   const bool stencil_on = (dyn_live & INFINIGPU_DYN_STENCIL_TEST)
                              ? (cmd->dyn_stencil_test != VK_FALSE)
                              : ((p->stencil_flags & INFINIGPU_STENCIL_TEST) != 0u);
   struct StencilFaceWire sfront, sback;
   uint32_t stencil_flags = 0;
   if (stencil_on) {
      stencil_flags = INFINIGPU_STENCIL_TEST;
      infinigpu_resolve_stencil_face(&sfront, &p->stencil_front, &cmd->dyn_stencil_front, dyn_live);
      infinigpu_resolve_stencil_face(&sback, &p->stencil_back, &cmd->dyn_stencil_back, dyn_live);
      /* STENCIL RESIDENCY, applied after the resolve exactly as INFINIGPU_DEPTH_LOAD is: it is PASS
       * state, not pipeline state. Gated on the test being on because the host builds no stencil
       * aspect without it, so asking it to preserve one would be meaningless. */
      if (cmd->stencil_load)
         stencil_flags |= INFINIGPU_STENCIL_LOAD;
   }

   /* ABI 0.33 raster_flags2. Only rasterizer-discard has a core dynamic state; the line mode is EDS3's
    * VK_DYNAMIC_STATE_LINE_RASTERIZATION_MODE_EXT, which this driver does not advertise, so the
    * pipeline's captured value is authoritative for the whole segment. */
   uint32_t raster_flags2 = p->raster_flags2 & INFINIGPU_RASTER2_LINE_MODE_MASK
                                                  << INFINIGPU_RASTER2_LINE_MODE_SHIFT;
   if ((dyn_live & INFINIGPU_DYN_RASTER_DISCARD) ? (cmd->dyn_raster_discard != VK_FALSE)
                                                 : ((p->raster_flags2 & INFINIGPU_RASTER2_DISCARD) != 0u))
      raster_flags2 |= INFINIGPU_RASTER2_DISCARD;

   /* ABI 0.20 RECT CLEAR. A clear that covers less than the whole render target cannot ride the
    * load-op (which is all-or-nothing), so it goes on the wire as a rect the host replays with a real
    * vkCmdClearAttachments inside the render pass — and the payload MUST be the LOAD variant, or the
    * load-op clear would wipe exactly the pixels the rect clear was meant to spare. A clear covering
    * the whole target keeps the load-op clear (a full-frame GPU clear beats a full-frame
    * CmdClearAttachments), which is what every pre-0.20 recording produced. */
   int32_t clear_rect[4] = { 0, 0, 0, 0 };
   bool rect_clear = false;
   if (cmd->has_clear && cmd->clear_rect.extent.width != 0 && cmd->clear_rect.extent.height != 0 &&
       !(cmd->clear_rect.offset.x <= 0 && cmd->clear_rect.offset.y <= 0 &&
         cmd->clear_rect.extent.width >= width && cmd->clear_rect.extent.height >= height)) {
      clear_rect[0] = cmd->clear_rect.offset.x;
      clear_rect[1] = cmd->clear_rect.offset.y;
      clear_rect[2] = (int32_t)cmd->clear_rect.extent.width;
      clear_rect[3] = (int32_t)cmd->clear_rect.extent.height;
      rect_clear = true;
   }

   /* ABI 0.32 MULTIPLE RENDER TARGETS — build the wire records for colour attachments 1..N.
    *
    * Each rides by `REGISTER_BLOB` res_id, cached on the image exactly as a by-reference texture's
    * is, because the submit ioctl carries ONE `bo_handle` and that one is attachment 0's. An
    * attachment whose backing cannot be registered REFUSES THE SEGMENT: rendering the rest would
    * hand the app a frame with one target silently stale, which is the defect MRT exists to end.
    *
    * The blend equation and the write mask come from the BOUND PIPELINE, per attachment. They are
    * per attachment because this driver advertises `independentBlend` — the cap that lifts zink off
    * GL 1.5, so it cannot be retracted — and because `glColorMaski` is core in GL 3.0. A pipeline
    * that carries only one attachment's state (every pipeline built before this landed) gives every
    * target attachment 0's, which is exactly what a single-attachment `pColorBlendState` means. */
   struct ColorAttachmentWire extras[INFINIGPU_MAX_COLOR_ATT - 1];
   uint32_t extra_count = 0;
   memset(extras, 0, sizeof extras);
   const int att_drm_fd = dev->physical_device->drm_fd;
   const char *att_refusal = NULL;   /* non-NULL ⇒ refuse the whole segment, see below */
   uint32_t att_refused = 0;
   for (uint32_t i = 0; i < cmd->extra_color_count; i++) {
      const struct infinigpu_extra_color_att *e = &cmd->extra_color[i];
      struct infinigpu_image *ei = e->view ? e->view->image : NULL;
      if (!ei || !ei->mem || att_drm_fd < 0 || ei->mem->gem_handle == 0 ||
          ei->mem_offset > 0xffffffffull) {
         att_refusal = "has no registrable backing";
         att_refused = i + 1;
         break;
      }
      /* The RAW format mapping, NOT infinigpu_render_target_format(): that folds an unknown format
       * to RGBA8 because attachment 0 is the window scanout and the host's default path renders it
       * correctly either way. An extra attachment has no such default — the host would render RGBA8
       * and write those bytes into a buffer the app reads as something else, which is precisely the
       * silently-wrong target MRT exists to remove. So an unmappable (or block-compressed, which is
       * never a legal render target) format refuses the segment instead. */
      const uint32_t etag = infinigpu_vkformat_to_tex_format(ei->vk.format);
      if (etag == INFINIGPU_TEX_FORMAT_UNSUPPORTED ||
          infinigpu_tex_format_is_block_compressed(etag)) {
         att_refusal = "has a format this wire cannot name";
         att_refused = i + 1;
         break;
      }
      const uint32_t epitch = ei->row_pitch;
      const uint64_t blob_bytes = infinigpu_tex_format_image_bytes_pitched(
         etag, ei->vk.extent.width, ei->vk.extent.height, epitch);
      if (!infinigpu_buffer_u32_wire_range_fits(ei->mem_offset, 0, blob_bytes)) {
         att_refusal = "has a backing range the registration wire cannot represent";
         att_refused = i + 1;
         break;
      }
      if (ei->res_id == 0) {
         const uint32_t bytes = (uint32_t)blob_bytes;
         uint32_t got = 0;
         IGPU_PERF_COUNT(IGPU_CNT_BLOB_REG, 1);
         if (infinigpu_register_blob(att_drm_fd, ei->mem->gem_handle, (uint32_t)ei->mem_offset,
                                     bytes, &got) == 0)
            ei->res_id = got;
      } else {
         IGPU_PERF_COUNT(IGPU_CNT_BLOB_HIT, 1);
      }
      if (ei->res_id == 0) {
         att_refusal = "could not be registered as a host blob";
         att_refused = i + 1;
         break;
      }
      extras[extra_count].res_id = ei->res_id;
      extras[extra_count].format = etag;
      extras[extra_count].width = ei->vk.extent.width;
      extras[extra_count].height = ei->vk.extent.height;
      extras[extra_count].row_pitch = epitch;
      /* This attachment's OWN blend equation and write mask, from the bound pipeline. An attachment
       * the pipeline's blend state did not reach falls back to attachment 0's — see
       * infinigpu_pipeline::att_blend_flags. Attachment 0's word carries cull/front-face/depth-clamp
       * as well; those are pass-level, and the host reads only the blend bits out of an extra. */
      const bool has_own = i < p->att_blend_count;
      extras[extra_count].blend_flags =
         has_own ? p->att_blend_flags[i] : (raster_flags & INFINIGPU_RASTER_BLEND_BITS);
      extras[extra_count].write_mask = has_own ? p->att_write_mask[i] : p->color_write_mask;
      if (e->has_clear) {
         extras[extra_count].flags = INFINIGPU_COLOR_ATT_CLEAR;
         memcpy(extras[extra_count].clear, e->clear_value.float32,
                sizeof extras[extra_count].clear);
      }
      extra_count++;
   }
   if (att_refusal) {
      free(draws);
      free(texpix);
      free(packed);
      free(packed_inst);
      free(owned);
      return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                         "colour attachment %u %s — refusing the whole segment rather than rendering "
                         "the other targets and leaving this one silently stale",
                         att_refused, att_refusal);
   }

   /* ABI 0.34 TRANSFORM FEEDBACK. Registered here, at submit, for the same reason the MRT extras are:
    * REGISTER_BLOB needs a live GEM handle, and the res_id is cached on the slot so a capture that
    * runs every frame registers once. A buffer that cannot be registered fails the submit — capturing
    * into nothing while reporting success is the exact bug this whole feature closes.
    *
    * The arrays are built even when only a counter-driven DRAW needs them (no bracket in this
    * recording), which is the ordinary glDrawTransformFeedback shape: the capture that filled the
    * counter was a previous submit. */
   struct XfbBufferWire xfb_out[INFINIGPU_MAX_XFB_BUFFERS];
   struct XfbBufferWire xfb_ctr[INFINIGPU_MAX_XFB_BUFFERS];
   struct XfbIndirectDrawWire xfb_ind[INFINIGPU_MAX_XFB_BUFFERS];
   uint32_t xfb_out_count = 0, xfb_ctr_count = 0, xfb_ind_count = 0;
   /* Counter slots are addressed BY INDEX from the indirect records, so the emitted array has to keep
    * the slot numbering rather than compact it. This maps slot -> emitted position. */
   uint32_t ctr_pos[INFINIGPU_MAX_XFB_BUFFERS];
   for (uint32_t i = 0; i < INFINIGPU_MAX_XFB_BUFFERS; i++)
      ctr_pos[i] = UINT32_MAX;
   if (cmd->xfb_captured || cmd->xfb_indirect_count > 0) {
      const int xfb_fd = dev->physical_device->drm_fd;
      for (uint32_t i = 0; i < INFINIGPU_MAX_XFB_BUFFERS; i++) {
         struct infinigpu_xfb_buffer *slots[2] = { &cmd->xfb_buffers[i], &cmd->xfb_counters[i] };
         for (unsigned k = 0; k < 2; k++) {
            struct infinigpu_xfb_buffer *b = slots[k];
            if (b->gem_handle == 0)
               continue;
            /* Only forward the OUTPUT buffers when this segment actually captured; a bind that no
             * draw used costs the host a bound buffer and a writeback for nothing. */
            if (k == 0 && !cmd->xfb_captured)
               continue;
            if (!infinigpu_buffer_u32_wire_range_fits(b->mem_offset, b->offset, b->size)) {
               free(draws);
               free(texpix);
               free(packed);
               free(packed_inst);
               free(owned);
               return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                                  "transform-feedback %s buffer %u has a backing range the "
                                  "registration wire cannot represent",
                                  k == 0 ? "output" : "counter", i);
            }
            if (b->res_id == 0) {
               uint32_t got = 0;
               if (infinigpu_register_blob(xfb_fd, b->gem_handle, b->mem_offset + b->offset,
                                           b->size, &got) == 0)
                  b->res_id = got;
            }
            if (b->res_id == 0) {
               free(draws);
               free(texpix);
               free(packed);
               free(packed_inst);
               free(owned);
               return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                                  "transform-feedback %s buffer %u could not be registered as a host "
                                  "blob — refusing the submit rather than capturing into nothing and "
                                  "reporting success",
                                  k == 0 ? "output" : "counter", i);
            }
            struct XfbBufferWire *w = (k == 0) ? &xfb_out[xfb_out_count] : &xfb_ctr[xfb_ctr_count];
            w->res_id = b->res_id;
            /* The blob already starts at the buffer's own offset, so the record's offset is 0 — the
             * host reads the whole registered region. Keeping the split here rather than on the wire
             * means the host never has to re-derive which of two offsets applies. */
            w->offset = 0;
            w->size = b->size;
            w->binding = i;
            if (k == 0) {
               xfb_out_count++;
            } else {
               ctr_pos[i] = xfb_ctr_count++;
            }
         }
      }
      for (uint32_t i = 0; i < cmd->xfb_indirect_count; i++) {
         const struct infinigpu_xfb_indirect *si = &cmd->xfb_indirect[i];
         if (si->counter_index >= INFINIGPU_MAX_XFB_BUFFERS ||
             ctr_pos[si->counter_index] == UINT32_MAX)
            continue;   /* its counter was not forwarded; the draw's flag then has no record and the
                         * host refuses the submit, which is the fail-closed answer */
         xfb_ind[xfb_ind_count].draw_index = si->draw_index;
         xfb_ind[xfb_ind_count].counter_index = ctr_pos[si->counter_index];
         xfb_ind[xfb_ind_count].counter_offset = si->counter_offset;
         xfb_ind[xfb_ind_count].vertex_stride = si->vertex_stride;
         xfb_ind_count++;
      }
   }

   /* scanout_addr=0: the KMD overwrites it with the target BO's dma_addr. color_format from the
    * render-target image so an off-screen non-RGBA8 FBO (GLES3) is rendered in its own format. */
   IGPU_PERF_T0(t_ser);
   /* ABI 0.36: the two stages' specialization constants, flattened for the wire. The records are the
    * app's VkSpecializationMapEntry values verbatim — each stage's offsets are already relative to
    * its OWN data blob, which is exactly what the wire's split-blob layout wants, so nothing is
    * rebased. The blob is the vertex stage's bytes followed by the fragment stage's.
    *
    * On the stack rather than malloc'd: this is the per-submit hot path, the caps are small, and the
    * capture side already refused anything larger, so the arrays cannot overflow. Real shaders use a
    * handful of constants (GSK declares three, twelve bytes), so the reservation costs a stack-pointer
    * adjustment and no touched pages. */
   struct SpecConstWire vs_spec[INFINIGPU_MAX_SPEC_CONSTS];
   struct SpecConstWire fs_spec[INFINIGPU_MAX_SPEC_CONSTS];
   uint8_t spec_blob[2u * INFINIGPU_MAX_SPEC_DATA];
   uint32_t spec_blob_len = 0;
   for (uint32_t i = 0; i < vs->spec_count; i++)
      vs_spec[i] = (struct SpecConstWire){ .id = vs->spec_entries[i].constantID,
                                           .offset = (uint32_t)vs->spec_entries[i].offset,
                                           .size = (uint32_t)vs->spec_entries[i].size };
   for (uint32_t i = 0; i < fs->spec_count; i++)
      fs_spec[i] = (struct SpecConstWire){ .id = fs->spec_entries[i].constantID,
                                           .offset = (uint32_t)fs->spec_entries[i].offset,
                                           .size = (uint32_t)fs->spec_entries[i].size };
   if (vs->spec_data_size) {
      memcpy(spec_blob, vs->spec_data, vs->spec_data_size);
      spec_blob_len += vs->spec_data_size;
   }
   if (fs->spec_data_size) {
      memcpy(spec_blob + spec_blob_len, fs->spec_data, fs->spec_data_size);
      spec_blob_len += fs->spec_data_size;
   }

   const size_t n = infinigpu_encode_forwarded_cmdlist(
      payload, cap, width, height, bg, 0,
      infinigpu_render_target_format(img->vk.format),
      vs->spirv, vs->spirv_size / 4, fs->spirv, fs->spirv_size / 4,
      vs->entrypoint, fs->entrypoint,
      packed_stride, attrs, p->attr_count,
      vdata, vlen,
      /* ABI 0.23: the per-INSTANCE stream (0/NULL/0 ⇒ absent, the pre-0.23 payload byte for byte). */
      inst_stride, instdata, instlen,
      idata, ilen, cmd->index_type,
      topo_final, depth_flags,
      cmd->push_const, cmd->push_const_len,
      ubos, ubo_count,
      ssbo, ssbo_len, ssbo_binding,
      draws, cmd->draw_count,
      tex_count ? texs : NULL, tex_count, tex_binding, texpix, texpix_len,
      raster_flags,
      /* ABI 0.17: attachment 0's colorWriteMask, captured statically on the pipeline (no core-1.3
       * dynamic state sets it, so it needs no EDS resolve). 0 ⇒ RGBA, the pre-0.17 host default. */
      p->color_write_mask,
      rect_clear ? clear_rect : NULL,
      /* ABI 0.21: NULL ⇒ the constants are ABSENT on the wire and the host uses (0,0,0,0). */
      have_blend_constants ? blend_constants : NULL,
      /* ABI 0.25 MULTISAMPLE: the bound pipeline's rasterizationSamples, already clamped to {1,2,4} at
       * capture. No EDS resolve — core Vulkan 1.3 has no dynamic rasterization-sample state (that is
       * EDS3's VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT, which this driver does not advertise), so
       * the static pipeline value is authoritative for the whole segment. The segment cut is therefore
       * already correct without a new comparison: two different sample counts cannot share one render
       * pass, and they also cannot share one VkPipeline, so `bound_pipeline != p->bound_pipeline` —
       * the FIRST test in infinigpu_state_differs — has already split the segment. */
      p->raster_samples, p->polygon_mode, input_flags,
      /* ABI 0.32: colour attachments 1..N. 0 ⇒ single-target, which is what every payload before
       * 0.32 meant, so those bytes are unchanged. */
      extra_count ? extras : NULL, extra_count,
      /* ABI 0.33 STENCIL. 0 ⇒ no stencil test, so the whole block stays zero and the host builds a
       * depth-only attachment exactly as it did before 0.33. */
      stencil_flags, stencil_on ? &sfront : NULL, stencil_on ? &sback : NULL,
      /* ABI 0.33: rasterizer discard + the primitive-restart PIPELINE bit + the line mode. */
      raster_flags2,
      /* ABI 0.34 TRANSFORM FEEDBACK: capture outputs, counters, and the counter-driven draws. All
       * three empty ⇒ no capture, which is what every payload before 0.34 meant. */
      xfb_out_count ? xfb_out : NULL, xfb_out_count,
      xfb_ctr_count ? xfb_ctr : NULL, xfb_ctr_count,
      xfb_ind_count ? xfb_ind : NULL, xfb_ind_count,
      /* ABI 0.36 SPECIALIZATION CONSTANTS: the bound pipeline's, per stage. All zero ⇒ neither stage
       * was specialized, which is what every payload before 0.36 meant. */
      vs->spec_count ? vs_spec : NULL, vs->spec_count,
      fs->spec_count ? fs_spec : NULL, fs->spec_count,
      spec_blob_len ? spec_blob : NULL, spec_blob_len);
   if (igpu_perf_on) {
      perf_ser_ns = os_time_get_nano() - t_ser;
      igpu_perf_record(IGPU_PERF_SERIALIZE, perf_ser_ns);
   }
   free(draws);
   free(texpix);
   free(packed);
   free(packed_inst);
   if (n == 0) {
      free(owned);
      /* "Did not fit" was only ever one of the encoder's two refusals, and not the common one. It also
       * returns 0 for a MALFORMED stream pairing — a non-zero stride with a zero-length stream, or the
       * reverse — which is a bug in this file's gather, not a capacity problem. Reporting it as a size
       * failure sends the reader to look at buffer limits that are fine. Print both streams and the
       * capacity so the message names which of the two actually happened. */
      const bool vert_mixed = (packed_stride == 0u) != (vlen == 0u);
      const bool inst_mixed = (inst_stride == 0u) != (instlen == 0u);
      IGPU_TRACE("cmdlist encode refused: %s (vert stride=%u len=%u, inst stride=%u len=%u, "
                 "draws=%u, cap=%zuB)",
                 (vert_mixed || inst_mixed) ? "MALFORMED stream pairing" : "payload did not fit",
                 packed_stride, vlen, inst_stride, instlen, cmd->draw_count, cap);
      return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                       "cmdlist encode refused: %s (vert stride=%u len=%u, inst stride=%u len=%u, "
                       "draws=%u, cap=%zuB)",
                       (vert_mixed || inst_mixed) ? "MALFORMED vertex stream — a stride without data "
                                                    "or data without a stride"
                                                  : "payload did not fit",
                       packed_stride, vlen, inst_stride, instlen, cmd->draw_count, cap);
   }
   /* No clear to own ⇒ draw ON TOP of whatever the target already holds, don't wipe it. That covers the
    * later draw segments of a render pass (its clear belongs to the first segment) and any pass the app
    * opened with LOAD_OP_LOAD — both used to be flattened to a clear-to-`bg`, discarding earlier draws.
    * A RECT clear also takes the LOAD op: the rect is what gets wiped, everything else is preserved. */
   if (!cmd->has_clear || rect_clear)
      infinigpu_forwarded_set_load_op(payload, n);
   /* PASS RESIDENCY (ABI 0.18): tell the host where this segment sits inside its guest render pass, so
    * it holds ONE resident target for the whole pass instead of re-reading the guest target and DMA-ing
    * it back on every segment. Order-independent with set_load_op above (both preserve the other's
    * bits); (true,true) writes nothing, so a single-segment pass is byte-identical to before. */
   infinigpu_forwarded_set_pass_flags(payload, n, cmd->first_in_pass, cmd->last_in_pass);

   /* The target's CURRENT bytes, i.e. what the PREVIOUS submit's write-back left there. Sampling it
    * here (rather than after the ioctl, which is asynchronous) is what makes it a statement about
    * write-back at all: if the host renders and DMAs a result back, this is non-blank one frame
    * later; if it stays blank forever, nothing the host draws is reaching guest RAM. */
   char tdig[96] = "";
   if (igpu_trace_enabled())
      infinigpu_region_digest(img->mem->map ? (const uint8_t *)img->mem->map + img->mem_offset : NULL,
                              (size_t)img->row_pitch * height, tdig, sizeof tdig);
   IGPU_TRACE("cmdlist: encoded payload=%zuB vlen=%u ilen=%u -> forward gem=%u off=%llu %ux%u prev-%s",
              n, vlen, ilen, img->mem->gem_handle, (unsigned long long)img->mem_offset, width, height,
              tdig);
   IGPU_PERF_T0(t_fwd);
   VkResult fr;
   if (owned == NULL) {
      /* ABI 0.24: the payload is already sitting in the batch buffer. Commit it, and ship the batch
       * NOW if this segment closed its guest render pass — flushing eagerly at the pass boundary
       * (rather than lazily when the next segment arrives) keeps the ioctl attributed to the segment
       * that caused it, and guarantees nothing can slip between a pass's last segment and its
       * write-back. */
      if (!infinigpu_batch_commit(batch, n, cmd->last_in_pass))
         return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN, "cmdlist batch commit exceeds its reservation");
      fr = cmd->last_in_pass ? infinigpu_batch_flush(dev, batch) : VK_SUCCESS;
   } else {
      IGPU_PERF_COUNT(IGPU_CNT_IOCTLS, 1);
      fr = infinigpu_forward_to_image(dev, img, width, height, payload, (uint32_t)n);
      free(owned);
   }
   IGPU_TRACE("cmdlist: forward ret=%d", (int)fr);
   if (igpu_perf_on) {
      const uint64_t now = os_time_get_nano();
      const uint64_t seg_ns = now - t_seg;
      const uint64_t fwd_ns = now - t_fwd;   /* ioctl (+ the scratch detour when it applies) */
      /* Everything in the segment that is not one of the named sub-spans. Saturating so a clock
       * hiccup can never wrap it into a nonsense tail sample. */
      uint64_t named = perf_vtx_ns + perf_idx_ns + perf_tex_ns + perf_ser_ns + fwd_ns;
      igpu_perf_record(IGPU_PERF_GATHER_OTHER, seg_ns > named ? seg_ns - named : 0);
      igpu_perf_record(IGPU_PERF_SEGMENT, seg_ns);
      igpu_perf_count(IGPU_CNT_SEGMENTS, 1);
      igpu_perf_count(IGPU_CNT_PAYLOAD_BYTES, n);
      igpu_perf_count(IGPU_CNT_SPIRV_BYTES, vs->spirv_size + fs->spirv_size);
      if (cmd->first_in_pass)
         igpu_perf_count(IGPU_CNT_SEG_FIRST, 1);
      if (cmd->last_in_pass)
         igpu_perf_count(IGPU_CNT_SEG_LAST, 1);
      igpu_perf_kind(width, height, seg_ns, fwd_ns, n);
      igpu_perf_segments_this_submit++;
   }
   return fr;
}

/* Forward a CLEAR-ONLY SEGMENT for the pass entry currently loaded into `cmd`: a real forwarded submit
 * carrying this clear's rect and colour and NO draws, joining the same batch as the pass's draw
 * segments so it lands in the order the app recorded it.
 *
 * This is what an explicit clear becomes when it cannot ride a draw segment — the wire carries one
 * clear rect per segment, and GSK issues several per frame. It replaces a CPU fill of the attachment's
 * host-mapped memory, which looked equivalent and was not: a fill writes GUEST RAM, so the host's
 * resident render target never saw it and the pass's own write-back landed on top. See
 * infinigpu_flush_pending_clear.
 *
 * The payload is the LOAD variant with a rect (like any non-owning segment), so everything outside the
 * rect survives — including whatever earlier segments of this pass drew. */
static VkResult
infinigpu_forward_clear_only(struct infinigpu_device *dev, struct infinigpu_cmd_buffer *cmd,
                             struct infinigpu_batch *batch)
{
   struct infinigpu_image *img = cmd->color_att->image;
   /* No memory to name means no target the host could clear — and nothing a CPU fill could have
    * written either. Not an error: a pass against an image with no backing has nothing to do. */
   if (!img->mem)
      return VK_SUCCESS;

   const uint32_t width = img->vk.extent.width;
   const uint32_t height = img->vk.extent.height;
   float bg[4];
   for (int c = 0; c < 4; c++)
      bg[c] = cmd->clear_value.float32[c];

   /* The rect the app asked for, clamped into the target: `render_area` is what the recorder narrowed
    * to this clear's own rect. An empty one clears nothing, which Vulkan forbids expressing, so it is
    * dropped here rather than encoded. */
   VkRect2D r = cmd->render_area;
   if (r.extent.width == 0 || r.extent.height == 0) {
      r.offset.x = 0;
      r.offset.y = 0;
      r.extent.width = width;
      r.extent.height = height;
   }
   if (r.offset.x < 0) {
      r.extent.width = (uint32_t)r.offset.x + r.extent.width > 0
                          ? r.extent.width + (uint32_t)r.offset.x
                          : 0;
      r.offset.x = 0;
   }
   if (r.offset.y < 0) {
      r.extent.height = (uint32_t)r.offset.y + r.extent.height > 0
                           ? r.extent.height + (uint32_t)r.offset.y
                           : 0;
      r.offset.y = 0;
   }
   if ((uint32_t)r.offset.x >= width || (uint32_t)r.offset.y >= height)
      return VK_SUCCESS;
   if ((uint32_t)r.offset.x + r.extent.width > width)
      r.extent.width = width - (uint32_t)r.offset.x;
   if ((uint32_t)r.offset.y + r.extent.height > height)
      r.extent.height = height - (uint32_t)r.offset.y;
   if (r.extent.width == 0 || r.extent.height == 0)
      return VK_SUCCESS;

   const int32_t clear_rect[4] = { r.offset.x, r.offset.y, (int32_t)r.extent.width,
                                   (int32_t)r.extent.height };

   /* A clear-only payload is the outer workload plus the tail — no shaders, no streams, no names. The
    * slack covers the tail's fixed fields; nothing here scales with the app. */
   const size_t cap = 512;
   uint8_t *owned = NULL;
   VkResult berr = VK_SUCCESS;
   uint8_t *payload =
      batch ? infinigpu_batch_reserve(dev, batch, img, width, height, cap, &berr) : NULL;
   if (berr != VK_SUCCESS)
      return berr;
   if (!payload) {
      owned = malloc(cap);
      payload = owned;
   }
   if (!payload)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* scanout_addr=0: the KMD overwrites it with the target BO's dma_addr, exactly as for a draw. */
   const size_t n = infinigpu_encode_forwarded_cmdlist(
      payload, cap, width, height, bg, 0, infinigpu_render_target_format(img->vk.format),
      NULL, 0, NULL, 0, NULL, NULL,
      0, NULL, 0, NULL, 0,
      0, NULL, 0,
      NULL, 0, 0,
      0, 0,
      NULL, 0,
      NULL, 0,
      NULL, 0, 0,
      NULL, 0,
      NULL, 0, 0, NULL, 0,
      0, 0, clear_rect, NULL,
      /* ABI 0.25: the sample count of the pass this clear belongs to. Taken from the pipeline the pass
       * had bound when the clear was recorded, so a clear inside a multisampled pass names the same
       * count its draws do; 1 when nothing is bound yet, which is what a single-sample pass is. */
      cmd->bound_pipeline ? cmd->bound_pipeline->raster_samples : 1u, 0, 0,
      NULL, 0,
      0, NULL, NULL,
      0,
      NULL, 0, NULL, 0, NULL, 0,
      NULL, 0, NULL, 0, NULL, 0);
   if (n == 0) {
      free(owned);
      return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                         "clear-only segment did not encode (rect %d,%d %ux%u on %ux%u)",
                         clear_rect[0], clear_rect[1], (unsigned)clear_rect[2],
                         (unsigned)clear_rect[3], width, height);
   }
   /* LOAD, always: a clear-only segment wipes its RECT and must preserve everything else. Then the
    * pass-residency stamps, the same two the draw segments carry. */
   infinigpu_forwarded_set_load_op(payload, n);
   infinigpu_forwarded_set_pass_flags(payload, n, cmd->first_in_pass, cmd->last_in_pass);

   IGPU_TRACE("clear-only segment: rect=%d,%d %ux%u rgba=%.2f,%.2f,%.2f,%.2f gem=%u off=%llu",
              clear_rect[0], clear_rect[1], (unsigned)clear_rect[2], (unsigned)clear_rect[3],
              bg[0], bg[1], bg[2], bg[3], img->mem->gem_handle,
              (unsigned long long)img->mem_offset);

   IGPU_PERF_T0(t_cc);
   VkResult fr;
   if (owned == NULL) {
      if (!infinigpu_batch_commit(batch, n, cmd->last_in_pass))
         return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN, "clear batch commit exceeds its reservation");
      fr = cmd->last_in_pass ? infinigpu_batch_flush(dev, batch) : VK_SUCCESS;
   } else {
      IGPU_PERF_COUNT(IGPU_CNT_IOCTLS, 1);
      fr = infinigpu_forward_to_image(dev, img, width, height, payload, (uint32_t)n);
      free(owned);
   }
   IGPU_PERF_ADD(IGPU_PERF_CLEARSEG, t_cc);
   if (igpu_perf_on) {
      igpu_perf_count(IGPU_CNT_SEGMENTS, 1);
      igpu_perf_count(IGPU_CNT_PAYLOAD_BYTES, n);
      igpu_perf_segments_this_submit++;
   }
   return fr;
}

/* Forward the draw (or realise a draw-less clear) for the render pass currently loaded into `cmd`
 * (its color attachment + bound pipeline/geometry/state). Reads cmd->draws[0, draw_count) — the
 * per-pass loop below brings each pass's draws to the front before calling this. A pass with no draw
 * and no clear is a no-op. */
static VkResult
infinigpu_forward_current_pass(struct infinigpu_device *dev,
                               struct infinigpu_cmd_buffer *cmd,
                               struct infinigpu_batch *batch)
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
      IGPU_TRACE("draw branch: vs=%p fs=%p stages=%u vertex_stride=%u vbuf=%p",
                 (void *)vs, (void *)fs, p->stage_count, p->vertex_stride, (void *)cmd->vbuf);
      if (!vs || !fs)
         return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                          "forwarded draw needs a vertex + fragment stage");

      struct infinigpu_image *img = cmd->color_att->image;
      if (!img || !img->mem)
         return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                          "color attachment has no bound memory");

      /* The command-list path carries the full draw state (vertex buffer, UBO/SSBO, textures, dynamic
       * state); the Phase-1 bufferless op carries NONE of it and always clears the whole target. So the
       * question is simply "does this draw have any state worth forwarding", and it is asked about the
       * three things that state can be: vertex input, a uniform block, or a sampled image.
       *
       * Vertex input is delegated to infinigpu_has_gatherable_vertex_input — the gather's own test —
       * rather than re-derived here; see its comment for the two ways this gate was wrong before. */
      const bool has_vbuf = infinigpu_has_gatherable_vertex_input(cmd, p);
      /* A uniform block in ANY bound set counts: zink keeps its uniforms in the push set (set 0) while
       * the samplers live in set 2, so asking a single collapsed set missed it. Read from the segment's
       * snapshot (which flattens every set's slots) — the same values the gather forwards, so the path
       * decision cannot disagree with what a recycled set happens to hold by now. */
      const bool has_ubo = cmd->desc_snap.ubo_count > 0;
      /* A sampled image is state ONLY the cmdlist op can carry (texs/texpix/tex_binding). It was
       * missing from this decision entirely, which is what sent every texture-only draw — the whole
       * u_blitter family — down the path that discards it. */
      const bool has_tex = cmd->desc_snap.texture_count > 0;
      IGPU_TRACE("draw branch: vbuf=%d ubo=%d tex=%d -> %s path", has_vbuf, has_ubo, has_tex,
                 (has_vbuf || has_ubo || has_tex) ? "cmdlist" : "bufferless");
      if (has_vbuf || has_ubo || has_tex) {
         VkResult r = infinigpu_replay_cmdlist(dev, cmd, p, vs, fs, img, batch);
         if (r != VK_SUCCESS)
            return r;
      } else {
         /* The bufferless op below has no batch representation (no tail, no load-op, no residency
          * bits), so anything already batched must reach the host FIRST or this submit would land
          * out of record order. */
         if (batch) {
            VkResult bf = infinigpu_batch_flush(dev, batch);
            if (bf != VK_SUCCESS)
               return bf;
         }
         const uint32_t width = img->vk.extent.width;
         const uint32_t height = img->vk.extent.height;
         /* Reaching here means the draw carries no vertex input, no uniform block and no sampled image
          * — a genuinely stateless pass (the built-in triangle / fullscreen-shader tests). Anything
          * else arriving here is the routing bug this branch has now been the sink for twice, so say so
          * rather than emitting a clear that looks like a render.
          *
          * The old comment claimed zink never produces this shape "because it always binds its push-set
          * uniform block". That was false: zink omits the push UBO for any program whose only uniforms
          * are opaque samplers, which is exactly u_blitter. */
         if (cmd->desc_snap.texture_count > 0 || cmd->desc_snap.ubo_count > 0)
            return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                             "bufferless forwarded path reached with %u texture(s) and %u UBO(s) "
                             "bound — it can carry neither, so the draw would render as a flat clear",
                             cmd->desc_snap.texture_count, cmd->desc_snap.ubo_count);

         /* The Phase-1 bufferless op carries no tail, so it has neither a LOAD variant nor the ABI 0.20
          * clear rect — it ALWAYS clears the whole target to `bg`. A pending clear that covers less than
          * the target therefore cannot be honoured here, and over-clearing would silently destroy the
          * pixels the app asked to keep. FAIL LOUDLY instead. */
         if (cmd->has_clear && cmd->clear_rect.extent.width != 0 &&
             cmd->clear_rect.extent.height != 0 &&
             (cmd->clear_rect.offset.x > 0 || cmd->clear_rect.offset.y > 0 ||
              cmd->clear_rect.extent.width < width || cmd->clear_rect.extent.height < height))
            return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                             "rect clear (%d,%d %ux%u) on the bufferless forwarded path, which can "
                             "only clear the whole %ux%u target",
                             cmd->clear_rect.offset.x, cmd->clear_rect.offset.y,
                             cmd->clear_rect.extent.width, cmd->clear_rect.extent.height,
                             width, height);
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
            return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN, "forwarded payload did not fit");
         }
         /* Deliberately NOT stamped with the pass-residency flags: this bufferless op has no LOAD
          * variant, so it always clears the target and always has to write its result back. Leaving
          * the bits clear is exactly that (they mean "first AND last"), i.e. the fail-safe default.
          * Teaching this path to load/keep a resident target is follow-up work in the wire. */

         IGPU_PERF_T0(t_bl);
         IGPU_PERF_COUNT(IGPU_CNT_IOCTLS, 1);
         VkResult fr = infinigpu_forward_to_image(dev, img, width, height, payload, (uint32_t)n);
         free(payload);
         if (igpu_perf_on) {
            const uint64_t fwd_ns = os_time_get_nano() - t_bl;
            igpu_perf_record(IGPU_PERF_SEGMENT, fwd_ns);
            igpu_perf_count(IGPU_CNT_SEGMENTS, 1);
            igpu_perf_count(IGPU_CNT_PAYLOAD_BYTES, n);
            igpu_perf_kind(width, height, fwd_ns, fwd_ns, n);
            igpu_perf_segments_this_submit++;
         }
         if (fr != VK_SUCCESS)
            return fr;
      }
   } else if (cmd->has_clear && cmd->color_att && cmd->color_att->image) {
      return infinigpu_forward_clear_only(dev, cmd, batch);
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
   /* ABI 0.32: the segment's colour attachments 1..N, restored with the rest of its captured state —
    * without this the submit would read whatever the LAST pass recorded and MRT would write the wrong
    * targets, which is the class of bug the whole feature exists to end. */
   cmd->extra_color_count = p->extra_color_count;
   memcpy(cmd->extra_color, p->extra_color, sizeof cmd->extra_color);
   cmd->render_area = p->render_area;
   cmd->clear_value = p->clear_value;
   cmd->has_clear = p->has_clear;
   cmd->clear_rect = p->clear_rect;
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
   /* No `dyn_depth_range` here, and that is not an omission (ABI 0.22): the range was sampled into
    * cmd->draws[i] at RECORD time, one value per draw, and the encoder reads it from there. Nothing at
    * submit time consults the live field, so there is nothing to restore. */
   cmd->dyn_set_mask = p->dyn_set_mask;
   cmd->dyn_cull_mode = p->dyn_cull_mode;
   cmd->dyn_front_face = p->dyn_front_face;
   cmd->dyn_depth_test = p->dyn_depth_test;
   cmd->dyn_depth_write = p->dyn_depth_write;
   cmd->dyn_depth_compare = p->dyn_depth_compare;
   cmd->dyn_topology = p->dyn_topology;
   memcpy(cmd->dyn_blend_constants, p->dyn_blend_constants, sizeof(cmd->dyn_blend_constants));
   /* DEPTH RESIDENCY (ABI 0.21): restore THIS segment's answer to "must the depth attachment be
    * preserved?", not the command buffer's latched one — segments of one pass differ (the first clears,
    * the rest load), and passes in one command buffer differ too. */
   cmd->depth_load = p->depth_load;
   /* ABI 0.33: the same for stencil — this segment's own answer, not the latched one. */
   cmd->stencil_load = p->stencil_load;
   cmd->dyn_stencil_test = p->dyn_stencil_test;
   cmd->dyn_stencil_front = p->dyn_stencil_front;
   cmd->dyn_stencil_back = p->dyn_stencil_back;
   cmd->dyn_raster_discard = p->dyn_raster_discard;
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

/* Forward the render-pass segment at `passes[i]` to its own color attachment. Each segment (one per
 * CmdBeginRendering/EndRendering, split further on every state change) targets ITS OWN image — so a
 * compositor's offscreen FBO renders (dock/top-bar/window) land on their target images + DMA back to
 * guest RAM BEFORE the final scanout composite that samples them (item-6: the old model forwarded
 * only the last attachment, dropping every offscreen render → black desktop). */
static VkResult
infinigpu_replay_pass(struct infinigpu_device *dev, struct infinigpu_cmd_buffer *cmd, uint32_t i,
                      struct infinigpu_batch *batch)
{
   const struct infinigpu_render_pass *p = &cmd->passes[i];
   IGPU_TRACE("pass %u/%u: att=%p %ux%u draws=%u clear=%d", i + 1, cmd->pass_count,
              (void *)(p->color_att ? p->color_att->image : NULL),
              p->color_att && p->color_att->image ? p->color_att->image->vk.extent.width : 0,
              p->color_att && p->color_att->image ? p->color_att->image->vk.extent.height : 0,
              p->draw_count, p->has_clear);
   IGPU_PERF_COUNT(IGPU_CNT_PASSES, 1);
   IGPU_PERF_T0(t_load);
   infinigpu_load_pass(cmd, p);
   IGPU_PERF_ADD(IGPU_PERF_LOADPASS, t_load);
   return infinigpu_forward_current_pass(dev, cmd, batch);
}

/* Replay one command buffer's deferred work IN RECORD ORDER — the single ordered op list the recorder
 * built (`struct infinigpu_op`), not the old three phases (ALL uploads, then ALL passes, then ALL
 * copies). Those phases inverted every intra-frame copy->sample dependency: mutter's shell-blur-effect
 * blits the partially-composited stage framebuffer into `background_fb` and then, in the SAME command
 * buffer, runs the blur passes that SAMPLE background_fb — under phase order the blur ran first and
 * sampled a buffer nobody had written (the lock screen's blurred background, re-blitted every frame
 * because BACKGROUND mode cannot cache).
 *
 * Each operation keeps its own implementation; only WHEN it runs changed. Two invariants the ordered
 * walk preserves:
 *   - passes still execute in their record order relative to EACH OTHER, which is what makes
 *     infinigpu_load_pass's draw-list memmove safe (each later segment's draw_start >= this one's
 *     draw_count);
 *   - a copy command is illegal inside a dynamic-rendering pass, so record order can never interleave
 *     one BETWEEN two segments of the same guest pass — the host's pass residency (ABI 0.18) still
 *     sees each pass's segments back to back. */
static VkResult
infinigpu_replay_cmd_buffer(struct infinigpu_device *dev,
                            struct infinigpu_cmd_buffer *cmd)
{
   IGPU_TRACE("submit cmdbuf: passes=%u total_draws=%u uploads=%u copies=%u image_copies=%u ops=%u",
              cmd->pass_count, cmd->draw_count, cmd->upload_count, cmd->copy_count,
              cmd->image_copy_count, cmd->op_count);

   if (cmd->pass_count == 0) {
      /* No dynamic-rendering pass was recorded (e.g. a pure copy/clear cmdbuf, or a harness that
       * doesn't pair Begin/EndRendering): there is no recorded position for the single forwarded
       * submit the fallback synthesizes, so the ordered list cannot place it. Keep the legacy phase
       * order EXACTLY — uploads, the one forwarded submit, then the copies — which is what the
       * readback pattern (upload → clear/draw → CmdCopyImageToBuffer2) needs: replaying this by
       * record order alone would run the readback copy before the submit that fills the image.
       * Fail-safe by the rule "a path that cannot honour the new ordering behaves as before". */
      for (uint32_t u = 0; u < cmd->upload_count; u++)
         infinigpu_run_upload(&cmd->uploads[u]);
      /* No segment ever captured a snapshot, so resolve the live sets now — the gather reads only
       * the snapshot. */
      infinigpu_capture_bindings(cmd, &cmd->desc_snap);
      /* No batch here on purpose: this fallback synthesizes ONE submit, so there is nothing to batch
       * and a NULL keeps the path byte-identical to pre-0.24. */
      VkResult r = infinigpu_forward_current_pass(dev, cmd, NULL);
      if (r != VK_SUCCESS)
         return r;
      for (uint32_t c = 0; c < cmd->copy_count; c++)
         infinigpu_run_copy(&cmd->copies[c]);
      for (uint32_t c = 0; c < cmd->image_copy_count; c++)
         infinigpu_run_image_copy(&cmd->image_copies[c]);
      return VK_SUCCESS;
   }

   /* ABI 0.24 SEGMENT BATCHING. The accumulator lives for exactly this ordered walk: it collects the
    * consecutive segments of one guest render pass into one payload and one ioctl. Every op kind that
    * is NOT a pass segment flushes it first — so the ordered replay's record order (which was fixed
    * deliberately, and which the intra-frame copy→sample dependency depends on) is preserved exactly,
    * without relying on the argument that a copy cannot appear mid-pass. */
   struct infinigpu_batch batch;
   infinigpu_batch_init(&batch);
   VkResult res = VK_SUCCESS;

   for (uint32_t o = 0; o < cmd->op_count && res == VK_SUCCESS; o++) {
      const struct infinigpu_op *op = &cmd->ops[o];
      switch (op->kind) {
      case INFINIGPU_OP_UPLOAD:
         if (op->index < cmd->upload_count) {
            res = infinigpu_batch_flush(dev, &batch);
            if (res != VK_SUCCESS)
               break;
            IGPU_PERF_T0(t_up);
            infinigpu_run_upload(&cmd->uploads[op->index]);
            IGPU_PERF_ADD(IGPU_PERF_UPLOAD, t_up);
         }
         break;
      case INFINIGPU_OP_PASS:
         if (op->index < cmd->pass_count)
            res = infinigpu_replay_pass(dev, cmd, op->index, &batch);
         break;
      case INFINIGPU_OP_COPY:
         if (op->index < cmd->copy_count) {
            res = infinigpu_batch_flush(dev, &batch);
            if (res != VK_SUCCESS)
               break;
            IGPU_PERF_T0(t_cp);
            infinigpu_run_copy(&cmd->copies[op->index]);
            IGPU_PERF_ADD(IGPU_PERF_COPY, t_cp);
         }
         break;
      case INFINIGPU_OP_IMAGE_COPY:
         /* Image->image copy: its source is this cmdbuf's already-DMA'd render target (every pass
          * recorded before it has been forwarded by now) or a prior submit's. Fills sampled textures
          * zink builds via vkCmdCopyImage (item-6 gate 6 black-composite fix). "Already DMA'd" is
          * exactly what the flush below keeps true now that a pass's write-back can be pending. */
         if (op->index < cmd->image_copy_count) {
            res = infinigpu_batch_flush(dev, &batch);
            if (res != VK_SUCCESS)
               break;
            IGPU_PERF_T0(t_ic);
            infinigpu_run_image_copy(&cmd->image_copies[op->index]);
            IGPU_PERF_ADD(IGPU_PERF_IMGCOPY, t_ic);
         }
         break;
      default:
         break;   /* unreachable: the recorder writes only the four kinds above */
      }
   }

   /* Nothing may outlive the command buffer's replay: this driver is synchronous (the ioctl blocks
    * until the host is done), and vkQueueSubmit signals its fences the moment this returns. A batch
    * still holding segments here would be work the app believes has completed. */
   if (res == VK_SUCCESS)
      res = infinigpu_batch_flush(dev, &batch);
   free(batch.buf);
   return res;
}

VkResult
infinigpu_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct infinigpu_queue *queue =
      container_of(vk_queue, struct infinigpu_queue, vk);
   struct infinigpu_device *dev = queue->device;

   /* Opt-in stage profiling (INFINIGPU_ICD_PERF). Initialised here rather than at device create so
    * the whole instrument lives in the submit path; idempotent and a single predictable branch once
    * warm. `gap` is the wall-clock idle between the previous submit returning and this one starting —
    * submit + gap is the application's real frame period, which is how "are we at 60 fps?" gets
    * answered from inside the guest. */
   igpu_perf_init();
   IGPU_PERF_T0(t_submit);
   if (igpu_perf_on) {
      igpu_perf_segments_this_submit = 0;
      if (igpu_perf_last_submit_end_ns)
         igpu_perf_record(IGPU_PERF_GAP, t_submit - igpu_perf_last_submit_end_ns);
   }

   /* 1. Honor waits. Synchronous driver => already signaled, returns at once. */
   VkResult result = vk_sync_wait_many(&dev->vk, submit->wait_count, submit->waits,
                                       VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
   if (result != VK_SUCCESS)
      return IGPU_SUBMIT_FAILED("wait", result);

   /* 2. Forward each command buffer's draw (blocking ioctl) + deferred copies. */
   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      struct infinigpu_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct infinigpu_cmd_buffer, vk);
      result = infinigpu_replay_cmd_buffer(dev, cmd);
      if (result != VK_SUCCESS)
         return IGPU_SUBMIT_FAILED("replay", result);
   }

   /* 3. Work is complete — signal all signal syncs (fences/semaphores). */
   for (uint32_t i = 0; i < submit->signal_count; i++) {
      result = vk_sync_signal(&dev->vk, submit->signals[i].sync,
                              submit->signals[i].signal_value);
      if (result != VK_SUCCESS)
         return IGPU_SUBMIT_FAILED("signal", result);
   }

   if (igpu_perf_on) {
      igpu_perf_last_submit_end_ns = os_time_get_nano();
      igpu_perf_record(IGPU_PERF_SUBMIT, igpu_perf_last_submit_end_ns - t_submit);
      igpu_perf_submit_done(igpu_perf_segments_this_submit);
   }
   return VK_SUCCESS;
}
