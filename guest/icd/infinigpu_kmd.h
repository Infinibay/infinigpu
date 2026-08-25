/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * Thin DRM/KMD helpers the ICD uses to talk to the infinigpu render node
 * (guest/linux/infinigpu.c) — all pure ioctl, no Mesa dependency:
 *
 *   - a DRM "dumb" buffer as the contiguous, DMA-backed, mmappable storage for a
 *     VkDeviceMemory (the color image lands here; the host DMA-writes the render
 *     into its dma_addr, which the KMD resolves from the GEM handle at submit),
 *   - the INFINIGPU_SUBMIT_FORWARDED ioctl that replays a forwarded-draw body on
 *     the host GPU (guest/include/infinigpu_drm.h).
 */

#ifndef INFINIGPU_KMD_H
#define INFINIGPU_KMD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Allocate a DRM dumb buffer of at least `size` bytes as a flat 1-row region
 * (width = ceil(size/4), height = 1, bpp = 32). Returns 0 and fills *handle /
 * *actual_size on success, or a negative errno. The buffer is a drm_gem_dma
 * object, so the KMD resolves its single dma_addr for the host writeback. */
int infinigpu_dumb_alloc(int fd, uint64_t size, uint32_t *handle, uint64_t *actual_size);

/* mmap a dumb buffer (via DRM_IOCTL_MODE_MAP_DUMB + mmap). Returns the mapping or
 * NULL. `size` must be the buffer's actual size (from infinigpu_dumb_alloc). */
void *infinigpu_dumb_map(int fd, uint32_t handle, uint64_t size);

/* munmap a previously mapped dumb buffer. */
void infinigpu_dumb_unmap(void *ptr, uint64_t size);

/* Close a GEM handle (frees the dumb buffer). */
void infinigpu_gem_close(int fd, uint32_t handle);

/* PRIME-export a GEM handle to a dma-buf fd (DRM_CLOEXEC|DRM_RDWR). The KMD is
 * drm_gem_dma, so PRIME export is supported. Initializes *out_fd to -1, then returns 0 and fills it
 * with an fd the caller owns (close()), or returns a negative errno. Backs vkGetMemoryFdKHR, which
 * WSI's DRM/display present path uses to page-flip a swapchain image onto the scanout. */
int infinigpu_prime_handle_to_fd(int fd, uint32_t handle, int *out_fd);

/* PRIME-IMPORT a dma-buf fd back to a GEM handle on `fd` — the reverse of the
 * above, and what backs VkImportMemoryFdInfoKHR. When the fd came from this same
 * device (the compositor importing a client's window buffer is exactly that case)
 * drm_gem_prime_import hands back the ORIGINAL GEM object, so the handle refers to
 * the very pages the producer renders into — no copy, no aliasing. Returns 0 and
 * fills *out_handle, or a negative errno. Does NOT consume `dmabuf_fd`. */
int infinigpu_prime_fd_to_handle(int fd, int dmabuf_fd, uint32_t *out_handle);

/* mmap an imported dma-buf directly, for when the GEM handle is not dumb-mappable
 * (a foreign exporter). Returns NULL on failure; `dmabuf_fd` stays the caller's. */
void *infinigpu_dmabuf_map(int dmabuf_fd, uint64_t size);

/* Issue DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED: replay `payload` (a forwarded-draw
 * body from infinigpu_encode_forwarded — VulkanWorkload + ForwardedDrawTail +
 * SPIR-V) on the host GPU, DMA-writing the width*height result into `bo_handle`
 * at `bo_offset`. Blocks until the host retires. Returns 0 or a negative errno.
 *
 * Pass a non-zero `bo_offset` ONLY when infinigpu_kmd_honours_bo_offset() said yes:
 * a driver that predates the field ignores it and writes at the base instead. */
int infinigpu_submit_forwarded(int fd, uint32_t bo_handle, uint64_t bo_offset, uint32_t width,
                               uint32_t height, const void *payload, uint32_t payload_len);

/* Whether this kernel driver honours SUBMIT_FORWARDED's `bo_offset`
 * (INFINIGPU_PARAM_SUBMIT_BO_OFFSET). Read once per device at enumeration — the answer cannot change
 * while the node is open — and false on any error, because the failure mode of assuming yes wrongly
 * is a render placed at the buffer's base over a neighbouring sub-allocation. */
bool infinigpu_kmd_honours_bo_offset(int fd);

/* Register a GEM buffer's backing [offset, offset+size) as a host blob and return its res_id (via
 * DRM_IOCTL_INFINIGPU_REGISTER_BLOB). Lets a forwarded submit reference a sampled texture by res_id
 * instead of inlining its pixels (an 8 MiB window texture can't fit the 1 MiB forwarded-payload cap).
 * Returns 0 and fills *res_id on success, or a negative errno (caller falls back to inline pixels). */
int infinigpu_register_blob(int fd, uint32_t bo_handle, uint32_t offset, uint32_t size,
                            uint32_t *res_id);

/* Release a res_id from infinigpu_register_blob (DRM_IOCTL_INFINIGPU_UNREGISTER_BLOB). Best-effort. */
void infinigpu_unregister_blob(int fd, uint32_t res_id);

/* Read the HOST's wire version (DRM_IOCTL_INFINIGPU_GET_PARAM / INFINIGPU_PARAM_ABI_VERSION),
 * packed `major << 16 | minor`. This is the number every "gate on negotiated_minor >= N" note in
 * the ABI docs refers to; it lives in a BAR0 register only the kernel driver can read, so it has to
 * come back through an ioctl. Returns 0 and fills *version on success, or a negative errno — in
 * particular -EINVAL from a KMD too old to know the param, which is itself a version answer. */
int infinigpu_get_abi_version(int fd, uint32_t *version);

#ifdef __cplusplus
}
#endif

#endif /* INFINIGPU_KMD_H */
