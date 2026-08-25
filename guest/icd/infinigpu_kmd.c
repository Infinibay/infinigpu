/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * DRM/KMD helpers (see infinigpu_kmd.h). Pure ioctl over the infinigpu render
 * node — no Mesa dependency, so this file compiles standalone against libdrm.
 */

#include "infinigpu_kmd.h"

#include <errno.h>
#include <fcntl.h>   /* O_CLOEXEC/O_RDWR behind DRM_CLOEXEC/DRM_RDWR */
#include <string.h>
#include <sys/mman.h>

#include <xf86drm.h>
#include <drm/drm.h>
#include <drm/drm_mode.h>

#include "infinigpu_drm.h"   /* DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED + the args struct */

int
infinigpu_dumb_alloc(int fd, uint64_t size, uint32_t *handle, uint64_t *actual_size)
{
   struct drm_mode_create_dumb create = {
      /* A flat byte region: 32bpp keeps every DRM helper happy; width rounds the
       * size up to the next 4 bytes (pitch = width*4 ≥ size), height 1. */
      .width = (uint32_t)((size + 3) / 4),
      .height = 1,
      .bpp = 32,
   };

   if (size == 0 || create.width == 0)
      return -EINVAL;

   int ret = drmIoctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &create);
   if (ret != 0)
      return -errno;

   *handle = create.handle;
   *actual_size = create.size;   /* pitch*height, ≥ the requested size */
   return 0;
}

void *
infinigpu_dumb_map(int fd, uint32_t handle, uint64_t size)
{
   struct drm_mode_map_dumb map = { .handle = handle };

   if (drmIoctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &map) != 0)
      return NULL;

   void *ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                    (off_t)map.offset);
   if (ptr == MAP_FAILED)
      return NULL;
   return ptr;
}

void
infinigpu_dumb_unmap(void *ptr, uint64_t size)
{
   if (ptr)
      munmap(ptr, size);
}

void
infinigpu_gem_close(int fd, uint32_t handle)
{
   struct drm_gem_close close = { .handle = handle };
   drmIoctl(fd, DRM_IOCTL_GEM_CLOSE, &close);
}

int
infinigpu_prime_handle_to_fd(int fd, uint32_t handle, int *out_fd)
{
   *out_fd = -1;
   if (fd < 0 || handle == 0)
      return -EINVAL;

   /* PRIME-export a GEM handle to a dma-buf fd. The infinigpu KMD is drm_gem_dma
    * (CMA), so DRM_CAP_PRIME advertises EXPORT and drmPrimeHandleToFD works out of
    * the box — this is what WSI's DRM/display present path re-imports (drmModeAddFB2)
    * onto the infinigpu scanout. DRM_RDWR so the host can also map it read-write. */
   int dfd = -1;
   int ret = drmPrimeHandleToFD(fd, handle, DRM_CLOEXEC | DRM_RDWR, &dfd);
   if (ret != 0)
      return ret < 0 ? ret : -errno;
   *out_fd = dfd;
   return 0;
}

int
infinigpu_prime_fd_to_handle(int fd, int dmabuf_fd, uint32_t *out_handle)
{
   *out_handle = 0;
   if (fd < 0 || dmabuf_fd < 0)
      return -EINVAL;

   uint32_t handle = 0;
   int ret = drmPrimeFDToHandle(fd, dmabuf_fd, &handle);
   if (ret != 0)
      return ret < 0 ? ret : -errno;
   *out_handle = handle;
   return 0;
}

void *
infinigpu_dmabuf_map(int dmabuf_fd, uint64_t size)
{
   void *ptr = mmap(NULL, (size_t)size, PROT_READ | PROT_WRITE, MAP_SHARED, dmabuf_fd, 0);
   return ptr == MAP_FAILED ? NULL : ptr;
}

int
infinigpu_submit_forwarded(int fd, uint32_t bo_handle, uint64_t bo_offset, uint32_t width,
                           uint32_t height, const void *payload, uint32_t payload_len)
{
   struct drm_infinigpu_submit_forwarded args;

   memset(&args, 0, sizeof(args));
   args.bo_handle = bo_handle;
   args.width = width;
   args.height = height;
   args.payload_len = payload_len;
   args.payload_ptr = (uint64_t)(uintptr_t)payload;
   args.bo_offset = bo_offset;

   if (drmIoctl(fd, DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED, &args) != 0)
      return -errno;
   return 0;
}

int
infinigpu_register_blob(int fd, uint32_t bo_handle, uint32_t offset, uint32_t size,
                        uint32_t *res_id)
{
   struct drm_infinigpu_register_blob args;

   memset(&args, 0, sizeof(args));
   args.bo_handle = bo_handle;
   args.offset = offset;
   args.size = size;

   if (drmIoctl(fd, DRM_IOCTL_INFINIGPU_REGISTER_BLOB, &args) != 0)
      return -errno;
   *res_id = args.res_id;
   return 0;
}

void
infinigpu_unregister_blob(int fd, uint32_t res_id)
{
   struct drm_infinigpu_unregister_blob args;

   memset(&args, 0, sizeof(args));
   args.res_id = res_id;
   drmIoctl(fd, DRM_IOCTL_INFINIGPU_UNREGISTER_BLOB, &args);
}

bool
infinigpu_kmd_honours_bo_offset(int fd)
{
   struct drm_infinigpu_get_param args;

   memset(&args, 0, sizeof(args));
   args.param = INFINIGPU_PARAM_SUBMIT_BO_OFFSET;

   /* Any failure means NO. -EINVAL is the expected one — a driver that predates the field answers it
    * for an unknown param — and treating every other errno the same way is deliberate: the cost of
    * guessing wrong in this direction is a render written at the buffer's base, which puts the pixels
    * where the image is not AND clobbers whatever sub-allocation sits at offset 0. The cost of
    * guessing wrong in the safe direction is the scratch detour, i.e. slower and correct. */
   if (drmIoctl(fd, DRM_IOCTL_INFINIGPU_GET_PARAM, &args) != 0)
      return false;
   return args.value == 1;
}

int
infinigpu_get_abi_version(int fd, uint32_t *version)
{
   struct drm_infinigpu_get_param args;

   memset(&args, 0, sizeof(args));
   args.param = INFINIGPU_PARAM_ABI_VERSION;

   if (drmIoctl(fd, DRM_IOCTL_INFINIGPU_GET_PARAM, &args) != 0)
      return -errno;
   /* The register is 32 bits; the ioctl carries it in a u64 so the param channel can also answer
    * wider questions later. Anything above 32 bits here would be a kernel that means something
    * else by this param, which is exactly the drift this call exists to catch. */
   if (args.value > 0xffffffffull)
      return -EPROTO;
   *version = (uint32_t)args.value;
   return 0;
}
