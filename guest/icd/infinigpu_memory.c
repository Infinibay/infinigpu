/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * VkDeviceMemory: a DRM "dumb" buffer (contiguous, DMA-backed, mmappable) is the
 * storage for every allocation. The color image lands in one of these; at submit
 * the KMD resolves its dma_addr from the GEM handle and the host DMA-writes the
 * render into it. Signatures cribbed from lavapipe (lvp_device.c) and nvk.
 */

#include "infinigpu_private.h"
#include "infinigpu_kmd.h"
#include "infinigpu_copy_bounds.h"

#include "vk_log.h"
#include "vk_util.h"

#include <stdlib.h>
#include <unistd.h>

/* --- GEM handle references (see infinigpu_physical_device::gem_ref) --------------------------- */

void
infinigpu_gem_ref(struct infinigpu_physical_device *pdev, uint32_t handle)
{
   if (handle == 0 || pdev->drm_fd < 0)
      return;
   mtx_lock(&pdev->gem_ref_lock);
   if (handle >= pdev->gem_ref_cap) {
      /* Grow to just past the handle. Handles are dense and small, so this settles almost at once
       * and the table never becomes a meaningful allocation. A failed grow is not fatal: the
       * handle simply goes untracked, which restores the previous close-on-first-free behaviour
       * for that one buffer rather than losing the allocation. */
      uint32_t want = handle + 64u;
      uint32_t *grown = realloc(pdev->gem_ref, want * sizeof(*grown));
      if (grown == NULL) {
         mtx_unlock(&pdev->gem_ref_lock);
         IGPU_TRACE("gem_ref: out of memory tracking handle %u — it will be closed on first free",
                    handle);
         return;
      }
      memset(grown + pdev->gem_ref_cap, 0, (want - pdev->gem_ref_cap) * sizeof(*grown));
      pdev->gem_ref = grown;
      pdev->gem_ref_cap = want;
   }
   pdev->gem_ref[handle]++;
   mtx_unlock(&pdev->gem_ref_lock);
}

void
infinigpu_gem_unref(struct infinigpu_physical_device *pdev, uint32_t handle)
{
   if (handle == 0 || pdev->drm_fd < 0)
      return;
   bool close_it = true;
   mtx_lock(&pdev->gem_ref_lock);
   if (handle < pdev->gem_ref_cap && pdev->gem_ref[handle] > 0)
      close_it = (--pdev->gem_ref[handle] == 0);
   mtx_unlock(&pdev->gem_ref_lock);
   /* Untracked handles (the realloc-failed case above) close immediately, as they did before. */
   if (close_it)
      infinigpu_gem_close(pdev->drm_fd, handle);
   else
      IGPU_TRACE("FreeMemory: gem=%u still named by another VkDeviceMemory — not closing", handle);
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_AllocateMemory(VkDevice _device,
                         const VkMemoryAllocateInfo *pAllocateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkDeviceMemory *pMemory)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   struct infinigpu_device_memory *mem;
   int drm_fd = dev->physical_device->drm_fd;

   IGPU_TRACE("AllocateMemory: size=%llu typeIndex=%u",
              (unsigned long long)pAllocateInfo->allocationSize,
              pAllocateInfo->memoryTypeIndex);

   *pMemory = VK_NULL_HANDLE;

   /* There is exactly one advertised memory type. Validate this before the common runtime records
    * the index, so a direct call that skipped the physical-device query cannot create an object
    * whose type the driver does not implement. */
   if (pAllocateInfo->memoryTypeIndex != 0)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   const VkExportMemoryAllocateInfo *export_info =
      vk_find_struct_const(pAllocateInfo->pNext, EXPORT_MEMORY_ALLOCATE_INFO);
   const VkImportMemoryFdInfoKHR *imp =
      vk_find_struct_const(pAllocateInfo->pNext, IMPORT_MEMORY_FD_INFO_KHR);
   const VkMemoryAllocateFlagsInfo *flags_info =
      vk_find_struct_const(pAllocateInfo->pNext, MEMORY_ALLOCATE_FLAGS_INFO);
   const VkMemoryOpaqueCaptureAddressAllocateInfo *capture_address_info =
      vk_find_struct_const(pAllocateInfo->pNext, MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO);
   const VkExternalMemoryHandleTypeFlags export_types =
      export_info ? export_info->handleTypes : 0;
   const VkExternalMemoryHandleTypeFlagBits import_type =
      imp ? imp->handleType : 0;
   const VkMemoryAllocateFlags unsupported_address_flags =
      VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
      VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;

   /* bufferDeviceAddress and bufferDeviceAddressCaptureReplay are both absent from the advertised
    * feature table, and this ICD has no guest or wire implementation for device addresses. Reject
    * their allocation-side contract before the common runtime records flags on otherwise usable
    * memory. DEVICE_MASK remains legal for this single-device implementation. */
   if (flags_info && (flags_info->flags & unsupported_address_flags))
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "infinigpu: unsupported memory allocation address flags 0x%x",
                       flags_info->flags & unsupported_address_flags);
   if (capture_address_info && capture_address_info->opaqueCaptureAddress != 0)
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "infinigpu: opaque memory capture addresses are unsupported");

   /* External-memory queries advertise DMA_BUF and OPAQUE_FD independently: each is compatible
    * only with itself. Enforce that declaration here, before vk_device_memory_create parses the
    * chain (and, critically, before a successful fd import could consume the caller's descriptor).
    * This also prevents unsupported fd handle types from reaching assertions in Mesa's common
    * parser. A zero handle type is the specified no-import/no-export sentinel. */
   if (export_types != 0 &&
       export_types != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT &&
       export_types != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "infinigpu: unsupported or incompatible export handle mask 0x%x",
                       export_types);
   if (import_type != 0 &&
       import_type != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT &&
       import_type != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "infinigpu: unsupported import handle type 0x%x", import_type);
   if (import_type != 0 && export_types != 0 && export_types != import_type)
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "infinigpu: import type 0x%x is incompatible with export mask 0x%x",
                       import_type, export_types);

   /* allocationSize==0 is legal — vk_device_memory_create would assert. */
   if (pAllocateInfo->allocationSize == 0) {
      *pMemory = VK_NULL_HANDLE;
      return VK_SUCCESS;
   }

   /* vk_device_memory_create zallocs the whole struct and auto-parses the alloc
    * pNext (size/type_index/flags/import+export handle types). Retain the dedicated image separately:
    * the common runtime does not store VkMemoryDedicatedAllocateInfo, while BindImageMemory2 must
    * enforce the image's requiresDedicatedAllocation contract before accepting this backing. */
   mem = vk_device_memory_create(&dev->vk, pAllocateInfo, pAllocator, sizeof(*mem));
   if (!mem)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   const VkMemoryDedicatedAllocateInfo *dedicated =
      vk_find_struct_const(pAllocateInfo->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
   if (dedicated) {
      mem->dedicated_image = dedicated->image;
      mem->dedicated_buffer = dedicated->buffer;
   }

   /* ---- VkImportMemoryFdInfoKHR: adopt an EXISTING buffer instead of making a new one.
    *
    * THIS IS WHAT MAKES A CLIENT WINDOW VISIBLE. mutter does not upload a Wayland client's
    * surface — it IMPORTS the client's dma-buf (zwp_linux_dmabuf → EGLImage → zink
    * zink_create_resource_from_handle → vkAllocateMemory with this struct) and samples it
    * straight from the producer's pages. Until now this whole struct was ignored: the branch
    * below ran unconditionally and handed back a FRESH, EMPTY dumb BO. Nothing failed, and
    * that was the trap — the import "succeeded", the image was tightly packed, it registered
    * as a host blob and forwarded as a real mode-2 texture-by-reference, and the compositor
    * dutifully sampled it. It was full of zeros. Zero in a BGRA8 texture is transparent, so
    * the window drew NOTHING and the desktop looked untouched: no error, no white placeholder,
    * no black rectangle, just no window. Every surface mutter renders ITSELF (wallpaper, dock,
    * top bar, its own offscreens) was unaffected, because those go through our own upload path
    * — which is exactly why the greeter and the shell always looked correct and only real
    * application windows were missing.
    *
    * The import is a PRIME fd→handle on our own DRM node. Both sides of this compositor are
    * the same device, so drm_gem_prime_import returns the ORIGINAL GEM object: the handle
    * names the producer's pages, the KMD resolves the same dma_addr for a blob registration,
    * and the host samples the very memory the client rendered into. No copy, and no second
    * mapping of the same buffer to keep coherent.
    *
    * Fail LOUDLY (VK_ERROR_INVALID_EXTERNAL_HANDLE) rather than falling through to a fresh
    * allocation: a silent empty buffer is precisely the failure that cost this investigation,
    * and a caller that gets an error can fall back, while one that gets zeros cannot tell. */
   if (imp && imp->handleType != 0) {
      if (imp->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT &&
          imp->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT) {
         vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "infinigpu: unsupported external memory handle type 0x%x",
                          imp->handleType);
      }
      if (drm_fd < 0 || imp->fd < 0) {
         vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "infinigpu: cannot import fd %d without a DRM node", imp->fd);
      }
      if (infinigpu_prime_fd_to_handle(drm_fd, imp->fd, &mem->gem_handle) != 0) {
         vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "infinigpu: PRIME import of fd %d failed", imp->fd);
      }
      mem->map_size = pAllocateInfo->allocationSize;
      /* Same-device import gives back a dumb-mappable object, so the normal path works; an
       * object that is not dumb-mappable is mmapped through the dma-buf itself. */
      mem->map = infinigpu_dumb_map(drm_fd, mem->gem_handle, mem->map_size);
      if (!mem->map)
         mem->map = infinigpu_dmabuf_map(imp->fd, mem->map_size);
      if (!mem->map) {
         /* Not referenced yet, but the handle may still be another object's — drop it the same
          * way rather than closing a name we do not exclusively own. */
         infinigpu_gem_ref(dev->physical_device, mem->gem_handle);
         infinigpu_gem_unref(dev->physical_device, mem->gem_handle);
         vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "infinigpu: imported dma-buf fd %d is not mappable", imp->fd);
      }
      /* The import may well have returned a handle another VkDeviceMemory already owns — that is
       * the same-device case this whole branch exists for. Reference it so whichever object is
       * freed first does not close the buffer out from under the other. */
      infinigpu_gem_ref(dev->physical_device, mem->gem_handle);
      IGPU_TRACE("AllocateMemory: IMPORTED fd=%d -> gem=%u size=%llu map=%p",
                 imp->fd, mem->gem_handle, (unsigned long long)mem->map_size, mem->map);
      /* Vulkan transfers fd ownership to the implementation on a SUCCESSFUL import (and only
       * then — every error path above leaves it to the caller). The mapping and the GEM handle
       * each hold their own reference, so closing here does not drop the buffer. */
      close(imp->fd);
      *pMemory = infinigpu_device_memory_to_handle(mem);
      return VK_SUCCESS;
   }

   if (drm_fd < 0) {
      /* Smoke/dev host without a real infinigpu DRM node (drm_fd < 0 only ever
       * happens under INFINIGPU_SMOKE_ANY_NODE — a production guest either has the
       * node or enumerates no device). Back the allocation with plain host memory
       * so every CPU-mapped path still works for bring-up: WSI software present
       * (memcpy from the map), buffer reads, readback. A forwarded DRAW still needs
       * a real node (no dma_addr), but the whole swapchain/present path is testable.
       * gem_handle stays 0; FreeMemory frees() rather than munmap+gem_close. */
      mem->map = malloc(pAllocateInfo->allocationSize);
      if (!mem->map) {
         vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      mem->map_size = pAllocateInfo->allocationSize;
      mem->gem_handle = 0;
      *pMemory = infinigpu_device_memory_to_handle(mem);
      return VK_SUCCESS;
   }

   if (infinigpu_dumb_alloc(drm_fd, pAllocateInfo->allocationSize,
                            &mem->gem_handle, &mem->map_size) != 0) {
      vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   infinigpu_gem_ref(dev->physical_device, mem->gem_handle);

   mem->map = infinigpu_dumb_map(drm_fd, mem->gem_handle, mem->map_size);
   if (!mem->map) {
      infinigpu_gem_unref(dev->physical_device, mem->gem_handle);
      vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
      return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);
   }

   /* The GEM handle's whole life is traced (here, on import above, and in FreeMemory) because the
    * only thing the KMD can say when a submit names a handle it cannot find is -ENOENT, which is
    * indistinguishable between "never existed on this fd", "already closed" and "belongs to another
    * drm_file". Pairing this line with the close below answers that from one log. */
   IGPU_TRACE("AllocateMemory: gem=%u fd=%d size=%llu map=%p", mem->gem_handle, drm_fd,
              (unsigned long long)mem->map_size, mem->map);
   *pMemory = infinigpu_device_memory_to_handle(mem);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_FreeMemory(VkDevice _device, VkDeviceMemory _mem,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_device_memory, mem, _mem);

   if (!mem)
      return;

   if (dev->physical_device->drm_fd < 0) {
      /* Smoke host-malloc fallback (see AllocateMemory): plain free, no DRM. */
      free(mem->map);
   } else {
      if (mem->map)
         infinigpu_dumb_unmap(mem->map, mem->map_size);
      IGPU_TRACE("FreeMemory: gem=%u fd=%d", mem->gem_handle, dev->physical_device->drm_fd);
      infinigpu_gem_unref(dev->physical_device, mem->gem_handle);
   }
   vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_MapMemory2KHR(VkDevice _device,
                        const VkMemoryMapInfoKHR *pMemoryMapInfo,
                        void **ppData)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_device_memory, mem, pMemoryMapInfo->memory);

   *ppData = NULL;
   uint64_t mapped_size = 0;
   if (mem == NULL || mem->map == NULL ||
       !infinigpu_memory_map_range_fits(mem ? mem->vk.size : 0,
                                        mem ? mem->map_size : 0,
                                        pMemoryMapInfo->offset,
                                        pMemoryMapInfo->size,
                                        pMemoryMapInfo->size == VK_WHOLE_SIZE,
                                        &mapped_size))
      return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);

   /* The whole BO is persistently mmapped; expose only the validated requested subrange. */
   *ppData = (char *)mem->map + pMemoryMapInfo->offset;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_UnmapMemory2KHR(VkDevice _device,
                          const VkMemoryUnmapInfoKHR *pMemoryUnmapInfo)
{
   /* Persistent mapping — unmapped only at FreeMemory. */
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_FlushMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount,
                                  const VkMappedMemoryRange *pMemoryRanges)
{
   /* Dumb buffers are host-coherent here. */
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_InvalidateMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount,
                                       const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_GetDeviceMemoryCommitment(VkDevice _device, VkDeviceMemory _mem,
                                    VkDeviceSize *pCommittedMemoryInBytes)
{
   VK_FROM_HANDLE(infinigpu_device_memory, mem, _mem);

   /* Every allocation is fully backed at AllocateMemory time; only a defensive null handle has
    * no committed storage. */
   *pCommittedMemoryInBytes = mem ? mem->vk.size : 0;
}

VKAPI_ATTR uint64_t VKAPI_CALL
infinigpu_GetDeviceMemoryOpaqueCaptureAddress(
   VkDevice _device, const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   /* bufferDeviceAddressCaptureReplay is not advertised, and allocation rejects every nonzero
    * VkMemoryOpaqueCaptureAddressAllocateInfo value. Keep the core-1.2 query deterministic if an
    * application resolves it by API version despite the disabled feature. */
   return 0;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
infinigpu_GetBufferDeviceAddress(VkDevice _device, const VkBufferDeviceAddressInfo *pInfo)
{
   /* bufferDeviceAddress is disabled, so no buffer has a device address. The core 1.2 command can
    * still be resolved by API version; return the Vulkan-defined unavailable-address sentinel. */
   return 0;
}

VKAPI_ATTR uint64_t VKAPI_CALL
infinigpu_GetBufferOpaqueCaptureAddress(VkDevice _device,
                                        const VkBufferDeviceAddressInfo *pInfo)
{
   /* bufferDeviceAddressCaptureReplay is disabled and allocation rejects capture-replay flags. */
   return 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_GetMemoryFdKHR(VkDevice _device,
                         const VkMemoryGetFdInfoKHR *pGetFdInfo,
                         int *pFd)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_device_memory, mem, pGetFdInfo->memory);

   /* A failed export must not leave a descriptor supplied by the caller looking valid. */
   *pFd = -1;

   /* We only export dma-buf (the WSI DRM/display present path asks for exactly this
    * to page-flip a swapchain image onto the infinigpu scanout). The backing is a
    * drm_gem_dma dumb buffer; PRIME-export its GEM handle. */
   if (pGetFdInfo->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT &&
       pGetFdInfo->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   if (mem == NULL || mem->gem_handle == 0 || dev->physical_device->drm_fd < 0)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   const VkExternalMemoryHandleTypeFlags exportable =
      mem->vk.export_handle_types |
      (mem->vk.import_handle_type == pGetFdInfo->handleType ? mem->vk.import_handle_type : 0);
   if (!(exportable & pGetFdInfo->handleType))
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   int fd = -1;
   int ret = infinigpu_prime_handle_to_fd(dev->physical_device->drm_fd,
                                          mem->gem_handle, &fd);
   if (ret != 0)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   *pFd = fd;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_GetMemoryFdPropertiesKHR(VkDevice _device,
                                   VkExternalMemoryHandleTypeFlagBits handleType,
                                   int fd,
                                   VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);

   pMemoryFdProperties->memoryTypeBits = 0;
   if (handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT ||
       fd < 0 || dev->physical_device->drm_fd < 0)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   /* Prove that this is an importable dma-buf rather than trusting an arbitrary open fd. PRIME may
    * return a handle already owned by another VkDeviceMemory, so route the temporary name through
    * the shared reference table instead of closing it unconditionally. */
   uint32_t handle = 0;
   if (infinigpu_prime_fd_to_handle(dev->physical_device->drm_fd, fd, &handle) != 0 || handle == 0)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   infinigpu_gem_ref(dev->physical_device, handle);
   infinigpu_gem_unref(dev->physical_device, handle);

   /* Single memory type (index 0) backs every allocation on this driver. */
   pMemoryFdProperties->memoryTypeBits = 1u;
   return VK_SUCCESS;
}
