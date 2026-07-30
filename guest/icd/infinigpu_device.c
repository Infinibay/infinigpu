/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * VkDevice + VkQueue.  Cribbed from lavapipe (lvp_CreateDevice /
 * lvp_queue_init).  IMMEDIATE submit mode: the driver_submit hook
 * (infinigpu_queue_submit, infinigpu_sync.c) runs synchronously on the calling
 * thread and blocks on the forwarded-draw ioctl.
 */

#include "infinigpu_private.h"
#include "infinigpu_kmd.h"   /* infinigpu_gem_close — the signalled-fence source BO */

#include <unistd.h>

#include "vk_alloc.h"
#include "vk_log.h"

static VkResult
infinigpu_queue_init(struct infinigpu_device *device,
                     struct infinigpu_queue *queue,
                     const VkDeviceQueueCreateInfo *create_info,
                     uint32_t index_in_family)
{
   /* vk_queue_init: src/vulkan/runtime/vk_queue.h
    *   (queue, device, pCreateInfo, index_in_family) */
   VkResult result = vk_queue_init(&queue->vk, &device->vk, create_info,
                                   index_in_family);
   if (result != VK_SUCCESS)
      return result;

   queue->device = device;
   queue->vk.driver_submit = infinigpu_queue_submit;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateDevice(VkPhysicalDevice physicalDevice,
                       const VkDeviceCreateInfo *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkDevice *pDevice)
{
   VK_FROM_HANDLE(infinigpu_physical_device, physical_device, physicalDevice);
   struct infinigpu_device *device;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
   IGPU_TRACE("CreateDevice: %u exts, %u queues", pCreateInfo->enabledExtensionCount,
              pCreateInfo->queueCreateInfoCount);

   device = vk_zalloc2(&physical_device->vk.instance->alloc, pAllocator,
                       sizeof(*device), 8,
                       VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device)
      return vk_error(physical_device, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_device_dispatch_table dispatch_table;
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &infinigpu_device_entrypoints, true);
   /* Merge the common WSI swapchain entrypoints (vkCreateSwapchainKHR /
    * AcquireNextImageKHR / QueuePresentKHR / GetSwapchainImagesKHR).
    * overwrite=false: our own entries always win. */
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_device_entrypoints, false);

   /* vk_device_init: src/vulkan/runtime/vk_device.h
    *   (device, physical_device, dispatch_table, pCreateInfo, alloc).
    * Checks enabled extensions/features against the physical device. */
   VkResult result = vk_device_init(&device->vk, &physical_device->vk,
                                    &dispatch_table, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      vk_free2(&physical_device->vk.instance->alloc, pAllocator, device);
      return result;
   }

   device->physical_device = physical_device;
   /* vk_zalloc2 zeroed the struct, but 0 is a legal fd — spell the "none" state out. */
   device->signalled_fence_dmabuf_fd = -1;
   mtx_init(&device->signalled_fence_mtx, mtx_plain);
   mtx_init(&device->fwd_scratch_mtx, mtx_plain);
   device->fwd_scratch_bo = 0;
   device->fwd_scratch_map = NULL;
   device->fwd_scratch_size = 0;
   IGPU_TRACE("CreateDevice: vk_device_init OK");

   /* Direct-record command buffers (infinigpu_cmd_buffer.c). */
   device->vk.command_buffer_ops = &infinigpu_cmd_buffer_ops;

   /* A single queue in family 0. */
   assert(pCreateInfo->queueCreateInfoCount >= 1);
   result = infinigpu_queue_init(device, &device->queue,
                                 &pCreateInfo->pQueueCreateInfos[0], 0);
   if (result != VK_SUCCESS) {
      vk_device_finish(&device->vk);
      vk_free2(&physical_device->vk.instance->alloc, pAllocator, device);
      return result;
   }

   *pDevice = infinigpu_device_to_handle(device);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroyDevice(VkDevice _device,
                        const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(infinigpu_device, device, _device);

   if (!device)
      return;

   if (device->signalled_fence_dmabuf_fd >= 0)
      close(device->signalled_fence_dmabuf_fd);
   if (device->signalled_fence_bo)
      infinigpu_gem_unref(device->physical_device, device->signalled_fence_bo);
   mtx_destroy(&device->signalled_fence_mtx);

   /* The forward path's cached scratch outlives every submit by design, so THIS is where it is
      released — see `infinigpu_device::fwd_scratch_bo`. */
   if (device->fwd_scratch_map)
      infinigpu_dumb_unmap(device->fwd_scratch_map, device->fwd_scratch_size);
   if (device->fwd_scratch_bo)
      infinigpu_gem_close(device->physical_device->drm_fd, device->fwd_scratch_bo);
   mtx_destroy(&device->fwd_scratch_mtx);

   vk_queue_finish(&device->queue.vk);
   vk_device_finish(&device->vk);
   vk_free2(&device->vk.alloc, pAllocator, device);
}
