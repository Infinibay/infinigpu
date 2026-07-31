/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * VkInstance handling.  Cribbed from lavapipe (lvp_CreateInstance /
 * lvp_GetInstanceProcAddr / lvp_EnumerateInstanceExtensionProperties).
 */

#include "infinigpu_private.h"

#include "vk_alloc.h"
#include "vk_log.h"

/* Surface/WSI instance extensions. KHR_surface + KHR_get_surface_capabilities2
 * are the generic swapchain prerequisites (headless present is always compiled
 * in on non-Windows). KHR_display is added when the build has the KMS display
 * backend (VK_USE_PLATFORM_DISPLAY_KHR). KHR_wayland_surface is added when the
 * build links wayland-client (-Dplatforms=wayland): it is THE gate for windowed
 * GPU present — modern zink presents GL-on-Wayland through kopper, which calls
 * vkCreateWaylandSurfaceKHR directly; without this extension + the wsi_wl backend
 * compiled in, kopper cannot create a native Wayland VkSurface and EGL falls back
 * to swrast/llvmpipe (single-buffered wl_shm). The entrypoints backing all of
 * these come from wsi_instance_entrypoints, merged in infinigpu_CreateInstance. */
const struct vk_instance_extension_table infinigpu_instance_extensions = {
   .KHR_surface                    = true,
   .KHR_get_surface_capabilities2  = true,
   .EXT_headless_surface           = true,
   /* Instance-side dependency of the device's KHR_external_semaphore_fd (which
    * fixes the compositor SIGSEGV). Core in 1.1+, advertised here explicitly. */
   .KHR_external_semaphore_capabilities = true,
   /* THE gate that lets a GTK4 app create a Vulkan INSTANCE at all when this ICD is the only one
    * installed — which is the shipping configuration of a GPU VM.
    *
    * `gdk_display_create_vulkan_instance` puts VK_KHR_get_physical_device_properties2 in its REQUIRED
    * list and hands it to vkCreateInstance verbatim. The loader validates that list against the union
    * of what the ICDs enumerate, not against what they can actually do, so leaving the string out
    * failed instance creation outright: `VK_ERROR_EXTENSION_NOT_PRESENT`, GTK logged "Not using
    * Vulkan", and every GTK4 window silently fell back to the GL renderer. It only LOOKED like it
    * worked on this dev VM because Ubuntu also ships lavapipe, whose ICD enumerated the string on
    * everyone's behalf while GTK went on to render on THIS device — an instance whose extension set
    * came from one driver and whose physical device came from another.
    *
    * ADVERTISE == IMPLEMENT: the extension is core in 1.1 and every one of its six entrypoints is
    * already reachable. Five are this driver's own — GetPhysicalDevice{FormatProperties2,
    * ImageFormatProperties2, MemoryProperties2, QueueFamilyProperties2, SparseImageFormatProperties2}
    * — and Properties2/Features2 come from Mesa's runtime (`vk_common_GetPhysicalDeviceProperties2`
    * / `…Features2`), which is where this driver's flat `vk_properties`/feature tables are read from
    * in the first place. Nothing here is a promise the string is making on its own.
    *
    * KHR_external_memory_capabilities is the same rule one dependency over: the device advertises
    * KHR_external_memory + KHR_external_memory_fd + EXT_external_memory_dma_buf (they are what make
    * gbm allocate real GPU buffers), and this is their instance-side half, exactly as
    * KHR_external_semaphore_capabilities is for the semaphore pair above. Its entrypoint,
    * vkGetPhysicalDeviceExternalBufferProperties, is implemented in infinigpu_physical_device.c. */
   .KHR_get_physical_device_properties2 = true,
   .KHR_external_memory_capabilities    = true,
#ifdef VK_USE_PLATFORM_DISPLAY_KHR
   .KHR_display                    = true,
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
   .KHR_wayland_surface            = true,
#endif
   /* X11. zink's kopper winsys calls VKSCR(CreateXcbSurfaceKHR) for ANY X11 drawable, with no
    * capability check at the call site (zink_kopper.c:103), so an ICD that cannot answer leaves
    * that dispatch slot NULL and every GLX client jumps to address 0 — glxinfo segfaulted and
    * Firefox reported "your browser does not support WebGL" because it never obtained a context.
    * Under a GNOME session that is every X11 app, since they all arrive through Xwayland.
    *
    * Guarded by the platform macros on purpose: these advertise the wsi_instance_entrypoints that
    * only exist when Mesa was configured with the x11 platform, so the advertisement and the
    * implementation are switched by the same build flag and cannot drift apart. */
#ifdef VK_USE_PLATFORM_XCB_KHR
   .KHR_xcb_surface                = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
   .KHR_xlib_surface               = true,
#endif
};

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   *pApiVersion = INFINIGPU_API_VERSION;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_EnumerateInstanceExtensionProperties(const char *pLayerName,
                                               uint32_t *pPropertyCount,
                                               VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);

   /* vk_enumerate_instance_extension_properties: src/vulkan/runtime/vk_instance.h */
   return vk_enumerate_instance_extension_properties(
      &infinigpu_instance_extensions, pPropertyCount, pProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkInstance *pInstance)
{
   struct infinigpu_instance *instance;
   VkResult result;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);

   if (pAllocator == NULL)
      pAllocator = vk_default_allocator();

   instance = vk_zalloc(pAllocator, sizeof(*instance), 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_instance_dispatch_table dispatch_table;
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &infinigpu_instance_entrypoints, true);
   /* Merge the common WSI surface entrypoints (vkCreateHeadlessSurfaceEXT,
    * vkDestroySurfaceKHR, …). overwrite=false: our own entries always win. */
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_instance_entrypoints, false);

   /* vk_instance_init: src/vulkan/runtime/vk_instance.h
    *   (instance, supported_extensions, dispatch_table, pCreateInfo, alloc) */
   result = vk_instance_init(&instance->vk,
                             &infinigpu_instance_extensions,
                             &dispatch_table,
                             pCreateInfo,
                             pAllocator);
   if (result != VK_SUCCESS) {
      vk_free(pAllocator, instance);
      return vk_error(NULL, result);
   }

   /* Common physical-device management (vk_common_EnumeratePhysicalDevices
    * calls ->enumerate; DestroyInstance frees pdevs via ->destroy). */
   instance->vk.physical_devices.enumerate = infinigpu_enumerate_physical_devices;
   instance->vk.physical_devices.destroy = infinigpu_physical_device_destroy;

   *pInstance = infinigpu_instance_to_handle(instance);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroyInstance(VkInstance _instance,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(infinigpu_instance, instance, _instance);

   if (!instance)
      return;

   vk_instance_finish(&instance->vk);
   vk_free(&instance->vk.alloc, instance);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
infinigpu_GetInstanceProcAddr(VkInstance _instance, const char *pName)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   /* vk_instance_get_proc_addr: src/vulkan/runtime/vk_instance.h
    *   (instance, entrypoints, name) */
   return vk_instance_get_proc_addr(instance,
                                    &infinigpu_instance_entrypoints,
                                    pName);
}
