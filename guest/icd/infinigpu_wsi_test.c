/*
 * Copyright 2026 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * infinigpu ICD WSI validation. Exercises the exact path a real DXVK/VKD3D game
 * needs before it can draw anything: create an instance that enables the surface
 * extensions, find the device, create a surface, query its capabilities, create a
 * device with VK_KHR_swapchain, then create a swapchain and (if it allocates)
 * acquire + present a frame.
 *
 * This is a strict regression in every environment: swapchain creation, image
 * enumeration, acquire, and present all MUST succeed.  In particular, a failure
 * from vkCreateSwapchainKHR is never downgraded to a successful "wiring" result;
 * that old behaviour let CI pass without exercising the path under test.
 *
 * A dev-host run uses the ICD's explicit INFINIGPU_SMOKE_ANY_NODE test mode and
 * validates Mesa's headless WSI path.  A real guest run additionally exercises
 * allocation on the infinigpu DRM node.  Neither headless run proves KMS display
 * scanout; that requires a VK_KHR_display surface on the guest primary node.
 *
 * Build (guest, with the Vulkan loader):
 *   cc -O2 -o infinigpu_wsi_test infinigpu_wsi_test.c -lvulkan
 * Run on the dev host (renderD128 is NOT infinigpu here):
 *   VK_DRIVER_FILES=.../infinigpu_devenv_icd.x86_64.json \
 *   INFINIGPU_SMOKE_ANY_NODE=1 ./infinigpu_wsi_test
 * Run in the guest:
 *   VK_DRIVER_FILES=/usr/share/vulkan/icd.d/infinigpu_icd.x86_64.json ./infinigpu_wsi_test
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan.h>

#define CHECK(expr)                                                            \
   do {                                                                        \
      VkResult _r = (expr);                                                    \
      if (_r != VK_SUCCESS) {                                                  \
         fprintf(stderr, "FAIL %s = %d (line %d)\n", #expr, _r, __LINE__);     \
         return 1;                                                             \
      }                                                                        \
   } while (0)

/* Load an instance-level entrypoint (surface/swapchain funcs are extensions the
 * loader may not export as direct symbols). */
#define LOAD(inst, name)                                                       \
   PFN_##name name = (PFN_##name)vkGetInstanceProcAddr((inst), #name);         \
   do {                                                                        \
      if (!name) {                                                             \
         fprintf(stderr, "FAIL could not load %s\n", #name);                   \
         return 1;                                                             \
      }                                                                        \
   } while (0)

static bool
has_ext(const VkExtensionProperties *props, uint32_t n, const char *want)
{
   for (uint32_t i = 0; i < n; i++)
      if (strcmp(props[i].extensionName, want) == 0)
         return true;
   return false;
}

/* Keep image ownership explicit around the real WSI calls.  The tracker is not
 * an alternate presentation implementation: default mode still invokes the
 * loader-provided vkAcquireNextImageKHR/vkQueuePresentKHR pointers.  Injectable
 * function pointers exist only so --fault-self-test can prove that a driver
 * error is returned unchanged and cannot accidentally mutate image state into
 * a successful-looking result. */
struct wsi_tracker {
   VkDevice device;
   VkQueue queue;
   VkSwapchainKHR swapchain;
   uint32_t image_count;
   bool *acquired;
   PFN_vkAcquireNextImageKHR acquire;
   PFN_vkQueuePresentKHR present;
};

static bool
wsi_success(VkResult result)
{
   return result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR;
}

static VkResult
tracked_acquire(struct wsi_tracker *tracker, uint64_t timeout,
                VkSemaphore semaphore, VkFence fence, uint32_t *index)
{
   uint32_t returned_index = UINT32_MAX;
   VkResult result = tracker->acquire(tracker->device, tracker->swapchain,
                                      timeout, semaphore, fence,
                                      &returned_index);
   if (!wsi_success(result)) {
      /* The output is undefined on failure.  Do not expose it and, crucially,
       * do not mark an image acquired. */
      *index = UINT32_MAX;
      return result;
   }
   if (returned_index >= tracker->image_count) {
      fprintf(stderr, "FAIL acquire returned out-of-range image %u (count=%u)\n",
              returned_index, tracker->image_count);
      *index = UINT32_MAX;
      return VK_ERROR_UNKNOWN;
   }
   if (tracker->acquired[returned_index]) {
      fprintf(stderr, "FAIL acquire returned image %u while still acquired\n",
              returned_index);
      *index = UINT32_MAX;
      return VK_ERROR_UNKNOWN;
   }

   tracker->acquired[returned_index] = true;
   *index = returned_index;
   return result;
}

static VkResult
tracked_present(struct wsi_tracker *tracker, uint32_t index,
                uint32_t wait_count, const VkSemaphore *waits,
                VkResult *per_swapchain_result)
{
   if (index >= tracker->image_count || !tracker->acquired[index]) {
      fprintf(stderr, "FAIL refusing present of image %u that is not acquired\n",
              index);
      return VK_ERROR_UNKNOWN;
   }

   VkResult per_result = VK_ERROR_UNKNOWN;
   VkPresentInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
      .waitSemaphoreCount = wait_count,
      .pWaitSemaphores = waits,
      .swapchainCount = 1,
      .pSwapchains = &tracker->swapchain,
      .pImageIndices = &index,
      .pResults = &per_result,
   };
   VkResult result = tracker->present(tracker->queue, &info);
   if (per_swapchain_result)
      *per_swapchain_result = per_result;

   /* Both result channels must report success.  A global success must never
    * hide a per-swapchain failure, and a failed present conservatively keeps
    * ownership acquired so the harness cannot claim a completed transition. */
   if (!wsi_success(result))
      return result;
   if (!wsi_success(per_result))
      return per_result;

   tracker->acquired[index] = false;
   return result;
}

struct injected_wsi {
   VkResult acquire_result;
   uint32_t acquire_index;
   VkResult present_result;
   VkResult per_present_result;
   uint32_t acquire_calls;
   uint32_t present_calls;
   uint64_t acquire_timeout;
   VkSemaphore acquire_semaphore;
   VkFence acquire_fence;
   uint32_t present_index;
   uint32_t present_wait_count;
   VkSemaphore present_wait;
};
static struct injected_wsi injected;

static VKAPI_ATTR VkResult VKAPI_CALL
injected_acquire(VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout,
                 VkSemaphore semaphore, VkFence fence, uint32_t *index)
{
   (void)device;
   (void)swapchain;
   injected.acquire_calls++;
   injected.acquire_timeout = timeout;
   injected.acquire_semaphore = semaphore;
   injected.acquire_fence = fence;
   *index = injected.acquire_index;
   return injected.acquire_result;
}

static VKAPI_ATTR VkResult VKAPI_CALL
injected_present(VkQueue queue, const VkPresentInfoKHR *info)
{
   (void)queue;
   injected.present_calls++;
   injected.present_index = info->pImageIndices[0];
   injected.present_wait_count = info->waitSemaphoreCount;
   injected.present_wait = info->waitSemaphoreCount ? info->pWaitSemaphores[0]
                                                     : VK_NULL_HANDLE;
   if (info->pResults)
      info->pResults[0] = injected.per_present_result;
   return injected.present_result;
}

#define SELF_CHECK(expr)                                                        \
   do {                                                                         \
      if (!(expr)) {                                                            \
         fprintf(stderr, "FAIL fault self-test: %s (line %d)\n", #expr,       \
                 __LINE__);                                                     \
         return 1;                                                              \
      }                                                                         \
   } while (0)

static int
fault_self_test(void)
{
   bool acquired[2] = { false, false };
   struct wsi_tracker tracker = {
      .image_count = 2,
      .acquired = acquired,
      .acquire = injected_acquire,
      .present = injected_present,
   };
   uint32_t index = 7;
   const VkSemaphore acquire_sem = (VkSemaphore)(uintptr_t)0x1234;
   const VkFence acquire_fence = (VkFence)(uintptr_t)0x5678;
   const VkSemaphore render_done = (VkSemaphore)(uintptr_t)0x9abc;

   injected = (struct injected_wsi) {
      .acquire_result = VK_ERROR_OUT_OF_DATE_KHR,
      .acquire_index = 0,
   };
   SELF_CHECK(tracked_acquire(&tracker, 41, acquire_sem, acquire_fence,
                              &index) == VK_ERROR_OUT_OF_DATE_KHR);
   SELF_CHECK(injected.acquire_calls == 1 && injected.acquire_timeout == 41);
   SELF_CHECK(injected.acquire_semaphore == acquire_sem &&
              injected.acquire_fence == acquire_fence);
   SELF_CHECK(index == UINT32_MAX && !acquired[0] && !acquired[1]);

   injected.acquire_result = VK_SUCCESS;
   injected.acquire_index = 2; /* one past the end must be rejected safely */
   SELF_CHECK(tracked_acquire(&tracker, 0, VK_NULL_HANDLE, VK_NULL_HANDLE,
                              &index) == VK_ERROR_UNKNOWN);
   SELF_CHECK(index == UINT32_MAX && !acquired[0] && !acquired[1]);

   injected.acquire_index = 1;
   SELF_CHECK(tracked_acquire(&tracker, UINT64_MAX, acquire_sem, VK_NULL_HANDLE,
                              &index) == VK_SUCCESS);
   SELF_CHECK(index == 1 && acquired[1]);
   SELF_CHECK(injected.acquire_timeout == UINT64_MAX &&
              injected.acquire_semaphore == acquire_sem &&
              injected.acquire_fence == VK_NULL_HANDLE);

   /* A duplicate acquisition and a present of an unacquired index are state
    * errors detected before they can become false successes. */
   SELF_CHECK(tracked_acquire(&tracker, 0, VK_NULL_HANDLE, acquire_fence,
                              &index) == VK_ERROR_UNKNOWN);
   SELF_CHECK(acquired[1]);
   SELF_CHECK(tracked_present(&tracker, 0, 0, NULL, NULL) == VK_ERROR_UNKNOWN);
   SELF_CHECK(injected.present_calls == 0);

   injected.present_result = VK_ERROR_DEVICE_LOST;
   injected.per_present_result = VK_ERROR_DEVICE_LOST;
   VkResult per_result = VK_SUCCESS;
   SELF_CHECK(tracked_present(&tracker, 1, 1, &render_done, &per_result) ==
              VK_ERROR_DEVICE_LOST);
   SELF_CHECK(per_result == VK_ERROR_DEVICE_LOST && acquired[1]);
   SELF_CHECK(injected.present_index == 1 && injected.present_wait_count == 1 &&
              injected.present_wait == render_done);

   /* Also prove that a global success cannot conceal pResults failure. */
   injected.present_result = VK_SUCCESS;
   injected.per_present_result = VK_ERROR_OUT_OF_DATE_KHR;
   SELF_CHECK(tracked_present(&tracker, 1, 1, &render_done, &per_result) ==
              VK_ERROR_OUT_OF_DATE_KHR);
   SELF_CHECK(per_result == VK_ERROR_OUT_OF_DATE_KHR && acquired[1]);

   injected.present_result = VK_SUBOPTIMAL_KHR;
   injected.per_present_result = VK_SUCCESS;
   SELF_CHECK(tracked_present(&tracker, 1, 1, &render_done, &per_result) ==
              VK_SUBOPTIMAL_KHR);
   SELF_CHECK(per_result == VK_SUCCESS && !acquired[1]);

   printf("PASS fault self-test: acquire/present errors propagate and image "
          "ownership changes only after complete success\n");
   return 0;
}

int
main(int argc, char **argv)
{
   if (argc > 2 || (argc == 2 && strcmp(argv[1], "--fault-self-test") != 0)) {
      fprintf(stderr, "usage: %s [--fault-self-test]\n", argv[0]);
      return 2;
   }
   if (fault_self_test() != 0)
      return 1;
   if (argc == 2)
      return 0;

   /* 1. Instance with the surface extensions a windowed app enables. */
   const char *inst_exts[] = {
      VK_KHR_SURFACE_EXTENSION_NAME,
      VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME,
   };
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "infinigpu-wsi-test",
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
      .enabledExtensionCount = 2,
      .ppEnabledExtensionNames = inst_exts,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, NULL, &instance));
   printf("ok  instance (KHR_surface + EXT_headless_surface enabled)\n");

   LOAD(instance, vkCreateHeadlessSurfaceEXT);
   LOAD(instance, vkDestroySurfaceKHR);
   LOAD(instance, vkGetPhysicalDeviceSurfaceSupportKHR);
   LOAD(instance, vkGetPhysicalDeviceSurfaceCapabilitiesKHR);
   LOAD(instance, vkGetPhysicalDeviceSurfaceFormatsKHR);
   LOAD(instance, vkGetPhysicalDeviceSurfacePresentModesKHR);
   LOAD(instance, vkCreateSwapchainKHR);
   LOAD(instance, vkDestroySwapchainKHR);
   LOAD(instance, vkGetSwapchainImagesKHR);
   LOAD(instance, vkAcquireNextImageKHR);
   LOAD(instance, vkQueuePresentKHR);

   /* 2. Physical device. */
   uint32_t ndev = 1;
   VkPhysicalDevice pdev;
   CHECK(vkEnumeratePhysicalDevices(instance, &ndev, &pdev));
   if (ndev == 0) {
      fprintf(stderr, "FAIL no physical device\n");
      return 1;
   }
   printf("ok  physical device\n");

   /* 3. VK_KHR_swapchain must be advertised. */
   uint32_t next = 0;
   CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &next, NULL));
   VkExtensionProperties *dext = calloc(next, sizeof(*dext));
   CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &next, dext));
   if (!has_ext(dext, next, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
      fprintf(stderr, "FAIL VK_KHR_swapchain not advertised\n");
      return 1;
   }
   printf("ok  VK_KHR_swapchain advertised (%u device extensions)\n", next);
   free(dext);

   /* 4. Headless surface. */
   VkHeadlessSurfaceCreateInfoEXT sci = {
      .sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT,
   };
   VkSurfaceKHR surface;
   CHECK(vkCreateHeadlessSurfaceEXT(instance, &sci, NULL, &surface));
   printf("ok  headless surface\n");

   /* 5. Surface queries — the ones a swapchain setup runs. */
   VkBool32 supported = VK_FALSE;
   CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(pdev, 0, surface, &supported));
   VkSurfaceCapabilitiesKHR caps;
   CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pdev, surface, &caps));
   uint32_t nfmt = 0;
   CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(pdev, surface, &nfmt, NULL));
   VkSurfaceFormatKHR *fmts = calloc(nfmt ? nfmt : 1, sizeof(*fmts));
   CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(pdev, surface, &nfmt, fmts));
   uint32_t nmode = 0;
   CHECK(vkGetPhysicalDeviceSurfacePresentModesKHR(pdev, surface, &nmode, NULL));
   printf("ok  surface queries: support=%d, %u formats, %u present modes, "
          "minImages=%u\n", supported, nfmt, nmode, caps.minImageCount);
   if (nfmt == 0) {
      fprintf(stderr, "FAIL surface exposes no formats\n");
      return 1;
   }

   /* 6. Device with VK_KHR_swapchain enabled. */
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   const char *dev_exts[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = dev_exts,
   };
   VkDevice device;
   CHECK(vkCreateDevice(pdev, &dci, NULL, &device));
   printf("ok  device (VK_KHR_swapchain enabled)\n");
   printf("PASS WSI wiring: a swapchain-using app now creates instance + surface "
          "+ device instead of VK_ERROR_EXTENSION_NOT_PRESENT.\n");

   VkQueue queue;
   vkGetDeviceQueue(device, 0, 0, &queue);

   /* 7. Swapchain — allocates images through the ICD's own image/memory path.
    * Needs a real dumb-buffer node, so this is where a dev host stops. */
   VkExtent2D extent = caps.currentExtent.width != 0xffffffff
                          ? caps.currentExtent
                          : (VkExtent2D){ 256, 256 };
   VkSwapchainCreateInfoKHR wci = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .surface = surface,
      .minImageCount = caps.minImageCount < 2 ? 2 : caps.minImageCount,
      .imageFormat = fmts[0].format,
      .imageColorSpace = fmts[0].colorSpace,
      .imageExtent = extent,
      .imageArrayLayers = 1,
      .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .preTransform = caps.currentTransform,
      .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .presentMode = VK_PRESENT_MODE_FIFO_KHR,
      .clipped = VK_TRUE,
   };
   VkSwapchainKHR swapchain;
   VkResult sc = vkCreateSwapchainKHR(device, &wci, NULL, &swapchain);
   if (sc != VK_SUCCESS) {
      fprintf(stderr, "FAIL vkCreateSwapchainKHR = %d\n", sc);
      free(fmts);
      vkDestroyDevice(device, NULL);
      vkDestroySurfaceKHR(instance, surface, NULL);
      vkDestroyInstance(instance, NULL);
      return 1;
   }
   printf("ok  swapchain created\n");

   uint32_t nimg = 0;
   CHECK(vkGetSwapchainImagesKHR(device, swapchain, &nimg, NULL));
   if (nimg == 0) {
      fprintf(stderr, "FAIL swapchain exposes zero images\n");
      vkDestroySwapchainKHR(device, swapchain, NULL);
      free(fmts);
      vkDestroySurfaceKHR(instance, surface, NULL);
      vkDestroyDevice(device, NULL);
      vkDestroyInstance(instance, NULL);
      return 1;
   }
   printf("ok  %u swapchain images\n", nimg);

   bool *acquired = calloc(nimg, sizeof(*acquired));
   if (!acquired) {
      fprintf(stderr, "FAIL could not allocate image ownership tracker\n");
      vkDestroySwapchainKHR(device, swapchain, NULL);
      free(fmts);
      vkDestroySurfaceKHR(instance, surface, NULL);
      vkDestroyDevice(device, NULL);
      vkDestroyInstance(instance, NULL);
      return 1;
   }
   struct wsi_tracker tracker = {
      .device = device,
      .queue = queue,
      .swapchain = swapchain,
      .image_count = nimg,
      .acquired = acquired,
      .acquire = vkAcquireNextImageKHR,
      .present = vkQueuePresentKHR,
   };

   VkSemaphore acq;
   VkSemaphoreCreateInfo semi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
   CHECK(vkCreateSemaphore(device, &semi, NULL, &acq));
   uint32_t idx = UINT32_MAX;
   VkResult ar = tracked_acquire(&tracker, UINT64_MAX, acq, VK_NULL_HANDLE, &idx);
   if (!wsi_success(ar)) {
      fprintf(stderr, "FAIL tracked vkAcquireNextImageKHR = %d\n", ar);
      vkDestroySemaphore(device, acq, NULL);
      free(acquired);
      vkDestroySwapchainKHR(device, swapchain, NULL);
      free(fmts);
      vkDestroySurfaceKHR(instance, surface, NULL);
      vkDestroyDevice(device, NULL);
      vkDestroyInstance(instance, NULL);
      return 1;
   }
   printf("ok  tracked acquire image %u with semaphore synchronization\n", idx);

   VkResult per_result = VK_ERROR_UNKNOWN;
   VkResult pr = tracked_present(&tracker, idx, 1, &acq, &per_result);
   /* Present is the one step this harness uniquely proves, so both Vulkan result
    * channels and the ownership transition MUST gate the verdict. */
   bool present_ok = wsi_success(pr) && wsi_success(per_result) && !acquired[idx];
   printf("%s tracked present = %d, pResults[0] = %d, released=%s\n",
          present_ok ? "ok " : "FAIL", pr, per_result,
          acquired[idx] ? "no" : "yes");

   vkDestroySemaphore(device, acq, NULL);
   free(acquired);
   vkDestroySwapchainKHR(device, swapchain, NULL);
   free(fmts);
   vkDestroySurfaceKHR(instance, surface, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);

   if (!present_ok) {
      fprintf(stderr, "FAIL tracked vkQueuePresentKHR = %d (per-swapchain %d)\n",
              pr, per_result);
      return 1;
   }
   printf("FULL WSI OK: instance + surface + device + swapchain + acquire + "
          "present all succeeded.\n");
   return 0;
}
