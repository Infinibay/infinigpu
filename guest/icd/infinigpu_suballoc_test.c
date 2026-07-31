/*
 * Copyright 2026 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * SUB-ALLOCATED render target regression test (A089 / SUBMIT_FORWARDED `bo_offset`).
 *
 * A colour image bound at a NON-ZERO offset inside a shared VkDeviceMemory — which is what zink does
 * whenever it is not forced into dedicated allocations — must render into ITS OWN pixels and leave
 * the neighbouring sub-allocation alone. Before the uAPI carried `bo_offset` neither held: the kernel
 * patched scanout_addr to the buffer's BASE, so the host wrote the frame over whatever lived at
 * offset 0 and the image itself stayed whatever it was (the "black render"). The ICD compensated by
 * rendering into a private packed scratch BO and CPU-blitting both ways, two full-frame memcpys per
 * segment.
 *
 * So this asserts the two halves separately, because they fail separately and one masks the other:
 *   PIXELS   the image's own bytes hold the colour that was just rendered, twice with different
 *            colours so a stale mapping cannot pass by accident;
 *   NEIGHBOUR the sentinel bytes below the image's offset are untouched — the check that fails loudly
 *            if `bo_offset` is silently ignored (an older kernel module against a newer ICD), which
 *            otherwise looks like "some other window went corrupt" somewhere else entirely.
 *
 * The pass CLEARS AND DRAWS. A clear-only pass never reaches the host — the ICD realises it as a
 * guest-side memset, which puts the pixels at the right address by construction and would pass on a
 * driver that ignores `bo_offset` completely. So the centre pixel is checked for the triangle, and a
 * uniform surface fails.
 *
 * A guest whose kernel module predates the field takes the scratch detour instead. That is CORRECT
 * and the test still passes — the point is that the picture is right on both paths, not which path
 * ran. `INFINIGPU_TRACE=1` names the one that did.
 *
 * Build in-guest (needs the Vulkan loader + the infinigpu ICD installed):
 *   cc -O2 -o infinigpu_suballoc_test infinigpu_suballoc_test.c -I. -lvulkan
 *   VK_DRIVER_FILES=/usr/share/vulkan/icd.d/infinigpu_icd.x86_64.json ./infinigpu_suballoc_test
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "infinigpu_tri_spv.h"

#define W 256
#define H 256
#define SENTINEL 0xA5   /* what the "neighbour" sub-allocation holds; nothing may overwrite it */
#define CK(e) do{ VkResult _r=(e); if(_r){ fprintf(stderr,"FAIL %s=%d L%d\n",#e,_r,__LINE__); return 2; } }while(0)

static VkDevice dev; static VkQueue queue; static VkCommandBuffer cmd; static VkFence fence;
static VkImageView view; static VkDeviceMemory mem; static VkImage image; static VkPipeline pipeline;
static VkSubresourceLayout sl; static VkDeviceSize img_offset;

/* Clear, THEN DRAW. The draw is not decoration — without it this test measures nothing.
 *
 * A clear-only pass used to be realised as a guest-side memset, which lands the pixels at the image's
 * own address by construction and would report "neighbour intact · pixels ok" on a driver that ignores
 * `bo_offset` entirely. The first version of this test did exactly that and passed for the wrong
 * reason. Such a pass is a forwarded submit of its own now (the profiler names it `clear_seg`), so the
 * draw is no longer the ONLY thing that crosses to the host — but it stays, because a draw is what
 * exercises the geometry path's own use of the offset. */
static int render(float r, float g, float b)
{
   vkResetCommandBuffer(cmd, 0);
   VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                  .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
   CK(vkBeginCommandBuffer(cmd, &bi));
   VkRenderingAttachmentInfo color = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                                      .imageView = view,
                                      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                                      .clearValue = {.color = {.float32 = {r, g, b, 1.0f}}}};
   VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                         .renderArea = {{0, 0}, {W, H}},
                         .layerCount = 1,
                         .colorAttachmentCount = 1,
                         .pColorAttachments = &color};
   VkViewport vp = {0, 0, W, H, 0, 1};
   VkRect2D sc = {{0, 0}, {W, H}};
   vkCmdBeginRendering(cmd, &ri);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vkCmdSetViewport(cmd, 0, 1, &vp);
   vkCmdSetScissor(cmd, 0, 1, &sc);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRendering(cmd);
   CK(vkEndCommandBuffer(cmd));
   vkResetFences(dev, 1, &fence);
   VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
   CK(vkQueueSubmit(queue, 1, &si, fence));
   CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
   return 0;
}

int main(void)
{
   VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
   VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
   VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));
   uint32_t n = 0; CK(vkEnumeratePhysicalDevices(inst, &n, NULL));
   VkPhysicalDevice *pds = calloc(n, sizeof *pds); CK(vkEnumeratePhysicalDevices(inst, &n, pds));
   VkPhysicalDevice phys = VK_NULL_HANDLE;
   for (uint32_t i = 0; i < n; i++) {
      VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p);
      if (strstr(p.deviceName, "infinigpu")) { phys = pds[i]; break; }
   }
   if (phys == VK_NULL_HANDLE) { fprintf(stderr, "FAIL: no infinigpu device\n"); return 1; }
   VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(phys, &pr);
   printf("device: %s\n", pr.deviceName);

   float qp = 1;
   VkDeviceQueueCreateInfo q = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = 0,
                                .queueCount = 1, .pQueuePriorities = &qp};
   VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                                           .dynamicRendering = 1, .synchronization2 = 1};
   VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f13,
                             .queueCreateInfoCount = 1, .pQueueCreateInfos = &q};
   CK(vkCreateDevice(phys, &dci, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);

   const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
   VkImageCreateInfo ic = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                           .format = fmt, .extent = {W, H, 1}, .mipLevels = 1, .arrayLayers = 1,
                           .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_LINEAR,
                           .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
   CK(vkCreateImage(dev, &ic, NULL, &image));
   VkImageMemoryRequirementsInfo2 mri = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, .image = image};
   VkMemoryRequirements2 mr = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
   vkGetImageMemoryRequirements2(dev, &mri, &mr);

   /* THE SUB-ALLOCATION. One allocation, two tenants: a neighbour region at offset 0 and the image
    * above it. Deliberately NO VkMemoryDedicatedAllocateInfo — chaining one is exactly what the ICD
    * asks zink for to keep images at offset 0, and it would make this test measure nothing. */
   const VkDeviceSize align = mr.memoryRequirements.alignment ? mr.memoryRequirements.alignment : 1;
   img_offset = ((mr.memoryRequirements.size + align - 1) / align) * align;
   VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .allocationSize = img_offset + mr.memoryRequirements.size,
                               .memoryTypeIndex = 0};
   CK(vkAllocateMemory(dev, &mai, NULL, &mem));
   printf("image %ux%u needs %lluB align %lluB -> bound at offset %lluB of a %lluB allocation\n",
          W, H, (unsigned long long)mr.memoryRequirements.size, (unsigned long long)align,
          (unsigned long long)img_offset, (unsigned long long)mai.allocationSize);
   if (img_offset == 0) {
      fprintf(stderr, "FAIL: computed a zero bind offset — this test would prove nothing\n");
      return 1;
   }

   VkBindImageMemoryInfo bind = {.sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, .image = image,
                                 .memory = mem, .memoryOffset = img_offset};
   CK(vkBindImageMemory2(dev, 1, &bind));
   VkImageViewCreateInfo ivc = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = image,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
   CK(vkCreateImageView(dev, &ivc, NULL, &view));
   VkImageSubresource sub = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
   vkGetImageSubresourceLayout(dev, image, &sub, &sl);

   /* The same built-in triangle the other in-guest apps use: a real graphics pipeline, so the pass is
    * forwarded and replayed on the host rather than short-circuited in the guest. */
   VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                  .codeSize = sizeof(infinigpu_tri_spv), .pCode = infinigpu_tri_spv};
   VkShaderModule mod; CK(vkCreateShaderModule(dev, &sm, NULL, &mod));
   VkPipelineLayoutCreateInfo plc = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
   VkPipelineLayout lay; CK(vkCreatePipelineLayout(dev, &plc, NULL, &lay));
   VkPipelineShaderStageCreateInfo st[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
       .module = mod, .pName = "vs_main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
       .module = mod, .pName = "fs_main"}};
   VkPipelineVertexInputStateCreateInfo vin = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
   VkViewport pvp = {0, 0, W, H, 0, 1}; VkRect2D psc = {{0, 0}, {W, H}};
   VkPipelineViewportStateCreateInfo vps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                                            .viewportCount = 1, .pViewports = &pvp, .scissorCount = 1,
                                            .pScissors = &psc};
   VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
                                                .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1};
   VkPipelineMultisampleStateCreateInfo msi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
   VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xf};
   VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                             .attachmentCount = 1, .pAttachments = &cba};
   VkPipelineRenderingCreateInfo prc = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                        .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt};
   VkGraphicsPipelineCreateInfo gpc = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &prc,
                                       .stageCount = 2, .pStages = st, .pVertexInputState = &vin,
                                       .pInputAssemblyState = &ia, .pViewportState = &vps,
                                       .pRasterizationState = &rs, .pMultisampleState = &msi,
                                       .pColorBlendState = &cb, .layout = lay};
   CK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpc, NULL, &pipeline));

   VkCommandPoolCreateInfo cpc = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                  .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = 0};
   VkCommandPool pool; CK(vkCreateCommandPool(dev, &cpc, NULL, &pool));
   VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
                                      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
   CK(vkAllocateCommandBuffers(dev, &cai, &cmd));
   VkFenceCreateInfo fc = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   CK(vkCreateFence(dev, &fc, NULL, &fence));

   /* Stamp the WHOLE allocation, neighbour included, so "untouched" is a claim about bytes we wrote
    * rather than about whatever the allocator happened to hand back. */
   void *ptr;
   CK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &ptr));
   memset(ptr, SENTINEL, (size_t)mai.allocationSize);
   vkUnmapMemory(dev, mem);

   const uint8_t want[2][3] = {{200, 40, 40}, {40, 200, 40}};
   int fails = 0;
   for (int pass = 0; pass < 2; pass++) {
      if (render(want[pass][0] / 255.0f, want[pass][1] / 255.0f, want[pass][2] / 255.0f))
         return 3;
      CK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &ptr));
      const uint8_t *base = (const uint8_t *)ptr;

      /* PIXELS: the four corners, which the triangle does not cover, must be the clear colour — in
       * the image's OWN region. */
      int px_bad = 0;
      const int xs[4] = {2, W - 3, 2, W - 3}, ys[4] = {2, 2, H - 3, H - 3};
      for (int i = 0; i < 4; i++) {
         const uint8_t *p = base + img_offset + sl.offset + (uint64_t)ys[i] * sl.rowPitch + (uint64_t)xs[i] * 4;
         if (abs((int)p[0] - want[pass][0]) > 2 || abs((int)p[1] - want[pass][1]) > 2 ||
             abs((int)p[2] - want[pass][2]) > 2) {
            printf("  pass %d: corner (%d,%d) = [%d %d %d], wanted [%d %d %d]%s\n", pass, xs[i], ys[i],
                   p[0], p[1], p[2], want[pass][0], want[pass][1], want[pass][2],
                   (p[0] == SENTINEL && p[1] == SENTINEL) ? "  (still the sentinel — nothing was written here)" : "");
            px_bad++;
         }
      }
      /* And the CENTRE must NOT be the clear colour: the triangle covers it. This is what proves a
       * host replay actually happened — a guest-side clear would leave the whole surface uniform, and
       * a uniform surface would satisfy every corner check above while testing nothing. */
      {
         const uint8_t *c = base + img_offset + sl.offset + (uint64_t)(H / 2) * sl.rowPitch + (uint64_t)(W / 2) * 4;
         if (abs((int)c[0] - want[pass][0]) <= 2 && abs((int)c[1] - want[pass][1]) <= 2 &&
             abs((int)c[2] - want[pass][2]) <= 2) {
            printf("  pass %d: centre = [%d %d %d] = the clear colour — the triangle never drew, so "
                   "this pass never reached the host\n", pass, c[0], c[1], c[2]);
            px_bad++;
         }
      }

      /* NEIGHBOUR: every byte below the image's offset must still be the sentinel. Report the FIRST
       * damaged byte and how many, because "the render landed at the base" damages a contiguous run
       * starting at 0 and that shape is the diagnosis. */
      uint64_t nb_bad = 0, first_bad = 0;
      for (uint64_t i = 0; i < img_offset; i++) {
         if (base[i] != SENTINEL) {
            if (nb_bad == 0) first_bad = i;
            nb_bad++;
         }
      }
      vkUnmapMemory(dev, mem);

      printf("pass %d: pixels %s · neighbour %s", pass, px_bad ? "WRONG" : "ok",
             nb_bad ? "CLOBBERED" : "intact");
      if (nb_bad)
         printf(" (%llu of %llu bytes, from offset %llu — a render written at the buffer BASE looks "
                "exactly like this)",
                (unsigned long long)nb_bad, (unsigned long long)img_offset, (unsigned long long)first_bad);
      printf("\n");
      if (px_bad || nb_bad)
         fails++;
   }

   printf("VERDICT: %s\n",
          fails == 0 ? "a sub-allocated colour image renders into its own pixels and clobbers nothing"
                     : "SUB-ALLOCATED RENDER IS BROKEN");
   return fails ? 5 : 0;
}
