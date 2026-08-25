/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * VkImage / VkImageView / VkBuffer + their memory requirements and binds.
 * Images are single-plane LINEAR: the row pitch is PACKED (width * blocksize) so
 * it matches exactly what the host DMA-writes back (tightly packed rows) into the
 * dumb buffer bound to the image. Cribbed from lavapipe (lvp_image.c/lvp_device.c).
 */

#include "infinigpu_private.h"
#include "infinigpu_copy_bounds.h"
#include "infinigpu_forwarded.h"   /* INFINIGPU_TEX_SWIZZLE_* — the ABI 0.20 component-mapping mirror */
#include "infinigpu_kmd.h"   /* infinigpu_unregister_blob — release a texture-by-reference res_id */

#include <drm_fourcc.h>

#include "util/u_math.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_util.h"

/* Memory-requirements alignment (the offset a VkDeviceMemory bind must satisfy).
 * Distinct from the row pitch, which stays packed for the host writeback. */
#define INFINIGPU_MEM_ALIGN 256

static VkResult
infinigpu_image_create(VkDevice _device, const VkImageCreateInfo *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator, VkImage *pImage)
{
   VK_FROM_HANDLE(infinigpu_device, device, _device);
   *pImage = VK_NULL_HANDLE;

   /* This driver binds each image to one contiguous packed BO and requires a dedicated allocation.
    * It has no sparse-page binding/residency operation, protected memory or protected queues, and the
    * host writeback cannot preserve Vulkan image aliasing semantics. Cube compatibility also requires at
    * least six array layers and cube views, while this transport deliberately exposes one 2D layer/view.
    * Reject these modes before allocating an image even when the application skipped the format query. */
   if (!infinigpu_image_create_flags_supported(
          pCreateInfo->flags, INFINIGPU_UNSUPPORTED_IMAGE_CREATE_FLAGS))
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "image create flags 0x%x request an unsupported storage or view mode",
                         pCreateInfo->flags);

   /* Image views are transported as the backing image's exact format. Preserve the useful
    * KHR_image_format_list subset needed by generic clients, but accept MUTABLE_FORMAT only when an
    * explicit non-empty list contains that exact format and no reinterpretation candidates. */
   const VkImageFormatListCreateInfo *format_list =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
   const VkExternalMemoryImageCreateInfo *external_memory =
      vk_find_struct_const(pCreateInfo->pNext, EXTERNAL_MEMORY_IMAGE_CREATE_INFO);
   if (external_memory && !infinigpu_external_memory_handle_types_supported(
                             external_memory->handleTypes,
                             VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                             VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT))
      return IGPU_REFUSE(device, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                         "unsupported or incompatible external image handle mask 0x%x",
                         external_memory->handleTypes);

   bool all_view_formats_exact = format_list && format_list->pViewFormats;
   if (all_view_formats_exact) {
      for (uint32_t i = 0; i < format_list->viewFormatCount; i++)
         all_view_formats_exact &= format_list->pViewFormats[i] == pCreateInfo->format;
   }
   if (!infinigpu_mutable_image_formats_supported(
          (pCreateInfo->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0,
          format_list != NULL, format_list ? format_list->viewFormatCount : 0,
          format_list && format_list->pViewFormats, all_view_formats_exact))
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "mutable image formats require a non-empty exact-format-only view list");

   if (!infinigpu_image_tiling_supported(
          pCreateInfo->tiling, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TILING_LINEAR,
          VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT))
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "image tiling %d is not supported", (int)pCreateInfo->tiling);

   /* HONOUR OUR OWN ANSWER. GetPhysicalDeviceImageFormatProperties2 already refuses every
    * `imageType` but 2D, and this driver is 2D throughout: the size below is a single Z slice, the
    * host renders and samples 2D only, and every sampled view is VK_IMAGE_VIEW_TYPE_2D. Creating a 3D
    * image anyway returned VK_SUCCESS and a mapping `width*height*bpp` long for a `width*height*depth`
    * image, so the first upload or CPU copy wrote past the end of it. An app is entitled to skip the
    * query — GTK4 talks Vulkan straight to this ICD — so the refusal has to live here too, where it is
    * the answer the query already promised rather than a new restriction. */
   if (pCreateInfo->imageType != VK_IMAGE_TYPE_2D)
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "imageType %d is not supported (this driver is 2D only)",
                         (int)pCreateInfo->imageType);
   /* Every remoting path addresses one level-0 plane and either drops or folds a non-zero array layer
    * onto layer 0. Allocating additional layers therefore made inaccessible storage look supported and,
    * worse, let direct vkCreateImage callers create images whose writes could alias layer 0. Match the
    * image-format query's maxArrayLayers=1 here; applications may skip that query. */
   if (pCreateInfo->arrayLayers != 1)
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "arrayLayers %u is not supported (this driver backs one layer)",
                         pCreateInfo->arrayLayers);

   /* VkImageStencilUsageCreateInfo overrides the usage declaration for the stencil aspect. Resolve it
    * into the complete backing semantics before validating feature support and sample counts, so direct
    * creation cannot hide unsupported usage bits in pNext. Reject the metadata on non-stencil formats. */
   const VkImageStencilUsageCreateInfo *stencil_usage_info =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_STENCIL_USAGE_CREATE_INFO);
   uint64_t combined_usage_u64 = 0;
   if (!infinigpu_image_usage_with_stencil(
          pCreateInfo->usage, stencil_usage_info != NULL,
          stencil_usage_info ? stencil_usage_info->stencilUsage : 0,
          (vk_format_aspects(pCreateInfo->format) & VK_IMAGE_ASPECT_STENCIL_BIT) != 0,
          &combined_usage_u64))
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "separate stencil usage is invalid for format %d",
                         (int)pCreateInfo->format);
   const VkImageUsageFlags combined_usage = (VkImageUsageFlags)combined_usage_u64;

   /* An application is allowed to call vkCreateImage without first querying image-format properties.
    * Require every sampled, storage, transfer, and attachment usage to have the matching advertised
    * format feature. DRM-modifier images use the advertised optimal/modifier feature set; every
    * modifier this ICD accepts is linear DRM_FORMAT_MOD_LINEAR. */
   if (!infinigpu_format_supports_image_usage(
          device->physical_device, pCreateInfo->format, pCreateInfo->tiling,
          combined_usage))
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "format %d does not support combined image usage 0x%x for tiling %d",
                         (int)pCreateInfo->format, combined_usage,
                         (int)pCreateInfo->tiling);

   /* Keep direct creation in lockstep with ImageFormatProperties2::sampleCounts. Without this check an
    * application that skipped the query could create, for example, a multisampled LINEAR, STORAGE,
    * compressed, or integer image. Those shapes are deliberately advertised as 1x only because the
    * remoting path cannot preserve their per-sample storage/read semantics. */
   const VkSampleCountFlags sample_counts =
      infinigpu_image_sample_counts(pCreateInfo->format, pCreateInfo->tiling,
                                    combined_usage);
   if (!(sample_counts & pCreateInfo->samples))
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "sample count 0x%x is not supported for format %d, tiling %d, usage 0x%x",
                         pCreateInfo->samples, (int)pCreateInfo->format,
                         (int)pCreateInfo->tiling, pCreateInfo->usage);
   /* Enforce the limits returned by GetPhysicalDeviceImageFormatProperties2 even when an application
    * creates directly. Zero dimensions are invalid Vulkan input, and a 2D image must have depth 1. */
   if (pCreateInfo->extent.width == 0 || pCreateInfo->extent.height == 0 ||
       pCreateInfo->extent.width > INFINIGPU_MAX_IMAGE_DIMENSION_2D ||
       pCreateInfo->extent.height > INFINIGPU_MAX_IMAGE_DIMENSION_2D ||
       pCreateInfo->extent.depth != 1 ||
       pCreateInfo->mipLevels != INFINIGPU_MAX_IMAGE_MIP_LEVELS)
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "image extent %ux%ux%u or mipLevels %u exceeds advertised limits",
                         pCreateInfo->extent.width, pCreateInfo->extent.height,
                         pCreateInfo->extent.depth, pCreateInfo->mipLevels);

   /* The packed backing, image views, layout queries, copy paths, and texture wire all address only
    * level 0. Reject mip chains instead of accepting levels whose storage would be silently absent. */

   /* VK_EXT_image_drm_format_modifier requires exactly one create-info form for modifier tiling. The
    * LIST path lets the implementation choose from the application's candidates; with only LINEAR
    * support that list must contain exactly LINEAR. The EXPLICIT import path must describe that same
    * modifier as one plane at BO offset zero because image->mem_offset is the only base offset this
    * backing model carries. Its row pitch is validated with the complete image layout below. */
   const VkImageDrmFormatModifierListCreateInfoEXT *modl =
      vk_find_struct_const(pCreateInfo->pNext,
                           IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);
   const VkImageDrmFormatModifierExplicitCreateInfoEXT *modx =
      vk_find_struct_const(pCreateInfo->pNext,
                           IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
   uint64_t explicit_row_pitch = 0;
   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      const bool has_layout = modx && modx->pPlaneLayouts;
      if (!infinigpu_drm_modifier_create_info_supported(
             modl != NULL, modl ? modl->drmFormatModifierCount : 0,
             modl ? modl->pDrmFormatModifiers : NULL, modx != NULL,
             modx ? modx->drmFormatModifier : 0,
             modx ? modx->drmFormatModifierPlaneCount : 0, has_layout,
             has_layout ? modx->pPlaneLayouts[0].offset : 0,
             DRM_FORMAT_MOD_LINEAR))
         return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                            "DRM modifier images require exactly one coherent single-plane "
                            "DRM_FORMAT_MOD_LINEAR description at offset zero");

      if (modx)
         explicit_row_pitch = modx->pPlaneLayouts[0].rowPitch;
   } else if (modl || modx) {
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "DRM modifier create metadata requires DRM modifier image tiling");
   }

   const uint32_t bpb = vk_format_get_blocksize(pCreateInfo->format);
   const uint32_t bw = MAX2(vk_format_get_blockwidth(pCreateInfo->format), 1u);
   const uint32_t bh = MAX2(vk_format_get_blockheight(pCreateInfo->format), 1u);
   uint32_t row_pitch = 0;
   uint64_t image_size = 0;
   if (!infinigpu_image_layout_fits(
          pCreateInfo->extent.width, pCreateInfo->extent.height, pCreateInfo->extent.depth,
          pCreateInfo->arrayLayers, bpb, bw, bh, explicit_row_pitch, INFINIGPU_MEM_ALIGN,
          INFINIGPU_MAX_IMAGE_RESOURCE_SIZE, &row_pitch, &image_size))
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "image layout overflows or exceeds the advertised resource-size limit");

   struct infinigpu_image *image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   image->row_pitch = row_pitch;
   image->alignment = INFINIGPU_MEM_ALIGN;
   image->size = image_size;

   IGPU_TRACE("CreateImage: format=%d %ux%u usage=0x%x tiling=%d -> size=%llu",
              pCreateInfo->format, pCreateInfo->extent.width, pCreateInfo->extent.height,
              pCreateInfo->usage, pCreateInfo->tiling, (unsigned long long)image->size);
   *pImage = infinigpu_image_to_handle(image);
   return VK_SUCCESS;
}

/* Resolve a swapchain + index to the driver's real (WSI-created) VkImage without entering
 * wsi_common_get_image's assertion on a guest-controlled out-of-range imageIndex. */
static struct infinigpu_image *
infinigpu_swapchain_get_image(VkSwapchainKHR swapchain, uint32_t index)
{
   uint32_t image_count = 0;
   if (wsi_common_get_images(swapchain, &image_count, NULL) != VK_SUCCESS ||
       index >= image_count)
      return NULL;

   return infinigpu_image_from_handle(wsi_common_get_image(swapchain, index));
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateImage(VkDevice _device, const VkImageCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator, VkImage *pImage)
{
   /* WSI deferred-alloc path: an app may create an image tagged with
    * VkImageSwapchainCreateInfoKHR and later bind it onto a swapchain image
    * (VkBindImageMemorySwapchainInfoKHR, handled in BindImageMemory2). Build it
    * with the layout the WSI implicitly chose: LINEAR (infinigpu is always
    * packed-linear anyway), single-sample, color-attachment-usable. Matches
    * lavapipe's lvp_image_from_swapchain, adapted to our linear image model. */
   const VkImageSwapchainCreateInfoKHR *swapchain_info =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_SWAPCHAIN_CREATE_INFO_KHR);
   if (swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE) {
      VkImageCreateInfo local = *pCreateInfo;
      /* Preserve exact-format-list and external-memory declarations while removing the swapchain tag
       * and other WSI-only metadata. Both declarations are validated by infinigpu_image_create, and the
       * common VkImage initializer must still see the external handle type for later bind validation. */
      VkImageFormatListCreateInfo local_format_list;
      VkExternalMemoryImageCreateInfo local_external_memory;
      const VkImageFormatListCreateInfo *format_list =
         vk_find_struct_const(pCreateInfo->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
      const VkExternalMemoryImageCreateInfo *external_memory =
         vk_find_struct_const(pCreateInfo->pNext, EXTERNAL_MEMORY_IMAGE_CREATE_INFO);
      const void *local_pnext = NULL;
      if (external_memory) {
         local_external_memory = *external_memory;
         local_external_memory.pNext = local_pnext;
         local_pnext = &local_external_memory;
      }
      if (format_list) {
         local_format_list = *format_list;
         local_format_list.pNext = local_pnext;
         local_pnext = &local_format_list;
      }
      local.pNext = local_pnext;
      local.tiling = VK_IMAGE_TILING_LINEAR;
      local.samples = VK_SAMPLE_COUNT_1_BIT;
      local.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      VkResult result = infinigpu_image_create(_device, &local, pAllocator, pImage);
      if (result == VK_SUCCESS) {
         VK_FROM_HANDLE(infinigpu_image, image, *pImage);
         image->swapchain = swapchain_info->swapchain;
      }
      return result;
   }

   return infinigpu_image_create(_device, pCreateInfo, pAllocator, pImage);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroyImage(VkDevice _device, VkImage _image,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(infinigpu_device, device, _device);
   VK_FROM_HANDLE(infinigpu_image, image, _image);

   if (!image)
      return;
   /* Release the host blob if this image was forwarded by reference (ABI 0.14), so the host's per-VM
    * ResourceTable doesn't leak as window textures churn. Best-effort; res_id 0 ⇒ never registered. */
   if (image->res_id != 0)
      infinigpu_unregister_blob(device->physical_device->drm_fd, image->res_id);
   vk_image_destroy(&device->vk, pAllocator, &image->vk);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_GetImageMemoryRequirements2(VkDevice _device,
                                      const VkImageMemoryRequirementsInfo2 *pInfo,
                                      VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(infinigpu_image, image, pInfo->image);

   pMemoryRequirements->memoryRequirements.memoryTypeBits = 1;
   pMemoryRequirements->memoryRequirements.size = image->size;
   pMemoryRequirements->memoryRequirements.alignment = image->alignment;

   vk_foreach_struct(ext, pMemoryRequirements->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         VkMemoryDedicatedRequirements *ded = (void *)ext;
         /* This is the implementation half of VK_KHR_dedicated_allocation (advertised in
          * infinigpu_device_extensions — the extension has no entrypoints, only this struct and
          * VkMemoryDedicatedAllocateInfo, which AllocateMemory honours by giving every allocation its
          * own dumb BO). Advertising the STRING is what makes these flags bind: zink reads them here
          * but only acts on them — chaining VkMemoryDedicatedAllocateInfo, hence ZINK_ALLOC_NO_SUBALLOC
          * — when have_KHR_dedicated_allocation is set from the enumerated extension list.
          *
          * Require a dedicated allocation so every image is bound at offset 0 of its own BO.
          * Interim fix: the host writeback (DMA to the scanout / render target) uses the BO base
          * address and ignores VkBindImageMemoryInfo::memoryOffset, while the read paths add it —
          * so a sub-allocated image (VMA binds many images into one VkDeviceMemory at nonzero
          * offsets by default) would get the GPU result written at offset 0, clobbering a neighbour
          * and reading black. Forcing dedicated allocation makes the offset-0 invariant hold. The
          * real fix threads memoryOffset through the SUBMIT_FORWARDED ioctl (ABI bump); until then
          * this trades a little VRAM for correctness. */
         ded->prefersDedicatedAllocation = true;
         ded->requiresDedicatedAllocation = true;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_BindImageMemory2(VkDevice _device, uint32_t bindInfoCount,
                           const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(infinigpu_device, device, _device);

   /* Validate the complete batch first. A failing multi-bind must not leave an earlier image mutated. */
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(infinigpu_image, image, pBindInfos[i].image);
      VK_FROM_HANDLE(infinigpu_device_memory, mem, pBindInfos[i].memory);
      const VkBindImageMemorySwapchainInfoKHR *sw =
         vk_find_struct_const(pBindInfos[i].pNext,
                              BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);

      if (image->mem)
         return vk_errorf(device, VK_ERROR_UNKNOWN,
                          "infinigpu: image is already bound");

      if (sw && sw->swapchain != VK_NULL_HANDLE) {
         struct infinigpu_image *backing =
            image->swapchain == sw->swapchain
               ? infinigpu_swapchain_get_image(sw->swapchain, sw->imageIndex)
               : NULL;
         /* A swapchain bind supplies its backing through the pNext structure; Vulkan requires the
          * ordinary memory handle and offset to be null/zero. Validate the resolved WSI allocation
          * under the same dedicated offset-zero contract before aliasing it. */
         if (mem || pBindInfos[i].memoryOffset != 0 || !backing || !backing->mem ||
             !infinigpu_image_memory_bind_fits(backing->mem->vk.size, backing->size,
                                               backing->alignment, backing->mem_offset,
                                               backing->mem->dedicated_image ==
                                                  infinigpu_image_to_handle(backing)) ||
             image->size > backing->size)
            return vk_errorf(device, VK_ERROR_UNKNOWN,
                             "infinigpu: invalid swapchain image memory binding");
         if (!infinigpu_resource_memory_external_types_compatible(
                image->vk.external_handle_types, backing->mem->vk.export_handle_types,
                backing->mem->vk.import_handle_type))
            return vk_errorf(device, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                             "infinigpu: swapchain image and backing allocation external handle types differ");
      } else if (image->swapchain != VK_NULL_HANDLE || sw || !mem ||
                 !infinigpu_image_memory_bind_fits(mem->vk.size, image->size,
                                                   image->alignment,
                                                   pBindInfos[i].memoryOffset,
                                                   mem->dedicated_image == pBindInfos[i].image)) {
         return vk_errorf(device, VK_ERROR_UNKNOWN,
                          "infinigpu: image memory must be a matching dedicated allocation at offset zero");
      } else if (!infinigpu_resource_memory_external_types_compatible(
                    image->vk.external_handle_types, mem->vk.export_handle_types,
                    mem->vk.import_handle_type)) {
         return vk_errorf(device, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "infinigpu: image and allocation external handle types differ");
      }
   }

   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(infinigpu_image, image, pBindInfos[i].image);
      VK_FROM_HANDLE(infinigpu_device_memory, mem, pBindInfos[i].memory);
      const VkBindImageMemorySwapchainInfoKHR *sw =
         vk_find_struct_const(pBindInfos[i].pNext,
                              BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);

      if (sw && sw->swapchain != VK_NULL_HANDLE) {
         struct infinigpu_image *backing =
            image->swapchain == sw->swapchain
               ? infinigpu_swapchain_get_image(sw->swapchain, sw->imageIndex)
               : NULL;
         image->mem = backing->mem;
         image->mem_offset = backing->mem_offset;
      } else {
         image->mem = mem;
         image->mem_offset = pBindInfos[i].memoryOffset;
      }

      const VkBindMemoryStatusKHR *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS_KHR);
      if (status && status->pResult)
         *status->pResult = VK_SUCCESS;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_GetImageSubresourceLayout(VkDevice _device, VkImage _image,
                                    const VkImageSubresource *pSubresource,
                                    VkSubresourceLayout *pLayout)
{
   VK_FROM_HANDLE(infinigpu_image, image, _image);
   *pLayout = (VkSubresourceLayout){0};

   if (!pSubresource ||
       !infinigpu_image_subresource_supported(vk_format_aspects(image->vk.format),
                                             pSubresource->aspectMask,
                                             pSubresource->mipLevel,
                                             pSubresource->arrayLayer))
      return;

   pLayout->rowPitch = image->row_pitch;
   pLayout->size = image->size;
}

/* VK_EXT_image_drm_format_modifier's one command entrypoint. Advertising the extension without
 * this would leave a NULL dispatch slot -> SIGSEGV the moment zink queries a scanout buffer's
 * modifier (the same advertise==implement trap as VK_EXT_transform_feedback). Every infinigpu
 * image is packed-linear, so the answer is always DRM_FORMAT_MOD_LINEAR. */
VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_GetImageDrmFormatModifierPropertiesEXT(
   VkDevice _device, VkImage _image,
   VkImageDrmFormatModifierPropertiesEXT *pProperties)
{
   pProperties->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
   return VK_SUCCESS;
}

/* One VkComponentSwizzle -> the wire's tex_swizzle channel code. The wire stores the Vulkan enum value
 * VERBATIM (the same discipline the cull-mode and blend-factor fields use), so this is a range check,
 * not a translation: anything outside VK's 0..6 is a malformed input and degrades to IDENTITY rather
 * than being forwarded as a code the host would reject. */
static uint32_t
infinigpu_swizzle_channel(VkComponentSwizzle c)
{
   switch (c) {
   case VK_COMPONENT_SWIZZLE_IDENTITY: return INFINIGPU_TEX_SWIZZLE_IDENTITY;
   case VK_COMPONENT_SWIZZLE_ZERO:     return INFINIGPU_TEX_SWIZZLE_ZERO;
   case VK_COMPONENT_SWIZZLE_ONE:      return INFINIGPU_TEX_SWIZZLE_ONE;
   case VK_COMPONENT_SWIZZLE_R:        return INFINIGPU_TEX_SWIZZLE_R;
   case VK_COMPONENT_SWIZZLE_G:        return INFINIGPU_TEX_SWIZZLE_G;
   case VK_COMPONENT_SWIZZLE_B:        return INFINIGPU_TEX_SWIZZLE_B;
   case VK_COMPONENT_SWIZZLE_A:        return INFINIGPU_TEX_SWIZZLE_A;
   default:                            return INFINIGPU_TEX_SWIZZLE_IDENTITY;
   }
}

/* Pack a VkComponentMapping into the ABI 0.20 tex_swizzle word (one channel per byte).
 *
 * NORMALIZED: the component-identity mapping (R,G,B,A) — which is what Mesa's vk_image_view_init
 * resolves an all-IDENTITY `components` to — packs back to 0, the wire's "no swizzle" encoding. So the
 * overwhelmingly common unswizzled texture keeps sending a zero word (byte-identical to a pre-0.20
 * texdesc, and one cache key host-side) instead of an equivalent-but-different 0x06050403. */
static uint32_t
infinigpu_pack_swizzle(VkComponentMapping m)
{
   const uint32_t w = INFINIGPU_TEX_SWIZZLE_PACK(infinigpu_swizzle_channel(m.r),
                                                 infinigpu_swizzle_channel(m.g),
                                                 infinigpu_swizzle_channel(m.b),
                                                 infinigpu_swizzle_channel(m.a));
   const uint32_t identity = INFINIGPU_TEX_SWIZZLE_PACK(INFINIGPU_TEX_SWIZZLE_R, INFINIGPU_TEX_SWIZZLE_G,
                                                        INFINIGPU_TEX_SWIZZLE_B, INFINIGPU_TEX_SWIZZLE_A);
   return w == identity ? INFINIGPU_TEX_SWIZZLE_IDENTITY : w;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateImageView(VkDevice _device, const VkImageViewCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator, VkImageView *pView)
{
   VK_FROM_HANDLE(infinigpu_device, device, _device);
   VK_FROM_HANDLE(infinigpu_image, image, pCreateInfo->image);

   /* The texture and render-target wires identify one packed 2D level-0 plane; they carry neither a
    * view dimension nor a mip/layer range. Accepting another shape here would therefore make a cube,
    * array, or higher-mip view silently alias the base 2D image. Reject it before vk_image_view_create
    * allocates an object. Exact counts also reject VK_REMAINING_* when it expands beyond level/layer 0. */
   const VkImageSubresourceRange *range = &pCreateInfo->subresourceRange;
   if (!infinigpu_image_view_shape_supported(
          pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D, range->baseMipLevel,
          range->levelCount, range->baseArrayLayer, range->layerCount))
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "image view type %d with mip range %u+%u and layer range %u+%u is not "
                         "supported (this driver backs one 2D level-0 plane)",
                         (int)pCreateInfo->viewType, range->baseMipLevel, range->levelCount,
                         range->baseArrayLayer, range->layerCount);

   /* The remoting records later use `view->image->vk.format`; neither a distinct view format nor an
    * aspect mask exists on the texture/render-target wire. Accepting a compatible Vulkan format
    * reinterpretation (or one plane of a multi-aspect format) would therefore succeed locally but be
    * decoded as the underlying image on the host. Preserve only the exact semantics the wire carries. */
   const VkImageAspectFlags format_aspects = vk_format_aspects(image->vk.format);
   if (!infinigpu_image_view_semantics_supported(
          image->vk.format, pCreateInfo->format, format_aspects, range->aspectMask))
      return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                         "image view format %d/aspects 0x%x cannot be represented for image format "
                         "%d/aspects 0x%x", (int)pCreateInfo->format, range->aspectMask,
                         (int)image->vk.format, format_aspects);

   struct infinigpu_image_view *view =
      vk_image_view_create(&device->vk, false, pCreateInfo, pAllocator, sizeof(*view));
   if (!view)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   view->image = infinigpu_image_from_handle(pCreateInfo->image);
   /* ABI 0.20 — CAPTURE THE COMPONENT MAPPING. Read it from vk.swizzle, not from
    * pCreateInfo->components: vk_image_view_init has already resolved every VK_COMPONENT_SWIZZLE_
    * IDENTITY to the concrete R/G/B/A that channel means, so one canonical form reaches the packer and
    * a mapping like (IDENTITY, G, IDENTITY, ONE) can't be half-normalized. Throwing this away was the
    * bug: zink sets caps->texture_swizzle unconditionally and puts EVERY GL swizzle here — the
    * GL_ALPHA / GL_LUMINANCE / GL_LUMINANCE_ALPHA emulation (an R8/RG8 image + a swizzle) and
    * zink_clamp_void_swizzle's A = ONE for an alpha-less texture, e.g. mutter's RGB background image.
    * A sampled texture forwards this word and the host applies it to its own sampled view. */
   view->swizzle = infinigpu_pack_swizzle(view->vk.swizzle);
   /* A VkSamplerYcbcrConversionInfo may be chained onto pCreateInfo (vk_image_view_init parses it into
    * vk.format/vk.view_format). Nothing is read from it here on purpose: infinigpu_CreateSamplerYcbcr
    * Conversion only ever returns a conversion that is an exact no-op — identity mapping, RGB_IDENTITY
    * model, single-plane format — and refuses every conversion that would change a sampled value, so
    * the swizzle packed above is the whole transformation this view describes. See the long note there. */
   *pView = infinigpu_image_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroyImageView(VkDevice _device, VkImageView _iview,
                           const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(infinigpu_device, device, _device);
   VK_FROM_HANDLE(infinigpu_image_view, iview, _iview);

   if (!iview)
      return;
   vk_image_view_destroy(&device->vk, pAllocator, &iview->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateBuffer(VkDevice _device, const VkBufferCreateInfo *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator, VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(infinigpu_device, device, _device);
   *pBuffer = VK_NULL_HANDLE;

   /* VK_KHR_maintenance5 replaces the legacy 32-bit usage field when usage2 metadata is present.
    * Resolve it before every shape/mode check so a high or otherwise unsupported usage bit cannot
    * bypass the same allowlist merely by arriving through pNext. */
   const VkBufferUsageFlags2CreateInfo *usage2_info =
      vk_find_struct_const(pCreateInfo->pNext, BUFFER_USAGE_FLAGS_2_CREATE_INFO);
   const VkBufferUsageFlags2 effective_usage =
      usage2_info ? usage2_info->usage : (VkBufferUsageFlags2)pCreateInfo->usage;

   /* Memory requirements round size to INFINIGPU_MEM_ALIGN, and this device exposes only one queue
    * family. Reject empty/unroundable ranges and concurrent sharing before Mesa records an object. */
   if (!infinigpu_buffer_create_shape_supported(
          pCreateInfo->size, effective_usage, INFINIGPU_MEM_ALIGN,
          pCreateInfo->sharingMode, VK_SHARING_MODE_EXCLUSIVE))
      return IGPU_REFUSE(device, VK_ERROR_INITIALIZATION_FAILED,
                         "buffer size %llu, usage 0x%llx, or sharing mode %u cannot be represented",
                         (unsigned long long)pCreateInfo->size, (unsigned long long)effective_usage,
                         pCreateInfo->sharingMode);

   /* Sparse buffers require page-granular binding/residency that this driver's eager, flat BO backing
    * cannot represent. Protected memory/queues and buffer address capture replay are also disabled.
    * Applications may skip feature queries, so reject those modes before Mesa allocates an object. */
   if (!infinigpu_buffer_create_mode_supported(
          pCreateInfo->flags, effective_usage,
          INFINIGPU_UNSUPPORTED_BUFFER_CREATE_FLAGS,
          INFINIGPU_UNSUPPORTED_BUFFER_USAGE))
      return IGPU_REFUSE(device, VK_ERROR_FEATURE_NOT_PRESENT,
                         "buffer flags 0x%x or usage 0x%llx request an unsupported mode",
                         pCreateInfo->flags, (unsigned long long)effective_usage);

   /* Non-zero replay metadata is another address capture-replay request. Zero capture metadata
    * carries no replay request and remains harmless for generic pNext-preserving code. */

   const VkBufferOpaqueCaptureAddressCreateInfo *capture_info =
      vk_find_struct_const(pCreateInfo->pNext, BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO);
   if (capture_info && capture_info->opaqueCaptureAddress != 0)
      return IGPU_REFUSE(device, VK_ERROR_FEATURE_NOT_PRESENT,
                         "non-zero buffer opaque capture addresses require capture replay support");

   const VkExternalMemoryBufferCreateInfo *external_info =
      vk_find_struct_const(pCreateInfo->pNext, EXTERNAL_MEMORY_BUFFER_CREATE_INFO);
   if (external_info && !infinigpu_external_memory_handle_types_supported(
                           external_info->handleTypes,
                           VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                           VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT))
      return IGPU_REFUSE(device, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                         "buffer external handle mask 0x%x is unsupported or incompatible",
                         external_info->handleTypes);

   struct infinigpu_buffer *buffer =
      vk_buffer_create(&device->vk, pCreateInfo, pAllocator, sizeof(*buffer));
   if (!buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   buffer->total_size = pCreateInfo->size;
   buffer->external_handle_types = external_info ? external_info->handleTypes : 0;
   *pBuffer = infinigpu_buffer_to_handle(buffer);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroyBuffer(VkDevice _device, VkBuffer _buffer,
                        const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(infinigpu_device, device, _device);
   VK_FROM_HANDLE(infinigpu_buffer, buffer, _buffer);

   if (!buffer)
      return;
   vk_buffer_destroy(&device->vk, pAllocator, &buffer->vk);
}

/* ------------------------------------------------------------ VkBufferView (texel buffers)
 *
 * The second dispatch slot that GL 3.1 reaches and this driver had left NULL. zink sets
 * caps->texture_buffer_objects = true unconditionally — a hardcoded `true`, not derived from
 * anything we report (zink_screen.c:976) — so st exposes ARB_texture_buffer_object no matter
 * what our features say. glTexBuffer then walks
 * st_get_buffer_sampler_view_from_stobj -> zink_create_sampler_view (zink_context.c:1316)
 * -> get_buffer_view -> VKSCR(CreateBufferView) (zink_context.c:1022), and with no
 * entrypoint that last call is a jump to address 0. Texture buffer objects are core GL 3.1,
 * so this is on the direct path of the version we are advertising, and no capability we
 * could withhold closes it.
 *
 * WHY THIS REFUSES RATHER THAN SUCCEEDS. A VkBufferView is cheap to represent — it is just
 * (buffer, format, offset, range) — and creating one here would compile and "work". It would
 * also be a lie: infinigpu_UpdateDescriptorSets has no case for
 * VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER or _STORAGE_TEXEL_BUFFER, so the write lands in its
 * `default: break` (infinigpu_descriptor.c:464) and the view is bound to nothing. The shader's
 * texelFetch would then sample whatever occupied that slot last — a wrong pixel, produced
 * silently, with no error raised anywhere in the stack. Handing back an object we will not
 * honour is the exact failure mode this driver keeps paying for; refusing is the honest answer
 * until the descriptor path can carry a texel buffer.
 *
 * The refusal is handled: get_buffer_view returns NULL, zink_create_sampler_view turns that
 * into `err` and returns NULL (zink_context.c:1317-1321), and st already treats a NULL sampler
 * view as a legal out-of-memory outcome (st_sampler_view.c:76-77). The texture samples as
 * incomplete instead of as garbage.
 *
 * REAL SUPPORT means a wire descriptor kind for texel buffers: forward (addr, offset, range,
 * format) with the command list, have the device server build a real VkBufferView over its own
 * copy of the buffer, and bind it by descriptor type. The host replays real SPIR-V on real
 * hardware, so once the binding arrives, samplerBuffer works with no shader-side translation.
 * That is a descriptor-path change, and it belongs with the rest of the shader-resource work.
 */
VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateBufferView(VkDevice _device, const VkBufferViewCreateInfo *pCreateInfo,
                           const VkAllocationCallbacks *pAllocator, VkBufferView *pView)
{
   VK_FROM_HANDLE(infinigpu_device, device, _device);

   IGPU_TRACE("CreateBufferView: format=%d offset=%llu range=%llu — refusing (texel buffers "
              "are not carried by the descriptor wire)", (int)pCreateInfo->format,
              (unsigned long long)pCreateInfo->offset, (unsigned long long)pCreateInfo->range);
   IGPU_UNIMPLEMENTED_ONCE("texel buffers (glTexBuffer / samplerBuffer)",
                           "the texture will sample as incomplete rather than as garbage");

   /* Leaves *pView untouched; zink does not read it on failure (zink_context.c:1022). */
   return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroyBufferView(VkDevice _device, VkBufferView bufferView,
                            const VkAllocationCallbacks *pAllocator)
{
   /* Only ever called with VK_NULL_HANDLE, which the spec requires us to ignore. */
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_BindBufferMemory2(VkDevice _device, uint32_t bindInfoCount,
                            const VkBindBufferMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(infinigpu_device, device, _device);

   /* Validate the complete batch before changing any buffer or constructing a mapped pointer. */
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(infinigpu_buffer, buffer, pBindInfos[i].buffer);
      VK_FROM_HANDLE(infinigpu_device_memory, mem, pBindInfos[i].memory);
      const bool dedicated_compatible =
         mem && mem->dedicated_image == VK_NULL_HANDLE &&
         (mem->dedicated_buffer == VK_NULL_HANDLE ||
          (mem->dedicated_buffer == pBindInfos[i].buffer &&
           pBindInfos[i].memoryOffset == 0));

      if (!buffer || buffer->mem || !mem || !mem->map ||
          !infinigpu_buffer_memory_bind_fits(mem->vk.size, buffer->total_size,
                                            INFINIGPU_MEM_ALIGN,
                                            pBindInfos[i].memoryOffset,
                                            dedicated_compatible))
         return vk_errorf(device, VK_ERROR_UNKNOWN,
                          "infinigpu: invalid buffer memory binding");
      if (!infinigpu_resource_memory_external_types_compatible(
             buffer->external_handle_types, mem->vk.export_handle_types,
             mem->vk.import_handle_type))
         return vk_errorf(device, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "infinigpu: buffer and allocation external handle types differ");
   }

   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(infinigpu_buffer, buffer, pBindInfos[i].buffer);
      VK_FROM_HANDLE(infinigpu_device_memory, mem, pBindInfos[i].memory);

      buffer->mem = mem;
      buffer->offset = pBindInfos[i].memoryOffset;
      buffer->map = (char *)mem->map + pBindInfos[i].memoryOffset;

      const VkBindMemoryStatusKHR *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS_KHR);
      if (status && status->pResult)
         *status->pResult = VK_SUCCESS;
   }
   return VK_SUCCESS;
}

/* Implementing this backfills BOTH GetBufferMemoryRequirements2 and the non-2
 * form (vk_common delegates to it). */
VKAPI_ATTR void VKAPI_CALL
infinigpu_GetDeviceBufferMemoryRequirements(VkDevice _device,
                                            const VkDeviceBufferMemoryRequirements *pInfo,
                                            VkMemoryRequirements2 *pMemoryRequirements)
{
   VkMemoryRequirements *requirements = &pMemoryRequirements->memoryRequirements;
   *requirements = (VkMemoryRequirements){0};
   if (!pInfo || !pInfo->pCreateInfo)
      return;

   const VkBufferUsageFlags2CreateInfo *usage2_info = vk_find_struct_const(
      pInfo->pCreateInfo->pNext, BUFFER_USAGE_FLAGS_2_CREATE_INFO);
   const VkBufferUsageFlags2 effective_usage = usage2_info
      ? usage2_info->usage
      : (VkBufferUsageFlags2)pInfo->pCreateInfo->usage;
   if (!infinigpu_buffer_create_shape_supported(
          pInfo->pCreateInfo->size, effective_usage, INFINIGPU_MEM_ALIGN,
          pInfo->pCreateInfo->sharingMode, VK_SHARING_MODE_EXCLUSIVE) ||
       !infinigpu_buffer_create_mode_supported(
          pInfo->pCreateInfo->flags, effective_usage,
          INFINIGPU_UNSUPPORTED_BUFFER_CREATE_FLAGS,
          INFINIGPU_UNSUPPORTED_BUFFER_USAGE))
      return;

   requirements->memoryTypeBits = 1;
   requirements->alignment = INFINIGPU_MEM_ALIGN;
   requirements->size = align64(pInfo->pCreateInfo->size, INFINIGPU_MEM_ALIGN);
}
