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
   /* Level 0 is the only level this driver backs: the size below covers it alone, and every consumer
    * already drops a write to a higher level (CmdBeginRendering, CmdCopyBufferToImage2). Creating the
    * chain is allowed — refusing it would fail every ordinary mipmapped texture zink builds — but the
    * app should know the chain will not be populated, because "no mipmaps" is a picture that is
    * quietly softer than it asked for rather than a failure. */
   if (pCreateInfo->mipLevels > 1)
      IGPU_UNIMPLEMENTED_ONCE("mipmap levels above the base level",
                              "only level 0 is stored and sampled; minified textures do not filter "
                              "between levels");

   struct infinigpu_image *image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Packed rows: pitch == one row of BLOCKS so the host's tightly-packed DMA writeback lands
    * exactly, and GetImageSubresourceLayout reports the same stride.
    *
    * `vk_format_get_blocksize` is bytes per BLOCK, not per pixel — they coincide only for the
    * uncompressed formats where the block is 1x1. For the RGTC/BC4/BC5 families this ICD advertises
    * as sampled (see `infinigpu_compressed_format_supported`), a block is 4x4 pixels, so a row holds
    * ceil(width/4) blocks and the image holds ceil(height/4) block-rows. Multiplying by width and
    * height instead gave a 4x-too-wide pitch and a 16x-too-large allocation, and — far worse — made
    * `infinigpu_run_upload` read width*height*blocksize bytes out of a staging buffer holding only
    * ceil(w/4)*ceil(h/4)*blocksize, i.e. a ~16x over-read past the end of the guest mapping.
    *
    * blockwidth/blockheight are 1 for every uncompressed format, so this is the identical arithmetic
    * as before for everything that already worked. */
   const uint32_t bpb = vk_format_get_blocksize(pCreateInfo->format);
   const uint32_t bw = MAX2(vk_format_get_blockwidth(pCreateInfo->format), 1u);
   const uint32_t bh = MAX2(vk_format_get_blockheight(pCreateInfo->format), 1u);
   image->row_pitch = DIV_ROUND_UP(pCreateInfo->extent.width, bw) * bpb;
   const uint32_t block_rows = DIV_ROUND_UP(pCreateInfo->extent.height, bh);

   /* VK_EXT_image_drm_format_modifier import path: an EXPLICIT create info carries the exact
    * plane layout (row pitch) the exporter used. Honour it so an imported dma-buf's stride
    * matches what the other side wrote — otherwise the host DMA would land at the wrong pitch.
    * We only ever back DRM_FORMAT_MOD_LINEAR, so a single plane 0 layout is all that applies. */
   const VkImageDrmFormatModifierExplicitCreateInfoEXT *modx =
      vk_find_struct_const(pCreateInfo->pNext,
                           IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
       modx && modx->drmFormatModifierPlaneCount >= 1 &&
       modx->pPlaneLayouts && modx->pPlaneLayouts[0].rowPitch)
      image->row_pitch = modx->pPlaneLayouts[0].rowPitch;

   image->alignment = INFINIGPU_MEM_ALIGN;
   /* `extent.depth` is 1 for the 2D images this driver accepts (enforced above), so it changes nothing
    * today — it is in the formula so the allocation stays correct BY CONSTRUCTION rather than by the
    * refusal remembering to be there. Sizing an image without the dimension it has is how the 3D case
    * came to hand out a mapping one Z slice long in the first place. */
   image->size = align64((uint64_t)image->row_pitch * block_rows * pCreateInfo->extent.depth *
                            pCreateInfo->arrayLayers,
                         INFINIGPU_MEM_ALIGN);

   IGPU_TRACE("CreateImage: format=%d %ux%u usage=0x%x tiling=%d -> size=%llu",
              pCreateInfo->format, pCreateInfo->extent.width, pCreateInfo->extent.height,
              pCreateInfo->usage, pCreateInfo->tiling, (unsigned long long)image->size);
   *pImage = infinigpu_image_to_handle(image);
   return VK_SUCCESS;
}

/* Resolve a swapchain + index to the driver's real (WSI-created) VkImage. */
static struct infinigpu_image *
infinigpu_swapchain_get_image(VkSwapchainKHR swapchain, uint32_t index)
{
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
      local.pNext = NULL;
      local.tiling = VK_IMAGE_TILING_LINEAR;
      local.samples = VK_SAMPLE_COUNT_1_BIT;
      local.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      return infinigpu_image_create(_device, &local, pAllocator, pImage);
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
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(infinigpu_image, image, pBindInfos[i].image);
      VK_FROM_HANDLE(infinigpu_device_memory, mem, pBindInfos[i].memory);

      /* WSI deferred-alloc bind: alias this image onto a swapchain image's
       * backing memory instead of `mem` (which is VK_NULL_HANDLE here). The
       * WSI already allocated + bound that swapchain image via our normal path,
       * so it has a live ->mem; we just point at the same BO/offset. */
      const VkBindImageMemorySwapchainInfoKHR *sw =
         vk_find_struct_const(pBindInfos[i].pNext,
                              BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);
      if (sw && sw->swapchain != VK_NULL_HANDLE) {
         struct infinigpu_image *backing =
            infinigpu_swapchain_get_image(sw->swapchain, sw->imageIndex);
         image->mem = backing->mem;
         image->mem_offset = backing->mem_offset;
      } else {
         image->mem = mem;                           /* the only backing step */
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

   pLayout->offset = 0;
   pLayout->rowPitch = image->row_pitch;
   pLayout->size = image->size;
   pLayout->depthPitch = 0;
   pLayout->arrayPitch = image->vk.array_layers > 1
                            ? (uint64_t)image->row_pitch * image->vk.extent.height
                            : 0;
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
   struct infinigpu_buffer *buffer =
      vk_buffer_create(&device->vk, pCreateInfo, pAllocator, sizeof(*buffer));
   if (!buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   buffer->total_size = pCreateInfo->size;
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
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(infinigpu_buffer, buffer, pBindInfos[i].buffer);
      VK_FROM_HANDLE(infinigpu_device_memory, mem, pBindInfos[i].memory);

      buffer->mem = mem;
      buffer->offset = pBindInfos[i].memoryOffset;
      /* `mem` may be VK_NULL_HANDLE (→ NULL here); guard the deref so a null-memory bind
       * can't segfault the ICD (Phase-1 audit). */
      buffer->map = (mem && mem->map) ? (char *)mem->map + pBindInfos[i].memoryOffset : NULL;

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
   pMemoryRequirements->memoryRequirements.memoryTypeBits = 1;
   pMemoryRequirements->memoryRequirements.alignment = INFINIGPU_MEM_ALIGN;
   pMemoryRequirements->memoryRequirements.size =
      align64(pInfo->pCreateInfo->size, INFINIGPU_MEM_ALIGN);
}
