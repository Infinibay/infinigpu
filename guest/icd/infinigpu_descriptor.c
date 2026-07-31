/*
 * Copyright 2026 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * Descriptors + samplers (Phase-2c textures/UBO, guest half). The ICD never runs
 * shaders, so these objects only CAPTURE the resources bound to a descriptor set
 * (a sampled image + sampler for now). At submit, infinigpu_sync.c reads the bound
 * set's image pixels from its host-mapped memory and forwards them in the command
 * list; the host binds them through its own real descriptor set.
 *
 * Descriptor-set LAYOUTs use the runtime `vk_descriptor_set_layout` object (ref-
 * counted); we store no per-binding state because vkUpdateDescriptorSets carries
 * the descriptorType directly. Samplers subclass the runtime `vk_sampler`, keeping
 * only the filter/address mode the wire needs. Pools + sets are driver-owned
 * (no vk_common backfill); a pool tracks its sets so reset/destroy frees them.
 */

#include "infinigpu_private.h"
#include "infinigpu_forwarded.h" /* INFINIGPU_SAMPLER_BORDER_* presets */

#include "vk_alloc.h"
#include "vk_common_entrypoints.h" /* vk_common_CreateSamplerYcbcrConversion */
#include "vk_descriptor_update_template.h"
#include "vk_format.h"             /* vk_format_get_ycbcr_info */
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"

/* ------------------------------------------------------------ descriptor set layout */

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateDescriptorSetLayout(VkDevice _device,
                                    const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                                    const VkAllocationCallbacks *pAllocator,
                                    VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   IGPU_TRACE("CreateDescriptorSetLayout: bindings=%u flags=0x%x",
              pCreateInfo->bindingCount, pCreateInfo->flags);
   /* Ref-counted runtime object. Resource TYPES still come from the writes — the one thing that cannot
    * is the DYNAMIC binding order, because `pDynamicOffsets` is consumed per the layout's declaration
    * (ascending binding, then array element) whether or not those bindings were ever written. */
   struct infinigpu_descriptor_set_layout *l =
      vk_descriptor_set_layout_zalloc(&dev->vk, sizeof(*l));
   if (!l)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Record the dynamic bindings, insertion-sorted ascending — `pBindings` is NOT required to be
    * ordered, and the offset-consumption order is defined in terms of the binding NUMBER. */
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      const bool ssbo = b->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
      if (!ssbo && b->descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)
         continue;
      if (b->descriptorCount == 0)
         continue;
      if (l->dynamic_count >= INFINIGPU_MAX_SET_DYNAMIC) {
         /* Past our own advertised maxDescriptorSet*BuffersDynamic. Dropping the tail silently would
          * misalign every offset after it, so this is the one thing worth saying out loud. */
         IGPU_UNIMPLEMENTED_ONCE("more dynamic bindings in one set than the device advertises",
                                 "the extra bindings read at offset 0");
         break;
      }
      uint32_t at = l->dynamic_count;
      while (at > 0 && l->dynamic[at - 1].binding > b->binding) {
         l->dynamic[at] = l->dynamic[at - 1];
         at--;
      }
      l->dynamic[at] = (struct infinigpu_layout_dynamic){
         .binding = b->binding,
         .count = b->descriptorCount,
         .ssbo = ssbo,
      };
      l->dynamic_count++;
   }

   /* Record every IMAGE binding's array size, insertion-sorted ascending for the same reason: a write
    * that overflows one binding continues into the NEXT binding number, so the lookup walks upwards.
    * Only the image types, because they are the only descriptors this wire carries per array element. */
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      if (b->descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
          b->descriptorType != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
          b->descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER)
         continue;
      if (b->descriptorCount == 0)
         continue;
      if (l->array_count >= INFINIGPU_MAX_SET_TEXTURES) {
         /* More distinct image bindings in one set than a forwarded draw can carry textures, so the
          * ones past the cap have no slot on the wire either. Missing their SIZE only costs the spill
          * boundary, which is why this is a weaker report than the dynamic-binding one above. */
         IGPU_UNIMPLEMENTED_ONCE("more image bindings in one set than a forwarded draw can carry",
                                 "a write spilling past the last recorded binding stays on it");
         break;
      }
      uint32_t at = l->array_count;
      while (at > 0 && l->arrays[at - 1].binding > b->binding) {
         l->arrays[at] = l->arrays[at - 1];
         at--;
      }
      l->arrays[at] = (struct infinigpu_layout_array){
         .binding = b->binding,
         .count = b->descriptorCount,
      };
      l->array_count++;
   }

   *pSetLayout = vk_descriptor_set_layout_to_handle(&l->vk);
   return VK_SUCCESS;
}

/* The array size `binding` was DECLARED with, or 0 if this layout never mentioned it (or the set was
 * allocated without one). 0 means "unknown", and every caller treats that as "no boundary here" —
 * which is right: with no declared size there is nothing to spill past. */
static uint32_t
infinigpu_layout_array_size(const struct infinigpu_descriptor_set_layout *l, uint32_t binding)
{
   if (!l)
      return 0;
   for (uint32_t i = 0; i < l->array_count; i++)
      if (l->arrays[i].binding == binding)
         return l->arrays[i].count;
   return 0;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroyDescriptorSetLayout(VkDevice _device, VkDescriptorSetLayout _layout,
                                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(vk_descriptor_set_layout, layout, _layout);
   if (!layout)
      return;
   vk_descriptor_set_layout_unref(&dev->vk, layout);
}

/* Core Vulkan 1.1.  zink calls this UNCHECKED when it builds a set layout for a
 * shader's resources at first draw — leaving it NULL is a jump-to-0 SIGSEGV on
 * the zink thread.  We back layouts with runtime bookkeeping only (types come
 * from the writes, our per-stage limits are all 1024), so every layout zink can
 * describe is supported; just report that and echo any variable-count request. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_GetDescriptorSetLayoutSupport(VkDevice _device,
                                        const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                                        VkDescriptorSetLayoutSupport *pSupport)
{
   const VkDescriptorSetLayoutBindingFlagsCreateInfo *variable_flags =
      vk_find_struct_const(pCreateInfo->pNext,
                           DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
   VkDescriptorSetVariableDescriptorCountLayoutSupport *variable_count =
      vk_find_struct(pSupport->pNext,
                     DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT);
   if (variable_count) {
      variable_count->maxVariableDescriptorCount = 0;
      if (variable_flags) {
         for (unsigned i = 0; i < variable_flags->bindingCount; i++) {
            if (variable_flags->pBindingFlags[i] &
                VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)
               variable_count->maxVariableDescriptorCount = 1024;
         }
      }
   }
   pSupport->supported = VK_TRUE;
}

/* ------------------------------------------------------------ sampler */

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateSampler(VkDevice _device, const VkSamplerCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   struct infinigpu_sampler *s =
      vk_sampler_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*s));
   if (!s)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* The wire carries linear-vs-nearest + PER-AXIS repeat/clamp-edge/clamp-border addressing (see
    * sampler_flags). CLAMP_TO_BORDER (ABI 0.15) also carries a border-colour PRESET: map the app's
    * VkBorderColor to one of the three standard FLOAT presets (transparent/opaque black, opaque white).
    *
    * ABI 0.33: a CUSTOM border colour is now carried verbatim instead of degrading. It used to collapse
    * to opaque black while the ICD advertised VK_EXT_custom_border_color with .customBorderColors and
    * .customBorderColorWithoutFormat true — an app that asked for a white or coloured border got black
    * at every clamped edge with no diagnostic, which is this driver's worst class of bug (advertise
    * without honour). GL reaches it through glTexParameterfv(GL_TEXTURE_BORDER_COLOR), and zink
    * forwards any value outside the three presets this way.
    *
    * ABI 0.21: addressModeV is captured SEPARATELY. This used to read addressModeU alone and the wire
    * had one repeat bit for the whole sampler, so a (GL_REPEAT, GL_CLAMP_TO_EDGE) sampler — which
    * Cogl's wrap-modes conformance case builds, along with its mirror — wrongly repeated T.
    * addressModeW is deliberately NOT captured: this driver only ever creates VK_IMAGE_TYPE_2D images
    * and VK_IMAGE_VIEW_TYPE_2D views (see GetPhysicalDeviceImageFormatProperties2, which rejects every
    * other type outright), so no sampler here evaluates an R coordinate and W addresses nothing. The
    * host mirrors U onto W to keep the VkSampler well-defined. */
   s->linear = (pCreateInfo->magFilter == VK_FILTER_LINEAR);
   /* ABI 0.29: minFilter is its OWN filter. It used to be read nowhere — `linear` came from magFilter
    * and the host applied it to both — so a (MIN=LINEAR, MAG=NEAREST) sampler, which is what any
    * downscaled image asks for, minified with the nearest filter and aliased. */
   s->linear_min = (pCreateInfo->minFilter == VK_FILTER_LINEAR);
   s->repeat = (pCreateInfo->addressModeU == VK_SAMPLER_ADDRESS_MODE_REPEAT);
   s->clamp_to_border =
      (pCreateInfo->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER);
   s->repeat_v = (pCreateInfo->addressModeV == VK_SAMPLER_ADDRESS_MODE_REPEAT);
   s->clamp_to_border_v =
      (pCreateInfo->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER);
   s->border = INFINIGPU_SAMPLER_BORDER_TRANSPARENT_BLACK;
   /* One borderColor per sampler in Vulkan, so the preset is read once for whichever axis clamps. */
   if (s->clamp_to_border || s->clamp_to_border_v) {
      switch (pCreateInfo->borderColor) {
      case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
      case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
         s->border = INFINIGPU_SAMPLER_BORDER_OPAQUE_WHITE;
         break;
      case VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK:
      case VK_BORDER_COLOR_INT_TRANSPARENT_BLACK:
         s->border = INFINIGPU_SAMPLER_BORDER_TRANSPARENT_BLACK;
         break;
      case VK_BORDER_COLOR_FLOAT_CUSTOM_EXT:
      case VK_BORDER_COLOR_INT_CUSTOM_EXT: {
         /* The colour is in a chained VkSamplerCustomBorderColorCreateInfoEXT. Its absence is a spec
          * violation (the struct is REQUIRED for a CUSTOM border colour), so fall back to the same
          * opaque black the pre-0.33 path used rather than sending an uninitialised quad. */
         const VkSamplerCustomBorderColorCreateInfoEXT *cbc = vk_find_struct_const(
            pCreateInfo->pNext, SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT);
         if (!cbc) {
            IGPU_TRACE("CreateSampler: CUSTOM border colour with no "
                       "VkSamplerCustomBorderColorCreateInfoEXT chained — using opaque black");
            s->border = INFINIGPU_SAMPLER_BORDER_OPAQUE_BLACK;
            break;
         }
         /* The wire carries floats, so an INT_CUSTOM colour is converted here rather than growing the
          * texdesc a second quad. That is exact for the only images this driver samples: every format
          * in `tex_format` is UNORM, SNORM, FLOAT or an 8/16/32-bit integer, and an integer border for
          * an integer texture is a small whole number that a f32 represents without loss up to 2^24 —
          * far above any value a GL_TEXTURE_BORDER_COLOR carries. */
         if (pCreateInfo->borderColor == VK_BORDER_COLOR_INT_CUSTOM_EXT) {
            for (unsigned i = 0; i < 4; i++)
               s->border_color[i] = (float)cbc->customBorderColor.int32[i];
         } else {
            memcpy(s->border_color, cbc->customBorderColor.float32, sizeof s->border_color);
         }
         s->border = INFINIGPU_SAMPLER_BORDER_CUSTOM;
         break;
      }
      default: /* FLOAT/INT_OPAQUE_BLACK */
         s->border = INFINIGPU_SAMPLER_BORDER_OPAQUE_BLACK;
         break;
      }
   }

   /* A VkSamplerYcbcrConversionInfo may be chained here (and onto vkCreateImageView). We do not read
    * it, and that is CORRECT rather than an omission: infinigpu_CreateSamplerYcbcrConversion below
    * only ever hands out a conversion that is an exact no-op, so the only handle that can reach this
    * point describes a transformation there is nothing to do for. Every conversion that would change
    * a sampled value is refused at creation, so it can never arrive here unnoticed. */

   *pSampler = infinigpu_sampler_to_handle(s);
   return VK_SUCCESS;
}

/* ------------------------------------------- sampler Y'CbCr conversion
 *
 * Why this override exists at all. We advertise VK_KHR_sampler_ycbcr_conversion + the
 * samplerYcbcrConversion feature because GTK4 hard-asserts them for any device that also advertises
 * dmabuf import (gdk/gdkvulkancontext.c:1813) — see the long note on the extension table in
 * infinigpu_physical_device.c. The extension is core in Vulkan 1.1 and we report apiVersion 1.3, so
 * its two entrypoints were ALREADY dispatchable before that change: Mesa's runtime supplies
 * vk_common_Create/DestroySamplerYcbcrConversion and vk_device_init merges them in. There is no
 * NULL-dispatch hazard here — the hazard is the opposite one. vk_common's create is a pure allocator:
 * it accepts any format, any model, any range, any swizzle, and returns a handle. This driver's
 * forwarded-draw path has NO channel for a chroma conversion (the wire's TextureDescWire carries one
 * packed-linear level-0 plane plus a filter/wrap/swizzle word), so it would ignore that handle and
 * sample the raw plane — a green/magenta image presented as if it were correct. A fake that renders
 * wrong colours is worse than a clean failure, so we fail CLOSED.
 *
 * What we genuinely back, and why it is exactly this and no more:
 *
 *  - The format must not be a Y'CbCr format at all (vk_format_get_ycbcr_info == NULL). Every
 *    multi-planar format is out of reach by construction, not by policy: an infinigpu image is ONE
 *    DRM dumb BO holding ONE packed-linear level-0 plane, and the submit-time gather in
 *    infinigpu_sync.c reads exactly that — one base address, one row pitch, one bytes-per-pixel. It
 *    has no representation for a second or third plane, for a per-plane VkDeviceMemory (the DISJOINT
 *    case), or for a plane whose extent is halved by chroma subsampling. Supporting 2/3-plane YUV is
 *    not a missing branch, it is a wire-format change (per-plane addresses + subsample factors) plus
 *    real conversion state on the host sampler. We also enumerate no such format anywhere in
 *    infinigpu_GetPhysicalDeviceFormatProperties2, so this arm can only be reached by an app that
 *    ignored the format report.
 *
 *  - The model must be RGB_IDENTITY and the range ITU_FULL. Any other model (BT.601/709/2020) is a
 *    matrix multiply plus a narrow-range expansion applied inside the sampler. The A5000 could do it,
 *    but the wire cannot ask for it, so claiming it would be the same silent lie.
 *
 *  - The component mapping must be identity. A conversion's swizzle is applied BEFORE the model
 *    conversion and the spec requires the image view's own components to be identity when a
 *    conversion is attached, so the swizzle would have to travel from the conversion object into the
 *    ABI 0.20 swizzle word that infinigpu_CreateImageView packs today. That is plumbing we have not
 *    done; until it is done, refusing is the honest answer.
 *
 * What is left after those three is a conversion that is a literal no-op — an identity swizzle, no
 * range expansion, no matrix, no chroma reconstruction (there is no subsampled plane to reconstruct)
 * — so a sampler or image view carrying it behaves identically to one that does not. That case we
 * implement exactly, by delegating to the runtime object, and it is the only reason to accept
 * anything instead of refusing unconditionally: it keeps an import path that happens to wrap a plain
 * RGBA/BGRA image in a formal conversion working, correctly.
 *
 * Reachability, for the record: GTK never calls this. gsk_vulkan_ycbcr_is_supported()
 * (gsk/gpu/gskvulkanimage.c:118-127) refuses to define a conversion for any format that does not
 * report VK_FORMAT_FEATURE_{COSITED,MIDPOINT}_CHROMA_SAMPLES_BIT, and we report those for no format.
 * This is the guard that makes that report load-bearing instead of merely true.
 *
 * On the return code: the spec lists only the two out-of-memory errors for this entrypoint, so
 * VK_ERROR_FORMAT_NOT_SUPPORTED is out of its letter. It is deliberate. The alternatives are to
 * succeed and lie, or to abort the client; a real, checkable failure code lets a caller that ignored
 * the format report notice and fall back, and it shows up in the log instead of on the screen. */
VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateSamplerYcbcrConversion(VkDevice _device,
                                       const VkSamplerYcbcrConversionCreateInfo *pCreateInfo,
                                       const VkAllocationCallbacks *pAllocator,
                                       VkSamplerYcbcrConversion *pYcbcrConversion)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   const VkComponentMapping *m = &pCreateInfo->components;

   /* format == UNDEFINED is the Android external-format case (VkExternalFormatANDROID carries the
    * real format out of band); we have no VkFormat to reason about, so it falls out here too. */
   if (pCreateInfo->format == VK_FORMAT_UNDEFINED ||
       vk_format_get_ycbcr_info(pCreateInfo->format) != NULL)
      return vk_errorf(dev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                       "infinigpu: Y'CbCr conversion on format %u — multi-planar / chroma-subsampled "
                       "formats are not backed (one packed-linear plane per image)",
                       pCreateInfo->format);

   if (pCreateInfo->ycbcrModel != VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY ||
       pCreateInfo->ycbcrRange != VK_SAMPLER_YCBCR_RANGE_ITU_FULL)
      return vk_errorf(dev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                       "infinigpu: Y'CbCr model %u / range %u — the wire carries no colour-model "
                       "conversion; only RGB_IDENTITY + ITU_FULL is backed",
                       pCreateInfo->ycbcrModel, pCreateInfo->ycbcrRange);

   if (!(m->r == VK_COMPONENT_SWIZZLE_IDENTITY || m->r == VK_COMPONENT_SWIZZLE_R) ||
       !(m->g == VK_COMPONENT_SWIZZLE_IDENTITY || m->g == VK_COMPONENT_SWIZZLE_G) ||
       !(m->b == VK_COMPONENT_SWIZZLE_IDENTITY || m->b == VK_COMPONENT_SWIZZLE_B) ||
       !(m->a == VK_COMPONENT_SWIZZLE_IDENTITY || m->a == VK_COMPONENT_SWIZZLE_A))
      return vk_errorf(dev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                       "infinigpu: Y'CbCr conversion component mapping is not identity — the "
                       "conversion's swizzle is not routed to the wire's texture swizzle");

   if (pCreateInfo->forceExplicitReconstruction)
      return vk_errorf(dev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                       "infinigpu: forceExplicitReconstruction is not backed");

   /* Everything that survives the gauntlet is an exact no-op; the runtime object records it and the
    * sampler/image-view paths correctly have nothing to do with it. */
   return vk_common_CreateSamplerYcbcrConversion(_device, pCreateInfo, pAllocator,
                                                 pYcbcrConversion);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroySampler(VkDevice _device, VkSampler _sampler,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_sampler, s, _sampler);
   if (!s)
      return;
   vk_sampler_destroy(&dev->vk, pAllocator, &s->vk);
}

/* ------------------------------------------------------------ descriptor pool + sets */

static void
infinigpu_free_set(struct infinigpu_device *dev, struct infinigpu_descriptor_set *set)
{
   list_del(&set->link);
   if (set->layout)
      vk_descriptor_set_layout_unref(&dev->vk, &set->layout->vk);
   vk_object_free(&dev->vk, NULL, set);
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateDescriptorPool(VkDevice _device,
                               const VkDescriptorPoolCreateInfo *pCreateInfo,
                               const VkAllocationCallbacks *pAllocator,
                               VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   IGPU_TRACE("CreateDescriptorPool: maxSets=%u flags=0x%x", pCreateInfo->maxSets,
              pCreateInfo->flags);
   struct infinigpu_descriptor_pool *pool =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pool), VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   list_inithead(&pool->sets);
   *pDescriptorPool = infinigpu_descriptor_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroyDescriptorPool(VkDevice _device, VkDescriptorPool _pool,
                                const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_descriptor_pool, pool, _pool);
   if (!pool)
      return;

   list_for_each_entry_safe(struct infinigpu_descriptor_set, set, &pool->sets, link)
      infinigpu_free_set(dev, set);
   vk_object_free(&dev->vk, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_ResetDescriptorPool(VkDevice _device, VkDescriptorPool _pool,
                              VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_descriptor_pool, pool, _pool);

   list_for_each_entry_safe(struct infinigpu_descriptor_set, set, &pool->sets, link)
      infinigpu_free_set(dev, set);
   list_inithead(&pool->sets);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_AllocateDescriptorSets(VkDevice _device,
                                 const VkDescriptorSetAllocateInfo *pAllocateInfo,
                                 VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_descriptor_pool, pool, pAllocateInfo->descriptorPool);

   uint32_t i;
   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      struct infinigpu_descriptor_set *set =
         vk_object_zalloc(&dev->vk, NULL, sizeof(*set), VK_OBJECT_TYPE_DESCRIPTOR_SET);
      if (!set) {
         /* Roll back the sets allocated so far, per the spec's all-or-nothing contract. */
         for (uint32_t j = 0; j < i; j++) {
            VK_FROM_HANDLE(infinigpu_descriptor_set, s, pDescriptorSets[j]);
            infinigpu_free_set(dev, s);
            pDescriptorSets[j] = VK_NULL_HANDLE;
         }
         return vk_error(dev, VK_ERROR_OUT_OF_POOL_MEMORY);
      }
      set->pool = pool;
      set->texture_count = 0;
      set->ubo_count = 0;
      set->ssbo_base = NULL;
      set->ssbo_avail = 0;
      set->ssbo_range = 0;
      set->ssbo_binding = 0;
      set->ssbo_dynamic = false;
      /* Hold the layout for the set's lifetime — CmdBindDescriptorSets reads its dynamic-binding order
       * to place `pDynamicOffsets`, and an app is free to destroy the layout handle before then (the
       * runtime object is ref-counted precisely so drivers can do this). */
      set->layout = infinigpu_descriptor_set_layout_from_handle(pAllocateInfo->pSetLayouts[i]);
      if (set->layout)
         vk_descriptor_set_layout_ref(&set->layout->vk);
      list_addtail(&set->link, &pool->sets);
      pDescriptorSets[i] = infinigpu_descriptor_set_to_handle(set);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_FreeDescriptorSets(VkDevice _device, VkDescriptorPool _pool,
                             uint32_t descriptorSetCount,
                             const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      VK_FROM_HANDLE(infinigpu_descriptor_set, set, pDescriptorSets[i]);
      if (set)
         infinigpu_free_set(dev, set);
   }
   return VK_SUCCESS;
}

/* Find the texture slot for image-binding `binding`, array element `element`, creating it
 * (image/sampler NULL) if absent. Returns NULL only when the set is already full
 * (INFINIGPU_MAX_SET_TEXTURES) — a fail-safe drop. A separate SAMPLER write at `binding+1` pairs with
 * the image slot at `binding` (the host's image@b / sampler@b+1 layout).
 *
 * KEYED BY THE PAIR since ABI 0.35. A descriptor array puts N textures at ONE binding, so keying by
 * binding alone made every element after the first land on the same slot — and since the wire had one
 * record per binding, the elements past the first had nowhere to go at all. GTK4 is what made that
 * unmissable: GSK's Vulkan shaders declare `set=0/binding=0` and `set=1/binding=0` as arrays of three
 * combined image samplers, so two thirds of the descriptors the shader indexes were never written. */
static struct infinigpu_desc_texture *
infinigpu_tex_slot(struct infinigpu_descriptor_set *set, uint32_t binding, uint32_t element)
{
   for (uint32_t i = 0; i < set->texture_count; i++)
      if (set->textures[i].binding == binding && set->textures[i].element == element)
         return &set->textures[i];
   if (set->texture_count >= INFINIGPU_MAX_SET_TEXTURES)
      return NULL;
   struct infinigpu_desc_texture *t = &set->textures[set->texture_count++];
   t->image = NULL;
   t->sampler = NULL;
   t->binding = binding;
   t->element = element;
   return t;
}

/* Find the UBO slot for `binding`, creating it if absent. Returns NULL only when the set already holds
 * INFINIGPU_MAX_SET_UBOS distinct UBO bindings (fail-safe drop). Keyed by binding so re-writing the same
 * binding updates in place and distinct bindings (MVP@0, colour@4) each keep their own slot. */
static struct infinigpu_desc_ubo *
infinigpu_ubo_slot(struct infinigpu_descriptor_set *set, uint32_t binding)
{
   for (uint32_t i = 0; i < set->ubo_count; i++)
      if (set->ubos[i].binding == binding)
         return &set->ubos[i];
   if (set->ubo_count >= INFINIGPU_MAX_SET_UBOS)
      return NULL;
   struct infinigpu_desc_ubo *u = &set->ubos[set->ubo_count++];
   u->base = NULL;
   u->avail = 0;
   u->range = 0;
   u->binding = binding;
   u->dynamic = false;
   return u;
}

/* Resolve a buffer descriptor to the guest bytes it names, HERE — the one moment the spec guarantees
 * the buffer both exists and has memory bound (VUID-VkDescriptorBufferInfo-buffer-02998). No later
 * path may dereference it: a set outlives the buffers it names, and `struct infinigpu_desc_ubo`
 * carries the crash that proves it.
 *
 * Returns false when the write names no readable bytes, which every caller treats as "leave the slot
 * as it was" rather than recording a half-resolved descriptor. */
static bool
infinigpu_resolve_desc_buffer(const VkDescriptorBufferInfo *buf, const uint8_t **base_out,
                              uint32_t *avail_out, uint32_t *range_out)
{
   *base_out = NULL;
   *avail_out = 0;
   *range_out = 0;
   const struct infinigpu_buffer *b = infinigpu_buffer_from_handle(buf->buffer);
   if (!b || !b->map || buf->offset >= b->total_size)
      return false;
   /* b->map already includes the BindBufferMemory bind offset, so add ONLY the write's offset —
    * never double-count. */
   const uint64_t avail = b->total_size - buf->offset;
   *base_out = (const uint8_t *)b->map + buf->offset;
   *avail_out = (avail > UINT32_MAX) ? UINT32_MAX : (uint32_t)avail;
   /* VK_WHOLE_SIZE and an explicit range reaching the end of the buffer mean the same thing to every
    * reader downstream, and both spell themselves 0 ⇒ "all of avail". A range WIDER than the buffer is
    * a non-conformant app: it clamps against `avail` at capture, and is never forwarded verbatim. */
   *range_out = (buf->range == VK_WHOLE_SIZE || buf->range > UINT32_MAX) ? 0u : (uint32_t)buf->range;
   return true;
}

/* Name a descriptor type for the one-shot reports below. Only the types this ICD can be handed are
 * spelled out; anything else prints its numeric value, which is enough to look up in vulkan_core.h. */
static const char *
infinigpu_descriptor_type_name(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:                return "SAMPLER";
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: return "COMBINED_IMAGE_SAMPLER";
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:          return "SAMPLED_IMAGE";
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:          return "STORAGE_IMAGE";
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:   return "UNIFORM_TEXEL_BUFFER";
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:   return "STORAGE_TEXEL_BUFFER";
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:         return "UNIFORM_BUFFER";
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:         return "STORAGE_BUFFER";
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: return "UNIFORM_BUFFER_DYNAMIC";
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: return "STORAGE_BUFFER_DYNAMIC";
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:       return "INPUT_ATTACHMENT";
   default:                                        return "descriptor type";
   }
}

/* Report an unforwardable descriptor type once PER TYPE. IGPU_UNIMPLEMENTED_ONCE keeps one flag per
 * expansion site, which is the wrong granularity for a `default:` arm: the first type to arrive would
 * latch it and every other type would then pass in silence — exactly the failure this report exists to
 * prevent. The bitmask is over the eleven core VkDescriptorType values; extension types (inline
 * uniform block, acceleration structures) all share the last bit, which is enough to say "and
 * something else came through too". Guest ICD calls are single-threaded per device from the app's
 * point of view, and a duplicate line is harmless anyway, so no atomics. */
static void
infinigpu_report_unsupported_descriptor(VkDescriptorType type)
{
   static uint32_t reported;
   const unsigned bit = (type <= VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) ? (unsigned)type : 31u;
   if (reported & (1u << bit))
      return;
   reported |= 1u << bit;
   fprintf(stderr,
           "[infinigpu] descriptor type %s: not forwarded — a shader reading that binding gets "
           "undefined data\n",
           infinigpu_descriptor_type_name(type));
}

/* Capture ONE descriptor's resource into the set, keyed by (binding, array element) so the host can
 * build a layout that places it where the shader declares it. Shared by the plain-write path
 * (vkUpdateDescriptorSets) and the template path (vkUpdateDescriptorSetWithTemplate): `img` and
 * `buf` point at the source VkDescriptorImageInfo / VkDescriptorBufferInfo — only the one matching
 * `type` is read. A separate SAMPLER at `b+1` pairs with the image at `b` (host layout image@b,
 * sampler@b+1), at the SAME array element.
 *
 * `element` is the array index inside `dstBinding` (ABI 0.35); `0` for an ordinary non-array
 * descriptor. Only the image types carry it — a buffer descriptor array has no record on this wire,
 * and the buffer cases below still report rather than pretend.  */
static void
infinigpu_apply_descriptor(struct infinigpu_descriptor_set *set, VkDescriptorType type,
                           uint32_t dstBinding, uint32_t element,
                           const VkDescriptorImageInfo *img,
                           const VkDescriptorBufferInfo *buf)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
      if (!img)
         break;
      struct infinigpu_desc_texture *t = infinigpu_tex_slot(set, dstBinding, element);
      if (!t)
         break;
      if (img->imageView)
         t->image = infinigpu_image_view_from_handle(img->imageView);
      if (img->sampler)
         t->sampler = infinigpu_sampler_from_handle(img->sampler);
      break;
   }
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: {
      if (!img || !img->imageView)
         break;
      struct infinigpu_desc_texture *t = infinigpu_tex_slot(set, dstBinding, element);
      if (t)
         t->image = infinigpu_image_view_from_handle(img->imageView);
      break;
   }
   case VK_DESCRIPTOR_TYPE_SAMPLER: {
      /* A separate sampler pairs with the image one binding lower (host layout: image@b, sampler@b+1). */
      if (!img || !img->sampler || dstBinding == 0)
         break;
      struct infinigpu_desc_texture *t = infinigpu_tex_slot(set, dstBinding - 1, element);
      if (t)
         t->sampler = infinigpu_sampler_from_handle(img->sampler);
      break;
   }
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      /* The buffer slots are keyed by binding alone: `infinigpu_desc_ubo` has no element, and the
       * wire's UBO record has no array index either. Element 0 is therefore the only one with a home,
       * and a higher element would land on top of it. Say so — an array of uniform blocks resolving
       * to its first member is wrong pixels with a clean log, which is the failure this ICD refuses
       * to produce quietly. (Images ARE per-element since 0.35; this is the buffer half.) */
      if (element != 0) {
         IGPU_UNIMPLEMENTED_ONCE("an ARRAY of uniform buffers in one binding",
                                 "every element after the first is dropped");
         break;
      }
      /* A UBO (per-frame matrices, a material/colour block, etc.). Keyed by binding so a set with
       * several (zink binds an MVP@0 for the VS + a colour@4 for the FS) keeps them all. The DYNAMIC
       * form differs only in where the final offset comes from: this write supplies the base, and
       * CmdBindDescriptorSets adds the per-bind offset on top (see infinigpu_desc_ubo::dynamic). */
      if (buf && buf->buffer) {
         const uint8_t *base;
         uint32_t avail, range;
         if (!infinigpu_resolve_desc_buffer(buf, &base, &avail, &range))
            break;
         struct infinigpu_desc_ubo *u = infinigpu_ubo_slot(set, dstBinding);
         if (u) {
            u->base = base;
            u->avail = avail;
            u->range = range;
            u->dynamic = type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
         }
      }
      break;
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      /* A read-only SSBO (a DXVK structured/raw SRV, a skinning palette, per-instance data).
       * Forwarded as bytes, never written back. The DYNAMIC form, as for the UBO above, takes its
       * final offset from this write's base plus the per-bind offset CmdBindDescriptorSets supplies.
       *
       * The wire carries exactly ONE storage buffer, so unlike the UBOs there is no slot table to key
       * by binding. FIRST WRITE WINS, which is the same rule the record-time gather already applies
       * across sets (infinigpu_cmd_buffer.c: "the first bound set holding one wins"). Re-writing the
       * SAME binding updates in place — that is an ordinary rebind, and zink does it every frame.
       * A DIFFERENT binding is a second storage buffer the wire cannot carry: dropped, and said out
       * loud, because last-wins would make which SSBO the shader sees depend on update order. */
      if (element != 0) {
         /* Same as the UBO half above: one storage-buffer record on the wire, keyed by binding. */
         IGPU_UNIMPLEMENTED_ONCE("an ARRAY of storage buffers in one binding",
                                 "every element after the first is dropped");
         break;
      }
      if (buf && buf->buffer) {
         if (set->ssbo_base && set->ssbo_binding != dstBinding) {
            IGPU_UNIMPLEMENTED_ONCE("more than one STORAGE_BUFFER in a descriptor set",
                                    "the shader reads the first one bound; the rest are ignored");
            break;
         }
         const uint8_t *base;
         uint32_t avail, range;
         if (!infinigpu_resolve_desc_buffer(buf, &base, &avail, &range))
            break;
         set->ssbo_base = base;
         set->ssbo_avail = avail;
         set->ssbo_range = range;
         set->ssbo_binding = dstBinding;
         set->ssbo_dynamic = type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
      }
      break;
   default:
      /* Types the forwarded wire has no record for: STORAGE_IMAGE, the texel buffers,
       * INPUT_ATTACHMENT. The shader will read whatever the binding held before — announce it rather
       * than let it pass. */
      infinigpu_report_unsupported_descriptor(type);
      break;
   }
}

/* Apply ONE write's whole run of `count` descriptors, starting at (`dstBinding`, `dstArrayElement`).
 *
 * Vulkan does not define a write as landing on a single binding. `descriptorCount` elements are
 * consumed from `dstArrayElement` onwards, and when they run past the END of `dstBinding`'s declared
 * array the remainder CONTINUES at element 0 of `dstBinding + 1`, and so on — so one write can cover
 * several bindings. The layout is the only thing that knows where those boundaries are, which is why
 * `infinigpu_layout_array_size` exists; a binding it has no size for has no boundary either, so the
 * run simply keeps counting up inside it.
 *
 * `pImageInfo` and `pBufferInfo` are arrays of `count` when the descriptor type reads them, so element
 * `i` of the run reads element `i` of the array. Only the one matching the type is dereferenced. */
static void
infinigpu_apply_descriptor_run(struct infinigpu_descriptor_set *set, VkDescriptorType type,
                               uint32_t dstBinding, uint32_t dstArrayElement, uint32_t count,
                               const VkDescriptorImageInfo *img,
                               const VkDescriptorBufferInfo *buf)
{
   uint32_t binding = dstBinding;
   uint32_t element = dstArrayElement;
   for (uint32_t i = 0; i < count; i++) {
      uint32_t size;
      while ((size = infinigpu_layout_array_size(set->layout, binding)) != 0 && element >= size) {
         binding++;
         element = 0;
      }
      infinigpu_apply_descriptor(set, type, binding, element, img ? &img[i] : NULL,
                                 buf ? &buf[i] : NULL);
      element++;
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_UpdateDescriptorSets(VkDevice _device, uint32_t descriptorWriteCount,
                               const VkWriteDescriptorSet *pDescriptorWrites,
                               uint32_t descriptorCopyCount,
                               const VkCopyDescriptorSet *pDescriptorCopies)
{
   for (uint32_t w = 0; w < descriptorWriteCount; w++) {
      const VkWriteDescriptorSet *wr = &pDescriptorWrites[w];
      VK_FROM_HANDLE(infinigpu_descriptor_set, set, wr->dstSet);
      if (!set || wr->descriptorCount == 0)
         continue;
      infinigpu_apply_descriptor_run(set, wr->descriptorType, wr->dstBinding, wr->dstArrayElement,
                                     wr->descriptorCount, wr->pImageInfo, wr->pBufferInfo);
   }

   /* Descriptor copies would move bindings between sets; unused by the apps we forward today. */
   (void)descriptorCopyCount;
   (void)pDescriptorCopies;
}

/* Core Vulkan 1.1.  zink's DEFAULT descriptor path: it bakes a set's writes into a template once and
 * replays them per draw via this call (leaving it NULL is the jump-to-0 SIGSEGV zink hits after the
 * layout-support check).  The common runtime already parsed the template into vk_descriptor_template_
 * entry records; we walk them and reuse the exact same per-descriptor capture as the plain-write path.
 * `pData` is the caller's blob — each entry element lives at pData + offset + i*stride and is a
 * VkDescriptorImageInfo, VkDescriptorBufferInfo, or VkBufferView per the entry's descriptor type. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_UpdateDescriptorSetWithTemplate(VkDevice _device, VkDescriptorSet descriptorSet,
                                          VkDescriptorUpdateTemplate descriptorUpdateTemplate,
                                          const void *pData)
{
   VK_FROM_HANDLE(infinigpu_descriptor_set, set, descriptorSet);
   VK_FROM_HANDLE(vk_descriptor_update_template, templ, descriptorUpdateTemplate);
   if (!set || !templ)
      return;

   for (uint32_t e = 0; e < templ->entry_count; e++) {
      const struct vk_descriptor_template_entry *entry = &templ->entries[e];
      if (entry->array_count == 0)
         continue;
      /* An entry's elements are NOT contiguous in `pData` the way a write's `pImageInfo` array is:
       * element `i` lives at `offset + i * stride`, the caller's own packing. So the run is walked
       * here and each element applied individually, rather than handed to
       * `infinigpu_apply_descriptor_run` as an array — but the spill rule is the same one, so the
       * binding/element bookkeeping mirrors it exactly. */
      uint32_t binding = entry->binding;
      uint32_t element = entry->array_element;
      for (uint32_t i = 0; i < entry->array_count; i++) {
         uint32_t size;
         while ((size = infinigpu_layout_array_size(set->layout, binding)) != 0 && element >= size) {
            binding++;
            element = 0;
         }
         const char *p = (const char *)pData + entry->offset + (size_t)i * entry->stride;
         infinigpu_apply_descriptor(set, entry->type, binding, element,
                                    (const VkDescriptorImageInfo *)p,
                                    (const VkDescriptorBufferInfo *)p);
         element++;
      }
   }
}
