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
 * counted) plus compact metadata for wire-supported bindings. Writes use it for
 * array spill boundaries and copies use it to recover their omitted descriptorType.
 * Samplers subclass the runtime `vk_sampler`, keeping only the filter/address mode
 * the wire needs. Pools + sets are driver-owned
 * (no vk_common backfill); a pool tracks its sets so reset/destroy frees them.
 */

#include "infinigpu_private.h"
#include "infinigpu_copy_bounds.h"
#include "infinigpu_forwarded.h" /* INFINIGPU_SAMPLER_BORDER_* presets */

#include "vk_alloc.h"
#include "vk_common_entrypoints.h" /* vk_common_CreateSamplerYcbcrConversion */
#include "vk_descriptor_update_template.h"
#include "vk_format.h"             /* vk_format_get_ycbcr_info */
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"

/* ------------------------------------------------------------ descriptor set layout */

/* Dense accounting index for every descriptor type this ICD can carry on the wire. Unsupported pool
 * types remain legal to declare but cannot be consumed by one of our supported set layouts. */
static int
infinigpu_descriptor_pool_type_index(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: return 0;
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: return 1;
   case VK_DESCRIPTOR_TYPE_SAMPLER: return 2;
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: return 3;
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: return 4;
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: return 5;
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: return 6;
   default: return -1;
   }
}

static uint64_t
infinigpu_u64_add_saturate(uint64_t a, uint64_t b)
{
   return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}

/* Descriptor indexing, push descriptors, and update-after-bind all require descriptor state whose
 * shape or lifetime can change after allocation/bind. The wire captures a fixed set snapshot, so
 * accept only ordinary layouts and all-zero binding metadata (some generic callers attach it even
 * when no indexing mode is requested). Preflight every fixed capture table here as well: support
 * queries and creation call this same predicate, and construction below may therefore fill without
 * truncation checks or partially initialized layout state. */
static bool
infinigpu_descriptor_layout_mode_supported(
   const VkDescriptorSetLayoutCreateInfo *info)
{
   if (info->flags != 0 || (info->bindingCount > 0 && !info->pBindings))
      return false;

   const VkDescriptorSetLayoutBindingFlagsCreateInfo *binding_flags =
      vk_find_struct_const(info->pNext,
                           DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
   if (binding_flags) {
      if (binding_flags->bindingCount != info->bindingCount ||
          (binding_flags->bindingCount > 0 && !binding_flags->pBindingFlags))
         return false;
      for (uint32_t i = 0; i < binding_flags->bindingCount; i++)
         if (binding_flags->pBindingFlags[i] != 0)
            return false;
   }

   uint64_t dynamic_bindings = 0;
   uint64_t dynamic_ubos = 0;
   uint64_t dynamic_ssbos = 0;
   uint64_t represented_bindings = 0;
   uint64_t immutable_samplers = 0;
   uint64_t texture_slots = 0;
   uint64_t ubo_slots = 0;
   uint64_t ssbo_slots = 0;
   for (uint32_t i = 0; i < info->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *binding = &info->pBindings[i];
      const uint64_t count = binding->descriptorCount;
      /* Updates and the forwarded workload implement exactly the seven types indexed above. Accepting
       * any other class would create a layout successfully and then silently drop every write to it. */
      if (infinigpu_descriptor_pool_type_index(binding->descriptorType) < 0)
         return false;
      /* Vulkan requires every declared binding to contain at least one descriptor. Silently omitting an
       * empty declaration would also let a second declaration reuse its binding number while lookup and
       * immutable-sampler metadata see only the nonempty one, so reject it before constructing metadata. */
      if (count == 0)
         return false;

      /* A binding number identifies exactly one declaration. Duplicate declarations would make layout
       * lookup choose whichever happened to be inserted first while pool accounting counted both, so
       * reject the ambiguous shape before either support reporting or object construction. */
      for (uint32_t prior = 0; prior < i; prior++) {
         if (info->pBindings[prior].binding == binding->binding)
            return false;
      }

      represented_bindings++;
      switch (binding->descriptorType) {
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         texture_slots = infinigpu_u64_add_saturate(texture_slots, count);
         if (binding->pImmutableSamplers &&
             binding->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
            immutable_samplers = infinigpu_u64_add_saturate(immutable_samplers, count);
         break;
      case VK_DESCRIPTOR_TYPE_SAMPLER: {
         /* A separate sampler at binding N shares the image capture keyed by N-1. Binding zero has no
          * representable image key, matching the update path's fail-closed behavior. */
         if (binding->binding == 0)
            return false;
         uint64_t shared_slots = 0;
         for (uint32_t image_i = 0; image_i < info->bindingCount; image_i++) {
            const VkDescriptorSetLayoutBinding *image = &info->pBindings[image_i];
            if (image->binding + 1u != binding->binding || image->binding == UINT32_MAX ||
                (image->descriptorType != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
                 image->descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER))
               continue;
            shared_slots = MIN2(count, (uint64_t)image->descriptorCount);
            break;
         }
         texture_slots = infinigpu_u64_add_saturate(texture_slots, count - shared_slots);
         if (binding->pImmutableSamplers)
            immutable_samplers = infinigpu_u64_add_saturate(immutable_samplers, count);
         break;
      }
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         dynamic_bindings++;
         dynamic_ubos = infinigpu_u64_add_saturate(dynamic_ubos, count);
         /* fall through */
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         /* UBO records are keyed by binding; descriptor arrays have no element field on the wire. */
         if (count != 1)
            return false;
         ubo_slots++;
         break;
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         dynamic_bindings++;
         dynamic_ssbos = infinigpu_u64_add_saturate(dynamic_ssbos, count);
         /* fall through */
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         /* The forwarded workload carries one storage-buffer record total. */
         if (count != 1)
            return false;
         ssbo_slots++;
         break;
      default:
         unreachable("wire-supported descriptor type");
      }
   }

   return dynamic_bindings <= INFINIGPU_MAX_SET_DYNAMIC &&
          dynamic_ubos <= INFINIGPU_MAX_SET_DYNAMIC_UBOS &&
          dynamic_ssbos <= INFINIGPU_MAX_SET_DYNAMIC_SSBOS &&
          represented_bindings <= INFINIGPU_MAX_SET_BINDINGS &&
          immutable_samplers <= INFINIGPU_MAX_SET_TEXTURES &&
          texture_slots <= INFINIGPU_MAX_SET_TEXTURES &&
          ubo_slots <= INFINIGPU_MAX_SET_UBOS && ssbo_slots <= 1;
}

static bool
infinigpu_descriptor_pool_mode_supported(const VkDescriptorPoolCreateInfo *info)
{
   return (info->flags & ~VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT) == 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateDescriptorSetLayout(VkDevice _device,
                                    const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                                    const VkAllocationCallbacks *pAllocator,
                                    VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   if (!pSetLayout)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   IGPU_TRACE("CreateDescriptorSetLayout: bindings=%u flags=0x%x",
              pCreateInfo->bindingCount, pCreateInfo->flags);
   *pSetLayout = VK_NULL_HANDLE;
   if (!infinigpu_descriptor_layout_mode_supported(pCreateInfo))
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   /* Ref-counted runtime object. Resource TYPES still come from the writes — the one thing that cannot
    * is the DYNAMIC binding order, because `pDynamicOffsets` is consumed per the layout's declaration
    * (ascending binding, then array element) whether or not those bindings were ever written. */
   struct infinigpu_descriptor_set_layout *l =
      vk_descriptor_set_layout_zalloc(&dev->vk, sizeof(*l));
   if (!l)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      const int type_index = infinigpu_descriptor_pool_type_index(b->descriptorType);
      if (type_index >= 0)
         l->pool_descriptors[type_index] =
            infinigpu_u64_add_saturate(l->pool_descriptors[type_index], b->descriptorCount);
   }

   /* Record the dynamic bindings, insertion-sorted ascending — `pBindings` is NOT required to be
    * ordered, and the offset-consumption order is defined in terms of the binding NUMBER. */
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      const bool ssbo = b->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
      if (!ssbo && b->descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)
         continue;
      if (b->descriptorCount == 0)
         continue;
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

   /* Record every wire-representable binding. A write needs the array boundary when it spills into the
    * next binding; a descriptor copy also needs the source type because VkCopyDescriptorSet omits it. */
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      switch (b->descriptorType) {
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         break;
      default:
         continue;
      }
      if (b->descriptorCount == 0)
         continue;
      uint32_t at = l->binding_count;
      while (at > 0 && l->bindings[at - 1].binding > b->binding) {
         l->bindings[at] = l->bindings[at - 1];
         at--;
      }
      uint32_t immutable_sampler_offset = UINT32_MAX;
      if ((b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
           b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) &&
          b->pImmutableSamplers) {
         immutable_sampler_offset = l->immutable_sampler_count;
         for (uint32_t element = 0; element < b->descriptorCount; element++)
            l->immutable_samplers[l->immutable_sampler_count++] =
               infinigpu_sampler_from_handle(b->pImmutableSamplers[element]);
      }
      l->bindings[at] = (struct infinigpu_layout_binding){
         .binding = b->binding,
         .count = b->descriptorCount,
         .type = b->descriptorType,
         .immutable_sampler_offset = immutable_sampler_offset,
      };
      l->binding_count++;
   }

   *pSetLayout = vk_descriptor_set_layout_to_handle(&l->vk);
   return VK_SUCCESS;
}

/* The supported binding metadata the layout declared, or NULL when the wire cannot represent it. */
static const struct infinigpu_layout_binding *
infinigpu_layout_binding(const struct infinigpu_descriptor_set_layout *l, uint32_t binding)
{
   if (!l)
      return NULL;
   for (uint32_t i = 0; i < l->binding_count; i++)
      if (l->bindings[i].binding == binding)
         return &l->bindings[i];
   return NULL;
}

/* Immutable samplers belong to the layout, not to update payloads. Return the layout-owned sampler for
 * one declared array element; NULL means this binding has mutable sampler state. */
static struct infinigpu_sampler *
infinigpu_layout_immutable_sampler(const struct infinigpu_descriptor_set_layout *layout,
                                    uint32_t binding, uint32_t element)
{
   const struct infinigpu_layout_binding *meta = infinigpu_layout_binding(layout, binding);
   if (!meta || element >= meta->count || meta->immutable_sampler_offset == UINT32_MAX ||
       meta->immutable_sampler_offset > layout->immutable_sampler_count ||
       element >= layout->immutable_sampler_count - meta->immutable_sampler_offset)
      return NULL;
   return layout->immutable_samplers[meta->immutable_sampler_offset + element];
}

/* Resolve one location while advancing a descriptor run. Crossing an array boundary is permitted only
 * through immediately consecutive declared bindings; a hole is not an implicit unbounded array. The
 * caller separately verifies that the run's initial array element belongs to its initial binding. */
static bool
infinigpu_descriptor_location(const struct infinigpu_descriptor_set_layout *layout,
                              uint32_t *binding, uint32_t *element)
{
   while (true) {
      const struct infinigpu_layout_binding *meta =
         infinigpu_layout_binding(layout, *binding);
      if (!meta)
         return false;
      if (*element < meta->count)
         return true;
      *element -= meta->count;
      if (*binding == UINT32_MAX)
         return false;
      (*binding)++;
   }
}

/* Validate a complete write/template run before touching captured state. Vulkan requires every binding
 * crossed by a descriptor run to have the same descriptor type; checking the whole run up front makes
 * malformed updates fail atomically instead of rewriting a valid prefix before encountering a hole or
 * a different descriptor class. */
static bool
infinigpu_descriptor_run_supported(const struct infinigpu_descriptor_set_layout *layout,
                                   VkDescriptorType type, uint32_t binding,
                                   uint32_t element, uint32_t count)
{
   if (count == 0)
      return true;
   const struct infinigpu_layout_binding *initial =
      infinigpu_layout_binding(layout, binding);
   if (infinigpu_descriptor_pool_type_index(type) < 0 || !initial ||
       element >= initial->count)
      return false;

   for (uint32_t i = 0; i < count; i++) {
      if (!infinigpu_descriptor_location(layout, &binding, &element))
         return false;
      const struct infinigpu_layout_binding *meta =
         infinigpu_layout_binding(layout, binding);
      if (!meta || meta->type != type)
         return false;
      if (element == UINT32_MAX)
         return i + 1u == count;
      element++;
   }
   return true;
}

static size_t
infinigpu_descriptor_payload_size(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      return sizeof(VkDescriptorImageInfo);
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return sizeof(VkDescriptorBufferInfo);
   default:
      return 0;
   }
}

/* Compare two declaration-time destination runs after each has been validated against the layout. */
static bool
infinigpu_descriptor_template_declarations_overlap(
   const struct infinigpu_descriptor_set_layout *layout,
   const VkDescriptorUpdateTemplateEntry *a,
   const VkDescriptorUpdateTemplateEntry *b)
{
   uint32_t a_binding = a->dstBinding;
   uint32_t a_element = a->dstArrayElement;
   for (uint32_t a_i = 0; a_i < a->descriptorCount; a_i++) {
      if (!infinigpu_descriptor_location(layout, &a_binding, &a_element))
         return true;

      uint32_t b_binding = b->dstBinding;
      uint32_t b_element = b->dstArrayElement;
      for (uint32_t b_i = 0; b_i < b->descriptorCount; b_i++) {
         if (!infinigpu_descriptor_location(layout, &b_binding, &b_element))
            return true;
         if (a_binding == b_binding && a_element == b_element)
            return true;
         b_element++;
      }
      a_element++;
   }
   return false;
}

/* The common Vulkan runtime accepts every template mode and merely stores its declarations. This
 * driver has no push-descriptor state and can only replay entries into its fixed captured set layout,
 * so reject incompatible or structurally unsafe templates before allocating a persistent object. */
VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateDescriptorUpdateTemplate(
   VkDevice _device, const VkDescriptorUpdateTemplateCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkDescriptorUpdateTemplate *pDescriptorUpdateTemplate)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   if (!pDescriptorUpdateTemplate)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   *pDescriptorUpdateTemplate = VK_NULL_HANDLE;
   if (pCreateInfo->descriptorUpdateEntryCount &&
       !pCreateInfo->pDescriptorUpdateEntries)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   /* Push-template creation ignores descriptorSetLayout, so do not even decode that field until the
    * supported ordinary-set mode has been established. */
   if (pCreateInfo->templateType != VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   VK_FROM_HANDLE(infinigpu_descriptor_set_layout, layout,
                  pCreateInfo->descriptorSetLayout);
   if (!layout)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   for (uint32_t i = 0; i < pCreateInfo->descriptorUpdateEntryCount; i++) {
      const VkDescriptorUpdateTemplateEntry *entry =
         &pCreateInfo->pDescriptorUpdateEntries[i];
      const size_t payload_size =
         infinigpu_descriptor_payload_size(entry->descriptorType);
      if (!infinigpu_descriptor_run_supported(layout, entry->descriptorType,
                                              entry->dstBinding,
                                              entry->dstArrayElement,
                                              entry->descriptorCount) ||
          !infinigpu_descriptor_template_entry_fits(
             entry->offset, entry->stride, entry->descriptorCount, payload_size))
         return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

      for (uint32_t prior = 0; prior < i; prior++) {
         if (infinigpu_descriptor_template_declarations_overlap(
                layout, &pCreateInfo->pDescriptorUpdateEntries[prior], entry))
            return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
      }
   }

   return vk_common_CreateDescriptorUpdateTemplate(
      _device, pCreateInfo, pAllocator, pDescriptorUpdateTemplate);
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

/* Core Vulkan 1.1. zink calls this unchecked when it builds a set layout for a shader's resources.
 * Keep the entrypoint present, but report only the fixed layouts CreateDescriptorSetLayout accepts. */
VKAPI_ATTR void VKAPI_CALL
infinigpu_GetDescriptorSetLayoutSupport(VkDevice _device,
                                        const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                                        VkDescriptorSetLayoutSupport *pSupport)
{
   VkDescriptorSetVariableDescriptorCountLayoutSupport *variable_count =
      vk_find_struct(pSupport->pNext,
                     DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT);
   if (variable_count)
      variable_count->maxVariableDescriptorCount = 0;
   pSupport->supported = infinigpu_descriptor_layout_mode_supported(pCreateInfo);
}

/* ------------------------------------------------------------ sampler */

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateSampler(VkDevice _device, const VkSamplerCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   if (!pSampler)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   *pSampler = VK_NULL_HANDLE;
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
   if (!pYcbcrConversion)
      return vk_error(dev, VK_ERROR_FORMAT_NOT_SUPPORTED);

   *pYcbcrConversion = VK_NULL_HANDLE;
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

static bool
infinigpu_descriptor_pool_capacities(
   const VkDescriptorPoolCreateInfo *info,
   uint64_t capacities[INFINIGPU_DESCRIPTOR_POOL_TYPE_COUNT])
{
   memset(capacities, 0,
          sizeof(uint64_t) * INFINIGPU_DESCRIPTOR_POOL_TYPE_COUNT);
   if (info->poolSizeCount > 0 && !info->pPoolSizes)
      return false;

   for (uint32_t i = 0; i < info->poolSizeCount; i++) {
      const VkDescriptorPoolSize *size = &info->pPoolSizes[i];
      const int type_index = infinigpu_descriptor_pool_type_index(size->type);
      if (type_index < 0 || size->descriptorCount == 0 ||
          size->descriptorCount > UINT64_MAX - capacities[type_index])
         return false;
      capacities[type_index] += size->descriptorCount;
   }
   return true;
}

static const VkAllocationCallbacks *
infinigpu_descriptor_pool_allocator(const struct infinigpu_descriptor_pool *pool)
{
   return pool->has_allocator ? &pool->allocator : NULL;
}

static void
infinigpu_free_set(struct infinigpu_device *dev, struct infinigpu_descriptor_set *set)
{
   struct infinigpu_descriptor_pool *pool = set->pool;
   list_del(&set->link);
   if (pool->allocated_sets > 0)
      pool->allocated_sets--;
   if (set->layout) {
      for (uint32_t type = 0; type < INFINIGPU_DESCRIPTOR_POOL_TYPE_COUNT; type++) {
         const uint64_t count = set->layout->pool_descriptors[type];
         pool->descriptor_used[type] =
            count <= pool->descriptor_used[type] ? pool->descriptor_used[type] - count : 0;
      }
      vk_descriptor_set_layout_unref(&dev->vk, &set->layout->vk);
   }
   vk_object_free(&dev->vk, infinigpu_descriptor_pool_allocator(pool), set);
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateDescriptorPool(VkDevice _device,
                               const VkDescriptorPoolCreateInfo *pCreateInfo,
                               const VkAllocationCallbacks *pAllocator,
                               VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   if (!pDescriptorPool)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   IGPU_TRACE("CreateDescriptorPool: maxSets=%u flags=0x%x", pCreateInfo->maxSets,
              pCreateInfo->flags);
   *pDescriptorPool = VK_NULL_HANDLE;
   uint64_t capacities[INFINIGPU_DESCRIPTOR_POOL_TYPE_COUNT];
   if (!infinigpu_descriptor_pool_mode_supported(pCreateInfo) ||
       !infinigpu_descriptor_pool_capacities(pCreateInfo, capacities))
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   struct infinigpu_descriptor_pool *pool =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pool), VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   list_inithead(&pool->sets);
   if (pAllocator) {
      pool->allocator = *pAllocator;
      pool->has_allocator = true;
   }
   pool->flags = pCreateInfo->flags;
   pool->max_sets = pCreateInfo->maxSets;
   memcpy(pool->descriptor_capacity, capacities, sizeof(capacities));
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

   /* The pool object and all of its child sets belong to the creation allocator. Copy callbacks to the
    * stack before freeing the pool because their stored value lives inside the object being released. */
   const bool has_allocator = pool->has_allocator;
   const VkAllocationCallbacks allocator = pool->allocator;
   (void)pAllocator;
   vk_object_free(&dev->vk, has_allocator ? &allocator : NULL, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_ResetDescriptorPool(VkDevice _device, VkDescriptorPool _pool,
                              VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_descriptor_pool, pool, _pool);

   if (flags != 0)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   list_for_each_entry_safe(struct infinigpu_descriptor_set, set, &pool->sets, link)
      infinigpu_free_set(dev, set);
   list_inithead(&pool->sets);
   pool->allocated_sets = 0;
   memset(pool->descriptor_used, 0, sizeof(pool->descriptor_used));
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_AllocateDescriptorSets(VkDevice _device,
                                 const VkDescriptorSetAllocateInfo *pAllocateInfo,
                                 VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_descriptor_pool, pool, pAllocateInfo->descriptorPool);

   const VkDescriptorSetVariableDescriptorCountAllocateInfo *variable_counts =
      vk_find_struct_const(pAllocateInfo->pNext,
                           DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO);
   if (variable_counts)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
   if (pAllocateInfo->descriptorSetCount > 0 &&
       (!pAllocateInfo->pSetLayouts || !pDescriptorSets))
      return vk_error(dev, VK_ERROR_OUT_OF_POOL_MEMORY);

   uint64_t required[INFINIGPU_DESCRIPTOR_POOL_TYPE_COUNT] = {0};
   if (pAllocateInfo->descriptorSetCount > pool->max_sets - pool->allocated_sets)
      return vk_error(dev, VK_ERROR_OUT_OF_POOL_MEMORY);
   for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      struct infinigpu_descriptor_set_layout *layout =
         infinigpu_descriptor_set_layout_from_handle(pAllocateInfo->pSetLayouts[i]);
      if (!layout)
         return vk_error(dev, VK_ERROR_OUT_OF_POOL_MEMORY);
      for (uint32_t type = 0; type < INFINIGPU_DESCRIPTOR_POOL_TYPE_COUNT; type++) {
         if (layout->pool_descriptors[type] > UINT64_MAX - required[type])
            return vk_error(dev, VK_ERROR_OUT_OF_POOL_MEMORY);
         required[type] += layout->pool_descriptors[type];
      }
   }
   for (uint32_t type = 0; type < INFINIGPU_DESCRIPTOR_POOL_TYPE_COUNT; type++) {
      if (required[type] > pool->descriptor_capacity[type] - pool->descriptor_used[type])
         return vk_error(dev, VK_ERROR_OUT_OF_POOL_MEMORY);
   }

   /* Keep the output deterministic on every failure path. More importantly, this makes the handles
    * themselves a transaction log: only entries installed by this call can participate in rollback. */
   for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; i++)
      pDescriptorSets[i] = VK_NULL_HANDLE;

   uint32_t i;
   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      struct infinigpu_descriptor_set *set =
         vk_object_zalloc(&dev->vk, infinigpu_descriptor_pool_allocator(pool), sizeof(*set),
                          VK_OBJECT_TYPE_DESCRIPTOR_SET);
      if (!set) {
         /* `infinigpu_free_set` reverses the list insertion, layout reference, maxSets charge, and every
          * per-type descriptor charge. Walk only the successfully installed prefix so a failed batch is
          * indistinguishable from one that was never attempted. */
         for (uint32_t j = 0; j < i; j++) {
            VK_FROM_HANDLE(infinigpu_descriptor_set, s, pDescriptorSets[j]);
            infinigpu_free_set(dev, s);
            pDescriptorSets[j] = VK_NULL_HANDLE;
         }
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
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
      pool->allocated_sets++;
      for (uint32_t type = 0; type < INFINIGPU_DESCRIPTOR_POOL_TYPE_COUNT; type++)
         pool->descriptor_used[type] += set->layout->pool_descriptors[type];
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
   VK_FROM_HANDLE(infinigpu_descriptor_pool, pool, _pool);
   if (!(pool->flags & VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT))
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
   if (descriptorSetCount > 0 && !pDescriptorSets)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   /* Validate the complete batch before unlinking anything: a foreign, null, or repeated set must not
    * partially free an earlier entry and corrupt either pool's accounting. */
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      VK_FROM_HANDLE(infinigpu_descriptor_set, set, pDescriptorSets[i]);
      if (!set || set->pool != pool)
         return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
      for (uint32_t j = 0; j < i; j++) {
         if (pDescriptorSets[j] == pDescriptorSets[i])
            return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
      }
   }

   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      VK_FROM_HANDLE(infinigpu_descriptor_set, set, pDescriptorSets[i]);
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
infinigpu_find_tex_slot(struct infinigpu_descriptor_set *set, uint32_t binding, uint32_t element)
{
   for (uint32_t i = 0; i < set->texture_count; i++)
      if (set->textures[i].binding == binding && set->textures[i].element == element)
         return &set->textures[i];
   return NULL;
}

static struct infinigpu_desc_texture *
infinigpu_tex_slot(struct infinigpu_descriptor_set *set, uint32_t binding, uint32_t element)
{
   struct infinigpu_desc_texture *existing =
      infinigpu_find_tex_slot(set, binding, element);
   if (existing)
      return existing;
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
infinigpu_find_ubo_slot(struct infinigpu_descriptor_set *set, uint32_t binding)
{
   for (uint32_t i = 0; i < set->ubo_count; i++)
      if (set->ubos[i].binding == binding)
         return &set->ubos[i];
   return NULL;
}

static struct infinigpu_desc_ubo *
infinigpu_ubo_slot(struct infinigpu_descriptor_set *set, uint32_t binding)
{
   struct infinigpu_desc_ubo *existing = infinigpu_find_ubo_slot(set, binding);
   if (existing)
      return existing;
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
 * Returns false when the descriptor is unbound, empty, or escapes either its logical VkBuffer or the
 * actual allocation/mapping. Callers clear an existing matching slot before resolving a replacement,
 * so failure cannot silently keep forwarding bytes captured by an older descriptor write. */
static bool
infinigpu_resolve_desc_buffer(const VkDescriptorBufferInfo *buf, const uint8_t **base_out,
                              uint32_t *avail_out, uint32_t *range_out)
{
   *base_out = NULL;
   *avail_out = 0;
   *range_out = 0;
   const struct infinigpu_buffer *b = infinigpu_buffer_from_handle(buf->buffer);
   if (!b || !b->mem || !b->map || !b->mem->map)
      return false;

   uint64_t avail = 0;
   uint64_t range = 0;
   if (!infinigpu_descriptor_buffer_range_fits(
          b->total_size, b->mem->vk.size, b->mem->map_size, b->offset,
          buf->offset, buf->range, buf->range == VK_WHOLE_SIZE, &avail, &range) ||
       range > UINT32_MAX)
      return false;

   /* b->map already includes the BindBufferMemory bind offset, so add ONLY the write's offset —
    * never double-count. The predicate above proved that complete range is inside both mappings. */
   *base_out = (const uint8_t *)b->map + buf->offset;
   *avail_out = avail > UINT32_MAX ? UINT32_MAX : (uint32_t)avail;
   *range_out = buf->range == VK_WHOLE_SIZE ? 0u : (uint32_t)range;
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
      struct infinigpu_image_view *image =
         img && img->imageView ? infinigpu_image_view_from_handle(img->imageView) : NULL;
      struct infinigpu_sampler *sampler =
         img && img->sampler ? infinigpu_sampler_from_handle(img->sampler) : NULL;
      struct infinigpu_sampler *immutable =
         infinigpu_layout_immutable_sampler(set->layout, dstBinding, element);
      sampler = infinigpu_descriptor_sampler_capture_rewrite(sampler, immutable);
      struct infinigpu_desc_texture *t =
         infinigpu_find_tex_slot(set, dstBinding, element);
      if (!t && (image || sampler))
         t = infinigpu_tex_slot(set, dstBinding, element);
      if (t) {
         t->image = infinigpu_descriptor_image_capture_rewrite(t->image, image, true);
         t->sampler = infinigpu_descriptor_image_capture_rewrite(t->sampler, sampler, true);
      }
      break;
   }
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: {
      struct infinigpu_image_view *image =
         img && img->imageView ? infinigpu_image_view_from_handle(img->imageView) : NULL;
      struct infinigpu_desc_texture *t =
         infinigpu_find_tex_slot(set, dstBinding, element);
      if (!t && image)
         t = infinigpu_tex_slot(set, dstBinding, element);
      if (t) {
         t->image = infinigpu_descriptor_image_capture_rewrite(t->image, image, true);
         /* A separate immutable sampler at the next binding supplies this sampled image's sampler
          * without ever appearing in a VkWriteDescriptorSet payload. */
         if (dstBinding != UINT32_MAX) {
            struct infinigpu_sampler *immutable =
               infinigpu_layout_immutable_sampler(set->layout, dstBinding + 1u, element);
            if (immutable)
               t->sampler = immutable;
         }
      }
      break;
   }
   case VK_DESCRIPTOR_TYPE_SAMPLER: {
      /* A separate sampler pairs with the image one binding lower (host layout: image@b, sampler@b+1). */
      if (dstBinding == 0)
         break;
      struct infinigpu_sampler *sampler =
         img && img->sampler ? infinigpu_sampler_from_handle(img->sampler) : NULL;
      struct infinigpu_sampler *immutable =
         infinigpu_layout_immutable_sampler(set->layout, dstBinding, element);
      sampler = infinigpu_descriptor_sampler_capture_rewrite(sampler, immutable);
      struct infinigpu_desc_texture *t =
         infinigpu_find_tex_slot(set, dstBinding - 1, element);
      if (!t && sampler)
         t = infinigpu_tex_slot(set, dstBinding - 1, element);
      if (t)
         t->sampler = infinigpu_descriptor_image_capture_rewrite(t->sampler, sampler, true);
      break;
   }
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: {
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
       * CmdBindDescriptorSets adds the per-bind offset on top (see infinigpu_desc_ubo::dynamic).
       *
       * Clear an existing slot before resolving its replacement. Invalid application input is not
       * forwardable, but retaining the prior bytes would turn that bad write into a stale valid UBO.
       * Do not allocate a slot for an invalid first write: that would consume the wire's binding cap. */
      struct infinigpu_desc_ubo *u = NULL;
      for (uint32_t i = 0; i < set->ubo_count; i++) {
         if (set->ubos[i].binding == dstBinding) {
            u = &set->ubos[i];
            infinigpu_descriptor_capture_clear(&u->base, &u->avail, &u->range,
                                               &u->dynamic);
            break;
         }
      }
      const uint8_t *base;
      uint32_t avail, range;
      if (!buf || !buf->buffer ||
          !infinigpu_resolve_desc_buffer(buf, &base, &avail, &range))
         break;
      if (!u)
         u = infinigpu_ubo_slot(set, dstBinding);
      if (u) {
         u->base = base;
         u->avail = avail;
         u->range = range;
         u->dynamic = type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
      }
      break;
   }
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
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
      /* Preserve first-binding-wins for a different binding, but clear a matching binding before
       * resolving its replacement so an invalid rewrite cannot leave the old SSBO active. */
      if (set->ssbo_base && set->ssbo_binding != dstBinding) {
         IGPU_UNIMPLEMENTED_ONCE("more than one STORAGE_BUFFER in a descriptor set",
                                 "the shader reads the first one bound; the rest are ignored");
         break;
      }
      if (set->ssbo_binding == dstBinding)
         infinigpu_descriptor_capture_clear(&set->ssbo_base, &set->ssbo_avail,
                                            &set->ssbo_range, &set->ssbo_dynamic);
      const uint8_t *base;
      uint32_t avail, range;
      if (!buf || !buf->buffer ||
          !infinigpu_resolve_desc_buffer(buf, &base, &avail, &range))
         break;
      set->ssbo_base = base;
      set->ssbo_avail = avail;
      set->ssbo_range = range;
      set->ssbo_binding = dstBinding;
      set->ssbo_dynamic = type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
      break;
   }
   default:
      /* Types the forwarded wire has no record for: STORAGE_IMAGE, the texel buffers,
       * INPUT_ATTACHMENT. The shader will read whatever the binding held before — announce it rather
       * than let it pass. */
      infinigpu_report_unsupported_descriptor(type);
      break;
   }
}

/* Vulkan forbids overlapping source and destination ranges when a copy stays in one set. Detect
 * overlap by logical (binding, array element), rather than binding-number arithmetic: a legal run may
 * cross adjacent bindings whose descriptor counts differ. Both runs have already been preflighted, so
 * every location walk below must succeed and their bounded layout capacities keep this comparison tiny. */
static bool
infinigpu_descriptor_runs_overlap(const struct infinigpu_descriptor_set_layout *layout,
                                  uint32_t src_binding, uint32_t src_element,
                                  uint32_t dst_binding, uint32_t dst_element,
                                  uint32_t count)
{
   for (uint32_t src_i = 0; src_i < count; src_i++) {
      if (!infinigpu_descriptor_location(layout, &src_binding, &src_element))
         return true;

      uint32_t candidate_binding = dst_binding;
      uint32_t candidate_element = dst_element;
      for (uint32_t dst_i = 0; dst_i < count; dst_i++) {
         if (!infinigpu_descriptor_location(layout, &candidate_binding, &candidate_element))
            return true;
         if (src_binding == candidate_binding && src_element == candidate_element)
            return true;
         candidate_element++;
      }
      src_element++;
   }
   return false;
}

static bool
infinigpu_descriptor_write_payload_present(VkDescriptorType type, uint32_t count,
                                            const VkDescriptorImageInfo *img,
                                            const VkDescriptorBufferInfo *buf)
{
   if (count == 0)
      return true;

   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      return img != NULL;
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return buf != NULL;
   default:
      return false;
   }
}

/* Apply ONE already-validated write run starting at (`dstBinding`, `dstArrayElement`). Vulkan permits
 * a run to continue through consecutive bindings, but only when every crossed binding has the same
 * descriptor type. `pImageInfo` and `pBufferInfo` are arrays of `count`; only the one matching `type`
 * is dereferenced. */
static void
infinigpu_apply_descriptor_run(struct infinigpu_descriptor_set *set, VkDescriptorType type,
                               uint32_t dstBinding, uint32_t dstArrayElement, uint32_t count,
                               const VkDescriptorImageInfo *img,
                               const VkDescriptorBufferInfo *buf)
{
   if (!infinigpu_descriptor_run_supported(set->layout, type, dstBinding,
                                           dstArrayElement, count))
      return;

   uint32_t binding = dstBinding;
   uint32_t element = dstArrayElement;
   for (uint32_t i = 0; i < count; i++) {
      if (!infinigpu_descriptor_location(set->layout, &binding, &element))
         return;
      infinigpu_apply_descriptor(set, type, binding, element, img ? &img[i] : NULL,
                                 buf ? &buf[i] : NULL);
      if (element == UINT32_MAX)
         return;
      element++;
   }
}

/* Copy one already-resolved capture. No VkBuffer/VkImageView handle is dereferenced here: descriptor
 * copies remain valid after the source write's resource handle was destroyed, just like ordinary set
 * use. A missing source capture is a null descriptor and therefore clears the destination component. */
static void
infinigpu_copy_descriptor(struct infinigpu_descriptor_set *dst,
                          uint32_t dst_binding, uint32_t dst_element,
                          struct infinigpu_descriptor_set *src,
                          uint32_t src_binding, uint32_t src_element,
                          VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_SAMPLER: {
      if (type == VK_DESCRIPTOR_TYPE_SAMPLER && (src_binding == 0 || dst_binding == 0))
         return;
      const uint32_t src_key = type == VK_DESCRIPTOR_TYPE_SAMPLER ? src_binding - 1u : src_binding;
      const uint32_t dst_key = type == VK_DESCRIPTOR_TYPE_SAMPLER ? dst_binding - 1u : dst_binding;
      struct infinigpu_desc_texture *src_tex =
         infinigpu_find_tex_slot(src, src_key, src_element);
      struct infinigpu_sampler *immutable =
         type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ?
            infinigpu_layout_immutable_sampler(dst->layout, dst_binding, dst_element) : NULL;
      struct infinigpu_desc_texture *dst_tex =
         infinigpu_find_tex_slot(dst, dst_key, dst_element);
      if (!dst_tex && (src_tex || immutable))
         dst_tex = infinigpu_tex_slot(dst, dst_key, dst_element);
      if (!dst_tex)
         return;
      if (type != VK_DESCRIPTOR_TYPE_SAMPLER)
         dst_tex->image = src_tex ? src_tex->image : NULL;
      if (type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
         dst_tex->sampler = infinigpu_descriptor_sampler_capture_rewrite(
            src_tex ? src_tex->sampler : NULL, immutable);
      else if (dst_binding != UINT32_MAX) {
         /* Copying a separate sampled image does not copy its adjacent sampler binding, but an immutable
          * sampler there is layout state and therefore already applies to the destination image. */
         immutable = infinigpu_layout_immutable_sampler(
            dst->layout, dst_binding + 1u, dst_element);
         if (immutable)
            dst_tex->sampler = immutable;
      }
      break;
   }
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: {
      if (src_element != 0 || dst_element != 0) {
         IGPU_UNIMPLEMENTED_ONCE("an ARRAY of uniform buffers in a descriptor copy",
                                 "every element after the first is dropped");
         return;
      }
      const struct infinigpu_desc_ubo *src_ubo =
         infinigpu_find_ubo_slot(src, src_binding);
      const uint8_t *src_base = src_ubo ? src_ubo->base : NULL;
      const uint32_t src_avail = src_ubo ? src_ubo->avail : 0;
      const uint32_t src_range = src_ubo ? src_ubo->range : 0;
      const bool src_dynamic = src_ubo && src_ubo->dynamic;
      struct infinigpu_desc_ubo *dst_ubo = infinigpu_find_ubo_slot(dst, dst_binding);
      if (!dst_ubo && src_base)
         dst_ubo = infinigpu_ubo_slot(dst, dst_binding);
      if (dst_ubo)
         infinigpu_descriptor_capture_copy(&dst_ubo->base, &dst_ubo->avail,
                                           &dst_ubo->range, &dst_ubo->dynamic,
                                           src_base, src_avail, src_range, src_dynamic);
      break;
   }
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      if (src_element != 0 || dst_element != 0) {
         IGPU_UNIMPLEMENTED_ONCE("an ARRAY of storage buffers in a descriptor copy",
                                 "every element after the first is dropped");
         return;
      }
      if (dst->ssbo_base && dst->ssbo_binding != dst_binding) {
         IGPU_UNIMPLEMENTED_ONCE("more than one STORAGE_BUFFER in a descriptor set",
                                 "the shader reads the first one bound; the rest are ignored");
         return;
      }
      const bool has_source = src->ssbo_base && src->ssbo_binding == src_binding;
      const uint8_t *src_base = has_source ? src->ssbo_base : NULL;
      const uint32_t src_avail = has_source ? src->ssbo_avail : 0;
      const uint32_t src_range = has_source ? src->ssbo_range : 0;
      const bool src_dynamic = has_source && src->ssbo_dynamic;
      if (dst->ssbo_binding == dst_binding || has_source) {
         infinigpu_descriptor_capture_copy(&dst->ssbo_base, &dst->ssbo_avail,
                                           &dst->ssbo_range, &dst->ssbo_dynamic,
                                           src_base, src_avail, src_range, src_dynamic);
         if (has_source)
            dst->ssbo_binding = dst_binding;
      }
      break;
   default:
      infinigpu_report_unsupported_descriptor(type);
      break;
   }
}

static void
infinigpu_apply_descriptor_copy(const VkCopyDescriptorSet *copy)
{
   VK_FROM_HANDLE(infinigpu_descriptor_set, src, copy->srcSet);
   VK_FROM_HANDLE(infinigpu_descriptor_set, dst, copy->dstSet);
   if (!src || !dst || copy->descriptorCount == 0)
      return;

   /* A copy is one update operation, not a sequence of independently committed elements. Resolve its
    * declared type from the source start and preflight BOTH complete runs before touching the
    * destination. This rejects an out-of-range starting element, a binding hole, or a type transition
    * on either side without leaving a copied prefix installed. */
   const struct infinigpu_layout_binding *initial =
      infinigpu_layout_binding(src->layout, copy->srcBinding);
   if (!initial ||
       !infinigpu_descriptor_run_supported(src->layout, initial->type, copy->srcBinding,
                                           copy->srcArrayElement, copy->descriptorCount) ||
       !infinigpu_descriptor_run_supported(dst->layout, initial->type, copy->dstBinding,
                                           copy->dstArrayElement, copy->descriptorCount) ||
       (src == dst &&
        infinigpu_descriptor_runs_overlap(src->layout, copy->srcBinding,
                                          copy->srcArrayElement, copy->dstBinding,
                                          copy->dstArrayElement, copy->descriptorCount)))
      return;

   uint32_t src_binding = copy->srcBinding;
   uint32_t src_element = copy->srcArrayElement;
   uint32_t dst_binding = copy->dstBinding;
   uint32_t dst_element = copy->dstArrayElement;
   for (uint32_t i = 0; i < copy->descriptorCount; i++) {
      if (!infinigpu_descriptor_location(src->layout, &src_binding, &src_element) ||
          !infinigpu_descriptor_location(dst->layout, &dst_binding, &dst_element))
         return;
      infinigpu_copy_descriptor(dst, dst_binding, dst_element, src, src_binding, src_element,
                                initial->type);
      if (src_element == UINT32_MAX || dst_element == UINT32_MAX)
         return;
      src_element++;
      dst_element++;
   }
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_UpdateDescriptorSets(VkDevice _device, uint32_t descriptorWriteCount,
                               const VkWriteDescriptorSet *pDescriptorWrites,
                               uint32_t descriptorCopyCount,
                               const VkCopyDescriptorSet *pDescriptorCopies)
{
   if ((descriptorWriteCount > 0 && !pDescriptorWrites) ||
       (descriptorCopyCount > 0 && !pDescriptorCopies))
      return;

   /* The write array is one API call. Preflight every nonempty run and its type-specific payload before
    * installing any capture, so a malformed later write cannot leave an earlier prefix committed. */
   for (uint32_t w = 0; w < descriptorWriteCount; w++) {
      const VkWriteDescriptorSet *wr = &pDescriptorWrites[w];
      VK_FROM_HANDLE(infinigpu_descriptor_set, set, wr->dstSet);
      if (!set || wr->descriptorCount == 0)
         continue;
      if (!infinigpu_descriptor_run_supported(set->layout, wr->descriptorType, wr->dstBinding,
                                              wr->dstArrayElement, wr->descriptorCount) ||
          !infinigpu_descriptor_write_payload_present(wr->descriptorType, wr->descriptorCount,
                                                      wr->pImageInfo, wr->pBufferInfo))
         return;
   }

   for (uint32_t w = 0; w < descriptorWriteCount; w++) {
      const VkWriteDescriptorSet *wr = &pDescriptorWrites[w];
      VK_FROM_HANDLE(infinigpu_descriptor_set, set, wr->dstSet);
      if (!set || wr->descriptorCount == 0)
         continue;
      infinigpu_apply_descriptor_run(set, wr->descriptorType, wr->dstBinding, wr->dstArrayElement,
                                     wr->descriptorCount, wr->pImageInfo, wr->pBufferInfo);
   }

   for (uint32_t c = 0; c < descriptorCopyCount; c++)
      infinigpu_apply_descriptor_copy(&pDescriptorCopies[c]);
}

/* Updating one descriptor slot through multiple entries has no useful ordering guarantee for our
 * captured snapshot. Compare logical locations after each run has been validated and reject the whole
 * template before mutation when two entries alias the same destination. */
static bool
infinigpu_descriptor_template_entries_overlap(
   const struct infinigpu_descriptor_set_layout *layout,
   const struct vk_descriptor_template_entry *a,
   const struct vk_descriptor_template_entry *b)
{
   uint32_t a_binding = a->binding;
   uint32_t a_element = a->array_element;
   for (uint32_t a_i = 0; a_i < a->array_count; a_i++) {
      if (!infinigpu_descriptor_location(layout, &a_binding, &a_element))
         return true;

      uint32_t b_binding = b->binding;
      uint32_t b_element = b->array_element;
      for (uint32_t b_i = 0; b_i < b->array_count; b_i++) {
         if (!infinigpu_descriptor_location(layout, &b_binding, &b_element))
            return true;
         if (a_binding == b_binding && a_element == b_element)
            return true;
         b_element++;
      }
      a_element++;
   }
   return false;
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
   if (!set || !templ || (templ->entry_count != 0 && !pData))
      return;

   /* A template is one update operation. Validate all entries first so a malformed later entry cannot
    * leave captures from an earlier entry installed. The common template object records payload types,
    * but those are caller declarations and must still match this destination set's actual layout. */
   for (uint32_t e = 0; e < templ->entry_count; e++) {
      const struct vk_descriptor_template_entry *entry = &templ->entries[e];
      const size_t payload_size = infinigpu_descriptor_payload_size(entry->type);
      if (!infinigpu_descriptor_run_supported(set->layout, entry->type, entry->binding,
                                              entry->array_element, entry->array_count) ||
          !infinigpu_descriptor_template_entry_fits(entry->offset, entry->stride,
                                                     entry->array_count, payload_size))
         return;
      if (entry->array_count != 0) {
         const size_t last_offset = entry->offset +
                                    (size_t)(entry->array_count - 1u) * entry->stride;
         const size_t last_byte = last_offset + payload_size - 1u;
         if (last_byte > UINTPTR_MAX || !pData ||
             (uintptr_t)pData > UINTPTR_MAX - last_byte)
            return;
      }
      for (uint32_t prior = 0; prior < e; prior++) {
         if (infinigpu_descriptor_template_entries_overlap(
                set->layout, &templ->entries[prior], entry))
            return;
      }
   }

   for (uint32_t e = 0; e < templ->entry_count; e++) {
      const struct vk_descriptor_template_entry *entry = &templ->entries[e];
      if (entry->array_count == 0)
         continue;
      /* An entry's elements are NOT contiguous in `pData` the way a write's `pImageInfo` array is:
       * element `i` lives at `offset + i * stride`, the caller's own packing. Walk the prevalidated run
       * here and apply each element individually. */
      uint32_t binding = entry->binding;
      uint32_t element = entry->array_element;
      for (uint32_t i = 0; i < entry->array_count; i++) {
         if (!infinigpu_descriptor_location(set->layout, &binding, &element))
            return;
         const char *p = (const char *)pData + entry->offset + (size_t)i * entry->stride;
         infinigpu_apply_descriptor(set, entry->type, binding, element,
                                    (const VkDescriptorImageInfo *)p,
                                    (const VkDescriptorBufferInfo *)p);
         element++;
      }
   }
}
