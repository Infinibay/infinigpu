/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * VkShaderModule + VkPipeline (+ a dummy VkPipelineCache). The driver NEVER
 * compiles SPIR-V — it captures each stage's SPIR-V, entry point and the draw
 * topology and forwards them at submit. These entrypoints are hand-written
 * because the lite runtime does not backfill them (their vk_common versions live
 * in the full runtime, which would drag in the whole nir/vtn toolchain).
 * Cribbed from lavapipe (lvp_pipeline.c) + vk_pipeline.c's SPIR-V extraction.
 */

#include "infinigpu_private.h"
#include "infinigpu_forwarded.h"

#include <string.h>

#include "vk_alloc.h"
#include "vk_format.h"   /* vk_format_get_blocksize — the attribute's true byte size */
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"

/* Map a VkFormat used for a vertex attribute to the wire `vk_vformat`.
 *
 * The old note here called an unmapped format a "won't crash, may misread — rare in practice" case.
 * All three were wrong. It is not rare: Firefox's WebRender uses R32_SINT instance attributes, and
 * every GL app that feeds `GL_SHORT` / `GL_INT` / `GL_HALF_FLOAT` arrays lands here. It does not just
 * misread: the substitute is RGBA32F, whose numeric type does not match an integer shader input, so
 * the values arrive as garbage. And it did crash the device, indirectly — attribute SIZE used to be
 * derived from this tag, so a 4-byte attribute counted as 16, a buffer holding four instances looked
 * like it held three, and the fail-closed stream check refused the draw. Size no longer comes from
 * here (infinigpu_vertex_attr::size holds the VkFormat's own), and ABI 0.26 covers the families that
 * were missing, so the fallback below is now genuinely a last resort — and it says so out loud. */
static uint32_t
infinigpu_map_vformat(VkFormat f)
{
   switch (f) {
   case VK_FORMAT_R32_SFLOAT:          return INFINIGPU_VFORMAT_R32_SFLOAT;
   case VK_FORMAT_R32G32_SFLOAT:       return INFINIGPU_VFORMAT_R32G32_SFLOAT;
   case VK_FORMAT_R32G32B32_SFLOAT:    return INFINIGPU_VFORMAT_R32G32B32_SFLOAT;
   case VK_FORMAT_R32G32B32A32_SFLOAT: return INFINIGPU_VFORMAT_R32G32B32A32_SFLOAT;
   case VK_FORMAT_R8G8B8A8_UNORM:      return INFINIGPU_VFORMAT_R8G8B8A8_UNORM;
   case VK_FORMAT_R32_UINT:            return INFINIGPU_VFORMAT_R32_UINT;
   /* ABI 0.26 — the integer and 16-bit families. */
   case VK_FORMAT_R32_SINT:                 return INFINIGPU_VFORMAT_R32_SINT;
   case VK_FORMAT_R32G32_UINT:              return INFINIGPU_VFORMAT_R32G32_UINT;
   case VK_FORMAT_R32G32_SINT:              return INFINIGPU_VFORMAT_R32G32_SINT;
   case VK_FORMAT_R32G32B32_UINT:           return INFINIGPU_VFORMAT_R32G32B32_UINT;
   case VK_FORMAT_R32G32B32_SINT:           return INFINIGPU_VFORMAT_R32G32B32_SINT;
   case VK_FORMAT_R32G32B32A32_UINT:        return INFINIGPU_VFORMAT_R32G32B32A32_UINT;
   case VK_FORMAT_R32G32B32A32_SINT:        return INFINIGPU_VFORMAT_R32G32B32A32_SINT;
   case VK_FORMAT_R16G16_SFLOAT:            return INFINIGPU_VFORMAT_R16G16_SFLOAT;
   case VK_FORMAT_R16G16B16A16_SFLOAT:      return INFINIGPU_VFORMAT_R16G16B16A16_SFLOAT;
   case VK_FORMAT_R16G16_SINT:              return INFINIGPU_VFORMAT_R16G16_SINT;
   case VK_FORMAT_R16G16B16A16_SINT:        return INFINIGPU_VFORMAT_R16G16B16A16_SINT;
   case VK_FORMAT_R16G16_UINT:              return INFINIGPU_VFORMAT_R16G16_UINT;
   case VK_FORMAT_R16G16B16A16_UINT:        return INFINIGPU_VFORMAT_R16G16B16A16_UINT;
   case VK_FORMAT_R16G16_UNORM:             return INFINIGPU_VFORMAT_R16G16_UNORM;
   case VK_FORMAT_R16G16B16A16_UNORM:       return INFINIGPU_VFORMAT_R16G16B16A16_UNORM;
   case VK_FORMAT_R16G16_SNORM:             return INFINIGPU_VFORMAT_R16G16_SNORM;
   case VK_FORMAT_R16G16B16A16_SNORM:       return INFINIGPU_VFORMAT_R16G16B16A16_SNORM;
   case VK_FORMAT_R8G8B8A8_SNORM:           return INFINIGPU_VFORMAT_R8G8B8A8_SNORM;
   case VK_FORMAT_R8G8B8A8_UINT:            return INFINIGPU_VFORMAT_R8G8B8A8_UINT;
   case VK_FORMAT_R8G8B8A8_SINT:            return INFINIGPU_VFORMAT_R8G8B8A8_SINT;
   case VK_FORMAT_B8G8R8A8_UNORM:           return INFINIGPU_VFORMAT_B8G8R8A8_UNORM;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return INFINIGPU_VFORMAT_A2B10G10R10_UNORM_PACK32;
   default:
      /* Name the format instead of substituting in silence. The substitution is not the harmless
       * "may misread" the comment above claimed: RGBA32F is 16 bytes, so a 4-byte attribute mapped
       * here is also SIZED as 16 everywhere downstream — and the vertex-stream capacity check then
       * computes that a buffer holding 4 instances holds 3, refuses the draw, and loses the device.
       * That is how Firefox's WebGL went black on a driver that renders correctly. */
      IGPU_TRACE("vertex attribute format %d is not on the wire — forwarding it as RGBA32F, which "
                 "also mis-sizes it as 16 bytes", (int)f);
      return INFINIGPU_VFORMAT_R32G32B32A32_SFLOAT;
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateShaderModule(VkDevice _device,
                             const VkShaderModuleCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *pAllocator,
                             VkShaderModule *pShaderModule)
{
   VK_FROM_HANDLE(vk_device, device, _device);
   /* Reuse the runtime's struct vk_shader_module; store the SPIR-V, never a nir. */
   struct vk_shader_module *m =
      vk_object_alloc(device, pAllocator, sizeof(*m) + pCreateInfo->codeSize,
                      VK_OBJECT_TYPE_SHADER_MODULE);
   if (!m)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   m->nir = NULL;
   m->size = pCreateInfo->codeSize;
   memcpy(m->data, pCreateInfo->pCode, pCreateInfo->codeSize);

   *pShaderModule = vk_shader_module_to_handle(m);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroyShaderModule(VkDevice _device, VkShaderModule _module,
                              const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(vk_device, device, _device);
   VK_FROM_HANDLE(vk_shader_module, m, _module);

   if (!m)
      return;
   vk_object_free(device, pAllocator, m);
}

/* ---- SPIR-V descriptor reflection ------------------------------------------------------------
 *
 * Collect every `(set, binding)` a module declares a descriptor at. See
 * `infinigpu_pipeline::decl_descs` for WHY the gather needs this — in short, reading a bound slot
 * this shader never declared means dereferencing memory Vulkan never promised was alive, and that
 * crashed a live desktop twice.
 *
 * The parse is the minimum that answers the question and nothing more: SPIR-V's decoration section
 * is a flat list, so one linear pass over the instruction stream collects `OpDecorate <id>
 * DescriptorSet n` and `OpDecorate <id> Binding n`, and an id carrying BOTH is a descriptor. No type
 * or storage-class analysis is needed — those two decorations are legal together on nothing else.
 *
 * Returns false if the stream is not walkable (bad magic, truncated, a zero-length instruction that
 * would spin forever) or if the id table overflows. The caller then keeps the unfiltered gather
 * rather than silently forwarding a shader's descriptors minus the ones that did not fit.
 */
#define IGPU_SPV_MAGIC          0x07230203u
#define IGPU_SPV_OP_DECORATE    71u
#define IGPU_SPV_DEC_BINDING    33u
#define IGPU_SPV_DEC_DESC_SET   34u
/* Ids seen carrying a descriptor decoration, while the two halves are still being matched up. */
#define IGPU_SPV_MAX_IDS        (INFINIGPU_MAX_DECL_DESCS * 2u)

struct infinigpu_spv_slot {
   uint32_t id;
   uint32_t set;
   uint32_t binding;
   bool has_set;
   bool has_binding;
};

static struct infinigpu_spv_slot *
infinigpu_spv_slot_for(struct infinigpu_spv_slot *slots, uint32_t *count, uint32_t id)
{
   for (uint32_t i = 0; i < *count; i++)
      if (slots[i].id == id)
         return &slots[i];
   if (*count >= IGPU_SPV_MAX_IDS)
      return NULL;
   struct infinigpu_spv_slot *s = &slots[(*count)++];
   s->id = id;
   s->set = 0;
   s->binding = 0;
   s->has_set = false;
   s->has_binding = false;
   return s;
}

static bool
infinigpu_spv_reflect_descriptors(const uint32_t *words, size_t word_count,
                                  struct infinigpu_decl_desc *out, uint32_t *out_count,
                                  uint32_t out_cap)
{
   /* Header is 5 words: magic, version, generator, id bound, schema. */
   if (words == NULL || word_count < 5 || words[0] != IGPU_SPV_MAGIC)
      return false;

   struct infinigpu_spv_slot slots[IGPU_SPV_MAX_IDS];
   uint32_t slot_count = 0;

   for (size_t w = 5; w < word_count;) {
      const uint32_t len = words[w] >> 16;
      const uint32_t op = words[w] & 0xffffu;
      /* A zero word count is malformed and would loop forever; a run past the end means the module
       * was truncated. Either way the reflection is not trustworthy. */
      if (len == 0 || w + len > word_count)
         return false;
      /* OpDecorate: [target id][decoration][literals…] — a descriptor decoration carries exactly one
       * literal, so the instruction is 4 words. */
      if (op == IGPU_SPV_OP_DECORATE && len >= 4) {
         const uint32_t target = words[w + 1];
         const uint32_t dec = words[w + 2];
         if (dec == IGPU_SPV_DEC_DESC_SET || dec == IGPU_SPV_DEC_BINDING) {
            struct infinigpu_spv_slot *s = infinigpu_spv_slot_for(slots, &slot_count, target);
            if (s == NULL)
               return false;
            if (dec == IGPU_SPV_DEC_DESC_SET) {
               s->set = words[w + 3];
               s->has_set = true;
            } else {
               s->binding = words[w + 3];
               s->has_binding = true;
            }
         }
      }
      w += len;
   }

   for (uint32_t i = 0; i < slot_count; i++) {
      if (!slots[i].has_set || !slots[i].has_binding)
         continue;
      /* Two stages declaring the same descriptor is one descriptor, not two. */
      bool dup = false;
      for (uint32_t j = 0; j < *out_count; j++)
         if (out[j].set == slots[i].set && out[j].binding == slots[i].binding) {
            dup = true;
            break;
         }
      if (dup)
         continue;
      if (*out_count >= out_cap)
         return false;
      out[*out_count].set = slots[i].set;
      out[(*out_count)++].binding = slots[i].binding;
   }
   return true;
}

/* True iff the pipeline's shaders declare a descriptor at `(set, binding)`. A pipeline whose
 * reflection failed answers TRUE for everything: the filter is off, which is the pre-fix behaviour
 * and is reported once by the code that cleared `decl_complete`. */
bool
infinigpu_pipeline_declares_descriptor(const struct infinigpu_pipeline *p, uint32_t set,
                                       uint32_t binding)
{
   if (p == NULL || !p->decl_complete)
      return true;
   for (uint32_t i = 0; i < p->decl_desc_count; i++)
      if (p->decl_descs[i].set == set && p->decl_descs[i].binding == binding)
         return true;
   return false;
}

static VkResult
infinigpu_pipeline_add_stage(struct infinigpu_device *dev,
                             struct infinigpu_pipeline *p,
                             const VkPipelineShaderStageCreateInfo *s)
{
   if (p->stage_count >= INFINIGPU_MAX_STAGES)
      return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN, "too many pipeline stages");

   /* SPIR-V source: either a VkShaderModule handle, or an inline
    * VkShaderModuleCreateInfo in pNext (VK_KHR_maintenance5 / 1.3). */
   VK_FROM_HANDLE(vk_shader_module, module, s->module);
   const uint32_t *spirv_data;
   uint32_t spirv_size;
   if (module != NULL) {
      spirv_data = (const uint32_t *)module->data;
      spirv_size = module->size;
   } else {
      const VkShaderModuleCreateInfo *minfo =
         vk_find_struct_const(s->pNext, SHADER_MODULE_CREATE_INFO);
      if (minfo == NULL)
         return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN, "no shader module provided");
      spirv_data = minfo->pCode;
      spirv_size = minfo->codeSize;
   }

   struct infinigpu_pipeline_stage *dst = &p->stages[p->stage_count];
   dst->spirv = vk_alloc(&dev->vk.alloc, spirv_size, 8,
                         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!dst->spirv)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   memcpy(dst->spirv, spirv_data, spirv_size);
   dst->spirv_size = spirv_size;

   dst->entrypoint = vk_strdup(&dev->vk.alloc, s->pName,
                               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!dst->entrypoint) {
      vk_free(&dev->vk.alloc, dst->spirv);
      dst->spirv = NULL;
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   dst->stage = s->stage;

   /* ABI 0.36: copy the stage's specialization constants. Dropping them compiled every module with
    * its DEFAULTS and said nothing — the app gets a pipeline and a picture, just not the one it
    * asked for. Both the map entries and the data are COPIED here, where the app's memory is still
    * live; keeping its pointers would be a use-after-free at submit.
    *
    * A refusal past the cap rather than a truncation: a shader compiled with SOME of its constants
    * is a shader nobody wrote, and it would build and run and draw the wrong thing. */
   if (s->pSpecializationInfo && s->pSpecializationInfo->mapEntryCount > 0) {
      const VkSpecializationInfo *si = s->pSpecializationInfo;
      if (si->mapEntryCount > INFINIGPU_MAX_SPEC_CONSTS ||
          si->dataSize > INFINIGPU_MAX_SPEC_DATA) {
         vk_free(&dev->vk.alloc, dst->entrypoint);
         vk_free(&dev->vk.alloc, dst->spirv);
         dst->entrypoint = NULL;
         dst->spirv = NULL;
         return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN,
                            "more specialization constants than the wire carries");
      }
      const size_t ebytes = si->mapEntryCount * sizeof(*dst->spec_entries);
      dst->spec_entries = vk_alloc(&dev->vk.alloc, ebytes, 8,
                                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      dst->spec_data = si->dataSize ? vk_alloc(&dev->vk.alloc, si->dataSize, 8,
                                               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT)
                                    : NULL;
      if (!dst->spec_entries || (si->dataSize && !dst->spec_data)) {
         vk_free(&dev->vk.alloc, dst->spec_entries);
         vk_free(&dev->vk.alloc, dst->spec_data);
         vk_free(&dev->vk.alloc, dst->entrypoint);
         vk_free(&dev->vk.alloc, dst->spirv);
         dst->spec_entries = NULL;
         dst->spec_data = NULL;
         dst->entrypoint = NULL;
         dst->spirv = NULL;
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      memcpy(dst->spec_entries, si->pMapEntries, ebytes);
      if (si->dataSize)
         memcpy(dst->spec_data, si->pData, si->dataSize);
      dst->spec_count = si->mapEntryCount;
      dst->spec_data_size = (uint32_t)si->dataSize;
   }

   p->stage_count++;

   /* Reflect this stage's declared descriptors into the pipeline's merged set. One stage that cannot
    * be parsed disables the filter for the WHOLE pipeline — a partial list would drop descriptors the
    * unparsed stage really does read, which is silently-wrong pixels rather than a crash. */
   if (p->decl_complete &&
       !infinigpu_spv_reflect_descriptors(dst->spirv, spirv_size / 4u, p->decl_descs,
                                          &p->decl_desc_count, INFINIGPU_MAX_DECL_DESCS)) {
      p->decl_complete = false;
      p->decl_desc_count = 0;
      IGPU_UNIMPLEMENTED_ONCE(
         "a shader module whose descriptor decorations could not be reflected",
         "this pipeline forwards EVERY descriptor bound in every set, which can read a resource the "
         "app already destroyed at a binding no shader declares");
   }
   return VK_SUCCESS;
}

static void
infinigpu_pipeline_free_stages(struct infinigpu_device *dev,
                               struct infinigpu_pipeline *p)
{
   for (uint32_t i = 0; i < p->stage_count; i++) {
      vk_free(&dev->vk.alloc, p->stages[i].spirv);
      vk_free(&dev->vk.alloc, p->stages[i].entrypoint);
      /* ABI 0.36: the specialization copy is owned by the stage, so it dies with it. */
      vk_free(&dev->vk.alloc, p->stages[i].spec_entries);
      vk_free(&dev->vk.alloc, p->stages[i].spec_data);
      p->stages[i].spec_entries = NULL;
      p->stages[i].spec_data = NULL;
      p->stages[i].spec_count = 0;
      p->stages[i].spec_data_size = 0;
   }
   p->stage_count = 0;
}

/* Copy one VkStencilOpState into the ICD's internal face (ABI 0.33).
 *
 * The Vulkan enums go across verbatim: VkStencilOp 0..7 is exactly the wire's stencil_op and
 * VkCompareOp 0..7 exactly its depth_compare, which is the same value-identity `depth_flags` and the
 * CULL field already rely on. They are masked to 3 bits on the way in rather than at pack time so an
 * out-of-range value (there is none in Vulkan today, and MAX == 7 is the largest the field can hold)
 * can never smear into a neighbouring sub-field.
 *
 * The three masks are copied at Vulkan's full width. Every stencil format in existence is 8-bit, but
 * narrowing them here would be a guest-visible truncation this driver has no business inventing —
 * the host passes them to vkCmdSetStencil*Mask, which takes u32. */
static void
infinigpu_capture_stencil_face(struct infinigpu_stencil_face *dst, const VkStencilOpState *src)
{
   dst->fail_op = (uint32_t)src->failOp & INFINIGPU_STENCIL_OP_MAX;
   dst->pass_op = (uint32_t)src->passOp & INFINIGPU_STENCIL_OP_MAX;
   dst->depth_fail_op = (uint32_t)src->depthFailOp & INFINIGPU_STENCIL_OP_MAX;
   dst->compare_op = (uint32_t)src->compareOp & INFINIGPU_DEPTH_CMP_ALWAYS;
   dst->compare_mask = src->compareMask;
   dst->write_mask = src->writeMask;
   dst->reference = src->reference;
}

/* Pack one colour attachment's blend equation into the wire's `raster_flags` blend sub-fields.
 *
 * VkBlendFactor (0–18) and the basic VkBlendOp (ADD/SUB/RSUB/MIN/MAX = 0–4) are stored directly,
 * exactly as the CULL field mirrors VkCullModeFlagBits. Only pack the equation when it fits our
 * sub-fields: basic ops (≤ VK_BLEND_OP_MAX) and 5-bit factors. An advanced blend op (VK_BLEND_OP_*_EXT,
 * ≥ 1000148000) leaves BLEND_CUSTOM clear ⇒ the host keeps its safe src-alpha-over default rather than
 * misinterpreting a truncated enum.
 *
 * Attachment 0 folds the result into `raster_flags`; attachments 1..N carry theirs in their own
 * ColorAttachmentWire record (ABI 0.32), where these are the only bits the host reads. */
static uint32_t
infinigpu_pack_blend_equation(const VkPipelineColorBlendAttachmentState *a)
{
   if (!a->blendEnable)
      return 0;
   uint32_t rf = INFINIGPU_RASTER_BLEND;
   if (a->colorBlendOp <= VK_BLEND_OP_MAX && a->alphaBlendOp <= VK_BLEND_OP_MAX &&
       a->srcColorBlendFactor <= INFINIGPU_BLEND_FACTOR_MASK &&
       a->dstColorBlendFactor <= INFINIGPU_BLEND_FACTOR_MASK &&
       a->srcAlphaBlendFactor <= INFINIGPU_BLEND_FACTOR_MASK &&
       a->dstAlphaBlendFactor <= INFINIGPU_BLEND_FACTOR_MASK) {
      rf |= INFINIGPU_RASTER_BLEND_CUSTOM;
      rf |= ((uint32_t)a->srcColorBlendFactor & INFINIGPU_BLEND_FACTOR_MASK)
            << INFINIGPU_BLEND_SRC_COLOR_SHIFT;
      rf |= ((uint32_t)a->dstColorBlendFactor & INFINIGPU_BLEND_FACTOR_MASK)
            << INFINIGPU_BLEND_DST_COLOR_SHIFT;
      rf |= ((uint32_t)a->colorBlendOp & INFINIGPU_BLEND_OP_MASK) << INFINIGPU_BLEND_COLOR_OP_SHIFT;
      rf |= ((uint32_t)a->srcAlphaBlendFactor & INFINIGPU_BLEND_FACTOR_MASK)
            << INFINIGPU_BLEND_SRC_ALPHA_SHIFT;
      rf |= ((uint32_t)a->dstAlphaBlendFactor & INFINIGPU_BLEND_FACTOR_MASK)
            << INFINIGPU_BLEND_DST_ALPHA_SHIFT;
      rf |= ((uint32_t)a->alphaBlendOp & INFINIGPU_BLEND_OP_MASK) << INFINIGPU_BLEND_ALPHA_OP_SHIFT;
   }
   return rf;
}

static VkResult
infinigpu_graphics_pipeline_init(struct infinigpu_device *dev,
                                 const VkGraphicsPipelineCreateInfo *ci,
                                 struct infinigpu_pipeline *p)
{
   p->bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
   /* Descriptor reflection starts empty and TRUSTED; each stage adds to it, and any stage that fails
    * to parse clears the flag. Set here rather than relying on the object's zeroed allocation,
    * because zero means "not complete" and would leave the filter off for every pipeline. */
   p->decl_desc_count = 0;
   p->decl_complete = true;
   /* Minimal path: a normal graphics pipeline has non-NULL input assembly and a
    * fixed (non-dynamic) topology. */
   p->topology = ci->pInputAssemblyState
                    ? ci->pInputAssemblyState->topology
                    : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   /* ABI 0.30. Primitive restart used to be captured nowhere and forwarded nowhere, and the cost was
    * not a wrong picture but no picture: the submit-time span scan counts every index as a vertex
    * reference, so one 0xFFFF sentinel made the draw appear to need 65536 vertices and the whole
    * submit was refused. `glPrimitiveRestartIndex` is core in OpenGL 3.1. */
   p->primitive_restart = ci->pInputAssemblyState &&
                          ci->pInputAssemblyState->primitiveRestartEnable != VK_FALSE;

   /* Phase-2b: capture the vertex-input layout across ALL bindings. The wire is single-binding, but zink
    * maps each GL attribute to its own Vulkan binding (position→binding 0, colour→binding 1, …), so
    * capturing binding 0 alone silently drops every other attribute — the shader then reads zero for
    * colour/normal/uv (a positioned but black triangle). We record every binding's stride and every
    * attribute with its source binding; the submit-time gather (infinigpu_sync.c) reads each attribute
    * from its binding's buffer and repacks them into one interleaved wire buffer. `vertex_stride` stays
    * binding 0's stride: 0 ⇒ the pipeline reads no vertex buffer, routing submit to the bufferless
    * FORWARDED path (SM-generated vertices, e.g. a fullscreen triangle). */
   const VkPipelineVertexInputStateCreateInfo *vi = ci->pVertexInputState;
   if (vi) {
      /* Default divisor 1 for every binding — one element per instance, which is what the driver
       * behaved as before it read the divisor at all, and what a binding without an explicit divisor
       * means. Filled before the explicit ones below so a binding the divisor struct omits keeps it. */
      for (uint32_t b = 0; b < INFINIGPU_MAX_VBINDINGS; b++)
         p->binding_divisor[b] = 1;
      /* VK_EXT_vertex_attribute_divisor: the per-binding divisors ride in a pNext of the vertex-input
       * state, which this capture used to walk past. The extension and its feature are both advertised,
       * so dropping the divisor was not a missing feature but a wrong answer: every instanced binding
       * replayed at divisor 1. */
      const VkPipelineVertexInputDivisorStateCreateInfoEXT *div =
         vk_find_struct_const(vi->pNext, PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT);
      for (uint32_t d = 0; div && d < div->vertexBindingDivisorCount; d++) {
         const uint32_t bi = div->pVertexBindingDivisors[d].binding;
         if (bi < INFINIGPU_MAX_VBINDINGS)
            p->binding_divisor[bi] = div->pVertexBindingDivisors[d].divisor;
      }
      for (uint32_t b = 0; b < vi->vertexBindingDescriptionCount; b++) {
         uint32_t bi = vi->pVertexBindingDescriptions[b].binding;
         if (bi == 0)
            p->vertex_stride = vi->pVertexBindingDescriptions[b].stride;
         if (bi < INFINIGPU_MAX_VBINDINGS) {
            p->binding_stride[bi] = vi->pVertexBindingDescriptions[b].stride;
            p->binding_instance_rate[bi] =
               vi->pVertexBindingDescriptions[b].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
         }
      }
      for (uint32_t a = 0; a < vi->vertexAttributeDescriptionCount; a++) {
         const VkVertexInputAttributeDescription *ad = &vi->pVertexAttributeDescriptions[a];
         if (ad->binding >= INFINIGPU_MAX_VBINDINGS)
            continue; /* out of the bindings we can gather from — skip (fail-safe: a zeroed attribute) */
         if (p->attr_count >= INFINIGPU_MAX_ATTRS)
            return IGPU_REFUSE(dev, VK_ERROR_UNKNOWN, "too many vertex attributes");
         p->attrs[p->attr_count].location = ad->location;
         p->attrs[p->attr_count].format = infinigpu_map_vformat(ad->format);
         p->attrs[p->attr_count].offset = ad->offset;
         p->attrs[p->attr_count].binding = ad->binding;
         /* From the VkFormat, so it is right even for a format the wire tag above cannot name.
          * Vertex formats are never block-compressed, so blocksize == bytes per attribute. */
         p->attrs[p->attr_count].size = vk_format_get_blocksize(ad->format);
         p->attr_count++;
      }
   }

   /* Phase-2d: pack the depth-test state into a ForwardedCmdListTail.depth_flags bitfield. VkCompareOp
    * values (0..7) match INFINIGPU_DEPTH_CMP_* exactly. Ignored on the bufferless path (stride 0).
    * Capture whenever a depth-stencil state is present (NOT gated on test||write): with EDS1 an app can
    * declare test/write DYNAMIC — their create-info booleans are then spec-ignored placeholders (usually
    * VK_FALSE) — while leaving compareOp STATIC. The submit resolver reads each sub-field the app did NOT
    * make dynamic straight out of p->depth_flags, so the static compareOp MUST be recorded here or a
    * dynamically-enabled depth test would forward compare=NEVER and cull every fragment. Packing compare
    * with test/write off is harmless: the host adds a depth attachment iff TEST|WRITE. */
   const VkPipelineDepthStencilStateCreateInfo *ds = ci->pDepthStencilState;
   if (ds) {
      uint32_t df = 0;
      if (ds->depthTestEnable)
         df |= INFINIGPU_DEPTH_TEST;
      if (ds->depthWriteEnable)
         df |= INFINIGPU_DEPTH_WRITE;
      df |= ((uint32_t)ds->depthCompareOp & 0x7u) << INFINIGPU_DEPTH_COMPARE_SHIFT;
      p->depth_flags = df;

      /* ABI 0.33 STENCIL, captured from the same create-info and for the same reason `depth_flags` is
       * captured ungated: with EDS1 the enable can be DYNAMIC (its boolean here is then a spec-ignored
       * placeholder) while the ops and masks stay STATIC, so recording them only when
       * stencilTestEnable happens to be set would forward all-KEEP ops and a zero compare mask to a
       * dynamically-enabled test — a test that can never pass.
       *
       * VkStencilOp 0..7 is INFINIGPU_STENCIL_OP_* and VkCompareOp 0..7 is INFINIGPU_DEPTH_CMP_*, the
       * same value-identity `depth_flags` already relies on, so `front`/`back` copy across without a
       * translation table. The masks are Vulkan's full u32 and are not narrowed. */
      p->stencil_flags = ds->stencilTestEnable ? INFINIGPU_STENCIL_TEST : 0u;
      infinigpu_capture_stencil_face(&p->stencil_front, &ds->front);
      infinigpu_capture_stencil_face(&p->stencil_back, &ds->back);
   }

   /* ABI 0.25: the rasterization sample count. Vulkan requires every attachment in the subpass to agree
    * with this, so it is the one authoritative place the MSAA-ness of a pass is stated. Absent state
    * (or the 1x default) is single-sample, which is the pre-0.25 wire value byte for byte.
    *
    * Only 1/2/4 are ever forwarded because those are exactly the counts the ICD advertises in
    * framebufferColorSampleCounts; anything else is clamped DOWN to single-sample here rather than
    * passed through, so a host can trust the field without re-deriving what we promised. Clamping down
    * (aliased output) is the fail-safe direction — forwarding a count the host cannot build an
    * attachment for would fail render-pass creation and lose the frame entirely. */
   p->raster_samples = 1;
   if (ci->pMultisampleState) {
      uint32_t s = (uint32_t)ci->pMultisampleState->rasterizationSamples;
      if (s == 2 || s == 4)
         p->raster_samples = s;
   }

   /* ABI 0.28: the polygon mode, forwarded verbatim (the wire values ARE VkPolygonMode). Only FILL
    * existed on the wire before, so a pipeline that never asks for anything else encodes exactly what
    * it always did. The other two are honoured because the ICD advertises `fillModeNonSolid` — which
    * zink lists among its BASE requirements, and which it warned about on this device until this
    * field existed. A mode outside the trio (an extension's) degrades to FILL rather than travelling
    * as a number the host would have to reject and lose the frame over. */
   p->polygon_mode = INFINIGPU_POLYGON_MODE_FILL;
   if (ci->pRasterizationState) {
      const uint32_t pm = (uint32_t)ci->pRasterizationState->polygonMode;
      if (pm <= INFINIGPU_POLYGON_MODE_MAX)
         p->polygon_mode = pm;
   }

   /* Phase-2d-A5: pack the static rasterization + blend state into a ForwardedCmdListTail.raster_flags
    * bitfield the host applies in build_pipeline (which otherwise hardcodes cull NONE / CCW / blend off).
    * VkCullModeFlagBits NONE/FRONT/BACK/FRONT_AND_BACK are 0/1/2/3 — identical to INFINIGPU_CULL_*; the
    * low 2 bits carry them directly. VK_FRONT_FACE_CLOCKWISE is 1. Only binding-0 blend is on the wire
    * (single colour attachment), so read attachment 0. Ignored on the bufferless path (stride 0). */
   uint32_t rf = 0;
   const VkPipelineRasterizationStateCreateInfo *rs = ci->pRasterizationState;
   if (rs) {
      rf |= ((uint32_t)rs->cullMode & INFINIGPU_CULL_MASK) << INFINIGPU_CULL_SHIFT;
      if (rs->frontFace == VK_FRONT_FACE_CLOCKWISE)
         rf |= INFINIGPU_RASTER_FRONT_FACE_CW;
      /* Depth clamp (ABI 0.15): the app either sets depthClampEnable, or chains a
       * VkPipelineRasterizationDepthClipStateCreateInfoEXT that turns clipping OFF. Both mean the same
       * to us — keep & clamp geometry past near/far instead of clipping it (skyboxes, shadow/decal
       * volumes). The host maps the bit to depthClampEnable, which also disables clip in core Vulkan. */
      bool depth_clamp = rs->depthClampEnable == VK_TRUE;
      const VkPipelineRasterizationDepthClipStateCreateInfoEXT *dclip = vk_find_struct_const(
         rs->pNext, PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT);
      if (dclip && dclip->depthClipEnable == VK_FALSE)
         depth_clamp = true;
      if (depth_clamp)
         rf |= INFINIGPU_RASTER_DEPTH_CLAMP;

      /* ABI 0.33 — the overflow word. `raster_flags` has been full since 0.21, so these three go in
       * `raster_flags2` instead of a re-encoding that would have moved every field already on it.
       *
       * rasterizerDiscardEnable is the one state in this whole group whose omission ADDED geometry
       * rather than losing it: the app said "produce no fragments" and the host rasterized anyway. */
      if (rs->rasterizerDiscardEnable == VK_TRUE)
         p->raster_flags2 |= INFINIGPU_RASTER2_DISCARD;

      /* VK_EXT_line_rasterization. The extension is ADVERTISED with .rectangularLines and
       * .bresenhamLines true while no mode reached the wire, so every zink LINE pipeline rasterized in
       * whatever mode the host implementation defaulted to. Only the modes the ICD actually advertises
       * are forwarded: .smoothLines is false, so a SMOOTH request degrades to its non-smooth base
       * rather than asking the host for a capability we did not promise (the fail-safe direction, and
       * the same clamp-down rule raster_samples uses). Absent chain ⇒ DEFAULT ⇒ pre-0.33 behaviour. */
      const VkPipelineRasterizationLineStateCreateInfoEXT *line = vk_find_struct_const(
         rs->pNext, PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT);
      if (line) {
         uint32_t lm = INFINIGPU_LINE_MODE_DEFAULT;
         switch (line->lineRasterizationMode) {
         case VK_LINE_RASTERIZATION_MODE_RECTANGULAR_EXT:
         case VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT:
            lm = INFINIGPU_LINE_MODE_RECTANGULAR;
            break;
         case VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT:
            lm = INFINIGPU_LINE_MODE_BRESENHAM;
            break;
         default:
            break;
         }
         p->raster_flags2 |= (lm & INFINIGPU_RASTER2_LINE_MODE_MASK)
                             << INFINIGPU_RASTER2_LINE_MODE_SHIFT;
      }
   }

   const VkPipelineColorBlendStateCreateInfo *cb = ci->pColorBlendState;
   /* ABI 0.17: forward attachment 0's colorWriteMask. The host hardcoded RGBA, so a pipeline that
    * writes NO channel still painted its geometry — and Cogl builds its clip stack exactly that way:
    * scaffolding draws (including a full-screen quad on the merge paths) issued with
    * glColorMask(FALSE,FALSE,FALSE,FALSE) through an untextured default pipeline that is opaque WHITE
    * (mutter cogl-clip-stack-gl.c). That invisible scaffolding composited as solid white over the
    * desktop (item-6). Captured unconditionally — it is independent of blendEnable, so it must sit
    * outside the blend block below. _SET marks the low bits authoritative; a zero field still means
    * RGBA, so nothing about an unset/older payload changes. */
   if (cb && cb->attachmentCount > 0 && cb->pAttachments)
      p->color_write_mask =
         INFINIGPU_COLOR_WRITE_SET |
         ((uint32_t)cb->pAttachments[0].colorWriteMask & INFINIGPU_COLOR_WRITE_RGBA);
   /* ABI 0.21: pColorBlendState->blendConstants (glBlendColor). Captured whenever a colour-blend state
    * exists — NOT gated on blendEnable — because the wire's absence marker must mean "this pipeline
    * carried no blend state at all", not "blending happened to be off". The host has been honouring the
    * FULL blend equation since ABI 0.15, VK_BLEND_FACTOR_CONSTANT_COLOR included, while these four
    * floats went nowhere; every CONSTANT_* factor therefore multiplied by an unwritten (0,0,0,0) and
    * Cogl's blend-strings case rendered #000000 for #404040. */
   if (cb) {
      memcpy(p->blend_constants, cb->blendConstants, sizeof p->blend_constants);
      p->has_blend_constants = true;
   }
   /* ABI 0.15: forward the FULL blend equation, not just "blend on" (the host used to hardcode
    * src-alpha-over). */
   if (cb && cb->attachmentCount > 0 && cb->pAttachments)
      rf |= infinigpu_pack_blend_equation(&cb->pAttachments[0]);
   p->raster_flags = rf;

   /* ABI 0.32 MULTIPLE RENDER TARGETS: the same two words for colour attachments 1..N.
    *
    * They are captured per attachment because this driver advertises `independentBlend` and GL 3.0's
    * glColorMaski, so a pipeline may legitimately blend target 1 while target 2 only writes RG. A
    * pipeline whose blend state stops short of an attachment the pass carries leaves that entry zero,
    * and the submit falls back to attachment 0's state — which is what a single-entry
    * pColorBlendState means, and what `independentBlend` disabled would force anyway. */
   p->att_blend_count = 0;
   if (cb && cb->pAttachments) {
      for (uint32_t i = 1; i < cb->attachmentCount && i < INFINIGPU_MAX_COLOR_ATT; i++) {
         p->att_blend_flags[i - 1] = infinigpu_pack_blend_equation(&cb->pAttachments[i]);
         p->att_write_mask[i - 1] =
            INFINIGPU_COLOR_WRITE_SET |
            ((uint32_t)cb->pAttachments[i].colorWriteMask & INFINIGPU_COLOR_WRITE_RGBA);
         p->att_blend_count = i;
      }
   }

   /* Extended-dynamic-state (EDS1, core Vulkan 1.3): note which of the states we forward the app
    * declared DYNAMIC. For those the static fields above are placeholders — the real value arrives via a
    * vkCmdSet* and is resolved at submit (infinigpu_sync.c). DXVK/VKD3D set cull/front-face/depth/topology
    * this way, so without this a whole class of real apps would forward the (default) static state. */
   const VkPipelineDynamicStateCreateInfo *dyn = ci->pDynamicState;
   if (dyn) {
      for (uint32_t i = 0; i < dyn->dynamicStateCount; i++) {
         switch (dyn->pDynamicStates[i]) {
         case VK_DYNAMIC_STATE_CULL_MODE:
            p->dynamic_mask |= INFINIGPU_DYN_CULL_MODE;
            break;
         case VK_DYNAMIC_STATE_FRONT_FACE:
            p->dynamic_mask |= INFINIGPU_DYN_FRONT_FACE;
            break;
         case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE:
            p->dynamic_mask |= INFINIGPU_DYN_DEPTH_TEST;
            break;
         case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE:
            p->dynamic_mask |= INFINIGPU_DYN_DEPTH_WRITE;
            break;
         case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP:
            p->dynamic_mask |= INFINIGPU_DYN_DEPTH_COMPARE;
            break;
         case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY:
            p->dynamic_mask |= INFINIGPU_DYN_TOPOLOGY;
            break;
         case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE:
            p->dynamic_mask |= INFINIGPU_DYN_PRIMITIVE_RESTART;
            break;
         /* ABI 0.21: with this declared, pColorBlendState->blendConstants above is a spec-ignored
          * placeholder and the real value arrives via vkCmdSetBlendConstants. zink declares it on every
          * graphics pipeline (zink_pipeline.c) and pushes glBlendColor through the dynamic setter, so
          * without this bit the static capture — usually zeroes — would win on every GL app. */
         case VK_DYNAMIC_STATE_BLEND_CONSTANTS:
            p->dynamic_mask |= INFINIGPU_DYN_BLEND_CONSTANTS;
            break;
         /* ABI 0.33. Each stencil setter has its own dynamic state, and zink uses them unevenly: it
          * declares STENCIL_REFERENCE and STENCIL_COMPARE_MASK on every pipeline (glStencilFunc is a
          * per-draw change in GL) while leaving the ops static unless glStencilOp is in play. Lumping
          * them under one bit would let a static op table be overwritten by never-set dynamic values. */
         case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE:
            p->dynamic_mask |= INFINIGPU_DYN_STENCIL_TEST;
            break;
         case VK_DYNAMIC_STATE_STENCIL_OP:
            p->dynamic_mask |= INFINIGPU_DYN_STENCIL_OP;
            break;
         case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK:
            p->dynamic_mask |= INFINIGPU_DYN_STENCIL_COMPARE_MASK;
            break;
         case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK:
            p->dynamic_mask |= INFINIGPU_DYN_STENCIL_WRITE_MASK;
            break;
         case VK_DYNAMIC_STATE_STENCIL_REFERENCE:
            p->dynamic_mask |= INFINIGPU_DYN_STENCIL_REFERENCE;
            break;
         case VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE:
            p->dynamic_mask |= INFINIGPU_DYN_RASTER_DISCARD;
            break;
         default:
            break; /* viewport/scissor/others handled elsewhere or ignored (full-frame) */
         }
      }
   }

   for (uint32_t i = 0; i < ci->stageCount; i++) {
      VkResult r = infinigpu_pipeline_add_stage(dev, p, &ci->pStages[i]);
      if (r != VK_SUCCESS)
         return r;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateGraphicsPipelines(VkDevice _device, VkPipelineCache pipelineCache,
                                  uint32_t createInfoCount,
                                  const VkGraphicsPipelineCreateInfo *pCreateInfos,
                                  const VkAllocationCallbacks *pAllocator,
                                  VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VkResult result = VK_SUCCESS;
   uint32_t i = 0;

   for (; i < createInfoCount; i++) {
      struct infinigpu_pipeline *p =
         vk_object_zalloc(&dev->vk, pAllocator, sizeof(*p), VK_OBJECT_TYPE_PIPELINE);
      VkResult r = p ? infinigpu_graphics_pipeline_init(dev, &pCreateInfos[i], p)
                     : VK_ERROR_OUT_OF_HOST_MEMORY;
      if (r != VK_SUCCESS) {
         if (p) {
            infinigpu_pipeline_free_stages(dev, p);
            vk_object_free(&dev->vk, pAllocator, p);
         }
         pPipelines[i] = VK_NULL_HANDLE;
         result = r;
         if (pCreateInfos[i].flags & VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT)
            break;
         continue;
      }
      pPipelines[i] = infinigpu_pipeline_to_handle(p);
   }

   for (; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;
   return result;
}

/* Compute pipelines. The wire forwards a graphics pipeline's shaders and draw state; it carries
 * nothing for a dispatch, so there is no compute path to route this to. Refusing here is what
 * makes the rest of the compute surface unreachable: vkCmdDispatch* is only legal with a compute
 * pipeline bound, so if none can ever be created, none of the dispatch commands can legally run.
 *
 * That is the same containment used for query pools, and it is load-bearing rather than tidy:
 * zink calls VKSCR(CreateComputePipelines) (zink_pipeline.c:498) and checks the result, so this
 * refusal is handled — but the CALL itself is the crash when the slot is NULL, which is why the
 * entrypoint has to exist even though the feature does not.
 *
 * GL cannot reach it today for an independent reason (ARB_compute_shader additionally needs
 * ARB_shader_image_load_store and ARB_shader_atomic_counters, st_extensions.c:1706-1709, neither
 * of which this driver exposes), but that is a gate we do not own and could lift by accident the
 * next time the shader-resource surface grows. */
VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreateComputePipelines(VkDevice _device, VkPipelineCache pipelineCache,
                                 uint32_t createInfoCount,
                                 const VkComputePipelineCreateInfo *pCreateInfos,
                                 const VkAllocationCallbacks *pAllocator,
                                 VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);

   IGPU_TRACE("CreateComputePipelines: count=%u — refusing (no compute path on the wire)",
              createInfoCount);
   IGPU_UNIMPLEMENTED_ONCE("compute pipelines",
                           "compute shaders are unavailable; graphics is unaffected");

   for (uint32_t i = 0; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;
   return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroyPipeline(VkDevice _device, VkPipeline _pipeline,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_pipeline, p, _pipeline);

   if (!p)
      return;
   infinigpu_pipeline_free_stages(dev, p);
   vk_object_free(&dev->vk, pAllocator, p);
}

/* We forward SPIR-V and never compile, so a pipeline cache is a no-op object —
 * present only so a well-behaved app's vkCreatePipelineCache succeeds. */
VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_CreatePipelineCache(VkDevice _device,
                              const VkPipelineCacheCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkPipelineCache *pPipelineCache)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   struct infinigpu_pipeline_cache *cache =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*cache),
                       VK_OBJECT_TYPE_PIPELINE_CACHE);
   if (!cache)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   *pPipelineCache = infinigpu_pipeline_cache_to_handle(cache);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
infinigpu_DestroyPipelineCache(VkDevice _device, VkPipelineCache _cache,
                               const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(infinigpu_device, dev, _device);
   VK_FROM_HANDLE(infinigpu_pipeline_cache, cache, _cache);

   if (!cache)
      return;
   vk_object_free(&dev->vk, pAllocator, cache);
}

/* zink serialises its pipeline cache (vkGetPipelineCacheData) right after building a graphics
 * pipeline, to persist it to disk. We forward SPIR-V and keep no compiled pipeline blobs, so our
 * cache carries no payload — return a minimal valid VkPipelineCacheHeaderVersionOne (32 B) and
 * nothing else. A subsequent CreatePipelineCache ignores incoming data anyway, so the header IDs
 * are cosmetic; fill them from our advertised vendor/device ID for conformance. Without this,
 * zink's screen->vk.GetPipelineCacheData is a NULL dispatch slot and it SIGSEGVs on its async
 * command-queue thread the moment it caches the pipeline it built for a real draw. */
VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_GetPipelineCacheData(VkDevice _device, VkPipelineCache _cache,
                               size_t *pDataSize, void *pData)
{
   /* VkPipelineCacheHeaderVersionOne = headerSize(4)+headerVersion(4)+vendorID(4)+deviceID(4)+UUID(16). */
   const size_t header_size = 16 + VK_UUID_SIZE;
   if (pData == NULL) {
      *pDataSize = header_size;
      return VK_SUCCESS;
   }
   if (*pDataSize < header_size) {
      *pDataSize = 0;
      return VK_INCOMPLETE;
   }
   const uint32_t hdr[4] = {
      (uint32_t)header_size, VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
      0x0000F00Fu /* vendorID — matches infinigpu_get_properties */,
      0x000A5000u /* deviceID — matches infinigpu_get_properties */,
   };
   memcpy(pData, hdr, sizeof(hdr));
   memset((uint8_t *)pData + sizeof(hdr), 0, VK_UUID_SIZE);  /* pipelineCacheUUID: all-zero, as advertised */
   *pDataSize = header_size;
   return VK_SUCCESS;
}

/* No-op: our caches hold no compiled data, so there is nothing to merge. */
VKAPI_ATTR VkResult VKAPI_CALL
infinigpu_MergePipelineCaches(VkDevice _device, VkPipelineCache dstCache,
                              uint32_t srcCacheCount, const VkPipelineCache *pSrcCaches)
{
   return VK_SUCCESS;
}
