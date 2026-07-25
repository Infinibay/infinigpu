/* SPDX-License-Identifier: MIT
 *
 * Guest-side encoder for a vk_op::FORWARDED SUBMIT_CMD payload — the wire the infinigpu Vulkan ICD
 * emits from a recorded draw (docs/adr/GUEST-ICD-IMPLEMENTATION.md, Phase 1). The host decodes it
 * with infinigpu_device::decode_forwarded and replays it on the physical GPU. This is the single
 * source of the serialization: the ICD's driver_submit calls it, and the off-VM interop test
 * (crates/infinigpu-guest-conformance) drives it through the tested Rust decoder to prove the C↔Rust
 * wire agrees byte-for-byte — no guest VM needed.
 */
#ifndef INFINIGPU_FORWARDED_H
#define INFINIGPU_FORWARDED_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>   /* infinigpu_forwarded_set_load_op's memcpy — the header must stand alone */

/* Mirror of infinigpu_abi::wire::vk_op::FORWARDED / FORWARDED_CMDLIST. */
#define INFINIGPU_VK_OP_FORWARDED 2u
#define INFINIGPU_VK_OP_FORWARDED_CMDLIST 3u
/* Same payload as FORWARDED_CMDLIST, but the host seeds the colour target with its CURRENT contents
 * (LOAD) instead of clearing it to `bg`. Used for every draw segment that does not own a clear: the
 * later segments of a render pass (a pass's clear belongs to its first segment only, and the rest must
 * draw ON TOP of what those drew), and any pass the app opened with LOAD_OP_LOAD. */
#define INFINIGPU_VK_OP_FORWARDED_CMDLIST_LOAD 4u

/* Mirror of infinigpu_abi::wire::pass_flags (ABI 0.18 — PASS RESIDENCY). Two flag bits in the TOP of
 * the same op word the load-op above lives in; the op enum is a dense 0–4 range so they can't collide.
 *
 * A guest render pass is cut into N segments (one per state change — GNOME's top bar is 11 draws in
 * ONE pass), and each segment is its own submit. These bits tell the host where a submit sits inside
 * its pass so it can hold ONE resident host-side target for the whole pass: read the target out of
 * guest RAM only at the FIRST segment, DMA it back only after the LAST. Before this, every segment
 * paid a full-frame read + upload + readback + write-back — ~16 MB of traffic per segment at 1080p,
 * on the single blocking vfio-user thread that also serves the doorbell and the KMS present.
 *
 * POLARITY IS NEGATIVE: both bits mean "NOT first" / "NOT last", so a word with them CLEAR says
 * first AND last — a whole pass in one submit — which is exactly the pre-0.18 behaviour (preload
 * every submit, write back every submit). An encoder that never sets them is unchanged. */
#define INFINIGPU_PASS_NOT_FIRST (1u << 30)
#define INFINIGPU_PASS_NOT_LAST (1u << 31)
#define INFINIGPU_PASS_FLAG_MASK (INFINIGPU_PASS_NOT_FIRST | INFINIGPU_PASS_NOT_LAST)

/* Mirror of infinigpu_abi::wire::vk_topology. */
#define INFINIGPU_VK_TOPOLOGY_TRIANGLE_LIST 0u
#define INFINIGPU_VK_TOPOLOGY_TRIANGLE_STRIP 1u
/* Clutter/Cogl draws every GNOME Shell rectangle as a 4-vertex FAN. Folding it into TRIANGLE_LIST
 * (the old `!= STRIP` default) replayed it as a single triangle, so a full-screen quad rendered as
 * half a screen split along its diagonal (item-6). */
#define INFINIGPU_VK_TOPOLOGY_TRIANGLE_FAN 2u
#define INFINIGPU_VK_TOPOLOGY_POINT_LIST 3u
#define INFINIGPU_VK_TOPOLOGY_LINE_LIST 4u
#define INFINIGPU_VK_TOPOLOGY_LINE_STRIP 5u

/* Mirror of infinigpu_abi::wire::index_type. */
#define INFINIGPU_INDEX_TYPE_U16 0u
#define INFINIGPU_INDEX_TYPE_U32 1u

/* Mirror of infinigpu_abi::wire::depth_flags (Phase-2d — the ForwardedCmdListTail.depth_flags
 * bitfield: TEST | WRITE | (depth_compare << COMPARE_SHIFT)). 0 = no depth buffer. */
#define INFINIGPU_DEPTH_TEST 0x1u
#define INFINIGPU_DEPTH_WRITE 0x2u
#define INFINIGPU_DEPTH_COMPARE_SHIFT 4u
/* Mirror of infinigpu_abi::wire::depth_compare. */
#define INFINIGPU_DEPTH_CMP_NEVER 0u
#define INFINIGPU_DEPTH_CMP_LESS 1u
#define INFINIGPU_DEPTH_CMP_EQUAL 2u
#define INFINIGPU_DEPTH_CMP_LESS_OR_EQUAL 3u
#define INFINIGPU_DEPTH_CMP_GREATER 4u
#define INFINIGPU_DEPTH_CMP_NOT_EQUAL 5u
#define INFINIGPU_DEPTH_CMP_GREATER_OR_EQUAL 6u
#define INFINIGPU_DEPTH_CMP_ALWAYS 7u

/* Mirror of infinigpu_abi::wire::vk_vformat (vertex-attribute formats). */
#define INFINIGPU_VFORMAT_R32_SFLOAT 0u
#define INFINIGPU_VFORMAT_R32G32_SFLOAT 1u
#define INFINIGPU_VFORMAT_R32G32B32_SFLOAT 2u
#define INFINIGPU_VFORMAT_R32G32B32A32_SFLOAT 3u
#define INFINIGPU_VFORMAT_R8G8B8A8_UNORM 4u
#define INFINIGPU_VFORMAT_R32_UINT 5u

/* Mirror of infinigpu_abi::wire::tex_format (ABI 0.16 — TextureDescWire.format). Sampled-texture pixel
 * formats; 0 = RGBA8_UNORM (the pre-0.16 default, so a zero field is byte-compatible). data_len =
 * width*height*bytes_per_pixel. Keep in sync with the Rust `tex_format` module + `map_tex_format`. */
#define INFINIGPU_TEX_FORMAT_RGBA8_UNORM 0u
#define INFINIGPU_TEX_FORMAT_R8_UNORM 1u
#define INFINIGPU_TEX_FORMAT_R8G8_UNORM 2u
#define INFINIGPU_TEX_FORMAT_R16_SFLOAT 3u
#define INFINIGPU_TEX_FORMAT_R16G16_SFLOAT 4u
#define INFINIGPU_TEX_FORMAT_R16G16B16A16_SFLOAT 5u
#define INFINIGPU_TEX_FORMAT_R32_SFLOAT 6u
#define INFINIGPU_TEX_FORMAT_R32G32_SFLOAT 7u
#define INFINIGPU_TEX_FORMAT_R32G32B32A32_SFLOAT 8u
#define INFINIGPU_TEX_FORMAT_R8G8B8A8_SRGB 9u
#define INFINIGPU_TEX_FORMAT_B10G11R11_UFLOAT 10u  /* GL_R11F_G11F_B10F -> GL_EXT_color_buffer_float */
#define INFINIGPU_TEX_FORMAT_A2B10G10R10_UNORM 11u /* GL_RGB10_A2 -> GL_EXT_texture_type_2_10_10_10_REV */
#define INFINIGPU_TEX_FORMAT_E5B9G9R9_UFLOAT 12u   /* GL_RGB9_E5  -> GL_EXT_texture_shared_exponent (ES3) */
#define INFINIGPU_TEX_FORMAT_R8G8B8A8_SNORM 13u    /* GL_RGBA8_SNORM -> GL_EXT_texture_snorm (ES3) */
/* BGRA — the byte order Cogl/GNOME Shell allocates virtually every texture in (wallpaper, icons,
 * glyph atlases). Missing it made the gather fall back to the 1x1 opaque-WHITE placeholder, which
 * stretched over the compositor's full-screen quad painted the whole desktop WHITE (item-6). */
#define INFINIGPU_TEX_FORMAT_B8G8R8A8_UNORM 14u
#define INFINIGPU_TEX_FORMAT_B8G8R8A8_SRGB 15u
/* Sentinel returned by infinigpu_vkformat_to_tex_format() for a format the wire can't represent yet
 * (⇒ forward a placeholder rather than mis-tagging). Never sent on the wire. */
#define INFINIGPU_TEX_FORMAT_UNSUPPORTED 0xffffffffu

/* Mirror of infinigpu_abi::wire::sampler_flags (Phase-2c — TextureDescWire.sampler_flags). */
#define INFINIGPU_SAMPLER_LINEAR 0x1u
#define INFINIGPU_SAMPLER_REPEAT 0x2u
/* Clamp-to-border addressing + 2-bit border-colour preset (ABI 0.15). CLAMP_TO_BORDER takes
 * precedence over REPEAT; the preset (bits 3–4) is one of the three standard VkBorderColor FLOAT
 * presets (no custom-border EXT). */
#define INFINIGPU_SAMPLER_CLAMP_TO_BORDER 0x4u
#define INFINIGPU_SAMPLER_BORDER_SHIFT 3u
#define INFINIGPU_SAMPLER_BORDER_MASK 0x3u
#define INFINIGPU_SAMPLER_BORDER_TRANSPARENT_BLACK 0u
#define INFINIGPU_SAMPLER_BORDER_OPAQUE_BLACK 1u
#define INFINIGPU_SAMPLER_BORDER_OPAQUE_WHITE 2u
/* Texture-by-reference (ABI 0.14): pixels are NOT inline — reinterpret TextureDescWire.data_len as a
 * u32 res_id into the per-VM ResourceTable; the host reads the pixels from that blob's guest-backed
 * pages. This texture contributes 0 bytes to the trailing texpix region. Bit 5. Keep in sync with the
 * Rust `sampler_flags::PIXELS_BY_RESID`. */
#define INFINIGPU_SAMPLER_PIXELS_BY_RESID 0x20u

/* Mirror of infinigpu_abi::wire::raster_flags (Phase-2d-A5 — the ForwardedCmdListTail.raster_flags
 * bitfield: (cull << CULL_SHIFT) | FRONT_FACE_CW? | BLEND?). 0 = cull NONE / front-face CCW / blend
 * off — the pre-0.12 default. */
#define INFINIGPU_CULL_SHIFT 0u
#define INFINIGPU_CULL_MASK 0x3u
#define INFINIGPU_RASTER_FRONT_FACE_CW 0x4u
#define INFINIGPU_RASTER_BLEND 0x8u
/* Full colour-blend equation (ABI 0.15) — rides in bits 4–30 when BLEND_CUSTOM is set. Six sub-fields
 * carry the VkBlendFactor/VkBlendOp values DIRECTLY (like the CULL field mirrors VkCullModeFlagBits):
 * factors are 5 bits (VkBlendFactor 0–18), ops 3 bits (basic VkBlendOp 0–4). BLEND without
 * BLEND_CUSTOM keeps the pre-0.15 meaning (host src-alpha-over default). */
#define INFINIGPU_RASTER_BLEND_CUSTOM (1u << 30)
#define INFINIGPU_BLEND_FACTOR_MASK 0x1fu
#define INFINIGPU_BLEND_OP_MASK 0x7u
#define INFINIGPU_BLEND_SRC_COLOR_SHIFT 4u
#define INFINIGPU_BLEND_DST_COLOR_SHIFT 9u
#define INFINIGPU_BLEND_COLOR_OP_SHIFT 14u
#define INFINIGPU_BLEND_SRC_ALPHA_SHIFT 17u
#define INFINIGPU_BLEND_DST_ALPHA_SHIFT 22u
#define INFINIGPU_BLEND_ALPHA_OP_SHIFT 27u
/* Disable depth clipping / clamp fragment depth to [near,far] (ABI 0.15) — the pipeline's
 * depthClampEnable (bit 31, disjoint from the blend field). */
#define INFINIGPU_RASTER_DEPTH_CLAMP (1u << 31)
/* Mirror of infinigpu_abi::wire::cull_mode (the CULL sub-field values). */
#define INFINIGPU_CULL_NONE 0u
#define INFINIGPU_CULL_FRONT 1u
#define INFINIGPU_CULL_BACK 2u
#define INFINIGPU_CULL_FRONT_AND_BACK 3u

/* Mirror of infinigpu_abi::wire::color_write_mask (ABI 0.17 — ForwardedCmdListTail.color_write_mask):
 * the pipeline's pColorBlendState->pAttachments[0].colorWriteMask, which the host used to hardcode to
 * RGBA. The four channel bits are VkColorComponentFlagBits values DIRECTLY (R=1,G=2,B=4,A=8), the same
 * way the CULL field mirrors VkCullModeFlagBits.
 *
 * This does NOT ride in raster_flags: that word is FULL — cull 0–1, front-face 2, blend 3, blend
 * equation 4–29, BLEND_CUSTOM 30, DEPTH_CLAMP 31 — and the mask applies whether or not blending is on,
 * so it cannot alias the blend sub-fields.
 *
 * BACKWARD-SAFE ENCODING: the whole field `0` means RGBA (write every channel) — a zero-filled tail,
 * i.e. any pre-0.17 payload, renders exactly as before. `SET` (bit 4) marks the low four bits
 * authoritative, which is what makes colorWriteMask == 0 (write NOTHING) expressible at all — and that
 * is the value that matters: Cogl builds its clip stack by drawing scaffolding geometry, including a
 * full-screen (-1,-1)-(1,1) quad on the merge paths, with glColorMask(FALSE,FALSE,FALSE,FALSE) through
 * an untextured default pipeline that is opaque WHITE (mutter cogl-clip-stack-gl.c). Ignoring the mask
 * composited that invisible scaffolding as solid white over the desktop (item-6). */
#define INFINIGPU_COLOR_WRITE_R 0x1u
#define INFINIGPU_COLOR_WRITE_G 0x2u
#define INFINIGPU_COLOR_WRITE_B 0x4u
#define INFINIGPU_COLOR_WRITE_A 0x8u
#define INFINIGPU_COLOR_WRITE_RGBA 0xfu
#define INFINIGPU_COLOR_WRITE_SET 0x10u

/* Extended-dynamic-state (EDS1, core Vulkan 1.3) bits — an ICD-internal concept (NOT on the wire):
 * shared by infinigpu_pipeline::dynamic_mask (which states the pipeline declared dynamic) and
 * infinigpu_cmd_buffer::dyn_set_mask (which the app actually set via vkCmdSet*). The submit resolver
 * (infinigpu_resolve_forwarded_state) overrides a state only where both bits are set. DXVK/VKD3D
 * drive cull/front-face/depth/topology this way, leaving the static pipeline fields at defaults. */
#define INFINIGPU_DYN_CULL_MODE (1u << 0)
#define INFINIGPU_DYN_FRONT_FACE (1u << 1)
#define INFINIGPU_DYN_DEPTH_TEST (1u << 2)
#define INFINIGPU_DYN_DEPTH_WRITE (1u << 3)
#define INFINIGPU_DYN_DEPTH_COMPARE (1u << 4)
#define INFINIGPU_DYN_TOPOLOGY (1u << 5)

/* Wire structs whose bytes this encoder copies (defined in the generated infinigpu_abi.h). Only
 * pointers appear in the prototype, so a forward declaration keeps this header light. */
struct VertexAttrWire;
struct DrawCmdWire;
struct TextureDescWire;

/*
 * Serialize a forwarded draw into `out` (capacity `cap` bytes). Layout (matches ForwardedDrawTail):
 *   VulkanWorkload{op=FORWARDED, width, height, bg, scanout_addr}
 *   ForwardedDrawTail{vertex_count, topology, {vertex,fragment}_spirv_len, {vertex,fragment}_entry_len}
 *   vertex SPIR-V (vspirv_words*4 bytes) | fragment SPIR-V | vertex_entry\0 | fragment_entry\0
 * SPIR-V lengths are given in 32-bit WORDS. Returns the total byte length written, or 0 if the
 * payload would not fit `cap`. The caller wraps the result in a SUBMIT_CMD (encoding VULKAN_VENUSLIKE).
 */
size_t infinigpu_encode_forwarded(uint8_t *out, size_t cap,
                                  uint32_t width, uint32_t height,
                                  const float bg[4], uint64_t scanout_addr,
                                  uint32_t color_format,
                                  uint32_t vertex_count, uint32_t topology,
                                  const uint32_t *vspirv, uint32_t vspirv_words,
                                  const uint32_t *fspirv, uint32_t fspirv_words,
                                  const char *vertex_entry, const char *fragment_entry);

/*
 * Serialize a Phase-2b forwarded COMMAND LIST (a real mesh) into `out` (capacity `cap`). Layout
 * (matches ForwardedCmdListTail + the host's decode_forwarded_cmdlist section order):
 *   VulkanWorkload{op=FORWARDED_CMDLIST, width, height, bg, scanout_addr}
 *   ForwardedCmdListTail{ spirv/entry lens, vertex_stride, attr_count, {vertex,index}_data_len,
 *                         index_type, draw_count, topology, depth_flags, push_const_len, tex_count }
 *   attrs[attr_count] | draws[draw_count] | texdescs[tex_count] | vertex SPIR-V | fragment SPIR-V |
 *   vertex data | index data | vertex_entry\0 | fragment_entry\0 | push constants | texture pixels
 * SPIR-V lengths are 32-bit WORDS; data lengths are BYTES. `attrs`/`draws`/`texs` are arrays of the
 * wire structs (the caller fills them from the recorded pipeline layout + vkCmdDraw* stream). The
 * texdescs sit in the fixed-array region after the draws; their RGBA8 pixels are the trailing region
 * (`texpix`). The UBO bytes (`ubo`, `ubo_len`) are a fixed-length blob after the push constants and
 * before `texpix`; the host uploads them into a UNIFORM_BUFFER at descriptor-set-0 binding `ubo_binding`
 * (VERTEX|FRAGMENT). `tex_binding` is the sampled image's binding (sampler at `tex_binding+1`); it lets
 * a UBO and a texture share set 0 at distinct bindings (e.g. UBO@0, image@1, sampler@2). Full section
 * order: attrs · draws · texdescs · vSPIR-V · fSPIR-V · vertex data · index data · vertex entry ·
 * fragment entry · push constants · UBO bytes · SSBO bytes · texture pixels. The SSBO bytes (`ssbo`,
 * `ssbo_len`) are a fixed-length blob after the UBO bytes and before `texpix`; the host uploads them into
 * a STORAGE_BUFFER at binding `ssbo_binding` (VERTEX|FRAGMENT), read-only. `index_data_len == 0` ⇒
 * non-indexed; `tex_count == 0` ⇒ untextured; `ubo_len == 0` ⇒ no UBO; `ssbo_len == 0` ⇒ no SSBO.
 * `raster_flags` (Phase-2d-A5) is the static
 * fixed-function state bitfield (cull/front-face/blend); 0 ⇒ the pre-0.12 default (cull NONE / CCW /
 * blend off). `color_write_mask` (ABI 0.17) is the INFINIGPU_COLOR_WRITE_* bitfield; 0 ⇒ RGBA (write
 * every channel), the pre-0.17 default. Returns the total byte length, or 0 if it would not fit `cap`
 * (or the geometry is degenerate). The caller wraps the result in a SUBMIT_CMD (encoding
 * VULKAN_VENUSLIKE), the same as the bufferless encoder.
 */
/* One uniform buffer to forward (encoder INPUT, not a wire struct): the host-mapped bytes, their
 * length, and the descriptor-set-0 binding the shader reads them at. The encoder packs `ubo_count` of
 * these into the self-describing UBO block (each record `[binding][len][bytes]`); see the tail's
 * `ubo_len`/`ubo_count` docs. Lets a draw carry several uniform blocks (MVP at one binding, material
 * at another) instead of the old single-UBO slot. */
struct ForwardedUbo {
    const uint8_t *data;
    uint32_t len;
    uint32_t binding;
};

/* Flip an already-encoded cmdlist payload to the LOAD variant — the draws land ON TOP of the render
 * target's current contents instead of clearing it to `bg` first. The op is the first field of the
 * leading VulkanWorkload, so this rewrites exactly that u32 (memcpy: no alignment/aliasing assumption).
 * Called for every segment that does not own the pass's clear.
 *
 * The pass-residency bits (ABI 0.18) share this word, so they are PRESERVED rather than clobbered —
 * the two setters are order-independent, which is one less way for a caller to be subtly wrong. */
static inline void
infinigpu_forwarded_set_load_op(uint8_t *payload, size_t n)
{
    uint32_t op;
    if (payload == NULL || n < sizeof op)
        return;
    memcpy(&op, payload, sizeof op);
    op = (op & INFINIGPU_PASS_FLAG_MASK) | INFINIGPU_VK_OP_FORWARDED_CMDLIST_LOAD;
    memcpy(payload, &op, sizeof op);
}

/* Stamp an already-encoded payload with this submit's position in its guest render pass (ABI 0.18 —
 * PASS RESIDENCY). Mirrors infinigpu_forwarded_set_load_op: same word, same memcpy discipline, and it
 * preserves whatever op that word already holds. Passing (true, true) — a pass forwarded as a single
 * submit — writes no bits at all, so it is byte-identical to not calling this. */
static inline void
infinigpu_forwarded_set_pass_flags(uint8_t *payload, size_t n, bool first_in_pass, bool last_in_pass)
{
    uint32_t op;
    if (payload == NULL || n < sizeof op)
        return;
    memcpy(&op, payload, sizeof op);
    op &= ~(uint32_t)INFINIGPU_PASS_FLAG_MASK;
    if (!first_in_pass)
        op |= INFINIGPU_PASS_NOT_FIRST;
    if (!last_in_pass)
        op |= INFINIGPU_PASS_NOT_LAST;
    memcpy(payload, &op, sizeof op);
}

size_t infinigpu_encode_forwarded_cmdlist(
    uint8_t *out, size_t cap,
    uint32_t width, uint32_t height, const float bg[4], uint64_t scanout_addr,
    uint32_t color_format,
    const uint32_t *vspirv, uint32_t vspirv_words,
    const uint32_t *fspirv, uint32_t fspirv_words,
    const char *vertex_entry, const char *fragment_entry,
    uint32_t vertex_stride,
    const struct VertexAttrWire *attrs, uint32_t attr_count,
    const uint8_t *vertex_data, uint32_t vertex_data_len,
    const uint8_t *index_data, uint32_t index_data_len, uint32_t index_type,
    uint32_t topology, uint32_t depth_flags,
    const uint8_t *push_const, uint32_t push_const_len,
    const struct ForwardedUbo *ubos, uint32_t ubo_count,
    const uint8_t *ssbo, uint32_t ssbo_len, uint32_t ssbo_binding,
    const struct DrawCmdWire *draws, uint32_t draw_count,
    const struct TextureDescWire *texs, uint32_t tex_count, uint32_t tex_binding,
    const uint8_t *texpix, uint32_t texpix_len, uint32_t raster_flags,
    uint32_t color_write_mask);

/*
 * Resolve the forwarded raster_flags / depth_flags / topology from the bound pipeline's STATIC capture
 * and the command buffer's DYNAMIC values (EDS1, core Vulkan 1.3). For each state a bit in
 * `dynamic_mask & set_mask` (INFINIGPU_DYN_*) selects the dynamic value; otherwise the static one
 * stands. raster_flags/depth_flags are rebuilt from components (cull+front-face share raster_flags;
 * test/write/compare share depth_flags), and depth compare is packed only when test or write is on (so
 * a lone compare-op set can't force a depth buffer). Inputs are already normalized to wire form:
 * `dyn_cull` is a 0..3 cull value, `dyn_front_cw`/`dyn_depth_test`/`dyn_depth_write` are booleans (0/1),
 * `dyn_depth_compare` is a 0..7 compare value, `dyn_topo` is a wire topology. Pure (no Vulkan headers) so
 * the off-VM conformance test can pin the resolve logic. Outputs must be non-NULL.
 */
void infinigpu_resolve_forwarded_state(
    uint32_t static_raster, uint32_t static_depth, uint32_t static_topo,
    uint32_t dynamic_mask, uint32_t set_mask,
    uint32_t dyn_cull, uint32_t dyn_front_cw,
    uint32_t dyn_depth_test, uint32_t dyn_depth_write, uint32_t dyn_depth_compare,
    uint32_t dyn_topo,
    uint32_t *out_raster, uint32_t *out_depth, uint32_t *out_topo);

#endif /* INFINIGPU_FORWARDED_H */
