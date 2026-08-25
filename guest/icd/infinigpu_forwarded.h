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
/* Mirror of infinigpu_abi::wire::vk_op::FORWARDED_CMDLIST_BATCH (ABI 0.24 — SEGMENT BATCHING). One
 * payload carrying N complete CMDLIST/CMDLIST_LOAD sub-payloads, which the host records into ONE
 * command buffer and waits ONE fence for. See infinigpu_encode_batch_header below for the layout and
 * infinigpu_abi::wire::vk_op::FORWARDED_CMDLIST_BATCH for why it exists. */
#define INFINIGPU_VK_OP_FORWARDED_CMDLIST_BATCH 5u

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
/* DEPTH RESIDENCY (ABI 0.21): LOAD the depth attachment the host already holds for this render target
 * instead of clearing it to the far plane — the depth half of the colour load-op
 * (INFINIGPU_VK_OP_FORWARDED_CMDLIST_LOAD). Set from the guest render pass's pDepthAttachment->loadOp,
 * and always for the second and later SEGMENTS of one pass (a pass's depth clear belongs to its first
 * segment, exactly like its colour clear).
 *
 * ABI 0.18's pass residency only keeps depth WITHIN one guest render pass. Cogl puts every depth-state
 * change in its own render pass, so a depth-tested draw and the draw it must occlude land in two
 * different passes — each of them "first", each clearing depth — and no cross-draw depth comparison
 * could ever happen. This bit is what lets depth outlive a pass boundary.
 *
 * Clear ⇒ CLEAR, which is what every payload before this bit did, so it is ignore-safe. Bit 2 (bits 0–1
 * are TEST/WRITE, 4–6 the compare sub-field). Keep in sync with the Rust `depth_flags::LOAD`. */
#define INFINIGPU_DEPTH_LOAD 0x4u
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

/* Mirror of infinigpu_abi::wire::stencil_flags (ABI 0.33 — ForwardedCmdListTail.stencil_flags). TEST
 * is also the "the rest of the stencil block is authoritative" bit: clear ⇒ the host ignores both
 * StencilFaceWire faces and builds a depth-ONLY attachment, which is every pre-0.33 payload. */
#define INFINIGPU_STENCIL_TEST 0x1u
/* Stencil residency — LOAD what the host already holds for this target instead of clearing to 0. The
 * stencil half of INFINIGPU_DEPTH_LOAD, and a SEPARATE bit because a Cogl clip writes stencil in one
 * batch and tests it in a later one without caring about depth: the two aspects carry independent
 * load-ops in the guest render pass, and folding them would make a depth-clearing pass silently
 * discard a clip that is still live. */
#define INFINIGPU_STENCIL_LOAD 0x2u

/* Mirror of infinigpu_abi::wire::stencil_op — the VkStencilOp values verbatim, which is also
 * glStencilOp's order, so a capture site forwards VkStencilOpState without a translation table that
 * could drift. KEEP is 0, so a zero-filled face is "keep everything". */
#define INFINIGPU_STENCIL_OP_KEEP 0u
#define INFINIGPU_STENCIL_OP_MAX 7u
/* Bit positions inside StencilFaceWire.ops: fail | pass << 3 | depth_fail << 6 | compare << 9. */
#define INFINIGPU_STENCIL_PASS_SHIFT 3u
#define INFINIGPU_STENCIL_DEPTH_FAIL_SHIFT 6u
#define INFINIGPU_STENCIL_COMPARE_SHIFT 9u

/* Mirror of infinigpu_abi::wire::raster_flags2 (ABI 0.33). The overflow word for rasterization state
 * `raster_flags` has no bits left for — it has been full since 0.21 (4-29 blend equation, 30
 * BLEND_CUSTOM, 31 DEPTH_CLAMP). Every field's zero is the value the host used before 0.33. */
#define INFINIGPU_RASTER2_DISCARD 0x1u
/* Bit 1 is deliberately unused: primitiveRestartEnable rides INFINIGPU_INPUT_PRIMITIVE_RESTART (ABI
 * 0.30) and the host builds its input assembly from that, so a second channel could only disagree. */
#define INFINIGPU_RASTER2_LINE_MODE_SHIFT 2u
#define INFINIGPU_RASTER2_LINE_MODE_MASK 0x3u
/* Mirror of infinigpu_abi::wire::line_mode. DEFAULT (0) is "chain no
 * VkPipelineRasterizationLineStateCreateInfoEXT at all", i.e. the pre-0.33 behaviour. */
#define INFINIGPU_LINE_MODE_DEFAULT 0u
#define INFINIGPU_LINE_MODE_RECTANGULAR 1u
#define INFINIGPU_LINE_MODE_BRESENHAM 2u
#define INFINIGPU_LINE_MODE_RECTANGULAR_SMOOTH 3u

/* Mirror of infinigpu_abi::wire::vk_vformat (vertex-attribute formats). */
#define INFINIGPU_VFORMAT_R32_SFLOAT 0u
#define INFINIGPU_VFORMAT_R32G32_SFLOAT 1u
#define INFINIGPU_VFORMAT_R32G32B32_SFLOAT 2u
#define INFINIGPU_VFORMAT_R32G32B32A32_SFLOAT 3u
#define INFINIGPU_VFORMAT_R8G8B8A8_UNORM 4u
#define INFINIGPU_VFORMAT_R32_UINT 5u
/* ABI 0.26 — the integer and 16-bit families. Mirrors infinigpu_abi::wire::vk_vformat; see the note
 * there for why a missing format is not a cosmetic problem but a lost device. */
#define INFINIGPU_VFORMAT_R32_SINT 6u
#define INFINIGPU_VFORMAT_R32G32_UINT 7u
#define INFINIGPU_VFORMAT_R32G32_SINT 8u
#define INFINIGPU_VFORMAT_R32G32B32_UINT 9u
#define INFINIGPU_VFORMAT_R32G32B32_SINT 10u
#define INFINIGPU_VFORMAT_R32G32B32A32_UINT 11u
#define INFINIGPU_VFORMAT_R32G32B32A32_SINT 12u
#define INFINIGPU_VFORMAT_R16G16_SFLOAT 13u
#define INFINIGPU_VFORMAT_R16G16B16A16_SFLOAT 14u
#define INFINIGPU_VFORMAT_R16G16_SINT 15u
#define INFINIGPU_VFORMAT_R16G16B16A16_SINT 16u
#define INFINIGPU_VFORMAT_R16G16_UINT 17u
#define INFINIGPU_VFORMAT_R16G16B16A16_UINT 18u
#define INFINIGPU_VFORMAT_R16G16_UNORM 19u
#define INFINIGPU_VFORMAT_R16G16B16A16_UNORM 20u
#define INFINIGPU_VFORMAT_R16G16_SNORM 21u
#define INFINIGPU_VFORMAT_R16G16B16A16_SNORM 22u
#define INFINIGPU_VFORMAT_R8G8B8A8_SNORM 23u
#define INFINIGPU_VFORMAT_R8G8B8A8_UINT 24u
#define INFINIGPU_VFORMAT_R8G8B8A8_SINT 25u
#define INFINIGPU_VFORMAT_B8G8R8A8_UNORM 26u
#define INFINIGPU_VFORMAT_A2B10G10R10_UNORM_PACK32 27u

/* Mirror of infinigpu_abi::wire::polygon_mode (ABI 0.28 — ForwardedCmdListTail.polygon_mode). The
 * VkPolygonMode values verbatim, so the capture site can forward VkPipelineRasterizationStateCreateInfo
 * ::polygonMode without a translation table that could drift. */
#define INFINIGPU_POLYGON_MODE_FILL  0u
#define INFINIGPU_POLYGON_MODE_LINE  1u
#define INFINIGPU_POLYGON_MODE_POINT 2u
#define INFINIGPU_POLYGON_MODE_MAX   INFINIGPU_POLYGON_MODE_POINT

/* Mirror of infinigpu_abi::wire::input_flags (ABI 0.30 — ForwardedCmdListTail.input_flags).
 * PRIMITIVE_RESTART: the index equal to the index type's maximum (0xFFFF / 0xFFFFFFFF) ends the
 * current strip or fan rather than naming a vertex. Clear ⇒ disabled, which is what every payload
 * before 0.30 meant. Only the FIXED index is expressible — Vulkan restarts on the type's maximum and
 * nothing else, while GL lets the app choose one; zink already rewrites the index buffer when the
 * app's restart index is not the maximum, so one bit is enough. */
#define INFINIGPU_INPUT_PRIMITIVE_RESTART 0x1u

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
/* 16-bit-per-channel UNORM (ABI 0.21) — the three formats GL_EXT_texture_norm16 is made of, at 2/4/8
 * bytes per pixel. Advertising none of them meant zink never exposed the extension, so Cogl fell through
 * cogl_driver_gles2_pixel_format_to_gl's switch into g_assert_not_reached() ("code should not be
 * reached") on COGL_PIXEL_FORMAT_RGBA_16161616 and aborted its offscreen-texture-formats case.
 * The byte sizes are the thing to get right (a mis-sized copy is the classic failure here): they are
 * NOT the same as the same-width float tags 3/4/5 by coincidence — R16 is 2 B like R16F, RG16 is 4 B
 * like RG16F, RGBA16 is 8 B like RGBA16F. Keep in sync with `tex_format::bytes_per_pixel`. */
#define INFINIGPU_TEX_FORMAT_R16_UNORM 16u
#define INFINIGPU_TEX_FORMAT_R16G16_UNORM 17u
#define INFINIGPU_TEX_FORMAT_R16G16B16A16_UNORM 18u
/* ABI 0.25 — the two families behind DESKTOP GL 3.0/3.1. Both are conjuncts of Mesa's ver_3_0 gate
 * (src/mesa/main/version.c:287 EXT_texture_integer, :281 ARB_texture_compression_rgtc), and because
 * ver_3_1 = (ver_3_0 && …) they gated every desktop version above 2.1.
 *
 * 19/20: pure-integer RGBA32, 16 B/px. st probes these as RENDER TARGETS as well as textures
 * (st_extensions.c:787 is in `rendertarget_mapping`), which is why the ICD reports COLOR_ATTACHMENT for
 * them — and why the host must clear them through the uint32/int32 arm of VkClearColorValue and keep
 * blending off. */
#define INFINIGPU_TEX_FORMAT_R32G32B32A32_UINT 19u
#define INFINIGPU_TEX_FORMAT_R32G32B32A32_SINT 20u
/* 21-24: the RGTC/BC4/BC5 family — SAMPLED ONLY (st_extensions.c:843 is in `texture_mapping`, probed
 * with PIPE_BIND_SAMPLER_VIEW alone). These are the FIRST wire formats with no bytes-per-PIXEL: an
 * image is ceil(w/4)*ceil(h/4) blocks of 8 B (BC4) or 16 B (BC5). Every size for them must come from
 * infinigpu_tex_format_image_bytes(); vk_format_get_blocksize() returns the BLOCK size, not a pixel
 * size, so the usual `w * h * blocksize` gather arithmetic is 16x wrong for these. */
#define INFINIGPU_TEX_FORMAT_BC4_UNORM 21u
#define INFINIGPU_TEX_FORMAT_BC4_SNORM 22u
#define INFINIGPU_TEX_FORMAT_BC5_UNORM 23u
#define INFINIGPU_TEX_FORMAT_BC5_SNORM 24u
/* Sentinel returned by infinigpu_vkformat_to_tex_format() for a format the wire can't represent yet
 * (⇒ forward a placeholder rather than mis-tagging). Never sent on the wire. */
#define INFINIGPU_TEX_FORMAT_UNSUPPORTED 0xffffffffu

/* The wire namespace is shared by sampled textures and colour attachments. Tags 12/13 are valid
 * uncompressed sampled formats but cannot be rendered into; BC4/BC5 are sampled block formats.
 * Keep this predicate aligned with infinigpu_abi::wire::tex_format::is_color_target so the guest
 * refuses an unsupported target before issuing an ioctl the host must reject. */
static inline bool
infinigpu_tex_format_is_color_target(uint32_t tag)
{
   return tag <= INFINIGPU_TEX_FORMAT_R32G32B32A32_SINT &&
          tag != INFINIGPU_TEX_FORMAT_E5B9G9R9_UFLOAT &&
          tag != INFINIGPU_TEX_FORMAT_R8G8B8A8_SNORM;
}

/* Mirror of infinigpu_abi::wire::tex_swizzle (ABI 0.20 — TextureDescWire.swizzle). The sampled view's
 * VkImageViewCreateInfo::components, packed one byte per channel: r | g<<8 | b<<16 | a<<24. Each byte
 * is a VkComponentSwizzle value DIRECTLY (the same way the CULL field mirrors VkCullModeFlagBits), and
 * VK_COMPONENT_SWIZZLE_IDENTITY is 0 — which is what lets the whole word `0` mean "no swizzle" with NO
 * flag bit to announce it, unlike DESC_IDENTITY's (set, binding) where 0 is a legal value. A
 * zero-filled texdesc therefore samples unswizzled, exactly as every pre-0.20 payload did.
 *
 * Not carrying this dropped every GL swizzle: zink sets caps->texture_swizzle unconditionally and
 * routes them all through `components`, including the GL_ALPHA / GL_LUMINANCE / GL_LUMINANCE_ALPHA
 * emulation (an R8/RG8 image + a swizzle) and zink_clamp_void_swizzle's A = ONE for an alpha-less
 * texture — mutter's RGB background image. Keep in sync with the Rust `tex_swizzle` module and the
 * host's map_tex_swizzle. */
#define INFINIGPU_TEX_SWIZZLE_IDENTITY 0u
#define INFINIGPU_TEX_SWIZZLE_ZERO 1u
#define INFINIGPU_TEX_SWIZZLE_ONE 2u
#define INFINIGPU_TEX_SWIZZLE_R 3u
#define INFINIGPU_TEX_SWIZZLE_G 4u
#define INFINIGPU_TEX_SWIZZLE_B 5u
#define INFINIGPU_TEX_SWIZZLE_A 6u
#define INFINIGPU_TEX_SWIZZLE_R_SHIFT 0u
#define INFINIGPU_TEX_SWIZZLE_G_SHIFT 8u
#define INFINIGPU_TEX_SWIZZLE_B_SHIFT 16u
#define INFINIGPU_TEX_SWIZZLE_A_SHIFT 24u
#define INFINIGPU_TEX_SWIZZLE_CHANNEL_MASK 0xffu
#define INFINIGPU_TEX_SWIZZLE_PACK(r, g, b, a)                                    \
    ((((uint32_t)(r) & INFINIGPU_TEX_SWIZZLE_CHANNEL_MASK) << INFINIGPU_TEX_SWIZZLE_R_SHIFT) | \
     (((uint32_t)(g) & INFINIGPU_TEX_SWIZZLE_CHANNEL_MASK) << INFINIGPU_TEX_SWIZZLE_G_SHIFT) | \
     (((uint32_t)(b) & INFINIGPU_TEX_SWIZZLE_CHANNEL_MASK) << INFINIGPU_TEX_SWIZZLE_B_SHIFT) | \
     (((uint32_t)(a) & INFINIGPU_TEX_SWIZZLE_CHANNEL_MASK) << INFINIGPU_TEX_SWIZZLE_A_SHIFT))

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
/* ABI 0.33: the colour is in TextureDescWire.border_color, not one of the presets above. Emitted only
 * for a VkSamplerCustomBorderColorCreateInfoEXT whose colour is not one of the three. */
#define INFINIGPU_SAMPLER_BORDER_CUSTOM 3u
/* Texture-by-reference (ABI 0.14): pixels are NOT inline — reinterpret TextureDescWire.data_len as a
 * u32 res_id into the per-VM ResourceTable; the host reads the pixels from that blob's guest-backed
 * pages. This texture contributes 0 bytes to the trailing texpix region. Bit 5. Keep in sync with the
 * Rust `sampler_flags::PIXELS_BY_RESID`. */
#define INFINIGPU_SAMPLER_PIXELS_BY_RESID 0x20u
/* Bind by IDENTITY (ABI 0.19): TextureDescWire.set/.binding carry the (set, binding) THIS guest bound
 * the texture at, and the host routes it to the reflected sampler declared at that exact identity.
 * Clear ⇒ both words are ignored and the host keeps the pre-0.19 positional pairing (texture i → the
 * i-th declared sampler), which is the only ignore-safe reading since set 0 / binding 0 is itself a
 * legal identity. Positional was never a bijection: zink leaves sets bound across draws, so we forward
 * textures the pipeline never samples and ONE extra shifts every later texture onto the wrong sampler —
 * the item-6 desktop background sampling the 48x48 icon atlas magnified over 1920x1080. Bit 6. Keep in
 * sync with the Rust `sampler_flags::DESC_IDENTITY`. */
#define INFINIGPU_SAMPLER_DESC_IDENTITY 0x40u
/* PER-AXIS WRAP (ABI 0.21). INFINIGPU_SAMPLER_REPEAT / _CLAMP_TO_BORDER describe the U (s) axis; with
 * WRAP_V set, REPEAT_V / CLAMP_TO_BORDER_V describe V (t) independently. WRAP_V CLEAR ⇒ V MIRRORS U,
 * which is exactly what the wire meant before: the ICD captured only addressModeU and the host applied
 * that one mode to u, v and w.
 *
 * The marker bit is load-bearing, unlike ABI 0.20's swizzle. TextureDescWire did NOT change size in
 * 0.21, so an older texdesc is byte-compatible and no struct-size gate catches it — and "no V bits" is
 * itself a legal mode (clamp-to-edge), so a bare pair could not tell "V clamps" apart from "this
 * encoder never heard of per-axis wrap". Reading a pre-0.21 REPEAT-only texdesc as (repeat_s, clamp_t)
 * would silently change every wrapped texture.
 *
 * What it fixes: Cogl's wrap-modes conformance case builds (GL_REPEAT, GL_CLAMP_TO_EDGE) samplers and
 * their mirror; with one shared bit the T axis wrongly repeated. W is deliberately NOT carried: every
 * infinigpu image is VK_IMAGE_TYPE_2D and every sampled view VK_IMAGE_VIEW_TYPE_2D, so no sampler here
 * evaluates an R coordinate. Bits 7–9. Keep in sync with the Rust `sampler_flags`. */
#define INFINIGPU_SAMPLER_WRAP_V 0x80u
#define INFINIGPU_SAMPLER_REPEAT_V 0x100u
#define INFINIGPU_SAMPLER_CLAMP_TO_BORDER_V 0x200u

/* PER-FILTER SPLIT (ABI 0.29). INFINIGPU_SAMPLER_LINEAR describes magFilter; with FILTER_MIN set,
 * LINEAR_MIN describes minFilter independently. FILTER_MIN CLEAR ⇒ MIN MIRRORS MAG, which is exactly
 * what the wire meant before: the ICD captured only magFilter and the host set both filters from it.
 *
 * The marker bit is load-bearing for the same reason WRAP_V's is. TextureDescWire did NOT change size
 * in 0.29, so an older texdesc is byte-compatible and no struct-size gate catches it — and "no
 * LINEAR_MIN bit" is itself a legal mode (nearest minification), so a bare value bit could not tell
 * "min is nearest" apart from "this encoder never heard of a separate min filter".
 *
 * What it fixes: GL_TEXTURE_MIN_FILTER and GL_TEXTURE_MAG_FILTER are independent, and the ordinary
 * downscale pairing (LINEAR min, NEAREST mag) — along with its inverse — was replayed with the mag
 * filter on both, which aliases every minified texture. mipmapMode is deliberately NOT carried: this
 * driver backs level 0 only (mipLevels == 1 on every image it creates), so no sampler here selects
 * between levels. Bits 10–11. Keep in sync with the Rust `sampler_flags`. */
#define INFINIGPU_SAMPLER_FILTER_MIN 0x400u
#define INFINIGPU_SAMPLER_LINEAR_MIN 0x800u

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
/* Mirror of infinigpu_abi::wire::raster_flags::BLEND_BITS — every bit that describes BLENDING and
 * nothing else (BLEND, the six equation sub-fields in bits 4–30, and BLEND_CUSTOM). Cull mode, front
 * face and depth clamp are pass-level, so an extra colour attachment's blend_flags carry only these. */
#define INFINIGPU_RASTER_BLEND_BITS (INFINIGPU_RASTER_BLEND | 0x7ffffff0u)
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

/* Mirror of infinigpu_abi::wire::blend_flags (ABI 0.21 — ForwardedCmdListTail.blend_flags), the
 * companion word that says whether the four trailing blend_constants floats are authoritative.
 *
 * WHY THE FLAG EXISTS, when ABI 0.20's swizzle needed none: VK_COMPONENT_SWIZZLE_IDENTITY is literally
 * 0, so an all-zero swizzle word IS the no-op and nothing meaningful had to be told apart from absent.
 * Blend constants are the opposite — (0,0,0,0) is a perfectly legal constant colour (it is GL's own
 * glBlendColor default, and CONSTANT_COLOR x 0 is a real equation), so a zero quad cannot spell
 * absence. It happens to coincide with what the host rendered before only because
 * VkPipelineColorBlendStateCreateInfo::blendConstants defaults to zero, and pinning the wire's meaning
 * to that coincidence would break the day the host's fallback changed. Same spelling, same reason, as
 * INFINIGPU_COLOR_WRITE_SET. Clear ⇒ the host uses (0,0,0,0), i.e. the pre-0.21 render exactly.
 *
 * What it fixes: raster_flags has forwarded the FULL blend equation since ABI 0.15 with the
 * VkBlendFactor values verbatim — INCLUDING VK_BLEND_FACTOR_CONSTANT_COLOR/CONSTANT_ALPHA — while
 * vkCmdSetBlendConstants was an EMPTY STUB here and the constants rode nowhere. Cogl's blend-strings
 * case forwards raster_flags 0x401400ac (srcColor CONSTANT_COLOR, dstColor ZERO) and got #000000 where
 * #404040 was expected: a textbook advertise-without-honour. */
#define INFINIGPU_BLEND_CONSTANTS_SET 0x1u

/* Mirror of infinigpu_abi::wire::draw_flags (ABI 0.22 — DrawCmdWire.draw_flags): which of the
 * per-draw state carried alongside it is authoritative. One bit today, 31 free.
 *
 * DEPTH_RANGE_SET says DrawCmdWire.vp_min_depth/vp_max_depth (glDepthRange / VkViewport::minDepth,
 * maxDepth) are meaningful. It is a MARKER, not a sentinel, for the same reason
 * INFINIGPU_BLEND_CONSTANTS_SET is one: (0.0, 1.0) is the LEGAL default depth range, so absence cannot
 * be inferred from the value. It is also deliberately NOT hung off `vp_w == 0` — that already means
 * "no viewport rect, use the full render target", an independent fact, and a full-frame draw with a
 * custom depth range is well-formed. Clear ⇒ the host uses (0.0, 1.0), which is what every
 * vk::Viewport it built hardcoded before this field existed. */
#define INFINIGPU_DRAW_DEPTH_RANGE_SET 0x1u
/* ABI 0.34: this draw's vertex count comes from a transform-feedback counter buffer
 * (vkCmdDrawIndirectByteCountEXT / glDrawTransformFeedback), and DrawCmdWire::count is meaningless
 * for it. The parameters ride the submit's XfbIndirectDrawWire array, which names the draw index —
 * a host that finds the bit with no matching record must refuse rather than fall back to `count`. */
#define INFINIGPU_DRAW_INDIRECT_BYTE_COUNT 0x2u

/* Mirror of infinigpu_abi::wire::attr_flags (ABI 0.23 — VertexAttrWire.flags): which vertex-input
 * STREAM the attribute is fetched from. One bit today, 31 free.
 *
 * PER_INSTANCE says the attribute comes from the per-INSTANCE stream (binding 1, stride
 * ForwardedCmdListTail.instance_stride) at VK_VERTEX_INPUT_RATE_INSTANCE — one element per instance,
 * indexed by firstInstance + instance — instead of the per-vertex stream (binding 0).
 *
 * Unlike DEPTH_RANGE_SET/BLEND_CONSTANTS_SET this is NOT a "the value beside me is meaningful" marker:
 * it is the value. Clear ⇒ per-vertex, which is the only thing this wire could express before 0.23
 * (one binding, implicitly VK_VERTEX_INPUT_RATE_VERTEX), so a zero-filled attr decodes to exactly what
 * every pre-0.23 payload meant — the same reasoning that let the 0.20 swizzle skip a marker bit. */
#define INFINIGPU_ATTR_PER_INSTANCE 0x1u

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
/* ABI 0.21: VK_DYNAMIC_STATE_BLEND_CONSTANTS. Resolved in infinigpu_sync.c rather than in
 * infinigpu_resolve_forwarded_state — that resolver is a pure u32-in/u32-out function pinned by the
 * off-VM conformance crate, and four floats do not belong in its signature. The select itself is a
 * one-liner (dynamic value if the pipeline declared it dynamic AND the app set it, else the
 * pipeline's static blendConstants). */
#define INFINIGPU_DYN_BLEND_CONSTANTS (1u << 6)
/* ABI 0.30: VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE. Resolved in infinigpu_sync.c for the same
 * reason the blend constants are — a single bit's select is one line, and the pure resolver's
 * signature is pinned by the off-VM conformance crate. */
#define INFINIGPU_DYN_PRIMITIVE_RESTART (1u << 7)
/* ABI 0.33 stencil. Five separate bits rather than one because Vulkan gives each setter its own
 * VK_DYNAMIC_STATE_*: an app may declare STENCIL_TEST_ENABLE and STENCIL_REFERENCE dynamic while
 * leaving the ops and masks in the pipeline, and zink does exactly that shape for GL (glStencilFunc
 * changes the reference and compare mask per draw; glStencilOp changes the ops). Resolved in
 * infinigpu_sync.c for the same reason the blend constants are — the pure u32-in/u32-out resolver's
 * signature is pinned by the off-VM conformance crate and a stencil block does not belong in it. */
#define INFINIGPU_DYN_STENCIL_TEST (1u << 8)
#define INFINIGPU_DYN_STENCIL_OP (1u << 9)
#define INFINIGPU_DYN_STENCIL_COMPARE_MASK (1u << 10)
#define INFINIGPU_DYN_STENCIL_WRITE_MASK (1u << 11)
#define INFINIGPU_DYN_STENCIL_REFERENCE (1u << 12)
/* ABI 0.33: VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE. */
#define INFINIGPU_DYN_RASTER_DISCARD (1u << 13)

/* Wire structs whose bytes this encoder copies (defined in the generated infinigpu_abi.h). Only
 * pointers appear in the prototype, so a forward declaration keeps this header light. */
struct VertexAttrWire;
struct DrawCmdWire;
struct TextureDescWire;
struct SpecConstWire;
struct ColorAttachmentWire;
struct StencilFaceWire;
struct XfbBufferWire;
struct XfbIndirectDrawWire;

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
 * every channel), the pre-0.17 default. `blend_constants` (ABI 0.21) is the app's glBlendColor as four
 * floats; NULL ⇒ leave blend_flags/blend_constants zero, i.e. the field is ABSENT and the host uses
 * (0,0,0,0) — the pre-0.21 wire byte for byte. Returns the total byte length, or 0 if it would not fit `cap`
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
    uint32_t set;      /* ABI 0.31 — the descriptor set the guest bound this block at */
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

/* Mirror of infinigpu_abi::wire::color_att_flags (ABI 0.32 — ColorAttachmentWire.flags) and of
 * wire::MAX_EXTRA_COLOR_ATT.
 *
 * CLEAR is a MARKER, not a sentinel colour: (0,0,0,0) is a perfectly ordinary clear, so "clear to
 * transparent black" and "do not clear" cannot be the same bytes. Absent ⇒ the attachment is LOADED
 * from its own guest pages, which is both the spec answer for LOAD and the safe answer for
 * DONT_CARE. */
#define INFINIGPU_COLOR_ATT_CLEAR 0x1u
/* Attachment 0 plus 7 extras is the maxColorAttachments = 8 this driver advertises, which is the
 * OpenGL 3.1 minimum for GL_MAX_DRAW_BUFFERS. */
#define INFINIGPU_MAX_EXTRA_COLOR_ATT 7u

/* ABI 0.34: how many transform-feedback buffers one payload may carry. Exactly the
 * `maxTransformFeedbackBuffers = 4` the ICD advertises in infinigpu_physical_device.c — the two
 * numbers are the same promise and must not drift, or a capture would silently lose a stream the
 * driver said it would take. Counter buffers and counter-driven draws are bounded by the same value:
 * a counter belongs to a buffer, and a draw reads one counter. */
#define INFINIGPU_MAX_XFB_BUFFERS 4u

/* ABI 0.36: how many specialization constants ONE stage may carry, and the byte ceiling on the
 * combined data blob. Mirrors the wire's MAX_SPEC_CONSTS / MAX_SPEC_DATA — and the ICD's
 * INFINIGPU_MAX_SPEC_CONSTS / INFINIGPU_MAX_SPEC_DATA, which bound the same thing one layer up.
 *
 * 64 is far above what a real specialized shader uses (GSK declares three), so the cap is not a
 * budget: it is that the count arrives from the guest and an unbounded one is an unbounded
 * allocation. Both the ICD and this encoder REFUSE past it rather than truncate, because a module
 * compiled with some of its constants builds and runs and draws the wrong picture. */
#define INFINIGPU_MAX_SPEC_CONSTS_WIRE 64u
#define INFINIGPU_MAX_SPEC_DATA_WIRE 4096u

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
    /* ABI 0.23 PER-INSTANCE STREAM (binding 1). `instance_stride == 0` with a NULL/zero-length blob ⇒
     * no instance stream at all, which is the pre-0.23 payload byte for byte. Exactly one of the two
     * being zero is rejected, mirroring the vertex_stride/vertex_data_len rule. */
    uint32_t instance_stride,
    const uint8_t *instance_data, uint32_t instance_data_len,
    const uint8_t *index_data, uint32_t index_data_len, uint32_t index_type,
    uint32_t topology, uint32_t depth_flags,
    const uint8_t *push_const, uint32_t push_const_len,
    const struct ForwardedUbo *ubos, uint32_t ubo_count,
    const uint8_t *ssbo, uint32_t ssbo_len, uint32_t ssbo_binding,
    const struct DrawCmdWire *draws, uint32_t draw_count,
    const struct TextureDescWire *texs, uint32_t tex_count, uint32_t tex_binding,
    const uint8_t *texpix, uint32_t texpix_len, uint32_t raster_flags,
    uint32_t color_write_mask, const int32_t clear_rect[4],
    const float blend_constants[4],
    /* ABI 0.25 MULTISAMPLE. Plain sample count: 0/1 ⇒ single-sample (the pre-0.25 payload byte for
     * byte), otherwise 2 or 4. See ForwardedCmdListTail::raster_samples for what the host does with it. */
    uint32_t raster_samples,
    /* ABI 0.28 POLYGON MODE. VkPolygonMode verbatim (0 FILL / 1 LINE / 2 POINT) — the channel that
     * lets the ICD advertise `fillModeNonSolid` truthfully instead of rasterizing wireframe filled. */
    uint32_t polygon_mode, uint32_t input_flags,
    /* ABI 0.32 MULTIPLE RENDER TARGETS. `extras` is `extra_count` records for colour attachments
     * 1..N, in pColorAttachments order; NULL/0 ⇒ a single-target pass, which is what every payload
     * before 0.32 meant, so the bytes are unchanged. Attachment 0 is NOT here — it is the submit's
     * writeback target, named by `scanout_addr`/`width`/`height`/`color_format` above. */
    const struct ColorAttachmentWire *extras, uint32_t extra_count,
    /* ABI 0.33 STENCIL. `stencil_flags` is INFINIGPU_STENCIL_TEST (plus _LOAD for residency); the two
     * faces are the wire's StencilFaceWire and may be NULL when the flags carry no TEST, in which case
     * the block is zero-filled — the pre-0.33 payload byte for byte, and the host builds a depth-ONLY
     * attachment exactly as it did. Wire-typed like every other array here so the encoder stays a pure
     * byte layout with no knowledge of the ICD's internal state structs. */
    uint32_t stencil_flags,
    const struct StencilFaceWire *stencil_front, const struct StencilFaceWire *stencil_back,
    /* ABI 0.33 — the raster_flags overflow word: rasterizer discard, the primitive-restart PIPELINE
     * bit, and the 2-bit line mode. 0 ⇒ rasterization on, restart off, default line mode. */
    uint32_t raster_flags2,
    /* ABI 0.34 TRANSFORM FEEDBACK. Three trailing arrays, appended after the ColorAttachmentWire
     * records: the capture OUTPUT buffers, the COUNTER buffers, and the counter-driven draws. All
     * NULL/0 ⇒ no capture, which is what every payload before 0.34 meant, so the bytes are unchanged.
     * The buffers are named by REGISTER_BLOB res_id — capture is the first thing on this wire the
     * host WRITES, and reaching the guest's own pages is what makes the varyings visible without a
     * return channel. */
    const struct XfbBufferWire *xfb_out, uint32_t xfb_out_count,
    const struct XfbBufferWire *xfb_counters, uint32_t xfb_counter_count,
    const struct XfbIndirectDrawWire *xfb_indirect, uint32_t xfb_indirect_count,
    /* ABI 0.36 SPECIALIZATION CONSTANTS. Two record arrays (vertex stage then fragment stage) and
     * one data blob, appended after the transform-feedback records. `spec_data` is the vertex
     * stage's VkSpecializationInfo::pData immediately followed by the fragment stage's, each array's
     * offsets being relative to its OWN stage's slice. All NULL/0 ⇒ no specialization, which is what
     * every payload before 0.36 meant, so the bytes are unchanged.
     *
     * Dropping these compiled every module with its DEFAULT constants and reported nothing. GSK
     * ships one module per drawing op and specializes it per pipeline, so every GTK4 window drew its
     * titlebar with no background at all while the plain fill beside it was perfect. */
    const struct SpecConstWire *vs_spec, uint32_t vs_spec_count,
    const struct SpecConstWire *fs_spec, uint32_t fs_spec_count,
    const uint8_t *spec_data, uint32_t spec_data_len);

/* ---- ABI 0.24 SEGMENT BATCHING -------------------------------------------------------------- */

/* Largest number of segments one batch payload may carry. The length array is reserved for this many
 * up front (the encoder does not know the final count until it has finished appending), so it costs
 * 4 B each in every batch — 256 B, negligible next to a ~400 KiB payload. It also bounds the host's
 * per-batch bookkeeping (one descriptor pool + one geometry binding kept alive per segment until the
 * single fence). Measured live: a GNOME render pass averages ~8.7 segments, so 64 is headroom, not a
 * limit that bites in practice — and a pass with more simply ships as several batches. */
#define INFINIGPU_MAX_BATCH_SEGMENTS 64u

/* Byte offset of sub-payload 0 in a batch: the outer VulkanWorkload (40) + ForwardedBatchTail (16) +
 * the reserved length array. Everything before it is 4-aligned by construction, so this is too. */
#define INFINIGPU_BATCH_DATA_OFFSET \
    (sizeof(struct VulkanWorkload) + sizeof(struct ForwardedBatchTail) + \
     INFINIGPU_MAX_BATCH_SEGMENTS * 4u)

/* Round `n` up to the next multiple of 4 — sub-payloads must start 4-aligned so the host's zerocopy
 * struct reads of each one's VulkanWorkload/tail are aligned. A cmdlist payload's length is NOT a
 * multiple of 4 in general (the two entry-point names are NUL-terminated strings of any length), so
 * this padding is load-bearing, not cosmetic. */
#define INFINIGPU_BATCH_ALIGN(n) (((n) + 3u) & ~(size_t)3u)

/* Write the batch header for `seg_count` sub-payloads whose byte lengths are `seg_lens[]`, into the
 * first INFINIGPU_BATCH_DATA_OFFSET bytes of `out`. The caller has already encoded each sub-payload
 * with infinigpu_encode_forwarded_cmdlist at offset INFINIGPU_BATCH_DATA_OFFSET + Σ aligned lengths.
 *
 * The outer VulkanWorkload is what the guest KMD patches (it sees one ioctl and one target BO), so it
 * carries the authoritative width/height/scanout_addr; the sub-payloads keep their own op word (their
 * own load-op + pass-residency bits) and their own `bg`. Returns 0 if the header does not fit or the
 * count is out of range — the caller must then fall back to forwarding the segments one at a time,
 * which is byte-for-byte the ABI 0.23 wire. */
size_t infinigpu_encode_batch_header(uint8_t *out, size_t cap,
                                     uint32_t width, uint32_t height,
                                     uint32_t color_format,
                                     const uint32_t *seg_lens, uint32_t seg_count);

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
