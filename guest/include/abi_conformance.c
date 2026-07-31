/* Cross-language ABI conformance: the C view (generated from infinigpu-abi by
 * cbindgen) must have the exact byte layout the Rust side asserts. Compile with:
 *   cc -std=c11 -I guest/include guest/include/abi_conformance.c -o /tmp/abiconf
 * A build failure here means the Rust ABI and the generated C header drifted.
 * Mirrors infiniservice's cross-language HMAC test. */
#include <stddef.h>
#include "infinigpu_abi.h"

_Static_assert(sizeof(struct Descriptor) == 32, "Descriptor size");
_Static_assert(offsetof(struct Descriptor, seqno) == 16, "Descriptor.seqno offset");

_Static_assert(sizeof(struct MsgHeader) == 8, "MsgHeader size");

_Static_assert(sizeof(struct SubmitCmd) == 40, "SubmitCmd size");
_Static_assert(offsetof(struct SubmitCmd, seqno) == 16, "SubmitCmd.seqno offset");
_Static_assert(offsetof(struct SubmitCmd, out_fence) == 32, "SubmitCmd.out_fence offset");

_Static_assert(sizeof(struct ClearPresent) == 32, "ClearPresent size");
_Static_assert(offsetof(struct ClearPresent, rgba) == 8, "ClearPresent.rgba offset");
_Static_assert(offsetof(struct ClearPresent, scanout_addr) == 24, "ClearPresent.scanout_addr offset");

_Static_assert(sizeof(struct ScanoutPresent) == 24, "ScanoutPresent size");
_Static_assert(offsetof(struct ScanoutPresent, scanout_addr) == 16, "ScanoutPresent.scanout_addr offset");

/* ScanoutPresentDamaged is a ScanoutPresent superset: same prefix + scanout_addr@16,
 * with a trailing damage rect (dx,dy,dw,dh). The shared prefix MUST stay byte-identical. */
_Static_assert(sizeof(struct ScanoutPresentDamaged) == 40, "ScanoutPresentDamaged size");
_Static_assert(offsetof(struct ScanoutPresentDamaged, scanout_addr) == 16, "ScanoutPresentDamaged.scanout_addr offset");
_Static_assert(offsetof(struct ScanoutPresentDamaged, dx) == 24, "ScanoutPresentDamaged.dx offset");
_Static_assert(offsetof(struct ScanoutPresentDamaged, dh) == 36, "ScanoutPresentDamaged.dh offset");

/* CursorUpdate: 48 bytes, padding-free — the cursor-plane sideband body (ABI 0.3). */
_Static_assert(sizeof(struct CursorUpdate) == 48, "CursorUpdate size");
_Static_assert(offsetof(struct CursorUpdate, pos_x) == 8, "CursorUpdate.pos_x offset");
_Static_assert(offsetof(struct CursorUpdate, hot_x) == 16, "CursorUpdate.hot_x offset");
_Static_assert(offsetof(struct CursorUpdate, pitch) == 24, "CursorUpdate.pitch offset");
_Static_assert(offsetof(struct CursorUpdate, format) == 28, "CursorUpdate.format offset");
_Static_assert(offsetof(struct CursorUpdate, shape_ref) == 32, "CursorUpdate.shape_ref offset");
_Static_assert(offsetof(struct CursorUpdate, _reserved) == 40, "CursorUpdate._reserved offset");

_Static_assert(sizeof(struct ResourceCreateBlob) == 24, "ResourceCreateBlob size");
_Static_assert(sizeof(struct SetScanoutBlob) == 24, "SetScanoutBlob size");
_Static_assert(sizeof(struct ResourceFlush) == 24, "ResourceFlush size");
/* AttachBacking header + MemEntry array — RESOURCE_ATTACH_BACKING payload (ABI 0.4). */
_Static_assert(sizeof(struct AttachBacking) == 8, "AttachBacking size");
_Static_assert(sizeof(struct MemEntry) == 16, "MemEntry size");
_Static_assert(offsetof(struct MemEntry, length) == 8, "MemEntry.length offset");

/* VulkanWorkload — VULKAN_VENUSLIKE submit payload, Phase-0 own-remoting 3D (ABI 0.5). */
_Static_assert(sizeof(struct VulkanWorkload) == 40, "VulkanWorkload size");
_Static_assert(offsetof(struct VulkanWorkload, bg) == 16, "VulkanWorkload.bg offset");
_Static_assert(offsetof(struct VulkanWorkload, scanout_addr) == 32, "VulkanWorkload.scanout_addr offset");

/* ForwardedDrawTail — Phase-1 own-ICD bufferless forwarded draw (ABI 0.6). */
_Static_assert(sizeof(struct ForwardedDrawTail) == 24, "ForwardedDrawTail size");

/* ABI 0.24 SEGMENT BATCHING — the batch header. `data_offset` must stay at offset 4: the two
 * reserved words after it exist so a later field can be appended without moving it, which is what
 * keeps a decoder that reads only these two words working. The batch encoder in
 * infinigpu_forwarded.c writes the length array immediately after this struct, so its SIZE is what
 * places sub-payload 0. */
_Static_assert(sizeof(struct ForwardedBatchTail) == 16, "ForwardedBatchTail size");
_Static_assert(offsetof(struct ForwardedBatchTail, seg_count) == 0, "ForwardedBatchTail.seg_count offset");
_Static_assert(offsetof(struct ForwardedBatchTail, data_offset) == 4, "ForwardedBatchTail.data_offset offset");

/* Phase-2b forwarded command list — real mesh (ABI 0.8; grew to 52 B in 0.9 with push_const_len,
 * to 56 B in 0.10 with tex_count, to 68 B in 0.11 with ubo_len/ubo_binding/tex_binding, to 72 B in
 * 0.12 with raster_flags, to 80 B in 0.13 with ssbo_len/ssbo_binding, then to 84 B in 0.17 with
 * color_write_mask, to 100 B in 0.20 with the rect clear, to 120 B in 0.21 with blend_flags +
 * blend_constants[4], and to 128 B in 0.23 with the per-instance vertex stream instance_stride +
 * instance_data_len). The encoder in infinigpu_forwarded.c depends on these exact sizes so the
 * trailing sections land where the host decoder reads them. */
_Static_assert(sizeof(struct ForwardedCmdListTail) == 208, "ForwardedCmdListTail size");
/* 0.36: + the two per-stage specialization-constant counts and the shared data length (196 -> 208 B). */
_Static_assert(offsetof(struct ForwardedCmdListTail, vs_spec_count) == 196, "tail.vs_spec_count offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, fs_spec_count) == 200, "tail.fs_spec_count offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, spec_data_len) == 204, "tail.spec_data_len offset");
_Static_assert(sizeof(struct SpecConstWire) == 12, "SpecConstWire size");
_Static_assert(offsetof(struct SpecConstWire, offset) == 4, "SpecConstWire.offset offset");
_Static_assert(offsetof(struct SpecConstWire, size) == 8, "SpecConstWire.size offset");
/* ABI 0.34: the three transform-feedback counts (184 -> 196 B) and the two 16-byte trailing record
 * types they size. Both are all-u32, so the payload stays 4-aligned through them. */
_Static_assert(sizeof(struct XfbBufferWire) == 16, "XfbBufferWire size");
_Static_assert(sizeof(struct XfbIndirectDrawWire) == 16, "XfbIndirectDrawWire size");
_Static_assert(offsetof(struct ForwardedCmdListTail, xfb_count) == 184, "tail.xfb_count");
_Static_assert(offsetof(struct ForwardedCmdListTail, xfb_counter_count) == 188, "tail.xfb_counter_count");
_Static_assert(offsetof(struct ForwardedCmdListTail, xfb_indirect_count) == 192, "tail.xfb_indirect_count");
/* ABI 0.33: stencil_flags + two StencilFaceWire faces + raster_flags2 (144 -> 184 B). The faces are
 * all-u32 so the tail stays padding-free and the trailing arrays stay 4-aligned. */
_Static_assert(sizeof(struct StencilFaceWire) == 16, "StencilFaceWire size");
_Static_assert(_Alignof(struct StencilFaceWire) == 4, "StencilFaceWire align");
_Static_assert(offsetof(struct ForwardedCmdListTail, stencil_flags) == 144, "tail.stencil_flags");
_Static_assert(offsetof(struct ForwardedCmdListTail, stencil_front) == 148, "tail.stencil_front");
_Static_assert(offsetof(struct ForwardedCmdListTail, stencil_back) == 164, "tail.stencil_back");
_Static_assert(offsetof(struct ForwardedCmdListTail, raster_flags2) == 180, "tail.raster_flags2");
/* ABI 0.32 MULTIPLE RENDER TARGETS: the tail grew `extra_color_count` and a ColorAttachmentWire
 * array now follows the texdescs. The record is all-u32 plus a 4-aligned float quad, so it is
 * padding-free and keeps the fixed-array region 4-aligned. */
_Static_assert(sizeof(struct ColorAttachmentWire) == 48, "ColorAttachmentWire size");
_Static_assert(_Alignof(struct ColorAttachmentWire) == 4, "ColorAttachmentWire align");
_Static_assert(offsetof(struct ColorAttachmentWire, res_id) == 0, "ColorAttachmentWire.res_id");
_Static_assert(offsetof(struct ColorAttachmentWire, row_pitch) == 16, "ColorAttachmentWire.row_pitch");
_Static_assert(offsetof(struct ColorAttachmentWire, blend_flags) == 24, "ColorAttachmentWire.blend_flags");
_Static_assert(offsetof(struct ColorAttachmentWire, clear) == 32, "ColorAttachmentWire.clear");
_Static_assert(offsetof(struct ForwardedCmdListTail, input_flags) == 136, "ForwardedCmdListTail.input_flags offset");
/* ABI 0.25 appended raster_samples — the MSAA count behind desktop GL 3.1 (Mesa gates ver_3_0 on
 * MaxSamples >= 4, src/mesa/main/version.c:272). Appended after the last 0.23 field, so every offset
 * above is unmoved and an older prefix still parses identically. */
_Static_assert(offsetof(struct ForwardedCmdListTail, raster_samples) == 128, "ForwardedCmdListTail.raster_samples offset");
/* ABI 0.28 appended polygon_mode — VkPolygonMode verbatim, so `fillModeNonSolid` can be advertised
 * truthfully (zink lists it among its BASE requirements). */
_Static_assert(offsetof(struct ForwardedCmdListTail, polygon_mode) == 132, "ForwardedCmdListTail.polygon_mode offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, vertex_stride) == 16, "ForwardedCmdListTail.vertex_stride offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, draw_count) == 36, "ForwardedCmdListTail.draw_count offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, push_const_len) == 48, "ForwardedCmdListTail.push_const_len offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, tex_count) == 52, "ForwardedCmdListTail.tex_count offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, ubo_len) == 56, "ForwardedCmdListTail.ubo_len offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, ubo_count) == 60, "ForwardedCmdListTail.ubo_count offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, tex_binding) == 64, "ForwardedCmdListTail.tex_binding offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, raster_flags) == 68, "ForwardedCmdListTail.raster_flags offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, ssbo_len) == 72, "ForwardedCmdListTail.ssbo_len offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, ssbo_binding) == 76, "ForwardedCmdListTail.ssbo_binding offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, color_write_mask) == 80, "ForwardedCmdListTail.color_write_mask offset");
/* 0.20: + the rect clear (84→100 B). clear_w == 0 ⇒ no rect clear, so a zero-filled tail is pre-0.20. */
_Static_assert(offsetof(struct ForwardedCmdListTail, clear_x) == 84, "ForwardedCmdListTail.clear_x offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, clear_w) == 92, "ForwardedCmdListTail.clear_w offset");
/* 0.21: + blend_flags and the four blend_constants floats (100→120 B). blend_flags == 0 ⇒ the
 * constants are ABSENT and the host uses (0,0,0,0) — the value it implicitly blended against before —
 * so a zero-filled tail is pre-0.21 behaviour. [f32; 4] is 4-aligned, so nothing padded. */
_Static_assert(offsetof(struct ForwardedCmdListTail, blend_flags) == 100, "ForwardedCmdListTail.blend_flags offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, blend_constants) == 104, "ForwardedCmdListTail.blend_constants offset");
/* 0.23: + the PER-INSTANCE vertex stream (120→128 B). instance_stride == 0 ⇒ no instance stream at all
 * (every attribute is per-vertex, only binding 0 is bound) — the pre-0.23 layout byte for byte. Zero is
 * a legitimate "absent" spelling here because the stride is SYNTHESIZED by the gather (>= 4 whenever one
 * per-instance attribute exists), so it is not a value a present stream can take — the same convention
 * vertex_stride == 0 already uses for "bufferless". */
_Static_assert(offsetof(struct ForwardedCmdListTail, instance_stride) == 120, "ForwardedCmdListTail.instance_stride offset");
_Static_assert(offsetof(struct ForwardedCmdListTail, instance_data_len) == 124, "ForwardedCmdListTail.instance_data_len offset");
/* 0.23: + flags (12 -> 16 B) — which vertex-input STREAM the attribute reads. 0 ⇒ per-vertex binding 0,
 * which is the only thing this wire could express before, so a zero-filled attr is unchanged. */
_Static_assert(sizeof(struct VertexAttrWire) == 16, "VertexAttrWire size");
_Static_assert(offsetof(struct VertexAttrWire, flags) == 12, "VertexAttrWire.flags offset");
/* 0.17: + the per-draw scissor rect (was 32 B); 0.22: + the per-draw depth range and its draw_flags
 * marker (48 -> 60 B); 0.23: + first_instance (60 -> 64 B). Every earlier field keeps its offset, so
 * only the draw array's STRIDE moved — and that stride is carved before every trailing blob, so a
 * disagreement shifts the SPIR-V too. */
_Static_assert(sizeof(struct DrawCmdWire) == 64, "DrawCmdWire size");
_Static_assert(offsetof(struct DrawCmdWire, vp_x) == 16, "DrawCmdWire.vp_x offset");
_Static_assert(offsetof(struct DrawCmdWire, sc_x) == 32, "DrawCmdWire.sc_x offset");
_Static_assert(offsetof(struct DrawCmdWire, vp_min_depth) == 48, "DrawCmdWire.vp_min_depth offset");
_Static_assert(offsetof(struct DrawCmdWire, vp_max_depth) == 52, "DrawCmdWire.vp_max_depth offset");
_Static_assert(offsetof(struct DrawCmdWire, draw_flags) == 56, "DrawCmdWire.draw_flags offset");
_Static_assert(offsetof(struct DrawCmdWire, first_instance) == 60, "DrawCmdWire.first_instance offset");
/* 0.16: + format (16→20 B); 0.19: + the guest-side (set, binding) the host routes the texture by
 * (20→28 B); 0.20: + the sampled view's component swizzle (28→32 B); 0.27: + the padded row stride
 * (32→36 B); 0.33: + the custom border colour VK_EXT_custom_border_color needs (36→52 B); 0.35: + the
 * array element inside the binding, which is what makes a descriptor array carryable (52→56 B). The
 * older prefix keeps every offset, so only the stride of the texdesc array moved. */
_Static_assert(sizeof(struct TextureDescWire) == 56, "TextureDescWire size");
_Static_assert(offsetof(struct TextureDescWire, data_len) == 8, "TextureDescWire.data_len offset");
_Static_assert(offsetof(struct TextureDescWire, sampler_flags) == 12, "TextureDescWire.sampler_flags offset");
_Static_assert(offsetof(struct TextureDescWire, format) == 16, "TextureDescWire.format offset");
_Static_assert(offsetof(struct TextureDescWire, set) == 20, "TextureDescWire.set offset");
_Static_assert(offsetof(struct TextureDescWire, binding) == 24, "TextureDescWire.binding offset");
_Static_assert(offsetof(struct TextureDescWire, swizzle) == 28, "TextureDescWire.swizzle offset");
_Static_assert(offsetof(struct TextureDescWire, row_pitch) == 32, "TextureDescWire.row_pitch offset");
_Static_assert(offsetof(struct TextureDescWire, border_color) == 36, "TextureDescWire.border_color offset");
_Static_assert(offsetof(struct TextureDescWire, element) == 52, "TextureDescWire.element offset");

int main(void) { return 0; }
