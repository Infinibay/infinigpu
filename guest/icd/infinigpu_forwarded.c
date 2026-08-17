/* SPDX-License-Identifier: MIT
 *
 * Implementation of the forwarded-draw wire encoder (see infinigpu_forwarded.h). Uses the generated
 * wire-ABI structs (guest/include/infinigpu_abi.h) so the on-wire byte layout is the one the host
 * decoder expects; the _Static_asserts pin it the same way abi_conformance.c does.
 */
#include "infinigpu_forwarded.h"

#include <string.h>

#include "infinigpu_abi.h"

/* The two structs whose layout this encoder depends on must match the Rust ABI (host decoder reads
 * VulkanWorkload at offset 0 and ForwardedDrawTail immediately after). cbindgen pins them; assert
 * the sizes/offsets here too so a drift is a compile error in the guest build. */
_Static_assert(sizeof(struct VulkanWorkload) == 40, "VulkanWorkload is 40 bytes");
_Static_assert(sizeof(struct ForwardedDrawTail) == 24, "ForwardedDrawTail is 24 bytes");
_Static_assert(offsetof(struct VulkanWorkload, scanout_addr) == 32, "scanout_addr@32");
/* Phase-2b command-list structs — the cmdlist encoder copies these; drift is a compile error. The
 * tail grew to 52 B in ABI 0.9 (push_const_len), 56 B in 0.10 (tex_count), 68 B in 0.11
 * (ubo_len/ubo_binding/tex_binding), 72 B in 0.12 (raster_flags), 80 B in 0.13 (ssbo_len/ssbo_binding),
 * 84 B in 0.17 (color_write_mask), 100 B in 0.20 (the rect clear), 120 B in 0.21 (blend_flags + the
 * four blend_constants floats), 128 B in 0.23 (instance_stride + instance_data_len — the per-instance
 * vertex stream), 132 B in 0.25 (raster_samples — the MSAA count behind desktop GL 3.1), 136 B in 0.28
 * (polygon_mode), 140 B in 0.30 (input_flags — primitive restart) and 144 B in 0.32
 * (extra_color_count — the count of ColorAttachmentWire records carrying colour attachments 1..N) and
 * 184 B in 0.33 (stencil_flags + the two StencilFaceWire faces + raster_flags2, the overflow word for
 * the raster state raster_flags had no bits left for) and 196 B in 0.34 (the three transform-feedback
 * counts). DrawCmdWire grew to 48 B in 0.17 (the per-draw scissor), 60 B in 0.22 (the per-draw
 * depth range + its draw_flags marker) and 64 B in 0.23 (first_instance); VertexAttrWire to 16 B in 0.23
 * (the flags word naming the attribute's stream) — both arrays are memcpy'd wholesale, so their STRIDE
 * has to agree with the host or every trailing section shifts. */
_Static_assert(sizeof(struct ForwardedCmdListTail) == 216, "ForwardedCmdListTail is 216 bytes (set_count@208 + ssbo_count@212 since ABI 0.45)");
/* ABI 0.34: the transform-feedback record types are memcpy'd wholesale like every other trailing
 * array, so their STRIDE has to agree with the host or the sections after them shift. */
_Static_assert(sizeof(struct XfbBufferWire) == 16, "XfbBufferWire is 16 bytes");
_Static_assert(sizeof(struct XfbIndirectDrawWire) == 16, "XfbIndirectDrawWire is 16 bytes");
_Static_assert(sizeof(struct StencilFaceWire) == 16, "StencilFaceWire is 16 bytes");
/* ABI 0.32: the extra colour attachments ride as a fixed-stride array copied wholesale, so its
 * stride is the only thing that has to agree with the host — assert it here too. */
_Static_assert(sizeof(struct ColorAttachmentWire) == 48, "ColorAttachmentWire is 48 bytes");
_Static_assert(sizeof(struct VertexAttrWire) == 16, "VertexAttrWire is 16 bytes");
_Static_assert(sizeof(struct DrawCmdWire) == 64, "DrawCmdWire is 64 bytes");
/* TextureDescWire grew to 20 B in 0.16 (format), 28 B in 0.19 (the guest-side (set, binding) the host
 * routes the texture by), 32 B in 0.20 (the sampled view's component swizzle) and 36 B in 0.27 (the
 * padded row stride that lets an imported client window buffer be sampled at all) and 52 B in 0.33
 * (the custom border colour), each appended after
 * the previous last field. The array is memcpy'd wholesale below, so the stride is the only thing that
 * has to agree with the host — assert it. */
_Static_assert(sizeof(struct TextureDescWire) == 56, "TextureDescWire is 56 bytes");
/* ABI 0.24 batch header — the one struct added by segment batching. */
_Static_assert(sizeof(struct ForwardedBatchTail) == 16, "ForwardedBatchTail is 16 bytes");
_Static_assert(offsetof(struct ForwardedBatchTail, data_offset) == 4, "batch data_offset@4");

size_t infinigpu_encode_forwarded(uint8_t *out, size_t cap,
                                  uint32_t width, uint32_t height,
                                  const float bg[4], uint64_t scanout_addr,
                                  uint32_t color_format,
                                  uint32_t vertex_count, uint32_t topology,
                                  const uint32_t *vspirv, uint32_t vspirv_words,
                                  const uint32_t *fspirv, uint32_t fspirv_words,
                                  const char *vertex_entry, const char *fragment_entry)
{
	const size_t vbytes = (size_t)vspirv_words * 4u;
	const size_t fbytes = (size_t)fspirv_words * 4u;
	const size_t velen = strlen(vertex_entry) + 1u;   /* incl. NUL */
	const size_t felen = strlen(fragment_entry) + 1u;

	const size_t total = sizeof(struct VulkanWorkload) + sizeof(struct ForwardedDrawTail) +
	                     vbytes + fbytes + velen + felen;
	if (out == NULL || total > cap)
		return 0;

	size_t o = 0;

	struct VulkanWorkload wl;
	memset(&wl, 0, sizeof wl);
	wl.op = INFINIGPU_VK_OP_FORWARDED;
	wl.width = width;
	wl.height = height;
	wl.color_format = color_format; /* ABI 0.16: render-target format tag (0 = RGBA8 scanout default) */
	memcpy(wl.bg, bg, sizeof wl.bg); /* float[4] clear/background colour */
	wl.scanout_addr = scanout_addr;
	memcpy(out + o, &wl, sizeof wl);
	o += sizeof wl;

	struct ForwardedDrawTail tail;
	memset(&tail, 0, sizeof tail);
	tail.vertex_count = vertex_count;
	tail.topology = topology;
	tail.vertex_spirv_len = (uint32_t)vbytes;
	tail.fragment_spirv_len = (uint32_t)fbytes;
	tail.vertex_entry_len = (uint32_t)velen;
	tail.fragment_entry_len = (uint32_t)felen;
	memcpy(out + o, &tail, sizeof tail);
	o += sizeof tail;

	memcpy(out + o, vspirv, vbytes);
	o += vbytes;
	memcpy(out + o, fspirv, fbytes);
	o += fbytes;
	memcpy(out + o, vertex_entry, velen);
	o += velen;
	memcpy(out + o, fragment_entry, felen);
	o += felen;

	return o;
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
    /* ABI 0.28 POLYGON MODE. VkPolygonMode verbatim: 0 FILL / 1 LINE / 2 POINT. 0 is the pre-0.28
     * payload byte for byte; anything above POINT is clamped to FILL here so the wire only ever
     * carries a value the host agreed to, and the host still rejects out-of-range fail-closed. */
    uint32_t polygon_mode, uint32_t input_flags,
    const struct ColorAttachmentWire *extras, uint32_t extra_count,
    uint32_t stencil_flags,
    const struct StencilFaceWire *stencil_front, const struct StencilFaceWire *stencil_back,
    uint32_t raster_flags2,
    const struct XfbBufferWire *xfb_out, uint32_t xfb_out_count,
    const struct XfbBufferWire *xfb_counters, uint32_t xfb_counter_count,
    const struct XfbIndirectDrawWire *xfb_indirect, uint32_t xfb_indirect_count,
    const struct SpecConstWire *vs_spec, uint32_t vs_spec_count,
    const struct SpecConstWire *fs_spec, uint32_t fs_spec_count,
    const uint8_t *spec_data, uint32_t spec_data_len)
{
	const size_t vbytes = (size_t)vspirv_words * 4u;
	const size_t fbytes = (size_t)fspirv_words * 4u;
	/* NULL ⇒ no entry point at all, which only a clear-only segment may be (validated below). Every
	 * other payload names both, and a name is stored with its NUL. */
	const size_t velen = vertex_entry ? strlen(vertex_entry) + 1u : 0u;
	const size_t felen = fragment_entry ? strlen(fragment_entry) + 1u : 0u;
	const size_t attrs_bytes = (size_t)attr_count * sizeof(struct VertexAttrWire);
	const size_t draws_bytes = (size_t)draw_count * sizeof(struct DrawCmdWire);
	const size_t texs_bytes = (size_t)tex_count * sizeof(struct TextureDescWire);
	/* ABI 0.32: the extra colour attachments sit with the other fixed 4-aligned arrays, right after
	 * the texdescs — so a zero count leaves every later section at exactly the offset it had before
	 * MRT existed, which is what keeps a single-target payload byte-identical. */
	const size_t extras_bytes = (size_t)extra_count * sizeof(struct ColorAttachmentWire);
	/* ABI 0.34: the three transform-feedback arrays, all of 16-byte records so they keep the payload
	 * 4-aligned exactly as the attachment array before them does. */
	const size_t xfbo_bytes = (size_t)xfb_out_count * sizeof(struct XfbBufferWire);
	const size_t xfbc_bytes = (size_t)xfb_counter_count * sizeof(struct XfbBufferWire);
	const size_t xfbi_bytes = (size_t)xfb_indirect_count * sizeof(struct XfbIndirectDrawWire);
	/* ABI 0.36: the two specialization-record arrays, 12-byte records, so they keep the payload
	 * 4-aligned exactly as the arrays before them do. The data blob that follows is raw bytes and is
	 * therefore the LAST of the fixed-array region — anything appended after it would need its own
	 * alignment argument. */
	const size_t vspec_bytes = (size_t)vs_spec_count * sizeof(struct SpecConstWire);
	const size_t fspec_bytes = (size_t)fs_spec_count * sizeof(struct SpecConstWire);

	/* Self-describing UBO block (ABI 0.14): ubo_count records, each a 12-byte header (set, binding, len)
	 * followed by `len` bytes. `ubo_bytes` is the total on-wire size (headers + data). */
	size_t ubo_bytes = 0;
	for (uint32_t i = 0; i < ubo_count; i++)
		ubo_bytes += 12u + (size_t)ubos[i].len;   /* [set][binding][len] since ABI 0.31 */

	/* A command list carries at least one draw. It is either a MESH (a vertex buffer: stride>0 with
	 * vertex bytes) or a BUFFERLESS draw (gl_VertexIndex pulling from a UBO, like vkcube: stride==0 AND
	 * vertex_data_len==0). Reject a degenerate list (no draw) or the mixed case (exactly one of
	 * stride/data is zero) — mirrors the host's decode_forwarded_cmdlist guard.
	 *
	 * ABI 0.23: the per-INSTANCE stream obeys the identical paired rule. Both zero ⇒ no instance stream
	 * (the pre-0.23 wire); both non-zero ⇒ a real one; exactly one zero is malformed. Note a command list
	 * may now legitimately have NO per-vertex stream while having an instance one — that is precisely
	 * GSK, whose vertex shader derives its quad corners from gl_VertexIndex and reads every real input
	 * from per-instance attributes. */
	/* CLEAR-ONLY SEGMENT: the one shape with no draw. It carries a rect clear and NOTHING else — no
	 * shaders, no entry points, no streams — so an app that issues more clears in a render pass than
	 * a single segment can own (GSK paints its opaque fills as vkCmdClearAttachments, several per
	 * frame) can keep every one of them, in the order it issued them, on the GPU. Mirrors the host's
	 * decode_forwarded_cmdlist `clear_only` shape exactly; a payload that is short of a draw for any
	 * OTHER reason is still refused. */
	const bool clear_only = draw_count == 0u && vspirv_words == 0u && fspirv_words == 0u;
	if (clear_only &&
	    (clear_rect == NULL || clear_rect[2] <= 0 || clear_rect[3] <= 0 || vertex_stride != 0u ||
	     vertex_data_len != 0u || instance_stride != 0u || instance_data_len != 0u ||
	     index_data_len != 0u || attr_count != 0u || push_const_len != 0u || tex_count != 0u ||
	     ubo_count != 0u || ssbo_len != 0u || vertex_entry != NULL || fragment_entry != NULL))
		return 0;
	if (!clear_only && (draw_count == 0u || vspirv_words == 0u || fspirv_words == 0u))
		return 0;
	if ((vertex_stride == 0u) != (vertex_data_len == 0u) ||
	    (instance_stride == 0u) != (instance_data_len == 0u))
		return 0;
	/* Refuse rather than clamp: a payload that names more attachments than the wire carries is one
	 * this encoder cannot describe, and dropping the tail would silently lose a render target. */
	if (extra_count > INFINIGPU_MAX_EXTRA_COLOR_ATT || (extra_count > 0u && extras == NULL))
		return 0;
	/* Same rule for the transform-feedback arrays: a count with no array is malformed, and a count
	 * above what the driver ADVERTISES as maxTransformFeedbackBuffers is a payload this encoder
	 * cannot describe. Refusing beats dropping the tail — a capture missing a stream is a wrong
	 * answer delivered as a successful one. */
	if (xfb_out_count > INFINIGPU_MAX_XFB_BUFFERS || xfb_counter_count > INFINIGPU_MAX_XFB_BUFFERS ||
	    xfb_indirect_count > INFINIGPU_MAX_XFB_BUFFERS ||
	    (xfb_out_count > 0u && xfb_out == NULL) ||
	    (xfb_counter_count > 0u && xfb_counters == NULL) ||
	    (xfb_indirect_count > 0u && xfb_indirect == NULL))
		return 0;
	/* ABI 0.36, same rule again: a count with no array is malformed, and a count or blob past the cap
	 * is a payload this encoder cannot describe. Refuse — a module compiled with SOME of its
	 * constants builds, runs, and draws something nobody asked for. */
	if (vs_spec_count > INFINIGPU_MAX_SPEC_CONSTS_WIRE ||
	    fs_spec_count > INFINIGPU_MAX_SPEC_CONSTS_WIRE ||
	    spec_data_len > INFINIGPU_MAX_SPEC_DATA_WIRE ||
	    (vs_spec_count > 0u && vs_spec == NULL) ||
	    (fs_spec_count > 0u && fs_spec == NULL) ||
	    (spec_data_len > 0u && spec_data == NULL))
		return 0;

	const size_t total = sizeof(struct VulkanWorkload) + sizeof(struct ForwardedCmdListTail) +
	                     attrs_bytes + draws_bytes + texs_bytes + extras_bytes +
	                     xfbo_bytes + xfbc_bytes + xfbi_bytes +
	                     vspec_bytes + fspec_bytes + (size_t)spec_data_len + vbytes + fbytes +
	                     (size_t)vertex_data_len + (size_t)instance_data_len +
	                     (size_t)index_data_len + velen + felen +
	                     (size_t)push_const_len + ubo_bytes + (size_t)ssbo_len + (size_t)texpix_len;
	if (out == NULL || total > cap)
		return 0;

	size_t o = 0;

	struct VulkanWorkload wl;
	memset(&wl, 0, sizeof wl);
	wl.op = INFINIGPU_VK_OP_FORWARDED_CMDLIST;
	wl.width = width;
	wl.height = height;
	wl.color_format = color_format; /* ABI 0.16: render-target format tag (0 = RGBA8 scanout default) */
	memcpy(wl.bg, bg, sizeof wl.bg);
	wl.scanout_addr = scanout_addr;
	memcpy(out + o, &wl, sizeof wl);
	o += sizeof wl;

	struct ForwardedCmdListTail tail;
	memset(&tail, 0, sizeof tail);
	tail.vertex_spirv_len = (uint32_t)vbytes;
	tail.fragment_spirv_len = (uint32_t)fbytes;
	tail.vertex_entry_len = (uint32_t)velen;
	tail.fragment_entry_len = (uint32_t)felen;
	tail.vertex_stride = vertex_stride;
	tail.attr_count = attr_count;
	tail.vertex_data_len = vertex_data_len;
	/* ABI 0.23: 0/0 ⇒ no per-instance stream, which is every pre-0.23 payload byte for byte. Zero is a
	 * sound "absent" spelling because the stride is SYNTHESIZED by the caller's gather (the packed size
	 * of the per-instance attributes, hence >= 4 whenever one exists), not passed through from the app. */
	tail.instance_stride = instance_stride;
	tail.instance_data_len = instance_data_len;
	/* Normalise 0 to 1 so the host sees one spelling of "single sample"; both mean the same on the
	 * wire, and a pre-0.25 guest leaves the word zero. */
	tail.raster_samples = (raster_samples == 0u) ? 1u : raster_samples;
	tail.input_flags = input_flags;
	tail.polygon_mode = (polygon_mode <= INFINIGPU_POLYGON_MODE_MAX) ? polygon_mode
	                                                                : INFINIGPU_POLYGON_MODE_FILL;
	tail.index_data_len = index_data_len;
	tail.index_type = index_type;
	tail.draw_count = draw_count;
	tail.topology = topology;
	tail.depth_flags = depth_flags;
	tail.push_const_len = push_const_len;
	tail.tex_count = tex_count;
	tail.ubo_len = (uint32_t)ubo_bytes;
	tail.ubo_count = ubo_count;
	tail.tex_binding = tex_binding;
	tail.raster_flags = raster_flags;
	tail.ssbo_len = ssbo_len;
	tail.ssbo_binding = ssbo_binding;
	/* ABI 0.17: 0 ⇒ RGBA (the pre-0.17 host default), so a caller that doesn't know the field is
	 * byte-identical to before; INFINIGPU_COLOR_WRITE_SET is what makes "write nothing" expressible. */
	tail.color_write_mask = color_write_mask;
	/* ABI 0.32: zero ⇒ single-target, i.e. every pre-0.32 payload. */
	tail.extra_color_count = extra_count;
	/* ABI 0.33 STENCIL. The faces are copied only when the TEST bit is set, so a payload with no
	 * stencil test leaves the whole 36-byte block zero — which is the pre-0.33 shape's meaning and what
	 * makes the host build a depth-only attachment unchanged. A caller that sets TEST without supplying
	 * a face gets all-KEEP ops and zero masks, i.e. a test that changes nothing, rather than whatever
	 * the stack held. */
	tail.stencil_flags = stencil_flags;
	if ((stencil_flags & INFINIGPU_STENCIL_TEST) != 0u) {
		if (stencil_front != NULL)
			tail.stencil_front = *stencil_front;
		if (stencil_back != NULL)
			tail.stencil_back = *stencil_back;
	}
	/* ABI 0.33: 0 ⇒ rasterization on, primitive restart off, default line mode — the pre-0.33 host
	 * behaviour, so a caller that doesn't know the word is byte-identical to before. */
	tail.raster_flags2 = raster_flags2;
	/* ABI 0.34: all three zero ⇒ no capture, which is the pre-0.34 payload byte for byte. */
	tail.xfb_count = xfb_out_count;
	tail.xfb_counter_count = xfb_counter_count;
	tail.xfb_indirect_count = xfb_indirect_count;
	tail.vs_spec_count = vs_spec_count;
	tail.fs_spec_count = fs_spec_count;
	tail.spec_data_len = spec_data_len;
	/* ABI 0.20 rect clear: NULL or a zero width ⇒ leave the four words zero, which is "no rect clear"
	 * — the attachment's fate is the op word's load-op alone, exactly as before this field existed. */
	if (clear_rect != NULL && clear_rect[2] > 0 && clear_rect[3] > 0) {
		tail.clear_x = clear_rect[0];
		tail.clear_y = clear_rect[1];
		tail.clear_w = (uint32_t)clear_rect[2];
		tail.clear_h = (uint32_t)clear_rect[3];
	}
	/* ABI 0.21 blend constants (glBlendColor). NULL ⇒ leave both words zero: the field is ABSENT and
	 * the host uses (0,0,0,0). The marker is what makes an EXPLICIT (0,0,0,0) distinguishable from
	 * that — a zero quad is a legal constant colour, so unlike the 0.20 swizzle it cannot spell
	 * absence by itself. */
	if (blend_constants != NULL) {
		tail.blend_flags = INFINIGPU_BLEND_CONSTANTS_SET;
		memcpy(tail.blend_constants, blend_constants, sizeof tail.blend_constants);
	}
	memcpy(out + o, &tail, sizeof tail);
	o += sizeof tail;

	/* Sections in the order the host decoder reads them: attrs, draws, texdescs, vSPIR-V, fSPIR-V,
	 * vertex data, INSTANCE data (ABI 0.23), index data, vertex entry, fragment entry, push constants,
	 * UBO bytes, SSBO bytes,
	 * texture pixels. Each memcpy is guarded so a zero-length section with a NULL pointer isn't passed
	 * to memcpy (undefined behaviour). The texdescs are in the fixed-array region (after draws); the
	 * UBO and SSBO bytes are fixed-length blobs after the push constants (UBO then SSBO); the texture
	 * pixels are the trailing region. */
	if (attrs_bytes) {
		memcpy(out + o, attrs, attrs_bytes);
		o += attrs_bytes;
	}
	if (draws_bytes) {
		memcpy(out + o, draws, draws_bytes);
		o += draws_bytes;
	}
	if (texs_bytes) {
		memcpy(out + o, texs, texs_bytes);
		o += texs_bytes;
	}
	/* ABI 0.32: the extra colour attachments, immediately after the texdescs and before the SPIR-V —
	 * the last of the fixed 4-aligned arrays. */
	if (extras_bytes) {
		memcpy(out + o, extras, extras_bytes);
		o += extras_bytes;
	}
	/* ABI 0.34: the transform-feedback arrays follow the attachments, in the order the tail's three
	 * counts name them — outputs, counters, counter-driven draws — and before the SPIR-V. */
	if (xfbo_bytes) {
		memcpy(out + o, xfb_out, xfbo_bytes);
		o += xfbo_bytes;
	}
	if (xfbc_bytes) {
		memcpy(out + o, xfb_counters, xfbc_bytes);
		o += xfbc_bytes;
	}
	if (xfbi_bytes) {
		memcpy(out + o, xfb_indirect, xfbi_bytes);
		o += xfbi_bytes;
	}
	/* ABI 0.36: the specialization records, vertex stage then fragment stage, then the one data blob
	 * both index into — in that order, because the counts name them in that order and the blob's
	 * split point is implied by the vertex records' extent. */
	if (vspec_bytes) {
		memcpy(out + o, vs_spec, vspec_bytes);
		o += vspec_bytes;
	}
	if (fspec_bytes) {
		memcpy(out + o, fs_spec, fspec_bytes);
		o += fspec_bytes;
	}
	if (spec_data_len) {
		memcpy(out + o, spec_data, spec_data_len);
		o += spec_data_len;
	}
	/* Guarded for the same reason as the blobs below: a clear-only segment carries no shaders. */
	if (vbytes) {
		memcpy(out + o, vspirv, vbytes);
		o += vbytes;
	}
	if (fbytes) {
		memcpy(out + o, fspirv, fbytes);
		o += fbytes;
	}
	/* Guarded like every other blob: since ABI 0.23 a command list may legitimately carry NO per-vertex
	 * stream (vertex_data == NULL, len 0) while carrying a per-instance one, and memcpy(dst, NULL, 0) is
	 * undefined behaviour even though it copies nothing. */
	if (vertex_data_len) {
		memcpy(out + o, vertex_data, vertex_data_len);
		o += vertex_data_len;
	}
	/* ABI 0.23 per-INSTANCE stream, between the vertex data and the index data. */
	if (instance_data_len) {
		memcpy(out + o, instance_data, instance_data_len);
		o += instance_data_len;
	}
	if (index_data_len) {
		memcpy(out + o, index_data, index_data_len);
		o += index_data_len;
	}
	/* Same NULL rule as the vertex/instance blobs: a clear-only segment names no entry point, and
	 * memcpy(dst, NULL, 0) is undefined behaviour even though it copies nothing. */
	if (velen) {
		memcpy(out + o, vertex_entry, velen);
		o += velen;
	}
	if (felen) {
		memcpy(out + o, fragment_entry, felen);
		o += felen;
	}
	if (push_const_len) {
		memcpy(out + o, push_const, push_const_len);
		o += push_const_len;
	}
	/* UBO block: ubo_count self-describing records — [set u32][binding u32][len u32][len bytes]
	 * each (the leading `set` since ABI 0.31, so the host routes by identity rather than guessing) — at the
	 * same wire position the single UBO occupied pre-0.14. Written little-endian by field so it matches
	 * the host's zerocopy read of two u32 headers per record. */
	for (uint32_t i = 0; i < ubo_count; i++) {
		uint32_t hdr[3] = { ubos[i].set, ubos[i].binding, ubos[i].len };
		memcpy(out + o, hdr, sizeof hdr);
		o += sizeof hdr;
		if (ubos[i].len) {
			memcpy(out + o, ubos[i].data, ubos[i].len);
			o += ubos[i].len;
		}
	}
	if (ssbo_len) {
		/* SSBO blob: after the UBO bytes, before the trailing texture pixels — matches the host
		 * decoder's carve order (ubo_b, ssbo_b, then texture pixels). */
		memcpy(out + o, ssbo, ssbo_len);
		o += ssbo_len;
	}
	if (texpix_len) {
		memcpy(out + o, texpix, texpix_len);
		o += texpix_len;
	}

	return o;
}

size_t infinigpu_encode_batch_header(uint8_t *out, size_t cap,
                                     uint32_t width, uint32_t height,
                                     uint32_t color_format,
                                     const uint32_t *seg_lens, uint32_t seg_count)
{
	if (out == NULL || seg_lens == NULL || seg_count == 0u ||
	    seg_count > INFINIGPU_MAX_BATCH_SEGMENTS || cap < INFINIGPU_BATCH_DATA_OFFSET)
		return 0;

	/* Zero the WHOLE header region, not just the structs: the reserved tail of the length array is
	 * on the wire and a host that (wrongly) read past seg_count must find zeros, never stack junk. */
	memset(out, 0, INFINIGPU_BATCH_DATA_OFFSET);

	struct VulkanWorkload wl;
	memset(&wl, 0, sizeof wl);
	wl.op = INFINIGPU_VK_OP_FORWARDED_CMDLIST_BATCH;
	wl.width = width;
	wl.height = height;
	wl.color_format = color_format;
	/* `bg` and `scanout_addr` stay zero on the OUTER header: the clear colour is per-segment (only a
	 * pass's first segment owns a clear) and the KMD overwrites scanout_addr with the target BO's
	 * dma_addr, exactly as it does for a single-segment payload. */
	memcpy(out, &wl, sizeof wl);

	struct ForwardedBatchTail tail;
	memset(&tail, 0, sizeof tail);
	tail.seg_count = seg_count;
	tail.data_offset = (uint32_t)INFINIGPU_BATCH_DATA_OFFSET;
	memcpy(out + sizeof wl, &tail, sizeof tail);

	memcpy(out + sizeof wl + sizeof tail, seg_lens, (size_t)seg_count * sizeof(uint32_t));
	return INFINIGPU_BATCH_DATA_OFFSET;
}

void infinigpu_resolve_forwarded_state(
    uint32_t static_raster, uint32_t static_depth, uint32_t static_topo,
    uint32_t dynamic_mask, uint32_t set_mask,
    uint32_t dyn_cull, uint32_t dyn_front_cw,
    uint32_t dyn_depth_test, uint32_t dyn_depth_write, uint32_t dyn_depth_compare,
    uint32_t dyn_topo,
    uint32_t *out_raster, uint32_t *out_depth, uint32_t *out_topo)
{
	/* Override each state ONLY where the pipeline declared it dynamic AND the app actually set it
	 * (dynamic_mask & set_mask); everywhere else the pipeline's static capture stands. Rebuild
	 * raster_flags/depth_flags from components because several sub-fields share one word. This is the
	 * EDS1 resolve for DXVK/VKD3D; kept as a pure function so the conformance crate can test it. */
	const uint32_t dm = dynamic_mask & set_mask;

	uint32_t raster = static_raster;
	if (dm & (INFINIGPU_DYN_CULL_MODE | INFINIGPU_DYN_FRONT_FACE)) {
		/* Only the cull field and the front-face bit are dynamic; mutate them in place so every
		 * OTHER sub-field survives — blend enable (bit 3) and, since ABI 0.15, the full blend
		 * equation packed in bits 4–30. Rebuilding raster_flags from scratch (as this once did)
		 * silently dropped that equation whenever a pipeline mixed dynamic cull with custom blend. */
		if (dm & INFINIGPU_DYN_CULL_MODE) {
			raster &= ~(INFINIGPU_CULL_MASK << INFINIGPU_CULL_SHIFT);
			raster |= (dyn_cull & INFINIGPU_CULL_MASK) << INFINIGPU_CULL_SHIFT;
		}
		if (dm & INFINIGPU_DYN_FRONT_FACE) {
			raster &= ~INFINIGPU_RASTER_FRONT_FACE_CW;
			if (dyn_front_cw)
				raster |= INFINIGPU_RASTER_FRONT_FACE_CW;
		}
	}

	uint32_t depth = static_depth;
	if (dm & (INFINIGPU_DYN_DEPTH_TEST | INFINIGPU_DYN_DEPTH_WRITE | INFINIGPU_DYN_DEPTH_COMPARE)) {
		uint32_t dtest = (static_depth & INFINIGPU_DEPTH_TEST) ? 1u : 0u;
		uint32_t dwrite = (static_depth & INFINIGPU_DEPTH_WRITE) ? 1u : 0u;
		uint32_t dcmp = (static_depth >> INFINIGPU_DEPTH_COMPARE_SHIFT) & 0x7u;
		if (dm & INFINIGPU_DYN_DEPTH_TEST)
			dtest = dyn_depth_test ? 1u : 0u;
		if (dm & INFINIGPU_DYN_DEPTH_WRITE)
			dwrite = dyn_depth_write ? 1u : 0u;
		if (dm & INFINIGPU_DYN_DEPTH_COMPARE)
			dcmp = dyn_depth_compare & 0x7u;
		depth = 0;
		if (dtest)
			depth |= INFINIGPU_DEPTH_TEST;
		if (dwrite)
			depth |= INFINIGPU_DEPTH_WRITE;
		depth |= (dcmp << INFINIGPU_DEPTH_COMPARE_SHIFT);
	}
	/* Normalize: the host adds a depth attachment iff TEST|WRITE, so strip a lone compare-op. This
	 * makes the forwarded depth_flags nonzero iff depth is actually active for BOTH the dynamic rebuild
	 * above AND a static pass-through — e.g. a pipeline that carries a depth-stencil state with depth
	 * disabled but a non-default compareOp (which the capture now records so a dynamically-enabled test
	 * can read it) forwards as 0, exactly as a no-depth pipeline did before EDS1. */
	if (!(depth & (INFINIGPU_DEPTH_TEST | INFINIGPU_DEPTH_WRITE)))
		depth = 0;

	uint32_t topo = static_topo;
	if (dm & INFINIGPU_DYN_TOPOLOGY)
		topo = dyn_topo;

	*out_raster = raster;
	*out_depth = depth;
	*out_topo = topo;
}
