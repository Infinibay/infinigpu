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
 * and 84 B in 0.17 (color_write_mask). DrawCmdWire grew to 48 B in 0.17 (the per-draw scissor). */
_Static_assert(sizeof(struct ForwardedCmdListTail) == 84, "ForwardedCmdListTail is 84 bytes");
_Static_assert(sizeof(struct VertexAttrWire) == 12, "VertexAttrWire is 12 bytes");
_Static_assert(sizeof(struct DrawCmdWire) == 48, "DrawCmdWire is 48 bytes");
_Static_assert(sizeof(struct TextureDescWire) == 20, "TextureDescWire is 20 bytes"); /* 0.16: + format */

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
    const uint8_t *index_data, uint32_t index_data_len, uint32_t index_type,
    uint32_t topology, uint32_t depth_flags,
    const uint8_t *push_const, uint32_t push_const_len,
    const struct ForwardedUbo *ubos, uint32_t ubo_count,
    const uint8_t *ssbo, uint32_t ssbo_len, uint32_t ssbo_binding,
    const struct DrawCmdWire *draws, uint32_t draw_count,
    const struct TextureDescWire *texs, uint32_t tex_count, uint32_t tex_binding,
    const uint8_t *texpix, uint32_t texpix_len, uint32_t raster_flags,
    uint32_t color_write_mask)
{
	const size_t vbytes = (size_t)vspirv_words * 4u;
	const size_t fbytes = (size_t)fspirv_words * 4u;
	const size_t velen = strlen(vertex_entry) + 1u; /* incl. NUL */
	const size_t felen = strlen(fragment_entry) + 1u;
	const size_t attrs_bytes = (size_t)attr_count * sizeof(struct VertexAttrWire);
	const size_t draws_bytes = (size_t)draw_count * sizeof(struct DrawCmdWire);
	const size_t texs_bytes = (size_t)tex_count * sizeof(struct TextureDescWire);

	/* Self-describing UBO block (ABI 0.14): ubo_count records, each an 8-byte header (binding, len)
	 * followed by `len` bytes. `ubo_bytes` is the total on-wire size (headers + data). */
	size_t ubo_bytes = 0;
	for (uint32_t i = 0; i < ubo_count; i++)
		ubo_bytes += 8u + (size_t)ubos[i].len;

	/* A command list carries at least one draw. It is either a MESH (a vertex buffer: stride>0 with
	 * vertex bytes) or a BUFFERLESS draw (gl_VertexIndex pulling from a UBO, like vkcube: stride==0 AND
	 * vertex_data_len==0). Reject a degenerate list (no draw) or the mixed case (exactly one of
	 * stride/data is zero) — mirrors the host's decode_forwarded_cmdlist guard. */
	if (draw_count == 0u || (vertex_stride == 0u) != (vertex_data_len == 0u))
		return 0;

	const size_t total = sizeof(struct VulkanWorkload) + sizeof(struct ForwardedCmdListTail) +
	                     attrs_bytes + draws_bytes + texs_bytes + vbytes + fbytes +
	                     (size_t)vertex_data_len + (size_t)index_data_len + velen + felen +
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
	memcpy(out + o, &tail, sizeof tail);
	o += sizeof tail;

	/* Sections in the order the host decoder reads them: attrs, draws, texdescs, vSPIR-V, fSPIR-V,
	 * vertex data, index data, vertex entry, fragment entry, push constants, UBO bytes, SSBO bytes,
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
	memcpy(out + o, vspirv, vbytes);
	o += vbytes;
	memcpy(out + o, fspirv, fbytes);
	o += fbytes;
	memcpy(out + o, vertex_data, vertex_data_len);
	o += vertex_data_len;
	if (index_data_len) {
		memcpy(out + o, index_data, index_data_len);
		o += index_data_len;
	}
	memcpy(out + o, vertex_entry, velen);
	o += velen;
	memcpy(out + o, fragment_entry, felen);
	o += felen;
	if (push_const_len) {
		memcpy(out + o, push_const, push_const_len);
		o += push_const_len;
	}
	/* UBO block: ubo_count self-describing records — [binding u32][len u32][len bytes] each — at the
	 * same wire position the single UBO occupied pre-0.14. Written little-endian by field so it matches
	 * the host's zerocopy read of two u32 headers per record. */
	for (uint32_t i = 0; i < ubo_count; i++) {
		uint32_t hdr[2] = { ubos[i].binding, ubos[i].len };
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
