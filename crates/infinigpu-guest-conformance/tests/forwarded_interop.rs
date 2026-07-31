//! Cross-language forwarded-draw interop (Phase 1c): the **guest** serializes a `vk_op::FORWARDED`
//! payload with the C encoder the Mesa ICD's `driver_submit` uses
//! (`guest/icd/infinigpu_forwarded.c`); the **host** decodes it with the *tested*
//! `infinigpu_device::decode_forwarded`. If the guest's byte layout, field order, or length
//! encoding disagreed with the host by a single byte, the decode would drop it or return the wrong
//! fields. Proving it here verifies the guest half of the forwarded wire off-hardware — no guest VM,
//! before a line of the full Mesa ICD is written. Mirrors the PR4 ring interop (`interop.rs`).

use infinigpu_device::{decode_forwarded, decode_forwarded_cmdlist};
use infinigpu_guest_conformance as guest;

const CAP: usize = 64 * 1024 * 1024;
const SPIRV_MAGIC: u32 = 0x0723_0203;

/// ABI 0.16: the guest C encoder must place the render-target `color_format` in the `VulkanWorkload`
/// header (ex-`_pad`, offset 12) so the host renders an off-screen non-RGBA8 FBO in its own format.
/// Encode with an fp16 tag through BOTH C encoders and read the header back with the host struct.
#[test]
fn c_encoder_sets_render_target_color_format() {
    use infinigpu_abi::wire::tex_format;
    // VulkanWorkload layout: op(0) width(4) height(8) color_format(12) bg(16) scanout_addr(32).
    let cfmt = |p: &[u8]| u32::from_ne_bytes([p[12], p[13], p[14], p[15]]);
    let vspirv: [u32; 2] = [SPIRV_MAGIC, 0x1];
    let fspirv: [u32; 2] = [SPIRV_MAGIC, 0x2];
    let fmt = tex_format::R16G16B16A16_SFLOAT; // 5

    // Bufferless encoder.
    let p1 = guest::encode_forwarded(16, 16, [0.0; 4], 0, fmt, 3, 0, &vspirv, &fspirv, c"vs", c"fs");
    assert_eq!(cfmt(&p1), fmt, "bufferless encoder must carry the render-target format");

    // Command-list (mesh) encoder — bufferless variant (stride 0, no vertex data).
    let draws = [infinigpu_abi::wire::DrawCmdWire {
        count: 3, instance_count: 1, first: 0, vertex_offset: 0, vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0,
        sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0, vp_min_depth: 0.0, vp_max_depth: 0.0, draw_flags: 0, first_instance: 0 }];
    let p2 = guest::encode_forwarded_cmdlist(
        16, 16, [0.0; 4], 0, fmt, &vspirv, &fspirv, c"m", c"m", 0, &[], &[], /*instance*/ 0, &[], &[], false, 0, 0, &[],
        &draws, &[], &[], &[], 0, &[], 0, 0, 0, /*color_write_mask*/ 0, /*clear_rect*/ None,
        /*blend_constants*/ None,
        /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    );
    assert_eq!(cfmt(&p2), fmt, "cmdlist encoder must carry the render-target format");
    // A zero (default) tag stays zero — backward compatible with the pre-0.16 scanout path.
    let p3 = guest::encode_forwarded(16, 16, [0.0; 4], 0, 0, 3, 0, &vspirv, &fspirv, c"vs", c"fs");
    assert_eq!(cfmt(&p3), 0, "default RGBA8 tag round-trips as 0");
}

#[test]
fn c_encoder_bytes_decode_through_the_host_decoder() {
    // Distinct vertex/fragment blobs (different content AND length) + distinct entries + a
    // non-default topology/vertex_count, so any slot swap or field mis-placement surfaces.
    let vspirv: [u32; 3] = [SPIRV_MAGIC, 0x1111_1111, 0x2222_2222];
    let fspirv: [u32; 5] = [SPIRV_MAGIC, 0xA000, 0xB000, 0xC000, 0xD000];
    let payload = guest::encode_forwarded(
        320,
        200,
        [0.1, 0.2, 0.3, 1.0],
        0xDEAD_BEEF_0000,
        0, // color_format = RGBA8 (scanout default)
        5,
        1, // vk_topology::TRIANGLE_STRIP
        &vspirv,
        &fspirv,
        c"vs_entry",
        c"fs_entry_longer",
    );

    let owned = decode_forwarded(&payload, CAP).expect("C-encoded forwarded payload must decode");
    assert_eq!(owned.vertex_spirv, vspirv, "vertex SPIR-V survives the C→Rust round-trip");
    assert_eq!(owned.fragment_spirv, fspirv, "fragment SPIR-V survives (not swapped with vertex)");
    assert_eq!(owned.vertex_entry.as_c_str(), c"vs_entry");
    assert_eq!(owned.fragment_entry.as_c_str(), c"fs_entry_longer");
    assert_eq!(owned.vertex_count, 5);
    assert_eq!(owned.topology, 1);
}

#[test]
fn c_encoder_length_prefix_is_exact() {
    // The encoder must return exactly the header + tail + both blobs + both NUL-terminated names,
    // with nothing trailing — the host relies on the aggregate-length check to reject short input,
    // so an over-long payload from the guest would carry unvalidated tail bytes.
    let vspirv: [u32; 2] = [SPIRV_MAGIC, 0x1234];
    let fspirv: [u32; 2] = [SPIRV_MAGIC, 0x5678];
    let payload = guest::encode_forwarded(8, 8, [0.0; 4], 0, 0, 3, 0, &vspirv, &fspirv, c"a", c"bb");
    // 40 (VulkanWorkload) + 24 (ForwardedDrawTail) + 8 + 8 + 2 ("a\0") + 3 ("bb\0") = 85.
    assert_eq!(payload.len(), 40 + 24 + 8 + 8 + 2 + 3);
    assert!(decode_forwarded(&payload, CAP).is_some(), "exact-length payload decodes");
}

/// Phase-2b: the **guest** serializes a real mesh (`vk_op::FORWARDED_CMDLIST`) with the C encoder the
/// Mesa ICD's `driver_submit` uses (`infinigpu_encode_forwarded_cmdlist`); the **host** decodes it
/// with the tested `decode_forwarded_cmdlist`. Proves the command-list wire — the vertex-input
/// attributes, the multi-draw array with per-draw viewport + vertex_offset, the vertex/index buffers,
/// and both SPIR-V blobs — agrees byte-for-byte across C↔Rust, off-hardware, before the Mesa ICD
/// recording is wired up. A single-byte disagreement in field order or section placement would drop
/// the decode or scramble a field.
#[test]
fn c_cmdlist_encoder_decodes_through_the_host_decoder() {
    use infinigpu_abi::wire::{vk_vformat, DrawCmdWire, VertexAttrWire};

    let vspirv: [u32; 4] = [SPIRV_MAGIC, 0x1111_1111, 0x2222_2222, 0x3333_3333];
    let fspirv: [u32; 3] = [SPIRV_MAGIC, 0xAAAA_AAAA, 0xBBBB_BBBB];
    let attrs = [
        VertexAttrWire { location: 0, format: vk_vformat::R32G32_SFLOAT, offset: 0, flags: 0 },
        VertexAttrWire { location: 1, format: vk_vformat::R32G32B32_SFLOAT, offset: 8, flags: 0 },
    ];
    // 3 vertices × stride 20; a u16 index buffer with a non-trivial pattern. FOUR indices, not
    // three: draw 1 below is `firstIndex = 1, indexCount = 3`, and the host decoder bounds that
    // against the index buffer this same tail carries. The extra index is what makes the fixture
    // self-consistent — the same property a real guest has, since it packs the index span to fit
    // its draws.
    let vertex_data: Vec<u8> = (0u8..60).collect();
    let indices: [u16; 4] = [2, 0, 1, 2];
    let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
    // Two draws with distinct fields so a swap/mis-placement surfaces (per-draw viewport + offset).
    // Draw 0 leaves the scissor zeroed (ABI 0.17 "no scissor" ⇒ full render target, the pre-0.17
    // behaviour); draw 1 carries a real clip rect with a NEGATIVE origin, so a sign or offset slip in
    // the 48-byte DrawCmdWire surfaces here rather than as clipped pixels on the GPU.
    let draws = [
        DrawCmdWire { count: 3, instance_count: 1, first: 0, vertex_offset: 0, vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0 , vp_min_depth: 0.0, vp_max_depth: 0.0, draw_flags: 0, first_instance: 0 },
        DrawCmdWire { count: 3, instance_count: 4, first: 1, vertex_offset: -2, vp_x: 5.0, vp_y: 6.0, vp_w: 7.0, vp_h: 8.0, sc_x: -11, sc_y: 12, sc_w: 13, sc_h: 14,
            vp_min_depth: 0.5, vp_max_depth: 1.0, draw_flags: infinigpu_abi::wire::draw_flags::DEPTH_RANGE_SET, first_instance: 0 },
    ];

    // Depth: TEST | WRITE | (LESS_OR_EQUAL << COMPARE_SHIFT) — exercises the Phase-2d bitfield too.
    use infinigpu_abi::wire::{depth_compare, depth_flags, sampler_flags, tex_format, TextureDescWire};
    let df = depth_flags::pack(true, true, depth_compare::LESS_OR_EQUAL);
    // A 2×2 RGBA8 texture with nearest+clamp sampling (exercises the Phase-2c texdesc + pixel region).
    let texpix: Vec<u8> = vec![
        10, 20, 30, 40, /**/ 50, 60, 70, 80, /**/ 90, 100, 110, 120, /**/ 130, 140, 150, 160,
    ];
    // ABI 0.19: the texdesc also carries the (set, binding) the guest bound it at + DESC_IDENTITY —
    // the 20→28 B growth the C encoder's memcpy stride has to agree with byte-for-byte.
    let texs = [TextureDescWire {
        width: 2,
        height: 2,
        data_len: texpix.len() as u32,
        sampler_flags: sampler_flags::LINEAR | sampler_flags::DESC_IDENTITY, // linear, clamp
        format: tex_format::RGBA8_UNORM,
        set: 0,
        binding: 1,
        swizzle: 0,
        row_pitch: 0,
        // ABI 0.33: no CUSTOM border colour — the preset in `sampler_flags` is authoritative.
        border_color: [0.0; 4], element: 0,
    }];
    // A UBO at binding 0 composing with the texture at image@1 / sampler@2 (tex_binding=1) — exercises
    // the Phase-2c UBO byte blob (after push-const, before texpix) + the binding-composition fields.
    let ubo: Vec<u8> = (100u8..140).collect(); // 40 recognizable bytes
    // A read-only SSBO at binding 3 (distinct from UBO@0 and image@1/sampler@2) — exercises the Phase-2c
    // SSBO byte blob (after the UBO bytes, before texpix) + the binding-composition through the C encoder.
    let ssbo: Vec<u8> = (200u8..240).collect(); // 40 recognizable bytes
    let payload = guest::encode_forwarded_cmdlist(
        640,
        480,
        [0.1, 0.2, 0.3, 1.0],
        0xCAFE_0000,
        0, // color_format = RGBA8
        &vspirv,
        &fspirv,
        c"vmain",
        c"fmain",
        20,
        &attrs,
        &vertex_data,
        /*instance_stride*/ 0,
        /*instance_data*/ &[],
        &index_data,
        false,
        1, // vk_topology::TRIANGLE_STRIP
        df,
        &[9u8, 8, 7, 6, 5, 4, 3, 2], // push-constant bytes (a stand-in transform block)
        &draws,
        &texs,
        &texpix,
        &ubo,
        0, // ubo_binding
        &ssbo,
        3, // ssbo_binding
        1, // tex_binding (image@1, sampler@2)
        infinigpu_abi::wire::raster_flags::pack(infinigpu_abi::wire::cull_mode::BACK, true, true),
        // ABI 0.17: colour writes fully MASKED OFF — the Cogl clip-scaffolding case, and the one value
        // a bare 4-bit mask could not express (its zero has to mean RGBA). Proves `SET` survives.
        infinigpu_abi::wire::color_write_mask::pack(0),
        // ABI 0.20: a SCISSORED rect clear — the shape the load-op cannot express and the ICD used to
        // either over-clear or drop.
        Some([12, 34, 100, 50]),
        // ABI 0.21: blend constants (glBlendColor). These are now the LAST field of the 120-byte tail,
        // so if C and Rust disagreed on any earlier field's offset — including the 0.20 rect clear
        // above — these four floats would decode as garbage. Deliberately asymmetric and non-trivial so
        // a swapped channel or a half-word slip is legible.
        Some([0.25, 0.5, 0.75, 1.0]),
        /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    );

    let o = decode_forwarded_cmdlist(&payload, CAP).expect("C-encoded cmdlist must decode");
    assert_eq!(o.vertex_spirv, vspirv, "vertex SPIR-V survives C→Rust");
    assert_eq!(o.fragment_spirv, fspirv, "fragment SPIR-V survives (not swapped)");
    assert_eq!(o.vertex_entry.as_c_str(), c"vmain");
    assert_eq!(o.fragment_entry.as_c_str(), c"fmain");
    assert_eq!(o.topology, 1);
    let g = o.geometry.expect("cmdlist carries geometry");
    assert_eq!(g.vertex_stride, 20);
    assert_eq!(g.vertex_data, vertex_data, "vertex buffer round-trips");
    assert_eq!(g.index_data, index_data, "index buffer round-trips");
    assert!(!g.index_u32);
    assert_eq!(g.attrs.len(), 2);
    assert_eq!((g.attrs[0].location, g.attrs[0].format, g.attrs[0].offset), (0, vk_vformat::R32G32_SFLOAT, 0));
    assert_eq!((g.attrs[1].location, g.attrs[1].format, g.attrs[1].offset), (1, vk_vformat::R32G32B32_SFLOAT, 8));
    assert_eq!(g.draws.len(), 2, "multi-draw round-trips");
    assert_eq!(g.draws[1].instance_count, 4);
    assert_eq!(g.draws[1].first, 1);
    assert_eq!(g.draws[1].vertex_offset, -2, "signed vertex_offset survives");
    assert_eq!(g.draws[1].viewport, [5.0, 6.0, 7.0, 8.0], "per-draw viewport survives");
    assert_eq!(g.draws[0].scissor, [0, 0, 0, 0], "no scissor stays zeroed (⇒ full render target)");
    assert_eq!(g.draws[1].scissor, [-11, 12, 13, 14], "per-draw scissor survives, origin signed");
    let d = g.depth.expect("depth state decodes from depth_flags");
    assert!(d.test && d.write, "depth test+write survive the C→Rust round-trip");
    assert_eq!(d.compare, depth_compare::LESS_OR_EQUAL, "depth compare-op survives");
    assert_eq!(g.push_constants, [9, 8, 7, 6, 5, 4, 3, 2], "push-constant bytes survive C→Rust");
    assert_eq!(g.textures.len(), 1, "one texture decodes");
    let t = &g.textures[0];
    assert_eq!((t.width, t.height), (2, 2), "texture dims survive C→Rust");
    assert_eq!(t.rgba, texpix, "texture pixels survive C→Rust (trailing region placement)");
    assert!(t.linear && !t.repeat, "sampler flags survive (linear on, repeat off)");
    assert_eq!(g.tex_binding, 1, "tex_binding survives C→Rust (image@1 / sampler@2)");
    assert_eq!(g.uniforms.len(), 1, "one UBO decodes from the C→Rust round-trip");
    let u = &g.uniforms[0];
    assert_eq!(u.binding, 0, "ubo binding survives C→Rust");
    assert_eq!(u.bytes, ubo, "ubo bytes survive C→Rust (blob after push-const, before texpix)");
    let s = g.storage.expect("ssbo bytes decode to a storage buffer");
    assert_eq!(s.binding, 3, "ssbo binding survives C→Rust");
    assert_eq!(s.bytes, ssbo, "ssbo bytes survive C→Rust (blob after ubo, before texpix)");
    assert_eq!(
        g.raster_flags,
        infinigpu_abi::wire::raster_flags::pack(infinigpu_abi::wire::cull_mode::BACK, true, true),
        "raster_flags survives C→Rust (cull BACK / front-face CW / blend on)"
    );
    assert_eq!(
        g.color_write_mask, 0,
        "colorWriteMask == 0 (write nothing) survives C→Rust — it must NOT decay to RGBA"
    );
    // ABI 0.20: the rect clear survives, and the LAST field of the 100-byte tail landing correctly is
    // what proves the whole tail's offsets still agree between the C encoder and the Rust decoder.
    assert_eq!(
        g.clear_rect,
        Some([12, 34, 100, 50]),
        "rect clear survives C→Rust — a scissored clear the load-op cannot express"
    );
    // ABI 0.21: the blend constants survive, and being the LAST field of the 120-byte tail they are
    // what proves every earlier offset still agrees between the C encoder and the Rust decoder.
    assert_eq!(
        g.blend_constants,
        [0.25, 0.5, 0.75, 1.0],
        "blend constants survive C→Rust — without them every CONSTANT_* blend factor is zero"
    );
    // …and the depth LOAD bit is NOT set here (this payload's depth_flags carries only test/write/
    // compare), so depth still clears — the pre-0.21 default.
    assert!(!d.load, "depth_flags::LOAD absent ⇒ the host clears depth, as it always did");
}

/// ABI 0.20: a zero `clear_w` is the ABSENCE encoding — the load-op alone decides the attachment, i.e.
/// the pre-0.20 wire. Proves the new field is ignore-safe rather than needing a flag bit to disarm it.
#[test]
fn c_cmdlist_encoder_no_clear_rect_is_absent() {
    let vspirv = [0x0723_0203u32, 0x0001_0000, 0, 1, 0];
    let fspirv = [0x0723_0203u32, 0x0001_0000, 0, 2, 0];
    use infinigpu_abi::wire::DrawCmdWire;
    let attrs = [infinigpu_abi::wire::VertexAttrWire { location: 0, format: 0, offset: 0, flags: 0 }];
    let draws = [DrawCmdWire {
        count: 3, instance_count: 1, first: 0, vertex_offset: 0,
        vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0, vp_min_depth: 0.0, vp_max_depth: 0.0, draw_flags: 0, first_instance: 0 }];
    let vertex_data = vec![0u8; 12];
    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 4, &attrs, &vertex_data, /*instance*/ 0, &[], &[], false, 0, 0,
        &[], &draws, &[], &[], &[], 0, /*ssbo*/ &[], 0, /*tex_binding*/ 0, 0,
        /*color_write_mask*/ 0, /*clear_rect*/ None, /*blend_constants*/ None,
        /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    );
    let g = decode_forwarded_cmdlist(&payload, CAP).expect("decodes").geometry.expect("geometry");
    assert_eq!(g.clear_rect, None, "no rect clear ⇒ the load-op is the whole story (pre-0.20)");
}

/// **ABI 0.21 — the three no-size-change fields + the blend-constants absence rule, C↔Rust.**
///
/// The 0.21 tail growth (100 → 120 B) gates the whole payload on `negotiated_minor >= 21`, but three of
/// the four gaps ride in fields whose STRUCT size did not change (`depth_flags::LOAD`, the per-axis
/// sampler bits, the norm16 `tex_format` tags), so their compatibility has to be carried by the
/// encoding itself. This drives all of it through the real C encoder and the real host decoder.
#[test]
fn c_cmdlist_encoder_carries_the_abi_021_fields() {
    use infinigpu_abi::wire::{
        depth_compare, depth_flags, sampler_flags, tex_format, DrawCmdWire, TextureDescWire,
        VertexAttrWire,
    };
    let vspirv = [0x0723_0203u32, 0x0001_0000, 0, 1, 0];
    let fspirv = [0x0723_0203u32, 0x0001_0000, 0, 2, 0];
    let attrs = [VertexAttrWire { location: 0, format: 0, offset: 0, flags: 0 }];
    let draws = [DrawCmdWire {
        count: 3, instance_count: 1, first: 0, vertex_offset: 0,
        vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0, vp_min_depth: 0.0, vp_max_depth: 0.0, draw_flags: 0, first_instance: 0 }];
    let vertex_data = vec![0u8; 12];
    // GAP 3: an RGBA16 UNORM texture — 8 bytes per texel, NOT the 4 an RGBA8 reader would assume. A
    // 2x1 image is therefore 16 bytes, and the decoder validates `data_len == w*h*bpp` before it
    // carves the pixel region, so a wrong entry in `bytes_per_pixel` fails this outright rather than
    // silently mis-slicing. Pixels are recognizable little-endian u16s.
    let texpix: Vec<u8> = vec![
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, // texel 0 (R,G,B,A as u16)
        0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x00, // texel 1
    ];
    // GAP 2: the mixed sampler the old one-bit encoding could not express — REPEAT on U, CLAMP_TO_EDGE
    // on V. `pack_wrap_v` always sets the WRAP_V marker, which is what keeps "V clamps to edge"
    // distinguishable from "this encoder never heard of per-axis wrap".
    let texs = [TextureDescWire {
        width: 2,
        height: 1,
        data_len: texpix.len() as u32,
        sampler_flags: sampler_flags::REPEAT
            | sampler_flags::DESC_IDENTITY
            | sampler_flags::pack_wrap_v(false, false),
        format: tex_format::R16G16B16A16_UNORM,
        set: 0,
        binding: 3,
        swizzle: 0,
        row_pitch: 0,
        // ABI 0.33: no CUSTOM border colour — the preset in `sampler_flags` is authoritative.
        border_color: [0.0; 4], element: 0,
    }];
    // GAP 4: depth test + write + LOAD — the pass opened with a depth loadOp that is not CLEAR, so the
    // host must preserve whatever depth it already holds for this target.
    let df = depth_flags::pack(true, true, depth_compare::LESS) | depth_flags::LOAD;
    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 4, &attrs, &vertex_data, /*instance*/ 0, &[], &[], false, 0,
        df, &[], &draws, &texs, &texpix, &[], 0, /*ssbo*/ &[], 0, /*tex_binding*/ 3, 0,
        /*color_write_mask*/ 0, /*clear_rect*/ None,
        // GAP 1: an EXPLICIT all-zero constant colour. This is the case the marker bit exists for — it
        // renders identically to "absent" today, but the two must be distinguishable on the wire,
        // because (0,0,0,0) is a legal glBlendColor and not a sentinel.
        Some([0.0; 4]),
        /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    );
    let g = decode_forwarded_cmdlist(&payload, CAP).expect("decodes").geometry.expect("geometry");

    let d = g.depth.expect("depth state decodes");
    assert!(d.test && d.write, "test/write survive alongside the new LOAD bit");
    assert_eq!(d.compare, depth_compare::LESS, "the compare sub-field is undisturbed by LOAD");
    assert!(d.load, "depth_flags::LOAD survives C→Rust — depth outlives the render pass");

    let t = &g.textures[0];
    assert_eq!(t.format, tex_format::R16G16B16A16_UNORM, "the norm16 tag survives C→Rust");
    assert_eq!(t.rgba, texpix, "8 bytes/texel: a 2x1 RGBA16 image is 16 B, not 8");
    assert!(t.repeat, "U repeats");
    assert!(!t.repeat_v, "V does NOT repeat — the axes are independent now");
    assert!(!t.clamp_to_border && !t.clamp_to_border_v, "neither axis clamps to border");
    assert_eq!(t.desc_id, Some((0, 3, 0)), "the 0.19 identity still decodes beside the new bits");
    assert_eq!(g.blend_constants, [0.0; 4], "an explicit zero constant colour decodes as zero");

    // Now the ABSENCE side of all four, in one payload: no blend constants, depth_flags without LOAD,
    // a sampler with no WRAP_V marker (the pre-0.21 spelling), and the default RGBA8 format tag.
    let texs_old = [TextureDescWire {
        width: 2,
        height: 1,
        data_len: 8,
        sampler_flags: sampler_flags::REPEAT, // pre-0.21: ONE bit for every axis
        format: tex_format::RGBA8_UNORM,
        set: 0,
        binding: 0,
        swizzle: 0,
        row_pitch: 0,
        // ABI 0.33: no CUSTOM border colour — the preset in `sampler_flags` is authoritative.
        border_color: [0.0; 4], element: 0,
    }];
    let texpix_old = vec![1u8; 8];
    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 4, &attrs, &vertex_data, /*instance*/ 0, &[], &[], false, 0,
        depth_flags::pack(true, true, depth_compare::LESS),
        &[], &draws, &texs_old, &texpix_old, &[], 0, &[], 0, 0, 0,
        /*color_write_mask*/ 0, /*clear_rect*/ None, /*blend_constants*/ None,
        /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    );
    let g = decode_forwarded_cmdlist(&payload, CAP).expect("decodes").geometry.expect("geometry");
    assert!(!g.depth.expect("depth").load, "no LOAD bit ⇒ clear depth, the pre-0.21 behaviour");
    assert_eq!(g.blend_constants, [0.0; 4], "absent constants ⇒ (0,0,0,0), the pre-0.21 behaviour");
    let t = &g.textures[0];
    assert!(t.repeat && t.repeat_v, "no WRAP_V marker ⇒ V MIRRORS U — one mode for every axis");
}

/// Phase-2c multi-texture: the **guest** C encoder serializes TWO sampled textures (a texdesc array +
/// a concatenated pixel region) and the **host** Rust decoder unpacks both in order — proving the
/// multi-texture wire byte-for-byte across C↔Rust, off-hardware. A real material shader binds several
/// textures; if the C encoder's texdesc-array or concatenated-pixel layout disagreed with the host by a
/// byte, one texture would be dropped or its pixels scrambled.
#[test]
fn c_cmdlist_encoder_two_textures_decode() {
    use infinigpu_abi::wire::{sampler_flags, tex_format, vk_vformat, DrawCmdWire, TextureDescWire, VertexAttrWire};

    let vspirv: [u32; 2] = [SPIRV_MAGIC, 0x11];
    let fspirv: [u32; 2] = [SPIRV_MAGIC, 0x22];
    let attrs = [VertexAttrWire { location: 0, format: vk_vformat::R32G32_SFLOAT, offset: 0, flags: 0 }];
    let vertex_data: Vec<u8> = (0u8..24).collect(); // 3 verts × stride 8
    let draws = [DrawCmdWire { count: 3, instance_count: 1, first: 0, vertex_offset: 0, vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0 , vp_min_depth: 0.0, vp_max_depth: 0.0, draw_flags: 0, first_instance: 0 }];
    // Texture 0: 1×1 red (nearest). Texture 1: 2×1 green|blue (linear). Pixels concatenated in order.
    let t0: [u8; 4] = [255, 0, 0, 255];
    let t1: [u8; 8] = [0, 255, 0, 255, 0, 0, 255, 255];
    let mut texpix = Vec::new();
    texpix.extend_from_slice(&t0);
    texpix.extend_from_slice(&t1);
    // ABI 0.19 identities on both, in the zink shape (combined samplers high in set 2). If the C
    // encoder and the Rust decoder disagreed on the 28-byte texdesc stride, texture 1's identity would
    // decode from texture 0's tail bytes — the exact class of slip that put a 48x48 icon on the GNOME
    // wallpaper quad, only now it would be caught here instead of on screen.
    let texs = [
        TextureDescWire { width: 1, height: 1, data_len: 4, sampler_flags: sampler_flags::DESC_IDENTITY, format: tex_format::RGBA8_UNORM, set: 2, binding: 128, swizzle: 0, row_pitch: 0, border_color: [0.0; 4], element: 0 },
        TextureDescWire { width: 2, height: 1, data_len: 8, sampler_flags: sampler_flags::LINEAR | sampler_flags::DESC_IDENTITY, format: tex_format::RGBA8_UNORM, set: 2, binding: 129, swizzle: 0, row_pitch: 0, border_color: [0.0; 4], element: 0 },
    ];
    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 8, &attrs, &vertex_data, /*instance*/ 0, &[], &[], false, 0, 0,
        &[], &draws, &texs, &texpix, &[], 0, /*ssbo*/ &[], 0, /*tex_binding*/ 0, 0,
        /*color_write_mask*/ 0, /*clear_rect*/ None, /*blend_constants*/ None,
        /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    );
    let o = decode_forwarded_cmdlist(&payload, CAP).expect("C two-texture cmdlist must decode");
    let g = o.geometry.expect("geometry");
    assert_eq!(g.textures.len(), 2, "both textures survive C→Rust");
    assert_eq!((g.textures[0].width, g.textures[0].height), (1, 1));
    assert_eq!(g.textures[0].rgba, t0, "texture 0 pixels (red) in order");
    assert!(!g.textures[0].linear, "texture 0 sampler (nearest)");
    assert_eq!((g.textures[1].width, g.textures[1].height), (2, 1));
    assert_eq!(g.textures[1].rgba, t1, "texture 1 pixels (green|blue) after texture 0");
    assert!(g.textures[1].linear, "texture 1 sampler (linear)");
    // ABI 0.19: each texture's own identity survives C→Rust. Both live in set 2 one binding apart —
    // the shape a texdesc-stride disagreement would smear across.
    assert_eq!(g.textures[0].desc_id, Some((2, 128, 0)), "texture 0 (set, binding)");
    assert_eq!(g.textures[1].desc_id, Some((2, 129, 0)), "texture 1 (set, binding)");
}

/// ABI 0.35 descriptor arrays: three textures at ONE binding, told apart only by their array element.
///
/// This is the GTK4 shape verbatim — GSK's Vulkan shaders declare `set=0/binding=0` as `sampler2D[3]`
/// — and it is the case the pre-0.35 wire could not express at all: with `(set, binding)` as the whole
/// identity these three texdescs were indistinguishable, so the host routed all of them to one
/// descriptor and left the other two unwritten for the shader to read undefined.
///
/// The stride is the sharp edge, as it was for 0.19: the element sits at offset 52, the LAST word of a
/// 56-byte texdesc, so a C encoder and a Rust decoder that disagreed by one word would read each
/// texture's element out of its neighbour's border colour — and the result would still decode, just
/// onto the wrong descriptors. Hence a distinct element per texture rather than 0/0/0.
#[test]
fn c_encoder_carries_a_descriptor_array_element_per_texture() {
    use infinigpu_abi::wire::{sampler_flags, tex_format, vk_vformat, DrawCmdWire, TextureDescWire, VertexAttrWire};

    let vspirv: [u32; 2] = [SPIRV_MAGIC, 0x11];
    let fspirv: [u32; 2] = [SPIRV_MAGIC, 0x22];
    let attrs = [VertexAttrWire { location: 0, format: vk_vformat::R32G32_SFLOAT, offset: 0, flags: 0 }];
    let vertex_data: Vec<u8> = (0u8..24).collect(); // 3 verts × stride 8
    let draws = [DrawCmdWire { count: 3, instance_count: 1, first: 0, vertex_offset: 0, vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0, vp_min_depth: 0.0, vp_max_depth: 0.0, draw_flags: 0, first_instance: 0 }];
    // One 1x1 texel each, so a stride slip would also scramble the pixels and be caught twice.
    let px: [u8; 12] = [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255];
    let tex = |element, border: f32| TextureDescWire {
        width: 1,
        height: 1,
        data_len: 4,
        sampler_flags: sampler_flags::DESC_IDENTITY,
        format: tex_format::RGBA8_UNORM,
        set: 0,
        binding: 0,
        swizzle: 0,
        row_pitch: 0,
        // Distinct per texture purely so a one-word stride slip shows up as a WRONG element rather
        // than an accidentally-right one.
        border_color: [border; 4],
        element,
    };
    let texs = [tex(0, 0.25), tex(1, 0.5), tex(2, 0.75)];
    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 8, &attrs, &vertex_data, /*instance*/ 0, &[], &[], false, 0, 0,
        &[], &draws, &texs, &px, &[], 0, /*ssbo*/ &[], 0, /*tex_binding*/ 0, 0,
        /*color_write_mask*/ 0, /*clear_rect*/ None, /*blend_constants*/ None,
        /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    );
    let g = decode_forwarded_cmdlist(&payload, CAP)
        .expect("C descriptor-array cmdlist must decode")
        .geometry
        .expect("geometry");
    assert_eq!(g.textures.len(), 3, "all three array elements survive C→Rust");
    assert_eq!(
        g.textures.iter().map(|t| t.desc_id).collect::<Vec<_>>(),
        vec![Some((0, 0, 0)), Some((0, 0, 1)), Some((0, 0, 2))],
        "same (set, binding) on all three — the ELEMENT is the only thing telling them apart"
    );
    assert_eq!(g.textures[0].rgba, &px[0..4], "element 0's texel");
    assert_eq!(g.textures[1].rgba, &px[4..8], "element 1's texel");
    assert_eq!(g.textures[2].rgba, &px[8..12], "element 2's texel");
    assert_eq!(g.textures[1].border_color, [0.5; 4], "the word before `element` decodes intact");
}

/// ABI 0.14 texture-by-reference: a `sampler_flags::PIXELS_BY_RESID` texture carries a `res_id` in the
/// `data_len` field and contributes ZERO bytes to the trailing inline-pixel region. This is the wire the
/// compositor needs — a full window texture (8+ MiB) can't ride the guest kernel's 1 MiB payload cap, so
/// it's referenced instead of inlined. Proves the C encoder + host decoder AGREE on the flag: the by-ref
/// texture decodes to `res_id: Some(..)` with empty `rgba`, and — placed FIRST — it consumes nothing
/// from the pixel region, so an INLINE neighbour placed after it still lands at pixel offset 0. (If the
/// decoder wrongly treated `data_len` as a pixel length here, it would carve `res_id` bytes and scramble
/// or reject the inline texture.)
#[test]
fn c_cmdlist_encoder_pixels_by_resid_decode() {
    use infinigpu_abi::wire::{sampler_flags, tex_format, vk_vformat, DrawCmdWire, TextureDescWire, VertexAttrWire};

    let vspirv: [u32; 2] = [SPIRV_MAGIC, 0x11];
    let fspirv: [u32; 2] = [SPIRV_MAGIC, 0x22];
    let attrs = [VertexAttrWire { location: 0, format: vk_vformat::R32G32_SFLOAT, offset: 0, flags: 0 }];
    let vertex_data: Vec<u8> = (0u8..24).collect();
    let draws = [DrawCmdWire { count: 3, instance_count: 1, first: 0, vertex_offset: 0, vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0 , vp_min_depth: 0.0, vp_max_depth: 0.0, draw_flags: 0, first_instance: 0 }];
    // Texture 0: by-reference (res_id 42), 64×32 — its pixels are NOT in texpix. Texture 1: inline 2×1.
    const RES_ID: u32 = 42;
    let t1: [u8; 8] = [0, 255, 0, 255, 0, 0, 255, 255];
    let texpix = t1.to_vec(); // ONLY the inline texture's pixels
    let texs = [
        TextureDescWire {
            width: 64,
            height: 32,
            data_len: RES_ID, // reinterpreted as res_id because PIXELS_BY_RESID is set
            // DESC_IDENTITY (0.19) alongside PIXELS_BY_RESID (0.14): a compositor's by-reference
            // window texture still has to say WHERE it was bound, and the two bits must not collide.
            sampler_flags: sampler_flags::PIXELS_BY_RESID
                | sampler_flags::LINEAR
                | sampler_flags::DESC_IDENTITY,
            format: tex_format::RGBA8_UNORM,
            set: 1,
            binding: 7,
            swizzle: 0,
            row_pitch: 0,
            // ABI 0.33: no CUSTOM border colour — the preset in `sampler_flags` is authoritative.
            border_color: [0.0; 4], element: 0,
        },
        TextureDescWire { width: 2, height: 1, data_len: 8, sampler_flags: sampler_flags::REPEAT, format: tex_format::RGBA8_UNORM, set: 0, binding: 0, swizzle: 0, row_pitch: 0, border_color: [0.0; 4], element: 0 },
    ];
    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 8, &attrs, &vertex_data, /*instance*/ 0, &[], &[], false, 0, 0,
        &[], &draws, &texs, &texpix, &[], 0, /*ssbo*/ &[], 0, /*tex_binding*/ 0, 0,
        /*color_write_mask*/ 0, /*clear_rect*/ None, /*blend_constants*/ None,
        /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    );
    let o = decode_forwarded_cmdlist(&payload, CAP).expect("C by-resid cmdlist must decode");
    let g = o.geometry.expect("geometry");
    assert_eq!(g.textures.len(), 2, "both textures survive C→Rust");
    // Texture 0: referenced by res_id, no inline pixels.
    assert_eq!(g.textures[0].res_id, Some(RES_ID), "by-resid texture carries the res_id (from data_len)");
    assert!(g.textures[0].rgba.is_empty(), "by-resid texture has NO inline pixels");
    assert_eq!(g.textures[0].desc_id, Some((1, 7, 0)), "PIXELS_BY_RESID and DESC_IDENTITY compose");
    assert_eq!((g.textures[0].width, g.textures[0].height), (64, 32), "by-resid dims survive");
    assert!(g.textures[0].linear, "by-resid sampler bits coexist with the resid bit (linear on)");
    // Texture 1: inline — proves the by-resid texture consumed 0 bytes, so this landed at pixel offset 0.
    assert_eq!(g.textures[1].res_id, None, "inline texture has no res_id");
    assert_eq!(g.textures[1].rgba, t1, "inline texture after a by-resid one still decodes at offset 0");
    assert!(g.textures[1].repeat, "inline sampler flags survive");
}

// ---------------------------------------------------------------------------------------------
// ABI 0.24 — SEGMENT BATCHING
// ---------------------------------------------------------------------------------------------

/// Build a small but non-degenerate cmdlist payload whose contents are keyed on `seed`, so two of
/// them are distinguishable byte-for-byte after a round trip through a batch.
fn seg_payload(seed: u8, topology: u32) -> Vec<u8> {
    use infinigpu_abi::wire::{vk_vformat, DrawCmdWire, VertexAttrWire};
    let vspirv: [u32; 3] = [SPIRV_MAGIC, 0x1000_0000 | seed as u32, 0x2000_0000];
    let fspirv: [u32; 2] = [SPIRV_MAGIC, 0x3000_0000 | seed as u32];
    let attrs = [VertexAttrWire {
        location: 0,
        format: vk_vformat::R32G32_SFLOAT,
        offset: 0,
        flags: 0,
    }];
    // 10 vertices × stride 8. This fixture is about BYTE LAYOUT, but the host decoder also bounds
    // every draw against the streams the same tail declares, and the draw below starts at `seed`
    // (7 for the second fixture) — so the stream has to actually hold `seed + count` vertices or
    // the payload is correctly rejected before any layout assertion runs. 80 bytes is the smallest
    // size that admits both seeds; the per-byte `wrapping_add(seed)` still makes the two differ.
    let vertex_data: Vec<u8> = (0u8..80).map(|i| i.wrapping_add(seed)).collect();
    let draws = [DrawCmdWire {
        count: 3,
        instance_count: 1,
        first: seed as u32,
        vertex_offset: 0,
        vp_x: 0.0,
        vp_y: 0.0,
        vp_w: 0.0,
        vp_h: 0.0,
        sc_x: 0,
        sc_y: 0,
        sc_w: 0,
        sc_h: 0,
        vp_min_depth: 0.0,
        vp_max_depth: 0.0,
        draw_flags: 0,
        first_instance: 0,
    }];
    guest::encode_forwarded_cmdlist(
        1920,
        1080,
        [0.0, 0.0, 0.0, 1.0],
        0, // scanout_addr — the KMD patches the OUTER header only
        0, // RGBA8
        &vspirv,
        &fspirv,
        // Entry names of DIFFERENT, non-multiple-of-4 lengths per seed, so each sub-payload's total
        // length is odd in a different way — which is exactly what the 4-byte alignment padding
        // between sub-payloads has to absorb. If the walk got the padding rule wrong, segment 1
        // would decode as garbage rather than fail cleanly.
        if seed == 0 { c"vmain" } else { c"v" },
        if seed == 0 { c"fm" } else { c"fragment_main" },
        8,
        &attrs,
        &vertex_data,
        0,
        &[],
        &[],
        false,
        topology,
        0,
        &[],
        &draws,
        &[],
        &[],
        &[],
        0,
        &[],
        0,
        0,
        0,
        0,
        None,
        None,
        /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    )
}

/// The load-bearing property of ABI 0.24: a segment carried in a batch is BYTE-FOR-BYTE the segment
/// sent alone, so the host decodes it with the unmodified single-segment decoder. Encode two
/// different segments, batch them with the C header encoder, split with the host's
/// `split_forwarded_batch`, and assert the slices are identical to the originals and decode to the
/// same fields. Anything the batch layout got wrong — the reserved length array, `data_offset`, the
/// 4-byte padding between sub-payloads — shows up here rather than as wrong pixels.
#[test]
fn c_batch_carries_segments_byte_for_byte() {
    let a = seg_payload(0, 0); // TRIANGLE_LIST
    let b = seg_payload(7, 1); // TRIANGLE_STRIP
    assert_ne!(a, b, "the two fixtures must differ or the test proves nothing");
    // Deliberately different lengths mod 4 — the padding is only exercised when they are.
    let batch = guest::encode_forwarded_batch(1920, 1080, 0, &[a.clone(), b.clone()]);

    // The OUTER header is a batch op with the geometry the KMD patched, and no residency bits (a
    // batch's positions live in its sub-payloads).
    // Read the header's words positionally (`VulkanWorkload` is op/width/height/color_format then
    // bg + scanout_addr) — this crate deliberately has no zerocopy dependency, and reading the bytes
    // by offset is a stricter check anyway: it would catch a field reordering a typed read cannot.
    use infinigpu_abi::wire::{pass_flags, vk_op};
    let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    assert_eq!(pass_flags::op(word(&batch, 0)), vk_op::FORWARDED_CMDLIST_BATCH);
    assert_eq!((word(&batch, 4), word(&batch, 8)), (1920, 1080));

    let subs = infinigpu_device::split_forwarded_batch(&batch).expect("batch must split");
    assert_eq!(subs.len(), 2, "both segments are present");
    assert_eq!(subs[0], &a[..], "segment 0 rides byte-for-byte");
    assert_eq!(subs[1], &b[..], "segment 1 rides byte-for-byte (4-byte padding respected)");

    // …and each decodes to the same thing it would have decoded to alone.
    for (sub, solo) in subs.iter().zip([&a, &b]) {
        let from_batch = decode_forwarded_cmdlist(sub, CAP).expect("batched segment decodes");
        let from_solo = decode_forwarded_cmdlist(solo, CAP).expect("solo segment decodes");
        assert_eq!(from_batch.vertex_spirv, from_solo.vertex_spirv);
        assert_eq!(from_batch.fragment_spirv, from_solo.fragment_spirv);
        assert_eq!(from_batch.topology, from_solo.topology);
        assert_eq!(from_batch.vertex_entry, from_solo.vertex_entry);
        assert_eq!(from_batch.fragment_entry, from_solo.fragment_entry);
        let (gb, gs) = (
            from_batch.geometry.expect("geometry"),
            from_solo.geometry.expect("geometry"),
        );
        assert_eq!(gb.vertex_data, gs.vertex_data);
        assert_eq!(gb.draws.len(), gs.draws.len());
        assert_eq!(gb.draws[0].first, gs.draws[0].first);
    }
}

/// Each sub-payload keeps its OWN op word — its load-op and its pass-residency position. Batching
/// must not homogenize them: the first segment of a pass clears and is `first_in_pass`, the last one
/// LOADs and is `last_in_pass`, and that is what tells the host to preload once and write back once.
#[test]
fn c_batch_preserves_each_segments_op_word() {
    use infinigpu_abi::wire::{pass_flags, vk_op};
    let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());

    let mut first = seg_payload(1, 0);
    let mut last = seg_payload(2, 0);
    // Stamp them the way the ICD does: segment 0 clears and opens the pass; segment 1 LOADs and
    // closes it. (Polarity is negative — a clear word means "first AND last".)
    let stamp = |p: &mut Vec<u8>, op: u32, f: bool, l: bool| {
        let w = pass_flags::pack(op, f, l);
        p[..4].copy_from_slice(&w.to_le_bytes());
    };
    stamp(&mut first, vk_op::FORWARDED_CMDLIST, true, false);
    stamp(&mut last, vk_op::FORWARDED_CMDLIST_LOAD, false, true);

    let batch = guest::encode_forwarded_batch(800, 600, 0, &[first, last]);
    let subs = infinigpu_device::split_forwarded_batch(&batch).expect("batch must split");

    let w0 = word(subs[0], 0);
    assert_eq!(pass_flags::op(w0), vk_op::FORWARDED_CMDLIST, "segment 0 clears");
    assert!(pass_flags::first_in_pass(w0), "segment 0 opens the pass");
    assert!(!pass_flags::last_in_pass(w0), "segment 0 does not close it");

    let w1 = word(subs[1], 0);
    assert_eq!(pass_flags::op(w1), vk_op::FORWARDED_CMDLIST_LOAD, "segment 1 LOADs");
    assert!(!pass_flags::first_in_pass(w1), "segment 1 does not open the pass");
    assert!(pass_flags::last_in_pass(w1), "segment 1 closes it ⇒ one write-back");
}

/// A batch of ONE is still a valid batch on the wire (the ICD ships it as a bare single-segment
/// payload, but the host must not choke if it ever sees one).
#[test]
fn c_batch_of_one_splits() {
    let a = seg_payload(3, 0);
    let batch = guest::encode_forwarded_batch(64, 64, 0, std::slice::from_ref(&a));
    let subs = infinigpu_device::split_forwarded_batch(&batch).expect("a one-segment batch splits");
    assert_eq!(subs.len(), 1);
    assert_eq!(subs[0], &a[..]);
}

/// Fail-closed on hostile/corrupt batch headers. Every rejection is all-or-nothing: returning a
/// PARTIAL segment list would silently drop draws from a frame the guest believes is complete, which
/// is the one failure mode this driver never accepts.
#[test]
fn batch_split_rejects_malformed_headers() {
    use infinigpu_abi::wire::{ForwardedBatchTail, VulkanWorkload};
    let hdr = std::mem::size_of::<VulkanWorkload>();
    let tail_at = hdr;
    let lens_at = hdr + std::mem::size_of::<ForwardedBatchTail>();
    let data_off = guest::batch_data_offset();

    let good = guest::encode_forwarded_batch(64, 64, 0, &[seg_payload(4, 0), seg_payload(5, 0)]);
    assert!(infinigpu_device::split_forwarded_batch(&good).is_some(), "the fixture must be valid");

    // Truncated before the tail.
    assert!(infinigpu_device::split_forwarded_batch(&good[..hdr + 4]).is_none());

    // seg_count = 0 (a batch carries at least one segment).
    let mut z = good.clone();
    z[tail_at..tail_at + 4].copy_from_slice(&0u32.to_le_bytes());
    assert!(infinigpu_device::split_forwarded_batch(&z).is_none(), "seg_count 0 is malformed");

    // seg_count past the host cap.
    let mut big = good.clone();
    big[tail_at..tail_at + 4]
        .copy_from_slice(&((infinigpu_device::MAX_BATCH_SEGMENTS as u32) + 1).to_le_bytes());
    assert!(infinigpu_device::split_forwarded_batch(&big).is_none(), "seg_count cap enforced");

    // data_offset not 4-aligned.
    let mut mis = good.clone();
    mis[tail_at + 4..tail_at + 8].copy_from_slice(&((data_off as u32) + 1).to_le_bytes());
    assert!(infinigpu_device::split_forwarded_batch(&mis).is_none(), "unaligned data_offset");

    // data_offset overlapping the length array — a segment would be read out of the header.
    let mut ov = good.clone();
    ov[tail_at + 4..tail_at + 8].copy_from_slice(&(lens_at as u32).to_le_bytes());
    assert!(infinigpu_device::split_forwarded_batch(&ov).is_none(), "data_offset must clear the lens");

    // A length that runs off the end of the payload.
    let mut over = good.clone();
    let over_len = over.len() as u32;
    over[lens_at..lens_at + 4].copy_from_slice(&over_len.to_le_bytes());
    assert!(infinigpu_device::split_forwarded_batch(&over).is_none(), "overlong segment rejected");

    // A length shorter than a VulkanWorkload — undecodable, so refuse at the boundary.
    let mut tiny = good.clone();
    tiny[lens_at..lens_at + 4].copy_from_slice(&4u32.to_le_bytes());
    assert!(infinigpu_device::split_forwarded_batch(&tiny).is_none(), "sub-payload too short");

    // A truncated body (the header promises more than the payload holds).
    assert!(
        infinigpu_device::split_forwarded_batch(&good[..good.len() - 8]).is_none(),
        "truncated body rejected"
    );
}

/// **ABI 0.32 — MULTIPLE RENDER TARGETS, C encoder → host decoder.**
///
/// The extra colour attachments are the first section this wire carries that names its pixels by
/// `res_id` *and* is a render TARGET, so both halves have to agree on more than a byte layout: the
/// per-attachment blend equation and write mask (this driver advertises `independentBlend` and
/// GL 3.0's `glColorMaski`, so one shared equation for N targets would be an advertise-without-
/// implement gap), and the CLEAR marker, which is a marker and not a sentinel colour because
/// `(0,0,0,0)` is a perfectly ordinary `glClearColor`.
#[test]
fn c_cmdlist_encoder_carries_the_extra_colour_attachments() {
    use infinigpu_abi::wire::{
        color_att_flags, color_write_mask, raster_flags, tex_format, ColorAttachmentWire,
        DrawCmdWire, VertexAttrWire,
    };
    let vspirv = [0x0723_0203u32, 0x0001_0000, 0, 1, 0];
    let fspirv = [0x0723_0203u32, 0x0001_0000, 0, 2, 0];
    let attrs = [VertexAttrWire { location: 0, format: 0, offset: 0, flags: 0 }];
    let draws = [DrawCmdWire {
        count: 3, instance_count: 1, first: 0, vertex_offset: 0,
        vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0,
        vp_min_depth: 0.0, vp_max_depth: 0.0, draw_flags: 0, first_instance: 0 }];
    let vertex_data = vec![0u8; 12];
    // Two extras that differ in EVERY per-attachment field, so a field read from the wrong record
    // (or from attachment 0) cannot pass: different format, pitch, load-op, blend and write mask.
    let extras = [
        ColorAttachmentWire {
            res_id: 41,
            format: tex_format::RGBA8_UNORM,
            width: 64,
            height: 64,
            row_pitch: 0, // packed — the `0 ⇒ width * bpp` convention the decoder normalizes away
            flags: color_att_flags::CLEAR,
            blend_flags: raster_flags::BLEND,
            write_mask: color_write_mask::pack(color_write_mask::R | color_write_mask::G),
            clear: [0.0, 0.0, 0.0, 0.0], // an EXPLICIT transparent-black clear — the marker's reason
        },
        ColorAttachmentWire {
            res_id: 42,
            format: tex_format::R16G16B16A16_SFLOAT,
            width: 64,
            height: 64,
            row_pitch: 64 * 8 + 32, // padded rows, which a render target is entitled to have
            flags: 0,               // no CLEAR marker ⇒ LOAD from this attachment's own guest pages
            blend_flags: 0,
            write_mask: color_write_mask::pack(color_write_mask::RGBA),
            clear: [1.0, 1.0, 1.0, 1.0], // ignored: the marker, not the value, decides
        },
    ];
    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 4, &attrs, &vertex_data,
        /*instance*/ 0, &[], &[], false, 0, 0, &[], &draws, &[], &[], &[], 0, /*ssbo*/ &[], 0,
        /*tex_binding*/ 0, 0, /*color_write_mask*/ 0, /*clear_rect*/ None,
        /*blend_constants*/ None, &extras,
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    );
    let owned = decode_forwarded_cmdlist(&payload, CAP).expect("MRT payload decodes");
    assert_eq!(owned.extra_targets.len(), 2, "both colour attachments survive the C→Rust trip");

    let a = &owned.extra_targets[0];
    assert_eq!(a.res_id, 41);
    assert_eq!(a.format, tex_format::RGBA8_UNORM);
    assert_eq!(a.row_pitch, 64 * 4, "a packed record is normalized to width * bpp at decode");
    assert_eq!(a.clear, Some([0.0; 4]), "the CLEAR marker makes transparent black a real clear");
    assert_eq!(a.blend_flags, raster_flags::BLEND, "attachment 1 blends");
    assert_eq!(
        a.write_mask,
        color_write_mask::pack(color_write_mask::R | color_write_mask::G),
        "…and writes RG only"
    );

    let b = &owned.extra_targets[1];
    assert_eq!(b.res_id, 42);
    assert_eq!(b.format, tex_format::R16G16B16A16_SFLOAT, "each target keeps its OWN pixel format");
    assert_eq!(b.row_pitch, 64 * 8 + 32, "a padded pitch is carried verbatim");
    assert_eq!(b.clear, None, "no marker ⇒ LOAD, whatever the clear bytes happen to hold");
    assert_eq!(b.blend_flags, 0, "attachment 2 does NOT blend — per-attachment, as advertised");
    assert_eq!(b.write_mask, color_write_mask::pack(color_write_mask::RGBA));
}

/// ABI 0.32: a payload with NO extras must be the pre-0.32 payload byte for byte. This is the safety
/// invariant the whole feature rests on — every existing app renders one target, and the count word
/// is the only thing standing between them and a re-encoded wire.
#[test]
fn c_cmdlist_encoder_without_extras_is_the_pre_032_payload() {
    use infinigpu_abi::wire::{DrawCmdWire, VertexAttrWire};
    let vspirv = [0x0723_0203u32, 0x0001_0000, 0, 1, 0];
    let fspirv = [0x0723_0203u32, 0x0001_0000, 0, 2, 0];
    let attrs = [VertexAttrWire { location: 0, format: 0, offset: 0, flags: 0 }];
    let draws = [DrawCmdWire {
        count: 3, instance_count: 1, first: 0, vertex_offset: 0,
        vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0,
        vp_min_depth: 0.0, vp_max_depth: 0.0, draw_flags: 0, first_instance: 0 }];
    let vertex_data = vec![0u8; 12];
    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 4, &attrs, &vertex_data,
        /*instance*/ 0, &[], &[], false, 0, 0, &[], &draws, &[], &[], &[], 0, /*ssbo*/ &[], 0,
        /*tex_binding*/ 0, 0, /*color_write_mask*/ 0, /*clear_rect*/ None,
        /*blend_constants*/ None, /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    );
    let owned = decode_forwarded_cmdlist(&payload, CAP).expect("decodes");
    assert!(owned.extra_targets.is_empty(), "no records ⇒ a single-target pass");

    // The count word is the LAST 4 bytes of the tail. Zero is what "absent" means, and it is what a
    // pre-0.32 encoder left there by not writing it at all.
    let tail_at = std::mem::size_of::<infinigpu_abi::wire::VulkanWorkload>();
    let count_at = tail_at + std::mem::size_of::<infinigpu_abi::wire::ForwardedCmdListTail>() - 4;
    assert_eq!(
        u32::from_le_bytes(payload[count_at..count_at + 4].try_into().unwrap()),
        0,
        "extra_color_count is 0 on a single-target payload"
    );
}

/// ABI 0.32: the host decoder fails CLOSED on every guest-controlled word in a colour-attachment
/// record. These are the bytes a compromised guest would forge to make the host render into memory
/// it does not own, so each rejection is checked one mutation at a time.
#[test]
fn host_decoder_rejects_malformed_extra_colour_attachments() {
    use infinigpu_abi::wire::{color_att_flags, tex_format, ColorAttachmentWire, DrawCmdWire, VertexAttrWire};
    let vspirv = [0x0723_0203u32, 0x0001_0000, 0, 1, 0];
    let fspirv = [0x0723_0203u32, 0x0001_0000, 0, 2, 0];
    let attrs = [VertexAttrWire { location: 0, format: 0, offset: 0, flags: 0 }];
    let draws = [DrawCmdWire {
        count: 3, instance_count: 1, first: 0, vertex_offset: 0,
        vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0,
        vp_min_depth: 0.0, vp_max_depth: 0.0, draw_flags: 0, first_instance: 0 }];
    let vertex_data = vec![0u8; 12];
    let good = ColorAttachmentWire {
        res_id: 7,
        format: tex_format::RGBA8_UNORM,
        width: 64,
        height: 64,
        row_pitch: 0,
        flags: color_att_flags::CLEAR,
        blend_flags: 0,
        write_mask: 0,
        clear: [0.5; 4],
    };
    let encode = |e: &[ColorAttachmentWire]| {
        guest::encode_forwarded_cmdlist(
            64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 4, &attrs, &vertex_data,
            /*instance*/ 0, &[], &[], false, 0, 0, &[], &draws, &[], &[], &[], 0, /*ssbo*/ &[], 0,
            /*tex_binding*/ 0, 0, /*color_write_mask*/ 0, /*clear_rect*/ None,
            /*blend_constants*/ None, e,
            /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
        )
    };
    assert!(decode_forwarded_cmdlist(&encode(&[good]), CAP).is_some(), "the baseline record decodes");

    // res_id 0 is the whole id space's "unset" value, so it names no resource.
    let mut zero = good;
    zero.res_id = 0;
    assert!(decode_forwarded_cmdlist(&encode(&[zero]), CAP).is_none(), "res_id 0 is not a resource");

    // An unknown format tag means the two sides disagree about the pixel encoding — there is no safe
    // default to fall back to, because the byte length of the target depends on it.
    let mut fmt = good;
    fmt.format = 0xDEAD;
    assert!(decode_forwarded_cmdlist(&encode(&[fmt]), CAP).is_none(), "unknown tex_format rejected");

    // An unknown flag bit means the encoder is describing state this decoder cannot apply.
    let mut flg = good;
    flg.flags = color_att_flags::CLEAR | 0x8000_0000;
    assert!(decode_forwarded_cmdlist(&encode(&[flg]), CAP).is_none(), "unknown flag bit rejected");

    // Vulkan renders ONE framebuffer at ONE extent: an attachment that disagrees is malformed, not
    // something to letterbox.
    let mut ext = good;
    ext.width = 32;
    assert!(decode_forwarded_cmdlist(&encode(&[ext]), CAP).is_none(), "extent must match the target");
    let mut exh = good;
    exh.height = 65;
    assert!(decode_forwarded_cmdlist(&encode(&[exh]), CAP).is_none(), "…in both axes");

    // A pitch that cannot hold one row would shear every row the host reads out of it.
    let mut pitch = good;
    pitch.row_pitch = 64 * 4 - 1;
    assert!(decode_forwarded_cmdlist(&encode(&[pitch]), CAP).is_none(), "sub-row pitch rejected");

    // More attachments than the driver advertises. The C encoder refuses to emit it at all, which is
    // the first of the two fences; the host's own bound is proven by the device-side decode tests.
    let many = vec![good; (infinigpu_abi::wire::MAX_EXTRA_COLOR_ATT + 1) as usize];
    let over = std::panic::catch_unwind(|| encode(&many));
    assert!(over.is_err(), "the C encoder refuses more extras than maxColorAttachments allows");
}

/// **ABI 0.33 — the stencil block and `raster_flags2` survive the C encoder byte for byte.**
///
/// This is the C-vs-Rust half of the stencil work; the host-side GPU test proves the state changes
/// pixels, and this proves the bytes that carry it are laid out the way both sides read them. The
/// two halves are independent: a struct-stride slip would leave the GPU test passing on a payload
/// this driver's own encoder can no longer produce.
///
/// Every field is given a DISTINCT value — including different values for the two faces, which GL
/// never does but Vulkan permits — so a swap, a truncation or a misaligned read shows up as a
/// specific wrong number rather than as a plausible zero.
#[test]
fn stencil_block_and_raster_flags2_round_trip_through_the_c_encoder() {
    use infinigpu_abi::wire::{
        depth_compare, raster_flags2, stencil_flags, stencil_op, DrawCmdWire, StencilFaceWire,
        VertexAttrWire,
    };
    let vspirv = [0x0723_0203u32, 0x0001_0000, 0, 1, 0];
    let fspirv = [0x0723_0203u32, 0x0001_0000, 0, 2, 0];
    let attrs = [VertexAttrWire { location: 0, format: 0, offset: 0, flags: 0 }];
    let draws = [DrawCmdWire {
        count: 3, instance_count: 1, first: 0, vertex_offset: 0,
        vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0,
        vp_min_depth: 0.0, vp_max_depth: 0.0, draw_flags: 0, first_instance: 0 }];
    let vertex_data = vec![0u8; 12];

    let front = StencilFaceWire {
        ops: stencil_flags::pack_ops(
            stencil_op::ZERO,
            stencil_op::REPLACE,
            stencil_op::INVERT,
            depth_compare::GREATER,
        ),
        compare_mask: 0xAB,
        write_mask: 0xCD,
        reference: 3,
    };
    let back = StencilFaceWire {
        ops: stencil_flags::pack_ops(
            stencil_op::INCREMENT_AND_WRAP,
            stencil_op::KEEP,
            stencil_op::DECREMENT_AND_CLAMP,
            depth_compare::NOT_EQUAL,
        ),
        compare_mask: 0x12,
        write_mask: 0x34,
        reference: 7,
    };
    // BRESENHAM is GL's aliased line, and rasterizer discard is the state whose omission ADDED
    // geometry — both in one word so a shift error in either shows here.
    let rf2 = raster_flags2::pack(/*raster_discard*/ true, infinigpu_abi::wire::line_mode::BRESENHAM);

    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 4, &attrs, &vertex_data,
        /*instance*/ 0, &[], &[], false, 0, 0, &[], &draws, &[], &[], &[], 0, /*ssbo*/ &[], 0,
        /*tex_binding*/ 0, 0, /*color_write_mask*/ 0, /*clear_rect*/ None,
        /*blend_constants*/ None, /*extras*/ &[],
        /*stencil*/ Some((front, back)), rf2, /*xfb*/ (&[], &[], &[]),
    );
    let owned = decode_forwarded_cmdlist(&payload, CAP).expect("stencil payload decodes");
    let g = owned.geometry.as_ref().expect("the payload carries geometry");

    assert_eq!(g.stencil_flags, stencil_flags::TEST, "the TEST bit is what makes the block live");
    assert_eq!(g.stencil_front.ops, front.ops, "front ops");
    assert_eq!(g.stencil_front.compare_mask, 0xAB);
    assert_eq!(g.stencil_front.write_mask, 0xCD);
    assert_eq!(g.stencil_front.reference, 3);
    // The faces are read from DIFFERENT offsets 16 bytes apart, so a stride slip lands one on the
    // other — which is why they carry values that cannot be confused.
    assert_eq!(g.stencil_back.ops, back.ops, "back ops");
    assert_eq!(g.stencil_back.compare_mask, 0x12);
    assert_eq!(g.stencil_back.write_mask, 0x34);
    assert_eq!(g.stencil_back.reference, 7);
    assert_eq!(g.raster_flags2, rf2, "raster_flags2 crosses whole");
    assert_ne!(
        g.raster_flags2 & raster_flags2::RASTER_DISCARD,
        0,
        "rasterizer discard must survive — dropping it rasterizes geometry the app discarded"
    );
    assert_eq!(
        raster_flags2::line_mode(g.raster_flags2),
        infinigpu_abi::wire::line_mode::BRESENHAM,
        "the line mode sub-field must not shift"
    );

    // And the zero case is genuinely the pre-0.33 payload: no stencil block, no raster state.
    let plain = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 4, &attrs, &vertex_data,
        /*instance*/ 0, &[], &[], false, 0, 0, &[], &draws, &[], &[], &[], 0, /*ssbo*/ &[], 0,
        /*tex_binding*/ 0, 0, /*color_write_mask*/ 0, /*clear_rect*/ None,
        /*blend_constants*/ None, /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    );
    let plain = decode_forwarded_cmdlist(&plain, CAP).expect("plain payload decodes");
    let pg = plain.geometry.as_ref().expect("the payload carries geometry");
    assert_eq!(pg.stencil_flags, 0, "no stencil test ⇒ the host builds a depth-only attachment");
    assert_eq!(pg.stencil_front.ops, 0, "an unset face is all-KEEP, the only safe default");
    assert_eq!(pg.raster_flags2, 0, "rasterization on, default line mode — the pre-0.33 behaviour");
}

/// **ABI 0.34 — the transform-feedback arrays survive the C encoder byte for byte.**
///
/// The C-vs-Rust half of the capture work; the host-side GPU test proves the varyings actually land,
/// and this proves the records that name where are laid out the way both sides read them. They are
/// independent: a stride slip in the three trailing arrays would leave the GPU test passing on a
/// payload this driver's own encoder can no longer produce.
///
/// Every field gets a distinct value, and the counter-driven draw is paired to draw 1 of 2 — so a
/// record read at the wrong offset, or a pairing resolved positionally instead of by index, shows up
/// as a specific wrong number rather than a plausible zero.
#[test]
fn transform_feedback_arrays_round_trip_through_the_c_encoder() {
    use infinigpu_abi::wire::{
        draw_flags, DrawCmdWire, VertexAttrWire, XfbBufferWire, XfbIndirectDrawWire,
    };
    let vspirv = [0x0723_0203u32, 0x0001_0000, 0, 1, 0];
    let fspirv = [0x0723_0203u32, 0x0001_0000, 0, 2, 0];
    let attrs = [VertexAttrWire { location: 0, format: 0, offset: 0, flags: 0 }];
    let mk = |count: u32, flags: u32| DrawCmdWire {
        count, instance_count: 1, first: 0, vertex_offset: 0,
        vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0,
        vp_min_depth: 0.0, vp_max_depth: 0.0, draw_flags: flags, first_instance: 0,
    };
    // Draw 0 is ordinary; draw 1 is counter-driven. A decoder that paired the record positionally
    // would attach it to draw 0 and the cross-check would fire.
    let draws = [mk(3, 0), mk(0, draw_flags::INDIRECT_BYTE_COUNT)];
    let vertex_data = vec![0u8; 12];

    let outs = [
        XfbBufferWire { res_id: 11, offset: 0, size: 4096, binding: 0 },
        XfbBufferWire { res_id: 12, offset: 0, size: 2048, binding: 1 },
    ];
    let ctrs = [XfbBufferWire { res_id: 21, offset: 0, size: 4, binding: 0 }];
    let inds = [XfbIndirectDrawWire {
        draw_index: 1,
        counter_index: 0,
        counter_offset: 8,
        vertex_stride: 32,
    }];

    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 4, &attrs, &vertex_data,
        /*instance*/ 0, &[], &[], false, 0, 0, &[], &draws, &[], &[], &[], 0, /*ssbo*/ &[], 0,
        /*tex_binding*/ 0, 0, /*color_write_mask*/ 0, /*clear_rect*/ None,
        /*blend_constants*/ None, /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&outs, &ctrs, &inds),
    );
    let owned = decode_forwarded_cmdlist(&payload, CAP).expect("xfb payload decodes");
    let g = owned.geometry.as_ref().expect("the payload carries geometry");

    assert_eq!(g.xfb.len(), 2, "both output buffers survive the C→Rust trip");
    assert_eq!((g.xfb[0].res_id, g.xfb[0].size, g.xfb[0].binding), (11, 4096, 0));
    // Read from an offset 16 bytes further in, so a stride slip lands this on the first record.
    assert_eq!((g.xfb[1].res_id, g.xfb[1].size, g.xfb[1].binding), (12, 2048, 1));
    assert_eq!(g.xfb_counters.len(), 1);
    assert_eq!((g.xfb_counters[0].res_id, g.xfb_counters[0].size), (21, 4));
    assert_eq!(g.xfb_indirect.len(), 1);
    let ind = &g.xfb_indirect[0];
    assert_eq!(ind.draw_index, 1, "the record names DRAW 1, not the first draw");
    assert_eq!((ind.counter_index, ind.counter_offset, ind.vertex_stride), (0, 8, 32));
    assert!(
        g.draws[1].indirect_byte_count && !g.draws[0].indirect_byte_count,
        "only the flagged draw reads a counter"
    );

    // A record naming a draw that does not exist has nothing to bind to, and the decoder must refuse
    // the whole payload rather than replay a draw whose vertex count comes from nowhere.
    let bad = [XfbIndirectDrawWire { draw_index: 9, ..inds[0] }];
    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 4, &attrs, &vertex_data,
        /*instance*/ 0, &[], &[], false, 0, 0, &[], &draws, &[], &[], &[], 0, /*ssbo*/ &[], 0,
        /*tex_binding*/ 0, 0, /*color_write_mask*/ 0, /*clear_rect*/ None,
        /*blend_constants*/ None, /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&outs, &ctrs, &bad),
    );
    assert!(
        decode_forwarded_cmdlist(&payload, CAP).is_none(),
        "a counter-driven record naming draw 9 of 2 must fail the decode closed"
    );

    // And the zero case is genuinely the pre-0.34 payload.
    let plain = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 4, &attrs, &vertex_data,
        /*instance*/ 0, &[], &[], false, 0, 0, &[], &[mk(3, 0)], &[], &[], &[], 0, /*ssbo*/ &[], 0,
        /*tex_binding*/ 0, 0, /*color_write_mask*/ 0, /*clear_rect*/ None,
        /*blend_constants*/ None, /*extras*/ &[],
        /*stencil*/ None, /*raster_flags2*/ 0, /*xfb*/ (&[], &[], &[]),
    );
    let plain = decode_forwarded_cmdlist(&plain, CAP).expect("plain payload decodes");
    let pg = plain.geometry.as_ref().expect("the payload carries geometry");
    assert!(
        pg.xfb.is_empty() && pg.xfb_counters.is_empty() && pg.xfb_indirect.is_empty(),
        "no capture ⇒ the host renders exactly as it did before 0.34"
    );
}
