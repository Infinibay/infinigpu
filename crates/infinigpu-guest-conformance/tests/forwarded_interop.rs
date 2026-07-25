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
        sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0,
    }];
    let p2 = guest::encode_forwarded_cmdlist(
        16, 16, [0.0; 4], 0, fmt, &vspirv, &fspirv, c"m", c"m", 0, &[], &[], &[], false, 0, 0, &[],
        &draws, &[], &[], &[], 0, &[], 0, 0, 0, /*color_write_mask*/ 0,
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
        VertexAttrWire { location: 0, format: vk_vformat::R32G32_SFLOAT, offset: 0 },
        VertexAttrWire { location: 1, format: vk_vformat::R32G32B32_SFLOAT, offset: 8 },
    ];
    // 3 vertices × stride 20; a u16 index buffer with a non-trivial pattern.
    let vertex_data: Vec<u8> = (0u8..60).collect();
    let indices: [u16; 3] = [2, 0, 1];
    let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
    // Two draws with distinct fields so a swap/mis-placement surfaces (per-draw viewport + offset).
    // Draw 0 leaves the scissor zeroed (ABI 0.17 "no scissor" ⇒ full render target, the pre-0.17
    // behaviour); draw 1 carries a real clip rect with a NEGATIVE origin, so a sign or offset slip in
    // the 48-byte DrawCmdWire surfaces here rather than as clipped pixels on the GPU.
    let draws = [
        DrawCmdWire { count: 3, instance_count: 1, first: 0, vertex_offset: 0, vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0 },
        DrawCmdWire { count: 3, instance_count: 4, first: 1, vertex_offset: -2, vp_x: 5.0, vp_y: 6.0, vp_w: 7.0, vp_h: 8.0, sc_x: -11, sc_y: 12, sc_w: 13, sc_h: 14 },
    ];

    // Depth: TEST | WRITE | (LESS_OR_EQUAL << COMPARE_SHIFT) — exercises the Phase-2d bitfield too.
    use infinigpu_abi::wire::{depth_compare, depth_flags, sampler_flags, tex_format, TextureDescWire};
    let df = depth_flags::pack(true, true, depth_compare::LESS_OR_EQUAL);
    // A 2×2 RGBA8 texture with nearest+clamp sampling (exercises the Phase-2c texdesc + pixel region).
    let texpix: Vec<u8> = vec![
        10, 20, 30, 40, /**/ 50, 60, 70, 80, /**/ 90, 100, 110, 120, /**/ 130, 140, 150, 160,
    ];
    let texs = [TextureDescWire {
        width: 2,
        height: 2,
        data_len: texpix.len() as u32,
        sampler_flags: sampler_flags::LINEAR, // linear filtering, clamp addressing
        format: tex_format::RGBA8_UNORM,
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
    let attrs = [VertexAttrWire { location: 0, format: vk_vformat::R32G32_SFLOAT, offset: 0 }];
    let vertex_data: Vec<u8> = (0u8..24).collect(); // 3 verts × stride 8
    let draws = [DrawCmdWire { count: 3, instance_count: 1, first: 0, vertex_offset: 0, vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0 }];
    // Texture 0: 1×1 red (nearest). Texture 1: 2×1 green|blue (linear). Pixels concatenated in order.
    let t0: [u8; 4] = [255, 0, 0, 255];
    let t1: [u8; 8] = [0, 255, 0, 255, 0, 0, 255, 255];
    let mut texpix = Vec::new();
    texpix.extend_from_slice(&t0);
    texpix.extend_from_slice(&t1);
    let texs = [
        TextureDescWire { width: 1, height: 1, data_len: 4, sampler_flags: 0, format: tex_format::RGBA8_UNORM },
        TextureDescWire { width: 2, height: 1, data_len: 8, sampler_flags: sampler_flags::LINEAR, format: tex_format::RGBA8_UNORM },
    ];
    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 8, &attrs, &vertex_data, &[], false, 0, 0,
        &[], &draws, &texs, &texpix, &[], 0, /*ssbo*/ &[], 0, /*tex_binding*/ 0, 0,
        /*color_write_mask*/ 0,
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
    let attrs = [VertexAttrWire { location: 0, format: vk_vformat::R32G32_SFLOAT, offset: 0 }];
    let vertex_data: Vec<u8> = (0u8..24).collect();
    let draws = [DrawCmdWire { count: 3, instance_count: 1, first: 0, vertex_offset: 0, vp_x: 0.0, vp_y: 0.0, vp_w: 0.0, vp_h: 0.0, sc_x: 0, sc_y: 0, sc_w: 0, sc_h: 0 }];
    // Texture 0: by-reference (res_id 42), 64×32 — its pixels are NOT in texpix. Texture 1: inline 2×1.
    const RES_ID: u32 = 42;
    let t1: [u8; 8] = [0, 255, 0, 255, 0, 0, 255, 255];
    let texpix = t1.to_vec(); // ONLY the inline texture's pixels
    let texs = [
        TextureDescWire {
            width: 64,
            height: 32,
            data_len: RES_ID, // reinterpreted as res_id because PIXELS_BY_RESID is set
            sampler_flags: sampler_flags::PIXELS_BY_RESID | sampler_flags::LINEAR,
            format: tex_format::RGBA8_UNORM,
        },
        TextureDescWire { width: 2, height: 1, data_len: 8, sampler_flags: sampler_flags::REPEAT, format: tex_format::RGBA8_UNORM },
    ];
    let payload = guest::encode_forwarded_cmdlist(
        64, 64, [0.0; 4], 0, 0, &vspirv, &fspirv, c"m", c"m", 8, &attrs, &vertex_data, &[], false, 0, 0,
        &[], &draws, &texs, &texpix, &[], 0, /*ssbo*/ &[], 0, /*tex_binding*/ 0, 0,
        /*color_write_mask*/ 0,
    );
    let o = decode_forwarded_cmdlist(&payload, CAP).expect("C by-resid cmdlist must decode");
    let g = o.geometry.expect("geometry");
    assert_eq!(g.textures.len(), 2, "both textures survive C→Rust");
    // Texture 0: referenced by res_id, no inline pixels.
    assert_eq!(g.textures[0].res_id, Some(RES_ID), "by-resid texture carries the res_id (from data_len)");
    assert!(g.textures[0].rgba.is_empty(), "by-resid texture has NO inline pixels");
    assert_eq!((g.textures[0].width, g.textures[0].height), (64, 32), "by-resid dims survive");
    assert!(g.textures[0].linear, "by-resid sampler bits coexist with the resid bit (linear on)");
    // Texture 1: inline — proves the by-resid texture consumed 0 bytes, so this landed at pixel offset 0.
    assert_eq!(g.textures[1].res_id, None, "inline texture has no res_id");
    assert_eq!(g.textures[1].rgba, t1, "inline texture after a by-resid one still decodes at offset 0");
    assert!(g.textures[1].repeat, "inline sampler flags survive");
}
