//! # infinigpu-abi
//!
//! The `no_std`, no-alloc **wire ABI** shared by the infinigpu host backend and
//! both guest drivers (Linux DRM/KMS, Windows WDDM/IddCx). It is the single
//! source of truth for:
//!
//! - the PCI identity the guest binds on ([`ids`]),
//! - the BAR0 register map + control bits ([`regs`]),
//! - the fixed-layout framing structs ([`wire`]).
//!
//! This crate changes only through the versioning discipline in ADR-0004:
//! ABI `major.minor` in the ring header, capset negotiation, reserved trailing
//! padding, and TLV message headers. It is exported to the C Linux KMD via a
//! cbindgen header + a round-trip conformance test.
//!
//! Design references: ADR-0001 (host device seam), ADR-0004 (wire protocol),
//! research/11 (protocol design), research/24 (register-level device spec).

#![cfg_attr(not(test), no_std)]
// These crates' rustdoc is engineering documentation for the people working on this stack, not a
// published API reference, and the most useful cross-references it makes are to the private items
// that do the work — the pipeline cache key, the scratch types, the scanout importers. rustdoc
// renders those as plain code text either way; the lint only objects to the intent. Dropping the
// references to silence it would remove the part of the doc that says where to look next.
#![allow(rustdoc::private_intra_doc_links)]

pub mod ids;
pub mod regs;
pub mod wire;

pub use ids::{abi_version, ABI_MAJOR, ABI_MINOR, DEV_MAGIC, PCI_DEVICE_ID, PCI_VENDOR_ID};

/// Compile-time guarantees on struct sizes and field offsets. A mismatch here is
/// a hard build error — the ABI cannot silently drift, and the C header generated
/// from these structs (cbindgen) is pinned to the same layout.
mod layout_asserts {
    use crate::wire::*;
    use core::mem::{align_of, offset_of, size_of};

    // RingIndices: exactly one 64-byte cacheline, fields at the research/24 offsets.
    const _: () = assert!(size_of::<RingIndices>() == 64);
    const _: () = assert!(align_of::<RingIndices>() == 64);
    const _: () = assert!(offset_of!(RingIndices, tail) == 0x00);
    const _: () = assert!(offset_of!(RingIndices, head) == 0x04);
    const _: () = assert!(offset_of!(RingIndices, seqno_submit) == 0x08);
    const _: () = assert!(offset_of!(RingIndices, seqno_retired) == 0x10);
    const _: () = assert!(offset_of!(RingIndices, status) == 0x18);

    // Descriptor is a 32-byte power-of-two record.
    const _: () = assert!(size_of::<Descriptor>() == DESCRIPTOR_SIZE);
    const _: () = assert!(offset_of!(Descriptor, seqno) == 16);

    const _: () = assert!(size_of::<MsgHeader>() == 8);
    const _: () = assert!(size_of::<RingGeometry>() == 32);

    // Control-message bodies (no internal padding — required for zerocopy IntoBytes).
    const _: () = assert!(size_of::<Negotiate>() == 16);
    const _: () = assert!(size_of::<CtxCreate>() == 16);
    const _: () = assert!(size_of::<ResourceCreateBlob>() == 24);
    // AttachBacking header (8B) + a MemEntry array (16B each, addr@0/length@8) — padding-free so a
    // `[MemEntry]` reads directly out of the payload after the header.
    const _: () = assert!(size_of::<AttachBacking>() == 8);
    const _: () = assert!(size_of::<MemEntry>() == 16);
    const _: () = assert!(offset_of!(MemEntry, length) == 8);
    const _: () = assert!(align_of::<MemEntry>() == 8);
    const _: () = assert!(size_of::<MapBlob>() == 16);
    const _: () = assert!(size_of::<SubmitCmd>() == 40);
    const _: () = assert!(offset_of!(SubmitCmd, seqno) == 16);
    const _: () = assert!(size_of::<Fence>() == 16);
    const _: () = assert!(size_of::<SetScanoutBlob>() == 24);
    const _: () = assert!(size_of::<ResourceFlush>() == 24);
    const _: () = assert!(size_of::<ClearPresent>() == 32);
    const _: () = assert!(offset_of!(ClearPresent, scanout_addr) == 24);
    // VulkanWorkload (VULKAN_VENUSLIKE payload): op/w/h/_pad (16) + bg[4] (16) + scanout_addr (8);
    // scanout_addr must stay 8-aligned so the u64 reads directly out of the payload.
    const _: () = assert!(size_of::<VulkanWorkload>() == 40);
    const _: () = assert!(offset_of!(VulkanWorkload, scanout_addr) == 32);
    // ForwardedDrawTail (vk_op::FORWARDED): 6×u32 = 24, 4-byte aligned; the SPIR-V blobs +
    // entry-name strings follow it in the payload (variable length).
    const _: () = assert!(size_of::<ForwardedDrawTail>() == 24);
    const _: () = assert!(align_of::<ForwardedDrawTail>() == 4);
    // ForwardedBatchTail (vk_op::FORWARDED_CMDLIST_BATCH, ABI 0.24 — segment batching): 4×u32 = 16,
    // 4-byte aligned. `data_offset` must stay at offset 4: the reserved words after it exist so a
    // later field can be added without moving it, which is what lets an older decoder that reads
    // only these two words keep working.
    const _: () = assert!(size_of::<ForwardedBatchTail>() == 16);
    const _: () = assert!(align_of::<ForwardedBatchTail>() == 4);
    const _: () = assert!(offset_of!(ForwardedBatchTail, seg_count) == 0);
    const _: () = assert!(offset_of!(ForwardedBatchTail, data_offset) == 4);
    // ForwardedCmdListTail (vk_op::FORWARDED_CMDLIST): 32×4 B = 128, 4-byte aligned (ABI 0.9 added
    // push_const_len; 0.10 tex_count; 0.11 ubo_len/ubo_binding/tex_binding; 0.12 raster_flags; 0.13
    // ssbo_len/ssbo_binding; 0.14 renamed ubo_binding→ubo_count, same offset — the UBO block is now
    // `ubo_count` self-describing [binding][len][bytes] records; 0.17 color_write_mask; 0.20 the
    // rect-clear clear_x/y/w/h; 0.21 blend_flags + the four blend_constants floats; 0.23
    // instance_stride + instance_data_len, the per-instance vertex stream; 0.25 raster_samples, the
    // MSAA count behind desktop GL 3.1; 0.33 stencil_flags + the two 16-byte StencilFaceWire faces +
    // raster_flags2, the overflow word for the states raster_flags had no bits left for). Its trailing
    // VertexAttrWire[]/DrawCmdWire[]/TextureDescWire[] arrays are 4-multiples so they stay 4-aligned,
    // and `[f32; 4]` is 4-aligned too, so appending it introduces no padding.
    const _: () = assert!(size_of::<ForwardedCmdListTail>() == 216);
    // 0.36 appended vs_spec_count / fs_spec_count / spec_data_len (196 → 208 B) — the
    // VkSpecializationInfo this stack used to accept and discard, so every module compiled with its
    // default constants.
    const _: () = assert!(offset_of!(ForwardedCmdListTail, vs_spec_count) == 196);
    const _: () = assert!(offset_of!(ForwardedCmdListTail, fs_spec_count) == 200);
    const _: () = assert!(offset_of!(ForwardedCmdListTail, spec_data_len) == OFFSET_OF_SPEC_DATA_LEN);
    // 0.37 appended set_count (208 → 212 B) — the descriptor-set count that the multi-set wire
    // layout rides on. `set_count == 0` is the pre-0.37 meaning (every descriptor in the legacy
    // set-0 layout), so the field is purely additive.
    const _: () = assert!(offset_of!(ForwardedCmdListTail, set_count) == OFFSET_OF_SET_COUNT);
    const _: () = assert!(offset_of!(ForwardedCmdListTail, ssbo_count) == OFFSET_OF_SSBO_COUNT);
    const _: () = assert!(size_of::<ForwardedCmdListTail>() == 216);
    // SpecConstWire mirrors VkSpecializationMapEntry: (constantID, offset, size), 4-aligned so the
    // two record arrays keep the payload's alignment exactly as every array before them does.
    const _: () = assert!(size_of::<SpecConstWire>() == 12);
    const _: () = assert!(align_of::<SpecConstWire>() == 4);
    const _: () = assert!(offset_of!(SpecConstWire, offset) == 4);
    const _: () = assert!(offset_of!(SpecConstWire, size) == 8);
    const _: () = assert!(align_of::<ForwardedCmdListTail>() == 4);
    const _: () = assert!(offset_of!(ForwardedCmdListTail, push_const_len) == 48);
    const _: () = assert!(offset_of!(ForwardedCmdListTail, tex_count) == 52);
    const _: () = assert!(offset_of!(ForwardedCmdListTail, ubo_len) == 56);
    const _: () = assert!(offset_of!(ForwardedCmdListTail, ubo_count) == 60);
    const _: () = assert!(offset_of!(ForwardedCmdListTail, tex_binding) == 64);
    const _: () = assert!(offset_of!(ForwardedCmdListTail, raster_flags) == 68);
    const _: () = assert!(offset_of!(ForwardedCmdListTail, ssbo_len) == 72);
    const _: () = assert!(offset_of!(ForwardedCmdListTail, ssbo_binding) == 76);
    const _: () = assert!(offset_of!(ForwardedCmdListTail, color_write_mask) == 80); // 0.17
    const _: () = assert!(offset_of!(ForwardedCmdListTail, clear_x) == 84); // 0.20
    const _: () = assert!(offset_of!(ForwardedCmdListTail, clear_w) == 92); // 0.20
    const _: () = assert!(offset_of!(ForwardedCmdListTail, blend_flags) == 100); // 0.21
    const _: () = assert!(offset_of!(ForwardedCmdListTail, blend_constants) == 104); // 0.21
    const _: () = assert!(offset_of!(ForwardedCmdListTail, instance_stride) == 120); // 0.23
    const _: () = assert!(offset_of!(ForwardedCmdListTail, instance_data_len) == 124); // 0.23
    const _: () = assert!(offset_of!(ForwardedCmdListTail, raster_samples) == 128); // 0.25
    const _: () = assert!(offset_of!(ForwardedCmdListTail, polygon_mode) == 132); // 0.28
    const _: () = assert!(offset_of!(ForwardedCmdListTail, input_flags) == 136); // 0.30
    const _: () = assert!(offset_of!(ForwardedCmdListTail, extra_color_count) == 140); // 0.32
    const _: () = assert!(offset_of!(ForwardedCmdListTail, stencil_flags) == 144); // 0.33
    const _: () = assert!(offset_of!(ForwardedCmdListTail, stencil_front) == 148); // 0.33
    const _: () = assert!(offset_of!(ForwardedCmdListTail, stencil_back) == 164); // 0.33
    const _: () = assert!(offset_of!(ForwardedCmdListTail, raster_flags2) == 180); // 0.33
    const _: () = assert!(offset_of!(ForwardedCmdListTail, xfb_count) == 184); // 0.34
    const _: () = assert!(offset_of!(ForwardedCmdListTail, xfb_counter_count) == 188); // 0.34
    const _: () = assert!(offset_of!(ForwardedCmdListTail, xfb_indirect_count) == 192); // 0.34
    // XfbBufferWire / XfbIndirectDrawWire (ABI 0.34): four u32 each, so both trailing arrays keep the
    // payload 4-aligned exactly as the ColorAttachmentWire array before them does.
    const _: () = assert!(size_of::<XfbBufferWire>() == 16);
    const _: () = assert!(align_of::<XfbBufferWire>() == 4);
    const _: () = assert!(size_of::<XfbIndirectDrawWire>() == 16);
    const _: () = assert!(align_of::<XfbIndirectDrawWire>() == 4);
    // StencilFaceWire (ABI 0.33): four u32 — packed ops plus Vulkan's three full-width masks.
    const _: () = assert!(size_of::<StencilFaceWire>() == 16);
    const _: () = assert!(align_of::<StencilFaceWire>() == 4);
    const _: () = assert!(offset_of!(StencilFaceWire, ops) == 0);
    const _: () = assert!(offset_of!(StencilFaceWire, compare_mask) == 4);
    const _: () = assert!(offset_of!(StencilFaceWire, write_mask) == 8);
    const _: () = assert!(offset_of!(StencilFaceWire, reference) == 12);
    // ColorAttachmentWire (ABI 0.32): the per-attachment record for colour targets 1..N-1. All-u32
    // plus a 4-aligned `[f32; 4]`, so it is padding-free and keeps the fixed-array region 4-aligned.
    const _: () = assert!(size_of::<ColorAttachmentWire>() == 48);
    const _: () = assert!(align_of::<ColorAttachmentWire>() == 4);
    const _: () = assert!(offset_of!(ColorAttachmentWire, res_id) == 0);
    const _: () = assert!(offset_of!(ColorAttachmentWire, format) == 4);
    const _: () = assert!(offset_of!(ColorAttachmentWire, row_pitch) == 16);
    const _: () = assert!(offset_of!(ColorAttachmentWire, flags) == 20);
    const _: () = assert!(offset_of!(ColorAttachmentWire, blend_flags) == 24);
    const _: () = assert!(offset_of!(ColorAttachmentWire, write_mask) == 28);
    const _: () = assert!(offset_of!(ColorAttachmentWire, clear) == 32);
    // TextureDescWire: 20 B through ABI 0.18, 28 B in 0.19 (the guest-side (set, binding) the host
    // routes the texture by), 32 B since 0.20 (the sampled-view component swizzle) — each appended
    // after the previous last field so the older prefix keeps every offset.
    const _: () = assert!(size_of::<TextureDescWire>() == 56); // 0.16 format; 0.19 set/binding; 0.20 swizzle; 0.27 row_pitch; 0.33 border_color; 0.35 element
    const _: () = assert!(align_of::<TextureDescWire>() == 4);
    const _: () = assert!(offset_of!(TextureDescWire, format) == 16);
    const _: () = assert!(offset_of!(TextureDescWire, set) == 20); // 0.19
    const _: () = assert!(offset_of!(TextureDescWire, binding) == 24); // 0.19
    const _: () = assert!(offset_of!(TextureDescWire, swizzle) == 28); // 0.20
    const _: () = assert!(offset_of!(TextureDescWire, row_pitch) == 32); // 0.27
    const _: () = assert!(offset_of!(TextureDescWire, border_color) == 36); // 0.33
    const _: () = assert!(offset_of!(TextureDescWire, element) == 52); // 0.35
    // VertexAttrWire: 12 B through ABI 0.22, 16 B since 0.23 (the `flags` word that says which
    // vertex-input STREAM the attribute reads — per-vertex binding 0 or per-instance binding 1).
    const _: () = assert!(size_of::<VertexAttrWire>() == 16);
    const _: () = assert!(align_of::<VertexAttrWire>() == 4);
    const _: () = assert!(offset_of!(VertexAttrWire, flags) == 12); // 0.23
    // DrawCmdWire: 32 B through ABI 0.16, 48 B in 0.17 (the per-draw scissor rect appended after the
    // per-draw viewport), 60 B in 0.22 (the per-draw depth range + its marker), 64 B since 0.23
    // (`first_instance`). Every earlier field keeps its offset, so only the stride of the draw array
    // moved.
    const _: () = assert!(size_of::<DrawCmdWire>() == 64);
    const _: () = assert!(align_of::<DrawCmdWire>() == 4);
    const _: () = assert!(offset_of!(DrawCmdWire, vp_x) == 16);
    const _: () = assert!(offset_of!(DrawCmdWire, sc_x) == 32);
    const _: () = assert!(offset_of!(DrawCmdWire, vp_min_depth) == 48); // 0.22
    const _: () = assert!(offset_of!(DrawCmdWire, vp_max_depth) == 52); // 0.22
    const _: () = assert!(offset_of!(DrawCmdWire, draw_flags) == 56); // 0.22
    const _: () = assert!(offset_of!(DrawCmdWire, first_instance) == 60); // 0.23
    const _: () = assert!(size_of::<ScanoutPresent>() == 24);
    const _: () = assert!(offset_of!(ScanoutPresent, scanout_addr) == 16);
    // ScanoutPresentDamaged is a ScanoutPresent superset (same prefix + scanout_addr@16)
    // with a trailing damage rect. Its prefix MUST stay byte-identical so a decoder can read
    // the common fields from either.
    const _: () = assert!(size_of::<ScanoutPresentDamaged>() == 40);
    const _: () = assert!(offset_of!(ScanoutPresentDamaged, scanout_addr) == 16);
    const _: () = assert!(offset_of!(ScanoutPresentDamaged, dx) == 24);
    const _: () = assert!(offset_of!(ScanoutPresentDamaged, dh) == 36);
    // CursorUpdate: 48-byte, padding-free (pos_x signed@8, hot_x@16, pitch@24, format@28,
    // shape_ref u64@32, _reserved@40). Frozen now so device/viewer build against a stable body.
    const _: () = assert!(size_of::<CursorUpdate>() == 48);
    const _: () = assert!(offset_of!(CursorUpdate, pos_x) == 8);
    const _: () = assert!(offset_of!(CursorUpdate, hot_x) == 16);
    const _: () = assert!(offset_of!(CursorUpdate, pitch) == 24);
    const _: () = assert!(offset_of!(CursorUpdate, format) == 28);
    const _: () = assert!(offset_of!(CursorUpdate, shape_ref) == 32);
    const _: () = assert!(offset_of!(CursorUpdate, _reserved) == 40);
}

#[cfg(test)]
mod tests {
    use super::*;
    use wire::*;
    use zerocopy::{FromBytes, IntoBytes};

    #[test]
    fn magic_is_igpu_ascii() {
        assert_eq!(DEV_MAGIC, 0x4947_5055);
        assert_eq!(&DEV_MAGIC.to_be_bytes(), b"IGPU");
    }

    #[test]
    fn abi_version_packs_major_minor() {
        assert_eq!(
            abi_version(),
            (u32::from(ABI_MAJOR) << 16) | u32::from(ABI_MINOR)
        );
        assert_eq!(abi_version(), 0x0000_002D); // 0.45
    }

    /// The compatibility window is exact in BOTH directions, and the reason it has to be is that
    /// nothing on this wire carries its own size. A peer one minor behind reads a 144-byte tail as
    /// 140 and every trailing section after it — including the SPIR-V — moves; a peer one minor
    /// ahead does the mirror image. Neither produces an error, both produce a picture. So the only
    /// safe answer to "can I talk to this peer" is a version equality test, and this pins that it
    /// stays one until a run of no-size-change minors makes a real window possible.
    ///
    /// The window's non-emptiness is not asserted here: it is a relation between two constants, so
    /// it belongs to the build, not to a test run — see the `const _` next to the constants
    /// themselves.
    #[test]
    fn the_compatibility_window_refuses_both_directions() {
        use crate::ids::{is_compatible, ABI_MIN_COMPAT_MINOR};
        assert!(is_compatible(abi_version()), "this build talks to itself");

        let v = |minor: u16| (u32::from(ABI_MAJOR) << 16) | u32::from(minor);
        assert!(
            !is_compatible(v(ABI_MIN_COMPAT_MINOR - 1)),
            "a peer below the window sends layouts this build cannot parse"
        );
        assert!(
            !is_compatible(v(ABI_MINOR + 1)),
            "a peer above the window sends layouts this build does not know the size of — refusing \
             it matters as much as refusing an older one"
        );
        assert!(
            !is_compatible(((u32::from(ABI_MAJOR) + 1) << 16) | u32::from(ABI_MINOR)),
            "a different major is a different protocol, whatever the minor says"
        );
        assert!(!is_compatible(0), "an unprogrammed register is not a peer");
    }

    /// ABI 0.25. A block-compressed tag has NO bytes-per-pixel, and the danger is that every existing
    /// caller sizes its copy as `w * h * bytes_per_pixel(tag)`. `bytes_per_pixel` therefore returns 0
    /// for the BC family — the same value it returns for an unknown tag, which every caller already
    /// treats as "fail closed" — and `image_bytes` is the helper that is correct for both families.
    #[test]
    fn compressed_tags_have_no_bytes_per_pixel_and_size_by_block() {
        use wire::tex_format as TF;
        for tag in [TF::BC4_UNORM, TF::BC4_SNORM, TF::BC5_UNORM, TF::BC5_SNORM] {
            assert!(TF::is_block_compressed(tag));
            assert_eq!(
                TF::bytes_per_pixel(tag),
                0,
                "a BC tag must report no bytes-per-pixel so w*h*bpp callers fail closed"
            );
            assert_eq!(TF::block_extent(tag), 4);
        }
        // BC4/RGTC1 = 8 B per 4x4 block, BC5/RGTC2 = 16 B.
        assert_eq!(TF::block_bytes(TF::BC4_UNORM), 8);
        assert_eq!(TF::block_bytes(TF::BC5_UNORM), 16);
        // A whole-block extent: 8x8 = 2x2 blocks.
        assert_eq!(TF::image_bytes(TF::BC4_UNORM, 8, 8), 4 * 8);
        assert_eq!(TF::image_bytes(TF::BC5_UNORM, 8, 8), 4 * 16);
        // THE case that a naive `w*h/16*block` gets wrong: a non-multiple-of-4 extent rounds UP to
        // whole blocks. 6x6 is 2x2 blocks (32 B for BC4), not 18 B and not 2.25 blocks.
        assert_eq!(TF::image_bytes(TF::BC4_UNORM, 6, 6), 4 * 8);
        assert_eq!(TF::image_bytes(TF::BC4_UNORM, 1, 1), 8);
        // Uncompressed tags keep reducing to w*h*bpp through the same helper, so one call site works
        // for both families.
        assert_eq!(TF::image_bytes(TF::RGBA8_UNORM, 6, 6), 6 * 6 * 4);
        assert_eq!(TF::image_bytes(TF::R32G32B32A32_UINT, 6, 6), 6 * 6 * 16);
        // An unknown tag stays 0 through both helpers — never a plausible-looking guess.
        assert_eq!(TF::image_bytes(9999, 6, 6), 0);
        // A 16 B/px target at max extent overflows u32; image_bytes is u64 for exactly this.
        assert_eq!(
            TF::image_bytes(TF::R32G32B32A32_UINT, 16384, 16384),
            16384u64 * 16384 * 16
        );
    }

    /// ABI 0.25. The integer predicate must cover exactly the two pure-integer colour tags: the host
    /// keys the `VkClearColorValue` arm and the blend-disable off it, and a float32 clear on an integer
    /// attachment is undefined behaviour rather than a wrong colour.
    #[test]
    fn only_the_rgba32_integer_tags_are_integer() {
        use wire::tex_format as TF;
        assert!(TF::is_integer(TF::R32G32B32A32_UINT));
        assert!(TF::is_integer(TF::R32G32B32A32_SINT));
        // The same-width FLOAT sibling is not integer — the pair is easy to confuse and they differ in
        // both the clear arm and whether blending is legal.
        assert!(!TF::is_integer(TF::R32G32B32A32_SFLOAT));
        assert!(!TF::is_integer(TF::RGBA8_UNORM));
        assert!(!TF::is_integer(TF::BC4_UNORM));
        // …and integer tags are not block-compressed, so the two families never overlap.
        assert!(!TF::is_block_compressed(TF::R32G32B32A32_UINT));
    }

    #[test]
    fn color_target_tags_exclude_sampled_only_formats() {
        use wire::tex_format as TF;

        for tag in 0..=TF::R32G32B32A32_SINT {
            let sampled_only = matches!(tag, TF::E5B9G9R9_UFLOAT | TF::R8G8B8A8_SNORM);
            assert_eq!(TF::is_color_target(tag), !sampled_only, "wrong capability for tag {tag}");
        }
        for tag in [TF::BC4_UNORM, TF::BC4_SNORM, TF::BC5_UNORM, TF::BC5_SNORM, u32::MAX] {
            assert!(!TF::is_color_target(tag), "sampled-only or unknown tag {tag} became renderable");
        }
    }

    /// ABI 0.24 SEGMENT BATCHING. The new op has to sit in the range the residency bits leave free:
    /// `pass_flags` lives in bits 30/31 of the SAME `op` word, so a batch op that collided with them
    /// would decode as a different op with different residency — and the two setters that write that
    /// word are both order-independent precisely because the op stays a tiny dense value.
    #[test]
    fn batch_op_is_free_of_the_pass_residency_bits() {
        use crate::wire::{pass_flags, vk_op};
        assert_eq!(vk_op::FORWARDED_CMDLIST_BATCH & pass_flags::MASK, 0);
        assert_eq!(pass_flags::op(vk_op::FORWARDED_CMDLIST_BATCH), vk_op::FORWARDED_CMDLIST_BATCH);
        // …and the batch op is distinct from every op that can appear INSIDE a batch, so a host that
        // walks sub-payloads can never mistake one for a nested batch.
        assert_ne!(vk_op::FORWARDED_CMDLIST_BATCH, vk_op::FORWARDED_CMDLIST);
        assert_ne!(vk_op::FORWARDED_CMDLIST_BATCH, vk_op::FORWARDED_CMDLIST_LOAD);
        assert_ne!(vk_op::FORWARDED_CMDLIST_BATCH, vk_op::FORWARDED);
        // The outer header of a batch carries NO residency bits (each sub-payload owns its own), so
        // it reads as "first AND last" — which is why elision must be disabled for it explicitly
        // rather than inferred from this word.
        let outer = vk_op::FORWARDED_CMDLIST_BATCH;
        assert!(pass_flags::first_in_pass(outer) && pass_flags::last_in_pass(outer));
    }

    /// ABI 0.23. The instanced-draw trio all spell absence with a ZERO, and all three are the
    /// `tex_swizzle` case rather than the `blend_flags`/`draw_flags` one: the zero encoding IS the
    /// pre-0.23 no-op, not a legal value whose meaning differs from the historical default.
    ///   * `attr_flags == 0` ⇒ per-vertex, the ONLY rate this wire could express before (one binding,
    ///     implicitly `VK_VERTEX_INPUT_RATE_VERTEX`).
    ///   * `instance_stride == 0` ⇒ no instance stream; the stride is synthesized by the guest packer,
    ///     so it is never 0 for a stream that exists.
    ///   * `first_instance == 0` is precisely the literal `0` the host passed to `cmd_draw` before the
    ///     field existed, so absence and an explicit zero are the same draw.
    #[test]
    fn instanced_draw_fields_spell_absence_with_zero_and_that_is_the_pre_023_meaning() {
        use wire::attr_flags as AF;
        assert!(!AF::per_instance(0), "a zero-filled attr is per-VERTEX — the pre-0.23 reading");
        assert!(AF::per_instance(AF::PER_INSTANCE));
        // The bit must not collide with anything else that could be packed into the same word later.
        assert_eq!(AF::PER_INSTANCE, 1);
        // A zero-filled draw carries firstInstance 0 — the value the host hardcoded — and a zero-filled
        // tail carries no instance stream, so the whole pre-0.23 wire decodes unchanged.
        use zerocopy::FromBytes;
        let d = wire::DrawCmdWire::read_from_bytes(&[0u8; size_of::<wire::DrawCmdWire>()]).unwrap();
        assert_eq!(d.first_instance, 0);
        let t = wire::ForwardedCmdListTail::read_from_bytes(
            &[0u8; size_of::<wire::ForwardedCmdListTail>()],
        )
        .unwrap();
        assert_eq!((t.instance_stride, t.instance_data_len), (0, 0));
        // The three structs all changed size, which is the gate that keeps a pre-0.23 payload from
        // being misparsed as a 0.23 one (the arrays are carved by stride before every trailing blob).
        assert_eq!(size_of::<wire::VertexAttrWire>(), 16);
        assert_eq!(size_of::<wire::DrawCmdWire>(), 64);
        // 212 since ABI 0.37 appended `set_count` (208 in 0.36 with the two per-stage specialization
        // counts + the data length, 196 in 0.34 with the three transform-feedback counts, 184 in 0.33
        // with the stencil block + `raster_flags2`, 144 in 0.32 `extra_color_count`, 140 in 0.30
        // `input_flags`, 136 in 0.28 `polygon_mode`, 132 in 0.25 `raster_samples`); the 0.23 offsets
        // above are unmoved, which is what keeps this test's instance-stream assertions meaningful
        // across the growth.
        assert_eq!(size_of::<wire::ForwardedCmdListTail>(), 216);
        assert_eq!(t.raster_samples, 0, "a zero-filled tail is single-sample, i.e. pre-0.25");
        assert_eq!(
            (t.vs_spec_count, t.fs_spec_count, t.spec_data_len),
            (0, 0, 0),
            "a zero-filled tail specializes neither stage, i.e. pre-0.36 — which is what makes every \
             payload written before specialization constants were carried still mean what it meant"
        );
        assert_eq!(t.polygon_mode, 0, "a zero-filled tail is FILL, i.e. pre-0.28");
        assert_eq!(t.input_flags, 0, "a zero-filled tail restarts on nothing, i.e. pre-0.30");
        assert_eq!(
            t.extra_color_count, 0,
            "a zero-filled tail renders into ONE colour attachment, i.e. pre-0.32 — which is what \
             makes every payload written before MRT existed still mean exactly what it meant"
        );
    }

    #[test]
    fn blend_constants_need_a_flag_because_all_zero_is_a_legal_colour() {
        use wire::blend_flags as BF;
        // ABI 0.21. The mirror-image of `tex_swizzle`: there, `0` is VK_COMPONENT_SWIZZLE_IDENTITY and
        // therefore definitionally the no-op, so no marker was needed. Here `(0,0,0,0)` is a REAL
        // constant colour — GL's own glBlendColor default, and `CONSTANT_COLOR × 0` is a meaningful
        // equation — so it cannot double as "absent". `CONSTANTS_SET` is what tells the two apart.
        assert_eq!(BF::unpack(0, [0.25, 0.5, 0.75, 1.0]), [0.0; 4], "absent ⇒ the pre-0.21 (0,0,0,0)");
        assert_eq!(
            BF::unpack(BF::CONSTANTS_SET, [0.25, 0.5, 0.75, 1.0]),
            [0.25, 0.5, 0.75, 1.0],
            "a set quad rides through verbatim"
        );
        // The one that would be lost without the flag: an EXPLICIT all-zero constant colour. It renders
        // the same as absent today (that is the accident this flag refuses to depend on), but the wire
        // now distinguishes them, so a host may treat them differently without an ABI break.
        assert_eq!(BF::unpack(BF::CONSTANTS_SET, [0.0; 4]), [0.0; 4]);
        // The blend equation itself lives in `raster_flags` and is untouched by this word — the live
        // capture from Cogl's blend-strings case is srcColor CONSTANT_COLOR / dstColor ZERO.
        use wire::raster_flags as RF;
        let rf = RF::pack(wire::cull_mode::NONE, false, true)
            | RF::pack_blend(
                /* VK_BLEND_FACTOR_CONSTANT_COLOR  */ 10,
                /* VK_BLEND_FACTOR_ZERO            */ 0,
                /* VK_BLEND_OP_ADD                 */ 0,
                /* srcAlpha CONSTANT_ALPHA         */ 12,
                /* dstAlpha ZERO                   */ 0,
                0,
            );
        assert!(RF::has_custom_blend(rf));
        assert_eq!(RF::blend_src_color(rf), 10, "CONSTANT_COLOR survives — it always did");
        assert_eq!(RF::blend_dst_color(rf), 0);
    }

    #[test]
    fn sampler_wrap_v_absent_means_v_mirrors_u() {
        use wire::sampler_flags as SF;
        // ABI 0.21. `TextureDescWire` did NOT change size here, so an older texdesc is byte-compatible
        // and no struct-size gate catches it — the marker has to carry the compatibility itself.
        // Pre-0.21 spelling: one REPEAT bit meant "every axis repeats".
        assert_eq!(SF::wrap_v(SF::REPEAT), (true, false), "absent ⇒ V mirrors U (repeat)");
        assert_eq!(SF::wrap_v(0), (false, false), "absent + U clamp-to-edge ⇒ V clamp-to-edge");
        assert_eq!(
            SF::wrap_v(SF::CLAMP_TO_BORDER),
            (false, true),
            "absent ⇒ V mirrors U (clamp-to-border)"
        );
        // The case the bug is about: repeat on S, clamp-to-edge on T. Under the old encoding this was
        // simply not expressible — REPEAT covered both axes.
        let mixed = SF::REPEAT | SF::pack_wrap_v(false, false);
        assert_ne!(mixed & SF::REPEAT, 0, "U still repeats");
        assert_eq!(SF::wrap_v(mixed), (false, false), "V clamps to edge INDEPENDENTLY of U");
        // …and its mirror.
        let mixed2 = SF::pack_wrap_v(true, false);
        assert_eq!(mixed2 & SF::REPEAT, 0, "U clamps to edge");
        assert_eq!(SF::wrap_v(mixed2), (true, false), "V repeats");
        // Both-repeat still round-trips (the overwhelmingly common sampler).
        assert_eq!(SF::wrap_v(SF::REPEAT | SF::pack_wrap_v(true, false)), (true, false));
        // The three new bits are disjoint from every older sampler_flags field.
        let older = SF::LINEAR
            | SF::REPEAT
            | SF::CLAMP_TO_BORDER
            | (SF::BORDER_MASK << SF::BORDER_SHIFT)
            | SF::PIXELS_BY_RESID
            | SF::DESC_IDENTITY;
        assert_eq!((SF::WRAP_V | SF::REPEAT_V | SF::CLAMP_TO_BORDER_V) & older, 0);
        assert_eq!(SF::border(SF::pack_wrap_v(true, true)), SF::BORDER_TRANSPARENT_BLACK);
    }

    #[test]
    fn depth_range_absent_means_the_legal_gl_default() {
        use wire::draw_flags as DF;
        // ABI 0.22. `(0.0, 1.0)` is the LEGAL default glDepthRange, so — exactly as with blend
        // constants — absence cannot be inferred from the value. The marker is what separates "this
        // draw carries no range" from "this draw asked for the default", and a zero-filled DrawCmdWire
        // decodes to the pre-0.22 hardcoded (0.0, 1.0).
        assert_eq!(DF::depth_range(0, 0.5, 0.75), (0.0, 1.0), "absent ⇒ the pre-0.22 default");
        assert_eq!(DF::depth_range(DF::DEPTH_RANGE_SET, 0.5, 1.0), (0.5, 1.0));
        assert_eq!(DF::depth_range(DF::DEPTH_RANGE_SET, 0.0, 0.5), (0.0, 0.5));
        // An EXPLICIT default survives as itself rather than decaying to "absent" — the case a
        // sentinel could not express.
        assert_eq!(DF::depth_range(DF::DEPTH_RANGE_SET, 0.0, 1.0), (0.0, 1.0));
        // The Cogl depth-test pair: the near-by-depth rectangle is made the FAR one by range alone.
        let (a_min, a_max) = DF::depth_range(DF::DEPTH_RANGE_SET, 0.5, 1.0);
        let (b_min, b_max) = DF::depth_range(DF::DEPTH_RANGE_SET, 0.0, 0.5);
        let z = |min: f32, max: f32, ndc: f32| min + ndc * (max - min);
        assert!(z(a_min, a_max, 0.25) > z(b_min, b_max, 0.75), "range inverts the depth order");
        // …and without it the order is the naive one, which is exactly the wrong answer.
        assert!(z(0.0, 1.0, 0.25) < z(0.0, 1.0, 0.75));
    }

    #[test]
    fn depth_load_absent_means_clear() {
        use wire::depth_flags as DF;
        // ABI 0.21. A zero-filled / pre-0.21 depth_flags must decode to "clear the depth attachment",
        // which is what every payload before this bit did — so a host that drops the bit renders what
        // it always rendered.
        assert!(!DF::loads(0), "absent ⇒ clear");
        assert!(!DF::loads(DF::pack(true, true, wire::depth_compare::LESS)), "a plain state clears");
        assert!(DF::loads(DF::pack(true, true, wire::depth_compare::LESS) | DF::LOAD));
        // Disjoint from TEST/WRITE and from the compare sub-field (bits 4–6), so a LOAD-ing state still
        // decodes its test/write/compare exactly.
        let f = DF::pack(true, false, wire::depth_compare::GREATER) | DF::LOAD;
        assert_ne!(f & DF::TEST, 0);
        assert_eq!(f & DF::WRITE, 0);
        assert_eq!((f & DF::COMPARE_MASK) >> DF::COMPARE_SHIFT, wire::depth_compare::GREATER);
        assert_eq!(DF::LOAD & (DF::TEST | DF::WRITE | DF::COMPARE_MASK), 0);
    }

    #[test]
    fn norm16_tex_formats_are_sized_2_4_8() {
        use wire::tex_format as T;
        // ABI 0.21. A mis-sized copy is the classic failure for a new texture format: `bytes_per_pixel`
        // is what the device decode validates `data_len` against AND what sizes the render-target
        // write-back, so both directions corrupt memory if this table is wrong. The 16-bit UNORM trio
        // is easy to confuse with the same-width float trio — pin both.
        assert_eq!(T::bytes_per_pixel(T::R16_UNORM), 2);
        assert_eq!(T::bytes_per_pixel(T::R16G16_UNORM), 4);
        assert_eq!(T::bytes_per_pixel(T::R16G16B16A16_UNORM), 8);
        assert_eq!(T::bytes_per_pixel(T::R16_SFLOAT), 2);
        assert_eq!(T::bytes_per_pixel(T::R16G16_SFLOAT), 4);
        assert_eq!(T::bytes_per_pixel(T::R16G16B16A16_SFLOAT), 8);
        // Distinct tags (a collision would silently reinterpret pixels), and still fail-closed above.
        assert_eq!((T::R16_UNORM, T::R16G16_UNORM, T::R16G16B16A16_UNORM), (16, 17, 18));
        // 19-24 became real tags in ABI 0.25 (RGBA32 integer + the BC4/BC5 family), so the
        // fail-closed probe moves past them. The BC tags report 0 here too, but for the OPPOSITE
        // reason — they are known and simply have no bytes-per-pixel — which is why the compressed
        // sizing has its own test rather than being asserted here.
        assert_eq!(T::bytes_per_pixel(25), 0, "an unknown tag stays fail-closed");
    }

    #[test]
    fn desc_identity_absent_means_positional_texture_routing() {
        use wire::sampler_flags as SF;
        // ABI 0.19. `set 0, binding 0` is a LEGAL descriptor identity, so — unlike `tex_format`'s
        // zero-is-RGBA8 or `color_write_mask`'s zero-is-RGBA — a zero pair cannot spell "absent".
        // Absence is the flag being clear, and it must keep the host on the historical positional
        // pairing; anything else would let a zero-filled texdesc claim (set 0, binding 0) and steal
        // the slot of whatever the guest really bound there.
        let zero = wire::TextureDescWire {
            width: 1,
            height: 1,
            data_len: 4,
            sampler_flags: 0,
            format: wire::tex_format::RGBA8_UNORM,
            set: 0,
            binding: 0,
            swizzle: wire::tex_swizzle::IDENTITY,
            row_pitch: 0,
            border_color: [0.0; 4],
            element: 0,
        };
        assert_eq!(zero.sampler_flags & SF::DESC_IDENTITY, 0, "absent field ⇒ positional routing");
        // ABI 0.35. The element follows the 0.20-swizzle rule rather than the 0.19 one: `0` is what a
        // one-record-per-binding wire always meant, so a zero-filled texdesc still names element 0.
        assert_eq!(zero.element, 0, "absent element ⇒ the first, which is the whole pre-0.35 array");
        // ABI 0.27. Unlike the identity pair above, a zero pitch IS the historical meaning ("rows are
        // tightly packed"), so it needs no marker bit — the 0.20-swizzle rule, not the 0.19 one.
        assert_eq!(zero.row_pitch, 0, "absent pitch ⇒ tightly packed, the pre-0.27 layout");
        // The bit is disjoint from every other sampler_flags field (LINEAR/REPEAT/CLAMP_TO_BORDER,
        // the 2-bit border preset at 3–4, PIXELS_BY_RESID at 5) — it must not disturb a texture that
        // is also forwarded by res_id, which is exactly what the compositor's window textures are.
        let others = SF::LINEAR
            | SF::REPEAT
            | SF::CLAMP_TO_BORDER
            | (SF::BORDER_MASK << SF::BORDER_SHIFT)
            | SF::PIXELS_BY_RESID;
        assert_eq!(SF::DESC_IDENTITY & others, 0, "DESC_IDENTITY owns a bit of its own");
        let both = SF::PIXELS_BY_RESID | SF::DESC_IDENTITY | SF::LINEAR;
        assert_ne!(both & SF::PIXELS_BY_RESID, 0);
        assert_ne!(both & SF::DESC_IDENTITY, 0);
        assert_eq!(SF::border(both), SF::BORDER_TRANSPARENT_BLACK, "border preset undisturbed");
    }

    #[test]
    fn tex_swizzle_zero_is_identity_so_it_needs_no_flag_bit() {
        use wire::tex_swizzle as TS;
        // ABI 0.20. This is the opposite case to `set`/`binding` above: each byte is a
        // VkComponentSwizzle value verbatim and VK_COMPONENT_SWIZZLE_IDENTITY *is* 0, so the all-zero
        // word already means "sample every channel unchanged" — the exact behaviour of every payload
        // written before the field existed. No `sampler_flags` bit is spent saying "this word is
        // meaningful", because there is no value of the word that needs to be told apart from absent.
        assert_eq!(TS::IDENTITY, 0);
        assert_eq!(TS::pack(TS::IDENTITY, TS::IDENTITY, TS::IDENTITY, TS::IDENTITY), 0);
        assert!(TS::is_identity(0), "a zero-filled texdesc is an unswizzled texture");
        // The explicit component-identity spelling must be recognised as a no-op too: Mesa's
        // vk_image_view_init resolves IDENTITY to R/G/B/A, so a peer that forwards the canonicalized
        // mapping without normalizing sends this instead of 0.
        assert!(TS::is_identity(TS::pack(TS::R, TS::G, TS::B, TS::A)));
        // Channels are independent and round-trip.
        let w = TS::pack(TS::R, TS::R, TS::R, TS::ONE); // GL_LUMINANCE emulated on an R8 image
        assert_eq!(TS::channel(w, TS::R_SHIFT), TS::R);
        assert_eq!(TS::channel(w, TS::G_SHIFT), TS::R);
        assert_eq!(TS::channel(w, TS::B_SHIFT), TS::R);
        assert_eq!(TS::channel(w, TS::A_SHIFT), TS::ONE);
        assert!(!TS::is_identity(w));
        assert!(TS::is_valid(w));
        // mutter's alpha-less RGB background: zink_clamp_void_swizzle forces A = ONE.
        assert!(!TS::is_identity(TS::pack(TS::R, TS::G, TS::B, TS::ONE)));
        // Out-of-range codes are rejected rather than guessed at.
        assert!(!TS::is_valid(TS::pack(TS::R, TS::G, TS::B, TS::MAX + 1)));
        assert!(!TS::is_valid(0xff00_0000));
    }

    #[test]
    fn raster_flags_blend_equation_round_trips() {
        use wire::raster_flags as RF;
        // ABI 0.15: the six blend sub-fields (VkBlendFactor/VkBlendOp values stored directly) pack
        // into bits 4–30 and unpack byte-exactly, disjoint from cull (bits 0–1) / front-face (bit 2) /
        // blend-enable (bit 3). Use max representable values (factor 0x1f, op 0x7) to catch overlap.
        let blend = RF::pack_blend(0x1f, 0x1f, 0x7, 0x1f, 0x1f, 0x7);
        let flags = RF::pack(wire::cull_mode::BACK, true, true) | blend;
        assert_eq!(RF::cull(flags), wire::cull_mode::BACK, "cull disjoint from blend bits");
        assert_ne!(flags & RF::FRONT_FACE_CW, 0, "front-face disjoint");
        assert_ne!(flags & RF::BLEND, 0, "blend-enable disjoint");
        assert!(RF::has_custom_blend(flags), "BLEND_CUSTOM set");
        assert_eq!(RF::blend_src_color(flags), 0x1f);
        assert_eq!(RF::blend_dst_color(flags), 0x1f);
        assert_eq!(RF::blend_color_op(flags), 0x7);
        assert_eq!(RF::blend_src_alpha(flags), 0x1f);
        assert_eq!(RF::blend_dst_alpha(flags), 0x1f);
        assert_eq!(RF::blend_alpha_op(flags), 0x7);
        // A zero equation with only BLEND set (older guest / advanced op) must NOT read as custom.
        let plain = RF::pack(wire::cull_mode::NONE, false, true);
        assert!(!RF::has_custom_blend(plain), "BLEND without BLEND_CUSTOM stays the default path");
    }

    #[test]
    fn color_write_mask_zero_means_rgba_and_masked_off_survives() {
        use wire::color_write_mask as CW;
        // ABI 0.17. The whole point of `SET`: an ABSENT field (a pre-0.17 guest, or any zero-filled
        // tail) must decode to RGBA — the mask the host hardcoded — while an explicit "write nothing"
        // must survive as 0. A bare 4-bit mask could not express both, and "write nothing" is exactly
        // Cogl's clip-stack scaffolding, the case this field exists for (item-6).
        assert_eq!(CW::unpack(0), CW::RGBA, "absent field ⇒ RGBA (pre-0.17 behaviour)");
        assert_eq!(CW::unpack(CW::pack(0)), 0, "explicit mask-everything-off survives");
        assert_eq!(CW::unpack(CW::pack(CW::RGBA)), CW::RGBA, "explicit RGBA round-trips");
        assert_eq!(CW::unpack(CW::pack(CW::R | CW::A)), CW::R | CW::A, "partial mask round-trips");
        // The channel bits are the VkColorComponentFlagBits values verbatim (R=1, G=2, B=4, A=8), so
        // the guest can pack a VkColorComponentFlags straight through with no translation table.
        assert_eq!((CW::R, CW::G, CW::B, CW::A), (1, 2, 4, 8));
        assert_eq!(CW::SET & CW::RGBA, 0, "the SET marker is disjoint from the channel bits");
    }

    #[test]
    fn pass_flags_absent_means_whole_pass_in_one_submit() {
        use wire::pass_flags as PF;
        // ABI 0.18, NEGATIVE polarity. A bare op word (a pre-0.18 guest, or any encoder that never
        // learned about residency) must decode as first AND last — one submit = one whole pass —
        // which is the preload-every-submit / write-back-every-submit behaviour that predates the
        // field. Anything else would silently drop a frame's write-back on an older guest.
        for op in [
            wire::vk_op::CLEAR,
            wire::vk_op::TRIANGLE,
            wire::vk_op::FORWARDED,
            wire::vk_op::FORWARDED_CMDLIST,
            wire::vk_op::FORWARDED_CMDLIST_LOAD,
        ] {
            assert_eq!(PF::op(op), op, "a bare op word carries no flag bits");
            assert!(PF::first_in_pass(op), "absent ⇒ first (⇒ preload from guest RAM)");
            assert!(PF::last_in_pass(op), "absent ⇒ last (⇒ write back to guest RAM)");
        }
        // The bits ride ABOVE the op enum (0–4) and strip back off cleanly in every combination.
        for (first, last) in [(true, true), (true, false), (false, true), (false, false)] {
            let w = PF::pack(wire::vk_op::FORWARDED_CMDLIST_LOAD, first, last);
            assert_eq!(PF::op(w), wire::vk_op::FORWARDED_CMDLIST_LOAD, "op survives the flags");
            assert_eq!(PF::first_in_pass(w), first);
            assert_eq!(PF::last_in_pass(w), last);
        }
        // Disjoint from every op value we can name, and from each other.
        assert_eq!(PF::MASK & 0xff, 0, "the flag bits cannot collide with the dense op enum");
        assert_eq!(PF::NOT_FIRST & PF::NOT_LAST, 0);
    }

    #[test]
    fn sampler_flags_border_preset_round_trips() {
        use wire::sampler_flags as SF;
        // ABI 0.15: CLAMP_TO_BORDER + a 2-bit border preset (bits 3–4) pack disjoint from LINEAR (bit 0)
        // / REPEAT (bit 1). Filtering + border coexist; the preset decodes back exactly.
        let f = SF::LINEAR | SF::CLAMP_TO_BORDER | (SF::BORDER_OPAQUE_WHITE << SF::BORDER_SHIFT);
        assert_ne!(f & SF::LINEAR, 0, "linear disjoint from border bits");
        assert_ne!(f & SF::CLAMP_TO_BORDER, 0, "clamp-to-border set");
        assert_eq!(f & SF::REPEAT, 0, "repeat untouched");
        assert_eq!(SF::border(f), SF::BORDER_OPAQUE_WHITE, "border preset decodes");
        // Default (no border) reads transparent-black (0) and no clamp-to-border bit.
        let plain = SF::LINEAR | SF::REPEAT;
        assert_eq!(plain & SF::CLAMP_TO_BORDER, 0);
        assert_eq!(SF::border(plain), SF::BORDER_TRANSPARENT_BLACK);
    }

    #[test]
    fn device_id_avoids_qxl_collision() {
        // ERRATA #6: 0x0100 is QXL under vendor 0x1B36; we must not use it.
        assert_ne!(PCI_DEVICE_ID, 0x0100);
        assert_eq!(PCI_VENDOR_ID, 0x1B36);
    }

    #[test]
    fn phase0_caps_are_poll_not_ioeventfd() {
        let c = regs::PHASE0_DEV_CAPS;
        assert!(c & regs::caps::POLL_SUBMIT != 0);
        // The stock vfio-user v0.1.3 crate has no ioeventfd — must not advertise it.
        assert!(c & regs::caps::IOEVENTFD_DOORBELL == 0);
    }

    #[test]
    fn submit_cmd_round_trips_through_bytes() {
        let cmd = SubmitCmd {
            ctx_id: 7,
            encoding: encoding::VULKAN_VENUSLIKE,
            payload_len: 512,
            flags: 0,
            seqno: 0xDEAD_BEEF_0000_0001,
            in_fence: 0,
            out_fence: 42,
        };
        let bytes = cmd.as_bytes();
        assert_eq!(bytes.len(), 40);
        let back = SubmitCmd::read_from_bytes(bytes).unwrap();
        assert_eq!(back.ctx_id, 7);
        assert_eq!(back.seqno, 0xDEAD_BEEF_0000_0001);
        assert_eq!(back.out_fence, 42);
    }

    #[test]
    fn ring_indices_default_zeroed_is_valid() {
        // FromBytes guarantees an all-zero page is a valid, empty ring.
        let zero = [0u8; 64];
        let idx = RingIndices::read_from_bytes(&zero).unwrap();
        assert_eq!(idx.tail, 0);
        assert_eq!(idx.head, 0);
        assert_eq!(idx.seqno_retired, 0);
    }

    #[test]
    fn hostile_short_buffer_is_rejected_not_ub() {
        // A truncated descriptor must fail cleanly, never read out of bounds.
        let short = [0u8; 8];
        assert!(Descriptor::read_from_bytes(&short).is_err());
    }
}
