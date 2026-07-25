//! Fixed-layout wire framing shared across the VM boundary.
//!
//! Every struct is `#[repr(C)]` with **no internal padding** (fields ordered so
//! `u64`s land on 8-byte offsets) and derives zerocopy's `FromBytes`/`IntoBytes`/
//! `Immutable`/`KnownLayout`, so a hostile guest's bytes can be reinterpreted
//! without UB and our writes never leak padding. Layout is asserted at compile
//! time in [`crate::layout_asserts`].

use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

/// Ring descriptor size in bytes (power of two for cheap index math).
pub const DESCRIPTOR_SIZE: usize = 32;

/// Message-class tags carried in [`MsgHeader::msg_type`] and [`Descriptor::msg_type`].
/// Our own enum values (cribbed from virtio-gpu's command taxonomy, ADR-0004).
pub mod msg_type {
    // Negotiation / capability (control ring)
    pub const NEGOTIATE: u32 = 0x0001;
    pub const GET_CAPSETS: u32 = 0x0002;
    pub const GET_DEVICE_INFO: u32 = 0x0003;
    // Context lifecycle (control ring)
    pub const CTX_CREATE: u32 = 0x0010;
    pub const CTX_ATTACH_RING: u32 = 0x0011;
    pub const CTX_DESTROY: u32 = 0x0012;
    // Resource lifecycle (control ring)
    pub const RESOURCE_CREATE_BLOB: u32 = 0x0020;
    pub const RESOURCE_ATTACH_BACKING: u32 = 0x0021;
    pub const RESOURCE_MAP_BLOB: u32 = 0x0022;
    pub const RESOURCE_UNMAP_BLOB: u32 = 0x0023;
    pub const RESOURCE_DESTROY: u32 = 0x0024;
    // Command submission (command ring)
    pub const SUBMIT_CMD: u32 = 0x0030;
    pub const FENCE_WAIT: u32 = 0x0031;
    // Presentation (control ring)
    pub const SET_SCANOUT_BLOB: u32 = 0x0040;
    pub const RESOURCE_FLUSH: u32 = 0x0041;
    pub const CURSOR_UPDATE: u32 = 0x0042;
    /// Reserved (body unfrozen) for the future media-redirection plane
    /// (`docs/adr/CLIENT-PLANE-COMPOSITOR.md` — forward a guest video sub-region's original
    /// bitstream to a client decode-into-overlay). Reserving the opcode now is additive and
    /// costless; it prevents a later ABI-minor collision. "Reserve early, freeze late."
    pub const MEDIA_REGION: u32 = 0x0043;
    // Control / async (host -> guest)
    pub const RESET: u32 = 0x0050;
    pub const EVENT: u32 = 0x0051;
}

/// Capset bitmap (which command sub-protocol a context speaks).
pub mod capset {
    pub const CAP_VULKAN: u32 = 1 << 0;
    pub const CAP_D3D12: u32 = 1 << 1;
    pub const CAP_DISPLAY_ONLY: u32 = 1 << 2;
    /// Accelerated 2D present: damage-rect scan-out + (later rungs) host-GPU
    /// convert/composite and a hardware cursor. Paired with the `DISPLAY_ACCEL` DEV_CAPS bit.
    pub const CAP_DISPLAY_2D: u32 = 1 << 3;
}

/// `CtxCreate::api_type`.
pub mod api_type {
    pub const DISPLAY: u32 = 0;
    pub const VULKAN: u32 = 1;
    pub const D3D12: u32 = 2;
}

/// `SubmitCmd::encoding` — tags the opaque payload's sub-protocol. Framing never
/// parses the payload; only the matching host decoder does.
pub mod encoding {
    pub const VULKAN_VENUSLIKE: u32 = 1;
    pub const D3D12_DDI: u32 = 2;
    pub const DXGI_PRESENT: u32 = 3;
    /// Phase-0 bring-up payload: a [`super::ClearPresent`] — clear an image to a
    /// colour and write it to a guest scanout address. Proves the whole pipeline
    /// end-to-end before the real Vulkan encoder exists.
    pub const DISPLAY_CLEAR: u32 = 0x0100;
    /// DRM/KMS present payload: a [`super::ScanoutPresent`] — the guest already
    /// holds pixels in a contiguous framebuffer (drawn by fbcon / a compositor) and
    /// asks the host to scan it out. The host *reads* the framebuffer from guest RAM
    /// (opposite direction to [`DISPLAY_CLEAR`], which writes) and presents it. This
    /// is what the real Linux DRM/KMS guest driver submits on every page-flip.
    pub const DISPLAY_SCANOUT: u32 = 0x0101;
    /// Like [`DISPLAY_SCANOUT`] but the payload is a [`super::ScanoutPresentDamaged`],
    /// which appends a damage rect (`dx,dy,dw,dh`): only that sub-region changed since the
    /// last present, so the host reads/converts/encodes just those rows into a persistent
    /// per-VM scanout surface. Additive — a device advertising `DISPLAY_ACCEL`
    /// (`regs::caps`) accepts it; a legacy guest keeps sending full-frame `DISPLAY_SCANOUT`.
    pub const DISPLAY_SCANOUT_DAMAGE: u32 = 0x0102;
}

/// `ResourceCreateBlob::blob_mem` (virtio-gpu blob semantics).
pub mod blob_mem {
    pub const GUEST: u32 = 1;
    pub const HOST3D: u32 = 2;
    pub const HOST3D_GUEST: u32 = 3;
}

/// Scanout pixel formats (subset; extend as needed). Values are our own, not fourcc.
pub mod format {
    pub const B8G8R8A8: u32 = 1;
    pub const R8G8B8A8: u32 = 2;
    pub const B8G8R8X8: u32 = 3;
}

/// [`CursorUpdate::flags`] bits (see `docs/adr/CLIENT-PLANE-COMPOSITOR.md` D2). All bits are
/// frozen now — the runtime for `WARP`/`RELATIVE` is deferred, but reserving the bits is free and
/// forecloses an expensive body re-freeze later.
pub mod cursor_flags {
    /// Clear = **hide** the cursor (text caret, plane HW→SW handoff, relative-lock). Set = visible.
    pub const VISIBLE: u32 = 1 << 0;
    /// Only `pos_*` is fresh; retain the last-defined shape (a pure move).
    pub const MOVE_ONLY: u32 = 1 << 1;
    /// `shape_ref` is a `ResourceTable` res_id (post-PR4); clear = a guest-physical address.
    pub const SHAPE_BY_RESID: u32 = 1 << 2;
    /// The sprite's alpha is premultiplied (the DRM cursor default) — the viewer blends
    /// `ONE / ONE_MINUS_SRC_ALPHA`; clear = straight alpha.
    pub const PREMULTIPLIED: u32 = 1 << 3;
    /// `pos_*` is an authoritative **teleport**: a driving client-composite viewer must snap its
    /// local pointer notion to it (guest-initiated warp / recenter), not ignore it as routine move.
    pub const WARP: u32 = 1 << 4;
    /// The guest entered pointer-lock / relative mode: the overlay hides and the viewer grabs the
    /// pointer, sending relative deltas. Runtime deferred (PR-C7); the bit is frozen now.
    pub const RELATIVE: u32 = 1 << 5;
}

/// [`Descriptor::flags`] bits.
pub mod desc_flags {
    /// This descriptor carries an inline fence (`SubmitCmd::out_fence` valid).
    pub const FENCED: u32 = 1 << 0;
    /// Payload bytes live inline right after the descriptor (small messages),
    /// rather than in the ring's data region at `data_offset`.
    pub const INLINE: u32 = 1 << 1;
    /// Payload lives **out-of-line** at an absolute guest-physical address carried in
    /// [`Descriptor::payload_addr`] (the field otherwise `_reserved`), not at
    /// `ring_base + data_offset`. Used for large SUBMIT_CMD bodies that don't fit the
    /// per-slot ring payload region — e.g. a `vk_op::FORWARDED` draw carrying the guest
    /// app's vertex/fragment SPIR-V (KBs). The host DMA-reads `len` bytes from that address
    /// exactly as it already does for `VulkanWorkload::scanout_addr`, so no new host DMA
    /// capability is required. `len` is still bounded to 64 MiB.
    pub const PAYLOAD_ABS: u32 = 1 << 2;
}

/// Per-context index words, shared directly between guest and host via the
/// sparse-mmap index page (`regs::INDEX_PAGE + i*CMD_RING_STRIDE`). One cacheline,
/// 64-byte aligned to avoid false sharing between adjacent rings.
///
/// Ownership: guest writes `tail`/`seqno_submit`; host writes `head`/`seqno_retired`
/// /`status`. Access is plain memory with explicit `release`/`acquire` fences at the
/// producer/consumer boundaries (see `infinigpu-ring`).
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C, align(64))]
pub struct RingIndices {
    /// Producer index (guest bumps after publishing descriptors).
    pub tail: u32,
    /// Consumer index (host advances after consuming).
    pub head: u32,
    /// Last submitted seqno (guest).
    pub seqno_submit: u64,
    /// Highest retired seqno (host); guest reads to resolve fences.
    pub seqno_retired: u64,
    /// Per-ring error / back-pressure bits (host).
    pub status: u32,
    /// Pad to a full 64-byte cacheline.
    pub _reserved: [u32; 9],
}

/// A ring descriptor: a fixed 32-byte record referencing one message's payload.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct Descriptor {
    /// [`msg_type`] tag.
    pub msg_type: u32,
    /// [`desc_flags`] bits.
    pub flags: u32,
    /// Payload length in bytes.
    pub len: u32,
    /// Byte offset of the payload within the ring's data region (ignored when
    /// [`desc_flags::INLINE`] is set).
    pub data_offset: u32,
    /// Submission seqno for this descriptor.
    pub seqno: u64,
    /// Absolute guest-physical address of the payload when [`desc_flags::PAYLOAD_ABS`]
    /// is set (otherwise 0 / reserved). Lets a large out-of-line body live outside the
    /// ring's fixed per-slot payload region.
    pub payload_addr: u64,
}

/// TLV message header (`{type, length}`) for skip-unknown forward-compat. Precedes
/// a fixed or postcard-encoded message body.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct MsgHeader {
    pub msg_type: u32,
    /// Body length in bytes, not including this header.
    pub length: u32,
}

/// Geometry header describing a command/control ring (magic + ABI + capacity).
/// For the inline-header transport it sits at the ring base; for vfio-user the
/// same values are mirrored in device registers.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct RingGeometry {
    /// [`crate::ids::DEV_MAGIC`].
    pub magic: u32,
    pub abi_major: u16,
    pub abi_minor: u16,
    /// Number of descriptor slots (power of two).
    pub capacity: u32,
    /// Descriptor stride in bytes ([`DESCRIPTOR_SIZE`]).
    pub desc_stride: u32,
    /// Byte offset of the data region from the ring base.
    pub data_offset: u32,
    /// Length of the data region in bytes.
    pub data_len: u32,
    pub flags: u32,
    pub _reserved: u32,
}

// ---- Control-ring messages (fixed bodies; variable-shape ones use postcard) ----

/// `NEGOTIATE` request/response body.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct Negotiate {
    pub abi_major: u16,
    pub abi_minor: u16,
    /// Requested (or, in the response, granted) capset bitmap ([`capset`]).
    pub capsets: u32,
    pub flags: u32,
    pub _reserved: u32,
}

/// `CTX_CREATE` body.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct CtxCreate {
    pub ctx_id: u32,
    pub capset_id: u32,
    /// [`api_type`].
    pub api_type: u32,
    pub flags: u32,
}

/// `RESOURCE_CREATE_BLOB` body.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct ResourceCreateBlob {
    pub res_id: u32,
    pub ctx_id: u32,
    /// [`blob_mem`].
    pub blob_mem: u32,
    pub blob_flags: u32,
    pub size: u64,
}

/// `RESOURCE_ATTACH_BACKING` body — a fixed header followed by `num_entries` [`MemEntry`]s (the
/// guest-physical segments that back a blob). The host records them in its per-VM `ResourceTable`
/// and later resolves each through the IOVA table before any dereference. `num_entries` is bounded
/// by the host (fail-closed) so a hostile guest can't force an unbounded read.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct AttachBacking {
    pub res_id: u32,
    /// Number of [`MemEntry`]s that follow this header in the payload.
    pub num_entries: u32,
}

/// One guest-physical backing segment (follows an [`AttachBacking`] header). Mirrors virtio-gpu's
/// `virtio_gpu_mem_entry`: an address + length pair. `length` sums (overflow-checked host-side)
/// must cover the blob's declared size.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct MemEntry {
    pub addr: u64,
    pub length: u64,
}

/// `RESOURCE_MAP_BLOB` body.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct MapBlob {
    pub res_id: u32,
    pub flags: u32,
    /// Offset into the BAR2 aperture at which to window this blob.
    pub offset: u64,
}

/// `SUBMIT_CMD` body (followed by `payload_len` opaque bytes).
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct SubmitCmd {
    pub ctx_id: u32,
    /// [`encoding`].
    pub encoding: u32,
    pub payload_len: u32,
    pub flags: u32,
    pub seqno: u64,
    /// Wait for this seqno before executing (0 = none).
    pub in_fence: u64,
    /// Signal this seqno on completion (0 = none).
    pub out_fence: u64,
}

/// Inline fence record / `FENCE_WAIT` body.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct Fence {
    pub ctx_id: u32,
    pub flags: u32,
    pub seqno: u64,
}

/// `SET_SCANOUT_BLOB` body.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct SetScanoutBlob {
    pub scanout_id: u32,
    pub res_id: u32,
    pub width: u32,
    pub height: u32,
    /// [`format`].
    pub format: u32,
    pub stride: u32,
}

/// `RESOURCE_FLUSH` body — "present"; host imports the blob dma-buf, encodes, and
/// feeds the console relay. Rect is the damaged region.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct ResourceFlush {
    pub res_id: u32,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub _reserved: u32,
}

/// Phase-0 `DISPLAY_CLEAR` payload (see [`encoding::DISPLAY_CLEAR`]): render an
/// `width`×`height` image cleared to `rgba` (linear 0.0–1.0) and DMA-write the
/// resulting `R8G8B8A8` pixels to guest address `scanout_addr`.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct ClearPresent {
    pub width: u32,
    pub height: u32,
    pub rgba: [f32; 4],
    pub scanout_addr: u64,
}

/// [`VulkanWorkload::op`] — the hand-rolled Vulkan workload the guest's thin ICD names for
/// the host to replay (Phase-0 own-remoting subset; a fuller ICD serializes a vkCmd* stream
/// into a trailing opaque region — `SubmitCmd::payload_len` past this fixed header).
pub mod vk_op {
    /// Clear an image to `bg` on the host GPU (a real `vkCmdClear`/render-pass LOAD_CLEAR).
    pub const CLEAR: u32 = 0;
    /// Draw a shader-executed triangle over `bg` — real SM/pipeline execution on the host GPU.
    pub const TRIANGLE: u32 = 1;
    /// **Forwarded draw** (Phase-1 own-ICD, `docs/adr/GUEST-ICD-IMPLEMENTATION.md`): the guest
    /// ICD serialized a real app's shaders + draw. The [`VulkanWorkload`] is immediately
    /// followed by a [`ForwardedDrawTail`] + the SPIR-V blobs + entry-point names; the host
    /// compiles the forwarded SPIR-V with the real driver and replays the draw (no fixed op).
    pub const FORWARDED: u32 = 2;
    /// **Forwarded command list** (Phase-2b, `docs/3D-COMPLETENESS-ROADMAP.md`): the superset of
    /// [`FORWARDED`] that carries a real mesh — a vertex buffer (+ optional index buffer), a
    /// vertex-input layout, and an ordered list of draws (multi-draw) each with its own viewport.
    /// The [`VulkanWorkload`] is followed by a [`ForwardedCmdListTail`] and its trailing sections
    /// (see that struct's docs). This is the op that makes any real vertex-buffered geometry render;
    /// [`FORWARDED`] remains the bufferless single-draw fast path (the built-in triangle, fullscreen
    /// shader passes). Both share the same SPIR-V-compile + present machinery host-side.
    pub const FORWARDED_CMDLIST: u32 = 3;
    /// **Forwarded command list that LOADS the target instead of clearing it** (item-6 gate 6). Byte-for-byte
    /// the same payload as [`FORWARDED_CMDLIST`]; the only difference is the load-op. Real content rebinds
    /// state between draws (GNOME's top bar is ~11 draws in one render pass, each with its own vertex buffer
    /// and glyph atlas), so the guest ICD splits a pass into SEGMENTS of consecutive draws sharing identical
    /// state and forwards one submit per segment. The pass's clear belongs to the FIRST segment only — every
    /// later segment must draw ON TOP of what the earlier ones produced, so the host seeds the colour target
    /// with the current `scanout_addr` contents (upload + `LOAD_OP_LOAD`) rather than clearing to `bg`.
    /// A host that doesn't know this op fails closed (unknown op → dropped, fence still retires).
    pub const FORWARDED_CMDLIST_LOAD: u32 = 4;
}

/// **Pass residency** (ABI 0.18) — where one forwarded submit sits inside the guest render pass it
/// was cut out of. Carried in the TOP two bits of [`VulkanWorkload::op`], right beside the load-op
/// the same word already encodes ([`vk_op::FORWARDED_CMDLIST_LOAD`]); the op enum itself is a tiny
/// dense range (0–4), so the high bits were free and no struct grew.
///
/// **Why it exists.** The guest ICD splits ONE guest render pass into N SEGMENTS — a new segment on
/// every state change, so the segment count scales with STATE CHANGES, not with damage (GNOME's top
/// bar is 11 draws in one pass ⇒ 11 submits, item-6). Before this, EVERY segment paid four full-frame
/// traversals on the single blocking vfio-user thread: a DMA read of the guest target for the LOAD
/// preload, a staging upload into the colour image, a device readback, and a DMA write back into
/// guest RAM. At 1920x1080 that is ~8.3 MB in and ~8.3 MB out *per segment*. With these bits the
/// host keeps ONE resident host-side target for the whole pass: it reads guest RAM only at the pass's
/// first segment and writes it back only after the last — one guest render pass, one write-back.
///
/// **Polarity is NEGATIVE, and deliberately so.** Both bits are "this is NOT the first / NOT the last
/// segment". A payload with them CLEAR therefore says "first AND last" — a whole pass in one submit —
/// which is exactly the preload-every-submit / write-back-every-submit behaviour that predates this
/// field. So a pre-0.18 guest, a zero-filled header, or any encoder that never learned about
/// residency is byte- and semantics-identical to before. Same discipline as
/// [`color_write_mask::SET`]: the absent field must decode to the historical default.
///
/// A host that does not know these bits MUST mask them off before matching the op ([`pass_flags::op`]),
/// or every forwarded submit looks like an unknown op and is dropped.
pub mod pass_flags {
    /// This submit is **not** the first segment of its guest render pass ⇒ an earlier segment already
    /// seeded the host-resident target, so the host must NOT re-read guest RAM for the LOAD preload.
    pub const NOT_FIRST: u32 = 1 << 30;
    /// This submit is **not** the last segment of its guest render pass ⇒ more segments will draw
    /// into the same target, so the host must NOT write the frame back to guest RAM yet.
    pub const NOT_LAST: u32 = 1 << 31;
    /// Both flag bits — mask them off to recover the [`super::vk_op`] value.
    pub const MASK: u32 = NOT_FIRST | NOT_LAST;

    /// The [`super::vk_op`] value carried in an `op` word, with the residency bits stripped.
    pub const fn op(word: u32) -> u32 {
        word & !MASK
    }
    /// True when this submit opens its guest render pass (or is a whole pass on its own). Unset bits
    /// ⇒ `true`, the pre-0.18 default: read the target from guest RAM for the LOAD preload.
    pub const fn first_in_pass(word: u32) -> bool {
        word & NOT_FIRST == 0
    }
    /// True when this submit closes its guest render pass (or is a whole pass on its own). Unset bits
    /// ⇒ `true`, the pre-0.18 default: DMA the finished frame back into guest RAM.
    pub const fn last_in_pass(word: u32) -> bool {
        word & NOT_LAST == 0
    }
    /// Pack an op value plus its position in the pass into one `op` word.
    pub const fn pack(op: u32, first_in_pass: bool, last_in_pass: bool) -> u32 {
        (op & !MASK)
            | if first_in_pass { 0 } else { NOT_FIRST }
            | if last_in_pass { 0 } else { NOT_LAST }
    }
}

/// Vertex-attribute formats on the wire ([`VertexAttrWire::format`]) — our own small enum so the
/// wire doesn't couple to any Vulkan header's numeric values; the host maps each to the real
/// `VkFormat`. Covers the attribute types a typical mesh vertex uses (float position/normal/uv +
/// packed 8-bit colour). Unknown values map host-side to the widest float (fail-safe: the driver
/// reads at most the declared stride, never past the vertex buffer).
pub mod vk_vformat {
    /// `float` — one 32-bit float.
    pub const R32_SFLOAT: u32 = 0;
    /// `vec2` — two 32-bit floats (2D position / UV).
    pub const R32G32_SFLOAT: u32 = 1;
    /// `vec3` — three 32-bit floats (position / normal / colour).
    pub const R32G32B32_SFLOAT: u32 = 2;
    /// `vec4` — four 32-bit floats (colour / tangent).
    pub const R32G32B32A32_SFLOAT: u32 = 3;
    /// Packed 8-bit-per-channel normalized colour (`u8[4]` → `vec4` in `[0,1]`).
    pub const R8G8B8A8_UNORM: u32 = 4;
    /// One 32-bit unsigned integer (e.g. a packed colour / index id read as `uint`).
    pub const R32_UINT: u32 = 5;
}

/// Index-buffer element width ([`ForwardedCmdListTail::index_type`]).
pub mod index_type {
    pub const U16: u32 = 0;
    pub const U32: u32 = 1;
}

/// Depth compare-op on the wire (the `compare` sub-field of [`ForwardedCmdListTail::depth_flags`]) —
/// our own small enum the host maps to `VkCompareOp`. Values 0–7 fit the 3-bit compare sub-field.
pub mod depth_compare {
    pub const NEVER: u32 = 0;
    pub const LESS: u32 = 1;
    pub const EQUAL: u32 = 2;
    pub const LESS_OR_EQUAL: u32 = 3;
    pub const GREATER: u32 = 4;
    pub const NOT_EQUAL: u32 = 5;
    pub const GREATER_OR_EQUAL: u32 = 6;
    pub const ALWAYS: u32 = 7;
}

/// Bit layout of [`ForwardedCmdListTail::depth_flags`] (Phase-2d). A host adds a depth attachment iff
/// `TEST | WRITE` is set; the `compare` sub-field (a [`depth_compare`] value) sits in bits 4–6.
pub mod depth_flags {
    /// Enable the depth test.
    pub const TEST: u32 = 1 << 0;
    /// Write passing fragments' depth to the buffer.
    pub const WRITE: u32 = 1 << 1;
    /// Bit offset of the [`depth_compare`] sub-field.
    pub const COMPARE_SHIFT: u32 = 4;
    /// Mask (pre-shift applied) selecting the compare sub-field.
    pub const COMPARE_MASK: u32 = 0x7 << 4;
    /// Pack a `(test, write, compare)` triple into the field.
    pub const fn pack(test: bool, write: bool, compare: u32) -> u32 {
        (test as u32) | ((write as u32) << 1) | ((compare & 0x7) << COMPARE_SHIFT)
    }
}

/// Cull mode on the wire (the `cull` sub-field of [`ForwardedCmdListTail::raster_flags`]) — our own
/// small enum the host maps to `VkCullModeFlags`. `NONE` (0) is the pre-0.12 default, so an older
/// guest sending `raster_flags == 0` culls nothing exactly as before.
pub mod cull_mode {
    /// No face culling (the pre-0.12 host default).
    pub const NONE: u32 = 0;
    /// Cull front faces.
    pub const FRONT: u32 = 1;
    /// Cull back faces (the common case for solid closed meshes).
    pub const BACK: u32 = 2;
    /// Cull both (renders nothing — rare, but a valid Vulkan state).
    pub const FRONT_AND_BACK: u32 = 3;
}

/// Bit layout of [`ForwardedCmdListTail::raster_flags`] (Phase-2d A5, ABI 0.12; blend equation added
/// in 0.15) — the static fixed-function rasterization + blend state the host's `build_pipeline` used to
/// hardcode (cull NONE, front-face CCW, blend off). `0` reproduces that exact default, so a pre-0.12
/// guest is byte- and semantics-identical.
///
/// Cull/front-face/blend-enable occupy bits 0–3. When `BLEND` is set, the FULL colour-blend equation
/// optionally rides in bits 4–30 (`BLEND_CUSTOM`): six sub-fields carrying the `VkBlendFactor`/
/// `VkBlendOp` values DIRECTLY (identical to the Vulkan enums, exactly like `cull` mirrors
/// `VkCullModeFlagBits`) — factors are 5 bits (VkBlendFactor 0–18), ops 3 bits (basic VkBlendOp 0–4).
/// `BLEND` WITHOUT `BLEND_CUSTOM` is the pre-0.15 meaning: standard src-alpha-over (so an older guest,
/// or one whose blend op is an unrepresentable advanced op, is unchanged). MSAA is still deferred.
pub mod raster_flags {
    /// Bit offset of the [`cull_mode`] sub-field (bits 0–1).
    pub const CULL_SHIFT: u32 = 0;
    /// Mask selecting the [`cull_mode`] sub-field.
    pub const CULL_MASK: u32 = 0x3;
    /// Front face is clockwise when set; counter-clockwise (the pre-0.12 default) when clear.
    pub const FRONT_FACE_CW: u32 = 1 << 2;
    /// Enable blending on the colour attachment. Without `BLEND_CUSTOM`, standard src-alpha-over.
    pub const BLEND: u32 = 1 << 3;

    /// A full blend equation (the six sub-fields below) is present in bits 4–30 (ABI 0.15). Only
    /// meaningful with `BLEND` set. Clear ⇒ the host uses its pre-0.15 src-alpha-over default.
    pub const BLEND_CUSTOM: u32 = 1 << 30;
    /// 5-bit `VkBlendFactor` sub-fields and 3-bit `VkBlendOp` sub-fields (values stored directly).
    pub const FACTOR_MASK: u32 = 0x1f;
    pub const OP_MASK: u32 = 0x7;
    pub const SRC_COLOR_SHIFT: u32 = 4; //  bits 4–8   srcColorBlendFactor
    pub const DST_COLOR_SHIFT: u32 = 9; //  bits 9–13  dstColorBlendFactor
    pub const COLOR_OP_SHIFT: u32 = 14; //  bits 14–16 colorBlendOp
    pub const SRC_ALPHA_SHIFT: u32 = 17; // bits 17–21 srcAlphaBlendFactor
    pub const DST_ALPHA_SHIFT: u32 = 22; // bits 22–26 dstAlphaBlendFactor
    pub const ALPHA_OP_SHIFT: u32 = 27; //  bits 27–29 alphaBlendOp

    /// Disable depth clipping and clamp fragment depth to `[near, far]` instead (ABI 0.15) — the
    /// pipeline's `depthClampEnable`, or an explicit `VkPipelineRasterizationDepthClipStateCreateInfoEXT`
    /// that turns clipping off. Clear ⇒ the default (clip primitives at the near/far planes). The host
    /// sets `depthClampEnable(true)`, which in core Vulkan also disables depth *clipping* (clip defaults
    /// to `!clamp` without VK_EXT_depth_clip_enable) — so geometry past the planes is kept and clamped
    /// rather than dropped (skyboxes, shadow/decal volumes). Bit 31, disjoint from the blend field
    /// (bits 4–30); survives the EDS1 repack like every other sub-field.
    pub const DEPTH_CLAMP: u32 = 1 << 31;

    /// Pack a `(cull, front_face_cw, blend)` triple into the field.
    pub const fn pack(cull: u32, front_face_cw: bool, blend: bool) -> u32 {
        ((cull & CULL_MASK) << CULL_SHIFT)
            | ((front_face_cw as u32) << 2)
            | ((blend as u32) << 3)
    }
    /// Extract the [`cull_mode`] value.
    pub const fn cull(flags: u32) -> u32 {
        (flags >> CULL_SHIFT) & CULL_MASK
    }
    /// Pack the six blend sub-fields + the `BLEND_CUSTOM` marker (assumes `BLEND` set separately).
    pub const fn pack_blend(
        src_color: u32,
        dst_color: u32,
        color_op: u32,
        src_alpha: u32,
        dst_alpha: u32,
        alpha_op: u32,
    ) -> u32 {
        BLEND_CUSTOM
            | ((src_color & FACTOR_MASK) << SRC_COLOR_SHIFT)
            | ((dst_color & FACTOR_MASK) << DST_COLOR_SHIFT)
            | ((color_op & OP_MASK) << COLOR_OP_SHIFT)
            | ((src_alpha & FACTOR_MASK) << SRC_ALPHA_SHIFT)
            | ((dst_alpha & FACTOR_MASK) << DST_ALPHA_SHIFT)
            | ((alpha_op & OP_MASK) << ALPHA_OP_SHIFT)
    }
    /// True when a full blend equation is packed (bits 4–30) rather than the default src-alpha-over.
    pub const fn has_custom_blend(flags: u32) -> bool {
        flags & BLEND_CUSTOM != 0
    }
    pub const fn blend_src_color(flags: u32) -> u32 {
        (flags >> SRC_COLOR_SHIFT) & FACTOR_MASK
    }
    pub const fn blend_dst_color(flags: u32) -> u32 {
        (flags >> DST_COLOR_SHIFT) & FACTOR_MASK
    }
    pub const fn blend_color_op(flags: u32) -> u32 {
        (flags >> COLOR_OP_SHIFT) & OP_MASK
    }
    pub const fn blend_src_alpha(flags: u32) -> u32 {
        (flags >> SRC_ALPHA_SHIFT) & FACTOR_MASK
    }
    pub const fn blend_dst_alpha(flags: u32) -> u32 {
        (flags >> DST_ALPHA_SHIFT) & FACTOR_MASK
    }
    pub const fn blend_alpha_op(flags: u32) -> u32 {
        (flags >> ALPHA_OP_SHIFT) & OP_MASK
    }
}

/// Bit layout of [`ForwardedCmdListTail::color_write_mask`] (ABI 0.17) — the pipeline's
/// `pColorBlendState->pAttachments[0].colorWriteMask`, which the host's `build_pipeline` used to
/// hardcode to `RGBA`.
///
/// **Why it needs its own field.** [`raster_flags`] has no room: bits 0–1 cull, 2 front-face, 3 blend,
/// 4–29 the blend equation, 30 `BLEND_CUSTOM`, 31 `DEPTH_CLAMP` — every bit is allocated, and this
/// state applies whether blending is on or off, so it cannot alias the blend sub-fields.
///
/// **Why `SET` exists.** The interesting value is `colorWriteMask == 0` (write NOTHING): Cogl builds
/// its clip stack by drawing scaffolding geometry — including a full-screen `(-1,-1)..(1,1)` quad on
/// the merge paths — with `glColorMask(FALSE,FALSE,FALSE,FALSE)` and an untextured default pipeline
/// that is opaque WHITE (`cogl-clip-stack-gl.c`). Ignoring the mask composited that invisible
/// scaffolding as solid white over the desktop (item-6). So "no bits set" must be distinguishable
/// from "field absent", which rules out a bare 4-bit mask whose zero would have to mean RGBA. `SET`
/// says the low four bits are authoritative; a whole-word `0` (a pre-0.17 guest, or a zero-filled
/// tail) still means RGBA — write every channel, exactly as before.
///
/// The channel bits are `VkColorComponentFlagBits` values DIRECTLY (R=1, G=2, B=4, A=8), the same
/// discipline `cull` uses for `VkCullModeFlagBits`.
pub mod color_write_mask {
    /// Write the red channel (`VK_COLOR_COMPONENT_R_BIT`).
    pub const R: u32 = 1 << 0;
    /// Write the green channel (`VK_COLOR_COMPONENT_G_BIT`).
    pub const G: u32 = 1 << 1;
    /// Write the blue channel (`VK_COLOR_COMPONENT_B_BIT`).
    pub const B: u32 = 1 << 2;
    /// Write the alpha channel (`VK_COLOR_COMPONENT_A_BIT`).
    pub const A: u32 = 1 << 3;
    /// All four channels — the historical (and overwhelmingly common) value.
    pub const RGBA: u32 = R | G | B | A;
    /// The low four bits are authoritative. Clear ⇒ the field is absent/unset ⇒ [`RGBA`].
    pub const SET: u32 = 1 << 4;

    /// Pack a `VkColorComponentFlags` value into the wire field (always marks it [`SET`], so a mask
    /// of `0` survives the round trip as "write nothing" rather than decaying to [`RGBA`]).
    pub const fn pack(mask: u32) -> u32 {
        SET | (mask & RGBA)
    }
    /// The channel mask a host should apply: the packed value when [`SET`], else [`RGBA`] (the
    /// pre-0.17 default — an older guest, or any zero-filled field, renders identically).
    pub const fn unpack(field: u32) -> u32 {
        if field & SET != 0 {
            field & RGBA
        } else {
            RGBA
        }
    }
}

/// Primitive topology on the wire ([`ForwardedDrawTail::topology`]) — our own small enum so the
/// wire doesn't couple to any Vulkan header's numeric values; the host maps it to the real
/// `VkPrimitiveTopology`. Phase 1 only needs the triangle list; unknown values map to it.
pub mod vk_topology {
    pub const TRIANGLE_LIST: u32 = 0;
    pub const TRIANGLE_STRIP: u32 = 1;
    /// A quad drawn as a fan — the shape Clutter/Cogl (and therefore GNOME Shell) uses for every
    /// rectangle. Missing it was NOT harmless: the guest mapped every non-STRIP topology to
    /// TRIANGLE_LIST, so a 4-vertex fan replayed as a single triangle (v0,v1,v2) and a full-screen
    /// background quad rendered as exactly HALF the screen, split along its diagonal (item-6).
    pub const TRIANGLE_FAN: u32 = 2;
    pub const POINT_LIST: u32 = 3;
    pub const LINE_LIST: u32 = 4;
    pub const LINE_STRIP: u32 = 5;
}

/// `SUBMIT_CMD` payload for [`encoding::VULKAN_VENUSLIKE`] — the Phase-0 own-remoting 3D
/// subset (`docs/adr/3D-ACCEL-IMPLEMENTATION.md`, Step 4/5). A guest names one hand-rolled
/// Vulkan workload ([`vk_op`]); the host **replays it against real Vulkan (ash) on the physical
/// GPU** and DMA-writes the `R8G8B8A8` result to `scanout_addr` for the guest's page-flip —
/// the same present shape as [`ClearPresent`], but the pixels come from GPU pipeline execution,
/// not a fixed clear. This is our own decoder — no Mesa venus / virglrenderer dependency, so it
/// runs on the stock host driver. `bg` is the clear colour (or the triangle's background).
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct VulkanWorkload {
    /// [`vk_op`].
    pub op: u32,
    pub width: u32,
    pub height: u32,
    /// Render-target colour format ([`tex_format`], ABI 0.16 — reuses the previously-`_pad` slot, so no
    /// size change and an older guest that left it `0` renders `RGBA8_UNORM` exactly as before). `0`
    /// (`RGBA8_UNORM`) is the scanout/default path (untouched, incl. the zero-copy fast path). A non-zero
    /// tag means the guest is rendering to an OFF-SCREEN target in that format (a GLES3 FBO: fp16/RG/…),
    /// so the host renders in it (`render_forwarded_format`) and DMA-writes `w*h*bytes_per_pixel` back to
    /// `scanout_addr` (the target BO). This is what makes advertising the non-RGBA8 renderable formats
    /// safe — the host actually backs the format instead of the old hardcoded `R8G8B8A8`.
    pub color_format: u32,
    pub bg: [f32; 4],
    pub scanout_addr: u64,
}

/// Trailing header for a [`vk_op::FORWARDED`] draw. Sits immediately after the fixed
/// [`VulkanWorkload`] in the `SUBMIT_CMD` payload and is itself followed, in order, by:
///   1. vertex-stage SPIR-V — `vertex_spirv_len` bytes (a multiple of 4),
///   2. fragment-stage SPIR-V — `fragment_spirv_len` bytes,
///   3. vertex entry-point name — `vertex_entry_len` bytes (incl. trailing NUL),
///   4. fragment entry-point name — `fragment_entry_len` bytes (incl. trailing NUL).
/// The render target `width`/`height`, clear `bg`, and `scanout_addr` come from the enclosing
/// [`VulkanWorkload`]. All lengths are guest-controlled and MUST be bounds-checked against the
/// actual payload length by the host before use (fail-closed). 24 bytes, 4-byte aligned.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct ForwardedDrawTail {
    /// Vertices for `draw(vertex_count, 1, 0, 0)` (no vertex buffers — SM-generated).
    pub vertex_count: u32,
    /// [`vk_topology`].
    pub topology: u32,
    /// Byte length of the vertex-stage SPIR-V blob that follows.
    pub vertex_spirv_len: u32,
    /// Byte length of the fragment-stage SPIR-V blob.
    pub fragment_spirv_len: u32,
    /// Byte length of the vertex entry-point name (incl. trailing NUL).
    pub vertex_entry_len: u32,
    /// Byte length of the fragment entry-point name (incl. trailing NUL).
    pub fragment_entry_len: u32,
}

/// Trailing header for a [`vk_op::FORWARDED_CMDLIST`] draw (Phase-2b command list). Sits
/// immediately after the fixed [`VulkanWorkload`] and is followed, **in this exact order**, by:
///   1. `attr_count` × [`VertexAttrWire`]  (12 B each, 4-aligned),
///   2. `draw_count` × [`DrawCmdWire`]     (48 B each, 4-aligned),
///   3. vertex-stage SPIR-V — `vertex_spirv_len` bytes (multiple of 4),
///   4. fragment-stage SPIR-V — `fragment_spirv_len` bytes,
///   5. vertex-buffer data — `vertex_data_len` bytes (arbitrary length),
///   6. index-buffer data — `index_data_len` bytes (0 ⇒ non-indexed draws),
///   7. vertex entry-point name — `vertex_entry_len` bytes (incl. trailing NUL),
///   8. fragment entry-point name — `fragment_entry_len` bytes (incl. trailing NUL).
/// The 4-byte-multiple sections (attrs, draws, `tex_count`×[`TextureDescWire`], both SPIR-V blobs)
/// come first so each stays 4-aligned relative to the tail; the arbitrary-length byte blobs (vertex
/// data, index data, both entry names, push-const bytes, UBO bytes, then the concatenated texture
/// pixels) come last, read as raw bytes so their odd lengths never misalign a fixed-layout array.
/// Full order:
///   attrs[attr_count] · draws[draw_count] · texs[tex_count] ·
///   vSPIR-V · fSPIR-V · vertex data · index data · vertex entry · fragment entry ·
///   push-const bytes · UBO bytes (`ubo_len`) · SSBO bytes (`ssbo_len`) ·
///   texture pixels (RGBA8, concatenated in `texs` order).
/// `push_const_len` is a transform block (ABI 0.9); `tex_count` textures (ABI 0.10) bind a sampled
/// image at binding `tex_binding + 2i` and a sampler at `tex_binding + 2i + 1`; the UBO (ABI 0.11)
/// binds at `ubo_binding` (VERTEX|FRAGMENT); the SSBO (ABI 0.13) binds at `ssbo_binding` (VERTEX|FRAGMENT).
/// The host builds the descriptor-set-0 layout **dynamically** from whichever resources are present at
/// their declared bindings, so a UBO, an SSBO, and a texture compose in one set (e.g. UBO@0, image@1,
/// sampler@2, SSBO@3). The UBO and SSBO byte blobs are fixed-length (`ubo_len`, `ssbo_len`); the texture
/// pixels stay the terminal derived region (length = Σ `TextureDescWire::data_len`). Every length is
/// guest-controlled and MUST be bounds-checked against the actual payload length before use
/// (fail-closed). `raster_flags` (ABI 0.12) is a fixed-function state bitfield ([`raster_flags`]);
/// it carries no trailing bytes.
///
/// `vertex_stride == 0` means "no vertex buffer" (bufferless, like [`ForwardedDrawTail`] — the
/// shader synthesizes geometry); otherwise binding 0 has that stride and the `attr_count`
/// attributes describe it. 84 bytes, 4-byte aligned (ABI 0.17 appended `color_write_mask`).
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct ForwardedCmdListTail {
    /// Byte length of the vertex-stage SPIR-V blob.
    pub vertex_spirv_len: u32,
    /// Byte length of the fragment-stage SPIR-V blob.
    pub fragment_spirv_len: u32,
    /// Byte length of the vertex entry-point name (incl. trailing NUL).
    pub vertex_entry_len: u32,
    /// Byte length of the fragment entry-point name (incl. trailing NUL).
    pub fragment_entry_len: u32,
    /// Bytes per vertex (binding 0 stride); `0` ⇒ bufferless (no vertex buffer bound).
    pub vertex_stride: u32,
    /// Number of [`VertexAttrWire`]s that follow (0 when bufferless).
    pub attr_count: u32,
    /// Byte length of the vertex-buffer data blob.
    pub vertex_data_len: u32,
    /// Byte length of the index-buffer data blob; `0` ⇒ non-indexed draws.
    pub index_data_len: u32,
    /// [`index_type`] (ignored when `index_data_len == 0`).
    pub index_type: u32,
    /// Number of [`DrawCmdWire`]s that follow (≥ 1 for anything to render).
    pub draw_count: u32,
    /// [`vk_topology`] for every draw in the list.
    pub topology: u32,
    /// Depth-test state as a [`depth_flags`] bitfield (Phase-2d): `TEST | WRITE | (compare <<
    /// COMPARE_SHIFT)`. `0` ⇒ no depth buffer (2D / painter's order — the older-guest default, since
    /// this field was zero-`_reserved` in ABI 0.8's first cut). A host adds a depth attachment iff
    /// `TEST | WRITE` is set.
    pub depth_flags: u32,
    /// Byte length of the push-constant block (ABI 0.9) — section 9, appended after the fragment
    /// entry name. `0` ⇒ no push constants. The host builds a pipeline-layout push-constant range
    /// (VERTEX|FRAGMENT, offset 0, this size) and `cmd_push_constants` these bytes before the draws.
    /// Carries a shader's transform block (an MVP matrix); bounded ≤ the device's
    /// `maxPushConstantsSize` host-side.
    pub push_const_len: u32,
    /// Number of sampled textures (ABI 0.10). `0` ⇒ no textures. Each is a [`TextureDescWire`] (in the
    /// fixed-array region after the draws) plus its RGBA8 pixels (in the trailing pixel region). Texture
    /// `i` binds at descriptor set 0 binding `tex_binding + 2i` (sampled image) + `tex_binding + 2i + 1`
    /// (sampler), matching a WGSL `texture_2d`/`sampler` pair. Host-bounded (fail-closed).
    pub tex_count: u32,
    /// Total byte length of the uniform-buffer (UBO) block (ABI 0.14) — a SELF-DESCRIBING blob at the
    /// same wire position as before (after the push constants, before the SSBO block). `0` ⇒ no UBOs.
    /// The block is `ubo_count` back-to-back records, each `[binding: u32][len: u32][len bytes]`; the
    /// host uploads each record's bytes into a `UNIFORM_BUFFER` bound at descriptor set 0 binding
    /// `binding` (VERTEX|FRAGMENT). This lets a draw carry SEVERAL uniform blocks at distinct bindings
    /// (e.g. an MVP matrix at binding 0 read by the VS + a material/colour block at binding 4 read by
    /// the FS) — zink's fixed-function path binds ≥2, and dropping any collapses `gl_Position`.
    /// (ABI ≤0.13 carried a single raw UBO here + its binding in the field now named `ubo_count`.)
    pub ubo_len: u32,
    /// Number of UBO records packed in the UBO block (ABI 0.14; the field was `ubo_binding` in ≤0.13,
    /// which carried the single UBO's binding — each record now carries its own). `0` ⇒ no UBOs. Each
    /// record's binding must not collide with the SSBO (`ssbo_binding`) nor the texture range
    /// `[tex_binding .. tex_binding + 2*tex_count)`.
    pub ubo_count: u32,
    /// Base descriptor-set-0 binding of texture 0's sampled image (ABI 0.11); sampler at `tex_binding+1`,
    /// texture `i` at `tex_binding + 2i` / `+ 2i + 1`. `0` (the pre-0.11 default) ⇒ image@0 / sampler@1,
    /// byte- and semantics-identical to ABI 0.10 texture-only command lists. Lets a UBO and a texture
    /// occupy the same set at distinct bindings (UBO@0, image@1, sampler@2), which real apps need.
    pub tex_binding: u32,
    /// Static fixed-function rasterization + blend state (ABI 0.12) as a [`raster_flags`] bitfield:
    /// `(cull << CULL_SHIFT) | FRONT_FACE_CW? | BLEND?`. `0` ⇒ cull NONE / front-face CCW / blend off
    /// — the exact state `build_pipeline` hardcoded before 0.12, so a pre-0.12 guest (this field
    /// zero) renders identically. Since ABI 0.15, when `BLEND` is set the guest may ALSO pack the full
    /// colour-blend equation into the previously-reserved bits 4–30 (`BLEND_CUSTOM` + six
    /// VkBlendFactor/VkBlendOp sub-fields); a host that predates that still reads only `BLEND` and
    /// applies its src-alpha-over default, so the tail size is unchanged and the field stays
    /// backward-compatible. The host reads it as an opaque bitfield (no trailing bytes) and maps
    /// unknown bits to safe defaults; nothing here needs bounds-checking.
    pub raster_flags: u32,
    /// Byte length of the storage-buffer (SSBO) block (ABI 0.13) — a fixed-length byte blob appended
    /// after the UBO bytes and before the trailing texture pixels. `0` ⇒ no SSBO. The host uploads these
    /// bytes into a `STORAGE_BUFFER` bound at descriptor set 0 binding [`ssbo_binding`] (VERTEX|FRAGMENT),
    /// so a shader's `var<storage>` block (e.g. a DXVK structured/raw SRV, a skinning-matrix palette, or
    /// per-instance data) reads them. READ-ONLY: the host never writes it back to guest memory (a shader
    /// write is discarded — the present path only copies the color image). Bounded ≤ `MAX_SSBO_BYTES`
    /// host-side (a much larger cap than the UBO's, since `maxStorageBufferRange` is ≥ 128 MiB).
    pub ssbo_len: u32,
    /// Descriptor-set-0 binding the SSBO occupies (ABI 0.13). Ignored when `ssbo_len == 0`. Shares set 0
    /// with the UBO and the textures, so it must not equal `ubo_binding` (when `ubo_len > 0`) nor fall
    /// inside the texture range `[tex_binding .. tex_binding + 2*tex_count)` (when `tex_count > 0`).
    pub ssbo_binding: u32,
    /// Per-channel colour write enable for attachment 0 ([`color_write_mask`], ABI 0.17) — the
    /// pipeline's `pColorBlendState->pAttachments[0].colorWriteMask`, which the host used to hardcode
    /// to `RGBA`. `0` ⇒ RGBA (write every channel), so a pre-0.17 guest is unchanged.
    ///
    /// It could NOT ride in [`raster_flags`]: that word is fully allocated (cull 0–1, front-face 2,
    /// blend 3, blend equation 4–29, `BLEND_CUSTOM` 30, `DEPTH_CLAMP` 31), and this state is needed
    /// whether or not blending is on, so it cannot share the blend-equation bits.
    pub color_write_mask: u32,
}

/// One sampled texture in a [`ForwardedCmdListTail`] (in the fixed-array region after the draws).
/// Its `data_len == width*height*bytes_per_pixel([format])` pixels live in the trailing pixel region,
/// concatenated in texture order. 20 bytes, 4-aligned.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct TextureDescWire {
    pub width: u32,
    pub height: u32,
    /// Pixel byte length (`width*height*bytes_per_pixel(format)`); the host validates the product.
    ///
    /// **Overloaded (ABI 0.14):** when [`sampler_flags::PIXELS_BY_RESID`] is set this field is instead a
    /// `u32` **`res_id`** into the per-VM `ResourceTable`, and the texture contributes ZERO bytes to the
    /// trailing inline-pixel region — the host reads its pixels from the referenced blob's guest-backed
    /// pages (`ResourceTable::get(res_id).backing[0].addr` → `DmaTable::host_ptr`). The struct stays 20
    /// bytes, so the layout is byte-identical to the inline-pixel form; only the interpretation of this
    /// field changes, selected by the flag (mirrors the `CursorUpdate.shape_ref` + `SHAPE_BY_RESID`
    /// precedent). Lets a compositor forward a full window texture (8+ MiB, over the guest kernel's 1 MiB
    /// contiguous-DMA payload cap) by reference instead of inlining it.
    pub data_len: u32,
    /// [`sampler_flags`].
    pub sampler_flags: u32,
    /// Pixel format ([`tex_format`], ABI 0.16). `0` = `RGBA8_UNORM`, the pre-0.16 default — a zero
    /// field reproduces the historical RGBA8-only path, so an older guest that never set it stays
    /// byte-compatible. Non-zero unlocks the GLES3 sampled-texture families (`ARB_texture_float`,
    /// `ARB_texture_rg`, `EXT_texture_integer`, …): float / RG / single-channel formats the host now
    /// backs (it uploads + samples the image in this format instead of a hardcoded `R8G8B8A8_UNORM`).
    /// The host maps an unknown tag fail-closed (rejects the submit) rather than mis-sizing the copy.
    pub format: u32,
}

/// Sampled-texture pixel formats on the wire ([`TextureDescWire::format`], ABI 0.16). Our own small
/// enum, NOT fourcc / `VkFormat`. `RGBA8_UNORM` is `0` so a zero field ⇒ the historical RGBA8 path.
/// `data_len == width * height * bytes_per_pixel(tag)`.
pub mod tex_format {
    pub const RGBA8_UNORM: u32 = 0;
    pub const R8_UNORM: u32 = 1;
    pub const R8G8_UNORM: u32 = 2;
    pub const R16_SFLOAT: u32 = 3;
    pub const R16G16_SFLOAT: u32 = 4;
    pub const R16G16B16A16_SFLOAT: u32 = 5;
    pub const R32_SFLOAT: u32 = 6;
    pub const R32G32_SFLOAT: u32 = 7;
    pub const R32G32B32A32_SFLOAT: u32 = 8;
    pub const R8G8B8A8_SRGB: u32 = 9;
    /// Packed 32-bit float `R11F_G11F_B10F` (`VK_FORMAT_B10G11R11_UFLOAT_PACK32`) — the renderable
    /// format `GL_EXT_color_buffer_float` gates on. 4 bytes/pixel.
    pub const B10G11R11_UFLOAT: u32 = 10;
    /// Packed 10-bit `RGB10_A2` (`VK_FORMAT_A2B10G10R10_UNORM_PACK32`) — the texture format
    /// `GL_EXT_texture_type_2_10_10_10_REV` gates on. 4 bytes/pixel.
    pub const A2B10G10R10_UNORM: u32 = 11;
    /// Packed shared-exponent `RGB9_E5` (`VK_FORMAT_E5B9G9R9_UFLOAT_PACK32`) — the sampled-only format
    /// `GL_EXT_texture_shared_exponent` gates on (an ES 3.0 requirement). 4 bytes/pixel.
    pub const E5B9G9R9_UFLOAT: u32 = 12;
    /// `RGBA8_SNORM` (`VK_FORMAT_R8G8B8A8_SNORM`) — the sampled-only format `GL_EXT_texture_snorm`
    /// gates on (an ES 3.0 requirement). 4 bytes/pixel.
    pub const R8G8B8A8_SNORM: u32 = 13;
    /// `VK_FORMAT_B8G8R8A8_UNORM` — the BGRA byte order Cogl/GNOME Shell allocates virtually every
    /// texture in (the wallpaper, every icon, every glyph atlas). Its absence was NOT cosmetic: an
    /// unmappable format made the guest substitute its 1x1 opaque-WHITE placeholder, and that
    /// placeholder stretched over the compositor's full-screen quad painted the whole desktop WHITE
    /// (item-6). 4 bytes/pixel.
    pub const B8G8R8A8_UNORM: u32 = 14;
    /// `VK_FORMAT_B8G8R8A8_SRGB` — the sRGB sibling of [`B8G8R8A8_UNORM`]. 4 bytes/pixel.
    pub const B8G8R8A8_SRGB: u32 = 15;

    /// Bytes per pixel for a `tex_format` tag; `0` ⇒ **unknown** (callers fail-closed on it rather than
    /// mis-sizing the pixel copy). Keep in sync with the host's `map_tex_format` in infinigpu-replay.
    pub const fn bytes_per_pixel(tag: u32) -> u32 {
        match tag {
            RGBA8_UNORM | R8G8B8A8_SRGB | R32_SFLOAT | R16G16_SFLOAT | B10G11R11_UFLOAT
            | A2B10G10R10_UNORM | E5B9G9R9_UFLOAT | R8G8B8A8_SNORM | B8G8R8A8_UNORM
            | B8G8R8A8_SRGB => 4,
            R8_UNORM => 1,
            R8G8_UNORM | R16_SFLOAT => 2,
            R16G16B16A16_SFLOAT | R32G32_SFLOAT => 8,
            R32G32B32A32_SFLOAT => 16,
            _ => 0,
        }
    }
}

/// Sampler configuration bits ([`TextureDescWire::sampler_flags`]).
pub mod sampler_flags {
    /// Linear min+mag filtering; clear ⇒ nearest.
    pub const LINEAR: u32 = 1 << 0;
    /// Repeat/wrap addressing; clear ⇒ clamp-to-edge.
    pub const REPEAT: u32 = 1 << 1;
    /// Clamp-to-border addressing (ABI 0.15) — takes precedence over [`REPEAT`]: samples outside `[0,1)`
    /// return the border colour in [`BORDER_SHIFT`] instead of the edge texel. `VK_SAMPLER_ADDRESS_MODE_`
    /// `CLAMP_TO_BORDER` (GL `CLAMP_TO_BORDER`) used to silently degrade to clamp-to-edge, so a shadow
    /// map / decal atlas that relies on a border colour bled the edge texel across the whole margin.
    pub const CLAMP_TO_BORDER: u32 = 1 << 2;
    /// 2-bit border-colour preset (bits 3–4), meaningful only with [`CLAMP_TO_BORDER`]. The three
    /// standard `VkBorderColor` FLOAT presets — no custom-border-colour EXT needed. Values below.
    pub const BORDER_SHIFT: u32 = 3;
    pub const BORDER_MASK: u32 = 0x3;
    /// (0,0,0,0) — GL's default border, `VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK`.
    pub const BORDER_TRANSPARENT_BLACK: u32 = 0;
    /// (0,0,0,1) — `VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK`.
    pub const BORDER_OPAQUE_BLACK: u32 = 1;
    /// (1,1,1,1) — `VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE`.
    pub const BORDER_OPAQUE_WHITE: u32 = 2;
    /// Extract the border-colour preset (one of the `BORDER_*` values above).
    pub const fn border(flags: u32) -> u32 {
        (flags >> BORDER_SHIFT) & BORDER_MASK
    }
    /// **ABI 0.14 — texture-by-reference.** When set, this texture's pixels are NOT inline: the
    /// [`super::TextureDescWire::data_len`] field is reinterpreted as a `u32` `res_id` into the per-VM
    /// `ResourceTable`, and the host reads the pixels from that blob's guest-backed pages instead of the
    /// trailing inline-pixel region (which contributes 0 bytes for this texture). Lets a compositor
    /// forward a full window texture by reference — the guest kernel's 1 MiB contiguous-DMA payload cap
    /// can't carry an 8 MiB texture inline. The referenced blob must be `CREATE_BLOB`+`ATTACH_BACKING`'d
    /// on the ring BEFORE this submit (same ring, FIFO-drained → ordered). Bit 5 (bits 0–4 are taken by
    /// `LINEAR`/`REPEAT`/`CLAMP_TO_BORDER`/`BORDER` hi+lo). NOT ignore-safe: a peer that doesn't know this
    /// bit reads `data_len` as a pixel length and over-reads the (absent) inline region → fail-closed
    /// reject, never corruption. Gate on `negotiated_minor >= 14` before sending.
    pub const PIXELS_BY_RESID: u32 = 1 << 5;
}

/// One vertex attribute in a [`ForwardedCmdListTail`] (follows the tail). Describes one input the
/// vertex shader reads from binding 0. 12 bytes, 4-aligned.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct VertexAttrWire {
    /// `layout(location = N)` in the vertex shader.
    pub location: u32,
    /// [`vk_vformat`].
    pub format: u32,
    /// Byte offset of this attribute within one vertex.
    pub offset: u32,
}

/// One draw command in a [`ForwardedCmdListTail`] (follows the attribute array). Mirrors a guest
/// `vkCmdDraw`/`vkCmdDrawIndexed`. Whether it is indexed is decided list-wide by
/// `index_data_len != 0` (a single index buffer serves the list — the common "one mesh, many draws"
/// shape). 48 bytes, 4-aligned (ABI 0.17 appended the scissor; it was 32).
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct DrawCmdWire {
    /// `vertex_count` (non-indexed) or `index_count` (indexed).
    pub count: u32,
    /// Instance count (`0` is treated as `1` host-side).
    pub instance_count: u32,
    /// `first_vertex` (non-indexed) or `first_index` (indexed).
    pub first: u32,
    /// Value added to every index before fetching a vertex (indexed only). **Signed.**
    pub vertex_offset: i32,
    /// Viewport x (pixels).
    pub vp_x: f32,
    /// Viewport y (pixels).
    pub vp_y: f32,
    /// Viewport width (pixels); `0` ⇒ use the full render target.
    pub vp_w: f32,
    /// Viewport height (pixels).
    pub vp_h: f32,
    /// Scissor x (pixels, **signed** — a guest `VkOffset2D` is `int32`). Ignored when `sc_w == 0`.
    pub sc_x: i32,
    /// Scissor y (pixels, **signed**). Ignored when `sc_w == 0`.
    pub sc_y: i32,
    /// Scissor width (pixels), ABI 0.17. `0` ⇒ **no scissor**: the host clips to the full render
    /// target, exactly the behaviour before this field existed — the same "zero means full frame"
    /// convention `vp_w` already uses, so a zeroed rect reproduces the old full-frame scissor.
    ///
    /// Cogl enables `GL_SCISSOR_TEST` for every non-empty clip stack and its bounding box is always
    /// correct even when the region also needs stencil (`cogl-clip-stack-gl.c`), so ignoring it let
    /// clipped GNOME Shell content bleed outside its clip rectangle (item-6).
    pub sc_w: u32,
    /// Scissor height (pixels). Ignored when `sc_w == 0`.
    pub sc_h: u32,
}

/// `DISPLAY_SCANOUT` payload (see [`encoding::DISPLAY_SCANOUT`]): the guest's real
/// DRM/KMS driver hands the host a contiguous framebuffer to present. `scanout_addr`
/// is the guest-physical base of the framebuffer (a `dma_addr_t` from
/// `drm_fb_dma_get_gem_addr`); the host reads `pitch * height` bytes and interprets
/// them as `format` ([`format`]). No render is implied — this is a pure 2D scan-out
/// of pixels the guest already produced.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct ScanoutPresent {
    pub width: u32,
    pub height: u32,
    /// Bytes per row (may exceed `width * 4` for alignment).
    pub pitch: u32,
    /// [`format`] tag; fbcon's default 32-bpp buffer is `XRGB8888` = [`format::B8G8R8X8`].
    pub format: u32,
    /// Guest-physical base address of the framebuffer.
    pub scanout_addr: u64,
}

/// `DISPLAY_SCANOUT_DAMAGE` payload (see [`encoding::DISPLAY_SCANOUT_DAMAGE`]): a
/// [`ScanoutPresent`] **superset** that appends a damage rect. The first four fields plus
/// `scanout_addr` are byte-identical to [`ScanoutPresent`] (same offsets), so a decoder can
/// read the common prefix from either. `dx,dy,dw,dh` describe the only region that changed
/// since the previous present, in the same pixel space as `width`/`height`. The guest fills
/// it from the merged clip `drm_atomic_helper_damage_merged` already computes; a full-frame
/// present sets `dx=dy=0, dw=width, dh=height` (e.g. the first flip after a modeset, or when
/// no damage is known).
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct ScanoutPresentDamaged {
    pub width: u32,
    pub height: u32,
    /// Bytes per row (may exceed `width * 4` for alignment).
    pub pitch: u32,
    /// [`format`] tag; fbcon's default 32-bpp buffer is `XRGB8888` = [`format::B8G8R8X8`].
    pub format: u32,
    /// Guest-physical base address of the framebuffer.
    pub scanout_addr: u64,
    /// Damage rect origin x.
    pub dx: u32,
    /// Damage rect origin y.
    pub dy: u32,
    /// Damage rect width (`dw==width && dh==height` is a full-frame present).
    pub dw: u32,
    /// Damage rect height.
    pub dh: u32,
}

/// `CURSOR_UPDATE` (`msg_type::CURSOR_UPDATE = 0x0042`) body — the guest reports its cursor plane
/// out-of-band so the cursor leaves the primary framebuffer (see
/// `docs/adr/CLIENT-PLANE-COMPOSITOR.md`). The device forwards it to a client-side overlay (the
/// zero-lag path) or composites it host-side (deferred fallback). Position/hotspot are carried for
/// the fallback, for view-only viewers in the multi-client case, and for `WARP` correction — even
/// though a driving client-composite viewer normally draws at its own local pointer. Additive
/// (ABI 0.3); a peer that doesn't negotiate `caps::CURSOR_PLANE` never sends or receives it.
///
/// The decoder reads it with the `min(payload_len, size_of)` zero-filled rule (ADR-0004), so a
/// future field carved out of `_reserved` never breaks an older host.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct CursorUpdate {
    /// Which head (`MAX_SCANOUTS == 1` today; cheap future-proofing for multi-head).
    pub scanout_id: u32,
    /// [`cursor_flags`] bits.
    pub flags: u32,
    /// Cursor origin x (`crtc_x`) — **signed**: the hotspot pushes the origin negative at a screen
    /// edge, which a `u32` would silently drop.
    pub pos_x: i32,
    /// Cursor origin y (`crtc_y`).
    pub pos_y: i32,
    /// Hotspot x within the sprite.
    pub hot_x: u16,
    /// Hotspot y within the sprite.
    pub hot_y: u16,
    /// Sprite width in pixels (`0` when `MOVE_ONLY` / hidden).
    pub width: u16,
    /// Sprite height in pixels.
    pub height: u16,
    /// Sprite bytes per row (validated `>= width*4`).
    pub pitch: u32,
    /// [`format`] tag; the DRM cursor default is premultiplied ARGB8888 = [`format::B8G8R8A8`]
    /// (the device accepts only this and fails closed otherwise).
    pub format: u32,
    /// Guest-physical address of the ARGB sprite, or a `ResourceTable` res_id when
    /// [`cursor_flags::SHAPE_BY_RESID`] is set.
    pub shape_ref: u64,
    /// Additive headroom (0 today).
    pub _reserved: u64,
}
