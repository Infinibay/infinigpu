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
    // ---- Negotiation / capability (control ring) — RESERVED, NOT IMPLEMENTED ----
    //
    // **Version compatibility does not go through these.** It is decided before any message is
    // exchanged, by comparing the `ABI_VERSION` BAR0 register against
    // [`crate::ids::is_compatible`]: the guest KMD refuses to bind a host outside the window
    // (`igpu_probe`), and the guest ICD refuses to offer a VkPhysicalDevice for one
    // (`DRM_IOCTL_INFINIGPU_GET_PARAM` → `infinigpu_abi_compatible`). A control-ring handshake
    // could not do that job anyway — the ring layout is itself part of what a major bump changes,
    // so a message asking "what version are you" has to be parseable before you know the answer.
    //
    // The opcodes stay reserved rather than deleted, the same way `MEDIA_REGION` below is: a freed
    // number is a number a later message can silently collide with. Nothing sends or handles them.
    pub const NEGOTIATE: u32 = 0x0001;
    pub const GET_CAPSETS: u32 = 0x0002;
    pub const GET_DEVICE_INFO: u32 = 0x0003;
    // ---- Context lifecycle (control ring) — RESERVED, NOT IMPLEMENTED ----
    //
    // The shipped topology is one device process per GPU VM with a single implicit context, so
    // there is nothing to create, attach or destroy. Reserved for the multi-context shape (several
    // rings per VM, a capset per context) if it is ever built.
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

/// Capset bitmap (which command sub-protocol a context speaks) — **RESERVED, NOT IMPLEMENTED**.
///
/// No capset is ever requested or granted: there is no [`msg_type::NEGOTIATE`] exchange and no
/// [`CtxCreate`], so nothing reads these bits. The two facts they were meant to carry are already
/// carried by things that work — the wire version by the `ABI_VERSION` register
/// ([`crate::ids::is_compatible`]), and 2D-present acceleration by the `DISPLAY_ACCEL` bit of the
/// `DEV_CAPS` register, which the guest KMD does read at probe. Kept as the reservation for a
/// per-context sub-protocol if multi-context is ever built.
pub mod capset {
    pub const CAP_VULKAN: u32 = 1 << 0;
    pub const CAP_D3D12: u32 = 1 << 1;
    pub const CAP_DISPLAY_ONLY: u32 = 1 << 2;
    /// Accelerated 2D present: damage-rect scan-out + (later rungs) host-GPU
    /// convert/composite and a hardware cursor. Paired with the `DISPLAY_ACCEL` DEV_CAPS bit.
    pub const CAP_DISPLAY_2D: u32 = 1 << 3;
}

/// `CtxCreate::api_type` — **RESERVED, NOT IMPLEMENTED** along with [`CtxCreate`] itself.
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

    /// Every flag defined by the frozen cursor ABI. Consumers must reject bits outside this mask
    /// before interpreting shape references or movement semantics.
    pub const KNOWN: u32 = VISIBLE | MOVE_ONLY | SHAPE_BY_RESID | PREMULTIPLIED | WARP | RELATIVE;
}

/// [`Descriptor::flags`] bits.
pub mod desc_flags {
    /// This descriptor carries an inline fence (`SubmitCmd::out_fence` valid).
    pub const FENCED: u32 = 1 << 0;
    /// Payload bytes live inline right after the descriptor (small messages),
    /// rather than in the ring's data region at `data_offset`.
    pub const INLINE: u32 = 1 << 1;
    /// Payload lives **out-of-line** at an absolute guest-physical address carried in
    /// [`Descriptor::payload_addr`](crate::wire::Descriptor::payload_addr) (the field otherwise `_reserved`), not at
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

/// `NEGOTIATE` request/response body — **RESERVED, NOT IMPLEMENTED**.
///
/// Nothing constructs, sends or parses this. Version compatibility is settled before any message is
/// exchanged, by comparing the `ABI_VERSION` BAR0 register against [`crate::ids::is_compatible`] —
/// see the note on [`msg_type::NEGOTIATE`] for why a control-ring handshake could not do it. The
/// struct is kept so the reserved opcode has a frozen body shape if the exchange is ever needed;
/// its `abi_major`/`abi_minor` fields mean the same thing the register does.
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

/// `CTX_CREATE` body — **RESERVED, NOT IMPLEMENTED** (see [`msg_type::CTX_CREATE`]). The shipped
/// topology is one device process per GPU VM with a single implicit context.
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
    /// ICD serialized a real app's shaders + draw. The [`VulkanWorkload`](crate::wire::VulkanWorkload) is immediately
    /// followed by a [`ForwardedDrawTail`](crate::wire::ForwardedDrawTail) + the SPIR-V blobs + entry-point names; the host
    /// compiles the forwarded SPIR-V with the real driver and replays the draw (no fixed op).
    pub const FORWARDED: u32 = 2;
    /// **Forwarded command list** (Phase-2b, `docs/3D-COMPLETENESS-ROADMAP.md`): the superset of
    /// [`FORWARDED`] that carries a real mesh — a vertex buffer (+ optional index buffer), a
    /// vertex-input layout, and an ordered list of draws (multi-draw) each with its own viewport.
    /// The [`VulkanWorkload`](crate::wire::VulkanWorkload) is followed by a [`ForwardedCmdListTail`](crate::wire::ForwardedCmdListTail) and its trailing sections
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
    /// **Batched forwarded command lists** (ABI 0.24 — SEGMENT BATCHING). One payload carrying N
    /// complete [`FORWARDED_CMDLIST`]/[`FORWARDED_CMDLIST_LOAD`] sub-payloads, which the host records
    /// into ONE command buffer and waits ONE fence for.
    ///
    /// **Why.** ABI 0.18 pass residency already keeps a guest render pass's target host-resident
    /// across its segments, so a mid-pass segment pays no DMA read and no write-back — but each
    /// segment was still its own ioctl, its own `dma_alloc_coherent`, its own doorbell trap, its own
    /// `vkQueueSubmit` and its own fence wait. Measured on the live GNOME session that is **8.7
    /// segments per render pass**, each paying ~0.9 ms of guest/KMD per-ioctl cost and ~0.7 ms of
    /// host submit+fence — a per-submit FIXED cost multiplied by the state-change count, which is
    /// what "the desktop is not fluid" is made of.
    ///
    /// **Layout.** `[VulkanWorkload][ForwardedBatchTail][u32 seg_len[seg_count]] … [sub-payload]…`,
    /// each sub-payload starting at a 4-byte-aligned offset from the payload base and being **byte
    /// for byte** what the same segment would have sent on its own — its own [`VulkanWorkload`](crate::wire::VulkanWorkload)
    /// (carrying its own op word, i.e. its own load-op and [`pass_flags`](crate::wire::pass_flags)), its own
    /// [`ForwardedCmdListTail`](crate::wire::ForwardedCmdListTail) and its own trailing sections. That is deliberate: the host decodes a
    /// sub-payload with the unmodified single-segment decoder, so batching cannot change how any
    /// segment is interpreted.
    ///
    /// **Which fields are authoritative.** The guest KMD patches only the OUTER
    /// [`VulkanWorkload`](crate::wire::VulkanWorkload)'s `width`/`height`/`scanout_addr` (it sees one ioctl, one target BO), so
    /// the outer header is the authority for all three and every sub-payload carries `scanout_addr
    /// == 0`. This is sound because a batch may only ever contain segments of ONE guest render pass,
    /// which by construction share one colour attachment: same target, same extent, same format. A
    /// sub-payload's `bg` and op word remain its own.
    ///
    /// **Which segments may share a batch.** Only consecutive segments of a single guest render pass
    /// — the same residency window ABI 0.18 defines. A copy/upload command is illegal inside a
    /// dynamic-rendering pass, so record order can never interleave one between two segments of one
    /// pass; batching therefore never reorders anything relative to the guest's own recording.
    ///
    /// A host that doesn't know this op fails closed (unknown op → dropped, fence still retires), so
    /// a guest MUST gate on `negotiated_minor >= 24` before sending one — and a guest that never
    /// sends one is byte-identical to ABI 0.23 on the wire.
    pub const FORWARDED_CMDLIST_BATCH: u32 = 5;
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

    // ABI 0.26 — the integer and 16-bit families.
    //
    // Added because an attribute format missing from this list does not degrade gracefully: the guest
    // forwards it as RGBA32F, and a 4-byte attribute described as 16 bytes makes a bound buffer look
    // a whole element short, which the guest's fail-closed stream check then refuses — losing the
    // device and blanking the process. Firefox's WebRender uses `R32_SINT` instance attributes, so
    // WebGL was black on a driver that renders it correctly. These are all plain byte copies on the
    // wire; only the host's `VkFormat` differs, so the cost of covering the family is a table row.
    /// One 32-bit signed integer.
    pub const R32_SINT: u32 = 6;
    /// `uvec2` / `ivec2` — two 32-bit integers.
    pub const R32G32_UINT: u32 = 7;
    pub const R32G32_SINT: u32 = 8;
    /// `uvec3` / `ivec3`.
    pub const R32G32B32_UINT: u32 = 9;
    pub const R32G32B32_SINT: u32 = 10;
    /// `uvec4` / `ivec4`.
    pub const R32G32B32A32_UINT: u32 = 11;
    pub const R32G32B32A32_SINT: u32 = 12;
    /// Half-float pairs and quads (`GL_HALF_FLOAT` vertex arrays).
    pub const R16G16_SFLOAT: u32 = 13;
    pub const R16G16B16A16_SFLOAT: u32 = 14;
    /// 16-bit integer pairs and quads (`GL_SHORT` / `GL_UNSIGNED_SHORT`, unnormalized).
    pub const R16G16_SINT: u32 = 15;
    pub const R16G16B16A16_SINT: u32 = 16;
    pub const R16G16_UINT: u32 = 17;
    pub const R16G16B16A16_UINT: u32 = 18;
    /// 16-bit normalized pairs and quads (`GL_SHORT` / `GL_UNSIGNED_SHORT`, normalized).
    pub const R16G16_UNORM: u32 = 19;
    pub const R16G16B16A16_UNORM: u32 = 20;
    pub const R16G16_SNORM: u32 = 21;
    pub const R16G16B16A16_SNORM: u32 = 22;
    /// 8-bit quads beyond the UNORM one above (`GL_BYTE` / `GL_UNSIGNED_BYTE`).
    pub const R8G8B8A8_SNORM: u32 = 23;
    pub const R8G8B8A8_UINT: u32 = 24;
    pub const R8G8B8A8_SINT: u32 = 25;
    /// BGRA order (`GL_BGRA` vertex colours, which GL permits for 4-component attributes).
    pub const B8G8R8A8_UNORM: u32 = 26;
    /// The packed 10/10/10/2 normal-and-colour format (`GL_INT_2_10_10_10_REV`).
    pub const A2B10G10R10_UNORM_PACK32: u32 = 27;
    /// Highest tag this revision defines. A decoder REFUSES anything above it rather than mapping it
    /// to the widest float, which the doc used to call a fail-safe. It is not one: a 4-byte attribute
    /// silently typed as RGBA32F makes the host fetch 16 bytes per vertex from a stream sized for 4,
    /// and `robustBufferAccess` then returns zeros — a mesh that renders, collapsed onto the origin.
    /// The 0.26 note on this module records the same lesson for a MISSING tag; this is the bound that
    /// stops an unknown one being answered at all.
    pub const MAX: u32 = A2B10G10R10_UNORM_PACK32;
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
    /// **DEPTH RESIDENCY** (ABI 0.21) — this submit's depth attachment must be `LOAD`ed from whatever
    /// the host already holds for this render target, not cleared to the far plane. It is the depth
    /// half of the colour load-op ([`vk_op::FORWARDED_CMDLIST_LOAD`](crate::wire::vk_op::FORWARDED_CMDLIST_LOAD)) and is set from the guest render
    /// pass's `pDepthAttachment->loadOp` (plus, for the second and later SEGMENTS of one pass, always —
    /// a pass's depth clear belongs to its first segment exactly like its colour clear).
    ///
    /// **Why it is needed even though ABI 0.18 already keeps depth across a pass.** 0.18's residency is
    /// scoped to ONE guest render pass: only host-RESIDENT segments — i.e. the
    /// second and later segments of the same pass — LOAD depth, and the pass's first segment always
    /// clears. Cogl puts EVERY depth-state change in its own render pass (`cogl-framebuffer-gl.c` flushes
    /// state per journal batch), so a depth-tested draw and the draw it must occlude land in two
    /// different passes, each of which is "first" — the depth buffer was cleared between them and no
    /// cross-draw comparison could ever happen. This bit is what lets depth outlive a pass boundary.
    ///
    /// **Absence ⇒ CLEAR**, the pre-0.21 behaviour byte for byte: a zero-filled `depth_flags`, or any
    /// encoder that never learned about the bit, clears depth exactly as every payload did before.
    /// The bit is therefore ignore-safe in the only direction that matters — a host that drops it
    /// renders what it always rendered.
    ///
    /// A host honours it only when it genuinely still HOLDS that target's depth image (its own
    /// residency bookkeeping); otherwise it falls back to the clear. Loading an undefined depth image
    /// would be worse than the bug this fixes.
    pub const LOAD: u32 = 1 << 2;
    /// Bit offset of the [`depth_compare`](crate::wire::depth_compare) sub-field.
    pub const COMPARE_SHIFT: u32 = 4;
    /// Mask (pre-shift applied) selecting the compare sub-field.
    pub const COMPARE_MASK: u32 = 0x7 << 4;
    /// Every bit currently defined by this ABI. Hosts reject bits outside this mask before unpacking,
    /// because masking an unknown bit would silently turn newer or forged state into plausible depth state.
    pub const KNOWN: u32 = TEST | WRITE | LOAD | COMPARE_MASK;
    /// Pack a `(test, write, compare)` triple into the field.
    pub const fn pack(test: bool, write: bool, compare: u32) -> u32 {
        (test as u32) | ((write as u32) << 1) | ((compare & 0x7) << COMPARE_SHIFT)
    }
    /// True when the guest asked for the depth attachment to be preserved rather than cleared
    /// (ABI 0.21). Clear ⇒ `false` ⇒ clear, the pre-0.21 default.
    pub const fn loads(flags: u32) -> bool {
        flags & LOAD != 0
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
    /// Bit offset of the [`cull_mode`](crate::wire::cull_mode) sub-field (bits 0–1).
    pub const CULL_SHIFT: u32 = 0;
    /// Mask selecting the [`cull_mode`](crate::wire::cull_mode) sub-field.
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

    /// Every bit that describes BLENDING and nothing else: `BLEND`, the six equation sub-fields
    /// (bits 4–30) and `BLEND_CUSTOM`. Cull mode, front face and depth clamp are pass-level state,
    /// so they are excluded.
    ///
    /// This is what a [`ColorAttachmentWire::blend_flags`](crate::wire::ColorAttachmentWire) may
    /// carry (ABI 0.32): an extra colour attachment has its own blend equation — this driver
    /// advertises `independentBlend` — but shares the pass's rasterizer.
    pub const BLEND_BITS: u32 = BLEND | 0x7fff_fff0;

    /// Disable depth clipping and clamp fragment depth to `[near, far]` instead (ABI 0.15) — the
    /// pipeline's `depthClampEnable`, or an explicit `VkPipelineRasterizationDepthClipStateCreateInfoEXT`
    /// that turns clipping off. Clear ⇒ the default (clip primitives at the near/far planes). The host
    /// sets `depthClampEnable(true)`, which in core Vulkan also disables depth *clipping* (clip defaults
    /// to `!clamp` without VK_EXT_depth_clip_enable) — so geometry past the planes is kept and clamped
    /// rather than dropped (skyboxes, shadow/decal volumes). Bit 31, disjoint from the blend field
    /// (bits 4–30); survives the EDS1 repack like every other sub-field.
    pub const DEPTH_CLAMP: u32 = 1 << 31;

    /// Highest core `VkBlendFactor` value represented by this ABI (`ONE_MINUS_SRC1_ALPHA`).
    pub const BLEND_FACTOR_MAX: u32 = 18;
    /// Highest basic `VkBlendOp` value represented by this ABI (`MAX`).
    pub const BLEND_OP_MAX: u32 = 4;
    /// Every bit assigned by this encoding. Semantic validity is stricter than this mask: equation
    /// bits are reserved unless `BLEND_CUSTOM` is present, and custom fields have bounded values.
    pub const KNOWN: u32 = CULL_MASK | FRONT_FACE_CW | BLEND | 0x7fff_fff0 | DEPTH_CLAMP;

    /// Whether the complete raster word has a canonical encoding understood by this ABI.
    ///
    /// A plain `BLEND` keeps the legacy src-alpha-over path and therefore carries no equation bits.
    /// A custom equation requires both marker bits and only core blend factors/operations. Rejecting
    /// non-canonical words before field extraction prevents reserved bits from being masked into a
    /// plausible pipeline state.
    pub const fn is_valid(flags: u32) -> bool {
        // This encoding assigns all 32 bits, so semantic validity (rather than an unknown-bit mask)
        // is what distinguishes canonical state below.
        let equation_bits = flags & (BLEND_BITS & !BLEND);
        if flags & BLEND_CUSTOM == 0 {
            return equation_bits == 0;
        }
        flags & BLEND != 0
            && blend_src_color(flags) <= BLEND_FACTOR_MAX
            && blend_dst_color(flags) <= BLEND_FACTOR_MAX
            && blend_color_op(flags) <= BLEND_OP_MAX
            && blend_src_alpha(flags) <= BLEND_FACTOR_MAX
            && blend_dst_alpha(flags) <= BLEND_FACTOR_MAX
            && blend_alpha_op(flags) <= BLEND_OP_MAX
    }

    /// Pack a `(cull, front_face_cw, blend)` triple into the field.
    pub const fn pack(cull: u32, front_face_cw: bool, blend: bool) -> u32 {
        ((cull & CULL_MASK) << CULL_SHIFT) | ((front_face_cw as u32) << 2) | ((blend as u32) << 3)
    }
    /// Extract the [`cull_mode`](crate::wire::cull_mode) value.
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

/// Bit layout of [`ForwardedCmdListTail::blend_flags`] (ABI 0.21) — the companion word that says which
/// of the trailing blend state is authoritative. Today it holds exactly one bit; the rest is reserved
/// headroom for the blend state still missing from the wire (advanced blend ops — the per-attachment
/// equations arrived in ABI 0.32 on [`ColorAttachmentWire::blend_flags`], not here, because they
/// describe an ATTACHMENT and this word describes the pass).
///
/// **Why the four `blend_constants` floats need a marker at all — the 0.20 swizzle argument does NOT
/// carry over.** [`tex_swizzle`] could skip its flag bit because `VK_COMPONENT_SWIZZLE_IDENTITY` is
/// literally `0`: the all-zero word *is* the no-op, and there is no meaningful value that has to be
/// told apart from "absent". Blend constants are the opposite case — `(0,0,0,0)` is a perfectly legal
/// constant colour (it is GL's own `glBlendColor` default, and `CONSTANT_COLOR × 0` is a real, useful
/// equation), so a zero quad cannot spell absence. It coincides with the historical host behaviour only
/// by accident of `VkPipelineColorBlendStateCreateInfo::blendConstants` defaulting to zero; pinning the
/// wire's "field not present" meaning to that coincidence would silently break the day the host's
/// fallback changed. Same reasoning, same spelling as [`color_write_mask::SET`] and
/// [`sampler_flags::DESC_IDENTITY`]: an explicit bit, and a zero word decodes to the pre-0.21 default.
pub mod blend_flags {
    /// The four [`ForwardedCmdListTail::blend_constants`](crate::wire::ForwardedCmdListTail::blend_constants) floats are authoritative. Clear ⇒ they are
    /// absent and the host uses `(0,0,0,0)` — the value `VkPipelineColorBlendStateCreateInfo` defaults
    /// to and the value every pre-0.21 payload effectively rendered with.
    pub const CONSTANTS_SET: u32 = 1 << 0;

    /// The blend constants a host should apply: the packed quad when [`CONSTANTS_SET`], else the
    /// pre-0.21 `(0,0,0,0)` default.
    pub const fn unpack(flags: u32, constants: [f32; 4]) -> [f32; 4] {
        if flags & CONSTANTS_SET != 0 {
            constants
        } else {
            [0.0; 4]
        }
    }
}

/// Primitive topology on the wire ([`ForwardedDrawTail::topology`]) — our own small enum so the
/// wire doesn't couple to any Vulkan header's numeric values; the host maps it to the real
/// `VkPrimitiveTopology`. A value above [`vk_topology::MAX`] is refused at the decode boundary, not
/// folded onto the triangle list.
pub mod vk_topology {
    pub const TRIANGLE_LIST: u32 = 0;
    /// Highest tag this revision defines. A decoder REFUSES anything above it rather than folding it
    /// onto the triangle list, which is what the doc above used to promise: mapping an unknown tag to
    /// a real topology is not a fail-safe, it is a wrong answer that draws. That exact fold is how a
    /// 4-vertex fan replayed as one triangle and a full-screen quad became half a screen (item-6) —
    /// the tag was simply missing, and the fold turned "we do not know this" into "we are sure it is
    /// a list". The bound is checked at the trust boundary, like `polygon_mode` and `input_flags`.
    pub const MAX: u32 = LINE_STRIP;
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

/// Trailing header for a [`vk_op::FORWARDED_CMDLIST_BATCH`] payload (ABI 0.24 — SEGMENT BATCHING).
/// Sits immediately after the fixed [`VulkanWorkload`] and is followed by:
///   1. `seg_count` × `u32` — the byte length of each sub-payload, in record order,
///   2. (optional padding chosen by the encoder),
///   3. the sub-payloads themselves, starting at `data_offset` and each 4-byte aligned.
///
/// `data_offset` is a byte offset from the START OF THE PAYLOAD (the outer [`VulkanWorkload`]), not
/// from this tail. It exists so the encoder can reserve a fixed-size length array (it does not know
/// `seg_count` until it has finished encoding) without a second pass over up to megabytes of
/// sub-payload bytes. A decoder MUST NOT assume `data_offset == 40 + 16 + 4 * seg_count`; it must
/// read the field, and reject a `data_offset` that is not 4-aligned, that overlaps the length array,
/// or that lies past the payload.
///
/// Sub-payload `i` occupies `[off_i, off_i + seg_len[i])` where `off_0 = data_offset` and
/// `off_{i+1} = align_up_4(off_i + seg_len[i])`. Every length is guest-controlled and MUST be
/// bounds-checked against the actual payload length before use (fail-closed). 16 bytes, 4-aligned.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct ForwardedBatchTail {
    /// How many sub-payloads follow. Must be ≥ 1; a host caps it (see `MAX_BATCH_SEGMENTS`).
    pub seg_count: u32,
    /// Byte offset from the payload base to sub-payload 0. 4-aligned, ≥ the end of the length array.
    pub data_offset: u32,
    /// Reserved, zero. Keeps the tail 16 B so a later field lands without moving `data_offset`.
    pub _reserved0: u32,
    /// Reserved, zero.
    pub _reserved1: u32,
}

/// Trailing header for a [`vk_op::FORWARDED`] draw. Sits immediately after the fixed
/// [`VulkanWorkload`] in the `SUBMIT_CMD` payload and is itself followed, in order, by:
///   1. vertex-stage SPIR-V — `vertex_spirv_len` bytes (a multiple of 4),
///   2. fragment-stage SPIR-V — `fragment_spirv_len` bytes,
///   3. vertex entry-point name — `vertex_entry_len` bytes (incl. trailing NUL),
///   4. fragment entry-point name — `fragment_entry_len` bytes (incl. trailing NUL).
///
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
///   1. `attr_count` × [`VertexAttrWire`]  (16 B each, 4-aligned),
///   2. `draw_count` × [`DrawCmdWire`]     (64 B each, 4-aligned),
///   3. vertex-stage SPIR-V — `vertex_spirv_len` bytes (multiple of 4),
///   4. fragment-stage SPIR-V — `fragment_spirv_len` bytes,
///   5. vertex-buffer data — `vertex_data_len` bytes (arbitrary length),
///   6. instance-buffer data — `instance_data_len` bytes (ABI 0.23; 0 ⇒ no per-instance stream),
///   7. index-buffer data — `index_data_len` bytes (0 ⇒ non-indexed draws),
///   8. vertex entry-point name — `vertex_entry_len` bytes (incl. trailing NUL),
///   9. fragment entry-point name — `fragment_entry_len` bytes (incl. trailing NUL).
///
/// The 4-byte-multiple sections (attrs, draws, `tex_count`×[`TextureDescWire`], both SPIR-V blobs)
/// come first so each stays 4-aligned relative to the tail; the arbitrary-length byte blobs (vertex
/// data, index data, both entry names, push-const bytes, UBO bytes, then the concatenated texture
/// pixels) come last, read as raw bytes so their odd lengths never misalign a fixed-layout array.
/// Full order (a layout diagram, not prose — the brackets are array subscripts, which is why it is
/// fenced: unfenced, rustdoc reads `[attr_count]` as a link and renders the whole diagram wrong):
///
/// ```text
/// attrs[attr_count] · draws[draw_count] · texs[tex_count] ·
/// vSPIR-V · fSPIR-V · vertex data · instance data · index data · vertex entry · fragment entry ·
/// push-const bytes · UBO bytes (ubo_len) · SSBO bytes (ssbo_len) ·
/// texture pixels (RGBA8, concatenated in `texs` order)
/// ```
///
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
/// shader synthesizes geometry); otherwise binding 0 has that stride and the per-vertex
/// attributes describe it. 128 bytes, 4-byte aligned (ABI 0.17 appended `color_write_mask`; 0.20 the
/// rect-clear `clear_x/y/w/h`; 0.21 `blend_flags` + `blend_constants`; 0.23 `instance_stride` +
/// `instance_data_len`).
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
    ///
    /// Since ABI 0.19 that `tex_binding + 2i` derivation is the LAST resort: a texdesc that sets
    /// [`sampler_flags::DESC_IDENTITY`] carries its own `(set, binding)` and a reflecting host routes it
    /// there, so the count no longer implies any binding layout at all.
    pub tex_count: u32,
    /// Total byte length of the uniform-buffer (UBO) block (ABI 0.14) — a SELF-DESCRIBING blob at the
    /// same wire position as before (after the push constants, before the SSBO block). `0` ⇒ no UBOs.
    /// The block is `ubo_count` back-to-back records, each `[set: u32][binding: u32][len: u32]`
    /// followed by `len` bytes; the host uploads each record's bytes into a `UNIFORM_BUFFER` bound at
    /// that `(set, binding)` (VERTEX|FRAGMENT). This lets a draw carry SEVERAL uniform blocks at
    /// distinct bindings (e.g. an MVP matrix at binding 0 read by the VS + a material/colour block at
    /// binding 4 read by the FS) — zink's fixed-function path binds ≥2, and dropping any collapses
    /// `gl_Position`.
    ///
    /// **`set` arrived in ABI 0.31**, and it is the same fix [`sampler_flags::DESC_IDENTITY`] made for
    /// textures in 0.19, left undone for uniforms. Without it a record carried a BINDING NUMBER and
    /// nothing else, so the host routed it to the lowest set declaring that binding — which is only
    /// right when no two sets share one. zink binds a per-draw push set AND a material set, so a
    /// uniform block at binding 0 in set 2 was written into set 0's binding 0 instead, and the shader
    /// read another draw's matrices: plausible geometry in the wrong place, which is worse to chase
    /// than a blank one. The guest's own comment recorded the gap ("the wire has no set index, so two
    /// sets that bind a uniform block at the SAME binding number still collide on the host").
    ///
    /// The record grew 8 → 12 bytes, so this block is not parseable by a pre-0.31 host; gate on
    /// `negotiated_minor >= 31`.
    /// (ABI ≤0.13 carried a single raw UBO here + its binding in the field now named `ubo_count`.)
    pub ubo_len: u32,
    /// Number of UBO records packed in the UBO block (ABI 0.14; the field was `ubo_binding` in ≤0.13,
    /// which carried the single UBO's binding — each record now carries its own). `0` ⇒ no UBOs. Each
    /// record's `(set, binding)` must be distinct, and within SET 0 must not collide with the SSBO
    /// (`ssbo_binding`) nor the texture range `[tex_binding .. tex_binding + 2*tex_count)` — those two
    /// are set-0 concepts (the legacy positional layout), so a uniform in another set no longer
    /// collides with them.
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
    /// bytes into a `STORAGE_BUFFER` bound at descriptor set 0 binding [`ssbo_binding`](ForwardedCmdListTail::ssbo_binding) (VERTEX|FRAGMENT),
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
    /// **Rect clear** x (pixels, **signed** — a guest `VkOffset2D` is `int32`), ABI 0.20. Ignored when
    /// [`clear_w`](Self::clear_w) is `0`. See `clear_w` for what the whole rect means.
    pub clear_x: i32,
    /// Rect-clear y (pixels, **signed**), ABI 0.20. Ignored when `clear_w == 0`.
    pub clear_y: i32,
    /// **Rect clear width** (pixels), ABI 0.20. `0` ⇒ **no rect clear**: the colour attachment's
    /// treatment is entirely the op word's load-op, exactly as before this field existed
    /// ([`vk_op::FORWARDED_CMDLIST`] clears the whole target to `bg`,
    /// [`vk_op::FORWARDED_CMDLIST_LOAD`] preserves it) — the same "zero width means the whole frame /
    /// no rect" convention [`DrawCmdWire::sc_w`] and `vp_w` already use, so a zero-filled tail is the
    /// pre-0.20 behaviour byte for byte.
    ///
    /// Non-zero ⇒ the host loads the target (the op is always the LOAD variant when a rect is present)
    /// and then clears ONLY this rectangle to `bg` — a real `vkCmdClearAttachments` recorded at the
    /// start of the render pass, which is precisely the guest command it came from.
    ///
    /// **Why a rect is needed at all.** The load-op is the whole attachment or nothing, so a clear that
    /// covers less than the render area had no representation: the guest ICD either over-cleared the
    /// entire target or, once any draw had been recorded, discarded the clear outright. zink issues
    /// exactly this shape constantly — `zink_clear()` routes every clear inside an open render pass
    /// through `vkCmdClearAttachments` (`clear_in_rp`), and `zink_clear_texture_dynamic` clears a
    /// sub-box of a texture with `loadOp = LOAD` plus a rect (`if (!full_clear)`), i.e. a clear that
    /// MUST NOT touch the rest of the image. Cogl's damage-driven redraw makes the scissored form the
    /// common case, not an exotic one.
    ///
    /// A rect clear is deliberately NOT expressed as "CPU-fill the guest target between two segments":
    /// under pass residency (ABI 0.18) the host holds the colour target across a whole guest pass and
    /// writes it back only after the last segment, so a guest-side fill in the middle would be
    /// overwritten — and forcing a residency break to avoid that would cost a full readback + preload
    /// per clear. Letting the host clear inside the target it already owns is both correct and free.
    pub clear_w: u32,
    /// Rect-clear height (pixels), ABI 0.20. Ignored when `clear_w == 0`.
    pub clear_h: u32,
    /// Which of the trailing blend state is authoritative ([`blend_flags`], ABI 0.21). `0` ⇒ none of
    /// it is, and the host uses its pre-0.21 defaults — so a zero-filled tail is unchanged.
    pub blend_flags: u32,
    /// **Blend constants** (ABI 0.21) — the pipeline's `blendConstants` / the app's
    /// `vkCmdSetBlendConstants`, i.e. GL's `glBlendColor`. Meaningful only when
    /// [`blend_flags::CONSTANTS_SET`] is set; see that module for why the flag is required here and was
    /// not for the 0.20 swizzle.
    ///
    /// **This was an advertise-without-honour.** `raster_flags` has forwarded the FULL blend equation
    /// since ABI 0.15, with the `VkBlendFactor` values stored verbatim — which includes
    /// `VK_BLEND_FACTOR_CONSTANT_COLOR`/`CONSTANT_ALPHA` and their `ONE_MINUS_` siblings. The guest ICD's
    /// `vkCmdSetBlendConstants` was an empty stub and the constants appeared nowhere on the wire, so the
    /// host blended against an unset `(0,0,0,0)`: every `CONSTANT_*` factor evaluated to zero. Captured
    /// live from Cogl's `blend-strings` conformance case, `raster_flags = 0x401400ac` = srcColor
    /// `CONSTANT_COLOR` / dstColor `ZERO`, which must produce `#404040` and produced `#000000`.
    ///
    /// The host applies them as DYNAMIC state (`VK_DYNAMIC_STATE_BLEND_CONSTANTS` +
    /// `vkCmdSetBlendConstants`), not baked into the pipeline: Cogl changes `glBlendColor` between
    /// draws, and baking would multiply the pipeline cache by every constant colour a frame uses.
    pub blend_constants: [f32; 4],
    /// **Instance-stream stride** (ABI 0.23) — bytes per INSTANCE in the per-instance vertex stream
    /// (binding 1), which every [`attr_flags::PER_INSTANCE`] attribute is fetched from at
    /// `VK_VERTEX_INPUT_RATE_INSTANCE`. `0` ⇒ **there is no instance stream**: every attribute is
    /// per-vertex and the host binds only binding 0, which is the pre-0.23 layout exactly.
    ///
    /// **Zero is a safe spelling for "absent" here**, unlike the 0.21/0.22 markers, because the stride
    /// is SYNTHESIZED by the guest's gather (the packed size of the per-instance attributes) rather
    /// than passed through from the app: it is ≥ 4 whenever a single per-instance attribute exists, so
    /// `0` is not a value a present stream can take. Same convention `vertex_stride == 0` already uses
    /// for "bufferless". A payload that sets [`attr_flags::PER_INSTANCE`] on any attribute while
    /// leaving this `0` is malformed and a host MUST reject it fail-closed.
    pub instance_stride: u32,
    /// Byte length of the instance-buffer data blob (ABI 0.23), which sits between the vertex data and
    /// the index data. `0` ⇒ no instance stream. Must be a whole multiple of `instance_stride`, and
    /// exactly one of the two being zero is malformed — the same paired rule
    /// `vertex_stride`/`vertex_data_len` already carry.
    ///
    /// The instance stream is indexed ABSOLUTELY: element `k` is instance `k`, so a draw with
    /// [`DrawCmdWire::first_instance`] `= K` and `instance_count = N` reads elements `K .. K+N`. The
    /// guest packs from element 0 for exactly that reason (same rule the vertex stream follows for
    /// `first`).
    pub instance_data_len: u32,
    /// **Rasterization sample count** (ABI 0.25) — the pipeline's
    /// `pMultisampleState->rasterizationSamples`. `0` **and** `1` both mean single-sample, so a
    /// zero-filled tail is the pre-0.25 behaviour exactly; otherwise 2 or 4 (the counts the ICD
    /// advertises in `framebufferColorSampleCounts`). A host MUST reject any other value fail-closed
    /// rather than clamping — see `MAX_RASTER_SAMPLES`.
    ///
    /// **This field is what lifted desktop GL off 2.1.** `consts->MaxSamples >= 4` is a conjunct of
    /// Mesa's `ver_3_0` gate (`main/version.c:272`) and, because `ver_3_1 = (ver_3_0 && ...)`, it
    /// transitively gates every desktop version above 2.1 plus a CORE context of any version (Mesa
    /// refuses core below 3.1, `version.c:472`). zink answers st's probe from
    /// `framebufferColorSampleCounts` + `GetPhysicalDeviceImageFormatProperties2().sampleCounts`, and
    /// zink never sets `fake_sw_msaa`, so there is no software escape hatch — the ICD had to promise
    /// real 4x, and this is the channel that makes the promise true.
    ///
    /// **What the host does with it, and why the target is unchanged.** When this is > 1 the host
    /// rasterizes into a TRANSIENT multisample colour image and names the ordinary single-sample
    /// writeback target as that subpass's **resolve attachment**, so the resolve happens on the GPU at
    /// `EndRenderPass` and the bytes DMA'd back to the guest are ordinary resolved pixels of exactly
    /// the same size and layout as a single-sample pass. Nothing about the target's format, stride or
    /// residency changes; the MSAA image never leaves the host.
    ///
    /// That is precisely the `EXT_framebuffer_multisample` contract (render multisampled, resolve out)
    /// and precisely NOT the `ARB_texture_multisample` one (sample a multisample texture): per-sample
    /// texels do not survive the resolve, which is why the ICD keeps every `sampledImage*SampleCounts`
    /// at 1x so no app can ask. Do not raise those without giving the wire per-sample storage.
    ///
    /// A DEPTH attachment, when [`depth_flags`](Self::depth_flags) asks for one, is allocated at the
    /// same count — Vulkan requires every attachment in a subpass to agree on `rasterizationSamples`,
    /// and a depth-tested MSAA pass is the common case (it is what an app asking for a multisampled
    /// FBO with depth gets). The depth buffer is transient too and is never resolved or read back.
    pub raster_samples: u32,
    /// `VkPolygonMode` for this segment (ABI 0.28): `0` FILL, `1` LINE, `2` POINT — the enum values
    /// verbatim. `0` is what every payload before 0.28 implicitly meant, so a zero-filled tail
    /// rasterizes exactly as it always did; the host rejects anything above `2` fail-closed rather
    /// than guessing. (The tail SIZE changed 132 → 136 B, so a pre-0.28 guest must not talk to a 0.28
    /// host at all: gate on `negotiated_minor >= 28`.)
    ///
    /// **Why it needs its own word.** [`raster_flags`](Self::raster_flags) is out of bits — 0–2 cull
    /// and winding, 3 blend, 4–29 the blend equation, 30 `BLEND_CUSTOM` — the same reason
    /// `raster_samples` got a word of its own in 0.25.
    ///
    /// **Why it exists at all.** zink checks `fillModeNonSolid` in its BASE requirements
    /// (`zink_screen.c` `check_base_requirements`) and prints "Some incorrect rendering might occur
    /// because the selected Vulkan device doesn't support base Zink requirements: fillModeNonSolid"
    /// when it is missing — which is what the live guest printed. Without the feature the ICD cannot
    /// honour `glPolygonMode(GL_LINE)`: wireframe silently renders filled, the exact quiet wrongness
    /// this project's advertise-means-implement rule exists to stop. With this word the guest can
    /// advertise the feature truthfully, because the mode now reaches the host's
    /// `VkPipelineRasterizationStateCreateInfo::polygonMode`.
    ///
    /// Line WIDTH is deliberately not carried: `wideLines` stays off, so the only legal width is
    /// 1.0, which is the pipeline's default and needs no channel.
    pub polygon_mode: u32,
    /// Input-assembly state that is not the topology ([`input_flags`], ABI 0.30). `0` ⇒ the pre-0.30
    /// defaults, so a zero-filled tail assembles primitives exactly as it always did. Its own word for
    /// the same reason `polygon_mode` and `raster_samples` got theirs: [`raster_flags`] is out of bits.
    /// (The tail SIZE changed 136 → 140 B, so gate on `negotiated_minor >= 30`.)
    pub input_flags: u32,
    /// **How many colour attachments beyond attachment 0** this pass renders into (ABI 0.32) — the
    /// count of [`ColorAttachmentWire`] records that follow the texdesc array. `0` ⇒ a
    /// single-target pass, which is what every payload before 0.32 meant, so a zero-filled tail is
    /// byte-for-byte the old behaviour.
    ///
    /// **Attachment 0 is not in the array.** It is the pass's writeback target and it already has a
    /// channel: the enclosing [`VulkanWorkload`]'s `scanout_addr`/`width`/`height`/`color_format`,
    /// which the guest KMD patches from the submit ioctl's single `bo_handle`. The extras cannot use
    /// that channel — there is one `bo_handle` — so each carries a `REGISTER_BLOB` `res_id` instead
    /// and the host reaches its pixels exactly as it reaches a by-res_id texture's. That is what
    /// keeps MRT out of the DRM uAPI.
    ///
    /// Bounded by [`MAX_EXTRA_COLOR_ATT`]: the ICD advertises `maxColorAttachments = 8`, which is the
    /// GL 3.1 minimum for `GL_MAX_DRAW_BUFFERS` and therefore not negotiable downward, so the wire
    /// carries 7 extras. A host MUST reject a larger count fail-closed.
    pub extra_color_count: u32,
    /// **Stencil state** (ABI 0.33) — see [`stencil_flags`]. `0` ⇒ the guest recorded no stencil test,
    /// which is what every payload before 0.33 meant, so a zero-filled tail is byte-for-byte the old
    /// behaviour and the host builds a depth-only attachment exactly as it did.
    ///
    /// **Why it had to reach the wire.** Stencil is how Cogl, Skia and Firefox implement NON-RECTANGULAR
    /// clipping: the clip is drawn into the stencil buffer and every subsequent draw is tested against
    /// it. The guest ICD's `CmdSetStencil*` entrypoints accepted the state and dropped it, so a
    /// stencil-clipped draw painted over the whole render target instead of inside its clip — a silent
    /// wrong pixel, not a missing feature. `scissor` covers only the rectangular subset of those clips.
    pub stencil_flags: u32,
    /// Front-face stencil ops and masks (ABI 0.33). Meaningful only when
    /// [`stencil_flags::TEST`] is set.
    pub stencil_front: StencilFaceWire,
    /// Back-face stencil ops and masks (ABI 0.33). Vulkan keeps the two faces independent and so does
    /// this; a guest that sets `VK_STENCIL_FACE_FRONT_AND_BACK` sends the same values twice.
    pub stencil_back: StencilFaceWire,
    /// **Late rasterization state that did not fit in [`raster_flags`]** (ABI 0.33) — see
    /// [`raster_flags2`]. That word has been full since 0.21 (bits 4–29 are the blend equation, 30 is
    /// `BLEND_CUSTOM`, 31 is `DEPTH_CLAMP`), so the three states below needed one of their own rather
    /// than a re-encoding that would have broken every field already on it.
    ///
    /// `0` ⇒ rasterization enabled, primitive restart off, default line mode — the pre-0.33 behaviour.
    pub raster_flags2: u32,
    /// **How many transform-feedback OUTPUT buffers this submit captures into** (ABI 0.34) — that
    /// many [`XfbBufferWire`] records follow the [`ColorAttachmentWire`] array. `0` ⇒ no capture,
    /// which is what every payload before 0.34 meant, so a zero-filled tail is unchanged.
    ///
    /// **Why it had to be built rather than retracted.** `VK_EXT_transform_feedback` is advertised
    /// with `.transformFeedback = true` — it is what satisfies Mesa's `ver_3_0` gate and therefore
    /// what makes this driver's OpenGL ES 3.0 claim true — while all six of its command entrypoints
    /// were empty bodies. An app that streams out vertices got untouched feedback buffers and a
    /// success return, and `infinigpu_query.c` then reported "primitives written = 0" as if it were a
    /// measurement. Advertise == implement.
    pub xfb_count: u32,
    /// **How many transform-feedback COUNTER buffers** (ABI 0.34) — that many further
    /// [`XfbBufferWire`] records follow the output ones, in `firstCounterBuffer` order.
    ///
    /// Counter buffers are what make capture RESUMABLE and what a counter-driven draw reads:
    /// `vkCmdBeginTransformFeedbackEXT` seeds each stream's write cursor from one, and
    /// `vkCmdEndTransformFeedbackEXT` writes the final byte count back into it. GL reaches them
    /// through `glPauseTransformFeedback`/`glResumeTransformFeedback` and `glDrawTransformFeedback`.
    /// `0` ⇒ the guest passed none, which Vulkan explicitly permits (capture then always starts at
    /// offset 0) and is the pre-0.34 meaning.
    pub xfb_counter_count: u32,
    /// **How many counter-driven draws** (ABI 0.34) — that many [`XfbIndirectDrawWire`] records
    /// follow the counter buffers. `0` ⇒ none, the pre-0.34 meaning.
    ///
    /// These ride a SIDE ARRAY rather than growing [`DrawCmdWire`] because they are rare and draws
    /// are not: a compositor frame carries hundreds of `DrawCmdWire`s and would pay the three extra
    /// words on every one of them for a feature almost nothing uses. The record names its own draw
    /// index, so the pairing is explicit rather than positional.
    pub xfb_indirect_count: u32,
    /// **How many SPECIALIZATION CONSTANTS the VERTEX stage was created with** (ABI 0.36) — that many
    /// [`SpecConstWire`] records follow the [`XfbIndirectDrawWire`] array, before the fragment
    /// stage's. `0` ⇒ the stage had no `pSpecializationInfo`, which is what every payload before 0.36
    /// meant, so a zero-filled tail is unchanged.
    ///
    /// **Why it had to reach the wire.** `VkSpecializationInfo` is core Vulkan 1.0 and this stack
    /// dropped it silently: the ICD never read it, nothing carried it, and the host compiled every
    /// module with its DEFAULT constant values while returning `VK_SUCCESS` and a picture. That is
    /// the accepted-and-discarded shape this ABI treats as its worst class of bug — worse than a
    /// refusal, because the app cannot tell.
    ///
    /// The cost of dropping it was every GTK4 window on the platform. GSK ships ONE module per
    /// drawing op and specializes it per pipeline: all 21 of its Vulkan shaders declare `GSK_FLAGS`
    /// (SpecId 0, which carries the CLIP MODE), `GSK_COLOR_STATES` (SpecId 1) and `GSK_VARIATION`
    /// (SpecId 2). Every GTK4 pipeline therefore ran as the default variant, and the rounded-rect
    /// fill a titlebar's background depends on was not the code that ran — the headerbar drew
    /// nothing at all while the plain-rect fill beside it in the same frame was perfect.
    pub vs_spec_count: u32,
    /// **How many specialization constants the FRAGMENT stage was created with** (ABI 0.36) — that
    /// many further [`SpecConstWire`] records follow the vertex stage's. `0` ⇒ none, as above.
    pub fs_spec_count: u32,
    /// **Bytes of specialization DATA** following the two [`SpecConstWire`] arrays (ABI 0.36) — the
    /// app's `VkSpecializationInfo::pData` for the vertex stage immediately followed by the fragment
    /// stage's, each record's [`offset`](SpecConstWire::offset) being relative to its OWN stage's
    /// blob. `0` ⇒ no data, which must accompany both counts being `0`.
    ///
    /// ONE blob for both stages rather than two lengths, because the two are always written and read
    /// together and a second length would be a second thing to keep consistent. The split point is
    /// implied by the vertex records: it is `max(offset + size)` over them, which the host validates
    /// against the total rather than trusting.
    pub spec_data_len: u32,
    /// **How many distinct descriptor sets this draw binds into** (ABI 0.37) — the
    /// number of [`DescriptorSetWire`] records that follow the specialization-data blob.
    /// `0` ⇒ no descriptors (the pre-0.37 meaning, byte-for-byte), `1` ⇒ the
    /// legacy set-0 layout (a draw that only used the implicit set 0 is
    /// indistinguishable from a draw that named exactly one set).
    ///
    /// **Why it needed its own word.** The wire has always carried (set, binding) on
    /// every descriptor record (uniforms gained `set` in 0.31, texel buffers and
    /// textures ride `sampler_flags::DESC_IDENTITY`), but the layout itself was a flat
    /// list — every descriptor in set 0, every descriptor in set 1, mixed, no order.
    /// A real Vulkan pipeline layout declares set N FIRST, then set N+1, then …
    /// and the descriptor sets must be UPDATED in that order so the driver can wire
    /// up the resources correctly when binding across sets. Without an explicit
    /// grouping on the wire, a draw that named bindings in sets 0 and 1 was decoded
    /// into a single ordered list and rebound to whichever set the host's
    /// `bind_descriptor_sets` machinery happened to be on — fine for a single
    /// descriptor set, silently wrong for two. The cap ([`MAX_DESC_SETS`]) matches
    /// the Vulkan 1.0 `maxBoundDescriptorSets` floor (`8`) so no conformant app is
    /// rejected.
    pub set_count: u32,
    /// **Number of SSBO records that follow the UBO block** (ABI 0.45) — that many `[binding:u32][size:u32][bytes:size]`
    /// records ride in the post-tail blob between the UBO and the texture pixels. `0` ⇒ no SSBOs (the
    /// pre-0.45 meaning, byte-for-byte). A host MUST refuse `> MAX_STORAGE_BUFFERS` (32) rather than
    /// truncate: an arbitrary subset of records is not the contract.
    ///
    /// **Why it rides as a struct field instead of an extension word.** The decoder
    /// previously read it from [`SSBO_COUNT_OFFSET`], 4 bytes after the tail — bytes that
    /// were never written by the legacy single-blob encoder and that, on a test payload,
    /// landed inside the first `VertexAttrWire`, making `ssbo_count = attr[0].location`
    /// (a small non-zero u32) and the record loop `sb.len() < 8`-rejecting payloads that
    /// named zero SSBOs. Promoting it to the LAST field keeps the existing field offsets
    /// (additive) and gives the encoder one place to be honest about the count it wrote.
    pub ssbo_count: u32,
}

/// N-SSBO count (ABI 0.45) lives in its own extension word after [`ForwardedCmdListTail`]. The
/// struct stays exactly 216 B (ABI 0.37 layout) so every pre-0.45 payload decodes byte-for-byte;
/// the new count sits in the 4 bytes that follow the tail at offset 216.
pub struct SsboCountExt;

/// Absolute byte offset of [`SsboCountExt`] after [`ForwardedCmdListTail`].
///
/// **Historical (pre-0.45).** As of ABI 0.45 the SSBO count is the LAST field of
/// [`ForwardedCmdListTail`] (see [`OFFSET_OF_SSBO_COUNT`]); this constant still names the
/// 4-byte extension word that the 0.45 layout leaves at offset 216 for backward source
/// compatibility but is no longer read or written by the encoder/decoder.
pub const SSBO_COUNT_OFFSET: usize = 216;

/// Byte offset of `spec_data_len` inside [`ForwardedCmdListTail`] (ABI 0.36). The wire's
/// `static_assert`s reference this by name so the layout and the asserts cannot drift.
pub const OFFSET_OF_SPEC_DATA_LEN: usize = 204;

/// Byte offset of `set_count` inside [`ForwardedCmdListTail`] (ABI 0.37).
pub const OFFSET_OF_SET_COUNT: usize = 208;

/// Byte offset of `ssbo_count` inside [`ForwardedCmdListTail`] (ABI 0.45). This is the LAST
/// field of the tail — the decoder reads it directly (the previous SSBO_COUNT_OFFSET extension
/// word was never written by the legacy encoder and decoded as garbage).
pub const OFFSET_OF_SSBO_COUNT: usize = 212;

/// Largest value of the [`SsboCountExt`] word this wire carries (ABI 0.45). 32 is what zink +
/// VKD3D actually exercise on a typical frame; a host MUST refuse anything larger fail-closed.
pub const MAX_STORAGE_BUFFERS: u32 = 32;

/// Largest [`ForwardedCmdListTail::set_count`] this wire carries (ABI 0.37) — the
/// `maxBoundDescriptorSets` floor Vulkan 1.0 guarantees, so every conformant app
/// fits. A guest that names more must be REFUSED rather than truncated: an
/// arbitrary set is not part of the contract.
pub const MAX_DESC_SETS: u32 = 8;

/// One specialization constant a shader stage was created with (ABI 0.36) — a
/// `VkSpecializationMapEntry` verbatim, in the trailing array after the transform-feedback records.
///
/// The record is the app's map entry unchanged, and the blob it indexes is the app's `pData`
/// unchanged, so the host rebuilds a `VkSpecializationInfo` byte-for-byte rather than interpreting
/// anything. That matters: a constant's TYPE is known only to the SPIR-V (`OpDecorate <id> SpecId`),
/// never to the API, so any attempt to interpret the bytes here would be inventing a type the wire
/// cannot know.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct SpecConstWire {
    /// `VkSpecializationMapEntry::constantID` — the `SpecId` the SPIR-V decorates the constant with.
    pub id: u32,
    /// Byte offset of this constant's value inside its OWN stage's slice of the data blob.
    pub offset: u32,
    /// Byte size of the value. A host MUST reject a record whose `offset + size` runs past its
    /// stage's slice rather than reading a neighbour's bytes: the constant would compile to a
    /// plausible wrong number and the pipeline would still build.
    pub size: u32,
}

/// Largest [`ForwardedCmdListTail::vs_spec_count`] / `fs_spec_count` this wire carries, per stage
/// (ABI 0.36), and the ceiling on [`ForwardedCmdListTail::spec_data_len`].
///
/// 64 entries is far above what a real specialized shader uses — GSK uses three, zink a handful —
/// and the point of the cap is not thrift but that an unbounded count is a guest-controlled
/// allocation. A guest that exceeds it must be REFUSED rather than truncated: a shader compiled with
/// some of its constants is a shader nobody wrote.
pub const MAX_SPEC_CONSTS: u32 = 64;
/// Byte ceiling on the combined specialization data blob (ABI 0.36). Same reasoning as
/// [`MAX_SPEC_CONSTS`]: bounded because it is guest-controlled, generous because no real shader
/// approaches it.
pub const MAX_SPEC_DATA: u32 = 4096;

/// Largest [`ForwardedCmdListTail::xfb_count`] / `xfb_counter_count` / `xfb_indirect_count` this wire
/// carries (ABI 0.34) — exactly the `maxTransformFeedbackBuffers = 4` the guest ICD advertises.
///
/// The two numbers are the same promise: a conformant app cannot bind more, and a host that silently
/// dropped the fifth stream would be committing the advertise-without-honour this feature exists to
/// close. A host MUST reject a larger count fail-closed rather than truncate.
pub const MAX_XFB_BUFFERS: u32 = 4;

/// **One transform-feedback buffer** (ABI 0.34) — an OUTPUT buffer the vertex stage captures into,
/// or a COUNTER buffer holding a stream's byte cursor. 16 bytes, 4-aligned. Both kinds use this
/// record; which array a record is in says which it is.
///
/// The guest's pages are reached by `res_id`, exactly as an MRT extra attachment's are: the buffer is
/// registered with `REGISTER_BLOB` and the host reads and WRITES its guest-backed pages directly
/// (`ResourceTable::get(res_id).backing[0].addr` → `DmaTable::host_ptr`). That is what makes the
/// captured varyings visible to the guest without a return channel on the wire — the same zero-copy
/// path scanout writeback already uses, and the reason capture does not need the submit to reply.
#[derive(Debug, Clone, Copy, Default, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct XfbBufferWire {
    /// `REGISTER_BLOB` resource id of the guest buffer's backing pages. `0` is not a resource; a host
    /// MUST reject the submit rather than capture into nothing and report success.
    pub res_id: u32,
    /// Byte offset into that blob where this stream's region begins — the guest's
    /// `pOffsets[i]`/`pCounterBufferOffsets[i]`.
    pub offset: u32,
    /// Bytes available from `offset`. For an output buffer this is the guest's `pSizes[i]`, or the
    /// remainder of the buffer when it passed `VK_WHOLE_SIZE`; a host MUST NOT capture past it. For a
    /// counter buffer it is 4 — a counter is one `uint32`.
    pub size: u32,
    /// For an OUTPUT record, the transform-feedback binding the guest bound this buffer at
    /// (`firstBinding + i`). For a COUNTER record, the counter index (`firstCounterBuffer + i`).
    pub binding: u32,
}

/// **One counter-driven draw** (ABI 0.34) — the wire form of `vkCmdDrawIndirectByteCountEXT`, i.e.
/// GL's `glDrawTransformFeedback`: draw as many vertices as a previous capture actually wrote,
/// without the CPU ever learning the number. 16 bytes, 4-aligned.
///
/// **Why it cannot be resolved guest-side.** The vertex count is `counterValue / vertexStride`, and
/// the counter was written BY THE GPU at the end of a previous capture. The guest ICD reads its
/// indirect-draw parameters on the CPU at record time — correct for `vkCmdDrawIndirect`, whose buffer
/// only a CPU can fill at GL 3.1 — but there is no correct CPU value here. So the whole draw is
/// forwarded and the host, where the counter is live in device memory, issues the real
/// `vkCmdDrawIndirectByteCountEXT`.
#[derive(Debug, Clone, Copy, Default, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct XfbIndirectDrawWire {
    /// Index into the submit's [`DrawCmdWire`] array of the draw these parameters belong to. The draw
    /// itself carries the instance count, first instance, viewport and scissor; only its VERTEX COUNT
    /// comes from here, and its [`draw_flags::INDIRECT_BYTE_COUNT`] bit says so.
    pub draw_index: u32,
    /// Index into this submit's COUNTER buffer array ([`ForwardedCmdListTail::xfb_counter_count`]) of
    /// the buffer holding the byte count.
    pub counter_index: u32,
    /// Additional byte offset added to the counter buffer's own `offset` before reading — the guest's
    /// `counterOffset`, which is separate from `counterBufferOffset` in Vulkan and means "skip this
    /// many bytes of already-consumed capture".
    pub counter_offset: u32,
    /// Bytes per captured vertex. The vertex count is `counterValue / vertexStride`; a zero stride
    /// would be a division by zero, so a host MUST reject it rather than guess.
    pub vertex_stride: u32,
}

/// **One face's stencil state** (ABI 0.33) — the wire form of `VkStencilOpState`, used twice by
/// [`ForwardedCmdListTail`] (front and back). 16 bytes, 4-aligned.
///
/// The masks are full `u32` because Vulkan's are: `compareMask`/`writeMask`/`reference` are 32-bit
/// even though every stencil format in existence is 8-bit, and truncating them here would have been a
/// guest-visible narrowing this driver has no business inventing. The host passes them through.
#[derive(Debug, Clone, Copy, Default, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct StencilFaceWire {
    /// The four ops packed 3 bits each: `failOp | passOp << 3 | depthFailOp << 6 | compareOp << 9`.
    /// The op values are [`stencil_op`], the compare value is [`depth_compare`] — the same enum
    /// Vulkan reuses for `VkStencilOpState::compareOp`, so there is nothing new to map.
    pub ops: u32,
    /// `VkStencilOpState::compareMask` — which bits of the stencil value take part in the test.
    pub compare_mask: u32,
    /// `VkStencilOpState::writeMask` — which bits a passing op may modify.
    pub write_mask: u32,
    /// `VkStencilOpState::reference` — the value the test compares against.
    pub reference: u32,
}

/// Stencil ops on the wire (the three op sub-fields of [`StencilFaceWire::ops`]) — the `VkStencilOp`
/// values verbatim, which is also GL's `glStencilOp` order. `KEEP` is 0, so a zero-filled
/// [`StencilFaceWire`] is "keep everything", the only safe default.
pub mod stencil_op {
    /// Keep the current value.
    pub const KEEP: u32 = 0;
    /// Set the value to 0.
    pub const ZERO: u32 = 1;
    /// Set the value to `reference`.
    pub const REPLACE: u32 = 2;
    /// Increment, clamping at the maximum representable value.
    pub const INCREMENT_AND_CLAMP: u32 = 3;
    /// Decrement, clamping at 0.
    pub const DECREMENT_AND_CLAMP: u32 = 4;
    /// Bitwise invert.
    pub const INVERT: u32 = 5;
    /// Increment, wrapping to 0 past the maximum.
    pub const INCREMENT_AND_WRAP: u32 = 6;
    /// Decrement, wrapping to the maximum past 0.
    pub const DECREMENT_AND_WRAP: u32 = 7;
    /// Largest value this 3-bit field can hold, and the largest `VkStencilOp` — the two coincide, so a
    /// host never has to reject an op it merely does not recognise.
    pub const MAX: u32 = 7;
}

/// Bit layout of [`ForwardedCmdListTail::stencil_flags`] (ABI 0.33). A host attaches a
/// depth+**stencil** format iff [`TEST`](self::stencil_flags::TEST) is set; without it the attachment
/// stays depth-only and every pre-0.33 payload renders unchanged.
pub mod stencil_flags {
    /// Enable the stencil test. Also the "the rest of this block is authoritative" bit: clear ⇒ the
    /// host ignores [`ForwardedCmdListTail::stencil_front`]/`stencil_back` entirely.
    pub const TEST: u32 = 1 << 0;
    /// **STENCIL RESIDENCY** — this submit's stencil must be `LOAD`ed from whatever the host already
    /// holds for this target, not cleared to 0. The stencil half of
    /// [`depth_flags::LOAD`](crate::wire::depth_flags::LOAD), and set from the same guest signal
    /// (`pStencilAttachment->loadOp`, plus always for the second and later segments of one pass).
    ///
    /// It is a separate bit rather than a reuse of `depth_flags::LOAD` because a Cogl clip writes
    /// stencil in one batch and tests it in a later one WITHOUT caring about depth: the two aspects
    /// genuinely have independent load-ops in the guest render pass, and folding them would have made
    /// a depth-clearing pass silently discard a clip that was still live.
    ///
    /// As with depth, a host honours it only while it still holds that target's image; otherwise it
    /// clears, because loading an undefined stencil buffer is worse than the bug it fixes.
    pub const LOAD: u32 = 1 << 1;
    /// The four packed 3-bit fields in [`StencilFaceWire::ops`]. Bits outside this mask are reserved.
    pub const OPS_MASK: u32 = 0x0fff;
    /// `true` when a face-operation word has the canonical 12-bit encoding.
    ///
    /// Every 3-bit value is a defined core `VkStencilOp` or `VkCompareOp`, so validity is exactly the
    /// absence of upper bits. Checking before [`unpack_ops`] is essential: unpacking would otherwise
    /// erase malformed guest-controlled bits and turn the word into plausible state.
    pub const fn ops_are_valid(ops: u32) -> bool {
        ops & !OPS_MASK == 0
    }
    /// Extract the three op fields and the compare op of one face — `(fail, pass, depth_fail, compare)`.
    pub const fn unpack_ops(ops: u32) -> (u32, u32, u32, u32) {
        (
            ops & 0x7,
            (ops >> 3) & 0x7,
            (ops >> 6) & 0x7,
            (ops >> 9) & 0x7,
        )
    }
    /// Every bit this build understands. A host rejects a payload carrying anything outside it: an
    /// unknown bit means the encoder is describing stencil state this host cannot honour, and
    /// rendering without it paints outside a clip — the exact silent wrongness the field exists to
    /// prevent.
    pub const KNOWN: u32 = TEST | LOAD;
    /// Pack the three ops and the compare op into a [`StencilFaceWire::ops`] word.
    pub const fn pack_ops(fail: u32, pass: u32, depth_fail: u32, compare: u32) -> u32 {
        (fail & 0x7) | ((pass & 0x7) << 3) | ((depth_fail & 0x7) << 6) | ((compare & 0x7) << 9)
    }
}

/// Bit layout of [`ForwardedCmdListTail::raster_flags2`] (ABI 0.33) — the overflow word for
/// rasterization state that [`raster_flags`] has no room for. Every field's `0` is the value the host
/// used before 0.33, so a zero-filled tail is unchanged.
pub mod raster_flags2 {
    /// `VkPipelineRasterizationStateCreateInfo::rasterizerDiscardEnable` /
    /// `vkCmdSetRasterizerDiscardEnable(VK_TRUE)` — produce NO fragments at all.
    ///
    /// **This is not a cosmetic state.** Ignoring it rasterized geometry the app had explicitly asked
    /// to be discarded, which is the exact opposite of what was requested. It is also how every
    /// transform-feedback-only pass is expressed ("run the vertex stage, capture the varyings, draw
    /// nothing"), so it must be honoured for that path to mean anything.
    pub const RASTER_DISCARD: u32 = 1 << 0;
    /// Bit 1 is deliberately UNUSED. `primitiveRestartEnable` belongs here by shape, but it has ridden
    /// [`input_flags::PRIMITIVE_RESTART`](crate::wire::input_flags::PRIMITIVE_RESTART) since ABI 0.30
    /// and the host already builds its input assembly from that — a second channel for the same fact
    /// could only ever disagree with the first.
    /// Bit offset of the [`line_mode`](crate::wire::line_mode) sub-field (bits 2–3).
    pub const LINE_MODE_SHIFT: u32 = 2;
    /// Mask (pre-shift applied) selecting the line-mode sub-field.
    pub const LINE_MODE_MASK: u32 = 0x3 << 2;
    /// Extract the [`line_mode`](crate::wire::line_mode) sub-field.
    pub const fn line_mode(flags: u32) -> u32 {
        (flags >> LINE_MODE_SHIFT) & 0x3
    }
    /// Every bit this build understands, including the whole 2-bit line-mode sub-field (all four of
    /// its values are named). Bit 1 is NOT here — it is the deliberately unused slot above, so a
    /// payload that sets it is rejected rather than silently ignored.
    pub const KNOWN: u32 = RASTER_DISCARD | LINE_MODE_MASK;
    /// Pack the whole word.
    pub const fn pack(raster_discard: bool, line_mode: u32) -> u32 {
        (raster_discard as u32) | ((line_mode & 0x3) << LINE_MODE_SHIFT)
    }
}

/// Line rasterization mode on the wire (the `line_mode` sub-field of
/// [`raster_flags2`](crate::wire::raster_flags2)) — our own small enum the host maps to
/// `VkLineRasterizationModeEXT`. `DEFAULT` is 0, so a guest that sends `raster_flags2 == 0`
/// rasterizes lines exactly as it did before 0.33.
///
/// The ICD advertises `VK_EXT_line_rasterization` with `.rectangularLines` and `.bresenhamLines`
/// true, and those two are what GL needs: `bresenhamLines` is GL's aliased line, `rectangularLines`
/// is the strict-rules parallelogram. Advertising them while capturing no mode meant every zink
/// LINE pipeline rasterized in whatever mode the host implementation happened to default to.
pub mod line_mode {
    /// Implementation default — `VK_LINE_RASTERIZATION_MODE_DEFAULT_EXT`, i.e. no
    /// `VkPipelineRasterizationLineStateCreateInfoEXT` chained at all.
    pub const DEFAULT: u32 = 0;
    /// `VK_LINE_RASTERIZATION_MODE_RECTANGULAR_EXT`.
    pub const RECTANGULAR: u32 = 1;
    /// `VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT` — GL's aliased line.
    pub const BRESENHAM: u32 = 2;
    /// `VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT`. Not advertised by the ICD today
    /// (`.smoothLines` is false), so a host that sees it may treat it as `RECTANGULAR`; it has a value
    /// here so the field never has to grow.
    pub const RECTANGULAR_SMOOTH: u32 = 3;
}

/// **One colour attachment beyond attachment 0** (ABI 0.32) — `extra_color_count` of these follow
/// the [`TextureDescWire`] array, in `pColorAttachments` order starting at index 1. 48 bytes,
/// 4-aligned.
///
/// Everything the host needs to build the attachment, seed it, blend into it and write it back is
/// here, because none of it can be inferred: the extras are ordinary guest images of their own size
/// and format, not slices of the render target.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct ColorAttachmentWire {
    /// `REGISTER_BLOB` resource id whose backing holds this attachment's pixels — the same
    /// `ResourceTable` id space [`sampler_flags::PIXELS_BY_RESID`] textures use, resolved the same
    /// way (`backing_range` → `DmaTable::host_ptr`). Zero is not a valid id and is rejected.
    pub res_id: u32,
    /// Pixel format as a [`tex_format`] tag — the same table the render target's
    /// `VulkanWorkload::color_format` uses. Attachments in one pass routinely differ (a deferred
    /// G-buffer pairs RGBA8 albedo with an fp16 normal target), so it is per attachment.
    pub format: u32,
    /// Extent in pixels. Vulkan renders one framebuffer at one extent, so a host MUST reject an
    /// attachment whose extent differs from the render target's rather than silently rendering a
    /// partial or over-large image into it.
    pub width: u32,
    /// See [`width`](Self::width).
    pub height: u32,
    /// Bytes per row in the guest's buffer; `0` ⇒ tightly packed (`width * bytes_per_pixel`). Same
    /// convention and same reason as [`TextureDescWire::row_pitch`]: a guest image is allocated with
    /// the driver's own alignment, and reading it as packed shears the picture.
    pub row_pitch: u32,
    /// [`color_att_flags`].
    pub flags: u32,
    /// This attachment's blend equation, in the same bit layout [`raster_flags`] uses for
    /// attachment 0 (`BLEND`, `BLEND_CUSTOM` and the six factor/op sub-fields). Only those bits are
    /// read — cull mode, front face and depth clamp are pipeline-wide and come from the tail.
    ///
    /// **It is per attachment because the ICD advertises `independentBlend`**, which zink maps to
    /// gallium's `blend_equation_separate` and Mesa's version compute reads as the gate for desktop
    /// GL 2.0 and GLES 2.0 — so it cannot be retracted. Carrying one shared equation while claiming
    /// the feature would be the advertise-without-implement shape this driver refuses everywhere
    /// else: an app that blends additively into target 1 and normally into target 0 would get one of
    /// them wrong, silently.
    pub blend_flags: u32,
    /// This attachment's colour write mask, packed by [`color_write_mask::pack`] — `SET` clear ⇒
    /// RGBA, so a zero word is "write everything", which is what a pre-0.32 pass meant. Per
    /// attachment for the same reason as [`blend_flags`](Self::blend_flags): `glColorMaski` is core
    /// in GL 3.0.
    pub write_mask: u32,
    /// The clear colour, meaningful only with [`color_att_flags::CLEAR`]. Absent ⇒ the attachment is
    /// LOADED from its own guest pages, which is both the spec answer for `LOAD` and the safe answer
    /// for `DONT_CARE` (the app declared the contents irrelevant, so preserving them is legal and
    /// cheaper than a clear it did not ask for — the rule [`depth_flags::LOAD`] already follows).
    pub clear: [f32; 4],
}

/// [`ColorAttachmentWire::flags`] bits (ABI 0.32).
pub mod color_att_flags {
    /// This attachment's `loadOp` is `CLEAR`; clear it to [`super::ColorAttachmentWire::clear`].
    /// Absent ⇒ `LOAD`/`DONT_CARE`, i.e. seed it from its own guest pages.
    ///
    /// A marker rather than a sentinel clear colour, for the reason this wire keeps rediscovering:
    /// `(0,0,0,0)` is a perfectly ordinary clear colour, so "clear to transparent black" and "do not
    /// clear" must not be the same bytes.
    pub const CLEAR: u32 = 1 << 0;

    /// Bits this ABI defines. A host MUST reject a payload setting anything outside this mask rather
    /// than ignoring it: an unknown bit means the encoder is describing state this decoder cannot
    /// apply, and applying the rest is a silently different picture.
    pub const KNOWN: u32 = CLEAR;
}

/// Largest [`ForwardedCmdListTail::extra_color_count`] this wire carries — attachment 0 plus 7
/// extras is the `maxColorAttachments = 8` the ICD advertises, which is the GL 3.1 minimum for
/// `GL_MAX_DRAW_BUFFERS`.
pub const MAX_EXTRA_COLOR_ATT: u32 = 7;

/// [`ForwardedCmdListTail::polygon_mode`] values — `VkPolygonMode` verbatim (ABI 0.28).
pub mod polygon_mode {
    /// `VK_POLYGON_MODE_FILL` — the default, and what a zero-filled tail means.
    pub const FILL: u32 = 0;
    /// `VK_POLYGON_MODE_LINE` — wireframe; needs the `fillModeNonSolid` device feature.
    pub const LINE: u32 = 1;
    /// `VK_POLYGON_MODE_POINT` — points; needs `fillModeNonSolid` too.
    pub const POINT: u32 = 2;
    /// Largest value the wire may carry. A host MUST reject anything above this rather than clamp:
    /// a mode neither side agrees on is a disagreement about the encoding, and rasterizing filled
    /// "just in case" is the silent-wrongness outcome the field exists to prevent.
    pub const MAX: u32 = POINT;
}

/// One sampled texture in a [`ForwardedCmdListTail`] (in the fixed-array region after the draws).
/// Its `data_len == width*height*bytes_per_pixel([format])` pixels live in the trailing pixel region,
/// concatenated in texture order. 56 bytes, 4-aligned — each ABI appended after the previous last
/// field, so an older prefix keeps every offset (0.19 [`set`](Self::set) + [`binding`](Self::binding),
/// 0.20 [`swizzle`](Self::swizzle), 0.27 [`row_pitch`](Self::row_pitch), 0.33
/// [`border_color`](Self::border_color), 0.35 [`element`](Self::element)).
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
    /// pages (`ResourceTable::get(res_id).backing[0].addr` → `DmaTable::host_ptr`). The struct does not
    /// grow, so the layout is byte-identical to the inline-pixel form; only the interpretation of this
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
    /// Descriptor-set index this texture was bound in **on the guest** (ABI 0.19). Meaningful only
    /// when [`sampler_flags::DESC_IDENTITY`] is set; ignored otherwise (see [`binding`](Self::binding)).
    pub set: u32,
    /// Binding number this texture was bound at inside [`set`](Self::set) (ABI 0.19) — the texture's
    /// IDENTITY, which is what the host now routes it by.
    ///
    /// Before 0.19 the wire carried no identity at all and **position was the entire contract**:
    /// forwarded texture `i` was bound to the `i`-th sampler the host's SPIR-V reflection found,
    /// both sides sorting by `(set, binding)`. That only holds if the two lists are in bijection,
    /// and they are not — zink leaves descriptor sets bound across draws, so the guest forwards
    /// every texture bound in every set while the pipeline samples only some of them. One extra
    /// forwarded texture shifts every later one onto the wrong sampler. Live item-6 symptom: the
    /// GNOME desktop-background quad's sampler was handed the shell's 48×48 icon atlas, magnified
    /// over 1920×1080 in place of the wallpaper; the lock screen's date label sampled a foreign
    /// glyph atlas and smeared. With the identity on the wire the host binds each texture where the
    /// guest bound it, and a forwarded texture the pipeline never declares is simply dropped.
    ///
    /// The pair is a genuine key, not a hint: zink's `zink_binding()` returns
    /// `gl_shader_stage * PIPE_MAX_SAMPLERS + index` for a combined image sampler (`PIPE_MAX_SAMPLERS`
    /// = 32), so the SHADER STAGE is baked into the number — vertex samplers at `0 + index`, fragment
    /// samplers at `128 + index`. Two samplers can therefore never collide on one `(set, binding)`
    /// inside a pipeline, which is what makes an exact match well-defined; and it is why the mismatch
    /// was never an off-by-one but a whole-list skew (a sorted guest list puts a `(2, 0)` texture ahead
    /// of the `(2, 128)` one the fragment shader actually samples).
    ///
    /// `0` is a legal binding, so ABSENCE cannot be spelled by a zero here — it is spelled by
    /// [`sampler_flags::DESC_IDENTITY`] being clear, in which case both words are ignored and the
    /// host falls back to the historical positional pairing (a zero-filled texdesc is therefore
    /// byte- and behaviour-compatible with 0.18). The struct SIZE changed (20 → 28 B), so a pre-0.19
    /// guest must not talk to a 0.19 host at all: gate on `negotiated_minor >= 19`.
    pub binding: u32,
    /// Component swizzle the guest's `VkImageViewCreateInfo::components` asked for (ABI 0.20), packed
    /// one byte per channel — see [`tex_swizzle`]. The host applies it to the sampled image view it
    /// creates for this texture, so `textureSample` returns the channels the guest's view names, not
    /// the raw ones.
    ///
    /// **Absence needs NO flag bit, unlike [`set`](Self::set)/[`binding`](Self::binding).** Each byte
    /// holds a `VkComponentSwizzle` value verbatim, and `VK_COMPONENT_SWIZZLE_IDENTITY` is `0` — so an
    /// all-zero word is "identity on all four channels", which is exactly the no-op every pre-0.20
    /// payload implicitly meant. A zero-filled texdesc therefore decodes to the historical unswizzled
    /// sample: the field is ignore-safe by construction, and `0` cannot be confused with a meaningful
    /// value the way `set 0, binding 0` could. (The struct SIZE still changed 28 → 32 B, so a pre-0.20
    /// guest must not talk to a 0.20 host at all: gate on `negotiated_minor >= 20`.)
    ///
    /// The guest also NORMALIZES the component-identity mapping `(R, G, B, A)` back to `0` before
    /// sending, so the common unswizzled texture keeps producing the zero word rather than an
    /// equivalent-but-noisy `0x06050403`.
    ///
    /// Dropping this was never cosmetic. zink sets `caps->texture_swizzle` UNCONDITIONALLY
    /// (`zink_screen.c`) and puts EVERY GL swizzle into `VkImageViewCreateInfo::components`
    /// (`zink_context.c` `zink_create_sampler_view`), which includes two things the desktop depends on:
    ///   * the emulation of `GL_ALPHA` / `GL_LUMINANCE` / `GL_LUMINANCE_ALPHA` as an `R8`/`RG8` image
    ///     plus a swizzle — without it a luminance glyph atlas samples red-only and an alpha mask
    ///     samples its coverage in the wrong channel entirely;
    ///   * `zink_clamp_void_swizzle`, which forces `A = ONE` for an alpha-less texture (an `X8` variant
    ///     of an RGBA image). mutter's RGB background image (`meta-background-image.c`) is exactly
    ///     that: with the swizzle dropped the wallpaper samples the image's junk alpha byte instead of
    ///     a constant 1.0 and composites at an arbitrary opacity.
    pub swizzle: u32,
    /// Distance in BYTES between the start of one row of pixels and the next, in the guest memory
    /// this texture's [`data_len`](Self::data_len) region describes (ABI 0.27). `0` ⇒ the rows are
    /// tightly packed — `width * bytes_per_pixel(format)`, which is what every payload before 0.27
    /// implicitly meant, so a zero-filled texdesc decodes exactly as it always did.
    ///
    /// A non-zero value must be a whole multiple of the format's block byte size and at least the
    /// packed pitch; the host rejects anything else rather than mis-striding the upload. For an
    /// uncompressed format it is the familiar `width * bpp` rounded up to whatever the allocator
    /// wanted; for BC4/BC5 it is the pitch of one row of 4x4 BLOCKS.
    ///
    /// **Why the wire needs this at all.** A texture the guest hands over by reference is not a
    /// buffer the guest laid out — it is somebody else's allocation, and DRM allocators align the
    /// row. A GL client's 300x300 window buffer comes back with a 1280-byte pitch, not 1200: the
    /// last 80 bytes of every row are padding. Before 0.27 the guest had no way to say so, so its
    /// only honest option was to refuse the texture and substitute a 1x1 white placeholder — which
    /// is precisely what it did, and why EVERY accelerated X11/Wayland client window composited as
    /// a blank white rectangle while its frame, its decorations and its geometry were all correct.
    /// Vulkan's own upload path takes a stride natively (`VkBufferImageCopy::bufferRowLength`), so
    /// carrying it costs one `u32` and no copies: the host strides the read instead of the guest
    /// repacking megabytes per frame.
    pub row_pitch: u32,
    /// **Custom border colour** as straight RGBA floats (ABI 0.33) — the guest sampler's
    /// `VkSamplerCustomBorderColorCreateInfoEXT::customBorderColor`. Meaningful only when the
    /// [`sampler_flags::border`] preset reads [`border_color::CUSTOM`]; ignored otherwise, so a
    /// zero-filled texdesc still decodes to the historical transparent-black preset.
    ///
    /// **Why it had to reach the wire.** The ICD advertises `VK_EXT_custom_border_color` with
    /// `.customBorderColors` AND `.customBorderColorWithoutFormat` true, while
    /// `infinigpu_CreateSampler` folded EVERY custom colour into opaque black. That is the
    /// advertise-without-honour shape this driver treats as its worst class of bug: an app that asks
    /// for a white or coloured border gets black at every clamped edge, silently. GL reaches it
    /// through `GL_TEXTURE_BORDER_COLOR`, which zink forwards verbatim for any value that is not one
    /// of the three standard presets.
    ///
    /// Four floats per texture descriptor is a real but negligible cost next to the vertex data,
    /// SPIR-V and UBO bytes in the same payload, and it buys an explicit per-texture value with no
    /// implicit indexing into a side array — the shape a trailing-array encoding would have forced.
    pub border_color: [f32; 4],
    /// Array index inside [`binding`](Self::binding) (ABI 0.35) — the `i` in `sampler2D tex[N]`.
    /// Meaningful on the same terms as [`set`](Self::set)/[`binding`](Self::binding): only when
    /// [`sampler_flags::DESC_IDENTITY`] is set, since without an identity the host pairs positionally
    /// and there is no array to index into.
    ///
    /// **Absence needs no flag bit.** `0` is "the first element", which is the only thing a pre-0.35
    /// payload could have meant — the wire had one record per binding, so element 0 was the whole
    /// array. The field is therefore ignore-safe in VALUE; only the struct SIZE moved (52 → 56 B),
    /// which the negotiated-minor gate already covers.
    ///
    /// **Why the wire needs it.** A descriptor array is core Vulkan 1.0 and the host has always built
    /// the right LAYOUT for one — its SPIR-V reflection reads the declared `descriptorCount` and puts
    /// it straight into `VkDescriptorSetLayoutBinding`. What it could not do was fill the array, because
    /// the wire identified a texture by `(set, binding)` and stopped there, so elements past the first
    /// were descriptors the shader statically uses and nobody ever wrote. GTK4 is the app that made
    /// this unmissable: all 21 of GSK's Vulkan fragment shaders declare `set=0/binding=0` and
    /// `set=1/binding=0` as arrays of THREE combined image samplers, and every GTK4 window on the
    /// platform painted its titlebar flat white because the element the shader indexed held whatever
    /// that descriptor slot happened to contain.
    ///
    /// The host writes any element of a declared array the guest did NOT bind as a NULL descriptor
    /// (`VK_EXT_robustness2`'s `nullDescriptor`), so an unbound slot reads as zeros — DEFINED, where
    /// an unwritten one is not.
    pub element: u32,
}

/// Border-colour preset on the wire (the 2-bit sub-field [`sampler_flags::border`] extracts).
/// Meaningful only with [`sampler_flags::CLAMP_TO_BORDER`] (or its V-axis sibling).
///
/// The first three are the standard `VkBorderColor` FLOAT presets and need nothing else on the wire.
/// [`CUSTOM`](self::border_color::CUSTOM) (ABI 0.33) says "read [`TextureDescWire::border_color`]
/// instead", which is what makes `VK_EXT_custom_border_color` honest.
pub mod border_color {
    /// `(0,0,0,0)` — GL's default border, `VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK`. Value `0`, so a
    /// zero-filled sampler word means what it always meant.
    pub const TRANSPARENT_BLACK: u32 = 0;
    /// `(0,0,0,1)` — `VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK`.
    pub const OPAQUE_BLACK: u32 = 1;
    /// `(1,1,1,1)` — `VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE`.
    pub const OPAQUE_WHITE: u32 = 2;
    /// The colour is in [`TextureDescWire::border_color`] (ABI 0.33). A host below 0.33 never sees
    /// this value: the guest only emits it when the negotiated minor allows it, and falls back to the
    /// nearest preset otherwise.
    pub const CUSTOM: u32 = 3;
}

/// Component swizzle for a sampled texture ([`TextureDescWire::swizzle`], ABI 0.20) — the guest's
/// `VkImageViewCreateInfo::components`, packed one byte per channel:
/// `r | g << 8 | b << 16 | a << 24`.
///
/// Each byte is a `VkComponentSwizzle` value **directly** (the same discipline
/// [`cull_mode`] uses for `VkCullModeFlagBits` and [`raster_flags`]' blend sub-fields use for
/// `VkBlendFactor`), which is what makes `0` — `VK_COMPONENT_SWIZZLE_IDENTITY` on all four channels —
/// the correct no-op default with no flag bit to carry it.
pub mod tex_swizzle {
    /// `VK_COMPONENT_SWIZZLE_IDENTITY` — this channel reads its own component.
    pub const IDENTITY: u32 = 0;
    /// `VK_COMPONENT_SWIZZLE_ZERO` — this channel reads a constant `0`.
    pub const ZERO: u32 = 1;
    /// `VK_COMPONENT_SWIZZLE_ONE` — this channel reads a constant `1` (what `zink_clamp_void_swizzle`
    /// forces on the alpha of an alpha-less texture).
    pub const ONE: u32 = 2;
    pub const R: u32 = 3;
    pub const G: u32 = 4;
    pub const B: u32 = 5;
    pub const A: u32 = 6;
    /// Largest legal channel code; anything above it is a malformed wire (the host fails closed).
    pub const MAX: u32 = A;

    pub const R_SHIFT: u32 = 0;
    pub const G_SHIFT: u32 = 8;
    pub const B_SHIFT: u32 = 16;
    pub const A_SHIFT: u32 = 24;
    /// One channel's byte.
    pub const CHANNEL_MASK: u32 = 0xff;

    /// Pack four channel codes into the wire word.
    pub const fn pack(r: u32, g: u32, b: u32, a: u32) -> u32 {
        ((r & CHANNEL_MASK) << R_SHIFT)
            | ((g & CHANNEL_MASK) << G_SHIFT)
            | ((b & CHANNEL_MASK) << B_SHIFT)
            | ((a & CHANNEL_MASK) << A_SHIFT)
    }
    /// One channel out of a packed word (`shift` is one of the `*_SHIFT` constants).
    pub const fn channel(word: u32, shift: u32) -> u32 {
        (word >> shift) & CHANNEL_MASK
    }
    /// `true` when every channel is in range — the host rejects a texdesc that fails this rather than
    /// guessing at an unknown code.
    pub const fn is_valid(word: u32) -> bool {
        channel(word, R_SHIFT) <= MAX
            && channel(word, G_SHIFT) <= MAX
            && channel(word, B_SHIFT) <= MAX
            && channel(word, A_SHIFT) <= MAX
    }
    /// `true` when the word is a no-op: the all-zero (all-IDENTITY) encoding the guest normalizes to,
    /// or the explicit component-identity `(R, G, B, A)` a peer that doesn't normalize would send.
    pub const fn is_identity(word: u32) -> bool {
        word == IDENTITY || word == pack(R, G, B, A)
    }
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
    /// `VK_FORMAT_R16_UNORM` (GL `R16`) — **2** bytes/pixel. ABI 0.21.
    ///
    /// The three 16-bit-per-channel UNORM formats below are the ones `GL_EXT_texture_norm16` is made of.
    /// Advertising none of them meant zink never exposed the extension, and Cogl — which asks for
    /// `COGL_PIXEL_FORMAT_RGBA_16161616` in its `offscreen-texture-formats` conformance case — fell
    /// through `cogl_driver_gles2_pixel_format_to_gl`'s switch into its `g_assert_not_reached()`
    /// ("code should not be reached") and aborted the whole test binary.
    pub const R16_UNORM: u32 = 16;
    /// `VK_FORMAT_R16G16_UNORM` (GL `RG16`) — **4** bytes/pixel. ABI 0.21.
    pub const R16G16_UNORM: u32 = 17;
    /// `VK_FORMAT_R16G16B16A16_UNORM` (GL `RGBA16`) — **8** bytes/pixel. ABI 0.21. This is the one
    /// Cogl names `RGBA_16161616`.
    pub const R16G16B16A16_UNORM: u32 = 18;

    /// `VK_FORMAT_R32G32B32A32_UINT` (GL `RGBA32UI`) — **16** bytes/pixel. ABI 0.25.
    ///
    /// This tag and its `SINT` sibling exist for exactly one reason: `extensions->EXT_texture_integer`
    /// is a conjunct of Mesa's desktop-GL `ver_3_0` gate (`main/version.c:287`), and st enables it only
    /// when BOTH `R32G32B32A32_UINT` and `R32G32B32A32_SINT` are supported as `PIPE_BIND_RENDER_TARGET |
    /// PIPE_BIND_SAMPLER_VIEW` (`st_extensions.c:787` in `rendertarget_mapping`, applied at `:1175`).
    /// So both must be renderable, not merely sampleable — which is why they are wire render-target
    /// formats and not just texture formats.
    ///
    /// **PURE-INTEGER TARGETS ARE NOT JUST "ANOTHER 16-BYTE FORMAT."** Two host-side rules follow from
    /// the format being integer rather than normalized, and both are hard requirements, not polish:
    ///   1. The clear value lives in the `uint32`/`int32` arm of `VkClearColorValue`, never `float32`.
    ///      Writing the float arm for an integer attachment is undefined behaviour in Vulkan — not a
    ///      wrong colour, an invalid command. The host converts [`VulkanWorkload::bg`](crate::wire::VulkanWorkload::bg) accordingly.
    ///   2. Blending must be OFF. There is no integer blending in Vulkan or GL, and a pipeline that
    ///      enables it on an integer attachment fails validation. The ICD reports neither
    ///      `COLOR_ATTACHMENT_BLEND_BIT` nor `SAMPLED_IMAGE_FILTER_LINEAR_BIT` for these, so zink will
    ///      not ask — but the host forces both off from the format anyway rather than trusting the wire.
    pub const R32G32B32A32_UINT: u32 = 19;
    /// `VK_FORMAT_R32G32B32A32_SINT` (GL `RGBA32I`) — **16** bytes/pixel. ABI 0.25. See
    /// [`R32G32B32A32_UINT`] for the integer-target rules; the only difference is the signed clear arm.
    pub const R32G32B32A32_SINT: u32 = 20;

    /// `VK_FORMAT_BC4_UNORM_BLOCK` (GL `COMPRESSED_RED_RGTC1`) — **block-compressed**, 8 B per 4x4
    /// block. ABI 0.25.
    ///
    /// Tags 21-24 are the four formats `ARB_texture_compression_rgtc` is made of, the second of the
    /// three conjuncts that pinned desktop GL at 2.1 (`main/version.c:281`). st needs ALL FOUR
    /// (`st_extensions.c:843`) and only as `PIPE_BIND_SAMPLER_VIEW` (`:1185`) — never render targets.
    ///
    /// **THESE ARE THE FIRST WIRE FORMATS WITHOUT A BYTES-PER-PIXEL**, and that is the whole hazard.
    /// [`bytes_per_pixel`] returns `0` for them ON PURPOSE so that every existing caller — all of which
    /// size a copy as `w * h * bytes_per_pixel(tag)` — fails closed instead of carving a region that is
    /// 8x too small. A compressed image occupies `ceil(w/4) * ceil(h/4) * block_bytes(tag)`; use
    /// [`image_bytes`], which is correct for compressed AND uncompressed tags alike and is the only
    /// sizing helper new code should reach for.
    pub const BC4_UNORM: u32 = 21;
    /// `VK_FORMAT_BC4_SNORM_BLOCK` (GL `COMPRESSED_SIGNED_RED_RGTC1`) — 8 B per 4x4 block. ABI 0.25.
    pub const BC4_SNORM: u32 = 22;
    /// `VK_FORMAT_BC5_UNORM_BLOCK` (GL `COMPRESSED_RG_RGTC2`) — 16 B per 4x4 block. ABI 0.25.
    pub const BC5_UNORM: u32 = 23;
    /// `VK_FORMAT_BC5_SNORM_BLOCK` (GL `COMPRESSED_SIGNED_RG_RGTC2`) — 16 B per 4x4 block. ABI 0.25.
    pub const BC5_SNORM: u32 = 24;

    /// `true` for a block-compressed tag (the RGTC/BC family, tags 21-24), for which
    /// [`bytes_per_pixel`] is meaningless and returns `0`. Use [`image_bytes`] to size these.
    pub const fn is_block_compressed(tag: u32) -> bool {
        matches!(tag, BC4_UNORM | BC4_SNORM | BC5_UNORM | BC5_SNORM)
    }

    /// Bytes per compressed block; `0` for every non-block format. BC4/RGTC1 is one channel at 8 B per
    /// 4x4 block, BC5/RGTC2 is two channels at 16 B — the standard S3TC-family block sizes the A5000
    /// decodes in its texture unit.
    pub const fn block_bytes(tag: u32) -> u32 {
        match tag {
            BC4_UNORM | BC4_SNORM => 8,
            BC5_UNORM | BC5_SNORM => 16,
            _ => 0,
        }
    }

    /// Block edge in texels (4 for every BC format, 1 for uncompressed).
    pub const fn block_extent(tag: u32) -> u32 {
        if is_block_compressed(tag) {
            4
        } else {
            1
        }
    }

    /// **The one correct size for a `width` x `height` image in `tag`**, for compressed and
    /// uncompressed tags alike; `0` ⇒ unknown tag (fail closed, never guess).
    ///
    /// Uncompressed reduces to the familiar `w * h * bytes_per_pixel`. Compressed rounds UP to whole
    /// 4x4 blocks — `ceil(w/4) * ceil(h/4) * block_bytes` — which matters for any non-multiple-of-4
    /// extent: a 6x6 BC4 image is 2x2 blocks = 32 B, not 18. Returns a `u64` because a 16 B/px
    /// RGBA32 target at 16384x16384 overflows `u32`.
    pub const fn image_bytes(tag: u32, width: u32, height: u32) -> u64 {
        let (rows, row_bytes) = if is_block_compressed(tag) {
            (
                (height as u64).div_ceil(4),
                (width as u64).div_ceil(4) * block_bytes(tag) as u64,
            )
        } else {
            (
                height as u64,
                width as u64 * bytes_per_pixel(tag) as u64,
            )
        };
        // Both dimensions are guest-controlled u32s. Their product can still exceed u64 for the
        // 16-byte formats (and for a maximal BC5 extent), so ordinary multiplication would panic in
        // checked builds and wrap into a plausible short allocation in release builds. Zero is already
        // this module's fail-closed spelling for an unknown/unrepresentable image.
        match row_bytes.checked_mul(rows) {
            Some(bytes) => bytes,
            None => 0,
        }
    }

    /// The pitch of ONE tightly-packed row in BYTES — `width * bytes_per_pixel` for an uncompressed
    /// tag, `ceil(width/4) * block_bytes` for a compressed one; `0` ⇒ unknown tag. This is what a
    /// [`TextureDescWire::row_pitch`](super::TextureDescWire::row_pitch) of `0` means. ABI 0.27.
    /// Returned as `u64` because `width` is fully guest-controlled and this feeds the validation that
    /// decides whether an upload is in bounds. In `u32` the multiply wraps — a 16-bpp format at
    /// `width = 0x1000_0000` yields `0`, which makes `row_pitch_is_valid` accept ANY declared pitch,
    /// including one far smaller than a real row. Sizes derived from a guest extent are computed in
    /// `u64` throughout, the way [`image_bytes`] already does; the caller rejects what does not fit.
    pub const fn packed_row_pitch(tag: u32, width: u32) -> u64 {
        if is_block_compressed(tag) {
            (width.div_ceil(4) as u64) * (block_bytes(tag) as u64)
        } else {
            (width as u64) * (bytes_per_pixel(tag) as u64)
        }
    }

    /// How many ROWS of storage a `height`-texel image occupies: `height` uncompressed,
    /// `ceil(height/4)` rows of blocks compressed. ABI 0.27.
    pub const fn row_count(tag: u32, height: u32) -> u32 {
        if is_block_compressed(tag) {
            height.div_ceil(4)
        } else {
            height
        }
    }

    /// `true` if `row_pitch` is a pitch this format can actually be read at: either `0` (tightly
    /// packed, the pre-0.27 meaning) or at least the packed pitch AND a whole multiple of the format's
    /// block byte size. ABI 0.27.
    ///
    /// The multiple-of-block rule is not pedantry — `VkBufferImageCopy::bufferRowLength` is expressed
    /// in TEXELS, so a pitch that is not a whole number of texels simply cannot be handed to Vulkan.
    /// Rejecting it is the only honest option; guessing would stride the upload wrong and produce a
    /// sheared image that looks like a driver bug anywhere but here.
    pub const fn row_pitch_is_valid(tag: u32, width: u32, row_pitch: u32) -> bool {
        if row_pitch == 0 {
            return true;
        }
        let unit = if is_block_compressed(tag) {
            block_bytes(tag)
        } else {
            bytes_per_pixel(tag)
        };
        // Compared in u64: the packed pitch is computed there because a guest extent can overflow a
        // u32, and a wrapped comparison would pass a pitch that cannot hold one row.
        unit != 0
            && row_pitch.is_multiple_of(unit)
            && (row_pitch as u64) >= packed_row_pitch(tag, width)
    }

    /// **The one correct size for an image stored at an explicit `row_pitch`** — `0` ⇒ tightly packed,
    /// i.e. exactly [`image_bytes`]. ABI 0.27.
    ///
    /// A padded image occupies `row_pitch * row_count`, which is strictly MORE than [`image_bytes`];
    /// sizing a padded texture with the packed helper under-reads by the padding of every row but the
    /// last, so the two must never be mixed. Callers that size a region to read from guest memory want
    /// this one.
    pub const fn image_bytes_pitched(tag: u32, width: u32, height: u32, row_pitch: u32) -> u64 {
        if row_pitch == 0 {
            image_bytes(tag, width, height)
        } else if packed_row_pitch(tag, width) == 0 {
            0 // unknown tag — fail closed, exactly as `image_bytes` does
        } else {
            row_pitch as u64 * row_count(tag, height) as u64
        }
    }

    /// `true` for a PURE-INTEGER colour tag (19/20). The host must clear these through the
    /// `uint32`/`int32` arm of `VkClearColorValue` and must disable blending on them; see
    /// [`R32G32B32A32_UINT`].
    pub const fn is_integer(tag: u32) -> bool {
        matches!(tag, R32G32B32A32_UINT | R32G32B32A32_SINT)
    }

    /// `true` when `tag` is valid as a render-target colour attachment.
    ///
    /// The wire table is shared with sampled textures, so a non-zero [`bytes_per_pixel`] is not enough:
    /// `E5B9G9R9_UFLOAT` and `R8G8B8A8_SNORM` are sampled-only, while BC4/BC5 are block-compressed and
    /// sampled-only. Keep this predicate at the ABI boundary so every host decoder applies the same
    /// capability distinction instead of inferring renderability from storage size.
    pub const fn is_color_target(tag: u32) -> bool {
        tag <= R32G32B32A32_SINT && !matches!(tag, E5B9G9R9_UFLOAT | R8G8B8A8_SNORM)
    }

    /// Bytes per pixel for a `tex_format` tag; `0` ⇒ **unknown** (callers fail-closed on it rather than
    /// mis-sizing the pixel copy). Keep in sync with the host's `map_tex_format` in infinigpu-replay.
    ///
    /// This is the single sizing authority for BOTH the inline texture-pixel region (the device decode
    /// checks `data_len == w*h*bytes_per_pixel`) and the render-target write-back (`w*h*bytes_per_pixel`
    /// bytes DMA'd to `scanout_addr`), so a tag whose entry here disagrees with the `VkFormat`
    /// `map_tex_format` picks corrupts memory in both directions. The 0.21 16-bit UNORM trio is
    /// 2/4/8 B — deliberately spelled out next to the same-width float formats it is easy to confuse
    /// with (`R16_SFLOAT` 2, `R16G16_SFLOAT` 4, `R16G16B16A16_SFLOAT` 8).
    /// Since ABI 0.25 this deliberately returns `0` for the block-compressed tags 21-24 as well as for
    /// an unknown one: they have no bytes-per-PIXEL, and every caller of this helper sizes a copy as
    /// `w * h * bytes_per_pixel(tag)`, which for a BC image would be 8-16x too large. Failing closed
    /// there is the point — [`image_bytes`] is the sizing helper that handles both families.
    pub const fn bytes_per_pixel(tag: u32) -> u32 {
        match tag {
            RGBA8_UNORM | R8G8B8A8_SRGB | R32_SFLOAT | R16G16_SFLOAT | B10G11R11_UFLOAT
            | A2B10G10R10_UNORM | E5B9G9R9_UFLOAT | R8G8B8A8_SNORM | B8G8R8A8_UNORM
            | B8G8R8A8_SRGB | R16G16_UNORM => 4,
            R8_UNORM => 1,
            R8G8_UNORM | R16_SFLOAT | R16_UNORM => 2,
            R16G16B16A16_SFLOAT | R32G32_SFLOAT | R16G16B16A16_UNORM => 8,
            R32G32B32A32_SFLOAT | R32G32B32A32_UINT | R32G32B32A32_SINT => 16,
            _ => 0,
        }
    }
}

/// Input-assembly bits ([`ForwardedCmdListTail::input_flags`], ABI 0.30).
pub mod input_flags {
    /// **Primitive restart** — the index equal to the index type's maximum (`0xFFFF` for `UINT16`,
    /// `0xFFFF_FFFF` for `UINT32`) ends the current strip or fan and starts a new one, rather than
    /// naming a vertex. Clear ⇒ disabled, which is what every payload before 0.30 meant.
    ///
    /// **It was not benign to omit.** The guest's `vkCmdSetPrimitiveRestartEnable` was an empty body
    /// and the state appeared nowhere on the wire, so the host always replayed with restart off — but
    /// the damage landed before that. `infinigpu_draw_stream_span` counts every index as a real vertex
    /// reference, so a single sentinel made `need` 65536 (or 4294967296), which blew the
    /// bound-buffer check and refused THE WHOLE SUBMIT with `VK_ERROR_UNKNOWN`. Not a wrong picture —
    /// no picture. `glPrimitiveRestartIndex` is core in OpenGL 3.1, which is this stack's target, and
    /// strips with restart are how any mesh with disjoint pieces is drawn in one call.
    ///
    /// Only the FIXED index is expressible: Vulkan restarts on the type's maximum and nothing else,
    /// while GL lets the app choose one. zink already resolves that mismatch on its side (it rewrites
    /// the index buffer when the app's restart index is not the maximum), so the wire needs one bit.
    pub const PRIMITIVE_RESTART: u32 = 1 << 0;

    /// Every bit this ABI revision defines. A decoder rejects a word carrying anything else, the same
    /// fail-closed rule `polygon_mode` and the texture swizzle follow: a bit we do not know is an
    /// encoder describing state we cannot honour, and assembling primitives the old way anyway is
    /// exactly the quiet wrongness this codebase refuses to ship.
    pub const KNOWN: u32 = PRIMITIVE_RESTART;
}

/// Sampler configuration bits ([`TextureDescWire::sampler_flags`]).
pub mod sampler_flags {
    /// Linear **magnification** filtering; clear ⇒ nearest. Before ABI 0.29 this bit described BOTH
    /// filters — the guest captured `magFilter` alone and the host set `minFilter` from it too. See
    /// [`FILTER_MIN`].
    pub const LINEAR: u32 = 1 << 0;
    /// Repeat/wrap addressing **on the U (s) axis**; clear ⇒ clamp-to-edge. Before ABI 0.21 this bit
    /// (and [`CLAMP_TO_BORDER`]) described the WHOLE sampler — the guest captured only `addressModeU`
    /// and the host applied that one mode to U, V and W. See [`WRAP_V`].
    pub const REPEAT: u32 = 1 << 1;
    /// Clamp-to-border addressing (ABI 0.15) — takes precedence over [`REPEAT`]: samples outside `[0,1)`
    /// return the border colour in [`BORDER_SHIFT`] instead of the edge texel. `VK_SAMPLER_ADDRESS_MODE_`
    /// `CLAMP_TO_BORDER` (GL `CLAMP_TO_BORDER`) used to silently degrade to clamp-to-edge, so a shadow
    /// map / decal atlas that relies on a border colour bled the edge texel across the whole margin.
    pub const CLAMP_TO_BORDER: u32 = 1 << 2;
    /// 2-bit border-colour preset (bits 3–4), meaningful only with [`CLAMP_TO_BORDER`]. Three standard
    /// `VkBorderColor` FLOAT presets plus, since ABI 0.33,
    /// [`CUSTOM`](crate::wire::border_color::CUSTOM) — see [`border_color`](crate::wire::border_color)
    /// for the values, which the aliases below re-export unchanged.
    pub const BORDER_SHIFT: u32 = 3;
    pub const BORDER_MASK: u32 = 0x3;
    /// (0,0,0,0) — GL's default border, `VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK`.
    pub const BORDER_TRANSPARENT_BLACK: u32 = crate::wire::border_color::TRANSPARENT_BLACK;
    /// (0,0,0,1) — `VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK`.
    pub const BORDER_OPAQUE_BLACK: u32 = crate::wire::border_color::OPAQUE_BLACK;
    /// (1,1,1,1) — `VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE`.
    pub const BORDER_OPAQUE_WHITE: u32 = crate::wire::border_color::OPAQUE_WHITE;
    /// The colour is in [`TextureDescWire::border_color`](crate::wire::TextureDescWire::border_color)
    /// (ABI 0.33) rather than one of the presets.
    pub const BORDER_CUSTOM: u32 = crate::wire::border_color::CUSTOM;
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
    /// **ABI 0.19 — bind by identity, not by position.** When set, [`super::TextureDescWire::set`] and
    /// [`super::TextureDescWire::binding`] carry the `(set, binding)` the GUEST bound this texture at,
    /// and the host routes it to the reflected sampler declared at that exact `(set, binding)` instead
    /// of to the `i`-th declared sampler.
    ///
    /// The bit exists because `set == 0, binding == 0` is a perfectly legal identity, so a zero pair
    /// cannot mean "absent" the way a zero [`super::tex_format`] tag can mean RGBA8. Clear ⇒ both words
    /// are ignored and the host keeps the pre-0.19 positional pairing verbatim — the only ignore-safe
    /// reading, and the one an encoder that zero-fills its texdescs gets for free. Bit 6 (bits 0–5 are
    /// taken by `LINEAR`/`REPEAT`/`CLAMP_TO_BORDER`/`BORDER` hi+lo/`PIXELS_BY_RESID`).
    ///
    /// What it fixes: positional routing silently mis-bound every texture after the first one the
    /// pipeline did not sample. On the GNOME desktop that painted the wallpaper quad with a 48×48
    /// icon stretched to 1920×1080 (item-6). Gate on `negotiated_minor >= 19` — but note the struct
    /// grew 20 → 28 B in the same step, so 0.19 is not wire-compatible with an older peer anyway.
    pub const DESC_IDENTITY: u32 = 1 << 6;

    /// **ABI 0.21 — the V (t) axis has its own wrap mode.** When set, [`REPEAT_V`] and
    /// [`CLAMP_TO_BORDER_V`] describe `addressModeV` independently of [`REPEAT`]/[`CLAMP_TO_BORDER`],
    /// which then describe only `addressModeU`. Clear ⇒ V MIRRORS U, which is exactly what every
    /// pre-0.21 payload meant (the guest captured `addressModeU` alone and the host set all three axes
    /// from it), so a texdesc that does not set this bit renders byte-identically to before.
    ///
    /// **This bit is not optional decoration.** `TextureDescWire` did NOT change size in 0.21, so —
    /// unlike `set`/`binding` (0.19) or `swizzle` (0.20) — an older texdesc is byte-compatible and is
    /// not caught by the struct-size gate. And both V spellings are legal values: "no V bits" is
    /// clamp-to-edge, which is a real mode a real sampler uses. A bare pair of V bits therefore cannot
    /// distinguish "V clamps to edge" from "this encoder never heard of per-axis wrap", and reading a
    /// pre-0.21 `REPEAT`-only texdesc as (repeat_s, clamp_t) would silently change every wrapped
    /// texture. The marker removes the ambiguity outright.
    ///
    /// What it fixes: `wrap-modes` in Cogl's conformance suite builds samplers whose axes differ —
    /// `(GL_REPEAT, GL_CLAMP_TO_EDGE)` and its mirror — and with one shared bit the T axis wrongly
    /// repeated. Bit 7 (bits 0–6 are `LINEAR`/`REPEAT`/`CLAMP_TO_BORDER`/`BORDER` hi+lo/
    /// `PIXELS_BY_RESID`/`DESC_IDENTITY`).
    pub const WRAP_V: u32 = 1 << 7;
    /// Repeat/wrap addressing on the V (t) axis (ABI 0.21). Meaningful only with [`WRAP_V`].
    pub const REPEAT_V: u32 = 1 << 8;
    /// Clamp-to-border addressing on the V (t) axis (ABI 0.21) — takes precedence over [`REPEAT_V`],
    /// exactly as [`CLAMP_TO_BORDER`] does over [`REPEAT`]. Meaningful only with [`WRAP_V`]. The border
    /// COLOUR is not per-axis: Vulkan has one `borderColor` per sampler, so [`border`] still serves both.
    pub const CLAMP_TO_BORDER_V: u32 = 1 << 9;

    /// Pack the V axis's own wrap mode (always marks it [`WRAP_V`], so "V clamps to edge" survives the
    /// round trip as itself rather than decaying to "V mirrors U").
    pub const fn pack_wrap_v(repeat: bool, clamp_to_border: bool) -> u32 {
        WRAP_V
            | if repeat { REPEAT_V } else { 0 }
            | if clamp_to_border {
                CLAMP_TO_BORDER_V
            } else {
                0
            }
    }
    /// The V axis's `(repeat, clamp_to_border)` a host should apply: its own bits when [`WRAP_V`],
    /// else U's (the pre-0.21 one-mode-for-every-axis behaviour).
    pub const fn wrap_v(flags: u32) -> (bool, bool) {
        if flags & WRAP_V != 0 {
            (flags & REPEAT_V != 0, flags & CLAMP_TO_BORDER_V != 0)
        } else {
            (flags & REPEAT != 0, flags & CLAMP_TO_BORDER != 0)
        }
    }

    /// **ABI 0.29 — minification has its own filter.** When set, [`LINEAR_MIN`] describes `minFilter`
    /// independently of [`LINEAR`], which then describes only `magFilter`. Clear ⇒ MIN MIRRORS MAG,
    /// which is what every pre-0.29 payload meant (the guest captured `magFilter` alone and the host
    /// set both filters from it), so a texdesc without this bit renders byte-identically to before.
    ///
    /// The marker is load-bearing for the same reason [`WRAP_V`]'s is: `TextureDescWire` did not change
    /// size in 0.29, so an older texdesc is byte-compatible and no struct-size gate catches it, and
    /// "no [`LINEAR_MIN`] bit" is a legal value meaning nearest-minification. A bare [`LINEAR_MIN`]
    /// could not tell "min is nearest" from "this encoder never heard of a separate min filter", and
    /// reading a pre-0.29 `LINEAR` texdesc as (linear mag, nearest min) would silently make every
    /// smoothly-minified texture alias.
    ///
    /// What it fixes: `GL_TEXTURE_MIN_FILTER` and `GL_TEXTURE_MAG_FILTER` are independent in GL, and
    /// `(LINEAR min, NEAREST mag)` — the ordinary choice for a downscaled image — was replayed with the
    /// mag filter on both axes. That is aliasing on every minified texture, which reads as a texture
    /// that "looks slightly wrong" rather than as a failure. Bit 10 (bits 0–9 are
    /// `LINEAR`/`REPEAT`/`CLAMP_TO_BORDER`/`BORDER` hi+lo/`PIXELS_BY_RESID`/`DESC_IDENTITY`/
    /// `WRAP_V`/`REPEAT_V`/`CLAMP_TO_BORDER_V`).
    ///
    /// `mipmapMode` is deliberately NOT carried: this driver backs level 0 only (`mipLevels == 1` on
    /// every image it creates), so no sampler here ever selects between levels.
    pub const FILTER_MIN: u32 = 1 << 10;
    /// Linear minification (ABI 0.29); clear ⇒ nearest. Meaningful only with [`FILTER_MIN`].
    pub const LINEAR_MIN: u32 = 1 << 11;

    /// Pack the min filter (always marks it [`FILTER_MIN`], so "min is nearest" survives the round trip
    /// as itself rather than decaying to "min mirrors mag").
    pub const fn pack_filter_min(linear: bool) -> u32 {
        FILTER_MIN | if linear { LINEAR_MIN } else { 0 }
    }
    /// The minification filter a host should apply: its own bit when [`FILTER_MIN`], else [`LINEAR`]
    /// (the pre-0.29 one-filter-for-both behaviour).
    pub const fn linear_min(flags: u32) -> bool {
        if flags & FILTER_MIN != 0 {
            flags & LINEAR_MIN != 0
        } else {
            flags & LINEAR != 0
        }
    }

    /// Largest descriptor set accepted by host shader reflection. Keeping the wire identity within
    /// the same range prevents a texture from naming a set the replay path can never allocate.
    pub const MAX_DESCRIPTOR_SET: u32 = 32;
    /// Largest descriptor binding accepted from a forwarded texture identity. This matches the
    /// existing host binding policy while leaving far more space than real zink/DXVK layouts use.
    pub const MAX_DESCRIPTOR_BINDING: u32 = 65_535;
    /// Largest descriptor-array element accepted by reflection (`MAX_DESCRIPTOR_COUNT == 4096`).
    pub const MAX_DESCRIPTOR_ELEMENT: u32 = 4_095;

    /// Every sampler bit this ABI revision defines.
    pub const KNOWN: u32 = LINEAR
        | REPEAT
        | CLAMP_TO_BORDER
        | (BORDER_MASK << BORDER_SHIFT)
        | PIXELS_BY_RESID
        | DESC_IDENTITY
        | WRAP_V
        | REPEAT_V
        | CLAMP_TO_BORDER_V
        | FILTER_MIN
        | LINEAR_MIN;

    /// Whether a sampler word has no reserved bits and every conditional value has its marker.
    ///
    /// Bare V-axis or min-filter value bits are not backwards-compatible: without their marker an
    /// older encoding means "mirror U/mag", so accepting them would silently reinterpret state.
    pub const fn is_valid(flags: u32) -> bool {
        flags & !KNOWN == 0
            && (flags & WRAP_V != 0 || flags & (REPEAT_V | CLAMP_TO_BORDER_V) == 0)
            && (flags & FILTER_MIN != 0 || flags & LINEAR_MIN == 0)
            && (flags & (CLAMP_TO_BORDER | CLAMP_TO_BORDER_V) != 0
                || flags & (BORDER_MASK << BORDER_SHIFT) == 0)
    }
}

/// One vertex attribute in a [`ForwardedCmdListTail`] (follows the tail). Describes one input the
/// vertex shader reads — from the PER-VERTEX stream (binding 0, stride
/// [`ForwardedCmdListTail::vertex_stride`]) or, since ABI 0.23, from the PER-INSTANCE stream
/// (binding 1, stride [`ForwardedCmdListTail::instance_stride`]) when
/// [`attr_flags::PER_INSTANCE`] is set. 16 bytes, 4-aligned (0.23 appended [`flags`](Self::flags)).
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct VertexAttrWire {
    /// `layout(location = N)` in the vertex shader.
    pub location: u32,
    /// [`vk_vformat`].
    pub format: u32,
    /// Byte offset of this attribute within one **element of its stream** — one vertex for a
    /// per-vertex attribute, one instance for a [`attr_flags::PER_INSTANCE`] one.
    pub offset: u32,
    /// [`attr_flags`] (ABI 0.23). `0` ⇒ a per-vertex attribute in binding 0, which is what EVERY
    /// attribute on this wire meant before the field existed, so a zero-filled attr is unchanged.
    pub flags: u32,
}

/// Bit layout of [`VertexAttrWire::flags`] (ABI 0.23) — which vertex-input STREAM the attribute is
/// fetched from. One bit today; the remaining 31 are headroom (a per-attribute instance divisor is
/// the obvious next one — `VK_EXT_vertex_attribute_divisor` with a divisor ≠ 1, which the guest
/// currently collapses by packing one element per instance).
pub mod attr_flags {
    /// This attribute is fetched at `VK_VERTEX_INPUT_RATE_INSTANCE` from the instance stream
    /// (binding 1, stride [`super::ForwardedCmdListTail::instance_stride`]) — one element per
    /// INSTANCE, indexed by `firstInstance + instance`, not per vertex.
    ///
    /// **Why a flag and not a sentinel.** The rate is a genuine two-valued property of the binding
    /// the guest captured (`VkVertexInputBindingDescription::inputRate`) and nothing else on the wire
    /// implies it: an attribute's `offset` may legally be 0 in either stream, and both streams may
    /// legally be present at once. Absence of the bit is not a guess — it is the ONLY thing this
    /// wire could express before 0.23 (one binding, implicitly `VK_VERTEX_INPUT_RATE_VERTEX`), so
    /// clear ⇒ per-vertex reproduces every pre-0.23 payload exactly. That is the same argument that
    /// let 0.20's swizzle skip a marker (`VK_COMPONENT_SWIZZLE_IDENTITY == 0` is the genuine no-op)
    /// and NOT the 0.21/0.22 situation, where the zero encoding was a legal value whose meaning
    /// differed from the historical default.
    pub const PER_INSTANCE: u32 = 1 << 0;

    /// Every flag bit defined by this ABI version. A decoder must reject any other bit before
    /// [`per_instance`] masks the word, or a future stream/divisor encoding would silently become a
    /// per-vertex attribute on an older host.
    pub const KNOWN: u32 = PER_INSTANCE;

    /// Which stream an attribute reads from: `true` ⇒ the per-instance stream (binding 1), `false` ⇒
    /// the per-vertex stream (binding 0) — the pre-0.23 reading of every attribute.
    pub const fn per_instance(flags: u32) -> bool {
        flags & PER_INSTANCE != 0
    }
}

/// Bit layout of [`DrawCmdWire::draw_flags`] (ABI 0.22) — which of the per-draw state that follows is
/// authoritative. One bit today; the remaining 31 are headroom for the per-draw state still missing
/// from the wire (depth bias, per-draw stencil reference).
pub mod draw_flags {
    /// [`DrawCmdWire::vp_min_depth`](crate::wire::DrawCmdWire::vp_min_depth) / [`vp_max_depth`](crate::wire::DrawCmdWire::vp_max_depth) are authoritative.
    /// Clear ⇒ they are absent and the host uses `(0.0, 1.0)` — the Vulkan/GL default and the value
    /// every host `vk::Viewport` hardcoded before this field existed.
    ///
    /// **Why a marker rather than a sentinel.** `(0.0, 1.0)` is the LEGAL default `glDepthRange`, so —
    /// exactly as with [`blend_flags::CONSTANTS_SET`](crate::wire::blend_flags::CONSTANTS_SET) — absence must not be inferred from a legal
    /// value. It deliberately does NOT hang off `vp_w == 0` either: that sentinel already means "no
    /// viewport rect, fall back to the full render target", which is an independent fact from "this
    /// draw carries a depth range", and a full-frame viewport with a custom depth range is perfectly
    /// well-formed. Conflating the two would read as a bug the next time someone touches it.
    pub const DEPTH_RANGE_SET: u32 = 1 << 0;

    /// **This draw's VERTEX COUNT comes from a transform-feedback counter** (ABI 0.34), not from
    /// [`DrawCmdWire::count`], and its parameters are in the submit's [`XfbIndirectDrawWire`] record
    /// naming this draw's index. It is `vkCmdDrawIndirectByteCountEXT` / `glDrawTransformFeedback`.
    ///
    /// Clear ⇒ `count` is authoritative, which is every draw before 0.34 and every ordinary draw
    /// after it. A host that finds the bit set with no matching record MUST refuse the submit rather
    /// than fall back to `count` — the guest's `count` is meaningless for such a draw, so falling
    /// back would draw an arbitrary number of vertices and call it success.
    pub const INDIRECT_BYTE_COUNT: u32 = 1 << 1;

    /// Every bit this build understands. A host rejects a payload carrying anything outside it.
    pub const KNOWN: u32 = DEPTH_RANGE_SET | INDIRECT_BYTE_COUNT;

    /// The `(min, max)` depth range a host should apply: the packed pair when [`DEPTH_RANGE_SET`],
    /// else the pre-0.22 `(0.0, 1.0)`.
    pub const fn depth_range(flags: u32, min: f32, max: f32) -> (f32, f32) {
        if flags & DEPTH_RANGE_SET != 0 {
            (min, max)
        } else {
            (0.0, 1.0)
        }
    }
}

/// One draw command in a [`ForwardedCmdListTail`] (follows the attribute array). Mirrors a guest
/// `vkCmdDraw`/`vkCmdDrawIndexed`. Whether it is indexed is decided list-wide by
/// `index_data_len != 0` (a single index buffer serves the list — the common "one mesh, many draws"
/// shape). 64 bytes, 4-aligned (ABI 0.17 appended the scissor, taking it 32 → 48; 0.22 the depth range +
/// its marker, 48 → 60; 0.23 `first_instance`, 60 → 64).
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
    /// Viewport **minDepth** (ABI 0.22) — the near end of `glDepthRange` /
    /// `VkViewport::minDepth`. Meaningful only with [`draw_flags::DEPTH_RANGE_SET`].
    pub vp_min_depth: f32,
    /// Viewport **maxDepth** (ABI 0.22) — the far end. Meaningful only with
    /// [`draw_flags::DEPTH_RANGE_SET`].
    ///
    /// **What this fixes.** The depth range was dropped at ALL THREE layers: the guest ICD's
    /// `vkCmdSetViewport` kept only `x/y/w/h`, the wire had no field, and every `vk::Viewport` the host
    /// built hardcoded `min_depth: 0.0, max_depth: 1.0`. It remaps NDC z into the depth buffer
    /// (`z_window = minDepth + z_ndc * (maxDepth - minDepth)`), so dropping it silently changes which
    /// fragments win the depth test whenever an app uses a non-default range.
    ///
    /// Cogl's `depth-test` conformance case is exactly that, and it isolates the field by elimination:
    /// seven of its eight sub-cases pass, `(3,0)` already exercises `GREATER`, and the only remaining
    /// variable in the failing one is that its two rectangles use `glDepthRange(0.5, 1)` and
    /// `glDepthRange(0, 0.5)` — the near-by-depth rectangle is made the far one by range alone.
    ///
    /// It rides in `DrawCmdWire`, not the tail, for the same reason the 0.17 scissor does: viewport
    /// state is PER DRAW and is deliberately excluded from the guest's `infinigpu_state_differs`, so a
    /// `vkCmdSetViewport` between two draws does not split a segment and the two may legitimately
    /// differ inside one submit.
    pub vp_max_depth: f32,
    /// [`draw_flags`] — which of the per-draw state above is authoritative (ABI 0.22). `0` ⇒ none of
    /// it, and the host uses its pre-0.22 defaults, so a zero-filled draw is unchanged.
    pub draw_flags: u32,
    /// `vkCmdDraw`/`vkCmdDrawIndexed`'s **`firstInstance`** (ABI 0.23) — the first instance index,
    /// which both offsets the fetch from every [`attr_flags::PER_INSTANCE`] attribute and is the base
    /// of `gl_InstanceIndex`.
    ///
    /// **No marker bit, deliberately.** `0` is both the value a zero-filled draw carries and EXACTLY
    /// what the host passed before this field existed (`cmd_draw(count, inst, first, 0)` — a literal
    /// zero in the record path). Absence and an explicit `0` therefore describe the same draw, so
    /// there is nothing for a marker to disambiguate. This is the 0.20-swizzle rule (the zero encoding
    /// IS the historical no-op), not the 0.21/0.22 one — there the zero encoding was a legal value
    /// whose meaning (`(0,0,0,0)` constants, a `(0.0, 0.0)` depth range) differed from the default the
    /// host had been using, so absence needed its own bit.
    ///
    /// **What it fixes.** GTK4's GSK renderer draws every operation of a frame as
    /// `vkCmdDraw(6, n_ops, 0, op_index)` with the operation's geometry in per-instance attributes
    /// (`gsk_gpu_shader_op_vk_command`, `gskgpushaderop.c:138`), so `firstInstance` IS the operation
    /// selector. Dropping it collapsed every operation in a frame onto the first one's data. Not
    /// GTK-specific: zink maps `glVertexAttribDivisor` onto a per-instance binding too, and we
    /// advertise `VK_EXT_vertex_attribute_divisor`.
    pub first_instance: u32,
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
