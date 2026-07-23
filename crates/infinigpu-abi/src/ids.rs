//! PCI identity, device magic, and ABI version — the load-bearing "who am I"
//! fields the guest driver matches on to bind (research/24 §1).

/// PCI Vendor ID. `0x1B36` is the Red Hat / QEMU virtual-device vendor — a safe
/// development-time placeholder. Apply for a real PCI-SIG vendor ID before GA.
pub const PCI_VENDOR_ID: u16 = 0x1B36;

/// PCI Device ID for "infinigpu proto gen-0".
///
/// NOTE (ERRATA #6): the design docs' original placeholder `0x0100` collides with
/// QEMU's QXL device (`1b36:0100`), whose in-tree driver would try to bind ours.
/// We use `0x0110`, an unallocated DEV under this vendor, until a real ID exists.
pub const PCI_DEVICE_ID: u16 = 0x0110;

pub const PCI_REVISION_ID: u8 = 0x01;
pub const PCI_SUBSYSTEM_VENDOR_ID: u16 = 0x1B36;
pub const PCI_SUBSYSTEM_DEVICE_ID: u16 = 0x0001;

/// Class code when infinigpu is a *secondary* (non-VGA) display adapter — the
/// default; it does not fight over the boot framebuffer. Base class `0x03` = Display.
pub const PCI_CLASS_DISPLAY_OTHER: u32 = 0x0003_8000; // 0x038000
/// Class code when infinigpu is the guest's *sole/primary* adapter.
pub const PCI_CLASS_DISPLAY_VGA: u32 = 0x0003_0000; // 0x030000

/// `DEV_MAGIC` register value `0x49475055` (research/24 §2): its big-endian bytes
/// spell ASCII "IGPU". The guest driver compares the register against this u32.
pub const DEV_MAGIC: u32 = 0x4947_5055;

pub const ABI_MAJOR: u16 = 0;
/// Minor-version history (each step purely additive — a peer that doesn't negotiate the new caps
/// never sends or accepts the new messages). v2 added the 2D-accel wire (`DISPLAY_SCANOUT_DAMAGE`,
/// `ScanoutPresentDamaged`, `DISPLAY_ACCEL`/`CAP_DISPLAY_2D`). v3 added the cursor-plane wire
/// (`CursorUpdate`, `cursor_flags`, `caps::CURSOR_PLANE`, reserving `msg_type::MEDIA_REGION`). v4
/// added the blob-backing wire (`AttachBacking`, `MemEntry` — the `RESOURCE_ATTACH_BACKING` payload
/// the PR4 ring drainer records into the per-VM `ResourceTable`). v5 added the Phase-0 own-remoting
/// 3D payload (`VulkanWorkload`, `vk_op` — the `VULKAN_VENUSLIKE` submit body the host replays on the
/// real GPU via ash, no Mesa venus dependency). v6 added the Phase-1 own-ICD forwarded-draw
/// (`vk_op::FORWARDED` + `ForwardedDrawTail` + trailing SPIR-V — the guest ICD serializes a real
/// app's shaders + draw and the host compiles/replays the forwarded SPIR-V). v7 added the out-of-line
/// payload transport (`desc_flags::PAYLOAD_ABS` + `Descriptor::payload_addr` — a large SUBMIT_CMD
/// body, e.g. a forwarded draw's KBs of SPIR-V, DMA-read from an absolute guest address instead of
/// the fixed per-slot ring payload region; the guest ICD's `driver_submit` needs it to carry real
/// shaders that never fit inline). v8 added the Phase-2b forwarded command list (`vk_op::FORWARDED_CMDLIST`
/// + `ForwardedCmdListTail` + `VertexAttrWire`/`DrawCmdWire` + `vk_vformat`/`index_type` — a real mesh
/// with a vertex buffer, optional index buffer, vertex-input layout, and multi-draw; the op that lets
/// any vertex-buffered app render. A guest gates on `negotiated_minor >= 8` before sending it, since an
/// older host would fall through to the clear default). v9 grew `ForwardedCmdListTail` by
/// `push_const_len` (48→52 B) — a push-constant transform block (an MVP matrix) applied before the
/// draws (Phase-2c). Since the tail size changed, a v9 guest must not send a command list to a pre-v9
/// host (it would misparse the trailing sections); gate on `negotiated_minor >= 9` for push constants.
/// v10 grew the tail again by `tex_count` (52→56 B) + a `TextureDescWire` array + a trailing RGBA8
/// pixel region — sampled textures via a descriptor set (Phase-2c). Gate on `negotiated_minor >= 10`.
/// v11 grew the tail by `ubo_len` + `ubo_binding` + `tex_binding` (56→68 B) + a UBO byte blob (after
/// push-const, before texpix) — a uniform buffer composable with sampled textures. The host builds the
/// descriptor-set-0 layout dynamically from the present resources at their declared bindings (UBO@`ubo_binding`
/// VERTEX|FRAGMENT, image@`tex_binding`, sampler@`tex_binding+1`); `tex_binding == 0` keeps 0.10 texture-only
/// command lists byte-identical. Gate on `negotiated_minor >= 11` before sending a UBO command list.
/// v12 grew the tail by `raster_flags` (68→72 B) — a static fixed-function state bitfield (cull mode,
/// front-face winding, alpha-blend enable) the host's `build_pipeline` used to hardcode. `raster_flags
/// == 0` reproduces the old default (cull NONE / CCW / blend off) exactly, so a v12 host reading a
/// pre-v12 command list (no such field) is unaffected; but since the tail size changed, a v12 guest
/// must gate on `negotiated_minor >= 12` before sending a command list (an older host would misparse
/// the trailing sections). Fixes back-face overdraw and opaque transparency in real 3D scenes.
/// v13 grew the tail by `ssbo_len` + `ssbo_binding` (72→80 B) + a fixed-length SSBO byte blob (after the
/// UBO bytes, before the trailing texture pixels) — a READ-ONLY storage buffer bound VERTEX|FRAGMENT in
/// descriptor set 0, so a DXVK-translated structured/raw SRV (or a skinning-matrix palette / per-instance
/// data) reads real bytes instead of the previously-dropped binding. The host uploads the bytes into a
/// `STORAGE_BUFFER` at `ssbo_binding` (composing with the UBO + textures in the same set); it is never
/// written back (a shader write is discarded). Bounded ≤ `MAX_SSBO_BYTES` (16 MiB), a far larger cap than
/// the UBO's since `maxStorageBufferRange` ≥ 128 MiB. Since the tail size changed, gate on
/// `negotiated_minor >= 13` before sending an SSBO command list (an older host would misparse the
/// trailing sections). Single-SSBO only in v13 (last-write-wins); N-SSBO is a later additive step.
/// v14 added texture-by-reference (`sampler_flags::PIXELS_BY_RESID`): a `TextureDescWire` may reference
/// its pixels by a `res_id` (reusing the `data_len` field) into the per-VM `ResourceTable` instead of
/// inlining them in the trailing pixel region — the host reads them from the referenced blob's
/// guest-backed pages (`ATTACH_BACKING` MemEntry → `DmaTable::host_ptr`), the same zero-copy path scanout
/// uses. Lets a compositor forward a full window texture (8+ MiB) that can't fit the guest kernel's 1 MiB
/// contiguous-DMA forwarded-payload cap. NO struct size change (the flag reinterprets an existing field),
/// so the layout asserts are unchanged; but the bit is NOT ignore-safe (an unaware host reads `data_len`
/// as a pixel length → fail-closed over-read reject), so gate on `negotiated_minor >= 14` before sending.
pub const ABI_MINOR: u16 = 14;

/// Packed `ABI_VERSION` register value (`major << 16 | minor`).
pub const fn abi_version() -> u32 {
    ((ABI_MAJOR as u32) << 16) | (ABI_MINOR as u32)
}
