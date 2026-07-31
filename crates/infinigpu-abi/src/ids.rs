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
/// shaders that never fit inline). v8 added the Phase-2b forwarded command list (`vk_op::FORWARDED_CMDLIST` +
/// `ForwardedCmdListTail` + `VertexAttrWire`/`DrawCmdWire` + `vk_vformat`/`index_type` — a real mesh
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
/// v15–v18 landed without touching this constant (it stayed at 14 while the docs already spoke of 0.15+):
/// v15 the clamp-to-border sampler + the full blend equation packed into `raster_flags`' reserved bits,
/// v16 `TextureDescWire::format` + `VulkanWorkload::color_format` (20 B texdesc), v17 the per-draw scissor
/// in `DrawCmdWire` (32→48 B) + `ForwardedCmdListTail::color_write_mask` (80→84 B), v18 pass residency in
/// the op word's top two bits. All four are folded into the 19 below — this constant is the register the
/// guest reads, and it now names the current wire again rather than a four-step-stale one.
/// v19 grew `TextureDescWire` by `set` + `binding` (20→28 B) + `sampler_flags::DESC_IDENTITY`: a forwarded
/// texture now carries the descriptor `(set, binding)` the GUEST bound it at, and the host routes it to the
/// reflected sampler declared at that identity instead of to the i-th declared sampler. Position was never
/// a bijection — zink leaves sets bound across draws, so the guest forwards textures the pipeline never
/// samples, and ONE extra shifts every later texture onto the wrong sampler (item-6: the GNOME wallpaper
/// quad sampled the 48×48 icon atlas, magnified over 1920×1080). `DESC_IDENTITY` clear ⇒ both words are
/// ignored and the positional pairing is kept verbatim, because `set 0, binding 0` is a legal identity and
/// a zero pair therefore cannot mean "absent". The texdesc SIZE changed, so a pre-v19 guest would be
/// misparsed outright: gate on `negotiated_minor >= 19` before sending a textured command list.
/// v20 grew `TextureDescWire` by `swizzle` (28→32 B) — the guest's `VkImageViewCreateInfo::components`
/// packed one byte per channel (`wire::tex_swizzle`), which the host applies to the sampled image view.
/// The ICD used to store only the view's image and throw the components away, so every GL swizzle was
/// dropped: zink advertises `texture_swizzle` unconditionally and routes ALL of them through
/// `components` — including its emulation of `GL_ALPHA`/`GL_LUMINANCE`/`GL_LUMINANCE_ALPHA` as an
/// `R8`/`RG8` image plus a swizzle, and `zink_clamp_void_swizzle`'s `A = ONE` for an alpha-less texture
/// (mutter's RGB background image). UNLIKE v19's `set`/`binding`, this field needs NO flag bit: each
/// byte is a `VkComponentSwizzle` value verbatim and `VK_COMPONENT_SWIZZLE_IDENTITY` is `0`, so the
/// all-zero word is exactly the unswizzled sample every pre-0.20 payload meant. The texdesc SIZE
/// changed all the same, so gate on `negotiated_minor >= 20` before sending a textured command list.
/// v20 ALSO grew `ForwardedCmdListTail` by the rect clear `clear_x/clear_y/clear_w/clear_h` (84→100 B):
/// the load-op is all-or-nothing, so a clear covering less than the render area had no representation
/// and the guest ICD's `vkCmdClearAttachments` either over-cleared the whole target or (once any draw
/// had been recorded) dropped the clear entirely. zink issues that shape constantly — every clear
/// inside an open render pass goes through `vkCmdClearAttachments`, and `zink_clear_texture_dynamic`
/// clears a sub-box with `loadOp = LOAD`. `clear_w == 0` ⇒ no rect clear and the op word's load-op is
/// the whole story, the same "zero width means the whole frame" convention `DrawCmdWire::sc_w` uses, so
/// a zero-filled tail is pre-0.20 behaviour byte for byte. The tail SIZE changed, so the same
/// `negotiated_minor >= 20` gate covers it.
/// v21 closes four gaps mutter's Cogl conformance suite named, and grows `ForwardedCmdListTail` by
/// `blend_flags` + `blend_constants[4]` (100→120 B):
///   * **blend constants** (`blend-strings`). `raster_flags` has forwarded the full blend equation since
///     0.15 with the `VkBlendFactor` values verbatim, which includes `CONSTANT_COLOR`/`CONSTANT_ALPHA` —
///     but the guest ICD's `vkCmdSetBlendConstants` was an EMPTY STUB and the constants rode nowhere, so
///     the host blended against an unset `(0,0,0,0)` and every `CONSTANT_*` factor collapsed to zero
///     (`#000000` where `#404040` was expected). A textbook advertise-without-honour. UNLIKE 0.20's
///     swizzle, the four floats need a marker bit (`blend_flags::CONSTANTS_SET`): `(0,0,0,0)` is a legal
///     constant colour (GL's own `glBlendColor` default), so a zero quad cannot spell absence the way
///     `VK_COMPONENT_SWIZZLE_IDENTITY == 0` could. Absent ⇒ `(0,0,0,0)`, the pre-0.21 render exactly.
///     The host applies them as DYNAMIC state so the pipeline cache does not fork per constant colour.
///   * **per-axis sampler wrap** (`wrap-modes`), no size change: `sampler_flags::WRAP_V` + `REPEAT_V` +
///     `CLAMP_TO_BORDER_V`. The guest captured only `addressModeU` and one REPEAT bit covered both axes,
///     so a `(REPEAT_s, CLAMP_TO_EDGE_t)` sampler wrongly repeated T. `WRAP_V` clear ⇒ V mirrors U (the
///     pre-0.21 behaviour) — required, because `TextureDescWire` did NOT change size here, so an older
///     texdesc is byte-compatible and is not caught by a struct-size gate, and "no V bits" is itself a
///     legal mode (clamp-to-edge). W is not carried: every infinigpu image is `VK_IMAGE_TYPE_2D`, so
///     `addressModeW` addresses a coordinate no sampler here has.
///   * **16-bit UNORM textures** (`offscreen-texture-formats`), no size change: `tex_format` tags 16/17/18
///     = `R16`/`RG16`/`RGBA16` UNORM at 2/4/8 B per pixel. With no 16-bit UNORM advertised, zink never
///     exposed `GL_EXT_texture_norm16` and Cogl aborted in `cogl_driver_gles2_pixel_format_to_gl`
///     ("code should not be reached") on `RGBA_16161616`.
///   * **depth residency across submits** (`depth-test`), no size change: `depth_flags::LOAD`. ABI 0.18's
///     residency keeps depth only WITHIN one guest render pass; Cogl puts every depth-state change in its
///     own pass, so each one was "first" and cleared depth, making cross-draw depth comparison impossible.
///     The bit is the depth half of the colour load-op and is set from the pass's
///     `pDepthAttachment->loadOp` (and always for a pass's second and later segments). Absent ⇒ CLEAR,
///     the pre-0.21 behaviour; a host honours it only while it genuinely still holds that target's depth
///     image, else it falls back to the clear.
///
/// The tail SIZE changed, so a pre-0.21 guest must not talk to a 0.21 device server at all — gate on
/// `negotiated_minor >= 21`. That gate is what makes the three no-size-change items safe as well.
/// v22 grows `DrawCmdWire` by the per-draw depth range `vp_min_depth`/`vp_max_depth` + a `draw_flags`
/// marker word (48→60 B) — `glDepthRange` / `VkViewport::minDepth,maxDepth`, which was dropped at ALL
/// THREE layers: the guest ICD's `vkCmdSetViewport` kept only `x/y/w/h`, the wire had no field, and every
/// `vk::Viewport` the host built hardcoded `0.0..1.0`. The range remaps NDC z into the depth buffer
/// (`z_window = minDepth + z_ndc * (maxDepth - minDepth)`), so dropping it silently changes which
/// fragments win the depth test. Cogl's `depth-test` case isolates it by elimination — seven of its eight
/// sub-cases pass, `(3,0)` already exercises `GREATER`, and the only variable left in the failing one is
/// that its rectangles use `glDepthRange(0.5,1)` and `glDepthRange(0,0.5)`.
/// It rides in `DrawCmdWire` rather than the tail for the same reason the 0.17 scissor does: viewport
/// state is per-draw and is excluded from the guest's `infinigpu_state_differs`, so two draws in ONE
/// submit may legitimately carry different ranges. `draw_flags::DEPTH_RANGE_SET` spells presence because
/// `(0.0, 1.0)` is the legal default — the same argument as `blend_flags::CONSTANTS_SET`, and
/// deliberately NOT hung off `vp_w == 0`, which already means "no viewport rect" and is an independent
/// fact. `0` ⇒ absent ⇒ `(0.0, 1.0)`, so a zero-filled draw is pre-0.22 behaviour byte for byte.
///
/// **Two independent size gates now exist** and they are not redundant: `ForwardedCmdListTail` grew in
/// 0.21 (100→120 B) and `DrawCmdWire` grows here (48→60 B). Either one alone makes a pre-0.22 payload
/// misparse, and because the draw array is carved by `draw_count * size_of::<DrawCmdWire>()` BEFORE any
/// trailing blob, a stride disagreement shifts every later section — SPIR-V included. Nothing about the
/// gate changes in practice: `negotiated_minor >= 22` covers both, exactly as a single one would.
/// v23 makes an INSTANCED DRAW expressible. Three growths, one feature:
///   * `VertexAttrWire` gains `flags` (12→16 B) with one bit, `attr_flags::PER_INSTANCE`: this
///     attribute is fetched from the per-INSTANCE stream (binding 1) instead of the per-vertex one.
///   * `ForwardedCmdListTail` gains `instance_stride` + `instance_data_len` (120→128 B) — the second
///     stream itself, carried between the vertex data and the index data.
///   * `DrawCmdWire` gains `first_instance` (60→64 B) — `vkCmdDraw`'s `firstInstance`.
///
/// **What it fixes.** The ICD never read `VkVertexInputBindingDescription::inputRate` and never
/// recorded `firstInstance`, so the submit-time gather packed a PER-INSTANCE binding one element per
/// VERTEX and the host drew every instance from element 0. We were advertising instanced arrays
/// (`VK_EXT_vertex_attribute_divisor`, and zink maps `glVertexAttribDivisor` straight onto a
/// per-instance binding) while silently corrupting them — an advertise-without-honour. GTK4's GSK
/// renderer is the extreme case: EVERY operation of a frame is `vkCmdDraw(6, n_ops, 0, op_index)`
/// with the operation's geometry in per-instance attributes, so a whole window collapsed onto one
/// operation's data.
///
/// **The flattening dead end** (recorded so nobody re-tries it): expanding `count × instance_count`
/// real vertices and forwarding ONE non-instanced draw is primitive-safe for `TRIANGLE_LIST`, but GSK
/// derives each quad corner from the vertex index itself (`offsets[GSK_VERTEX_INDEX]`, plus `/6u` and
/// `%6u` in `border_get_position`). Vulkan gives every instance the SAME `gl_VertexIndex` range, and
/// for a NON-INDEXED draw the vertex-fetch offset and `gl_VertexIndex` are the same number — so no
/// arrangement of one packed buffer can separate them. It has to be a real instanced draw host-side.
///
/// **How absence is spelled, per field.** All three use the zero encoding, and all three are the
/// 0.20-swizzle case rather than the 0.21/0.22 one — the zero IS the pre-0.23 no-op, not a legal value
/// with a different meaning. `attr_flags == 0` ⇒ per-vertex, which is the only thing this wire could
/// express before (one binding, implicitly `VK_VERTEX_INPUT_RATE_VERTEX`). `instance_stride == 0` ⇒ no
/// instance stream, and zero is not a value a PRESENT stream can take because the stride is synthesized
/// by the guest's packer (≥ 4 whenever one per-instance attribute exists) — the same convention
/// `vertex_stride == 0` already carries. `first_instance == 0` is precisely the literal zero the host
/// record path passed to `cmd_draw` before the field existed, so absence and an explicit zero describe
/// the same draw and there is nothing for a marker to disambiguate.
///
/// All three structs changed size, so a pre-0.23 payload cannot be misparsed as a 0.23 one — gate on
/// `negotiated_minor >= 23`.
/// v24 adds **SEGMENT BATCHING**: one new op ([`crate::wire::vk_op::FORWARDED_CMDLIST_BATCH`]) and one
/// new struct ([`crate::wire::ForwardedBatchTail`], 16 B). NO existing struct changed size, and no
/// existing field changed meaning.
///
/// **What it fixes.** The guest ICD cuts one render pass into a SEGMENT per state change, and ABI 0.18
/// made the host keep that pass's target resident across them — so a mid-pass segment already pays no
/// guest-RAM read and no write-back. What 0.18 could not remove is that each segment is still its OWN
/// ioctl: its own `dma_alloc_coherent` + `copy_from_user` in the KMD, its own trapped doorbell with the
/// vCPU parked, its own `vkQueueSubmit` and its own blocking fence wait. Measured live on the GNOME
/// session that multiplier is **8.7 segments per render pass**, and the per-segment FIXED cost it
/// multiplies is ~0.9 ms of guest/KMD ioctl overhead plus ~0.7 ms of host submit+fence — i.e. roughly
/// half of a 1080p segment's whole cost is paid because the segment is a separate submit, not because
/// of anything it draws. v24 carries N segments in ONE payload: one ioctl, one command buffer, one
/// fence.
///
/// **The sub-payloads are unchanged 0.23 payloads.** A batch is a header plus N complete
/// `FORWARDED_CMDLIST`/`FORWARDED_CMDLIST_LOAD` payloads laid end to end at 4-aligned offsets, each
/// with its own [`crate::wire::VulkanWorkload`] (hence its own load-op and [`crate::wire::pass_flags`])
/// and its own [`crate::wire::ForwardedCmdListTail`]. The host decodes each with the UNMODIFIED
/// single-segment decoder, so no segment can be interpreted differently for having ridden in a batch —
/// which is the property that makes the change reviewable and the fallback (send them one at a time)
/// exact rather than approximate.
///
/// **Absence is spelled by not sending the op**, so no field needs a marker: a guest that never emits
/// `FORWARDED_CMDLIST_BATCH` puts exactly the 0.23 bytes on the wire. Because the op is NEW rather
/// than a widened struct, an older host does not misparse a batch — it sees an unknown op, drops it
/// and still retires the fence. That is fail-closed but it is still a dropped frame, so a guest MUST
/// gate on `negotiated_minor >= 24` before sending one.
/// v25 is the **DESKTOP GL 3.1** ABI: it carries the three capabilities that, together, were the only
/// things pinning desktop OpenGL at 2.1 on this stack. It widens
/// [`crate::wire::ForwardedCmdListTail`] by one word (128 → 132 B, `raster_samples` appended) and adds
/// six [`crate::wire::tex_format`] tags (19-24). No existing field changed meaning, and a zero-filled
/// new word is byte-for-byte the 0.24 behaviour.
///
/// **Why these three and no others.** Mesa's desktop version ladder is a conjunction
/// (`src/mesa/main/version.c:269-299`, the 26.0.3 tree the guest actually runs), and against it the
/// live driver was failing exactly three conjuncts:
///   1. `consts->MaxSamples >= 4` (`version.c:272`) — we reported `framebufferColorSampleCounts` as
///      1x. This is the transitive one: since `ver_3_1 = (ver_3_0 && ...)` it gated EVERY version
///      above 2.1, and since Mesa refuses a core profile below 3.1 (`version.c:472`) it also meant no
///      core context could exist at all. `raster_samples` is its wire channel.
///   2. `extensions->ARB_texture_compression_rgtc` (`version.c:281`) — tags 21-24 (BC4/BC5).
///   3. `extensions->EXT_texture_integer` (`version.c:287`) — tags 19/20 (RGBA32_UINT/SINT), which
///      st probes as RENDER TARGETS as well as textures.
///
/// **3.1 came free with 3.0, and that is a 26.0.3-specific fact worth writing down.** Mesa 25.x lists
/// `ARB_texture_buffer_object` as a `ver_3_1` conjunct; 26.0.3 dropped it. Every other `ver_3_1`
/// requirement (`ARB_draw_instanced`, `ARB_uniform_buffer_object`, `EXT_texture_snorm`,
/// `NV_primitive_restart`, `NV_texture_rectangle`, vertex `MaxTextureImageUnits >= 16`, GLSL >= 140)
/// was already satisfied, so clearing the three `ver_3_0` blockers lands 3.0 AND 3.1 together. Reading
/// the 25.x tree instead would have costed a whole extra work item for nothing.
///
/// **Where it stops, and why.** 3.2 additionally needs `EXT_vertex_array_bgra` (`version.c:309`, a
/// B8G8R8A8_UNORM VERTEX-buffer format) and 3.3 needs `ARB_blend_func_extended` (`dualSrcBlend`),
/// `ARB_texture_rgb10_a2ui`, `ARB_vertex_type_2_10_10_10_rev` (eight packed vertex formats) and
/// `ARB_timer_query` — the last of which needs real host timestamp query pools, since
/// `timestampValidBits` is deliberately 0 here. Those are separate, honest pieces of work; none is
/// faked to reach a bigger number.
///
/// v27 is the **CLIENT WINDOW CONTENT** ABI: [`crate::wire::TextureDescWire`] grows one word
/// (32 → 36 B, `row_pitch` appended) so a sampled texture can declare a PADDED row stride. Zero keeps
/// the historical tightly-packed meaning, so a zero-filled texdesc is byte-for-byte the 0.26
/// behaviour — but the struct SIZE changed, so gate on `negotiated_minor >= 27` before sending one.
///
/// It is a one-word change that unblocked the whole accelerated-client story. A texture forwarded by
/// reference is somebody else's allocation and DRM allocators align rows: a GL client's 300x300
/// window buffer arrives with a 1280-byte pitch against a 1200-byte packed row. With no way to say
/// so, the guest's only truthful move was to refuse the texture and substitute a 1x1 white
/// placeholder — so every accelerated client window composited as a blank white rectangle inside a
/// perfectly correct frame. `VkBufferImageCopy::bufferRowLength` takes the stride natively, so the
/// host strides its read and nothing is copied or repacked.
///
/// v28 closes the last item on zink's BASE-requirement list: [`crate::wire::ForwardedCmdListTail`]
/// grows one word (132 → 136 B, `polygon_mode` appended) so `VK_POLYGON_MODE_LINE`/`POINT` reach the
/// host's rasterizer and the ICD can advertise `fillModeNonSolid` truthfully. `0` is `FILL`, which is
/// what every earlier payload meant, so a zero-filled tail rasterizes identically — but the struct
/// SIZE changed, so gate on `negotiated_minor >= 28`.
///
/// The live guest printed "WARNING: Some incorrect rendering might occur because the selected Vulkan
/// device (infinigpu (A5000 remote)) doesn't support base Zink requirements: fillModeNonSolid", and
/// it was the ONLY entry on that list — every other base feature was already satisfied. Advertising
/// it without this word would have been the exact failure mode the 0.25 note records for
/// `raster_samples`: an unhonoured advertisement is not a no-op, it is a path change.
/// v29 splits the sampler's minification filter from its magnification filter:
/// [`crate::wire::sampler_flags::FILTER_MIN`] marks that [`crate::wire::sampler_flags::LINEAR_MIN`]
/// is authoritative, and without the marker min mirrors mag exactly as every earlier payload meant.
/// `TextureDescWire` did NOT change size, so — like the per-axis wrap of 0.21 — the marker bit is the
/// only thing distinguishing an old encoder from one that really means "nearest minification"; gate
/// on `negotiated_minor >= 29` before setting it.
///
/// The ICD had been deriving the whole filter state from `magFilter` alone, so the ordinary GL pairing
/// `(GL_TEXTURE_MIN_FILTER = LINEAR, GL_TEXTURE_MAG_FILTER = NEAREST)` — and its inverse — replayed
/// with the wrong filter on the axis that matters. That is aliasing on every minified texture: not a
/// failure, just a picture that is quietly worse than the app asked for, which is the kind of defect
/// this codebase treats as the expensive one.
/// v30 appends `input_flags` to [`crate::wire::ForwardedCmdListTail`] (136 → 140 B) and defines
/// [`crate::wire::input_flags::PRIMITIVE_RESTART`] in it. The tail SIZE changed, so gate on
/// `negotiated_minor >= 30`; a zero word is "restart on nothing", which is what every earlier payload
/// meant.
///
/// Omitting it was never benign. The ICD's `vkCmdSetPrimitiveRestartEnable` was an empty body, so the
/// state reached neither the wire nor the host — but the loss landed one step earlier, in the guest's
/// own index-span scan, which counts every index as a real vertex reference. A single `0xFFFF`
/// sentinel therefore made a draw appear to need 65536 vertices, blew the bound-buffer check, and
/// refused THE WHOLE SUBMIT with `VK_ERROR_UNKNOWN` — which zink turns into a lost device, i.e. every
/// later frame in that process blank. Not a wrong picture: no picture. `glPrimitiveRestartIndex` is
/// core in OpenGL 3.1, the target this stack is held to, and strips with restart are how any mesh
/// with disjoint pieces is drawn in one call.
/// v31 grows each UBO record in the self-describing UBO block by a leading `set` word (8 → 12 B
/// header), so a uniform block is routed by `(set, binding)` rather than by binding alone. This is the
/// fix `sampler_flags::DESC_IDENTITY` made for textures in 0.19, left undone for uniforms: the host
/// had to guess, and guessed "the lowest set declaring that binding", which is only right when no two
/// sets share one. zink binds a per-draw push set AND a material set, so a uniform at binding 0 in
/// set 2 was written into set 0 and the shader read another draw's matrices — plausible geometry in
/// the wrong place. The block's record layout changed, so gate on `negotiated_minor >= 31`.
/// v32 makes MULTIPLE RENDER TARGETS real. [`crate::wire::ForwardedCmdListTail`] grows
/// `extra_color_count` (140 → 144 B) and a [`crate::wire::ColorAttachmentWire`] array follows the
/// texdesc array — one 48-byte record per colour attachment beyond attachment 0, each naming a
/// `REGISTER_BLOB` `res_id`, its own format/extent/pitch, its own load-op + clear colour, and its
/// own blend equation and write mask. `extra_color_count == 0` is a single-target pass, so a
/// zero-filled tail is byte-for-byte every payload before this one; gate on
/// `negotiated_minor >= 32` before sending a non-zero count.
///
/// **Attachment 0 stays where it was.** It is the writeback target and it already has a channel —
/// the enclosing `VulkanWorkload`'s `scanout_addr`/`width`/`height`/`color_format`, which the KMD
/// patches from the submit ioctl's single `bo_handle`. There is only one `bo_handle`, so the extras
/// ride as res_ids and the host reaches their pixels the same way it reaches a `PIXELS_BY_RESID`
/// texture's. That is what keeps MRT out of the DRM uAPI entirely.
///
/// **Why it had to be built rather than retracted.** The ICD advertises `maxColorAttachments = 8`
/// and `maxFragmentOutputAttachments = 8` — the GL 3.1 minimum for `GL_MAX_DRAW_BUFFERS` — while
/// `vkCmdBeginRendering` read `pColorAttachments[0]` and dropped the rest. Every MRT pass (a
/// deferred G-buffer, `glDrawBuffers` with two targets, GSK's offscreen pairs) rendered target 0
/// and left the others holding whatever they held, with the app told the write succeeded. Lowering
/// the advertised limit was ruled out: GL 3.1 is this stack's target and 8 is on its list.
///
/// The per-attachment blend equation and write mask are part of the same debt. `independentBlend`
/// is advertised (it is the cap that lifts zink off GL 1.5) and `glColorMaski` is core in GL 3.0,
/// so carrying one shared equation for N targets would have been the same advertise-without-honour
/// shape one level down.
/// v33 forwards the last of the fixed-function state the guest had been accepting and discarding.
/// [`crate::wire::ForwardedCmdListTail`] grows `stencil_flags`, two 16-byte
/// [`crate::wire::StencilFaceWire`] faces and `raster_flags2` (144 → 184 B), and
/// [`crate::wire::TextureDescWire`] grows a four-float `border_color` (36 → 52 B). Both structs are
/// in fixed-array regions, so gate on `negotiated_minor >= 33`; every new field's zero is the value
/// the host used before, so the SHAPE is new but the meaning of a zero-filled payload is not.
///
/// **Stencil** is the substantial half. `vkCmdSetStencilTestEnable`/`Op`/`CompareMask`/`WriteMask`/
/// `Reference` were empty bodies, and the host's `DEPTH_FORMAT` was `D32_SFLOAT` — a format with no
/// stencil aspect — so there was nowhere for the state to land even if it had arrived. Stencil is how
/// Cogl, Skia and Firefox express a NON-rectangular clip: the clip shape is drawn into the stencil
/// buffer and every later draw is tested against it. Dropped, those draws paint over the whole
/// target. The scissor covers only the rectangular subset, which is why the gap showed up as content
/// spilling outside rounded corners rather than as nothing rendering. `stencil_flags::LOAD` is a
/// separate bit from `depth_flags::LOAD` because a Cogl clip writes stencil in one batch and tests it
/// in a later one without caring about depth — the two aspects genuinely carry independent load-ops.
///
/// **`raster_flags2`** exists because `raster_flags` has been full since 0.21 (bits 4–29 are the
/// blend equation, 30 `BLEND_CUSTOM`, 31 `DEPTH_CLAMP`). It carries `rasterizerDiscardEnable` and a
/// 2-bit line mode for the `VK_EXT_line_rasterization` the ICD advertises with `.rectangularLines` and
/// `.bresenhamLines` true.
///
/// **`border_color`** closes the matching hole in `VK_EXT_custom_border_color`: the ICD advertises
/// `.customBorderColors` and `.customBorderColorWithoutFormat`, and `infinigpu_CreateSampler` folded
/// every custom colour into opaque black. The 2-bit preset field gains a fourth value,
/// [`crate::wire::border_color::CUSTOM`], meaning "read the floats".
/// v34 makes TRANSFORM FEEDBACK real. [`crate::wire::ForwardedCmdListTail`] grows `xfb_count`,
/// `xfb_counter_count` and `xfb_indirect_count` (184 → 196 B), and three trailing arrays follow the
/// `ColorAttachmentWire` records: the capture OUTPUT buffers, the COUNTER buffers, and the
/// counter-driven draws. All three counts zero is a payload with no capture, which is what every
/// payload before 0.34 meant; gate on `negotiated_minor >= 34` before sending a non-zero one.
///
/// **Why it had to be built rather than retracted.** `VK_EXT_transform_feedback` is advertised with
/// `.transformFeedback = true` — it is what satisfies Mesa's `ver_3_0` gate and therefore what makes
/// this driver's OpenGL ES 3.0 claim true — while all six of its command entrypoints were empty
/// bodies. An app that streamed out vertices got untouched feedback buffers and a success return, and
/// the query path then reported "primitives written = 0" as if that were a measurement rather than
/// the absence of one. Retracting the extension was ruled out for the same reason lowering
/// `maxColorAttachments` was in 0.32: ES 3.0 is on this stack's list.
///
/// **The buffers ride as `REGISTER_BLOB` res_ids**, like the 0.32 MRT extras, and for a sharper
/// reason: capture is the first thing on this wire the host WRITES rather than reads. Reaching the
/// guest's own pages (`ResourceTable` → `DmaTable::host_ptr`) is what makes the captured varyings
/// visible without a return channel — the same zero-copy path scanout writeback already uses.
///
/// **`vkCmdDrawIndirectByteCountEXT` is forwarded whole**, in its own array, because its vertex count
/// (`counterValue / vertexStride`) was written BY THE GPU and no correct CPU-side value exists at
/// record time. It is a side array rather than three more words on [`crate::wire::DrawCmdWire`]
/// because draws are the hot path and this is rare: a compositor frame carries hundreds of draws and
/// would pay for a feature it never uses.
///
/// v35 makes DESCRIPTOR ARRAYS real. [`crate::wire::TextureDescWire`] grows
/// [`element`](crate::wire::TextureDescWire::element) (32 → 36 B): the array index inside its
/// `binding`, so a set can carry `sampler2D tex[N]` instead of one texture per binding. `0` is the
/// only value a pre-0.35 guest could have meant, so the field is ignore-safe in VALUE — but the
/// struct SIZE changed, so gate on `negotiated_minor >= 35` as always.
///
/// **Why it had to be built rather than announced.** The ICD reported the drop out loud
/// (`"descriptor arrays … only the first element of each write reaches the shader"`), which this
/// audit accepts as an end state only when the limit is genuine. It was not: descriptor arrays are
/// core Vulkan 1.0, and the host already built the right layout — its SPIR-V reflection passes the
/// declared `descriptorCount` straight into `VkDescriptorSetLayoutBinding`. Only the wire and the
/// guest's slot table were keyed by binding alone. The cost of leaving it was every GTK4 window on
/// the platform: GSK's Vulkan renderer declares `set=0/binding=0` and `set=1/binding=0` as arrays of
/// THREE combined image samplers in all 21 of its fragment shaders, so elements 1 and 2 were
/// descriptors the shader statically uses and nobody wrote — undefined, not empty, and on screen it
/// read as window chrome painted flat white.
///
/// v36 makes SPECIALIZATION CONSTANTS real. [`crate::wire::ForwardedCmdListTail`] grows
/// `vs_spec_count`, `fs_spec_count` and `spec_data_len` (196 → 208 B), and two
/// [`crate::wire::SpecConstWire`] arrays plus a data blob follow the transform-feedback records. All
/// three zero is a payload with no specialization, which is what every payload before 0.36 meant.
///
/// **Why it had to be built.** `VkSpecializationInfo` is core Vulkan 1.0 and the whole stack dropped
/// it in silence — the ICD never read `pSpecializationInfo`, nothing carried it, and the host
/// compiled every module with its DEFAULT constant values while returning success. Not an announced
/// limit: a parameter accepted and discarded, which the app has no way to detect.
///
/// GTK4 is what made the cost unmissable. GSK ships ONE SPIR-V module per drawing op and specializes
/// it per pipeline — all 21 of its Vulkan shaders declare `GSK_FLAGS` (SpecId 0, carrying the CLIP
/// MODE), `GSK_COLOR_STATES` (SpecId 1) and `GSK_VARIATION` (SpecId 2) — so every GTK4 pipeline ran
/// the default variant. Every window's titlebar and every button drew with NO background while the
/// plain-rect fill beside it in the same frame was perfect.
///
/// **The host's pipeline cache key must include the specialization.** Two pipelines from the same
/// SPIR-V with different constants are different pipelines; a key on the module alone would serve
/// the second one the first one's compiled code — a wrong-pixels bug that depends on draw order.
pub const ABI_MINOR: u16 = 36;

/// Packed `ABI_VERSION` register value (`major << 16 | minor`).
pub const fn abi_version() -> u32 {
    ((ABI_MAJOR as u32) << 16) | (ABI_MINOR as u32)
}

/// **The oldest peer minor this stack can still talk to.**
///
/// Every `negotiated_minor >= N` gate written in these docs needs one number to compare against, and
/// this is it. It is not a courtesy: `ForwardedCmdListTail` has gone 100 → 120 → 128 → 132 → 136 →
/// 144 → 184 → 196 bytes, `DrawCmdWire` 48 → 60 → 64 and `TextureDescWire` 20 → 28 → 32 → 36 → 52, all under
/// `ABI_MAJOR = 0`. Those are *layout* changes with no structural tell — a peer one minor behind
/// carves `draw_count * 64` out of an array whose stride is 60, and the misparse continues silently
/// into the SPIR-V blobs. There is no partial understanding to fall back on, which is why the window
/// is exact rather than a floor with graceful degradation.
///
/// It equals [`ABI_MINOR`] today and the two move together at every bump. That is deliberate while
/// the wire is still growing a size-changing field most releases: a payload this stack emits is
/// simply not readable by an older host, so pretending to a wider window would only turn a clean
/// refusal into a misparse. When a run of purely marker-gated (no-size-change) minors accumulates,
/// this constant is the one that stops advancing, and the gap becomes real backward compatibility.
///
/// The deployment shape is what makes this load-bearing rather than theoretical: the ICD ships as a
/// prebuilt `.so` inside `source.tar.gz` and an installed VM keeps whatever it installed, so guest
/// and host drift by construction (`deploy/build-into.sh`).
pub const ABI_MIN_COMPAT_MINOR: u16 = ABI_MINOR;

/// The window cannot be empty — an inverted pair would refuse every peer including this build's own
/// other half. It is a relation between two constants, so it is checked at BUILD time: a bad edit
/// fails to compile rather than failing a test somebody has to run.
const _: () = assert!(ABI_MIN_COMPAT_MINOR <= ABI_MINOR);

/// Whether a peer advertising `peer_version` (a packed [`abi_version`], i.e. what the `ABI_VERSION`
/// BAR0 register reads) can exchange payloads with this build.
///
/// Fail-closed on both ends: a different major is a different protocol, and a minor outside
/// `[ABI_MIN_COMPAT_MINOR, ABI_MINOR]` is a layout this build cannot parse **or** cannot produce.
/// Rejecting a peer that is NEWER matters as much as rejecting an older one — a newer host sends
/// structures this build does not know the size of, and reading them as the sizes it does know is
/// the same misparse from the other direction.
pub const fn is_compatible(peer_version: u32) -> bool {
    let major = (peer_version >> 16) as u16;
    let minor = (peer_version & 0xffff) as u16;
    major == ABI_MAJOR && minor >= ABI_MIN_COMPAT_MINOR && minor <= ABI_MINOR
}
