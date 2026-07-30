//! # infinigpu-replay
//!
//! The host-side **Vulkan replay backend** (ADR-0002/0003, Phase-0 Step 5). In the
//! full system this process runs *jailed, one per VM*, decodes a guest command
//! ring, and replays the guest's Vulkan workload against the physical GPU, then
//! presents the result blob. This crate is the GPU-facing half.
//!
//! Right now it exposes [`HostGpu`] — a headless Vulkan context on the physical
//! card (preferring the NVIDIA proprietary driver, which gives us Vulkan for free,
//! no vGPU license) — and [`HostGpu::render_clear`], a minimal render-pass workload
//! that proves the whole submit → execute → fence → DMA-readback datapath runs on
//! real silicon without QEMU. Real command-stream replay layers on top of this.
// These crates' rustdoc is engineering documentation for the people working on this stack, not a
// published API reference, and the most useful cross-references it makes are to the private items
// that do the work — the pipeline cache key, the scratch types, the scanout importers. rustdoc
// renders those as plain code text either way; the lint only objects to the intent. Dropping the
// references to silence it would remove the part of the doc that says where to look next.
#![allow(rustdoc::private_intra_doc_links)]

use ash::vk;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::ffi::{c_char, c_void, CStr};
use std::os::fd::{FromRawFd, OwnedFd};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

mod shaders;

pub mod process;
// Reads the descriptor layout back out of the SPIR-V the guest forwards — the wire carries no
// descriptor-set index, but the shader does.
pub mod spirv_reflect;

use spirv_reflect::ReflectedRes;

type R<T> = Result<T, Box<dyn Error>>;

/// A rendered frame read back from the GPU into host memory.
#[derive(Debug)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// Tightly packed `R8G8B8A8_UNORM` pixels, `width*height*4` bytes.
    pub rgba: Vec<u8>,
}

/// Where a forwarded submit's colour target starts from — the render pass's load op, resolved by the
/// caller from the wire op + the ABI-0.18 `pass_flags` (see [`HostGpu::render_forwarded_present`]).
///
/// PASS RESIDENCY (item-6): a guest render pass arrives as N segment submits, and only
/// [`PassLoad::Resident`] avoids paying a full-frame guest DMA read + staging upload for each one.
/// Every variant except `Resident` fully re-seeds the colour image, which is what makes the shared
/// scratch safe — see [`HostGpu::render_forwarded_cached_present`] on aliasing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassLoad<'a> {
    /// The submit owns its pass's clear: `LOAD_OP_CLEAR` to `bg`, depth cleared to the far plane.
    /// The pre-item-6 default, and what an unknown/failed load degrades to.
    Clear,
    /// `LOAD_OP_LOAD` seeded from these guest pixels (`width*height*4`, the render target's current
    /// contents read out of guest RAM). Depth still clears — guest RAM carries no depth for it.
    Preload(&'a [u8]),
    /// `LOAD_OP_LOAD` from the HOST-resident surface this target already owns: an earlier segment of
    /// the same guest render pass left its result in the colour image, so there is nothing to read
    /// from guest RAM and nothing to upload. Depth LOADs too — it survived in the same scratch, which
    /// is what unblocks stencil (a Cogl clip writes stencil in one batch and tests it in a later one).
    /// Requires the caller to have confirmed residency via [`HostGpu::pass_resident`].
    Resident,
    /// `LOAD_OP_LOAD` seeded from the guest's OWN PAGES — the resolved host address of the render
    /// target inside guest RAM, and its byte length. Semantically identical to
    /// [`Preload`](Self::Preload); the difference is who moves the bytes.
    ///
    /// `Preload` costs two full passes over the frame before the GPU sees a pixel: the device DMA-
    /// reads guest RAM into a `Vec`, then this crate memcpys that `Vec` into the readback mapping,
    /// and only then does the GPU copy it into the image. At 1080p that is 8.3 MB read plus 8.3 MB
    /// copied, per submit, on the thread the guest vCPU is blocked behind. Handed the pages instead,
    /// the GPU DMAs straight out of them and the host CPU touches nothing.
    ///
    /// Falls back to the copy internally — it has the pointer, so it can — whenever the import is
    /// refused (no `VK_EXT_external_memory_host`, no HOST_COHERENT type, a misaligned base).
    ///
    /// # Safety contract
    /// `[addr, addr+len)` must be a live, mapped guest-RAM region for the whole call, which is what
    /// `DmaTable::host_ptr` bounds-checks before handing the address over.
    GuestPages { addr: usize, len: usize },
}

impl PassLoad<'_> {
    /// Whether the colour attachment LOADs (rather than clears) — true for both LOAD flavours.
    fn color_loads(&self) -> bool {
        !matches!(self, PassLoad::Clear)
    }
}

/// Timing/result of a present-callback render (see [`HostGpu::render_forwarded_present`]).
pub struct PresentStats {
    /// How long the `present` closure ran — the single readback→guest copy, in µs.
    pub present_us: u64,
    /// What `present` returned (e.g. whether the guest scanout was fully mapped).
    pub presented: bool,
}

impl Frame {
    /// Serialize as a binary PPM (P6, RGB — alpha dropped). Openable by any image
    /// viewer; keeps this crate dependency-free.
    pub fn to_ppm(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + (self.width * self.height * 3) as usize);
        out.extend_from_slice(format!("P6\n{} {}\n255\n", self.width, self.height).as_bytes());
        for px in self.rgba.chunks_exact(4) {
            out.push(px[0]);
            out.push(px[1]);
            out.push(px[2]);
        }
        out
    }

    /// Pixel at (x, y) as `[r, g, b, a]`.
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * self.width + x) * 4) as usize;
        [
            self.rgba[i],
            self.rgba[i + 1],
            self.rgba[i + 2],
            self.rgba[i + 3],
        ]
    }
}

/// A graphics draw whose shaders + minimal pipeline state are **forwarded from the guest**
/// (the guest ICD serialized a real app's `vkCreateShaderModule`/`vkCreateGraphicsPipelines`
/// into the wire; see `docs/adr/GUEST-ICD-IMPLEMENTATION.md` Phase 1). The host compiles the
/// SPIR-V with the real driver — SPIR-V is vendor-neutral, so no in-guest compile — and
/// replays the draw on the physical GPU. This is the "narrow-faithful" subset: fixed single
/// R8G8B8A8 color target, no vertex buffers/descriptors yet; later phases forward full state.
pub struct ForwardedDraw<'a> {
    /// Vertex-stage SPIR-V (as u32 words) + its entry point.
    pub vertex_spirv: &'a [u32],
    pub vertex_entry: &'a CStr,
    /// Fragment-stage SPIR-V + entry point. May alias `vertex_spirv` for a combined module.
    pub fragment_spirv: &'a [u32],
    pub fragment_entry: &'a CStr,
    /// Vertices for the `draw(vertex_count, 1, 0, 0)` (no vertex buffers — SM-generated). Ignored
    /// when [`geometry`](Self::geometry) is `Some` (the geometry's draw list drives the draws).
    pub vertex_count: u32,
    /// Primitive topology as the wire's `infinigpu_abi::wire::vk_topology` u32 (0 = triangle
    /// list, 1 = triangle strip). Kept as a plain u32 so this public API — and the host device
    /// crate that builds a `ForwardedDraw` from the wire — need not depend on ash/Vulkan headers;
    /// [`map_topology`] converts it just before pipeline creation.
    pub topology: u32,
    /// Phase-2b command list: real mesh geometry (a vertex buffer + optional index buffer + a
    /// vertex-input layout + an ordered draw list). `None` ⇒ the Phase-1 bufferless path (one
    /// `draw(vertex_count)`, empty vertex input) — the built-in triangle and fullscreen passes.
    /// `Some` ⇒ the pipeline gets a non-empty vertex-input state and the record path binds the
    /// buffers and replays each draw. This is the field that lets any real vertex-buffered app render.
    pub geometry: Option<Geometry<'a>>,
    /// **Colour attachments 1..N** (ABI 0.32 MRT). Empty ⇒ a single-target pass, which is every
    /// payload before 0.32 and every frame a compositing desktop draws — that path must stay
    /// byte-identical, so nothing here is consulted when this is empty.
    ///
    /// It lives on the DRAW rather than on [`Geometry`] because it describes the PASS: the render
    /// pass, the framebuffer, the pipeline's blend array and the write-back all key off it, and a
    /// BUFFERLESS draw can be an MRT pass too (a deferred-lighting fullscreen quad that writes two
    /// targets from `gl_VertexIndex` has no vertex buffer at all).
    ///
    /// Attachment 0 is deliberately NOT in here. It is the pass's write-back target, named by the
    /// `target`/`width`/`height`/`color_tag` arguments the render entry points already take; folding
    /// it in would mean two sources of truth for the one surface every cache in this file is keyed
    /// on.
    pub extra_targets: &'a [ExtraColorTarget],
}

/// One colour attachment beyond attachment 0 (ABI 0.32), resolved: the host pointer its pixels live
/// at in guest RAM, and the state the pass needs to build, seed, blend into and write it back.
///
/// The pointer is a `usize` rather than a raw pointer for the same reason [`PassLoad::GuestPages`]
/// carries one: it keeps the type `Send` so it can cross into the GPU run closure, and it forces
/// every dereference site to write down its own liveness argument.
#[derive(Clone, Copy)]
pub struct ExtraColorTarget {
    /// `(host address, byte length)` of the guest buffer backing this attachment — already
    /// range-validated by whoever resolved the `res_id`. The length covers `row_pitch * height`.
    pub guest_pixels: (usize, usize),
    /// Wire `tex_format` tag; mapped by [`map_tex_format`] exactly like the render target's.
    pub format: u32,
    /// Extent, which a decoder has already checked equals the render target's — Vulkan renders one
    /// framebuffer at one extent.
    pub width: u32,
    /// See [`width`](Self::width).
    pub height: u32,
    /// Bytes per row in the guest buffer; `0` ⇒ tightly packed.
    pub row_pitch: u32,
    /// `Some(colour)` ⇒ this attachment's `loadOp` is CLEAR. `None` ⇒ LOAD: it is seeded from its own
    /// guest pages before the pass, because the app may be reading what it previously wrote there.
    pub clear: Option<[f32; 4]>,
    /// This attachment's blend equation, in the `raster_flags` bit layout (only the blend sub-fields
    /// are read). Per attachment because `independentBlend` is advertised.
    pub blend_flags: u32,
    /// This attachment's colour write mask, in the `color_write_mask` packing. Per attachment
    /// because `glColorMaski` is core in GL 3.0.
    pub write_mask: u32,
}

/// One segment of a batched guest render pass (ABI 0.24 — see
/// [`HostGpu::render_forwarded_batch_present`]). `bg` is that segment's own clear colour: only a
/// pass's FIRST segment ever owns a clear, but the field is carried per segment because the wire
/// does — each sub-payload is a complete forwarded submit, and folding them into a shared value here
/// would be the host inventing a fact the guest did not send.
pub struct BatchSegment<'a> {
    pub bg: [f32; 4],
    pub draw: ForwardedDraw<'a>,
}

/// One vertex attribute: what the vertex shader reads at `location`, its format, and its byte
/// offset within a vertex. Formats are the wire's `infinigpu_abi::wire::vk_vformat` u32 (mapped by
/// [`map_vformat`]) so this public API needn't depend on ash — same discipline as [`topology`].
///
/// [`topology`]: ForwardedDraw::topology
#[derive(Clone, Copy, Default)]
pub struct VertexAttr {
    pub location: u32,
    /// Wire `vk_vformat` u32.
    pub format: u32,
    /// Byte offset within one element of the attribute's STREAM — one vertex normally, one INSTANCE
    /// when [`per_instance`](Self::per_instance) is set.
    pub offset: u32,
    /// ABI 0.23 (`attr_flags::PER_INSTANCE`): fetch this attribute from the per-INSTANCE stream
    /// ([`Geometry::instance_data`], binding 1, `VK_VERTEX_INPUT_RATE_INSTANCE`) instead of the
    /// per-vertex one. `false` ⇒ binding 0, which is what every attribute on this wire meant before.
    ///
    /// The host used to build one binding at `VK_VERTEX_INPUT_RATE_VERTEX` unconditionally, so an
    /// app's per-instance data was read once per VERTEX starting at element 0 — every instance got the
    /// first one's values.
    pub per_instance: bool,
}

/// One draw in a forwarded command list — a `vkCmdDraw`/`vkCmdDrawIndexed` with its own viewport and
/// clip rect.
#[derive(Clone, Copy)]
pub struct DrawCmd {
    /// `vertex_count` (non-indexed) or `index_count` (indexed, i.e. [`Geometry::index_data`] set).
    pub count: u32,
    /// Instance count; `0` is treated as `1`.
    pub instance_count: u32,
    /// `first_vertex` (non-indexed) or `first_index` (indexed).
    pub first: u32,
    /// Added to every index before the vertex fetch (indexed only). Signed.
    pub vertex_offset: i32,
    /// Viewport `(x, y, w, h)` in pixels; `w == 0.0` ⇒ the full render target.
    pub viewport: [f32; 4],
    /// Scissor `(x, y, w, h)` in pixels (ABI 0.17); `w == 0` ⇒ **no scissor**, clip to the full render
    /// target — the same convention `viewport[2] == 0` uses, so a zeroed rect is the pre-0.17
    /// full-frame behaviour. `x`/`y` are signed (a guest `VkOffset2D`) and clamped non-negative when
    /// applied. Per-draw, like the viewport: Cogl changes its clip between draws of one pass, and
    /// without it clipped content bled outside its clip rectangle (item-6).
    pub scissor: [i32; 4],
    /// Viewport depth range `(minDepth, maxDepth)` (ABI 0.22) — the guest's `glDepthRange`. `None` ⇒
    /// the pre-0.22 `(0.0, 1.0)`, which is what every host viewport hardcoded before this existed.
    ///
    /// It remaps NDC z into the depth buffer (`z_window = min + z_ndc * (max - min)`), so it decides
    /// which fragments win the depth test. Per-DRAW, like the viewport rect and the scissor: a
    /// `vkCmdSetViewport` between two draws does not split a guest segment, so two draws in ONE submit
    /// may carry different ranges — precisely the shape Cogl's `depth-test` uses to make its
    /// nearest-by-depth rectangle the farthest by range.
    pub depth_range: Option<[f32; 2]>,
    /// `firstInstance` (ABI 0.23) — the first instance index, which offsets the fetch from every
    /// [`VertexAttr::per_instance`] attribute and is the base of `gl_InstanceIndex`. `0` is both the
    /// default and what this host passed to `cmd_draw` before the field existed.
    ///
    /// GTK4's GSK renderer draws every operation of a frame as `vkCmdDraw(6, n_ops, 0, op_index)` with
    /// the operation's geometry in per-instance attributes, so this IS the operation selector.
    pub first_instance: u32,
}

/// Depth-test state for a forwarded mesh (Phase-2d). Applies to the whole draw list. When present
/// with `test` or `write` set, the render pass gains a depth attachment and the pipeline a
/// depth-stencil state — hidden-surface removal for real 3D scenes. `None`/all-off ⇒ no depth
/// attachment (the 2D / painter's-order path, unchanged).
#[derive(Clone, Copy)]
pub struct DepthState {
    /// Enable the depth test (compare each fragment against the depth buffer).
    pub test: bool,
    /// Write passing fragments' depth back to the buffer.
    pub write: bool,
    /// Wire compare-op (`infinigpu_abi::wire::depth_compare`); mapped by [`map_compare`].
    pub compare: u32,
    /// **DEPTH RESIDENCY** (ABI 0.21, `depth_flags::LOAD`): this submit must `LOAD` the depth
    /// attachment the host already holds for its render target instead of clearing it to the far plane.
    ///
    /// It is what makes depth survive a guest render-pass BOUNDARY. ABI 0.18's pass residency keeps
    /// depth only within one pass (a `PassLoad::Resident` segment), and Cogl opens a new render pass for
    /// every depth-state change — so the draw that should occlude and the draw it should occlude landed
    /// in two passes, each of which cleared depth first. `false` ⇒ clear, the pre-0.21 behaviour.
    ///
    /// A request, not a promise: the host honours it only while it genuinely still holds that target's
    /// depth image (`SizedScratch::depth_valid`), and otherwise clears — loading an undefined depth
    /// image would be worse than the bug this fixes.
    pub load: bool,
}

impl DepthState {
    /// Whether a depth attachment is needed (a pure no-op depth state needs none).
    fn attachment_needed(&self) -> bool {
        self.test || self.write
    }
}

/// Real mesh geometry forwarded from the guest: one interleaved vertex buffer (binding 0) with a
/// `vertex_stride` + `attrs` layout, an optional index buffer, and an ordered list of draws. Borrows
/// the CPU-side bytes; the host uploads them to a GPU buffer just before the draw. This is the
/// "make a real mesh render" payload (Phase-2b) — everything the fixed built-in triangle path lacks.
pub struct Geometry<'a> {
    /// Interleaved vertex bytes (binding 0). Empty is invalid when the draw list is non-empty.
    pub vertex_data: &'a [u8],
    /// Bytes per vertex (binding 0 stride). Must be non-zero when `vertex_data` is non-empty.
    pub vertex_stride: u32,
    /// PER-INSTANCE vertex bytes (binding 1, ABI 0.23) — one element per instance, fetched at
    /// `firstInstance + instance`. Empty ⇒ no instance stream (every pre-0.23 payload).
    pub instance_data: &'a [u8],
    /// Bytes per instance (binding 1 stride). `0` ⇒ no instance stream; must be non-zero exactly when
    /// `instance_data` is non-empty. A list may carry ONLY this stream (`vertex_stride == 0`): that is
    /// GSK, whose vertex shader derives its quad corners from `gl_VertexIndex`.
    pub instance_stride: u32,
    /// Vertex-input attribute layout the vertex shader reads. Each attribute names its own stream via
    /// [`VertexAttr::per_instance`].
    pub attrs: &'a [VertexAttr],
    /// Index bytes; empty ⇒ non-indexed draws.
    pub index_data: &'a [u8],
    /// `true` ⇒ 32-bit indices, `false` ⇒ 16-bit.
    pub index_u32: bool,
    /// The draws to replay, in order.
    pub draws: &'a [DrawCmd],
    /// Depth-test state (Phase-2d); `None` ⇒ no depth buffer (2D / painter's order).
    pub depth: Option<DepthState>,
    /// Push-constant bytes (Phase-2c) — a transform block (e.g. an MVP `mat4`) the shaders read via
    /// `var<push_constant>` / `layout(push_constant)`. Empty ⇒ an empty pipeline layout (no
    /// transform, raw NDC). Applied to the VERTEX|FRAGMENT stages at offset 0 before the draws.
    pub push_constants: &'a [u8],
    /// Sampled textures (Phase-2c). Each one goes to the reflected sampler declared at ITS OWN
    /// [`Texture::desc_id`] `(set, binding)` (ABI 0.19); one whose identity nothing declares is dropped,
    /// which is the normal case — the guest forwards every texture bound in every set, not just the ones
    /// this pipeline samples. Without an identity (or when reflection failed and the layout was
    /// synthesized positionally) the pre-0.19 fallback applies: texture `i` → the `i`-th declared
    /// sampler, i.e. a sampled image at `tex_binding + 2i` and a sampler at `tex_binding + 2i + 1`,
    /// matching consecutive WGSL `texture_2d`/`sampler` pairs — the layout a real material shader
    /// (albedo/normal/roughness/…) uses. Empty ⇒ untextured. Capped at [`MAX_TEXTURES`].
    pub textures: &'a [Texture<'a>],
    /// Base binding of texture 0's sampled image on the POSITIONAL fallback (its sampler is at
    /// `tex_binding + 1`; texture `i` at `tex_binding + 2i` / `+ 2i + 1`). `0` ⇒ image@0 / sampler@1 (the
    /// pre-UBO default). Non-zero lets a UBO and the textures share set 0 at distinct bindings. Ignored
    /// when `textures` is empty, and ignored per-texture once [`Texture::desc_id`] carries the real
    /// identity (ABI 0.19) — it only still drives the legacy set-0 layout synthesis.
    pub tex_binding: u32,
    /// Uniform buffers (Phase-2c) bound at descriptor set 0, each at its own `binding` (VERTEX|FRAGMENT),
    /// for a shader's `var<uniform>` blocks. Empty ⇒ no UBOs. ABI 0.14 carries SEVERAL — zink's
    /// fixed-function path needs an MVP@0 for the VS AND a colour@4 for the FS, and dropping either
    /// collapses gl_Position. Composes with `textures`/`storage` in the same set at distinct bindings.
    ///
    /// A BORROWED slice, like every other payload field on this struct. It was an owned `Vec`, which
    /// bought nothing — the elements are `Copy` borrows into memory the caller already owns for the
    /// whole submit — and cost one heap allocation per segment per frame on the hot path, in the same
    /// function that goes to lengths to borrow everything else. The device materialises it beside its
    /// texture view (`uniforms_view()`) and hands the slice in, exactly as it does for `textures`.
    pub uniforms: &'a [UniformBlock<'a>],
    /// One READ-ONLY storage buffer (Phase-2c SSBO) bound at descriptor set 0 binding `storage.binding`
    /// (VERTEX|FRAGMENT), for a shader's `var<storage>` block (a DXVK structured/raw SRV, a skinning
    /// palette, per-instance data). `None` ⇒ no SSBO. Composes with the UBO + textures in the same set
    /// at a distinct binding. Never written back (a shader write is discarded — read-only scope).
    pub storage: Option<StorageBlock<'a>>,
    /// Static fixed-function rasterization + blend state (Phase-2d-A5) as an
    /// `VkPolygonMode` for this mesh (ABI 0.28) — `0` FILL / `1` LINE / `2` POINT, the enum values
    /// verbatim. `0` is what every pre-0.28 payload meant, so an older or bufferless draw rasterizes
    /// filled exactly as before. Baked into the pipeline, so it is part of the [`PipelineKey`].
    pub polygon_mode: u32,
    /// [`infinigpu_abi::wire::input_flags`] bitfield (ABI 0.30): primitive restart, for now. `0` ⇒ the
    /// pre-0.30 defaults, so an older or bufferless draw assembles primitives exactly as before. Baked
    /// into the pipeline (`primitiveRestartEnable` lives in the input-assembly state), so it is part of
    /// the [`PipelineKey`].
    pub input_flags: u32,
    /// [`infinigpu_abi::wire::raster_flags`] bitfield: cull mode, front-face winding, alpha-blend
    /// enable. `0` ⇒ cull NONE / front-face CCW / blend off — the state `build_pipeline` hardcoded
    /// before this field, so a bufferless or older draw is unchanged. Baked into the pipeline (keyed
    /// in [`PipelineKey`]), so distinct states get distinct cached pipelines.
    pub raster_flags: u32,
    /// Per-channel colour write enable for the colour attachment (ABI 0.17) — plain
    /// `VkColorComponentFlags` bits (R=1, G=2, B=4, A=8), already unpacked from the wire's
    /// `color_write_mask` field, so `0` here genuinely means "write NOTHING" and the pre-0.17 default
    /// arrives as `RGBA`. Baked into the pipeline and keyed in [`PipelineKey`].
    ///
    /// It earns its own field because [`raster_flags`](Self::raster_flags) is out of bits and this
    /// state is orthogonal to blending. Ignoring it is how Cogl's clip-stack scaffolding — untextured
    /// opaque-WHITE geometry, including a full-screen quad, drawn under
    /// `glColorMask(FALSE,FALSE,FALSE,FALSE)` — got composited as solid white over the desktop (item-6).
    pub color_write_mask: u32,
    /// Rect clear `(x, y, w, h)` in pixels (ABI 0.20), already unpacked from the wire's
    /// `clear_x/clear_y/clear_w/clear_h`. `None` (which is what a zero `clear_w` decodes to) ⇒ the
    /// colour attachment's treatment is entirely the submit's load-op, exactly as before this existed.
    ///
    /// `Some` ⇒ the host records a real `vkCmdClearAttachments` for that rectangle, to the frame's
    /// background colour, at the start of the render pass — the guest command it came from, replayed
    /// as itself. The submit always arrives as the LOAD variant when a rect is present, so everything
    /// OUTSIDE the rectangle is preserved; that is the whole point (`zink_clear_texture_dynamic`
    /// clears a sub-box with `loadOp = LOAD`, and Cogl's damage-driven redraw clears only the damaged
    /// region). `x`/`y` are signed (a guest `VkOffset2D`) and clamped into the target when applied.
    pub clear_rect: Option<[i32; 4]>,
    /// **Blend constants** (ABI 0.21) — the guest pipeline's `blendConstants` / its
    /// `vkCmdSetBlendConstants`, i.e. GL's `glBlendColor`. Already resolved from the wire, so `[0.0; 4]`
    /// here means the pre-0.21 default (which is also `VkPipelineColorBlendStateCreateInfo`'s own
    /// default, and what the host silently blended against while this was missing).
    ///
    /// Applied as DYNAMIC state (`vkCmdSetBlendConstants`), NOT baked into the pipeline — so it is
    /// deliberately absent from [`PipelineKey`]. Cogl changes `glBlendColor` between draws; baking it
    /// would fork the pipeline cache per constant colour for no benefit.
    ///
    /// Without it, every `VK_BLEND_FACTOR_CONSTANT_*` in the ABI-0.15 blend equation — which
    /// [`raster_flags`](Self::raster_flags) has forwarded faithfully all along — evaluated against
    /// `(0,0,0,0)` and collapsed to black. Cogl's `blend-strings` case is exactly that: `raster_flags`
    /// `0x401400ac` (srcColor `CONSTANT_COLOR`, dstColor `ZERO`) rendering `#000000` for `#404040`.
    pub blend_constants: [f32; 4],
}

/// Max sampled textures a single forwarded draw may bind, across every descriptor set it carries.
///
/// 32 is the OpenGL 3.1 combined minimum — `GL_MAX_TEXTURE_IMAGE_UNITS >= 16` in the fragment stage
/// and 16 more in the vertex stage — and it is what the guest ICD advertises as
/// `maxDescriptorSetSampledImages` and enforces as `INFINIGPU_MAX_SET_TEXTURES`. The two constants
/// are the same number by intent: this one is the trust boundary, the guest's is the producer, and a
/// host that accepted fewer than the guest may legally send would drop a material shader's last
/// textures at the decode instead of at the draw. The device decode enforces it fail-closed.
pub const MAX_TEXTURES: usize = 32;

/// Max bytes a single forwarded storage buffer (SSBO) may carry. Deliberately far larger than the UBO's
/// 64 KiB cap — Vulkan guarantees `maxStorageBufferRange` ≥ 128 MiB, and real SSBO content (skinning
/// palettes, per-instance arrays, DXVK structured buffers) routinely exceeds 64 KiB. 16 MiB comfortably
/// covers that while staying under the whole-payload ceiling (`MAX_CMD_BYTES`). Enforced identically at
/// the device decode, this host reject, and the guest clamp.
pub const MAX_SSBO_BYTES: usize = 16 * 1024 * 1024;

/// A forwarded uniform buffer (Phase-2c): a declared descriptor-set-0 binding + the raw bytes the host
/// uploads into a `UNIFORM_BUFFER` for the shader's `var<uniform>` block to read (VERTEX|FRAGMENT).
#[derive(Clone, Copy)]
pub struct UniformBlock<'a> {
    /// Descriptor SET the guest bound this UBO at (ABI 0.31). `None` ⇒ no set on the wire, and the
    /// host falls back to routing by binding number alone — the pre-0.31 behaviour, which picks the
    /// lowest set declaring that binding and is only right when no two sets share one. An in-process
    /// caller that has one set means set 0 and can leave this `None`.
    pub set: Option<u32>,
    /// Binding this UBO occupies. Within set 0 it must differ from the texture's image/sampler bindings.
    pub binding: u32,
    /// The uniform bytes (host uploads verbatim; std140 layout is the shader author's concern).
    pub bytes: &'a [u8],
}

/// A forwarded READ-ONLY storage buffer (Phase-2c SSBO): a declared descriptor-set-0 binding + the raw
/// bytes the host uploads into a `STORAGE_BUFFER` for the shader's `var<storage>` block to read
/// (VERTEX|FRAGMENT). std430 layout is the shader author's concern (opaque bytes host-side); never
/// written back.
#[derive(Clone, Copy)]
pub struct StorageBlock<'a> {
    /// Descriptor-set-0 binding this SSBO occupies (must differ from the UBO + texture bindings).
    pub binding: u32,
    /// The storage bytes (host uploads verbatim).
    pub bytes: &'a [u8],
}

/// Sampler configuration for a forwarded [`Texture`].
///
/// Addressing is **per axis** since ABI 0.21: `repeat`/`clamp_to_border` describe U (s) and
/// `repeat_v`/`clamp_to_border_v` describe V (t). The wire's `WRAP_V` marker is already resolved by the
/// time a `SamplerCfg` exists — an older texdesc arrives here with the V pair equal to the U pair, which
/// is what one shared mode always meant. An in-process caller that sets only the U pair gets
/// `Default`'s `false, false` on V, i.e. clamp-to-edge; set both pairs to describe a wrapped texture.
#[derive(Clone, Copy, Default)]
pub struct SamplerCfg {
    /// Linear **magnification** filtering; `false` ⇒ nearest. Before ABI 0.29 this drove both filters.
    pub linear: bool,
    /// Linear **minification** filtering (ABI 0.29). `None` ⇒ mirror [`linear`](Self::linear), which is
    /// what one shared bit meant before the filters were split, and what an in-process caller that has
    /// no opinion about minification wants.
    ///
    /// An `Option` rather than the resolved-at-decode `bool` used for [`repeat_v`](Self::repeat_v),
    /// because this struct derives `Default` and is built with `..Default::default()` all over the
    /// crate: a plain `bool` would hand every such site `linear_min: false` next to `linear: true` and
    /// quietly turn smooth minification into aliasing. Encoding "mirror" in the type makes the default
    /// the correct answer instead of a trap. Read it through [`min_filter_linear`](Self::min_filter_linear).
    pub linear_min: Option<bool>,
    /// Repeat/wrap addressing on **U (s)**; `false` ⇒ clamp-to-edge. Ignored when [`clamp_to_border`](Self::clamp_to_border).
    pub repeat: bool,
    /// Clamp-to-border addressing on **U (s)** (ABI 0.15) — overrides `repeat`. Samples outside `[0,1)`
    /// return the [`border`](Self::border) colour rather than the edge texel (shadow maps, decal atlases).
    pub clamp_to_border: bool,
    /// Border-colour preset when clamping to border: one of the `sampler_flags::BORDER_*` values
    /// (0 = transparent black, 1 = opaque black, 2 = opaque white). **Not** per-axis — Vulkan carries one
    /// `borderColor` per sampler, so it serves whichever axes clamp to border.
    pub border: u8,
    /// Repeat/wrap addressing on **V (t)** (ABI 0.21). Independent of `repeat`: Cogl's `wrap-modes`
    /// conformance case builds `(GL_REPEAT, GL_CLAMP_TO_EDGE)` samplers and its mirror, and one shared
    /// mode wrongly repeated T.
    pub repeat_v: bool,
    /// Clamp-to-border addressing on **V (t)** (ABI 0.21) — overrides `repeat_v`.
    pub clamp_to_border_v: bool,
}

impl SamplerCfg {
    /// The minification filter to apply: its own setting when the guest expressed one, else the
    /// magnification filter (the pre-ABI-0.29 one-filter-for-both behaviour).
    pub const fn min_filter_linear(&self) -> bool {
        match self.linear_min {
            Some(l) => l,
            None => self.linear,
        }
    }
}

/// The `(magFilter, minFilter)` pair a host `VkSampler` should carry. Split since ABI 0.29 — GL keeps
/// `GL_TEXTURE_MAG_FILTER` and `GL_TEXTURE_MIN_FILTER` independent, and deriving both from `magFilter`
/// aliased every minified texture. Both guest-driven sampler-creation sites share this.
fn map_sampler_filters(s: &SamplerCfg) -> (vk::Filter, vk::Filter) {
    const fn f(linear: bool) -> vk::Filter {
        if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST }
    }
    (f(s.linear), f(s.min_filter_linear()))
}

/// A sampled texture forwarded from the guest: tightly-packed pixels (`width*height*format_bpp(format)`
/// bytes) + a pixel `format` + a sampler config. The host uploads the pixels to a device-local image in
/// that `format`, transitions it to shader-read, and binds it (plus a sampler) through a descriptor set
/// for the fragment shader to `textureSample`. ABI 0.16 lifted this from RGBA8-only to the GLES3 sampled
/// families (float / RG / single-channel); `format == R8G8B8A8_UNORM` reproduces the historical path.
#[derive(Clone, Copy)]
pub struct Texture<'a> {
    pub width: u32,
    pub height: u32,
    /// Tightly-packed pixels, `width*height*format_bpp(format)` bytes.
    pub rgba: &'a [u8],
    /// The pixel format of `rgba` (the image is created + viewed in this format). Use
    /// [`vk::Format::R8G8B8A8_UNORM`] for the classic RGBA8 texture.
    pub format: vk::Format,
    pub sampler: SamplerCfg,
    /// The descriptor `(set, binding)` the GUEST bound this texture at (ABI 0.19), when the wire
    /// carried it (`sampler_flags::DESC_IDENTITY`). `None` ⇒ no identity — a pre-0.19 payload or an
    /// in-process caller that doesn't bind through descriptor sets — and the frame falls back to the
    /// historical positional pairing (texture `i` → the `i`-th declared sampler).
    ///
    /// The identity is what makes the routing correct: the guest forwards every texture bound in every
    /// set, the pipeline samples only some of them, and under positional routing one unsampled texture
    /// shifted every later one onto the wrong sampler — the GNOME desktop background quad sampling a
    /// 48x48 icon atlas magnified over 1920x1080 (item-6).
    pub desc_id: Option<(u32, u32)>,
    /// Component swizzle for the sampled image view (ABI 0.20) — the guest's
    /// `VkImageViewCreateInfo::components`, already mapped from the wire's
    /// [`tex_swizzle`](infinigpu_abi::wire::tex_swizzle) word. The all-zero `VkComponentMapping`
    /// (`IDENTITY` on all four channels) ⇒ sample every channel unchanged, the pre-0.20 behaviour.
    ///
    /// zink puts EVERY GL swizzle here, so this is how `GL_ALPHA`/`GL_LUMINANCE` — which it emulates as
    /// an `R8`/`RG8` image plus a swizzle — sample the right channels at all, and how an alpha-less
    /// texture gets its `A = 1` (`zink_clamp_void_swizzle`) instead of sampling a junk alpha byte;
    /// mutter's RGB background image is exactly that case.
    ///
    /// It is part of [`tex_key`], not just of the view: two views of the SAME pixels with different
    /// swizzles are different textures, and a cache keyed on content alone would hand the second one
    /// the first one's view.
    pub swizzle: vk::ComponentMapping,
    /// Byte distance between consecutive rows of [`rgba`](Self::rgba) (ABI 0.27); `0` ⇒ tightly
    /// packed, which is what every caller before 0.27 meant and what an in-process caller that lays
    /// its own pixels out should keep passing.
    ///
    /// A non-zero pitch means the rows carry PADDING, and `rgba` is then `row_pitch * rows` bytes, not
    /// `width * height * bpp`. The upload hands it to `VkBufferImageCopy::bufferRowLength` (converted
    /// to texels), so nothing is repacked on either side. This is how a GL client's window buffer —
    /// somebody else's DRM allocation, row-aligned to 256 B — reaches the sampler at all.
    pub row_pitch: u32,
    /// A stable name for the SOURCE BUFFER these pixels live in, when one exists: the guest blob the
    /// texture is referenced from, which keeps its identity across frames while its CONTENT changes
    /// every frame. `None` ⇒ the pixels are inline / owned by the caller and have no identity beyond
    /// themselves.
    ///
    /// **This is what makes the resident-texture cache work for a compositor at all.** Keyed on
    /// content alone the cache misses BY CONSTRUCTION whenever the screen moves — live, 7940 misses
    /// against 23023 hits, each one a fresh `VkImage` + device-local allocation + view + sampler +
    /// staging buffer for ~9 MiB of window, and each one growing the cache until
    /// [`MAX_CACHED_TEX_BYTES`] bulk-evicts it (about every 57 misses) and takes the genuinely static
    /// glyph atlases down with it, so the miss stream never ends. With an identity the same window
    /// keeps ONE image across frames and a changed frame is a copy into it, not a new one.
    ///
    /// Identity does **not** weaken the "never serve stale pixels" contract: the entry still carries
    /// the content hash of what is actually in the image, and a mismatch re-uploads. The identity
    /// decides *which image to reuse*; the hash still decides *whether its pixels are current*.
    /// A guest that frees a blob and puts a different one at the same address is therefore safe too —
    /// the content differs, so it re-uploads.
    pub ident: Option<u64>,
}

/// Map a wire [`tex_swizzle`](infinigpu_abi::wire::tex_swizzle) word (ABI 0.20) → `VkComponentMapping`
/// for a sampled image view. The host owns the ash types, so the device crate calls this instead of
/// naming `vk::ComponentSwizzle`. Each byte is a `VkComponentSwizzle` value verbatim, so `0` is
/// `IDENTITY` on all four channels — the correct no-op for a pre-0.20 payload or a zero-filled texdesc.
/// An out-of-range code degrades to `IDENTITY` for that channel; the device decoder already fails the
/// submit closed on one (`tex_swizzle::is_valid`), so this is only reachable for an in-process caller.
pub fn map_tex_swizzle(word: u32) -> vk::ComponentMapping {
    use infinigpu_abi::wire::tex_swizzle as TS;
    // Both spellings of "no swizzle" collapse to ONE mapping: the zero word the guest normalizes to,
    // and the explicit `(R, G, B, A)` a peer that forwards Mesa's canonicalized `vk_image_view::swizzle`
    // verbatim would send. They describe the same view, and `tex_key` folds this mapping in — so
    // letting them differ here would cache every unswizzled texture twice.
    if TS::is_identity(word) {
        return vk::ComponentMapping::default();
    }
    fn chan(code: u32) -> vk::ComponentSwizzle {
        use infinigpu_abi::wire::tex_swizzle as TS;
        match code {
            TS::ZERO => vk::ComponentSwizzle::ZERO,
            TS::ONE => vk::ComponentSwizzle::ONE,
            TS::R => vk::ComponentSwizzle::R,
            TS::G => vk::ComponentSwizzle::G,
            TS::B => vk::ComponentSwizzle::B,
            TS::A => vk::ComponentSwizzle::A,
            _ => vk::ComponentSwizzle::IDENTITY,
        }
    }
    vk::ComponentMapping {
        r: chan(TS::channel(word, TS::R_SHIFT)),
        g: chan(TS::channel(word, TS::G_SHIFT)),
        b: chan(TS::channel(word, TS::B_SHIFT)),
        a: chan(TS::channel(word, TS::A_SHIFT)),
    }
}

/// Map a wire [`infinigpu_abi::wire::tex_format`] tag → `VkFormat` for a sampled texture (ABI 0.16).
/// The host owns the ash types, so the device crate calls this instead of naming `vk::Format`. Unknown
/// tags fall back to `R8G8B8A8_UNORM` (the device decoder already fail-closed on an unknown tag via its
/// bytes-per-pixel==0 check, so this fallback is only ever reached for the historical `0` = RGBA8).
/// Keep in sync with `tex_format::bytes_per_pixel` and [`format_bpp`].
pub fn map_tex_format(tag: u32) -> vk::Format {
    use infinigpu_abi::wire::tex_format as T;
    match tag {
        T::R8_UNORM => vk::Format::R8_UNORM,
        T::R8G8_UNORM => vk::Format::R8G8_UNORM,
        T::R16_SFLOAT => vk::Format::R16_SFLOAT,
        T::R16G16_SFLOAT => vk::Format::R16G16_SFLOAT,
        T::R16G16B16A16_SFLOAT => vk::Format::R16G16B16A16_SFLOAT,
        T::R32_SFLOAT => vk::Format::R32_SFLOAT,
        T::R32G32_SFLOAT => vk::Format::R32G32_SFLOAT,
        T::R32G32B32A32_SFLOAT => vk::Format::R32G32B32A32_SFLOAT,
        T::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_SRGB,
        T::B10G11R11_UFLOAT => vk::Format::B10G11R11_UFLOAT_PACK32,
        T::A2B10G10R10_UNORM => vk::Format::A2B10G10R10_UNORM_PACK32,
        T::E5B9G9R9_UFLOAT => vk::Format::E5B9G9R9_UFLOAT_PACK32,
        T::R8G8B8A8_SNORM => vk::Format::R8G8B8A8_SNORM,
        T::B8G8R8A8_UNORM => vk::Format::B8G8R8A8_UNORM,
        T::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_SRGB,
        // ABI 0.21 — the `GL_EXT_texture_norm16` trio. Every one is a plain uncompressed UNORM the
        // A5000 supports as SAMPLED + COLOR_ATTACHMENT + BLEND + linear-filterable, so uploading and
        // sampling them is the same code path as the existing formats; the only thing that had to be
        // got right is the byte size (2/4/8), which `tex_format::bytes_per_pixel` owns and
        // `format_bpp` below mirrors.
        T::R16_UNORM => vk::Format::R16_UNORM,
        T::R16G16_UNORM => vk::Format::R16G16_UNORM,
        T::R16G16B16A16_UNORM => vk::Format::R16G16B16A16_UNORM,
        // ABI 0.25 — the two families behind desktop GL 3.0/3.1 (`EXT_texture_integer` and
        // `ARB_texture_compression_rgtc`, conjuncts of Mesa's ver_3_0 gate at version.c:287 and :281).
        //
        // The RGBA32 integer pair are ordinary 16 B/px images to CREATE and to UPLOAD, but they are NOT
        // ordinary to RENDER INTO: `clear_color_value` below must use the uint32/int32 arm of
        // VkClearColorValue (a float32 clear on an integer attachment is undefined behaviour, not a
        // wrong colour) and blending must be disabled. Both are keyed off `tex_format::is_integer`.
        T::R32G32B32A32_UINT => vk::Format::R32G32B32A32_UINT,
        T::R32G32B32A32_SINT => vk::Format::R32G32B32A32_SINT,
        // The BC/RGTC family is sampled-only and, uniquely, has no bytes-per-PIXEL: `format_bpp`
        // returns 0 for these and every size must come from `tex_format::image_bytes`, which rounds up
        // to whole 4x4 blocks. The A5000 decodes them in its texture unit; the host never compresses
        // anything, it just uploads the app's pre-compressed blocks verbatim.
        T::BC4_UNORM => vk::Format::BC4_UNORM_BLOCK,
        T::BC4_SNORM => vk::Format::BC4_SNORM_BLOCK,
        T::BC5_UNORM => vk::Format::BC5_UNORM_BLOCK,
        T::BC5_SNORM => vk::Format::BC5_SNORM_BLOCK,
        _ => vk::Format::R8G8B8A8_UNORM,
    }
}

/// `true` for a pure-integer colour format (the ABI 0.25 RGBA32_UINT/SINT pair). Two Vulkan rules hang
/// off this and both are hard requirements rather than polish: the clear value must come from the
/// `uint32`/`int32` arm of `VkClearColorValue`, and blending must be off.
fn is_integer_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R32G32B32A32_UINT | vk::Format::R32G32B32A32_SINT
    )
}

/// `true` for a block-compressed format, for which [`format_bpp`] is meaningless and returns 0.
fn is_compressed_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::BC4_UNORM_BLOCK
            | vk::Format::BC4_SNORM_BLOCK
            | vk::Format::BC5_UNORM_BLOCK
            | vk::Format::BC5_SNORM_BLOCK
    )
}

/// The clear value for a colour attachment of `format`, from the wire's `f32` background.
///
/// For every normalized/float format this is the `float32` arm, exactly as before. For a PURE-INTEGER
/// attachment it must not be: the Vulkan spec ties the active arm of the `VkClearColorValue` union to
/// the attachment's numeric type, and using `float32` on an integer attachment is undefined behaviour —
/// it is not merely a wrong colour, so it cannot be left to "close enough". The wire carries the clear
/// as four floats (it predates integer targets and GL itself hands `glClearBufferuiv` values through a
/// separate entry point), so convert: GL's own rule for clearing an integer buffer is that the value is
/// taken verbatim, hence a straight truncating cast rather than a 0..1 scale.
fn clear_color_value(format: vk::Format, bg: [f32; 4]) -> vk::ClearColorValue {
    if format == vk::Format::R32G32B32A32_UINT {
        vk::ClearColorValue {
            uint32: [
                bg[0] as u32,
                bg[1] as u32,
                bg[2] as u32,
                bg[3] as u32,
            ],
        }
    } else if format == vk::Format::R32G32B32A32_SINT {
        vk::ClearColorValue {
            int32: [
                bg[0] as i32,
                bg[1] as i32,
                bg[2] as i32,
                bg[3] as i32,
            ],
        }
    } else {
        vk::ClearColorValue { float32: bg }
    }
}

/// Wire `vk_topology` u32 → `VkPrimitiveTopology`. The tag is bounded by
/// [`infinigpu_abi::wire::vk_topology::MAX`] at the decode boundary, so the catch-all arm is
/// unreachable from the wire — it stands for an in-process caller.
fn map_topology(t: u32) -> vk::PrimitiveTopology {
    // Keep in sync with `infinigpu_abi::wire::vk_topology`. TRIANGLE_FAN matters in particular:
    // Clutter/Cogl draws every GNOME Shell rectangle as a 4-vertex fan, and replaying that as a
    // TRIANGLE_LIST yields one triangle — a full-screen quad became half a screen split along its
    // diagonal. An unknown tag still falls back to TRIANGLE_LIST rather than failing the frame.
    match t {
        1 => vk::PrimitiveTopology::TRIANGLE_STRIP,
        2 => vk::PrimitiveTopology::TRIANGLE_FAN,
        3 => vk::PrimitiveTopology::POINT_LIST,
        4 => vk::PrimitiveTopology::LINE_LIST,
        5 => vk::PrimitiveTopology::LINE_STRIP,
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

/// Wire `vk_vformat` u32 → `VkFormat` for a vertex attribute. The tag is bounded by
/// [`infinigpu_abi::wire::vk_vformat::MAX`] at the decode boundary, so the catch-all arm below is
/// unreachable from the wire — it stands for an in-process caller and picks the widest float rather
/// than panicking.
fn map_vformat(f: u32) -> vk::Format {
    use infinigpu_abi::wire::vk_vformat as V;
    match f {
        V::R32_SFLOAT => vk::Format::R32_SFLOAT,
        V::R32G32_SFLOAT => vk::Format::R32G32_SFLOAT,
        V::R32G32B32_SFLOAT => vk::Format::R32G32B32_SFLOAT,
        V::R8G8B8A8_UNORM => vk::Format::R8G8B8A8_UNORM,
        V::R32_UINT => vk::Format::R32_UINT,
        // ABI 0.26: the integer and 16-bit families. A vertex attribute's format is not cosmetic —
        // Vulkan requires its numeric type to match the shader input's, so an `ivec4` input fed a
        // float format reads garbage. Before these existed the guest had to forward every one of them
        // as RGBA32F, which is exactly that mismatch (and, guest-side, a size lie that cost the
        // device — see the note on `vk_vformat`).
        V::R32_SINT => vk::Format::R32_SINT,
        V::R32G32_UINT => vk::Format::R32G32_UINT,
        V::R32G32_SINT => vk::Format::R32G32_SINT,
        V::R32G32B32_UINT => vk::Format::R32G32B32_UINT,
        V::R32G32B32_SINT => vk::Format::R32G32B32_SINT,
        V::R32G32B32A32_UINT => vk::Format::R32G32B32A32_UINT,
        V::R32G32B32A32_SINT => vk::Format::R32G32B32A32_SINT,
        V::R16G16_SFLOAT => vk::Format::R16G16_SFLOAT,
        V::R16G16B16A16_SFLOAT => vk::Format::R16G16B16A16_SFLOAT,
        V::R16G16_SINT => vk::Format::R16G16_SINT,
        V::R16G16B16A16_SINT => vk::Format::R16G16B16A16_SINT,
        V::R16G16_UINT => vk::Format::R16G16_UINT,
        V::R16G16B16A16_UINT => vk::Format::R16G16B16A16_UINT,
        V::R16G16_UNORM => vk::Format::R16G16_UNORM,
        V::R16G16B16A16_UNORM => vk::Format::R16G16B16A16_UNORM,
        V::R16G16_SNORM => vk::Format::R16G16_SNORM,
        V::R16G16B16A16_SNORM => vk::Format::R16G16B16A16_SNORM,
        V::R8G8B8A8_SNORM => vk::Format::R8G8B8A8_SNORM,
        V::R8G8B8A8_UINT => vk::Format::R8G8B8A8_UINT,
        V::R8G8B8A8_SINT => vk::Format::R8G8B8A8_SINT,
        V::B8G8R8A8_UNORM => vk::Format::B8G8R8A8_UNORM,
        V::A2B10G10R10_UNORM_PACK32 => vk::Format::A2B10G10R10_UNORM_PACK32,
        _ => vk::Format::R32G32B32A32_SFLOAT,
    }
}

/// The depth attachment format used for forwarded meshes (Phase-2d). `D32_SFLOAT` is required to be
/// supported as a depth attachment by every Vulkan implementation, so no format-support query is
/// needed.
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

/// Wire `depth_compare` u32 → `VkCompareOp`. Unknown values fall back to `LESS_OR_EQUAL` (the
/// conventional default for a `[0,1]`, 1.0-cleared depth buffer): a fail-safe that still does
/// sensible hidden-surface removal rather than erroring.
fn map_compare(c: u32) -> vk::CompareOp {
    use infinigpu_abi::wire::depth_compare as C;
    match c {
        C::NEVER => vk::CompareOp::NEVER,
        C::LESS => vk::CompareOp::LESS,
        C::EQUAL => vk::CompareOp::EQUAL,
        C::LESS_OR_EQUAL => vk::CompareOp::LESS_OR_EQUAL,
        C::GREATER => vk::CompareOp::GREATER,
        C::NOT_EQUAL => vk::CompareOp::NOT_EQUAL,
        C::GREATER_OR_EQUAL => vk::CompareOp::GREATER_OR_EQUAL,
        C::ALWAYS => vk::CompareOp::ALWAYS,
        _ => vk::CompareOp::LESS_OR_EQUAL,
    }
}

/// Map a [`wire::raster_flags`](infinigpu_abi::wire::raster_flags) cull sub-field to `VkCullModeFlags`.
/// Unknown values fall back to `NONE` (render everything) — fail-safe: a bad flag never hides geometry.
fn map_cull_mode(rf: u32) -> vk::CullModeFlags {
    use infinigpu_abi::wire::cull_mode as C;
    match infinigpu_abi::wire::raster_flags::cull(rf) {
        C::FRONT => vk::CullModeFlags::FRONT,
        C::BACK => vk::CullModeFlags::BACK,
        C::FRONT_AND_BACK => vk::CullModeFlags::FRONT_AND_BACK,
        _ => vk::CullModeFlags::NONE,
    }
}

/// Map a wire blend-factor sub-field (a `VkBlendFactor` value stored directly, ABI 0.15) to
/// `vk::BlendFactor`. The guest only packs the basic factors `VK_BLEND_FACTOR_ZERO`..
/// `ONE_MINUS_SRC1_ALPHA` (0–18); anything outside that range is a malformed wire, so fall back to
/// the supplied default rather than trusting `from_raw` on a bad value.
fn map_blend_factor(v: u32, default: vk::BlendFactor) -> vk::BlendFactor {
    if v <= vk::BlendFactor::ONE_MINUS_SRC1_ALPHA.as_raw() as u32 {
        vk::BlendFactor::from_raw(v as i32)
    } else {
        default
    }
}

/// Map a wire blend-op sub-field (a basic `VkBlendOp` value stored directly, ABI 0.15) to
/// `vk::BlendOp`. Only ADD/SUBTRACT/REVERSE_SUBTRACT/MIN/MAX (0–4) are representable; advanced
/// (`_EXT`) ops are never packed by the guest, so out-of-range ⇒ the supplied default.
fn map_blend_op(v: u32, default: vk::BlendOp) -> vk::BlendOp {
    if v <= vk::BlendOp::MAX.as_raw() as u32 {
        vk::BlendOp::from_raw(v as i32)
    } else {
        default
    }
}

/// Bytes per texel for the color formats the forwarded render path can target (roadmap item 9). The
/// scanout is RGBA8 (4 B); GLES3 render targets add fp16 (8 B) and single/dual-channel variants.
/// Unknown formats fall back to 4 (the RGBA8 scanout size) — a safe default for the present path.
fn format_bpp(format: vk::Format) -> u32 {
    match format {
        vk::Format::R8_UNORM | vk::Format::R8_UINT | vk::Format::R8_SINT => 1,
        vk::Format::R8G8_UNORM | vk::Format::R16_UNORM | vk::Format::R16_SFLOAT => 2,
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R32_SFLOAT
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::E5B9G9R9_UFLOAT_PACK32
        // ABI 0.21 norm16 (RG16 is 4 B — keep it beside R16G16_SFLOAT, which it is easy to confuse with).
        | vk::Format::R16G16_UNORM => 4,
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R16G16B16A16_UNORM => 8,
        // ABI 0.25 — the integer pair is the same 16 B/px as the float sibling beside it; they differ
        // only in the clear arm and whether blending is legal, never in size.
        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => 16,
        // Block-compressed formats have NO bytes-per-pixel. Returning the historical `4` fallback for
        // them would size a BC4 upload 8x too large, so they are called out explicitly and return 0 —
        // the value every caller already treats as "fail closed". Use `tex_format::image_bytes` (or
        // `image_bytes_for`) for these.
        vk::Format::BC4_UNORM_BLOCK
        | vk::Format::BC4_SNORM_BLOCK
        | vk::Format::BC5_UNORM_BLOCK
        | vk::Format::BC5_SNORM_BLOCK => 0,
        _ => 4,
    }
}

/// Byte size of a `width` x `height` image in `format`, correct for block-compressed AND uncompressed
/// formats. The compressed arm rounds UP to whole 4x4 blocks, so a 6x6 BC4 image is 2x2 blocks = 32 B
/// rather than the 18 B a `w * h * bpp` would produce.
fn image_bytes_for(format: vk::Format, width: u32, height: u32) -> u64 {
    if is_compressed_format(format) {
        let block = match format {
            vk::Format::BC4_UNORM_BLOCK | vk::Format::BC4_SNORM_BLOCK => 8u64,
            _ => 16u64,
        };
        (width as u64).div_ceil(4) * (height as u64).div_ceil(4) * block
    } else {
        (width as u64) * (height as u64) * format_bpp(format) as u64
    }
}

/// Byte size of an image whose rows are `row_pitch` bytes apart; `0` ⇒ tightly packed, i.e. exactly
/// [`image_bytes_for`]. A padded image is strictly LARGER than the packed one, so sizing a padded
/// texture with the packed helper under-reads by the padding of every row but the last.
fn image_bytes_pitched_for(format: vk::Format, width: u32, height: u32, row_pitch: u32) -> u64 {
    if row_pitch == 0 {
        return image_bytes_for(format, width, height);
    }
    let rows = if is_compressed_format(format) { (height as u64).div_ceil(4) } else { height as u64 };
    row_pitch as u64 * rows
}

/// Bytes per addressable unit of `format`: the texel for an uncompressed format, the 4x4 block for a
/// compressed one. This is the quantum `VkBufferImageCopy::bufferOffset` must be a multiple of, which
/// is what decides whether a texture's pixels can be copied out of the guest page they sit in
/// directly or have to be staged through a host copy first.
fn format_block_bytes(format: vk::Format) -> u32 {
    if is_compressed_format(format) {
        return match format {
            vk::Format::BC4_UNORM_BLOCK | vk::Format::BC4_SNORM_BLOCK => 8,
            _ => 16,
        };
    }
    format_bpp(format).max(1)
}

/// `VkBufferImageCopy::bufferRowLength` for a source laid out at `row_pitch` bytes per row — in
/// TEXELS, which is what Vulkan counts it in, and `0` for a tightly packed source (the value that
/// tells Vulkan to derive the stride from `imageExtent.width`).
///
/// For a block-compressed format a "row" is a row of 4x4 blocks, so the texel count is
/// `row_pitch / block_bytes * 4`. Returns `0` if the pitch is not a whole number of texels — the
/// decoder rejects that case up front, so reaching it here would mean an in-process caller built an
/// unrepresentable layout, and falling back to packed is the conservative read.
fn buffer_row_length_for(format: vk::Format, row_pitch: u32) -> u32 {
    if row_pitch == 0 {
        return 0;
    }
    if is_compressed_format(format) {
        let block = match format {
            vk::Format::BC4_UNORM_BLOCK | vk::Format::BC4_SNORM_BLOCK => 8u32,
            _ => 16u32,
        };
        if !row_pitch.is_multiple_of(block) {
            return 0;
        }
        (row_pitch / block) * 4
    } else {
        let bpp = format_bpp(format);
        if bpp == 0 || !row_pitch.is_multiple_of(bpp) {
            return 0;
        }
        row_pitch / bpp
    }
}

/// One axis's `(repeat, clamp_to_border)` pair → a `VkSamplerAddressMode`. Clamp-to-border wins over
/// repeat (a sampler cannot do both), matching the wire's documented precedence.
fn map_address_mode(repeat: bool, clamp_to_border: bool) -> vk::SamplerAddressMode {
    if clamp_to_border {
        vk::SamplerAddressMode::CLAMP_TO_BORDER
    } else if repeat {
        vk::SamplerAddressMode::REPEAT
    } else {
        vk::SamplerAddressMode::CLAMP_TO_EDGE
    }
}

/// Map a [`SamplerCfg`]'s addressing to the **per-axis** `VkSamplerAddressMode`s + the matching
/// `VkBorderColor` (ABI 0.15 border, 0.21 per-axis). Returns `(u, v, border_colour)`.
///
/// U and V are independent (ABI 0.21): the guest used to capture only `addressModeU` and the host set
/// all three axes from it, so a `(GL_REPEAT, GL_CLAMP_TO_EDGE)` sampler repeated T as well — Cogl's
/// `wrap-modes` case. **W is deliberately not carried on the wire and is set from U here.** Every
/// infinigpu image is `VK_IMAGE_TYPE_2D` (the guest ICD rejects any other type outright in
/// `GetPhysicalDeviceImageFormatProperties2`) and every sampled view is `VK_IMAGE_VIEW_TYPE_2D`, so a
/// 2D sampler never evaluates an R coordinate and `addressModeW` addresses something that does not
/// exist. Mirroring U keeps the sampler well-defined without inventing state the guest never sent.
///
/// The border colour is a single per-sampler value in Vulkan, so the preset applies to whichever axes
/// clamp to border. When neither does it is unused, and a neutral opaque-black is returned. Both host
/// sampler-creation sites share this.
fn map_sampler_address(
    s: &SamplerCfg,
) -> (vk::SamplerAddressMode, vk::SamplerAddressMode, vk::BorderColor) {
    use infinigpu_abi::wire::sampler_flags as SF;
    let border = if s.clamp_to_border || s.clamp_to_border_v {
        match s.border as u32 {
            SF::BORDER_OPAQUE_WHITE => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            SF::BORDER_OPAQUE_BLACK => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        }
    } else {
        vk::BorderColor::FLOAT_OPAQUE_BLACK
    };
    (
        map_address_mode(s.repeat, s.clamp_to_border),
        map_address_mode(s.repeat_v, s.clamp_to_border_v),
        border,
    )
}

impl<'a> ForwardedDraw<'a> {
    /// The built-in RGB triangle (the embedded [`shaders::TRIANGLE_SPV`], entries
    /// `vs_main`/`fs_main`, 3 vertices, triangle-list) — used to drive the host executor
    /// through the forwarded path with a known-good workload.
    pub fn builtin_triangle() -> Self {
        ForwardedDraw {
            extra_targets: &[],
            vertex_spirv: &shaders::TRIANGLE_SPV,
            vertex_entry: c"vs_main",
            fragment_spirv: &shaders::TRIANGLE_SPV,
            fragment_entry: c"fs_main",
            vertex_count: 3,
            topology: 0, // vk_topology::TRIANGLE_LIST
            geometry: None,
        }
    }
}

/// A GPU render result exported as an OS file descriptor for **zero-copy** hand-off to
/// another process/consumer (a compositor, an encoder, a peer VM's replay). The fd owns
/// its lifetime — it is closed on drop. Preferred handle type is a Linux **dma-buf**;
/// falls back to an opaque fd if the driver doesn't advertise dma-buf export.
pub struct DmaBufExport {
    fd: OwnedFd,
    size: u64,
    handle_type: &'static str,
}

impl DmaBufExport {
    /// The raw fd (borrowed — the [`DmaBufExport`] retains ownership and closes it).
    pub fn raw_fd(&self) -> std::os::fd::RawFd {
        use std::os::fd::AsRawFd;
        self.fd.as_raw_fd()
    }
    /// Size in bytes of the exported allocation.
    pub fn size(&self) -> u64 {
        self.size
    }
    /// `"dma-buf"` or `"opaque-fd"`.
    pub fn handle_type(&self) -> &'static str {
        self.handle_type
    }
}

/// A headless Vulkan device on the physical GPU.
pub struct HostGpu {
    entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    device_name: String,
    driver_name: String,
    driver_id: vk::DriverId,
    /// `VK_KHR_external_memory_fd` loader, present iff the device supports fd export.
    external_fd: Option<ash::khr::external_memory_fd::Device>,
    /// True iff the device also advertises `VK_EXT_external_memory_dma_buf` (→ prefer a
    /// dma-buf handle over an opaque fd when exporting).
    dma_buf_supported: bool,
    /// Fix A: persistent driver pipeline cache passed to `create_graphics_pipelines` (vs. a null
    /// handle) so warm compiles are reused; `null` when caching is disabled.
    pipeline_cache: vk::PipelineCache,
    /// Optional on-disk pipeline-cache blob shared across VM device processes (env
    /// `INFINIGPU_PIPELINE_CACHE_FILE`). Loaded at `open()` to warm-start compiles from other VMs
    /// (attacks the N× redundant-compile cross-VM cost / boot-storm stutter) and merged+saved on
    /// drop. `None` disables the feature (the cache is then process-local, as before).
    pipeline_cache_file: Option<PathBuf>,
    /// Fix A: memoize shader modules + pipelines across submits (env `INFINIGPU_PIPELINE_CACHE`,
    /// default on). Off restores the per-submit compile path for a before/after measurement.
    cache_enabled: bool,
    /// Fix A: the compile-heavy Vulkan objects the 3D submit path would otherwise rebuild every
    /// frame, memoized and reused. Guarded by a `Mutex` (near-uncontended: one submit thread per
    /// device process) so `HostGpu` stays `Sync`.
    obj_cache: Mutex<GpuObjCache>,
    /// Fix B (host): reuse the per-frame alloc-heavy objects (image/memory/view/framebuffer/
    /// readback+persistent map/pool/fence) across submits, keyed by (w,h). Env
    /// `INFINIGPU_SCRATCH_CACHE` (default **on**; `=0` restores the per-frame-alloc path); only
    /// takes effect together with the pipeline cache.
    scratch_enabled: bool,
    /// Keyed by [`ScratchKey`] — see [`scratch_key`] for why the guest TARGET ADDRESS leads the key
    /// (PASS RESIDENCY: two different targets of the same size must never share a surface).
    scratch_cache: Mutex<HashMap<ScratchKey, SizedScratch>>,
    /// Built on the first audit that needs it, reused after — see [`AuditKit`]. `None` until then, so
    /// a deployment with the audit off never allocates it.
    audit_kit: Mutex<Option<AuditKit>>,
    /// Monotonic submit counter stamped into [`SizedScratch::last_used`] for LRU eviction.
    scratch_tick: AtomicU64,
    /// Opt-in per-phase timing of the cached render path (env `INFINIGPU_BREAKDOWN`); `None` in prod.
    breakdown: Option<Breakdown>,
    /// Micro-opt: spin-poll the fence for up to this many µs before falling back to a blocking
    /// `wait_for_fences` (env `INFINIGPU_FENCE_SPIN_US`, default 0 = always block). A short spin
    /// catches the common fast completion without a sleep+wakeup context switch.
    fence_spin_us: u64,
    /// Fix D (zero-copy scanout): `VK_EXT_external_memory_host` loader, present iff the device
    /// supports importing a host pointer as `VkDeviceMemory`. Lets the GPU DMA a rendered frame
    /// **straight into the guest scanout** (memfd-backed guest RAM), skipping the CPU readback copy.
    ext_mem_host: Option<ash::ext::external_memory_host::Device>,
    /// Export a rendered surface, and a completion signal for it, to a consumer outside this device
    /// — the encoder reading the frame where it already lives. `None` when the driver lacks the
    /// extension, which is a reason to copy the frame out, never to pretend an export happened.
    ext_mem_fd: Option<ash::khr::external_memory_fd::Device>,
    // Read only by the `export-surface` API. Still PROBED unconditionally, because whether the
    // extension loaded is part of the device's capability picture and the probe is one call at
    // device creation — not something to make conditional and then have to re-derive.
    #[cfg_attr(not(any(feature = "export-surface", test)), allow(dead_code))]
    ext_sem_fd: Option<ash::khr::external_semaphore_fd::Device>,
    /// The alignment a host pointer must satisfy to be imported (`minImportedHostPointerAlignment`,
    /// 4096 on NVIDIA); 0 when import is unsupported.
    host_ptr_align: u64,
    /// Fix D: imported guest scanout buffers, keyed by `(host_ptr, size)`. Stable per VM boot (the
    /// scanout address rarely changes), so an import is reused across frames. Invalidated via
    /// [`Self::forget_guest_import`] when the device unmaps that guest RAM (else the import dangles).
    guest_imports: Mutex<HashMap<(usize, u64), ImportedGuest>>,
    /// Phase-2c: descriptor-set layouts keyed by [`DescriptorSig::hash`] — one layout per set index the
    /// reflected signature declares. Built lazily per unique signature and reused (content-independent).
    /// Bounded to avoid an adversarial guest growing it unboundedly; all entries destroyed on drop.
    desc_set_layouts: Mutex<DescLayoutCache>,
    /// Fix F: content-address the per-frame texture + mesh uploads so identical read-only content
    /// uploads ONCE (env `INFINIGPU_RESOURCE_CACHE`, default **on**; `=0` restores the per-frame-upload
    /// path for an A/B). Gated behind `cache_enabled` (shares its lifetime discipline).
    resource_cache_enabled: bool,
    /// Key resident textures by their source buffer's identity (see [`Texture::ident`]) rather than by
    /// their content alone. `INFINIGPU_TEX_IDENT=0` restores content-only keying for an A/B.
    tex_ident_enabled: bool,
    /// Move bytes between guest RAM and the GPU by IMPORTING the guest's pages
    /// (`VK_EXT_external_memory_host`) instead of copying them through a host-visible staging buffer.
    /// Governs all three importers — texture uploads ([`Self::import_texture_src`]), the LOAD seed
    /// and the frame write-back (both [`Self::import_scanout`]) — because they are the same trick on
    /// the same contract, and A/B-ing them separately was never the question anyone asked.
    ///
    /// `INFINIGPU_TEX_IMPORT=0` restores the copy path everywhere. That is a ~2x slowdown of a 1080p
    /// batch (1530 → 3173 us, `bench_compositor`), not a correctness switch.
    tex_import_enabled: bool,
    /// Restrict a LOAD segment's `renderArea` to the union of its scissors instead of the whole
    /// target (see [`segment_render_area`]). `INFINIGPU_DAMAGE_AREA=0` restores the full-frame area.
    damage_area_enabled: bool,
    /// Guest texture pages imported as `TRANSFER_SRC` buffers, keyed by the PAGE RANGE they cover
    /// (`(base, span)`) rather than by any one texture — several textures packed into one guest
    /// allocation then share a single import. Dropped wholesale by
    /// [`Self::forget_all_guest_imports`], which the device calls whenever a DMA mapping changes and
    /// the addresses these alias could stop meaning what they meant.
    tex_imports: Mutex<HashMap<(usize, u64), ImportedGuest>>,
    /// Staging buffers whose copy has been RECORDED but not yet executed. The texture uploads no
    /// longer get their own submit-and-wait — they ride the frame's command buffer and the frame's
    /// fence — so a staging buffer freed at commit time would be freed while the GPU is still going
    /// to read it. Drained after the frame fence, by both render paths. Normally empty: the guest's
    /// pages are imported instead of staged, so nothing lands here unless an import was refused.
    upload_retire: Mutex<Vec<(vk::Buffer, vk::DeviceMemory)>>,
    /// Entry cap for `geom_cache`, from `INFINIGPU_MAX_CACHED_GEOM` (default [`MAX_CACHED_GEOM`]).
    /// Exists so the segment-batching regression test can force the bulk eviction that once corrupted
    /// a batch's already-recorded vertex buffers.
    max_cached_geom: usize,
    /// Fix F: resident meshes keyed by content hash; hands out a binding-only `GeometryGpu` copy on a
    /// hit. Bulk-evicted at [`MAX_CACHED_GEOM`] / [`MAX_CACHED_GEOM_BYTES`]; all destroyed on drop.
    geom_cache: Mutex<GeomCache>,
    /// Fix F: resident textures keyed by content hash; hands out `(view, sampler)` on a hit. Evicted
    /// only at frame start (never mid-frame — a multi-texture set already references cache entries),
    /// bulk at [`MAX_CACHED_TEX`] / [`MAX_CACHED_TEX_BYTES`]; all destroyed on drop.
    tex_cache: Mutex<TexCache>,
    /// Fix F: lazily-built reusable command buffer + fence for the dedicated cache-miss texture upload.
    upload_ctx: Mutex<Option<UploadCtx>>,
    /// Kill the per-SEGMENT `vkCreateDescriptorPool` + `vkAllocateMemory` churn (`resources`, ~50 %
    /// of a segment) by pooling both across submits. Env `INFINIGPU_DESC_ARENA` (default **on**;
    /// `=0` restores the per-segment allocate-and-free path for an A/B on one binary).
    desc_arena_enabled: bool,
    /// Sets one arena pool holds ([`ARENA_POOL_SETS`]) and bytes one arena chunk holds
    /// ([`ARENA_CHUNK_BYTES`]), overridable via `INFINIGPU_ARENA_POOL_SETS` /
    /// `INFINIGPU_ARENA_CHUNK_BYTES`. They exist so the regression test can force a mid-batch SPILL
    /// (and the at-cap fallback) deterministically instead of synthesising a frame big enough to
    /// exhaust a production-sized arena — same role `INFINIGPU_MAX_CACHED_GEOM` plays for the
    /// geometry-cache eviction test.
    arena_pool_sets: u32,
    arena_chunk_bytes: u64,
    /// Persistent descriptor pools, reset at frame start and allocated from during the frame.
    desc_pools: Mutex<DescPools>,
    /// Persistent, permanently-mapped host-visible arena the submit's UBO/SSBO bytes live in.
    buf_arena: Mutex<BufArena>,
}

/// Fix D: a guest-RAM region imported as a `TRANSFER_DST` buffer the GPU can copy a frame into.
struct ImportedGuest {
    mem: vk::DeviceMemory,
    buffer: vk::Buffer,
}

impl ImportedGuest {
    /// # Safety
    /// `dev` must be the device the buffer/memory were created on, and no submission may still
    /// reference the buffer.
    unsafe fn destroy(&self, dev: &ash::Device) {
        dev.destroy_buffer(self.buffer, None);
        dev.free_memory(self.mem, None); // does NOT unmap the guest RAM (imported, not owned)
    }
}

/// RAII cleanup for the per-render Vulkan objects of [`HostGpu::render_triangle_inner`]. Every
/// handle is registered here as it is created and destroyed on `Drop` — so an early `?` return
/// from ANY fallible driver call (e.g. a guest-forwarded pipeline that fails to compile) frees the
/// resources instead of leaking them on the long-lived, tenant-shared `VkDevice`. Without this, a
/// guest could flood malformed FORWARDED draws and exhaust VRAM for every co-tenant (found by the
/// Phase-1b adversarial review). All handles start null; `Drop` skips the ones never created, in
/// dependency-safe order (objects before the memory they bind).
struct RenderScratch<'a> {
    dev: &'a ash::Device,
    fence: vk::Fence,
    pool: vk::CommandPool,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    vs_module: vk::ShaderModule,
    fs_module: vk::ShaderModule,
    framebuffer: vk::Framebuffer,
    render_pass: vk::RenderPass,
    view: vk::ImageView,
    image: vk::Image,
    img_mem: vk::DeviceMemory,
    depth_view: vk::ImageView,
    depth_image: vk::Image,
    depth_mem: vk::DeviceMemory,
    readback: vk::Buffer,
    rb_mem: vk::DeviceMemory,
    export_buffer: vk::Buffer,
    export_mem: vk::DeviceMemory,
}

impl<'a> RenderScratch<'a> {
    fn new(dev: &'a ash::Device) -> Self {
        RenderScratch {
            dev,
            fence: vk::Fence::null(),
            pool: vk::CommandPool::null(),
            pipeline: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            vs_module: vk::ShaderModule::null(),
            fs_module: vk::ShaderModule::null(),
            framebuffer: vk::Framebuffer::null(),
            render_pass: vk::RenderPass::null(),
            view: vk::ImageView::null(),
            image: vk::Image::null(),
            img_mem: vk::DeviceMemory::null(),
            depth_view: vk::ImageView::null(),
            depth_image: vk::Image::null(),
            depth_mem: vk::DeviceMemory::null(),
            readback: vk::Buffer::null(),
            rb_mem: vk::DeviceMemory::null(),
            export_buffer: vk::Buffer::null(),
            export_mem: vk::DeviceMemory::null(),
        }
    }

    /// Null every handle so `Drop` frees nothing — used after ownership of the built objects has
    /// been transferred elsewhere (Fix B `build_sized_scratch`).
    fn disarm(&mut self) {
        self.fence = vk::Fence::null();
        self.pool = vk::CommandPool::null();
        self.pipeline = vk::Pipeline::null();
        self.layout = vk::PipelineLayout::null();
        self.vs_module = vk::ShaderModule::null();
        self.fs_module = vk::ShaderModule::null();
        self.framebuffer = vk::Framebuffer::null();
        self.render_pass = vk::RenderPass::null();
        self.view = vk::ImageView::null();
        self.image = vk::Image::null();
        self.img_mem = vk::DeviceMemory::null();
        self.depth_view = vk::ImageView::null();
        self.depth_image = vk::Image::null();
        self.depth_mem = vk::DeviceMemory::null();
        self.readback = vk::Buffer::null();
        self.rb_mem = vk::DeviceMemory::null();
        self.export_buffer = vk::Buffer::null();
        self.export_mem = vk::DeviceMemory::null();
    }
}

impl Drop for RenderScratch<'_> {
    fn drop(&mut self) {
        let d = self.dev;
        unsafe {
            if self.fence != vk::Fence::null() {
                d.destroy_fence(self.fence, None);
            }
            if self.pool != vk::CommandPool::null() {
                d.destroy_command_pool(self.pool, None); // also frees its command buffers
            }
            if self.export_buffer != vk::Buffer::null() {
                d.destroy_buffer(self.export_buffer, None);
            }
            if self.export_mem != vk::DeviceMemory::null() {
                d.free_memory(self.export_mem, None);
            }
            if self.readback != vk::Buffer::null() {
                d.destroy_buffer(self.readback, None);
            }
            if self.rb_mem != vk::DeviceMemory::null() {
                d.free_memory(self.rb_mem, None);
            }
            if self.pipeline != vk::Pipeline::null() {
                d.destroy_pipeline(self.pipeline, None);
            }
            if self.layout != vk::PipelineLayout::null() {
                d.destroy_pipeline_layout(self.layout, None);
            }
            if self.vs_module != vk::ShaderModule::null() {
                d.destroy_shader_module(self.vs_module, None);
            }
            if self.fs_module != vk::ShaderModule::null() {
                d.destroy_shader_module(self.fs_module, None);
            }
            if self.framebuffer != vk::Framebuffer::null() {
                d.destroy_framebuffer(self.framebuffer, None);
            }
            if self.render_pass != vk::RenderPass::null() {
                d.destroy_render_pass(self.render_pass, None);
            }
            if self.view != vk::ImageView::null() {
                d.destroy_image_view(self.view, None);
            }
            if self.image != vk::Image::null() {
                d.destroy_image(self.image, None);
            }
            if self.img_mem != vk::DeviceMemory::null() {
                d.free_memory(self.img_mem, None);
            }
            if self.depth_view != vk::ImageView::null() {
                d.destroy_image_view(self.depth_view, None);
            }
            if self.depth_image != vk::Image::null() {
                d.destroy_image(self.depth_image, None);
            }
            if self.depth_mem != vk::DeviceMemory::null() {
                d.free_memory(self.depth_mem, None);
            }
        }
    }
}

/// RAII cleanup for the per-call Vulkan objects of [`HostGpu::render_to_sampled_texture`] — the
/// render-to-texture / FBO datapath (item 9, GLES3). Two passes allocate far more than
/// [`RenderScratch`] can hold (an offscreen sampled image + a final target, two render passes /
/// framebuffers / pipelines / layouts, a descriptor set-layout + pool + sampler, a quad vertex +
/// index buffer, up to three shader modules), so this owns them all and `Drop` frees each non-null
/// handle in dependency-safe order (objects before the memory they bind; the pool frees its sets).
struct FboScratch<'a> {
    dev: &'a ash::Device,
    fence: vk::Fence,
    pool: vk::CommandPool,
    // pass 1: built-in triangle -> offscreen sampled image
    rp1: vk::RenderPass,
    fb1: vk::Framebuffer,
    pipe1: vk::Pipeline,
    layout1: vk::PipelineLayout,
    tri_module: vk::ShaderModule,
    off_img: vk::Image,
    off_mem: vk::DeviceMemory,
    off_view: vk::ImageView,
    // pass 2: sample the offscreen image onto a quad -> final target
    rp2: vk::RenderPass,
    fb2: vk::Framebuffer,
    pipe2: vk::Pipeline,
    layout2: vk::PipelineLayout,
    vs2: vk::ShaderModule,
    fs2: vk::ShaderModule,
    fin_img: vk::Image,
    fin_mem: vk::DeviceMemory,
    fin_view: vk::ImageView,
    // sampling descriptor + quad geometry + readback
    dsl: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    sampler: vk::Sampler,
    vbuf: vk::Buffer,
    vmem: vk::DeviceMemory,
    ibuf: vk::Buffer,
    imem: vk::DeviceMemory,
    readback: vk::Buffer,
    rb_mem: vk::DeviceMemory,
}

impl<'a> FboScratch<'a> {
    fn new(dev: &'a ash::Device) -> Self {
        FboScratch {
            dev,
            fence: vk::Fence::null(),
            pool: vk::CommandPool::null(),
            rp1: vk::RenderPass::null(),
            fb1: vk::Framebuffer::null(),
            pipe1: vk::Pipeline::null(),
            layout1: vk::PipelineLayout::null(),
            tri_module: vk::ShaderModule::null(),
            off_img: vk::Image::null(),
            off_mem: vk::DeviceMemory::null(),
            off_view: vk::ImageView::null(),
            rp2: vk::RenderPass::null(),
            fb2: vk::Framebuffer::null(),
            pipe2: vk::Pipeline::null(),
            layout2: vk::PipelineLayout::null(),
            vs2: vk::ShaderModule::null(),
            fs2: vk::ShaderModule::null(),
            fin_img: vk::Image::null(),
            fin_mem: vk::DeviceMemory::null(),
            fin_view: vk::ImageView::null(),
            dsl: vk::DescriptorSetLayout::null(),
            desc_pool: vk::DescriptorPool::null(),
            sampler: vk::Sampler::null(),
            vbuf: vk::Buffer::null(),
            vmem: vk::DeviceMemory::null(),
            ibuf: vk::Buffer::null(),
            imem: vk::DeviceMemory::null(),
            readback: vk::Buffer::null(),
            rb_mem: vk::DeviceMemory::null(),
        }
    }
}

impl Drop for FboScratch<'_> {
    fn drop(&mut self) {
        let d = self.dev;
        unsafe {
            if self.fence != vk::Fence::null() {
                d.destroy_fence(self.fence, None);
            }
            if self.pool != vk::CommandPool::null() {
                d.destroy_command_pool(self.pool, None);
            }
            if self.desc_pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.desc_pool, None); // frees its sets
            }
            if self.dsl != vk::DescriptorSetLayout::null() {
                d.destroy_descriptor_set_layout(self.dsl, None);
            }
            if self.sampler != vk::Sampler::null() {
                d.destroy_sampler(self.sampler, None);
            }
            for &b in &[self.vbuf, self.ibuf, self.readback] {
                if b != vk::Buffer::null() {
                    d.destroy_buffer(b, None);
                }
            }
            for &m in &[self.vmem, self.imem, self.rb_mem] {
                if m != vk::DeviceMemory::null() {
                    d.free_memory(m, None);
                }
            }
            for &p in &[self.pipe1, self.pipe2] {
                if p != vk::Pipeline::null() {
                    d.destroy_pipeline(p, None);
                }
            }
            for &l in &[self.layout1, self.layout2] {
                if l != vk::PipelineLayout::null() {
                    d.destroy_pipeline_layout(l, None);
                }
            }
            for &m in &[self.tri_module, self.vs2, self.fs2] {
                if m != vk::ShaderModule::null() {
                    d.destroy_shader_module(m, None);
                }
            }
            for &f in &[self.fb1, self.fb2] {
                if f != vk::Framebuffer::null() {
                    d.destroy_framebuffer(f, None);
                }
            }
            for &r in &[self.rp1, self.rp2] {
                if r != vk::RenderPass::null() {
                    d.destroy_render_pass(r, None);
                }
            }
            for &v in &[self.off_view, self.fin_view] {
                if v != vk::ImageView::null() {
                    d.destroy_image_view(v, None);
                }
            }
            for &img in &[self.off_img, self.fin_img] {
                if img != vk::Image::null() {
                    d.destroy_image(img, None);
                }
            }
            for &m in &[self.off_mem, self.fin_mem] {
                if m != vk::DeviceMemory::null() {
                    d.free_memory(m, None);
                }
            }
        }
    }
}

/// RAII cleanup for the per-call Vulkan objects of [`HostGpu::convert_present_inner`] — the 2D
/// format-converting present path. Same rationale as [`RenderScratch`]: register every handle as
/// it is created so any early `?` frees it instead of leaking on the long-lived, tenant-shared
/// `VkDevice`. The old success-only teardown block leaked all of these on any error path
/// (Phase-1 audit, HIGH). `Drop` skips null handles, in dependency-safe order (objects before
/// the memory they bind).
struct ConvertScratch<'a> {
    dev: &'a ash::Device,
    fence: vk::Fence,
    pool: vk::CommandPool,
    export_buffer: vk::Buffer,
    export_mem: vk::DeviceMemory,
    rb: vk::Buffer,
    rb_mem: vk::DeviceMemory,
    staging: vk::Buffer,
    st_mem: vk::DeviceMemory,
    dst_img: vk::Image,
    dst_mem: vk::DeviceMemory,
    src_img: vk::Image,
    src_mem: vk::DeviceMemory,
}

impl<'a> ConvertScratch<'a> {
    fn new(dev: &'a ash::Device) -> Self {
        ConvertScratch {
            dev,
            fence: vk::Fence::null(),
            pool: vk::CommandPool::null(),
            export_buffer: vk::Buffer::null(),
            export_mem: vk::DeviceMemory::null(),
            rb: vk::Buffer::null(),
            rb_mem: vk::DeviceMemory::null(),
            staging: vk::Buffer::null(),
            st_mem: vk::DeviceMemory::null(),
            dst_img: vk::Image::null(),
            dst_mem: vk::DeviceMemory::null(),
            src_img: vk::Image::null(),
            src_mem: vk::DeviceMemory::null(),
        }
    }
}

impl Drop for ConvertScratch<'_> {
    fn drop(&mut self) {
        let d = self.dev;
        unsafe {
            if self.fence != vk::Fence::null() {
                d.destroy_fence(self.fence, None);
            }
            if self.pool != vk::CommandPool::null() {
                d.destroy_command_pool(self.pool, None);
            }
            if self.export_buffer != vk::Buffer::null() {
                d.destroy_buffer(self.export_buffer, None);
            }
            if self.export_mem != vk::DeviceMemory::null() {
                d.free_memory(self.export_mem, None);
            }
            if self.rb != vk::Buffer::null() {
                d.destroy_buffer(self.rb, None);
            }
            if self.rb_mem != vk::DeviceMemory::null() {
                d.free_memory(self.rb_mem, None);
            }
            if self.staging != vk::Buffer::null() {
                d.destroy_buffer(self.staging, None);
            }
            if self.st_mem != vk::DeviceMemory::null() {
                d.free_memory(self.st_mem, None);
            }
            if self.dst_img != vk::Image::null() {
                d.destroy_image(self.dst_img, None);
            }
            if self.dst_mem != vk::DeviceMemory::null() {
                d.free_memory(self.dst_mem, None);
            }
            if self.src_img != vk::Image::null() {
                d.destroy_image(self.src_img, None);
            }
            if self.src_mem != vk::DeviceMemory::null() {
                d.free_memory(self.src_mem, None);
            }
        }
    }
}

/// Fix A cache bounds — a guest flooding unique SPIR-V can't grow the memo without limit.
const MAX_CACHED_MODULES: usize = 512;
const MAX_CACHED_PIPELINES: usize = 256;

/// Content hash of SPIR-V words — a stable key for the shader/pipeline cache (Fix A). The whole
/// blob is re-hashed on every submit (the ICD forwards the full SPIR-V each time — finding #4), so
/// this is **word-wise** (one round per u32, ~4× fewer than byte-wise) to keep per-submit CPU work
/// proportional to shader size but small. The length is folded into the seed so different-length
/// blobs can't collide on a shared prefix. Not cryptographic: cache dedup only.
fn hash_spirv(data: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ data.len() as u64;
    for &word in data {
        h = (h ^ word as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Key for a reusable graphics pipeline: the two shader blobs (by hash), the primitive topology,
/// the color format, and the vertex-input layout (Phase-2b — a mesh's stride+attributes change the
/// pipeline). Resolution is deliberately absent — the pipeline uses dynamic viewport+scissor so one
/// entry serves every frame size (Fix A).
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
struct PipelineKey {
    vs_hash: u64,
    fs_hash: u64,
    topology: i32,
    format: i32,
    /// ABI 0.25 rasterization sample count (1/2/4). The pipeline bakes it into
    /// `pMultisampleState->rasterizationSamples` and it must match the render pass's attachments, so
    /// two sample counts are two pipelines. `1` for every pre-0.25 path, which keys exactly as before.
    samples: u32,
    /// Hash of the vertex-input state (stride + each attribute's location/format/offset); `0` for
    /// the bufferless empty-vertex-input path so the built-in triangle keys exactly as before.
    vinput_hash: u64,
    /// Phase-2d depth-stencil state packed as `attachment | test<<1 | write<<2 | compare<<4`; `0`
    /// (no depth attachment) for the built-in / 2D paths, so their key is unchanged.
    depth_key: u32,
    /// Phase-2c push-constant block size (bytes); `0` ⇒ an empty pipeline layout. The layout (hence
    /// the pipeline) differs by this, so it is part of the key.
    pc_size: u32,
    /// Phase-2c: the draw's descriptor signature, by [`DescriptorSig::hash`] (the full reflected
    /// resource list is a `Vec` and this key must stay `Copy`). The pipeline layout — hence the
    /// pipeline — is built from that signature, so it is part of the key. `None` ⇒ no descriptor set
    /// (empty layout, the pre-2c / resource-less paths).
    desc_hash: Option<u64>,
    /// Phase-2d-A5 static rasterization+blend state (cull/front-face/blend) baked into the pipeline,
    /// as an [`infinigpu_abi::wire::raster_flags`] bitfield. `0` ⇒ cull NONE / CCW / blend off, so the
    /// pre-A5 paths key exactly as before. Distinct states ⇒ distinct cached pipelines.
    raster_flags: u32,
    /// `VkPolygonMode` (ABI 0.28). Baked into the pipeline, so a wireframe draw and a filled draw with
    /// identical shaders must not collide on one cached pipeline — the same reason `raster_flags` is
    /// here. Stored as the wire value; `0` (FILL) is what every pre-0.28 key hashed to implicitly.
    polygon_mode: u32,
    /// Input-assembly flags (ABI 0.30). `primitiveRestartEnable` is pipeline state, so a strip drawn
    /// with restart and one drawn without must not collide on a cached pipeline — the same reason
    /// `polygon_mode` is here. `0` is what every pre-0.30 key hashed to implicitly.
    input_flags: u32,
    /// Colour write mask (ABI 0.17) baked into the pipeline, as `VkColorComponentFlags` bits. `RGBA`
    /// for every pre-0.17 / bufferless path, so their key is unchanged. It cannot ride in
    /// `raster_flags` (that word is out of bits), so it is keyed separately — two draws that differ
    /// only by colour mask must get distinct pipelines.
    color_write_mask: u32,
    /// ABI 0.32 MRT: a hash over `(format, blend_flags, write_mask)` for each colour attachment
    /// beyond 0, in attachment order. `0` ⇒ a single-target pipeline, which is what every pre-0.32
    /// key hashed to implicitly. A hash rather than the list itself for the same reason `desc_hash`
    /// is one — this key must stay `Copy`.
    ///
    /// All three inputs belong in it and none is redundant. The FORMAT decides render-pass
    /// compatibility; the BLEND EQUATION and the WRITE MASK are per-attachment state baked into
    /// `pColorBlendState`, so two passes differing only in how target 1 blends would otherwise share
    /// a pipeline and the second would silently get the first's equation — which is the whole reason
    /// those two words ride the wire per attachment.
    extra_targets_hash: u64,
}

/// Hash the ABI 0.32 attachment set for [`PipelineKey::extra_targets_hash`]. `0` for an empty set,
/// so a single-target pipeline keys exactly as it did before MRT existed.
fn extra_targets_hash(extras: &[ExtraColorTarget]) -> u64 {
    if extras.is_empty() {
        return 0;
    }
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for e in extras {
        (e.format, e.blend_flags, e.write_mask).hash(&mut h);
    }
    // Fold a 0 result away: `0` is reserved for "no extras", and a set that happened to hash to it
    // would key as a single-target pipeline and share one with it.
    match h.finish() {
        0 => 1,
        n => n,
    }
}

/// Max distinct UBO bindings a draw's descriptor set 0 can carry (matches the guest ICD's
/// `INFINIGPU_MAX_SET_UBOS`).
pub const MAX_UBOS: usize = 8;

/// The descriptor layout a draw needs — **reflected out of the forwarded SPIR-V itself**.
///
/// The wire carries no descriptor-set index (only "a UBO at binding B", "N textures from base binding
/// B"), so the host used to invent one set at index 0 and declare each texture as `SAMPLED_IMAGE@b` +
/// `SAMPLER@b+1`. zink emits neither shape: its fragment samplers are a single
/// `COMBINED_IMAGE_SAMPLER` at `set = 2, binding = 128` and its push set a UBO at `set = 0`. Against
/// the invented layout the shader's real `(set, binding)` bound to nothing, every sample returned
/// `(0,0,0,0)`, and the premultiplied-over blend left the attachment at its opaque-black clear. The
/// forwarded SPIR-V is byte-for-byte what zink emitted, so [`spirv_reflect`] recovers the truth and
/// this signature carries it.
///
/// Same signature ⇒ same set layouts ⇒ same pipeline, so [`Self::hash`] keys both the layout cache
/// and the [`PipelineKey`] (the resource list itself is a `Vec`; the key must stay `Copy`).
#[derive(Clone)]
struct DescriptorSig {
    /// Every declared resource, SORTED by `(set, binding)` — the order the texture-routing contract
    /// in [`HostGpu::build_frame_descriptors`] is expressed in.
    res: Vec<ReflectedRes>,
    /// `max(set) + 1`: how many descriptor sets the pipeline layout declares. A set index nothing
    /// lands in still gets a real (empty) layout so the sets stay contiguous from `first_set = 0`.
    sets: u32,
    /// Content hash of `res` — the cheap `Copy` stand-in stored in [`PipelineKey`] + the cache key.
    hash: u64,
    /// `true` when `res` came from reflection; `false` for the legacy set-0 synthesis (the forwarded
    /// SPIR-V was unparsable, or declared nothing), which behaves exactly as it did before.
    reflected: bool,
}

impl DescriptorSig {
    /// Wrap an already merged+sorted resource list, deriving the set count and the hash.
    fn new(res: Vec<ReflectedRes>, reflected: bool) -> Self {
        let sets = res.iter().map(|r| r.set).max().map_or(0, |m| m.saturating_add(1));
        let hash = hash_reflected(&res);
        DescriptorSig { res, sets, hash, reflected }
    }

    /// Which descriptor SET a forwarded buffer resource belongs in: the declared resource of type
    /// `ty` at `binding`. `None` ⇒ nothing declares it, so there is nowhere valid to write it (the
    /// legacy synthesis always declares what the draw forwards, so a miss means a reflected shader
    /// genuinely has no such binding). More than one match — the same binding declared in two sets —
    /// is ambiguous on a wire that carries no set index, so warn and take the LOWEST set, which
    /// `res`'s sort order puts first.
    fn buffer_set(&self, ty: vk::DescriptorType, binding: u32, want: Option<u32>) -> Option<u32> {
        // ROUTE BY THE GUEST'S OWN (set, binding) WHEN IT SENT ONE (ABI 0.31). This is the same
        // correction `sampler_flags::DESC_IDENTITY` made for textures in 0.19: a binding number alone
        // is not an address. zink binds a per-draw push set AND a material set, so "binding 0" names
        // two different uniform blocks, and the guess below wrote the second into the first — the
        // shader then read another draw's matrices, which is plausible geometry in the wrong place.
        if let Some(w) = want {
            if self.res.iter().any(|r| r.ty == ty && r.binding == binding && r.set == w) {
                return Some(w);
            }
            // The shaders do not declare it where the guest bound it. Falling back to another set
            // would be the same guess this parameter exists to remove, and writing a descriptor the
            // layout has no slot for is invalid usage — so drop it and let the caller report.
            return None;
        }
        // No set on the wire (a pre-0.31 payload, or an in-process caller with one set): the old
        // lowest-set guess, kept so those render exactly as they did.
        let mut it = self.res.iter().filter(|r| r.ty == ty && r.binding == binding);
        let first = it.next()?;
        if it.next().is_some() {
            log::warn!(
                "[DESC] {ty:?} binding {binding} is declared in several sets — taking the lowest (set {})",
                first.set
            );
        }
        Some(first.set)
    }

    /// The sampler slots the frame's forwarded textures map onto, in `(set, binding)` order —
    /// combined samplers (zink) and separate sampled images (the naga/DXVK shape) alike.
    fn sampler_slots(&self) -> Vec<ReflectedRes> {
        self.res
            .iter()
            .filter(|r| {
                r.ty == vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                    || r.ty == vk::DescriptorType::SAMPLED_IMAGE
            })
            .copied()
            .collect()
    }

    /// Whether a `SAMPLER` really is declared at `(set, binding)`. The split image+sampler write
    /// targets `binding + 1`, and writing a binding the layout doesn't declare is a Vulkan error —
    /// so the routing checks first and drops the texture instead (fail-closed).
    fn declares_sampler(&self, set: u32, binding: u32) -> bool {
        self.res
            .iter()
            .any(|r| r.set == set && r.binding == binding && r.ty == vk::DescriptorType::SAMPLER)
    }
}

/// Which forwarded texture ends up in which reflected sampler slot — the ABI 0.19 routing decision.
/// Lives outside [`HostGpu::build_frame_descriptors`] on purpose: it is pure index arithmetic over the
/// guest's identities and the shaders' declarations, and the bug it replaces (a background quad
/// sampling an icon) is one nobody can see from a unit test unless the decision itself is testable
/// without a Vulkan device.
#[derive(Debug, Default)]
struct SlotClaims {
    /// `texture index → slot index`. `None` ⇒ the texture is DROPPED — normally because this pipeline
    /// declares no sampler at the identity the guest bound it at, which is the expected case now that
    /// zink leaves whole descriptor sets bound across draws.
    pick: Vec<Option<usize>>,
    /// `slot index → texture index`. `None` ⇒ nothing claimed that declared slot, so the caller pads
    /// it with 1x1 white rather than leaving a descriptor the shader reads undefined.
    claim: Vec<Option<usize>>,
    /// Textures dropped because their identity was already claimed (a malformed payload — the guest
    /// gathers each `(set, binding)` exactly once).
    collided: usize,
    /// Textures dropped because they arrived with no identity in a frame where others had one (an
    /// encoder bug: the guest sets `DESC_IDENTITY` for all three of its texture modes).
    anonymous: usize,
}

/// Match `ids` (each forwarded texture's guest `(set, binding)`, in wire order) against `slots` (the
/// sampler slots the shaders declare, in `(set, binding)` order).
///
/// `by_identity` picks the era: with it, a texture goes to the slot declared at its OWN identity and
/// an unmatched one is dropped; without it (a pre-0.19 payload, or a legacy set-0 synthesis whose slot
/// numbers were derived positionally in the first place) texture `i` goes to slot `i`, verbatim as
/// before. First claim wins in both, so a duplicate never overwrites a descriptor already routed.
///
/// The lookup is an exact `(set, binding)` scan, never an index or a range: zink's binding numbers are
/// `gl_shader_stage * 32 + index` (`zink_binding()`), so a real pipeline's sampler slots are SPARSE —
/// 128, 129 for two fragment samplers, with nothing between 0 and 128. Anything here that assumed a
/// dense or contiguous slot space would silently mis-route. `claim` is indexed by a slot's POSITION in
/// `slots` (dense by construction), never by its binding number.
fn claim_sampler_slots(
    slots: &[ReflectedRes],
    ids: impl Iterator<Item = Option<(u32, u32)>>,
    by_identity: bool,
) -> SlotClaims {
    let mut out = SlotClaims { claim: vec![None; slots.len()], ..Default::default() };
    for (i, id) in ids.enumerate() {
        let want = if by_identity {
            match id {
                Some((set, binding)) => {
                    slots.iter().position(|r| r.set == set && r.binding == binding)
                }
                None => {
                    out.anonymous += 1;
                    None
                }
            }
        } else {
            (i < slots.len()).then_some(i)
        };
        out.pick.push(match want {
            Some(s) if out.claim[s].is_none() => {
                out.claim[s] = Some(i);
                Some(s)
            }
            Some(_) => {
                out.collided += 1;
                None
            }
            None => None,
        });
    }
    out
}

/// Rate-limit the per-frame `[DESC]` reports (an UNMATCHED buffer binding, an UNCLAIMED sampler slot,
/// a colliding texture identity). A real mismatch repeats on EVERY frame, and
/// at 60 fps an unthrottled report would bury the rest of the log — but it must not be silent either
/// (a dropped descriptor write is wrong output, and a headless host has no screen to notice on). So:
/// the first few, then one in every 600.
fn desc_report_due() -> bool {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    n < 8 || n.is_multiple_of(600)
}

/// Content hash of a reflected resource list — the cheap key that stands in for it in
/// [`PipelineKey`] (which must stay `Copy`) and in the descriptor-set-layout cache. Same FNV-1a
/// shape as [`hash_spirv`]; not cryptographic, dedup only.
fn hash_reflected(res: &[ReflectedRes]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ res.len() as u64;
    for r in res {
        for v in [r.set, r.binding, r.ty.as_raw() as u32, r.count, r.stages.as_raw()] {
            h = (h ^ v as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Phase-2c: the cached descriptor-set layouts, keyed by [`DescriptorSig::hash`].
///
/// A signature maps to a `Vec` of layouts — one per set index, `[i]` being set `i` — because a
/// reflected layout is multi-set (zink: push set 0 + sampler set 2). Set indices nothing lands in
/// share ONE zero-binding layout, so `map` deliberately aliases handles; destruction therefore walks
/// `owned` (each layout exactly once) instead of `map`.
#[derive(Default)]
struct DescLayoutCache {
    map: HashMap<u64, Vec<vk::DescriptorSetLayout>>,
    /// Every layout this cache created, each exactly once — the destroy list.
    owned: Vec<vk::DescriptorSetLayout>,
    /// The shared zero-binding layout for gap set indices; null until first needed.
    empty: vk::DescriptorSetLayout,
}

impl DescLayoutCache {
    /// Destroy every layout and empty the cache.
    ///
    /// # Safety
    /// `dev` must be the device the layouts were created on, and no pipeline layout or descriptor-set
    /// allocation still in flight may reference them (callers hold the device idle or are between
    /// submits).
    unsafe fn clear(&mut self, dev: &ash::Device) {
        for sl in self.owned.drain(..) {
            dev.destroy_descriptor_set_layout(sl, None);
        }
        self.map.clear();
        self.empty = vk::DescriptorSetLayout::null();
    }
}

/// The descriptor signature a draw needs, or `None` if it binds no descriptor resources (Phase-2c).
///
/// The gate is unchanged: a draw that forwards no UBO, SSBO or texture gets no descriptor set at
/// all, so the built-in triangle and every bufferless present key and build exactly as before. What
/// changed is WHERE the resources live. When the forwarded SPIR-V parses, the layout is the SHADER's
/// own `(set, binding, type)` — including zink's `COMBINED_IMAGE_SAMPLER` at set 2 — and
/// [`Geometry::tex_binding`] is ignored, because zink's combined samplers are consecutive by 1
/// (128, 129, 130), not the `base + 2i` pairs the wire assumed. Only when reflection comes back
/// empty do we synthesize the legacy set-0 layout, byte-identical to the pre-reflection one.
fn desc_sig_of(draw: &ForwardedDraw) -> Option<DescriptorSig> {
    let g = draw.geometry.as_ref()?;
    if g.uniforms.is_empty() && g.textures.is_empty() && g.storage.is_none() {
        return None;
    }
    // Reflect both stages and merge: one `(set, binding)` declared by BOTH is a single descriptor
    // visible to both, so its stage flags are OR-ed rather than duplicated into two layout bindings.
    let mut res = spirv_reflect::reflect(draw.vertex_spirv, vk::ShaderStageFlags::VERTEX);
    for f in spirv_reflect::reflect(draw.fragment_spirv, vk::ShaderStageFlags::FRAGMENT) {
        match res.iter().position(|r| r.set == f.set && r.binding == f.binding) {
            Some(i) => {
                // The comment here used to CLAIM this arm resolved a type/count disagreement, while
                // the code only OR'd the stage flags — so a fragment stage declaring a LARGER array
                // than the vertex stage got the vertex stage's smaller count, and the descriptor set
                // was then too small for the bindings that stage actually reads.
                //
                // The count is the easy half: one layout must satisfy BOTH stages, so it takes the
                // larger. Over-declaring a descriptor array is legal and costs a few unused slots;
                // under-declaring is an out-of-bounds descriptor read.
                res[i].count = res[i].count.max(f.count);
                // The TYPE is not reconcilable — one binding cannot be a uniform buffer for one stage
                // and a sampled image for the other, and a SPIR-V pair that says so was compiled
                // against different layouts. Keeping the vertex declaration is what this already did;
                // what is new is saying so, because the consequence is one stage silently reading
                // through the wrong descriptor type. Not fail-closed on purpose: the reflection is
                // ours, and a bug in it must not be able to reject every draw in the system.
                if res[i].ty != f.ty {
                    static REPORTED: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!(
                            "[infinigpu] shader pair disagrees at (set {}, binding {}): vertex says \
                             {:?}, fragment says {:?} — binding the vertex declaration, so the \
                             fragment stage reads through the wrong descriptor type",
                            f.set, f.binding, res[i].ty, f.ty
                        );
                    }
                }
                res[i].stages |= f.stages;
            }
            None => res.push(f),
        }
    }
    if !res.is_empty() {
        res.sort_by_key(|r| (r.set, r.binding));
        return Some(DescriptorSig::new(res, true));
    }
    // Reflection unavailable — rebuild the historical layout: everything in set 0, each UBO/SSBO at
    // its declared binding (VERTEX|FRAGMENT), texture `i` as SAMPLED_IMAGE@`tex_binding + 2i` +
    // SAMPLER@`+ 2i + 1` (FRAGMENT).
    let both = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
    let mut legacy: Vec<ReflectedRes> = Vec::new();
    let mut push = |binding: u32, ty: vk::DescriptorType, stages: vk::ShaderStageFlags| {
        legacy.push(ReflectedRes { set: 0, binding, ty, count: 1, stages });
    };
    for u in g.uniforms.iter().take(MAX_UBOS) {
        push(u.binding, vk::DescriptorType::UNIFORM_BUFFER, both);
    }
    if let Some(s) = g.storage.as_ref() {
        push(s.binding, vk::DescriptorType::STORAGE_BUFFER, both);
    }
    for i in 0..g.textures.len().min(MAX_TEXTURES) as u32 {
        // Saturating: `tex_binding` is guest-controlled and `i` is capped at MAX_TEXTURES, so this
        // can only ever clamp — never wrap, never panic on an overflow in a debug build.
        let b = g.tex_binding.saturating_add(2 * i);
        push(b, vk::DescriptorType::SAMPLED_IMAGE, vk::ShaderStageFlags::FRAGMENT);
        push(b.saturating_add(1), vk::DescriptorType::SAMPLER, vk::ShaderStageFlags::FRAGMENT);
    }
    legacy.sort_by_key(|r| (r.set, r.binding));
    // Fail-closed: a guest that declares two resources at one binding must not make layout creation
    // fail — keep the first (a stable sort makes "first" the order pushed above).
    legacy.dedup_by_key(|r| (r.set, r.binding));
    Some(DescriptorSig::new(legacy, false))
}

/// Pack a `ForwardedDraw`'s depth state into the [`PipelineKey`] `depth_key` field. Returns
/// `(with_depth_attachment, depth_key)`. `0` when no depth attachment is needed.
fn depth_key_of(draw: &ForwardedDraw) -> (bool, u32) {
    match draw.geometry.as_ref().and_then(|g| g.depth) {
        Some(d) if d.test || d.write => {
            let key = 1 | ((d.test as u32) << 1) | ((d.write as u32) << 2) | ((d.compare & 0x7) << 4);
            (true, key)
        }
        _ => (false, 0),
    }
}

/// Static rasterization+blend state of a draw (Phase-2d-A5), as an
/// [`infinigpu_abi::wire::raster_flags`] bitfield; `0` (cull NONE / CCW / blend off) for a bufferless
/// draw or one that didn't request any (the pre-A5 default). Baked into the pipeline, so it is part of
/// the [`PipelineKey`].
fn raster_flags_of(draw: &ForwardedDraw) -> u32 {
    draw.geometry.as_ref().map(|g| g.raster_flags).unwrap_or(0)
}

/// `VkPolygonMode` of a draw (ABI 0.28); FILL for a bufferless draw or any value neither side names.
/// Baked into the pipeline, so it is part of the [`PipelineKey`] — a wireframe pass and a filled pass
/// with identical shaders must not share a cached pipeline.
///
/// An unknown mode maps to FILL rather than failing the submit: the decoder already rejects anything
/// above `polygon_mode::MAX` at the trust boundary, so reaching this arm means an in-process caller
/// built a mode this ash version has no name for, and dropping the frame over it would be worse than
/// rasterizing it solid.
/// Whether this draw assembles with PRIMITIVE RESTART (ABI 0.30). A bufferless or pre-0.30 draw has
/// no `input_flags` word and restarts on nothing, which is what every payload before 0.30 meant.
fn primitive_restart_of(draw: &ForwardedDraw) -> bool {
    draw.geometry.as_ref().is_some_and(|g| {
        g.input_flags & infinigpu_abi::wire::input_flags::PRIMITIVE_RESTART != 0
    })
}

fn polygon_mode_of(draw: &ForwardedDraw) -> vk::PolygonMode {
    match draw.geometry.as_ref().map(|g| g.polygon_mode).unwrap_or(0) {
        infinigpu_abi::wire::polygon_mode::LINE => vk::PolygonMode::LINE,
        infinigpu_abi::wire::polygon_mode::POINT => vk::PolygonMode::POINT,
        _ => vk::PolygonMode::FILL,
    }
}

/// Colour write mask of a draw (ABI 0.17) as `VkColorComponentFlags` bits; `RGBA` for a bufferless
/// draw (the built-in triangle / fullscreen passes have no forwarded blend state) — the value
/// `build_pipeline` hardcoded before this existed. Baked into the pipeline, so it is part of the
/// [`PipelineKey`]: a mask-off pass and a mask-on pass with identical shaders must NOT share a
/// cached pipeline.
fn color_write_mask_of(draw: &ForwardedDraw) -> u32 {
    draw.geometry
        .as_ref()
        .map(|g| g.color_write_mask)
        .unwrap_or(infinigpu_abi::wire::color_write_mask::RGBA)
}

/// Blend constants of a draw (ABI 0.21), i.e. the guest's `glBlendColor`. `[0.0; 4]` for a bufferless
/// draw — the built-in triangle / fullscreen passes carry no forwarded blend state, and zero is both
/// `VkPipelineColorBlendStateCreateInfo`'s own default and what the host used before this existed.
///
/// Applied as DYNAMIC state, so — unlike [`color_write_mask_of`] — it is deliberately NOT part of
/// [`PipelineKey`]: a pipeline is valid for every constant colour, and baking it would fork the cache
/// per `glBlendColor` a frame uses.
fn blend_constants_of(draw: &ForwardedDraw) -> [f32; 4] {
    draw.geometry
        .as_ref()
        .map(|g| g.blend_constants)
        .unwrap_or([0.0; 4])
}

/// A forwarded per-draw clip rect ([`DrawCmd::scissor`], ABI 0.17) as a `VkRect2D` clamped into a
/// `width`×`height` render target. `None` ⇒ **no scissor** (`scissor[2] == 0`, i.e. a draw recorded
/// before any `vkCmdSetScissor`) — the caller keeps the full-frame rect, exactly the pre-0.17 path.
///
/// Vulkan forbids a negative offset and a rect past the framebuffer, so both are clamped — and pushing
/// a negative origin up to 0 must SHRINK the extent by the same amount, or the clip would grow
/// rightward instead of being cropped. A rect entirely off-screen collapses to a zero extent, which
/// draws nothing: correct for a clip that excludes everything, and legal in Vulkan.
fn clamp_scissor(scissor: [i32; 4], width: u32, height: u32) -> Option<vk::Rect2D> {
    if scissor[2] <= 0 {
        return None;
    }
    let axis = |o: i32, ext: i32, limit: u32| -> (u32, u32) {
        let off = o.max(0);
        let cropped = off.saturating_sub(o) as u32; // how far the origin was pushed inward
        let off = (off as u32).min(limit);
        let ext = (ext.max(0) as u32).saturating_sub(cropped).min(limit - off);
        (off, ext)
    };
    let (x, w) = axis(scissor[0], scissor[2], width);
    let (y, h) = axis(scissor[1], scissor[3], height);
    Some(vk::Rect2D {
        offset: vk::Offset2D { x: x as i32, y: y as i32 },
        extent: vk::Extent2D { width: w, height: h },
    })
}

/// The part of the render target a LOAD segment actually touches: the union of its draws' scissors
/// (and of its rect clear, which Vulkan requires to lie inside the render area). Full-frame whenever
/// that cannot be established.
///
/// **Why this is worth computing.** `VkRenderPassBeginInfo::renderArea` is what the load and store
/// operations are *restricted to* — a 1920x1080 `LOAD_OP_LOAD`/`STORE_OP_STORE` pass reads and writes
/// 16.6 MB of attachment whether the segment drew one quad or covered the screen, and the live
/// desktop runs ~8.6 such passes per batch while its own damage rectangle is routinely a few hundred
/// pixels square (`present(dmg): damage 602x602`). Everything outside the render area keeps the
/// pixels the image already holds, which under LOAD is exactly the content the pass would have
/// re-loaded and re-stored unchanged.
///
/// Only sound for a LOAD pass, and the caller enforces that. Under `LOAD_OP_CLEAR` the clear is
/// restricted the same way, so narrowing the area would leave everything outside it *uncleared* —
/// a full-frame clear that silently only clears part of the frame.
///
/// Returns the full frame, never a guess, when any draw carries no scissor (`scissor[2] == 0`, a draw
/// recorded before any `vkCmdSetScissor` — it may touch anything), when there are no draws to bound,
/// or when the geometry is absent.
fn segment_render_area(draw: &ForwardedDraw, width: u32, height: u32) -> vk::Rect2D {
    let full =
        vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width, height } };
    let Some(g) = draw.geometry.as_ref() else { return full };
    if g.draws.is_empty() {
        return full;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
    let mut fold = |r: vk::Rect2D| {
        if r.extent.width == 0 || r.extent.height == 0 {
            return; // clipped to nothing: draws nothing, bounds nothing
        }
        x0 = x0.min(r.offset.x as u32);
        y0 = y0.min(r.offset.y as u32);
        x1 = x1.max(r.offset.x as u32 + r.extent.width);
        y1 = y1.max(r.offset.y as u32 + r.extent.height);
    };
    for d in g.draws {
        match clamp_scissor(d.scissor, width, height) {
            Some(r) => fold(r),
            None => return full,
        }
    }
    if let Some(c) = g.clear_rect {
        match clamp_scissor(c, width, height) {
            Some(r) => fold(r),
            // A clear with no rect covers everything it is allowed to — that is the whole area.
            None => return full,
        }
    }
    if x0 > x1 || y0 > y1 {
        // Every draw clipped away. The pass still has to begin, and Vulkan wants a non-empty area, so
        // give it the smallest legal one rather than the largest.
        return vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width: 1.min(width), height: 1.min(height) },
        };
    }
    vk::Rect2D {
        offset: vk::Offset2D { x: x0 as i32, y: y0 as i32 },
        extent: vk::Extent2D { width: x1 - x0, height: y1 - y0 },
    }
}

/// Byte size of a draw's push-constant block (Phase-2c); `0` when there are none. The pipeline layout
/// carries a matching push-constant range, so this is part of the [`PipelineKey`].
fn push_const_size_of(draw: &ForwardedDraw) -> u32 {
    draw.geometry
        .as_ref()
        .map(|g| g.push_constants.len() as u32)
        .unwrap_or(0)
}

/// Content hash of a [`ForwardedDraw`]'s vertex-input layout (binding stride + attributes), folded
/// into [`PipelineKey`] so two meshes with different layouts get different pipelines but the same
/// mesh reuses one. Returns `0` when there is no vertex buffer (empty vertex input) — the Phase-1
/// bufferless key, unchanged.
fn hash_vinput(draw: &ForwardedDraw) -> u64 {
    let Some(g) = draw.geometry.as_ref() else {
        return 0;
    };
    // ABI 0.23: an instance-only mesh (no per-vertex stream at all) still has a real vertex-input
    // state, so the bufferless `0` must be reserved for "no streams whatsoever".
    if g.vertex_stride == 0 && g.instance_stride == 0 {
        return 0;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (g.vertex_stride as u64).rotate_left(1);
    // The instance stride is a BINDING description baked into the pipeline, so it keys it — and at a
    // different rotation from the vertex stride so swapping the two cannot collide.
    h ^= (g.instance_stride as u64).rotate_left(33);
    for a in g.attrs {
        for v in [a.location, a.format, a.offset] {
            h = (h ^ v as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        // The attribute's RATE selects which binding it is declared against, so two otherwise
        // identical layouts that differ only by rate MUST NOT share a pipeline. This is the edit that
        // has no compiler pressure behind it: decoding the flag and honouring it are separate steps.
        h = (h ^ (a.per_instance as u64 + 0x9e37_79b9)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[derive(Clone, Copy)]
struct CachedPipeline {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

/// SPIR-V-keyed memo of the compile-heavy Vulkan objects the 3D submit path would otherwise
/// rebuild every frame (Fix A). Bounded fail-closed: at the cap the whole cache is torn down and
/// rebuilt on demand (a compile storm only under a hostile flood; in normal use a handful of
/// pipelines recur). Lives for the process (one VM) lifetime.
#[derive(Default)]
struct GpuObjCache {
    shader_modules: HashMap<u64, vk::ShaderModule>,
    /// Keyed by `(color format raw, with_depth, load)` — the render-pass variants (Phase-2d added the
    /// depth variant; item-6 gate 6 added the LOAD-op variant for cmdlist segments that must draw
    /// over the target's existing contents instead of clearing it).
    /// Keyed by `(format, with_depth, colour load, depth load, samples, extras)`. The last element
    /// is ABI 0.32's: a hash of the extra attachments' `(format, load-op)` pairs, `0` when there are
    /// none — so every single-target entry keys exactly as it did, and a two-target pass can never
    /// collide with a one-target pass whose other five words match (they are different render
    /// passes, and a framebuffer built against the wrong one has the wrong attachment count).
    render_passes: HashMap<(i32, bool, bool, bool, u32, u64), vk::RenderPass>,
    pipelines: HashMap<PipelineKey, CachedPipeline>,
    /// Reflected descriptor signatures, keyed by `(vs hash, fs hash)`.
    ///
    /// `desc_sig_of` is a pure function of the two SPIR-V blobs, and it used to run once per SEGMENT
    /// per submit — each call walking both whole modules and building six `HashMap`s plus two `Vec`s.
    /// A live batch of ~8 segments therefore walked the words 32 times per frame (two reflects and two
    /// hashes each) to produce a signature byte-identical to the previous frame's, because the guest
    /// re-sends the full SPIR-V every frame. That is the same redundancy `GeomCache`, `TexCache` and
    /// the pipeline cache were each built to remove, on the one input left out.
    ///
    /// It lives HERE rather than in its own field so it is emptied by the same `clear` that destroys
    /// the shader modules these hashes name — one lifetime, not two that can drift apart.
    desc_sigs: HashMap<(u64, u64), Option<DescriptorSig>>,
    /// Cumulative pipeline-cache hit/miss counts (Phase-2 instrumentation): the hit rate quantifies
    /// Fix A's effect — in steady state it should approach 100%.
    hits: u64,
    misses: u64,
}

impl GpuObjCache {
    /// Destroy every cached object and empty the maps. Safe between submits: a completed submit
    /// (fence already waited) holds no live reference into the cache.
    ///
    /// # Safety
    /// `dev` must be the device the cached handles were created on, and no command buffer
    /// referencing them may still be executing.
    unsafe fn clear(&mut self, dev: &ash::Device) {
        for (_, p) in self.pipelines.drain() {
            dev.destroy_pipeline(p.pipeline, None);
            dev.destroy_pipeline_layout(p.layout, None);
        }
        for (_, m) in self.shader_modules.drain() {
            dev.destroy_shader_module(m, None);
        }
        for (_, rp) in self.render_passes.drain() {
            dev.destroy_render_pass(rp, None);
        }
        // Owns no GPU object; dropped here so the memo cannot outlive the shader modules its keys
        // name and start answering for a hash that has been reused by a different module.
        self.desc_sigs.clear();
    }
}

/// Bound on the reflected-signature memo. A compositor frame uses a handful of distinct shader pairs
/// and a session accumulates tens; evict-all past this, matching how the other bounded caches here
/// behave. The entries are small (a `Vec<ReflectedRes>` each) and hold no GPU object, so the bound is
/// about keeping a long session's map from growing without limit, not about pressure.
const MAX_DESC_SIGS: usize = 256;

/// Bound on the cached zero-copy guest-scanout imports — a handful of swapchain buffers in normal
/// use; evict-all past this. (It bounded the scratch cache too until PASS RESIDENCY gave that one its
/// own, larger, LRU-evicted bound — see [`MAX_RESIDENT_SCRATCH`].)
const MAX_CACHED_SCRATCH: usize = 8;

/// PASS-RESIDENCY count bound for [`HostGpu::scratch_cache`]. Larger than [`MAX_CACHED_SCRATCH`]
/// because the key now includes the guest TARGET, and a compositor frame touches several distinct
/// ones (the scanout plus each offscreen FBO: dock, top bar, per-window surface). Too small a bound
/// would evict a target mid-pass on every frame, which is *correct* (the next segment falls back to a
/// guest-RAM preload) but gives back exactly the traffic residency exists to remove.
const MAX_RESIDENT_SCRATCH: usize = 16;

/// PASS-RESIDENCY **byte** bound for the same cache — the one that actually matters now that entries
/// are per-target rather than per-resolution. A count alone is not a memory bound: sixteen 4K surfaces
/// would be ~1.6 GiB of a GPU shared across tenants. Each entry costs roughly 3x its frame (colour
/// image + readback buffer + an optional depth attachment), so this caps the residency working set
/// near 512 MiB and evicts least-recently-used past it. Overshooting is never a correctness problem —
/// eviction only costs the evicted target its next preload.
const MAX_RESIDENT_BYTES: u64 = 512 * 1024 * 1024;

/// Key of a cached [`SizedScratch`] — `(target, width, height, format)`.
///
/// **`target` leads, and that is the whole correctness story of PASS RESIDENCY.** Before residency
/// the cache was keyed by geometry alone, and that was safe only because EVERY submit fully re-seeded
/// the colour image (a clear, or a preload copied from guest RAM) — two different render targets of
/// the same size could share one scratch because neither could observe the other's leftovers. A
/// resident surface breaks that: [`PassLoad::Resident`] deliberately reads what the previous submit
/// left in the image. Keying by the guest target address (`VulkanWorkload::scanout_addr`, which the
/// guest KMD fills in from the target BO's `dma_addr`) means two live targets CANNOT collide — a BO
/// has one address, and two live BOs cannot share one. A *recycled* address (BO freed, another
/// allocated at the same place) is covered from the other side: the first segment of any pass is
/// stamped `first_in_pass`, which always re-seeds from guest RAM, so a stale surface can never be
/// read as if it were the new target's contents.
///
/// **`with_depth` is deliberately NOT in the key** (it used to be). Depth state is per-DRAW, so it
/// changes *within* one guest render pass all the time — a game draws opaque geometry depth-tested
/// and then its HUD depth-less, in the same pass. If depth keyed the surface, that switch would move
/// the pass onto a different scratch mid-flight: the continuing segment would find no resident
/// surface, fall back to a guest-RAM preload, and read a target the earlier segments had (correctly)
/// not written back yet — silently dropping their draws. So one surface per target serves both, with
/// the depth attachment and the matching framebuffer attached lazily
/// ([`HostGpu::ensure_framebuffer`]); only the framebuffer/render-pass pair varies per draw.
///
/// `target == 0` means "not addressable" (a render-only submit, the zero-copy path, a test): such an
/// entry is never treated as resident, so those keep the pre-residency aliasing-is-fine behaviour.
type ScratchKey = (u64, u32, u32, i32, u32);

/// Build a [`ScratchKey`]. One function so the residency probe ([`HostGpu::pass_resident`]) and the
/// render that relies on it cannot drift apart — a disagreement there would render a segment into a
/// different surface than the one the caller proved was seeded.
fn scratch_key(
    target: u64,
    width: u32,
    height: u32,
    format: vk::Format,
    samples: u32,
) -> ScratchKey {
    (target, width, height, format.as_raw(), samples)
}

/// The sample count a segment may actually render at, given what its colour attachment must LOAD.
///
/// ABI 0.25. A multisampled attachment cannot be seeded from single-sample pixels: Vulkan has no
/// copy or blit between different sample counts, and a resolve only runs the other way. So a segment
/// whose colour LOADs — either `Preload` (pixels read out of guest RAM) or `Resident` (an earlier
/// segment's result, which lives in this scratch as ALREADY-RESOLVED single-sample pixels) — has no
/// legal way to begin from that content at N samples. Such a segment therefore renders at 1x.
///
/// The consequence is bounded and, importantly, is never WRONG pixels: a multisample pass that starts
/// by clearing (which is what an app rendering an MSAA framebuffer does, and the case
/// `EXT_framebuffer_multisample` exists for) gets true Nx throughout; a pass that resumes from
/// existing content renders that pass without antialiasing. Aliased is a quality shortfall; garbage
/// would be a correctness one, and the whole reason this function exists is to make the second
/// impossible.
///
/// Keeping the rule in ONE function matters because `pass_resident` and the render that trusts it
/// must agree — the same reason `scratch_key` is a function. See [`HostGpu::pass_resident`], which
/// refuses residency outright for a multisampled request so the device sends a `Preload` (which this
/// then pins to 1x) instead of a `Resident` the surface could not honour.
/// What [`HostGpu::verify_scanout`] found. `hit` without `exact` is the dangerous case: the host holds
/// a surface for this target and it does NOT match guest memory, so sourcing the present from it would
/// stream a stale but entirely plausible frame.
#[derive(Debug, Default, Clone, Copy)]
pub struct VerifyReport {
    /// A single-sample scratch surface exists for this target and geometry.
    pub hit: bool,
    /// That surface holds a finished render (its fence was waited).
    pub color_valid: bool,
    /// Its bytes are identical to the guest's scanout.
    pub exact: bool,
    pub diff_bytes: usize,
    pub first_off: usize,
    /// The format the surface was actually keyed at — reported rather than assumed, so a mismatch
    /// between the present's `wire::format` and the scratch's `tex_format` shows up as a wrong format
    /// instead of as a silent miss.
    pub format: i32,
    pub samples: u32,
    /// The comparison was abandoned because the non-coherent readback could not be invalidated; the
    /// other fields carry no information in that case.
    pub invalidate_failed: bool,
    /// The frame was delivered by writing the guest's imported pages DIRECTLY, so the host readback
    /// buffer this probe compares against was never filled for it. The other fields carry no
    /// information in that case — reported rather than silently compared, because comparing a stale
    /// readback against a fresh scanout produces a divergence that is an artefact of the probe.
    pub readback_bypassed: bool,
    /// The comparison was made against a fresh copy taken from the resident IMAGE rather than from the
    /// readback staging buffer. This is the only way the number means anything on the zero-copy path,
    /// where the staging buffer is never filled — see `HostGpu::image_capture`.
    pub image_read: bool,
}

/// The scratch objects `HostGpu::image_capture` needs to copy a resident image out for the audit.
///
/// Deliberately its own buffer and NOT `SizedScratch::readback`. That one is the SEED staging buffer
/// for the next preload; overwriting it here would corrupt the next frame's LOAD — a diagnostic that
/// changes the picture it is diagnosing. Built once and reused, grown when a bigger surface shows up.
struct AuditKit {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    /// Persistent mapping, as `usize` so the kit stays `Send` (same reason `SizedScratch::rb_ptr` is).
    ptr: usize,
    size: u64,
    /// Whether `mem` is HOST_COHERENT; if not it is HOST_CACHED and must be invalidated before each
    /// CPU read.
    coherent: bool,
}

/// A resident colour surface handed to a consumer outside this device — see
/// `HostGpu::export_scanout_fd` (gated behind the `export-surface` feature, so this is a plain
/// reference rather than an intra-doc link: the target is not compiled by default).
///
/// `fd` is OWNED: close it, or every exported frame leaks a descriptor. Deliberately NOT a type with
/// a `Drop` that closes it, because the consumer this exists for (CUDA's
/// `cuImportExternalMemory`) takes ownership of the fd on success and closes it itself; a `Drop`
/// here would double-close on the happy path, which is worse than a leak on the error path.
#[derive(Debug)]
pub struct ExportedSurface {
    pub fd: i32,
    /// WHAT the fd is — `DMA_BUF_EXT` or `OPAQUE_FD`. The consumer differs by vendor and cannot
    /// infer this: a dma-buf goes to VA-API (AMD/Intel), an opaque fd to CUDA/NVENC (NVIDIA), and
    /// handing one to the other's importer fails in ways that look like a corrupt frame.
    pub handle_type: vk::ExternalMemoryHandleTypeFlags,
    /// The whole allocation, which is what an importer must map — NOT `width*height*4`. A tiled
    /// image's allocation is larger than its pixels, and importing the pixel count would fail or,
    /// worse, succeed against a truncated view.
    pub size: u64,
    pub width: u32,
    pub height: u32,
    /// The **`VkFormat`** the surface was created with, as its raw value (37 = `R8G8B8A8_UNORM`,
    /// 44 = `B8G8R8A8_UNORM`) — NOT the wire texture-format tag, which is a different numbering.
    /// An importer needs this to interpret the bytes, and it is reported rather than assumed
    /// because the guest chooses the channel order and the host renders in it.
    pub format: i32,
}

/// Every sample count a scratch surface may exist at, in probe order. Single-sample first because it
/// is overwhelmingly the common case and because a preloading pass is pinned to it.
const SCRATCH_SAMPLE_COUNTS: [u32; 3] = [1, 2, 4];

/// The sample count at which a surface for `(target, width, height, format)` is ALREADY resident, if
/// any — the answer to "what count is this guest render pass running at?".
///
/// ABI 0.25 and PASS RESIDENCY interact badly without this. [`effective_samples`] pins a PRELOADING
/// segment to 1x, which is right on its own terms (guest RAM carries no per-sample data, so there is
/// no legal way to seed an N-sample attachment from it). But a guest pass whose FIRST segment
/// preloads and whose later segments continue would then key its first surface at 1x while the
/// residency probe asked for Nx. The two keys never meet, and both outcomes are silent corruption:
/// the probe misses, the device preloads again, and the re-seed overwrites the earlier segments'
/// output with stale guest pixels — every segment but the last is lost, with no error anywhere. Or
/// an older Nx surface for the same target is still valid and the pass continues into LAST FRAME's
/// pixels.
///
/// The invariant that fixes it is **one pass, one surface**: whatever count the pass's first segment
/// established is the count every later segment must use. So the probe and the record path both ask
/// THIS rather than recomputing from the wire.
fn resident_samples(
    cache: &HashMap<ScratchKey, SizedScratch>,
    target: u64,
    width: u32,
    height: u32,
    format: vk::Format,
) -> Option<u32> {
    SCRATCH_SAMPLE_COUNTS.into_iter().find(|&s| {
        cache
            .get(&scratch_key(target, width, height, format, s))
            .is_some_and(|ss| ss.color_valid)
    })
}

fn vk_sample_flags(samples: u32) -> vk::SampleCountFlags {
    match samples {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        // Fail SAFE, not closed: an unexpected count degrades to single-sample (aliased but correct)
        // rather than producing an invalid attachment that would fail render-pass creation and drop
        // the frame. The guest ICD already clamps to {1,2,4} and the device re-validates, so reaching
        // this arm means a malformed payload, not a legitimate count.
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

/// The sample count a segment may actually render at, given what its colour attachment must LOAD.
///
/// ABI 0.25. Vulkan has no copy or blit between different sample counts and a resolve only runs
/// multi->single, so the question is whether the content a segment starts from exists AT N SAMPLES.
/// That differs by load flavour, and only one of the three is a problem:
///
/// * [`PassLoad::Clear`] - nothing to seed. True Nx. This is what an app rendering a multisampled
///   framebuffer does, and the case `EXT_framebuffer_multisample` exists for.
/// * [`PassLoad::Resident`] - a later segment of the SAME guest render pass, rendering into the SAME
///   scratch. The multisample image is right there holding the earlier segments at full sample
///   resolution, so the MSAA attachment simply LOADs it. True Nx, and the per-sample data is never
///   round-tripped through a resolve. (The scratch key includes the sample count, so a resident
///   surface is always the same count as the segment claiming it.)
/// * [`PassLoad::Preload`] - the seed is `width*height*4` bytes read out of GUEST RAM: single-sample
///   pixels, with no per-sample information to reconstruct. There is no legal way to begin an
///   N-sample attachment from them, so such a segment renders at 1x.
///
/// The fallback is bounded and, importantly, never produces WRONG pixels - a pass that resumes from
/// guest memory renders without antialiasing. Aliased is a quality shortfall; garbage would be a
/// correctness one, and making the second impossible is the whole point of this function.
///
/// Keeping the rule in ONE place matters because the render pass, the pipeline, the framebuffer and
/// the scratch key must all agree on the count - the same reason [`scratch_key`] is a function.
fn effective_samples(requested: u32, preloads: bool) -> u32 {
    if preloads || requested == 0 {
        1
    } else {
        requested
    }
}

/// Per-(w,h) reusable per-frame objects for the 3D readback path (Fix B). The alloc-heavy pieces —
/// the color image + its device memory, the readback buffer + its host-visible memory (mapped once,
/// `rb_ptr`), the framebuffer, command pool, and fence — persist across submits; only the command
/// buffer is re-recorded each frame. `rb_ptr` is a `usize` so the struct stays `Send+Sync` (HostGpu
/// is shared); the pointee lives as long as `rb_mem`. The render pass is owned by the pipeline cache.
/// One ABI 0.32 EXTRA colour attachment's host-side surface — everything the pass needs to render
/// into colour target `i > 0` and get the pixels back into the guest buffer they came from.
///
/// It is a full surface rather than a view onto the target because that is what these attachments
/// are: independent guest images of their own format, written by the same draws. A deferred
/// G-buffer's normal target is `R16G16B16A16_SFLOAT` while its albedo is `R8G8B8A8_UNORM`; nothing
/// about one can be derived from the other.
///
/// Lives on [`SizedScratch`] and is rebuilt only when the pass's attachment SET changes (count,
/// format or pitch), so a pass that renders the same G-buffer every frame allocates once. It is
/// deliberately NOT part of [`ScratchKey`]: keying the target surface by its extras would make an
/// MRT pass and an ordinary pass into the same address two different cache entries, and the
/// compositor's hot single-target surface would be evicted by any app that opened a G-buffer.
struct ExtraSurface {
    image: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
    /// The transient N-sample twin, non-null only when the surface's pass is multisampled. Vulkan
    /// requires `pResolveAttachments` to have one entry per colour attachment, so under MSAA EVERY
    /// target rasterizes into its own multisample image and resolves into `image` — the same
    /// arrangement attachment 0 has had since ABI 0.25, applied per target.
    msaa_image: vk::Image,
    msaa_mem: vk::DeviceMemory,
    msaa_view: vk::ImageView,
    /// Host-visible staging, used in BOTH directions: it seeds the attachment from its guest pages
    /// when the load-op is LOAD, and it receives the rendered pixels on write-back. One buffer
    /// because the two never overlap — the seed happens before the pass, the read-back after it.
    staging: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    staging_ptr: usize,
    /// Whether `staging_mem` is HOST_COHERENT; if not it must be flushed after a seed and
    /// invalidated before a write-back read.
    staging_coherent: bool,
    /// `row_pitch * height` — the PITCHED byte size, which is what the guest buffer occupies and
    /// therefore what the staging buffer must hold.
    size: u64,
    format: vk::Format,
    /// The wire pitch this surface was built for. Part of what makes a rebuild necessary, because
    /// the buffer↔image copies are expressed in it.
    row_pitch: u32,
}

impl ExtraSurface {
    /// # Safety
    /// `dev` must be the owning device and no submit using these objects may still be in flight.
    unsafe fn destroy(&self, dev: &ash::Device) {
        dev.unmap_memory(self.staging_mem);
        dev.destroy_buffer(self.staging, None);
        dev.free_memory(self.staging_mem, None);
        dev.destroy_image_view(self.view, None);
        dev.destroy_image(self.image, None);
        dev.free_memory(self.mem, None);
        if self.msaa_image != vk::Image::null() {
            dev.destroy_image_view(self.msaa_view, None);
            dev.destroy_image(self.msaa_image, None);
            dev.free_memory(self.msaa_mem, None);
        }
    }
}

struct SizedScratch {
    image: vk::Image,
    img_mem: vk::DeviceMemory,
    view: vk::ImageView,
    /// Bumped every time a submit renders into `image`. **This is how the present knows whether the
    /// frame changed without looking at a single pixel.** The encoder needs that answer, and the two
    /// ways of getting it from the pixels — hashing the surface or memcmp-ing it against the last one
    /// — are both a full-frame pass on the vfio-user callback thread with the guest vCPU parked,
    /// which is the cost the resident source exists to remove. `color_valid` cannot stand in for it:
    /// it is set after every submit including mid-pass ones, so it says the surface holds A frame, not
    /// WHICH one.
    image_write_seq: u64,
    /// The colour attachment's format — the same one [`ScratchKey`] is keyed on. Kept here so the
    /// record path can pick the correct `VkClearColorValue` arm without re-deriving it from the wire
    /// tag: for ABI 0.25's pure-integer targets the `float32` arm is undefined behaviour.
    format: vk::Format,
    /// ABI 0.25 MULTISAMPLE: rasterization samples for this surface (1, 2 or 4), fixed at build time
    /// and part of [`ScratchKey`] — two sample counts cannot share a render pass, a framebuffer or an
    /// image, so they get separate surfaces rather than a mutable one.
    samples: u32,
    /// The transient multisample colour attachment, present only when `samples > 1` (null otherwise).
    ///
    /// It is attachment 0 of the render pass and `image` is its `pResolveAttachments` entry, so the
    /// GPU resolves into the ordinary single-sample target at `EndRenderPass`. That is what keeps the
    /// whole rest of the pipeline — readback, residency, write-back, present — completely unaware
    /// that a pass was multisampled: `image`, its size, format and layout are identical either way,
    /// and the MSAA image never leaves the host. DEVICE_LOCAL only; it is never mapped or read back.
    msaa_image: vk::Image,
    msaa_mem: vk::DeviceMemory,
    msaa_view: vk::ImageView,
    /// Colour-only framebuffer (`[view]`), built on first use by [`HostGpu::ensure_framebuffer`].
    framebuffer: vk::Framebuffer,
    /// Colour+depth framebuffer (`[view, depth_view]`), built on first use. BOTH live here because
    /// depth is per-draw state that changes within a single guest render pass, and PASS RESIDENCY
    /// requires the whole pass to keep ONE colour surface — see [`ScratchKey`].
    framebuffer_depth: vk::Framebuffer,
    readback: vk::Buffer,
    rb_mem: vk::DeviceMemory,
    rb_ptr: usize,
    /// Whether `rb_mem` is HOST_COHERENT; if not it is HOST_CACHED and must be invalidated before
    /// each CPU read so the GPU's writes are visible.
    rb_coherent: bool,
    /// The external handle type this surface's memory was allocated for, or `empty()` when it was not
    /// allocated exportable. Recorded rather than re-derived because the choice is the driver's and
    /// was made at build time: exporting with a handle type the allocation did not ask for is invalid
    /// usage, and on a host that may be NVIDIA (opaque_fd) or Mesa (dma_buf) the answer differs.
    // Which external-memory handle type this scratch's image was CREATED with. Read only by the
    // `export-surface` API, but recorded unconditionally: it is a property of an image that
    // already exists and cannot be recovered afterwards, so dropping it would mean the gated path
    // could never be switched on for an image built while it was off.
    #[cfg_attr(not(any(feature = "export-surface", test)), allow(dead_code))]
    export_handle: vk::ExternalMemoryHandleTypeFlags,
    /// Whether `readback` actually mirrors the last frame written to `image`. False once a frame has
    /// been delivered straight into the guest's imported pages, which skips the readback entirely —
    /// the buffer then holds an OLDER frame, and anything that reads it (only
    /// [`HostGpu::verify_scanout`]) must say so instead of comparing stale bytes.
    rb_fresh: bool,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    size: u64,
    /// Phase-2d depth attachment (image + memory + view), attached lazily the first time a
    /// depth-testing draw lands on this target; all null until then. `framebuffer_depth` binds it at
    /// attachment 1, and the record path adds a depth clear value.
    has_depth: bool,
    depth_image: vk::Image,
    depth_mem: vk::DeviceMemory,
    depth_view: vk::ImageView,
    /// PASS RESIDENCY: this scratch's `image` holds a finished render of its keyed target and is in
    /// `TRANSFER_SRC_OPTIMAL` — so a later segment of the same guest render pass may LOAD it in place
    /// instead of re-reading the target out of guest RAM. Set only after a submit's fence is waited;
    /// cleared on any failure and by [`HostGpu::forget_resident_targets`].
    color_valid: bool,
    /// PASS RESIDENCY, depth half: the depth image is initialized (a pass has cleared/written it) and
    /// is in `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`, so a continuing depth segment may LOAD it instead of
    /// clearing. Separate from `color_valid` because the depth attachment is created lazily and is
    /// simply not referenced by a depth-less segment — its contents survive independently.
    depth_valid: bool,
    /// ABI 0.32 MRT: the surfaces for colour attachments 1..N, empty for a single-target pass — and
    /// empty is the state the whole pre-0.32 path runs in, so nothing here is reached by a
    /// compositing desktop. Rebuilt when [`Self::extras_shape`] stops matching what a segment asks
    /// for; see [`HostGpu::ensure_extras`].
    extras: Vec<ExtraSurface>,
    /// What `extras` was built for: `(format tag, row_pitch)` per attachment, in attachment order.
    /// Compared against the incoming set to decide a rebuild — the count alone is not enough, since
    /// two passes can both use two attachments and disagree about their formats.
    extras_shape: Vec<(u32, u32)>,
    /// LRU stamp (a monotonic submit counter) — evicting the least-recently-used entry keeps a hot
    /// target resident when the cache is at its bound, where the old drain-everything would have
    /// dropped residency for every target on every overflow.
    last_used: u64,
}

/// Phase-2b: the guest's mesh uploaded to GPU-visible buffers for **one** submit. Host-visible +
/// coherent so the forwarded bytes memcpy straight in (no staging buffer/copy — correctness-first;
/// a by-id resource cache that skips re-uploading a static mesh every frame is a perf follow-up, see
/// `docs/3D-COMPLETENESS-ROADMAP.md`). Created per submit and destroyed only after that submit's
/// fence completes — the recorded draws reference these buffers until then.
///
/// `Copy` (just Vulkan handles): the Fix-F geometry cache hands out a binding-only copy of a
/// cache-owned mesh without transferring ownership — the copy is bound into the frame's command
/// buffer while the cache retains the sole `destroy` right.
#[derive(Clone, Copy)]
struct GeometryGpu {
    /// `(buffer, memory)` for the PER-VERTEX stream (binding 0) — `None` for an instance-only mesh
    /// (ABI 0.23), whose vertex shader synthesizes its positions from `gl_VertexIndex`.
    vbo: Option<(vk::Buffer, vk::DeviceMemory)>,
    /// `(buffer, memory)` for the PER-INSTANCE stream (binding 1, ABI 0.23) — `None` when the mesh has
    /// no per-instance attributes, which is every pre-0.23 payload.
    inst: Option<(vk::Buffer, vk::DeviceMemory)>,
    /// `(buffer, memory)` — `None` for non-indexed geometry.
    ibo: Option<(vk::Buffer, vk::DeviceMemory)>,
}

impl GeometryGpu {
    /// # Safety
    /// `dev` must be the device the buffers were created on, and no command buffer referencing them
    /// may still be executing (the caller waits the submit fence first).
    unsafe fn destroy(&self, dev: &ash::Device) {
        for (b, m) in [self.vbo, self.inst, self.ibo].into_iter().flatten() {
            dev.destroy_buffer(b, None);
            dev.free_memory(m, None);
        }
    }
}

/// Phase-2c: a sampled texture uploaded to the GPU for **one** submit — a host-visible staging buffer
/// (filled with the guest's RGBA8), a device-local sampled image, its view, a sampler, and a
/// descriptor pool + set (binding 0 = image, binding 1 = sampler). The staging→image copy + layout
/// transitions are recorded into the frame's command buffer (before the render pass); everything is
/// freed after the submit fence. Per submit (texture content varies); a by-id cache is a follow-up.
/// The descriptor pool + set no longer live here — they live in [`FrameDescriptors`] so a UBO and a
/// texture can share one set (Phase-2c UBO composition).
struct TextureGpu {
    staging: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    image: vk::Image,
    image_mem: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    width: u32,
    height: u32,
    /// ABI 0.27: the staging buffer's row stride in TEXELS (`buffer_row_length_for`), `0` when the
    /// pixels are tightly packed — which is Vulkan's own "derive it from imageExtent.width".
    ///
    /// It has to be carried on the upload rather than derived at copy time because the copy is
    /// recorded later, into the frame's command buffer, with only this struct in hand. Without it
    /// this path read a padded window's pixels at the wrong stride and sheared every row — and the
    /// length check upstream rejected the texture outright first, failing the whole submit for every
    /// accelerated client window, which is all of them.
    row_texels: u32,
}

impl TextureGpu {
    /// # Safety
    /// `dev` must be the owning device and no submit referencing these objects may still be in flight.
    unsafe fn destroy(&self, dev: &ash::Device) {
        dev.destroy_sampler(self.sampler, None);
        dev.destroy_image_view(self.view, None);
        dev.destroy_image(self.image, None);
        dev.free_memory(self.image_mem, None);
        // Null when the source was an imported guest page range — that buffer is cache-owned and
        // shared with every other texture in the same allocation; freeing it here would be a
        // use-after-free for all of them.
        if self.staging != vk::Buffer::null() {
            dev.destroy_buffer(self.staging, None);
            dev.free_memory(self.staging_mem, None);
        }
    }
}

// ─── Fix F: host resource cache (content-addressed textures + meshes) ───────────────────────────
//
// The forwarded ICD re-sends a draw's FULL textures + vertex/index bytes every frame (findings #4/#8):
// a static-art game therefore re-uploaded megabytes to the GPU per frame — a fresh VkImage/staging
// buffer + VkDeviceMemory alloc + CPU memcpy + GPU copy for every texture, every mesh, 60×/s — all of
// it redundant. Fix F content-addresses those read-only resources so identical content uploads ONCE
// and is reused: the per-frame CPU marshaling + alloc churn (the "still rendering via CPU" cost) and
// the GPU upload collapse to a descriptor write on a hit. Read-only + the single-submit-thread +
// fence-per-frame invariant make sharing across submits sound (no in-flight reference at eviction).

/// Fast content hash for cache-addressing read-only GPU resources. The forwarding ICD re-sends a
/// resource's FULL bytes every frame, so this runs on the single submit thread on **every** frame
/// (including 100%-hit steady state) — a byte-at-a-time FNV (~1 GB/s, a serial multiply chain) would
/// add ~16 ms/frame for a 16 MB texture, blowing the frame budget on a HIT. So it hashes four
/// independent lanes of 8-byte words (ILP + 8× width ⇒ ~10-16 GB/s) and folds in the length. Not
/// cryptographic — dedup only; the callers additionally fold in dims/type so a shared prefix can't
/// collide. (A truly O(1) key needs a guest resource id / buffer generation from the wire — a Tier-4
/// follow-up; this keeps the per-frame scan cheap until then.)
fn content_hash(data: &[u8]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    // Four distinct non-zero seeds so the lanes decorrelate.
    let mut h = [
        0xcbf2_9ce4_8422_2325u64,
        0x8422_2325_cbf2_9ce4,
        0x0100_0000_01b3_beef,
        0xdead_beef_cafe_f00d,
    ];
    let mut chunks = data.chunks_exact(32);
    for c in &mut chunks {
        for (lane, hl) in h.iter_mut().enumerate() {
            let w = u64::from_le_bytes(c[lane * 8..lane * 8 + 8].try_into().unwrap());
            *hl = (*hl ^ w).wrapping_mul(PRIME);
        }
    }
    let mut acc =
        h[0] ^ h[1].rotate_left(16) ^ h[2].rotate_left(32) ^ h[3].rotate_left(48);
    // Tail (< 32 bytes): fold remaining whole words, then leftover bytes.
    let rem = chunks.remainder();
    let mut words = rem.chunks_exact(8);
    for c in &mut words {
        acc = (acc ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(PRIME);
    }
    for &b in words.remainder() {
        acc = (acc ^ b as u64).wrapping_mul(PRIME);
    }
    acc ^ (data.len() as u64).wrapping_mul(PRIME)
}

/// Submit-scoped memo of [`content_hash`] results, keyed by the exact `(address, length)` of the
/// bytes hashed.
///
/// The forwarding ICD re-sends every bound texture on EVERY segment, and ABI 0.24 puts ~8 segments
/// of one render pass into a single submit — so the compositor's wallpaper and glyph atlases are
/// walked byte by byte once per segment, for a cache lookup that hits 96 % of the time. Live
/// (`tex_resid` profile counter): **1.93 MiB of by-resid texture per segment**, i.e. ~15 MiB
/// re-walked per submit to learn nothing new.
///
/// **Why `(ptr, len)` is a sound key, and only for one submit.** A by-resid texture is BORROWED
/// from guest RAM, which the guest can mutate in place at the same address — so the memo may not
/// outlive the window in which those bytes are known to be still. That window is exactly one
/// submit: the guest vCPU is blocked inside its synchronous, trapped doorbell ioctl for the whole
/// of it, which is the same invariant that already lets the miss path read the pixels twice
/// (`resolve_frame_textures` hashes, stages, then re-hashes to catch a violation).
///
/// This type is therefore always a LOCAL of the render call and dropped with it. It is deliberately
/// **not** a field of [`HostGpu`]: a memo that survived a submit would return a stale hash for
/// mutated pixels and the content-addressed cache would hand back the PREVIOUS image — a silently
/// wrong frame, which is the worst failure mode in this file.
#[derive(Default)]
struct HashMemo {
    map: HashMap<(usize, usize), u64>,
    /// Re-walks avoided, and bytes actually walked — the counters that say whether the memo did
    /// anything, so a win here cannot be claimed from a changed workload.
    hits: u64,
    walked_bytes: u64,
    /// Nanoseconds spent inside [`content_hash`], beside the bytes it walked. Bytes alone cannot
    /// answer the question that matters here: these bytes live in the guest's shared `memfd` mapping,
    /// not in this process's heap, so the rate they can be read at is an open question and not one a
    /// bandwidth figure taken over a local `Vec` can settle.
    walked_ns: u64,
}

impl HashMemo {
    /// [`content_hash`] of `data`, computed once per distinct `(address, length)` per submit.
    fn hash(&mut self, data: &[u8]) -> u64 {
        if data.is_empty() {
            return content_hash(data); // one multiply; not worth a map entry
        }
        let key = (data.as_ptr() as usize, data.len());
        if let Some(&h) = self.map.get(&key) {
            self.hits += 1;
            return h;
        }
        let t = Instant::now();
        let h = content_hash(data);
        self.walked_ns += t.elapsed().as_nanos() as u64;
        self.walked_bytes += data.len() as u64;
        // A pathological batch cannot grow this without bound; dropping it only costs re-walks.
        if self.map.len() >= 4096 {
            self.map.clear();
        }
        self.map.insert(key, h);
        h
    }
}

/// Fix F cache bounds. A guest flooding unique meshes/textures can't grow the caches without limit:
/// at either the entry-count or the byte cap the whole cache is bulk-evicted and repopulated on
/// demand (fail-closed, matching the pipeline/scratch caches). The byte caps bound host VRAM.
const MAX_CACHED_GEOM: usize = 256;
const MAX_CACHED_GEOM_BYTES: usize = 128 * 1024 * 1024;
const MAX_CACHED_TEX: usize = 512;
const MAX_CACHED_TEX_BYTES: usize = 512 * 1024 * 1024;
/// Cap on distinct guest page ranges imported for texture uploads. Each costs one `vkAllocateMemory`
/// and no VRAM (the pages are the guest's), so this bounds descriptor-side bookkeeping rather than
/// memory; past it the importer declines and the staging copy takes over, which is slower but always
/// correct.
const MAX_CACHED_TEX_IMPORTS: usize = 512;

/// Content key for a cached mesh: the vertex bytes, the index bytes, both lengths, and the index
/// width — anything that changes the uploaded buffers changes the key.
/// (The hot path calls [`geom_key_from`] with memoized hashes; this unmemoized form is the
/// reference the equivalence tests pin the two against.)
#[allow(dead_code)]
fn geom_key(g: &Geometry) -> u64 {
    geom_key_from(
        content_hash(g.vertex_data),
        content_hash(g.index_data),
        content_hash(g.instance_data),
        g,
    )
}

/// [`geom_key`] with the three content hashes supplied — so the hot path can take them from a
/// submit-scoped [`HashMemo`] instead of re-walking bytes it already walked this submit. The mixing
/// is identical; splitting it is what keeps the memoized and unmemoized keys byte-for-byte equal.
fn geom_key_from(vertex: u64, index: u64, instance: u64, g: &Geometry) -> u64 {
    let mut h = vertex ^ index.rotate_left(32);
    h ^= (g.vertex_data.len() as u64).wrapping_mul(0x0000_0100_0000_01b3);
    h ^= (g.index_data.len() as u64).rotate_left(17);
    h ^= (g.index_u32 as u64) << 1;
    // ABI 0.23: the per-instance stream is a THIRD uploaded buffer this entry owns, so it is part of
    // the key — two draws with identical vertices but different per-instance data are different meshes,
    // which for an instanced renderer is the common case (the vertex stream is often empty and the
    // instance stream is the entire frame).
    h ^= instance.rotate_left(48);
    h ^= (g.instance_data.len() as u64).rotate_left(5);
    h
}

/// Content key for a cached texture: the RGBA bytes, the dimensions, the sampler mode (a linear
/// vs. nearest / repeat vs. clamp-edge/clamp-border / border-colour change produces a different
/// sampler, so it is part of the key — else a re-sample with new addressing reuses a stale sampler),
/// the pixel format, and the component swizzle.
///
/// **The cache entry owns a `VkImageView`, so EVERYTHING baked into that view has to be in the key.**
/// The swizzle (ABI 0.20) is baked into the view, and GL hands the same image to several views with
/// different swizzles as a matter of course: zink emulates `GL_ALPHA` / `GL_LUMINANCE` /
/// `GL_LUMINANCE_ALPHA` as one `R8`/`RG8` image seen through three different component mappings, and
/// `zink_clamp_void_swizzle` gives an alpha-less view of an RGBA image `A = ONE` while a plain view of
/// the same bytes keeps the real alpha. Keyed on content alone, the second of any such pair is a cache
/// HIT on the first and silently samples the first one's channels.
fn tex_key(t: &Texture) -> u64 {
    tex_key_from(content_hash(t.rgba), t)
}

/// [`tex_key`] with the pixel content hash supplied — see [`geom_key_from`]. The volatile re-check
/// in [`HostGpu::resolve_frame_textures`] deliberately keeps calling [`tex_key`]: its whole job is to
/// walk the bytes a SECOND time and notice if they moved, which a memo would defeat.
fn tex_key_from(content: u64, t: &Texture) -> u64 {
    let mut h = content;
    h ^= ((t.width as u64) << 40) ^ ((t.height as u64) << 8);
    h ^= (t.sampler.linear as u64) << 2;
    h ^= (t.sampler.repeat as u64) << 3;
    h ^= (t.sampler.clamp_to_border as u64) << 4;
    h ^= (t.sampler.border as u64) << 5;
    // Fold the V axis's own wrap (ABI 0.21). The cache hands back a whole VkSampler, so two textures
    // with identical pixels but different T addressing MUST NOT collide — that is precisely the
    // `(REPEAT_s, CLAMP_TO_EDGE_t)` vs `(CLAMP_TO_EDGE_s, REPEAT_t)` pair `wrap-modes` draws
    // side-by-side. Distinct shifts from the U bits above so no swap of the two cancels out, and bits
    // 60/61 sit above every other lane here (width tops out at 16384 ⇒ bits 40–54, the swizzle codes
    // end at bit 58), so neither can be cancelled by the fields around it.
    h ^= (t.sampler.repeat_v as u64) << 60;
    h ^= (t.sampler.clamp_to_border_v as u64) << 61;
    // Fold the MINIFICATION filter (ABI 0.29). Same argument as the V axis: the entry hands back a
    // whole VkSampler, and `linear` at bit 2 now describes magnification ONLY, so two textures with
    // identical pixels that differ only in min filter would otherwise collide and the second would
    // silently sample through the first one's sampler. Resolved through `min_filter_linear` so a
    // texdesc that never expressed a min filter keys identically to how it did before the split —
    // an old payload must not invalidate a cache entry a new one would hit.
    h ^= (t.sampler.min_filter_linear() as u64) << 62;
    // Fold the pixel format (ABI 0.16): same bytes reinterpreted in a different format are a distinct
    // texture, so they must not collide in the resident-texture cache.
    h ^= (t.format.as_raw() as u64) << 20;
    // Fold the component swizzle (ABI 0.20). Four independent 3-bit-wide codes (VK_COMPONENT_SWIZZLE_
    // IDENTITY..A = 0..6) placed at distinct shifts so no permutation of them cancels out; rotated away
    // from the format/dimension lanes above.
    h ^= (t.swizzle.r.as_raw() as u64) << 44;
    h ^= (t.swizzle.g.as_raw() as u64) << 48;
    h ^= (t.swizzle.b.as_raw() as u64) << 52;
    h ^= (t.swizzle.a.as_raw() as u64) << 56;
    // Fold the row pitch (ABI 0.27). The cache entry owns an uploaded VkImage, and the pitch decides
    // how `rgba` was WALKED to produce it — the same bytes read at two different strides are two
    // different images. Rotated into the high lanes so it cannot cancel the dimensions it sits
    // beside; the common packed texture folds a 0 and keys exactly as it did before.
    h ^= (t.row_pitch as u64).rotate_left(24);
    h
}

/// Domain separator for identity keys, so an identity-keyed entry and a content-keyed one can never
/// name the same slot of the one shared map. A collision would need a content hash to land exactly on
/// `ident ^ this`, i.e. the same 2⁻⁶⁴ the content-addressed cache already accepts everywhere else.
const TEX_IDENT_DOMAIN: u64 = 0xC0FF_EE01_5EED_1DEA;

/// [`tex_key_from`] for a texture that has an [`ident`](Texture::ident): the same folding of
/// everything the entry's `VkImage`/view/sampler bake in, but over the SOURCE BUFFER's identity
/// instead of over its bytes.
///
/// Sharing the folding with `tex_key_from` rather than re-listing the fields is deliberate: every
/// field in that list is there because the entry owns an object built from it, and a second copy of
/// the list is a place for the two to drift the next time a field is added.
///
/// The content is *deliberately absent* — that is the whole point. What the image currently holds is
/// tracked on the entry ([`ResidentTexture::content`]), where a change is a re-upload into the same
/// image rather than a new cache line.
fn tex_ident_key(ident: u64, t: &Texture) -> u64 {
    tex_key_from(ident.rotate_left(7) ^ TEX_IDENT_DOMAIN, t)
}

/// Fix F: a mesh uploaded ONCE and reused across frames, keyed by [`geom_key`]. Cache-owned
/// (persistent for the VM/process lifetime; bulk-evicted at the cap or on drop) — never destroyed
/// per frame, unlike a per-submit [`GeometryGpu`].
struct ResidentGeometry {
    gpu: GeometryGpu,
}

/// Fix F: a sampled texture uploaded ONCE and reused across frames, keyed by [`tex_key`]. Holds no
/// staging buffer — the staging→image copy runs on a dedicated one-off submit at upload time
/// ([`HostGpu::record_and_submit_uploads`]), leaving the image `SHADER_READ_ONLY_OPTIMAL` before any
/// frame samples it. Cache-owned; never destroyed per frame.
struct ResidentTexture {
    image: vk::Image,
    image_mem: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    /// Which pixels the image currently HOLDS, for an identity-keyed entry ([`Texture::ident`]):
    /// [`content_hash`] of the bytes the last upload copied in. A lookup whose hash matches is a true
    /// hit and uploads nothing; a mismatch re-uploads into this same image.
    ///
    /// `None` is the **poisoned** state and always re-uploads. It is how the volatile case — the guest
    /// mutating a texture it is concurrently sampling, so the bytes staged are not the bytes hashed —
    /// is made safe without hiding the entry: the frame still renders (nothing is dropped) but no
    /// later frame may trust this stamp. Content-keyed entries leave it `None` for the same reason
    /// they always have: for them the KEY is the content, so the stamp has no work to do.
    content: Option<u64>,
    /// Staging buffer kept alive and permanently mapped across frames, created the first time this
    /// texture proves DYNAMIC (i.e. on its first in-place refresh).
    ///
    /// Lazy on purpose. A glyph atlas or a wallpaper is uploaded once and never touched again, and
    /// giving every such entry a second host-visible copy of itself would double the cache's memory
    /// to buy nothing. A compositor window, which is re-uploaded every frame forever, gets the buffer
    /// on its second appearance and then never pays `vkCreateBuffer` + `vkAllocateMemory` +
    /// `vkMapMemory` + `vkUnmapMemory` for ~9 MiB again.
    stage: Option<StageBuf>,
}

impl ResidentTexture {
    /// # Safety
    /// `dev` must be the owning device and no submit referencing these objects may still be in flight
    /// (the caller waits device-idle / the per-frame fence before evicting).
    unsafe fn destroy(&self, dev: &ash::Device) {
        dev.destroy_sampler(self.sampler, None);
        dev.destroy_image_view(self.view, None);
        dev.destroy_image(self.image, None);
        dev.free_memory(self.image_mem, None);
        if let Some(s) = &self.stage {
            s.destroy(dev);
        }
    }
}

/// A host-visible, permanently-mapped staging buffer owned by a [`ResidentTexture`] across frames —
/// the buffer an in-place refresh copies the guest's new pixels into before the GPU copies them on
/// into the image.
///
/// Permanently mapped because the alternative is a `vkMapMemory`/`vkUnmapMemory` pair per frame per
/// dynamic texture, which is a page-table edit for a mapping that will be wanted again in 16 ms.
/// Vulkan places no bound on how long a memory object may stay mapped.
struct StageBuf {
    buffer: vk::Buffer,
    mem: vk::DeviceMemory,
    /// The persistent mapping of `mem`, valid for `size` bytes for the buffer's whole life.
    ptr: usize,
    size: usize,
}

impl StageBuf {
    /// # Safety
    /// `dev` must be the owning device and no submit reading this buffer may still be in flight.
    unsafe fn destroy(&self, dev: &ash::Device) {
        dev.unmap_memory(self.mem);
        dev.destroy_buffer(self.buffer, None);
        dev.free_memory(self.mem, None);
    }
}

/// Fix F: a cache-miss texture that has been allocated + staged but whose staging→image copy has not
/// yet been submitted. A frame's misses are collected as `PendingTexUpload`s and their copies recorded
/// into ONE shared upload command buffer with a single submit (so K new textures cost one GPU
/// round-trip, not K) — the burst-miss latency the per-texture blocking upload would otherwise spike.
struct PendingTexUpload {
    /// Where this texture's descriptors go once the upload lands (reflected from the shaders).
    slot: TexSlot,
    key: u64,
    image: vk::Image,
    image_mem: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    /// Host-visible staging this upload OWNS and must free — `null` when the pixels are read
    /// straight out of the guest's imported pages and no host copy was made at all.
    staging: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    /// The buffer the copy actually reads, and where in it the pixels start. Either `staging` at 0,
    /// or a cached guest import at the pixels' offset inside its page.
    src: vk::Buffer,
    src_offset: u64,
    width: u32,
    height: u32,
    /// `VkBufferImageCopy::bufferRowLength` for the staging read — the guest's row stride expressed in
    /// TEXELS (ABI 0.27), or `0` for a tightly packed source. Resolved at allocation time, where the
    /// format is still in scope, because the copy region is recorded in a later pass that only has
    /// this struct.
    row_texels: u32,
    bytes: usize,
    /// The freshness stamp the committed [`ResidentTexture`] will carry — `Some(hash)` for an
    /// identity-keyed entry, `None` for a content-keyed one (whose key already IS the content) and
    /// for a miss whose bytes moved while it was being staged.
    content: Option<u64>,
}

impl PendingTexUpload {
    /// Free everything (image + view + sampler + staging) — used when a frame's texture resolution
    /// fails before the resident texture is committed to the cache, so nothing leaks and no
    /// half-populated image enters the cache.
    ///
    /// # Safety
    /// `dev` must be the owning device and no submit referencing these objects may still be in flight.
    unsafe fn destroy(&self, dev: &ash::Device) {
        dev.destroy_sampler(self.sampler, None);
        dev.destroy_image_view(self.view, None);
        dev.destroy_image(self.image, None);
        dev.free_memory(self.image_mem, None);
        dev.destroy_buffer(self.staging, None);
        dev.free_memory(self.staging_mem, None);
    }

    /// After the shared upload submit completes: free the now-consumed staging buffer and return the
    /// resident texture (image + view + sampler) the cache will own.
    ///
    /// # Safety
    /// `dev` must be the owning device and the upload submit that copied into `image` must have
    /// completed (the caller waits the shared upload fence first).
    unsafe fn into_resident(self, dev: &ash::Device) -> ResidentTexture {
        if self.staging != vk::Buffer::null() {
            dev.destroy_buffer(self.staging, None);
            dev.free_memory(self.staging_mem, None);
        }
        ResidentTexture {
            image: self.image,
            image_mem: self.image_mem,
            view: self.view,
            sampler: self.sampler,
            content: self.content,
            // A first upload never keeps its staging buffer: most textures are uploaded once and never
            // again, and only the SECOND appearance of one proves it is worth a permanent copy.
            stage: None,
        }
    }
}

/// An identity-keyed [`ResidentTexture`] whose pixels changed: the bytes are already staged in the
/// entry's own [`StageBuf`], and all that is left is to record the staging→image copy into the same
/// shared upload submit the misses use, then stamp the entry.
///
/// This is the shape of the win. A miss builds six Vulkan objects and grows the cache; a refresh
/// builds none and grows nothing — the image, view and sampler the descriptor already points at are
/// exactly the ones the new pixels belong in.
struct PendingTexRefresh {
    /// The cache entry to stamp once the copy lands.
    key: u64,
    image: vk::Image,
    /// The buffer the copy reads: the entry's own staging buffer, or a cached guest import.
    staging: vk::Buffer,
    /// Where the pixels start inside it — non-zero only for an import, whose buffer covers the whole
    /// page range the pixels happen to sit in.
    src_offset: u64,
    width: u32,
    height: u32,
    /// `VkBufferImageCopy::bufferRowLength` in TEXELS — see [`PendingTexUpload::row_texels`].
    row_texels: u32,
    /// The stamp to write on success: `Some(hash)`, or `None` if the bytes moved while being staged.
    content: Option<u64>,
}

/// Fix F: content-addressed cache of resident geometry, with a running byte total (for the VRAM cap)
/// and hit/miss counters (the hit rate quantifies the win — steady state approaches 100%).
#[derive(Default)]
struct GeomCache {
    map: HashMap<u64, ResidentGeometry>,
    bytes: usize,
    hits: u64,
    misses: u64,
}

/// Fix F: content-addressed cache of resident textures (see [`GeomCache`]).
#[derive(Default)]
struct TexCache {
    map: HashMap<u64, ResidentTexture>,
    bytes: usize,
    hits: u64,
    misses: u64,
    /// Misses whose source bytes changed *while* they were being staged (see
    /// [`HostGpu::resolve_frame_textures`]). Filed under an unreachable key instead of the content
    /// key, so the frame still renders but no future lookup can match a stale upload. Expected to
    /// stay 0; a non-zero value means the guest is mutating a texture it is concurrently sampling.
    volatile: u64,
    /// Sequence for minting those unreachable keys.
    volatile_seq: u64,
    /// Identity-keyed lookups that found their image but had to re-upload its pixels — the same
    /// window, one frame later. Every one of these was a full MISS before identity keying, so this
    /// counter is the fix's own scoreboard: it should absorb almost the whole miss count of a moving
    /// desktop, and `misses` should fall to the number of textures that genuinely appeared for the
    /// first time.
    refreshes: u64,
    /// Keys whose `(view, sampler)` has already been written into a descriptor set during the batch
    /// being recorded right now. Cleared at frame start by [`HostGpu::trim_tex_cache`].
    ///
    /// **This is what makes an in-place refresh safe.** The upload submit runs BEFORE the frame
    /// command buffer it was recorded alongside, so overwriting an image that an EARLIER segment of
    /// that same command buffer already bound would hand that segment's draw the wrong pixels — a
    /// one-frame-wrong window, which is exactly the kind of defect that reads as "the compositor
    /// flickers" and is impossible to reproduce on demand.
    ///
    /// Within one submit the guest vCPU is blocked in its doorbell ioctl, so the SAME buffer cannot
    /// legitimately present two different contents. A key that wants two is therefore a key
    /// COLLISION between two distinct guest buffers, and this set is what turns that from silent
    /// corruption into a second, unreachable cache entry.
    bound_this_frame: HashSet<u64>,
    /// Uploads (miss or refresh) whose pixels were read straight out of the guest's imported pages —
    /// no staging buffer, no host memcpy. Reported beside `misses`/`refreshes` because a silent
    /// fallback is the failure mode that matters here: every refusal path in `import_texture_src`
    /// degrades to the old staged copy and nothing else changes, so without this counter a zero-copy
    /// path that never once engaged would look exactly like one that always does.
    zerocopy: u64,
}

impl TexCache {
    /// A key no `tex_key` lookup will produce, for an entry the cache must OWN (so it is destroyed at
    /// the next bulk evict / on drop) but must never HAND OUT again. Derived from the real key so the
    /// values stay uniformly spread across the map; the residual chance of colliding with a future
    /// real key is the same 2⁻⁶⁴ the content-addressed cache already accepts everywhere else.
    fn unreachable_key(&mut self, real: u64) -> u64 {
        self.volatile += 1;
        self.volatile_seq = self.volatile_seq.wrapping_add(1);
        real.rotate_left(1) ^ self.volatile_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03
    }
}

/// Fix F: a reusable one-off command buffer + fence for the dedicated staging→image upload of a
/// cache-miss texture. Built lazily on the first miss, reused across misses (one submit thread per
/// device process ⇒ no contention). Distinct from the per-frame [`SizedScratch`] so a texture upload
/// never perturbs the frame command buffer.
struct UploadCtx {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    /// `cmd` has been reset and `vkBeginCommandBuffer`'d for the batch being recorded now.
    open: bool,
    /// Something was recorded into it, so it must be ended and submitted with the frame.
    dirty: bool,
}

impl UploadCtx {
    /// # Safety
    /// `dev` must be the owning device and no upload using these objects may still be in flight.
    unsafe fn destroy(&self, dev: &ash::Device) {
        dev.destroy_command_pool(self.pool, None); // frees self.cmd too
    }
}

/// Phase-2c: the guest's uniform buffer uploaded to a host-visible+coherent `UNIFORM_BUFFER` for **one**
/// submit — the forwarded bytes memcpy straight in (no staging/copy; per submit, a by-id cache is a
/// follow-up). Freed after the submit fence.
struct UniformGpu {
    buffer: vk::Buffer,
    mem: vk::DeviceMemory,
}

impl UniformGpu {
    /// # Safety
    /// `dev` must be the owning device and no submit referencing the buffer may still be in flight.
    unsafe fn destroy(&self, dev: &ash::Device) {
        dev.destroy_buffer(self.buffer, None);
        dev.free_memory(self.mem, None);
    }
}

/// Phase-2c SSBO: the guest's storage buffer uploaded to a host-visible+coherent `STORAGE_BUFFER` for
/// **one** submit — the forwarded bytes memcpy straight in (read-only, no writeback). Freed after the
/// submit fence. Same shape as [`UniformGpu`]; distinct type so the descriptor write can't confuse them.
struct StorageGpu {
    buffer: vk::Buffer,
    mem: vk::DeviceMemory,
}

impl StorageGpu {
    /// # Safety
    /// `dev` must be the owning device and no submit referencing the buffer may still be in flight.
    unsafe fn destroy(&self, dev: &ash::Device) {
        dev.destroy_buffer(self.buffer, None);
        dev.free_memory(self.mem, None);
    }
}

/// Phase-2c: the descriptor sets for **one** submit — a pool, every set the reflected layout declares
/// (allocated from it in one call), and the resources written into them (UBOs, an SSBO, and/or textures,
/// each at the `(set, binding)` its own shader declared). Several sets, not one: zink binds a push set
/// (set 0, the MVP UBO) AND a sampler set (set 2), and collapsing them loses one of the two. Destroyed
/// after the submit fence (the pool frees the sets; the buffer/image objects are freed too).
struct FrameDescriptors {
    pool: vk::DescriptorPool,
    /// One set per index the pipeline layout declares, `sets[i]` being set `i` — bound in a single
    /// `cmd_bind_descriptor_sets` at `first_set = 0`. Index gaps hold a set from the shared EMPTY
    /// layout so the run stays contiguous.
    sets: Vec<vk::DescriptorSet>,
    ubos: Vec<UniformGpu>,
    ssbo: Option<StorageGpu>,
    tex: Vec<TextureGpu>,
}

/// Where one forwarded texture lands, resolved from the shaders' own declarations: the descriptor set
/// it is written into, its binding, and which of the two write shapes that binding wants — ONE
/// `COMBINED_IMAGE_SAMPLER` (what zink declares) or the historical `SAMPLED_IMAGE@binding` +
/// `SAMPLER@binding + 1` pair (what the naga material shaders and DXVK declare).
#[derive(Clone, Copy)]
struct TexSlot {
    set: vk::DescriptorSet,
    binding: u32,
    combined: bool,
}

impl FrameDescriptors {
    /// # Safety
    /// `dev` must be the owning device and no submit referencing these objects may still be in flight.
    unsafe fn destroy(&self, dev: &ash::Device) {
        if self.pool != vk::DescriptorPool::null() {
            dev.destroy_descriptor_pool(self.pool, None); // frees the set
        }
        for u in &self.ubos {
            u.destroy(dev);
        }
        if let Some(s) = &self.ssbo {
            s.destroy(dev);
        }
        for t in &self.tex {
            t.destroy(dev);
        }
    }
}

// ─── Per-submit allocation churn: pooled descriptor sets + a suballocated UBO/SSBO arena ───────
//
// Live on the GNOME desktop (`INFINIGPU_BREAKDOWN=1`), `resources` — everything a segment does
// before one command is recorded — was ~50 % of a segment and the largest single item left after
// ABI 0.24 batching. None of it is GPU work. Per segment the host created a `VkDescriptorPool`,
// allocated its sets, then for EVERY uniform block created a `VkBuffer`, `vkAllocateMemory`'d it,
// mapped it, memcpy'd ~150 bytes in and unmapped it — and destroyed the lot after the fence.
// `vkAllocateMemory` is a kernel-level allocation on the NVIDIA driver and is by far the most
// expensive call in that list; a segment did two to four of them for a few hundred bytes, ~8
// segments to a submit.
//
// The fix is the shape the rest of this file already uses for pipelines, meshes and textures:
// allocate once, reuse, and recycle at FRAME START — never between the first record and the fence.
//
//   * [`DescPools`] — persistent `VkDescriptorPool`s, `vkResetDescriptorPool`'d at frame start and
//     allocated from during the frame. A pool that runs out mid-frame is **not** reset; the arena
//     spills to the next pool. Resetting mid-batch would invalidate the sets earlier segments of
//     the same command buffer are already recorded to bind — the inline-geometry-eviction bug
//     (`trim_geom_cache`: `Xid 31` MMU fault, then `VK_ERROR_DEVICE_LOST`) with a different name.
//   * [`BufArena`] — persistent, permanently-mapped `HOST_VISIBLE|HOST_COHERENT` chunks that a
//     submit's uniform and storage blocks are suballocated from. No create/allocate/map/unmap/
//     destroy per segment: a memcpy into a live mapping and a descriptor write at an offset.
//
// Both DECLINE rather than fail: an oversized block, an exhausted cap or an unusual descriptor
// signature falls back to the pre-arena per-segment allocation, freed after the fence exactly as
// before. So the worst case is the old speed, never a wrong pixel. `INFINIGPU_DESC_ARENA=0`
// forces that path for an A/B on one binary.

/// Sets and descriptors one arena pool carries. Sized for a whole batch (live: ~8 segments/submit,
/// 1–3 sets and a handful of descriptors each) with wide margin, so steady state is one pool
/// created once per process and reset once per frame.
const ARENA_POOL_SETS: u32 = 512;
const ARENA_POOL_DESCRIPTORS: u32 = 2048;
/// Ceiling on arena pools. A guest whose frame needs more sets than this cannot grow host memory
/// without bound — past it every further request takes the per-segment pool path.
const MAX_ARENA_POOLS: usize = 8;
/// Default arena chunk. A live segment's uniform blocks total ~150 B and it usually carries no
/// SSBO, so one chunk holds a frame's worth many times over; an oversized block gets its own chunk.
const ARENA_CHUNK_BYTES: u64 = 1 << 20;
/// Ceiling on arena chunks (32 MiB of persistently-mapped host memory), same posture as the pools.
const MAX_ARENA_CHUNKS: usize = 32;
/// Size of the zero block that seals a declared-but-unwritten buffer binding.
const SEAL_BYTES: u64 = 256;

/// Persistent descriptor pools recycled per frame — see the block comment above.
#[derive(Default)]
struct DescPools {
    pools: Vec<vk::DescriptorPool>,
    /// The pool being allocated from. Advances on `OUT_OF_POOL_MEMORY`; returns to 0 **only** at
    /// frame start, where nothing is recorded and the previous submit's fence is waited.
    cur: usize,
    /// Requests served from the arena / requests handed to the per-segment fallback.
    served: u64,
    fell_back: u64,
}

impl DescPools {
    /// # Safety
    /// `dev` must be the owning device and no submit referencing sets from these pools may still be
    /// in flight.
    unsafe fn destroy(&mut self, dev: &ash::Device) {
        for p in self.pools.drain(..) {
            dev.destroy_descriptor_pool(p, None); // frees every set allocated from it
        }
        self.cur = 0;
    }
}

/// One permanently-mapped host-visible buffer the arena bump-allocates out of.
struct BufChunk {
    buffer: vk::Buffer,
    mem: vk::DeviceMemory,
    /// The persistent mapping, as a `usize` so the arena stays `Send` (a raw pointer is not).
    /// Valid for `size` bytes for the chunk's whole life.
    ptr: usize,
    size: u64,
    /// Bump cursor; zeroed at frame start.
    used: u64,
}

/// Persistent, permanently-mapped host-visible storage for a submit's UBO/SSBO bytes — see the
/// block comment above.
#[derive(Default)]
struct BufArena {
    chunks: Vec<BufChunk>,
    cur: usize,
    /// `max(minUniformBufferOffsetAlignment, minStorageBufferOffsetAlignment)`. Every suballocation
    /// starts on it because a `VkDescriptorBufferInfo::offset` must satisfy whichever of the two
    /// applies, and one arena serves both.
    align: u64,
    /// 256 read-only zero bytes shared by every UNIFORM_BUFFER seal. A uniform buffer cannot be
    /// written by any shader stage, so one instance cannot be perturbed by the draws that read it
    /// and the deterministic zeros the seal exists to provide stay deterministic. A STORAGE seal
    /// deliberately does **not** share it — a shader may write a storage buffer.
    seal: Option<(vk::Buffer, vk::DeviceMemory)>,
    /// Blocks suballocated from the arena / blocks handed to the per-segment fallback.
    suballocs: u64,
    fell_back: u64,
}

impl BufArena {
    /// # Safety
    /// `dev` must be the owning device and no submit referencing these buffers may still be in
    /// flight. Freeing mapped memory implicitly unmaps it, so the persistent mappings need no
    /// explicit `vkUnmapMemory`.
    unsafe fn destroy(&mut self, dev: &ash::Device) {
        for c in self.chunks.drain(..) {
            dev.destroy_buffer(c.buffer, None);
            dev.free_memory(c.mem, None);
        }
        if let Some((b, m)) = self.seal.take() {
            dev.destroy_buffer(b, None);
            dev.free_memory(m, None);
        }
        self.cur = 0;
    }
}

impl SizedScratch {
    /// # Safety
    /// `dev` must be the owning device and no submit using these objects may still be in flight.
    unsafe fn destroy(self, dev: &ash::Device) {
        dev.unmap_memory(self.rb_mem);
        dev.destroy_fence(self.fence, None);
        dev.destroy_command_pool(self.pool, None); // frees self.cmd too
        dev.destroy_buffer(self.readback, None);
        dev.free_memory(self.rb_mem, None);
        // Both framebuffers are lazily built; `destroy_framebuffer` on a null handle is a no-op.
        dev.destroy_framebuffer(self.framebuffer, None);
        dev.destroy_framebuffer(self.framebuffer_depth, None);
        dev.destroy_image_view(self.view, None);
        dev.destroy_image(self.image, None);
        dev.free_memory(self.img_mem, None);
        if self.has_depth {
            dev.destroy_image_view(self.depth_view, None);
            dev.destroy_image(self.depth_image, None);
            dev.free_memory(self.depth_mem, None);
        }
        // ABI 0.25: the multisample attachment, when this surface has one. Built eagerly in
        // `build_sized_scratch` (unlike depth, which is lazy) because `samples` is part of the
        // scratch key, so a surface either is multisampled for its whole life or never is.
        if self.samples > 1 {
            dev.destroy_image_view(self.msaa_view, None);
            dev.destroy_image(self.msaa_image, None);
            dev.free_memory(self.msaa_mem, None);
        }
        // ABI 0.32: the extra colour attachments. Empty for every single-target surface.
        for e in &self.extras {
            e.destroy(dev);
        }
    }
}

/// Per-phase latency accumulator for the cached render path (env `INFINIGPU_BREAKDOWN`). Splits the
/// remaining hot-path cost after Fix A/B — setup (locks + cache lookups), command recording, the
/// GPU submit+fence-wait (the CPU stall on the GPU), and the readback copy — so the next
/// micro-optimization targets the real bottleneck instead of a guess. Logged every 1000 submits.
#[derive(Default)]
struct Breakdown {
    setup_ns: AtomicU64,
    record_ns: AtomicU64,
    gpu_ns: AtomicU64,
    copy_ns: AtomicU64,
    /// The `present` closure alone (the readback→dst memcpy); `copy_ns - present_ns` ≈ the
    /// per-frame `vkInvalidateMappedMemoryRanges`.
    present_ns: AtomicU64,
    /// Sub-split of `setup`: staging a LOAD segment's starting pixels into the readback mapping
    /// (a whole-frame memcpy + flush). Zero for a CLEAR segment and for a RESIDENT one.
    preload_ns: AtomicU64,
    /// Sub-split of `record`: uploading/looking up this submit's geometry, descriptors and textures
    /// (everything before a single command-buffer call is recorded).
    resources_ns: AtomicU64,
    /// Sub-split of `gpu`: `vkQueueSubmit` alone, i.e. the driver-side submit cost.
    submit_ns: AtomicU64,
    /// Sub-split of `gpu`: the fence wait — the CPU stalled on the GPU. `gpu - submit - fence` ≈ 0.
    fence_ns: AtomicU64,
    /// Like [`Self::resources_ns`] but summed over EVERY segment of a batch instead of sampled on
    /// segment 0. `resources` is kept as it was so the historical figure still compares; `res_all`
    /// is the honest per-segment resource cost once ABI 0.24 puts ~8 segments in one submit.
    res_all_ns: AtomicU64,
    /// Sub-split of [`Self::res_all_ns`]: the mesh half — `get_or_upload_geometry` (hash, cache
    /// lookup, and on a miss the vertex/index/instance upload).
    res_geom_ns: AtomicU64,
    /// Sub-split of [`Self::res_all_ns`]: the texture half — `resolve_frame_textures` alone (hash,
    /// cache lookup, and on a miss/refresh the staging copy and its upload submit).
    res_tex_ns: AtomicU64,
    /// Sub-split of [`Self::res_all_ns`]: everything else in `build_frame_descriptors` — allocating
    /// this segment's descriptor sets, staging its UBO/SSBO bytes, and `vkUpdateDescriptorSets`.
    ///
    /// These three exist because `res_all` was measured at 3.35 ms per 1080p batch — the largest CPU
    /// item in the hop — with no way to say WHICH of the three it was, and "the textures, probably"
    /// is exactly the kind of guess this file is not supposed to act on.
    res_desc_ns: AtomicU64,
    /// Bytes [`content_hash`] actually walked, and re-walks the submit-scoped [`HashMemo`] avoided.
    /// The control counters for the memo: a falling `resources` with an unchanged `hash_bytes` did
    /// not come from here.
    /// Attachment pixels a segment's render pass actually loads/stores, and what it would have been
    /// at full frame. The ratio is the whole claim of [`segment_render_area`]: a narrowing that never
    /// narrows costs a union computation and buys nothing, and looks identical in every other number.
    area_px: AtomicU64,
    full_px: AtomicU64,
    hash_bytes: AtomicU64,
    /// Time spent walking those bytes — see [`HashMemo::walked_ns`].
    hash_ns: AtomicU64,
    hash_memo_hits: AtomicU64,
    count: AtomicU64,
}

impl Breakdown {
    /// Log the running per-segment averages each time the segment count crosses a multiple of 1000.
    ///
    /// Called from BOTH render paths. It used to live inline in the single-segment one, which meant
    /// that once ABI 0.24 batching landed the line stopped appearing at all on a live desktop —
    /// every submit went down the batch path and nothing there printed. Crossing rather than
    /// equality for the same reason: a batch advances the count by ~8 at a time and would step over
    /// an exact multiple almost every time.
    fn report(&self, prev: u64, added: u64) {
        let n = prev + added;
        if n == 0 || n / 1000 == prev / 1000 {
            return;
        }
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed) / n;
        eprintln!(
            "breakdown (avg/{n}): setup={}ns (preload={}ns) record={}ns (resources={}ns \
             res_all={}ns [geom={}ns tex={}ns desc={}ns] cmdrec={}ns) gpu={}ns (submit={}ns \
             fence_wait={}ns) copy={}ns (memcpy={}ns invalidate={}ns) hash={}B/seg ({}ns) memo_hits={} area={}%",
            g(&self.setup_ns),
            g(&self.preload_ns),
            g(&self.record_ns),
            g(&self.resources_ns),
            g(&self.res_all_ns),
            g(&self.res_geom_ns),
            g(&self.res_tex_ns),
            // `res_desc_ns` accumulates the WHOLE descriptor phase, which contains the texture
            // resolution — so the reported `desc` is what is left once the texture half is taken out.
            // Kept as a subtraction at print time rather than as a third timer in the hot path: the
            // three then sum to `res_all` by construction and cannot drift apart.
            g(&self.res_desc_ns).saturating_sub(g(&self.res_tex_ns)),
            g(&self.record_ns).saturating_sub(g(&self.res_all_ns)),
            g(&self.gpu_ns),
            g(&self.submit_ns),
            g(&self.fence_ns),
            g(&self.copy_ns),
            g(&self.present_ns),
            g(&self.copy_ns).saturating_sub(g(&self.present_ns)),
            g(&self.hash_bytes),
            g(&self.hash_ns),
            self.hash_memo_hits.load(Ordering::Relaxed),
            {
                let (a, f) =
                    (self.area_px.load(Ordering::Relaxed), self.full_px.load(Ordering::Relaxed));
                if f > 0 { a * 100 / f } else { 100 }
            },
        );
    }
}

impl HostGpu {
    pub fn device_name(&self) -> &str {
        &self.device_name
    }
    pub fn driver_name(&self) -> &str {
        &self.driver_name
    }
    pub fn driver_id(&self) -> vk::DriverId {
        self.driver_id
    }

    /// Open a headless Vulkan context, preferring the NVIDIA proprietary driver on
    /// a discrete GPU. No window/surface, no validation layers.
    pub fn open() -> R<Self> {
        // SAFETY: loads the system Vulkan loader (libvulkan.so.1).
        let entry = unsafe { ash::Entry::load()? };

        let app = vk::ApplicationInfo::default()
            .application_name(c"infinigpu-replay")
            .application_version(vk::make_api_version(0, 0, 0, 1))
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let ci = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = unsafe { entry.create_instance(&ci, None)? };

        let physicals = unsafe { instance.enumerate_physical_devices()? };
        if physicals.is_empty() {
            return Err("no Vulkan physical devices found".into());
        }

        // Which GPU. Scoring alone (NVIDIA proprietary, then discrete, then anything) cannot express
        // a choice BETWEEN equals: with two identical cards every device scores the same, `>` keeps
        // the first, and there was no way to ask for the other one. That matters on a host where one
        // card is suspect — this box has two RTX A5000s and the one at 3b:00.0 has twice dropped off
        // the PCIe bus (AER Surprise Down) and panicked the kernel, while af:00.0 has not.
        //
        // INFINIGPU_GPU picks explicitly and accepts whichever identifier the operator has to hand:
        //   an index into the enumeration ("1"), a PCI address ("af:00.0" or "0000:af:00.0", needs
        //   VK_EXT_pci_bus_info, which every driver that matters implements), or a case-insensitive
        //   substring of the device name ("A5000"). Unset keeps the previous behaviour exactly.
        //
        // An identifier that matches nothing is an ERROR, not a silent fall back to scoring: the
        // whole point of setting it is usually to stay OFF a particular card, and quietly landing on
        // that card is the one outcome the operator was trying to prevent.
        let want = std::env::var("INFINIGPU_GPU").ok().filter(|v| !v.trim().is_empty());

        let describe = |pd: vk::PhysicalDevice| -> (String, String, vk::DriverId, i32, Option<String>) {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut driver)
                .push_next(&mut pci);
            unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
            let name = cstr_to_string(&props.device_name);
            let driver_name = cstr_to_string(&driver.driver_name);
            let mut score = 0;
            if driver.driver_id == vk::DriverId::NVIDIA_PROPRIETARY {
                score += 100;
            }
            if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                score += 10;
            }
            // All-zero means the driver did not fill it in (extension absent) — no address to match.
            let addr = if pci.pci_domain == 0 && pci.pci_bus == 0 && pci.pci_device == 0 {
                None
            } else {
                Some(format!(
                    "{:04x}:{:02x}:{:02x}.{}",
                    pci.pci_domain, pci.pci_bus, pci.pci_device, pci.pci_function
                ))
            };
            (name, driver_name, driver.driver_id, score, addr)
        };

        let chosen = if let Some(want) = want.as_deref() {
            let w = want.trim().to_ascii_lowercase();
            let mut found = None;
            for (i, &pd) in physicals.iter().enumerate() {
                let (name, _, _, _, addr) = describe(pd);
                let by_index = w.parse::<usize>().map(|n| n == i).unwrap_or(false);
                let by_pci = addr.as_deref().is_some_and(|a| {
                    // Accept both "0000:af:00.0" and the shorter "af:00.0" people read off lspci.
                    a == w || a.strip_prefix("0000:").is_some_and(|short| short == w)
                });
                let by_name = name.to_ascii_lowercase().contains(&w);
                if by_index || by_pci || by_name {
                    found = Some(pd);
                    break;
                }
            }
            let pd = found.ok_or_else(|| {
                let have: Vec<String> = physicals
                    .iter()
                    .enumerate()
                    .map(|(i, &pd)| {
                        let (name, _, _, _, addr) = describe(pd);
                        format!("[{i}] {name} @ {}", addr.as_deref().unwrap_or("unknown pci"))
                    })
                    .collect();
                format!("INFINIGPU_GPU={want} matched no device; present: {}", have.join(", "))
            })?;
            pd
        } else {
            let mut best: Option<(i32, vk::PhysicalDevice)> = None;
            for &pd in &physicals {
                let (_, _, _, score, _) = describe(pd);
                if best.as_ref().map(|b| score > b.0).unwrap_or(true) {
                    best = Some((score, pd));
                }
            }
            best.ok_or("no suitable GPU")?.1
        };
        let physical = chosen;
        let (device_name, driver_name, driver_id, _, pci_addr) = describe(physical);
        log::info!(
            "infinigpu: using GPU {device_name} @ {} ({})",
            pci_addr.as_deref().unwrap_or("unknown pci"),
            match want.as_deref() {
                Some(w) => format!("INFINIGPU_GPU={w}"),
                None => "auto-selected".to_string(),
            }
        );

        // A graphics-capable queue family (graphics implies transfer).
        let qfams = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let queue_family = qfams
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .ok_or("no graphics queue family")? as u32;

        // External-memory export (dma-buf): enable the fd + dma-buf device extensions
        // only when the device advertises them, so `open()` never fails on a card/driver
        // that lacks them (export just becomes unavailable). `VK_KHR_external_memory` is
        // core in 1.1, so only the fd + dma-buf extensions are requested here.
        let dev_exts = unsafe { instance.enumerate_device_extension_properties(physical)? };
        let has_ext = |name: &CStr| {
            dev_exts
                .iter()
                .any(|e| cstr_from_arr(&e.extension_name) == name)
        };
        let want_fd = has_ext(ash::khr::external_memory_fd::NAME);
        let want_dma_buf = want_fd && has_ext(ash::ext::external_memory_dma_buf::NAME);
        // Fix D: import a host pointer (the guest scanout) as VkDeviceMemory for zero-copy writeback.
        let want_mem_host = has_ext(ash::ext::external_memory_host::NAME);
        // The OTHER direction: EXPORT a rendered surface, and a signal saying when it is finished, to
        // a consumer outside this device — a CUDA/NVENC encoder reading the frame where it already
        // lives instead of being handed 8.3 MB of host bytes through a pipe.
        //
        // The semaphore matters as much as the memory. Without it the only way to tell an external
        // encoder the render is done is the CPU fence this code already waits on, which serialises
        // render and encode on the submit thread; with it the encoder's queue waits on the GPU and
        // the two overlap. Enabled together because a design that exports the image and then blocks
        // on the CPU has given back most of what the export bought.
        let want_sem_fd = has_ext(ash::khr::external_semaphore_fd::NAME);
        let mut enabled_exts: Vec<*const c_char> = Vec::new();
        if want_fd {
            enabled_exts.push(ash::khr::external_memory_fd::NAME.as_ptr());
        }
        if want_dma_buf {
            enabled_exts.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
        }
        if want_mem_host {
            enabled_exts.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        if want_sem_fd {
            enabled_exts.push(ash::khr::external_semaphore_fd::NAME.as_ptr());
        }
        // Feature PARITY (own-remoting goal: the VM can do everything the host GPU can — OpenGL via
        // zink, Vulkan, DXVK/VKD3D). The forwarded model replays the app's SPIR-V + pipeline state on
        // the REAL A5000, so a guest shader/pipeline that uses a device feature ONLY runs if THIS host
        // device enabled it. So enable the FULL feature set the physical device reports — core 1.0 plus
        // every supported 1.1/1.2/1.3 feature (scalarBlockLayout, descriptorIndexing, bufferDeviceAddress,
        // 8/16-bit access, …) plus the zink/DXVK EXT features (customBorderColor, lineRasterization) when
        // present. The guest ICD advertises the matching set; enabling a *supported* feature is always
        // safe (it is a capability, not a mode). Gated on real support so open() never fails on a lesser
        // GPU. Query the chain, then reuse the just-filled structs verbatim as the enable chain (what is
        // supported IS what we enable).
        let core_features = unsafe { instance.get_physical_device_features(physical) };
        // **robustBufferAccess IS A SAFETY DEPENDENCY HERE, so it is checked rather than inherited.**
        // Forwarded draw parameters — `count`, `first`, `vertex_offset`, `first_instance` — come
        // straight off the wire and are handed to `cmd_draw`/`cmd_draw_indexed` unvalidated, on the
        // stated grounds that an out-of-range value is caught downstream. What actually catches it is
        // this feature: without it, a draw reading past its vertex or index buffer is undefined
        // behaviour on the GPU, from a value an untrusted guest chose, in a process serving other VMs.
        // It came along for free because the whole supported feature set is enabled verbatim, which
        // means nothing would have noticed had it stopped being reported. Every Vulkan 1.0
        // implementation is required to support it, so a device that does not is broken and refusing
        // it loudly is the only honest option.
        if core_features.robust_buffer_access != vk::TRUE {
            return Err("physical device does not report robustBufferAccess, which the forwarded \
                        draw path relies on to bound guest-supplied draw parameters"
                .into());
        }
        // OpenGL/Zink also needs scalarBlockLayout (core Vulkan 1.2); the A5000 supports it and the
        // forwarded SPIR-V carries the scalar-layout decorations, so enabling it here is honest.
        let mut vk12 = vk::PhysicalDeviceVulkan12Features::default().scalar_block_layout(true);
        // Zink's last two base requirements are the customBorderColor + lineRasterization EXT features.
        // Query the device's SUPPORTED sub-features first and enable exactly those — enabling a
        // sub-feature the driver does not report is a create-device error (never blindly-enable). The
        // structs are query-filled then reused verbatim as the enable chain (supported == enabled).
        let want_border = has_ext(ash::ext::custom_border_color::NAME);
        let want_line = has_ext(ash::ext::line_rasterization::NAME);
        // Enable the sub-features directly (the A5000 supports them); avoids a second
        // get_physical_device_features2 query. create_device errors (not hangs) on an unsupported one.
        let mut fborder = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default()
            .custom_border_colors(true)
            .custom_border_color_without_format(true);
        let mut fline = vk::PhysicalDeviceLineRasterizationFeaturesEXT::default()
            .rectangular_lines(true)
            .bresenham_lines(true);
        if want_border {
            enabled_exts.push(ash::ext::custom_border_color::NAME.as_ptr());
        }
        if want_line {
            enabled_exts.push(ash::ext::line_rasterization::NAME.as_ptr());
        }

        let priorities = [1.0f32];
        let qci = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);
        let qcis = [qci];
        // Features2 (core + the 1.2 + EXT chain) via pNext — mutually exclusive with `.enabled_features`.
        let mut features2 =
            vk::PhysicalDeviceFeatures2::default().features(core_features).push_next(&mut vk12);
        if want_border {
            features2 = features2.push_next(&mut fborder);
        }
        if want_line {
            features2 = features2.push_next(&mut fline);
        }
        let dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qcis)
            .enabled_extension_names(&enabled_exts)
            .push_next(&mut features2);
        let device = unsafe { instance.create_device(physical, &dci, None)? };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };

        let external_fd =
            want_fd.then(|| ash::khr::external_memory_fd::Device::new(&instance, &device));

        // Fix D: build the host-pointer-import loader and read the required alignment.
        let (ext_mem_host, host_ptr_align) = if want_mem_host {
            let mut hp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hp);
            unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
            (
                Some(ash::ext::external_memory_host::Device::new(&instance, &device)),
                hp.min_imported_host_pointer_alignment,
            )
        } else {
            (None, 0)
        };
        // The export side of the interop, kept as loaded entry points rather than a bool so a caller
        // that has one cannot call the other's functions by accident.
        let ext_mem_fd =
            want_fd.then(|| ash::khr::external_memory_fd::Device::new(&instance, &device));
        let ext_sem_fd =
            want_sem_fd.then(|| ash::khr::external_semaphore_fd::Device::new(&instance, &device));

        // Fix A: pipeline/shader caching on by default; INFINIGPU_PIPELINE_CACHE=0/false restores
        // the per-submit compile path so the owner can measure the tail before/after on one binary.
        let cache_enabled = std::env::var("INFINIGPU_PIPELINE_CACHE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        // Optional shared on-disk cache blob: warm-start compiles from other VMs (and this VM's
        // previous boots). The driver validates the blob header and silently ignores a mismatched
        // one, so loading another process's/driver's blob is always safe.
        let pipeline_cache_file = std::env::var_os("INFINIGPU_PIPELINE_CACHE_FILE").map(PathBuf::from);
        let pipeline_cache = if cache_enabled {
            let blob = pipeline_cache_file
                .as_ref()
                .and_then(|p| std::fs::read(p).ok())
                .unwrap_or_default();
            let mut ci = vk::PipelineCacheCreateInfo::default();
            if !blob.is_empty() {
                ci = ci.initial_data(&blob);
                eprintln!(
                    "infinigpu-replay: warm-started pipeline cache from {} bytes",
                    blob.len()
                );
            }
            unsafe {
                device
                    .create_pipeline_cache(&ci, None)
                    .unwrap_or(vk::PipelineCache::null())
            }
        } else {
            vk::PipelineCache::null()
        };

        // A `VkDescriptorBufferInfo::offset` must be a multiple of the limit for its own descriptor
        // type; one arena serves uniforms AND storage, so it uses the stricter of the two (256 for
        // uniforms on NVIDIA, 16 for storage). Never 0 — `next_multiple_of(0)` panics.
        let arena_align = {
            let l = unsafe { instance.get_physical_device_properties(physical) }.limits;
            l.min_uniform_buffer_offset_alignment
                .max(l.min_storage_buffer_offset_alignment)
                .max(4)
        };

        Ok(HostGpu {
            entry,
            instance,
            physical,
            device,
            queue,
            queue_family,
            mem_props,
            device_name,
            driver_name,
            driver_id,
            external_fd,
            dma_buf_supported: want_dma_buf,
            pipeline_cache,
            pipeline_cache_file,
            cache_enabled,
            obj_cache: Mutex::new(GpuObjCache::default()),
            // Fix B (host): default ON (measured −92% single-VM p99, −83% multi-VM worst-p99; render
            // validated identical). `INFINIGPU_SCRATCH_CACHE=0` restores the per-frame-alloc path for
            // an A/B. Only meaningful with the pipeline cache (which owns the render pass the cached
            // framebuffers bind to), so it stays gated behind `cache_enabled`.
            scratch_enabled: cache_enabled
                && std::env::var("INFINIGPU_SCRATCH_CACHE")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(true),
            scratch_cache: Mutex::new(HashMap::new()),
            audit_kit: Mutex::new(None),
            scratch_tick: AtomicU64::new(0),
            breakdown: std::env::var_os("INFINIGPU_BREAKDOWN").map(|_| Breakdown::default()),
            fence_spin_us: std::env::var("INFINIGPU_FENCE_SPIN_US")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
            ext_mem_host,
            host_ptr_align,
            ext_mem_fd,
            ext_sem_fd,
            guest_imports: Mutex::new(HashMap::new()),
            desc_set_layouts: Mutex::new(DescLayoutCache::default()),
            // Fix F: default ON, gated behind the pipeline cache (same lifetime discipline).
            // `INFINIGPU_RESOURCE_CACHE=0` restores the per-frame texture/mesh upload for an A/B.
            resource_cache_enabled: cache_enabled
                && std::env::var("INFINIGPU_RESOURCE_CACHE")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(true),
            // Default ON. `INFINIGPU_TEX_IDENT=0` keys resident textures by CONTENT alone, the
            // pre-identity behaviour, so the win can be A/B'd on ONE binary against ONE workload
            // instead of against a remembered number from a different session — which is the only
            // honest way to attribute a change on a desktop whose workload is never twice the same.
            tex_ident_enabled: std::env::var("INFINIGPU_TEX_IDENT")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true),
            // Default ON, and it degrades by FALLING BACK rather than failing: every refusal path in
            // `import_texture_src` returns None and the staging copy runs exactly as it always did.
            tex_import_enabled: std::env::var("INFINIGPU_TEX_IMPORT")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true),
            // Default OFF: **not yet validated on a live desktop**. This one changes what the GPU is
            // asked to PRESERVE, not merely how fast it is asked to work, and no test in this file
            // exercises it — every test draws without a scissor, so `segment_render_area` returns the
            // full frame and the narrow path never runs. Set `INFINIGPU_DAMAGE_AREA=1` to try it; the
            // symptom to watch for is stale pixels outside the damaged region, which reads as the
            // compositor flickering. Flip this default the moment a live session says it is clean.
            damage_area_enabled: std::env::var("INFINIGPU_DAMAGE_AREA")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(false),
            tex_imports: Mutex::new(HashMap::new()),
            upload_retire: Mutex::new(Vec::new()),
            // The geometry cache's entry cap, overridable so the batching regression test can force
            // an eviction deterministically instead of uploading 256 real meshes. Production leaves it
            // at MAX_CACHED_GEOM; the byte cap is not overridable because the count is enough to drive
            // the eviction path under test.
            max_cached_geom: std::env::var("INFINIGPU_MAX_CACHED_GEOM")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|n| *n > 0)
                .unwrap_or(MAX_CACHED_GEOM),
            geom_cache: Mutex::new(GeomCache::default()),
            tex_cache: Mutex::new(TexCache::default()),
            upload_ctx: Mutex::new(None),
            // Pooled descriptor sets + suballocated UBO/SSBO storage: default ON, gated behind the
            // scratch cache because the "recycle at FRAME START, never mid-batch" rule it depends on
            // is the cached render path's invariant (previous fence waited, nothing recorded yet).
            // `INFINIGPU_DESC_ARENA=0` restores the per-segment allocate-and-free path for an A/B.
            desc_arena_enabled: cache_enabled
                && std::env::var("INFINIGPU_DESC_ARENA")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(true),
            arena_pool_sets: std::env::var("INFINIGPU_ARENA_POOL_SETS")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .filter(|n| *n > 0)
                .unwrap_or(ARENA_POOL_SETS),
            arena_chunk_bytes: std::env::var("INFINIGPU_ARENA_CHUNK_BYTES")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|n| *n > 0)
                .unwrap_or(ARENA_CHUNK_BYTES),
            desc_pools: Mutex::new(DescPools::default()),
            buf_arena: Mutex::new(BufArena { align: arena_align, ..BufArena::default() }),
        })
    }

    /// Can a colour surface built by [`Self::build_sized_scratch`] be EXPORTED to another API — a
    /// CUDA/NVENC encoder, an ffmpeg hwframe — instead of being copied out through host memory?
    ///
    /// This is the hard gate on encoding the frame where it already lives. Handing an encoder the
    /// resident `VkImage` requires the driver to advertise the surface as exportable **for the exact
    /// creation parameters it will have** — format, tiling and, critically, the usage flags. A driver
    /// that exports a plain `TRANSFER_SRC` image may refuse one that is also a `COLOR_ATTACHMENT`,
    /// and asking with the wrong parameters returns an answer about an image nobody is going to
    /// create. So this asks about the real one.
    ///
    /// Returns the handle types that would work, in preference order, empty when none would. Callers
    /// must treat empty as "copy the frame out", never as a reason to fake an export.
    // NOT gated, unlike its four neighbours: `build_sized_scratch` calls this on every scratch
    // creation to pick the external-memory handle type the image is created with, which is a
    // decision that must be made at build time and differs by vendor (NVIDIA exports opaque_fd
    // and refuses dma_buf for an OPTIMAL colour attachment; Mesa exports dma_buf). It is a live
    // capability probe, not encoder groundwork.
    pub fn exportable_scanout_handles(
        &self,
        format: vk::Format,
    ) -> Vec<vk::ExternalMemoryHandleTypeFlags> {
        // Exactly what `build_sized_scratch` creates. Kept in sync by construction below.
        const USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
            vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw()
                | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
                | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
        );
        let mut out = Vec::new();
        for handle in [
            // dma-buf first: it is what ffmpeg's Vulkan/DRM hwframes and a Wayland consumer speak.
            vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
            // opaque fd is what cudaImportExternalMemory takes on Linux, i.e. the NVENC route.
            vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
        ] {
            let mut ext_info =
                vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle);
            let fmt_info = vk::PhysicalDeviceImageFormatInfo2::default()
                .format(format)
                .ty(vk::ImageType::TYPE_2D)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(USAGE)
                .push_next(&mut ext_info);
            let mut ext_props = vk::ExternalImageFormatProperties::default();
            let mut props = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
            // SAFETY: both structs outlive the call and are chained per the spec.
            let ok = unsafe {
                self.instance
                    .get_physical_device_image_format_properties2(self.physical, &fmt_info, &mut props)
            }
            .is_ok();
            if ok
                && ext_props
                    .external_memory_properties
                    .external_memory_features
                    .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
            {
                out.push(handle);
            }
        }
        out
    }

    /// The same question as [`Self::exportable_scanout_handles`], asked about a linear BUFFER rather
    /// than a tiled image.
    ///
    /// Worth asking separately, and it is a different call in the API for a reason: a driver can
    /// export one and refuse the other, and the two are wanted for different jobs. An image export
    /// hands an encoder the surface exactly as it was rendered; a buffer export is what a VRAM→VRAM
    /// copy would land in when the consumer needs a linear, tightly-packed layout it can describe.
    /// Nothing in this crate probed the buffer case, so any plan that reached for one was reaching
    /// for an untested capability.
    // GATED: no consumer imports an exported surface yet — the encoder hand-off this was built
    // for does not exist. A process that serves untrusted VMs should not hand out an OWNED fd
    // (leak-on-misuse, deliberately no Drop) or a VkSemaphore the caller must remember to
    // destroy, when nothing is asking for either. Enable with the `export-surface` feature when
    // the importer lands; that importer is also what would finally validate the fd-ownership
    // contract these carry. `test` keeps the capability probes running meanwhile.
    #[cfg(any(feature = "export-surface", test))]
    pub fn exportable_buffer_handles(
        &self,
        usage: vk::BufferUsageFlags,
    ) -> Vec<vk::ExternalMemoryHandleTypeFlags> {
        let mut out = Vec::new();
        if self.ext_mem_fd.is_none() {
            return out;
        }
        for handle in [
            vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
            vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
        ] {
            let info = vk::PhysicalDeviceExternalBufferInfo::default()
                .usage(usage)
                .handle_type(handle);
            let mut props = vk::ExternalBufferProperties::default();
            // SAFETY: both structs outlive the call; this query cannot fail, it fills in zeroes for
            // an unsupported handle type.
            unsafe {
                self.instance.get_physical_device_external_buffer_properties(
                    self.physical,
                    &info,
                    &mut props,
                )
            };
            if props
                .external_memory_properties
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
            {
                out.push(handle);
            }
        }
        out
    }

    /// Hand the resident colour surface for `target` to a consumer outside this device as an OS
    /// handle, so an encoder can read the frame where it already lives.
    ///
    /// Returns `None` — never an error and never a partial handle — whenever the surface cannot be
    /// exported: no such surface, the driver lacks `VK_KHR_external_memory_fd`, or the memory was not
    /// allocated exportable (see [`Self::build_sized_scratch`], where that decision is made and
    /// cannot be revisited). Every `None` means the caller must move the frame the old way.
    ///
    /// **The returned fd is owned by the caller** and must be closed, or the export leaks a file
    /// descriptor per call. It is a reference to the memory, not a copy of it: the surface keeps
    /// being rendered into, so a consumer that reads it without waiting for the frame's completion
    /// reads a torn frame. That signal is a separate object — see [`Self::export_frame_semaphore`].
    // GATED: no consumer imports an exported surface yet — the encoder hand-off this was built
    // for does not exist. A process that serves untrusted VMs should not hand out an OWNED fd
    // (leak-on-misuse, deliberately no Drop) or a VkSemaphore the caller must remember to
    // destroy, when nothing is asking for either. Enable with the `export-surface` feature when
    // the importer lands; that importer is also what would finally validate the fd-ownership
    // contract these carry. `test` keeps the capability probes running meanwhile.
    #[cfg(any(feature = "export-surface", test))]
    pub fn export_scanout_fd(
        &self,
        target: u64,
        width: u32,
        height: u32,
    ) -> Option<ExportedSurface> {
        let ext = self.ext_mem_fd.as_ref()?;
        let cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        let (key, ss) = cache
            .iter()
            .find(|(k, ss)| k.0 == target && k.1 == width && k.2 == height && ss.samples == 1)?;
        if !ss.color_valid {
            return None;
        }
        if ss.export_handle.is_empty() {
            return None;
        }
        let info = vk::MemoryGetFdInfoKHR::default()
            .memory(ss.img_mem)
            .handle_type(ss.export_handle);
        // SAFETY: `img_mem` is live for as long as the cache entry, and the guard is still held.
        let fd = unsafe { ext.get_memory_fd(&info) }.ok()?;
        Some(ExportedSurface {
            fd,
            handle_type: ss.export_handle,
            size: unsafe { self.device.get_image_memory_requirements(ss.image) }.size,
            width,
            height,
            format: key.3,
        })
    }

    /// Create a semaphore an external consumer can wait on, so it learns the frame is finished from
    /// the GPU rather than from this process's CPU fence.
    ///
    /// Without this the only completion signal available to an encoder is
    /// [`Self::wait_fence`], which is a CPU block on the submit thread: render and encode would run
    /// strictly one after the other and the export would have bought a copy but not the overlap.
    /// With it, the encoder's queue waits on the GPU and the next frame's render proceeds meanwhile.
    ///
    /// **The returned fd is owned by the caller**, on the same terms as
    /// [`Self::export_scanout_fd`] — CUDA's `cuImportExternalSemaphore` takes it. The semaphore
    /// object itself stays owned here and is returned so the caller can pass it to
    /// `vkQueueSubmit`'s signal list; destroy it with [`Self::destroy_exported_semaphore`].
    // GATED: no consumer imports an exported surface yet — the encoder hand-off this was built
    // for does not exist. A process that serves untrusted VMs should not hand out an OWNED fd
    // (leak-on-misuse, deliberately no Drop) or a VkSemaphore the caller must remember to
    // destroy, when nothing is asking for either. Enable with the `export-surface` feature when
    // the importer lands; that importer is also what would finally validate the fd-ownership
    // contract these carry. `test` keeps the capability probes running meanwhile.
    #[cfg(any(feature = "export-surface", test))]
    pub fn export_frame_semaphore(&self) -> Option<(vk::Semaphore, i32)> {
        let ext = self.ext_sem_fd.as_ref()?;
        let mut export = vk::ExportSemaphoreCreateInfo::default()
            .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut export);
        // SAFETY: `info` outlives the call; the semaphore is returned to the caller to destroy.
        let sem = unsafe { self.device.create_semaphore(&info, None) }.ok()?;
        let get = vk::SemaphoreGetFdInfoKHR::default()
            .semaphore(sem)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
        match unsafe { ext.get_semaphore_fd(&get) } {
            Ok(fd) => Some((sem, fd)),
            Err(_) => {
                // A semaphore nobody can wait on is useless and would otherwise leak.
                unsafe { self.device.destroy_semaphore(sem, None) };
                None
            }
        }
    }

    /// Destroy a semaphore from [`Self::export_frame_semaphore`]. Separate because the caller decides
    /// when the consumer is done with it, and destroying one still queued for signal is invalid.
    ///
    /// # Safety
    /// No submit may still be pending on `sem`, and the exported fd must already be closed (or owned
    /// by an importer that has finished with it).
    // GATED: no consumer imports an exported surface yet — the encoder hand-off this was built
    // for does not exist. A process that serves untrusted VMs should not hand out an OWNED fd
    // (leak-on-misuse, deliberately no Drop) or a VkSemaphore the caller must remember to
    // destroy, when nothing is asking for either. Enable with the `export-surface` feature when
    // the importer lands; that importer is also what would finally validate the fd-ownership
    // contract these carry. `test` keeps the capability probes running meanwhile.
    #[cfg(any(feature = "export-surface", test))]
    pub unsafe fn destroy_exported_semaphore(&self, sem: vk::Semaphore) {
        self.device.destroy_semaphore(sem, None);
    }

    /// The alignment an imported host pointer must satisfy, or 0 when importing is unavailable.
    ///
    /// Exposed so the caller can round its range BEFORE bounds-checking it, which is the only way the
    /// import can be sound: the rounded range is what the GPU actually reads and writes, so it is the
    /// range that has to be inside guest RAM — see [`Self::import_scanout`], which now refuses
    /// anything not already aligned rather than silently widening it.
    pub fn import_align(&self) -> u64 {
        if self.ext_mem_host.is_none() {
            return 0;
        }
        self.host_ptr_align
    }

    /// Fix D: whether this device can DMA a rendered frame straight into an imported guest pointer
    /// (i.e. `VK_EXT_external_memory_host` is available). The device server checks this before
    /// attempting the zero-copy path and falls back to the one-copy present otherwise.
    pub fn supports_zerocopy_scanout(&self) -> bool {
        // The device bounds-checks the scanout region rounded to a 4 KiB DMA page before handing us
        // the pointer, and import_guest_buffer rounds the allocation to `host_ptr_align`. Require
        // align ≤ 4096 so the import can never reference a page past what the device validated
        // (NVIDIA reports exactly 4096; a hypothetical larger alignment falls back to the copy path).
        self.ext_mem_host.is_some() && self.host_ptr_align != 0 && self.host_ptr_align <= 4096
    }

    /// Merge this process's compiled pipelines into the shared on-disk cache blob (env
    /// `INFINIGPU_PIPELINE_CACHE_FILE`) and write it back atomically, so a concurrent VM's entries
    /// are never lost and the next VM warm-starts from the union. No-op if the feature is off or the
    /// cache is empty. Called on drop (off the hot path).
    fn save_pipeline_cache(&self) {
        let Some(path) = self.pipeline_cache_file.as_ref() else {
            return;
        };
        if self.pipeline_cache == vk::PipelineCache::null() {
            return;
        }
        let dev = &self.device;
        unsafe {
            // Seed a temp cache from whatever's on disk now, merge ours in (so we never shrink the
            // shared blob under concurrent writers), and dump the union.
            let disk = std::fs::read(path).unwrap_or_default();
            let mut ci = vk::PipelineCacheCreateInfo::default();
            if !disk.is_empty() {
                ci = ci.initial_data(&disk);
            }
            let Ok(merged) = dev.create_pipeline_cache(&ci, None) else {
                return;
            };
            let _ = dev.merge_pipeline_caches(merged, &[self.pipeline_cache]);
            let data = dev.get_pipeline_cache_data(merged).unwrap_or_default();
            dev.destroy_pipeline_cache(merged, None);
            if data.is_empty() {
                return;
            }
            // Atomic replace: write a per-pid temp then rename (POSIX rename is atomic, so a
            // concurrent reader/writer never sees a torn blob; last writer wins, and each write is a
            // superset of the disk blob so nothing is lost).
            let tmp = path.with_extension(format!("tmp{}", std::process::id()));
            if std::fs::write(&tmp, &data).is_ok() {
                let _ = std::fs::rename(&tmp, path);
            }
        }
    }

    /// Wait for `fence`, spin-polling for up to `fence_spin_us` first (micro-opt: skips the
    /// sleep+wakeup context switch when the GPU finishes quickly) before a blocking wait.
    fn wait_fence(&self, fence: vk::Fence) -> R<()> {
        let dev = &self.device;
        if self.fence_spin_us != 0 {
            let start = Instant::now();
            loop {
                match unsafe { dev.get_fence_status(fence) } {
                    Ok(true) => return Ok(()),
                    Ok(false) => {
                        if start.elapsed().as_micros() as u64 >= self.fence_spin_us {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    Err(_) => break, // fall through to the blocking wait (surfaces the real error)
                }
            }
        }
        unsafe { dev.wait_for_fences(&[fence], true, u64::MAX)? };
        Ok(())
    }

    /// Whether this device can export rendered memory as an fd (dma-buf or opaque).
    pub fn can_export(&self) -> bool {
        self.external_fd.is_some()
    }

    /// Phase-2 instrumentation: cumulative pipeline-cache `(hits, misses, cached_pipeline_count)`.
    /// Hit rate → ~100% in steady state is the direct signal that Fix A is working.
    pub fn cache_stats(&self) -> (u64, u64, usize) {
        let c = self.obj_cache.lock().unwrap_or_else(|e| e.into_inner());
        (c.hits, c.misses, c.pipelines.len())
    }

    /// Resident-texture cache `(hits, misses, refreshes, volatile)`. A MISS is a full guest→host
    /// texture upload AND six new Vulkan objects (staging buffer + image + view + sampler + two
    /// allocations) inside the frame; a REFRESH is the upload alone, into an image the cache already
    /// holds; a HIT is neither.
    ///
    /// Read them as a triangle, not as a hit rate. The compositor re-binds the same glyph/icon atlases
    /// every frame — those must be HITS. It also re-sends window contents that genuinely changed —
    /// those must be REFRESHES, and before identity keying every one of them was a miss that also
    /// pushed the cache towards its byte cap, where a bulk evict took the atlases down with it. A
    /// steady-state MISS count that keeps climbing is the signal that something is still not being
    /// recognised as the buffer it already uploaded.
    pub fn tex_cache_stats(&self) -> (u64, u64, u64, u64, u64) {
        let c = self.tex_cache.lock().unwrap_or_else(|e| e.into_inner());
        (c.hits, c.misses, c.refreshes, c.volatile, c.zerocopy)
    }

    /// Fix A: build the color render pass (CLEAR → STORE, ending TRANSFER_SRC) for `format`, with
    /// an explicit external subpass dependency ordering the color write before the post-pass
    /// transfer read (the image→buffer readback) — previously left to implicit sync (audit LOW).
    ///
    /// Item-6 gate 6: with `load` the color attachment is a real `VK_ATTACHMENT_LOAD_OP_LOAD` — the
    /// pass keeps whatever the image already holds and draws on top of it. That is what a
    /// `FORWARDED_CMDLIST_LOAD` segment needs: it is one slice of a guest render pass that does NOT
    /// own the pass's clear, so it must land over the pixels the earlier segments produced. The
    /// initial layout is then TRANSFER_DST_OPTIMAL — the layout `record_forwarded_frame` leaves the
    /// image in, whether it got there by copying a guest-RAM preload in or (PASS RESIDENCY) by a bare
    /// layout transition off the previous segment's TRANSFER_SRC_OPTIMAL. It must NOT stay UNDEFINED,
    /// which explicitly permits the driver to discard exactly the contents we mean to keep.
    ///
    /// PASS RESIDENCY (`depth_load`): with the colour target now persisting across the segments of one
    /// guest render pass, the depth attachment in the same scratch persists with it — so a continuing
    /// segment LOADs depth (initial layout `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`, the previous pass's
    /// final layout) instead of wiping it, and a multi-segment pass finally gets coherent depth. Only
    /// the pass's FIRST segment clears it. This is also what unblocks STENCIL: Cogl's clip machinery
    /// writes stencil in one batch and tests it in later ones, which no amount of per-segment clearing
    /// could ever support. Stencil itself is deliberately NOT wired here — the aspect is still
    /// DONT_CARE and `DEPTH_FORMAT` carries no stencil; adding it is now a self-contained follow-up.
    ///
    /// ABI 0.25 MULTISAMPLE (`samples > 1`): the attachment list becomes
    /// `[MSAA colour, resolve, (depth)]` — the pass rasterizes into a transient N-sample image and
    /// names the ordinary single-sample target as its `pResolveAttachments` entry, so the GPU resolves
    /// at `EndRenderPass` and everything downstream (readback, residency, write-back) sees exactly the
    /// bytes a single-sample pass would have produced. The MSAA attachment always CLEARs and stores
    /// nothing: [`effective_samples`] guarantees a loading segment is pinned to 1x, precisely because
    /// a multisample attachment cannot be seeded from single-sample pixels.
    #[allow(clippy::too_many_arguments)]
    fn build_render_pass(
        &self,
        format: vk::Format,
        with_depth: bool,
        load: bool,
        depth_load: bool,
        samples: u32,
        // ABI 0.32 MRT: the formats of colour attachments 1..N, in attachment order. Empty ⇒ the
        // single-target pass, and the arrays below then hold exactly what they held before MRT.
        extra_formats: &[vk::Format],
        // Whether each extra's load-op is LOAD (it was seeded from its guest pages) rather than
        // CLEAR. Parallel to `extra_formats`; per attachment because `glDrawBuffers` targets carry
        // independent load-ops and folding them together would clear a target the app was reading.
        extra_loads: &[bool],
    ) -> R<vk::RenderPass> {
        let sample_flags = vk_sample_flags(samples);
        let (color_load_op, color_initial) = if load {
            (vk::AttachmentLoadOp::LOAD, vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        } else {
            (vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::UNDEFINED)
        };
        // Depth's load-op is INDEPENDENT of the colour's (ABI 0.21). It used to be gated on `load`,
        // which scoped depth residency to a single guest render pass: only a segment whose COLOUR
        // loaded could keep depth. Cogl opens a fresh pass per depth-state change, and such a pass's
        // first segment preloads its colour from guest RAM (a Preload, i.e. `load` true) or clears it —
        // either way depth had to be wiped, so the depth test never saw the previous pass's geometry.
        // Two attachments in one render pass are free to have different load-ops; `rp_key` already
        // carries both flags, so the four combinations each get their own (cheap) render-pass object.
        let (depth_load_op, depth_initial) = if depth_load {
            (
                vk::AttachmentLoadOp::LOAD,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            )
        } else {
            (vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::UNDEFINED)
        };
        let color = vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(color_load_op)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(color_initial)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        // ABI 0.25: the transient N-sample colour attachment (attachment 0 under MSAA). DONT_CARE on
        // store — nothing ever reads it; the resolve is the output.
        // STORE, not DONT_CARE: under PASS RESIDENCY a later segment of the same guest render pass
        // LOADs this very image to keep the earlier segments' geometry at full sample resolution, so
        // its contents must survive the pass. `load` therefore means exactly what it means for the
        // single-sample colour attachment, and `effective_samples` has already guaranteed the one load
        // flavour that CANNOT be honoured (`Preload`, seeded from single-sample guest RAM) never
        // reaches here with samples > 1.
        let msaa_color = vk::AttachmentDescription::default()
            .format(format)
            .samples(sample_flags)
            .load_op(if load {
                vk::AttachmentLoadOp::LOAD
            } else {
                vk::AttachmentLoadOp::CLEAR
            })
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(if load {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            } else {
                vk::ImageLayout::UNDEFINED
            })
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        // The resolve target (attachment 1 under MSAA) — the SAME image, layout and final state the
        // single-sample path uses for `color`, so the readback after the pass is unchanged. It is
        // never loaded: the resolve writes every pixel of the render area.
        let resolve_color = vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        // Phase-2d: an optional depth attachment (index 1). Its own external dependency orders
        // early/late fragment-test writes after any prior frame's use of the reused image. STORE
        // (not DONT_CARE) since PASS RESIDENCY: the readback still only wants colour, but the NEXT
        // segment of this guest pass LOADs this very image, so its contents must survive the pass.
        // Vulkan requires EVERY attachment in a subpass to agree on the sample count, so depth is
        // built at `sample_flags` too (a depth-tested MSAA pass is the ordinary case for an app asking
        // for a multisampled framebuffer with depth). Transient either way — never resolved, never
        // read back.
        let depth = vk::AttachmentDescription::default()
            .format(DEPTH_FORMAT)
            .samples(sample_flags)
            .load_op(depth_load_op)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(depth_initial)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

        let color_dep = vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        // Order this frame's depth clear/writes after any earlier frame that used the (reused) depth
        // image — matches the color image's UNDEFINED→CLEAR reuse discipline. The dst mask includes
        // READ because under PASS RESIDENCY the load op is LOAD, so this pass reads what the previous
        // segment's pass wrote into the same image.
        let depth_dep = vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS)
            .dst_stage_mask(vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS)
            .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_access_mask(
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            );

        let create = |attachs: &[vk::AttachmentDescription],
                      subpass: &[vk::SubpassDescription],
                      deps: &[vk::SubpassDependency]|
         -> R<vk::RenderPass> {
            Ok(unsafe {
                self.device.create_render_pass(
                    &vk::RenderPassCreateInfo::default()
                        .attachments(attachs)
                        .subpasses(subpass)
                        .dependencies(deps),
                    None,
                )?
            })
        };

        // ABI 0.32: the attachment list is built rather than picked from four fixed arrays, because
        // its length is now `1 + extras (+ resolve twins under MSAA) (+ depth)`. For zero extras it
        // produces byte-for-byte the arrays the four-way match produced — `[color]`, `[color,
        // depth]`, `[msaa, resolve]`, `[msaa, resolve, depth]` — which is what keeps the
        // single-target path, i.e. every frame a compositing desktop draws, unchanged.
        //
        // Under MSAA the order INTERLEAVES: `[msaa0, resolve0, msaa1, resolve1, …]`. Vulkan requires
        // `pResolveAttachments` to be as long as `pColorAttachments`, so every target rasterizes into
        // its own multisample image and resolves into its real one; interleaving keeps attachment 0's
        // pair at indices 0 and 1, exactly where the pre-MRT layout had them.
        let msaa = samples > 1;
        let mut attachs: Vec<vk::AttachmentDescription> = Vec::new();
        let mut color_refs: Vec<vk::AttachmentReference> = Vec::new();
        let mut resolve_refs: Vec<vk::AttachmentReference> = Vec::new();
        let color_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;

        if msaa {
            attachs.push(msaa_color);
            color_refs.push(vk::AttachmentReference::default().attachment(0).layout(color_layout));
            attachs.push(resolve_color);
            resolve_refs.push(vk::AttachmentReference::default().attachment(1).layout(color_layout));
        } else {
            attachs.push(color);
            color_refs.push(vk::AttachmentReference::default().attachment(0).layout(color_layout));
        }

        for (i, &efmt) in extra_formats.iter().enumerate() {
            // An extra's load-op is its own. LOAD means the pass was seeded from that attachment's
            // guest pages before it began, so the image already holds meaningful pixels and its
            // initial layout must say so; CLEAR discards whatever is there.
            let eload = extra_loads.get(i).copied().unwrap_or(false);
            let (eload_op, einitial) = if eload {
                (vk::AttachmentLoadOp::LOAD, vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            } else {
                (vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::UNDEFINED)
            };
            let single = vk::AttachmentDescription::default()
                .format(efmt)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(if msaa { vk::AttachmentLoadOp::DONT_CARE } else { eload_op })
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(if msaa { vk::ImageLayout::UNDEFINED } else { einitial })
                .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            if msaa {
                // The rasterization target. Its resolve twin is never loaded (the resolve writes
                // every pixel of the render area), which is why the single-sample entry above goes
                // DONT_CARE/UNDEFINED under MSAA — the same split attachment 0 already has.
                let multi = vk::AttachmentDescription::default()
                    .format(efmt)
                    .samples(vk_sample_flags(samples))
                    .load_op(if eload { vk::AttachmentLoadOp::LOAD } else { vk::AttachmentLoadOp::CLEAR })
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(if eload { color_layout } else { vk::ImageLayout::UNDEFINED })
                    .final_layout(color_layout);
                color_refs
                    .push(vk::AttachmentReference::default().attachment(attachs.len() as u32).layout(color_layout));
                attachs.push(multi);
                resolve_refs
                    .push(vk::AttachmentReference::default().attachment(attachs.len() as u32).layout(color_layout));
                attachs.push(single);
            } else {
                color_refs
                    .push(vk::AttachmentReference::default().attachment(attachs.len() as u32).layout(color_layout));
                attachs.push(single);
            }
        }

        let depth_at = attachs.len() as u32;
        if with_depth {
            attachs.push(depth);
        }
        let depth_ref_dyn = vk::AttachmentReference::default()
            .attachment(depth_at)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        // Referenced only through the fixed single-target arms this function used to have; kept
        // alive so the pre-MRT reasoning above still names something.
        let _ = (&color_ref, &depth_ref);

        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_refs);
        if msaa {
            subpass = subpass.resolve_attachments(&resolve_refs);
        }
        if with_depth {
            subpass = subpass.depth_stencil_attachment(&depth_ref_dyn);
        }
        let subpasses = [subpass];
        let deps: &[vk::SubpassDependency] =
            if with_depth { &[color_dep, depth_dep] } else { &[color_dep] };
        create(&attachs, &subpasses, deps)
    }

    /// Fix A: build the graphics pipeline (+ its empty layout) from two shader modules, with
    /// **dynamic** viewport+scissor so the pipeline is resolution-independent (set per-frame at
    /// record time). `cache` is the driver pipeline cache (may be null). On pipeline-build failure
    /// the layout is freed so it can't leak.
    #[allow(clippy::too_many_arguments)]
    fn build_pipeline(
        &self,
        render_pass: vk::RenderPass,
        // The colour attachment's format. Needed because blend LEGALITY depends on it: a pure-integer
        // attachment (ABI 0.25's RGBA32_UINT/SINT) cannot blend, and enabling it fails validation.
        format: vk::Format,
        // ABI 0.25 rasterization sample count. MUST equal the render pass's attachment sample count —
        // Vulkan rejects the pipeline otherwise — which is why both are driven by the same `samples`.
        samples: u32,
        draw: &ForwardedDraw,
        topology: vk::PrimitiveTopology,
        vs_module: vk::ShaderModule,
        fs_module: vk::ShaderModule,
        cache: vk::PipelineCache,
        sig: Option<&DescriptorSig>,
    ) -> R<(vk::PipelineLayout, vk::Pipeline)> {
        let dev = &self.device;
        // Phase-2c: a push-constant range (VERTEX|FRAGMENT, offset 0) when the mesh carries a
        // transform block, and the reflected descriptor-set layouts (ALL of them — zink declares a
        // push set 0 and a sampler set 2) when the draw binds resources, else an empty layout (the
        // built-in / no-transform path, unchanged).
        let pc_size = push_const_size_of(draw);
        let pc_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(pc_size)];
        let set_layouts: Vec<vk::DescriptorSetLayout> = match sig {
            Some(sig) => self.desc_set_layouts(sig)?,
            None => Vec::new(),
        };
        let mut layout_ci = vk::PipelineLayoutCreateInfo::default();
        if pc_size > 0 {
            layout_ci = layout_ci.push_constant_ranges(&pc_ranges);
        }
        if !set_layouts.is_empty() {
            layout_ci = layout_ci.set_layouts(&set_layouts);
        }
        let layout = unsafe { dev.create_pipeline_layout(&layout_ci, None)? };
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs_module)
                .name(draw.vertex_entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs_module)
                .name(draw.fragment_entry),
        ];
        // Vertex input (Phase-2b): a non-empty binding+attribute layout when the draw carries a
        // vertex buffer, else the empty state (bufferless — the built-in triangle path, unchanged).
        // The `bindings`/`attrs` Vecs must outlive `create_graphics_pipelines`, so they live here.
        let (bindings, attrs): (
            Vec<vk::VertexInputBindingDescription>,
            Vec<vk::VertexInputAttributeDescription>,
        ) = match draw.geometry.as_ref() {
            // ABI 0.23: TWO streams. Binding 0 is per-VERTEX, binding 1 is per-INSTANCE
            // (`VK_VERTEX_INPUT_RATE_INSTANCE`), and each attribute is declared against the one its
            // `per_instance` flag names. Either may be absent — a classic mesh has only binding 0, and
            // an instanced renderer whose vertex shader synthesizes its corners from `gl_VertexIndex`
            // (GSK) has only binding 1. Declaring the rate is the whole point: without it the driver
            // fetched per-instance data once per VERTEX from element 0, so every instance drew the
            // first one's geometry.
            Some(g) if g.vertex_stride != 0 || g.instance_stride != 0 => {
                let mut bindings = Vec::with_capacity(2);
                if g.vertex_stride != 0 {
                    bindings.push(
                        vk::VertexInputBindingDescription::default()
                            .binding(0)
                            .stride(g.vertex_stride)
                            .input_rate(vk::VertexInputRate::VERTEX),
                    );
                }
                if g.instance_stride != 0 {
                    bindings.push(
                        vk::VertexInputBindingDescription::default()
                            .binding(1)
                            .stride(g.instance_stride)
                            .input_rate(vk::VertexInputRate::INSTANCE),
                    );
                }
                let attrs = g
                    .attrs
                    .iter()
                    // An attribute whose stream is absent has no binding to name — drop it rather
                    // than declare it against a binding that is not described (a validation error
                    // that would kill the device, not just this frame). The decoder already rejects
                    // that payload; this is the belt-and-braces half.
                    .filter(|a| if a.per_instance { g.instance_stride != 0 } else { g.vertex_stride != 0 })
                    .map(|a| {
                        vk::VertexInputAttributeDescription::default()
                            .location(a.location)
                            .binding(u32::from(a.per_instance))
                            .format(map_vformat(a.format))
                            .offset(a.offset)
                    })
                    .collect();
                (bindings, attrs)
            }
            _ => (Vec::new(), Vec::new()),
        };
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attrs);
        // ABI 0.30: primitive restart is input-assembly state, so it is baked here (and keyed) rather
        // than set dynamically. Vulkan restarts on the index type's maximum and nothing else, which is
        // what the guest already normalises to.
        let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(topology)
            .primitive_restart_enable(primitive_restart_of(draw));
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        // ABI 0.21: BLEND_CONSTANTS is dynamic UNCONDITIONALLY, so every record path that binds a
        // pipeline from here also calls `cmd_set_blend_constants` before its draws. Dynamic rather than
        // baked into `pColorBlendState.blendConstants` on purpose: Cogl changes `glBlendColor` between
        // draws of one frame, and a baked constant would have to join `PipelineKey` — forking the
        // pipeline cache per constant colour for no benefit. Declaring it on a pipeline that does not
        // blend costs nothing (an unused dynamic state is ignored) and keeps ONE pipeline shape.
        let dyn_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
        ];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        // Phase-2d-A5: static rasterization + blend state from the mesh's `raster_flags` (cull mode,
        // front-face winding, alpha-blend enable). `0` reproduces the pre-A5 hardcoded default
        // (cull NONE / CCW / blend off), so bufferless / older draws are unchanged.
        let rf = raster_flags_of(draw);
        // Depth clamp (ABI 0.15): the guest set `DEPTH_CLAMP` from the pipeline's depthClampEnable (or an
        // explicit depth-clip-disable). Enabling core `depthClampEnable` also disables depth *clipping*
        // (clip defaults to `!clamp` without VK_EXT_depth_clip_enable), so geometry past near/far is kept
        // and clamped. Requires the core `depthClamp` feature, which the host enables (full A5000 set).
        let depth_clamp = rf & infinigpu_abi::wire::raster_flags::DEPTH_CLAMP != 0;
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            // ABI 0.28. FILL unless the guest asked otherwise, which is every pre-0.28 payload and
            // the overwhelming majority of draws; LINE/POINT are what make the ICD's advertised
            // `fillModeNonSolid` true rather than a claim.
            .polygon_mode(polygon_mode_of(draw))
            .depth_clamp_enable(depth_clamp)
            .cull_mode(map_cull_mode(rf))
            .front_face(if rf & infinigpu_abi::wire::raster_flags::FRONT_FACE_CW != 0 {
                vk::FrontFace::CLOCKWISE
            } else {
                vk::FrontFace::COUNTER_CLOCKWISE
            })
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk_sample_flags(samples));
        // Blending. When `BLEND` is set the guest may also pack the FULL equation (ABI 0.15,
        // `BLEND_CUSTOM`): six VkBlendFactor/VkBlendOp sub-fields carrying the app's real state.
        // Without `BLEND_CUSTOM` (older guest, or an advanced/unrepresentable op the guest declined to
        // pack) we keep the historical src-alpha-over default — colour = src.rgb·src.a + dst.rgb·(1−src.a).
        // Off ⇒ opaque overwrite. The default factors/ops below double as the fallbacks for a bad field.
        use infinigpu_abi::wire::raster_flags as RF;
        let blend_on = rf & RF::BLEND != 0;
        let custom = blend_on && RF::has_custom_blend(rf);
        let (def_sc, def_dc, def_co) = (
            vk::BlendFactor::SRC_ALPHA,
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            vk::BlendOp::ADD,
        );
        let (def_sa, def_da, def_ao) = (
            vk::BlendFactor::ONE,
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            vk::BlendOp::ADD,
        );
        let (src_color, dst_color, color_op, src_alpha, dst_alpha, alpha_op) = if custom {
            (
                map_blend_factor(RF::blend_src_color(rf), def_sc),
                map_blend_factor(RF::blend_dst_color(rf), def_dc),
                map_blend_op(RF::blend_color_op(rf), def_co),
                map_blend_factor(RF::blend_src_alpha(rf), def_sa),
                map_blend_factor(RF::blend_dst_alpha(rf), def_da),
                map_blend_op(RF::blend_alpha_op(rf), def_ao),
            )
        } else {
            (def_sc, def_dc, def_co, def_sa, def_da, def_ao)
        };
        // ABI 0.17: honour the guest pipeline's colorWriteMask instead of hardcoding RGBA. Cogl builds
        // its clip stack by drawing scaffolding geometry — an untextured, opaque-WHITE default
        // pipeline, including a full-screen quad on the merge paths — with
        // glColorMask(FALSE,FALSE,FALSE,FALSE); hardcoding RGBA composited that invisible scaffolding
        // as solid white over the desktop (item-6). The wire's `0` decodes to RGBA upstream, so a
        // pre-0.17 guest still gets the historical mask.
        let write_mask = vk::ColorComponentFlags::from_raw(color_write_mask_of(draw));
        // ABI 0.25: there is no blending of integers in Vulkan or GL, and a pipeline that enables it on
        // a pure-integer attachment fails validation outright. The ICD does not report
        // COLOR_ATTACHMENT_BLEND_BIT for those formats so zink should never ask — but the host derives
        // it from the TARGET FORMAT rather than trusting the wire, because a malformed or hostile
        // payload must not be able to make pipeline creation fail and drop the frame.
        let blend_on = blend_on && !is_integer_format(format);
        let mut blend_attach = vec![vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(write_mask)
            .blend_enable(blend_on)
            .src_color_blend_factor(src_color)
            .dst_color_blend_factor(dst_color)
            .color_blend_op(color_op)
            .src_alpha_blend_factor(src_alpha)
            .dst_alpha_blend_factor(dst_alpha)
            .alpha_blend_op(alpha_op)];
        // ABI 0.32 MRT: one blend state PER attachment, from that attachment's own words.
        //
        // Vulkan requires `attachmentCount` to equal the subpass's colour-attachment count, so this
        // array has to grow with the pass either way. What it must NOT do is repeat attachment 0's
        // equation: the ICD advertises `independentBlend` (the cap that lifts zink off GL 1.5) and
        // `glColorMaski` is core in GL 3.0, so an app that blends additively into target 1 while
        // compositing normally into target 0 is ordinary, legal, and would silently get target 0's
        // equation on both. Each extra therefore carries its own `blend_flags`/`write_mask` on the
        // wire, and both are in the pipeline key so two such passes cannot share one pipeline.
        //
        // The integer-format guard is per attachment too, for the same reason it exists for
        // attachment 0: blending is undefined for integer targets and a pipeline that enables it
        // fails creation outright, which would drop the frame rather than mis-render it.
        for e in draw.extra_targets {
            let efmt = map_tex_format(e.format);
            let ecustom = RF::has_custom_blend(e.blend_flags);
            let (esc, edc, eco, esa, eda, eao) = if ecustom {
                (
                    map_blend_factor(RF::blend_src_color(e.blend_flags), def_sc),
                    map_blend_factor(RF::blend_dst_color(e.blend_flags), def_dc),
                    map_blend_op(RF::blend_color_op(e.blend_flags), def_co),
                    map_blend_factor(RF::blend_src_alpha(e.blend_flags), def_sa),
                    map_blend_factor(RF::blend_dst_alpha(e.blend_flags), def_da),
                    map_blend_op(RF::blend_alpha_op(e.blend_flags), def_ao),
                )
            } else {
                (def_sc, def_dc, def_co, def_sa, def_da, def_ao)
            };
            let e_blend_on = (e.blend_flags & RF::BLEND != 0) && !is_integer_format(efmt);
            blend_attach.push(
                vk::PipelineColorBlendAttachmentState::default()
                    // A zero word decodes to RGBA — "write everything", which is what a target
                    // carrying no explicit mask means.
                    .color_write_mask(vk::ColorComponentFlags::from_raw(
                        infinigpu_abi::wire::color_write_mask::unpack(e.write_mask),
                    ))
                    .blend_enable(e_blend_on)
                    .src_color_blend_factor(esc)
                    .dst_color_blend_factor(edc)
                    .color_blend_op(eco)
                    .src_alpha_blend_factor(esa)
                    .dst_alpha_blend_factor(eda)
                    .alpha_blend_op(eao),
            );
        }
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attach);
        // Phase-2d depth-stencil state: present iff the mesh requested a depth attachment (test or
        // write). The pipeline's depth config MUST agree with the render pass's attachment presence.
        let depth_state = draw
            .geometry
            .as_ref()
            .and_then(|g| g.depth)
            .filter(|d| d.attachment_needed())
            .map(|d| {
                vk::PipelineDepthStencilStateCreateInfo::default()
                    .depth_test_enable(d.test)
                    .depth_write_enable(d.write)
                    .depth_compare_op(map_compare(d.compare))
                    .depth_bounds_test_enable(false)
                    .stencil_test_enable(false)
            });
        let mut pipeline_ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_asm)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(0);
        if let Some(ds) = depth_state.as_ref() {
            pipeline_ci = pipeline_ci.depth_stencil_state(ds);
        }
        let pipeline = unsafe { dev.create_graphics_pipelines(cache, &[pipeline_ci], None) };
        match pipeline {
            Ok(p) => Ok((layout, p[0])),
            Err((_, e)) => {
                // A pipeline that the driver rejects renders NOTHING, and a headless host has no
                // screen to notice on — say so loudly, with the set count, which is the one thing a
                // reflected multi-set layout can get wrong that a single set never could.
                log::error!("[DESC] create_graphics_pipelines FAILED {e:?} set_layouts={}", set_layouts.len());
                unsafe { dev.destroy_pipeline_layout(layout, None) };
                Err(e.into())
            }
        }
    }

    /// [`desc_sig_of`], memoized on the two SPIR-V blobs' content hashes.
    ///
    /// The reflection is a pure function of those blobs, and the guest re-sends them verbatim every
    /// frame, so in steady state this walks no SPIR-V at all — where the direct call walked both whole
    /// modules once per segment per submit. The memo lives in [`GpuObjCache`] so the same `clear` that
    /// destroys the shader modules these hashes name empties it too.
    ///
    /// Hashing still costs one pass over each blob. That is unavoidable here and cheap next to the
    /// reflection (no allocation, no map building), and `pipeline_for` needs the same two hashes a few
    /// lines later anyway.
    fn desc_sig_for(&self, draw: &ForwardedDraw) -> Option<DescriptorSig> {
        let key = (hash_spirv(draw.vertex_spirv), hash_spirv(draw.fragment_spirv));
        let mut cache = self.obj_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = cache.desc_sigs.get(&key) {
            return hit.clone();
        }
        // Computed with the lock held. The alternative — drop it, reflect, retake — lets two threads
        // reflect the same pair concurrently, and this is a submit-path lock the same threads already
        // serialize on for the pipeline cache immediately afterwards.
        let sig = desc_sig_of(draw);
        if cache.desc_sigs.len() >= MAX_DESC_SIGS {
            cache.desc_sigs.clear();
        }
        cache.desc_sigs.insert(key, sig.clone());
        sig
    }

    /// Fix A: resolve the (render pass, pipeline) for `draw`. When caching is enabled the
    /// compile-heavy objects are memoized on `self` and reused across submits (steady-state
    /// submits skip all compilation); when disabled they are built fresh and registered into `sc`
    /// for per-frame teardown (the pre-Fix-A path, for before/after measurement). In the cached
    /// case the returned handles outlive the submit and must NOT be registered into `sc`.
    ///
    /// `sig` is the draw's descriptor signature, computed ONCE per submit by the caller (it reflects
    /// the forwarded SPIR-V) and shared with the descriptor-set build so both agree on the layout.
    ///
    /// `load` selects the LOAD-op render pass (item-6 gate 6) and `depth_load` the PASS-RESIDENCY
    /// variant that also keeps depth. Neither is part of [`PipelineKey`]: two render passes that
    /// differ only in load/store ops (and attachment layouts) are *render-pass compatible* per the
    /// Vulkan spec, so one compiled pipeline is valid with all of them and the expensive object stays
    /// shared — only the cheap render-pass object is duplicated.
    // Eight, and each one is an independent axis of the pipeline this returns. Bundling them into a
    // struct would only move the same eight fields one level away from the cache lookup that reads
    // them, which is the opposite of what makes this function readable.
    #[allow(clippy::too_many_arguments)]
    fn pipeline_for(
        &self,
        sc: &mut RenderScratch,
        draw: &ForwardedDraw,
        format: vk::Format,
        // ABI 0.25 rasterization sample count, ALREADY through `effective_samples` — this function
        // takes it as given and never re-derives it, so the render pass, the pipeline and the
        // framebuffer cannot disagree about how many samples the segment has.
        samples: u32,
        sig: Option<&DescriptorSig>,
        load: bool,
        depth_load: bool,
    ) -> R<(vk::RenderPass, vk::Pipeline, vk::PipelineLayout)> {
        let dev = &self.device;
        let topology = map_topology(draw.topology);
        let (with_depth, depth_key) = depth_key_of(draw);
        // ABI 0.32 MRT. Both lists are empty for a single-target pass, and every branch below then
        // behaves exactly as it did before MRT — the render-pass key, the pipeline key and the blend
        // array all fall back to their pre-0.32 values.
        let extra_formats: Vec<vk::Format> =
            draw.extra_targets.iter().map(|e| map_tex_format(e.format)).collect();
        let extra_loads: Vec<bool> = draw.extra_targets.iter().map(|e| e.clear.is_none()).collect();

        if !self.cache_enabled {
            let rp = self.build_render_pass(
                format,
                with_depth,
                load,
                depth_load,
                samples,
                &extra_formats,
                &extra_loads,
            )?;
            sc.render_pass = rp;
            let vs = unsafe {
                dev.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(draw.vertex_spirv),
                    None,
                )?
            };
            sc.vs_module = vs;
            let fs = unsafe {
                dev.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(draw.fragment_spirv),
                    None,
                )?
            };
            sc.fs_module = fs;
            let (layout, pipe) =
                self.build_pipeline(rp, format, samples, draw, topology, vs, fs, vk::PipelineCache::null(), sig)?;
            sc.layout = layout;
            sc.pipeline = pipe;
            return Ok((rp, pipe, layout));
        }

        let vs_hash = hash_spirv(draw.vertex_spirv);
        let fs_hash = hash_spirv(draw.fragment_spirv);
        let key = PipelineKey {
            vs_hash,
            fs_hash,
            topology: topology.as_raw(),
            format: format.as_raw(),
            samples,
            vinput_hash: hash_vinput(draw),
            depth_key,
            pc_size: push_const_size_of(draw),
            desc_hash: sig.map(|s| s.hash),
            raster_flags: raster_flags_of(draw),
            polygon_mode: draw.geometry.as_ref().map(|g| g.polygon_mode).unwrap_or(0),
            input_flags: draw.geometry.as_ref().map(|g| g.input_flags).unwrap_or(0),
            color_write_mask: color_write_mask_of(draw),
            extra_targets_hash: extra_targets_hash(draw.extra_targets),
        };
        let mut cache = self.obj_cache.lock().unwrap_or_else(|e| e.into_inner());
        // Fail-closed bound before inserting anything new.
        if cache.pipelines.len() >= MAX_CACHED_PIPELINES
            || cache.shader_modules.len() >= MAX_CACHED_MODULES
        {
            eprintln!(
                "infinigpu-replay: pipeline cache at cap — evicting all (a guest may be flooding unique shaders)"
            );
            unsafe { cache.clear(dev) };
        }
        // Each load variant is its own cache entry (same format+depth, different load op + initial
        // layout); the pipeline below is shared between them (render-pass compatible).
        // ABI 0.32: the attachment set is part of the render-pass identity too — a two-target pass
        // and a one-target pass at the same format/depth/load/samples are NOT the same render pass,
        // and sharing the cached object would build a framebuffer against the wrong attachment
        // count. The hash carries the per-attachment load-ops as well, because those are render-pass
        // state (a LOADed target and a CLEARed one differ in `loadOp` and `initialLayout`).
        let rp_extras = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for (f, l) in extra_formats.iter().zip(extra_loads.iter()) {
                (f.as_raw(), *l).hash(&mut h);
            }
            if extra_formats.is_empty() { 0 } else { h.finish() | 1 }
        };
        let rp_key = (format.as_raw(), with_depth, load, depth_load, samples, rp_extras);
        let rp = match cache.render_passes.get(&rp_key) {
            Some(&rp) => rp,
            None => {
                let rp = self.build_render_pass(
                    format,
                    with_depth,
                    load,
                    depth_load,
                    samples,
                    &extra_formats,
                    &extra_loads,
                )?;
                cache.render_passes.insert(rp_key, rp);
                rp
            }
        };
        if let Some(cp) = cache.pipelines.get(&key).copied() {
            cache.hits += 1;
            return Ok((rp, cp.pipeline, cp.layout));
        }
        // Resolve shader modules, tracking which we create fresh so a failed pipeline build (e.g. a
        // hostile bad entry point) caches nothing and frees exactly the modules we just made.
        let (vs, vs_new) = match cache.shader_modules.get(&vs_hash) {
            Some(&m) => (m, false),
            None => (
                unsafe {
                    dev.create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(draw.vertex_spirv),
                        None,
                    )?
                },
                true,
            ),
        };
        let (fs, fs_new) = if fs_hash == vs_hash {
            (vs, false) // identical blob → one module serves both stages
        } else {
            match cache.shader_modules.get(&fs_hash) {
                Some(&m) => (m, false),
                None => match unsafe {
                    dev.create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(draw.fragment_spirv),
                        None,
                    )
                } {
                    Ok(m) => (m, true),
                    Err(e) => {
                        if vs_new {
                            unsafe { dev.destroy_shader_module(vs, None) };
                        }
                        return Err(e.into());
                    }
                },
            }
        };
        match self.build_pipeline(rp, format, samples, draw, topology, vs, fs, self.pipeline_cache, sig) {
            Ok((layout, pipe)) => {
                if vs_new {
                    cache.shader_modules.insert(vs_hash, vs);
                }
                if fs_new {
                    cache.shader_modules.insert(fs_hash, fs);
                }
                cache.misses += 1;
                cache.pipelines.insert(key, CachedPipeline { pipeline: pipe, layout });
                Ok((rp, pipe, layout))
            }
            Err(e) => {
                // Cache nothing; free the modules we just created (cached ones stay). When both are
                // fresh they are distinct objects (fs_hash != vs_hash), so there is no double-free.
                unsafe {
                    if vs_new {
                        dev.destroy_shader_module(vs, None);
                    }
                    if fs_new {
                        dev.destroy_shader_module(fs, None);
                    }
                }
                Err(e)
            }
        }
    }

    fn find_mem(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> R<u32> {
        (0..self.mem_props.memory_type_count)
            .find(|&i| {
                type_bits & (1 << i) != 0
                    && self.mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
            .ok_or_else(|| "no compatible memory type".into())
    }

    /// Pick a host-visible memory type for CPU readback, preferring **HOST_CACHED** — cached reads
    /// are ~10× faster than the default write-combined/uncached host-visible mapping, and the
    /// readback copy is the dominant remaining hot-path cost (breakdown: ~72% of a small frame).
    /// Prefers co-available HOST_COHERENT (no manual invalidate). Returns (type_index, coherent).
    fn find_readback_mem(&self, type_bits: u32) -> R<(u32, bool)> {
        use vk::MemoryPropertyFlags as F;
        if let Ok(i) = self.find_mem(type_bits, F::HOST_VISIBLE | F::HOST_CACHED | F::HOST_COHERENT)
        {
            return Ok((i, true));
        }
        if let Ok(i) = self.find_mem(type_bits, F::HOST_VISIBLE | F::HOST_CACHED) {
            return Ok((i, false)); // cached but not coherent → invalidate before reading
        }
        let i = self.find_mem(type_bits, F::HOST_VISIBLE | F::HOST_COHERENT)?;
        Ok((i, true))
    }

    /// Render a headless frame: allocate a device-local color image, run a graphics
    /// render pass that clears it to `clear` (RGBA, 0.0–1.0), copy the result into a
    /// host-visible buffer, and read it back. Exercises instance/device/queue/
    /// command-buffer/render-pass/submit/fence/image-to-buffer-copy on real silicon.
    /// Delegates to [`render_clear_format`](Self::render_clear_format) with the RGBA8 scanout format.
    pub fn render_clear(&self, width: u32, height: u32, clear: [f32; 4]) -> R<Frame> {
        self.render_clear_format(width, height, clear, vk::Format::R8G8B8A8_UNORM, 4)
    }

    /// Format-parameterized [`render_clear`](Self::render_clear) — the foundation for GLES3
    /// non-RGBA8 render targets (roadmap item 9). The forwarded present path still targets the RGBA8
    /// scanout, but the host render/copy/readback machinery itself is format-agnostic: this proves the
    /// A5000 can render into (and read back) an arbitrary color `format` (fp16/RG/integer/…), which is
    /// the missing host capability behind GLES3 (mutter's `EGL_OPENGL_ES3_BIT`). `bytes_per_pixel` sizes
    /// the readback (e.g. 4 for RGBA8, 8 for R16G16B16A16). Backward-compatible: RGBA8/4 == the old path.
    pub fn render_clear_format(
        &self,
        width: u32,
        height: u32,
        clear: [f32; 4],
        format: vk::Format,
        bytes_per_pixel: u32,
    ) -> R<Frame> {
        let dev = &self.device;
        // RAII cleanup: register each handle into `sc` as it is created so ANY early `?`
        // frees everything instead of leaking it on the long-lived, tenant-shared VkDevice.
        // (Same guard render_triangle_inner uses; the old success-only teardown block below
        // leaked every object on every error path — Phase-1 audit finding, HIGH.)
        let mut sc = RenderScratch::new(dev);

        // ---- color image (device-local) ----
        let image = unsafe {
            dev.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                    )
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        sc.image = image;
        let img_req = unsafe { dev.get_image_memory_requirements(image) };
        let img_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(img_req.size)
                    .memory_type_index(self.find_mem(
                        img_req.memory_type_bits,
                        vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    )?),
                None,
            )?
        };
        sc.img_mem = img_mem;
        unsafe { dev.bind_image_memory(image, img_mem, 0)? };

        let view = unsafe {
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_range()),
                None,
            )?
        };
        sc.view = view;

        // ---- render pass: clear -> store, end in TRANSFER_SRC ----
        let attach = vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        let attachs = [attach];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)];
        let render_pass = unsafe {
            dev.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachs)
                    .subpasses(&subpass),
                None,
            )?
        };
        sc.render_pass = render_pass;

        let views = [view];
        let framebuffer = unsafe {
            dev.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&views)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )?
        };
        sc.framebuffer = framebuffer;

        // ---- host-visible readback buffer ----
        // u64 arithmetic: width*height*bpp overflows u32 for large geometries (a debug
        // build would panic; callers also bound the geometry — verify-scheduler #1).
        let size = width as u64 * height as u64 * bytes_per_pixel as u64;
        let buffer = unsafe {
            dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        sc.readback = buffer;
        let buf_req = unsafe { dev.get_buffer_memory_requirements(buffer) };
        let buf_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(buf_req.size)
                    .memory_type_index(self.find_mem(
                        buf_req.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )?),
                None,
            )?
        };
        sc.rb_mem = buf_mem;
        unsafe { dev.bind_buffer_memory(buffer, buf_mem, 0)? };

        // ---- record ----
        let pool = unsafe {
            dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family),
                None,
            )?
        };
        let cmd = unsafe {
            dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        sc.pool = pool;

        unsafe {
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;

            let clears = [vk::ClearValue {
                color: vk::ClearColorValue { float32: clear },
            }];
            dev.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    })
                    .clear_values(&clears),
                vk::SubpassContents::INLINE,
            );
            dev.cmd_end_render_pass(cmd);

            // image is now TRANSFER_SRC_OPTIMAL; copy it into the readback buffer.
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            dev.cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[region],
            );
            dev.end_command_buffer(cmd)?;
        }

        // ---- submit + fence ----
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None)? };
        sc.fence = fence;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        unsafe {
            dev.queue_submit(self.queue, &submit, fence)?;
        }
        self.wait_fence(fence)?;

        // ---- read back ----
        let rgba = unsafe {
            let ptr = dev.map_memory(buf_mem, 0, size, vk::MemoryMapFlags::empty())? as *const u8;
            let slice = std::slice::from_raw_parts(ptr, size as usize);
            let out = slice.to_vec();
            dev.unmap_memory(buf_mem);
            out
        };

        // Per-render objects are freed by `sc` on drop — including on every early-`?` path
        // above (the previous success-only teardown block leaked them on any error).
        Ok(Frame {
            width,
            height,
            rgba,
        })
    }

    /// PR5 host-GPU present convert (2D-ADR): upload a guest framebuffer (`src_format`, `pitch`
    /// bytes/row) to the GPU, convert it to tightly-packed **`B8G8R8A8`** via a format-converting
    /// `vkCmdBlitImage` on the A5000, and read it back. This is the host-GPU half of the accelerated
    /// 2D convert path — the layer the device's CPU repack (`present_scanout_damaged`) moves onto the
    /// GPU. Proven on real silicon by `convert_present_bgra_on_gpu`. Fail-closed on a geometry that
    /// overruns `src_bytes`. For the zero-copy dma-buf variant (PR7 NVENC ingest) see
    /// [`convert_present_export`](Self::convert_present_export).
    pub fn convert_present(
        &self,
        width: u32,
        height: u32,
        pitch: u32,
        src_format: vk::Format,
        src_bytes: &[u8],
    ) -> R<Frame> {
        Ok(self
            .convert_present_inner(width, height, pitch, src_format, src_bytes, false)?
            .0)
    }

    /// PR7 enabler: like [`convert_present`](Self::convert_present) but the converted `B8G8R8A8`
    /// result is *also* copied into a device-local buffer whose memory is **exported as a dma-buf
    /// fd** — a zero-copy hand-off to the NVENC ingest (no host round-trip needed for the encoder).
    /// The returned [`Frame`] is the host-readback copy (for verification/tests); the encoder path
    /// consumes the [`DmaBufExport`]. Errors if the device can't export memory
    /// ([`can_export`](Self::can_export)). Proven on real silicon by `convert_present_export_dmabuf`.
    pub fn convert_present_export(
        &self,
        width: u32,
        height: u32,
        pitch: u32,
        src_format: vk::Format,
        src_bytes: &[u8],
    ) -> R<(Frame, DmaBufExport)> {
        let (frame, export) =
            self.convert_present_inner(width, height, pitch, src_format, src_bytes, true)?;
        let export = export.ok_or("device does not support external-memory fd export")?;
        Ok((frame, export))
    }

    fn convert_present_inner(
        &self,
        width: u32,
        height: u32,
        pitch: u32,
        src_format: vk::Format,
        src_bytes: &[u8],
        export: bool,
    ) -> R<(Frame, Option<DmaBufExport>)> {
        const DST: vk::Format = vk::Format::B8G8R8A8_UNORM;
        let dev = &self.device;
        if width == 0 || height == 0 || pitch < width.saturating_mul(4) {
            return Err("convert_present: bad geometry".into());
        }
        if (pitch as u64).saturating_mul(height as u64) > src_bytes.len() as u64 {
            return Err("convert_present: src_bytes too small for geometry".into());
        }
        if export && self.external_fd.is_none() {
            return Err("device does not support external-memory fd export".into());
        }
        // RAII cleanup for every per-call object (leak fix — see ConvertScratch).
        let mut sc = ConvertScratch::new(dev);

        // ---- staging buffer (host-visible) holding the guest bytes ----
        let staging_size = pitch as u64 * height as u64;
        let staging = unsafe {
            dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(staging_size)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        sc.staging = staging;
        let st_req = unsafe { dev.get_buffer_memory_requirements(staging) };
        let st_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(st_req.size)
                    .memory_type_index(self.find_mem(
                        st_req.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )?),
                None,
            )?
        };
        sc.st_mem = st_mem;
        unsafe {
            dev.bind_buffer_memory(staging, st_mem, 0)?;
            let ptr = dev.map_memory(st_mem, 0, staging_size, vk::MemoryMapFlags::empty())? as *mut u8;
            std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), ptr, staging_size as usize);
            dev.unmap_memory(st_mem);
        }

        // ---- src image (guest format) + dst image (BGRA), both device-local ----
        // Register into `sc` as created so an alloc/bind failure on the second image (or any
        // later `?`) frees the first instead of leaking it (Phase-1 audit leak fix).
        let mk_image = |sc: &mut ConvertScratch, format: vk::Format, dst: bool| -> R<()> {
            let img = unsafe {
                dev.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(vk::Extent3D { width, height, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )?
            };
            if dst { sc.dst_img = img } else { sc.src_img = img }
            let req = unsafe { dev.get_image_memory_requirements(img) };
            let mem = unsafe {
                dev.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(
                            self.find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                        ),
                    None,
                )?
            };
            if dst { sc.dst_mem = mem } else { sc.src_mem = mem }
            unsafe { dev.bind_image_memory(img, mem, 0)? };
            Ok(())
        };
        mk_image(&mut sc, src_format, false)?;
        mk_image(&mut sc, DST, true)?;
        let (src_img, dst_img) = (sc.src_img, sc.dst_img);

        // ---- tight readback buffer (host-visible) ----
        let rb_size = width as u64 * height as u64 * 4;
        let rb = unsafe {
            dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(rb_size)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        sc.rb = rb;
        let rb_req = unsafe { dev.get_buffer_memory_requirements(rb) };
        let rb_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(rb_req.size)
                    .memory_type_index(self.find_mem(
                        rb_req.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )?),
                None,
            )?
        };
        sc.rb_mem = rb_mem;
        unsafe { dev.bind_buffer_memory(rb, rb_mem, 0)? };

        // ---- optional device-local, exportable buffer (dma-buf → NVENC, PR7) ----
        let (export_buffer, export_mem, export_size, handle_flag, handle_str) = if export {
            let (flag, s) = if self.dma_buf_supported {
                (vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT, "dma-buf")
            } else {
                (vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD, "opaque-fd")
            };
            let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default().handle_types(flag);
            let ebuf = unsafe {
                dev.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(rb_size)
                        .usage(vk::BufferUsageFlags::TRANSFER_DST)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE)
                        .push_next(&mut ext_buf),
                    None,
                )?
            };
            let ereq = unsafe { dev.get_buffer_memory_requirements(ebuf) };
            let mut export_alloc = vk::ExportMemoryAllocateInfo::default().handle_types(flag);
            let emem = unsafe {
                dev.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(ereq.size)
                        .memory_type_index(
                            self.find_mem(ereq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                        )
                        .push_next(&mut export_alloc),
                    None,
                )?
            };
            unsafe { dev.bind_buffer_memory(ebuf, emem, 0)? };
            sc.export_buffer = ebuf;
            sc.export_mem = emem;
            (Some(ebuf), Some(emem), ereq.size, flag, s)
        } else {
            (None, None, 0, vk::ExternalMemoryHandleTypeFlags::empty(), "")
        };

        // ---- record: staging→src, blit src→dst (format convert), dst→readback ----
        let pool = unsafe {
            dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family),
                None,
            )?
        };
        sc.pool = pool;
        let cmd = unsafe {
            dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        let barrier = |img: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(img)
                .subresource_range(color_range())
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        };
        unsafe {
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            // src: UNDEFINED -> TRANSFER_DST, then upload (honoring pitch via buffer_row_length).
            let pre = [
                barrier(src_img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
                barrier(dst_img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
            ];
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &pre,
            );
            let copy = vk::BufferImageCopy::default()
                .buffer_row_length(pitch / 4) // texels/row (BGRA/RGBA are 4 bytes)
                .buffer_image_height(height)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D { width, height, depth: 1 });
            dev.cmd_copy_buffer_to_image(
                cmd,
                staging,
                src_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
            // src -> TRANSFER_SRC for the blit.
            let to_src = [barrier(
                src_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )];
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_src,
            );
            // Format-converting blit src(src_format) -> dst(B8G8R8A8): Vulkan swaps channels.
            let sub = |()| {
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1)
            };
            let offsets = [
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D { x: width as i32, y: height as i32, z: 1 },
            ];
            let blit = vk::ImageBlit::default()
                .src_subresource(sub(()))
                .src_offsets(offsets)
                .dst_subresource(sub(()))
                .dst_offsets(offsets);
            dev.cmd_blit_image(
                cmd,
                src_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::NEAREST,
            );
            // dst -> TRANSFER_SRC, then copy to the tight readback buffer.
            let to_rb = [barrier(
                dst_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )];
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_rb,
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D { width, height, depth: 1 });
            dev.cmd_copy_image_to_buffer(
                cmd,
                dst_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                rb,
                &[region],
            );
            if let Some(ebuf) = export_buffer {
                dev.cmd_copy_image_to_buffer(
                    cmd,
                    dst_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    ebuf,
                    &[region],
                );
            }
            dev.end_command_buffer(cmd)?;
        }

        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None)? };
        sc.fence = fence;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        unsafe {
            dev.queue_submit(self.queue, &submit, fence)?;
        }
        self.wait_fence(fence)?;
        let rgba = unsafe {
            let ptr = dev.map_memory(rb_mem, 0, rb_size, vk::MemoryMapFlags::empty())? as *const u8;
            let out = std::slice::from_raw_parts(ptr, rb_size as usize).to_vec();
            dev.unmap_memory(rb_mem);
            out
        };
        // Export the device-local copy's memory as an fd (after the GPU wrote it).
        let export = if let Some(emem) = export_mem {
            let raw = unsafe {
                self.external_fd.as_ref().unwrap().get_memory_fd(
                    &vk::MemoryGetFdInfoKHR::default().memory(emem).handle_type(handle_flag),
                )?
            };
            // SAFETY: fresh fd owned by us; OwnedFd closes it. The exported fd keeps its own
            // reference to the allocation, so freeing the VkDeviceMemory below is safe.
            let fd = unsafe { OwnedFd::from_raw_fd(raw) };
            Some(DmaBufExport { fd, size: export_size, handle_type: handle_str })
        } else {
            None
        };
        // Per-call objects are freed by `sc` on drop — on every early-`?` path too. The exported
        // fd (if any) holds its own reference to the allocation, so freeing export_mem on drop
        // after the export is safe (Vulkan spec).
        Ok((Frame { width, height, rgba }, export))
    }

    /// Render a **shader-executed** triangle: a graphics pipeline built from our
    /// precompiled SPIR-V (see [`shaders`]) draws 3 hardcoded, per-vertex-coloured
    /// vertices over a cleared `bg`, on the GPU's shader cores — a bare `draw(3,1,0,0)`
    /// with no vertex buffers. Same submit→fence→readback datapath as [`render_clear`](Self::render_clear),
    /// but proving real SM execution (interpolated gradient), not just a fixed-function
    /// clear. Returns the read-back frame.
    pub fn render_triangle(&self, width: u32, height: u32, bg: [f32; 4]) -> R<Frame> {
        let (frame, _) =
            self.render_triangle_inner(
                width,
                height,
                bg,
                &ForwardedDraw::builtin_triangle(),
                false,
                vk::Format::R8G8B8A8_UNORM,
            )?;
        Ok(frame)
    }

    /// Item 9: render a forwarded draw to a caller-chosen color `format` (fp16/RG/… — a GLES3 render
    /// target) instead of the RGBA8 scanout, and read it back. Uses the non-cached executor; the
    /// returned [`Frame::rgba`] is the raw target bytes (`width*height*format_bpp(format)`). Backward
    /// compatible with [`render_forwarded`](Self::render_forwarded) at `R8G8B8A8_UNORM`.
    pub fn render_forwarded_format(
        &self,
        width: u32,
        height: u32,
        bg: [f32; 4],
        draw: &ForwardedDraw,
        format: vk::Format,
    ) -> R<Frame> {
        let (frame, _) = self.render_triangle_inner(width, height, bg, draw, false, format)?;
        Ok(frame)
    }

    /// Item 9 (GLES3, the `MaxSamples ≥ 4` gate): render the built-in triangle into a **multisampled**
    /// color attachment (`samples` per pixel), let the GPU **resolve** it into a single-sample image in
    /// the same subpass, and read that back. This is the missing host capability behind Mesa's `ver_3_0`
    /// gate — zink advertises `GL_MAX_SAMPLES`/`GL_MAX_COLOR_TEXTURE_SAMPLES` from the Vulkan sample-count
    /// support the ICD reports, and GL 3.0 / GLES 3.0 require ≥4. Proves the A5000 does MSAA rasterization +
    /// fixed-function resolve through our host executor (not just single-sample). Returns the *resolved*
    /// (single-sample) frame; anti-aliased edges show as intermediate colours between `bg` and the
    /// triangle. Errors if the device's `framebufferColorSampleCounts` lacks `samples`.
    ///
    /// Self-contained on purpose: MSAA + a resolve attachment don't fit the cached single-sample
    /// `build_render_pass`/`build_pipeline`/`pipeline_for` hot-path, and threading them through would risk
    /// that shared path for zero steady-state benefit (MSAA render targets are created on demand, not per
    /// frame). Cleanup reuses [`RenderScratch`]'s generic slots: the **resolve** image in `image`/`view`
    /// (the readback source) and the **MSAA** image in `depth_image`/`depth_view` (freed identically on
    /// drop — see the `Drop` impl, which destroys every handle by type, not by role).
    pub fn render_triangle_msaa(
        &self,
        width: u32,
        height: u32,
        bg: [f32; 4],
        samples: vk::SampleCountFlags,
    ) -> R<Frame> {
        let dev = &self.device;
        if width == 0 || height == 0 {
            return Err("render_triangle_msaa: zero extent".into());
        }
        // Fail-closed: the resolve requires the device to support `samples` for a color attachment.
        let limits = unsafe {
            self.instance
                .get_physical_device_properties(self.physical)
                .limits
        };
        if !limits.framebuffer_color_sample_counts.contains(samples) {
            return Err(format!(
                "device does not support {:?} framebuffer color samples (supported: {:?})",
                samples, limits.framebuffer_color_sample_counts
            )
            .into());
        }
        let format = vk::Format::R8G8B8A8_UNORM;
        let bpp = format_bpp(format);
        // RAII cleanup: every handle registers into `sc` as created, so any early `?` frees it all on
        // the long-lived, tenant-shared VkDevice (same discipline as render_clear_format).
        let mut sc = RenderScratch::new(dev);

        // ---- MSAA color image (samples > 1), stored in the depth_* slots for generic teardown ----
        let msaa_img = unsafe {
            dev.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(samples)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        sc.depth_image = msaa_img;
        let msaa_req = unsafe { dev.get_image_memory_requirements(msaa_img) };
        let msaa_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(msaa_req.size)
                    .memory_type_index(
                        self.find_mem(msaa_req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                    ),
                None,
            )?
        };
        sc.depth_mem = msaa_mem;
        unsafe { dev.bind_image_memory(msaa_img, msaa_mem, 0)? };
        let msaa_view = unsafe {
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(msaa_img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_range()),
                None,
            )?
        };
        sc.depth_view = msaa_view;

        // ---- resolve target (single-sample, TRANSFER_SRC), stored in the color image slots ----
        let resolve_img = unsafe {
            dev.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        sc.image = resolve_img;
        let res_req = unsafe { dev.get_image_memory_requirements(resolve_img) };
        let res_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(res_req.size)
                    .memory_type_index(
                        self.find_mem(res_req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                    ),
                None,
            )?
        };
        sc.img_mem = res_mem;
        unsafe { dev.bind_image_memory(resolve_img, res_mem, 0)? };
        let resolve_view = unsafe {
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(resolve_img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_range()),
                None,
            )?
        };
        sc.view = resolve_view;

        // ---- render pass: MSAA color (attach 0) resolved into the single-sample target (attach 1) ----
        let msaa_attach = vk::AttachmentDescription::default()
            .format(format)
            .samples(samples)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE) // only the resolve is kept
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        let resolve_attach = vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        let attachs = [msaa_attach, resolve_attach];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let resolve_ref = [vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .resolve_attachments(&resolve_ref)];
        // Order the resolve write before the buffer copy that reads it.
        let dep = [vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        let render_pass = unsafe {
            dev.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachs)
                    .subpasses(&subpass)
                    .dependencies(&dep),
                None,
            )?
        };
        sc.render_pass = render_pass;

        // framebuffer: [msaa (0), resolve (1)] — order matches the attachment indices above.
        let fb_views = [msaa_view, resolve_view];
        let framebuffer = unsafe {
            dev.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&fb_views)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )?
        };
        sc.framebuffer = framebuffer;

        // ---- pipeline: the built-in triangle, but rasterizing at `samples` per pixel ----
        let draw = ForwardedDraw::builtin_triangle();
        let vs = unsafe {
            dev.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(draw.vertex_spirv),
                None,
            )?
        };
        sc.vs_module = vs;
        // vs_main and fs_main live in the same SPIR-V blob → one module drives both stages.
        let layout = unsafe {
            dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)?
        };
        sc.layout = layout;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(draw.vertex_entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(vs)
                .name(draw.fragment_entry),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(samples);
        // RGBA on purpose, not an oversight: this is a self-test path driving the BUILT-IN shaders,
        // so there is no guest pipeline whose colorWriteMask (ABI 0.17) could apply.
        let blend_attach = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attach);
        let pipeline_ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_asm)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(0);
        let pipeline = match unsafe {
            dev.create_graphics_pipelines(self.pipeline_cache, &[pipeline_ci], None)
        } {
            Ok(p) => p[0],
            Err((_, e)) => return Err(e.into()),
        };
        sc.pipeline = pipeline;

        // ---- host-visible readback buffer (sized for the single-sample resolve target) ----
        let size = width as u64 * height as u64 * bpp as u64;
        let buffer = unsafe {
            dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        sc.readback = buffer;
        let buf_req = unsafe { dev.get_buffer_memory_requirements(buffer) };
        let (rb_type, _coherent) = self.find_readback_mem(buf_req.memory_type_bits)?;
        let buf_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(buf_req.size)
                    .memory_type_index(rb_type),
                None,
            )?
        };
        sc.rb_mem = buf_mem;
        unsafe { dev.bind_buffer_memory(buffer, buf_mem, 0)? };

        // ---- record + submit ----
        let pool = unsafe {
            dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family),
                None,
            )?
        };
        sc.pool = pool;
        let cmd = unsafe {
            dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        unsafe {
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            // clear value 0 = the MSAA color; index 1 (resolve, DONT_CARE) is unused but kept aligned.
            let clears = [
                vk::ClearValue { color: vk::ClearColorValue { float32: bg } },
                vk::ClearValue { color: vk::ClearColorValue { float32: bg } },
            ];
            dev.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    })
                    .clear_values(&clears),
                vk::SubpassContents::INLINE,
            );
            dev.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: width as f32,
                    height: height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            dev.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width, height },
                }],
            );
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            dev.cmd_draw(cmd, draw.vertex_count, 1, 0, 0);
            dev.cmd_end_render_pass(cmd); // subpass end auto-resolves MSAA -> resolve_img

            // resolve_img is now TRANSFER_SRC_OPTIMAL; copy it into the readback buffer.
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D { width, height, depth: 1 });
            dev.cmd_copy_image_to_buffer(
                cmd,
                resolve_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[region],
            );
            dev.end_command_buffer(cmd)?;
        }

        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None)? };
        sc.fence = fence;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        unsafe { dev.queue_submit(self.queue, &submit, fence)? };
        self.wait_fence(fence)?;

        let rgba = unsafe {
            let ptr = dev.map_memory(buf_mem, 0, size, vk::MemoryMapFlags::empty())? as *const u8;
            let out = std::slice::from_raw_parts(ptr, size as usize).to_vec();
            dev.unmap_memory(buf_mem);
            out
        };
        Ok(Frame { width, height, rgba })
    }

    /// Item 9 (GLES3), the **render-to-texture / FBO** datapath: render one draw into an offscreen
    /// **sampled** image on the A5000, then a SECOND draw samples that GPU-rendered image as a texture
    /// (it never leaves VRAM) and composites it onto a fullscreen quad, and the composite is read back.
    /// This is the capability a GLES3 app needs for framebuffer objects — the output of one pass becomes
    /// the texture input of the next — and the roadmap's "architecturally deep" item-9 piece. Proven
    /// self-contained on real silicon by `render_to_sampled_texture_on_gpu`.
    ///
    /// Pass 1 draws the built-in RGB triangle over `bg1` into an `R8G8B8A8` image created with
    /// `COLOR_ATTACHMENT | SAMPLED` usage; the render pass's `finalLayout = SHADER_READ_ONLY_OPTIMAL`
    /// (plus a subpass dependency into `FRAGMENT_SHADER`) hands it to pass 2 with no manual barrier.
    /// Pass 2 binds that image (+ a sampler) through a descriptor set (`SAMPLED_IMAGE`@0 + `SAMPLER`@1,
    /// FRAGMENT — the layout WGSL `texture_2d`+`sampler` compile to) and runs the caller's sampling
    /// shaders (`sample_vs`/`sample_fs`, entry `main`) over a fullscreen quad — pos(vec2)@loc0 +
    /// uv(vec2)@loc1, stride 16 — into a fresh `R8G8B8A8` target cleared to `bg2`, then copies it to a
    /// host-visible buffer and reads it back. `linear` selects the sampler min/mag filter.
    // Two extents, two clear colours, two shader blobs and a filter — eight scalars that describe a
    // two-pass render, with no natural grouping that is not an alias for "the arguments".
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_sampled_texture(
        &self,
        width: u32,
        height: u32,
        bg1: [f32; 4],
        bg2: [f32; 4],
        sample_vs: &[u32],
        sample_fs: &[u32],
        linear: bool,
    ) -> R<Frame> {
        let dev = &self.device;
        if width == 0 || height == 0 {
            return Err("render_to_sampled_texture: zero extent".into());
        }
        let format = vk::Format::R8G8B8A8_UNORM;
        // RAII: every handle registers into `sc` as created, so any early `?` frees it all on the
        // long-lived, tenant-shared VkDevice (same discipline as RenderScratch/ConvertScratch).
        let mut sc = FboScratch::new(dev);

        // ---- offscreen sampled image: pass-1 target AND pass-2 texture input ----
        let off_img = unsafe {
            dev.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        sc.off_img = off_img;
        let off_req = unsafe { dev.get_image_memory_requirements(off_img) };
        let off_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(off_req.size)
                    .memory_type_index(
                        self.find_mem(off_req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                    ),
                None,
            )?
        };
        sc.off_mem = off_mem;
        unsafe { dev.bind_image_memory(off_img, off_mem, 0)? };
        let off_view = unsafe {
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(off_img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_range()),
                None,
            )?
        };
        sc.off_view = off_view;

        // ---- final target: pass-2 output (read back) ----
        let fin_img = unsafe {
            dev.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        sc.fin_img = fin_img;
        let fin_req = unsafe { dev.get_image_memory_requirements(fin_img) };
        let fin_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(fin_req.size)
                    .memory_type_index(
                        self.find_mem(fin_req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                    ),
                None,
            )?
        };
        sc.fin_mem = fin_mem;
        unsafe { dev.bind_image_memory(fin_img, fin_mem, 0)? };
        let fin_view = unsafe {
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(fin_img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_range()),
                None,
            )?
        };
        sc.fin_view = fin_view;

        // ---- pass-1 render pass: triangle -> offscreen, ending SHADER_READ_ONLY for pass 2 ----
        let p1_color = vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let p1_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let p1_sub = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&p1_ref)];
        // Order pass-1's color writes before pass-2's fragment-shader sample of the offscreen image.
        let p1_dep = [vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)];
        let p1_attachs = [p1_color];
        let rp1 = unsafe {
            dev.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&p1_attachs)
                    .subpasses(&p1_sub)
                    .dependencies(&p1_dep),
                None,
            )?
        };
        sc.rp1 = rp1;
        let fb1_views = [off_view];
        let fb1 = unsafe {
            dev.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(rp1)
                    .attachments(&fb1_views)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )?
        };
        sc.fb1 = fb1;

        // ---- pass-2 render pass: quad -> final, ending TRANSFER_SRC for the readback copy ----
        let p2_color = vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        let p2_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let p2_sub = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&p2_ref)];
        let p2_dep = [vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        let p2_attachs = [p2_color];
        let rp2 = unsafe {
            dev.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&p2_attachs)
                    .subpasses(&p2_sub)
                    .dependencies(&p2_dep),
                None,
            )?
        };
        sc.rp2 = rp2;
        let fb2_views = [fin_view];
        let fb2 = unsafe {
            dev.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(rp2)
                    .attachments(&fb2_views)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )?
        };
        sc.fb2 = fb2;

        // Shared fixed-function state for both bufferless/quad pipelines.
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        // RGBA on purpose, not an oversight: this is a self-test path driving the BUILT-IN shaders,
        // so there is no guest pipeline whose colorWriteMask (ABI 0.17) could apply.
        let blend_attach = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attach);

        // ---- pass-1 pipeline: the built-in triangle (bufferless, empty layout) ----
        let tri_module = unsafe {
            dev.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&shaders::TRIANGLE_SPV),
                None,
            )?
        };
        sc.tri_module = tri_module;
        let layout1 = unsafe {
            dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)?
        };
        sc.layout1 = layout1;
        let p1_stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(tri_module)
                .name(c"vs_main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(tri_module)
                .name(c"fs_main"),
        ];
        let p1_vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let p1_input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let p1_ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&p1_stages)
            .vertex_input_state(&p1_vertex_input)
            .input_assembly_state(&p1_input_asm)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .layout(layout1)
            .render_pass(rp1)
            .subpass(0);
        let pipe1 = match unsafe {
            dev.create_graphics_pipelines(self.pipeline_cache, &[p1_ci], None)
        } {
            Ok(p) => p[0],
            Err((_, e)) => return Err(e.into()),
        };
        sc.pipe1 = pipe1;

        // ---- descriptor set-layout + pool + set + sampler for pass 2 ----
        let dsl_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let dsl = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_bindings),
                None,
            )?
        };
        sc.dsl = dsl;
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(1),
        ];
        let desc_pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        sc.desc_pool = desc_pool;
        let set_layouts = [dsl];
        let set = unsafe {
            dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&set_layouts),
            )?[0]
        };
        let filter = if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let sampler = unsafe {
            dev.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(filter)
                    .min_filter(filter)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };
        sc.sampler = sampler;
        unsafe {
            let img_info = [vk::DescriptorImageInfo::default()
                .image_view(off_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let smp_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&img_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&smp_info),
            ];
            dev.update_descriptor_sets(&writes, &[]);
        }

        // ---- pass-2 pipeline: the caller's sampling shaders + the fullscreen-quad vertex input ----
        let vs2 = unsafe {
            dev.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(sample_vs),
                None,
            )?
        };
        sc.vs2 = vs2;
        let fs2 = unsafe {
            dev.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(sample_fs),
                None,
            )?
        };
        sc.fs2 = fs2;
        let layout2 = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                None,
            )?
        };
        sc.layout2 = layout2;
        let p2_stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs2)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs2)
                .name(c"main"),
        ];
        let p2_bindings = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(16)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let p2_attrs = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(8),
        ];
        let p2_vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&p2_bindings)
            .vertex_attribute_descriptions(&p2_attrs);
        let p2_input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let p2_ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&p2_stages)
            .vertex_input_state(&p2_vertex_input)
            .input_assembly_state(&p2_input_asm)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .layout(layout2)
            .render_pass(rp2)
            .subpass(0);
        let pipe2 = match unsafe {
            dev.create_graphics_pipelines(self.pipeline_cache, &[p2_ci], None)
        } {
            Ok(p) => p[0],
            Err((_, e)) => return Err(e.into()),
        };
        sc.pipe2 = pipe2;

        // ---- quad vertex + index buffers (host-visible) ----
        // Fullscreen quad: pos(vec2)@0 + uv(vec2)@8, stride 16 (matches p2_attrs / the sampling VS).
        let quad: [[f32; 4]; 4] = [
            [-1.0, -1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];
        let vbytes: Vec<u8> = quad
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let (vbuf, vmem) = self.make_host_buffer(&vbytes, vk::BufferUsageFlags::VERTEX_BUFFER)?;
        sc.vbuf = vbuf;
        sc.vmem = vmem;
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let ibytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let (ibuf, imem) = self.make_host_buffer(&ibytes, vk::BufferUsageFlags::INDEX_BUFFER)?;
        sc.ibuf = ibuf;
        sc.imem = imem;

        // ---- readback buffer for the final target ----
        let size = width as u64 * height as u64 * 4;
        let readback = unsafe {
            dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        sc.readback = readback;
        let rb_req = unsafe { dev.get_buffer_memory_requirements(readback) };
        let rb_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(rb_req.size)
                    .memory_type_index(self.find_mem(
                        rb_req.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )?),
                None,
            )?
        };
        sc.rb_mem = rb_mem;
        unsafe { dev.bind_buffer_memory(readback, rb_mem, 0)? };

        // ---- record both passes into one command buffer ----
        let pool = unsafe {
            dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family),
                None,
            )?
        };
        sc.pool = pool;
        let cmd = unsafe {
            dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        }];
        unsafe {
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            // pass 1: triangle -> offscreen
            let c1 = [vk::ClearValue { color: vk::ClearColorValue { float32: bg1 } }];
            dev.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(rp1)
                    .framebuffer(fb1)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    })
                    .clear_values(&c1),
                vk::SubpassContents::INLINE,
            );
            dev.cmd_set_viewport(cmd, 0, &viewport);
            dev.cmd_set_scissor(cmd, 0, &scissor);
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe1);
            dev.cmd_draw(cmd, 3, 1, 0, 0);
            dev.cmd_end_render_pass(cmd); // offscreen now SHADER_READ_ONLY_OPTIMAL

            // pass 2: sample the offscreen image onto the quad -> final
            let c2 = [vk::ClearValue { color: vk::ClearColorValue { float32: bg2 } }];
            dev.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(rp2)
                    .framebuffer(fb2)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    })
                    .clear_values(&c2),
                vk::SubpassContents::INLINE,
            );
            dev.cmd_set_viewport(cmd, 0, &viewport);
            dev.cmd_set_scissor(cmd, 0, &scissor);
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe2);
            // NOT the forwarded path: this built-in two-pass demo owns `layout2`, which declares
            // exactly ONE set (SAMPLED_IMAGE@0 + SAMPLER@1) built a few lines above. Binding that one
            // set at first_set 0 already covers the whole layout, so there is no reflected multi-set
            // run to bind here (see `record_forwarded_frame` for the draw path that does).
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                layout2,
                0,
                &[set],
                &[],
            );
            dev.cmd_bind_vertex_buffers(cmd, 0, &[vbuf], &[0]);
            dev.cmd_bind_index_buffer(cmd, ibuf, 0, vk::IndexType::UINT16);
            dev.cmd_draw_indexed(cmd, 6, 1, 0, 0, 0);
            dev.cmd_end_render_pass(cmd); // final now TRANSFER_SRC_OPTIMAL

            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D { width, height, depth: 1 });
            dev.cmd_copy_image_to_buffer(
                cmd,
                fin_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback,
                &[region],
            );
            dev.end_command_buffer(cmd)?;
        }

        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None)? };
        sc.fence = fence;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        unsafe { dev.queue_submit(self.queue, &submit, fence)? };
        self.wait_fence(fence)?;

        let rgba = unsafe {
            let ptr = dev.map_memory(rb_mem, 0, size, vk::MemoryMapFlags::empty())? as *const u8;
            let out = std::slice::from_raw_parts(ptr, size as usize).to_vec();
            dev.unmap_memory(rb_mem);
            out
        };
        Ok(Frame { width, height, rgba })
    }

    /// Small helper for the FBO path: a host-visible, host-coherent buffer of `usage` filled with
    /// `bytes` (quad vertices / indices). Returns the (buffer, memory) for the caller to register into
    /// its RAII scratch. Frees its own partials on any error so nothing leaks on the shared device.
    fn make_host_buffer(
        &self,
        bytes: &[u8],
        usage: vk::BufferUsageFlags,
    ) -> R<(vk::Buffer, vk::DeviceMemory)> {
        let dev = &self.device;
        let buf = unsafe {
            dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(bytes.len() as u64)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        let req = unsafe { dev.get_buffer_memory_requirements(buf) };
        let mem = match self.find_mem(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) {
            Ok(t) => unsafe {
                dev.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(t),
                    None,
                )
            },
            Err(e) => {
                unsafe { dev.destroy_buffer(buf, None) };
                return Err(e);
            }
        };
        let mem = match mem {
            Ok(m) => m,
            Err(e) => {
                unsafe { dev.destroy_buffer(buf, None) };
                return Err(e.into());
            }
        };
        unsafe {
            if let Err(e) = dev.bind_buffer_memory(buf, mem, 0) {
                dev.destroy_buffer(buf, None);
                dev.free_memory(mem, None);
                return Err(e.into());
            }
            let ptr = match dev.map_memory(mem, 0, bytes.len() as u64, vk::MemoryMapFlags::empty()) {
                Ok(p) => p as *mut u8,
                Err(e) => {
                    dev.destroy_buffer(buf, None);
                    dev.free_memory(mem, None);
                    return Err(e.into());
                }
            };
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            dev.unmap_memory(mem);
        }
        Ok((buf, mem))
    }

    /// Replay a **forwarded** guest draw ([`ForwardedDraw`]) on the physical GPU: compile the
    /// forwarded SPIR-V with the real driver, build the pipeline, clear to `bg`, draw, and read
    /// the `R8G8B8A8` result back. This is the host half of the Phase-1 own-ICD 3D path — the
    /// guest ICD serializes a real app's shaders + draw into the wire and the host executes them
    /// here (no fixed workload). Proven on real silicon by `render_forwarded_matches_builtin`.
    pub fn render_forwarded(
        &self,
        width: u32,
        height: u32,
        bg: [f32; 4],
        draw: &ForwardedDraw,
    ) -> R<Frame> {
        // Fix B (opt-in): reuse per-(w,h) alloc-heavy objects across submits. Isolated path — the
        // default below is untouched, so with the flag off behavior is exactly as before.
        if self.scratch_enabled {
            return self.render_forwarded_cached(width, height, bg, draw);
        }
        let (frame, _) =
            self.render_triangle_inner(width, height, bg, draw, false, vk::Format::R8G8B8A8_UNORM)?;
        Ok(frame)
    }

    /// Like [`Self::render_forwarded`] but hands the finished RGBA straight to `present` (called
    /// once, while the readback memory is mapped) instead of returning an owned [`Frame`]. Lets the
    /// device copy the pixels **directly into the guest scanout** — one CPU copy instead of two,
    /// and no per-frame heap allocation (finding #5). On the Fix-B cached path this is the fast
    /// route; with the scratch cache off it falls back to a render-then-present (unchanged 2 copies).
    /// `present` returns success (e.g. whether the guest scanout was fully mapped).
    ///
    /// `load` (item-6 gate 6) says where the colour target starts from — a clear, the target's current
    /// guest-RAM contents ([`PassLoad::Preload`]), or the host-resident surface an earlier segment of
    /// the same guest render pass left behind ([`PassLoad::Resident`], PASS RESIDENCY). `target` is the
    /// guest address that identifies that surface (`0` ⇒ unaddressable, never resident) and `write_back`
    /// says whether this submit closes the pass, i.e. whether `present` runs at all.
    ///
    /// When it runs, `present` receives the WHOLE frame — a plain full write, no CPU blending. When
    /// `write_back` is false the frame stays on the GPU: no readback copy, no invalidate, no present.
    /// That is the point of residency — one guest render pass, one write-back, instead of one per
    /// state change.
    #[allow(clippy::too_many_arguments)]
    pub fn render_forwarded_present<F: FnOnce(&[u8]) -> bool>(
        &self,
        width: u32,
        height: u32,
        bg: [f32; 4],
        load: PassLoad<'_>,
        color_tag: u32,
        // ABI 0.25 rasterization sample count as it arrived on the wire (1/2/4).
        samples: u32,
        target: u64,
        write_back: bool,
        draw: &ForwardedDraw,
        present: F,
    ) -> R<PresentStats> {
        self.render_forwarded_present_into(
            width, height, bg, load, color_tag, samples, target, write_back, None, draw, present,
        )
    }

    /// [`Self::render_forwarded_present`] with the option of delivering the frame **without a CPU
    /// copy**: `guest_dst = Some((host_addr, len))` names the caller's mapping of the guest scanout,
    /// and when it can be imported the GPU writes the finished image straight into those pages —
    /// `present` is then never called, because there is nothing left to copy.
    ///
    /// This is the write half of what [`PassLoad::GuestPages`] is for the read half, and it is worth
    /// more than the read half: measured with `bench_compositor` on nine 1080p passes, importing the
    /// seed saves ~0.99 ms/batch while the present memcpy it removes here is ~1.07 ms/batch — 41 % of
    /// what a zero-copy-seeded batch still costs.
    ///
    /// Falls back to the ordinary readback-and-`present` path whenever the import is unavailable
    /// (extension missing, cache full, address not 4-byte aligned), so a `None` from the import is a
    /// slowdown and never a wrong frame.
    ///
    /// # Safety
    /// `[host_addr, host_addr + len)` must be valid, mapped guest RAM that stays mapped until
    /// [`Self::forget_all_guest_imports`] is called; the device calls that on any DMA remap. This is
    /// the same contract [`PassLoad::GuestPages`] carries, and the reason both are only ever handed a
    /// pointer that came out of a bounds-checked `DmaTable::host_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_forwarded_present_into<F: FnOnce(&[u8]) -> bool>(
        &self,
        width: u32,
        height: u32,
        bg: [f32; 4],
        load: PassLoad<'_>,
        color_tag: u32,
        samples: u32,
        target: u64,
        write_back: bool,
        guest_dst: Option<(usize, usize)>,
        draw: &ForwardedDraw,
        present: F,
    ) -> R<PresentStats> {
        if self.scratch_enabled {
            return self.render_forwarded_cached_present(
                width, height, bg, load, color_tag, samples, target, write_back, guest_dst, draw,
                present,
            );
        }
        // The uncached fallback builds a throwaway image + framebuffer per frame, keeps nothing
        // between submits, and has no persistent readback buffer to stage a preload through — so it
        // can honour neither LOAD flavour. Fail loudly: silently dropping the load would render the
        // segment over a clear, which is precisely the bug this path exists to fix (the target ends up
        // holding only the last segment). Fix-B's scratch cache is on by default; this is the
        // measurement/off path, and `pass_resident` already reports `false` for it, so a caller can
        // never reach here having skipped the guest-RAM read on residency's promise.
        if load.color_loads() {
            return Err(
                "render_forwarded_present: a LOAD-op segment requires the scratch cache (Fix B) — \
                 it is disabled on this HostGpu"
                    .into(),
            );
        }
        let (frame, _) =
            self.render_triangle_inner(width, height, bg, draw, false, vk::Format::R8G8B8A8_UNORM)?;
        let _ = target;
        if !write_back {
            // Nothing persists on this path, so a mid-pass segment would simply be lost. The device
            // only asks for that after `pass_resident` said yes, which it never does here — but be
            // explicit rather than silently dropping a segment's draws.
            return Err(
                "render_forwarded_present: a mid-pass segment requires the scratch cache (Fix B) — \
                 it is disabled on this HostGpu"
                    .into(),
            );
        }
        let tp = Instant::now();
        let presented = present(&frame.rgba);
        Ok(PresentStats {
            present_us: tp.elapsed().as_micros() as u64,
            presented,
        })
    }

    /// PASS RESIDENCY probe: does a host-resident surface for `target` at this geometry/format already
    /// hold a finished render, so a continuing segment of the same guest render pass can LOAD it in
    /// place instead of the caller DMA-reading the whole target out of guest RAM?
    ///
    /// The caller MUST consult this before choosing [`PassLoad::Resident`] — that variant is the one
    /// path that does not re-seed the colour image, so it is only correct over a surface this says yes
    /// to. `false` for every reason residency can be unavailable (scratch cache off, unaddressable
    /// target, never rendered, evicted, invalidated by a guest-RAM remap), and the caller then falls
    /// back to the pre-residency preload. It shares [`scratch_key`] with the render, so the two cannot
    /// disagree about which surface is being asked about — and because that key excludes per-draw
    /// depth state, the answer cannot change just because the next segment toggles depth testing.
    ///
    /// ABI 0.25: `samples` participates because the scratch key does — a resident surface is always
    /// the same sample count as the segment claiming it, so a multisampled continuation LOADs the
    /// multisample image rather than a resolved copy of it.
    pub fn pass_resident(
        &self,
        target: u64,
        width: u32,
        height: u32,
        color_tag: u32,
        samples: u32,
    ) -> bool {
        if !self.scratch_enabled || target == 0 {
            return false;
        }
        // Deliberately IGNORE the requested count and ask what is actually resident — see
        // `resident_samples`. Keying this probe off the wire's count instead was a real defect: a
        // pass whose first segment preloaded stored its surface at 1x (because `effective_samples`
        // pins a preload) while this probe looked for Nx, so residency silently collapsed and the
        // pass lost every segment but its last. `samples` is kept in the signature because the
        // caller's intent is still meaningful to read at the call site, and because a future
        // sample-count change mid-pass would have to be rejected here rather than silently keyed
        // around.
        let _ = samples;
        let cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        resident_samples(&cache, target, width, height, map_tex_format(color_tag)).is_some()
    }

    /// PRESENT-SOURCE AUDIT: is the host-resident composite for `target` byte-identical to what the
    /// guest actually holds in its scanout?
    ///
    /// This is the gate on sourcing the 2D present from the host image instead of DMA-reading guest
    /// RAM. The whole GPU-direct family rests on one assumption — that the readback mapping this host
    /// already owns IS the frame the viewer should see — and that assumption is exactly the kind this
    /// project has been burned by: it keeps every log clean and every counter healthy while shipping
    /// stale pixels. So it gets measured against the guest's own memory before any code depends on it,
    /// never inferred from cache presence.
    ///
    /// Deliberately compares RAW readback bytes against RAW guest bytes. Comparing against the
    /// device's swizzled `last_scanout` would report total divergence for an `R8G8B8A8` guest for a
    /// reason that has nothing to do with freshness.
    ///
    /// Looks the surface up FORMAT-AGNOSTICALLY (any single-sample entry matching target/w/h) and
    /// reports the format it found, because the present carries a `wire::format` while the scratch is
    /// keyed on a `tex_format`-derived `vk::Format`, and mapping one through the other is precisely
    /// where a probe would silently miss and report a structural zero hit rate.
    ///
    /// Costs one full-frame `memcmp` (~600 us at 1080p), so the caller audits a sampled subset of
    /// frames. Off unless `INFINIGPU_PRESENT_VERIFY=1`.
    /// **THE PRESENT, SOURCED FROM VRAM.** Copy `rect` of the resident colour surface for `target`
    /// into `dst` (the full tightly-packed BGRA surface, `width*height*4`) and return its write
    /// sequence. `None` ⇒ nothing usable; the caller must read guest RAM.
    ///
    /// This is the change the whole redesign is for. The present used to DMA the scanout out of guest
    /// RAM and swizzle it on the CPU — measured at 644 µs + 2717 µs for a full frame at 1080p, both on
    /// the vfio-user callback thread with the guest vCPU parked. Those bytes were already in VRAM: the
    /// frame was rendered there and the same submit wrote it out to guest RAM. Reading them back is a
    /// round trip the design does not need.
    ///
    /// **`rect` is not a detail — copying the whole frame regardless would be a REGRESSION.** Most
    /// presents on a live desktop carry a small damage rect (a cursor, a clock digit), and the path
    /// this replaces only touches those rows. A full-frame VRAM copy for an 8x16 rect loses to a
    /// 512-byte guest read, and the counters would still say the fast path fired. So the copy scales
    /// with the damage, exactly like the path it replaces.
    ///
    /// Refuses rather than guesses, on three counts:
    ///   * no resident surface for this target and geometry;
    ///   * a colour format that is not BGRA8 — the encoder ingests BGRA, and taking an RGBA image
    ///     would reintroduce exactly the per-pixel swizzle this exists to remove;
    ///   * a failed capture. Every refusal degrades to the historical path, never to a wrong frame.
    ///
    /// ALPHA is deliberately not forced to 255 the way `swizzle_row_to_bgra` does. That fill exists
    /// for fbcon's XRGB8888, whose X byte is undefined; a rendered surface has real alpha, and the
    /// encoder converts BGRA->YUV420 and drops the channel either way (verified: the same ramp encoded
    /// at alpha 0 and alpha 255 produces byte-identical h264).
    ///
    /// The returned sequence is [`SizedScratch::image_write_seq`]: compare it against the one from the
    /// last present and you know whether the frame changed, without touching a pixel.
    ///
    /// The caller must have sampled residency BEFORE invalidating it (see [`Self::scanout_resident`]).
    pub fn capture_scanout_rect(
        &self,
        target: u64,
        width: u32,
        height: u32,
        rect: (u32, u32, u32, u32),
        dst: &mut [u8],
    ) -> Option<u64> {
        let (rx, ry, rw, rh) = rect;
        let surface_bytes = (width as usize) * (height as usize) * 4;
        if !self.scratch_enabled
            || target == 0
            || dst.len() < surface_bytes
            || rw == 0
            || rh == 0
            || rx.checked_add(rw)? > width
            || ry.checked_add(rh)? > height
        {
            return None;
        }
        let cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        // NOTE the absence of a `color_valid` check, and it is deliberate. The present opens with
        // `invalidate_elision`, which clears that flag on every scratch, so by the time this runs it is
        // false no matter what was true - the same trap that made the audit report a structural zero.
        // The caller's `scanout_resident` snapshot, taken before that invalidation, is the gate.
        let (_, ss) = cache.iter().find(|(k, ss)| {
            k.0 == target
                && k.1 == width
                && k.2 == height
                && ss.samples == 1
                && matches!(k.3, f if f == vk::Format::B8G8R8A8_UNORM.as_raw()
                    || f == vk::Format::B8G8R8A8_SRGB.as_raw())
        })?;
        let seq = ss.image_write_seq;
        let row = (rw as usize) * 4;
        let src = self.image_capture(ss, rect, (row * rh as usize) as u64)?;
        for r in 0..rh as usize {
            let d = ((ry as usize + r) * width as usize + rx as usize) * 4;
            // SAFETY: the capture buffer holds `rh` tightly-packed rows of `row` bytes, filled by a
            // fence-waited copy and invalidated if not coherent; `dst` covers the whole surface and
            // the rect was bounds-checked against it above.
            dst[d..d + row]
                .copy_from_slice(unsafe { std::slice::from_raw_parts((src + r * row) as *const u8, row) });
        }
        Some(seq)
    }

    /// Copy the resident colour IMAGE out into the audit buffer and return its mapped pointer, valid
    /// for `bytes` until the next call.
    ///
    /// **This is what makes the freshness half of the present audit measurable at all.** The audit
    /// compares against `SizedScratch::readback`, but on the zero-copy path the GPU writes the guest's
    /// imported pages straight from the image and that staging buffer is never filled — so it holds an
    /// older frame and comparing it reports a divergence that is an artefact of the probe. The pixels
    /// the resident-encode design would actually read live in the image, so the audit has to read them
    /// there.
    ///
    /// Safe to submit here: there is one submit thread per device process and it is the same thread
    /// that runs the present, whose frame fence was already waited — nothing is in flight. The image
    /// is left in `TRANSFER_SRC_OPTIMAL` by the render pass's final layout, so the copy needs no
    /// transition; issuing one would be a write to an image another submit may be reading.
    ///
    /// Costs a full-frame device→host copy, so it is only ever reached on a sampled audit.
    fn image_capture(
        &self,
        ss: &SizedScratch,
        rect: (u32, u32, u32, u32),
        bytes: u64,
    ) -> Option<usize> {
        let dev = &self.device;
        let mut kit = self.audit_kit.lock().unwrap_or_else(|e| e.into_inner());
        // Drop a kit that is too small for this surface; the next block rebuilds it at the new size.
        if kit.as_ref().is_some_and(|k| k.size < bytes) {
            if let Some(k) = kit.take() {
                unsafe { self.destroy_audit_kit(&k) };
            }
        }
        if kit.is_none() {
            *kit = unsafe { self.build_audit_kit(bytes) };
        }
        let k = kit.as_ref()?;
        unsafe {
            dev.reset_fences(&[k.fence]).ok()?;
            dev.reset_command_pool(k.pool, vk::CommandPoolResetFlags::empty()).ok()?;
            dev.begin_command_buffer(
                k.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .ok()?;
            let (rx, ry, rw, rh) = rect;
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_offset(vk::Offset3D { x: rx as i32, y: ry as i32, z: 0 })
                .image_extent(vk::Extent3D { width: rw, height: rh, depth: 1 });
            dev.cmd_copy_image_to_buffer(
                k.cmd,
                ss.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                k.buf,
                &[region],
            );
            dev.end_command_buffer(k.cmd).ok()?;
            let cmds = [k.cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            dev.queue_submit(self.queue, &[submit], k.fence).ok()?;
            dev.wait_for_fences(&[k.fence], true, 1_000_000_000).ok()?;
            // HOST_CACHED without HOST_COHERENT: the GPU's writes are not in this CPU's cache yet.
            if !k.coherent {
                let range = [vk::MappedMemoryRange::default()
                    .memory(k.mem)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                dev.invalidate_mapped_memory_ranges(&range).ok()?;
            }
        }
        Some(k.ptr)
    }

    /// # Safety
    /// Every handle must belong to this device and have no work in flight.
    unsafe fn destroy_audit_kit(&self, k: &AuditKit) {
        let dev = &self.device;
        unsafe {
            dev.destroy_fence(k.fence, None);
            dev.destroy_command_pool(k.pool, None); // frees its command buffers
            dev.unmap_memory(k.mem);
            dev.destroy_buffer(k.buf, None);
            dev.free_memory(k.mem, None);
        }
    }

    /// # Safety
    /// The returned handles are owned by the caller and must be destroyed with
    /// [`Self::destroy_audit_kit`]. `None` on any failure, with everything built so far released.
    unsafe fn build_audit_kit(&self, bytes: u64) -> Option<AuditKit> {
        let dev = &self.device;
        unsafe {
            let pool = dev
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family),
                    None,
                )
                .ok()?;
            let fail = |e: &str| {
                log::warn!("present audit: {e} — freshness will not be measured");
                dev.destroy_command_pool(pool, None);
                None::<AuditKit>
            };
            let Ok(cmds) = dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            ) else {
                return fail("cannot allocate the audit command buffer");
            };
            let Ok(fence) = dev.create_fence(&vk::FenceCreateInfo::default(), None) else {
                return fail("cannot create the audit fence");
            };
            let Ok(buf) = dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(bytes)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            ) else {
                dev.destroy_fence(fence, None);
                return fail("cannot create the audit buffer");
            };
            let req = dev.get_buffer_memory_requirements(buf);
            // **HOST_CACHED, via the same picker the scratch readback uses.** A plain
            // HOST_VISIBLE|HOST_COHERENT mapping is write-combined on this driver: the GPU writes it
            // fine and the CPU READS it about ten times slower, which for a full 1080p frame is the
            // difference between ~1 ms and the 63 ms this capture actually cost per present when it
            // asked for coherent. The whole point is to be cheaper than the guest-RAM read it
            // replaces, so the memory type is not a detail.
            let picked = self.find_readback_mem(req.memory_type_bits).ok().and_then(|(t, coh)| {
                dev.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(t),
                    None,
                )
                .ok()
                .map(|m| (m, coh))
            });
            let Some((mem, coherent)) = picked else {
                dev.destroy_buffer(buf, None);
                dev.destroy_fence(fence, None);
                return fail("no host-visible memory for the capture buffer");
            };
            let ptr = dev
                .bind_buffer_memory(buf, mem, 0)
                .ok()
                .and_then(|()| dev.map_memory(mem, 0, bytes, vk::MemoryMapFlags::empty()).ok());
            let Some(ptr) = ptr else {
                dev.destroy_buffer(buf, None);
                dev.free_memory(mem, None);
                dev.destroy_fence(fence, None);
                return fail("cannot map the audit buffer");
            };
            Some(AuditKit { pool, cmd: cmds[0], fence, buf, mem, ptr: ptr as usize, size: bytes, coherent })
        }
    }

    /// Every resident colour surface as `(target, width, height, vk::Format raw, samples)`.
    ///
    /// Exists to answer ONE question, and it is the question that decides whether sourcing the present
    /// from VRAM is worth anything: when a present's scanout address matches no surface, is the host
    /// holding nothing, or is it holding the frame under a DIFFERENT address? Those have opposite
    /// fixes, and "the lookup missed" cannot tell them apart. Diagnostic only — rate-limit the caller.
    pub fn resident_scanout_keys(&self) -> Vec<(u64, u32, u32, i32, u32)> {
        let cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.iter().map(|(k, ss)| (k.0, k.1, k.2, k.3, ss.samples)).collect()
    }

    /// Is there a single-sample resident colour surface for `target` at this size RIGHT NOW?
    ///
    /// Exists so the present path can sample residency **before** it invalidates it. `present_scanout_`
    /// `damaged` opens by calling `invalidate_elision` → [`Self::forget_resident_targets`], which clears
    /// `color_valid` on every scratch; the audit runs after the frame is on its way, by which point the
    /// answer is `false` on every frame no matter what was true. That is a structural zero, not a
    /// measurement, and the whole GPU-direct plan is gated on this number being real.
    ///
    /// Looked up format-agnostically, like [`Self::verify_scanout`], and for the same reason: the
    /// present carries a `wire::format` while the scratch is keyed on a `tex_format`-derived
    /// `vk::Format`, and mapping one through the other is where a probe silently misses.
    pub fn scanout_resident(&self, target: u64, width: u32, height: u32) -> bool {
        if !self.scratch_enabled || target == 0 {
            return false;
        }
        let cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache
            .iter()
            .any(|(k, ss)| k.0 == target && k.1 == width && k.2 == height && ss.samples == 1 && ss.color_valid)
    }

    /// `resident_before` is what [`Self::scanout_resident`] reported before this present invalidated
    /// anything. The live `color_valid` is still consulted, so a caller that has not invalidated can
    /// pass `false` and get the unchanged behaviour.
    ///
    /// # Safety
    /// `guest` must point at `width * height * 4` readable bytes for the duration of the call. It is
    /// dereferenced to compare the guest's scanout against the host's — the whole purpose of the probe
    /// — so the marker belongs on the signature. It was a safe `pub fn` that dereferenced a
    /// caller-supplied pointer, which the device server's own wrapper already declared `unsafe`; only
    /// this end of the pair said otherwise.
    pub unsafe fn verify_scanout(
        &self,
        target: u64,
        width: u32,
        height: u32,
        guest: *const u8,
        resident_before: bool,
    ) -> VerifyReport {
        let mut r = VerifyReport { hit: false, ..Default::default() };
        if target == 0 || guest.is_null() {
            return r;
        }
        let bytes = width as usize * height as usize * 4;
        let cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        let Some((sk, ss)) = cache
            .iter()
            .find(|(k, ss)| k.0 == target && k.1 == width && k.2 == height && ss.samples == 1)
        else {
            return r;
        };
        r.hit = true;
        r.format = sk.3;
        r.samples = ss.samples;
        // The surface is matched format-agnostically on purpose — that is what keeps the probe from
        // reporting a structural zero when the present's `wire::format` and the scratch's
        // `tex_format` disagree. But `bytes` is the caller's `w*h*4` guest buffer, and the readback
        // this is about to dereference is sized in the SURFACE's format. For a non-4-byte surface
        // those differ, and reading `bytes` from a buffer holding fewer is out of bounds. Report the
        // mismatch instead of comparing: an audit that faults is worse than one that abstains.
        if format_bpp(vk::Format::from_raw(sk.3)) != 4 {
            return r;
        }
        if ss.rb_ptr == 0 || !(ss.color_valid || resident_before) {
            return r;
        }
        r.color_valid = true;
        // The readback buffer only describes the last frame if the last frame went THROUGH it. A
        // zero-copy present writes the guest's pages directly and leaves an older frame here, so
        // comparing IT would report a divergence that is an artefact of this probe. That is the path
        // the compositor actually takes, so bailing here left the freshness question permanently
        // unanswered. Take the pixels from the IMAGE instead — which is where the resident-encode
        // design would read them from anyway, so this measures the thing that matters.
        let host_ptr = if ss.rb_fresh {
            if !ss.rb_coherent {
                let range = [vk::MappedMemoryRange::default()
                    .memory(ss.rb_mem)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                // A failed invalidate means the comparison below would read stale CPU cache lines and
                // report a divergence that is an artefact of this probe, not of the pipeline. Say so
                // rather than produce a number that looks like evidence.
                if unsafe { self.device.invalidate_mapped_memory_ranges(&range) }.is_err() {
                    r.invalidate_failed = true;
                    return r;
                }
            }
            ss.rb_ptr
        } else {
            r.readback_bypassed = true;
            match self.image_capture(ss, (0, 0, width, height), bytes as u64) {
                Some(p) => {
                    r.image_read = true;
                    p
                }
                // Best-effort: a failed capture means NO measurement, never a wrong one.
                None => return r,
            }
        };
        // SAFETY: `host_ptr` maps at least `bytes` — either `rb_ptr` (the scratch was built for this
        // exact surface) or the audit buffer (sized for `bytes` and just filled by a fence-waited
        // copy) — and the caller bounds-checked `guest` for the same length against one guest mapping.
        let host = unsafe { std::slice::from_raw_parts(host_ptr as *const u8, bytes) };
        let gst = unsafe { std::slice::from_raw_parts(guest, bytes) };
        let mut diff = 0usize;
        let mut first = usize::MAX;
        for i in 0..bytes {
            if host[i] != gst[i] {
                diff += 1;
                if first == usize::MAX {
                    first = i;
                }
            }
        }
        r.exact = diff == 0;
        r.diff_bytes = diff;
        r.first_off = if first == usize::MAX { 0 } else { first };
        r
    }

    /// Make room in the scratch cache for one more surface of `incoming` frame bytes, evicting the
    /// LEAST-RECENTLY-USED entries until both the count and the byte budget fit.
    ///
    /// LRU rather than the old drain-everything: PASS RESIDENCY makes an entry a live render target
    /// mid-pass, and a compositor frame cycles through several, so dropping them all on every overflow
    /// would break residency for every target at once. Eviction is always safe — it costs the evicted
    /// target a preload on its next LOAD segment, never a wrong frame.
    fn make_room_for_scratch(&self, cache: &mut HashMap<ScratchKey, SizedScratch>, incoming: u64) {
        // ~3x the frame: colour image + readback buffer + a possible depth attachment.
        let cost = |sz: u64| sz.saturating_mul(3);
        loop {
            let bytes: u64 = cache.values().map(|ss| cost(ss.size)).sum();
            if cache.len() < MAX_RESIDENT_SCRATCH
                && bytes.saturating_add(cost(incoming)) <= MAX_RESIDENT_BYTES
            {
                return;
            }
            let Some(victim) = cache.iter().min_by_key(|(_, ss)| ss.last_used).map(|(k, _)| *k)
            else {
                return; // empty and still over budget: a single surface larger than the cap — keep it
            };
            match cache.remove(&victim) {
                Some(ss) => unsafe { ss.destroy(&self.device) },
                None => return,
            }
        }
    }

    /// PASS RESIDENCY eviction: mark every resident surface stale, so the next LOAD segment re-seeds
    /// from guest RAM instead of trusting a host image. The scratch objects themselves are kept (they
    /// are pure allocations) — only the claim that their pixels still mean something is dropped.
    ///
    /// The device calls this on exactly the hooks that already invalidate its frame-elision cache (a
    /// 2D present, a resource flush, a clear-present — anything that writes a guest scanout behind the
    /// forwarded path's back) plus on DMA remap/unmap and device reset, where a guest address stops
    /// meaning what it did. Cheap and fail-safe: the worst case is one extra preload.
    pub fn forget_resident_targets(&self) {
        let mut cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        for ss in cache.values_mut() {
            ss.color_valid = false;
        }
    }

    /// DEPTH RESIDENCY eviction (ABI 0.21): drop every claim that a resident DEPTH image still belongs
    /// to the guest target it is filed under, so the next depth-LOADing submit clears instead.
    ///
    /// Deliberately SEPARATE from [`Self::forget_resident_targets`], which is about colour. The two
    /// invalidate for different reasons and on different hooks:
    ///
    ///   * Colour is a mirror of guest RAM, so ANY foreign write to that RAM (a 2D present, a resource
    ///     flush, a clear-present) makes the host copy an untruthful starting point.
    ///   * Depth lives ONLY here — the guest allocates no depth storage and nothing it does to the
    ///     colour buffer can change it. What breaks depth is the guest ADDRESS ceasing to mean the same
    ///     surface: a DMA remap/unmap or a device reset, after which the same key could name a
    ///     different render target and inherit a foreign depth buffer.
    ///
    /// Folding depth into the colour hook would clear depth on every 2D present, which on a composited
    /// desktop is every frame — and that is exactly the per-pass clearing ABI 0.21 exists to stop.
    pub fn forget_resident_depth(&self) {
        let mut cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        for ss in cache.values_mut() {
            ss.depth_valid = false;
        }
    }

    /// Fix B: allocation-free forwarded render — reuses the persistent [`SizedScratch`] for
    /// `(width,height)` (built once, then only the command buffer is re-recorded). Requires the
    /// pipeline cache (guaranteed: `scratch_enabled` implies `cache_enabled`), so `pipeline_for`
    /// takes the cached path and never registers into the throwaway guard.
    ///
    /// `load` (item-6 gate 6) selects the render pass's load ops. [`PassLoad::Preload`] bytes are
    /// staged into the scratch's persistent readback mapping before recording — that same buffer is
    /// the copy source that seeds the colour image, and the copy destination for the finished frame.
    /// [`PassLoad::Resident`] (PASS RESIDENCY) stages nothing at all: the colour image ALREADY holds
    /// the earlier segments of this guest render pass, and the depth image with it.
    ///
    /// `write_back == false` marks a mid-pass segment: the result stays in the resident image, so the
    /// image→buffer readback, the cache invalidate and `present` are all skipped. One guest render
    /// pass ⇒ one write-back, instead of one per state change.
    #[allow(clippy::too_many_arguments)]
    fn render_forwarded_cached_present<F: FnOnce(&[u8]) -> bool>(
        &self,
        width: u32,
        height: u32,
        bg: [f32; 4],
        load: PassLoad<'_>,
        color_tag: u32,
        // ABI 0.25 rasterization sample count as it arrived on the wire (1/2/4).
        samples: u32,
        target: u64,
        write_back: bool,
        // The caller's mapping of the guest scanout, when the frame may be written straight into it.
        guest_dst: Option<(usize, usize)>,
        draw: &ForwardedDraw,
        present: F,
    ) -> R<PresentStats> {
        // Render in the guest's OWN 4-byte channel order. `color_tag` is the wire tex_format tag of
        // the render target (0 = RGBA8, 14/15 = BGRA8); rendering a BGRA8 target as RGBA8 swaps R and
        // B in every pixel the guest then scans out — the desktop came up with Ubuntu orange as blue.
        let color_format: vk::Format = map_tex_format(color_tag);
        let dev = &self.device;
        let bd = self.breakdown.as_ref();
        let t0 = bd.map(|_| Instant::now());
        let mut throwaway = RenderScratch::new(dev);
        // Reflect the draw's descriptor signature ONCE per submit and share it between the pipeline
        // layout and the descriptor-set build below — the two MUST agree on the layout.
        let sig = self.desc_sig_for(draw);
        // PASS RESIDENCY: `target` leads the scratch key. See [`ScratchKey`] — in short, sharing one
        // scratch between two same-size targets was safe only while EVERY submit fully re-seeded the
        // colour image, and `PassLoad::Resident` is precisely the submit that does not. Keying by the
        // guest target address makes two live targets un-aliasable, and `first_in_pass` (which always
        // re-seeds) covers a recycled address. Depth is NOT in the key — it is per-draw state that
        // flips inside one pass — so the surface carries whichever attachment set each segment needs.
        let (with_depth, _) = depth_key_of(draw);
        // ABI 0.25: resolve the count ONCE, here, and use it for the key, the render pass, the
        // pipeline and the framebuffer — see `effective_samples` for why a preload pins it to 1x.
        //
        // A CONTINUING segment must inherit the count its pass already established rather than
        // recompute it from the wire: `effective_samples` pins a preloading FIRST segment to 1x, so a
        // pass that began with a preload lives at 1x for its whole life even though every later
        // segment's payload still says N. Recomputing here keyed the continuation to a different
        // surface than the one holding the earlier segments' pixels. See `resident_samples`.
        let samples = {
            let want = effective_samples(samples, matches!(load, PassLoad::Preload(_) | PassLoad::GuestPages { .. }));
            if load == PassLoad::Resident {
                let cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
                resident_samples(&cache, target, width, height, color_format).unwrap_or(want)
            } else {
                want
            }
        };
        let sk = scratch_key(target, width, height, color_format, samples);
        // Does this submit want the depth attachment PRESERVED rather than cleared?
        //   * `PassLoad::Resident` — a continuing segment of the same guest render pass (ABI 0.18):
        //     wiping depth mid-pass would break a pass that depth-tests across its own segments.
        //   * `DepthState::load` — the guest's own `pDepthAttachment->loadOp` (ABI 0.21), which is what
        //     carries depth ACROSS a pass boundary. Cogl puts every depth-state change in its own
        //     render pass, so without this each pass was "first" and cleared, and no depth comparison
        //     between two Cogl draws could ever succeed.
        let depth_wants_load =
            load == PassLoad::Resident || draw.geometry.as_ref().and_then(|g| g.depth).is_some_and(|d| d.load);
        // …and may it? Only over a depth image this host still holds. `depth_valid` is the honest
        // answer (it is false for a freshly built scratch, an evicted one, and one whose target was
        // invalidated), and LOADing an undefined depth image would be worse than the clear it replaces.
        // The variant has to be resolved before the surface is locked (`pipeline_for` takes the object
        // cache). Peek under a short-lived lock, then re-verify under the real one below.
        let depth_load = depth_wants_load && with_depth && {
            let cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.get(&sk).is_some_and(|ss| ss.depth_valid)
        };
        let (render_pass, pipeline, layout) = self.pipeline_for(
            &mut throwaway,
            draw,
            color_format,
            samples,
            sig.as_ref(),
            load.color_loads(),
            depth_load,
        )?;
        let tick = self.scratch_tick.fetch_add(1, Ordering::Relaxed);

        let mut cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        if !cache.contains_key(&sk) {
            // In the ATTACHMENT's format — the eviction budget is a VRAM figure, and an fp16 target
            // costs twice what the same extent costs in RGBA8. Charged at 4 it under-counts, and the
            // LRU then keeps roughly twice the budget resident.
            // (A format with no texel size charges 0 here and then fails to build on the next line.)
            let cost = width as u64 * height as u64 * format_bpp(color_format) as u64;
            self.make_room_for_scratch(&mut cache, cost);
            let ss = self.build_sized_scratch(width, height, color_format, samples)?;
            cache.insert(sk, ss);
        }
        let ss = cache.get_mut(&sk).expect("just inserted above");
        ss.last_used = tick;
        // PASS RESIDENCY guard. The caller only asks for `Resident` after `pass_resident` agreed, and
        // both use `scratch_key`, so this can fire only if a concurrent submit on another context
        // evicted or invalidated the surface in between (likewise for the depth peek above). Refuse
        // rather than LOAD an undefined image: the device logs it, retires the fence, and the guest
        // re-renders. It cannot silently degrade to a clear — that would drop every earlier segment of
        // the pass onto the floor.
        if (load == PassLoad::Resident && !ss.color_valid) || (depth_load && !ss.depth_valid) {
            return Err(format!(
                "pass-residency: target {target:#x} {width}x{height} lost its resident surface \
                 between the probe and the render — segment dropped"
            )
            .into());
        }
        // Attach whatever this draw's attachment set needs (the depth image on a target that has only
        // ever been 2D so far, and either framebuffer on first use). Both framebuffers bind the SAME
        // colour view, so this never disturbs resident pixels.
        // ABI 0.32 MRT: build (or rebuild) the extra colour attachments BEFORE the framebuffer, since
        // the framebuffer names their views and `ensure_extras` drops both cached framebuffers when
        // the attachment set changes. A single-target pass finds an empty set on both sides and does
        // nothing here at all.
        self.ensure_extras(ss, draw.extra_targets, width, height)?;
        let framebuffer = self.ensure_framebuffer(ss, render_pass, with_depth, width, height)?;
        // A render that touches the image invalidates the residency claim until it succeeds: any early
        // return below leaves the image mid-transition, and a later LOAD must not trust it. Depth is
        // tracked separately because a depth-LESS segment never references the depth image, so its
        // contents survive that segment untouched (`prev_depth_valid` is restored on success).
        let prev_depth_valid = ss.depth_valid;
        ss.color_valid = false;
        ss.depth_valid = false;
        // Item-6 gate 6: stage the LOAD segment's starting pixels into the readback mapping, which
        // `record_forwarded_frame` then copies into the color image in front of the pass. Fail closed
        // on a length mismatch — a short copy would seed garbage rows into the frame the guest keeps,
        // which is far worse than an error the caller can log and skip on.
        let t_preload = bd.map(|_| Instant::now());
        if let PassLoad::Preload(px) = load {
            if px.len() != ss.size as usize {
                return Err(format!(
                    "preload is {} B but the {width}x{height} scratch readback is {} B",
                    px.len(),
                    ss.size
                )
                .into());
            }
            // SAFETY: `rb_ptr` is the persistent mapping of `rb_mem`, valid for `ss.size` bytes as
            // long as `ss` lives (the scratch-cache mutex is held here), and the previous frame's
            // fence was waited before it returned ⇒ no GPU access is in flight on this buffer.
            unsafe { std::ptr::copy_nonoverlapping(px.as_ptr(), ss.rb_ptr as *mut u8, px.len()) };
            // The mirror of the invalidate below: HOST_CACHED readback memory is not coherent, so
            // these host writes must be flushed before the GPU reads them as the copy source.
            if !ss.rb_coherent {
                unsafe {
                    dev.flush_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                        .memory(ss.rb_mem)
                        .offset(0)
                        .size(vk::WHOLE_SIZE)])?;
                }
            }
        }
        let t_setup = bd.map(|_| Instant::now());

        // Fix F: evict the texture cache HERE (frame start) if it hit a cap — sound only before this
        // frame references any texture (the previous frame's fence is already waited, and this frame's
        // descriptor set is not yet built). Never evict mid-fetch (a multi-texture set would dangle).
        // The geometry cache is trimmed on the same rule and for the same reason (see
        // `trim_geom_cache`: it used to evict inline, which segment batching made unsound).
        if self.resource_cache_enabled {
            self.trim_tex_cache();
            self.trim_geom_cache();
        }
        // Same frame-start rule, same reason: recycle the descriptor pools and the UBO/SSBO arena
        // now, while the previous fence is waited and this frame has recorded nothing.
        self.begin_frame_pools();
        // Submit-scoped: dropped with this call, so a hash can never describe bytes the guest has
        // since mutated (see `HashMemo`).
        let mut memo = HashMemo::default();
        // Phase-2b/2c: upload the mesh + texture (if any) for this submit. Fix F: a cache-resident mesh
        // (and its textures) is uploaded once and reused — the cache owns it, so it is NOT freed after
        // the fence; only a legacy (cache-off) per-frame mesh is. A failure here is a clean early
        // return (the scratch is untouched; each upload frees its own partials).
        let geom_owned = !self.resource_cache_enabled;
        let geom_gpu = match draw.geometry.as_ref() {
            // ABI 0.23: an instance-only mesh has no per-vertex bytes at all but still needs an
            // upload — its whole geometry is in the instance stream.
            Some(g)
                if (g.vertex_stride != 0 && !g.vertex_data.is_empty())
                    || (g.instance_stride != 0 && !g.instance_data.is_empty()) =>
            {
                Some(if self.resource_cache_enabled {
                    self.get_or_upload_geometry(g, &mut memo)?
                } else {
                    self.upload_geometry(g)?
                })
            }
            _ => None,
        };
        // Phase-2c: build descriptor set 0 (a UBO and/or a texture, composed into one set) for this
        // submit. A failure frees the already-uploaded mesh before bailing (no leak).
        let descs = match sig.as_ref() {
            Some(sig) => {
                let g = draw.geometry.as_ref().expect("desc_sig_of ⇒ geometry present");
                let built = self.desc_set_layouts(sig).and_then(|sl| {
                    self.build_frame_descriptors(
                        g.uniforms,
                        g.storage.as_ref(),
                        g.textures,
                        sig,
                        &sl,
                        &mut memo,
                    )
                });
                match built {
                    Ok(d) => Some(d),
                    Err(e) => {
                        if let (Some(gg), true) = (geom_gpu, geom_owned) {
                            unsafe { gg.destroy(dev) };
                        }
                        return Err(e);
                    }
                }
            }
            None => None,
        };

        let t_res = bd.map(|_| Instant::now());

        // ZERO-COPY PRESENT: if the guest's own scanout pages import, the image→buffer readback at the
        // end of this command buffer lands IN THEM and the present memcpy below never runs. Resolved
        // before recording because it decides what `record_forwarded_frame` writes to, and only when
        // this submit actually closes the pass — a mid-pass segment writes nothing back at all.
        let wb = (write_back)
            .then(|| {
                let need = (width as u64) * (height as u64) * format_bpp(ss.format) as u64;
                guest_dst.and_then(|(a, l)| self.import_scanout(a, l, ss.format, need))
            })
            .flatten();

        // Single submit thread per device process + fence-wait before return ⇒ no frame N+1 vs. N
        // hazard on the reused objects; reset the pool + fence and re-record for this frame. The
        // record/submit/wait steps are fallible (device-lost / OOM); on any failure the per-submit
        // mesh + descriptors (their own VkBuffer/VkDeviceMemory/pool/image) must be freed before we
        // bail — they have no Drop impl (manual `destroy`), so an early `?` return would otherwise leak
        // them on the long-lived tenant-shared device. Fold the fallible steps into one result so a
        // single cleanup arm covers all three exits.
        let mut t_record = None;
        let mut t_submit = None;
        let submit_result: R<()> = (|| {
            // ABI 0.32 MRT: fill each LOADing extra's staging buffer from its guest pages before the
            // command buffer is recorded, exactly as attachment 0's preload is staged above. A
            // CONTINUING segment stages nothing — its extras keep the images the earlier segments of
            // this pass rendered.
            //
            // SAFETY: every `guest_pixels` was range-checked by the device's `res_id` resolve earlier
            // in THIS submit, and the device holds `&mut self` across the whole submit, so nothing
            // can unmap the region while this runs.
            if !draw.extra_targets.is_empty() && !matches!(load, PassLoad::Resident) {
                unsafe { self.stage_extra_seeds(ss, draw)? };
            }
            self.record_forwarded_frame(
                ss,
                render_pass,
                framebuffer,
                with_depth,
                pipeline,
                layout,
                width,
                height,
                bg,
                load,
                write_back,
                draw,
                geom_gpu.as_ref(),
                descs.as_ref(),
                wb.map_or(ss.readback, |(b, _)| b),
                wb.map_or(0, |(_, o)| o),
            )?;
            t_record = bd.map(|_| Instant::now());
            unsafe {
                dev.reset_fences(&[ss.fence])?;
                // The batch's texture uploads ride the SAME submission, ahead of the frame — one
                // round trip for the whole batch instead of one per segment that touched a texture.
                let up = self.take_upload_cmd();
                let cmds: Vec<vk::CommandBuffer> =
                    up.into_iter().chain(std::iter::once(ss.cmd)).collect();
                let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
                dev.queue_submit(self.queue, &submit, ss.fence)?;
            }
            t_submit = bd.map(|_| Instant::now());
            self.wait_fence(ss.fence)?;
            self.retire_upload_staging();
            Ok(())
        })();
        // Whether the submit succeeded or failed, the fence is no longer pending on our objects (on
        // success it is signaled; on failure the submit never referenced them or the wait returned) ⇒
        // free the per-submit mesh + descriptors exactly once, then propagate any error. Fix F: a
        // cache-resident mesh is NOT freed here — the cache owns it and reuses it next frame.
        if let (Some(gg), true) = (geom_gpu, geom_owned) {
            unsafe { gg.destroy(dev) };
        }
        if let Some(d) = descs {
            unsafe { d.destroy(dev) };
        }
        if submit_result.is_err() {
            // See `poison_all_tex_stamps`: the stamps describe copies this submit was going to run.
            self.poison_all_tex_stamps();
            self.retire_upload_staging();
        }
        submit_result?;
        // The pass completed: the colour image holds this segment's result in TRANSFER_SRC_OPTIMAL
        // (and, on a depth scratch, depth in DEPTH_STENCIL_ATTACHMENT_OPTIMAL). From here a LATER
        // segment of the same guest render pass may LOAD it in place — that claim is what
        // `pass_resident` reports and what makes the whole optimization legal. Only addressable
        // targets can be found again, so an anonymous scratch never advertises residency.
        ss.color_valid = target != 0;
        ss.image_write_seq = ss.image_write_seq.wrapping_add(1);
        // Depth: this pass wrote it if it had one; otherwise the image was not referenced at all and
        // whatever an earlier depth segment of this pass left there is still intact.
        ss.depth_valid = with_depth || prev_depth_valid;
        let t_gpu = bd.map(|_| Instant::now());
        // One accounting tail for all three exits below (mid-pass, zero-copy present, copy present),
        // so a new exit cannot quietly stop reporting. `copy_end` is `None` where there was no copy.
        let fold = |present_ns: u64, copy_end: Option<Instant>| {
            if let Some(bd) = bd {
                let d = |a: Option<Instant>, b: Option<Instant>| {
                    a.zip(b).map(|(x, y)| (y - x).as_nanos() as u64).unwrap_or(0)
                };
                bd.setup_ns.fetch_add(d(t0, t_setup), Ordering::Relaxed);
                bd.preload_ns.fetch_add(d(t_preload, t_setup), Ordering::Relaxed);
                bd.record_ns.fetch_add(d(t_setup, t_record), Ordering::Relaxed);
                bd.resources_ns.fetch_add(d(t_setup, t_res), Ordering::Relaxed);
                // One segment ⇒ "all segments" IS segment 0.
                bd.res_all_ns.fetch_add(d(t_setup, t_res), Ordering::Relaxed);
                bd.gpu_ns.fetch_add(d(t_record, t_gpu), Ordering::Relaxed);
                bd.submit_ns.fetch_add(d(t_record, t_submit), Ordering::Relaxed);
                bd.fence_ns.fetch_add(d(t_submit, t_gpu), Ordering::Relaxed);
                bd.copy_ns.fetch_add(d(t_gpu, copy_end), Ordering::Relaxed);
                bd.present_ns.fetch_add(present_ns, Ordering::Relaxed);
                bd.hash_bytes.fetch_add(memo.walked_bytes, Ordering::Relaxed);
                bd.hash_ns.fetch_add(memo.walked_ns, Ordering::Relaxed);
                bd.hash_memo_hits.fetch_add(memo.hits, Ordering::Relaxed);
                bd.report(bd.count.fetch_add(1, Ordering::Relaxed), 1);
            }
        };
        // PASS RESIDENCY: a mid-pass segment stops here. Its pixels stay in the resident image for the
        // next segment to draw on, so there is no image→buffer readback to invalidate and nothing to
        // hand the guest yet — the whole second half of the hot path (a full-frame device readback +
        // a full-frame DMA write into guest RAM, ~8.3 MB each at 1080p) is simply not paid.
        if !write_back {
            fold(0, None);
            return Ok(PresentStats { present_us: 0, presented: true });
        }
        // ABI 0.32 MRT: the pass closed, so every extra colour attachment goes back into the guest
        // buffer it names. This runs BEFORE attachment 0's present for the same reason its
        // image→buffer copy was recorded first: when the guest sees the frame published, every
        // target of that frame is already in its memory.
        //
        // SAFETY: as at the seed — the mappings were range-checked this submit and the device holds
        // `&mut self` throughout, so none of them can have been unmapped.
        if !draw.extra_targets.is_empty() {
            unsafe { self.flush_extra_writebacks(ss, draw)? };
        }
        ss.rb_fresh = wb.is_none();
        // ZERO-COPY PRESENT: the GPU already wrote the frame into the guest's pages over PCIe (snooped
        // ⇒ cache-coherent on x86), so the guest CPU sees it now that the fence is signaled. Nothing
        // to invalidate (the import is HOST_COHERENT) and nothing to copy — `present` exists only to
        // move these bytes, so calling it would move them a second time, on top of themselves.
        if wb.is_some() {
            fold(0, None);
            return Ok(PresentStats { present_us: 0, presented: true });
        }
        // HOST_CACHED readback: invalidate so the GPU's writes are visible before the (cached, fast)
        // read — reading write-combined/uncached memory was ~72% of the hot path. Coherent memory
        // needs no invalidate. Reads straight from the persistent mapping (no per-frame map/unmap).
        if !ss.rb_coherent {
            unsafe {
                dev.invalidate_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                    .memory(ss.rb_mem)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)])?;
            }
        }
        // One copy, straight from the persistent readback mapping into the caller's target (the
        // guest scanout) — no intermediate Vec (finding #5: kill the second CPU copy + the
        // per-frame 256 KB heap alloc). Sound because the mapping lives as long as `ss`, and the
        // cache mutex is still held here.
        let slice =
            unsafe { std::slice::from_raw_parts(ss.rb_ptr as *const u8, ss.size as usize) };
        let tp = Instant::now();
        let presented = present(slice);
        let present_dur = tp.elapsed();
        let present_us = present_dur.as_micros() as u64;
        fold(present_dur.as_nanos() as u64, Some(Instant::now()));
        Ok(PresentStats { present_us, presented })
    }

    /// ABI 0.24 SEGMENT BATCHING — render N consecutive segments of ONE guest render pass into ONE
    /// command buffer, submitted once and fence-waited once.
    ///
    /// **What this removes, and what it does not.** ABI 0.18 residency already spared a mid-pass
    /// segment the guest-RAM read and the write-back; what remained per segment was the FIXED cost of
    /// being its own submission — a `vkQueueSubmit` plus a blocking fence wait (measured live at
    /// ~0.7 ms of a ~2.3 ms 1080p segment), on top of the guest-side ioctl + doorbell it also had to
    /// be. Batching collapses those to once per pass. It does NOT make a segment's own work cheaper:
    /// every segment still resolves its own pipeline, uploads its own geometry and builds its own
    /// descriptor sets, because those describe genuinely different state — that is what a segment IS.
    ///
    /// **The segments must be one residency window, in record order.** `load` is the FIRST segment's
    /// load (a clear, a guest-RAM preload, or a resident surface); every later one is
    /// [`PassLoad::Resident`] by construction — it draws onto what its predecessor left in this very
    /// image, inside this very command buffer. `write_back` applies to the LAST. Handing this two
    /// different passes' segments would put pass A's write-back and pass B's preload in one command
    /// buffer, and B would seed from guest RAM the host has not written A into yet; the guest ICD is
    /// what enforces that (it closes a batch at `last_in_pass`), and the host does not re-derive it.
    ///
    /// Falls back by returning `Err` — never by rendering something approximate — when it cannot do
    /// this exactly (no scratch cache, no segments). The caller then replays the segments one at a
    /// time through [`Self::render_forwarded_present`], which is what they would have been anyway.
    #[allow(clippy::too_many_arguments)]
    pub fn render_forwarded_batch_present<F: FnOnce(&[u8]) -> bool>(
        &self,
        width: u32,
        height: u32,
        load: PassLoad<'_>,
        color_tag: u32,
        // ABI 0.25 rasterization sample count for the whole batch. One value is correct by
        // construction: a batch is one guest render pass, and Vulkan requires every pipeline in a
        // render pass to match the render pass's sample count, so it cannot vary between segments.
        samples: u32,
        target: u64,
        write_back: bool,
        segs: &[BatchSegment<'_>],
        present: F,
    ) -> R<PresentStats> {
        self.render_forwarded_batch_present_into(
            width, height, load, color_tag, samples, target, write_back, None, segs, present,
        )
    }

    /// [`Self::render_forwarded_batch_present`] with the zero-copy present of
    /// [`Self::render_forwarded_present_into`] — see there for what `guest_dst` means, what it saves,
    /// and the safety contract it carries.
    #[allow(clippy::too_many_arguments)]
    pub fn render_forwarded_batch_present_into<F: FnOnce(&[u8]) -> bool>(
        &self,
        width: u32,
        height: u32,
        load: PassLoad<'_>,
        color_tag: u32,
        samples: u32,
        target: u64,
        write_back: bool,
        guest_dst: Option<(usize, usize)>,
        segs: &[BatchSegment<'_>],
        present: F,
    ) -> R<PresentStats> {
        if segs.is_empty() {
            return Err("render_forwarded_batch_present: empty batch".into());
        }
        // One segment IS the single-segment path; take it verbatim rather than re-implementing it, so
        // the overwhelmingly common case cannot drift from the code that has been validated on screen.
        if segs.len() == 1 {
            return self.render_forwarded_present_into(
                width, height, segs[0].bg, load, color_tag, samples, target, write_back, guest_dst,
                &segs[0].draw, present,
            );
        }
        if !self.scratch_enabled {
            // Without the cached scratch there is no persistent colour image for later segments to
            // draw onto, so a batch has no meaning here. Err ⇒ the caller sends them one at a time,
            // and that path fails loudly on a LOAD segment exactly as it does today.
            return Err(
                "render_forwarded_batch_present: segment batching requires the scratch cache (Fix B)"
                    .into(),
            );
        }
        let color_format: vk::Format = map_tex_format(color_tag);
        let dev = &self.device;
        let bd = self.breakdown.as_ref();
        let t0 = bd.map(|_| Instant::now());
        // Same pass-inherits-its-count rule as the cached path above — see `resident_samples`.
        let samples = {
            let want = effective_samples(samples, matches!(load, PassLoad::Preload(_) | PassLoad::GuestPages { .. }));
            if load == PassLoad::Resident {
                let cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
                resident_samples(&cache, target, width, height, color_format).unwrap_or(want)
            } else {
                want
            }
        };
        let sk = scratch_key(target, width, height, color_format, samples);

        // ---- plan every segment BEFORE touching the scratch ------------------------------------
        //
        // `depth_valid_now` tracks, segment by segment, whether the depth image will hold defined
        // contents by the time that segment's render pass begins — starting from what the cache holds
        // and turning true as soon as any segment in this batch attaches depth (whether it clears it
        // or loads it, it is defined afterwards). Deciding this up front is what lets every
        // `pipeline_for` call happen before the scratch-cache lock, which is the order the
        // single-segment path uses and the order the object cache expects.
        let mut depth_valid_now = {
            let cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.get(&sk).is_some_and(|ss| ss.depth_valid)
        };
        struct SegPlan {
            with_depth: bool,
            depth_load: bool,
        }
        let mut plans: Vec<SegPlan> = Vec::with_capacity(segs.len());
        for (i, s) in segs.iter().enumerate() {
            let seg_load = if i == 0 { load } else { PassLoad::Resident };
            let (with_depth, _) = depth_key_of(&s.draw);
            let depth_wants_load = seg_load == PassLoad::Resident
                || s.draw.geometry.as_ref().and_then(|g| g.depth).is_some_and(|d| d.load);
            let depth_load = depth_wants_load && with_depth && depth_valid_now;
            if with_depth {
                depth_valid_now = true;
            }
            plans.push(SegPlan { with_depth, depth_load });
        }

        // NOTHING may be freed between the first record and the fence. Both GPU-resource caches this
        // path touches are evict-ALL, so make room for the WHOLE batch up front, while no segment has
        // been recorded and the previous frame's fence is already waited. (Textures are trimmed a few
        // lines further down, right before the first `build_frame_descriptors` — same rule.)
        if self.resource_cache_enabled {
            self.trim_geom_cache();
        }
        self.reserve_pipeline_room(segs.len());

        // Reflect + resolve each segment's pipeline. `throwaways` exists only for the cache-off
        // pipeline path (which stores the per-submit modules in it); they must outlive the fence, so
        // they are kept in a Vec rather than dropped per segment.
        let mut throwaways: Vec<RenderScratch> = Vec::with_capacity(segs.len());
        let sigs: Vec<Option<DescriptorSig>> = segs.iter().map(|s| self.desc_sig_for(&s.draw)).collect();
        let mut pipes: Vec<(vk::RenderPass, vk::Pipeline, vk::PipelineLayout)> =
            Vec::with_capacity(segs.len());
        for (i, s) in segs.iter().enumerate() {
            throwaways.push(RenderScratch::new(dev));
            let tw = throwaways.last_mut().expect("just pushed");
            let seg_load = if i == 0 { load } else { PassLoad::Resident };
            pipes.push(self.pipeline_for(
                tw,
                &s.draw,
                color_format,
                // Every segment of a batch shares the pass's sample count — see the parameter note on
                // this function. Segments 1.. are `Resident`, which `effective_samples` already
                // permits at N samples (they LOAD the multisample image, not a resolved copy).
                samples,
                sigs[i].as_ref(),
                seg_load.color_loads(),
                plans[i].depth_load,
            )?);
        }

        let tick = self.scratch_tick.fetch_add(1, Ordering::Relaxed);
        let mut cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        if !cache.contains_key(&sk) {
            // In the ATTACHMENT's format — the eviction budget is a VRAM figure, and an fp16 target
            // costs twice what the same extent costs in RGBA8. Charged at 4 it under-counts, and the
            // LRU then keeps roughly twice the budget resident.
            // (A format with no texel size charges 0 here and then fails to build on the next line.)
            let cost = width as u64 * height as u64 * format_bpp(color_format) as u64;
            self.make_room_for_scratch(&mut cache, cost);
            let ss = self.build_sized_scratch(width, height, color_format, samples)?;
            cache.insert(sk, ss);
        }
        let ss = cache.get_mut(&sk).expect("just inserted above");
        ss.last_used = tick;
        // The residency guard applies to the FIRST segment only: it is the one whose starting pixels
        // come from outside this command buffer. Every later segment's starting pixels are its
        // predecessor's output, recorded a few commands earlier in the same buffer, so no cache flag
        // can speak to their validity and none is consulted.
        if (load == PassLoad::Resident && !ss.color_valid) || (plans[0].depth_load && !ss.depth_valid)
        {
            return Err(format!(
                "pass-residency: target {target:#x} {width}x{height} lost its resident surface \
                 between the probe and the render — batch of {} segments dropped",
                segs.len()
            )
            .into());
        }
        let prev_depth_valid = ss.depth_valid;
        ss.color_valid = false;
        ss.depth_valid = false;

        let t_preload = bd.map(|_| Instant::now());
        if let PassLoad::Preload(px) = load {
            if px.len() != ss.size as usize {
                return Err(format!(
                    "preload is {} B but the {width}x{height} scratch readback is {} B",
                    px.len(),
                    ss.size
                )
                .into());
            }
            // SAFETY: identical to the single-segment path — `rb_ptr` is the persistent mapping of
            // `rb_mem`, valid for `ss.size` bytes while the cache mutex is held, and the previous
            // frame's fence was waited before it returned ⇒ nothing is in flight on this buffer.
            unsafe { std::ptr::copy_nonoverlapping(px.as_ptr(), ss.rb_ptr as *mut u8, px.len()) };
            if !ss.rb_coherent {
                unsafe {
                    dev.flush_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                        .memory(ss.rb_mem)
                        .offset(0)
                        .size(vk::WHOLE_SIZE)])?;
                }
            }
        }
        let t_setup = bd.map(|_| Instant::now());

        // ONCE for the whole batch, and this placement is load-bearing: `trim_tex_cache` destroys
        // texture images, and it is only sound before the frame references any of them. Run per
        // segment it could free a texture an ALREADY-RECORDED segment of this same command buffer
        // still binds — a use-after-free the single-segment path is structurally immune to. The
        // geometry cache had exactly that bug (it evicted inline) and it cost a GPU MMU fault; see
        // `trim_geom_cache`.
        if self.resource_cache_enabled {
            self.trim_tex_cache();
        }
        // ONCE for the whole batch, for the same reason and under the same rule: resetting the
        // descriptor pools or rewinding the buffer arena between two segments would pull the
        // descriptors and uniform bytes out from under every segment already recorded into this
        // command buffer. Recycle here, then never again before the fence.
        self.begin_frame_pools();
        // Submit-scoped, dropped with this call — see `HashMemo`. This is where it earns its keep:
        // a batch re-sends the same textures and meshes across ~8 segments.
        let mut memo = HashMemo::default();

        // ---- resources + record, segment by segment, into ONE command buffer -------------------
        //
        // Every per-segment allocation (mesh when the geometry cache is off, descriptor pool + its
        // UBO/SSBO buffers always) must stay alive until the single fence, so they are collected and
        // freed together below — exactly the discipline the single-segment path applies to its one
        // segment, widened to N.
        let geom_owned = !self.resource_cache_enabled;
        let mut geoms: Vec<Option<GeometryGpu>> = Vec::with_capacity(segs.len());
        let mut descs: Vec<Option<FrameDescriptors>> = Vec::with_capacity(segs.len());
        let mut t_record = None;
        let mut t_submit = None;
        let mut t_res = None;
        // Summed over ALL segments (see below) rather than sampled on segment 0 like `t_res`.
        let mut res_all = std::time::Duration::ZERO;
        // ZERO-COPY PRESENT — see the single-segment path. A batch is one guest render pass, so the
        // batch closes the pass exactly when its last segment does, and there is one write-back to
        // route into the guest's own pages.
        let wb = (write_back)
            .then(|| {
                let need = (width as u64) * (height as u64) * format_bpp(ss.format) as u64;
                guest_dst.and_then(|(a, l)| self.import_scanout(a, l, ss.format, need))
            })
            .flatten();

        // One fallible block so a single cleanup arm covers every exit — a `?` here would leak the
        // pools/buffers already built (they have no Drop impl).
        let build_and_submit: R<()> = (|| {
            self.begin_frame_cmd(ss)?;
            for (i, s) in segs.iter().enumerate() {
                let t_seg = bd.map(|_| Instant::now());
                let g_gpu = match s.draw.geometry.as_ref() {
                    Some(g)
                        if (g.vertex_stride != 0 && !g.vertex_data.is_empty())
                            || (g.instance_stride != 0 && !g.instance_data.is_empty()) =>
                    {
                        Some(if self.resource_cache_enabled {
                            self.get_or_upload_geometry(g, &mut memo)?
                        } else {
                            self.upload_geometry(g)?
                        })
                    }
                    _ => None,
                };
                geoms.push(g_gpu);
                let t_geom = bd.map(|_| Instant::now());
                let d = match sigs[i].as_ref() {
                    Some(sig) => {
                        let g = s.draw.geometry.as_ref().expect("desc_sig_of ⇒ geometry present");
                        let sl = self.desc_set_layouts(sig)?;
                        Some(self.build_frame_descriptors(
                            g.uniforms,
                            g.storage.as_ref(),
                            g.textures,
                            sig,
                            &sl,
                            &mut memo,
                        )?)
                    }
                    None => None,
                };
                descs.push(d);
                // Split `res_all` into its mesh half and its descriptor half. The texture half is
                // timed inside `resolve_frame_textures` (it is nested in the descriptor phase) and
                // subtracted back out at report time.
                if let (Some(bd), Some(t0), Some(t1)) = (bd, t_seg, t_geom) {
                    bd.res_geom_ns.fetch_add(
                        t1.duration_since(t0).as_nanos() as u64,
                        Ordering::Relaxed,
                    );
                    bd.res_desc_ns.fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if i == 0 {
                    t_res = bd.map(|_| Instant::now());
                }
                // EVERY segment's resource cost, not just segment 0's — `resources` below is
                // seg-0-only and under-reports a batch by ~8×, which is exactly the number this
                // work is about. Kept as a separate counter so the historical row still compares.
                res_all += t_seg.map(|t| t.elapsed()).unwrap_or_default();
                let (render_pass, pipeline, layout) = pipes[i];
                // ABI 0.32 MRT, per segment. A batch's segments are independent forwarded submits
                // and may legitimately name different attachment sets, so the surfaces are matched
                // per segment — `ensure_extras` is a `==` on the shape and does nothing when the set
                // is unchanged, which is the steady state within one pass. It must run BEFORE
                // `ensure_framebuffer`, which names the views it may have just replaced.
                self.ensure_extras(ss, s.draw.extra_targets, width, height)?;
                let framebuffer =
                    self.ensure_framebuffer(ss, render_pass, plans[i].with_depth, width, height)?;
                let seg_load = if i == 0 { load } else { PassLoad::Resident };
                // Only the FIRST segment seeds from guest RAM. A later one keeps what the earlier
                // segments of this very pass rendered into the extras — they are never written back
                // mid-pass, so those pixels exist only in these images.
                //
                // SAFETY: as on the single-segment path — the mappings were range-checked this
                // submit and cannot be unmapped while the device holds `&mut self`.
                if i == 0 && !s.draw.extra_targets.is_empty() {
                    unsafe { self.stage_extra_seeds(ss, &s.draw)? };
                }
                self.record_forwarded_segment(
                    ss,
                    render_pass,
                    framebuffer,
                    plans[i].with_depth,
                    pipeline,
                    layout,
                    width,
                    height,
                    s.bg,
                    seg_load,
                    &s.draw,
                    geoms[i].as_ref(),
                    descs[i].as_ref(),
                )?;
            }
            self.end_frame_cmd(
                ss,
                width,
                height,
                write_back,
                wb.map_or(ss.readback, |(b, _)| b),
                wb.map_or(0, |(_, o)| o),
            )?;
            t_record = bd.map(|_| Instant::now());
            unsafe {
                dev.reset_fences(&[ss.fence])?;
                // The batch's texture uploads ride the SAME submission, ahead of the frame — one
                // round trip for the whole batch instead of one per segment that touched a texture.
                let up = self.take_upload_cmd();
                let cmds: Vec<vk::CommandBuffer> =
                    up.into_iter().chain(std::iter::once(ss.cmd)).collect();
                let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
                dev.queue_submit(self.queue, &submit, ss.fence)?;
            }
            t_submit = bd.map(|_| Instant::now());
            self.wait_fence(ss.fence)?;
            self.retire_upload_staging();
            Ok(())
        })();
        // The fence is no longer pending on any of these (on success it is signaled; on failure the
        // submit either never happened or the wait returned), so free them exactly once.
        for g in geoms.into_iter().flatten() {
            if geom_owned {
                unsafe { g.destroy(dev) };
            }
        }
        for d in descs.into_iter().flatten() {
            unsafe { d.destroy(dev) };
        }
        if build_and_submit.is_err() {
            // See `poison_all_tex_stamps`: the stamps describe copies this submit was going to run.
            self.poison_all_tex_stamps();
            self.retire_upload_staging();
        }
        build_and_submit?;

        ss.color_valid = target != 0;
        ss.image_write_seq = ss.image_write_seq.wrapping_add(1);
        // Depth: the batch wrote it if ANY of its segments attached one; otherwise the image was not
        // referenced at all and whatever an earlier pass left there is still intact.
        ss.depth_valid = plans.iter().any(|p| p.with_depth) || prev_depth_valid;
        let t_gpu = bd.map(|_| Instant::now());
        let fold = |present_ns: u64, copy_end: Option<Instant>| {
            if let Some(bd) = bd {
                let d = |a: Option<Instant>, b: Option<Instant>| {
                    a.zip(b).map(|(x, y)| (y - x).as_nanos() as u64).unwrap_or(0)
                };
                // The batch's WHOLE cost goes in, and `count` advances by its segment count — so the
                // reported figure, `Σ cost / Σ segments`, is the per-segment mean, comparable with
                // the single-segment path (which adds one cost and advances count by one).
                //
                // This used to pre-divide each value by `n` **and** advance `count` by `n`, i.e.
                // divide by the segment count twice — every batched figure came out ~8× low. It went
                // unnoticed because the batch path never printed the breakdown line at all: the
                // report lived inline in the single-segment path, so once ABI 0.24 sent every live
                // submit here, the line simply stopped being emitted on a running desktop. Both are
                // fixed here, which is why a batched `resources` figure is NOT comparable with the
                // pre-0.24 one quoted in the audit — only the guest-side per-frame numbers are.
                let n = segs.len() as u64;
                bd.setup_ns.fetch_add(d(t0, t_setup), Ordering::Relaxed);
                bd.preload_ns.fetch_add(d(t_preload, t_setup), Ordering::Relaxed);
                bd.record_ns.fetch_add(d(t_setup, t_record), Ordering::Relaxed);
                // Segment 0's resources only (what `resources` has always meant); `res_all` is the
                // same measurement taken on EVERY segment, which is what a batch actually pays.
                bd.resources_ns.fetch_add(d(t_setup, t_res), Ordering::Relaxed);
                bd.res_all_ns.fetch_add(res_all.as_nanos() as u64, Ordering::Relaxed);
                bd.gpu_ns.fetch_add(d(t_record, t_gpu), Ordering::Relaxed);
                bd.submit_ns.fetch_add(d(t_record, t_submit), Ordering::Relaxed);
                bd.fence_ns.fetch_add(d(t_submit, t_gpu), Ordering::Relaxed);
                bd.copy_ns.fetch_add(d(t_gpu, copy_end), Ordering::Relaxed);
                bd.present_ns.fetch_add(present_ns, Ordering::Relaxed);
                bd.hash_bytes.fetch_add(memo.walked_bytes, Ordering::Relaxed);
                bd.hash_ns.fetch_add(memo.walked_ns, Ordering::Relaxed);
                bd.hash_memo_hits.fetch_add(memo.hits, Ordering::Relaxed);
                bd.report(bd.count.fetch_add(n, Ordering::Relaxed), n);
            }
        };
        if !write_back {
            fold(0, t_gpu);
            return Ok(PresentStats { present_us: 0, presented: true });
        }
        // ABI 0.32 MRT: the pass closed, so every extra goes back into its guest buffer — before the
        // present that publishes the frame, so the guest never sees a frame whose other targets are
        // still stale. Driven off the LAST segment, which is the one whose attachment set the
        // surfaces currently hold.
        //
        // SAFETY: as on the single-segment path.
        if let Some(last) = segs.last() {
            if !last.draw.extra_targets.is_empty() {
                unsafe { self.flush_extra_writebacks(ss, &last.draw)? };
            }
        }
        ss.rb_fresh = wb.is_none();
        // ZERO-COPY PRESENT — the GPU wrote the batch's result into the guest's pages itself; see the
        // single-segment path for why nothing is invalidated and `present` is not called.
        if wb.is_some() {
            fold(0, t_gpu);
            return Ok(PresentStats { present_us: 0, presented: true });
        }
        if !ss.rb_coherent {
            unsafe {
                dev.invalidate_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                    .memory(ss.rb_mem)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)])?;
            }
        }
        // SAFETY: the mapping lives as long as `ss`, and the cache mutex is still held here.
        let slice = unsafe { std::slice::from_raw_parts(ss.rb_ptr as *const u8, ss.size as usize) };
        let tp = Instant::now();
        let presented = present(slice);
        let present_dur = tp.elapsed();
        fold(present_dur.as_nanos() as u64, Some(Instant::now()));
        Ok(PresentStats { present_us: present_dur.as_micros() as u64, presented })
    }

    /// Vec-returning wrapper over [`Self::render_forwarded_cached_present`] — adds the copy back
    /// into an owned [`Frame`] for callers/tests that want the pixels (the bench, PPM dumps).
    fn render_forwarded_cached(
        &self,
        width: u32,
        height: u32,
        bg: [f32; 4],
        draw: &ForwardedDraw,
    ) -> R<Frame> {
        let mut rgba = Vec::new();
        // Anonymous target (0): a caller that wants the pixels back is a whole pass by definition, so
        // it clears, writes back, and advertises no residency.
        self.render_forwarded_cached_present(
            width,
            height,
            bg,
            PassLoad::Clear,
            0,
            1, // single-sample: this wrapper exists for tests/benches that want the pixels back
            0,
            true,
            // The caller wants the pixels HERE, so the frame must come back through the readback
            // buffer; there is no guest mapping to write into.
            None,
            draw,
            |px| {
                rgba = px.to_vec();
                true
            },
        )?;
        Ok(Frame { width, height, rgba })
    }

    /// Phase-2b: upload `g`'s vertex (and optional index) bytes into fresh host-visible+coherent GPU
    /// buffers for one submit. The forwarded bytes are memcpy'd straight in (coherent ⇒ no flush).
    /// On any failure every partial allocation is freed before returning (no leak on the shared
    /// device). The returned [`GeometryGpu`] must be destroyed after the submit fence completes.
    fn upload_geometry(&self, g: &Geometry) -> R<GeometryGpu> {
        let dev = &self.device;
        // Create a host-visible|coherent buffer sized to `data`, memcpy `data` in, return it.
        let mk = |data: &[u8], usage: vk::BufferUsageFlags| -> R<(vk::Buffer, vk::DeviceMemory)> {
            if data.is_empty() {
                return Err("empty geometry buffer".into());
            }
            unsafe {
                let buf = dev.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(data.len() as u64)
                        .usage(usage)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )?;
                // From here on, free `buf` (and later `mem`) on any early return.
                let cleanup_buf = |e: Box<dyn std::error::Error>| {
                    dev.destroy_buffer(buf, None);
                    e
                };
                let req = dev.get_buffer_memory_requirements(buf);
                let mt = self
                    .find_mem(
                        req.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
                    .map_err(cleanup_buf)?;
                let mem = dev
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(mt),
                        None,
                    )
                    .map_err(|e| cleanup_buf(e.into()))?;
                let cleanup_both = |e: Box<dyn std::error::Error>| {
                    dev.free_memory(mem, None);
                    dev.destroy_buffer(buf, None);
                    e
                };
                dev.bind_buffer_memory(buf, mem, 0)
                    .map_err(|e| cleanup_both(e.into()))?;
                let ptr = dev
                    .map_memory(mem, 0, data.len() as u64, vk::MemoryMapFlags::empty())
                    .map_err(|e| cleanup_both(e.into()))?;
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
                dev.unmap_memory(mem); // coherent → the write is visible to the GPU without a flush
                Ok((buf, mem))
            }
        };
        // Three optional streams (ABI 0.23 added the per-instance one). Upload them in order and free
        // whatever already succeeded if a later one fails — none of them has a Drop impl.
        let mut built: Vec<(vk::Buffer, vk::DeviceMemory)> = Vec::with_capacity(3);
        let upload = |data: &[u8], usage, built: &mut Vec<_>| -> R<Option<(vk::Buffer, vk::DeviceMemory)>> {
            if data.is_empty() {
                return Ok(None);
            }
            let x = mk(data, usage)?;
            built.push(x);
            Ok(Some(x))
        };
        let out = (|built: &mut Vec<_>| -> R<GeometryGpu> {
            let vbo = upload(g.vertex_data, vk::BufferUsageFlags::VERTEX_BUFFER, built)?;
            let inst = upload(g.instance_data, vk::BufferUsageFlags::VERTEX_BUFFER, built)?;
            let ibo = upload(g.index_data, vk::BufferUsageFlags::INDEX_BUFFER, built)?;
            Ok(GeometryGpu { vbo, inst, ibo })
        })(&mut built);
        if out.is_err() {
            for (b, m) in built {
                unsafe {
                    dev.destroy_buffer(b, None);
                    dev.free_memory(m, None);
                }
            }
        }
        out
    }

    /// Fix F: return a resident mesh for `g`, uploading it once on a miss and reusing it on every
    /// later frame. The returned [`GeometryGpu`] is a **binding-only copy** of cache-owned handles —
    /// the caller binds it but must NOT destroy it (the cache owns the lifetime). **Never evicts** —
    /// the caps are enforced by [`Self::trim_geom_cache`] at frame start, because a mid-record
    /// eviction can free a mesh an earlier segment of the same command buffer already bound.
    fn get_or_upload_geometry(&self, g: &Geometry, memo: &mut HashMemo) -> R<GeometryGpu> {
        // The three content hashes come from the submit-scoped memo: a batch's segments routinely
        // re-send the same vertex/index/instance bytes at the same guest address, and the key is
        // byte-identical either way ([`geom_key_from`]).
        let key = geom_key_from(
            memo.hash(g.vertex_data),
            memo.hash(g.index_data),
            memo.hash(g.instance_data),
            g,
        );
        let mut c = self.geom_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = c.map.get(&key) {
            let gpu = r.gpu;
            c.hits += 1;
            return Ok(gpu);
        }
        // Miss — upload and insert. NOTHING is evicted here; see `trim_geom_cache`.
        let gpu = self.upload_geometry(g)?;
        let bytes = g.vertex_data.len() + g.instance_data.len() + g.index_data.len();
        c.misses += 1;
        c.map.insert(key, ResidentGeometry { gpu });
        c.bytes += bytes;
        Ok(gpu)
    }

    /// Evict the whole geometry cache iff it has reached a cap. Called at frame start — BEFORE the
    /// frame references any mesh — for exactly the reason [`Self::trim_tex_cache`] is.
    ///
    /// **This used to evict INLINE, on the insert that would cross the cap**, and the safety argument
    /// written next to it was "this frame binds only the mesh we are about to insert". That was true
    /// while one submit meant one mesh. ABI 0.24 segment batching made it false: a batch records N
    /// segments into ONE command buffer before submitting any of them, so segment i's cache miss could
    /// bulk-free the vertex/index buffers segments 0..i-1 had already been recorded to bind. The
    /// result is a submit whose vertex fetch reads freed device memory — observed on the A5000 as
    /// **Xid 31, MMU Fault, ENGINE GRAPHICS GPCCLIENT_PE_0, FAULT_PTE ACCESS_TYPE_VIRT_READ**,
    /// followed by `VK_ERROR_DEVICE_LOST` on every later submit. Hoisting the eviction to frame start
    /// is the same fix the texture cache already carries, for the same reason, and it makes the rule
    /// uniform: **no GPU-resource cache may free anything between the first record and the fence.**
    ///
    /// The cost is a bounded overshoot — at most one batch's worth of meshes past the cap until the
    /// next frame trims — which is exactly the posture `resolve_frame_textures` documents for
    /// textures.
    fn trim_geom_cache(&self) {
        let mut c = self.geom_cache.lock().unwrap_or_else(|e| e.into_inner());
        if c.map.len() >= self.max_cached_geom || c.bytes >= MAX_CACHED_GEOM_BYTES {
            unsafe {
                let _ = self.device.device_wait_idle();
                for (_, r) in c.map.drain() {
                    r.gpu.destroy(&self.device);
                }
            }
            c.bytes = 0;
        }
    }

    /// Make room for `n` more pipeline-cache inserts up front, so a MISS partway through recording
    /// cannot evict a pipeline or render pass an earlier segment of the same command buffer already
    /// bound. Same hazard and same fix as [`Self::trim_geom_cache`]: `pipeline_for`'s bound is
    /// evict-ALL, and a batch resolves N pipelines before it records anything.
    ///
    /// Called once per batch. Clearing here is sound for the same reason it is sound inside
    /// `pipeline_for`: the previous frame's fence is waited and this frame has recorded nothing yet.
    fn reserve_pipeline_room(&self, n: usize) {
        let mut cache = self.obj_cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.pipelines.len() + n >= MAX_CACHED_PIPELINES
            || cache.shader_modules.len() + 2 * n >= MAX_CACHED_MODULES
        {
            eprintln!(
                "infinigpu-replay: pipeline cache near cap — evicting all before a {n}-segment batch"
            );
            unsafe { cache.clear(&self.device) };
        }
    }

    /// **Frame start for the per-submit pools**: recycle everything the LAST submit took from them.
    ///
    /// Called from exactly where [`Self::trim_tex_cache`] / [`Self::trim_geom_cache`] are, and for
    /// exactly their reason: the previous submit's fence is waited and this one has recorded
    /// nothing, so no descriptor set and no uniform range is referenced by anything in flight.
    ///
    /// **It must never be called again before the fence.** `vkResetDescriptorPool` invalidates every
    /// set allocated from the pool, and rewinding the buffer arena hands the next segment memory an
    /// earlier segment's descriptors still point at — a batch records N segments into ONE command
    /// buffer, so either one would corrupt segments already recorded. That is the inline geometry
    /// eviction (`trim_geom_cache`) exactly: `Xid 31 GPCCLIENT_PE_0 MMU Fault`, then
    /// `VK_ERROR_DEVICE_LOST`, or — worse and more likely — silently wrong pixels.
    fn begin_frame_pools(&self) {
        if !self.desc_arena_enabled {
            return;
        }
        let dev = &self.device;
        {
            let mut p = self.desc_pools.lock().unwrap_or_else(|e| e.into_inner());
            for &pool in &p.pools {
                // Can only fail on a lost device, which the submit that follows reports properly.
                let _ = unsafe {
                    dev.reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
                };
            }
            p.cur = 0;
        }
        let mut a = self.buf_arena.lock().unwrap_or_else(|e| e.into_inner());
        for c in &mut a.chunks {
            c.used = 0;
        }
        a.cur = 0;
    }

    /// Allocate one descriptor set per entry of `set_layouts` from the persistent pools.
    ///
    /// `None` ⇒ the arena declines and the caller must build a per-segment pool sized exactly for
    /// this signature (what every segment used to do): the arena is off, at its pool cap, or the
    /// request does not fit an arena pool at all — too many sets, or a descriptor type these pools
    /// do not stock. **Never resets a pool**; an exhausted one is left alone and the next is used.
    fn arena_alloc_sets(
        &self,
        set_layouts: &[vk::DescriptorSetLayout],
    ) -> Option<Vec<vk::DescriptorSet>> {
        if !self.desc_arena_enabled || set_layouts.is_empty() {
            return None;
        }
        let dev = &self.device;
        let mut p = self.desc_pools.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            // A pool with nothing allocated from it yet. If even that cannot serve the request, no
            // pool of this shape ever will, so spilling again would mint one per segment forever —
            // hand it to the fallback instead.
            let fresh = p.cur >= p.pools.len();
            if fresh {
                if p.pools.len() >= MAX_ARENA_POOLS {
                    p.fell_back += 1;
                    return None;
                }
                // Stocked with every descriptor type `spirv_reflect` can emit plus the legacy
                // set-0 synthesis's pair, because `vkAllocateDescriptorSets` returns
                // OUT_OF_POOL_MEMORY if the pool lacks a size for a type the LAYOUT declares —
                // even one nothing is ever written into.
                let sizes: Vec<vk::DescriptorPoolSize> = [
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::DescriptorType::SAMPLER,
                ]
                .into_iter()
                .map(|ty| {
                    vk::DescriptorPoolSize::default().ty(ty).descriptor_count(ARENA_POOL_DESCRIPTORS)
                })
                .collect();
                let ci = vk::DescriptorPoolCreateInfo::default()
                    .max_sets(self.arena_pool_sets)
                    .pool_sizes(&sizes);
                match unsafe { dev.create_descriptor_pool(&ci, None) } {
                    Ok(pool) => p.pools.push(pool),
                    Err(_) => {
                        p.fell_back += 1;
                        return None;
                    }
                }
            }
            let pool = p.pools[p.cur];
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(set_layouts);
            // On failure Vulkan frees whatever it managed to allocate, so a spill leaks nothing.
            match unsafe { dev.allocate_descriptor_sets(&info) } {
                Ok(sets) => {
                    p.served += 1;
                    return Some(sets);
                }
                Err(_) if !fresh => p.cur += 1, // spill to the next pool — NEVER reset mid-frame
                Err(_) => {
                    p.fell_back += 1;
                    return None;
                }
            }
        }
    }

    /// Suballocate `len` bytes of permanently-mapped `HOST_VISIBLE|HOST_COHERENT` buffer for ONE
    /// submit. Returns `(buffer, offset, host pointer)`; the range stays valid until the next
    /// [`Self::begin_frame_pools`], i.e. exactly as long as the submit that asked for it, and needs
    /// no flush (coherent) and no free (the arena owns it).
    ///
    /// `None` ⇒ the arena declines (off, or at its chunk cap) and the caller allocates its own
    /// buffer + memory and frees it after the fence, exactly as before this existed.
    fn arena_alloc(&self, len: u64) -> Option<(vk::Buffer, u64, *mut u8)> {
        if !self.desc_arena_enabled || len == 0 {
            return None;
        }
        let mut a = self.buf_arena.lock().unwrap_or_else(|e| e.into_inner());
        let align = a.align.max(1);
        loop {
            let cur = a.cur;
            if cur < a.chunks.len() {
                let c = &mut a.chunks[cur];
                let off = c.used.next_multiple_of(align);
                if off.checked_add(len).is_some_and(|end| end <= c.size) {
                    c.used = off + len;
                    let ptr = (c.ptr + off as usize) as *mut u8;
                    let buffer = c.buffer;
                    a.suballocs += 1;
                    return Some((buffer, off, ptr));
                }
                // Whatever is left in this chunk is abandoned for the rest of the frame; frame
                // start rewinds every chunk, so nothing is lost beyond one frame.
                a.cur += 1;
                continue;
            }
            if a.chunks.len() >= MAX_ARENA_CHUNKS {
                a.fell_back += 1;
                return None;
            }
            // Sized so the block that just failed to fit is guaranteed to fit the new chunk even
            // after alignment — otherwise the loop could add chunks forever.
            let size = self.arena_chunk_bytes.max(len.saturating_add(align));
            match self.new_arena_chunk(size) {
                Some(c) => a.chunks.push(c),
                None => {
                    a.fell_back += 1;
                    return None;
                }
            }
        }
    }

    /// Create + bind + permanently map one [`BufChunk`]. `None` on any driver failure — the caller
    /// then falls back to per-segment allocation rather than failing the frame.
    fn new_arena_chunk(&self, size: u64) -> Option<BufChunk> {
        let dev = &self.device;
        unsafe {
            let buffer = dev
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(
                            vk::BufferUsageFlags::UNIFORM_BUFFER
                                | vk::BufferUsageFlags::STORAGE_BUFFER,
                        )
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .ok()?;
            let req = dev.get_buffer_memory_requirements(buffer);
            let drop_buf = || dev.destroy_buffer(buffer, None);
            let Ok(mt) = self.find_mem(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ) else {
                drop_buf();
                return None;
            };
            let Ok(mem) = dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mt),
                None,
            ) else {
                drop_buf();
                return None;
            };
            let drop_both = || {
                dev.free_memory(mem, None);
                dev.destroy_buffer(buffer, None);
            };
            if dev.bind_buffer_memory(buffer, mem, 0).is_err() {
                drop_both();
                return None;
            }
            let Ok(ptr) = dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) else {
                drop_both();
                return None;
            };
            Some(BufChunk { buffer, mem, ptr: ptr as usize, size, used: 0 })
        }
    }

    /// The shared, permanently-zero `UNIFORM_BUFFER` that seals a declared-but-unwritten uniform
    /// binding (see [`Self::build_frame_descriptors`]). Created once per process.
    ///
    /// Sharing one instance is sound *because it is a uniform buffer*: no shader stage can write
    /// one, so the zeros it is created with are the zeros every reader sees, on every frame,
    /// forever — which is precisely the deterministic default the seal exists to provide. A
    /// STORAGE seal is not served from here for the mirror-image reason.
    fn seal_buffer(&self) -> Option<vk::Buffer> {
        if !self.desc_arena_enabled {
            return None;
        }
        let mut a = self.buf_arena.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((b, _)) = a.seal {
            return Some(b);
        }
        let c = self.new_arena_chunk(SEAL_BYTES)?;
        // Vulkan does not zero fresh memory; the seal's whole contract is that it reads as zero.
        unsafe { std::ptr::write_bytes(c.ptr as *mut u8, 0, SEAL_BYTES as usize) };
        a.seal = Some((c.buffer, c.mem));
        Some(c.buffer)
    }

    /// Fix F: evict the whole texture cache iff it has reached a cap. Called at frame start — BEFORE
    /// the frame references any texture — so no in-flight or current-frame descriptor set points at an
    /// evicted image (the previous frame's fence is already waited). This is why texture eviction is
    /// never done inline per-insert: a multi-texture set fetches several entries into ONE descriptor
    /// set, and evicting mid-fetch could destroy an image already bound this frame.
    fn trim_tex_cache(&self) {
        let mut c = self.tex_cache.lock().unwrap_or_else(|e| e.into_inner());
        // Frame start also discards any upload recording an EARLIER, FAILED frame left open. Its
        // copies name images that frame's cleanup has already destroyed, so appending to it and
        // submitting the result would be a use-after-free. Clearing the flags is enough: the lazy
        // reopen resets the pool, which returns the command buffer to its initial state and drops
        // whatever was in it.
        if let Some(u) = self.upload_ctx.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            u.open = false;
            u.dirty = false;
        }
        // Frame start is also where "which images has this command buffer already bound" resets —
        // both call sites of this function are the once-per-batch hook, and the answer is only
        // meaningful for the batch currently being recorded. See [`TexCache::bound_this_frame`].
        c.bound_this_frame.clear();
        if c.map.len() >= MAX_CACHED_TEX || c.bytes >= MAX_CACHED_TEX_BYTES {
            unsafe {
                let _ = self.device.device_wait_idle();
                for (_, t) in c.map.drain() {
                    t.destroy(&self.device);
                }
            }
            c.bytes = 0;
        }
    }

    /// Fix F: resolve every texture a frame's descriptor sets need and write each `(view, sampler)`
    /// into the slot `slots[i]` says (parallel to `textures`; `None` ⇒ the shaders declare no home for
    /// that texture, already reported by the caller — skip it rather than write an undeclared
    /// binding). Hits come straight from the resident cache; ALL misses are allocated + staged and
    /// then uploaded on ONE shared submit (not one blocking round-trip per texture), so a scene load
    /// that introduces K new textures costs a single GPU round-trip instead of K. Never evicts
    /// mid-frame (that happens only in [`Self::trim_tex_cache`] at frame start) so a miss can't
    /// destroy a sibling texture already bound into this frame's sets. On any error every partially
    /// built miss is freed and no half-populated texture enters the cache.
    fn resolve_frame_textures(
        &self,
        textures: &[Texture],
        slots: &[Option<TexSlot>],
        memo: &mut HashMemo,
    ) -> R<()> {
        let t_tex = self.breakdown.as_ref().map(|_| Instant::now());
        let r = self.resolve_frame_textures_inner(textures, slots, memo);
        if let (Some(bd), Some(t)) = (self.breakdown.as_ref(), t_tex) {
            bd.res_tex_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        r
    }

    /// [`Self::resolve_frame_textures`] proper — split out only so the timer above wraps every exit
    /// path, including the error ones, without an `Instant` read on the untimed build.
    fn resolve_frame_textures_inner(
        &self,
        textures: &[Texture],
        slots: &[Option<TexSlot>],
        memo: &mut HashMemo,
    ) -> R<()> {
        let dev = &self.device;
        let mut c = self.tex_cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut pending: Vec<PendingTexUpload> = Vec::new();
        // Identity-keyed entries whose pixels changed. Kept beside `pending` rather than folded into
        // it because the two are opposites: a `pending` is six new Vulkan objects that must be freed
        // if the frame fails, a `refresh` owns nothing at all — it names an image the cache already
        // holds and a staging buffer the cache already owns.
        let mut refresh: Vec<PendingTexRefresh> = Vec::new();
        let free_pending = |p: &[PendingTexUpload]| unsafe {
            for x in p {
                x.destroy(dev);
            }
        };
        for (i, tex) in textures.iter().enumerate() {
            let (w, h_px) = (tex.width, tex.height);
            // ABI 0.16: texel size follows tex.format (RGBA8 ⇒ 4) — the cached resource path mirrors the
            // per-frame upload's size check. ABI 0.25: `image_bytes_for` replaces the bare `w*h*bpp`
            // because the BC4/BC5 family has no bytes-per-pixel at all — its size is
            // ceil(w/4)*ceil(h/4)*block, and `format_bpp` deliberately returns 0 for it so a stale
            // `w*h*bpp` call site can only ever under-size and be rejected here, never over-read.
            // ABI 0.27: at the DECLARED pitch. Collapses to the packed size when `row_pitch` is 0, so
            // every pre-0.27 caller is validated exactly as before.
            let expected = usize::try_from(image_bytes_pitched_for(tex.format, w, h_px, tex.row_pitch))
                .ok()
                .filter(|n| *n != 0);
            if w == 0 || h_px == 0 || w > 16384 || h_px > 16384 || expected != Some(tex.rgba.len()) {
                free_pending(&pending);
                return Err(
                    format!("bad texture {w}x{h_px} fmt {:?} ({} bytes)", tex.format, tex.rgba.len()).into()
                );
            }
            // No reflected home ⇒ nothing to write, so don't upload it either (fail-closed).
            let Some(slot) = slots.get(i).copied().flatten() else {
                continue;
            };
            // Memoized for THIS submit only: the compositor re-sends the same by-resid atlas on
            // every segment of a batch (live: 1.93 MiB/segment), and walking those bytes once per
            // segment to reach a 96 %-hit lookup is pure waste. See [`HashMemo`] for why the memo
            // may not outlive the submit.
            let h = memo.hash(tex.rgba);
            // Two key spaces, one map (domain-separated by `tex_ident_key`). A texture that names its
            // SOURCE BUFFER gets one cache line per buffer and keeps it as the pixels change; one that
            // doesn't keeps the historical content-addressed line, where a change IS a different
            // texture. See [`Texture::ident`] for why the first exists.
            let ident = tex.ident.filter(|_| self.tex_ident_enabled);
            let key = match ident {
                Some(id) => tex_ident_key(id, tex),
                None => tex_key_from(h, tex),
            };
            // Already resolved earlier in THIS call — the same atlas bound at two bindings, or the
            // same window sampled twice. Reuse what we just built instead of building a second copy
            // of it; without this the duplicate miss also `insert`ed over its twin and leaked the
            // twin's image, since a replaced `ResidentTexture` is dropped without `destroy`.
            if let Some(p) = pending.iter().find(|p| p.key == key) {
                let (view, sampler) = (p.view, p.sampler);
                c.hits += 1;
                c.bound_this_frame.insert(key);
                self.write_texture_descriptor(slot, view, sampler);
                continue;
            }
            // Refusing to OVERWRITE an image an earlier segment of this same command buffer already
            // bound — see [`TexCache::bound_this_frame`]. Read before the lookup so the miss path
            // below picks it up: `alloc_resident_texture` is handed the key it will be filed under,
            // and this one must not be reachable by a future lookup (it is a colliding twin, not
            // this buffer's texture).
            let would_clobber = ident.is_some() && c.bound_this_frame.contains(&key);
            if let Some(r) = c.map.get_mut(&key).filter(|r| !would_clobber || r.content == Some(h)) {
                let (view, sampler) = (r.view, r.sampler);
                // A content-keyed entry is fresh by definition (its key IS its content). An
                // identity-keyed one is fresh iff the image already holds these bytes — or iff a
                // refresh queued earlier in this call is about to put them there.
                if ident.is_none()
                    || r.content == Some(h)
                    || refresh.iter().any(|x| x.key == key)
                {
                    c.hits += 1;
                    c.bound_this_frame.insert(key);
                    self.write_texture_descriptor(slot, view, sampler);
                    continue;
                }
                // Same buffer, new pixels. Copy them into the entry's own staging buffer and queue
                // the staging→image copy for the shared submit below: no image, no view, no sampler,
                // no descriptor-visible change, and nothing added to the cache.
                let staged = match self.stage_resident(r, tex) {
                    Ok(v) => v,
                    Err(e) => {
                        free_pending(&pending);
                        return Err(e);
                    }
                };
                // Read while `r` is still the live borrow: `stage_resident` returns early WITHOUT
                // building a staging buffer exactly when it read the guest's pages instead, so an
                // entry that still has none is one whose pixels the host never touched.
                let via_import = r.stage.is_none();
                let (staging, src_offset, charged, image, row_texels) = staged;
                // The volatile re-check, in its identity form. `tex.rgba` may be a BORROW of shared
                // guest RAM (the ABI-0.14 texture-by-reference path hands the blob's pages straight
                // through), so walk the bytes a SECOND time — deliberately unmemoized — and see if
                // they moved while we were copying them. If they did, the image is about to hold
                // something that is not `h`; render it (nothing is dropped) but POISON the stamp so
                // the next frame re-uploads instead of trusting it.
                let content = if content_hash(tex.rgba) == h {
                    Some(h)
                } else {
                    c.volatile += 1;
                    None
                };
                c.bytes += charged;
                if via_import {
                    c.zerocopy += 1;
                }
                refresh.push(PendingTexRefresh {
                    key,
                    image,
                    staging,
                    src_offset,
                    width: w,
                    height: h_px,
                    row_texels,
                    content,
                });
                c.bound_this_frame.insert(key);
                self.write_texture_descriptor(slot, view, sampler);
                continue;
            }
            // Miss — allocate + stage now, defer the copy to the single shared submit below. Inserts
            // past the soft cap (bounded to +MAX_TEXTURES until the next frame-start trim).
            match self.alloc_resident_texture(tex, slot, key) {
                Ok(mut p) => {
                    // The volatile re-check for a first upload. For a CONTENT-keyed entry the danger
                    // is the sharpest: `key` was read before the staging copy, so if the bytes moved,
                    // the ones we staged are NOT the ones `key` names, and caching them under it would
                    // serve wrong pixels to every later frame that legitimately hashes to `key` — so
                    // file it where no lookup can reach it. An IDENTITY-keyed entry has no such
                    // hazard (its key names the buffer, not the bytes) and only needs its stamp
                    // poisoned. Costs one extra hash pass, and only on a miss — the hit path, which
                    // is 97 % of the live compositor's textures, pays nothing.
                    if ident.is_some() {
                        p.content = if content_hash(tex.rgba) == h {
                            Some(h)
                        } else {
                            c.volatile += 1;
                            None
                        };
                        // A colliding twin of a key already bound this frame: it needs an image of
                        // its own for THIS draw, but it must not take over the map slot that belongs
                        // to the other buffer — the next lookup on that key would then be handed
                        // these pixels. Same escape hatch the volatile case uses.
                        if would_clobber {
                            c.volatile += 1;
                            p.key = c.unreachable_key(key);
                        }
                    } else if tex_key(tex) != key {
                        p.key = c.unreachable_key(key);
                    }
                    pending.push(p)
                }
                Err(e) => {
                    free_pending(&pending);
                    return Err(e);
                }
            }
        }
        if pending.is_empty() && refresh.is_empty() {
            return Ok(());
        }
        // One GPU round-trip for EVERY new and every changed texture this frame (not one per texture).
        if let Err(e) = self.record_and_submit_uploads(&pending, &refresh) {
            free_pending(&pending);
            // A failed submit may have executed some, none, or all of the copies it recorded, so every
            // refreshed image is now of UNKNOWN content while its entry still claims the previous
            // frame's. Leaving that claim standing is the one way this design could serve wrong
            // pixels: the very next frame that legitimately hashes to the old content would take it as
            // a hit and sample an image holding something else. Poison them — the cost is one forced
            // re-upload each, which is what a frame that failed was going to pay anyway.
            for r in &refresh {
                if let Some(e) = c.map.get_mut(&r.key) {
                    e.content = None;
                }
            }
            return Err(e);
        }
        // Commit: free each staging buffer, insert the resident texture, write its descriptor. The
        // upload submit has completed, so every image is SHADER_READ_ONLY_OPTIMAL and sampleable by
        // the frame submit the caller issues next.
        for p in pending {
            let (slot, key, bytes) = (p.slot, p.key, p.bytes);
            let (view, sampler) = (p.view, p.sampler);
            let imported = p.staging == vk::Buffer::null();
            if !imported {
                // The copy is only RECORDED at this point; the GPU reads this buffer when the frame
                // submit runs. Freeing it here would be a use-after-free.
                self.upload_retire
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((p.staging, p.staging_mem));
            }
            let mut p = p;
            p.staging = vk::Buffer::null();
            let r = unsafe { p.into_resident(dev) };
            c.bytes += bytes;
            c.misses += 1;
            if imported {
                c.zerocopy += 1;
            }
            c.map.insert(key, r);
            c.bound_this_frame.insert(key);
            self.write_texture_descriptor(slot, view, sampler);
        }
        // Stamp the refreshed entries only NOW: the stamp is a claim about what the image HOLDS, and
        // until this submit completed it held the previous frame. Stamping before the copy landed
        // would let a failed upload leave an entry claiming pixels it never received.
        for r in refresh {
            if let Some(e) = c.map.get_mut(&r.key) {
                e.content = r.content;
            }
            c.refreshes += 1;
        }
        Ok(())
    }

    /// Copy `tex`'s pixels into `r`'s own persistent staging buffer, building that buffer the first
    /// time (which is the first time this texture proves DYNAMIC — see [`ResidentTexture::stage`]).
    /// Returns `(staging buffer, bytes newly charged to the cache, image, bufferRowLength in texels)`.
    ///
    /// The cache key folds width, height, format and row pitch, so every texture that reaches a given
    /// entry has exactly the byte length the entry was built for — a shorter buffer is impossible
    /// rather than merely unlikely, and is reported as the invariant break it would be instead of
    /// being papered over with a reallocation.
    fn stage_resident(&self, r: &mut ResidentTexture, tex: &Texture) -> R<(vk::Buffer, u64, usize, vk::Image, u32)> {
        // The copy that should not exist: if the guest's own pages can be the copy source, no host
        // byte moves at all and this whole function is a lookup. See `import_texture_src`.
        if let Some((buf, off)) = self.import_texture_src(tex) {
            return Ok((buf, off, 0, r.image, buffer_row_length_for(tex.format, tex.row_pitch)));
        }
        let need = tex.rgba.len();
        let mut charged = 0usize;
        if r.stage.is_none() {
            let s = self.new_stage_buf(need)?;
            charged = s.size;
            r.stage = Some(s);
        }
        let s = r.stage.as_ref().expect("built just above when absent");
        if s.size < need {
            return Err(format!(
                "resident texture staging buffer is {} B but {}x{} needs {need} B — the cache key \
                 should have made this unreachable",
                s.size, tex.width, tex.height
            )
            .into());
        }
        // SAFETY: `s.ptr` is the persistent mapping of `s.mem`, valid for `s.size >= need` bytes for
        // the buffer's whole life, and no submit reading it is in flight (the previous frame's fence
        // was waited before this call — the same invariant `trim_tex_cache` relies on to DESTROY
        // these images, which is strictly the stronger act).
        unsafe { std::ptr::copy_nonoverlapping(tex.rgba.as_ptr(), s.ptr as *mut u8, need) };
        Ok((s.buffer, 0, charged, r.image, buffer_row_length_for(tex.format, tex.row_pitch)))
    }

    /// Build one host-visible, permanently-mapped [`StageBuf`] of exactly `need` bytes. Frees every
    /// partial on any error, so a failure here leaks nothing on the long-lived shared device.
    fn new_stage_buf(&self, need: usize) -> R<StageBuf> {
        let dev = &self.device;
        unsafe {
            let buffer = dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(need as u64)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let req = dev.get_buffer_memory_requirements(buffer);
            let mem = match self
                .find_mem(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
                .and_then(|ty| {
                    Ok(dev.allocate_memory(
                        &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty),
                        None,
                    )?)
                }) {
                Ok(m) => m,
                Err(e) => {
                    dev.destroy_buffer(buffer, None);
                    return Err(e);
                }
            };
            let free_both = || {
                dev.free_memory(mem, None);
                dev.destroy_buffer(buffer, None);
            };
            if let Err(e) = dev.bind_buffer_memory(buffer, mem, 0) {
                free_both();
                return Err(e.into());
            }
            let ptr = match dev.map_memory(mem, 0, need as u64, vk::MemoryMapFlags::empty()) {
                Ok(p) => p as usize,
                Err(e) => {
                    free_both();
                    return Err(e.into());
                }
            };
            Ok(StageBuf { buffer, mem, ptr, size: need })
        }
    }

    /// Import a texture's guest pages as a `TRANSFER_SRC` buffer the GPU can copy straight out of,
    /// returning `(buffer, byte offset of the pixels inside it)`. `None` ⇒ not possible for these
    /// pixels; the caller falls back to the staging copy.
    ///
    /// **This is the copy that should not exist.** Every texture upload and every in-place refresh
    /// memcpy's the pixels from the guest's mapping into host-visible device memory first — measured
    /// at 6.27 GB/s on this host, so ~1.3 ms for a single 8.3 MB full-screen window, and the live
    /// breakdown puts that memcpy plus its submit at ~1.6 ms per refreshed texture. Imported, the GPU
    /// DMAs from the guest's own pages and the host CPU never touches the pixels at all.
    ///
    /// Three things can refuse, and each falls back rather than fudging:
    ///  * `VK_EXT_external_memory_host` absent, or no HOST_COHERENT type accepts the pointer;
    ///  * the pixels are not guest-backed at all (an inline texture living in a `Vec`);
    ///  * `bufferOffset` would not be a multiple of the format's texel block. Vulkan requires it, and
    ///    a texture whose pixels start mid-block inside its page cannot be copied from in place.
    ///
    /// The import is cached on the PAGE the pixels live in, not on the texture, so several textures
    /// packed into one guest allocation share one import — and a window that is re-uploaded every
    /// frame forever pays `vkAllocateMemory` exactly once.
    fn import_texture_src(&self, tex: &Texture) -> Option<(vk::Buffer, u64)> {
        if !self.tex_import_enabled || tex.ident.is_none() {
            return None;
        }
        let align = self.host_ptr_align;
        if self.ext_mem_host.is_none() || align == 0 {
            return None;
        }
        // **THE ROUNDING BELOW LEAVES THE RANGE THE CALLER VALIDATED**, and this is the guard that
        // keeps it inside guest memory anyway. `vkImportMemoryHostPointerInfoEXT` demands a
        // page-aligned pointer and a page-multiple size, so `base` moves DOWN and `span` moves UP —
        // while the caller bounds-checked the EXACT `tex.rgba` range through `DmaTable::host_ptr`.
        // The guest's own mappings are page-granular, so at an alignment of one page the rounded span
        // cannot leave them; at a larger alignment it can, and the GPU then DMA-reads unmapped host
        // memory, which is not a wrong texel but a device loss that blanks every later frame for
        // every tenant on this shared VkDevice.
        //
        // NVIDIA reports 4096 today. AMD and Intel are the direction this project commits to, and
        // neither is required to, so this refuses rather than assumes — the same ceiling
        // `supports_zerocopy_scanout` documents for the scanout importer. Refusing costs one staged
        // copy; assuming costs the device.
        if align > 4096 {
            return None;
        }
        let addr = tex.rgba.as_ptr() as usize;
        let base = addr & !(align as usize - 1);
        let off = (addr - base) as u64;
        // VkBufferImageCopy::bufferOffset must be a multiple of the texel block size (and of 4).
        let block = u64::from(format_block_bytes(tex.format)).max(1);
        if !off.is_multiple_of(block) || !off.is_multiple_of(4) {
            return None;
        }
        let span = (off + tex.rgba.len() as u64).div_ceil(align) * align;
        let key = (base, span);
        let mut imports = self.tex_imports.lock().unwrap_or_else(|e| e.into_inner());
        if !imports.contains_key(&key) {
            // Bulk-drain at the cap, and only here: this runs during resource resolution, so an
            // eviction must not free a buffer a segment already recorded a copy from. Frame start
            // does the real trimming (`trim_tex_cache`); this is the fail-closed backstop for a guest
            // that floods unique allocations, and it drops the whole map rather than pick a victim.
            if imports.len() >= MAX_CACHED_TEX_IMPORTS {
                return None;
            }
            // SAFETY: `[base, base+span)` covers `tex.rgba`, which `DmaTable::host_ptr` bounds-checked
            // against a live mapping this submit; the rounding stays inside that mapping because the
            // alignment is at most one page (guarded above) and guest mappings are page-granular. The
            // import is forgotten whenever that mapping can change (`forget_all_guest_imports`, called
            // on every dma_map/unmap/reset).
            let ig = unsafe {
                self.import_guest_buffer_as(
                    base as *mut u8,
                    span,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    true,
                )
            };
            match ig {
                Ok(v) => {
                    imports.insert(key, v);
                }
                // Expected on a host without the extension, or for a page the driver will not accept.
                // Not an error: the caller stages the copy exactly as it did before.
                Err(_) => return None,
            }
        }
        Some((imports.get(&key).expect("just inserted above").buffer, off))
    }

    /// Import the guest's render target as a `TRANSFER_SRC` buffer the GPU can seed a LOAD pass out
    /// of, returning `(buffer, byte offset of the frame inside it)`. `None` ⇒ the caller stages the
    /// bytes through the readback mapping exactly as it always did.
    ///
    /// This is the same trick as [`Self::import_texture_src`] applied to the biggest single mover of
    /// bytes in the whole hop. Measured on this A5000 with `bench_compositor`, a batch of nine
    /// 1080p passes costs 147 us when the surface is already resident and 2675 us when it has to be
    /// seeded from and written back to guest RAM — 95 % of a frame is transport, and the preload is
    /// half of it: 8.3 MB DMA-read into a `Vec`, then 8.3 MB memcpy'd into the readback mapping,
    /// before the GPU has seen a pixel. Imported, both passes disappear.
    ///
    /// Cached on the PAGE RANGE, so a compositor that renders to one scanout forever pays
    /// `vkAllocateMemory` once. The cache is shared with the texture imports and dropped by the same
    /// event ([`Self::forget_all_guest_imports`]), because both alias guest RAM under one contract.
    /// Imported for BOTH directions (`TRANSFER_SRC | TRANSFER_DST`) so one allocation serves the seed
    /// read and the write-back: the two halves of a frame's transport address the same page range,
    /// and importing it twice would double the `vkAllocateMemory` count and the cache pressure for no
    /// gain.
    ///
    /// `fmt` is the RENDER TARGET's format and `need` the bytes the copy will touch starting at
    /// `addr` — both are what make this safe for a target that is not 4 bytes per pixel. The wire
    /// carries fp16 and fp32 colour targets (a GLES3 FBO; `vkcube` renders into an fp16 one), and for
    /// those the caller's `len` and this function's alignment rule both scale with the texel:
    /// `vkCmdCopyImageToBuffer` requires `bufferOffset` to be a multiple of the texel size, and the
    /// copy writes `w * h * texel` bytes — so a range sized or aligned for 4 bpp is half or a quarter
    /// of what the GPU actually DMAs. Short by that much, the write-back runs off the end of the
    /// guest's mapping and the device server dies inside the vendor driver rather than returning an
    /// error. Refusing here costs one copy through the staging path; guessing costs the process.
    fn import_scanout(
        &self,
        addr: usize,
        len: usize,
        fmt: vk::Format,
        need: u64,
    ) -> Option<(vk::Buffer, u64)> {
        if !self.tex_import_enabled || len == 0 {
            return None;
        }
        let align = self.host_ptr_align;
        if self.ext_mem_host.is_none() || align == 0 {
            return None;
        }
        // Block-compressed formats never rasterize, so a render target always has a plain texel size.
        let texel = match format_bpp(fmt) {
            0 => return None,
            n => n as u64,
        };
        if (len as u64) < need {
            log::error!(
                "scanout import refused: {len} bytes for a {fmt:?} target that copies {need} — \
                 falling back to the staged path (the caller sized the guest range for the wrong format)"
            );
            return None;
        }
        let base = addr & !(align as usize - 1);
        let off = (addr - base) as u64;
        // `bufferOffset` must be a multiple of the texel size — 4 for RGBA8, 8 for fp16, 16 for fp32.
        if !off.is_multiple_of(texel) {
            return None;
        }
        let span = (off + len as u64).div_ceil(align) * align;
        // **The rounding leaves the range the caller had validated.** `vkImportMemoryHostPointerInfoEXT`
        // demands a page-aligned pointer and a page-multiple size, so `base` moves DOWN and `span`
        // moves UP — and the device bounds-checked `[addr, addr+len)`, not `[base, base+span)`. Those
        // extra bytes at either end are, as far as anything here knows, not guest RAM at all.
        //
        // Reading them would be a fault. WRITING them is worse, and the write-back does exactly that:
        // `end_frame_cmd` points `vkCmdCopyImageToBuffer` at this buffer, so a span that runs off the
        // end of the guest's mapping has the GPU DMA into unmapped host memory — which is not a wrong
        // pixel, it is a device loss and every later frame in that process is blank.
        //
        // So the caller's contract is not "`[addr, addr+len)` is mapped" but "the range ROUNDED to
        // `import_align()` is mapped". `InfinigpuBackend::import_range` is what establishes that: it
        // rounds first and bounds-checks the rounded span, then hands back the unaligned pointer.
        // The rounding here reproduces that arithmetic exactly, so this lands inside what was checked.
        let key = (base, span);
        let mut imports = self.tex_imports.lock().unwrap_or_else(|e| e.into_inner());
        if !imports.contains_key(&key) {
            if imports.len() >= MAX_CACHED_TEX_IMPORTS {
                return None;
            }
            // SAFETY: the caller resolved `[addr, addr+len)` through `DmaTable::host_ptr`, which
            // bounds-checks it against one live mapping, and every import is forgotten whenever a
            // DMA remap could invalidate it.
            let ig = unsafe {
                self.import_guest_buffer_as(
                    base as *mut u8,
                    span,
                    vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                    true,
                )
            };
            match ig {
                Ok(v) => {
                    imports.insert(key, v);
                }
                Err(_) => return None,
            }
        }
        Some((imports.get(&key).expect("just inserted above").buffer, off))
    }

    /// Fix F: build the reusable upload command buffer + fence on first use.
    fn ensure_upload_ctx(&self) -> R<()> {
        let mut slot = self.upload_ctx.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() {
            return Ok(());
        }
        unsafe {
            let pool = self.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family),
                None,
            )?;
            let cmd = match self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            ) {
                Ok(v) => v[0],
                Err(e) => {
                    self.device.destroy_command_pool(pool, None);
                    return Err(e.into());
                }
            };
            /* No fence here, deliberately. The recorded uploads ride the FRAME's command buffer and
             * are waited on by the frame's fence (`take_upload_cmd` → the caller's single
             * `queue_submit`); this context owns no submit of its own. It used to carry a fence
             * "for the fallback", and that fallback was never written — a fence that is created,
             * destroyed, and never submitted or waited told the next reader the upload path
             * synchronises somewhere it does not. */
            *slot = Some(UploadCtx { pool, cmd, open: false, dirty: false });
        }
        Ok(())
    }

    /// Fix F: allocate + stage one cache-miss texture WITHOUT submitting — creates the device-local
    /// sampled image + view + sampler and a host-visible staging buffer filled with the pixels, but
    /// records no copy. [`Self::record_and_submit_uploads`] later records every pending copy + layout
    /// transition into one command buffer and submits ONCE (so K new textures cost one round-trip, not
    /// K). Returns a [`PendingTexUpload`] carrying the staging buffer (freed after the shared submit).
    /// Frees all partials on any error (no leak on the long-lived shared device).
    fn alloc_resident_texture(&self, tex: &Texture, slot: TexSlot, key: u64) -> R<PendingTexUpload> {
        let dev = &self.device;
        let (w, h) = (tex.width, tex.height);
        let mut staging = vk::Buffer::null();
        let mut staging_mem = vk::DeviceMemory::null();
        let mut image = vk::Image::null();
        let mut image_mem = vk::DeviceMemory::null();
        let mut view = vk::ImageView::null();
        let mut sampler = vk::Sampler::null();
        // The guest's own pages as the copy source, when they can be — then no staging buffer is
        // built and no host byte moves. `None` ⇒ the classic staged upload below.
        let imported = self.import_texture_src(tex);
        let mut build = || -> R<PendingTexUpload> {
            unsafe {
                // Staging buffer (host-visible|coherent), filled with the pixels — SKIPPED entirely
                // when the guest's own pages can be the copy source, which is the whole point: no
                // buffer, no allocation, no mapping, and no memcpy of the pixels.
                if imported.is_none() {
                    staging = dev.create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(tex.rgba.len() as u64)
                            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                            .sharing_mode(vk::SharingMode::EXCLUSIVE),
                        None,
                    )?;
                    let sreq = dev.get_buffer_memory_requirements(staging);
                    staging_mem = dev.allocate_memory(
                        &vk::MemoryAllocateInfo::default().allocation_size(sreq.size).memory_type_index(
                            self.find_mem(
                                sreq.memory_type_bits,
                                vk::MemoryPropertyFlags::HOST_VISIBLE
                                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                            )?,
                        ),
                        None,
                    )?;
                    dev.bind_buffer_memory(staging, staging_mem, 0)?;
                    let ptr =
                        dev.map_memory(staging_mem, 0, tex.rgba.len() as u64, vk::MemoryMapFlags::empty())?;
                    std::ptr::copy_nonoverlapping(tex.rgba.as_ptr(), ptr as *mut u8, tex.rgba.len());
                    dev.unmap_memory(staging_mem);
                }

                // Device-local sampled image (populated later by the shared upload submit); ABI 0.16:
                // in the texture's own format, not fixed RGBA8.
                image = dev.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(tex.format)
                        .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )?;
                let ireq = dev.get_image_memory_requirements(image);
                image_mem = dev.allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(ireq.size).memory_type_index(
                        self.find_mem(ireq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                    ),
                    None,
                )?;
                dev.bind_image_memory(image, image_mem, 0)?;
                // ABI 0.20: the guest's VkImageViewCreateInfo::components. All-IDENTITY (the zero
                // mapping) is the unswizzled pre-0.20 view; a non-identity one is how GL_ALPHA /
                // GL_LUMINANCE emulation and `A = ONE` for an alpha-less texture reach the sampler.
                // `tex_key` folds it in, so a second view of the same pixels with a different swizzle
                // is a distinct cache entry rather than a hit on this one.
                view = dev.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(tex.format)
                        .components(tex.swizzle)
                        .subresource_range(color_range()),
                    None,
                )?;
                // ABI 0.29: magnification and minification are INDEPENDENT (GL's MIN/MAG filters
                // are separate, and `(LINEAR min, NEAREST mag)` is the ordinary downscale pairing).
                let (mag_filter, min_filter) = map_sampler_filters(&tex.sampler);
                // ABI 0.21: U and V get their OWN modes (a `(REPEAT_s, CLAMP_TO_EDGE_t)` sampler is
                // real content, not a corner case). W mirrors U — see `map_sampler_address`: these
                // images are 2D-only, so no sampler here ever evaluates an R coordinate.
                let (addr_u, addr_v, border_color) = map_sampler_address(&tex.sampler);
                sampler = dev.create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(mag_filter)
                        .min_filter(min_filter)
                        .address_mode_u(addr_u)
                        .address_mode_v(addr_v)
                        .address_mode_w(addr_u)
                        .border_color(border_color),
                    None,
                )?;

                let bytes = (ireq.size as usize).max(tex.rgba.len());
                Ok(PendingTexUpload {
                    slot,
                    key,
                    image,
                    image_mem,
                    view,
                    sampler,
                    staging,
                    staging_mem,
                    // Read the guest's pages where we can, our own staging buffer where we cannot.
                    src: imported.map_or(staging, |(b, _)| b),
                    src_offset: imported.map_or(0, |(_, o)| o),
                    width: w,
                    height: h,
                    row_texels: buffer_row_length_for(tex.format, tex.row_pitch),
                    bytes,
                    // Overwritten by the caller for an identity-keyed miss; a content-keyed entry
                    // wants no stamp, because for it the key already is the content.
                    content: None,
                })
            }
        };
        build().inspect_err(|_| {
            unsafe {
                if sampler != vk::Sampler::null() {
                    dev.destroy_sampler(sampler, None);
                }
                if view != vk::ImageView::null() {
                    dev.destroy_image_view(view, None);
                }
                if image != vk::Image::null() {
                    dev.destroy_image(image, None);
                }
                if image_mem != vk::DeviceMemory::null() {
                    dev.free_memory(image_mem, None);
                }
                if staging != vk::Buffer::null() {
                    dev.destroy_buffer(staging, None);
                }
                if staging_mem != vk::DeviceMemory::null() {
                    dev.free_memory(staging_mem, None);
                }
            }
        })
    }

    /// Fix F: record every pending miss's staging→image copy + layout transitions into the single
    /// reusable upload command buffer and submit it ONCE (leaving each image `SHADER_READ_ONLY_OPTIMAL`
    /// and sampleable by the frame submit that follows), so a frame that introduces K new textures
    /// pays one GPU round-trip instead of K blocking ones. The caller frees the staging buffers and
    /// commits the resident images after this returns.
    ///
    /// `refresh` rides the SAME command buffer and the same single submit: an identity-keyed texture
    /// whose pixels changed needs exactly the copy a miss needs, just into an image that already
    /// exists. Sharing the submit is what keeps a moving desktop at one GPU round-trip per frame no
    /// matter how many of its windows redrew.
    fn record_and_submit_uploads(
        &self,
        pending: &[PendingTexUpload],
        refresh: &[PendingTexRefresh],
    ) -> R<()> {
        self.ensure_upload_ctx()?;
        let dev = &self.device;
        let mut ctx_guard = self.upload_ctx.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = ctx_guard.as_mut().expect("ensure_upload_ctx built it");
        // Open the batch's upload command buffer on first use. It is NOT submitted here: it is handed
        // to the frame's own `vkQueueSubmit` alongside the frame command buffer, so a batch that
        // touches K textures across its segments costs zero extra round trips instead of up to one
        // per segment. Ordering is Vulkan's own: command buffers in one submission execute in
        // submission order, and the TRANSFER->FRAGMENT_SHADER barrier each copy ends with reaches
        // forward into the frame buffer that follows it in the same batch.
        if !ctx.open {
            unsafe {
                dev.reset_command_pool(ctx.pool, vk::CommandPoolResetFlags::empty())?;
                dev.begin_command_buffer(
                    ctx.cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
            }
            ctx.open = true;
        }
        // Both flags settled BEFORE the recording closure exists, and the command-buffer handle taken
        // by value: the closure then borrows nothing from the guard, so the guard can stay held for
        // the whole function instead of being re-locked at the end — which is what a first cut here
        // did, and it deadlocked on the very mutex it was still holding.
        ctx.dirty = true;
        let cmd = ctx.cmd;
        // One copy, recorded identically for a brand-new image and for a re-uploaded one. `src_stage`
        // /`src_access` are the only difference: a fresh image has no prior reader, a resident one was
        // sampled by the previous frame. The old layout is `UNDEFINED` either way — the copy covers
        // the whole image, so there is nothing in it worth preserving, and asking the driver to
        // preserve it would only cost a decompress.
        let record_copy = |image: vk::Image,
                           staging: vk::Buffer,
                           src_offset: u64,
                           width: u32,
                           height: u32,
                           row_texels: u32,
                           src_stage: vk::PipelineStageFlags,
                           src_access: vk::AccessFlags| unsafe {
            let to_dst = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_access_mask(src_access)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .image(image)
                .subresource_range(color_range());
            dev.cmd_pipeline_barrier(
                cmd,
                src_stage,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
            let region = vk::BufferImageCopy::default()
                // Non-zero when the source is the guest's own imported pages: the import covers a
                // whole page range and the pixels start somewhere inside it.
                .buffer_offset(src_offset)
                // ABI 0.27: read the staging buffer at the guest's row stride. `0` is Vulkan's own
                // "derive it from imageExtent.width", i.e. tightly packed — so a packed texture
                // records byte-for-byte the region it always did.
                .buffer_row_length(row_texels)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D { width, height, depth: 1 });
            dev.cmd_copy_buffer_to_image(
                cmd,
                staging,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            let to_read = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .image(image)
                .subresource_range(color_range());
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_read],
            );
        };
        {
            for p in pending {
                record_copy(
                    p.image,
                    p.src,
                    p.src_offset,
                    p.width,
                    p.height,
                    p.row_texels,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::AccessFlags::empty(),
                );
            }
            for r in refresh {
                record_copy(
                    r.image,
                    r.staging,
                    r.src_offset,
                    r.width,
                    r.height,
                    r.row_texels,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::SHADER_READ,
                );
            }
        }
        Ok(())
    }

    /// End the batch's upload command buffer, if anything was recorded into it, so the caller can
    /// submit it in the SAME `vkQueueSubmit` as the frame. `None` ⇒ nothing to upload this batch.
    fn take_upload_cmd(&self) -> Option<vk::CommandBuffer> {
        let mut g = self.upload_ctx.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = g.as_mut()?;
        if !ctx.dirty {
            return None;
        }
        // A failure here leaves the buffer unusable, so drop it from this frame rather than submit a
        // half-recorded one; the next frame reopens it and re-records what it needs.
        let ok = unsafe { self.device.end_command_buffer(ctx.cmd) }.is_ok();
        ctx.open = false;
        ctx.dirty = false;
        ok.then_some(ctx.cmd)
    }

    /// Mark every resident texture's freshness stamp UNKNOWN, forcing a re-upload on next sight.
    ///
    /// Uploads now ride the frame's own submission, so a stamp is written when the copy is RECORDED,
    /// not when it has run. That is fine for a frame that reaches its fence and worthless for one
    /// that does not: the images then hold the previous frame while their entries claim this one, and
    /// the next lookup that legitimately hashes to the old content would take it as a hit and sample
    /// pixels that never arrived. A failed frame submit is rare and already serious, so the blunt
    /// answer — distrust every stamp — is the right trade against carrying a per-frame list purely
    /// for this case.
    fn poison_all_tex_stamps(&self) {
        let mut c = self.tex_cache.lock().unwrap_or_else(|e| e.into_inner());
        for r in c.map.values_mut() {
            r.content = None;
        }
    }

    /// Free every staging buffer whose copy the frame fence has now covered. See
    /// [`Self::upload_retire`]; normally a no-op, because the guest's pages are imported.
    fn retire_upload_staging(&self) {
        let taken: Vec<_> =
            std::mem::take(&mut *self.upload_retire.lock().unwrap_or_else(|e| e.into_inner()));
        for (b, m) in taken {
            unsafe {
                self.device.destroy_buffer(b, None);
                self.device.free_memory(m, None);
            }
        }
    }

    /// Write one texture's `(view, sampler)` into the slot the SHADER declared — the single place both
    /// the per-frame upload and the Fix-F resident cache go through, so the two can never disagree.
    ///
    /// `slot.combined` ⇒ ONE `COMBINED_IMAGE_SAMPLER` write carrying BOTH the view and the sampler
    /// (zink's shape: `layout(set = 2, binding = 128) uniform sampler2D`). Otherwise the historical
    /// pair, `SAMPLED_IMAGE@slot.binding` + `SAMPLER@slot.binding + 1` — the routing already checked
    /// that the shaders really declare that sampler, so neither write can hit an undeclared binding.
    /// The image is `SHADER_READ_ONLY_OPTIMAL` by the time the draw samples it (resident images
    /// already are; a per-frame one is transitioned earlier in the same command buffer).
    fn write_texture_descriptor(&self, slot: TexSlot, view: vk::ImageView, sampler: vk::Sampler) {
        unsafe {
            if slot.combined {
                let info = [vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .sampler(sampler)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                let writes = [vk::WriteDescriptorSet::default()
                    .dst_set(slot.set)
                    .dst_binding(slot.binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&info)];
                self.device.update_descriptor_sets(&writes, &[]);
                return;
            }
            let img_info = [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let smp_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(slot.set)
                    .dst_binding(slot.binding)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&img_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(slot.set)
                    .dst_binding(slot.binding.saturating_add(1))
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&smp_info),
            ];
            self.device.update_descriptor_sets(&writes, &[]);
        }
    }

    /// Phase-2c: the descriptor-set layouts for a [`DescriptorSig`] — one per set index, `[i]` being
    /// set `i` — built from the reflected resources VERBATIM (including a `COMBINED_IMAGE_SAMPLER`
    /// where zink asked for one) and cached by signature hash.
    ///
    /// The vector is `max(set) + 1` long, not "one entry per populated set": a pipeline layout's sets
    /// are positional, so a signature that only touches sets 0 and 2 still needs an entry at 1. Those
    /// gaps get a real but EMPTY layout (zero bindings — legal, and one instance is shared by every
    /// gap in every signature), which is what lets the record path bind the whole run in one call at
    /// `first_set = 0`.
    fn desc_set_layouts(&self, sig: &DescriptorSig) -> R<Vec<vk::DescriptorSetLayout>> {
        let mut guard = self.desc_set_layouts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = guard.map.get(&sig.hash) {
            return Ok(v.clone());
        }
        // Bound the cache: a well-behaved app uses a handful of signatures; an adversarial guest
        // sending endless unique layouts must not grow this without limit. Evict-all past the cap
        // (mirrors the pipeline-cache posture) — layouts rebuild on demand.
        const MAX_DESC_SET_LAYOUTS: usize = 64;
        if guard.map.len() >= MAX_DESC_SET_LAYOUTS {
            unsafe { guard.clear(&self.device) };
        }
        // Once per NEW signature (this is the miss path), so the reflected layout is verifiable from
        // the log alone — the only view a headless host has of what it bound.
        log::info!(
            "[DESC] sets={} res={:?} ({})",
            sig.sets,
            sig.res
                .iter()
                .map(|r| (r.set, r.binding, r.ty, r.count, r.stages))
                .collect::<Vec<_>>(),
            if sig.reflected { "reflected" } else { "legacy set-0 synthesis" }
        );
        // Group the reflected resources by set index; a set with no resources keeps an empty group.
        let n = sig.sets as usize;
        let mut per_set: Vec<Vec<vk::DescriptorSetLayoutBinding>> = vec![Vec::new(); n];
        for r in &sig.res {
            // `sig.sets` is max(set)+1, so this always hits; the guard is defense-in-depth.
            let Some(group) = per_set.get_mut(r.set as usize) else {
                continue;
            };
            group.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(r.binding)
                    .descriptor_type(r.ty)
                    .descriptor_count(r.count)
                    .stage_flags(r.stages),
            );
        }
        let mut out: Vec<vk::DescriptorSetLayout> = Vec::with_capacity(n);
        for bindings in &per_set {
            let sl = if bindings.is_empty() {
                // Gap index: build the shared empty layout on first need and reuse it forever after.
                if guard.empty == vk::DescriptorSetLayout::null() {
                    let e = unsafe {
                        self.device.create_descriptor_set_layout(
                            &vk::DescriptorSetLayoutCreateInfo::default(),
                            None,
                        )?
                    };
                    guard.owned.push(e);
                    guard.empty = e;
                }
                guard.empty
            } else {
                let sl = unsafe {
                    self.device.create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings),
                        None,
                    )?
                };
                // Registered as owned the instant it exists, so an error on a LATER set index leaves
                // it tracked for teardown rather than leaked (the signature just isn't cached).
                guard.owned.push(sl);
                sl
            };
            out.push(sl);
        }
        guard.map.insert(sig.hash, out.clone());
        Ok(out)
    }

    /// Phase-2c: upload `tex`'s pixels into a per-submit [`TextureGpu`] — a filled host-visible staging
    /// buffer, a device-local sampled image (still UNDEFINED; the record path copies + layout-transitions
    /// it), a view, and a sampler from `tex.sampler`. Writes the descriptors into the `(set, binding,
    /// combined)` slot the SHADER declared (see [`Self::write_texture_descriptor`]) — the set may also
    /// hold a UBO. Frees every partial allocation on any error. Destroyed after the submit fence.
    fn upload_texture_into(&self, tex: &Texture, slot: TexSlot) -> R<TextureGpu> {
        let dev = &self.device;
        let (w, h) = (tex.width, tex.height);
        // ABI 0.16: the texel size follows tex.format (RGBA8 ⇒ 4). Fail-closed on an unknown format
        // (format_bpp returns 4 for unknown, but the device decoder already rejected an unknown wire tag,
        // so a bad format here would only be a caller bug — the size check still guards it).
        // ABI 0.25: block-aware, so a BC4/BC5 texture is sized ceil(w/4)*ceil(h/4)*block rather than
        // w*h*(a bytes-per-pixel it does not have). Zero ⇒ unknown format ⇒ rejected below.
        // ABI 0.27: sized at the guest's ROW PITCH, exactly as the cached path is. A client window's
        // buffer is padded — the device's own note says "that is not an edge case, it is every
        // window" — so a packed-only expectation rejected every real window here.
        let expected = usize::try_from(image_bytes_pitched_for(tex.format, w, h, tex.row_pitch))
            .ok()
            .filter(|n| *n != 0);
        if w == 0 || h == 0 || w > 16384 || h > 16384 || expected != Some(tex.rgba.len()) {
            return Err(format!("bad texture {w}x{h} fmt {:?} ({} bytes)", tex.format, tex.rgba.len()).into());
        }
        // Track partial allocations so any early return frees exactly what was built (no leak on the
        // long-lived shared device). The pool/set are the caller's (build_frame_descriptors) — not ours.
        let mut staging = vk::Buffer::null();
        let mut staging_mem = vk::DeviceMemory::null();
        let mut image = vk::Image::null();
        let mut image_mem = vk::DeviceMemory::null();
        let mut view = vk::ImageView::null();
        let mut sampler = vk::Sampler::null();
        let mut build = || -> R<TextureGpu> {
            unsafe {
                // Staging buffer (host-visible|coherent), filled with the pixels.
                staging = dev.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(tex.rgba.len() as u64)
                        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )?;
                let sreq = dev.get_buffer_memory_requirements(staging);
                staging_mem = dev.allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(sreq.size).memory_type_index(
                        self.find_mem(
                            sreq.memory_type_bits,
                            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )?,
                    ),
                    None,
                )?;
                dev.bind_buffer_memory(staging, staging_mem, 0)?;
                let ptr = dev.map_memory(staging_mem, 0, tex.rgba.len() as u64, vk::MemoryMapFlags::empty())?;
                std::ptr::copy_nonoverlapping(tex.rgba.as_ptr(), ptr as *mut u8, tex.rgba.len());
                dev.unmap_memory(staging_mem);

                // Device-local sampled image (ABI 0.16: in the texture's own format, not fixed RGBA8).
                image = dev.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(tex.format)
                        .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )?;
                let ireq = dev.get_image_memory_requirements(image);
                image_mem = dev.allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(ireq.size).memory_type_index(
                        self.find_mem(ireq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                    ),
                    None,
                )?;
                dev.bind_image_memory(image, image_mem, 0)?;
                // ABI 0.20: the guest's VkImageViewCreateInfo::components (see the resident-cache
                // path); all-IDENTITY reproduces the pre-0.20 unswizzled view exactly.
                view = dev.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(tex.format)
                        .components(tex.swizzle)
                        .subresource_range(color_range()),
                    None,
                )?;
                // ABI 0.29: magnification and minification are INDEPENDENT (GL's MIN/MAG filters
                // are separate, and `(LINEAR min, NEAREST mag)` is the ordinary downscale pairing).
                let (mag_filter, min_filter) = map_sampler_filters(&tex.sampler);
                // ABI 0.21: U and V get their OWN modes (a `(REPEAT_s, CLAMP_TO_EDGE_t)` sampler is
                // real content, not a corner case). W mirrors U — see `map_sampler_address`: these
                // images are 2D-only, so no sampler here ever evaluates an R coordinate.
                let (addr_u, addr_v, border_color) = map_sampler_address(&tex.sampler);
                sampler = dev.create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(mag_filter)
                        .min_filter(min_filter)
                        .address_mode_u(addr_u)
                        .address_mode_v(addr_v)
                        .address_mode_w(addr_u)
                        .border_color(border_color),
                    None,
                )?;

                // Write into the slot the shaders declared — one COMBINED_IMAGE_SAMPLER (zink) or the
                // SAMPLED_IMAGE + SAMPLER pair — sharing the resident cache's write path.
                self.write_texture_descriptor(slot, view, sampler);
                Ok(TextureGpu {
                    staging,
                    staging_mem,
                    image,
                    image_mem,
                    view,
                    sampler,
                    width: w,
                    height: h,
                    row_texels: buffer_row_length_for(tex.format, tex.row_pitch),
                })
            }
        };
        build().inspect_err(|_| {
            // Free whatever was built (skip nulls), in dependency-safe order.
            unsafe {
                if sampler != vk::Sampler::null() {
                    dev.destroy_sampler(sampler, None);
                }
                if view != vk::ImageView::null() {
                    dev.destroy_image_view(view, None);
                }
                if image != vk::Image::null() {
                    dev.destroy_image(image, None);
                }
                if image_mem != vk::DeviceMemory::null() {
                    dev.free_memory(image_mem, None);
                }
                if staging != vk::Buffer::null() {
                    dev.destroy_buffer(staging, None);
                }
                if staging_mem != vk::DeviceMemory::null() {
                    dev.free_memory(staging_mem, None);
                }
            }
        })
    }

    /// Phase-2c: build this submit's descriptor sets from the forwarded resources, each written at the
    /// `(set, binding)` its own shader declared (`sig`), and each set allocated from the matching entry
    /// of `set_layouts` (built by [`Self::desc_set_layouts`] from the same signature).
    ///
    /// The routing is the fix for the black desktop. A forwarded UBO/SSBO goes to the unique reflected
    /// resource of that type at its binding; a forwarded texture goes to the reflected sampler slot at
    /// the SAME INDEX. **Both sides sort by `(set, binding)`**: the guest emits its textures in
    /// ascending `(set, binding)` order and the host consumes the reflected sampler slots in that same
    /// order, which is the entire contract — the wire carries no set index at all. Consequently
    /// [`Geometry::tex_binding`] is IGNORED whenever reflection succeeded; the old `base + 2i`
    /// assumption is exactly what broke zink, whose combined samplers are consecutive by 1
    /// (128, 129, 130). A resource with no reflected home is reported and dropped, never guessed at.
    ///
    /// Frees partials on any error.
    fn build_frame_descriptors(
        &self,
        uniforms: &[UniformBlock],
        storage: Option<&StorageBlock>,
        textures: &[Texture],
        sig: &DescriptorSig,
        set_layouts: &[vk::DescriptorSetLayout],
        memo: &mut HashMemo,
    ) -> R<FrameDescriptors> {
        let dev = &self.device;
        // Reject a degenerate/oversized UBO before allocating anything (mirrors the device decode cap).
        for u in uniforms {
            if u.bytes.is_empty() || u.bytes.len() > 65536 {
                return Err(format!("bad uniform block ({} bytes)", u.bytes.len()).into());
            }
        }
        // Same for the SSBO, but with the far-larger storage cap (mirrors the device decode).
        if let Some(s) = storage {
            if s.bytes.is_empty() || s.bytes.len() > MAX_SSBO_BYTES {
                return Err(format!("bad storage block ({} bytes)", s.bytes.len()).into());
            }
        }
        if textures.len() > MAX_TEXTURES {
            return Err(format!("too many textures ({} > {MAX_TEXTURES})", textures.len()).into());
        }
        // A signature with no sets can't produce anything to bind; the caller only ever gets one from
        // `desc_sig_of`, which never returns an empty signature — so this is defense-in-depth.
        if set_layouts.is_empty() || sig.res.is_empty() {
            return Err("descriptor signature declares no sets".into());
        }
        // Null unless the arena declined this signature and a per-segment pool had to be built.
        let mut pool = vk::DescriptorPool::null();
        // Track every FALLBACK-allocated buffer/memory in Vecs (ABI 0.14 multi-UBO; the SSBO's
        // fallback goes here too) so the outer error path frees them all; on success FrameDescriptors
        // owns the equivalent UniformGpu Vec (handles are Copy, so the tracking Vecs just drop without
        // a double-free). Arena-served ranges appear in neither — the arena keeps them across submits.
        let mut ubo_bufs: Vec<vk::Buffer> = Vec::new();
        let mut ubo_mems: Vec<vk::DeviceMemory> = Vec::new();
        let mut build = || -> R<FrameDescriptors> {
            unsafe {
                // ONE allocate for every set the layout declares — gap indices included, since they
                // come from the shared EMPTY layout — so the record path binds the whole run in a
                // single `cmd_bind_descriptor_sets` at first_set 0.
                //
                // From the persistent pools when they can serve it (the steady state: no
                // `vkCreateDescriptorPool` and no `vkDestroyDescriptorPool` per segment at all).
                // When they decline, build a pool sized exactly for THIS signature and destroy it
                // after the fence, which is what every segment used to do unconditionally.
                let sets = match self.arena_alloc_sets(set_layouts) {
                    Some(sets) => sets,
                    None => {
                        // Pool sizes come from the REFLECTED types, not from what this draw happens
                        // to forward: the layouts we allocate from declare everything the shaders
                        // declare (a COMBINED_IMAGE_SAMPLER for zink, an image + a sampler for the
                        // split shape), and `vkAllocateDescriptorSets` fails OUT_OF_POOL_MEMORY if
                        // the pool lacks a size for a declared type — even one nothing is ever
                        // written into.
                        let mut tally: Vec<(vk::DescriptorType, u32)> = Vec::new();
                        for r in &sig.res {
                            match tally.iter().position(|(t, _)| *t == r.ty) {
                                Some(i) => tally[i].1 = tally[i].1.saturating_add(r.count),
                                None => tally.push((r.ty, r.count)),
                            }
                        }
                        let sizes: Vec<vk::DescriptorPoolSize> = tally
                            .iter()
                            .map(|&(ty, n)| {
                                vk::DescriptorPoolSize::default().ty(ty).descriptor_count(n.max(1))
                            })
                            .collect();
                        pool = dev.create_descriptor_pool(
                            &vk::DescriptorPoolCreateInfo::default()
                                .max_sets(set_layouts.len() as u32)
                                .pool_sizes(&sizes),
                            None,
                        )?;
                        dev.allocate_descriptor_sets(
                            &vk::DescriptorSetAllocateInfo::default()
                                .descriptor_pool(pool)
                                .set_layouts(set_layouts),
                        )?
                    }
                };
                // Route a forwarded BUFFER resource to the set the shaders declared it in. The legacy
                // synthesis declares every forwarded resource at (set 0, its own binding), so on an
                // unreflected signature this always resolves to set 0 — exactly the previous
                // behaviour. A miss can therefore only mean a REFLECTED signature whose shaders don't
                // declare this binding at all, and then there is no set-0 fallback worth taking: the
                // layout has no such binding and Vulkan rejects a write to one. Drop it and say so.
                // (`sets` is a parameter, not a capture, so this closure never borrows it past its
                // own call.)
                let route = |sets: &[vk::DescriptorSet],
                             ty: vk::DescriptorType,
                             binding: u32,
                             want: Option<u32>,
                             what: &str|
                 -> Option<(u32, vk::DescriptorSet)> {
                    let Some(set_ix) = sig.buffer_set(ty, binding, want) else {
                        if desc_report_due() {
                            log::error!(
                                "[DESC] UNMATCHED {what} binding={binding}: no {ty:?} declared in any set — dropped"
                            );
                        }
                        return None;
                    };
                    match sets.get(set_ix as usize) {
                        // The set INDEX comes back too, so the seal below can record which
                        // (set, binding) was actually written rather than just the binding number.
                        Some(&d) => Some((set_ix, d)),
                        None => {
                            if desc_report_due() {
                                log::error!(
                                    "[DESC] UNMATCHED {what} binding={binding}: set {set_ix} is outside the {} allocated sets — dropped",
                                    sets.len()
                                );
                            }
                            None
                        }
                    }
                };

                // UBOs first: one host-visible|coherent UNIFORM_BUFFER per binding (ABI 0.14 multi-UBO —
                // zink's fixed-function VS reads an MVP@0 while the FS reads a colour@4). Each is tracked
                // in ubo_bufs/ubo_mems the instant it is created (before the next fallible call) so the
                // outer error path frees a partial. Nothing after this can fail before the texture, which
                // self-cleans on error.
                // Which declared buffer bindings actually received a write — the seal below fills
                // in every declared one that did NOT (same undefined-descriptor hazard as the
                // samplers, just read as numbers instead of texels).
                // Keyed by (SET, type, binding), not (type, binding). The set index is load-bearing:
                // zink puts the per-stage default uniform block in the push set (set 0, binding =
                // stage, so VS=0 and FS=4) and user uniform blocks in set 1 at
                // stage*PIPE_MAX_CONSTANT_BUFFERS + index — so a program can genuinely declare
                // UNIFORM_BUFFER at BOTH (0,4) and (1,4). The wire carries only the binding number, so
                // both arrive as 4 and `route` sends both to the lowest declaring set. Recording just
                // the binding then suppressed the zero-seal for the OTHER set's declaration, leaving a
                // descriptor the shader statically reads completely unwritten — and since the arena
                // serves sets from a pool that lives for the whole process, that slot holds whatever
                // descriptor the same offset held on an earlier frame: a live buffer from another
                // draw, read as a uniform block. This is the same hazard the sampler side was already
                // fixed for (`claim` is indexed by slot POSITION precisely so two slots sharing a
                // binding number in different sets stay distinct); the buffer side had not been.
                let mut written_bufs: Vec<(u32, vk::DescriptorType, u32)> = Vec::new();
                let mut ubos: Vec<UniformGpu> = Vec::with_capacity(uniforms.len());
                // One suballocation out of the persistent arena per uniform block, or — when the
                // arena declines — the historical fresh buffer + `vkAllocateMemory` + map, tracked
                // for the post-fence free. Returns the `(buffer, offset)` the descriptor names and
                // the host pointer the bytes go to.
                let stage = |len: usize,
                             usage: vk::BufferUsageFlags,
                             ubo_bufs: &mut Vec<vk::Buffer>,
                             ubo_mems: &mut Vec<vk::DeviceMemory>,
                             owned: &mut Option<UniformGpu>|
                 -> R<(vk::Buffer, u64, *mut u8)> {
                    if let Some((buf, off, ptr)) = self.arena_alloc(len as u64) {
                        return Ok((buf, off, ptr));
                    }
                    let buf = dev.create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(len as u64)
                            .usage(usage)
                            .sharing_mode(vk::SharingMode::EXCLUSIVE),
                        None,
                    )?;
                    ubo_bufs.push(buf);
                    let req = dev.get_buffer_memory_requirements(buf);
                    let mem = dev.allocate_memory(
                        &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(
                            self.find_mem(
                                req.memory_type_bits,
                                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                            )?,
                        ),
                        None,
                    )?;
                    ubo_mems.push(mem);
                    dev.bind_buffer_memory(buf, mem, 0)?;
                    // Left mapped: `vkFreeMemory` implicitly unmaps, and the mapping is only ever
                    // touched below, before the submit that reads it.
                    let ptr = dev.map_memory(mem, 0, len as u64, vk::MemoryMapFlags::empty())?;
                    *owned = Some(UniformGpu { buffer: buf, mem });
                    Ok((buf, 0, ptr as *mut u8))
                };
                for u in uniforms {
                    let mut owned = None;
                    let (buf, off, ptr) = stage(
                        u.bytes.len(),
                        vk::BufferUsageFlags::UNIFORM_BUFFER,
                        &mut ubo_bufs,
                        &mut ubo_mems,
                        &mut owned,
                    )?;
                    std::ptr::copy_nonoverlapping(u.bytes.as_ptr(), ptr, u.bytes.len());
                    // Owned from here on, so skipping the write below can never leak the buffer.
                    // (Arena-served ranges have no owner — the arena keeps them.)
                    ubos.extend(owned);
                    if let Some((set_ix, dst)) = route(&sets, vk::DescriptorType::UNIFORM_BUFFER, u.binding, u.set, "ubo") {
                        let binfo = [vk::DescriptorBufferInfo::default()
                            .buffer(buf)
                            .offset(off)
                            .range(u.bytes.len() as u64)];
                        let writes = [vk::WriteDescriptorSet::default()
                            .dst_set(dst)
                            .dst_binding(u.binding)
                            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                            .buffer_info(&binfo)];
                        dev.update_descriptor_sets(&writes, &[]);
                        written_bufs.push((set_ix, vk::DescriptorType::UNIFORM_BUFFER, u.binding));
                    }
                }

                // SSBO next — identical to the UBO block but STORAGE_BUFFER, read-only, bound at offset 0
                // (sidesteps minStorageBufferOffsetAlignment). No barrier: host-coherent + read-only.
                let ssbo = if let Some(s) = storage {
                    // Arena first, exactly as the UBOs above; the fallback still allocates its own
                    // buffer+memory and is freed after the fence. A storage block is bump-allocated
                    // fresh within the frame, so one segment's shader writes can never be read by
                    // another's — and every byte is overwritten from the wire before any read.
                    let mut owned = None;
                    let (sbuf, soff, sptr) = stage(
                        s.bytes.len(),
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                        &mut ubo_bufs,
                        &mut ubo_mems,
                        &mut owned,
                    )?;
                    std::ptr::copy_nonoverlapping(s.bytes.as_ptr(), sptr, s.bytes.len());
                    // A fallback storage allocation is freed after the fence through the SAME list
                    // as the uniforms (`UniformGpu::destroy` and `StorageGpu::destroy` are the same
                    // two calls) — one owner, so the error arm's `ubo_bufs`/`ubo_mems` tracking and
                    // the success path's `ubos` can never both free it.
                    ubos.extend(owned);
                    // Same routing as the UBO: the set the shaders declared this binding in.
                    if let Some((set_ix, dst)) = route(&sets, vk::DescriptorType::STORAGE_BUFFER, s.binding, None, "ssbo") {
                        let binfo = [vk::DescriptorBufferInfo::default()
                            .buffer(sbuf)
                            .offset(soff)
                            .range(s.bytes.len() as u64)];
                        let writes = [vk::WriteDescriptorSet::default()
                            .dst_set(dst)
                            .dst_binding(s.binding)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&binfo)];
                        dev.update_descriptor_sets(&writes, &[]);
                        written_bufs.push((set_ix, vk::DescriptorType::STORAGE_BUFFER, s.binding));
                    }
                    // Nothing separately owned: an arena range belongs to the arena and a fallback
                    // one is already in `ubos`. The field stays for the API's shape.
                    None
                } else {
                    None
                };

                // Seal every DECLARED buffer binding the wire did not carry with a zeroed 256-byte
                // buffer. Same rule as the sampler padding above: a descriptor the shaders declare
                // and read but nothing writes is undefined, and the recycled pool memory makes that
                // "undefined" the previous draw's buffer — a wrong MVP or a wrong colour block that
                // varies frame to frame. Zeros are the deterministic, debuggable default.
                // Iterated by reference: this used to clone the whole resource list per SEGMENT for
                // a loop that only reads it.
                for r in &sig.res {
                    if !matches!(
                        r.ty,
                        vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER
                    ) || written_bufs.contains(&(r.set, r.ty, r.binding))
                    {
                        continue;
                    }
                    let Some(&dst) = sets.get(r.set as usize) else { continue };
                    let uniform = r.ty == vk::DescriptorType::UNIFORM_BUFFER;
                    let usage = if uniform {
                        vk::BufferUsageFlags::UNIFORM_BUFFER
                    } else {
                        vk::BufferUsageFlags::STORAGE_BUFFER
                    };
                    // A uniform seal comes from the process-wide zero block: a shader cannot write a
                    // uniform buffer, so one shared instance reads as zero for every seal on every
                    // frame — which IS the guarantee. A storage seal gets its own zeroed range
                    // (arena or fallback), because a shader may write a storage buffer and a shared
                    // one would then stop being zero for the next reader.
                    let (buf, off) = match uniform.then(|| self.seal_buffer()).flatten() {
                        Some(b) => (b, 0),
                        None => {
                            let mut owned = None;
                            let (b, o, ptr) = stage(
                                SEAL_BYTES as usize,
                                usage,
                                &mut ubo_bufs,
                                &mut ubo_mems,
                                &mut owned,
                            )?;
                            std::ptr::write_bytes(ptr, 0, SEAL_BYTES as usize);
                            // Owned by `ubos` so the frame's teardown frees it exactly once.
                            ubos.extend(owned);
                            (b, o)
                        }
                    };
                    let binfo = [vk::DescriptorBufferInfo::default()
                        .buffer(buf)
                        .offset(off)
                        .range(SEAL_BYTES)];
                    let writes = [vk::WriteDescriptorSet::default()
                        .dst_set(dst)
                        .dst_binding(r.binding)
                        .descriptor_type(r.ty)
                        .buffer_info(&binfo)];
                    dev.update_descriptor_sets(&writes, &[]);
                    written_bufs.push((r.set, r.ty, r.binding));
                }

                // Textures: each forwarded texture goes to the reflected sampler declared at the SAME
                // (set, binding) the guest bound it at (ABI 0.19 — `Texture::desc_id`).
                //
                // It used to go to the sampler at the same POSITION: texture `i` → slot `i`, both sides
                // sorted by (set, binding), index `i` the only tie because the wire carried no set
                // index. That is a bijection assumption, and the two lists are not in bijection. The
                // guest gathers every texture bound in every bound set, but zink leaves sets bound
                // across draws, so a draw routinely forwards textures its pipeline never samples — and
                // ONE unsampled texture shifts every later one onto the wrong sampler. Measured live on
                // the GNOME desktop: the wallpaper's full-screen quad sampled the shell's 48x48 icon
                // atlas, magnified to 1920x1080 in place of the background; the lock screen's date label
                // sampled a foreign glyph atlas and rendered as a smear. Both sides had the "right"
                // texture, on the wrong sampler.
                //
                // And the gap is not an off-by-one — it is structural, because zink BAKES THE SHADER
                // STAGE INTO THE BINDING NUMBER. `zink_binding()` (zink_compiler.c) returns
                // `base * PIPE_MAX_SAMPLERS + index` for a COMBINED_IMAGE_SAMPLER, with `base` the
                // `gl_shader_stage` and `PIPE_MAX_SAMPLERS == 32`: a VERTEX sampler lands at `0 + index`
                // and a FRAGMENT sampler at `128 + index`. So a fragment shader sampling exactly ONE
                // texture declares it at binding 128, while the guest's (set, binding)-sorted list puts
                // any vertex-stage or low-binding texture first — and position handed the fragment
                // shader that one instead. It also means (set, binding) is UNIQUE per sampler within a
                // pipeline (stages cannot collide by construction), so an exact-match lookup is exactly
                // right and a duplicate among the forwarded textures is a guest bug, not a legal shape.
                //
                // `tex_binding + 2i` is what position replaced, and identity is what replaces position:
                // an unmatched forwarded texture is now DROPPED as the normal case (it is a texture this
                // pipeline does not sample) instead of being blamed on a shader that declares too few
                // slots. That report — "the shaders declare N bindable sampler slot(s) — dropped" —
                // fired 11 times in one live desktop log precisely because the normal case had been
                // classified as an error.
                let slots = sig.sampler_slots();
                // Resolve one reflected declaration into the concrete write target. `None` ⇒ nothing can
                // be written there: either the set index has no allocated descriptor set, or this is the
                // split SAMPLED_IMAGE@b + SAMPLER@b+1 shape whose SAMPLER the shaders never declared —
                // and writing an undeclared binding is a Vulkan error, not a graceful degradation.
                let resolved: Vec<Option<TexSlot>> = slots
                    .iter()
                    .map(|r| {
                        let set = *sets.get(r.set as usize)?;
                        let combined = r.ty == vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
                        if !combined && !sig.declares_sampler(r.set, r.binding.saturating_add(1)) {
                            return None;
                        }
                        Some(TexSlot { set, binding: r.binding, combined })
                    })
                    .collect();

                // Identity routing needs BOTH ends of the mapping to be real: a wire that carried the
                // identity, and slots that came from reflecting the actual shaders. When reflection
                // failed, `sig` is the legacy set-0 synthesis built FROM this very texture list at
                // `tex_binding + 2i` — those slot numbers are positional by construction and no guest
                // identity can match them, so that path stays positional. Same for a payload that
                // carries no identity at all (pre-0.19, or an in-process caller): position verbatim.
                let by_identity = sig.reflected && textures.iter().any(|t| t.desc_id.is_some());
                let SlotClaims { pick, claim, collided, anonymous } =
                    claim_sampler_slots(&slots, textures.iter().map(|t| t.desc_id), by_identity);

                // *** NEVER BIND A SET WITH A DECLARED-BUT-UNWRITTEN SAMPLER. ***
                // The layouts allocated above declare everything the SHADERS declare; the loop below
                // writes only what the WIRE carried. A slot no forwarded texture claimed is therefore
                // left untouched, and Vulkan leaves an unwritten descriptor a shader statically uses
                // UNDEFINED. The pool is created and destroyed per frame, so the driver hands back
                // recycled descriptor memory: the "undefined" content is literally the PREVIOUS
                // draw's image view. That is the whole item-6 tail — a full-screen background quad
                // sampling the dock's 70x1051 FBO stretched over 1920x1080, the clock's glyph slot
                // reading coloured noise in one session and a solid black block in the next, all
                // from one build. Pad the list so EVERY declared slot gets a real, deterministic
                // write; an opaque-white 1x1 is the same benign default the guest ICD and
                // `resolve_resid_textures` already substitute, and the resident cache uploads it
                // exactly once for the whole session. (Identity routing does NOT retire this: it
                // stops textures landing on the wrong slot, it cannot conjure one for a slot the
                // guest never bound — a half-rebuilt descriptor set still arrives short.)
                static WHITE_1X1: [u8; 4] = [255, 255, 255, 255];
                // The declared-but-unclaimed slots, in declaration order. An UNRESOLVABLE one is left
                // out rather than padded: its write would be exactly as invalid as the real one's.
                //
                // NOT truncated to `MAX_TEXTURES`. That cap is the wire's per-draw texture count, not
                // a bound on what a shader may DECLARE, and truncating here left every surplus slot
                // with no descriptor write at all — an unwritten descriptor the draw then samples,
                // which is precisely the undefined read this padding exists to prevent. Nothing
                // downstream needs the cap either: the pool sizes are tallied from the reflected
                // signature, so they already cover every declared slot, and the placeholders are all
                // the one shared 1x1 white image.
                let unclaimed: Vec<usize> = claim
                    .iter()
                    .enumerate()
                    .filter(|(s, c)| c.is_none() && resolved[*s].is_some())
                    .map(|(s, _)| s)
                    .collect();
                let mut tex_slots: Vec<Option<TexSlot>> =
                    Vec::with_capacity(textures.len() + unclaimed.len());
                tex_slots.extend(pick.iter().map(|p| p.and_then(|s| resolved[s])));
                // Only reallocate the texture list when there is actually something to append — the
                // common frame binds exactly what it declares and keeps borrowing the decoded slice.
                let padded: Vec<Texture<'_>> = if unclaimed.is_empty() {
                    Vec::new()
                } else {
                    if desc_report_due() {
                        log::error!(
                            "[DESC] UNCLAIMED sampler slot(s) {unclaimed:?}: the shaders declare {} and \
                             the wire's {} forwarded texture(s) claimed {} of them — padding the rest \
                             with 1x1 white (an unwritten slot would sample the previous draw's texture)",
                            slots.len(),
                            textures.len(),
                            claim.iter().filter(|c| c.is_some()).count()
                        );
                    }
                    let mut v = Vec::with_capacity(textures.len() + unclaimed.len());
                    v.extend_from_slice(textures);
                    for &s in &unclaimed {
                        v.push(Texture {
                            width: 1,
                            height: 1,
                            rgba: &WHITE_1X1,
                            format: vk::Format::R8G8B8A8_UNORM,
                            sampler: SamplerCfg::default(),
                            desc_id: Some((slots[s].set, slots[s].binding)),
                            // An unclaimed slot's placeholder samples one opaque-white texel; no
                            // swizzle can improve on that, and identity keeps it a single cache entry.
                            swizzle: vk::ComponentMapping::default(),
                            row_pitch: 0,
                            // No identity, and none wanted: these four bytes never change, so content
                            // addressing already gives every placeholder in the process one shared
                            // cache entry that is a hit forever. An identity could only split it.
                            ident: None,
                        });
                        tex_slots.push(resolved[s]);
                    }
                    v
                };
                let textures: &[Texture<'_>] = if padded.is_empty() { textures } else { &padded };
                // A forwarded texture with no declared sampler at its identity is NOT an error — it is
                // a texture this pipeline does not sample, left bound by zink from an earlier draw, and
                // dropping it is the entire point of routing by identity. Only report what identity
                // cannot explain: two textures claiming one slot, or a texture that arrived without an
                // identity in a frame where the others had one.
                if (collided > 0 || anonymous > 0) && desc_report_due() {
                    log::warn!(
                        "[DESC] {collided} texture(s) collided on an already-claimed (set, binding) and \
                         {anonymous} arrived without one, of {} forwarded — dropped (the shaders declare \
                         {} bindable sampler slot(s))",
                        pick.len(),
                        slots.len()
                    );
                }

                // Fix F (default): each texture is fetched from the resident cache (uploaded once,
                // then reused) and only its `(view, sampler)` written into its set — the image is
                // already `SHADER_READ_ONLY_OPTIMAL`, so `FrameDescriptors.tex` stays empty and
                // `record_forwarded_frame` records no per-frame copy/transition. A resident upload
                // that fails self-cleans; ones that already succeeded stay cache-owned (not leaked),
                // and the outer `map_err` frees the pool/UBO/SSBO built above.
                //
                // Cache OFF (`INFINIGPU_RESOURCE_CACHE=0`): the legacy per-frame path —
                // `upload_texture_into` builds a `TextureGpu` (staging + image + view + sampler) whose
                // staging→image copy is recorded into the frame command buffer and which is destroyed
                // after the submit fence. Already-built ones are freed on a mid-loop error.
                let mut tgpu: Vec<TextureGpu> = Vec::new();
                if self.resource_cache_enabled {
                    // Resolve all of the frame's textures at once — hits are written straight from the
                    // cache; every miss rides ONE shared upload submit (no per-texture round-trip).
                    self.resolve_frame_textures(textures, &tex_slots, memo)?;
                } else {
                    tgpu.reserve(textures.len());
                    for (t, slot) in textures.iter().zip(tex_slots.iter()) {
                        let Some(slot) = *slot else {
                            continue; // no reflected home (already reported) — don't upload it either
                        };
                        match self.upload_texture_into(t, slot) {
                            Ok(g) => tgpu.push(g),
                            Err(e) => {
                                for g in &tgpu {
                                    g.destroy(dev);
                                }
                                return Err(e);
                            }
                        }
                    }
                }

                Ok(FrameDescriptors { pool, sets, ubos, ssbo, tex: tgpu })
            }
        };
        build().inspect_err(|_| {
            unsafe {
                for b in &ubo_bufs {
                    dev.destroy_buffer(*b, None);
                }
                for m in &ubo_mems {
                    dev.free_memory(*m, None);
                }
                if pool != vk::DescriptorPool::null() {
                    dev.destroy_descriptor_pool(pool, None); // frees the set
                }
                // The arena is deliberately NOT rewound here. Its ranges are recycled at frame
                // start, and rewinding mid-frame is the one thing that would hand an already
                // recorded segment of this command buffer memory the next one overwrites.
            }
        })
    }

    /// Record one forwarded-draw frame into `ss`'s command buffer — clear to `bg`, draw, then copy
    /// the result image into `dst` (the persistent readback buffer for the present path, or an
    /// imported guest-scanout buffer for the Fix-D zero-copy path). When `geom` is `Some` (Phase-2b),
    /// binds the mesh's vertex/index buffers and replays [`Geometry::draws`] (multi-draw, per-draw
    /// viewport); otherwise issues the single bufferless `draw(vertex_count)`. Resets the pool first;
    /// one submit thread per process ⇒ no in-flight hazard on the reused command buffer.
    ///
    /// `load` (item-6 gate 6) marks this as a LOAD segment. [`PassLoad::Preload`]: the color image is
    /// seeded from `ss.readback` before the pass so `render_pass` (built with `load=true`) can LOAD
    /// it — the bytes themselves are NOT copied here, the caller has already put them in the readback
    /// mapping (and flushed it if the memory is HOST_CACHED); this records GPU work only.
    /// [`PassLoad::Resident`] (PASS RESIDENCY): the pixels are ALREADY in the image from the previous
    /// segment of the same guest render pass, so all that is recorded is the layout move + memory
    /// dependency the pass needs — no copy at all, in either direction.
    ///
    /// `write_back == false` (a mid-pass segment) drops the trailing image→buffer readback: the result
    /// stays in the resident image for the next segment.
    #[allow(clippy::too_many_arguments)]
    fn record_forwarded_frame(
        &self,
        ss: &SizedScratch,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        with_depth: bool,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        width: u32,
        height: u32,
        bg: [f32; 4],
        load: PassLoad<'_>,
        write_back: bool,
        draw: &ForwardedDraw,
        geom: Option<&GeometryGpu>,
        descs: Option<&FrameDescriptors>,
        dst: vk::Buffer,
        dst_offset: u64,
    ) -> R<()> {
        self.begin_frame_cmd(ss)?;
        self.record_forwarded_segment(
            ss, render_pass, framebuffer, with_depth, pipeline, layout, width, height, bg, load,
            draw, geom, descs,
        )?;
        self.end_frame_cmd(ss, width, height, write_back, dst, dst_offset)
    }

    /// Copy each LOADing ABI 0.32 extra attachment's CURRENT guest contents into its staging buffer,
    /// ready for the buffer→image copy the segment records. Nothing to do for a CLEARing attachment,
    /// and nothing at all for a single-target pass.
    ///
    /// Runs on the CPU before the command buffer is submitted, which is where attachment 0's preload
    /// already happens and for the same reason: the staging memory is host-visible, so this is a
    /// plain memcpy into a mapping, not GPU work.
    ///
    /// # Safety
    /// Each extra's `guest_pixels` must be a live, range-checked host mapping of at least the
    /// stated length — the contract [`ExtraColorTarget::guest_pixels`] carries from the device's
    /// `res_id` resolve.
    unsafe fn stage_extra_seeds(&self, ss: &SizedScratch, draw: &ForwardedDraw) -> R<()> {
        let dev = &self.device;
        for (i, e) in draw.extra_targets.iter().enumerate() {
            if e.clear.is_some() {
                continue; // CLEAR: the pass writes every pixel; seeding it would be wasted work.
            }
            let Some(surface) = ss.extras.get(i) else { continue };
            let (src, src_len) = e.guest_pixels;
            let n = (surface.size as usize).min(src_len);
            std::ptr::copy_nonoverlapping(src as *const u8, surface.staging_ptr as *mut u8, n);
            if !surface.staging_coherent {
                dev.flush_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                    .memory(surface.staging_mem)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)])?;
            }
        }
        Ok(())
    }

    /// Copy each ABI 0.32 extra attachment's rendered pixels out of its staging buffer and back into
    /// the guest buffer it came from. Called after the fence, alongside attachment 0's present.
    ///
    /// This is the half that makes MRT visible to the app: without it the extras render correctly on
    /// the host and the guest still reads whatever its buffers held — which is the original defect
    /// with more steps.
    ///
    /// # Safety
    /// Same contract as [`Self::stage_extra_seeds`]: every `guest_pixels` must still be a live,
    /// range-checked mapping. The device drops all imports on any DMA remap and holds `&mut self`
    /// for the whole submit, so it cannot be unmapped between the resolve and here.
    unsafe fn flush_extra_writebacks(&self, ss: &SizedScratch, draw: &ForwardedDraw) -> R<()> {
        let dev = &self.device;
        for (i, e) in draw.extra_targets.iter().enumerate() {
            let Some(surface) = ss.extras.get(i) else { continue };
            if !surface.staging_coherent {
                dev.invalidate_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                    .memory(surface.staging_mem)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)])?;
            }
            let (dst, dst_len) = e.guest_pixels;
            let n = (surface.size as usize).min(dst_len);
            std::ptr::copy_nonoverlapping(surface.staging_ptr as *const u8, dst as *mut u8, n);
        }
        Ok(())
    }

    /// Open `ss`'s (reset) command buffer. Split out of [`Self::record_forwarded_frame`] for ABI 0.24
    /// SEGMENT BATCHING, which records N segments between one begin and one end so the whole guest
    /// render pass costs ONE `vkQueueSubmit` and ONE fence wait instead of N of each.
    fn begin_frame_cmd(&self, ss: &SizedScratch) -> R<()> {
        let dev = &self.device;
        unsafe {
            dev.reset_command_pool(ss.pool, vk::CommandPoolResetFlags::empty())?;
            dev.begin_command_buffer(
                ss.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        Ok(())
    }

    /// Close `ss`'s command buffer, optionally reading the finished colour image back into
    /// `dst` at `dst_offset` first. In a BATCH only the last segment writes back — same rule as pass
    /// residency, one level up: one guest render pass, one readback.
    ///
    /// `dst` is the host readback buffer for the ordinary present, or an IMPORT of the guest's own
    /// scanout pages when the frame can be delivered without a CPU copy — the write-back half of what
    /// [`PassLoad::GuestPages`] does for the seed. `dst_offset` is what makes the second case work at
    /// all: an import is page-aligned DOWN from the guest address, so the frame starts partway into
    /// the buffer.
    fn end_frame_cmd(
        &self,
        ss: &SizedScratch,
        width: u32,
        height: u32,
        write_back: bool,
        dst: vk::Buffer,
        dst_offset: u64,
    ) -> R<()> {
        let dev = &self.device;
        unsafe {
            // PASS RESIDENCY: only the segment that CLOSES the guest render pass reads the frame back
            // out of the device. A mid-pass segment leaves it in the image (already in the pass's
            // final TRANSFER_SRC_OPTIMAL, ready for the next segment's barrier) and skips a full-frame
            // device→host copy — one of the four full-frame traversals every segment used to pay.
            // ABI 0.32 MRT: the extras are read back on the SAME rule as attachment 0 — only the
            // segment that closes the guest render pass. A mid-pass segment leaves them in their
            // images (in TRANSFER_SRC_OPTIMAL, which is where the next segment's barrier expects
            // them), so a multi-segment MRT pass pays one read-back per target, not N.
            //
            // Recorded BEFORE attachment 0's copy so the two are ordered the way the guest sees
            // them: every target of one pass lands in guest RAM before the present that publishes
            // the frame.
            if write_back {
                for surface in &ss.extras {
                    let region = vk::BufferImageCopy::default()
                        .buffer_row_length(buffer_row_length_for(surface.format, surface.row_pitch))
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .mip_level(0)
                                .base_array_layer(0)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D { width, height, depth: 1 });
                    dev.cmd_copy_image_to_buffer(
                        ss.cmd,
                        surface.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        surface.staging,
                        &[region],
                    );
                    // Same rule as attachment 0's: the fence says the copy executed, not that its
                    // writes are available to a host read. Make it explicit rather than relying on
                    // x86 snooping the spec does not promise.
                    let vis = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(surface.staging)
                        .offset(0)
                        .size(vk::WHOLE_SIZE);
                    dev.cmd_pipeline_barrier(
                        ss.cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[vis],
                        &[],
                    );
                }
            }
            if write_back {
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(dst_offset)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(0)
                            .base_array_layer(0)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D { width, height, depth: 1 });
                dev.cmd_copy_image_to_buffer(
                    ss.cmd,
                    ss.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst,
                    &[region],
                );
                // MAKE THE COPY VISIBLE TO THE HOST BY RULE, not by hardware manners. The fence says
                // the copy has EXECUTED; it does not by itself make those writes available to a host
                // read, and `vkInvalidateMappedMemoryRanges` only handles the cache side of
                // non-coherent memory. On x86 the snooping happens to cover it; the spec does not
                // promise it, and this same buffer is the guest's own imported pages on the zero-copy
                // path, where a torn frame is a visible artefact and not an error anyone would trace
                // back to a missing barrier.
                let vis = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(dst)
                    .offset(dst_offset)
                    .size(vk::WHOLE_SIZE);
                dev.cmd_pipeline_barrier(
                    ss.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[vis],
                    &[],
                );
            }
            dev.end_command_buffer(ss.cmd)?;
        }
        Ok(())
    }

    /// Record ONE segment — texture uploads, the colour-image seed/barrier its `load` calls for, the
    /// render pass, and its draws — into an ALREADY-OPEN command buffer. Records no begin/end and no
    /// readback, so N of these compose into one submit (ABI 0.24 segment batching).
    #[allow(clippy::too_many_arguments)]
    fn record_forwarded_segment(
        &self,
        ss: &SizedScratch,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        with_depth: bool,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        width: u32,
        height: u32,
        bg: [f32; 4],
        load: PassLoad<'_>,
        draw: &ForwardedDraw,
        geom: Option<&GeometryGpu>,
        descs: Option<&FrameDescriptors>,
    ) -> R<()> {
        let dev = &self.device;
        unsafe {
            // Phase-2c: upload the texture BEFORE the render pass — transition UNDEFINED→TRANSFER_DST,
            // copy staging→image, transition TRANSFER_DST→SHADER_READ_ONLY so the fragment shader can
            // sample it. Same command buffer as the render (one submit), so no extra sync needed. (The
            // UBO needs no barrier/copy — it is host-visible|coherent, written at descriptor-build time.)
            for t in descs.map(|d| d.tex.as_slice()).unwrap_or(&[]) {
                let to_dst = vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .image(t.image)
                    .subresource_range(color_range());
                dev.cmd_pipeline_barrier(
                    ss.cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_dst],
                );
                let region = vk::BufferImageCopy::default()
                    // ABI 0.27: read the staging buffer at the guest's row stride, the same as the
                    // cached path. `0` is packed, so a packed texture records the region it always did.
                    .buffer_row_length(t.row_texels)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(0)
                            .base_array_layer(0)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D { width: t.width, height: t.height, depth: 1 });
                dev.cmd_copy_buffer_to_image(
                    ss.cmd,
                    t.staging,
                    t.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
                let to_read = vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .image(t.image)
                    .subresource_range(color_range());
                dev.cmd_pipeline_barrier(
                    ss.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_read],
                );
            }
            // ABI 0.32 MRT: get every extra colour attachment into the layout its render-pass entry
            // declares, and seed the ones that LOAD.
            //
            // The two cases are not the same, and conflating them loses a frame's work. A FIRST
            // segment that loads starts from the attachment's GUEST contents, so it takes a
            // buffer→image copy out of the staging this submit's `stage_extra_seeds` just filled. A
            // CONTINUING segment (`PassLoad::Resident`) must keep what the earlier segments of this
            // very pass rendered — the extras are never written back mid-pass, so their pixels exist
            // only in these images, and re-seeding from guest RAM would discard them. It therefore
            // gets a plain layout transition and no copy.
            //
            // A CLEARing attachment needs neither: its render-pass entry declares `UNDEFINED`, and
            // the clear writes every pixel of the render area.
            let resident_pass = matches!(load, PassLoad::Resident);
            for (i, e) in draw.extra_targets.iter().enumerate() {
                if e.clear.is_some() {
                    continue;
                }
                let Some(surface) = ss.extras.get(i) else { continue };
                let (old_layout, src_access, src_stage) = if resident_pass {
                    (
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::PipelineStageFlags::TRANSFER,
                    )
                } else {
                    (
                        vk::ImageLayout::UNDEFINED,
                        vk::AccessFlags::empty(),
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                    )
                };
                let to_dst = vk::ImageMemoryBarrier::default()
                    .old_layout(old_layout)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_access_mask(src_access)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .image(surface.image)
                    .subresource_range(color_range());
                dev.cmd_pipeline_barrier(
                    ss.cmd,
                    src_stage,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_dst],
                );
                if !resident_pass {
                    // `buffer_row_length` is in TEXELS, and the guest's pitch is in bytes — a padded
                    // attachment (the ordinary case for a driver-allocated image) would otherwise be
                    // read as packed and every row would shear. `buffer_row_length_for` returns 0
                    // for a pitch that is not a whole number of texels, which Vulkan reads as
                    // "tightly packed"; the decoder already refused such a pitch, so 0 here means
                    // packed and nothing else.
                    let region = vk::BufferImageCopy::default()
                        .buffer_row_length(buffer_row_length_for(surface.format, surface.row_pitch))
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .mip_level(0)
                                .base_array_layer(0)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D { width, height, depth: 1 });
                    dev.cmd_copy_buffer_to_image(
                        ss.cmd,
                        surface.staging,
                        surface.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    );
                }
            }

            // Item-6 gate 6: seed the color image with the render target's CURRENT contents so the
            // pass can LOAD them and this segment's draws land on top. The pixels are already in
            // `ss.readback`'s persistent mapping (staged + flushed by the caller), so this is a plain
            // buffer→image copy, tightly packed (row length / image height 0 ⇒ they track the extent).
            // The seed's SOURCE. `Preload` was already staged into the readback mapping by the
            // caller; `GuestPages` skips that entirely when the guest's pages can be imported, so the
            // GPU DMAs the frame out of guest RAM and the host CPU never touches it. A refused import
            // stages the very same bytes into the readback mapping right here — it has the pointer —
            // so the fallback is byte-for-byte the historical path and never a dropped frame.
            let seed_src: Option<(vk::Buffer, u64)> = match load {
                PassLoad::Preload(_) => Some((ss.readback, 0)),
                PassLoad::GuestPages { addr, len } => match self.import_scanout(
                    addr,
                    len,
                    ss.format,
                    (width as u64) * (height as u64) * format_bpp(ss.format) as u64,
                ) {
                    Some(v) => Some(v),
                    None => {
                        // SAFETY: the caller's contract is that [addr, addr+len) is live mapped guest
                        // RAM; `rb_ptr` is the persistent mapping of `rb_mem`, valid for `ss.size`
                        // bytes, and the previous frame's fence was waited ⇒ nothing is in flight.
                        // The guest range may be SHORTER than the surface. Copying only what it
                        // covers and seeding the whole image from the buffer would fill the tail with
                        // whatever the readback held from an earlier frame — a stale band spliced
                        // into a live frame, which reads as a rendering bug and traces back to
                        // nothing. Zero the remainder so a short range is a black tail: wrong in a
                        // way that is obviously wrong, not in a way that looks like content.
                        let n = len.min(ss.size as usize);
                        std::ptr::copy_nonoverlapping(addr as *const u8, ss.rb_ptr as *mut u8, n);
                        if n < ss.size as usize {
                            std::ptr::write_bytes(
                                (ss.rb_ptr as *mut u8).add(n),
                                0,
                                ss.size as usize - n,
                            );
                            // A black tail is the safe answer, not a correct one — the guest asked to
                            // LOAD a surface and got part of it. Say so once: the two causes (a guest
                            // scanout shorter than the surface, and a surface grown without the guest
                            // resizing its buffer) both look like a rendering bug from the screen.
                            if desc_report_due() {
                                log::error!(
                                    "[LOAD] guest seed covers {n} of {} bytes — the rest of this \
                                     segment's preload is black",
                                    ss.size
                                );
                            }
                        }
                        if !ss.rb_coherent {
                            dev.flush_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                                .memory(ss.rb_mem)
                                .offset(0)
                                .size(vk::WHOLE_SIZE)])?;
                        }
                        Some((ss.readback, 0))
                    }
                },
                _ => None,
            };
            if let Some((seed_buf, seed_off)) = seed_src {
                let to_dst = vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .image(ss.image)
                    .subresource_range(color_range());
                dev.cmd_pipeline_barrier(
                    ss.cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_dst],
                );
                let seed = vk::BufferImageCopy::default()
                    .buffer_offset(seed_off)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(0)
                            .base_array_layer(0)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D { width, height, depth: 1 });
                dev.cmd_copy_buffer_to_image(
                    ss.cmd,
                    seed_buf,
                    ss.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[seed],
                );
                // No second layout transition: the LOAD render pass declares initialLayout
                // TRANSFER_DST_OPTIMAL — exactly what the copy leaves — and moves the image to
                // COLOR_ATTACHMENT_OPTIMAL itself. Re-transitioning here (or leaving the pass at
                // UNDEFINED) would license the driver to discard the very pixels we just seeded.
                // What IS still needed is the memory dependency the automatic external dependency
                // does not give us: make the copy's writes available/visible to the pass's color
                // reads (the LOAD) and writes.
                let seed_vis = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    );
                dev.cmd_pipeline_barrier(
                    ss.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[seed_vis],
                    &[],
                    &[],
                );
            } else if load == PassLoad::Resident {
                // PASS RESIDENCY: no copy in either direction — the previous segment of this guest
                // render pass left its result in THIS image, and the pass is about to LOAD it. All
                // that is missing is the layout the LOAD render pass declares: the previous pass ended
                // in TRANSFER_SRC_OPTIMAL (its final layout), the LOAD variant starts at
                // TRANSFER_DST_OPTIMAL. Move it with a plain image barrier — a transition between two
                // defined layouts PRESERVES contents, unlike an UNDEFINED old layout, which is exactly
                // the licence to discard we must not hand the driver here.
                //
                // The same barrier carries the memory dependency the render pass's own external
                // dependency does not: the source side names BOTH the previous segment's colour write
                // and the readback's transfer read, so it works whether or not that segment wrote back
                // (a mid-pass one does not, and then there is no transfer at all to chain through).
                let to_dst = vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_access_mask(
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::TRANSFER_READ,
                    )
                    .dst_access_mask(
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    )
                    .image(ss.image)
                    .subresource_range(color_range());
                dev.cmd_pipeline_barrier(
                    ss.cmd,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_dst],
                );
            }
            // Clear values are indexed by attachment: color at 0, and (Phase-2d) depth at 1 cleared
            // to the far plane (1.0) so LESS/LESS_OR_EQUAL admits the first fragment at every pixel.
            // Under LOAD the color entry is ignored (there is no color clear), but the array must
            // still be long enough for the depth attachment at index 1 — so its shape is unchanged.
            // ABI 0.25: the clear value's UNION ARM is chosen by the attachment's numeric type, not by
            // convenience. For a pure-integer target (RGBA32_UINT/SINT, the formats EXT_texture_integer
            // and hence desktop GL 3.0 needs) the `float32` arm is undefined behaviour rather than a
            // wrong colour, so `clear_color_value` routes to `uint32`/`int32`. Every other format is
            // the historical float clear, unchanged.
            let color_clear = vk::ClearValue { color: clear_color_value(ss.format, bg) };
            let depth_clear = vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
            };
            // ABI 0.32 MRT: clear values are indexed BY ATTACHMENT, so the array is built in the
            // same order `build_render_pass` lays the attachments out — `[color0, extra1, …,
            // depth]` single-sample, `[msaa0, resolve0, msaa1, resolve1, …, depth]` under MSAA. With
            // no extras it reproduces the four fixed arrays this used to pick between, entry for
            // entry, so a single-target segment begins exactly the pass it always did.
            //
            // Every extra gets an entry whether or not it clears: an attachment whose load-op is
            // LOAD ignores its value, but the array must still be long enough to reach the entries
            // after it — the same reason attachment 0 has always carried an entry it ignores under
            // LOAD. The value uses that attachment's OWN format, because `clear_color_value` picks
            // the union arm from the format and the `float32` arm on an integer target is undefined
            // behaviour, not a wrong colour.
            let msaa_pass = ss.samples > 1;
            let mut clears_v: Vec<vk::ClearValue> = Vec::with_capacity(
                1 + usize::from(msaa_pass) + draw.extra_targets.len() * (1 + usize::from(msaa_pass))
                    + usize::from(with_depth),
            );
            clears_v.push(color_clear);
            if msaa_pass {
                clears_v.push(color_clear);
            }
            for (i, e) in draw.extra_targets.iter().enumerate() {
                let fmt = ss.extras.get(i).map(|x| x.format).unwrap_or(ss.format);
                let cv = vk::ClearValue {
                    color: clear_color_value(fmt, e.clear.unwrap_or([0.0; 4])),
                };
                clears_v.push(cv);
                if msaa_pass {
                    clears_v.push(cv);
                }
            }
            if with_depth {
                clears_v.push(depth_clear);
            }
            let clears_depth = [color_clear, depth_clear];
            let clears_color = [color_clear];
            // ABI 0.25: clear values are indexed BY ATTACHMENT, and MSAA inserts the resolve target at
            // index 1 — so the arrays become [MSAA colour, resolve, (depth)]. The resolve entry is
            // never used (its load op is DONT_CARE) but the array must still be long enough to reach
            // depth at index 2, exactly the reason the single-sample colour-only array already carries
            // an entry it ignores under LOAD.
            let clears_msaa_depth = [color_clear, color_clear, depth_clear];
            let clears_msaa_color = [color_clear, color_clear];
            // Keyed off the RENDER PASS's attachment set (`with_depth`), not off whether the scratch
            // happens to own a depth image: PASS RESIDENCY attaches depth lazily and keeps it for the
            // whole target, so a depth-less segment renders through the colour-only framebuffer even
            // when a depth attachment exists alongside it.
            let clears: &[vk::ClearValue] = &clears_v;
            // The four fixed arrays are kept as the statement of what the dynamic list must produce
            // for a single-target pass — asserted here rather than trusted, because a mismatch is a
            // begin-pass with the wrong clear count, which validation catches and a release build
            // renders through.
            debug_assert_eq!(
                clears.len(),
                match (ss.samples > 1, with_depth) {
                    (true, true) => clears_msaa_depth.len(),
                    (true, false) => clears_msaa_color.len(),
                    (false, true) => clears_depth.len(),
                    (false, false) => clears_color.len(),
                } + draw.extra_targets.len() * (1 + usize::from(ss.samples > 1)),
                "clear values must be one per attachment, in attachment order"
            );
            // Restrict the pass's load/store to what this segment actually touches — but ONLY under
            // LOAD, where everything outside keeps the pixels the image already holds. A CLEAR pass
            // must keep the full area or the clear would silently cover part of the frame.
            // See `segment_render_area`.
            let area = if self.damage_area_enabled && load != PassLoad::Clear {
                segment_render_area(draw, width, height)
            } else {
                vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width, height },
                }
            };
            if let Some(bd) = self.breakdown.as_ref() {
                bd.area_px.fetch_add(
                    u64::from(area.extent.width) * u64::from(area.extent.height),
                    Ordering::Relaxed,
                );
                bd.full_px.fetch_add(u64::from(width) * u64::from(height), Ordering::Relaxed);
            }
            dev.cmd_begin_render_pass(
                ss.cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(area)
                    .clear_values(clears),
                vk::SubpassContents::INLINE,
            );
            // ABI 0.20 RECT CLEAR — the guest's vkCmdClearAttachments, replayed as itself. The load-op
            // above is all-or-nothing, so a clear covering less than the render area cannot ride on it;
            // zink emits exactly that shape for every clear inside an open render pass (`clear_in_rp`)
            // and for `zink_clear_texture_dynamic`'s sub-box clear with loadOp=LOAD. The guest always
            // sends the LOAD variant alongside a rect, so everything outside the rectangle survives.
            //
            // It runs HERE, before the draws, because that is where the guest recorded it: a segment is
            // cut at the clear, so this submit's draws are the ones that come after it.
            //
            // The rect is clamped into the target by the same `clamp_scissor` the per-draw clip uses
            // (a negative origin crops rather than grows). A rect that clamps to nothing is SKIPPED:
            // clearing an empty region is a no-op, and Vulkan forbids a zero-extent `VkClearRect`
            // outright (VUID-vkCmdClearAttachments-rect-02682).
            if let Some(r) = draw.geometry.as_ref().and_then(|g| g.clear_rect) {
                if let Some(rect) = clamp_scissor(r, width, height)
                    .filter(|c| c.extent.width > 0 && c.extent.height > 0)
                {
                    let att = [vk::ClearAttachment::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .color_attachment(0)
                        .clear_value(color_clear)];
                    let rects = [vk::ClearRect::default()
                        .rect(rect)
                        .base_array_layer(0)
                        .layer_count(1)];
                    dev.cmd_clear_attachments(ss.cmd, &att, &rects);
                }
            }
            dev.cmd_bind_pipeline(ss.cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            // Phase-2c: bind EVERY descriptor set the layout declares, as one contiguous run from
            // first_set 0. Not just one: zink binds its push set (set 0, the MVP UBO) AND its sampler
            // set (set 2) as distinct sets, so binding a single set leaves the other unbound — the
            // shader then samples nothing and the pass comes out black.
            if let Some(d) = descs {
                if !d.sets.is_empty() {
                    dev.cmd_bind_descriptor_sets(
                        ss.cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        layout,
                        0,
                        &d.sets,
                        &[],
                    );
                }
            }
            // Phase-2c: push the transform block (if any) before the draws. The layout's push-const
            // range (built in build_pipeline) matches these bytes at offset 0, VERTEX|FRAGMENT.
            let pc = draw.geometry.as_ref().map(|g| g.push_constants).unwrap_or(&[]);
            if !pc.is_empty() {
                dev.cmd_push_constants(
                    ss.cmd,
                    layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    pc,
                );
            }
            // ABI 0.21 BLEND CONSTANTS — the guest's `glBlendColor` / `vkCmdSetBlendConstants`, set
            // once for the whole segment (a segment is by construction one bound state; the guest ICD
            // splits on a constants change like it does on any other). The pipeline declares
            // BLEND_CONSTANTS dynamic unconditionally, so this must run before the first draw whether
            // or not the blend equation names a CONSTANT_* factor.
            //
            // This is what closes the advertise-without-honour: `raster_flags` has carried the full
            // equation — CONSTANT_COLOR included — since ABI 0.15, while the constants themselves rode
            // nowhere, so every CONSTANT_* factor multiplied by the never-written (0,0,0,0).
            dev.cmd_set_blend_constants(ss.cmd, &blend_constants_of(draw));
            // Full-frame scissor up front: it is what the bufferless path and any draw that forwards
            // no clip rect (`scissor[2] == 0`) render under, and the pipeline declares SCISSOR dynamic
            // so it must be set before the first draw either way.
            let full_scissor = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            };
            dev.cmd_set_scissor(ss.cmd, 0, &[full_scissor]);
            let full_viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            match (geom, draw.geometry.as_ref()) {
                // A command list with explicit draws: either a real MESH (a vertex/index buffer was
                // uploaded — `geom` is Some) or a BUFFERLESS draw that pulls its vertices from a UBO by
                // gl_VertexIndex (vkcube — `geom` is None, but the draw list + UBO are present). Bind
                // the vertex/index buffer only for a mesh; either way replay each forwarded draw with
                // its own count + viewport (NOT the top-level `vertex_count`, which is 0 for a cmdlist).
                (_, Some(g)) if !g.draws.is_empty() => {
                    let indexed = match geom {
                        Some(gg) => {
                            // ABI 0.23: bind each stream at the binding its `VertexInputBindingDescription`
                            // declares — 0 per-vertex, 1 per-instance. Bound separately (not as one
                            // contiguous range) because either may be absent: a classic mesh has only
                            // binding 0, GSK's instanced draws only binding 1.
                            if let Some((vbo, _)) = gg.vbo {
                                dev.cmd_bind_vertex_buffers(ss.cmd, 0, &[vbo], &[0]);
                            }
                            if let Some((ibo, _)) = gg.inst {
                                dev.cmd_bind_vertex_buffers(ss.cmd, 1, &[ibo], &[0]);
                            }
                            if let Some((ibo, _)) = gg.ibo {
                                let it = if g.index_u32 {
                                    vk::IndexType::UINT32
                                } else {
                                    vk::IndexType::UINT16
                                };
                                dev.cmd_bind_index_buffer(ss.cmd, ibo, 0, it);
                            }
                            gg.ibo.is_some()
                        }
                        None => false,
                    };
                    for d in g.draws {
                        // ABI 0.22 per-draw DEPTH RANGE. Absent ⇒ `0.0..1.0`, which is both the GL/
                        // Vulkan default and what every payload before 0.22 meant, so an old guest
                        // renders bit-identically. It is deliberately independent of the `viewport[2]
                        // == 0` sentinel: that sentinel says "no viewport rect, use the whole target",
                        // a different fact from "no depth range", and a draw may forward either
                        // without the other — hence the range rides its own marker bit
                        // (`draw_flags::DEPTH_RANGE_SET`) and is applied on BOTH branches below.
                        let (min_depth, max_depth) = d.depth_range.map_or((0.0, 1.0), |r| (r[0], r[1]));
                        let vp = if d.viewport[2] > 0.0 {
                            vk::Viewport {
                                x: d.viewport[0],
                                y: d.viewport[1],
                                width: d.viewport[2],
                                height: d.viewport[3],
                                min_depth,
                                max_depth,
                            }
                        } else {
                            vk::Viewport { min_depth, max_depth, ..full_viewport }
                        };
                        dev.cmd_set_viewport(ss.cmd, 0, &[vp]);
                        // ABI 0.17 per-draw clip rect. `w == 0` ⇒ no scissor: fall back to the full
                        // frame, mirroring the viewport's `w == 0` rule, so every pre-0.17 payload
                        // clips exactly as it used to. Otherwise clamp the rect into the render
                        // target — Vulkan forbids a negative offset and a rect past the framebuffer.
                        // Pushing a negative origin to 0 must SHRINK the extent by the same amount,
                        // or the clip would grow rightward instead of being cropped. A rect entirely
                        // off-screen collapses to zero extent, which draws nothing — correct for a
                        // clip that excludes everything, and legal in Vulkan.
                        let sc = clamp_scissor(d.scissor, width, height).unwrap_or(full_scissor);
                        dev.cmd_set_scissor(ss.cmd, 0, &[sc]);
                        let inst = d.instance_count.max(1);
                        // ABI 0.23 `firstInstance` — this used to be a hardcoded `0`, which is why an
                        // instanced app's every instance fetched element 0 and why GSK's whole frame
                        // collapsed onto one operation. `0` still means exactly what it did.
                        if indexed {
                            dev.cmd_draw_indexed(
                                ss.cmd,
                                d.count,
                                inst,
                                d.first,
                                d.vertex_offset,
                                d.first_instance,
                            );
                        } else {
                            dev.cmd_draw(ss.cmd, d.count, inst, d.first, d.first_instance);
                        }
                    }
                }
                // Phase-1 bufferless path: one shader-synthesized draw over the whole frame.
                _ => {
                    dev.cmd_set_viewport(ss.cmd, 0, &[full_viewport]);
                    dev.cmd_draw(ss.cmd, draw.vertex_count, 1, 0, 0);
                }
            }
            dev.cmd_end_render_pass(ss.cmd);
        }
        Ok(())
    }

    /// Fix D: import `[ptr, ptr+size)` (page-aligned host memory — e.g. the guest scanout in
    /// memfd-backed RAM) as a `TRANSFER_DST` buffer the GPU can copy a frame straight into. `size`
    /// is rounded up to the import alignment for the allocation. Fails (→ caller uses the copy path)
    /// if the extension is absent, the pointer is misaligned, or no HOST_VISIBLE type is compatible.
    ///
    /// # Safety
    /// `[ptr, ptr + round_up(size))` must be valid, mapped host memory that stays mapped for as long
    /// as the returned import is cached (see [`Self::forget_all_guest_imports`]).
    unsafe fn import_guest_buffer(&self, ptr: *mut u8, size: u64) -> R<ImportedGuest> {
        self.import_guest_buffer_as(ptr, size, vk::BufferUsageFlags::TRANSFER_DST, false)
    }

    /// [`Self::import_guest_buffer`] with the buffer's usage and the coherency requirement spelled
    /// out, because the two directions want different things.
    ///
    /// The scanout import is a `TRANSFER_DST`: the GPU writes, the guest reads, and the guest's own
    /// read is what makes the result visible. A TEXTURE import is the mirror image — the guest wrote
    /// these bytes with its CPU and the GPU is about to read them — so it must be `TRANSFER_SRC` and
    /// it must land on a `HOST_COHERENT` type, or the guest's stores could still be sitting in a
    /// cache the GPU will not see. There is no `vkFlushMappedMemoryRanges` to fall back on here: the
    /// writer is the guest, on the other side of the mapping, and it never called `vkMapMemory`.
    /// Refusing a non-coherent type (the caller then copies through staging) is the honest answer.
    unsafe fn import_guest_buffer_as(
        &self,
        ptr: *mut u8,
        size: u64,
        usage: vk::BufferUsageFlags,
        require_coherent: bool,
    ) -> R<ImportedGuest> {
        let loader = self
            .ext_mem_host
            .as_ref()
            .ok_or("VK_EXT_external_memory_host not supported")?;
        let align = self.host_ptr_align.max(1);
        if !(ptr as usize as u64).is_multiple_of(align) {
            return Err(format!("guest pointer {ptr:?} not aligned to {align}").into());
        }
        let alloc_size = size.div_ceil(align) * align;
        let dev = &self.device;
        let handle_type = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;

        // Which memory types can back this host pointer?
        let mut hpp = vk::MemoryHostPointerPropertiesEXT::default();
        let r = (loader.fp().get_memory_host_pointer_properties_ext)(
            dev.handle(),
            handle_type,
            ptr as *const c_void,
            &mut hpp,
        );
        if r != vk::Result::SUCCESS {
            return Err(format!("vkGetMemoryHostPointerPropertiesEXT: {r:?}").into());
        }
        let want = if require_coherent {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::HOST_VISIBLE
        };
        let type_index = (0..self.mem_props.memory_type_count)
            .find(|&i| {
                (hpp.memory_type_bits & (1 << i)) != 0
                    && self.mem_props.memory_types[i as usize].property_flags.contains(want)
            })
            .ok_or("no compatible memory type for the guest pointer")?;

        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle_type)
            .host_pointer(ptr as *mut c_void);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(alloc_size)
            .memory_type_index(type_index)
            .push_next(&mut import);
        let mem = dev.allocate_memory(&alloc, None)?;

        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let buf_ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext);
        let buffer = match dev.create_buffer(&buf_ci, None) {
            Ok(b) => b,
            Err(e) => {
                dev.free_memory(mem, None);
                return Err(e.into());
            }
        };
        if let Err(e) = dev.bind_buffer_memory(buffer, mem, 0) {
            dev.destroy_buffer(buffer, None);
            dev.free_memory(mem, None);
            return Err(e.into());
        }
        Ok(ImportedGuest { mem, buffer })
    }

    /// Fix D: render a forwarded draw and DMA the result **straight into the imported guest scanout**
    /// at `guest_ptr` — no host readback buffer, no CPU copy (the biggest remaining hot-path cost,
    /// ~1 ms/frame at 1080p). Reuses the cached `(w,h)` scratch for everything but the copy
    /// destination, and caches the import keyed by `(guest_ptr, size)` (stable per VM boot). Requires
    /// the scratch cache + `VK_EXT_external_memory_host`; returns Err (→ caller falls back to the
    /// one-copy present) if import fails.
    ///
    /// # Safety
    /// `[guest_ptr, guest_ptr + width*height*4)` must be valid, mapped, page-aligned guest RAM that
    /// stays mapped until [`Self::forget_all_guest_imports`] is called (the device does so on any DMA
    /// remap). One submit thread per process ⇒ no concurrent forget vs. in-flight submit.
    ///
    /// **The import covers a ROUNDED span, not exactly that range.**
    /// `vkImportMemoryHostPointerInfoEXT` requires a page-multiple size, so
    /// `import_guest_buffer_as` allocates `size.div_ceil(host_ptr_align) * host_ptr_align` — up to one
    /// alignment unit past what this contract asks the caller to guarantee. That is safe only while
    /// the alignment is at most one page, because guest mappings are page-granular and the rounded
    /// span therefore cannot leave the mapping the device already validated. The check is enforced
    /// BELOW rather than left to the caller: [`Self::supports_zerocopy_scanout`] states the same
    /// ceiling, but a safety property that holds only when every caller remembers to ask first is not
    /// a safety property. Exceeding it would have the GPU DMA-write unmapped host memory, which is a
    /// device loss for every tenant sharing this `VkDevice`, not a wrong frame.
    pub unsafe fn render_forwarded_zerocopy(
        &self,
        width: u32,
        height: u32,
        bg: [f32; 4],
        draw: &ForwardedDraw,
        guest_ptr: *mut u8,
        color_tag: u32,
    ) -> R<()> {
        // The scanout's OWN format (a wire `tex_format` tag, as every other entry point here takes),
        // not a hardcoded RGBA8. It used to be pinned, and the cost was paid by the workload that
        // matters most: the GNOME desktop presents BGRA8, so the device's caller gated this path on
        // "is the tag 0" and every desktop frame took the one-copy present and its CPU memcpy —
        // measured at ~1.07 ms/batch on nine 1080p passes. Every neighbouring path here
        // (`build_sized_scratch`, `import_scanout`, `render_triangle_inner`, `scratch_key`) was
        // already format-parametric; only this one was not.
        let bpp = u64::from(infinigpu_abi::wire::tex_format::bytes_per_pixel(color_tag));
        if bpp == 0 {
            return Err(format!("render_forwarded_zerocopy: unknown colour format {color_tag}").into());
        }
        let format = map_tex_format(color_tag);
        // Zero-copy scanout is the bufferless present fast path (Fix D). A Phase-2b mesh draw would
        // need its vertex buffers uploaded + freed per submit anyway, so it goes through the copy
        // present path instead; reject it here rather than silently drop the geometry and render a
        // bufferless frame (which would be wrong output, not just slow). The device never routes a
        // command-list draw here, so this is defense-in-depth.
        if draw.geometry.is_some() {
            return Err("render_forwarded_zerocopy: geometry draws use the copy present path".into());
        }
        // ABI 0.32 MRT for the same reason, one field over: this path writes ONE surface straight
        // into the guest's imported pages and builds no framebuffer, so it cannot render colour
        // attachments 1..N. Refusing is the point — rendering attachment 0 and dropping the rest is
        // precisely the defect MRT was built to remove. The device already routes an MRT submit to
        // the copy present path; this is defense-in-depth.
        if !draw.extra_targets.is_empty() {
            return Err(
                "render_forwarded_zerocopy: multi-target passes use the copy present path".into(),
            );
        }
        // See the safety note: the import rounds the span UP, and only a page-sized alignment keeps it
        // inside the mapping the device validated. Refusing costs one staged copy on the fallback
        // path; assuming costs the device.
        if !self.supports_zerocopy_scanout() {
            return Err("render_forwarded_zerocopy: host-pointer import unavailable or over-aligned".into());
        }
        let size = (width as u64) * (height as u64) * bpp;
        let key = (guest_ptr as usize, size);

        let mut throwaway = RenderScratch::new(&self.device);
        // Bufferless (geometry rejected above) ⇒ no forwarded resources ⇒ no descriptor signature.
        // Never a LOAD segment either: this DMAs straight into guest RAM, so there is no host image
        // to seed — the device routes LOAD-op cmdlists to the one-copy present path instead.
        let (render_pass, pipeline, layout) =
            self.pipeline_for(&mut throwaway, draw, format, 1, None, false, false)?;

        // Import (cached) — do it first so a failure returns before we touch the render scratch.
        let dst = {
            let mut imports = self.guest_imports.lock().unwrap_or_else(|e| e.into_inner());
            if !imports.contains_key(&key) {
                if imports.len() >= MAX_CACHED_SCRATCH {
                    for (_, ig) in imports.drain() {
                        ig.destroy(&self.device);
                    }
                }
                let ig = self.import_guest_buffer(guest_ptr, size)?;
                imports.insert(key, ig);
            }
            imports.get(&key).expect("just inserted above").buffer
        }; // the ImportedGuest stays in the map (alive) after the guard drops — `dst` is a handle

        // Zero-copy is the bufferless path (rejected geometry above), so never depth.
        // Target 0: this path DMAs into guest RAM and always clears, so it never holds — nor claims —
        // a resident surface, and it keeps the pre-residency "any same-size scratch will do" sharing
        // (safe precisely because it re-seeds the image on every submit).
        let sk = scratch_key(0, width, height, format, 1);
        let tick = self.scratch_tick.fetch_add(1, Ordering::Relaxed);
        let mut cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        if !cache.contains_key(&sk) {
            self.make_room_for_scratch(&mut cache, size);
            let ss = self.build_sized_scratch(width, height, format, 1)?;
            cache.insert(sk, ss);
        }
        let ss = cache.get_mut(&sk).expect("just inserted above");
        ss.last_used = tick;
        ss.color_valid = false;
        let framebuffer = self.ensure_framebuffer(ss, render_pass, false, width, height)?;

        self.record_forwarded_frame(
            ss,
            render_pass,
            framebuffer,
            false,
            pipeline,
            layout,
            width,
            height,
            bg,
            PassLoad::Clear,
            true,
            draw,
            None,
            None,
            dst,
            // This path imports the guest pointer ITSELF (page-aligned by contract), so the frame
            // starts at byte 0 of the import.
            0,
        )?;
        self.device.reset_fences(&[ss.fence])?;
        let cmds = [ss.cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        self.device.queue_submit(self.queue, &submit, ss.fence)?;
        self.wait_fence(ss.fence)?;
        // The GPU wrote guest RAM directly over PCIe (snooped → cache-coherent on x86), so the guest
        // CPU sees it after the fence. No CPU copy, and no invalidate (that was only for reading a
        // HOST_CACHED *host* readback buffer back on the CPU).
        Ok(())
    }

    /// Fix D: drop every cached guest-scanout import. The device calls this whenever it remaps guest
    /// RAM (a DMA_MAP/UNMAP), because the underlying host pointers may become invalid; the next
    /// zero-copy render re-imports lazily. No-op if none are cached.
    pub fn forget_all_guest_imports(&self) {
        // Device-idle FIRST. These buffers alias guest RAM that is about to stop meaning what it
        // meant, and a submit still reading one would read the wrong pages — the caller invalidates
        // the mapping the moment this returns, so there is no later point at which to wait.
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        let mut imports = self.guest_imports.lock().unwrap_or_else(|e| e.into_inner());
        for (_, ig) in imports.drain() {
            unsafe { ig.destroy(&self.device) };
        }
        drop(imports);
        // The texture-upload imports alias the same guest RAM under the same contract, so they are
        // forgotten by the same event. Missing this would leave the upload path copying out of pages
        // the guest has since remapped — a silent, wrong-pixels defect rather than a crash.
        let mut tex = self.tex_imports.lock().unwrap_or_else(|e| e.into_inner());
        for (_, ig) in tex.drain() {
            unsafe { ig.destroy(&self.device) };
        }
    }

    /// Fix B: build the persistent per-frame objects for one render target — the colour image + view,
    /// the readback buffer + its persistent mapping, the command pool/buffer and the fence. Builds
    /// into a RAII guard (so any early `?` frees the partial work), then disarms it and moves
    /// ownership into the returned [`SizedScratch`].
    ///
    /// PASS RESIDENCY: the depth attachment and BOTH framebuffers are deliberately NOT built here.
    /// They depend on per-draw state that varies across the segments of one guest render pass, while
    /// everything above is per-target and must survive the whole pass; [`Self::ensure_framebuffer`]
    /// attaches them on demand.
    fn build_sized_scratch(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        samples: u32,
    ) -> R<SizedScratch> {
        // The colour attachment is built in the GUEST's own channel order (RGBA8 or BGRA8 at 4 bytes),
        // so the readback bytes drop into the guest scanout as-is. Rendering a BGRA8 target as RGBA8
        // would swap R and B on every pixel — Ubuntu orange (#e95420) came out blue (#2054e9).
        let dev = &self.device;
        // **The staging buffer is sized in the ATTACHMENT's format, never in 4 bytes.** `end_frame_cmd`
        // points `vkCmdCopyImageToBuffer` at `readback` and the copy writes `w * h * texel`, so a
        // buffer sized 4 bpp under an fp16 attachment (8 bpp — a GLES3 FBO, what `vkcube` renders
        // into) is overrun 2× by the GPU. That does not come back as a wrong pixel or an error: it is
        // ERROR_DEVICE_LOST here and a SIGSEGV inside the vendor driver in the device server, taking
        // every client in the process with it. Block-compressed formats never rasterize, so a colour
        // attachment always has a plain texel size; a tag that has none is refused rather than guessed.
        let bpp = match format_bpp(format) {
            0 => return Err(format!("render target format {format:?} has no texel size").into()),
            n => n as u64,
        };
        let size = width as u64 * height as u64 * bpp;
        let mut sc = RenderScratch::new(dev);

        // EXPORTABLE when the driver allows it, because exportability is decided HERE and cannot be
        // added later: an image must be created with `VkExternalMemoryImageCreateInfo` and its memory
        // allocated with `VkExportMemoryAllocateInfo`, or `vkGetMemoryFdKHR` on it is invalid usage.
        // A surface built without this can only ever leave the GPU as a copy, which is the entire
        // cost the resident-encode path exists to remove — so the decision is taken for every colour
        // surface, once, at build time, rather than discovered to be impossible later.
        //
        // WHICH handle type is asked for is the driver's answer, not a constant. This host runs on
        // NVIDIA today and will have to run on AMD and Intel, and the two do not agree: NVIDIA's
        // proprietary driver exports `opaque_fd` and refuses `dma_buf` for an OPTIMAL-tiled colour
        // attachment, while Mesa exports `dma_buf` — which is also the handle VA-API consumes, so it
        // is the one to prefer where it exists. Hardcoding either would work on one vendor's machine
        // and silently disable the whole path on the other's.
        let handle = self
            .ext_mem_fd
            .is_some()
            .then(|| self.exportable_scanout_handles(format).first().copied())
            .flatten();
        let exportable = handle.is_some();
        let handle = handle.unwrap_or(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let mut ext_img = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle);
        let mut img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            // TRANSFER_DST (item-6 gate 6) so a LOAD segment can seed this image with the
            // render target's current contents before the pass — a real LOAD_OP_LOAD needs
            // the pixels physically in the image, not blended in afterwards on the CPU.
            .usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if exportable {
            img_info = img_info.push_next(&mut ext_img);
        }
        let image = unsafe { dev.create_image(&img_info, None)? };
        sc.image = image;
        let img_req = unsafe { dev.get_image_memory_requirements(image) };
        let mut export_info = vk::ExportMemoryAllocateInfo::default().handle_types(handle);
        // DEDICATED: this allocation backs exactly one image and nothing else. Required by the
        // importer, not by us — CUDA will only map external memory as an image (a mipmapped array,
        // which is what an encoder reads) when the allocation is dedicated to that image, because
        // otherwise it has no way to know which part of a suballocated block the image occupies.
        // Costs nothing here: the allocation was already one-image-sized.
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(img_req.size)
            .memory_type_index(
                self.find_mem(img_req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
            );
        if exportable {
            alloc_info = alloc_info.push_next(&mut export_info).push_next(&mut dedicated);
        }
        let img_mem = unsafe {
            dev.allocate_memory(
                &alloc_info,
                None,
            )?
        };
        sc.img_mem = img_mem;
        unsafe { dev.bind_image_memory(image, img_mem, 0)? };
        let view = unsafe {
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_range()),
                None,
            )?
        };
        sc.view = view;

        let readback = unsafe {
            dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    // TRANSFER_SRC as well as TRANSFER_DST (item-6 gate 6): on a LOAD segment this
                    // same buffer runs backwards first — the caller stages the target's current
                    // pixels into its persistent mapping and the record path copies them into the
                    // color image before the pass, then the pass's result is copied back into it.
                    .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        sc.readback = readback;
        let rb_req = unsafe { dev.get_buffer_memory_requirements(readback) };
        let (rb_type, rb_coherent) = self.find_readback_mem(rb_req.memory_type_bits)?;
        let rb_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(rb_req.size)
                    .memory_type_index(rb_type),
                None,
            )?
        };
        sc.rb_mem = rb_mem;
        unsafe { dev.bind_buffer_memory(readback, rb_mem, 0)? };
        let pool = unsafe {
            dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family),
                None,
            )?
        };
        sc.pool = pool;
        let cmd = unsafe {
            dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None)? };
        sc.fence = fence;
        // Persistent host-coherent mapping (kept until destroy). Stored as usize (Send+Sync).
        let rb_ptr =
            unsafe { dev.map_memory(rb_mem, 0, size, vk::MemoryMapFlags::empty())? } as usize;

        // ABI 0.25: the transient multisample attachment, built eagerly because `samples` is part of
        // the scratch key — a surface is multisampled for its whole life or never is, so there is no
        // lazy-attach case to handle (unlike depth, which flips per draw inside one pass).
        // DEVICE_LOCAL and TRANSIENT-shaped usage: it is only ever a colour attachment, never mapped,
        // copied or read back — the resolve into `image` is the sole consumer of its contents.
        let (msaa_image, msaa_mem, msaa_view) = if samples > 1 {
            let mimg = unsafe {
                dev.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(vk::Extent3D { width, height, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk_sample_flags(samples))
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )?
            };
            sc.depth_image = mimg; // parked in the guard's generic slots so an early `?` frees it
            let mreq = unsafe { dev.get_image_memory_requirements(mimg) };
            let mmem = unsafe {
                dev.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(mreq.size)
                        .memory_type_index(
                            self.find_mem(mreq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                        ),
                    None,
                )?
            };
            sc.depth_mem = mmem;
            unsafe { dev.bind_image_memory(mimg, mmem, 0)? };
            let mview = unsafe {
                dev.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(mimg)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(color_range()),
                    None,
                )?
            };
            sc.depth_view = mview;
            (mimg, mmem, mview)
        } else {
            (vk::Image::null(), vk::DeviceMemory::null(), vk::ImageView::null())
        };

        // Success — transfer ownership out of the RAII guard so Drop won't free these objects.
        sc.disarm();
        Ok(SizedScratch {
            image_write_seq: 0,
            image,
            img_mem,
            view,
            format,
            samples,
            msaa_image,
            msaa_mem,
            msaa_view,
            // Both framebuffers (and the depth attachment) attach lazily — see `ensure_framebuffer`.
            framebuffer: vk::Framebuffer::null(),
            framebuffer_depth: vk::Framebuffer::null(),
            readback,
            rb_mem,
            rb_ptr,
            rb_coherent,
            export_handle: if exportable { handle } else { vk::ExternalMemoryHandleTypeFlags::empty() },
            // Nothing has been read back into it yet, and nothing has bypassed it either.
            rb_fresh: false,
            pool,
            cmd,
            fence,
            size,
            // ABI 0.32: attached lazily by `ensure_extras`, exactly as depth is — a target is not
            // committed to an attachment set for its life, and most never get one at all.
            extras: Vec::new(),
            extras_shape: Vec::new(),
            has_depth: false,
            depth_image: vk::Image::null(),
            depth_mem: vk::DeviceMemory::null(),
            depth_view: vk::ImageView::null(),
            // Freshly built: the colour image is still UNDEFINED, so nothing may LOAD from it yet.
            color_valid: false,
            depth_valid: false,
            last_used: 0,
        })
    }

    /// Resolve the framebuffer `ss` must render into for this draw's attachment set, attaching what
    /// is missing on first use: the Phase-2d depth image/view when a depth-testing draw first lands on
    /// this target, and either framebuffer the first time it is needed.
    ///
    /// PASS RESIDENCY is why this is lazy rather than fixed at build time. Depth is per-DRAW state, so
    /// it flips inside a single guest render pass (opaque geometry depth-tested, then a depth-less
    /// HUD); the colour surface must survive that, so the surface is keyed without depth
    /// ([`ScratchKey`]) and merely grows the attachments it turns out to need. Both framebuffers bind
    /// the SAME colour view, so switching between them never disturbs the resident pixels.
    ///
    /// `render_pass` only has to be *compatible* with the framebuffer being built (same attachment
    /// formats/samples) — load ops and layouts are explicitly excluded from render-pass compatibility,
    /// so whichever load variant the caller resolved is a valid template.
    /// Make `ss.extras` match the ABI 0.32 attachment set this segment asks for, building the
    /// surfaces on first use and rebuilding them when the SHAPE changes (count, format or pitch).
    ///
    /// Rebuilding rather than growing is deliberate. These attachments are not a cache of anything —
    /// they are the pass's targets, and a pass that changed its G-buffer layout is a different pass;
    /// keeping stale surfaces around to maybe match again would mean carrying N sets of images per
    /// render target for a workload that, in practice, uses one. The `extras_shape` comparison makes
    /// the steady state (the same G-buffer every frame) a pointer-free `==` and no allocation at all.
    ///
    /// Every framebuffer that referenced the old views is dropped with them, or it would keep image
    /// views the next `vkCreateFramebuffer` has already replaced — which validation catches but a
    /// release build renders through.
    fn ensure_extras(
        &self,
        ss: &mut SizedScratch,
        extras: &[ExtraColorTarget],
        width: u32,
        height: u32,
    ) -> R<()> {
        let want: Vec<(u32, u32)> = extras.iter().map(|e| (e.format, e.row_pitch)).collect();
        if ss.extras_shape == want {
            return Ok(());
        }
        let dev = &self.device;
        // SAFETY: the caller holds the scratch lock and no submit against this surface is in flight
        // (the previous one was fence-waited before the lock was re-taken).
        unsafe {
            for e in &ss.extras {
                e.destroy(dev);
            }
            // The framebuffers name the old views; they cannot outlive them.
            dev.destroy_framebuffer(ss.framebuffer, None);
            dev.destroy_framebuffer(ss.framebuffer_depth, None);
        }
        ss.extras.clear();
        ss.extras_shape.clear();
        ss.framebuffer = vk::Framebuffer::null();
        ss.framebuffer_depth = vk::Framebuffer::null();

        for e in extras {
            match self.build_extra_surface(e, width, height, ss.samples) {
                Ok(surface) => {
                    ss.extras.push(surface);
                    ss.extras_shape.push((e.format, e.row_pitch));
                }
                Err(err) => {
                    // Free the partial set rather than leaving the surface half-armed: `SizedScratch`
                    // has no `Drop`, so an early return here would leak every attachment already
                    // built AND leave `extras_shape` claiming a set that does not exist.
                    // SAFETY: as above — nothing built in this loop has been submitted.
                    unsafe {
                        for built in &ss.extras {
                            built.destroy(dev);
                        }
                    }
                    ss.extras.clear();
                    ss.extras_shape.clear();
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// One [`ExtraSurface`]: a colour-attachment image in the guest's own format, its multisample
    /// twin when the pass is multisampled, and the host-visible staging buffer that carries pixels
    /// in for a LOAD and out on write-back.
    ///
    /// Built into locals and only assembled at the end, so any early `?` frees its own partials —
    /// the same discipline the depth attachment and the MSAA image already follow.
    fn build_extra_surface(
        &self,
        e: &ExtraColorTarget,
        width: u32,
        height: u32,
        samples: u32,
    ) -> R<ExtraSurface> {
        let dev = &self.device;
        let format = map_tex_format(e.format);
        let size = u64::from(e.row_pitch) * u64::from(height);
        if size == 0 {
            return Err("extra colour attachment has a zero-byte footprint".into());
        }
        // The RAII guard's generic image/buffer slots hold each object as it is created, so any
        // early `?` below frees exactly what was built. The MSAA twin parks in the depth slots for
        // the same reason `build_sized_scratch` does — they are free handles, not depth semantics.
        let mut sc = RenderScratch::new(dev);

        // TRANSFER_SRC and _DST both: SRC for the write-back (image → staging), DST for the seed
        // (staging → image) a LOAD attachment needs. SAMPLED is deliberately absent — nothing reads
        // these as textures; an app that wants to sample its G-buffer forwards it back as a texture.
        let image = unsafe {
            dev.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::COLOR_ATTACHMENT
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::TRANSFER_DST,
                    )
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        sc.image = image;
        let req = unsafe { dev.get_image_memory_requirements(image) };
        let mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(
                        self.find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                    ),
                None,
            )?
        };
        sc.img_mem = mem;
        unsafe { dev.bind_image_memory(image, mem, 0)? };
        let view = unsafe {
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_range()),
                None,
            )?
        };
        sc.view = view;

        // Host-visible staging. HOST_COHERENT if the driver offers it, else HOST_CACHED with explicit
        // flush/invalidate — the same two-way choice the target's readback buffer makes.
        let staging = unsafe {
            dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        sc.readback = staging;
        let sreq = unsafe { dev.get_buffer_memory_requirements(staging) };
        let (staging_mem, staging_coherent) = {
            let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            match self.find_mem(sreq.memory_type_bits, want) {
                Ok(idx) => (
                    unsafe {
                        dev.allocate_memory(
                            &vk::MemoryAllocateInfo::default()
                                .allocation_size(sreq.size)
                                .memory_type_index(idx),
                            None,
                        )?
                    },
                    true,
                ),
                Err(_) => (
                    unsafe {
                        dev.allocate_memory(
                            &vk::MemoryAllocateInfo::default()
                                .allocation_size(sreq.size)
                                .memory_type_index(self.find_mem(
                                    sreq.memory_type_bits,
                                    vk::MemoryPropertyFlags::HOST_VISIBLE,
                                )?),
                            None,
                        )?
                    },
                    false,
                ),
            }
        };
        sc.rb_mem = staging_mem;
        unsafe { dev.bind_buffer_memory(staging, staging_mem, 0)? };
        let staging_ptr = unsafe {
            dev.map_memory(staging_mem, 0, size, vk::MemoryMapFlags::empty())? as usize
        };

        // The multisample twin. `pResolveAttachments` must be as long as `pColorAttachments`, so
        // under MSAA every target gets one; a single-sample pass leaves all three null.
        let (msaa_image, msaa_mem, msaa_view) = if samples > 1 {
            let mimg = unsafe {
                dev.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(vk::Extent3D { width, height, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk_sample_flags(samples))
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )?
            };
            sc.depth_image = mimg;
            let mreq = unsafe { dev.get_image_memory_requirements(mimg) };
            let mmem = unsafe {
                dev.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(mreq.size)
                        .memory_type_index(
                            self.find_mem(mreq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                        ),
                    None,
                )?
            };
            sc.depth_mem = mmem;
            unsafe { dev.bind_image_memory(mimg, mmem, 0)? };
            let mview = unsafe {
                dev.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(mimg)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(color_range()),
                    None,
                )?
            };
            sc.depth_view = mview;
            (mimg, mmem, mview)
        } else {
            (vk::Image::null(), vk::DeviceMemory::null(), vk::ImageView::null())
        };

        sc.disarm();
        Ok(ExtraSurface {
            image,
            mem,
            view,
            msaa_image,
            msaa_mem,
            msaa_view,
            staging,
            staging_mem,
            staging_ptr,
            staging_coherent,
            size,
            format,
            row_pitch: e.row_pitch,
        })
    }

    fn ensure_framebuffer(
        &self,
        ss: &mut SizedScratch,
        render_pass: vk::RenderPass,
        with_depth: bool,
        width: u32,
        height: u32,
    ) -> R<vk::Framebuffer> {
        let dev = &self.device;
        // ABI 0.25: under MSAA the framebuffer's attachment ORDER must match the render pass's —
        // [MSAA colour, resolve, (depth)] — so the MSAA view leads and `ss.view` (the real target)
        // becomes the resolve entry. `ss.samples` is fixed for the surface's life, so the two can
        // never disagree.
        let msaa = ss.samples > 1;
        // ABI 0.32 MRT: the view list is built to match `build_render_pass`'s attachment order —
        // `[color0, extra1, …]` single-sample, `[msaa0, resolve0, msaa1, resolve1, …]` under MSAA.
        // With no extras it yields exactly the two fixed arrays this used to hold, which is what
        // keeps the single-target framebuffer bit-identical. `ensure_extras` has already dropped both
        // cached framebuffers if the attachment set changed, so a cached handle here always names
        // views that still exist.
        let views_for = |ss: &SizedScratch| -> Vec<vk::ImageView> {
            let mut v = Vec::with_capacity(1 + ss.extras.len() * 2 + usize::from(msaa));
            if msaa {
                v.push(ss.msaa_view);
                v.push(ss.view);
            } else {
                v.push(ss.view);
            }
            for e in &ss.extras {
                if msaa {
                    v.push(e.msaa_view);
                }
                v.push(e.view);
            }
            v
        };
        if !with_depth {
            if ss.framebuffer == vk::Framebuffer::null() {
                let views = views_for(ss);
                let views: &[vk::ImageView] = &views;
                ss.framebuffer = unsafe {
                    dev.create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(render_pass)
                            .attachments(views)
                            .width(width)
                            .height(height)
                            .layers(1),
                        None,
                    )?
                };
            }
            return Ok(ss.framebuffer);
        }
        // Device-local D32 depth attachment, created once per target. Built into locals and committed
        // to `ss` only once all three succeed, so a mid-way failure frees its own partials rather than
        // leaving the scratch half-armed (it has no Drop impl — `destroy` is manual).
        if !ss.has_depth {
            let dimg = unsafe {
                dev.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(DEPTH_FORMAT)
                        .extent(vk::Extent3D { width, height, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        // Must agree with the colour attachments — see build_render_pass.
                        .samples(vk_sample_flags(ss.samples))
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )?
            };
            let built = (|| -> R<(vk::DeviceMemory, vk::ImageView)> {
                let dreq = unsafe { dev.get_image_memory_requirements(dimg) };
                let dmem = unsafe {
                    dev.allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(dreq.size)
                            .memory_type_index(self.find_mem(
                                dreq.memory_type_bits,
                                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                            )?),
                        None,
                    )?
                };
                if let Err(e) = unsafe { dev.bind_image_memory(dimg, dmem, 0) } {
                    unsafe { dev.free_memory(dmem, None) };
                    return Err(e.into());
                }
                let dview = unsafe {
                    dev.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(dimg)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(DEPTH_FORMAT)
                            .subresource_range(depth_range()),
                        None,
                    )
                };
                match dview {
                    Ok(v) => Ok((dmem, v)),
                    Err(e) => {
                        unsafe { dev.free_memory(dmem, None) };
                        Err(e.into())
                    }
                }
            })();
            match built {
                Ok((dmem, dview)) => {
                    ss.depth_image = dimg;
                    ss.depth_mem = dmem;
                    ss.depth_view = dview;
                    ss.has_depth = true;
                    // Brand-new depth memory is UNDEFINED — the next pass MUST clear, not load.
                    ss.depth_valid = false;
                }
                Err(e) => {
                    unsafe { dev.destroy_image(dimg, None) };
                    return Err(e);
                }
            }
        }
        if ss.framebuffer_depth == vk::Framebuffer::null() {
            // Same order as the colour-only list, with depth LAST — which is where
            // `build_render_pass` puts it whatever the extra count is.
            let mut views = views_for(ss);
            views.push(ss.depth_view);
            let views: &[vk::ImageView] = &views;

            ss.framebuffer_depth = unsafe {
                dev.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(render_pass)
                        .attachments(views)
                        .width(width)
                        .height(height)
                        .layers(1),
                    None,
                )?
            };
        }
        Ok(ss.framebuffer_depth)
    }

    /// Render the triangle (as [`render_triangle`](Self::render_triangle)) into a
    /// device-local buffer whose memory is **exported as an fd** for zero-copy hand-off
    /// — a Linux dma-buf where the driver supports it, else an opaque fd. Proves the GPU
    /// output can be shared with another process/consumer without a host round-trip
    /// (ADR-0002/0003: the replay process hands frames to the presenter/encoder). Also
    /// reads the frame back (host-visible copy) so the caller can verify the render.
    /// Errors if the device can't export memory ([`can_export`](Self::can_export)).
    pub fn export_triangle_dmabuf(&self, width: u32, height: u32) -> R<(Frame, DmaBufExport)> {
        let (frame, export) = self.render_triangle_inner(
            width,
            height,
            [0.05, 0.05, 0.08, 1.0],
            &ForwardedDraw::builtin_triangle(),
            true,
            vk::Format::R8G8B8A8_UNORM,
        )?;
        let export = export.ok_or("device does not support external-memory fd export")?;
        Ok((frame, export))
    }

    fn render_triangle_inner(
        &self,
        width: u32,
        height: u32,
        bg: [f32; 4],
        draw: &ForwardedDraw,
        export: bool,
        format: vk::Format,
    ) -> R<(Frame, Option<DmaBufExport>)> {
        if export && self.external_fd.is_none() {
            return Err("device does not support external-memory fd export".into());
        }
        // ABI 0.32 MRT: this is the UNCACHED executor — it builds one colour image, one framebuffer
        // and one readback, and has no place to put attachments 1..N. It refuses rather than
        // rendering target 0 and losing the others, exactly as it already refuses a descriptor-set
        // draw it cannot bind. The cached path (`render_forwarded_cached_present`) is the only route
        // that serves MRT, and it is the route the device takes.
        if !draw.extra_targets.is_empty() {
            return Err(
                "uncached executor: multi-target passes need the cached path (scratch cache off?)"
                    .into(),
            );
        }
        // Item 9: the color target format is caller-chosen (RGBA8 scanout by default; fp16/RG/… for
        // GLES3 render targets). `export` (dma-buf scanout) is only ever RGBA8, so bpp tracks `format`.
        let dev = &self.device;
        let size = width as u64 * height as u64 * format_bpp(format) as u64;

        // Everything created below is registered into `sc` and freed on Drop — so any early `?`
        // (e.g. a guest-forwarded pipeline that fails to compile) can't leak on the shared device.
        let mut sc = RenderScratch::new(dev);

        // ---- color image (device-local) + view ----
        let image = unsafe {
            dev.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        sc.image = image;
        let img_req = unsafe { dev.get_image_memory_requirements(image) };
        let img_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(img_req.size)
                    .memory_type_index(
                        self.find_mem(img_req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                    ),
                None,
            )?
        };
        sc.img_mem = img_mem;
        unsafe { dev.bind_image_memory(image, img_mem, 0)? };
        let view = unsafe {
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_range()),
                None,
            )?
        };
        sc.view = view;

        // ---- render pass + graphics pipeline (Fix A: memoized across submits when caching is
        // enabled; the pipeline uses dynamic viewport+scissor so one entry serves every size) ----
        // This uncached path binds no descriptor set (it is the bufferless single-draw route), but the
        // pipeline layout is still built from the signature so it keys identically to the cached path.
        // Always the CLEAR variant: this path has no readback buffer to seed the image from and keeps
        // nothing between submits, so it never serves a LOAD segment of either flavour
        // (`render_forwarded_present` rejects one here, and `pass_resident` reports false for it).
        let sig = self.desc_sig_for(draw);
        // **A draw that declares resources cannot come down this route, and refusing it is not
        // pedantry — it is the difference between a dropped frame and a dead process.** The layout is
        // built from the signature, so a draw whose shaders declare a UBO or a sampler produces a
        // pipeline that expects set 0 bound, and nothing here ever binds it. The draw then reads a
        // descriptor that was never written: not a wrong pixel, but a NULL dereference deep inside the
        // vendor driver (`libnvidia-eglcore`, faulting at 0xf8), which kills the device server and
        // every VM it serves along with it. `vkcube` does exactly this — an fp16 target routes it here
        // for the format, and its shaders declare a UBO at (0,0) and a combined sampler at (0,1).
        //
        // The bufferless built-in triangle reflects nothing, so `desc_sig_of` returns `None` and the
        // path this executor genuinely serves is untouched.
        if let Some(s) = sig.as_ref() {
            return Err(format!(
                "the uncached executor cannot serve a draw that declares {} descriptor resource(s) \
                 across {} set(s): it binds no descriptor set, so the draw would read an unwritten \
                 descriptor and fault inside the driver. Route it through the cached present path.",
                s.res.len(),
                s.sets
            )
            .into());
        }
        let (render_pass, pipeline, _layout) =
            self.pipeline_for(&mut sc, draw, format, 1, sig.as_ref(), false, false)?;

        // ---- framebuffer (per-frame; binds this frame's view to the render pass) ----
        let views = [view];
        let framebuffer = unsafe {
            dev.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&views)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )?
        };
        sc.framebuffer = framebuffer;

        // ---- host-visible readback buffer ----
        let readback = unsafe {
            dev.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        sc.readback = readback;
        let rb_req = unsafe { dev.get_buffer_memory_requirements(readback) };
        let (rb_type, rb_coherent) = self.find_readback_mem(rb_req.memory_type_bits)?;
        let rb_mem = unsafe {
            dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(rb_req.size)
                    .memory_type_index(rb_type),
                None,
            )?
        };
        sc.rb_mem = rb_mem;
        unsafe { dev.bind_buffer_memory(readback, rb_mem, 0)? };

        // ---- optional device-local, exportable buffer ----
        let (export_buffer, export_mem, export_size, handle_flag, handle_str) = if export {
            let (flag, s) = if self.dma_buf_supported {
                (vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT, "dma-buf")
            } else {
                (vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD, "opaque-fd")
            };
            let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default().handle_types(flag);
            let ebuf = unsafe {
                dev.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(vk::BufferUsageFlags::TRANSFER_DST)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE)
                        .push_next(&mut ext_buf),
                    None,
                )?
            };
            let ereq = unsafe { dev.get_buffer_memory_requirements(ebuf) };
            let mut export_alloc = vk::ExportMemoryAllocateInfo::default().handle_types(flag);
            let emem = unsafe {
                dev.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(ereq.size)
                        .memory_type_index(
                            self.find_mem(ereq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                        )
                        .push_next(&mut export_alloc),
                    None,
                )?
            };
            unsafe { dev.bind_buffer_memory(ebuf, emem, 0)? };
            (Some(ebuf), Some(emem), ereq.size, flag, s)
        } else {
            (None, None, 0, vk::ExternalMemoryHandleTypeFlags::empty(), "")
        };
        if let Some(b) = export_buffer {
            sc.export_buffer = b;
        }
        if let Some(m) = export_mem {
            sc.export_mem = m;
        }

        // ---- record ----
        let pool = unsafe {
            dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family),
                None,
            )?
        };
        sc.pool = pool;
        let cmd = unsafe {
            dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        unsafe {
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let clears = [vk::ClearValue {
                color: vk::ClearColorValue { float32: bg },
            }];
            dev.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    })
                    .clear_values(&clears),
                vk::SubpassContents::INLINE,
            );
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            // ABI 0.21: `build_pipeline` declares BLEND_CONSTANTS dynamic on EVERY pipeline, so this
            // uncached path has to set them too or the state would be undefined at the draw. A
            // bufferless draw carries no forwarded blend state, so this is `[0; 4]` in practice.
            dev.cmd_set_blend_constants(cmd, &blend_constants_of(draw));
            // Dynamic viewport+scissor for this frame's size (Fix A: keeps the pipeline itself
            // resolution-independent so it is reused across differently-sized submits).
            dev.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: width as f32,
                    height: height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            dev.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width, height },
                }],
            );
            dev.cmd_draw(cmd, draw.vertex_count, 1, 0, 0); // no vertex buffer → SM execution
            dev.cmd_end_render_pass(cmd);

            // image is TRANSFER_SRC_OPTIMAL; copy it into the readback (and export) buffers.
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D { width, height, depth: 1 });
            dev.cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback,
                &[region],
            );
            if let Some(ebuf) = export_buffer {
                dev.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    ebuf,
                    &[region],
                );
            }
            dev.end_command_buffer(cmd)?;
        }

        // ---- submit + fence ----
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None)? };
        sc.fence = fence;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        unsafe {
            dev.queue_submit(self.queue, &submit, fence)?;
        }
        self.wait_fence(fence)?;

        // ---- read back (HOST_CACHED: invalidate so the GPU's writes are visible before the
        // cached, fast read; coherent memory needs none — reading uncached memory dominated) ----
        let rgba = unsafe {
            let ptr = dev.map_memory(rb_mem, 0, size, vk::MemoryMapFlags::empty())? as *const u8;
            if !rb_coherent {
                dev.invalidate_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                    .memory(rb_mem)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)])?;
            }
            let out = std::slice::from_raw_parts(ptr, size as usize).to_vec();
            dev.unmap_memory(rb_mem);
            out
        };

        // ---- export the device-local buffer's memory as an fd (after the GPU wrote it) ----
        let export = if let Some(emem) = export_mem {
            let raw = unsafe {
                self.external_fd.as_ref().unwrap().get_memory_fd(
                    &vk::MemoryGetFdInfoKHR::default().memory(emem).handle_type(handle_flag),
                )?
            };
            // SAFETY: `raw` is a fresh fd owned by us (Vulkan dup'd it); OwnedFd closes it.
            // The exported fd keeps its own reference to the underlying allocation, so freeing
            // the VkDeviceMemory when `sc` drops does not invalidate it (Vulkan spec).
            let fd = unsafe { OwnedFd::from_raw_fd(raw) };
            Some(DmaBufExport { fd, size: export_size, handle_type: handle_str })
        } else {
            None
        };

        // All per-render objects are freed by `sc`'s Drop as it goes out of scope here — on this
        // success path and on every early `?` above alike. The export fd (extracted above) keeps
        // its own reference, so freeing export_mem in Drop does not invalidate it.
        Ok((Frame { width, height, rgba }, export))
    }
}

impl infinigpu_hal::GpuBackend for HostGpu {
    fn caps(&self) -> infinigpu_hal::GpuCaps {
        use ash::vk::DriverId;
        use infinigpu_hal::Vendor;
        let vendor = match self.driver_id {
            DriverId::NVIDIA_PROPRIETARY => Vendor::Nvidia,
            DriverId::MESA_RADV | DriverId::AMD_PROPRIETARY | DriverId::AMD_OPEN_SOURCE => {
                Vendor::Amd
            }
            DriverId::INTEL_OPEN_SOURCE_MESA | DriverId::INTEL_PROPRIETARY_WINDOWS => Vendor::Intel,
            DriverId::MESA_LLVMPIPE => Vendor::Software,
            _ => Vendor::Other,
        };
        infinigpu_hal::GpuCaps {
            vendor,
            device_name: self.device_name.clone(),
            driver_name: self.driver_name.clone(),
            vulkan_render: true,
            // Vulkan core exposes timestamp queries; external memory (dma-buf) and a
            // global-priority hint are broadly available on the discrete vendors.
            timestamp_queries: true,
            external_memory: true,
            global_priority: matches!(vendor, Vendor::Nvidia | Vendor::Amd | Vendor::Intel),
        }
    }
}

impl Drop for HostGpu {
    fn drop(&mut self) {
        // Persist compiled pipelines to the shared on-disk cache (if enabled) while the device +
        // cache are still alive.
        self.save_pipeline_cache();
        unsafe {
            let _ = self.device.device_wait_idle();
            // Fix D: free the imported guest-scanout buffers/memory before the device (freeing the
            // VkDeviceMemory does NOT unmap the guest RAM — the import doesn't own it).
            self.forget_all_guest_imports();
            // Phase-2c: free every cached descriptor-set layout built for a DescriptorSig. Walks the
            // cache's `owned` list, not its map — a map entry may alias the shared empty layout.
            let mut layouts = self.desc_set_layouts.lock().unwrap_or_else(|e| e.into_inner());
            layouts.clear(&self.device);
            // Fix F: free the resident texture + mesh caches and the one-off upload context (device is
            // idle after the wait above). Log the hit rate — steady state approaches 100% (each hit is
            // a per-frame image/mesh upload + alloc avoided).
            {
                let mut tc = self.tex_cache.lock().unwrap_or_else(|e| e.into_inner());
                if tc.hits + tc.misses > 0 {
                    eprintln!("resource cache: textures {} hit / {} miss", tc.hits, tc.misses);
                }
                for (_, t) in tc.map.drain() {
                    t.destroy(&self.device);
                }
            }
            {
                let mut gc = self.geom_cache.lock().unwrap_or_else(|e| e.into_inner());
                if gc.hits + gc.misses > 0 {
                    eprintln!("resource cache: meshes {} hit / {} miss", gc.hits, gc.misses);
                }
                for (_, r) in gc.map.drain() {
                    r.gpu.destroy(&self.device);
                }
            }
            if let Some(ctx) = self.upload_ctx.lock().unwrap_or_else(|e| e.into_inner()).take() {
                ctx.destroy(&self.device);
            }
            // Pooled descriptor sets + the suballocated UBO/SSBO arena. Report how much of the
            // per-segment churn they actually absorbed — a high `fallback` means the arena is
            // declining real work and the win is smaller than the design implies.
            {
                let mut p = self.desc_pools.lock().unwrap_or_else(|e| e.into_inner());
                let mut a = self.buf_arena.lock().unwrap_or_else(|e| e.into_inner());
                if p.served + p.fell_back + a.suballocs + a.fell_back > 0 {
                    eprintln!(
                        "desc arena: sets {} pooled / {} fallback ({} pool(s)); buffers {} suballocated / {} fallback ({} chunk(s))",
                        p.served,
                        p.fell_back,
                        p.pools.len(),
                        a.suballocs,
                        a.fell_back,
                        a.chunks.len()
                    );
                }
                p.destroy(&self.device);
                a.destroy(&self.device);
            }
            // EVERY child object before the device. These caches own images, memory, framebuffers,
            // command pools, fences, pipelines, layouts, shader modules and render passes; destroying
            // the device with them still live is invalid usage, and in a long-lived process that
            // opens a device per VM it is also where the VRAM goes.
            for (_, ss) in self.scratch_cache.get_mut().unwrap_or_else(|e| e.into_inner()).drain() {
                ss.destroy(&self.device);
            }
            self.obj_cache.get_mut().unwrap_or_else(|e| e.into_inner()).clear(&self.device);
            if self.pipeline_cache != vk::PipelineCache::null() {
                self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
        // keep `entry`/`physical` fields read so they aren't flagged unused
        let _ = (&self.entry, self.physical);
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(0)
        .layer_count(1)
}

/// Subresource range for a depth attachment view (Phase-2d) — the DEPTH aspect of `DEPTH_FORMAT`.
fn depth_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::DEPTH)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(0)
        .layer_count(1)
}

fn cstr_to_string(buf: &[std::os::raw::c_char]) -> String {
    cstr_from_arr(buf).to_string_lossy().into_owned()
}

fn cstr_from_arr(buf: &[c_char]) -> &CStr {
    // SAFETY: Vulkan guarantees these fixed-size name arrays are NUL-terminated.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ABI 0.19 texture routing. This is the item-6 desktop-background bug in miniature, and it is
    /// arithmetic, so it belongs off-hardware: a GPU test would only show "something rendered", never
    /// that the wallpaper quad had been handed the icon atlas.
    ///
    /// The live shape: zink declares its combined samplers at (2, 128) and (2, 129) — `zink_binding()`
    /// is `gl_shader_stage * 32 + index`, so FRAGMENT samplers start at 128 — but the guest, which
    /// forwards every texture bound in every bound set, hands over THREE, because a set left bound by
    /// an earlier draw is still resident. Its list is sorted by (set, binding), so the stale
    /// low-binding texture sorts FIRST; under positional routing it took slot 0 and the wallpaper
    /// landed on the icon's sampler, rendering a 48x48 icon magnified over 1920x1080. The skew is
    /// whole-list, not off-by-one. Under identity routing the stale texture matches nothing and is
    /// dropped, and every other texture lands where the guest bound it.
    #[test]
    fn textures_bind_by_identity_not_by_position() {
        let slot = |set, binding| ReflectedRes {
            set,
            binding,
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            count: 1,
            stages: vk::ShaderStageFlags::FRAGMENT,
        };
        // Deliberately SPARSE: nothing is declared between binding 0 and 128, so anything that indexed
        // by binding number (rather than by an exact match) would break here.
        let slots = [slot(2, 128), slot(2, 129)];

        // Texture 0 is bound at (2, 0) — a slot from an earlier draw's shader that this pipeline never
        // declares, and the lowest binding, so it sorts first. 1 and 2 are the ones actually sampled.
        let ids = [Some((2, 0)), Some((2, 128)), Some((2, 129))];
        let c = claim_sampler_slots(&slots, ids.into_iter(), true);
        assert_eq!(c.pick, vec![None, Some(0), Some(1)], "the unsampled texture is dropped, not shifted");
        assert_eq!(c.claim, vec![Some(1), Some(2)], "every declared slot gets the texture bound there");
        assert_eq!((c.collided, c.anonymous), (0, 0), "a texture this pipeline ignores is NOT an anomaly");

        // The same input under the old positional rule: texture 0 steals slot 0 and texture 1 — the
        // wallpaper — lands on the icon's sampler. Pinned so the regression is legible, not to bless it.
        let c = claim_sampler_slots(&slots, ids.into_iter(), false);
        assert_eq!(c.pick, vec![Some(0), Some(1), None], "positional: everything shifted by one");

        // Order on the wire is irrelevant now — identity, not index, decides.
        let c = claim_sampler_slots(&slots, [Some((2, 129)), Some((2, 128))].into_iter(), true);
        assert_eq!(c.pick, vec![Some(1), Some(0)], "reversed wire order still routes correctly");

        // Fewer forwarded than declared: slot 1 stays unclaimed so the caller pads it with 1x1 white
        // (an unwritten descriptor would sample the previous draw's image out of recycled pool memory).
        let c = claim_sampler_slots(&slots, [Some((2, 128))].into_iter(), true);
        assert_eq!(c.claim, vec![Some(0), None], "an unclaimed declared slot is reported for padding");

        // Two textures claiming one identity (malformed — the guest gathers each (set, binding) once):
        // first writer wins, the loser is dropped rather than overwriting a good descriptor.
        let c = claim_sampler_slots(&slots, [Some((2, 128)), Some((2, 128))].into_iter(), true);
        assert_eq!(c.pick, vec![Some(0), None]);
        assert_eq!(c.collided, 1, "a duplicate identity IS an anomaly worth reporting");

        // An identity-carrying frame with one texture that has none: dropped and counted. There is no
        // index left to fall back on once its neighbours have been routed by identity.
        let c = claim_sampler_slots(&slots, [Some((2, 128)), None].into_iter(), true);
        assert_eq!(c.pick, vec![Some(0), None]);
        assert_eq!(c.anonymous, 1);

        // No slots at all (an untextured pipeline): everything drops, nothing panics on the empty vec.
        let c = claim_sampler_slots(&[], [Some((2, 128))].into_iter(), true);
        assert_eq!(c.pick, vec![None]);
        assert!(c.claim.is_empty());
    }

    /// ABI 0.20 swizzle: the wire word → `VkComponentMapping`, including the zero-is-identity rule that
    /// is why the field needs no flag bit.
    #[test]
    fn swizzle_word_maps_to_a_component_mapping_and_zero_is_identity() {
        use infinigpu_abi::wire::tex_swizzle as TS;
        let m = map_tex_swizzle(0);
        assert_eq!(
            (m.r, m.g, m.b, m.a),
            (
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY
            ),
            "an absent/zero swizzle word is the unswizzled view — the pre-0.20 behaviour"
        );
        let z = vk::ComponentMapping::default();
        assert_eq!((m.r, m.g, m.b, m.a), (z.r, z.g, z.b, z.a), "it is the zero VkComponentMapping");
        // GL_LUMINANCE emulated on an R8 image: rgb all read red, alpha reads a constant 1.
        let m = map_tex_swizzle(TS::pack(TS::R, TS::R, TS::R, TS::ONE));
        assert_eq!(
            (m.r, m.g, m.b, m.a),
            (
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::ONE
            )
        );
        // Channels are independent — a packing bug that leaked one byte into another would show here.
        let m = map_tex_swizzle(TS::pack(TS::A, TS::B, TS::G, TS::ZERO));
        assert_eq!(
            (m.r, m.g, m.b, m.a),
            (
                vk::ComponentSwizzle::A,
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::ZERO
            )
        );
    }

    /// **The resident-texture cache must not alias two views of the same pixels.** The cache entry owns
    /// a `VkImageView`, and the swizzle is baked into that view — so a key made of content + dimensions +
    /// sampler + format alone would make the SECOND of any such pair a cache HIT on the first and
    /// silently sample the first one's channels. GL produces that pair routinely: zink emulates
    /// `GL_ALPHA` / `GL_LUMINANCE` / `GL_LUMINANCE_ALPHA` as ONE `R8`/`RG8` image seen through three
    /// different component mappings, and `zink_clamp_void_swizzle` gives an alpha-less view of an RGBA
    /// image `A = ONE` while a plain view of the same bytes keeps the real alpha.
    #[test]
    fn tex_key_separates_two_swizzles_of_the_same_pixels() {
        use infinigpu_abi::wire::tex_swizzle as TS;
        let px = [1u8, 2, 3, 4];
        let tex = |swz: u32| Texture {
            width: 1,
            height: 1,
            rgba: &px,
            format: vk::Format::R8G8B8A8_UNORM,
            sampler: SamplerCfg::default(),
            desc_id: None,
            swizzle: map_tex_swizzle(swz),
            row_pitch: 0,
            ident: None,
        };
        let plain = tex_key(&tex(TS::IDENTITY));
        // mutter's alpha-less RGB background image: same bytes, A forced to 1.
        let void_alpha = tex_key(&tex(TS::pack(TS::R, TS::G, TS::B, TS::ONE)));
        // GL_LUMINANCE and GL_ALPHA over the same single-channel bytes.
        let luminance = tex_key(&tex(TS::pack(TS::R, TS::R, TS::R, TS::ONE)));
        let alpha = tex_key(&tex(TS::pack(TS::ZERO, TS::ZERO, TS::ZERO, TS::R)));
        assert_ne!(plain, void_alpha, "A=ONE must not reuse the unswizzled view");
        assert_ne!(plain, luminance);
        assert_ne!(luminance, alpha, "two emulated GL formats over one image are distinct textures");
        assert_ne!(void_alpha, luminance);
        // The explicit component-identity spelling is the same view as the zero word, so it MUST hit
        // the same entry — otherwise every unswizzled texture would be cached twice.
        assert_eq!(
            plain,
            tex_key(&tex(TS::pack(TS::R, TS::G, TS::B, TS::A))),
            "identity spelled out is still identity — one cache entry, not two"
        );
    }

    /// **ABI 0.29 — magnification and minification are independent, and the cache must know it.**
    /// The ICD used to derive the whole filter state from `magFilter`, so `(MIN=LINEAR, MAG=NEAREST)`
    /// — what any downscaled image asks for — minified with the nearest filter and aliased. Two things
    /// have to hold for the split to be real: an old payload (one that never mentioned minification)
    /// must key and render exactly as it did before, and two samplers differing only in min filter must
    /// not collide in a cache that hands back a whole `VkSampler`.
    #[test]
    fn the_min_filter_is_its_own_filter_and_its_own_cache_entry() {
        use infinigpu_abi::wire::sampler_flags as SF;

        // The wire's compatibility rule: without the marker, min mirrors mag — both spellings of it.
        assert!(SF::linear_min(SF::LINEAR), "a pre-0.29 LINEAR texdesc filtered BOTH ways linearly");
        assert!(!SF::linear_min(0), "and a pre-0.29 nearest texdesc filtered both ways nearest");
        // With the marker, the value bit is authoritative — including when it says nearest, which is
        // the case a bare value bit could not distinguish from an encoder that predates the split.
        assert!(SF::linear_min(SF::LINEAR | SF::pack_filter_min(true)));
        assert!(!SF::linear_min(SF::LINEAR | SF::pack_filter_min(false)));
        assert!(SF::linear_min(SF::pack_filter_min(true)), "linear min under a nearest mag is legal");

        let px = [1u8, 2, 3, 4];
        let tex = |s: SamplerCfg| Texture {
            width: 1,
            height: 1,
            rgba: &px,
            format: vk::Format::R8G8B8A8_UNORM,
            sampler: s,
            desc_id: None,
            swizzle: vk::ComponentMapping::default(),
            row_pitch: 0,
            ident: None,
        };
        let mag_linear = SamplerCfg { linear: true, ..SamplerCfg::default() };
        // The GL pairing that was being replayed wrong: smooth minification, sharp magnification.
        let min_linear_only = SamplerCfg { linear: false, linear_min: Some(true), ..SamplerCfg::default() };
        let both_linear = SamplerCfg { linear: true, linear_min: Some(true), ..SamplerCfg::default() };
        let mag_only = SamplerCfg { linear: true, linear_min: Some(false), ..SamplerCfg::default() };

        assert_eq!(
            tex_key(&tex(mag_linear)),
            tex_key(&tex(both_linear)),
            "a payload that never expressed a min filter meant 'mirror mag' — it must hit the same \
             entry a 0.29 payload spelling that out does, or the split invalidates every old cache hit"
        );
        assert_ne!(
            tex_key(&tex(mag_linear)),
            tex_key(&tex(mag_only)),
            "linear mag + NEAREST min is a different sampler and must not reuse the all-linear one"
        );
        assert_ne!(tex_key(&tex(mag_only)), tex_key(&tex(min_linear_only)));

        // And the resolution the sampler-creation sites actually read.
        assert!(mag_linear.min_filter_linear(), "no opinion ⇒ mirror mag");
        assert!(min_linear_only.min_filter_linear());
        assert!(!mag_only.min_filter_linear());
    }

    /// ABI 0.17 per-draw scissor: the wire rect → `VkRect2D` clamp. Pure arithmetic, so it is pinned
    /// off-hardware — a clip rect that is wrong by a pixel is invisible in a test that only checks
    /// "something rendered", and a negative offset is a Vulkan validation error, not a soft failure.
    #[test]
    fn scissor_clamps_into_the_render_target_and_zero_means_none() {
        // No scissor (a draw recorded before any vkCmdSetScissor) ⇒ caller keeps the full frame.
        assert!(clamp_scissor([0, 0, 0, 0], 100, 50).is_none(), "zero width ⇒ no scissor");
        assert!(clamp_scissor([10, 10, 0, 20], 100, 50).is_none(), "zero width wins over an offset");
        // A rect fully inside passes through untouched.
        let r = clamp_scissor([10, 5, 20, 30], 100, 50).unwrap();
        assert_eq!((r.offset.x, r.offset.y), (10, 5));
        assert_eq!((r.extent.width, r.extent.height), (20, 30));
        // A negative origin is pushed to 0 and the extent SHRINKS by the same amount — the right edge
        // must stay where the guest put it, or the clip silently widens.
        let r = clamp_scissor([-4, -6, 20, 30], 100, 50).unwrap();
        assert_eq!((r.offset.x, r.offset.y), (0, 0));
        assert_eq!((r.extent.width, r.extent.height), (16, 24), "right/bottom edge preserved");
        // A rect running past the target is cropped to it.
        let r = clamp_scissor([90, 40, 50, 50], 100, 50).unwrap();
        assert_eq!((r.extent.width, r.extent.height), (10, 10));
        // Entirely off-screen ⇒ zero extent (draws nothing), never an out-of-bounds rect.
        let r = clamp_scissor([200, 200, 10, 10], 100, 50).unwrap();
        assert_eq!((r.offset.x, r.offset.y), (100, 50));
        assert_eq!((r.extent.width, r.extent.height), (0, 0));
        // Hostile extremes must not overflow/panic.
        let r = clamp_scissor([i32::MIN, i32::MIN, i32::MAX, i32::MAX], 100, 50).unwrap();
        assert_eq!((r.extent.width, r.extent.height), (0, 0));
    }

    /// Fix D: render straight into an imported page-aligned host buffer (standing in for the
    /// memfd-backed guest scanout) and prove the pixels are byte-identical to the CPU-copy path.
    /// Validates the whole `VK_EXT_external_memory_host` import + `cmd_copy_image_to_buffer` →
    /// guest-RAM writeback mechanic on real silicon, without needing a full guest/QEMU stack.

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn render_forwarded_zerocopy_matches_builtin() {
        use std::alloc::{alloc_zeroed, dealloc, Layout};
        // The zero-copy path reuses the (w,h) scratch, so the scratch cache must be on.
        std::env::set_var("INFINIGPU_SCRATCH_CACHE", "1");
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        if !gpu.supports_zerocopy_scanout() {
            eprintln!("skipping: no VK_EXT_external_memory_host on {}", gpu.device_name());
            return;
        }
        let (w, h) = (256u32, 256u32);
        let draw = ForwardedDraw::builtin_triangle();
        let bg = [0.02f32, 0.02, 0.03, 1.0];

        // Reference via the normal (copy) path.
        let reference = gpu.render_forwarded(w, h, bg, &draw).expect("reference render");

        // A page-aligned host buffer standing in for guest scanout RAM.
        let size = (w * h * 4) as usize;
        let align = 4096usize;
        let alloc = size.div_ceil(align) * align;
        let layout = Layout::from_size_align(alloc, align).expect("layout");
        // SAFETY: nonzero layout; freed below with the same layout.
        let raw = unsafe { alloc_zeroed(layout) };
        assert!(!raw.is_null(), "alloc");

        // SAFETY: `raw` is page-aligned and `[raw, raw+size)` is valid for the render's lifetime.
        unsafe {
            gpu.render_forwarded_zerocopy(w, h, bg, &draw, raw, /*RGBA8*/ 0)
                .expect("zerocopy render");
        }
        let got = unsafe { std::slice::from_raw_parts(raw as *const u8, size) };
        let lit = got
            .chunks_exact(4)
            .filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
            .count();
        eprintln!("render_forwarded_zerocopy: lit={lit}/{}, matches builtin", w * h);
        assert_eq!(
            got,
            reference.rgba.as_slice(),
            "zerocopy pixels must be identical to the copy path"
        );
        unsafe { dealloc(raw, layout) };
    }

    /// **Zero-copy scanout in BGRA8 — the format the desktop actually presents in.**
    ///
    /// The fast path used to hardcode `R8G8B8A8_UNORM`, and the device consequently gated it on "is
    /// the wire tag 0", so a BGRA8 scanout — every GNOME frame — fell back to the one-copy present
    /// and paid the CPU memcpy this path exists to remove (~1.07 ms/batch over nine 1080p passes).
    ///
    /// The assertion is not "it renders": it is that the channel ORDER differs from RGBA8 in exactly
    /// the way BGRA8 means. A format parameter that were accepted and then ignored would produce
    /// byte-identical output to the RGBA8 run and pass a weaker test.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn zerocopy_scanout_honours_a_bgra8_target() {
        use infinigpu_abi::wire::tex_format as T;
        use std::alloc::{alloc_zeroed, dealloc, Layout};
        std::env::set_var("INFINIGPU_SCRATCH_CACHE", "1");
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        if !gpu.supports_zerocopy_scanout() {
            eprintln!("skipping: no VK_EXT_external_memory_host on {}", gpu.device_name());
            return;
        }
        let (w, h) = (64u32, 64u32);
        // A background whose channels are all distinct, so a swap cannot hide: R high, G mid, B low.
        let bg = [1.0f32, 0.5, 0.0, 1.0];
        let draw = ForwardedDraw::builtin_triangle();
        let size = (w * h * 4) as usize;
        let layout = Layout::from_size_align(size.div_ceil(4096) * 4096, 4096).expect("layout");

        let render = |tag: u32| -> Vec<u8> {
            // SAFETY: nonzero layout; the allocation is page-aligned, valid for the whole render, and
            // freed with the same layout below.
            let raw = unsafe { alloc_zeroed(layout) };
            assert!(!raw.is_null(), "alloc");
            // SAFETY: `raw` is page-aligned and `[raw, raw+size)` is valid for the render's lifetime.
            unsafe {
                gpu.render_forwarded_zerocopy(w, h, bg, &draw, raw, tag)
                    .unwrap_or_else(|e| panic!("zerocopy render (tag {tag}): {e}"));
            }
            let out = unsafe { std::slice::from_raw_parts(raw as *const u8, size) }.to_vec();
            unsafe { dealloc(raw, layout) };
            out
        };

        let rgba = render(T::RGBA8_UNORM);
        let bgra = render(T::B8G8R8A8_UNORM);

        // A corner pixel is background in both runs — the built-in triangle does not reach it.
        let corner = |f: &[u8]| (f[0], f[1], f[2], f[3]);
        let (r0, g0, b0, a0) = corner(&rgba);
        let (r1, g1, b1, a1) = corner(&bgra);
        assert_eq!((r0, a0), (255, 255), "RGBA8: red channel first, opaque");
        assert!(b0 < 32, "RGBA8: blue is the low channel — got {b0}");
        // BGRA8 writes the SAME colour with B and R swapped in memory, so the first byte is now the
        // low channel and the third is the high one.
        assert!(r1 < 32, "BGRA8: first byte must be the BLUE channel — got {r1}");
        assert_eq!((b1, a1), (255, 255), "BGRA8: third byte must be the RED channel, opaque");
        assert_eq!(g0, g1, "the middle channel is in the same place in both layouts");
        assert_ne!(rgba, bgra, "a format parameter that were ignored would produce identical bytes");
        eprintln!(
            "zerocopy_scanout_honours_a_bgra8_target: OK (rgba corner={:?}, bgra corner={:?})",
            (r0, g0, b0, a0),
            (r1, g1, b1, a1)
        );
    }

    /// The LOAD half of zero-copy: seeding a pass from the guest's OWN pages must produce the same
    /// pixels as copying those pages into a host staging buffer first.
    ///
    /// This is the read direction of what [`render_forwarded_zerocopy_matches_builtin`] pins for the
    /// write direction, and it is worth its own test because the failure mode is silent. A
    /// `bufferOffset` that is not a multiple of the texel size, an import whose span rounds the wrong
    /// way, an alignment fixup that shifts the base without shifting the offset — every one of those
    /// yields a *plausible* frame (right size, right format, pixels present) that is displaced or
    /// stale. Only comparing against the copy path on a seed with STRUCTURE — a per-pixel gradient,
    /// not a flat fill — makes a shift of even one pixel a failed assertion.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn guest_pages_load_matches_the_copied_preload() {
        use std::alloc::{alloc, dealloc, Layout};
        std::env::set_var("INFINIGPU_SCRATCH_CACHE", "1");
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        if !gpu.supports_zerocopy_scanout() {
            eprintln!("skipping: no VK_EXT_external_memory_host on {}", gpu.device_name());
            return;
        }
        let (w, h) = (256u32, 256u32);
        let size = (w * h * 4) as usize;
        let bg = [0.02f32, 0.02, 0.03, 1.0];

        // A seed with per-pixel structure: a flat fill cannot tell a correct load from one that is
        // offset, mirrored, or reading a neighbouring page.
        let align = 4096usize;
        let layout = Layout::from_size_align(size.div_ceil(align) * align, align).expect("layout");
        // SAFETY: nonzero layout; every byte is written below; freed with the same layout.
        let raw = unsafe { alloc(layout) };
        assert!(!raw.is_null(), "alloc");
        // SAFETY: `raw` is valid for `size` bytes and uninitialised — write, never read, first.
        let seed = unsafe { std::slice::from_raw_parts_mut(raw, size) };
        for y in 0..h as usize {
            for x in 0..w as usize {
                let p = (y * w as usize + x) * 4;
                seed[p] = x as u8;
                seed[p + 1] = y as u8;
                seed[p + 2] = (x ^ y) as u8;
                seed[p + 3] = 0xff;
            }
        }
        let copied: Vec<u8> = seed.to_vec();

        // Two renders that differ ONLY in where the host reads the seed from. Distinct targets so
        // neither can be served out of the other's resident surface.
        let render = |load: PassLoad<'_>, target: u64| -> Vec<u8> {
            let mut out = vec![0u8; size];
            gpu.render_forwarded_present(
                w,
                h,
                bg,
                load,
                0,
                1,
                target,
                true,
                &ForwardedDraw::builtin_triangle(),
                |px| {
                    out[..px.len()].copy_from_slice(px);
                    true
                },
            )
            .expect("render");
            out
        };
        let via_copy = render(PassLoad::Preload(&copied), 0x2_0000_0000);
        let via_pages =
            render(PassLoad::GuestPages { addr: raw as usize, len: size }, 0x3_0000_0000);

        // The seed must actually have survived into the output, or both sides could agree on a frame
        // that simply discarded it — which is the bug this is here to catch.
        let kept = via_copy
            .chunks_exact(4)
            .zip(copied.chunks_exact(4))
            .filter(|(o, s)| o[0] == s[0] && o[1] == s[1] && o[2] == s[2])
            .count();
        assert!(kept > (w * h) as usize / 4, "the LOAD kept only {kept} seed pixels — not a load");
        let diff = via_pages.iter().zip(&via_copy).filter(|(a, b)| a != b).count();
        eprintln!(
            "guest_pages_load: seed pixels kept={kept}/{}, bytes differing from the copy path={diff}",
            w * h
        );
        assert_eq!(via_pages, via_copy, "zero-copy LOAD must be byte-identical to the copied preload");
        unsafe { dealloc(raw, layout) };
    }

    /// **The gate on encoding the frame where it already lives.** Reports, rather than asserts, which
    /// external handle types this driver would export a resident colour surface as.
    ///
    /// It asserts nothing because the answer is a property of the driver, not of this code, and the
    /// design that depends on it has to be chosen with the real answer in hand: an empty list means
    /// the encoder cannot be handed the image and the frame has to leave the GPU some other way. What
    /// it does guarantee is that the question is asked about the image the host ACTUALLY builds —
    /// same format, same tiling, same usage — because a driver's answer changes with all three, and
    /// an export probe on a simplified image is a probe about an image nobody creates.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn report_whether_the_resident_surface_can_be_exported() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        // A BUFFER is the other shape a consumer might want — a VRAM→VRAM copy into a linear,
        // tightly-packed layout, for an encoder that cannot describe the image's tiling. Probed here
        // because nothing else in this crate ever asked, and a design that assumed it would have
        // been assuming.
        // Asked per usage, because the answer is allowed to differ by usage and the codebase already
        // exports a TRANSFER_DST buffer as a dma-buf successfully (`convert_present_export_dmabuf`).
        // If the probe were to disagree with a path that demonstrably works, the probe would be the
        // thing that is wrong, and shipping it would disable a working route on a real driver.
        for (tag, usage) in [
            ("TRANSFER_DST", vk::BufferUsageFlags::TRANSFER_DST),
            (
                "TRANSFER_DST|SRC",
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            ),
        ] {
            let buf = gpu.exportable_buffer_handles(usage);
            eprintln!(
                "export probe [{}] BUFFER({tag}): {}",
                gpu.device_name(),
                if buf.is_empty() { "NONE".into() } else { format!("{buf:?}") }
            );
        }
        for (tag, fmt) in [
            ("RGBA8", vk::Format::R8G8B8A8_UNORM),
            ("BGRA8", vk::Format::B8G8R8A8_UNORM),
        ] {
            let h = gpu.exportable_scanout_handles(fmt);
            let names: Vec<&str> = h
                .iter()
                .map(|x| match *x {
                    vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT => "dma_buf",
                    vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD => "opaque_fd",
                    _ => "?",
                })
                .collect();
            eprintln!(
                "export probe [{}] {tag}: {}",
                gpu.device_name(),
                if names.is_empty() { "NONE — the encoder cannot take this image".into() } else { names.join(", ") }
            );
        }
    }

    /// **The frame can leave the GPU as a handle, not as bytes.** Renders a real frame, then exports
    /// the surface it landed in and the completion signal for it.
    ///
    /// This is the foundation the resident-encode path stands on, and every part of it is a claim
    /// that only a run can settle. Exportability is decided at ALLOCATION time — an image built
    /// without `VkExternalMemoryImageCreateInfo`, or memory without `VkExportMemoryAllocateInfo`,
    /// cannot be exported later no matter what the format properties say — so a driver that reports
    /// `opaque_fd` as an exportable handle type and a build path that forgets to ask for it produce
    /// exactly the same silence. Asserting on a real fd is what distinguishes them.
    ///
    /// The size assertion matters too: a tiled image's allocation is larger than its pixel count, and
    /// an importer handed `width*height*4` would map a truncated view of it.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn a_rendered_surface_exports_as_a_real_fd() {
        use std::os::fd::{FromRawFd, OwnedFd};
        std::env::set_var("INFINIGPU_SCRATCH_CACHE", "1");
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let (w, h) = (256u32, 256u32);
        const TARGET: u64 = 0x6_0000_0000;
        if gpu.exportable_scanout_handles(vk::Format::R8G8B8A8_UNORM).is_empty() {
            eprintln!("skipping: {} exports no handle type for a colour surface", gpu.device_name());
            return;
        }
        // A surface only exists once something has rendered into it, and only advertises itself once
        // the render completed — so render first, and to an addressable target.
        gpu.render_forwarded_present(
            w, h, [0.02, 0.02, 0.03, 1.0], PassLoad::Clear, 0, 1, TARGET, true,
            &ForwardedDraw::builtin_triangle(), |_| true,
        )
        .expect("render");

        let ex = gpu.export_scanout_fd(TARGET, w, h).expect(
            "the surface must export — the driver reports opaque_fd as exportable, so a None here \
             means the allocation did not ask for it",
        );
        eprintln!(
            "export: fd={} size={} ({}x{} fmt={}), pixels={}",
            ex.fd, ex.size, ex.width, ex.height, ex.format, w * h * 4
        );
        assert!(ex.fd >= 0, "an exported handle must be a real descriptor");
        assert!(
            ex.size >= (w * h * 4) as u64,
            "the reported size must cover the whole allocation, not just the pixels"
        );
        // Take ownership so the test does not leak the descriptor it just proved we can create.
        drop(unsafe { OwnedFd::from_raw_fd(ex.fd) });

        // The other half: a completion signal an external queue can wait on.
        match gpu.export_frame_semaphore() {
            Some((sem, fd)) => {
                eprintln!("export: semaphore fd={fd}");
                assert!(fd >= 0);
                drop(unsafe { OwnedFd::from_raw_fd(fd) });
                unsafe { gpu.destroy_exported_semaphore(sem) };
            }
            None => eprintln!(
                "NOTE: no exportable semaphore — an encoder would have to wait on the CPU fence, \
                 serialising render and encode"
            ),
        }

        // An address nothing has rendered to has no surface, and must not invent one.
        assert!(
            gpu.export_scanout_fd(0xDEAD_0000, w, h).is_none(),
            "exporting an unknown target must fail rather than hand back some other frame"
        );
    }

    /// **The other end of the interop: CUDA must actually accept the fd we export.**
    ///
    /// Everything else so far is one side of a handshake. `vkGetMemoryFdKHR` succeeding proves the
    /// Vulkan driver will hand out a descriptor; it proves nothing about whether the CUDA driver —
    /// the one an NVENC encoder runs on — will take it. Those are different drivers with different
    /// opinions about tiling, dedicated allocations and size, and the failure is not hypothetical:
    /// `cuImportExternalMemory` rejects a size that is not the whole allocation, and
    /// `cuExternalMemoryGetMappedMipmappedArray` rejects a tiled image whose layout it cannot
    /// describe. Either would sink the resident-encode design after it was built, so it is settled
    /// here, before anything is built on it.
    ///
    /// libcuda is opened with `dlopen` rather than linked, so this crate keeps building and running
    /// on a machine with no NVIDIA driver — where the test reports "no libcuda" and passes, which is
    /// the honest outcome rather than a failure of the code under test.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn cuda_imports_the_exported_surface() {
        use std::ffi::{c_int, c_uint, c_void, CString};
        use std::os::fd::{FromRawFd, OwnedFd};

        // The five CUDA driver-API entry points this needs, and the two structs. Transcribed from
        // cuda.h; the layouts are ABI and must match exactly.
        const CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: c_uint = 1;
        /// `CUDA_EXTERNAL_MEMORY_HANDLE_DESC_v1`. The union after `type` holds `{void*, const void*}`
        /// for the Win32 case, so it is 16 bytes at offset 8 and `size` lands at 24 — getting that
        /// padding wrong is indistinguishable from the driver rejecting the memory, since both come
        /// back as `CUDA_ERROR_INVALID_VALUE`. The static assertion below is what tells them apart.
        #[repr(C)]
        struct CudaExtMemHandleDesc {
            type_: c_uint,
            _pad0: c_uint,
            fd: c_int,
            _pad_union: [u8; 12],
            size: u64,
            flags: c_uint,
            reserved: [c_uint; 16],
        }
        const _: () = assert!(std::mem::offset_of!(CudaExtMemHandleDesc, size) == 24);
        const _: () = assert!(std::mem::offset_of!(CudaExtMemHandleDesc, flags) == 32);

        /// `CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC_v1` with `CUDA_ARRAY3D_DESCRIPTOR_v2` inline.
        /// Mapping the memory AS AN IMAGE is the step that matters: importing the allocation only
        /// says CUDA will take the descriptor, while this says it can describe the tiled layout the
        /// A5000 rendered into — which is what an encoder has to read.
        #[repr(C)]
        struct CudaExtMemMipmappedArrayDesc {
            offset: u64,
            width: usize,
            height: usize,
            depth: usize,
            format: c_uint,
            num_channels: c_uint,
            flags: c_uint,
            /// `CUDA_ARRAY3D_DESCRIPTOR` contains three `size_t` and so has 8-byte alignment: its
            /// three trailing `unsigned int` are padded out to 40 bytes, putting `numLevels` at 48
            /// rather than 44. Rust's `repr(C)` does NOT insert this, because here the same fields
            /// are flattened into one struct and only the outer alignment applies — so it has to be
            /// written explicitly. Getting it wrong is not a silent mismatch: the driver writes its
            /// `reserved` array 4 bytes short of where this struct ends and corrupts the heap.
            _pad_array_desc: c_uint,
            num_levels: c_uint,
            reserved: [c_uint; 16],
        }
        const _: () = assert!(std::mem::offset_of!(CudaExtMemMipmappedArrayDesc, num_levels) == 48);
        const _: () = assert!(std::mem::size_of::<CudaExtMemMipmappedArrayDesc>() == 120);
        const CU_AD_FORMAT_UNSIGNED_INT8: c_uint = 0x01;
        /// `CUDA_ARRAY3D_COLOR_ATTACHMENT` — required for an array backed by memory a graphics API
        /// rendered into as a colour attachment, which is exactly what this surface is.
        const CUDA_ARRAY3D_COLOR_ATTACHMENT: c_uint = 0x20;

        let lib = unsafe {
            let name = CString::new("libcuda.so.1").unwrap();
            libc::dlopen(name.as_ptr(), libc::RTLD_NOW)
        };
        if lib.is_null() {
            eprintln!("skipping: no libcuda.so.1 — cannot verify the import side here");
            return;
        }
        let sym = |n: &str| -> *mut c_void {
            let c = CString::new(n).unwrap();
            unsafe { libc::dlsym(lib, c.as_ptr()) }
        };
        let (p_init, p_dev_get, p_ctx, p_import, p_destroy, p_ctx_destroy) = (
            sym("cuInit"),
            sym("cuDeviceGet"),
            sym("cuCtxCreate_v2"),
            sym("cuImportExternalMemory"),
            sym("cuDestroyExternalMemory"),
            sym("cuCtxDestroy_v2"),
        );
        if [p_init, p_dev_get, p_ctx, p_import, p_destroy, p_ctx_destroy].iter().any(|p| p.is_null())
        {
            eprintln!("skipping: libcuda is missing one of the driver-API entry points");
            return;
        }
        // SAFETY: signatures transcribed from cuda.h; every pointer below outlives its call.
        let cu_init: extern "C" fn(c_uint) -> c_int = unsafe { std::mem::transmute(p_init) };
        let cu_device_get: extern "C" fn(*mut c_int, c_int) -> c_int =
            unsafe { std::mem::transmute(p_dev_get) };
        let cu_ctx_create: extern "C" fn(*mut *mut c_void, c_uint, c_int) -> c_int =
            unsafe { std::mem::transmute(p_ctx) };
        let cu_import: extern "C" fn(*mut *mut c_void, *const CudaExtMemHandleDesc) -> c_int =
            unsafe { std::mem::transmute(p_import) };
        let cu_destroy: extern "C" fn(*mut c_void) -> c_int = unsafe { std::mem::transmute(p_destroy) };
        let cu_ctx_destroy: extern "C" fn(*mut c_void) -> c_int =
            unsafe { std::mem::transmute(p_ctx_destroy) };

        if cu_init(0) != 0 {
            eprintln!("skipping: cuInit failed (no usable CUDA device)");
            return;
        }
        let mut dev: c_int = 0;
        assert_eq!(cu_device_get(&mut dev, 0), 0, "cuDeviceGet");
        let mut ctx: *mut c_void = std::ptr::null_mut();
        assert_eq!(cu_ctx_create(&mut ctx, 0, dev), 0, "cuCtxCreate");

        std::env::set_var("INFINIGPU_SCRATCH_CACHE", "1");
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                cu_ctx_destroy(ctx);
                return;
            }
        };
        let (w, h) = (256u32, 256u32);
        const TARGET: u64 = 0x7_0000_0000;
        gpu.render_forwarded_present(
            w, h, [0.02, 0.02, 0.03, 1.0], PassLoad::Clear, 0, 1, TARGET, true,
            &ForwardedDraw::builtin_triangle(), |_| true,
        )
        .expect("render");
        let Some(ex) = gpu.export_scanout_fd(TARGET, w, h) else {
            eprintln!("skipping: this device exports no colour surface");
            cu_ctx_destroy(ctx);
            return;
        };
        // CUDA takes an OPAQUE fd. On a Mesa host the surface exports as a dma-buf instead — which is
        // correct there, and goes to VA-API rather than to NVENC — so this test has nothing to say
        // and must not fail. A machine with an AMD GPU and libcuda installed for something else is
        // not a hypothetical, and a red test there would be reporting the wrong thing.
        if ex.handle_type != vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD {
            eprintln!(
                "skipping: surface exports as {:?}, not opaque_fd — that is the VA-API route, not \
                 CUDA's",
                ex.handle_type
            );
            drop(unsafe { OwnedFd::from_raw_fd(ex.fd) });
            cu_ctx_destroy(ctx);
            return;
        }

        // CUDA takes ownership of the fd ON SUCCESS and closes it itself; on failure it does not, so
        // the descriptor has to be reclaimed here or the failure path leaks it.
        let desc = CudaExtMemHandleDesc {
            type_: CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
            _pad0: 0,
            fd: ex.fd,
            _pad_union: [0; 12],
            size: ex.size,
            // DEDICATED is required for memory backing a single image, which is what this is.
            flags: 1,
            reserved: [0; 16],
        };
        let mut ext: *mut c_void = std::ptr::null_mut();
        let rc = cu_import(&mut ext, &desc);
        if rc != 0 {
            drop(unsafe { OwnedFd::from_raw_fd(ex.fd) });
            cu_ctx_destroy(ctx);
            panic!(
                "cuImportExternalMemory rejected the exported surface (CUresult {rc}) — the CUDA \
                 driver will not take what the Vulkan driver hands out, so an in-process NVENC \
                 cannot read the frame where it lives and the design needs a different route"
            );
        }
        eprintln!("cuda import: OK — {} bytes of the A5000's own memory, no copy", ex.size);
        assert!(!ext.is_null(), "a successful import must yield a handle");

        // AS AN IMAGE. This is what an encoder actually needs, and the step a tiled layout can fail:
        // CUDA has to describe the same pixel arrangement the A5000 rendered into. Reported rather
        // than asserted, because a failure here does not sink the design — it means the encoder takes
        // a linear device pointer instead and a GPU-side copy converts the tiling, which still never
        // leaves VRAM. The distinction decides how step 1 is built, so it is measured either way.
        let p_map = sym("cuExternalMemoryGetMappedMipmappedArray");
        let p_free = sym("cuMipmappedArrayDestroy");
        if !p_map.is_null() && !p_free.is_null() {
            let cu_map: extern "C" fn(
                *mut *mut c_void,
                *mut c_void,
                *const CudaExtMemMipmappedArrayDesc,
            ) -> c_int = unsafe { std::mem::transmute(p_map) };
            let cu_free: extern "C" fn(*mut c_void) -> c_int = unsafe { std::mem::transmute(p_free) };
            let arr_desc = CudaExtMemMipmappedArrayDesc {
                offset: 0,
                width: w as usize,
                height: h as usize,
                depth: 0, // 2D
                format: CU_AD_FORMAT_UNSIGNED_INT8,
                num_channels: 4,
                flags: CUDA_ARRAY3D_COLOR_ATTACHMENT,
                _pad_array_desc: 0,
                num_levels: 1,
                reserved: [0; 16],
            };
            let mut arr: *mut c_void = std::ptr::null_mut();
            let rc = cu_map(&mut arr, ext, &arr_desc);
            if rc == 0 {
                eprintln!(
                    "cuda map-as-image: OK — NVENC can take this surface as a CUarray directly"
                );
                assert_eq!(cu_free(arr), 0, "cuMipmappedArrayDestroy");
            } else {
                eprintln!(
                    "cuda map-as-image: CUresult {rc} — the tiled layout cannot be described to \
                     CUDA, so an encoder needs a linear device pointer and a GPU-side copy to \
                     convert. Still never leaves VRAM."
                );
            }
        }

        assert_eq!(cu_destroy(ext), 0, "cuDestroyExternalMemory");
        cu_ctx_destroy(ctx);
        let _ = unsafe { libc::dlclose(lib) };
    }

    /// The WRITE half: delivering into the guest's imported pages must land the same bytes the
    /// `present` callback would have copied there, **and** must not disturb the seed it read out of
    /// the very same pages.
    ///
    /// The second half is the point. Once both directions import, one submit READS a page range at
    /// the start of the command buffer and WRITES it at the end — a write-after-read hazard on
    /// identical memory. Vulkan makes that sound only through an execution dependency chain, which
    /// here runs through the render pass's own barriers; nothing in the API would complain if the
    /// chain were broken, the GPU would simply overwrite the seed before sampling it and the frame
    /// would come out built on its own output. Rendering a LOAD pass whose seed and destination are
    /// literally the same buffer, and comparing against the same pass with a separate destination, is
    /// what makes that hazard observable.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn zero_copy_present_writes_the_guest_pages_and_keeps_the_seed() {
        use std::alloc::{alloc, dealloc, Layout};
        std::env::set_var("INFINIGPU_SCRATCH_CACHE", "1");
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        if !gpu.supports_zerocopy_scanout() {
            eprintln!("skipping: no VK_EXT_external_memory_host on {}", gpu.device_name());
            return;
        }
        let (w, h) = (256u32, 256u32);
        let size = (w * h * 4) as usize;
        let bg = [0.02f32, 0.02, 0.03, 1.0];
        let align = 4096usize;
        let layout = Layout::from_size_align(size.div_ceil(align) * align, align).expect("layout");

        // Two identical page-aligned buffers holding the same structured seed.
        let fill = |p: *mut u8| {
            // SAFETY: `p` is valid for `size` bytes and uninitialised — written, never read, here.
            let s = unsafe { std::slice::from_raw_parts_mut(p, size) };
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let i = (y * w as usize + x) * 4;
                    s[i] = (x * 3) as u8;
                    s[i + 1] = (y * 5) as u8;
                    s[i + 2] = (x + y) as u8;
                    s[i + 3] = 0xff;
                }
            }
        };
        // SAFETY: nonzero layout; both are filled immediately and freed with the same layout.
        let (a, b) = unsafe { (alloc(layout), alloc(layout)) };
        assert!(!a.is_null() && !b.is_null(), "alloc");
        fill(a);
        fill(b);

        // Reference: seed from `a`'s pages, deliver through the callback into an ordinary Vec.
        let mut reference = vec![0u8; size];
        gpu.render_forwarded_present_into(
            w,
            h,
            bg,
            PassLoad::GuestPages { addr: a as usize, len: size },
            0,
            1,
            0x4_0000_0000,
            true,
            None,
            &ForwardedDraw::builtin_triangle(),
            |px| {
                reference[..px.len()].copy_from_slice(px);
                true
            },
        )
        .expect("reference render");

        // Under test: seed from `b`'s pages AND deliver into them. The callback must never run.
        let mut called = false;
        gpu.render_forwarded_present_into(
            w,
            h,
            bg,
            PassLoad::GuestPages { addr: b as usize, len: size },
            0,
            1,
            0x5_0000_0000,
            true,
            Some((b as usize, size)),
            &ForwardedDraw::builtin_triangle(),
            |_| {
                called = true;
                true
            },
        )
        .expect("zero-copy present render");
        assert!(!called, "the present callback ran — the frame was copied, not written in place");

        // SAFETY: `b` is valid and fully written for `size` bytes.
        let got = unsafe { std::slice::from_raw_parts(b as *const u8, size) };
        let diff = got.iter().zip(&reference).filter(|(x, y)| x != y).count();
        eprintln!("zero_copy_present: bytes differing from the copied present={diff}");
        assert_eq!(
            got,
            reference.as_slice(),
            "in-place present must produce the same frame as the copied one — a difference here is \
             the seed being overwritten before it was read (a missing write-after-read dependency)"
        );
        unsafe {
            dealloc(a, layout);
            dealloc(b, layout);
        }
    }

    /// THE PRESENT, SOURCED FROM VRAM — pixels and change-detection, together.
    ///
    /// [`HostGpu::capture_scanout_bgra`] replaces the present's guest-RAM read and CPU swizzle, and it
    /// has to get two things right or it is worse than what it replaces. The pixels, obviously. And the
    /// write sequence, less obviously: the encoder is told whether the frame moved, and if that answer
    /// is wrong in one direction the stream freezes on a changing desktop, in the other it re-encodes
    /// an idle one forever. The old path derived it while swizzling, byte by byte; this one derives it
    /// from a counter, so the counter is the thing under test.
    ///
    /// Three frames: render, capture twice with no render between, then render something visibly
    /// different. The sequence must hold across the idle capture and move across the render, and the
    /// pixels must track the guest's own pages — which the GPU wrote FROM this image, so a divergence
    /// means the capture is reading something other than the presented surface.
    #[test]
    #[ignore = "needs a real GPU"]
    fn the_resident_capture_tracks_both_the_pixels_and_whether_they_changed() {
        use std::alloc::{alloc_zeroed, dealloc, Layout};
        std::env::set_var("INFINIGPU_SCRATCH_CACHE", "1");
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        if !gpu.supports_zerocopy_scanout() {
            eprintln!("skipping: no VK_EXT_external_memory_host on {}", gpu.device_name());
            return;
        }
        let (w, h) = (192u32, 192u32);
        let size = (w * h * 4) as usize;
        const TARGET: u64 = 0x8_0000_0000;
        // BGRA8 — the only format the capture accepts, because the encoder ingests BGRA and taking an
        // RGBA surface would reintroduce the per-pixel swizzle the whole change exists to remove.
        const BGRA8: u32 = infinigpu_abi::wire::tex_format::B8G8R8A8_UNORM;
        let align = 4096usize;
        let layout = Layout::from_size_align(size.div_ceil(align) * align, align).expect("layout");
        // SAFETY: nonzero layout; written by the GPU before it is read, freed with the same layout.
        let guest = unsafe { alloc_zeroed(layout) };
        assert!(!guest.is_null(), "alloc");

        let render = |bg: [f32; 4], target: u64| {
            gpu.render_forwarded_present_into(
                w,
                h,
                bg,
                PassLoad::Clear,
                BGRA8,
                1,
                target,
                true,
                Some((guest as usize, size)),
                &ForwardedDraw::builtin_triangle(),
                |_| panic!("the present callback ran — this test needs the zero-copy write-back"),
            )
            .expect("render");
        };
        let mut got = vec![0u8; size];

        render([0.05, 0.10, 0.20, 1.0], TARGET);
        let seq1 = gpu.capture_scanout_rect(TARGET, w, h, (0, 0, w, h), &mut got).expect("capture after render 1");
        // SAFETY: `guest` is valid and fully written for `size` bytes.
        let pages = unsafe { std::slice::from_raw_parts(guest as *const u8, size) };
        assert_eq!(
            got.as_slice(),
            pages,
            "the captured frame differs from the guest pages the GPU wrote FROM that image — the \
             capture is reading something other than the presented surface"
        );

        let frame1 = got.clone();
        let seq2 = gpu.capture_scanout_rect(TARGET, w, h, (0, 0, w, h), &mut got).expect("capture with no render");
        assert_eq!(seq1, seq2, "the write sequence MOVED without a render — an idle desktop would be re-encoded forever");
        assert_eq!(got, frame1, "the same surface captured twice gave different pixels");

        render([0.90, 0.20, 0.05, 1.0], TARGET);
        let seq3 = gpu.capture_scanout_rect(TARGET, w, h, (0, 0, w, h), &mut got).expect("capture after render 2");
        assert_ne!(seq2, seq3, "the write sequence did NOT move across a render — the stream would freeze");
        assert_ne!(got, frame1, "a visibly different render produced identical pixels");
        // SAFETY: as above.
        let pages = unsafe { std::slice::from_raw_parts(guest as *const u8, size) };
        assert_eq!(got.as_slice(), pages, "the second frame diverged from the guest pages");

        assert!(
            gpu.capture_scanout_rect(TARGET + 0x1000, w, h, (0, 0, w, h), &mut got).is_none(),
            "captured a surface for a target that was never rendered — the present would stream a \
             foreign frame"
        );

        // A RECT capture must touch ONLY that rect. This is what keeps a small damage present from
        // paying a full-frame VRAM copy, and getting it wrong is invisible in the pixels of a
        // full-frame test: the surface would still end up correct, just at the wrong price — and on a
        // desktop where most damage is a cursor, at a price WORSE than the guest read it replaces.
        let mut patched = vec![0xcdu8; size];
        let (rx, ry, rw, rh) = (16u32, 24u32, 32u32, 8u32);
        gpu.capture_scanout_rect(TARGET, w, h, (rx, ry, rw, rh), &mut patched)
            .expect("rect capture");
        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = (y * w as usize + x) * 4;
                let inside = (rx as usize..rx as usize + rw as usize).contains(&x)
                    && (ry as usize..ry as usize + rh as usize).contains(&y);
                if inside {
                    assert_eq!(
                        &patched[i..i + 4],
                        &got[i..i + 4],
                        "pixel ({x},{y}) is inside the rect and was not captured"
                    );
                } else {
                    assert_eq!(
                        &patched[i..i + 4],
                        &[0xcd; 4],
                        "pixel ({x},{y}) is OUTSIDE the rect and was overwritten — the copy is not \
                         scaling with the damage"
                    );
                }
            }
        }
        assert!(
            gpu.capture_scanout_rect(TARGET, w, h, (w - 4, 0, 8, 8), &mut patched).is_none(),
            "a rect running off the edge of the surface was accepted"
        );
        unsafe { dealloc(guest, layout) };
    }

    /// THE PRESENT-AUDIT GATE, on the path that actually runs.
    ///
    /// The present audit answers one question — is the host-resident surface the frame the viewer
    /// should see — and the whole resident-encode design is staked on the answer. On the compositor's
    /// real path it could not answer at all: the zero-copy write-back has the GPU write the guest's
    /// pages straight from the image, so the readback staging buffer the audit compared against still
    /// held an older frame, and the audit correctly refused to compare rather than report a divergence
    /// that was its own artefact. Correct, and permanently uninformative.
    ///
    /// So it now takes the pixels from the IMAGE. This test is what says that copy is real: render a
    /// frame zero-copy into a page-aligned buffer standing in for the guest scanout, then audit that
    /// buffer against the surface. `readback_bypassed` must still be true (nothing went through the
    /// staging buffer), `image_read` must be true (the audit went to the image instead), and `exact`
    /// must hold — the image and the pages the GPU wrote from it are the same frame.
    ///
    /// A green `exact` here is the host-side half of the gate. It does NOT prove the live hit rate on
    /// a desktop, which only the deployed `[PRESENT-VERIFY]` line can report; it proves the instrument
    /// reports `exact` when the pixels really do match, which is what makes that line worth reading.
    #[test]
    #[ignore = "needs a real GPU"]
    fn the_present_audit_reads_the_image_when_the_readback_was_bypassed() {
        use std::alloc::{alloc_zeroed, dealloc, Layout};
        std::env::set_var("INFINIGPU_SCRATCH_CACHE", "1");
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        if !gpu.supports_zerocopy_scanout() {
            eprintln!("skipping: no VK_EXT_external_memory_host on {}", gpu.device_name());
            return;
        }
        let (w, h) = (256u32, 256u32);
        let size = (w * h * 4) as usize;
        const TARGET: u64 = 0x7_0000_0000;
        let align = 4096usize;
        let layout = Layout::from_size_align(size.div_ceil(align) * align, align).expect("layout");
        // SAFETY: nonzero layout; zeroed, then written by the GPU, then freed with the same layout.
        let buf = unsafe { alloc_zeroed(layout) };
        assert!(!buf.is_null(), "alloc");

        gpu.render_forwarded_present_into(
            w,
            h,
            [0.02, 0.02, 0.03, 1.0],
            PassLoad::Clear,
            0,
            1,
            TARGET,
            true,
            Some((buf as usize, size)),
            &ForwardedDraw::builtin_triangle(),
            |_| panic!("the present callback ran — this test needs the ZERO-COPY write-back"),
        )
        .expect("zero-copy render");

        // `resident_before` is what the device samples ahead of its own invalidation; nothing has
        // invalidated here, so the live flag is the truth either way — pass false to prove that.
        // SAFETY: `buf` is this test's own w*h*4 allocation, live for the call.
        let r = unsafe { gpu.verify_scanout(TARGET, w, h, buf as *const u8, false) };
        eprintln!(
            "audit: hit={} valid={} rb_bypassed={} img_read={} exact={} diff={}B",
            r.hit, r.color_valid, r.readback_bypassed, r.image_read, r.exact, r.diff_bytes
        );
        assert!(r.hit, "no resident surface for the target this frame was just rendered into");
        assert!(r.color_valid, "the surface exists but claims to hold nothing");
        assert!(
            r.readback_bypassed,
            "the readback staging buffer was fresh — this test is not exercising the zero-copy path \
             it exists for"
        );
        assert!(r.image_read, "the audit gave up instead of reading the image");
        assert!(
            r.exact,
            "the resident image and the guest pages the GPU wrote FROM it differ in {} bytes \
             (first at {:#x}) — either the capture read the wrong thing or residency is not what it \
             claims",
            r.diff_bytes, r.first_off
        );
        unsafe { dealloc(buf, layout) };
    }

    /// ZERO-COPY WRITE-BACK ON A NON-4-BYTE TARGET — **the detector for a range sized in the wrong
    /// format.**
    ///
    /// This test exists because of a crash. The device sized the guest range it hands down as
    /// `w * h * 4` while `end_frame_cmd` copies the image in its REAL format, so an fp16 colour target
    /// (8 bpp — what `vkcube` renders into) had the GPU DMA twice the imported bytes. The overrun runs
    /// off the end of the guest's mapping, and it does not surface as a wrong pixel or an error: the
    /// device server took a SIGSEGV inside the vendor driver and every client in that process lost its
    /// device. Nothing in the RGBA8 tests could see it — at 4 bpp the wrong formula is the right
    /// answer, which is exactly why the bug shipped.
    ///
    /// Two halves, and the second is the one that would have caught it:
    ///
    /// 1. **Correctly sized** ⇒ the in-place write-back runs (no present callback), the guest pages
    ///    hold the same frame the copied path delivers, and the guard bytes PAST `w * h * 8` are
    ///    untouched — an overrun is visible as a clobbered guard rather than as a crash.
    /// 2. **Sized for 4 bpp** — the historical bug, passed in deliberately ⇒ the import is REFUSED,
    ///    the frame comes back through the callback, and the guest range is left exactly as it was.
    ///    Falling back costs one copy; not falling back cost the process.
    #[test]
    #[ignore = "needs a real GPU"]
    fn a_guest_dst_sized_for_the_wrong_format_is_refused_not_overrun() {
        use std::alloc::{alloc, dealloc, Layout};
        std::env::set_var("INFINIGPU_SCRATCH_CACHE", "1");
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        if !gpu.supports_zerocopy_scanout() {
            eprintln!("skipping: no VK_EXT_external_memory_host on {}", gpu.device_name());
            return;
        }
        const FP16: u32 = infinigpu_abi::wire::tex_format::R16G16B16A16_SFLOAT;
        let texel = infinigpu_abi::wire::tex_format::bytes_per_pixel(FP16) as usize;
        assert_eq!(texel, 8, "this test is about a target that is NOT 4 bytes per pixel");

        let (w, h) = (128u32, 128u32);
        let frame = (w as usize) * (h as usize) * texel;
        // A page of slack past the frame, filled with a guard so an overrun is an assertion, not a
        // SIGSEGV in whatever happens to follow the allocation.
        const GUARD: u8 = 0xa5;
        let align = 4096usize;
        let total = (frame + align).div_ceil(align) * align;
        let layout = Layout::from_size_align(total, align).expect("layout");
        // SAFETY: nonzero layout; written before any read and freed with the same layout.
        let buf = unsafe { alloc(layout) };
        assert!(!buf.is_null(), "alloc");
        // SAFETY: `buf` is valid for `total` bytes.
        let all = unsafe { std::slice::from_raw_parts_mut(buf, total) };
        all.fill(GUARD);

        let bg = [0.02f32, 0.02, 0.03, 1.0];
        let render = |target: u64, dst: Option<(usize, usize)>, out: &mut Vec<u8>| -> bool {
            let mut called = false;
            gpu.render_forwarded_present_into(
                w,
                h,
                bg,
                PassLoad::Clear,
                FP16,
                1,
                target,
                true,
                dst,
                &ForwardedDraw::builtin_triangle(),
                |px| {
                    called = true;
                    out.clear();
                    out.extend_from_slice(px);
                    true
                },
            )
            .expect("fp16 render");
            called
        };

        // Reference: no guest destination at all, so the frame comes back through the callback.
        let mut reference = Vec::new();
        assert!(render(0x6_0000_0000, None, &mut reference), "reference must deliver by callback");
        assert_eq!(reference.len(), frame, "an fp16 frame is w * h * 8 bytes");

        // 1. Correctly sized: written in place, nothing delivered, nothing past the frame touched.
        let mut sink = Vec::new();
        let called = render(0x6_0000_0001, Some((buf as usize, frame)), &mut sink);
        assert!(!called, "the present callback ran — the fp16 write-back was copied, not in place");
        // SAFETY: `buf` is valid for `total` bytes and fully initialised.
        let got = unsafe { std::slice::from_raw_parts(buf as *const u8, total) };
        assert_eq!(&got[..frame], reference.as_slice(), "in-place fp16 frame must match the copied one");
        assert!(
            got[frame..].iter().all(|&b| b == GUARD),
            "the write-back ran PAST w * h * 8 — {} guard bytes were clobbered",
            got[frame..].iter().filter(|&&b| b != GUARD).count()
        );

        // 2. Sized for 4 bpp — the bug. The import must be refused and the range left alone.
        all.fill(GUARD);
        let mut sink = Vec::new();
        let called = render(0x6_0000_0002, Some((buf as usize, frame / 2)), &mut sink);
        assert!(called, "an undersized guest_dst must fall back to the copied present, not be used");
        assert_eq!(sink, reference, "the fallback must deliver the same frame");
        // SAFETY: as above.
        let got = unsafe { std::slice::from_raw_parts(buf as *const u8, total) };
        assert!(
            got.iter().all(|&b| b == GUARD),
            "a refused import still wrote {} bytes into the guest range",
            got.iter().filter(|&&b| b != GUARD).count()
        );

        unsafe { dealloc(buf, layout) };
    }

    /// ABI 0.25 MULTISAMPLE — **the detector for a decoded-but-never-honoured field.**
    ///
    /// This test exists because of a specific, expensive failure. `MaxSamples = 4` was advertised to
    /// clear Mesa's `ver_3_0` gate (`main/version.c:272`) while the host still hardcoded
    /// `VK_SAMPLE_COUNT_1_BIT`, on the prediction that an unhonoured sample count would degrade to
    /// "correct pixels, no antialiasing". That prediction was wrong in a way worth naming: advertising
    /// a capability does not leave the client on the same code path. zink began REQUESTING
    /// multisampled attachments and issuing render-to-MSAA + resolve, the paths diverged, and the live
    /// GNOME desktop composited BLACK (whole-frame mean 16.8, 199 distinct colours).
    ///
    /// The reason an equality test could never have caught that is the point of the pattern here: a
    /// field that is decoded and then ignored produces output IDENTICAL to the field being absent, so
    /// every "matches the reference" assertion passes. Only asserting that present-vs-absent produce
    /// **DIFFERENT** pixels can distinguish honouring a field from parsing it.
    ///
    /// So: render the same geometry twice into the same-size target, once at 1 sample and once at 4,
    /// and require the results to differ — specifically along the triangle's edges, where 4x coverage
    /// creates partial-coverage texels that a hard edge cannot produce. Interior and background pixels
    /// must still agree, which is what makes this an antialiasing assertion rather than a
    /// "something changed" assertion.
    #[test]
    #[ignore = "needs a real GPU"]
    fn forwarded_msaa_resolves_and_differs_from_single_sample_on_gpu() {
        std::env::set_var("INFINIGPU_SCRATCH_CACHE", "1");
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let (w, h) = (256u32, 256u32);
        let draw = ForwardedDraw::builtin_triangle();
        let bg = [0.0f32, 0.0, 0.0, 1.0];

        // Distinct target addresses so the two runs cannot share a scratch for any reason other than
        // the sample count (which is itself part of the scratch key).
        let mut one = Vec::new();
        gpu.render_forwarded_present(w, h, bg, PassLoad::Clear, 0, 1, 0xE100, true, &draw, |px| {
            one.extend_from_slice(px);
            true
        })
        .expect("1x forwarded render");

        let mut four = Vec::new();
        gpu.render_forwarded_present(w, h, bg, PassLoad::Clear, 0, 4, 0xE200, true, &draw, |px| {
            four.extend_from_slice(px);
            true
        })
        .expect("4x forwarded render");

        assert_eq!(one.len(), four.len(), "MSAA must not change the readback size");
        assert_eq!(one.len(), (w * h * 4) as usize, "resolved output is single-sample sized");

        // THE ASSERTION. If `raster_samples` were decoded and dropped, these would be byte-identical.
        assert_ne!(
            one, four,
            "4x produced pixel-identical output to 1x — the sample count is being decoded but not \
             honoured (this is exactly the failure mode that turned the desktop black)"
        );

        // …and the difference must be ANTIALIASING, not corruption. Count pixels that are neither the
        // clear colour nor fully-saturated triangle interior: at 1x a hard edge yields almost none, at
        // 4x every boundary texel is a coverage blend.
        let partial = |buf: &[u8]| -> usize {
            buf.chunks_exact(4)
                .filter(|p| {
                    let lit = p[0] as u32 + p[1] as u32 + p[2] as u32;
                    // strictly between "background" and "clearly inside the triangle"
                    lit > 12 && lit < 700
                })
                .count()
        };
        let (p1, p4) = (partial(&one), partial(&four));
        assert!(
            p4 > p1,
            "4x must add partial-coverage edge pixels a hard edge cannot produce (1x={p1}, 4x={p4})"
        );

        // The BACKGROUND must be untouched by multisampling — a resolve that read an unwritten image
        // (the actual black-desktop mechanism) would show up here as the corner going dark or garbage.
        for corner in [0usize, (w - 1) as usize] {
            let a = &one[corner * 4..corner * 4 + 4];
            let b = &four[corner * 4..corner * 4 + 4];
            assert_eq!(a, b, "background pixel {corner} differs between 1x and 4x");
        }
        eprintln!("MSAA edge pixels: 1x={p1} 4x={p4} (+{} from coverage)", p4 - p1);
    }

    // GPU-touching; #[ignore]'d so `cargo test` stays green on hosts without a Vulkan device.
    // Run on real silicon with: `cargo test -p infinigpu-replay -- --ignored`.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn convert_present_bgra_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        // A guest scanout delivered as R8G8B8A8 with a padded stride: 4 px wide, 3 rows,
        // pitch = 24 bytes (6 texels) — 2 texels of row padding the convert must skip.
        let (w, h): (u32, u32) = (4, 3);
        let pitch = 24u32; // 6 texels/row
        let mut src = vec![0u8; (pitch * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = (y * pitch + x * 4) as usize;
                src[o] = (x * 60 + 5) as u8; // R
                src[o + 1] = (y * 80 + 7) as u8; // G
                src[o + 2] = (x * 20 + y * 3 + 11) as u8; // B
                src[o + 3] = 0xF0; // A
            }
        }
        let frame = gpu
            .convert_present(w, h, pitch, vk::Format::R8G8B8A8_UNORM, &src)
            .expect("convert_present");
        assert_eq!((frame.width, frame.height), (w, h));
        assert_eq!(frame.rgba.len(), (w * h * 4) as usize);
        // The GPU blit R8G8B8A8 -> B8G8R8A8 swaps R and B in memory; output is tightly packed.
        for y in 0..h {
            for x in 0..w {
                let si = (y * pitch + x * 4) as usize;
                let di = ((y * w + x) * 4) as usize;
                assert_eq!(frame.rgba[di], src[si + 2], "B slot @({x},{y})"); // dst.B = src.B
                assert_eq!(frame.rgba[di + 1], src[si + 1], "G slot @({x},{y})"); // dst.G = src.G
                assert_eq!(frame.rgba[di + 2], src[si], "R slot @({x},{y})"); // dst.R = src.R
                assert_eq!(frame.rgba[di + 3], src[si + 3], "A slot @({x},{y})"); // dst.A = src.A
            }
        }
    }

    // A same-format convert (R8G8B8A8 -> ... via BGRA -> compare against a manual swap) also proves
    // the pitch/stride handling: the padded input rows must not leak into the tight output.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn convert_present_strips_row_padding() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let (w, h): (u32, u32) = (2, 2);
        let pitch = 16u32; // 4 texels/row: 2 real + 2 padding
        let mut src = vec![0xAAu8; (pitch * h) as usize]; // padding = 0xAA everywhere
        // real pixels
        let px = [[1u8, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]];
        for y in 0..h {
            for x in 0..w {
                let o = (y * pitch + x * 4) as usize;
                src[o..o + 4].copy_from_slice(&px[(y * w + x) as usize]);
            }
        }
        let frame = gpu
            .convert_present(w, h, pitch, vk::Format::R8G8B8A8_UNORM, &src)
            .expect("convert_present");
        // No 0xAA padding byte should survive into the tight output.
        for (i, p) in px.iter().enumerate() {
            let di = i * 4;
            assert_eq!(frame.rgba[di], p[2]); // B
            assert_eq!(frame.rgba[di + 1], p[1]); // G
            assert_eq!(frame.rgba[di + 2], p[0]); // R
            assert_eq!(frame.rgba[di + 3], p[3]); // A
        }
    }

    // PR7 enabler: the converted BGRA is exported as a zero-copy dma-buf fd for NVENC ingest.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn convert_present_export_dmabuf() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        if !gpu.can_export() {
            eprintln!("skipping: device can't export memory fds");
            return;
        }
        let (w, h): (u32, u32) = (8, 8);
        let pitch = w * 4;
        let mut src = vec![0u8; (pitch * h) as usize];
        for (i, px) in src.chunks_exact_mut(4).enumerate() {
            px.copy_from_slice(&[(i * 3) as u8, (i * 5) as u8, (i * 7) as u8, 0xFF]);
        }
        let (frame, export) = gpu
            .convert_present_export(w, h, pitch, vk::Format::R8G8B8A8_UNORM, &src)
            .expect("convert_present_export");
        // readback still correct (channel swap)
        for i in 0..(w * h) as usize {
            assert_eq!(frame.rgba[i * 4], src[i * 4 + 2]); // B
            assert_eq!(frame.rgba[i * 4 + 2], src[i * 4]); // R
        }
        // exported fd is real and big enough to hold the tight BGRA frame.
        assert!(export.raw_fd() >= 0);
        assert!(export.size() >= (w * h * 4) as u64, "export too small: {}", export.size());
        // WHICH handle came back, reported rather than merely accepted. The assertion below allows
        // either, so on its own it cannot tell whether this driver really exports a dma-buf or quietly
        // fell back — and that distinction decides whether the frame can reach a VA-API encoder here
        // or only a CUDA one. `exportable_buffer_handles` answers the same question ahead of time;
        // printing the runtime result is what keeps the two honest about each other.
        eprintln!(
            "convert_present_export: handle_type={} (probe said {:?})",
            export.handle_type(),
            gpu.exportable_buffer_handles(vk::BufferUsageFlags::TRANSFER_DST)
        );
        assert!(matches!(export.handle_type(), "dma-buf" | "opaque-fd"));
        // fd is a live, dup-able handle (proves it's a genuine OS resource, not a stale int).
        let dup = unsafe { libc::dup(export.raw_fd()) };
        assert!(dup >= 0, "exported fd not dup-able");
        unsafe { libc::close(dup) };
    }

    /// Roadmap item 9 (GLES3) host foundation: the host render/copy/readback machinery must handle a
    /// NON-RGBA8 color target on the A5000, since GLES 3.0 needs float/RG/integer render targets and
    /// the forwarded executor currently pins RGBA8. Clear an `R16G16B16A16_SFLOAT` (fp16, 8 bpp) target
    /// to known values and verify the half-float readback decodes back — proving the A5000 renders into
    /// and reads back an fp16 target, the missing host capability behind mutter's `EGL_OPENGL_ES3_BIT`.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn render_clear_fp16_target_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        // IEEE-754 binary16 → f32 (enough for finite, non-negative test values).
        fn f16_to_f32(h: u16) -> f32 {
            let exp = (h >> 10) & 0x1f;
            let mant = (h & 0x3ff) as f32;
            let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
            let mag = if exp == 0 {
                mant * 2f32.powi(-24) // subnormal
            } else if exp == 0x1f {
                f32::INFINITY
            } else {
                (1.0 + mant / 1024.0) * 2f32.powi(exp as i32 - 15)
            };
            sign * mag
        }
        let (w, h) = (8u32, 8u32);
        let clear = [0.5f32, 0.25, 1.0, 1.0]; // exactly representable in fp16
        let frame = gpu
            .render_clear_format(w, h, clear, vk::Format::R16G16B16A16_SFLOAT, 8)
            .expect("fp16 clear render on the A5000");
        assert_eq!(frame.rgba.len(), (w * h * 8) as usize, "fp16 = 8 bytes/pixel");
        // Decode the centre pixel's four little-endian half-floats.
        let idx = (((h / 2) * w + w / 2) * 8) as usize;
        let chan = |o: usize| f16_to_f32(u16::from_le_bytes([frame.rgba[idx + o], frame.rgba[idx + o + 1]]));
        let got = [chan(0), chan(2), chan(4), chan(6)];
        for (i, (g, c)) in got.iter().zip(clear.iter()).enumerate() {
            assert!((g - c).abs() < 0.01, "fp16 channel {i}: got {g}, expected {c} (full readback {got:?})");
        }
        eprintln!("render_clear_fp16_target_on_gpu: OK (fp16 readback {got:?})");
    }

    /// Item 9, next step after the fp16 clear: a real forwarded DRAW (the built-in shader triangle)
    /// rasterizes onto an `R16G16B16A16_SFLOAT` target on the A5000, not just a clear. Proves the
    /// pipeline/render-pass/executor path (not only the attachment) is format-flexible — the missing
    /// host capability behind GLES3 float render targets. Verifies the fp16 frame both keeps the
    /// cleared background AND contains triangle-covered pixels that differ from it.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn render_forwarded_triangle_to_fp16_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        fn f16(h: u16) -> f32 {
            let e = (h >> 10) & 0x1f;
            let m = (h & 0x3ff) as f32;
            if e == 0 {
                m * 2f32.powi(-24)
            } else if e == 0x1f {
                f32::INFINITY
            } else {
                (1.0 + m / 1024.0) * 2f32.powi(e as i32 - 15)
            }
        }
        let (w, h) = (64u32, 64u32);
        let bg = [0.1f32, 0.1, 0.1, 1.0];
        let frame = gpu
            .render_forwarded_format(w, h, bg, &ForwardedDraw::builtin_triangle(), vk::Format::R16G16B16A16_SFLOAT)
            .expect("forwarded triangle to fp16 target on the A5000");
        assert_eq!(frame.rgba.len(), (w * h * 8) as usize, "fp16 = 8 bytes/pixel");
        // Decode each pixel's RGB (fp16) and count background vs triangle-covered pixels.
        let (mut bg_px, mut tri_px) = (0u32, 0u32);
        for p in frame.rgba.chunks_exact(8) {
            let r = f16(u16::from_le_bytes([p[0], p[1]]));
            let g = f16(u16::from_le_bytes([p[2], p[3]]));
            let b = f16(u16::from_le_bytes([p[4], p[5]]));
            if (r - 0.1).abs() < 0.02 && (g - 0.1).abs() < 0.02 && (b - 0.1).abs() < 0.02 {
                bg_px += 1;
            } else if r + g + b > 0.25 {
                tri_px += 1; // a lit, interpolated triangle fragment
            }
        }
        assert!(bg_px > 100, "fp16 target must keep the cleared background ({bg_px} px)");
        assert!(tri_px > 100, "a real triangle must rasterize onto the fp16 target ({tri_px} px)");
        eprintln!("render_forwarded_triangle_to_fp16_on_gpu: OK (bg={bg_px}, triangle={tri_px})");
    }

    /// Item 9, the last `ver_3_0` limit — `MaxSamples ≥ 4`. zink reports `GL_MAX_SAMPLES` from the
    /// Vulkan sample-count support the ICD advertises, and GL 3.0 / GLES 3.0 require ≥4, so the host
    /// must actually rasterize + resolve 4× MSAA on the A5000. Render the built-in triangle both single-
    /// sample and at 4× MSAA over the SAME dark background, then prove the multisample resolve produced
    /// **partial-coverage edge pixels** the hard-edged single-sample render cannot: the triangle's
    /// perimeter picks up coverage-weighted blends of background and fragment. A pure clear or a hard
    /// edge would leave that count equal — only a real resolve grows it.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn render_triangle_msaa_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let (w, h) = (64u32, 64u32);
        let bg = [0.1f32, 0.1, 0.1, 1.0]; // 0.1*255 ≈ 26
        let ss = gpu.render_triangle(w, h, bg).expect("single-sample triangle on the A5000");
        let ms = gpu
            .render_triangle_msaa(w, h, bg, vk::SampleCountFlags::TYPE_4)
            .expect("4x MSAA triangle on the A5000");
        assert_eq!(ms.rgba.len(), (w * h * 4) as usize, "resolved RGBA8 = 4 bytes/pixel");

        // Classify pixels: background (all ~26), bright interior (some channel > 128), or "blend" —
        // dim-but-not-background (partial coverage or the naturally-dark gradient interior).
        let classify = |rgba: &[u8]| {
            let (mut bgc, mut bright, mut blend) = (0u32, 0u32, 0u32);
            for p in rgba.chunks_exact(4) {
                let is_bg = (0..3).all(|i| (p[i] as i32 - 26).abs() <= 8);
                let is_bright = (0..3).any(|i| p[i] > 128);
                if is_bg {
                    bgc += 1;
                } else if is_bright {
                    bright += 1;
                } else {
                    blend += 1;
                }
            }
            (bgc, bright, blend)
        };
        let (ss_bg, ss_bright, ss_blend) = classify(&ss.rgba);
        let (ms_bg, ms_bright, ms_blend) = classify(&ms.rgba);

        // Sanity: MSAA still renders a real triangle over the cleared background.
        assert!(ms_bg > 100, "MSAA frame must keep the cleared background ({ms_bg} px)");
        assert!(ms_bright > 50, "MSAA frame must have bright triangle pixels ({ms_bright} px)");
        // The interiors are identical (same per-pixel shading + resolve of identical samples); the
        // multisample resolve adds coverage-blended pixels around the whole perimeter, so MSAA must
        // have strictly more blend pixels than the hard-edged single-sample render.
        assert!(
            ms_blend > ss_blend + 15,
            "4x MSAA must add partial-coverage edge pixels vs single-sample \
             (ss_blend={ss_blend}, ms_blend={ms_blend})"
        );
        eprintln!(
            "render_triangle_msaa_on_gpu: OK (ss bg/bright/blend={ss_bg}/{ss_bright}/{ss_blend}, \
             ms={ms_bg}/{ms_bright}/{ms_blend}; AA edge gain={})",
            ms_blend as i64 - ss_blend as i64
        );
    }

    /// Item 9 (GLES3) — the render-to-texture / FBO datapath. A GLES3 app renders to an off-screen
    /// framebuffer object, then samples that result as a texture in a later pass. Prove the A5000 does
    /// exactly that through our executor: pass 1 draws the built-in RGB triangle into an offscreen
    /// SAMPLED image; pass 2 samples that GPU-rendered image (it never leaves VRAM — a render pass
    /// finalLayout + subpass dependency hands it to the fragment shader) onto a fullscreen quad. The
    /// composite must reproduce the triangle's three vertex colours over the pass-1 background, and must
    /// NOT be the pass-2 clear colour (which would mean the sample read nothing). This is the host half
    /// of framebuffer-object support — the roadmap's "architecturally deep" item-9 piece.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn render_to_sampled_texture_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        // Pass-2 sampling shaders (compiled here via naga; the executor takes SPIR-V, as on the wire).
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@group(0) @binding(0) var tex: texture_2d<f32>;\n\
             @group(0) @binding(1) var samp: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(tex, samp, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        let (w, h) = (128u32, 128u32);
        let bg1 = [0.05f32, 0.05, 0.05, 1.0]; // pass-1 (offscreen) clear — dark
        let bg2 = [1.0f32, 0.0, 1.0, 1.0]; // pass-2 clear — magenta sentinel (must NOT dominate)
        let frame = gpu
            .render_to_sampled_texture(w, h, bg1, bg2, &vs, &fs, false)
            .expect("render-to-texture then sample on the A5000");
        assert_eq!(frame.rgba.len(), (w * h * 4) as usize);

        // Classify: the triangle's three vertex colours (red/green/blue-dominant), the dark pass-1
        // background, or the magenta pass-2 sentinel (high R AND high B, low G).
        let (mut red, mut green, mut blue, mut dark, mut magenta) = (0u32, 0u32, 0u32, 0u32, 0u32);
        for p in frame.rgba.chunks_exact(4) {
            let (r, g, b) = (p[0], p[1], p[2]);
            if r > 150 && b > 150 && g < 80 {
                magenta += 1;
            } else if r > 120 && g < 120 && b < 120 {
                red += 1;
            } else if g > 120 && r < 120 && b < 120 {
                green += 1;
            } else if b > 120 && r < 120 && g < 120 {
                blue += 1;
            } else if r < 40 && g < 40 && b < 40 {
                dark += 1;
            }
        }
        // The offscreen triangle must have been sampled through: all three vertex colours appear...
        assert!(red > 30, "sampled FBO must show the red vertex ({red} px)");
        assert!(green > 30, "sampled FBO must show the green vertex ({green} px)");
        assert!(blue > 30, "sampled FBO must show the blue vertex ({blue} px)");
        // ...over the dark pass-1 background (the quad samples the whole offscreen image)...
        assert!(dark > 500, "sampled FBO must carry the pass-1 dark background ({dark} px)");
        // ...and the pass-2 magenta clear must be fully overdrawn by the fullscreen quad (a stray
        // magenta pixel would mean the quad didn't cover / the sample failed).
        assert!(magenta < 20, "pass-2 clear must be overdrawn by the sampled quad ({magenta} px)");
        eprintln!(
            "render_to_sampled_texture_on_gpu: OK (red={red}, green={green}, blue={blue}, \
             dark_bg={dark}, leftover_magenta={magenta})"
        );
    }

    /// Item 9 (GLES3), non-RGBA8 sampled textures (`ARB_texture_rg` / `ARB_texture_float` /
    /// `EXT_texture_integer` family, ABI 0.16). The host texture-upload path used to hardcode
    /// `R8G8B8A8_UNORM`; now [`Texture::format`] drives the uploaded image + view format so a forwarded
    /// draw can sample a float / RG / single-channel texture. Prove it end-to-end on the A5000 with an
    /// **`R8G8_UNORM`** (2 bytes/pixel) texture: a 2×2 RG image sampled onto a fullscreen quad must land
    /// each texel's (R,G) in its screen quadrant, with B forced 0 (RG has no blue channel). This is the
    /// SAME `upload_texture_into` the guest→host wire feeds, so it validates the wire `format` path's
    /// host half without a VM.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_samples_non_rgba8_texture_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@group(0) @binding(0) var tex: texture_2d<f32>;\n\
             @group(0) @binding(1) var samp: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(tex, samp, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        let quad: [[f32; 4]; 4] = [
            [-1.0, -1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        // 2×2 R8G8 (2 bpp, 8 bytes total): four distinct (R,G) texels.
        let tex_px: [u8; 8] = [
            255, 0, /* row0: (255,0)   */ 0, 255, /* (0,255)   */
            255, 255, /* row1: (255,255) */ 0, 0, /* (0,0)     */
        ];
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let draw = ForwardedDraw {
            extra_targets: &[],
            vertex_spirv: &vs,
            vertex_entry: c"main",
            fragment_spirv: &fs,
            fragment_entry: c"main",
            vertex_count: 0,
            topology: 0,
            geometry: Some(Geometry {
                vertex_data: &verts,
                vertex_stride: 16,
                attrs: &attrs,
                index_data: &index_data,
                index_u32: false,
                draws: &draws,
                depth: None,
                push_constants: &[],
                textures: &[Texture {
                    width: 2,
                    height: 2,
                    rgba: &tex_px,
                    format: vk::Format::R8G8_UNORM,
                    sampler: SamplerCfg { linear: false, repeat: false, ..Default::default() },
                    desc_id: None,
                    swizzle: vk::ComponentMapping::default(),
                    row_pitch: 0,
                    ident: None,
                }],
                tex_binding: 0,
                uniforms: &[],
                storage: None,
                raster_flags: 0,
                polygon_mode: 0,
                input_flags: 0,
                color_write_mask: 0xf,
                clear_rect: None,
                blend_constants: [0.0; 4],
                instance_data: &[],
                instance_stride: 0,
            }),
        };
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];
        let frame = gpu.render_forwarded(w, h, bg, &draw).expect("RG8 textured render");

        // Each texel maps to a screen quadrant under nearest sampling; RG8 has no blue, so B==0 always.
        // Count pixels for the two saturated texels: (255,0)→red-only and (0,255)→green-only.
        let (mut red_only, mut green_only, mut any_blue) = (0u32, 0u32, 0u32);
        for px in frame.rgba.chunks_exact(4) {
            if px[2] > 20 {
                any_blue += 1; // an RG8 sample must never produce blue
            }
            if px[0] > 200 && px[1] < 60 {
                red_only += 1;
            } else if px[1] > 200 && px[0] < 60 {
                green_only += 1;
            }
        }
        assert_eq!(any_blue, 0, "R8G8 texture must yield zero blue ({any_blue} px had blue)");
        assert!(red_only > 500, "the (255,0) RG8 texel must fill a quadrant ({red_only} px)");
        assert!(green_only > 500, "the (0,255) RG8 texel must fill a quadrant ({green_only} px)");
        eprintln!(
            "forwarded_samples_non_rgba8_texture_on_gpu: OK (red_only={red_only}, green_only={green_only}, blue=0)"
        );
    }

    // Phase-1 host half: the FORWARDED-SPIR-V path must produce the same GPU render as the
    // fixed embedded path. Drives `render_forwarded` with the built-in triangle blob (i.e. the
    // SPIR-V arrives as a parameter, not a hardcoded const) and asserts it (a) draws a real
    // triangle — some but not all pixels differ from the background — and (b) is byte-identical
    // to `render_triangle`. Same inputs → deterministic rasterization → identical bytes. Proves
    // the host compiles + runs forwarded SPIR-V, the load-bearing assumption for the guest ICD.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn render_forwarded_matches_builtin() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let (w, h): (u32, u32) = (64, 64);
        let bg = [0.02, 0.02, 0.05, 1.0];
        let builtin = gpu.render_triangle(w, h, bg).expect("render_triangle");
        let forwarded = gpu
            .render_forwarded(w, h, bg, &ForwardedDraw::builtin_triangle())
            .expect("render_forwarded");

        assert_eq!((forwarded.width, forwarded.height), (w, h));
        // A real triangle: some pixels lit (differ from bg), but not the whole frame.
        let bg8 = [
            (bg[0] * 255.0).round() as u8,
            (bg[1] * 255.0).round() as u8,
            (bg[2] * 255.0).round() as u8,
        ];
        let lit = forwarded
            .rgba
            .chunks_exact(4)
            .filter(|px| px[0..3] != bg8)
            .count();
        let total = (w * h) as usize;
        assert!(lit > 0 && lit < total, "expected a triangle, got lit={lit}/{total}");
        // Faithful forwarding: identical to the fixed path, byte-for-byte.
        assert_eq!(forwarded.rgba, builtin.rgba, "forwarded render differs from builtin");
        eprintln!("render_forwarded: lit={lit}/{total}, matches builtin");
    }

    // Stronger than the byte-identity check: prove the forwarded SPIR-V actually EXECUTED correctly
    // (right colours, right interpolation) across resolutions, and that the render is deterministic
    // (which the frame-elision opt depends on). The built-in triangle's three vertex colours are
    // (1,.15,.15)/(.15,1,.15)/(.15,.15,1) — each sums to 1.3 — so any barycentric blend of them sums
    // to 1.3 too: EVERY lit pixel must have R+G+B ≈ 1.3·255 = 331. A flat/solid/wrong shader or broken
    // interpolation breaks this invariant; a real gradient also shows each vertex colour near a corner.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn render_forwarded_colors_are_correct_and_deterministic() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let draw = ForwardedDraw::builtin_triangle();
        let bg = [0.02f32, 0.02, 0.05, 1.0];
        let bg8 = [
            (bg[0] * 255.0).round() as u8,
            (bg[1] * 255.0).round() as u8,
            (bg[2] * 255.0).round() as u8,
        ];
        for &(w, h) in &[(16u32, 16u32), (64, 64), (256, 256), (640, 480), (1920, 1080), (200, 137)] {
            let f = gpu.render_forwarded(w, h, bg, &draw).expect("render");
            assert_eq!((f.width, f.height), (w, h));
            let (mut lit, mut bad_sum) = (0usize, 0usize);
            let (mut max_r, mut max_g, mut max_b) = (0u8, 0u8, 0u8);
            for px in f.rgba.chunks_exact(4) {
                let (r, g, b) = (px[0], px[1], px[2]);
                // Background (allow a 1-LSB driver dither) → not a triangle pixel.
                if (r as i32 - bg8[0] as i32).abs() <= 1
                    && (g as i32 - bg8[1] as i32).abs() <= 1
                    && (b as i32 - bg8[2] as i32).abs() <= 1
                {
                    continue;
                }
                lit += 1;
                let sum = r as u32 + g as u32 + b as u32;
                if !(300..=360).contains(&sum) {
                    bad_sum += 1; // not a valid blend of the three vertex colours
                }
                max_r = max_r.max(r);
                max_g = max_g.max(g);
                max_b = max_b.max(b);
            }
            let total = (w * h) as usize;
            assert!(
                lit > total / 50 && lit < total,
                "not a triangle at {w}x{h}: lit={lit}/{total}"
            );
            assert_eq!(
                bad_sum, 0,
                "at {w}x{h}: {bad_sum} lit pixels aren't a valid vertex-colour blend (R+G+B≉331) — \
                 the fragment shader/interpolation is wrong"
            );
            // A real gradient reaches each vertex colour near its corner (a flat centroid fill would
            // top out at ~110 per channel); this proves interpolation spans all three, not a constant.
            assert!(
                max_r > 170 && max_g > 170 && max_b > 170,
                "at {w}x{h}: interpolation missing a vertex colour (max r={max_r} g={max_g} b={max_b})"
            );
            // Determinism (the frame-elision opt relies on identical input → identical output), through
            // the default cached path.
            let f2 = gpu.render_forwarded(w, h, bg, &draw).expect("render2");
            assert_eq!(f.rgba, f2.rgba, "non-deterministic render at {w}x{h}");
        }
        eprintln!("render_forwarded_colors_are_correct_and_deterministic: OK across 6 resolutions");
    }

    // Regression guard for the Phase-1b adversarial-review finding: a forwarded draw that fails a
    // driver call (here an entry-point name matching no OpEntryPoint → create_graphics_pipelines
    // errors) must return Err cleanly and free its Vulkan objects via RenderScratch's Drop — NOT
    // leak them on the shared VkDevice. A flood of such submits previously leaked up to ~64 MiB
    // each. Here we fire many, assert each errors without panicking, then confirm the device is
    // still healthy (a good render succeeds) — i.e. the error path is clean and repeatable.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn render_forwarded_bad_entry_errors_without_leaking() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let (w, h) = (64u32, 64u32);
        let bg = [0.0, 0.0, 0.0, 1.0];
        let bad = ForwardedDraw {
            extra_targets: &[],
            vertex_spirv: &shaders::TRIANGLE_SPV,
            vertex_entry: c"no_such_entry", // valid module, but no such OpEntryPoint
            fragment_spirv: &shaders::TRIANGLE_SPV,
            fragment_entry: c"fs_main",
            vertex_count: 3,
            topology: 0,
            geometry: None,
        };
        for i in 0..64 {
            assert!(
                gpu.render_forwarded(w, h, bg, &bad).is_err(),
                "bad entry point must Err (not panic/succeed) on iteration {i}"
            );
        }
        // The shared device is still usable after the error flood — no wedge, no fatal exhaustion.
        let good = gpu
            .render_forwarded(w, h, bg, &ForwardedDraw::builtin_triangle())
            .expect("a good forwarded render still succeeds after the error flood");
        assert_eq!((good.width, good.height), (w, h));
    }

    // ---- Phase-2b: real mesh (vertex buffers, multi-draw, per-viewport, indexed) ---------------

    /// Compile a WGSL shader for one stage to SPIR-V words with naga (a pure-Rust compiler — no
    /// glslang/glslc needed), forcing a single entry point named `main`. Lets these tests author
    /// real VBO-reading shaders offline, so the geometry path is exercised with actual meshes rather
    /// than only the built-in bufferless triangle.
    fn compile_wgsl(src: &str, stage: naga::ShaderStage) -> Vec<u32> {
        let module = naga::front::wgsl::parse_str(src).expect("wgsl parse");
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            // IMMEDIATES = naga's name for push constants (`var<immediate>`); harmless for shaders
            // that don't use them, required for the Phase-2c transform test.
            naga::valid::Capabilities::IMMEDIATES,
        )
        .validate(&module)
        .expect("wgsl validate");
        let pipe = naga::back::spv::PipelineOptions {
            shader_stage: stage,
            entry_point: "main".to_string(),
        };
        naga::back::spv::write_vec(
            &module,
            &info,
            &naga::back::spv::Options::default(),
            Some(&pipe),
        )
        .expect("spv emit")
    }

    /// Vertex shader reading `pos: vec2 @location(0)` + `color: vec3 @location(1)` from the VBO.
    const MESH_VS: &str = r#"
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> };
@vertex
fn main(@location(0) p: vec2<f32>, @location(1) c: vec3<f32>) -> VOut {
    return VOut(vec4<f32>(p, 0.0, 1.0), c);
}
"#;
    /// Fragment shader emitting the interpolated vertex colour.
    const MESH_FS: &str = r#"
@fragment
fn main(@location(0) c: vec3<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(c, 1.0);
}
"#;

    /// Pack `[x, y, r, g, b]` vertices (stride 20B) into a VBO byte blob.
    fn pack_verts(verts: &[[f32; 5]]) -> Vec<u8> {
        let mut b = Vec::with_capacity(verts.len() * 20);
        for v in verts {
            for f in v {
                b.extend_from_slice(&f.to_le_bytes());
            }
        }
        b
    }

    /// The pos(vec2)+color(vec3) attribute layout for [`MESH_VS`], stride 20.
    fn mesh_attrs() -> [VertexAttr; 2] {
        use infinigpu_abi::wire::vk_vformat as V;
        [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 8, per_instance: false },
        ]
    }

    /// A forwarded VBO triangle renders **the mesh's own geometry and colours** — not the built-in
    /// triangle. Proves the whole Phase-2b path on real silicon: non-empty vertex-input state, a
    /// bound vertex buffer, per-vertex attributes flowing to the fragment shader. The triangle is
    /// placed at known NDC positions with pure R/G/B vertices, so: its centroid is a blended
    /// interior pixel (R+G+B ≈ 255, the barycentric sum of three unit-sum colours); the region near
    /// the blue vertex is blue-dominant; and the frame corners (outside the triangle) stay
    /// background. A gl_VertexIndex shader ignoring the VBO could not produce this.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_vbo_triangle_renders_mesh_colors() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(MESH_VS, naga::ShaderStage::Vertex);
        let fs = compile_wgsl(MESH_FS, naga::ShaderStage::Fragment);
        assert_ne!(vs, fs, "vertex and fragment SPIR-V must be distinct modules");
        // Upward-pointing triangle, centered. Vulkan clip space: +y is DOWN. Pure R/G/B vertices.
        let verts = pack_verts(&[
            [-0.6, 0.5, 1.0, 0.0, 0.0],  // bottom-left  = red
            [0.6, 0.5, 0.0, 1.0, 0.0],   // bottom-right = green
            [0.0, -0.6, 0.0, 0.0, 1.0],  // top-center   = blue
        ]);
        let attrs = mesh_attrs();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let draw = ForwardedDraw {
            extra_targets: &[],
            vertex_spirv: &vs,
            vertex_entry: c"main",
            fragment_spirv: &fs,
            fragment_entry: c"main",
            vertex_count: 0,
            topology: 0,
            geometry: Some(Geometry {
                vertex_data: &verts,
                vertex_stride: 20,
                attrs: &attrs,
                index_data: &[],
                index_u32: false,
                draws: &draws,
                depth: None,
                push_constants: &[],
                textures: &[],
                tex_binding: 0,
                uniforms: &[],
                storage: None,
                raster_flags: 0,
                polygon_mode: 0,
                input_flags: 0,
                color_write_mask: 0xf,
                clear_rect: None,
                blend_constants: [0.0; 4],
                instance_data: &[],
                instance_stride: 0,
            }),
        };
        let (w, h) = (256u32, 256u32);
        let bg = [0.0, 0.0, 0.0, 1.0];
        let frame = gpu.render_forwarded(w, h, bg, &draw).expect("mesh render");
        assert_eq!(frame.rgba.len(), (w * h * 4) as usize);

        // NDC -> pixel: px = (ndc.x*0.5+0.5)*W, py = (ndc.y*0.5+0.5)*H.
        let px = |nx: f32| ((nx * 0.5 + 0.5) * w as f32).round().clamp(0.0, (w - 1) as f32) as u32;
        let py = |ny: f32| ((ny * 0.5 + 0.5) * h as f32).round().clamp(0.0, (h - 1) as f32) as u32;

        // Centroid at NDC (0, 0.133): a blended interior pixel. Unit-sum colours ⇒ R+G+B ≈ 255.
        let c = frame.pixel(px(0.0), py(0.133));
        let sum = c[0] as u32 + c[1] as u32 + c[2] as u32;
        assert!(
            (215..=295).contains(&sum),
            "centroid must be a blended interior pixel (R+G+B≈255), got {c:?} sum={sum}"
        );
        assert_eq!(c[3], 255, "alpha opaque");

        // All three pure vertex colours must render *somewhere* — proof the per-vertex colour
        // attribute flows from the VBO through to the fragment output. (Orientation-agnostic: which
        // screen corner each vertex lands in depends on clip-space handedness, but a shader ignoring
        // the VBO could never produce a distinct red AND green AND blue region.)
        let (mut red, mut green, mut blue) = (0u32, 0u32, 0u32);
        for p in frame.rgba.chunks_exact(4) {
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            if r > 150 && r - g > 60 && r - b > 60 {
                red += 1;
            }
            if g > 150 && g - r > 60 && g - b > 60 {
                green += 1;
            }
            if b > 150 && b - r > 60 && b - g > 60 {
                blue += 1;
            }
        }
        assert!(
            red > 40 && green > 40 && blue > 40,
            "each vertex colour must render a region (red={red} green={green} blue={blue})"
        );

        // The four corners are outside the triangle → background.
        for (cx, cy) in [(2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3)] {
            let p = frame.pixel(cx, cy);
            assert!(
                p[0] < 20 && p[1] < 20 && p[2] < 20,
                "corner ({cx},{cy}) must be background, got {p:?}"
            );
        }

        // Determinism: a second render is byte-identical (cached pipeline + re-uploaded VBO).
        let f2 = gpu.render_forwarded(w, h, bg, &draw).expect("mesh render 2");
        assert_eq!(frame.rgba, f2.rgba, "mesh render must be deterministic");
        eprintln!("forwarded_vbo_triangle_renders_mesh_colors: OK (centroid sum={sum})");
    }

    /// Multi-draw + per-draw viewport + indexed draw, all in one submit. Draw #1 fills the LEFT half
    /// (its own viewport) with a red indexed quad; draw #2 fills the RIGHT half with a green indexed
    /// quad — from a single shared vertex+index buffer. Proves: `cmd_draw_indexed`, a bound index
    /// buffer, more than one draw per submit, and that each draw's viewport places it independently.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_multidraw_viewports_indexed() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(MESH_VS, naga::ShaderStage::Vertex);
        let fs = compile_wgsl(MESH_FS, naga::ShaderStage::Fragment);
        // A fullscreen quad in NDC (covers the whole of whatever viewport it's drawn into). Verts
        // 0..3 red, 4..7 green — the vertex_offset selects which colour set a draw uses.
        let quad = |cr: f32, cg: f32, cb: f32| {
            [
                [-1.0, -1.0, cr, cg, cb],
                [1.0, -1.0, cr, cg, cb],
                [1.0, 1.0, cr, cg, cb],
                [-1.0, 1.0, cr, cg, cb],
            ]
        };
        let mut v = Vec::new();
        v.extend_from_slice(&quad(1.0, 0.0, 0.0)); // 0..3 red
        v.extend_from_slice(&quad(0.0, 1.0, 0.0)); // 4..7 green
        let verts = pack_verts(&v);
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let attrs = mesh_attrs();
        let (w, h) = (256u32, 128u32);
        let hw = w as f32 / 2.0;
        let draws = [
            // Left half: red quad (vertices 0..3).
            DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0, 0.0, hw, h as f32], scissor: [0; 4], depth_range: None, first_instance: 0 },
            // Right half: green quad (same 6 indices + vertex_offset 4 → vertices 4..7).
            DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 4, viewport: [hw, 0.0, hw, h as f32], scissor: [0; 4], depth_range: None, first_instance: 0 },
        ];
        let draw = ForwardedDraw {
            extra_targets: &[],
            vertex_spirv: &vs,
            vertex_entry: c"main",
            fragment_spirv: &fs,
            fragment_entry: c"main",
            vertex_count: 0,
            topology: 0,
            geometry: Some(Geometry {
                vertex_data: &verts,
                vertex_stride: 20,
                attrs: &attrs,
                index_data: &index_data,
                index_u32: false,
                draws: &draws,
                depth: None,
                push_constants: &[],
                textures: &[],
                tex_binding: 0,
                uniforms: &[],
                storage: None,
                raster_flags: 0,
                polygon_mode: 0,
                input_flags: 0,
                color_write_mask: 0xf,
                clear_rect: None,
                blend_constants: [0.0; 4],
                instance_data: &[],
                instance_stride: 0,
            }),
        };
        let bg = [0.0, 0.0, 0.0, 1.0];
        let frame = gpu.render_forwarded(w, h, bg, &draw).expect("multidraw render");

        let left = frame.pixel(w / 4, h / 2);
        let right = frame.pixel(3 * w / 4, h / 2);
        assert!(
            left[0] > 200 && left[1] < 40 && left[2] < 40,
            "left viewport must be red, got {left:?}"
        );
        assert!(
            right[1] > 200 && right[0] < 40 && right[2] < 40,
            "right viewport must be green, got {right:?}"
        );
        eprintln!("forwarded_multidraw_viewports_indexed: OK (left={left:?} right={right:?})");
    }

    /// Phase-2d: depth testing does real hidden-surface removal. Two triangles occupy the SAME screen
    /// region at different depths — a NEAR red one (z=0.3) then a FAR green one (z=0.7), drawn in that
    /// order. Without a depth buffer the last draw wins (painter's order → green). With the depth test
    /// (`LESS` + write) the nearer red one wins despite being drawn first. Rendering both ways and
    /// asserting the centre pixel FLIPS red↔green proves the depth attachment, clear-to-far, per-pixel
    /// compare, and depth write all work — not just that a depth buffer is present.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_depth_test_resolves_occlusion() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        // Vertex shader reads a vec3 position (x, y, z) so each triangle carries its own NDC depth.
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> };\n\
             @vertex fn main(@location(0) p: vec3<f32>, @location(1) c: vec3<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 1.0), c);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(MESH_FS, naga::ShaderStage::Fragment);
        // stride = 6 f32 = 24 B: pos(vec3)@0, color(vec3)@12.
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32B32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 12, per_instance: false },
        ];
        // Same centered triangle twice, differing only in z and colour. Near = red (z=0.3),
        // far = green (z=0.7). One shared vertex buffer; two draws select their half via vertex_offset.
        let tri = |z: f32, c: [f32; 3]| {
            [
                [-0.7f32, 0.6, z, c[0], c[1], c[2]],
                [0.7, 0.6, z, c[0], c[1], c[2]],
                [0.0, -0.7, z, c[0], c[1], c[2]],
            ]
        };
        let mut vv = Vec::new();
        vv.extend_from_slice(&tri(0.3, [1.0, 0.0, 0.0])); // 0..2 near red
        vv.extend_from_slice(&tri(0.7, [0.0, 1.0, 0.0])); // 3..5 far green
        let verts: Vec<u8> = vv.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        // Draw NEAR (red) first, then FAR (green) — so painter's order (no depth) yields green.
        let draws = [
            DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 },
            DrawCmd { count: 3, instance_count: 1, first: 3, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 },
        ];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let center = |depth: Option<DepthState>| -> [u8; 4] {
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 24,
                    attrs: &attrs,
                    index_data: &[],
                    index_u32: false,
                    draws: &draws,
                    depth,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            gpu.render_forwarded(w, h, bg, &draw).expect("depth render").pixel(w / 2, h / 2)
        };

        // No depth: the last draw (far green) paints over the near red → green wins.
        let no_depth = center(None);
        assert!(
            no_depth[1] > 150 && no_depth[1] > no_depth[0] + 60,
            "without depth the last-drawn far triangle must win (green), got {no_depth:?}"
        );
        // Depth LESS + write: the near red triangle wins despite being drawn first.
        let with_depth = center(Some(DepthState {
            test: true,
            write: true,
            compare: infinigpu_abi::wire::depth_compare::LESS,
            // Within ONE submit, depth never needs loading — the pass clears it and both draws are
            // inside that pass. `load` is the cross-pass case (ABI 0.21), covered by its own test.
            load: false,
        }));
        assert!(
            with_depth[0] > 150 && with_depth[0] > with_depth[1] + 60,
            "with depth the nearer triangle must win (red), got {with_depth:?}"
        );
        eprintln!("forwarded_depth_test_resolves_occlusion: OK (no_depth={no_depth:?} with_depth={with_depth:?})");
    }

    /// Phase-2c: a push-constant transform (an MVP `mat4`) actually moves geometry. A small triangle
    /// sits at the NDC origin; the vertex shader multiplies its position by a push-constant matrix.
    /// With the IDENTITY matrix it renders at the centre; with a translation `(+0.5, +0.5)` it moves
    /// to the lower-right quadrant. Asserting the lit region FOLLOWS the matrix (centre lit ↔ quadrant
    /// bg, and vice-versa) proves the pipeline-layout push-const range, `cmd_push_constants`, and the
    /// column-major `mat4` layout all work — the gate that lets a real app use a camera/model transform
    /// instead of raw NDC.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_push_constant_transform_moves_geometry() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        // Vertex shader transforms pos(vec2) by a push-constant mat4 (naga: var<immediate>).
        let vs = compile_wgsl(
            "struct PC { mvp: mat4x4<f32> };\n\
             var<immediate> pc: PC;\n\
             struct VOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) c: vec3<f32>) -> VOut {\n\
               return VOut(pc.mvp * vec4<f32>(p, 0.0, 1.0), c);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(MESH_FS, naga::ShaderStage::Fragment);
        // Small triangle around the origin (spans ~±0.25), pure white so any lit pixel is easy to find.
        let verts = pack_verts(&[
            [-0.25, 0.25, 1.0, 1.0, 1.0],
            [0.25, 0.25, 1.0, 1.0, 1.0],
            [0.0, -0.25, 1.0, 1.0, 1.0],
        ]);
        let attrs = mesh_attrs();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        // Column-major mat4: columns are contiguous. Translation puts (tx,ty,tz) in the 4th column.
        let mat = |tx: f32, ty: f32| -> [u8; 64] {
            let m: [f32; 16] = [
                1.0, 0.0, 0.0, 0.0, // col 0
                0.0, 1.0, 0.0, 0.0, // col 1
                0.0, 0.0, 1.0, 0.0, // col 2
                tx, ty, 0.0, 1.0, // col 3 (translation)
            ];
            let mut b = [0u8; 64];
            for (i, f) in m.iter().enumerate() {
                b[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
            }
            b
        };
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];
        // Centroid (mean x, mean y) of the lit pixels + the lit count — orientation-agnostic (x is
        // unambiguous; the y-axis handedness of the readback is not, so we assert x precisely and only
        // that y moved by roughly the expected magnitude).
        let centroid = |f: &Frame| -> (f32, f32, u32) {
            let (mut sx, mut sy, mut n) = (0u64, 0u64, 0u32);
            for y in 0..h {
                for x in 0..w {
                    let p = f.pixel(x, y);
                    if p[0] as u16 + p[1] as u16 + p[2] as u16 > 200 {
                        sx += x as u64;
                        sy += y as u64;
                        n += 1;
                    }
                }
            }
            assert!(n > 30, "transform render must produce a visible triangle (lit={n})");
            (sx as f32 / n as f32, sy as f32 / n as f32, n)
        };
        let render = |m: &[u8]| {
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 20,
                    attrs: &attrs,
                    index_data: &[],
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: m,
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            gpu.render_forwarded(w, h, bg, &draw).expect("transform render")
        };

        // Identity: the triangle sits at the centre of the frame.
        let (ix, iy, _) = centroid(&render(&mat(0.0, 0.0)));
        assert!(
            (ix - w as f32 / 2.0).abs() < 8.0 && (iy - h as f32 / 2.0).abs() < 8.0,
            "identity transform must render at the centre, got ({ix:.1},{iy:.1})"
        );
        // Translate (+0.5,+0.5): NDC x=0.5 → pixel 0.75·w. The centroid must shift right by ~0.25·w,
        // and y must move by a comparable magnitude (direction depends on readback handedness).
        let (tx, ty, _) = centroid(&render(&mat(0.5, 0.5)));
        let dx = tx - ix;
        let dy = (ty - iy).abs();
        assert!(
            (dx - w as f32 * 0.25).abs() < 12.0,
            "translation must shift the triangle right by ~0.25·w ({} px), got dx={dx:.1}",
            w as f32 * 0.25
        );
        assert!(
            (dy - h as f32 * 0.25).abs() < 12.0,
            "translation must shift the triangle vertically by ~0.25·h, got dy={dy:.1}"
        );
        eprintln!(
            "forwarded_push_constant_transform_moves_geometry: OK (identity@({ix:.0},{iy:.0}) → translate shifted dx={dx:.0} dy={dy:.0})"
        );
    }

    /// Phase-2c: a **sampled texture** actually renders. A fullscreen quad with UVs samples a 2×2
    /// four-colour texture (red / green / blue / white) through a descriptor set (image@0, sampler@1)
    /// with nearest filtering, so each screen quadrant shows one texel. Asserting all four distinct
    /// texel colours appear proves the whole path: staging upload, the UNDEFINED→TRANSFER_DST→
    /// SHADER_READ_ONLY layout transitions, the sampler, the descriptor-set layout/pool/set + bind,
    /// and `textureSample` reading the interpolated UV attribute. This is the gate for textured apps.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_texture_samples_onto_a_quad() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@group(0) @binding(0) var tex: texture_2d<f32>;\n\
             @group(0) @binding(1) var samp: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(tex, samp, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        // Fullscreen quad: pos(vec2)@0 + uv(vec2)@8, stride 16.
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        let quad: [[f32; 4]; 4] = [
            [-1.0, -1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        // 2×2 RGBA8: red, green / blue, white.
        let tex_px: [u8; 16] = [
            255, 0, 0, 255, 0, 255, 0, 255, // row 0: red, green
            0, 0, 255, 255, 255, 255, 255, 255, // row 1: blue, white
        ];
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let draw = ForwardedDraw {
            extra_targets: &[],
            vertex_spirv: &vs,
            vertex_entry: c"main",
            fragment_spirv: &fs,
            fragment_entry: c"main",
            vertex_count: 0,
            topology: 0,
            geometry: Some(Geometry {
                vertex_data: &verts,
                vertex_stride: 16,
                attrs: &attrs,
                index_data: &index_data,
                index_u32: false,
                draws: &draws,
                depth: None,
                push_constants: &[],
                textures: &[Texture {
                    width: 2,
                    height: 2,
                    rgba: &tex_px,
                    format: vk::Format::R8G8B8A8_UNORM,
                    sampler: SamplerCfg { linear: false, repeat: false, ..Default::default() },
                    desc_id: None,
                    swizzle: vk::ComponentMapping::default(),
                    row_pitch: 0,
                    ident: None,
                }],
                tex_binding: 0,
                uniforms: &[],
                storage: None,
                raster_flags: 0,
                polygon_mode: 0,
                input_flags: 0,
                color_write_mask: 0xf,
                clear_rect: None,
                blend_constants: [0.0; 4],
                instance_data: &[],
                instance_stride: 0,
            }),
        };
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];
        let frame = gpu.render_forwarded(w, h, bg, &draw).expect("textured render");

        // All four texel colours must appear (each texel maps to a screen quadrant under nearest).
        let (mut red, mut green, mut blue, mut white) = (0u32, 0u32, 0u32, 0u32);
        for p in frame.rgba.chunks_exact(4) {
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            red += (r > 180 && g < 60 && b < 60) as u32;
            green += (g > 180 && r < 60 && b < 60) as u32;
            blue += (b > 180 && r < 60 && g < 60) as u32;
            white += (r > 180 && g > 180 && b > 180) as u32;
        }
        let quad_px = w * h / 4;
        for (name, n) in [("red", red), ("green", green), ("blue", blue), ("white", white)] {
            assert!(
                n > quad_px / 2,
                "texel colour {name} must fill ~a quadrant ({n}/{quad_px}); texture not sampled?"
            );
        }
        eprintln!("forwarded_texture_samples_onto_a_quad: OK (r={red} g={green} b={blue} w={white})");
    }

    /// **ABI 0.20 GAP 1 — the component swizzle reaches the sampler.** The same 1×1 texel is sampled
    /// through three different `VkImageViewCreateInfo::components` mappings and must come out as three
    /// different colours. That is the whole claim: the guest's view swizzle survives the wire and is
    /// applied to the host's sampled image view.
    ///
    /// The texel is deliberately asymmetric (R=200, G=40, B=10, A=17) so every permutation is
    /// distinguishable, and the cases are the ones GL actually produces:
    ///   * identity — the unswizzled control, and the pre-0.20 output for ALL THREE cases;
    ///   * `(R,G,B,ONE)` — `zink_clamp_void_swizzle` on an alpha-less texture (mutter's RGB background
    ///     image): the junk alpha 17/255 must become an opaque 1.0;
    ///   * `(R,R,R,ONE)` — `GL_LUMINANCE` emulated on a single-channel image: the red value must
    ///     appear in green and blue too.
    ///
    /// It also pins the cache trap: all three sample the SAME pixel bytes at the same dimensions and
    /// sampler, so a `tex_key` that ignored the swizzle would make the 2nd and 3rd cache-hit the 1st
    /// and reproduce the identity colour — which is exactly what this asserts they do not do.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_texture_swizzle_changes_sampled_channels_on_gpu() {
        use infinigpu_abi::wire::tex_swizzle as TS;
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        // Writes the sampled RGB straight out, and the sampled ALPHA into... the output alpha, which the
        // readback keeps — so an `A = ONE` swizzle is observable without any blending in the way.
        let fs = compile_wgsl(
            "@group(0) @binding(0) var tex: texture_2d<f32>;\n\
             @group(0) @binding(1) var samp: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(tex, samp, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        let quad: [[f32; 4]; 4] = [
            [-1.0, -1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        // One asymmetric texel, so any channel mix-up is legible.
        let tex_px: [u8; 4] = [200, 40, 10, 17];
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];

        let sample_with = |swz: u32| -> [u8; 4] {
            let tex = [Texture {
                width: 1,
                height: 1,
                rgba: &tex_px,
                format: vk::Format::R8G8B8A8_UNORM,
                sampler: SamplerCfg { linear: false, repeat: false, ..Default::default() },
                desc_id: None,
                swizzle: map_tex_swizzle(swz),
                row_pitch: 0,
                ident: None,
            }];
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 16,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &tex,
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            let f = gpu.render_forwarded(64, 64, [0.0, 0.0, 0.0, 1.0], &draw).expect("swizzled render");
            let c = &f.rgba[(32 * 64 + 32) * 4..(32 * 64 + 32) * 4 + 4]; // centre texel
            [c[0], c[1], c[2], c[3]]
        };

        let near = |a: u8, b: u8| (a as i32 - b as i32).abs() <= 3;
        let ident = sample_with(TS::IDENTITY);
        assert!(
            near(ident[0], 200) && near(ident[1], 40) && near(ident[2], 10),
            "identity must sample the texel verbatim, got {ident:?}"
        );

        // zink_clamp_void_swizzle: alpha forced to 1 for an alpha-less texture.
        let void_a = sample_with(TS::pack(TS::R, TS::G, TS::B, TS::ONE));
        assert!(
            near(void_a[0], 200) && near(void_a[1], 40) && near(void_a[2], 10),
            "A=ONE must leave RGB alone, got {void_a:?}"
        );
        assert!(
            near(void_a[3], 255),
            "A=ONE must sample opaque, got alpha {} (identity gave {}) — the swizzle was DROPPED",
            void_a[3], ident[3]
        );

        // GL_LUMINANCE emulated as one channel broadcast to RGB.
        let lum = sample_with(TS::pack(TS::R, TS::R, TS::R, TS::ONE));
        assert!(
            near(lum[0], 200) && near(lum[1], 200) && near(lum[2], 200),
            "(R,R,R,ONE) must broadcast red into green+blue, got {lum:?} (identity was {ident:?}) — \
             either the swizzle was dropped or the resident-texture cache aliased it onto an earlier view"
        );
        eprintln!(
            "forwarded_texture_swizzle_changes_sampled_channels_on_gpu: OK \
             (identity={ident:?} voidA={void_a:?} luminance={lum:?})"
        );
    }

    /// **ABI 0.20 GAP 2 — a SCISSORED clear clears its rect and nothing else.** The load-op is
    /// all-or-nothing, so this is the shape the guest ICD used to either over-clear (wiping the whole
    /// target) or drop outright once any draw had been recorded.
    ///
    /// Set up exactly as the guest produces it: a **LOAD** segment (the target already holds content —
    /// here a preload of solid BLUE), a rect clear over the left half to the frame's background (RED),
    /// then the segment's draws — a small GREEN box in the centre, kept away from the probes so the
    /// draw can't be mistaken for the clear. Correct output:
    ///   * left half  → RED   (the rect was cleared)
    ///   * right half → BLUE  (the preload survived — the clear did NOT spill)
    ///   * centre     → GREEN (the draws still ran, after the clear)
    ///
    /// Dropping the clear leaves the left half blue; over-clearing (folding the rect into the load-op)
    /// turns the right half red. Both are distinguished here.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_rect_clear_clears_only_its_rect_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "@vertex fn main(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> {\n\
               return vec4<f32>(p, 0.0, 1.0);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false }];
        // A small centred box, so the corners stay untouched by the draw.
        let quad: [[f32; 2]; 4] = [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (64u32, 64u32);
        // What the target already holds when the segment starts: solid opaque blue.
        let preload: Vec<u8> = (0..(w * h) as usize).flat_map(|_| [0u8, 0, 255, 255]).collect();

        // Each render targets a DISTINCT guest address so the residency cache can't hand one run the
        // other's surface — these two frames differ only by the clear rect, which is the whole point.
        let render = |clear_rect: Option<[i32; 4]>, target: u64| -> Vec<u8> {
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 8,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            let mut out = Vec::new();
            gpu.render_forwarded_present(
                w, h, /*bg (the clear colour)*/ [1.0, 0.0, 0.0, 1.0],
                PassLoad::Preload(&preload),
                /*color_tag*/ 0, /*samples*/ 1, target, /*write_back*/ true, &draw,
                |px| { out.extend_from_slice(px); true },
            )
            .expect("rect-clear render");
            out
        };
        let px = |f: &[u8], x: u32, y: u32| {
            let o = ((y * w + x) * 4) as usize;
            (f[o], f[o + 1], f[o + 2])
        };

        // Control: LOAD with no rect clear ⇒ the preload survives everywhere the box doesn't cover.
        let plain = render(None, 0x1000);
        assert_eq!(px(&plain, 8, 32), (0, 0, 255), "control: LOAD preserves the preload on the left");
        assert_eq!(px(&plain, 56, 32), (0, 0, 255), "control: …and on the right");
        assert_eq!(px(&plain, 32, 32), (0, 255, 0), "control: the draws still run");

        // Rect clear over the LEFT half (x 0..32), to the background red.
        let clipped = render(Some([0, 0, (w / 2) as i32, h as i32]), 0x2000);
        assert_eq!(px(&clipped, 8, 32), (255, 0, 0), "inside the rect must be CLEARED — clear dropped?");
        assert_eq!(px(&clipped, 8, 4), (255, 0, 0), "…including the corner (the rect is full-height)");
        // The centred draw box spans px ~26..38, so probe just outside it on both sides of the
        // rect's x=32 edge — otherwise "green" would be mistaken for a clear/preload result.
        assert_eq!(px(&clipped, 20, 32), (255, 0, 0), "…across the whole rect, not just its origin");
        assert_eq!(px(&clipped, 45, 32), (0, 0, 255), "outside the rect must SURVIVE — over-cleared?");
        assert_eq!(px(&clipped, 56, 32), (0, 0, 255), "…all the way to the far edge");
        assert_eq!(px(&clipped, 32, 32), (0, 255, 0), "the draws run AFTER the clear, not before it");
        eprintln!(
            "forwarded_rect_clear_clears_only_its_rect_on_gpu: OK \
             (left cleared to bg, right preserved from the preload, draws on top)"
        );
    }

    /// **ABI 0.21 GAP 1 — blend CONSTANTS reach the GPU.** Reproduces Cogl's `blend-strings` shape
    /// exactly: blending on with `srcColor = VK_BLEND_FACTOR_CONSTANT_COLOR`, `dstColor = ZERO`, i.e.
    /// `out.rgb = src.rgb * constant.rgb`. A white quad over a black clear therefore renders the
    /// CONSTANT COLOUR itself, so the constants are the only thing the output can be measuring.
    ///
    /// The equation has ridden the wire since ABI 0.15 (`raster_flags` stores the `VkBlendFactor`
    /// values verbatim, `CONSTANT_COLOR` included) while `vkCmdSetBlendConstants` was an empty stub in
    /// the guest ICD and the constants appeared on no wire at all — so the host blended against a
    /// never-written `(0,0,0,0)` and every `CONSTANT_*` factor collapsed to black. The control below
    /// renders that exact bug (`#000000`), which is what makes the passing case meaningful rather
    /// than a tautology.
    ///
    /// It also pins the pipeline-cache decision: both renders use identical shaders, geometry and
    /// `raster_flags`, so they hit the SAME `PipelineKey`. Different pixels can only come from
    /// `vkCmdSetBlendConstants` being real dynamic state — had the constants been baked into
    /// `pColorBlendState`, the second render would have reused the first's pipeline and its colour.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_blend_constants_are_honoured_on_gpu() {
        use infinigpu_abi::wire::raster_flags as RF;
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(MESH_VS, naga::ShaderStage::Vertex);
        let fs = compile_wgsl(MESH_FS, naga::ShaderStage::Fragment);
        // A full-screen WHITE quad: src.rgb = (1,1,1), so out.rgb == the constant colour verbatim.
        let verts = pack_verts(&[
            [-1.0, -1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0, 1.0],
        ]);
        let attrs = mesh_attrs();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        // VkBlendFactor values verbatim, the way the wire carries them: CONSTANT_COLOR = 10,
        // CONSTANT_ALPHA = 12, ZERO = 0, VK_BLEND_OP_ADD = 0. This is the live capture from
        // blend-strings (`raster_flags = 0x401400ac`) reconstructed from its parts.
        let rf = RF::pack(infinigpu_abi::wire::cull_mode::NONE, false, true)
            | RF::pack_blend(10, 0, 0, 12, 0, 0);
        assert!(RF::has_custom_blend(rf) && RF::blend_src_color(rf) == 10);

        let render = |constants: [f32; 4]| -> [u8; 4] {
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 20,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: rf,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: constants,
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            gpu.render_forwarded(64, 64, [0.0, 0.0, 0.0, 1.0], &draw)
                .expect("blend-constant render")
                .pixel(32, 32)
        };

        // The bug, rendered on purpose: absent constants ⇒ (0,0,0,0) ⇒ CONSTANT_COLOR × white = black.
        let unset = render([0.0; 4]);
        assert!(
            unset[0] < 8 && unset[1] < 8 && unset[2] < 8,
            "with no blend constants CONSTANT_COLOR must multiply by zero (the pre-0.21 bug), got {unset:?}"
        );
        // Asymmetric constants, so a channel swap or a truncated field is legible rather than plausible.
        let set = render([0.25, 0.5, 0.75, 1.0]);
        let near = |a: u8, b: u8| (a as i32 - b as i32).abs() <= 3;
        assert!(
            near(set[0], 64) && near(set[1], 128) && near(set[2], 191),
            "out.rgb must BE the constant colour (0.25,0.5,0.75) → (64,128,191), got {set:?} — \
             the constants were dropped, or the pipeline cache reused the unset render's pipeline"
        );
        // 0x404040, the value blend-strings actually asserts, through the same path.
        let cogl = render([0.25, 0.25, 0.25, 1.0]);
        assert!(
            near(cogl[0], 64) && near(cogl[1], 64) && near(cogl[2], 64),
            "the blend-strings case must render #404040, got {cogl:?}"
        );
        eprintln!("forwarded_blend_constants_are_honoured_on_gpu: OK (unset={unset:?} set={set:?} cogl={cogl:?})");
    }

    /// **ABI 0.21 GAP 2 — sampler wrap is PER AXIS.** A 2×2 texture with four distinct texels is
    /// sampled at the single UV `(1.25, 1.25)`, which is outside `[0,1)` on BOTH axes — so each axis's
    /// wrap mode independently selects which texel is read, and all four combinations land on a
    /// different colour:
    ///
    /// | u        | v        | resolved uv   | texel     |
    /// |----------|----------|---------------|-----------|
    /// | repeat   | repeat   | (0.25, 0.25)  | RED       |
    /// | clamp    | clamp    | (~1, ~1)      | WHITE     |
    /// | repeat   | clamp    | (0.25, ~1)    | BLUE      |
    /// | clamp    | repeat   | (~1, 0.25)    | GREEN     |
    ///
    /// The two mixed rows are the ones the driver could not express before: the guest captured only
    /// `addressModeU` and one wire bit covered every axis, so `(REPEAT_s, CLAMP_TO_EDGE_t)` sampled RED
    /// (both repeated) and its mirror sampled WHITE (both clamped). Cogl's `wrap-modes` case draws
    /// exactly this pair.
    ///
    /// It also pins the cache: all four sample the SAME pixels at the same dimensions and filter, so a
    /// `tex_key` that ignored the V bits would hand the last three the first one's `VkSampler` and
    /// reproduce RED four times.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_sampler_wrap_is_per_axis_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@group(0) @binding(0) var tex: texture_2d<f32>;\n\
             @group(0) @binding(1) var samp: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(tex, samp, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        // Every vertex carries the SAME uv, so the whole quad samples one constant coordinate and the
        // readback needs no care about interpolation or derivatives.
        const UV: f32 = 1.25;
        let quad: [[f32; 4]; 4] = [
            [-1.0, -1.0, UV, UV],
            [1.0, -1.0, UV, UV],
            [1.0, 1.0, UV, UV],
            [-1.0, 1.0, UV, UV],
        ];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        // Row-major 2x2: (0,0)=RED (1,0)=GREEN / (0,1)=BLUE (1,1)=WHITE.
        let tex_px: [u8; 16] = [
            255, 0, 0, 255, /**/ 0, 255, 0, 255, //
            0, 0, 255, 255, /**/ 255, 255, 255, 255,
        ];
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];

        let sample = |repeat_u: bool, repeat_v: bool| -> [u8; 4] {
            let tex = [Texture {
                width: 2,
                height: 2,
                rgba: &tex_px,
                format: vk::Format::R8G8B8A8_UNORM,
                // NEAREST on purpose: linear filtering across a wrap seam would blend two texels and
                // turn a crisp four-way discriminator into a mush.
                sampler: SamplerCfg {
                    linear: false,
                    linear_min: None,
                    repeat: repeat_u,
                    clamp_to_border: false,
                    border: 0,
                    repeat_v,
                    clamp_to_border_v: false,
                },
                desc_id: None,
                swizzle: vk::ComponentMapping::default(),
                row_pitch: 0,
                ident: None,
            }];
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 16,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &tex,
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            gpu.render_forwarded(64, 64, [0.0, 0.0, 0.0, 1.0], &draw)
                .expect("wrap render")
                .pixel(32, 32)
        };
        let rgb = |p: [u8; 4]| (p[0], p[1], p[2]);

        // Controls: the two symmetric samplers, which worked before per-axis wrap existed too.
        assert_eq!(rgb(sample(true, true)), (255, 0, 0), "repeat/repeat must wrap to texel (0,0) = RED");
        assert_eq!(rgb(sample(false, false)), (255, 255, 255), "clamp/clamp must reach texel (1,1) = WHITE");
        // The cases the old one-bit encoding could not express.
        let ru_cv = rgb(sample(true, false));
        assert_eq!(
            ru_cv,
            (0, 0, 255),
            "repeat_s + clamp_t must sample texel (0,1) = BLUE, got {ru_cv:?} — RED means T wrongly \
             repeated (the pre-0.21 shared bit), WHITE means S wrongly clamped"
        );
        let cu_rv = rgb(sample(false, true));
        assert_eq!(
            cu_rv,
            (0, 255, 0),
            "clamp_s + repeat_t must sample texel (1,0) = GREEN, got {cu_rv:?} — WHITE means T wrongly \
             clamped, RED means S wrongly repeated"
        );
        eprintln!("forwarded_sampler_wrap_is_per_axis_on_gpu: OK (RR=red CC=white RC=blue CR=green)");
    }

    /// **ABI 0.21 GAP 3 — the 16-bit UNORM formats upload and sample correctly.** `R16`, `RG16` and
    /// `RGBA16` are what `GL_EXT_texture_norm16` is made of; with none of them advertised zink never
    /// exposed the extension and Cogl aborted in `cogl_driver_gles2_pixel_format_to_gl` on
    /// `RGBA_16161616`.
    ///
    /// The thing that actually has to be right is the BYTE SIZE — 2/4/8, not the 4 an RGBA8 reader
    /// assumes — because it sizes both the upload staging copy and the wire's pixel-region carve. A
    /// mis-sized copy is the classic failure here, and it is *visible*: this samples an asymmetric
    /// texel through each format, so reading the wrong stride yields the wrong channel values rather
    /// than a plausible-looking colour. `0x8000/0xffff ≈ 0.5002`, so a u16 read as two u8s (or a
    /// half-stride slip) cannot accidentally land on the expected 128.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_norm16_textures_sample_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@group(0) @binding(0) var tex: texture_2d<f32>;\n\
             @group(0) @binding(1) var samp: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(tex, samp, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::{tex_format as T, vk_vformat as V};
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        let quad: [[f32; 4]; 4] = [
            [-1.0, -1.0, 0.5, 0.5],
            [1.0, -1.0, 0.5, 0.5],
            [1.0, 1.0, 0.5, 0.5],
            [-1.0, 1.0, 0.5, 0.5],
        ];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];

        let sample = |tag: u32, texels: &[u16]| -> [u8; 4] {
            // The wire's own sizing authority, checked against what this test hands over — the exact
            // agreement a mis-sized copy breaks.
            let bpp = T::bytes_per_pixel(tag) as usize;
            let px: Vec<u8> = texels.iter().flat_map(|t| t.to_le_bytes()).collect();
            assert_eq!(px.len(), bpp, "1x1 texel must be exactly bytes_per_pixel({tag}) = {bpp} B");
            let tex = [Texture {
                width: 1,
                height: 1,
                rgba: &px,
                format: map_tex_format(tag),
                sampler: SamplerCfg { linear: false, repeat: false, ..Default::default() },
                desc_id: None,
                swizzle: vk::ComponentMapping::default(),
                row_pitch: 0,
                ident: None,
            }];
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 16,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &tex,
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            gpu.render_forwarded(64, 64, [0.0, 0.0, 0.0, 1.0], &draw)
                .expect("norm16 render")
                .pixel(32, 32)
        };
        let near = |a: u8, b: u8| (a as i32 - b as i32).abs() <= 2;

        // R16: sampling a one-channel format yields (r, 0, 0, 1).
        let r16 = sample(T::R16_UNORM, &[0x8000]);
        assert!(near(r16[0], 128), "R16 must sample 0x8000 as ~0.5, got {r16:?}");
        assert!(r16[1] < 4 && r16[2] < 4, "R16's G/B must read 0, got {r16:?}");
        assert!(near(r16[3], 255), "R16's A must read 1.0, got {r16:?}");
        // RG16 → (r, g, 0, 1).
        let rg16 = sample(T::R16G16_UNORM, &[0xffff, 0x4000]);
        assert!(near(rg16[0], 255) && near(rg16[1], 64), "RG16 channels, got {rg16:?}");
        assert!(rg16[2] < 4 && near(rg16[3], 255), "RG16's B/A, got {rg16:?}");
        // RGBA16 — the format Cogl names RGBA_16161616, and the one that aborted the suite.
        let rgba16 = sample(T::R16G16B16A16_UNORM, &[0xffff, 0x8000, 0x4000, 0xffff]);
        assert!(
            near(rgba16[0], 255) && near(rgba16[1], 128) && near(rgba16[2], 64) && near(rgba16[3], 255),
            "RGBA16 must sample (1.0, 0.5, 0.25, 1.0) → (255,128,64,255), got {rgba16:?} — a wrong \
             bytes-per-pixel would slide the channels"
        );
        eprintln!("forwarded_norm16_textures_sample_on_gpu: OK (r16={r16:?} rg16={rg16:?} rgba16={rgba16:?})");
    }

    /// **ABI 0.21 GAP 4 — depth survives a guest render-pass BOUNDARY.** Two separate whole-pass
    /// submits into the same guest target, exactly the shape Cogl produces: it flushes its journal per
    /// state batch, so every depth-state change opens a new render pass and a depth-tested draw never
    /// shares a pass with the draw it must occlude.
    ///
    ///   * submit 1 — depth test+write, `load: false` ⇒ the pass CLEARS depth, then draws a NEAR red
    ///     triangle (z = 0.3) and writes its depth.
    ///   * submit 2 — the same state but `load: true`, colour preloaded from submit 1's output, drawing
    ///     a FAR green triangle (z = 0.7) over the same pixels.
    ///
    /// With depth residency the far triangle FAILS the `LESS` test and the centre stays RED. The
    /// control re-runs submit 2 with `load: false` — the pre-0.21 behaviour, where the pass cleared
    /// depth first — and the centre comes out GREEN, which is precisely the `depth-test` failure. Note
    /// this is NOT ABI 0.18 residency: both submits are whole passes (`first_in_pass && last_in_pass`),
    /// so the colour is re-seeded from guest RAM each time and only the DEPTH image persists.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_depth_survives_a_pass_boundary_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> };\n\
             @vertex fn main(@location(0) p: vec3<f32>, @location(1) c: vec3<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 1.0), c);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(MESH_FS, naga::ShaderStage::Fragment);
        use infinigpu_abi::wire::vk_vformat as V;
        // stride = 6 f32 = 24 B: pos(vec3)@0, color(vec3)@12.
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32B32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 12, per_instance: false },
        ];
        let tri = |z: f32, c: [f32; 3]| -> Vec<u8> {
            [
                [-0.7f32, 0.6, z, c[0], c[1], c[2]],
                [0.7, 0.6, z, c[0], c[1], c[2]],
                [0.0, -0.7, z, c[0], c[1], c[2]],
            ]
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect()
        };
        let near_red = tri(0.3, [1.0, 0.0, 0.0]);
        let far_green = tri(0.7, [0.0, 1.0, 0.0]);
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (64u32, 64u32);

        // One whole-pass submit into `target`, returning the frame it wrote back.
        let pass = |verts: &[u8], depth_load: bool, load: PassLoad<'_>, target: u64| -> Vec<u8> {
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: verts,
                    vertex_stride: 24,
                    attrs: &attrs,
                    index_data: &[],
                    index_u32: false,
                    draws: &draws,
                    depth: Some(DepthState {
                        test: true,
                        write: true,
                        compare: infinigpu_abi::wire::depth_compare::LESS,
                        load: depth_load,
                    }),
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            let mut out = Vec::new();
            gpu.render_forwarded_present(
                w, h, [0.0, 0.0, 0.0, 1.0], load, /*color_tag*/ 0, /*samples*/ 1, target,
                /*write_back*/ true, &draw,
                |px| { out.extend_from_slice(px); true },
            )
            .expect("depth-residency render");
            out
        };
        let centre = |f: &[u8]| {
            let o = ((h / 2 * w) + w / 2) as usize * 4;
            (f[o], f[o + 1], f[o + 2])
        };

        // Each scenario gets its OWN guest target, so the two runs cannot share a depth image — which
        // is exactly the resource whose persistence is under test.
        for (depth_load, target, want, why) in [
            (
                true,
                0x21_0000u64,
                (255u8, 0u8, 0u8),
                "depth LOADed across the pass boundary ⇒ the near red triangle still occludes",
            ),
            (
                false,
                0x21_1000u64,
                (0u8, 255u8, 0u8),
                "depth CLEARED at the second pass (pre-0.21) ⇒ the far green triangle wins",
            ),
        ] {
            // Pass 1 always clears depth and writes the near red triangle.
            let first = pass(&near_red, /*depth_load*/ false, PassLoad::Clear, target);
            assert_eq!(centre(&first), (255, 0, 0), "pass 1 must render the near red triangle");
            // Pass 2 draws the far green triangle over pass 1's colour. Only the DEPTH treatment varies.
            let second = pass(&far_green, depth_load, PassLoad::Preload(&first), target);
            let got = centre(&second);
            assert_eq!(got, want, "{why} — got {got:?}");
        }
        eprintln!(
            "forwarded_depth_survives_a_pass_boundary_on_gpu: OK \
             (LOAD ⇒ red survives, CLEAR ⇒ green wins — the pre-0.21 depth-test failure)"
        );
    }



    /// **ABI 0.22 — the per-draw depth RANGE reaches the GPU and decides the depth test.** This is
    /// Cogl's `depth-test` range case reduced to its mechanism: the range remaps NDC z into the depth
    /// buffer (`z_window = min + z_ndc * (max - min)`), so it can make the nearer-by-z primitive the
    /// FARTHER one in the buffer — which is the whole reason dropping it changed which fragments won.
    ///
    /// Two draws in ONE submit, same depth state (`LESS` + write), differing only in depth range:
    ///   * red   at `z_ndc = 0.25`, range `[0.5, 1.0]` → stores `0.625`
    ///   * green at `z_ndc = 0.75`, range `[0.0, 0.5]` → stores `0.375`
    ///
    /// With the ranges honoured green's `0.375 < 0.625` passes and **green wins**. With them dropped
    /// (the pre-0.22 hardcoded `0.0..1.0`) the stored values are the raw `0.25` and `0.75`, green's
    /// `0.75 < 0.25` fails, and **red wins**. The two outcomes are opposite colours, so this cannot pass
    /// by accident — and because both draws live in one submit it also pins the field as PER-DRAW,
    /// which is why it rides in `DrawCmdWire` rather than the tail.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_per_draw_depth_range_decides_the_depth_test_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        // vec3 position so each triangle carries its own NDC depth (Vulkan NDC z is already [0,1]).
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> };\n\
             @vertex fn main(@location(0) p: vec3<f32>, @location(1) c: vec3<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 1.0), c);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(MESH_FS, naga::ShaderStage::Fragment);
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32B32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 12, per_instance: false },
        ];
        // Two overlapping full-ish triangles: red at z=0.25, green at z=0.75.
        let tri = |z: f32, c: [f32; 3]| {
            [
                [-0.8f32, 0.7, z, c[0], c[1], c[2]],
                [0.8, 0.7, z, c[0], c[1], c[2]],
                [0.0, -0.8, z, c[0], c[1], c[2]],
            ]
        };
        let mut vv = Vec::new();
        vv.extend_from_slice(&tri(0.25, [1.0, 0.0, 0.0])); // 0..2 red,  nearer by raw z
        vv.extend_from_slice(&tri(0.75, [0.0, 1.0, 0.0])); // 3..5 green, farther by raw z
        let verts: Vec<u8> = vv.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let (w, h) = (64u32, 64u32);

        let centre = |ranges: Option<([f32; 2], [f32; 2])>| -> [u8; 4] {
            let (r0, r1) = match ranges {
                Some((a, b)) => (Some(a), Some(b)),
                None => (None, None),
            };
            let draws = [
                DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: r0, first_instance: 0 },
                DrawCmd { count: 3, instance_count: 1, first: 3, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: r1, first_instance: 0 },
            ];
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 24,
                    attrs: &attrs,
                    index_data: &[],
                    index_u32: false,
                    draws: &draws,
                    depth: Some(DepthState {
                        test: true,
                        write: true,
                        compare: infinigpu_abi::wire::depth_compare::LESS,
                        load: false,
                    }),
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            gpu.render_forwarded(w, h, [0.0, 0.0, 0.0, 1.0], &draw)
                .expect("depth-range render")
                .pixel(w / 2, h / 2)
        };

        // The pre-0.22 behaviour, rendered on purpose: no range ⇒ both draws use 0.0..1.0 ⇒ the
        // nearer-by-raw-z red wins. This is the answer the driver gave for every app that used
        // glDepthRange, and it is what made Cogl's depth-test read #00ff00 for #ff0000.
        let dropped = centre(None);
        assert!(
            dropped[0] > 150 && dropped[0] > dropped[1] + 60,
            "with the range dropped the raw-z-nearer RED must win, got {dropped:?}"
        );
        // Ranges honoured: green's 0.375 beats red's 0.625 under LESS, so the order INVERTS.
        let applied = centre(Some(([0.5, 1.0], [0.0, 0.5])));
        assert!(
            applied[1] > 150 && applied[1] > applied[0] + 60,
            "with per-draw depth ranges applied GREEN must win (0.375 < 0.625), got {applied:?} — \
             the range was dropped, or both draws got the same one"
        );
        // An EXPLICIT default range must behave exactly like absence — the marker distinguishes them
        // on the wire, but they describe the same viewport, so the pixels must agree.
        let explicit_default = centre(Some(([0.0, 1.0], [0.0, 1.0])));
        assert_eq!(
            explicit_default, dropped,
            "an explicit (0.0, 1.0) must render identically to no range at all"
        );
        eprintln!(
            "forwarded_per_draw_depth_range_decides_the_depth_test_on_gpu: OK \
             (dropped={dropped:?} applied={applied:?})"
        );
    }

    /// **ABI 0.23 — per-INSTANCE vertex attributes and `firstInstance` reach the GPU.** Three
    /// assertions, each of which fails if a field is decoded but not HONOURED — the trap this pattern
    /// exists for, since decoding a wire field and applying it are separate edits with no compiler
    /// pressure linking them.
    ///
    /// The scene: one 3-vertex triangle in the PER-VERTEX stream (local corners around the origin) and
    /// four records in the PER-INSTANCE stream, each a `(centre, colour)` that parks the triangle in
    /// one screen quadrant in its own colour — red top-left, green top-right, blue bottom-left, yellow
    /// bottom-right.
    ///
    ///   1. **`firstInstance` selects the instance.** Two renders that differ in NOTHING but
    ///      `DrawCmd::first_instance` must paint DIFFERENT quadrants. Dropped (the pre-0.23 hardcoded
    ///      `0` in the record path), both renders are byte-identical — which is exactly how GSK's whole
    ///      frame collapsed onto one operation, since `firstInstance` IS its operation selector.
    ///   2. **The rate is per-INSTANCE, not per-vertex.** One `instance_count = 4` draw must paint all
    ///      four quadrants in four different colours. If the attributes were declared
    ///      `VK_VERTEX_INPUT_RATE_VERTEX` — what the host did for every binding before 0.23 — the three
    ///      vertices of every instance would take instance elements 0/1/2, producing ONE stretched
    ///      tri-colour triangle drawn four times over and leaving the fourth quadrant empty.
    ///   3. **The instanced result is CORRECT, not merely different.** It must match the same
    ///      primitives drawn as a flattened 12-vertex non-instanced list. (That equivalence is a
    ///      reference for THIS shader only — flattening is not a general fix, because a shader that
    ///      derives geometry from `gl_VertexIndex` sees one continuous index range across the flattened
    ///      draw and the same range restarted per instance in a real one. GSK does exactly that.)
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_per_instance_attributes_and_first_instance_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        // location 0 is per-VERTEX (the triangle's local corners); locations 1 and 2 are per-INSTANCE.
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> };\n\
             @vertex fn main(@location(0) corner: vec2<f32>, @location(1) centre: vec2<f32>,\n\
                             @location(2) col: vec3<f32>) -> VOut {\n\
               return VOut(vec4<f32>(corner + centre, 0.0, 1.0), col);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(MESH_FS, naga::ShaderStage::Fragment);
        use infinigpu_abi::wire::vk_vformat as V;
        let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };

        // Per-vertex stream: one triangle, stride 8 (vec2), comfortably covering its quadrant centre.
        const CORNERS: [[f32; 2]; 3] = [[-0.35, -0.35], [0.35, -0.35], [0.0, 0.35]];
        let vertex_data = f32s(&CORNERS.concat());
        // Per-instance stream: 4 × (vec2 centre @0, vec3 colour @8) = stride 20.
        const QUADRANTS: [([f32; 2], [f32; 3]); 4] = [
            ([-0.5, -0.5], [1.0, 0.0, 0.0]), // instance 0 — red
            ([0.5, -0.5], [0.0, 1.0, 0.0]),  // instance 1 — green
            ([-0.5, 0.5], [0.0, 0.0, 1.0]),  // instance 2 — blue
            ([0.5, 0.5], [1.0, 1.0, 0.0]),   // instance 3 — yellow
        ];
        let instance_data: Vec<u8> = QUADRANTS
            .iter()
            .flat_map(|(c, col)| f32s(c).into_iter().chain(f32s(col)))
            .collect();
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 0, per_instance: true },
            VertexAttr { location: 2, format: V::R32G32B32_SFLOAT, offset: 8, per_instance: true },
        ];
        let (w, h) = (64u32, 64u32);
        // NDC (x, y) → the pixel at that quadrant's centre. The host Y-FLIPS NDC (a pre-existing
        // property of this replay path, also relied on by `forwarded_ubo_and_ssbo_*`), so +y is UP in
        // pixel space here. Which way it flips does not matter to what this test proves — every
        // quadrant is checked, and a flip would only permute which colour lands where — but the
        // mapping has to agree with reality or the assertions sample the background.
        let at = |ndc: [f32; 2]| -> (u32, u32) {
            (
                ((ndc[0] + 1.0) * 0.5 * w as f32) as u32,
                ((1.0 - ndc[1]) * 0.5 * h as f32) as u32,
            )
        };

        let render = |draws: &[DrawCmd]| -> Frame {
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &vertex_data,
                    vertex_stride: 8,
                    instance_data: &instance_data,
                    instance_stride: 20,
                    attrs: &attrs,
                    index_data: &[],
                    index_u32: false,
                    draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                }),
            };
            gpu.render_forwarded(w, h, [0.0, 0.0, 0.0, 1.0], &draw).expect("instanced render")
        };
        let one = |first_instance: u32| -> Frame {
            render(&[DrawCmd {
                count: 3,
                instance_count: 1,
                first: 0,
                vertex_offset: 0,
                viewport: [0.0; 4],
                scissor: [0; 4],
                depth_range: None,
                first_instance,
            }])
        };

        // ── 1. firstInstance selects WHICH instance is drawn ───────────────────────────────────────
        let f0 = one(0);
        let f3 = one(3);
        let (x0, y0) = at(QUADRANTS[0].0);
        let (x3, y3) = at(QUADRANTS[3].0);
        let p0_in_f0 = f0.pixel(x0, y0);
        let p3_in_f3 = f3.pixel(x3, y3);
        assert!(
            p0_in_f0[0] > 150 && p0_in_f0[1] < 80 && p0_in_f0[2] < 80,
            "firstInstance=0 must draw instance 0 (RED) in its own quadrant, got {p0_in_f0:?}"
        );
        assert!(
            p3_in_f3[0] > 150 && p3_in_f3[1] > 150 && p3_in_f3[2] < 80,
            "firstInstance=3 must draw instance 3 (YELLOW) in its own quadrant, got {p3_in_f3:?} — \
             the field was decoded but not passed to vkCmdDraw"
        );
        // …and each render must leave the OTHER instance's quadrant untouched. Two renders identical
        // in every other byte producing different pixels is what a dropped firstInstance cannot do.
        assert_ne!(
            f0.pixel(x3, y3),
            p3_in_f3,
            "firstInstance had no effect: both renders painted the same quadrant"
        );
        assert_eq!(
            f0.pixel(x3, y3),
            [0, 0, 0, 255],
            "firstInstance=0 must NOT paint instance 3's quadrant, got {:?}",
            f0.pixel(x3, y3)
        );
        assert_eq!(
            f3.pixel(x0, y0),
            [0, 0, 0, 255],
            "firstInstance=3 must NOT paint instance 0's quadrant, got {:?}",
            f3.pixel(x0, y0)
        );

        // ── 2. the RATE is per-instance: 4 instances ⇒ 4 quadrants, 4 colours ──────────────────────
        let all = render(&[DrawCmd {
            count: 3,
            instance_count: 4,
            first: 0,
            vertex_offset: 0,
            viewport: [0.0; 4],
            scissor: [0; 4],
            depth_range: None,
            first_instance: 0,
        }]);
        let expect = |col: [f32; 3]| -> [u8; 3] { [col[0] as u8 * 255, col[1] as u8 * 255, col[2] as u8 * 255] };
        for (i, (centre, col)) in QUADRANTS.iter().enumerate() {
            let (px, py) = at(*centre);
            let got = all.pixel(px, py);
            let want = expect(*col);
            for c in 0..3 {
                let (g, e) = (got[c] as i32, want[c] as i32);
                assert!(
                    (g - e).abs() < 80,
                    "instance {i} must paint its quadrant {want:?}, got {got:?} — a per-instance \
                     attribute read at VERTEX rate would smear instances 0..2 into one triangle and \
                     leave instance 3 unpainted"
                );
            }
        }

        // ── 3. the instanced result equals the same primitives drawn flattened ─────────────────────
        // Reference only (see the doc comment): 12 real vertices, one non-instanced draw. This shader
        // reads no gl_VertexIndex, so for a TRIANGLE_LIST the two are primitive-equivalent — which
        // makes it a clean "is the instanced path CORRECT" check without asserting exact pixels.
        let flat_verts: Vec<u8> = QUADRANTS
            .iter()
            .flat_map(|(c, col)| {
                CORNERS.iter().flat_map(move |k| {
                    f32s(k).into_iter().chain(f32s(c)).chain(f32s(col))
                })
            })
            .collect();
        let flat_attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
            VertexAttr { location: 2, format: V::R32G32B32_SFLOAT, offset: 16, per_instance: false },
        ];
        let flat_draws = [DrawCmd {
            count: 12,
            instance_count: 1,
            first: 0,
            vertex_offset: 0,
            viewport: [0.0; 4],
            scissor: [0; 4],
            depth_range: None,
            first_instance: 0,
        }];
        let flat = {
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &flat_verts,
                    vertex_stride: 28,
                    instance_data: &[],
                    instance_stride: 0,
                    attrs: &flat_attrs,
                    index_data: &[],
                    index_u32: false,
                    draws: &flat_draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                }),
            };
            gpu.render_forwarded(w, h, [0.0, 0.0, 0.0, 1.0], &draw).expect("flattened render")
        };
        for (centre, _) in QUADRANTS.iter() {
            let (px, py) = at(*centre);
            assert_eq!(
                all.pixel(px, py),
                flat.pixel(px, py),
                "the instanced draw must reproduce the flattened one at ({px},{py})"
            );
        }
        // And the single-instance render is NOT the four-instance one — the instance COUNT reaches the
        // GPU too, so nothing here can be satisfied by drawing everything every time.
        assert_ne!(f0.pixel(x3, y3), all.pixel(x3, y3));
        eprintln!(
            "forwarded_per_instance_attributes_and_first_instance_on_gpu: OK \
             (first0={p0_in_f0:?} first3={p3_in_f3:?})"
        );
    }


    /// Fix F: the fast content hash is deterministic, length-sensitive, one-bit sensitive, and
    /// handles every tail length (0..32) without panicking on `chunks_exact` remainders. A stable hash
    /// is what makes a cache HIT happen; sensitivity is what stops two distinct resources aliasing.
    #[test]
    fn content_hash_is_deterministic_and_sensitive() {
        // Deterministic across calls, for every length spanning the 32-byte block + word + byte tails.
        for len in [0usize, 1, 7, 8, 31, 32, 33, 63, 64, 100, 1000] {
            let v: Vec<u8> = (0..len).map(|i| (i * 7 + 3) as u8).collect();
            assert_eq!(content_hash(&v), content_hash(&v), "hash must be deterministic (len {len})");
        }
        // A one-bit flip anywhere must change the hash (spot-check a few positions per length).
        for len in [1usize, 8, 9, 32, 33, 65] {
            let base: Vec<u8> = (0..len).map(|i| i as u8).collect();
            let h0 = content_hash(&base);
            for pos in [0, len / 2, len - 1] {
                let mut m = base.clone();
                m[pos] ^= 1;
                assert_ne!(content_hash(&m), h0, "one-bit flip at {pos}/{len} must change the hash");
            }
        }
        // Length is folded in: a prefix must not collide with the longer buffer.
        assert_ne!(content_hash(b"abc"), content_hash(b"abcd"));
        assert_ne!(content_hash(b""), content_hash(b"\0"));
    }

    /// The submit-scoped [`HashMemo`] must be an EXACT stand-in for [`content_hash`], never an
    /// approximation of it: the cache keys it feeds decide which pixels get sampled, so a memoized
    /// key that differs from the walked one by a single bit would either miss forever (slow) or —
    /// far worse — collide onto another resource. Asserts the memoized and unmemoized `tex_key` /
    /// `geom_key` are equal for the same bytes, that a hit is served without re-walking (the whole
    /// point), and that two DIFFERENT buffers at different addresses still get different hashes.
    #[test]
    fn hash_memo_returns_exactly_the_walked_hash() {
        let mut memo = HashMemo::default();
        let a: Vec<u8> = (0..4096u32).map(|i| (i * 31 + 7) as u8).collect();
        let b: Vec<u8> = (0..4096u32).map(|i| (i * 17 + 3) as u8).collect();
        assert_eq!(memo.hash(&a), content_hash(&a), "first (walking) call must equal content_hash");
        assert_eq!(memo.hash(&a), content_hash(&a), "memo hit must equal content_hash too");
        assert_eq!(memo.hits, 1, "the second call must be served from the memo, not re-walked");
        assert_eq!(memo.walked_bytes, a.len() as u64, "only the first call may walk the bytes");
        assert_ne!(memo.hash(&b), memo.hash(&a), "distinct buffers must not share a memo entry");

        // Whole-key equivalence, which is what the cache actually looks up.
        let t = Texture {
            width: 32,
            height: 32,
            rgba: &a,
            format: vk::Format::R8G8B8A8_UNORM,
            sampler: SamplerCfg { linear: true, repeat: true, ..SamplerCfg::default() },
            desc_id: Some((2, 128)),
            swizzle: vk::ComponentMapping::default(),
            row_pitch: 0,
            ident: None,
        };
        let mut m2 = HashMemo::default();
        assert_eq!(tex_key_from(m2.hash(t.rgba), &t), tex_key(&t), "memoized tex_key must be identical");
        let g = Geometry {
            vertex_data: &a,
            vertex_stride: 20,
            attrs: &[],
            index_data: &b,
            index_u32: false,
            draws: &[],
            depth: None,
            push_constants: &[],
            textures: &[],
            tex_binding: 0,
            uniforms: &[],
            storage: None,
            raster_flags: 0,
            polygon_mode: 0,
            input_flags: 0,
            color_write_mask: 0xf,
            clear_rect: None,
            blend_constants: [0.0; 4],
            instance_data: &[],
            instance_stride: 0,
        };
        let mut m3 = HashMemo::default();
        assert_eq!(
            geom_key_from(m3.hash(g.vertex_data), m3.hash(g.index_data), m3.hash(g.instance_data), &g),
            geom_key(&g),
            "memoized geom_key must be identical"
        );
    }

    /// Fix F: the resource cache reuses a texture + mesh across frames WITHOUT changing the pixels.
    /// Renders the same textured, indexed quad twice on ONE `HostGpu` and asserts (a) the two frames
    /// are byte-identical — the cache-hit path samples the same resident image and binds the same
    /// resident vertex/index buffers, so the output must match the miss frame exactly — and (b) the
    /// second frame was a genuine HIT for BOTH the texture and the mesh (one upload, then reuse). A
    /// third frame with different texel bytes must MISS the texture (proving the content key
    /// discriminates) while the identical mesh still hits. This is the perf win's correctness gate: on
    /// a real game the per-frame image/staging/mesh alloc + CPU upload collapses to a descriptor write.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn resource_cache_reuses_texture_and_mesh_identically() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        assert!(gpu.resource_cache_enabled, "cache must default on for this test");
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@group(0) @binding(0) var tex: texture_2d<f32>;\n\
             @group(0) @binding(1) var samp: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(tex, samp, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        let quad: [[f32; 4]; 4] = [
            [-1.0, -1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];
        // Render a textured, indexed-quad frame over `px` (all other geometry identical across calls).
        // Renders inline so the transient `textures`/`draw` outlive the call and the returned `Frame`
        // owns its pixels.
        let render = |px: &[u8]| -> Frame {
            let textures = [Texture {
                width: 2,
                height: 2,
                rgba: px,
                format: vk::Format::R8G8B8A8_UNORM,
                sampler: SamplerCfg { linear: false, repeat: false, ..Default::default() },
                desc_id: None,
                swizzle: vk::ComponentMapping::default(),
                row_pitch: 0,
                ident: None,
            }];
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 16,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &textures,
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            gpu.render_forwarded(w, h, bg, &draw).expect("textured render")
        };
        let tex_px: [u8; 16] = [
            255, 0, 0, 255, 0, 255, 0, 255, // red, green
            0, 0, 255, 255, 255, 255, 255, 255, // blue, white
        ];
        let f1 = render(&tex_px);
        let f2 = render(&tex_px);
        assert_eq!(f1.rgba, f2.rgba, "a cache-hit frame must be byte-identical to the miss frame");
        {
            let t = gpu.tex_cache.lock().unwrap();
            assert_eq!((t.hits, t.misses), (1, 1), "2nd identical texture render must HIT once");
        }
        {
            let g = gpu.geom_cache.lock().unwrap();
            assert_eq!((g.hits, g.misses), (1, 1), "2nd identical mesh render must HIT once");
        }
        // Different texel bytes ⇒ a texture MISS (the mesh is unchanged ⇒ still a HIT).
        let other_px: [u8; 16] = [
            0, 255, 0, 255, 255, 0, 0, 255, // green, red
            255, 255, 255, 255, 0, 0, 255, 255, // white, blue
        ];
        let f3 = render(&other_px);
        assert_ne!(f1.rgba, f3.rgba, "different texels must produce a different frame (key discriminates)");
        {
            let t = gpu.tex_cache.lock().unwrap();
            assert_eq!((t.hits, t.misses), (1, 2), "a different texture must MISS");
        }
        {
            let g = gpu.geom_cache.lock().unwrap();
            assert_eq!((g.hits, g.misses), (2, 1), "the identical mesh must HIT again");
        }
        eprintln!("resource_cache_reuses_texture_and_mesh_identically: OK");
    }

    /// **A PADDED texture renders identically with the resource cache ON and OFF.**
    ///
    /// `INFINIGPU_RESOURCE_CACHE=0` is a shipped A/B switch, so the per-frame upload path behind it is
    /// production code — and it had silently diverged: the cached path was taught the ABI 0.27 padded
    /// row stride and the legacy one was not, so it sized the expected pixel count as if the texture
    /// were packed and REJECTED every real client window ("bad texture 300x300 ... 384000 bytes"),
    /// failing the whole submit. Relaxing only the length check would have been worse — the copy
    /// carried no `bufferRowLength`, so it would have read each row at the wrong stride and sheared
    /// the image diagonally.
    ///
    /// A padded texture is the case that discriminates: the two paths must produce the same pixels,
    /// and the padding bytes must not appear in either.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn padded_texture_uploads_identically_with_the_cache_off() {
        let mut gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@group(0) @binding(0) var tex: texture_2d<f32>;\n\
             @group(0) @binding(1) var samp: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(tex, samp, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        let quad: [[f32; 4]; 4] = [
            [-1.0, -1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (64u32, 64u32);

        // A 2x2 texture whose rows are padded to 4 texels — the shape of every accelerated client
        // window buffer. The padding is MAGENTA, a colour that appears nowhere in the real texels, so
        // a stride mistake does not merely shift pixels, it paints an unmistakable colour.
        const PAD_TEXELS: u32 = 4;
        let mut tex_px = Vec::new();
        for row in [[255u8, 0, 0, 255, 0, 255, 0, 255], [0, 0, 255, 255, 255, 255, 255, 255]] {
            tex_px.extend_from_slice(&row);
            tex_px.extend_from_slice(&[255, 0, 255, 255, 255, 0, 255, 255]); // padding
        }
        assert_eq!(tex_px.len(), (PAD_TEXELS * 2 * 4) as usize, "2 rows at the padded stride");

        let render = |gpu: &HostGpu| -> Frame {
            let textures = [Texture {
                width: 2,
                height: 2,
                rgba: &tex_px,
                format: vk::Format::R8G8B8A8_UNORM,
                sampler: SamplerCfg { linear: false, repeat: false, ..Default::default() },
                desc_id: None,
                swizzle: vk::ComponentMapping::default(),
                row_pitch: PAD_TEXELS * 4,
                ident: None,
            }];
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 16,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &textures,
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            gpu.render_forwarded(w, h, [0.0, 0.0, 0.0, 1.0], &draw).expect("padded texture render")
        };

        assert!(gpu.resource_cache_enabled, "the cache defaults on; this test needs both paths");
        let cached = render(&gpu);
        // The A/B switch, flipped directly rather than through the environment: the env var is read
        // once at open, and a test that mutated it would decide the outcome of every other test in the
        // process.
        gpu.resource_cache_enabled = false;
        let legacy = render(&gpu);

        assert_eq!(
            cached.rgba, legacy.rgba,
            "the per-frame upload path must produce the same pixels as the cached one — it used to \
             reject a padded texture outright, and reads it at the guest's stride now"
        );
        let px = |f: &Frame, x: u32, y: u32| {
            let o = ((y * w + x) * 4) as usize;
            (f.rgba[o], f.rgba[o + 1], f.rgba[o + 2])
        };
        // Each quadrant samples one of the four real texels, and the magenta padding lies outside the
        // 2x2 image so nothing may sample it. The four quadrants are compared as a SET rather than
        // pinned to fixed corners: which corner holds which texel is the sampler's V orientation, a
        // convention this test does not own — while "all four texels appear exactly once, and no
        // magenta appears at all" is precisely what a wrong row stride breaks (it duplicates a row,
        // drops one, or pulls the padding in).
        const MAGENTA: (u8, u8, u8) = (255, 0, 255);
        for (name, f) in [("cached", &cached), ("legacy", &legacy)] {
            let mut corners =
                vec![px(f, 16, 16), px(f, 48, 16), px(f, 16, 48), px(f, 48, 48)];
            corners.sort_unstable();
            let mut want =
                vec![(255u8, 0u8, 0u8), (0, 255, 0), (0, 0, 255), (255, 255, 255)];
            want.sort_unstable();
            assert_eq!(corners, want, "{name}: each real texel must appear in exactly one quadrant");
            assert!(
                !f.rgba.chunks_exact(4).any(|p| (p[0], p[1], p[2]) == MAGENTA),
                "{name}: the row padding must never be sampled — a wrong stride pulls it in"
            );
        }
        eprintln!("padded_texture_uploads_identically_with_the_cache_off: OK");
    }

    /// The zero-copy upload path, exercised on purpose — because it is designed to DEGRADE SILENTLY.
    ///
    /// `import_texture_src` refuses and falls back to the staging copy on a misaligned pointer, an
    /// unsupported format offset, a missing extension, or a driver that will not take the pages. That
    /// is the right behaviour and it is also why every other test in this file misses this path
    /// entirely: their pixels live in ordinary `Vec`s at arbitrary addresses, so they take the
    /// fallback and pass whether or not the import works at all. A production-only code path with no
    /// test is exactly the shape of defect this stack has been bitten by.
    ///
    /// So: page-aligned pixels, an identity, and both halves asserted — the counter says the import
    /// really engaged, and the frame says it sampled the right texels. Then the pixels are changed in
    /// place, as a guest redrawing its window would, and the refresh must track them without the host
    /// ever copying a byte.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn zero_copy_upload_reads_the_guest_pages_directly() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        if gpu.ext_mem_host.is_none() || gpu.host_ptr_align == 0 {
            eprintln!("skipping: no VK_EXT_external_memory_host on this device");
            return;
        }
        // Page-aligned pixels standing in for a guest blob's pages. `import_texture_src` rounds the
        // pointer down to `host_ptr_align`, so aligning to it is what makes the offset 0 and the
        // import legal — the same thing a real guest allocation gives us for free.
        let align = gpu.host_ptr_align as usize;
        let layout = std::alloc::Layout::from_size_align(align.max(16), align).expect("layout");
        let px = unsafe { std::alloc::alloc(layout) };
        assert!(!px.is_null(), "aligned alloc");
        let write = |rgba: [u8; 16]| unsafe { std::ptr::copy_nonoverlapping(rgba.as_ptr(), px, 16) };
        let pixels = unsafe { std::slice::from_raw_parts(px as *const u8, 16) };

        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@group(0) @binding(0) var tex: texture_2d<f32>;\n\
             @group(0) @binding(1) var samp: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(tex, samp, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        let quad: [[f32; 4]; 4] = [
            [-1.0, -1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (64u32, 64u32);
        let render = || -> Frame {
            let textures = [Texture {
                width: 2,
                height: 2,
                rgba: pixels,
                format: vk::Format::R8G8B8A8_UNORM,
                sampler: SamplerCfg { linear: false, repeat: false, ..Default::default() },
                desc_id: None,
                swizzle: vk::ComponentMapping::default(),
                row_pitch: 0,
                ident: Some(0x9111_D0E5_10AD_1234),
            }];
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 16,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &textures,
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            gpu.render_forwarded(w, h, [0.0, 0.0, 0.0, 1.0], &draw).expect("textured render")
        };

        write([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]);
        let f1 = render();
        let (_, misses, _, _, zc) = gpu.tex_cache_stats();
        assert_eq!(
            (misses, zc),
            (1, 1),
            "the first upload must have READ THE PAGES DIRECTLY — a fallback here means the whole \
             path is dead in production and every other test would still pass"
        );

        // The guest redraws its window: same pages, new pixels.
        write([0, 255, 0, 255, 255, 0, 0, 255, 255, 255, 255, 255, 0, 0, 255, 255]);
        let f2 = render();
        let (_, misses, refreshes, volatile, zc) = gpu.tex_cache_stats();
        assert_eq!(
            (misses, refreshes, volatile, zc),
            (1, 1, 0, 2),
            "a refresh must also read the pages directly, and must not allocate a second image"
        );
        assert_ne!(f1.rgba, f2.rgba, "the refreshed image must hold the new texels");

        unsafe { std::alloc::dealloc(px, layout) };
        eprintln!("zero_copy_upload_reads_the_guest_pages_directly: OK");
    }

    /// MEASUREMENT, not a behaviour gate: how fast is the staging copy that every texture upload
    /// and every in-place refresh pays?
    ///
    /// It copies guest pixels into `HOST_VISIBLE | HOST_COHERENT` device memory, which on a discrete
    /// card is usually WRITE-COMBINED memory behind the PCIe BAR — a store rate that can be an order
    /// of magnitude below plain RAM. The live breakdown puts `resolve_frame_textures` at 434 us per
    /// segment, 90 % of all CPU resource cost, and this is the one term in it big enough to explain
    /// that; the alternative explanations (hashing, the upload round trip) are bounded well below it
    /// by their own counters. Prints both rates so the ratio is on the record rather than assumed.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn measure_staging_copy_bandwidth() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        const N: usize = 8 * 1024 * 1024; // one 1080p RGBA frame, near enough
        let src = vec![0xA5u8; N];
        let stage = gpu.new_stage_buf(N).expect("staging buffer");
        let dst = vec![0u8; N].into_boxed_slice();
        let dst_ptr = Box::into_raw(dst) as *mut u8;
        // Warm both destinations so neither is measured cold.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), stage.ptr as *mut u8, N) };
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, N) };
        let bw = |f: &dyn Fn()| {
            let t = Instant::now();
            for _ in 0..8 {
                f();
            }
            let s = t.elapsed().as_secs_f64();
            (N as f64 * 8.0 / s / 1e9, s / 8.0 * 1e6)
        };
        let (gpu_gbs, gpu_us) =
            bw(&|| unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), stage.ptr as *mut u8, N) });
        let (ram_gbs, ram_us) =
            bw(&|| unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, N) });
        unsafe { drop(Box::from_raw(std::slice::from_raw_parts_mut(dst_ptr, N))) };
        unsafe { stage.destroy(&gpu.device) };
        eprintln!(
            "staging copy {N} B: -> device host-visible {gpu_gbs:.2} GB/s ({gpu_us:.0} us/frame) | \
             -> plain RAM {ram_gbs:.2} GB/s ({ram_us:.0} us/frame) | ratio {:.1}x",
            ram_gbs / gpu_gbs
        );
    }

    /// Identity keying: a texture that names its SOURCE BUFFER keeps ONE resident image as its pixels
    /// change, and the image really does change with them.
    ///
    /// This is the counterpart to `resource_cache_reuses_texture_and_mesh_identically`, which pins the
    /// content-addressed behaviour: there, new texels are a MISS — a second image, a second view, a
    /// second sampler, a second entry. That is right for a texture whose bytes ARE its name, and
    /// catastrophic for a compositor window, whose bytes change every frame forever: live, 7940 misses
    /// against 23023 hits, each one ~9 MiB of fresh allocation, and the cache walking into its byte cap
    /// every ~57 of them where a bulk evict takes the genuinely static glyph atlases down with it.
    ///
    /// Four frames, one identity. The two that matter are the last two:
    ///  * frame 3 changes the pixels — the entry count must NOT grow (no new image), `misses` must NOT
    ///    grow (it was not a new texture), `refreshes` must, and **the frame must actually change**.
    ///    That last assert is the whole correctness question: a cache that reused the image but forgot
    ///    to re-upload would still be "fast", and would silently render last frame's desktop forever.
    ///  * frame 4 goes BACK to the original pixels and must reproduce frame 1 byte-for-byte, which is
    ///    what proves the freshness stamp tracks in both directions rather than latching.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn identity_keyed_texture_refreshes_in_place() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        assert!(gpu.resource_cache_enabled, "cache must default on for this test");
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@group(0) @binding(0) var tex: texture_2d<f32>;\n\
             @group(0) @binding(1) var samp: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(tex, samp, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        let quad: [[f32; 4]; 4] = [
            [-1.0, -1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];
        // ONE identity for every frame below, exactly as a compositor window keeps one guest blob while
        // its contents are redrawn. The device derives this from the blob's res_id + resolved address +
        // length; the test only needs it to be the same value each time and different from nothing else.
        const WINDOW: u64 = 0x5741_4C4C_5041_5045;
        let render = |px: &[u8]| -> Frame {
            let textures = [Texture {
                width: 2,
                height: 2,
                rgba: px,
                format: vk::Format::R8G8B8A8_UNORM,
                sampler: SamplerCfg { linear: false, repeat: false, ..Default::default() },
                desc_id: None,
                swizzle: vk::ComponentMapping::default(),
                row_pitch: 0,
                ident: Some(WINDOW),
            }];
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 16,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &textures,
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            gpu.render_forwarded(w, h, bg, &draw).expect("textured render")
        };
        let stats = || {
            let t = gpu.tex_cache.lock().unwrap();
            (t.hits, t.misses, t.refreshes, t.volatile, t.map.len())
        };
        let px_a: [u8; 16] = [
            255, 0, 0, 255, 0, 255, 0, 255, // red, green
            0, 0, 255, 255, 255, 255, 255, 255, // blue, white
        ];
        let px_b: [u8; 16] = [
            0, 255, 0, 255, 255, 0, 0, 255, // green, red
            255, 255, 255, 255, 0, 0, 255, 255, // white, blue
        ];

        let f1 = render(&px_a);
        assert_eq!(stats(), (0, 1, 0, 0, 1), "the first sight of a texture is a MISS and one entry");

        let f2 = render(&px_a);
        assert_eq!(f1.rgba, f2.rgba, "unchanged pixels must render identically");
        assert_eq!(stats(), (1, 1, 0, 0, 1), "unchanged pixels must HIT — no upload at all");

        let f3 = render(&px_b);
        assert_eq!(
            stats(),
            (1, 1, 1, 0, 1),
            "changed pixels must REFRESH the one entry: no new miss, no second image"
        );
        assert_ne!(
            f1.rgba, f3.rgba,
            "the refreshed image must actually hold the new pixels — reusing the image without \
             re-uploading it would render the previous frame forever, and would look like a win"
        );

        let f4 = render(&px_a);
        assert_eq!(stats(), (1, 1, 2, 0, 1), "returning to the old pixels is another REFRESH");
        assert_eq!(
            f1.rgba, f4.rgba,
            "the stamp must track content in both directions, not latch on the newest bytes"
        );
        eprintln!("identity_keyed_texture_refreshes_in_place: OK");
    }

    /// Phase-2c UBO: a `var<uniform>` block reaches the VERTEX stage — the shader offsets each vertex
    /// by the UBO's xy, so a +0.5 NDC x-offset moves the triangle right by ~0.25·w vs a zero offset.
    /// Proves the host builds a UNIFORM_BUFFER descriptor (VERTEX|FRAGMENT), uploads the bytes, and
    /// binds it — the piece a real game needs for per-frame matrices.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_uniform_only_offsets_geometry() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "@group(0) @binding(0) var<uniform> u: vec4<f32>;\n\
             struct VOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) c: vec3<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p + u.xy, 0.0, 1.0), c);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@fragment fn main(@location(0) c: vec3<f32>) -> @location(0) vec4<f32> {\n\
               return vec4<f32>(c, 1.0);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 8, per_instance: false },
        ];
        // A small red triangle (pos vec2 + color vec3), stride 20.
        let tri: [[f32; 5]; 3] =
            [[0.0, -0.3, 1.0, 0.0, 0.0], [-0.3, 0.3, 1.0, 0.0, 0.0], [0.3, 0.3, 1.0, 0.0, 0.0]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let centroid_x = |off: [f32; 4]| -> f32 {
            let ubo: Vec<u8> = off.iter().flat_map(|f| f.to_le_bytes()).collect();
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 20,
                    attrs: &attrs,
                    index_data: &[],
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[UniformBlock { set: None, binding: 0, bytes: &ubo }],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            let frame = gpu.render_forwarded(w, h, bg, &draw).expect("uniform render");
            let (mut sum, mut n) = (0f64, 0f64);
            for (i, p) in frame.rgba.chunks_exact(4).enumerate() {
                if p[0] > 128 {
                    sum += (i as u32 % w) as f64;
                    n += 1.0;
                }
            }
            assert!(n > 50.0, "the triangle should light many pixels ({n})");
            (sum / n) as f32
        };
        let cx0 = centroid_x([0.0, 0.0, 0.0, 0.0]);
        let cx_right = centroid_x([0.5, 0.0, 0.0, 0.0]);
        let shift = cx_right - cx0;
        let expected = 0.25 * w as f32; // +0.5 NDC = a quarter of the width in pixels
        assert!(
            (shift - expected).abs() < w as f32 * 0.06,
            "UBO x-offset must move the triangle right ~{expected}px; got {shift}px \
             (cx0={cx0}, cxR={cx_right}) — the UBO didn't reach the vertex stage"
        );
        eprintln!("forwarded_uniform_only_offsets_geometry: OK (shift={shift}px ~ {expected}px)");
    }

    /// Phase-2c SSBO: a read-only `var<storage>` block reaches the VERTEX stage — the shader offsets each
    /// vertex by the SSBO's xy, so a +0.5 NDC x-offset moves the triangle right by ~0.25·w vs a zero
    /// offset. Proves the host builds a STORAGE_BUFFER descriptor (VERTEX|FRAGMENT), uploads the bytes,
    /// and binds it — the piece a DXVK structured/raw SRV (or a skinning palette) needs.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_storage_only_offsets_geometry() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "@group(0) @binding(0) var<storage, read> s: vec4<f32>;\n\
             struct VOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) c: vec3<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p + s.xy, 0.0, 1.0), c);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@fragment fn main(@location(0) c: vec3<f32>) -> @location(0) vec4<f32> {\n\
               return vec4<f32>(c, 1.0);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 8, per_instance: false },
        ];
        let tri: [[f32; 5]; 3] =
            [[0.0, -0.3, 1.0, 0.0, 0.0], [-0.3, 0.3, 1.0, 0.0, 0.0], [0.3, 0.3, 1.0, 0.0, 0.0]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let centroid_x = |off: [f32; 4]| -> f32 {
            let ssbo: Vec<u8> = off.iter().flat_map(|f| f.to_le_bytes()).collect();
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 20,
                    attrs: &attrs,
                    index_data: &[],
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: Some(StorageBlock { binding: 0, bytes: &ssbo }),
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            let frame = gpu.render_forwarded(w, h, bg, &draw).expect("storage render");
            let (mut sum, mut n) = (0f64, 0f64);
            for (i, p) in frame.rgba.chunks_exact(4).enumerate() {
                if p[0] > 128 {
                    sum += (i as u32 % w) as f64;
                    n += 1.0;
                }
            }
            assert!(n > 50.0, "the triangle should light many pixels ({n})");
            (sum / n) as f32
        };
        let cx0 = centroid_x([0.0, 0.0, 0.0, 0.0]);
        let cx_right = centroid_x([0.5, 0.0, 0.0, 0.0]);
        let shift = cx_right - cx0;
        let expected = 0.25 * w as f32;
        assert!(
            (shift - expected).abs() < w as f32 * 0.06,
            "SSBO x-offset must move the triangle right ~{expected}px; got {shift}px \
             (cx0={cx0}, cxR={cx_right}) — the SSBO didn't reach the vertex stage"
        );
        eprintln!("forwarded_storage_only_offsets_geometry: OK (shift={shift}px ~ {expected}px)");
    }

    /// Phase-2c composition: a UBO **and** an SSBO — two DIFFERENT buffer descriptor types — in ONE set at
    /// distinct bindings. The VS offsets x by the UBO (binding 0) and y by the SSBO (binding 1); asserting
    /// BOTH shifts proves the host's dynamic descriptor-set-0 layout mixes a UNIFORM_BUFFER and a
    /// STORAGE_BUFFER correctly (what a real DXVK draw with both a constant buffer and a structured SRV needs).
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_uniform_and_storage_compose() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "@group(0) @binding(0) var<uniform> u: vec4<f32>;\n\
             @group(0) @binding(1) var<storage, read> s: vec4<f32>;\n\
             struct VOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) c: vec3<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p.x + u.x, p.y + s.y, 0.0, 1.0), c);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@fragment fn main(@location(0) c: vec3<f32>) -> @location(0) vec4<f32> {\n\
               return vec4<f32>(c, 1.0);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 8, per_instance: false },
        ];
        let tri: [[f32; 5]; 3] =
            [[0.0, -0.3, 1.0, 0.0, 0.0], [-0.3, 0.3, 1.0, 0.0, 0.0], [0.3, 0.3, 1.0, 0.0, 0.0]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        // Returns the (x, y) centroid of the lit triangle for a given UBO x-offset + SSBO y-offset.
        let centroid = |ux: f32, sy: f32| -> (f32, f32) {
            let ubo: Vec<u8> = [ux, 0.0, 0.0, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
            let ssbo: Vec<u8> = [0.0, sy, 0.0, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 20,
                    attrs: &attrs,
                    index_data: &[],
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[UniformBlock { set: None, binding: 0, bytes: &ubo }],
                    storage: Some(StorageBlock { binding: 1, bytes: &ssbo }),
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            let frame = gpu.render_forwarded(w, h, bg, &draw).expect("compose render");
            let (mut sx, mut sy2, mut n) = (0f64, 0f64, 0f64);
            for (i, p) in frame.rgba.chunks_exact(4).enumerate() {
                if p[0] > 128 {
                    sx += (i as u32 % w) as f64;
                    sy2 += (i as u32 / w) as f64;
                    n += 1.0;
                }
            }
            assert!(n > 50.0, "the triangle should light many pixels ({n})");
            ((sx / n) as f32, (sy2 / n) as f32)
        };
        let (cx0, cy0) = centroid(0.0, 0.0);
        let (cx_r, cy_v) = centroid(0.5, 0.5); // UBO shifts +x (right); SSBO shifts y (the host y-flips NDC)
        let dx = cx_r - cx0;
        let dy = cy_v - cy0;
        let expected = 0.25 * w as f32;
        // UBO drives x → a definite rightward shift (same convention as the UBO-only test).
        assert!(
            (dx - expected).abs() < w as f32 * 0.06,
            "UBO x-offset must shift the triangle right ~{expected}px; got {dx}px — UBO half of the set failed"
        );
        // SSBO drives y → a shift of the right MAGNITUDE (direction depends on the host's y-flip, which is
        // orthogonal to this test — what matters is the SSBO's bytes reached the vertex stage).
        assert!(
            (dy.abs() - expected).abs() < h as f32 * 0.06,
            "SSBO y-offset must shift the triangle ~{expected}px vertically; got {dy}px — SSBO half of the set failed"
        );
        eprintln!("forwarded_uniform_and_storage_compose: OK (dx={dx}px dy={dy}px ~ {expected}px)");
    }

    /// Phase-2c composition: a UBO **and** a texture in ONE descriptor set at distinct bindings — the
    /// gate for real textured, transformed apps. The VS offsets by a UBO (binding 0); the FS samples a
    /// texture (binding 1) + sampler (binding 2). Asserts BOTH work at once: all four texel colours
    /// appear (texture composed) AND a +0.5 x-offset shifts the textured quad right (UBO reached VERTEX).
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_uniform_and_texture_compose() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "@group(0) @binding(0) var<uniform> u: vec4<f32>;\n\
             struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p + u.xy, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@group(0) @binding(1) var tex: texture_2d<f32>;\n\
             @group(0) @binding(2) var samp: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(tex, samp, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        let quad: [[f32; 4]; 4] =
            [[-1.0, -1.0, 0.0, 0.0], [1.0, -1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0], [-1.0, 1.0, 0.0, 1.0]];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let tex_px: [u8; 16] = [
            255, 0, 0, 255, 0, 255, 0, 255, // red, green
            0, 0, 255, 255, 255, 255, 255, 255, // blue, white
        ];
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let render = |off: [f32; 4]| -> Frame {
            let ubo: Vec<u8> = off.iter().flat_map(|f| f.to_le_bytes()).collect();
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 16,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[Texture {
                        width: 2,
                        height: 2,
                        rgba: &tex_px,
                        format: vk::Format::R8G8B8A8_UNORM,
                        sampler: SamplerCfg { linear: false, repeat: false, ..Default::default() },
                        desc_id: None,
                        swizzle: vk::ComponentMapping::default(),
                        row_pitch: 0,
                        ident: None,
                    }],
                    tex_binding: 1, // image@1, sampler@2 — composes with the UBO@0
                    uniforms: &[UniformBlock { set: None, binding: 0, bytes: &ubo }],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            gpu.render_forwarded(w, h, bg, &draw).expect("composed render")
        };
        let centroid_x = |f: &Frame| -> f32 {
            let (mut sum, mut n) = (0f64, 0f64);
            for (i, p) in f.rgba.chunks_exact(4).enumerate() {
                // Any non-background (textured) pixel.
                if p[0] as u16 + p[1] as u16 + p[2] as u16 > 40 {
                    sum += (i as u32 % w) as f64;
                    n += 1.0;
                }
            }
            (sum / n.max(1.0)) as f32
        };

        let ctrl = render([0.0, 0.0, 0.0, 0.0]);
        // Texture composed with the UBO: all four texel colours appear in the un-offset render.
        let (mut red, mut green, mut blue, mut white) = (0u32, 0u32, 0u32, 0u32);
        for p in ctrl.rgba.chunks_exact(4) {
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            red += (r > 180 && g < 60 && b < 60) as u32;
            green += (g > 180 && r < 60 && b < 60) as u32;
            blue += (b > 180 && r < 60 && g < 60) as u32;
            white += (r > 180 && g > 180 && b > 180) as u32;
        }
        let quad_px = w * h / 4;
        for (name, n) in [("red", red), ("green", green), ("blue", blue), ("white", white)] {
            assert!(
                n > quad_px / 2,
                "texel {name} must fill ~a quadrant ({n}/{quad_px}) — the texture did not compose with the UBO"
            );
        }
        // UBO reached the VERTEX stage while a texture was bound: the textured region shifts right.
        let shifted = render([0.5, 0.0, 0.0, 0.0]);
        let shift = centroid_x(&shifted) - centroid_x(&ctrl);
        assert!(
            shift > w as f32 * 0.10,
            "UBO x-offset must shift the textured quad right; got {shift}px — the UBO didn't reach the \
             vertex stage while a texture was bound in the same set"
        );
        eprintln!(
            "forwarded_uniform_and_texture_compose: OK (shift={shift}px, colours r={red} g={green} b={blue} w={white})"
        );
    }

    /// Phase-2d-A5 cull: `raster_flags` cull mode + front-face actually reach the GPU pipeline. The
    /// SAME triangle is rendered three ways — cull NONE (control), cull BACK with CCW-front, cull BACK
    /// with CW-front. Whatever the triangle's winding, exactly ONE of the two BACK variants treats it
    /// as a back face and culls it (renders empty) while the other renders it like the control. Without
    /// this, solid closed meshes over-draw their hidden back faces. Winding-agnostic by construction.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_back_face_culling_removes_geometry() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "@vertex fn main(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> {\n\
               return vec4<f32>(p, 0.0, 1.0);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::{cull_mode, raster_flags, vk_vformat as V};
        let attrs = [VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false }];
        let tri: [[f32; 2]; 3] = [[0.0, -0.6], [-0.6, 0.6], [0.6, 0.6]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let lit = |rf: u32| -> u32 {
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 8,
                    attrs: &attrs,
                    index_data: &[],
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: rf,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            let frame = gpu.render_forwarded(w, h, bg, &draw).expect("cull render");
            frame.rgba.chunks_exact(4).filter(|p| p[0] > 128).count() as u32
        };
        let ctrl = lit(0); // cull NONE
        let back_ccw = lit(raster_flags::pack(cull_mode::BACK, false, false));
        let back_cw = lit(raster_flags::pack(cull_mode::BACK, true, false));
        assert!(ctrl > 500, "control (cull NONE) must render the triangle ({ctrl} px)");
        // Exactly one BACK variant culls (≈0), the other renders (≈ctrl). front_face selects which.
        let culled = back_ccw.min(back_cw);
        let kept = back_ccw.max(back_cw);
        assert!(culled < ctrl / 20, "one winding must be culled to ~empty (got {culled} px)");
        assert!(kept > ctrl / 2, "the other winding must still render (got {kept} px)");
        eprintln!(
            "forwarded_back_face_culling_removes_geometry: OK (none={ctrl}, back+ccw={back_ccw}, back+cw={back_cw})"
        );
    }

    /// Phase-2d-A5 blend: the `BLEND` `raster_flags` bit enables standard src-alpha-over compositing.
    /// A triangle whose fragment alpha is 0.5 is drawn over a solid red background. Blend OFF ⇒ the
    /// triangle's colour opaquely overwrites red; blend ON ⇒ the covered pixels are a 50/50 composite
    /// of the triangle colour and the red background. Without this, transparent surfaces render opaque.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_alpha_blend_composites_over_background() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "@vertex fn main(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> {\n\
               return vec4<f32>(p, 0.0, 1.0);\n}",
            naga::ShaderStage::Vertex,
        );
        // Fragment: blue at half alpha.
        let fs = compile_wgsl(
            "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 0.0, 1.0, 0.5); }",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::{raster_flags, vk_vformat as V};
        let attrs = [VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false }];
        // A big centred triangle so the centre pixel is definitely covered.
        let tri: [[f32; 2]; 3] = [[0.0, -0.8], [-0.8, 0.8], [0.8, 0.8]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (64u32, 64u32);
        let bg = [1.0, 0.0, 0.0, 1.0]; // red background

        let centre = |rf: u32| -> [u8; 4] {
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 8,
                    attrs: &attrs,
                    index_data: &[],
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: rf,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            let frame = gpu.render_forwarded(w, h, bg, &draw).expect("blend render");
            let idx = ((h / 2) * w + w / 2) as usize * 4;
            [frame.rgba[idx], frame.rgba[idx + 1], frame.rgba[idx + 2], frame.rgba[idx + 3]]
        };
        let opaque = centre(0); // blend off
        let blended = centre(raster_flags::BLEND); // blend on
        // Blend off: opaque blue overwrite (R≈0, B≈255).
        assert!(opaque[0] < 40 && opaque[2] > 200, "blend-off must be opaque blue, got {opaque:?}");
        // Blend on: ~50/50 of blue over red ⇒ roughly (128, 0, 128). Both channels mid-range, and
        // distinctly different from the opaque overwrite.
        assert!(
            blended[0] > 90 && blended[0] < 170 && blended[2] > 90 && blended[2] < 170,
            "blend-on must composite blue over red (~half red, half blue), got {blended:?}"
        );
        assert!(blended[0] > opaque[0] + 60, "blend must retain background red the opaque path drops");
        eprintln!("forwarded_alpha_blend_composites_over_background: OK (opaque={opaque:?}, blended={blended:?})");
    }

    /// ABI 0.15 custom blend equation (roadmap item 10): the guest forwards the FULL blend equation via
    /// `raster_flags` bits 4–30, not just a "blend on" bit. Draw blue (fragment alpha 0.5) over a solid
    /// red background with **additive** blend (src ONE + dst ONE, op ADD): the result must be the SUM
    /// red+blue = magenta (R≈255, B≈255) — which the pre-0.15 hardcoded src-alpha-over path (≈128/128,
    /// alpha-weighted) can NOT produce. Also confirms alpha is ignored by an ONE/ONE equation. Proves
    /// the packed VkBlendFactor/VkBlendOp values survive guest→wire→host `build_pipeline` onto the A5000.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_custom_blend_equation_additive() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "@vertex fn main(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> {\n\
               return vec4<f32>(p, 0.0, 1.0);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 0.0, 1.0, 0.5); }",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::{raster_flags, vk_vformat as V};
        let attrs = [VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false }];
        let tri: [[f32; 2]; 3] = [[0.0, -0.8], [-0.8, 0.8], [0.8, 0.8]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (64u32, 64u32);
        let bg = [1.0, 0.0, 0.0, 1.0]; // red background

        // Additive: src·1 + dst·1, ADD, for both colour and alpha — the packed equation the host must
        // apply verbatim instead of its src-alpha-over default. VkBlendFactor::ONE / VkBlendOp::ADD are
        // stored directly on the wire (matching how the cull field carries VkCullModeFlagBits).
        let additive = raster_flags::BLEND
            | raster_flags::pack_blend(
                vk::BlendFactor::ONE.as_raw() as u32,
                vk::BlendFactor::ONE.as_raw() as u32,
                vk::BlendOp::ADD.as_raw() as u32,
                vk::BlendFactor::ONE.as_raw() as u32,
                vk::BlendFactor::ONE.as_raw() as u32,
                vk::BlendOp::ADD.as_raw() as u32,
            );
        let draw = ForwardedDraw {
            extra_targets: &[],
            vertex_spirv: &vs,
            vertex_entry: c"main",
            fragment_spirv: &fs,
            fragment_entry: c"main",
            vertex_count: 0,
            topology: 0,
            geometry: Some(Geometry {
                vertex_data: &verts,
                vertex_stride: 8,
                attrs: &attrs,
                index_data: &[],
                index_u32: false,
                draws: &draws,
                depth: None,
                push_constants: &[],
                textures: &[],
                tex_binding: 0,
                uniforms: &[],
                storage: None,
                raster_flags: additive,
                polygon_mode: 0,
                input_flags: 0,
                color_write_mask: 0xf,
                clear_rect: None,
                blend_constants: [0.0; 4],
                instance_data: &[],
                instance_stride: 0,
            }),
        };
        let frame = gpu.render_forwarded(w, h, bg, &draw).expect("additive blend render");
        let idx = ((h / 2) * w + w / 2) as usize * 4;
        let out = [frame.rgba[idx], frame.rgba[idx + 1], frame.rgba[idx + 2], frame.rgba[idx + 3]];
        // src(blue) + dst(red) = magenta: R and B both saturate, G stays ~0. The alpha-weighted
        // src-alpha-over default would give R≈128/B≈128 — this asserts the equation was actually applied.
        assert!(
            out[0] > 200 && out[2] > 200 && out[1] < 40,
            "additive blend must SUM red+blue to magenta (R,B≈255), got {out:?} — equation not forwarded?"
        );
        eprintln!("forwarded_custom_blend_equation_additive: OK (magenta={out:?})");
    }

    /// ABI 0.15 depth clamp (roadmap item 11): a triangle emitted ENTIRELY beyond the far plane
    /// (clip-space z=2, w=1 ⇒ fails Vulkan's `0 ≤ z_c ≤ w_c` far test) is clipped away by default, but
    /// with `raster_flags::DEPTH_CLAMP` the host sets `depthClampEnable`, which in core Vulkan disables
    /// near/far *clipping* — so the primitive rasterizes (depth clamped to far) instead of vanishing.
    /// Discriminates cleanly: clamp OFF ⇒ background at centre; clamp ON ⇒ the triangle's colour.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_depth_clamp_keeps_geometry_past_far_plane() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        // Vertex shader forces clip-space z=2.0 with w=1.0 → NDC z=2.0, past the far plane.
        let vs = compile_wgsl(
            "@vertex fn main(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> {\n\
               return vec4<f32>(p, 2.0, 1.0);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::{raster_flags, vk_vformat as V};
        let attrs = [VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false }];
        let tri: [[f32; 2]; 3] = [[0.0, -0.8], [-0.8, 0.8], [0.8, 0.8]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (64u32, 64u32);
        let bg = [1.0, 0.0, 0.0, 1.0]; // red background

        let centre = |rf: u32| -> [u8; 4] {
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 8,
                    attrs: &attrs,
                    index_data: &[],
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: rf,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            let frame = gpu.render_forwarded(w, h, bg, &draw).expect("depth-clamp render");
            let idx = ((h / 2) * w + w / 2) as usize * 4;
            [frame.rgba[idx], frame.rgba[idx + 1], frame.rgba[idx + 2], frame.rgba[idx + 3]]
        };
        let clipped = centre(0); // clamp off ⇒ far-plane clip removes the whole triangle
        let clamped = centre(raster_flags::DEPTH_CLAMP); // clamp on ⇒ triangle survives
        assert!(
            clipped[1] < 40 && clipped[0] > 200,
            "clamp OFF: geometry past far must be clipped away (background red at centre), got {clipped:?}"
        );
        assert!(
            clamped[1] > 200 && clamped[0] < 40,
            "clamp ON: geometry past far must rasterize (green at centre), got {clamped:?}"
        );
        eprintln!("forwarded_depth_clamp_keeps_geometry_past_far_plane: OK (clipped={clipped:?}, clamped={clamped:?})");
    }

    /// ABI 0.15 clamp-to-border sampler (roadmap item 11): a quad whose UVs run OUTSIDE `[0,1]` over a
    /// 1×1 red texture. Default clamp-to-edge returns the (only) red texel everywhere; `CLAMP_TO_BORDER`
    /// with the opaque-white preset returns WHITE for the out-of-range region and red only where the UV
    /// is inside `[0,1]`. Screen corners sample far outside → the discriminator. Before this, the wire
    /// had no way to express border addressing, so `CLAMP_TO_BORDER` silently degraded to clamp-to-edge.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_clamp_to_border_returns_border_colour() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@group(0) @binding(0) var tex: texture_2d<f32>;\n\
             @group(0) @binding(1) var samp: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(tex, samp, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::{sampler_flags, vk_vformat as V};
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        // Fullscreen quad, but UV spans [-1,2] so the centre samples inside [0,1] and the corners far
        // outside — where the border colour (not the edge texel) must show under clamp-to-border.
        let quad: [[f32; 4]; 4] = [
            [-1.0, -1.0, -1.0, -1.0],
            [1.0, -1.0, 2.0, -1.0],
            [1.0, 1.0, 2.0, 2.0],
            [-1.0, 1.0, -1.0, 2.0],
        ];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let red_px: [u8; 4] = [255, 0, 0, 255]; // 1×1 red texture
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (64u32, 64u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let sample = |cfg: SamplerCfg| -> ([u8; 4], [u8; 4]) {
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 16,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[Texture { width: 1, height: 1, rgba: &red_px, format: vk::Format::R8G8B8A8_UNORM, sampler: cfg, desc_id: None, swizzle: vk::ComponentMapping::default(), row_pitch: 0, ident: None }],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            let frame = gpu.render_forwarded(w, h, bg, &draw).expect("border render");
            let px = |x: u32, y: u32| {
                let i = (y * w + x) as usize * 4;
                [frame.rgba[i], frame.rgba[i + 1], frame.rgba[i + 2], frame.rgba[i + 3]]
            };
            (px(1, 1), px(w / 2, h / 2)) // (corner far outside [0,1], centre inside)
        };

        let edge = SamplerCfg { linear: false, repeat: false, ..Default::default() };
        // ABI 0.21: addressing is per axis, and this case clamps to border on BOTH — the corner probe
        // is outside [0,1] in u and v alike, so a V axis left at clamp-to-edge would return the edge
        // texel there and the test would be asserting the wrong thing.
        let border = SamplerCfg {
            linear: false,
            linear_min: None,
            repeat: false,
            clamp_to_border: true,
            border: sampler_flags::BORDER_OPAQUE_WHITE as u8,
            repeat_v: false,
            clamp_to_border_v: true,
        };
        let (edge_corner, _edge_centre) = sample(edge);
        let (border_corner, border_centre) = sample(border);
        // Clamp-to-edge: the lone red texel bleeds everywhere, so the corner is red.
        assert!(
            edge_corner[0] > 200 && edge_corner[1] < 60 && edge_corner[2] < 60,
            "clamp-to-edge corner must be the red edge texel, got {edge_corner:?}"
        );
        // Clamp-to-border: the corner (UV outside [0,1]) is the opaque-white border, the centre stays red.
        assert!(
            border_corner[0] > 200 && border_corner[1] > 200 && border_corner[2] > 200,
            "clamp-to-border corner must be the white border colour, got {border_corner:?}"
        );
        assert!(
            border_centre[0] > 200 && border_centre[1] < 60 && border_centre[2] < 60,
            "clamp-to-border centre (UV inside [0,1]) must still sample red, got {border_centre:?}"
        );
        eprintln!(
            "forwarded_clamp_to_border_returns_border_colour: OK (edge_corner={edge_corner:?}, border_corner={border_corner:?}, border_centre={border_centre:?})"
        );
    }

    /// Phase-2c multi-texture: TWO sampled textures bound into ONE descriptor set at distinct bindings
    /// (image@0/sampler@1 and image@2/sampler@3) both sample correctly — the gate for real material
    /// shaders (albedo + normal + …). The FS picks texture 0 on the left half of the quad and texture 1
    /// on the right; a red + a blue 1×1 texture must show red-left / blue-right. If the host bound only
    /// one, or crossed the bindings, the halves would be wrong.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_two_textures_sample_at_distinct_bindings() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@group(0) @binding(0) var t0: texture_2d<f32>;\n\
             @group(0) @binding(1) var s0: sampler;\n\
             @group(0) @binding(2) var t1: texture_2d<f32>;\n\
             @group(0) @binding(3) var s1: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               if (uv.x < 0.5) { return textureSample(t0, s0, uv); }\n\
               return textureSample(t1, s1, uv);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        let quad: [[f32; 4]; 4] =
            [[-1.0, -1.0, 0.0, 0.0], [1.0, -1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0], [-1.0, 1.0, 0.0, 1.0]];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let red: [u8; 4] = [255, 0, 0, 255];
        let blue: [u8; 4] = [0, 0, 255, 255];
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (64u32, 64u32);
        let bg = [0.0, 0.0, 0.0, 1.0];
        let nearest = SamplerCfg { linear: false, repeat: false, ..Default::default() };
        let textures = [
            Texture { width: 1, height: 1, rgba: &red, format: vk::Format::R8G8B8A8_UNORM, sampler: nearest, desc_id: None, swizzle: vk::ComponentMapping::default(), row_pitch: 0, ident: None },
            Texture { width: 1, height: 1, rgba: &blue, format: vk::Format::R8G8B8A8_UNORM, sampler: nearest, desc_id: None, swizzle: vk::ComponentMapping::default(), row_pitch: 0, ident: None },
        ];
        let draw = ForwardedDraw {
            extra_targets: &[],
            vertex_spirv: &vs,
            vertex_entry: c"main",
            fragment_spirv: &fs,
            fragment_entry: c"main",
            vertex_count: 0,
            topology: 0,
            geometry: Some(Geometry {
                vertex_data: &verts,
                vertex_stride: 16,
                attrs: &attrs,
                index_data: &index_data,
                index_u32: false,
                draws: &draws,
                depth: None,
                push_constants: &[],
                textures: &textures,
                tex_binding: 0, // t0 @0/s0 @1, t1 @2/s1 @3
                uniforms: &[],
                storage: None,
                raster_flags: 0,
                polygon_mode: 0,
                input_flags: 0,
                color_write_mask: 0xf,
                clear_rect: None,
                blend_constants: [0.0; 4],
                instance_data: &[],
                instance_stride: 0,
            }),
        };
        let frame = gpu.render_forwarded(w, h, bg, &draw).expect("two-texture render");
        // Sample a pixel in the left quarter (texture 0 = red) and the right quarter (texture 1 = blue).
        let px = |x: u32, y: u32| {
            let i = (y * w + x) as usize * 4;
            [frame.rgba[i], frame.rgba[i + 1], frame.rgba[i + 2]]
        };
        let left = px(w / 4, h / 2);
        let right = px(3 * w / 4, h / 2);
        assert!(left[0] > 200 && left[2] < 60, "left half must sample texture 0 (red), got {left:?}");
        assert!(right[2] > 200 && right[0] < 60, "right half must sample texture 1 (blue), got {right:?}");
        eprintln!("forwarded_two_textures_sample_at_distinct_bindings: OK (left={left:?}, right={right:?})");
    }

    /// **ABI 0.24 SEGMENT BATCHING — a batched pass renders BIT-IDENTICALLY to the same segments sent
    /// one at a time.** This is the whole correctness claim of the change, and it is asserted as an
    /// equivalence rather than by probing colours: batching is only allowed to move WHERE the work is
    /// submitted, never what it draws, so any difference at all — one pixel, one channel — is a bug.
    ///
    /// Three segments of one guest render pass, arranged so every property that could break is
    /// observable: segment 0 CLEARS and draws a red band, segments 1 and 2 LOAD (residency) and draw a
    /// green and a blue band. If a segment were dropped, reordered, or rendered over a clear instead
    /// of over its predecessor, a band would be missing or the wrong colour — and the two runs would
    /// diverge. Distinct target addresses keep the sequential run's resident surface from being the
    /// one the batched run then draws onto.
    /// **ABI 0.32 MULTIPLE RENDER TARGETS on the GPU** — the whole feature, end to end.
    ///
    /// One pass, two colour attachments, one fragment shader writing a DIFFERENT colour to each
    /// `@location`. Everything MRT adds is measured at once, and each assertion fails distinctly:
    ///
    /// * **Attachment 1 exists and receives location 1.** Before this, a second `@location` had
    ///   nowhere to go: the ICD dropped the pass and the app saw a frame that never rendered.
    /// * **Outputs are not crossed.** The two targets get different colours, so a framebuffer built
    ///   in the wrong order — or a pipeline whose blend array is one entry short — shows up as the
    ///   same colour twice.
    /// * **The load-op is PER ATTACHMENT.** Attachment 0 LOADs a blue preload; attachment 1 CLEARs to
    ///   yellow. Outside the quad each keeps its own, which a shared load-op cannot produce.
    /// * **The write mask is PER ATTACHMENT** (`glColorMaski`, core in GL 3.0). The second render
    ///   masks attachment 1 down to RG while attachment 0 stays RGBA; the blue channel of the extra
    ///   must then survive from its clear while attachment 0 is unchanged from the first render.
    /// * **The write-back reaches guest memory.** The extra's pixels are read out of the buffer the
    ///   caller owns, not out of a host image — without that half the app reads what it wrote last
    ///   frame, which is the original defect with more steps.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_two_colour_attachments_render_and_write_back_on_gpu() {
        use infinigpu_abi::wire::color_write_mask as CWM;
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "@vertex fn main(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> {\n\
               return vec4<f32>(p, 0.0, 1.0);\n}",
            naga::ShaderStage::Vertex,
        );
        // Two outputs, deliberately different in every channel: attachment 0 gets red, attachment 1
        // gets white. White is chosen so masking attachment 1 to RG has something to remove.
        let fs = compile_wgsl(
            "struct FOut { @location(0) a0: vec4<f32>, @location(1) a1: vec4<f32> };\n\
             @fragment fn main() -> FOut {\n\
               return FOut(vec4<f32>(1.0, 0.0, 0.0, 1.0), vec4<f32>(1.0, 1.0, 1.0, 1.0));\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false }];
        // A centred box, so both attachments keep a border the draw never touches — that border is
        // what proves the per-attachment load-op.
        let quad: [[f32; 2]; 4] = [[-0.4, -0.4], [0.4, -0.4], [0.4, 0.4], [-0.4, 0.4]];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4], depth_range: None, first_instance: 0 }];
        let (w, h) = (64u32, 64u32);
        // Attachment 0 starts opaque blue and LOADs it; attachment 1 CLEARs to yellow.
        let preload: Vec<u8> = (0..(w * h) as usize).flat_map(|_| [0u8, 0, 255, 255]).collect();

        // `extra_pixels` is the guest buffer this attachment writes back into — here an ordinary
        // Vec, which is exactly the shape the device hands over after resolving the res_id: a host
        // address plus a length, live for the whole call.
        let render = |write_mask: u32, target: u64| -> (Vec<u8>, Vec<u8>) {
            let mut extra_pixels = vec![0u8; (w * h * 4) as usize];
            let extras = [ExtraColorTarget {
                guest_pixels: (extra_pixels.as_mut_ptr() as usize, extra_pixels.len()),
                format: infinigpu_abi::wire::tex_format::RGBA8_UNORM,
                width: w,
                height: h,
                row_pitch: w * 4,
                clear: Some([1.0, 1.0, 0.0, 1.0]), // yellow, and NOT attachment 0's load
                blend_flags: 0,
                write_mask,
            }];
            let draw = ForwardedDraw {
                extra_targets: &extras,
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0,
                geometry: Some(Geometry {
                    vertex_data: &verts,
                    vertex_stride: 8,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: false,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf, // attachment 0 keeps RGBA in BOTH renders
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            let mut att0 = Vec::new();
            gpu.render_forwarded_present(
                w, h, /*bg*/ [0.0, 0.0, 0.0, 1.0],
                PassLoad::Preload(&preload),
                /*color_tag*/ 0, /*samples*/ 1, target, /*write_back*/ true, &draw,
                |px| { att0.extend_from_slice(px); true },
            )
            .expect("MRT render");
            (att0, extra_pixels)
        };
        let px = |f: &[u8], x: u32, y: u32| {
            let o = ((y * w + x) * 4) as usize;
            (f[o], f[o + 1], f[o + 2])
        };

        // Distinct target addresses per render, so the residency cache cannot hand the second run the
        // first's surface — the two differ only by attachment 1's write mask.
        let (a0, a1) = render(CWM::pack(CWM::RGBA), 0x1000);
        assert_eq!(px(&a0, 32, 32), (255, 0, 0), "attachment 0 gets @location(0) — red");
        assert_eq!(px(&a0, 4, 4), (0, 0, 255), "…and LOADs its own preload outside the quad");
        assert_eq!(px(&a1, 32, 32), (255, 255, 255), "attachment 1 gets @location(1) — white, NOT red");
        assert_eq!(px(&a1, 4, 4), (255, 255, 0), "…and CLEARs to its OWN colour outside the quad");

        // Same pass, attachment 1 masked to RG. Its blue channel must keep the CLEAR's value (0),
        // while attachment 0 — still RGBA — is bit-identical to the first render.
        let (b0, b1) = render(CWM::pack(CWM::R | CWM::G), 0x2000);
        assert_eq!(px(&b0, 32, 32), (255, 0, 0), "attachment 0 is untouched by attachment 1's mask");
        assert_eq!(px(&b0, 4, 4), (0, 0, 255), "…including its border");
        assert_eq!(
            px(&b1, 32, 32),
            (255, 255, 0),
            "attachment 1 masked to RG: blue must stay at the clear value, not take the shader's 1.0"
        );
        assert_eq!(px(&b1, 4, 4), (255, 255, 0), "…and the untouched border is the clear either way");
        eprintln!(
            "forwarded_two_colour_attachments_render_and_write_back_on_gpu: OK \
             (att0 red over a loaded blue, att1 white over its own yellow clear, per-attachment mask honoured)"
        );
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_batch_matches_sequential_segments_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) col: vec3<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) c: vec3<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), c);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@fragment fn main(@location(0) c: vec3<f32>) -> @location(0) vec4<f32> {\n\
               return vec4<f32>(c, 1.0);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 8, per_instance: false },
        ];
        // One horizontal band per segment, in its own NDC y-range and its own colour. Each band is a
        // two-triangle strip of 4 vertices (pos.xy + rgb, stride 20).
        let band = |y0: f32, y1: f32, c: [f32; 3]| -> Vec<u8> {
            let v: [[f32; 5]; 4] = [
                [-1.0, y0, c[0], c[1], c[2]],
                [1.0, y0, c[0], c[1], c[2]],
                [-1.0, y1, c[0], c[1], c[2]],
                [1.0, y1, c[0], c[1], c[2]],
            ];
            v.iter().flat_map(|r| r.iter().flat_map(|f| f.to_le_bytes())).collect()
        };
        let bands = [
            band(-1.0, -0.34, [1.0, 0.0, 0.0]),
            band(-0.33, 0.33, [0.0, 1.0, 0.0]),
            band(0.34, 1.0, [0.0, 0.0, 1.0]),
        ];
        let draws = [DrawCmd {
            count: 4,
            instance_count: 1,
            first: 0,
            vertex_offset: 0,
            viewport: [0.0; 4],
            scissor: [0; 4],
            depth_range: None,
            first_instance: 0,
        }];
        fn mk<'a>(
            vs: &'a [u32],
            fs: &'a [u32],
            attrs: &'a [VertexAttr],
            draws: &'a [DrawCmd],
            verts: &'a [u8],
        ) -> ForwardedDraw<'a> {
            ForwardedDraw {
                extra_targets: &[],
            vertex_spirv: vs,
            vertex_entry: c"main",
            fragment_spirv: fs,
            fragment_entry: c"main",
            vertex_count: 0,
            topology: 1, // TRIANGLE_STRIP
            geometry: Some(Geometry {
                vertex_data: verts,
                vertex_stride: 20,
                attrs,
                index_data: &[],
                index_u32: false,
                draws,
                depth: None,
                push_constants: &[],
                textures: &[],
                tex_binding: 0,
                uniforms: &[],
                storage: None,
                raster_flags: 0,
                polygon_mode: 0,
                input_flags: 0,
                color_write_mask: 0xf,
                clear_rect: None,
                blend_constants: [0.0; 4],
                instance_data: &[],
                instance_stride: 0,
            }),
        }
        }
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        // ---- run A: three separate submits, exactly as ABI 0.18 residency does it today ----------
        let seq_target = 0xB000u64;
        let mut sequential = Vec::new();
        for (i, verts) in bands.iter().enumerate() {
            let load = if i == 0 {
                PassLoad::Clear
            } else {
                assert!(
                    gpu.pass_resident(seq_target, w, h, 0, 1),
                    "segment {i} must find the previous segment's surface resident"
                );
                PassLoad::Resident
            };
            let last = i + 1 == bands.len();
            let d = mk(&vs, &fs, &attrs, &draws, verts);
            gpu.render_forwarded_present(w, h, bg, load, 0, 1, seq_target, last, &d, |px| {
                if last {
                    sequential.extend_from_slice(px);
                }
                true
            })
            .expect("sequential segment renders");
        }
        assert_eq!(sequential.len(), (w * h * 4) as usize, "the last segment wrote the frame back");

        // ---- run B: the same three segments as ONE batch -----------------------------------------
        let segs: Vec<BatchSegment> = bands
            .iter()
            .map(|v| BatchSegment { bg, draw: mk(&vs, &fs, &attrs, &draws, v) })
            .collect();
        let mut batched = Vec::new();
        gpu.render_forwarded_batch_present(
            w,
            h,
            PassLoad::Clear,
            0,
            1, // single-sample
            0xB100, // a DIFFERENT target, so this run cannot inherit run A's resident surface
            true,
            &segs,
            |px| {
                batched.extend_from_slice(px);
                true
            },
        )
        .expect("batched pass renders");

        assert_eq!(batched.len(), sequential.len());
        let diff = sequential
            .iter()
            .zip(batched.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            diff, 0,
            "a batched render pass must be BIT-IDENTICAL to the same segments sent one at a time \
             ({diff} of {} bytes differ)",
            sequential.len()
        );
        // …and the frame is actually the three bands, not three identical blanks (which would make
        // the equivalence above vacuous).
        let at = |y: u32| {
            let o = ((y * w + w / 2) * 4) as usize;
            (batched[o], batched[o + 1], batched[o + 2])
        };
        let (top, mid, bot) = (at(8), at(h / 2), at(h - 8));
        let three = [top, mid, bot];
        assert!(
            three.iter().all(|c| *c != (0, 0, 0)) && top != mid && mid != bot,
            "the fixture must draw three DISTINCT non-black bands or the equivalence proves nothing \
             (got {three:?})"
        );
        eprintln!(
            "forwarded_batch_matches_sequential_segments_on_gpu: OK \
             (3 segments, 1 submit, bit-identical; bands {three:?})"
        );
    }

    /// **REGRESSION — a mid-batch cache eviction must not free a mesh the batch already bound.**
    ///
    /// This reproduces a real GPU fault. `get_or_upload_geometry` used to bulk-drain the geometry
    /// cache inline, on the insert that crossed its cap, justified by "this frame binds only the mesh
    /// we are about to insert". Segment batching (ABI 0.24) records N segments into ONE command buffer
    /// before submitting any of them, so segment i's miss could destroy the vertex buffers segments
    /// 0..i-1 were already recorded to bind. On the A5000 that surfaced as
    /// **Xid 31 — MMU Fault, ENGINE GRAPHICS GPCCLIENT_PE_0, FAULT_PTE ACCESS_TYPE_VIRT_READ** — and
    /// then `VK_ERROR_DEVICE_LOST` on every subsequent submit, i.e. the whole VM's rendering stopped.
    ///
    /// `INFINIGPU_MAX_CACHED_GEOM=2` forces the eviction with 8 tiny meshes instead of 256 real ones.
    /// Every segment carries a DISTINCT mesh, so each is a cache miss and the cap is crossed several
    /// times mid-batch. The assertion is the same bit-identity as the plain batch test: if anything
    /// was freed underneath the command buffer, the render either faults or differs.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn batch_survives_a_geometry_cache_eviction_mid_record() {
        // SAFETY: the GPU tests in this crate are run with `--test-threads=1` (documented in the
        // repo's verify command), and the value is read once by `HostGpu::open()` below.
        unsafe { std::env::set_var("INFINIGPU_MAX_CACHED_GEOM", "2") };
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                unsafe { std::env::remove_var("INFINIGPU_MAX_CACHED_GEOM") };
                return;
            }
        };
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) col: vec3<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) c: vec3<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), c);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@fragment fn main(@location(0) c: vec3<f32>) -> @location(0) vec4<f32> {\n\
               return vec4<f32>(c, 1.0);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 8, per_instance: false },
        ];
        // N horizontal bands, each its own y-range AND its own colour ⇒ N distinct `geom_key`s ⇒ N
        // consecutive cache misses inside one batch.
        const N: usize = 8;
        let bands: Vec<Vec<u8>> = (0..N)
            .map(|i| {
                let t = i as f32 / N as f32;
                let (y0, y1) = (-1.0 + 2.0 * t, -1.0 + 2.0 * (t + 1.0 / N as f32) - 0.02);
                let c = [1.0 - t, t, 0.25 + 0.5 * t];
                let v: [[f32; 5]; 4] = [
                    [-1.0, y0, c[0], c[1], c[2]],
                    [1.0, y0, c[0], c[1], c[2]],
                    [-1.0, y1, c[0], c[1], c[2]],
                    [1.0, y1, c[0], c[1], c[2]],
                ];
                v.iter().flat_map(|r| r.iter().flat_map(|f| f.to_le_bytes())).collect()
            })
            .collect();
        let draws = [DrawCmd {
            count: 4,
            instance_count: 1,
            first: 0,
            vertex_offset: 0,
            viewport: [0.0; 4],
            scissor: [0; 4],
            depth_range: None,
            first_instance: 0,
        }];
        fn mk2<'a>(
            vs: &'a [u32],
            fs: &'a [u32],
            attrs: &'a [VertexAttr],
            draws: &'a [DrawCmd],
            verts: &'a [u8],
        ) -> ForwardedDraw<'a> {
            ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: vs,
                vertex_entry: c"main",
                fragment_spirv: fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 1,
                geometry: Some(Geometry {
                    vertex_data: verts,
                    vertex_stride: 20,
                    attrs,
                    index_data: &[],
                    index_u32: false,
                    draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            }
        }
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let seq_target = 0xC000u64;
        let mut sequential = Vec::new();
        for (i, verts) in bands.iter().enumerate() {
            let load = if i == 0 { PassLoad::Clear } else { PassLoad::Resident };
            let last = i + 1 == N;
            let d = mk2(&vs, &fs, &attrs, &draws, verts);
            gpu.render_forwarded_present(w, h, bg, load, 0, 1, seq_target, last, &d, |px| {
                if last {
                    sequential.extend_from_slice(px);
                }
                true
            })
            .expect("sequential segment renders");
        }

        let segs: Vec<BatchSegment> = bands
            .iter()
            .map(|v| BatchSegment { bg, draw: mk2(&vs, &fs, &attrs, &draws, v) })
            .collect();
        let mut batched = Vec::new();
        gpu.render_forwarded_batch_present(w, h, PassLoad::Clear, 0, 1, 0xC100, true, &segs, |px| {
            batched.extend_from_slice(px);
            true
        })
        .expect("batched pass renders across a geometry-cache eviction");
        unsafe { std::env::remove_var("INFINIGPU_MAX_CACHED_GEOM") };

        assert_eq!(batched.len(), sequential.len());
        let diff = sequential.iter().zip(batched.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(
            diff, 0,
            "a batch that crosses the geometry-cache cap mid-record must still be bit-identical to \
             the sequential run ({diff} of {} bytes differ) — a mesh was freed underneath the \
             command buffer",
            sequential.len()
        );
        // Every band must be present and distinct: an evicted mesh renders as nothing (the draw
        // fetches freed memory), so a vacuous all-black frame must not pass.
        let at = |y: u32| {
            let o = ((y * w + w / 2) * 4) as usize;
            (batched[o], batched[o + 1], batched[o + 2])
        };
        let probes: Vec<_> = (0..N).map(|i| at((i as u32 * h / N as u32) + h / (2 * N as u32))).collect();
        assert!(
            probes.iter().all(|c| *c != (0, 0, 0)),
            "every one of the {N} meshes must have drawn — a black band means its buffer was freed \
             ({probes:?})"
        );
        eprintln!("batch_survives_a_geometry_cache_eviction_mid_record: OK ({N} distinct meshes, cap 2)");
    }

    /// Build one segment of the descriptor-arena fixtures: a full-width band at row-band `i` of `n`,
    /// whose colour comes from a **UBO** (so every segment allocates uniform storage and a descriptor
    /// set) rather than from the vertex stream. Colour and geometry both vary with `i`, so a segment
    /// that ends up reading another segment's uniform range, or binding another segment's descriptor
    /// set, paints a visibly wrong band instead of failing silently.
    #[cfg(test)]
    fn arena_band_fixture(i: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
        let t = i as f32 / n as f32;
        let (y0, y1) = (-1.0 + 2.0 * t, -1.0 + 2.0 * (t + 1.0 / n as f32) - 0.02);
        let v: [[f32; 2]; 4] = [[-1.0, y0], [1.0, y0], [-1.0, y1], [1.0, y1]];
        let verts = v.iter().flat_map(|r| r.iter().flat_map(|f| f.to_le_bytes())).collect();
        // vec4 colour, std140 — distinct per band and never black, so "nothing drew" cannot pass.
        let col = [0.15 + 0.8 * t, 0.9 - 0.7 * t, 0.25 + 0.5 * (1.0 - t), 1.0f32];
        let ubo = col.iter().flat_map(|f| f.to_le_bytes()).collect();
        (verts, ubo)
    }

    /// **The equivalence the descriptor arena rests on.** Pooling the descriptor sets across submits
    /// and suballocating every UBO/SSBO out of one persistent, permanently-mapped buffer replaces a
    /// `vkCreateDescriptorPool` + a `vkAllocateMemory` per uniform block per SEGMENT — measured at
    /// ~50 % of a segment on the live desktop. It is only allowed to do that if the pixels are
    /// *identical*, so this renders the same multi-segment pass on two `HostGpu`s — one with
    /// `INFINIGPU_DESC_ARENA=0` (the historical allocate-and-free-per-segment path) and one with it
    /// on — and requires the two frames to be **bit-identical**.
    ///
    /// The fixture puts each band's colour in its own UBO precisely because that is what moved: a
    /// suballocated uniform lives at a non-zero OFFSET inside a shared buffer, so a forgotten
    /// `VkDescriptorBufferInfo::offset`, a misaligned one, or a range reused between two segments all
    /// show up as a band with the wrong colour — a frame that still looks plausible, which is why the
    /// assertion is byte equality and not "it rendered".
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn descriptor_arena_matches_the_per_segment_allocation_path_on_gpu() {
        const N: usize = 6;
        let vs = compile_wgsl(
            "@vertex fn main(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> {\n\
               return vec4<f32>(p, 0.0, 1.0);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "struct U { col: vec4<f32> };\n\
             @group(0) @binding(0) var<uniform> u: U;\n\
             @fragment fn main() -> @location(0) vec4<f32> { return u.col; }",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false }];
        let draws = [DrawCmd {
            count: 4,
            instance_count: 1,
            first: 0,
            vertex_offset: 0,
            viewport: [0.0; 4],
            scissor: [0; 4],
            depth_range: None,
            first_instance: 0,
        }];
        let fixtures: Vec<(Vec<u8>, Vec<u8>)> = (0..N).map(|i| arena_band_fixture(i, N)).collect();
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        // One arm: open a HostGpu with the arena in the requested state and render the batch.
        let run = |arena: &str, target: u64| -> Option<Vec<u8>> {
            // SAFETY: the GPU tests in this crate run with `--test-threads=1` (documented in the
            // repo's verify command) and the value is read once, by the `HostGpu::open()` below.
            unsafe { std::env::set_var("INFINIGPU_DESC_ARENA", arena) };
            let gpu = match HostGpu::open() {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("skipping: no GPU ({e})");
                    unsafe { std::env::remove_var("INFINIGPU_DESC_ARENA") };
                    return None;
                }
            };
            // The uniform blocks live HERE, beside the fixtures they borrow, because `Geometry::uniforms`
            // is a slice now — a temporary array built inside the closure would not outlive it.
            let ubos: Vec<[UniformBlock; 1]> = fixtures
                .iter()
                .map(|(_, ubo)| [UniformBlock { set: None, binding: 0, bytes: ubo }])
                .collect();
            let segs: Vec<BatchSegment> = fixtures
                .iter()
                .zip(ubos.iter())
                .map(|((verts, _), ubo)| BatchSegment {
                    bg,
                    draw: ForwardedDraw {
                        extra_targets: &[],
                        vertex_spirv: &vs,
                        vertex_entry: c"main",
                        fragment_spirv: &fs,
                        fragment_entry: c"main",
                        vertex_count: 0,
                        topology: 1,
                        geometry: Some(Geometry {
                            vertex_data: verts,
                            vertex_stride: 8,
                            attrs: &attrs,
                            index_data: &[],
                            index_u32: false,
                            draws: &draws,
                            depth: None,
                            push_constants: &[],
                            textures: &[],
                            tex_binding: 0,
                            uniforms: ubo,
                            storage: None,
                            raster_flags: 0,
                            polygon_mode: 0,
                            input_flags: 0,
                            color_write_mask: 0xf,
                            clear_rect: None,
                            blend_constants: [0.0; 4],
                            instance_data: &[],
                            instance_stride: 0,
                        }),
                    },
                })
                .collect();
            let mut out = Vec::new();
            gpu.render_forwarded_batch_present(w, h, PassLoad::Clear, 0, 1, target, true, &segs, |px| {
                out.extend_from_slice(px);
                true
            })
            .expect("batched pass renders");
            unsafe { std::env::remove_var("INFINIGPU_DESC_ARENA") };
            Some(out)
        };

        let Some(off) = run("0", 0xD000) else { return };
        let Some(on) = run("1", 0xD000) else { return };
        assert_eq!(off.len(), on.len());
        let diff = off.iter().zip(on.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(
            diff, 0,
            "the pooled-descriptor / suballocated-UBO path must be bit-identical to the per-segment \
             allocate-and-free path ({diff} of {} bytes differ)",
            off.len()
        );
        // The fixture has to be able to FAIL: N distinct, non-black bands, or a uniform mix-up
        // would have nothing to show.
        let at = |px: &[u8], y: u32| {
            let o = ((y * w + w / 2) * 4) as usize;
            (px[o], px[o + 1], px[o + 2])
        };
        let bands: Vec<_> =
            (0..N).map(|i| at(&on, (i as u32 * h / N as u32) + h / (2 * N as u32))).collect();
        assert!(
            bands.iter().all(|c| *c != (0, 0, 0)),
            "every band must have drawn its own UBO colour — a black band means the uniform never \
             reached the shader ({bands:?})"
        );
        let mut uniq = bands.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(
            uniq.len(),
            N,
            "the {N} bands must be DISTINCT or two segments sharing one uniform range would pass \
             unnoticed ({bands:?})"
        );
        eprintln!(
            "descriptor_arena_matches_the_per_segment_allocation_path_on_gpu: OK \
             ({N} segments, bit-identical, bands {bands:?})"
        );
    }

    /// The same equivalence as `descriptor_arena_matches_the_per_segment_allocation_path_on_gpu`, but
    /// on the shape the LIVE COMPOSITOR actually sends after ABI 0.25: one **textured** quad per
    /// segment, several segments to a batch, each sampling a different image, with a UBO alongside.
    ///
    /// Written to attribute a live black-desktop regression rather than to explore: the arena moved
    /// descriptor-set allocation and uniform storage, and the compositor's frame is ~4 segments of
    /// exactly this form. If pooling could disturb a textured multi-segment batch, this is where it
    /// would show — each segment's texture is a distinct solid colour, so a set bound to the wrong
    /// segment's texture, an unwritten sampler, or a recycled uniform range all come out as a wrong
    /// or black band rather than as a crash.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn descriptor_arena_matches_on_a_textured_multi_segment_batch_on_gpu() {
        const N: usize = 5;
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), uv);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "struct U { tint: vec4<f32> };\n\
             @group(0) @binding(0) var<uniform> u: U;\n\
             @group(0) @binding(1) var t0: texture_2d<f32>;\n\
             @group(0) @binding(2) var s0: sampler;\n\
             @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
               return textureSample(t0, s0, uv) * u.tint;\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8, per_instance: false },
        ];
        let draws = [DrawCmd {
            count: 4,
            instance_count: 1,
            first: 0,
            vertex_offset: 0,
            viewport: [0.0; 4],
            scissor: [0; 4],
            depth_range: None,
            first_instance: 0,
        }];
        // Band `i` covers its own horizontal strip, samples its own 2x2 texture and tints it with its
        // own UBO — so texture, geometry and uniform all vary together, exactly as they do per segment
        // on the desktop.
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];
        let fixtures: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..N)
            .map(|i| {
                let t = i as f32 / N as f32;
                let (y0, y1) = (-1.0 + 2.0 * t, -1.0 + 2.0 * (t + 1.0 / N as f32) - 0.02);
                let q: [[f32; 4]; 4] =
                    [[-1.0, y0, 0.0, 0.0], [1.0, y0, 1.0, 0.0], [-1.0, y1, 0.0, 1.0], [1.0, y1, 1.0, 1.0]];
                let verts = q.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
                // A distinct 2x2 texel block per band (never black, never equal to another band's).
                let base = (30 + 40 * i) as u8;
                let px: Vec<u8> = (0..4)
                    .flat_map(|k| [base, 255 - base, (base / 2).wrapping_add(k * 7), 255])
                    .collect();
                let tint = [1.0f32, 1.0, 1.0, 1.0];
                let ubo = tint.iter().flat_map(|f| f.to_le_bytes()).collect();
                (verts, px, ubo)
            })
            .collect();

        let run = |arena: &str, target: u64| -> Option<Vec<u8>> {
            // SAFETY: `--test-threads=1`; read once by the `HostGpu::open()` below.
            unsafe { std::env::set_var("INFINIGPU_DESC_ARENA", arena) };
            let gpu = match HostGpu::open() {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("skipping: no GPU ({e})");
                    unsafe { std::env::remove_var("INFINIGPU_DESC_ARENA") };
                    return None;
                }
            };
            let nearest = SamplerCfg { linear: false, repeat: false, ..Default::default() };
            let texs: Vec<[Texture; 1]> = fixtures
                .iter()
                .map(|(_, px, _)| {
                    [Texture {
                        width: 2,
                        height: 2,
                        rgba: px,
                        format: vk::Format::R8G8B8A8_UNORM,
                        sampler: nearest,
                        desc_id: Some((0, 1)),
                        swizzle: vk::ComponentMapping::default(),
                        row_pitch: 0,
                        ident: None,
                    }]
                })
                .collect();
            // Hoisted beside `texs` for the same reason it is: `Geometry::uniforms` is a borrowed
            // slice, so the array cannot be a temporary inside the closure.
            let ubos: Vec<[UniformBlock; 1]> = fixtures
                .iter()
                .map(|(_, _, ubo)| [UniformBlock { set: None, binding: 0, bytes: ubo }])
                .collect();
            let segs: Vec<BatchSegment> = fixtures
                .iter()
                .zip(texs.iter())
                .zip(ubos.iter())
                .map(|(((verts, _, _), tx), ubo)| BatchSegment {
                    bg,
                    draw: ForwardedDraw {
                        extra_targets: &[],
                        vertex_spirv: &vs,
                        vertex_entry: c"main",
                        fragment_spirv: &fs,
                        fragment_entry: c"main",
                        vertex_count: 0,
                        topology: 1,
                        geometry: Some(Geometry {
                            vertex_data: verts,
                            vertex_stride: 16,
                            attrs: &attrs,
                            index_data: &[],
                            index_u32: false,
                            draws: &draws,
                            depth: None,
                            push_constants: &[],
                            textures: tx,
                            tex_binding: 1,
                            uniforms: ubo,
                            storage: None,
                            raster_flags: 0,
                            polygon_mode: 0,
                            input_flags: 0,
                            color_write_mask: 0xf,
                            clear_rect: None,
                            blend_constants: [0.0; 4],
                            instance_data: &[],
                            instance_stride: 0,
                        }),
                    },
                })
                .collect();
            let mut out = Vec::new();
            gpu.render_forwarded_batch_present(w, h, PassLoad::Clear, 0, 1, target, true, &segs, |px| {
                out.extend_from_slice(px);
                true
            })
            .expect("textured batched pass renders");
            unsafe { std::env::remove_var("INFINIGPU_DESC_ARENA") };
            Some(out)
        };

        let Some(off) = run("0", 0xD400) else { return };
        let Some(on) = run("1", 0xD400) else { return };
        assert_eq!(off.len(), on.len());
        let diff = off.iter().zip(on.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(
            diff, 0,
            "a TEXTURED multi-segment batch (the live compositor's shape) must be bit-identical with \
             the arena on and off ({diff} of {} bytes differ)",
            off.len()
        );
        let at = |px: &[u8], y: u32| {
            let o = ((y * w + w / 2) * 4) as usize;
            (px[o], px[o + 1], px[o + 2])
        };
        let bands: Vec<_> =
            (0..N).map(|i| at(&on, (i as u32 * h / N as u32) + h / (2 * N as u32))).collect();
        let mut uniq = bands.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert!(
            bands.iter().all(|c| *c != (0, 0, 0)) && uniq.len() == N,
            "all {N} textured bands must have sampled their OWN texture — a black band is exactly the \
             live symptom this test exists to attribute ({bands:?})"
        );
        eprintln!(
            "descriptor_arena_matches_on_a_textured_multi_segment_batch_on_gpu: OK \
             ({N} textured segments, bit-identical, bands {bands:?})"
        );
    }

    /// **REGRESSION — an arena that runs out MID-BATCH must spill, never rewind.**
    ///
    /// The sibling hazard to `batch_survives_a_geometry_cache_eviction_mid_record`, and the reason
    /// the arena is recycled only in `begin_frame_pools`: a batch records N segments into ONE command
    /// buffer, so `vkResetDescriptorPool` or a rewound bump cursor partway through would hand the GPU
    /// descriptors and uniform bytes that earlier segments are already recorded to read. The geometry
    /// cache's version of this mistake produced an `Xid 31` MMU fault — but its regression test
    /// records that at 128×128 it did **not** fault, it silently rendered 32 640 of 65 536 bytes
    /// wrong, so this asserts bit-identity too rather than "it survived".
    ///
    /// `INFINIGPU_ARENA_POOL_SETS=1` + `INFINIGPU_ARENA_CHUNK_BYTES=256` shrink both arenas to less
    /// than ONE segment's worth, so every segment of the batch spills to a new pool/chunk and the
    /// later ones fall past the caps onto the per-segment fallback — all three paths, in one pass.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn batch_survives_a_descriptor_arena_spill_mid_record() {
        // SAFETY: `--test-threads=1`; both are read once by `HostGpu::open()` below.
        unsafe {
            std::env::set_var("INFINIGPU_ARENA_POOL_SETS", "1");
            std::env::set_var("INFINIGPU_ARENA_CHUNK_BYTES", "256");
        }
        let clear = || unsafe {
            std::env::remove_var("INFINIGPU_ARENA_POOL_SETS");
            std::env::remove_var("INFINIGPU_ARENA_CHUNK_BYTES");
        };
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                clear();
                return;
            }
        };
        const N: usize = 8;
        let vs = compile_wgsl(
            "@vertex fn main(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> {\n\
               return vec4<f32>(p, 0.0, 1.0);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "struct U { col: vec4<f32> };\n\
             @group(0) @binding(0) var<uniform> u: U;\n\
             @fragment fn main() -> @location(0) vec4<f32> { return u.col; }",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false }];
        let draws = [DrawCmd {
            count: 4,
            instance_count: 1,
            first: 0,
            vertex_offset: 0,
            viewport: [0.0; 4],
            scissor: [0; 4],
            depth_range: None,
            first_instance: 0,
        }];
        let fixtures: Vec<(Vec<u8>, Vec<u8>)> = (0..N).map(|i| arena_band_fixture(i, N)).collect();
        // A `fn` rather than a closure: every borrow has to share ONE lifetime, which closure
        // inference will not do for a returned borrowing struct.
        #[allow(clippy::too_many_arguments)]
        fn mk<'a>(
            vs: &'a [u32],
            fs: &'a [u32],
            attrs: &'a [VertexAttr],
            draws: &'a [DrawCmd],
            verts: &'a [u8],
            // The uniform SLICE, not the bytes: `Geometry::uniforms` borrows now, so the one-element
            // array has to be owned by the caller (see the `ubos` Vec below).
            ubo: &'a [UniformBlock<'a>],
        ) -> ForwardedDraw<'a> {
            ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: vs,
                vertex_entry: c"main",
                fragment_spirv: fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 1,
                geometry: Some(Geometry {
                    vertex_data: verts,
                    vertex_stride: 8,
                    attrs,
                    index_data: &[],
                    index_u32: false,
                    draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: ubo,
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            }
        }
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];
        let ubos: Vec<[UniformBlock; 1]> = fixtures
            .iter()
            .map(|(_, ubo)| [UniformBlock { set: None, binding: 0, bytes: ubo }])
            .collect();

        // Reference: the same segments one submit at a time — one segment can never observe another
        // segment's arena range, so this is the answer a spilling batch has to reproduce exactly.
        let mut sequential = Vec::new();
        for (i, ((verts, _), ubo)) in fixtures.iter().zip(ubos.iter()).enumerate() {
            let load = if i == 0 { PassLoad::Clear } else { PassLoad::Resident };
            let last = i + 1 == N;
            let d = mk(&vs, &fs, &attrs, &draws, verts, ubo);
            gpu.render_forwarded_present(w, h, bg, load, 0, 1, 0xD200, last, &d, |px| {
                if last {
                    sequential.extend_from_slice(px);
                }
                true
            })
            .expect("sequential segment renders");
        }
        let segs: Vec<BatchSegment> = fixtures
            .iter()
            .zip(ubos.iter())
            .map(|((verts, _), ubo)| BatchSegment {
                bg,
                draw: mk(&vs, &fs, &attrs, &draws, verts, ubo),
            })
            .collect();
        let mut batched = Vec::new();
        gpu.render_forwarded_batch_present(w, h, PassLoad::Clear, 0, 1, 0xD300, true, &segs, |px| {
            batched.extend_from_slice(px);
            true
        })
        .expect("batched pass renders across an arena spill");
        clear();

        assert_eq!(batched.len(), sequential.len());
        let diff = sequential.iter().zip(batched.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(
            diff, 0,
            "a batch that exhausts the descriptor pool AND the uniform arena mid-record must still \
             be bit-identical to the sequential run ({diff} of {} bytes differ) — a descriptor set \
             or a uniform range was recycled underneath the command buffer",
            sequential.len()
        );
        let at = |y: u32| {
            let o = ((y * w + w / 2) * 4) as usize;
            (batched[o], batched[o + 1], batched[o + 2])
        };
        let bands: Vec<_> =
            (0..N).map(|i| at((i as u32 * h / N as u32) + h / (2 * N as u32))).collect();
        let mut uniq = bands.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert!(
            bands.iter().all(|c| *c != (0, 0, 0)) && uniq.len() == N,
            "the {N} bands must all have drawn and be DISTINCT, else a recycled uniform range would \
             pass unnoticed ({bands:?})"
        );
        eprintln!(
            "batch_survives_a_descriptor_arena_spill_mid_record: OK \
             ({N} segments, 1-set pools / 256-byte chunks, bit-identical)"
        );
    }

    /// **The equivalence the guest's INDEX SPAN rests on.** The ICD forwards only
    /// `[min(first), max(first + count))` of the bound index buffer and rebases each indexed draw's
    /// `firstIndex` into it, instead of shipping the whole buffer (measured at 1 MiB per segment —
    /// 99.3 % of the payload — because zink sub-allocates every draw inside one streaming index
    /// buffer). That is only sound if the host renders a rebased sub-range EXACTLY as it renders the
    /// full buffer with the original `firstIndex`. This asserts that directly, on the GPU, and it is
    /// the reason the change needed no wire field: `DrawCmdWire::first` always meant "offset into the
    /// forwarded index data", and the data merely used to start at element 0.
    ///
    /// The fixture makes a wrong answer visible rather than plausible: the index buffer's leading
    /// region indexes a DIFFERENT, wrongly-coloured triangle, so forwarding the span but forgetting
    /// the rebase (or rebasing a non-indexed draw) draws the decoy instead of the real geometry —
    /// a frame that still looks like a triangle. Both `u16` and `u32` strides are covered, because the
    /// span arithmetic converts elements to bytes and a stride slip would land mid-index.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn forwarded_index_span_rebase_matches_the_whole_buffer_on_gpu() {
        let gpu = match HostGpu::open() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: no GPU ({e})");
                return;
            }
        };
        let vs = compile_wgsl(
            "struct VOut { @builtin(position) pos: vec4<f32>, @location(0) col: vec3<f32> };\n\
             @vertex fn main(@location(0) p: vec2<f32>, @location(1) c: vec3<f32>) -> VOut {\n\
               return VOut(vec4<f32>(p, 0.0, 1.0), c);\n}",
            naga::ShaderStage::Vertex,
        );
        let fs = compile_wgsl(
            "@fragment fn main(@location(0) c: vec3<f32>) -> @location(0) vec4<f32> {\n\
               return vec4<f32>(c, 1.0);\n}",
            naga::ShaderStage::Fragment,
        );
        use infinigpu_abi::wire::vk_vformat as V;
        let attrs = [
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0, per_instance: false },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 8, per_instance: false },
        ];
        // 6 vertices: 0..3 = a GREEN full-width band (the decoy the leading indices point at),
        // 3..6 = a RED band elsewhere (the geometry the draw actually wants).
        let verts: [[f32; 5]; 6] = [
            [-1.0, -1.0, 0.0, 1.0, 0.0],
            [1.0, -1.0, 0.0, 1.0, 0.0],
            [0.0, -0.2, 0.0, 1.0, 0.0],
            [-1.0, 0.2, 1.0, 0.0, 0.0],
            [1.0, 0.2, 1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0, 0.0],
        ];
        let vdata: Vec<u8> =
            verts.iter().flat_map(|r| r.iter().flat_map(|f| f.to_le_bytes())).collect();

        // The index buffer: LEAD decoy elements (pointing at the green triangle) then the real three.
        const LEAD: u32 = 300;
        let idx_u32: Vec<u32> = (0..LEAD).map(|i| i % 3).chain([3u32, 4, 5]).collect();
        let (w, h) = (96u32, 96u32);

        // `stride32` selects the index width so the byte arithmetic is exercised both ways.
        let render = |stride32: bool, span: bool, target: u64| -> Vec<u8> {
            // Whole buffer + original firstIndex, vs. the LEAD-element-rebased span + firstIndex 0 —
            // the two forms the guest chooses between.
            let (elems, first): (&[u32], u32) = if span {
                (&idx_u32[LEAD as usize..], 0)
            } else {
                (&idx_u32[..], LEAD)
            };
            let index_data: Vec<u8> = if stride32 {
                elems.iter().flat_map(|i| i.to_le_bytes()).collect()
            } else {
                elems.iter().flat_map(|i| (*i as u16).to_le_bytes()).collect()
            };
            let draws = [DrawCmd {
                count: 3,
                instance_count: 1,
                first,
                vertex_offset: 0,
                viewport: [0.0; 4],
                scissor: [0; 4],
                depth_range: None,
                first_instance: 0,
            }];
            let draw = ForwardedDraw {
                extra_targets: &[],
                vertex_spirv: &vs,
                vertex_entry: c"main",
                fragment_spirv: &fs,
                fragment_entry: c"main",
                vertex_count: 0,
                topology: 0, // TRIANGLE_LIST
                geometry: Some(Geometry {
                    vertex_data: &vdata,
                    vertex_stride: 20,
                    attrs: &attrs,
                    index_data: &index_data,
                    index_u32: stride32,
                    draws: &draws,
                    depth: None,
                    push_constants: &[],
                    textures: &[],
                    tex_binding: 0,
                    uniforms: &[],
                    storage: None,
                    raster_flags: 0,
                    polygon_mode: 0,
                    input_flags: 0,
                    color_write_mask: 0xf,
                    clear_rect: None,
                    blend_constants: [0.0; 4],
                    instance_data: &[],
                    instance_stride: 0,
                }),
            };
            let mut out = Vec::new();
            gpu.render_forwarded_present(
                w, h, [0.0, 0.0, 0.0, 1.0], PassLoad::Clear, 0, 1, target, true, &draw,
                |px| { out.extend_from_slice(px); true },
            )
            .expect("indexed render");
            out
        };

        for (stride32, tag) in [(false, "u16"), (true, "u32")] {
            let full = render(stride32, false, 0xD000);
            let spanned = render(stride32, true, 0xD100);
            let diff = full.iter().zip(spanned.iter()).filter(|(a, b)| a != b).count();
            assert_eq!(
                diff, 0,
                "{tag}: a rebased index SPAN must render bit-identically to the whole buffer with the \
                 original firstIndex ({diff} of {} bytes differ)",
                full.len()
            );
            // …and it drew the RED geometry, not the decoy the leading indices point at — otherwise
            // both forms could be equally wrong and the equivalence above would be vacuous.
            let red = spanned
                .chunks_exact(4)
                .filter(|p| p[0] > 200 && p[1] < 60 && p[2] < 60)
                .count();
            let green = spanned
                .chunks_exact(4)
                .filter(|p| p[1] > 200 && p[0] < 60 && p[2] < 60)
                .count();
            assert!(
                red > 200 && green == 0,
                "{tag}: the span must draw the indices the draw asked for (red={red} px) and NOT the \
                 decoy the leading indices point at (green={green} px)"
            );
        }
        eprintln!("forwarded_index_span_rebase_matches_the_whole_buffer_on_gpu: OK (u16 + u32, {LEAD} lead elements skipped)");
    }
}
