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

use ash::vk;
use std::collections::HashMap;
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
}

/// One vertex attribute: what the vertex shader reads at `location`, its format, and its byte
/// offset within a vertex. Formats are the wire's `infinigpu_abi::wire::vk_vformat` u32 (mapped by
/// [`map_vformat`]) so this public API needn't depend on ash — same discipline as [`topology`].
///
/// [`topology`]: ForwardedDraw::topology
#[derive(Clone, Copy)]
pub struct VertexAttr {
    pub location: u32,
    /// Wire `vk_vformat` u32.
    pub format: u32,
    pub offset: u32,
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
    /// Vertex-input attribute layout the vertex shader reads.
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
    /// Sampled textures (Phase-2c) bound into descriptor set 0. Texture `i` binds a sampled image at
    /// `tex_binding + 2i` and a sampler at `tex_binding + 2i + 1`, matching consecutive WGSL
    /// `texture_2d`/`sampler` pairs — the layout a real material shader (albedo/normal/roughness/…) uses.
    /// Empty ⇒ untextured. Capped at [`MAX_TEXTURES`].
    pub textures: &'a [Texture<'a>],
    /// Base binding of texture 0's sampled image (its sampler is at `tex_binding + 1`; texture `i` at
    /// `tex_binding + 2i` / `+ 2i + 1`). `0` ⇒ image@0 / sampler@1 (the pre-UBO default). Non-zero lets a
    /// UBO and the textures share set 0 at distinct bindings. Ignored when `textures` is empty.
    pub tex_binding: u32,
    /// Uniform buffers (Phase-2c) bound at descriptor set 0, each at its own `binding` (VERTEX|FRAGMENT),
    /// for a shader's `var<uniform>` blocks. Empty ⇒ no UBOs. ABI 0.14 carries SEVERAL — zink's
    /// fixed-function path needs an MVP@0 for the VS AND a colour@4 for the FS, and dropping either
    /// collapses gl_Position. Composes with `textures`/`storage` in the same set at distinct bindings.
    pub uniforms: Vec<UniformBlock<'a>>,
    /// One READ-ONLY storage buffer (Phase-2c SSBO) bound at descriptor set 0 binding `storage.binding`
    /// (VERTEX|FRAGMENT), for a shader's `var<storage>` block (a DXVK structured/raw SRV, a skinning
    /// palette, per-instance data). `None` ⇒ no SSBO. Composes with the UBO + textures in the same set
    /// at a distinct binding. Never written back (a shader write is discarded — read-only scope).
    pub storage: Option<StorageBlock<'a>>,
    /// Static fixed-function rasterization + blend state (Phase-2d-A5) as an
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
}

/// Max sampled textures a single forwarded draw may bind into descriptor set 0 (Phase-2c multi-texture).
/// A real material shader binds a handful (albedo/normal/metallic/roughness/ao/emissive); 8 covers the
/// common case. The device decode enforces the same cap fail-closed.
pub const MAX_TEXTURES: usize = 8;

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
    /// Descriptor-set-0 binding this UBO occupies (must differ from the texture's image/sampler bindings).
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
#[derive(Clone, Copy, Default)]
pub struct SamplerCfg {
    /// Linear min+mag filtering; `false` ⇒ nearest.
    pub linear: bool,
    /// Repeat/wrap addressing; `false` ⇒ clamp-to-edge. Ignored when [`clamp_to_border`](Self::clamp_to_border).
    pub repeat: bool,
    /// Clamp-to-border addressing (ABI 0.15) — overrides `repeat`. Samples outside `[0,1)` return the
    /// [`border`](Self::border) colour rather than the edge texel (shadow maps, decal atlases).
    pub clamp_to_border: bool,
    /// Border-colour preset when [`clamp_to_border`](Self::clamp_to_border): one of the
    /// `sampler_flags::BORDER_*` values (0 = transparent black, 1 = opaque black, 2 = opaque white).
    pub border: u8,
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
        _ => vk::Format::R8G8B8A8_UNORM,
    }
}

/// Wire `vk_topology` u32 → `VkPrimitiveTopology`. Unknown values fall back to a triangle list
/// (fail-safe: an unrecognized topology still draws something rather than erroring).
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

/// Wire `vk_vformat` u32 → `VkFormat` for a vertex attribute. Unknown values fall back to the widest
/// float (RGBA32F): a fail-safe, since the driver reads at most the declared vertex stride and never
/// past the bound buffer, so a bogus format can't induce an out-of-bounds fetch.
fn map_vformat(f: u32) -> vk::Format {
    use infinigpu_abi::wire::vk_vformat as V;
    match f {
        V::R32_SFLOAT => vk::Format::R32_SFLOAT,
        V::R32G32_SFLOAT => vk::Format::R32G32_SFLOAT,
        V::R32G32B32_SFLOAT => vk::Format::R32G32B32_SFLOAT,
        V::R8G8B8A8_UNORM => vk::Format::R8G8B8A8_UNORM,
        V::R32_UINT => vk::Format::R32_UINT,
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
        | vk::Format::E5B9G9R9_UFLOAT_PACK32 => 4,
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_SFLOAT => 8,
        vk::Format::R32G32B32A32_SFLOAT => 16,
        _ => 4,
    }
}

/// Map a [`SamplerCfg`]'s addressing to a `VkSamplerAddressMode` + the matching `VkBorderColor`
/// (ABI 0.15). Clamp-to-border wins over repeat; its border preset picks one of the three standard
/// FLOAT presets (no custom-border-colour EXT). Without clamp-to-border the border colour is unused,
/// so a neutral opaque-black is returned. Both host sampler-creation sites share this.
fn map_sampler_address(s: &SamplerCfg) -> (vk::SamplerAddressMode, vk::BorderColor) {
    use infinigpu_abi::wire::sampler_flags as SF;
    if s.clamp_to_border {
        let bc = match s.border as u32 {
            SF::BORDER_OPAQUE_WHITE => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            SF::BORDER_OPAQUE_BLACK => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        };
        (vk::SamplerAddressMode::CLAMP_TO_BORDER, bc)
    } else if s.repeat {
        (vk::SamplerAddressMode::REPEAT, vk::BorderColor::FLOAT_OPAQUE_BLACK)
    } else {
        (vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::BorderColor::FLOAT_OPAQUE_BLACK)
    }
}

impl<'a> ForwardedDraw<'a> {
    /// The built-in RGB triangle (the embedded [`shaders::TRIANGLE_SPV`], entries
    /// `vs_main`/`fs_main`, 3 vertices, triangle-list) — used to drive the host executor
    /// through the forwarded path with a known-good workload.
    pub fn builtin_triangle() -> Self {
        ForwardedDraw {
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
    /// Fix F: resident meshes keyed by content hash; hands out a binding-only `GeometryGpu` copy on a
    /// hit. Bulk-evicted at [`MAX_CACHED_GEOM`] / [`MAX_CACHED_GEOM_BYTES`]; all destroyed on drop.
    geom_cache: Mutex<GeomCache>,
    /// Fix F: resident textures keyed by content hash; hands out `(view, sampler)` on a hit. Evicted
    /// only at frame start (never mid-frame — a multi-texture set already references cache entries),
    /// bulk at [`MAX_CACHED_TEX`] / [`MAX_CACHED_TEX_BYTES`]; all destroyed on drop.
    tex_cache: Mutex<TexCache>,
    /// Fix F: lazily-built reusable command buffer + fence for the dedicated cache-miss texture upload.
    upload_ctx: Mutex<Option<UploadCtx>>,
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
    /// Colour write mask (ABI 0.17) baked into the pipeline, as `VkColorComponentFlags` bits. `RGBA`
    /// for every pre-0.17 / bufferless path, so their key is unchanged. It cannot ride in
    /// `raster_flags` (that word is out of bits), so it is keyed separately — two draws that differ
    /// only by colour mask must get distinct pipelines.
    color_write_mask: u32,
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
    fn buffer_set(&self, ty: vk::DescriptorType, binding: u32) -> Option<u32> {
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

/// Rate-limit the per-frame `[DESC] UNMATCHED` reports. A real mismatch repeats on EVERY frame, and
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
            // A type/count disagreement at the same slot means the two stages were compiled against
            // different layouts (malformed pair): keep the vertex stage's declaration rather than
            // emit two conflicting bindings, which `vkCreateDescriptorSetLayout` would reject.
            Some(i) => res[i].stages |= f.stages,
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
    if g.vertex_stride == 0 {
        return 0;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (g.vertex_stride as u64).rotate_left(1);
    for a in g.attrs {
        for v in [a.location, a.format, a.offset] {
            h = (h ^ v as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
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
    render_passes: HashMap<(i32, bool, bool, bool), vk::RenderPass>,
    pipelines: HashMap<PipelineKey, CachedPipeline>,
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
    }
}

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
type ScratchKey = (u64, u32, u32, i32);

/// Build a [`ScratchKey`]. One function so the residency probe ([`HostGpu::pass_resident`]) and the
/// render that relies on it cannot drift apart — a disagreement there would render a segment into a
/// different surface than the one the caller proved was seeded.
fn scratch_key(target: u64, width: u32, height: u32, format: vk::Format) -> ScratchKey {
    (target, width, height, format.as_raw())
}

/// Per-(w,h) reusable per-frame objects for the 3D readback path (Fix B). The alloc-heavy pieces —
/// the color image + its device memory, the readback buffer + its host-visible memory (mapped once,
/// `rb_ptr`), the framebuffer, command pool, and fence — persist across submits; only the command
/// buffer is re-recorded each frame. `rb_ptr` is a `usize` so the struct stays `Send+Sync` (HostGpu
/// is shared); the pointee lives as long as `rb_mem`. The render pass is owned by the pipeline cache.
struct SizedScratch {
    image: vk::Image,
    img_mem: vk::DeviceMemory,
    view: vk::ImageView,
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
    vbo: vk::Buffer,
    vbo_mem: vk::DeviceMemory,
    /// `(buffer, memory)` — `None` for non-indexed geometry.
    ibo: Option<(vk::Buffer, vk::DeviceMemory)>,
}

impl GeometryGpu {
    /// # Safety
    /// `dev` must be the device the buffers were created on, and no command buffer referencing them
    /// may still be executing (the caller waits the submit fence first).
    unsafe fn destroy(&self, dev: &ash::Device) {
        dev.destroy_buffer(self.vbo, None);
        dev.free_memory(self.vbo_mem, None);
        if let Some((b, m)) = self.ibo {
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
}

impl TextureGpu {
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

/// Fix F cache bounds. A guest flooding unique meshes/textures can't grow the caches without limit:
/// at either the entry-count or the byte cap the whole cache is bulk-evicted and repopulated on
/// demand (fail-closed, matching the pipeline/scratch caches). The byte caps bound host VRAM.
const MAX_CACHED_GEOM: usize = 256;
const MAX_CACHED_GEOM_BYTES: usize = 128 * 1024 * 1024;
const MAX_CACHED_TEX: usize = 512;
const MAX_CACHED_TEX_BYTES: usize = 512 * 1024 * 1024;

/// Content key for a cached mesh: the vertex bytes, the index bytes, both lengths, and the index
/// width — anything that changes the uploaded buffers changes the key.
fn geom_key(g: &Geometry) -> u64 {
    let mut h = content_hash(g.vertex_data) ^ content_hash(g.index_data).rotate_left(32);
    h ^= (g.vertex_data.len() as u64).wrapping_mul(0x0000_0100_0000_01b3);
    h ^= (g.index_data.len() as u64).rotate_left(17);
    h ^= (g.index_u32 as u64) << 1;
    h
}

/// Content key for a cached texture: the RGBA bytes, the dimensions, and the sampler mode (a linear
/// vs. nearest / repeat vs. clamp-edge/clamp-border / border-colour change produces a different
/// sampler, so it is part of the key — else a re-sample with new addressing reuses a stale sampler).
fn tex_key(t: &Texture) -> u64 {
    let mut h = content_hash(t.rgba);
    h ^= ((t.width as u64) << 40) ^ ((t.height as u64) << 8);
    h ^= (t.sampler.linear as u64) << 2;
    h ^= (t.sampler.repeat as u64) << 3;
    h ^= (t.sampler.clamp_to_border as u64) << 4;
    h ^= (t.sampler.border as u64) << 5;
    // Fold the pixel format (ABI 0.16): same bytes reinterpreted in a different format are a distinct
    // texture, so they must not collide in the resident-texture cache.
    h ^= (t.format.as_raw() as u64) << 20;
    h
}

/// Fix F: a mesh uploaded ONCE and reused across frames, keyed by [`geom_key`]. Cache-owned
/// (persistent for the VM/process lifetime; bulk-evicted at the cap or on drop) — never destroyed
/// per frame, unlike a per-submit [`GeometryGpu`].
struct ResidentGeometry {
    gpu: GeometryGpu,
    /// Uploaded size; folded into the cache's running byte total for the VRAM cap (the total is what
    /// bounds the cache — this per-entry copy documents intent / a future per-entry LRU).
    #[allow(dead_code)]
    bytes: usize,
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
    #[allow(dead_code)]
    width: u32,
    #[allow(dead_code)]
    height: u32,
    /// Uploaded size; the running cache total is what bounds VRAM (this per-entry copy documents
    /// intent / a future per-entry LRU).
    #[allow(dead_code)]
    bytes: usize,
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
    staging: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    width: u32,
    height: u32,
    bytes: usize,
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
        dev.destroy_buffer(self.staging, None);
        dev.free_memory(self.staging_mem, None);
        ResidentTexture {
            image: self.image,
            image_mem: self.image_mem,
            view: self.view,
            sampler: self.sampler,
            width: self.width,
            height: self.height,
            bytes: self.bytes,
        }
    }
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
}

/// Fix F: a reusable one-off command buffer + fence for the dedicated staging→image upload of a
/// cache-miss texture. Built lazily on the first miss, reused across misses (one submit thread per
/// device process ⇒ no contention). Distinct from the per-frame [`SizedScratch`] so a texture upload
/// never perturbs the frame command buffer.
struct UploadCtx {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

impl UploadCtx {
    /// # Safety
    /// `dev` must be the owning device and no upload using these objects may still be in flight.
    unsafe fn destroy(&self, dev: &ash::Device) {
        dev.destroy_fence(self.fence, None);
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
    count: AtomicU64,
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

        // Score devices: NVIDIA proprietary wins, then any discrete GPU, then anything.
        let mut best: Option<(i32, vk::PhysicalDevice, String, String, vk::DriverId)> = None;
        for &pd in &physicals {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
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
            if best.as_ref().map(|b| score > b.0).unwrap_or(true) {
                best = Some((score, pd, name, driver_name, driver.driver_id));
            }
        }
        let (_, physical, device_name, driver_name, driver_id) = best.ok_or("no suitable GPU")?;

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
            scratch_tick: AtomicU64::new(0),
            breakdown: std::env::var_os("INFINIGPU_BREAKDOWN").map(|_| Breakdown::default()),
            fence_spin_us: std::env::var("INFINIGPU_FENCE_SPIN_US")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
            ext_mem_host,
            host_ptr_align,
            guest_imports: Mutex::new(HashMap::new()),
            desc_set_layouts: Mutex::new(DescLayoutCache::default()),
            // Fix F: default ON, gated behind the pipeline cache (same lifetime discipline).
            // `INFINIGPU_RESOURCE_CACHE=0` restores the per-frame texture/mesh upload for an A/B.
            resource_cache_enabled: cache_enabled
                && std::env::var("INFINIGPU_RESOURCE_CACHE")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(true),
            geom_cache: Mutex::new(GeomCache::default()),
            tex_cache: Mutex::new(TexCache::default()),
            upload_ctx: Mutex::new(None),
        })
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
    fn build_render_pass(
        &self,
        format: vk::Format,
        with_depth: bool,
        load: bool,
        depth_load: bool,
    ) -> R<vk::RenderPass> {
        let (color_load_op, color_initial) = if load {
            (vk::AttachmentLoadOp::LOAD, vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        } else {
            (vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::UNDEFINED)
        };
        // Depth can only LOAD when the colour does (both live in the one resident scratch).
        let (depth_load_op, depth_initial) = if load && depth_load {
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
        // Phase-2d: an optional depth attachment (index 1). Its own external dependency orders
        // early/late fragment-test writes after any prior frame's use of the reused image. STORE
        // (not DONT_CARE) since PASS RESIDENCY: the readback still only wants colour, but the NEXT
        // segment of this guest pass LOADs this very image, so its contents must survive the pass.
        let depth = vk::AttachmentDescription::default()
            .format(DEPTH_FORMAT)
            .samples(vk::SampleCountFlags::TYPE_1)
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

        if with_depth {
            let attachs = [color, depth];
            let subpass = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&color_ref)
                .depth_stencil_attachment(&depth_ref)];
            let deps = [color_dep, depth_dep];
            create(&attachs, &subpass, &deps)
        } else {
            let attachs = [color];
            let subpass = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&color_ref)];
            let deps = [color_dep];
            create(&attachs, &subpass, &deps)
        }
    }

    /// Fix A: build the graphics pipeline (+ its empty layout) from two shader modules, with
    /// **dynamic** viewport+scissor so the pipeline is resolution-independent (set per-frame at
    /// record time). `cache` is the driver pipeline cache (may be null). On pipeline-build failure
    /// the layout is freed so it can't leak.
    #[allow(clippy::too_many_arguments)]
    fn build_pipeline(
        &self,
        render_pass: vk::RenderPass,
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
            Some(g) if g.vertex_stride != 0 => (
                vec![vk::VertexInputBindingDescription::default()
                    .binding(0)
                    .stride(g.vertex_stride)
                    .input_rate(vk::VertexInputRate::VERTEX)],
                g.attrs
                    .iter()
                    .map(|a| {
                        vk::VertexInputAttributeDescription::default()
                            .location(a.location)
                            .binding(0)
                            .format(map_vformat(a.format))
                            .offset(a.offset)
                    })
                    .collect(),
            ),
            _ => (Vec::new(), Vec::new()),
        };
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attrs);
        let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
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
            .polygon_mode(vk::PolygonMode::FILL)
            .depth_clamp_enable(depth_clamp)
            .cull_mode(map_cull_mode(rf))
            .front_face(if rf & infinigpu_abi::wire::raster_flags::FRONT_FACE_CW != 0 {
                vk::FrontFace::CLOCKWISE
            } else {
                vk::FrontFace::COUNTER_CLOCKWISE
            })
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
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
        let blend_attach = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(write_mask)
            .blend_enable(blend_on)
            .src_color_blend_factor(src_color)
            .dst_color_blend_factor(dst_color)
            .color_blend_op(color_op)
            .src_alpha_blend_factor(src_alpha)
            .dst_alpha_blend_factor(dst_alpha)
            .alpha_blend_op(alpha_op)];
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
    fn pipeline_for(
        &self,
        sc: &mut RenderScratch,
        draw: &ForwardedDraw,
        format: vk::Format,
        sig: Option<&DescriptorSig>,
        load: bool,
        depth_load: bool,
    ) -> R<(vk::RenderPass, vk::Pipeline, vk::PipelineLayout)> {
        let dev = &self.device;
        let topology = map_topology(draw.topology);
        let (with_depth, depth_key) = depth_key_of(draw);

        if !self.cache_enabled {
            let rp = self.build_render_pass(format, with_depth, load, depth_load)?;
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
                self.build_pipeline(rp, draw, topology, vs, fs, vk::PipelineCache::null(), sig)?;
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
            vinput_hash: hash_vinput(draw),
            depth_key,
            pc_size: push_const_size_of(draw),
            desc_hash: sig.map(|s| s.hash),
            raster_flags: raster_flags_of(draw),
            color_write_mask: color_write_mask_of(draw),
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
        let rp_key = (format.as_raw(), with_depth, load, depth_load);
        let rp = match cache.render_passes.get(&rp_key) {
            Some(&rp) => rp,
            None => {
                let rp = self.build_render_pass(format, with_depth, load, depth_load)?;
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
        match self.build_pipeline(rp, draw, topology, vs, fs, self.pipeline_cache, sig) {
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
    /// with no vertex buffers. Same submit→fence→readback datapath as [`render_clear`],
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
    /// support the ICD reports, and GL 3.0 / GLES 3.0 require ≥4. Proves the A5000 does MSAA rasterization
    /// + fixed-function resolve through our host executor (not just single-sample). Returns the *resolved*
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
        target: u64,
        write_back: bool,
        draw: &ForwardedDraw,
        present: F,
    ) -> R<PresentStats> {
        if self.scratch_enabled {
            return self.render_forwarded_cached_present(
                width, height, bg, load, color_tag, target, write_back, draw, present,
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
    pub fn pass_resident(&self, target: u64, width: u32, height: u32, color_tag: u32) -> bool {
        if !self.scratch_enabled || target == 0 {
            return false;
        }
        let sk = scratch_key(target, width, height, map_tex_format(color_tag));
        let cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.get(&sk).is_some_and(|ss| ss.color_valid)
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
        target: u64,
        write_back: bool,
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
        let sig = desc_sig_of(draw);
        // PASS RESIDENCY: `target` leads the scratch key. See [`ScratchKey`] — in short, sharing one
        // scratch between two same-size targets was safe only while EVERY submit fully re-seeded the
        // colour image, and `PassLoad::Resident` is precisely the submit that does not. Keying by the
        // guest target address makes two live targets un-aliasable, and `first_in_pass` (which always
        // re-seeds) covers a recycled address. Depth is NOT in the key — it is per-draw state that
        // flips inside one pass — so the surface carries whichever attachment set each segment needs.
        let (with_depth, _) = depth_key_of(draw);
        let sk = scratch_key(target, width, height, color_format);
        // Whether the depth image already holds this pass's depth decides the render-pass variant, and
        // the variant has to be resolved before the surface is locked (`pipeline_for` takes the object
        // cache). Peek under a short-lived lock, then re-verify under the real one below.
        let depth_load = load == PassLoad::Resident && with_depth && {
            let cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.get(&sk).is_some_and(|ss| ss.depth_valid)
        };
        let (render_pass, pipeline, layout) = self.pipeline_for(
            &mut throwaway,
            draw,
            color_format,
            sig.as_ref(),
            load.color_loads(),
            depth_load,
        )?;
        let tick = self.scratch_tick.fetch_add(1, Ordering::Relaxed);

        let mut cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        if !cache.contains_key(&sk) {
            self.make_room_for_scratch(&mut cache, width as u64 * height as u64 * 4);
            let ss = self.build_sized_scratch(width, height, color_format)?;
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
        if load == PassLoad::Resident && (!ss.color_valid || (depth_load && !ss.depth_valid)) {
            return Err(format!(
                "pass-residency: target {target:#x} {width}x{height} lost its resident surface \
                 between the probe and the render — segment dropped"
            )
            .into());
        }
        // Attach whatever this draw's attachment set needs (the depth image on a target that has only
        // ever been 2D so far, and either framebuffer on first use). Both framebuffers bind the SAME
        // colour view, so this never disturbs resident pixels.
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
        if self.resource_cache_enabled {
            self.trim_tex_cache();
        }
        // Phase-2b/2c: upload the mesh + texture (if any) for this submit. Fix F: a cache-resident mesh
        // (and its textures) is uploaded once and reused — the cache owns it, so it is NOT freed after
        // the fence; only a legacy (cache-off) per-frame mesh is. A failure here is a clean early
        // return (the scratch is untouched; each upload frees its own partials).
        let geom_owned = !self.resource_cache_enabled;
        let geom_gpu = match draw.geometry.as_ref() {
            Some(g) if g.vertex_stride != 0 && !g.vertex_data.is_empty() => Some(
                if self.resource_cache_enabled {
                    self.get_or_upload_geometry(g)?
                } else {
                    self.upload_geometry(g)?
                },
            ),
            _ => None,
        };
        // Phase-2c: build descriptor set 0 (a UBO and/or a texture, composed into one set) for this
        // submit. A failure frees the already-uploaded mesh before bailing (no leak).
        let descs = match sig.as_ref() {
            Some(sig) => {
                let g = draw.geometry.as_ref().expect("desc_sig_of ⇒ geometry present");
                let built = self.desc_set_layouts(sig).and_then(|sl| {
                    self.build_frame_descriptors(&g.uniforms, g.storage.as_ref(), g.textures, sig, &sl)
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

        // Single submit thread per device process + fence-wait before return ⇒ no frame N+1 vs. N
        // hazard on the reused objects; reset the pool + fence and re-record for this frame. The
        // record/submit/wait steps are fallible (device-lost / OOM); on any failure the per-submit
        // mesh + descriptors (their own VkBuffer/VkDeviceMemory/pool/image) must be freed before we
        // bail — they have no Drop impl (manual `destroy`), so an early `?` return would otherwise leak
        // them on the long-lived tenant-shared device. Fold the fallible steps into one result so a
        // single cleanup arm covers all three exits.
        let mut t_record = None;
        let submit_result: R<()> = (|| {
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
                ss.readback,
            )?;
            t_record = bd.map(|_| Instant::now());
            unsafe {
                dev.reset_fences(&[ss.fence])?;
                let cmds = [ss.cmd];
                let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
                dev.queue_submit(self.queue, &submit, ss.fence)?;
            }
            self.wait_fence(ss.fence)?;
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
        submit_result?;
        // The pass completed: the colour image holds this segment's result in TRANSFER_SRC_OPTIMAL
        // (and, on a depth scratch, depth in DEPTH_STENCIL_ATTACHMENT_OPTIMAL). From here a LATER
        // segment of the same guest render pass may LOAD it in place — that claim is what
        // `pass_resident` reports and what makes the whole optimization legal. Only addressable
        // targets can be found again, so an anonymous scratch never advertises residency.
        ss.color_valid = target != 0;
        // Depth: this pass wrote it if it had one; otherwise the image was not referenced at all and
        // whatever an earlier depth segment of this pass left there is still intact.
        ss.depth_valid = with_depth || prev_depth_valid;
        let t_gpu = bd.map(|_| Instant::now());
        // PASS RESIDENCY: a mid-pass segment stops here. Its pixels stay in the resident image for the
        // next segment to draw on, so there is no image→buffer readback to invalidate and nothing to
        // hand the guest yet — the whole second half of the hot path (a full-frame device readback +
        // a full-frame DMA write into guest RAM, ~8.3 MB each at 1080p) is simply not paid.
        if !write_back {
            if let Some(bd) = bd {
                let d = |a: Option<Instant>, b: Option<Instant>| {
                    a.zip(b).map(|(x, y)| (y - x).as_nanos() as u64).unwrap_or(0)
                };
                bd.setup_ns.fetch_add(d(t0, t_setup), Ordering::Relaxed);
                bd.record_ns.fetch_add(d(t_setup, t_record), Ordering::Relaxed);
                bd.gpu_ns.fetch_add(d(t_record, t_gpu), Ordering::Relaxed);
                bd.count.fetch_add(1, Ordering::Relaxed);
            }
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
        if let Some(bd) = bd {
            let t_copy = Instant::now();
            let d = |a: Option<Instant>, b: Option<Instant>| {
                a.zip(b).map(|(x, y)| (y - x).as_nanos() as u64).unwrap_or(0)
            };
            bd.setup_ns.fetch_add(d(t0, t_setup), Ordering::Relaxed);
            bd.record_ns.fetch_add(d(t_setup, t_record), Ordering::Relaxed);
            bd.gpu_ns.fetch_add(d(t_record, t_gpu), Ordering::Relaxed);
            bd.copy_ns.fetch_add(d(t_gpu, Some(t_copy)), Ordering::Relaxed);
            bd.present_ns
                .fetch_add(present_dur.as_nanos() as u64, Ordering::Relaxed);
            let n = bd.count.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_multiple_of(1000) {
                eprintln!(
                    "breakdown (avg/{n}): setup={}ns record={}ns gpu(submit+wait)={}ns copy={}ns (memcpy={}ns invalidate={}ns)",
                    bd.setup_ns.load(Ordering::Relaxed) / n,
                    bd.record_ns.load(Ordering::Relaxed) / n,
                    bd.gpu_ns.load(Ordering::Relaxed) / n,
                    bd.copy_ns.load(Ordering::Relaxed) / n,
                    bd.present_ns.load(Ordering::Relaxed) / n,
                    (bd.copy_ns.load(Ordering::Relaxed).saturating_sub(bd.present_ns.load(Ordering::Relaxed))) / n,
                );
            }
        }
        Ok(PresentStats { present_us, presented })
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
            0,
            true,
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
        let (vbo, vbo_mem) = mk(g.vertex_data, vk::BufferUsageFlags::VERTEX_BUFFER)?;
        let ibo = if g.index_data.is_empty() {
            None
        } else {
            match mk(g.index_data, vk::BufferUsageFlags::INDEX_BUFFER) {
                Ok(x) => Some(x),
                Err(e) => {
                    unsafe {
                        dev.destroy_buffer(vbo, None);
                        dev.free_memory(vbo_mem, None);
                    }
                    return Err(e);
                }
            }
        };
        Ok(GeometryGpu { vbo, vbo_mem, ibo })
    }

    /// Fix F: return a resident mesh for `g`, uploading it once on a miss and reusing it on every
    /// later frame. The returned [`GeometryGpu`] is a **binding-only copy** of cache-owned handles —
    /// the caller binds it but must NOT destroy it (the cache owns the lifetime). Bulk-evicts at the
    /// cap before inserting; safe because eviction runs under the lock while the previous frame's fence
    /// is already waited and this frame has not yet referenced any other mesh (a frame binds one mesh).
    fn get_or_upload_geometry(&self, g: &Geometry) -> R<GeometryGpu> {
        let key = geom_key(g);
        let mut c = self.geom_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = c.map.get(&key) {
            let gpu = r.gpu;
            c.hits += 1;
            return Ok(gpu);
        }
        // Miss — upload, then insert (evicting in bulk first if this would exceed a cap).
        let gpu = self.upload_geometry(g)?;
        let bytes = g.vertex_data.len() + g.index_data.len();
        c.misses += 1;
        if c.map.len() >= MAX_CACHED_GEOM || c.bytes.saturating_add(bytes) > MAX_CACHED_GEOM_BYTES {
            // No in-flight submit references these (previous frame fence-waited; this frame binds only
            // the mesh we are about to insert), so a bulk free is sound.
            for (_, r) in c.map.drain() {
                unsafe { r.gpu.destroy(&self.device) };
            }
            c.bytes = 0;
        }
        c.map.insert(key, ResidentGeometry { gpu, bytes });
        c.bytes += bytes;
        Ok(gpu)
    }

    /// Fix F: evict the whole texture cache iff it has reached a cap. Called at frame start — BEFORE
    /// the frame references any texture — so no in-flight or current-frame descriptor set points at an
    /// evicted image (the previous frame's fence is already waited). This is why texture eviction is
    /// never done inline per-insert: a multi-texture set fetches several entries into ONE descriptor
    /// set, and evicting mid-fetch could destroy an image already bound this frame.
    fn trim_tex_cache(&self) {
        let mut c = self.tex_cache.lock().unwrap_or_else(|e| e.into_inner());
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
    fn resolve_frame_textures(&self, textures: &[Texture], slots: &[Option<TexSlot>]) -> R<()> {
        let dev = &self.device;
        let mut c = self.tex_cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut pending: Vec<PendingTexUpload> = Vec::new();
        let free_pending = |p: &[PendingTexUpload]| unsafe {
            for x in p {
                x.destroy(dev);
            }
        };
        for (i, tex) in textures.iter().enumerate() {
            let (w, h) = (tex.width, tex.height);
            // ABI 0.16: texel size follows tex.format (RGBA8 ⇒ 4) — the cached resource path mirrors the
            // per-frame upload's size check.
            let bpp = format_bpp(tex.format) as usize;
            let expected = (w as usize).checked_mul(h as usize).and_then(|p| p.checked_mul(bpp));
            if w == 0 || h == 0 || w > 16384 || h > 16384 || expected != Some(tex.rgba.len()) {
                free_pending(&pending);
                return Err(format!("bad texture {w}x{h} fmt {:?} ({} bytes)", tex.format, tex.rgba.len()).into());
            }
            // No reflected home ⇒ nothing to write, so don't upload it either (fail-closed).
            let Some(slot) = slots.get(i).copied().flatten() else {
                continue;
            };
            let key = tex_key(tex);
            if let Some(r) = c.map.get(&key) {
                let (view, sampler) = (r.view, r.sampler);
                c.hits += 1;
                self.write_texture_descriptor(slot, view, sampler);
                continue;
            }
            // Miss — allocate + stage now, defer the copy to the single shared submit below. Inserts
            // past the soft cap (bounded to +MAX_TEXTURES until the next frame-start trim).
            match self.alloc_resident_texture(tex, slot, key) {
                Ok(p) => pending.push(p),
                Err(e) => {
                    free_pending(&pending);
                    return Err(e);
                }
            }
        }
        if pending.is_empty() {
            return Ok(());
        }
        // One GPU round-trip for EVERY miss this frame (not one per texture).
        if let Err(e) = self.record_and_submit_uploads(&pending) {
            free_pending(&pending);
            return Err(e);
        }
        // Commit: free each staging buffer, insert the resident texture, write its descriptor. The
        // upload submit has completed, so every image is SHADER_READ_ONLY_OPTIMAL and sampleable by
        // the frame submit the caller issues next.
        for p in pending {
            let (slot, key, bytes) = (p.slot, p.key, p.bytes);
            let (view, sampler) = (p.view, p.sampler);
            let r = unsafe { p.into_resident(dev) };
            c.bytes += bytes;
            c.misses += 1;
            c.map.insert(key, r);
            self.write_texture_descriptor(slot, view, sampler);
        }
        Ok(())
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
            let fence = match self.device.create_fence(&vk::FenceCreateInfo::default(), None) {
                Ok(f) => f,
                Err(e) => {
                    self.device.destroy_command_pool(pool, None);
                    return Err(e.into());
                }
            };
            *slot = Some(UploadCtx { pool, cmd, fence });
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
        let mut build = || -> R<PendingTexUpload> {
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
                view = dev.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(tex.format)
                        .subresource_range(color_range()),
                    None,
                )?;
                let filter = if tex.sampler.linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
                let (addr, border_color) = map_sampler_address(&tex.sampler);
                sampler = dev.create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(filter)
                        .min_filter(filter)
                        .address_mode_u(addr)
                        .address_mode_v(addr)
                        .address_mode_w(addr)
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
                    width: w,
                    height: h,
                    bytes,
                })
            }
        };
        build().map_err(|e| {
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
            e
        })
    }

    /// Fix F: record every pending miss's staging→image copy + layout transitions into the single
    /// reusable upload command buffer and submit it ONCE (leaving each image `SHADER_READ_ONLY_OPTIMAL`
    /// and sampleable by the frame submit that follows), so a frame that introduces K new textures
    /// pays one GPU round-trip instead of K blocking ones. The caller frees the staging buffers and
    /// commits the resident images after this returns.
    fn record_and_submit_uploads(&self, pending: &[PendingTexUpload]) -> R<()> {
        self.ensure_upload_ctx()?;
        let dev = &self.device;
        let ctx = self.upload_ctx.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = ctx.as_ref().expect("ensure_upload_ctx built it");
        unsafe {
            dev.reset_command_pool(ctx.pool, vk::CommandPoolResetFlags::empty())?;
            dev.begin_command_buffer(
                ctx.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            for p in pending {
                let to_dst = vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .image(p.image)
                    .subresource_range(color_range());
                dev.cmd_pipeline_barrier(
                    ctx.cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_dst],
                );
                let region = vk::BufferImageCopy::default()
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(0)
                            .base_array_layer(0)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D { width: p.width, height: p.height, depth: 1 });
                dev.cmd_copy_buffer_to_image(
                    ctx.cmd,
                    p.staging,
                    p.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
                let to_read = vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .image(p.image)
                    .subresource_range(color_range());
                dev.cmd_pipeline_barrier(
                    ctx.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_read],
                );
            }
            dev.end_command_buffer(ctx.cmd)?;
            dev.reset_fences(&[ctx.fence])?;
            let cmds = [ctx.cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            dev.queue_submit(self.queue, &submit, ctx.fence)?;
            self.wait_fence(ctx.fence)?;
        }
        Ok(())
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
        let bpp = format_bpp(tex.format) as usize;
        let expected = (w as usize).checked_mul(h as usize).and_then(|p| p.checked_mul(bpp));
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
                view = dev.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(tex.format)
                        .subresource_range(color_range()),
                    None,
                )?;
                let filter = if tex.sampler.linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
                let (addr, border_color) = map_sampler_address(&tex.sampler);
                sampler = dev.create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(filter)
                        .min_filter(filter)
                        .address_mode_u(addr)
                        .address_mode_v(addr)
                        .address_mode_w(addr)
                        .border_color(border_color),
                    None,
                )?;

                // Write into the slot the shaders declared — one COMBINED_IMAGE_SAMPLER (zink) or the
                // SAMPLED_IMAGE + SAMPLER pair — sharing the resident cache's write path.
                self.write_texture_descriptor(slot, view, sampler);
                Ok(TextureGpu { staging, staging_mem, image, image_mem, view, sampler, width: w, height: h })
            }
        };
        build().map_err(|e| {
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
            e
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
        let mut pool = vk::DescriptorPool::null();
        // Track every UBO buffer/memory in Vecs (ABI 0.14 multi-UBO) so the outer error path frees them
        // all; on success FrameDescriptors owns the equivalent UniformGpu Vec (handles are Copy, so the
        // tracking Vecs just drop without a double-free).
        let mut ubo_bufs: Vec<vk::Buffer> = Vec::new();
        let mut ubo_mems: Vec<vk::DeviceMemory> = Vec::new();
        let mut ssbo_buf = vk::Buffer::null();
        let mut ssbo_mem = vk::DeviceMemory::null();
        let mut build = || -> R<FrameDescriptors> {
            unsafe {
                // Pool sizes come from the REFLECTED types, not from what this draw happens to
                // forward: the layouts we allocate from declare everything the shaders declare
                // (a COMBINED_IMAGE_SAMPLER for zink, an image + a sampler for the split shape),
                // and `vkAllocateDescriptorSets` fails OUT_OF_POOL_MEMORY if the pool lacks a size
                // for a declared type — even one nothing is ever written into.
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
                // ONE allocate for every set the layout declares — gap indices included, since they
                // come from the shared EMPTY layout — so the record path binds the whole run in a
                // single `cmd_bind_descriptor_sets` at first_set 0.
                let sets = dev.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(set_layouts),
                )?;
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
                             what: &str|
                 -> Option<vk::DescriptorSet> {
                    let Some(set_ix) = sig.buffer_set(ty, binding) else {
                        if desc_report_due() {
                            log::error!(
                                "[DESC] UNMATCHED {what} binding={binding}: no {ty:?} declared in any set — dropped"
                            );
                        }
                        return None;
                    };
                    match sets.get(set_ix as usize) {
                        Some(&d) => Some(d),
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
                let mut written_bufs: Vec<(vk::DescriptorType, u32)> = Vec::new();
                let mut ubos: Vec<UniformGpu> = Vec::with_capacity(uniforms.len());
                for u in uniforms {
                    let buf = dev.create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(u.bytes.len() as u64)
                            .usage(vk::BufferUsageFlags::UNIFORM_BUFFER)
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
                    let ptr = dev.map_memory(mem, 0, u.bytes.len() as u64, vk::MemoryMapFlags::empty())?;
                    std::ptr::copy_nonoverlapping(u.bytes.as_ptr(), ptr as *mut u8, u.bytes.len());
                    dev.unmap_memory(mem);
                    // Owned from here on, so skipping the write below can never leak the buffer.
                    ubos.push(UniformGpu { buffer: buf, mem });
                    if let Some(dst) = route(&sets, vk::DescriptorType::UNIFORM_BUFFER, u.binding, "ubo") {
                        let binfo = [vk::DescriptorBufferInfo::default()
                            .buffer(buf)
                            .offset(0)
                            .range(u.bytes.len() as u64)];
                        let writes = [vk::WriteDescriptorSet::default()
                            .dst_set(dst)
                            .dst_binding(u.binding)
                            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                            .buffer_info(&binfo)];
                        dev.update_descriptor_sets(&writes, &[]);
                        written_bufs.push((vk::DescriptorType::UNIFORM_BUFFER, u.binding));
                    }
                }

                // SSBO next — identical to the UBO block but STORAGE_BUFFER, read-only, bound at offset 0
                // (sidesteps minStorageBufferOffsetAlignment). No barrier: host-coherent + read-only.
                let ssbo = if let Some(s) = storage {
                    ssbo_buf = dev.create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(s.bytes.len() as u64)
                            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                            .sharing_mode(vk::SharingMode::EXCLUSIVE),
                        None,
                    )?;
                    let req = dev.get_buffer_memory_requirements(ssbo_buf);
                    ssbo_mem = dev.allocate_memory(
                        &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(
                            self.find_mem(
                                req.memory_type_bits,
                                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                            )?,
                        ),
                        None,
                    )?;
                    dev.bind_buffer_memory(ssbo_buf, ssbo_mem, 0)?;
                    let ptr = dev.map_memory(ssbo_mem, 0, s.bytes.len() as u64, vk::MemoryMapFlags::empty())?;
                    std::ptr::copy_nonoverlapping(s.bytes.as_ptr(), ptr as *mut u8, s.bytes.len());
                    dev.unmap_memory(ssbo_mem);
                    // Same routing as the UBO: the set the shaders declared this binding in.
                    if let Some(dst) = route(&sets, vk::DescriptorType::STORAGE_BUFFER, s.binding, "ssbo") {
                        let binfo = [vk::DescriptorBufferInfo::default()
                            .buffer(ssbo_buf)
                            .offset(0)
                            .range(s.bytes.len() as u64)];
                        let writes = [vk::WriteDescriptorSet::default()
                            .dst_set(dst)
                            .dst_binding(s.binding)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&binfo)];
                        dev.update_descriptor_sets(&writes, &[]);
                        written_bufs.push((vk::DescriptorType::STORAGE_BUFFER, s.binding));
                    }
                    Some(StorageGpu { buffer: ssbo_buf, mem: ssbo_mem })
                } else {
                    None
                };

                // Seal every DECLARED buffer binding the wire did not carry with a zeroed 256-byte
                // buffer. Same rule as the sampler padding above: a descriptor the shaders declare
                // and read but nothing writes is undefined, and the recycled pool memory makes that
                // "undefined" the previous draw's buffer — a wrong MVP or a wrong colour block that
                // varies frame to frame. Zeros are the deterministic, debuggable default.
                for r in sig.res.clone() {
                    if !matches!(
                        r.ty,
                        vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER
                    ) || written_bufs.contains(&(r.ty, r.binding))
                    {
                        continue;
                    }
                    let Some(&dst) = sets.get(r.set as usize) else { continue };
                    let usage = if r.ty == vk::DescriptorType::UNIFORM_BUFFER {
                        vk::BufferUsageFlags::UNIFORM_BUFFER
                    } else {
                        vk::BufferUsageFlags::STORAGE_BUFFER
                    };
                    const SEAL_BYTES: u64 = 256;
                    let buf = dev.create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(SEAL_BYTES)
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
                    let ptr = dev.map_memory(mem, 0, SEAL_BYTES, vk::MemoryMapFlags::empty())?;
                    std::ptr::write_bytes(ptr as *mut u8, 0, SEAL_BYTES as usize);
                    dev.unmap_memory(mem);
                    // Owned by `ubos` so the frame's teardown frees it exactly once.
                    ubos.push(UniformGpu { buffer: buf, mem });
                    let binfo = [vk::DescriptorBufferInfo::default()
                        .buffer(buf)
                        .offset(0)
                        .range(SEAL_BYTES)];
                    let writes = [vk::WriteDescriptorSet::default()
                        .dst_set(dst)
                        .dst_binding(r.binding)
                        .descriptor_type(r.ty)
                        .buffer_info(&binfo)];
                    dev.update_descriptor_sets(&writes, &[]);
                    written_bufs.push((r.ty, r.binding));
                }

                // Textures: forwarded texture `i` goes to reflected sampler slot `i`. BOTH SIDES SORT
                // BY (set, binding) — the guest emits its textures in ascending (set, binding) order,
                // `sampler_slots()` returns the declarations in that same order, and index `i` is the
                // only thing that ties them together, because the wire carries no set index. This is
                // what replaces `tex_binding + 2i`: zink's combined samplers are consecutive by ONE.
                let slots = sig.sampler_slots();
                // *** NEVER BIND A SET WITH A DECLARED-BUT-UNWRITTEN SAMPLER. ***
                // The layouts allocated above declare everything the SHADERS declare; the loop below
                // writes only what the WIRE carried. A slot past `textures.len()` was therefore left
                // untouched, and Vulkan leaves an unwritten descriptor a shader statically uses
                // UNDEFINED. The pool is created and destroyed per frame, so the driver hands back
                // recycled descriptor memory: the "undefined" content is literally the PREVIOUS
                // draw's image view. That is the whole item-6 tail — a full-screen background quad
                // sampling the dock's 70x1051 FBO stretched over 1920x1080, the clock's glyph slot
                // reading coloured noise in one session and a solid black block in the next, all
                // from one build. Pad the list so EVERY declared slot gets a real, deterministic
                // write; an opaque-white 1x1 is the same benign default the guest ICD and
                // `resolve_resid_textures` already substitute, and the resident cache uploads it
                // exactly once for the whole session.
                static WHITE_1X1: [u8; 4] = [255, 255, 255, 255];
                let want = slots.len().min(MAX_TEXTURES);
                let padded: Vec<Texture<'_>> = if textures.len() < want {
                    if desc_report_due() {
                        log::error!(
                            "[DESC] SHORT texture list: {} forwarded vs {} declared sampler slot(s) \
                             — padding with 1x1 white (an unwritten slot would sample the previous \
                             draw's texture)",
                            textures.len(),
                            slots.len()
                        );
                    }
                    let mut v = textures.to_vec();
                    v.resize(
                        want,
                        Texture {
                            width: 1,
                            height: 1,
                            rgba: &WHITE_1X1,
                            format: vk::Format::R8G8B8A8_UNORM,
                            sampler: SamplerCfg::default(),
                        },
                    );
                    v
                } else {
                    Vec::new()
                };
                let textures: &[Texture<'_>] = if padded.is_empty() { textures } else { &padded };
                let tex_slots: Vec<Option<TexSlot>> = (0..textures.len())
                    .map(|i| -> Option<TexSlot> {
                        let r = slots.get(i)?;
                        let set = *sets.get(r.set as usize)?;
                        let combined = r.ty == vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
                        // The split shape writes SAMPLED_IMAGE@b + SAMPLER@b+1; only take it when the
                        // shaders really declare that sampler, since writing an undeclared binding is
                        // a Vulkan error rather than a graceful degradation.
                        if !combined && !sig.declares_sampler(r.set, r.binding.saturating_add(1)) {
                            return None;
                        }
                        Some(TexSlot { set, binding: r.binding, combined })
                    })
                    .collect();
                if tex_slots.iter().any(|s| s.is_none()) && desc_report_due() {
                    let unmatched: Vec<usize> =
                        tex_slots.iter().enumerate().filter(|(_, s)| s.is_none()).map(|(i, _)| i).collect();
                    log::error!(
                        "[DESC] UNMATCHED texture(s) {unmatched:?} of {}: the shaders declare {} bindable sampler slot(s) — dropped",
                        textures.len(),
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
                    self.resolve_frame_textures(textures, &tex_slots)?;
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
        build().map_err(|e| {
            unsafe {
                for b in &ubo_bufs {
                    dev.destroy_buffer(*b, None);
                }
                for m in &ubo_mems {
                    dev.free_memory(*m, None);
                }
                if ssbo_buf != vk::Buffer::null() {
                    dev.destroy_buffer(ssbo_buf, None);
                }
                if ssbo_mem != vk::DeviceMemory::null() {
                    dev.free_memory(ssbo_mem, None);
                }
                if pool != vk::DescriptorPool::null() {
                    dev.destroy_descriptor_pool(pool, None); // frees the set
                }
            }
            e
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
    ) -> R<()> {
        let dev = &self.device;
        unsafe {
            dev.reset_command_pool(ss.pool, vk::CommandPoolResetFlags::empty())?;
            dev.begin_command_buffer(
                ss.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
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
            // Item-6 gate 6: seed the color image with the render target's CURRENT contents so the
            // pass can LOAD them and this segment's draws land on top. The pixels are already in
            // `ss.readback`'s persistent mapping (staged + flushed by the caller), so this is a plain
            // buffer→image copy, tightly packed (row length / image height 0 ⇒ they track the extent).
            if matches!(load, PassLoad::Preload(_)) {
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
                    .buffer_offset(0)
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
                    ss.readback,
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
            let color_clear = vk::ClearValue { color: vk::ClearColorValue { float32: bg } };
            let depth_clear = vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
            };
            let clears_depth = [color_clear, depth_clear];
            let clears_color = [color_clear];
            // Keyed off the RENDER PASS's attachment set (`with_depth`), not off whether the scratch
            // happens to own a depth image: PASS RESIDENCY attaches depth lazily and keeps it for the
            // whole target, so a depth-less segment renders through the colour-only framebuffer even
            // when a depth attachment exists alongside it.
            let clears: &[vk::ClearValue] = if with_depth { &clears_depth } else { &clears_color };
            dev.cmd_begin_render_pass(
                ss.cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    })
                    .clear_values(clears),
                vk::SubpassContents::INLINE,
            );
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
                            dev.cmd_bind_vertex_buffers(ss.cmd, 0, &[gg.vbo], &[0]);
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
                        let vp = if d.viewport[2] > 0.0 {
                            vk::Viewport {
                                x: d.viewport[0],
                                y: d.viewport[1],
                                width: d.viewport[2],
                                height: d.viewport[3],
                                min_depth: 0.0,
                                max_depth: 1.0,
                            }
                        } else {
                            full_viewport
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
                        if indexed {
                            dev.cmd_draw_indexed(
                                ss.cmd,
                                d.count,
                                inst,
                                d.first,
                                d.vertex_offset,
                                0,
                            );
                        } else {
                            dev.cmd_draw(ss.cmd, d.count, inst, d.first, 0);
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
            // PASS RESIDENCY: only the segment that CLOSES the guest render pass reads the frame back
            // out of the device. A mid-pass segment leaves it in the image (already in the pass's
            // final TRANSFER_SRC_OPTIMAL, ready for the next segment's barrier) and skips a full-frame
            // device→host copy — one of the four full-frame traversals every segment used to pay.
            if write_back {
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
                    ss.cmd,
                    ss.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst,
                    &[region],
                );
            }
            dev.end_command_buffer(ss.cmd)?;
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
        let loader = self
            .ext_mem_host
            .as_ref()
            .ok_or("VK_EXT_external_memory_host not supported")?;
        let align = self.host_ptr_align.max(1);
        if (ptr as usize as u64) % align != 0 {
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
        let type_index = (0..self.mem_props.memory_type_count)
            .find(|&i| {
                (hpp.memory_type_bits & (1 << i)) != 0
                    && self.mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            })
            .ok_or("no HOST_VISIBLE memory type compatible with the guest pointer")?;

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
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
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
    pub unsafe fn render_forwarded_zerocopy(
        &self,
        width: u32,
        height: u32,
        bg: [f32; 4],
        draw: &ForwardedDraw,
        guest_ptr: *mut u8,
    ) -> R<()> {
        const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
        // Zero-copy scanout is the bufferless present fast path (Fix D). A Phase-2b mesh draw would
        // need its vertex buffers uploaded + freed per submit anyway, so it goes through the copy
        // present path instead; reject it here rather than silently drop the geometry and render a
        // bufferless frame (which would be wrong output, not just slow). The device never routes a
        // command-list draw here, so this is defense-in-depth.
        if draw.geometry.is_some() {
            return Err("render_forwarded_zerocopy: geometry draws use the copy present path".into());
        }
        let size = (width as u64) * (height as u64) * 4;
        let key = (guest_ptr as usize, size);

        let mut throwaway = RenderScratch::new(&self.device);
        // Bufferless (geometry rejected above) ⇒ no forwarded resources ⇒ no descriptor signature.
        // Never a LOAD segment either: this DMAs straight into guest RAM, so there is no host image
        // to seed — the device routes LOAD-op cmdlists to the one-copy present path instead.
        let (render_pass, pipeline, layout) =
            self.pipeline_for(&mut throwaway, draw, FORMAT, None, false, false)?;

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
        let sk = scratch_key(0, width, height, FORMAT);
        let tick = self.scratch_tick.fetch_add(1, Ordering::Relaxed);
        let mut cache = self.scratch_cache.lock().unwrap_or_else(|e| e.into_inner());
        if !cache.contains_key(&sk) {
            self.make_room_for_scratch(&mut cache, size);
            let ss = self.build_sized_scratch(width, height, FORMAT)?;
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
        let mut imports = self.guest_imports.lock().unwrap_or_else(|e| e.into_inner());
        for (_, ig) in imports.drain() {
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
    fn build_sized_scratch(&self, width: u32, height: u32, format: vk::Format) -> R<SizedScratch> {
        // The colour attachment is built in the GUEST's own 4-byte channel order (RGBA8 or BGRA8), so
        // the readback bytes drop into the guest scanout as-is. Rendering a BGRA8 target as RGBA8
        // would swap R and B on every pixel — Ubuntu orange (#e95420) came out blue (#2054e9).
        let dev = &self.device;
        let size = width as u64 * height as u64 * 4;
        let mut sc = RenderScratch::new(dev);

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
                    // TRANSFER_DST (item-6 gate 6) so a LOAD segment can seed this image with the
                    // render target's current contents before the pass — a real LOAD_OP_LOAD needs
                    // the pixels physically in the image, not blended in afterwards on the CPU.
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

        // Success — transfer ownership out of the RAII guard so Drop won't free these objects.
        sc.disarm();
        Ok(SizedScratch {
            image,
            img_mem,
            view,
            // Both framebuffers (and the depth attachment) attach lazily — see `ensure_framebuffer`.
            framebuffer: vk::Framebuffer::null(),
            framebuffer_depth: vk::Framebuffer::null(),
            readback,
            rb_mem,
            rb_ptr,
            rb_coherent,
            pool,
            cmd,
            fence,
            size,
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
    fn ensure_framebuffer(
        &self,
        ss: &mut SizedScratch,
        render_pass: vk::RenderPass,
        with_depth: bool,
        width: u32,
        height: u32,
    ) -> R<vk::Framebuffer> {
        let dev = &self.device;
        if !with_depth {
            if ss.framebuffer == vk::Framebuffer::null() {
                let views = [ss.view];
                ss.framebuffer = unsafe {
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
                        .samples(vk::SampleCountFlags::TYPE_1)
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
            let views = [ss.view, ss.depth_view];
            ss.framebuffer_depth = unsafe {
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
        let sig = desc_sig_of(draw);
        let (render_pass, pipeline, _layout) =
            self.pipeline_for(&mut sc, draw, format, sig.as_ref(), false, false)?;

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
            gpu.render_forwarded_zerocopy(w, h, bg, &draw, raw)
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
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8 },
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
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
        let draw = ForwardedDraw {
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
                }],
                tex_binding: 0,
                uniforms: vec![],
                storage: None,
                raster_flags: 0,
                color_write_mask: 0xf,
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
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 8 },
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
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
        let draw = ForwardedDraw {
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
                uniforms: vec![],
                storage: None,
                raster_flags: 0,
                color_write_mask: 0xf,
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
            DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0, 0.0, hw, h as f32], scissor: [0; 4] },
            // Right half: green quad (same 6 indices + vertex_offset 4 → vertices 4..7).
            DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 4, viewport: [hw, 0.0, hw, h as f32], scissor: [0; 4] },
        ];
        let draw = ForwardedDraw {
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
                uniforms: vec![],
                storage: None,
                raster_flags: 0,
                color_write_mask: 0xf,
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
            VertexAttr { location: 0, format: V::R32G32B32_SFLOAT, offset: 0 },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 12 },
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
            DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] },
            DrawCmd { count: 3, instance_count: 1, first: 3, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] },
        ];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let center = |depth: Option<DepthState>| -> [u8; 4] {
            let draw = ForwardedDraw {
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
                    uniforms: vec![],
                    storage: None,
                    raster_flags: 0,
                    color_write_mask: 0xf,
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
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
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
                    uniforms: vec![],
                    storage: None,
                    raster_flags: 0,
                    color_write_mask: 0xf,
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
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8 },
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
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
        let draw = ForwardedDraw {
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
                }],
                tex_binding: 0,
                uniforms: vec![],
                storage: None,
                raster_flags: 0,
                color_write_mask: 0xf,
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
        let quad_px = (w * h / 4) as u32;
        for (name, n) in [("red", red), ("green", green), ("blue", blue), ("white", white)] {
            assert!(
                n > quad_px / 2,
                "texel colour {name} must fill ~a quadrant ({n}/{quad_px}); texture not sampled?"
            );
        }
        eprintln!("forwarded_texture_samples_onto_a_quad: OK (r={red} g={green} b={blue} w={white})");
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
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8 },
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
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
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
            }];
            let draw = ForwardedDraw {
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
                    uniforms: vec![],
                    storage: None,
                    raster_flags: 0,
                    color_write_mask: 0xf,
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
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 8 },
        ];
        // A small red triangle (pos vec2 + color vec3), stride 20.
        let tri: [[f32; 5]; 3] =
            [[0.0, -0.3, 1.0, 0.0, 0.0], [-0.3, 0.3, 1.0, 0.0, 0.0], [0.3, 0.3, 1.0, 0.0, 0.0]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let centroid_x = |off: [f32; 4]| -> f32 {
            let ubo: Vec<u8> = off.iter().flat_map(|f| f.to_le_bytes()).collect();
            let draw = ForwardedDraw {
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
                    uniforms: vec![UniformBlock { binding: 0, bytes: &ubo }],
                    storage: None,
                    raster_flags: 0,
                    color_write_mask: 0xf,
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
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 8 },
        ];
        let tri: [[f32; 5]; 3] =
            [[0.0, -0.3, 1.0, 0.0, 0.0], [-0.3, 0.3, 1.0, 0.0, 0.0], [0.3, 0.3, 1.0, 0.0, 0.0]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let centroid_x = |off: [f32; 4]| -> f32 {
            let ssbo: Vec<u8> = off.iter().flat_map(|f| f.to_le_bytes()).collect();
            let draw = ForwardedDraw {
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
                    uniforms: vec![],
                    storage: Some(StorageBlock { binding: 0, bytes: &ssbo }),
                    raster_flags: 0,
                    color_write_mask: 0xf,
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
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 },
            VertexAttr { location: 1, format: V::R32G32B32_SFLOAT, offset: 8 },
        ];
        let tri: [[f32; 5]; 3] =
            [[0.0, -0.3, 1.0, 0.0, 0.0], [-0.3, 0.3, 1.0, 0.0, 0.0], [0.3, 0.3, 1.0, 0.0, 0.0]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        // Returns the (x, y) centroid of the lit triangle for a given UBO x-offset + SSBO y-offset.
        let centroid = |ux: f32, sy: f32| -> (f32, f32) {
            let ubo: Vec<u8> = [ux, 0.0, 0.0, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
            let ssbo: Vec<u8> = [0.0, sy, 0.0, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
            let draw = ForwardedDraw {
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
                    uniforms: vec![UniformBlock { binding: 0, bytes: &ubo }],
                    storage: Some(StorageBlock { binding: 1, bytes: &ssbo }),
                    raster_flags: 0,
                    color_write_mask: 0xf,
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
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8 },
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
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let render = |off: [f32; 4]| -> Frame {
            let ubo: Vec<u8> = off.iter().flat_map(|f| f.to_le_bytes()).collect();
            let draw = ForwardedDraw {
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
                    }],
                    tex_binding: 1, // image@1, sampler@2 — composes with the UBO@0
                    uniforms: vec![UniformBlock { binding: 0, bytes: &ubo }],
                    storage: None,
                    raster_flags: 0,
                    color_write_mask: 0xf,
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
        let quad_px = (w * h / 4) as u32;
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
        let attrs = [VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 }];
        let tri: [[f32; 2]; 3] = [[0.0, -0.6], [-0.6, 0.6], [0.6, 0.6]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
        let (w, h) = (128u32, 128u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let lit = |rf: u32| -> u32 {
            let draw = ForwardedDraw {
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
                    uniforms: vec![],
                    storage: None,
                    raster_flags: rf,
                    color_write_mask: 0xf,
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
        let attrs = [VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 }];
        // A big centred triangle so the centre pixel is definitely covered.
        let tri: [[f32; 2]; 3] = [[0.0, -0.8], [-0.8, 0.8], [0.8, 0.8]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
        let (w, h) = (64u32, 64u32);
        let bg = [1.0, 0.0, 0.0, 1.0]; // red background

        let centre = |rf: u32| -> [u8; 4] {
            let draw = ForwardedDraw {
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
                    uniforms: vec![],
                    storage: None,
                    raster_flags: rf,
                    color_write_mask: 0xf,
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
        let attrs = [VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 }];
        let tri: [[f32; 2]; 3] = [[0.0, -0.8], [-0.8, 0.8], [0.8, 0.8]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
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
                uniforms: vec![],
                storage: None,
                raster_flags: additive,
                color_write_mask: 0xf,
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
        let attrs = [VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 }];
        let tri: [[f32; 2]; 3] = [[0.0, -0.8], [-0.8, 0.8], [0.8, 0.8]];
        let verts: Vec<u8> = tri.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let draws = [DrawCmd { count: 3, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
        let (w, h) = (64u32, 64u32);
        let bg = [1.0, 0.0, 0.0, 1.0]; // red background

        let centre = |rf: u32| -> [u8; 4] {
            let draw = ForwardedDraw {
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
                    uniforms: vec![],
                    storage: None,
                    raster_flags: rf,
                    color_write_mask: 0xf,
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
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8 },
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
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
        let (w, h) = (64u32, 64u32);
        let bg = [0.0, 0.0, 0.0, 1.0];

        let sample = |cfg: SamplerCfg| -> ([u8; 4], [u8; 4]) {
            let draw = ForwardedDraw {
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
                    textures: &[Texture { width: 1, height: 1, rgba: &red_px, format: vk::Format::R8G8B8A8_UNORM, sampler: cfg }],
                    tex_binding: 0,
                    uniforms: vec![],
                    storage: None,
                    raster_flags: 0,
                    color_write_mask: 0xf,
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
        let border = SamplerCfg {
            linear: false,
            repeat: false,
            clamp_to_border: true,
            border: sampler_flags::BORDER_OPAQUE_WHITE as u8,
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
            VertexAttr { location: 0, format: V::R32G32_SFLOAT, offset: 0 },
            VertexAttr { location: 1, format: V::R32G32_SFLOAT, offset: 8 },
        ];
        let quad: [[f32; 4]; 4] =
            [[-1.0, -1.0, 0.0, 0.0], [1.0, -1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0], [-1.0, 1.0, 0.0, 1.0]];
        let verts: Vec<u8> = quad.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_data: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let red: [u8; 4] = [255, 0, 0, 255];
        let blue: [u8; 4] = [0, 0, 255, 255];
        let draws = [DrawCmd { count: 6, instance_count: 1, first: 0, vertex_offset: 0, viewport: [0.0; 4], scissor: [0; 4] }];
        let (w, h) = (64u32, 64u32);
        let bg = [0.0, 0.0, 0.0, 1.0];
        let nearest = SamplerCfg { linear: false, repeat: false, ..Default::default() };
        let textures = [
            Texture { width: 1, height: 1, rgba: &red, format: vk::Format::R8G8B8A8_UNORM, sampler: nearest },
            Texture { width: 1, height: 1, rgba: &blue, format: vk::Format::R8G8B8A8_UNORM, sampler: nearest },
        ];
        let draw = ForwardedDraw {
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
                uniforms: vec![],
                storage: None,
                raster_flags: 0,
                color_write_mask: 0xf,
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
}
