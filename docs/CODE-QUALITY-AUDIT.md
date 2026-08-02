# Code-quality audit — every provisional, risky or unfinished path in the tree

Goal this serves, verbatim from the owner: *"analiza todo el codigo de infinigpu y relacionados en
detalle y aplica las mejores practicas y micro optimizaciones para ser un producto de calidad. Revisa
que no exista ninguna pieza de codigo con parches o codigo 'temporal' o 'esta hecho por ahora'. Que
todo el codigo sea codigo final"* — and the clarification: *"no quiero nada temporal, chanchuyos,
patches o cosas por el estilo"*.

**What counts as done.** A finding closes when the code is final — either the behaviour is fully
implemented, or the limit is genuine (a wire/ABI limit, a hardware limit) and the code *announces* it
instead of silently doing the wrong thing. A silent wrong answer is the failure mode this audit exists
to remove: in a GPU stack it renders plausible-looking wrong pixels, which costs far more to chase than
a loud refusal. "Announced" is a legitimate end state; "quietly degraded" never is. Where a fix needs
an ABI bump, that is written down as a feature with its wire change, not left as a TODO.

**One end state is ruled out.** Several findings below offer "or retract the advertisement" as the
cheap alternative to implementing something — report `maxColorAttachments = 1`, drop
`EXT_vertex_attribute_divisor`, lower `maxDescriptorSetStorageBuffers` to what the wire carries. The
owner has ruled that out: **OpenGL 3.1+ is the target and is not negotiable** (2026-07-28, verbatim:
*"OpenGL 3.1+ no es discutible (no solo el GLES3, sino OpenGL 3.1+)"*). Every one of those limits sits
at or below a GL 3.1 minimum, so under-advertising forfeits the target. Close these by RAISING the
implementation, wire/ABI bump included — this codebase bumps `ABI_MINOR` routinely and gates on
`negotiated_minor`. Announcing a limitation is still a legitimate end state for things GL 3.1 does not
require (mipmap levels above the base, non-2D image types); it is not one for anything on the 3.1 list.

**Severities.** 🔴 `risk` — a guest can reach it and get memory disclosure, corruption or a hang.
🟡 `provisional` — works for what it was built for, documented as unfinished. 🔵 `polish` — dead
code, stale docs, naming.

**Duplicates.** Several findings describe the same defect from different angles (the audit ran as
independent passes that converged). They are kept separate and closed together, because each states a
consequence the others do not.

**Progress: 116/122 closed; exactly six findings remain open: A001, A008, A050, A111, A112 and A113.** A112 is the only open 🔴 finding. The historical `EGL_BAD_MATCH` capability change is present in the source, but its effectiveness on the target Zink→infinigpu stack remains **unverified**; it is not counted as a demonstrated prerequisite fix. A112 itself is **not closed**: Firefox must still produce a correct visible window with hardware WebRender. `LIBGL_ALWAYS_SOFTWARE=1` rendering correctly is a useful differential, not a passing hardware result. `MOZ_DISABLE_DMABUF=1` no longer changes the symptom and the earlier attribution to dma-buf is withdrawn. A117 and A118 fixed genuine descriptor-array and specialization-constant gaps but did not fix the remaining picture defect; A119 records the paths those investigations ruled out.

## Authoritative 116/122 baseline and executed evidence (2026-08-01)

This section is the current baseline when older narrative below conflicts with it. The denominator is the 122 numbered audit findings, not the component-table subtotals (which retain historical duplicate classifications). A heading is open only when it is one of these **exactly six** IDs:

| Open finding | Current verdict | Why it remains open / required closing evidence |
|---|---|---|
| A001 | **FAIL** | The negotiated wire still has the documented fixed-capacity design debt; completion requires the coordinated final implementation described at A001. |
| A008 | **FAIL** | The host device path still has the documented large implementation item; no executed closure evidence exists. |
| A050 | **FAIL** | Replay process isolation/lifecycle work described at A050 is not complete. |
| A111 | **FAIL** | The pixel/encode path described at A111 is still unfinished. |
| A112 | **FAIL** | Firefox/WebRender has not yet produced a correct visible hardware-rendered window. Fixing context creation is only a prerequisite. |
| A113 | **FAIL** | Glyph/damage blending has no complete graphical-oracle result proving closure. |

No seventh finding is implied by an **INFRA** cell below: INFRA means that this checkout/lab did not supply the hardware, VM, compositor or toolkit needed to decide a capability. Conversely, a unit test PASS does not close any of these six product findings unless its own closure criterion is met.

### Minimal EGL contract regression and positive control

`guest/diagnostics/egl_device_probe.c` is the minimal reproducible contract test. It chooses one GLES3 RGBA8 pbuffer config and runs, three times each, these context requests in increasing strictness:

1. GLES2 control: `{ EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE }`;
2. GLES3 control: `{ EGL_CONTEXT_MAJOR_VERSION_KHR, 3, EGL_CONTEXT_MINOR_VERSION_KHR, 0, EGL_NONE }`;
3. the formerly failing robust request: `{ EGL_CONTEXT_MAJOR_VERSION_KHR, 3, EGL_CONTEXT_MINOR_VERSION_KHR, 0, EGL_CONTEXT_OPENGL_ROBUST_ACCESS_EXT, EGL_TRUE, EGL_NONE }`.

It classifies the original failure explicitly as `EGL_BAD_MATCH`, rejects non-deterministic attempts, creates and binds a 16×16 pbuffer, submits a distinctive clear, checks the pixel with `glReadPixels`, and rejects llvmpipe, softpipe, lavapipe, swrast and every non-Zink renderer. A successful API return alone is therefore insufficient and software fallback cannot manufacture a PASS. Its final message also states that pbuffer swap does **not** prove Wayland, KMS or scanout.

Executed afresh on this host with an explicit Bash wrapper (so the process status is preserved):

```text
cc -std=c11 -O2 -Wall -Wextra -Werror ... guest/diagnostics/egl_device_probe.c ...
BUILD_EXIT=0
MESA_LOADER_DRIVER_OVERRIDE=zink ./egl_device_probe /dev/dri/card0
GLES2-control:                 PASS on attempts 1/2/3
GLES3-control:                 PASS on attempts 1/2/3
GLES3-Firefox-robust-EXT:      PASS on attempts 1/2/3
DRM device match:              INFRA (open(/dev/dri/card0): EACCES)
EGL/Zink render:               INFRA (GL_RENDERER=NVIDIA RTX A5000/PCIe/SSE2, not Zink)
PROBE_EXIT=1
```

This is a **positive control for the exact EGL attribute list**: the request is valid and the test can create it repeatedly on a conforming host EGL implementation. `PROBE_EXIT=1` is expected fail-closed behavior here, not an infinigpu product FAIL and not a PASS: the host run did not traverse the guest Zink→infinigpu stack, and the probe correctly refused to accept the native NVIDIA renderer as substitute evidence. The required guest run remains INFRA until it is executed against the infinigpu DRM node with Zink selected.

The one contract boundary associated with the historical `EGL_BAD_MATCH` is the generic Vulkan capability report in `guest/icd/infinigpu_physical_device.c::infinigpu_get_features`, consumed by Mesa/Zink when it decides which GLES/EGL contexts it can expose. There is no Firefox-, toolkit-, Mesa-vendor- or provider-specific branch in that boundary. The diagnostic adds no capability advertisement and no wire fields. Wire ABI remains **0.36**: Rust `ABI_MINOR=36` and `ABI_MIN_COMPAT_MINOR=36`, guest KMD minimum 36, and guest ICD current minor 36 (its compatibility floor remains 32). No ABI bump is claimed or required by this regression.

### Accumulated gates and evidence classification

The authoritative claim namespace is exactly `IG-G0-REPRO`, `IG-H1-KMS2D`,
`IG-H1-VK3D`, `IG-H2-SHARED`, `IG-P60-CADENCE` and `IG-P60-LATENCY`; definitions
and current bundle links live in [`scripts/capability_gate/GATES.md`](../scripts/capability_gate/GATES.md).
A bundle is invalidated by any commit/lockfile, ABI, ICD, replay, kernel, QEMU,
firmware or GPU-driver change. `FAIL` and `INFRA_ERROR` enable no claim.

| Check actually run | Result | Classification and scope |
|---|---|---|
| `python3 -m unittest discover -s scripts/capability_gate/tests -v` | 22 tests, all passed | **PASS** — seven-probe parser/verdict/bundle regression, including the original `EGL_BAD_MATCH` outcome after passing GLES2/GLES3 controls, software-renderer rejection and fail-closed INFRA handling; two source-contract regressions additionally require the guest/replay robustness claims to remain aligned and both guest/wire ABI minors to remain 0.36. |
| `cc ... -Werror ... egl_device_probe.c` | exit 0 | **PASS** — diagnostic builds strictly. |
| host `egl_device_probe /dev/dri/card0` | attribute controls pass; final nonzero | **INFRA** — no DRM permission and no Zink/infinigpu renderer; deliberately not converted to FAIL or PASS. |
| in-guest EGL/Zink probe on infinigpu | not run in this evidence pass | **INFRA** — required before declaring the EGL layer validated in this environment. |
| full seven-probe capability bundle (`identity`, EGL, GL, dEQP-GL31, CTS-3.1, GTK4, Qt6) | not run; required commands/hardware lab absent | **INFRA** — unit tests validate the gate, not the target system. |
| Firefox/WebRender visible correctness | prior hardware symptom remains | **FAIL** — A112 remains open. |

### Desktop evidence matrix — no cross-layer inference

A layer is PASS only with all four independent columns for that same run: renderer identity, DRM/native-buffer evidence, real host-GPU activity, and an application-appropriate graphical oracle. WSI/KMS success is never evidence that `eglCreateContext` accepted the robust request.

| Layer / client | Renderer identity | DRM / native buffer | Host GPU activity | Graphical oracle | Verdict |
|---|---|---|---|---|---|
| Headless Vulkan WSI regression | infinigpu ICD observed | synthetic/headless WSI only | replay GPU tests separately pass | acquire/present state assertions | **PASS for headless WSI only**; no EGL/KMS claim |
| Minimal EGL robust pbuffer on this host | NVIDIA renderer, explicitly not Zink | card0 open denied | not the infinigpu path | clear/readback contract cases pass | **INFRA for infinigpu** |
| Guest EGL robust pbuffer on infinigpu | not collected in this pass | not collected | not collected | probe not run | **INFRA** |
| GTK4 desktop | historical partial observations only | not paired into one evidence bundle | not paired | known prior visual defects | **FAIL / not demonstrated** |
| Qt6 desktop | no run supplied | no run supplied | no run supplied | no frame oracle supplied | **INFRA; not demonstrated** |
| Firefox + hardware WebRender (A112) | hardware WebRender prerequisite was observed historically | buffers reach compositor, but this alone is insufficient | prior activity does not prove correct pixels | window remains invisible on hardware path | **FAIL; A112 open** |

### Repository-state separation

Evidence provenance is recorded separately to avoid treating an outer checkout change as an infinigpu implementation change:

* **Nested infinigpu repository** (`/home/andres/lxd/repos/infinigpu`): branch `main`, 103 commits ahead of `origin/main` when re-inspected; **ten tracked files were modified**, and the untracked paths were `scripts/a5000-gate/`, `scripts/a5000_gate/`, `scripts/capability-gate/`, `scripts/capability_gate/` and `scripts/kms_oracle.py`. Those working-tree changes require their own review and are not silently counted as committed evidence.
* **Outer repository** (`/home/andres/lxd/repos`): its status separately showed a modified `docker-compose.yml` and untracked `.infinidev/`. The EGL diagnostic lives in the nested infinigpu tree; an outer diagnostic/status change does not prove the nested implementation changed.


| Component | Total | Closed | Open | 🔴 open |
|---|---:|---:|---:|---:|
| Guest ICD (the Vulkan driver inside the VM) | 30 | 22 | 8 | 0 |
| Guest KMD (the DRM kernel module) | 15 | 13 | 2 | 1 |
| Wire ABI and ring | 6 | 5 | 1 | 0 |
| Host device server (vfio-user PCI model) | 17 | 16 | 1 | 0 |
| Host replay (Vulkan execution on the real GPU) | 22 | 16 | 6 | 0 |
| Encode and viewer | 12 | 10 | 2 | 0 |
| Other crates | 5 | 4 | 1 | 0 |
| Guest Windows IDD | 1 | 0 | 1 | 0 |
| Deploy and packaging | 3 | 3 | 0 | 0 |
| Cross-cutting (build hygiene) | 1 | 1 | 0 | 0 |


## Guest ICD (the Vulkan driver inside the VM)

### [x] A063 — `guest/icd/infinigpu_cmd_buffer.c:238` — 🔴 risk · effort large

infinigpu_CmdBeginRendering reads `pRenderingInfo->pColorAttachments[0]` and nothing else; colour attachments 1..N-1 are discarded with no trace, no error, and no fallback.

**Why it is not final.** The condition is literally `if (pRenderingInfo->colorAttachmentCount >= 1)` and only index 0 is dereferenced, while the device advertises maxColorAttachments = 8 and maxFragmentOutputAttachments = 8 (infinigpu_physical_device.c:451/448). infinigpu_physical_device.c:422 concedes the mismatch in passing — "Deeper wire limits (one descriptor set, one UBO/SSBO, <=8 textures, one color target) are an M2 correctness matter". Every MRT path in GL 3.0 (glDrawBuffers with 2+ targets, deferred shading, GSK's offscreen pairs) therefore renders target 0 and leaves the rest holding whatever was there before, with the app told the write succeeded.

**Final code would be.** Either forward all attachments (colour_att becomes an array, ForwardedCmdListTail grows an attachment count and the host builds an N-target render pass), or — as the interim that is still honest — refuse the pass: when colorAttachmentCount > 1, log through IGPU_REFUSE and set cmd->color_att = NULL so the segment is a no-op, and clamp maxColorAttachments/maxFragmentOutputAttachments to 1 so no app is told MRT works.

**Design settled 2026-07-29 — build it, do not retract it.** The owner reaffirmed the GL 3.1 ruling
("nada de atajos … hay que construirlo"), so the interim in the paragraph above is off the table.
The design below is decided; what remains is writing it. It was scoped against the real code, and
the reason it is not already in the tree is size, not doubt: ~900 lines across eight files, most of
it in the host replay, on the hottest path in the stack.

**The invariant that keeps it safe.** `colorAttachmentCount == 1` must emit and decode
byte-for-byte what it does today. Every new field is therefore appended and zero-valued in the
single-target case, and every new host branch is entered only when the count is non-zero. A live
compositing desktop is a single-target workload; it must not be able to tell this landed.

**Wire (ABI 0.32).** `ForwardedCmdListTail` appends `extra_color_count: u32` (140 → 144 B). A
`ColorAttachmentWire` array of that many records follows the `TextureDescWire` array — with the
other fixed 4-aligned arrays, so a zero count leaves every later section byte-identical. The
record is 48 B, padding-free:

```text
res_id u32 · format u32 · width u32 · height u32 · row_pitch u32
flags u32 · blend_flags u32 · write_mask u32 · clear [f32;4]
```

- `res_id` is a `REGISTER_BLOB` id in the same `ResourceTable` space `sampler_flags::PIXELS_BY_RESID`
  textures use, resolved the same way (`backing_range` → `DmaTable::host_ptr`). **This is what keeps
  MRT out of the DRM uAPI**: the submit ioctl carries one `bo_handle`, which is attachment 0's, so
  the extras cannot use that channel and must not grow it.
- `format` is a `tex_format` tag, per attachment — a deferred G-buffer pairs an RGBA8 albedo with an
  fp16 normal target.
- `row_pitch == 0` ⇒ tightly packed, the `TextureDescWire::row_pitch` convention.
- `flags` carries `color_att_flags::CLEAR` (marker, not a sentinel clear colour — `(0,0,0,0)` is a
  legal clear). Absent ⇒ LOAD from the attachment's own guest pages, which is also the right answer
  for `DONT_CARE` (the `depth_flags::LOAD` rule).
- `blend_flags` and `write_mask` are **per attachment, and that is not optional**: the ICD
  advertises `independentBlend` (the cap that lifts zink off GL 1.5 — it cannot be retracted) and
  `glColorMaski` is core in GL 3.0. One shared equation for N targets would be the same
  advertise-without-honour defect one level down. Only the blend sub-fields of the `raster_flags`
  layout are read; cull, front face and depth clamp stay pipeline-wide.
- `MAX_EXTRA_COLOR_ATT = 7` (8 attachments total = the advertised `maxColorAttachments`). A larger
  count is rejected fail-closed.

Bump `ABI_MINOR`/`ABI_MIN_COMPAT_MINOR`, `IGPU_ABI_MINOR_MIN` and the ICD's two constants together —
see A002.

**Guest ICD.** `cmd->color_att` and the pass segment's copy become arrays of
`INFINIGPU_MAX_COLOR_ATT`, with per-attachment `clear_value`/`has_clear`; `infinigpu_state_differs`
must compare the new fields or two passes with different extras will share a segment. At submit,
each extra's `VkImage` memory is registered as a blob (`infinigpu_register_blob`, cached per image
exactly as the texture path caches its res_ids) and one record is emitted per attachment. The
mip/layer-0 drop rule and the `IGPU_UNIMPLEMENTED_ONCE` at `infinigpu_cmd_buffer.c:250` go away with
it.

**Host decode.** Add `extras_bytes` to the section total and carve after `texs_b`; reject
`extra_color_count > MAX_EXTRA_COLOR_ATT`, `flags & !color_att_flags::KNOWN`, a zero `res_id`, an
unknown `format`, and an extent that differs from the render target's (Vulkan renders one
framebuffer at one extent — a mismatch is malformed, not something to letterbox). Resolve each
`res_id` to a host pointer with the accessor `map_resource_pixels` already uses, and carry them as
`ForwardedDraw::extra_targets`.

**Host replay** — the bulk:

- `SizedScratch` gains `extras: Vec<ExtraSurface>` (image/mem/view, its MSAA twin when `samples > 1`,
  its format, and a readback buffer), built lazily like the depth attachment and keyed so they
  cannot evict the compositor's hot single-target surface.
- `build_render_pass` takes the extras' formats and builds its attachment/reference lists as `Vec`s
  instead of the current fixed arrays. Under MSAA every colour attachment needs its own resolve
  entry (`pResolveAttachments` must match `pColorAttachments` in length), so the order becomes
  `[msaa0, resolve0, msaa1, resolve1, …, depth]`; single-sample is `[color0, color1, …, depth]`.
- `ensure_framebuffer` builds the matching view list and records the extra count it was built for,
  rebuilding when it changes.
- `build_pipeline` emits N `PipelineColorBlendAttachmentState`s from each record's `blend_flags` and
  `write_mask`; `PipelineKey` gains the per-attachment `(format, blend_flags, write_mask)` list, or
  two passes differing only in target 1's blend silently share a pipeline.
- Clear values become a `Vec` in attachment order (the existing four-way `match` on
  `(msaa, with_depth)` collapses into it).
- Seed and write-back: an extra with no `CLEAR` is uploaded from its guest pages before the pass
  (the `Preload` path, per attachment); on `write_back` each extra is copied image → readback →
  guest pages, the same three steps attachment 0 takes.

**Tests.** A decode round-trip with two attachments of different formats and different blend/mask
words (proving the record placement and that neither is folded into the other), a rejection test per
validation rule above, and a GPU test (`#[ignore]`, like its siblings) that renders distinct colours
into two targets and reads both back — the one assertion that would have caught the original defect,
since today target 1 keeps its previous contents.

**Closed — MRT is implemented end to end (ABI 0.32), not retracted.** `ForwardedCmdListTail` carries
`extra_color_count` and a `ColorAttachmentWire` array; the ICD captures attachments 1..N at
`CmdBeginRendering`, restores them with the segment in `infinigpu_load_pass`, registers each one's
backing as a blob at submit and refuses the segment if any cannot be registered (rendering the rest
is the defect MRT removes); the pipeline now captures the blend equation and write mask PER
attachment, so `independentBlend` and `glColorMaski` are honoured rather than merely advertised; the
host decodes fail-closed on every guest word, builds an N-target render pass (interleaved
`[msaa0, resolve0, …]` under MSAA), keys the pipeline cache on the extras, seeds each LOADing
attachment from its own guest pages and writes all of them back. Proven by three C↔Rust conformance
tests (round trip, the single-target invariant byte for byte, and one rejection per validation rule)
and by `forwarded_two_colour_attachments_render_and_write_back_on_gpu`, which renders distinct
colours into two targets on the A5000 and asserts the per-attachment load-op and write mask.

### [x] A064 — `guest/icd/infinigpu_cmd_buffer.c:238` — 🟡 provisional · effort large

`infinigpu_CmdBeginRendering` reads `pRenderingInfo->pColorAttachments[0]` under `if (colorAttachmentCount >= 1)` and never looks at attachments 1..N-1; the whole recording/forwarding chain carries a single `color_att`.

**Why it is not final.** Only one of several legal cases is handled, silently. The driver advertises `maxColorAttachments = 8` and `maxFragmentOutputAttachments = 8` (infinigpu_physical_device.c:448,451), so zink exposes GL_MAX_DRAW_BUFFERS = 8 and any MRT pass (core since GL 2.0 / ARB_draw_buffers) is legal. The block comment at 240-263 carefully argues the mip/layer drop case but says nothing about the extra attachments.

**Final code would be.** Either extend the wire to carry N colour targets and forward each, or — the honest interim — clamp the advertised `maxColorAttachments`/`maxFragmentOutputAttachments` to 1 and IGPU_REFUSE a pass with `colorAttachmentCount > 1`, exactly as the driver's own doctrine ("advertise means implement", infinigpu_cmd_buffer.c:1214) requires. Today an MRT pass renders only into attachment 0 and the other targets keep whatever bytes they held, with no error anywhere.

**Closed by A063** — the same defect seen from the recording side; the wire, the ICD and the host
all carry N colour attachments now, so nothing is advertised that is not implemented.

### [x] A065 — `guest/icd/infinigpu_cmd_buffer.c:928` — 🟡 provisional · effort large

Twelve core-1.3 dynamic-state setters — CmdSetStencilTestEnable/Op/CompareMask/WriteMask/Reference, CmdSetDepthBias/DepthBiasEnable, CmdSetDepthBounds/DepthBoundsTestEnable, CmdSetLineWidth, CmdSetRasterizerDiscardEnable, CmdSetPrimitiveRestartEnable — are empty bodies that accept and discard the state.

**Why it is not final.** The comment at :919-927 admits it: "The rest are states this driver does not yet remote ... Accept them as no-ops ... Forwarding any of them faithfully (e.g. stencil) is follow-up work in the wire + replay." Two of these are not benign in the way the comment claims. Stencil is how Cogl, Skia and Firefox implement non-rectangular clipping, so a stencil-clipped draw paints outside its clip over the whole target. CmdSetRasterizerDiscardEnable(VK_TRUE) means 'produce no fragments at all' — ignoring it draws geometry the app explicitly asked to be discarded. Both are silent wrong pixels, not missing features. (CmdSetBlendConstants at :971 is the proof this class gets fixed properly once it bites.)

**Final code would be.** At minimum, record rasterizerDiscardEnable and primitiveRestartEnable — both are single bits with room in ForwardedCmdListTail::raster_flags/depth_flags and the host already honours per-pipeline flags — and add a stencil block (test enable, op, compare/write mask, reference) to the tail so the host can build a real stencil attachment. Anything still not forwarded should call IGPU_UNIMPLEMENTED_ONCE on first use rather than returning silently.


**Closed (ABI 0.33).** The two states that were never benign now ride the wire and reach the GPU.
`vkCmdSetStencilTestEnable`/`Op`/`CompareMask`/`WriteMask`/`Reference` record into the command buffer
and each marks its own `INFINIGPU_DYN_STENCIL_*` bit, resolved per state at submit against the bound
pipeline's `dynamic_mask` — per state, not as a block, because zink declares the reference and the
compare mask dynamic on every pipeline while leaving the ops static. `vkCmdSetRasterizerDiscardEnable`
records into `raster_flags2::RASTER_DISCARD`; `raster_flags` had no bits left since 0.21, hence the
new word. Host-side the depth attachment is now a PROBED depth+stencil format (`D32_SFLOAT_S8_UINT`,
falling back to `D24_UNORM_S8_UINT`) instead of the stencil-less `D32_SFLOAT`, `pDepthStencilState`
carries the real enable and both faces' ops, the three mask/reference values are DYNAMIC state (so a
nested clip stack does not fork the pipeline cache per nesting level), and `rasterizerDiscardEnable`
is set from the wire.

Proven, not asserted: `forwarded_stencil_clips_a_later_pass_on_gpu` writes a clip with
`ALWAYS`/`REPLACE` in one submit and tests it with `EQUAL` in the next, on the A5000 — the centre
turns green only when the clip survives the boundary, the corner must NOT (a green corner means the
test was dropped and the draw painted the whole target), and the no-residency control leaves the
centre red. `stencil_block_and_raster_flags2_round_trip_through_the_c_encoder` pins the bytes across
the C encoder with distinct per-face values.

`primitiveRestartEnable` is NOT part of this: it has ridden `input_flags` since ABI 0.30 and the host
already builds its input assembly from it. A second channel for one fact could only ever disagree
with the first, so `raster_flags2` bit 1 is deliberately left unused.

What is still accepted-and-dropped — depth bias, depth bounds, line width — now says at each
definition WHY it is inert here rather than being covered by one blanket "benign" claim: `.depthBounds`
and `.wideLines` are advertised FALSE, so a conformant app never sets them, and nothing this driver
renders draws the coplanar geometry polygon offset exists for.
### [x] A066 — `guest/icd/infinigpu_cmd_buffer.c:929` — 🟡 provisional · effort large

Twelve core-1.3 dynamic-state setters are empty bodies: stencil test-enable/op/compare-mask/write-mask/reference, depth-bias (+enable), depth-bounds (+test-enable), line width, and rasterizer-discard-enable.

**Why it is not final.** "The rest are states this driver does not yet remote... Accept them as no-ops: the host renders opaque geometry to the full target, so for content that doesn't depend on these they are benign... Forwarding any of them faithfully (e.g. stencil) is follow-up work in the wire + replay." The "benign" premise is contradicted three lines up in the same file: the scissor comment at 885-888 notes Cogl clips with the scissor "even when the region additionally needs stencil", so mutter's non-rectangular clips paint outside their clip with stencil dropped. `CmdSetRasterizerDiscardEnable(VK_TRUE)` being ignored is worse in kind — geometry the app asked to discard is rasterized into the target.

**Final code would be.** At minimum rasterizer-discard and the stencil group ride the wire (stencil fits the existing `depth_flags`/`raster_flags` bitfield pattern and the host already builds a depth attachment it can widen to depth-stencil); anything still not remotable calls `IGPU_UNIMPLEMENTED_ONCE` with its consequence, the way occlusion queries and texel buffers already do.


**Closed by A065** — the same two defects seen from the other reader's angle. The stencil group and
rasterizer discard are on the wire and honoured by the host; the states that remain no-ops each state
their own reason at their definition, which is what this finding asked for over the blanket claim.
### [x] A067 — `guest/icd/infinigpu_cmd_buffer.c:992` — 🔴 risk · effort medium

`infinigpu_CmdSetPrimitiveRestartEnable` is an empty body, and primitive restart appears nowhere on the wire (`grep -rn primitive.restart crates/infinigpu-abi crates/infinigpu-replay` returns nothing), so the host always replays with restart disabled.

**Why it is not final.** Listed in the block comment at line 919-927 as one of "the rest ... states this driver does not yet remote", with "Forwarding any of them faithfully ... is follow-up work in the wire + replay". It is not benign the way that comment claims: with restart enabled the index buffer contains the fixed sentinel (0xFFFF / 0xFFFFFFFF), and `infinigpu_draw_stream_span` (infinigpu_sync.c:684-696) treats every index as a real vertex index, so `need` becomes 65536 or 4294967296, blows the `vert_cap` check at sync.c:707 and the WHOLE SUBMIT is refused with VK_ERROR_UNKNOWN. GLES 3.0 — which this stack now advertises (item 9) — mandates primitive restart with a fixed index, so a conformant ES3 app that draws a restarted strip does not render slightly wrong, it hard-fails the queue submit.

**Final code would be.** Capture the enable (dynamic here + the pipeline's static `pInputAssemblyState->primitiveRestartEnable` in infinigpu_pipeline.c), add one bit to `ForwardedCmdListTail` alongside `topology`, set `primitive_restart_enable` on the host's `PipelineInputAssemblyStateCreateInfo` in infinigpu-replay, and teach `infinigpu_draw_stream_span` to skip the sentinel index instead of counting it as a vertex reference.

**Closed — primitive restart implemented end to end (ABI 0.30): captured statically from pInputAssemblyState and dynamically from CmdSetPrimitiveRestartEnable under the EDS1 rule, carried in the new input_flags word, applied to the host's PipelineInputAssemblyStateCreateInfo and keyed into the pipeline cache — and, crucially, the guest index-span scan now skips the sentinel instead of counting it as a vertex reference and refusing the whole submit**

### [x] A068 — `guest/icd/infinigpu_cmd_buffer.c:1537` — 🟡 provisional · effort large

All six VK_EXT_transform_feedback command entrypoints are empty function bodies while the extension is advertised in infinigpu_physical_device.c to satisfy Mesa's ES 3.0 `ver_3_0` gate.

**Why it is not final.** The comment states it outright: "They are safe no-ops for now … Actual xfb capture … is a wire+replay follow-up", and closes with "matching the driver's documented 'advertise the cap, forward the state later' pattern". An app that streams out vertices gets empty feedback buffers with no error — the exact advertise-without-honour failure the 0.25 `raster_samples` note (infinigpu_physical_device.c:508-520) records as "an unhonoured advertisement is not a no-op, it is a path change".

**Final code would be.** Capture the bound counter/output buffers and the Begin/End bracket, forward them with the command list, and have infinigpu-replay wrap the draw in vkCmdBegin/EndTransformFeedbackEXT and DMA the varyings back the way the SSBO path already does — gated by a test that asserts the captured varyings DIFFER from the not-captured case, in the same shape as `forwarded_msaa_resolves_and_differs_from_single_sample_on_gpu`.


**Closed (ABI 0.34) — the capture path shipped rather than the extension being retracted.** All six
entrypoints are real. `vkCmdBindTransformFeedbackBuffersEXT` records each buffer's GEM handle +
offset (not its `VkBuffer` — A114 proved a guest object named by a command buffer can be destroyed
before submit); `Begin`/`End` bracket the capture and merge both calls' counter buffers; the buffers
ride the wire as `REGISTER_BLOB` res_ids, which is what lets the host write the varyings into the
guest's OWN pages with no return channel — the same zero-copy path scanout writeback uses.

Host-side the segment's draws are wrapped in `vkCmdBegin`/`EndTransformFeedbackEXT`, the counters are
seeded so a paused capture resumes instead of restarting, and the results are copied back after the
one fence the submit waits. A submit that asks for capture on a device without
`VK_EXT_transform_feedback` is REFUSED — replaying it uncaptured is the bug being closed.

`vkCmdDrawIndirectByteCountEXT` is forwarded whole. Its vertex count is `counterValue / vertexStride`
and the counter was written BY THE GPU, so no correct CPU-side value exists at record time; the draw
carries a zero count plus `draw_flags::INDIRECT_BYTE_COUNT`, its parameters ride a side array (draws
are the hot path and this is rare), and the host issues the real command where the counter is live.
The decoder checks the pairing BOTH ways — a flagged draw with no record, or a record naming an
unflagged draw, fails the submit closed.

**A security bound found while building it.** The counter is the byte offset the GPU resumes writing
at, it is read by the GPU rather than by host code, and it lives in guest memory. Seeded verbatim, a
counter of `0xFFFFFFFF` makes the capture write that far past a host allocation — an out-of-bounds
device write chosen by an untrusted VM in a process serving other VMs. It is clamped to the matching
output buffer's size at the one place a bound can be applied: the seeding copy. This was not
theoretical — the GPU test's poisoned counter lost the device on the A5000 before the clamp existed.

`infinigpu_query.c`'s `numPrimitivesWritten` was corrected in the same change: a hardcoded `0`, right
while capture was a no-op, became the wrong answer the moment the varyings started landing.

Proven: `forwarded_transform_feedback_captures_varyings_on_gpu` captures 48 bytes (3 vertices x 16)
on the A5000 and asserts the bytes DIFFER from the not-captured control — which is the test A068 asked
for by name, and one a path that returns the buffer untouched cannot pass.
`transform_feedback_arrays_round_trip_through_the_c_encoder` pins the three trailing arrays across the
C encoder and checks that a record naming a draw that does not exist fails the decode closed.
### [x] A069 — `guest/icd/infinigpu_cmd_buffer.c:1546` — 🟡 provisional · effort large

All six VK_EXT_transform_feedback command entrypoints (CmdBindTransformFeedbackBuffersEXT, CmdBegin/EndTransformFeedbackEXT, CmdBegin/EndQueryIndexedEXT, CmdDrawIndirectByteCountEXT) have literally empty bodies `{ }`.

**Why it is not final.** The block comment at :1537 states it: "They are safe no-ops for now ... Actual xfb capture ... is a wire+replay follow-up." The extension is advertised as supported at infinigpu_physical_device.c:233 with .transformFeedback = true (:723), which is the repo's own definition of the worst-class bug. Consequence is a silent wrong answer, not a clean failure: glTransformFeedback/glDrawTransformFeedback report success and hand back an empty buffer, and infinigpu_query.c:48-50 then reports 'primitives written = 0' as if it were a measurement.

**Final code would be.** Record the bound counter/output buffers plus a begin/end marker in the command buffer, forward them in the command list, have the device server wrap the replayed draws in vkCmdBegin/EndTransformFeedbackEXT and DMA the varyings back over the same path the SSBO readback already uses. If that ships later, the correct interim is not an empty body — it is a body that raises vk_command_buffer_set_error(VK_ERROR_FEATURE_NOT_PRESENT) plus IGPU_UNIMPLEMENTED_ONCE, so the failure is visible instead of arriving as empty geometry.


**Closed by A068** — the same defect from the second reader's angle. The entrypoints are
implemented rather than made to fail loudly, which is the branch this finding named as preferable:
the extension is what satisfies Mesa's ES 3.0 gate, so retracting it would have lowered an advertised
level to close an advertise-vs-implement gap.
### [x] A070 — `guest/icd/infinigpu_cmd_buffer.c:1547` — 🟡 provisional · effort large

All six VK_EXT_transform_feedback command entrypoints (`CmdBindTransformFeedbackBuffersEXT`, `CmdBegin/EndTransformFeedbackEXT`, `CmdBegin/EndQueryIndexedEXT`, `CmdDrawIndirectByteCountEXT`) have empty bodies, while the extension is advertised in infinigpu_physical_device.c to satisfy Mesa's ver_3_0 gate.

**Why it is not final.** "They are safe no-ops for now... Actual xfb capture (binding the counter/output buffers, wrapping the draw in vkCmdBegin/EndTransformFeedbackEXT host-side, DMA-ing the varyings back like the SSBO path already does) is a wire+replay follow-up." This is a direct violation of the project's own "advertise == implement" rule (recorded in guest/icd/infinigpu_cmd_buffer.c:964 and the ICD practice notes): an app that streams out vertices gets silently untouched feedback buffers and `CmdDrawIndirectByteCountEXT` draws nothing at all, with no VkResult and no log anywhere.

**Final code would be.** Either the capture path is implemented end to end (counter/output buffers on the wire, host-side Begin/EndTransformFeedbackEXT around the replayed draws, varyings DMA'd back through the existing SSBO readback), or the entrypoints call `IGPU_UNIMPLEMENTED_ONCE("transform feedback", ...)` so the degradation is announced instead of invisible.


**Closed by A068** — the third independent report of the same gap. Both halves it offered are now
moot: the capture path IS implemented end to end, so there is no degradation left to announce.
### [x] A071 — `guest/icd/infinigpu_cmd_buffer.c:1566` — 🔴 risk · effort small

`infinigpu_CmdBeginQueryIndexedEXT` and `infinigpu_CmdEndQueryIndexedEXT` are empty bodies, justified by the comment "Query pools cannot be created at all (infinigpu_query.c refuses, on purpose and loudly)".

**Why it is not final.** That justification is factually stale and the code it excuses is now live: infinigpu_query.c's own header says "there are exactly two options: implement query pools, or ship a known crash... This file implements them", and `infinigpu_CreateQueryPool` (query.c:134) returns VK_SUCCESS — including for VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT (query.c:85-86 sizes it at 2 words). The indexed entrypoints are exactly the ones zink uses for xfb-stream / primitives-generated queries, and only `infinigpu_CmdEndQuery` (query.c:278) ever sets `pool->available[query] = true`. A query begun through the indexed path therefore never becomes available, and `infinigpu_GetQueryPoolResults` (query.c:308-312) returns VK_NOT_READY forever — a caller that passed VK_QUERY_RESULT_WAIT_BIT spins with no way out, on a path the file's own header exists to keep from crashing.

**Final code would be.** Both indexed entrypoints route to the same recorder as `infinigpu_CmdBeginQuery`/`CmdEndQuery` (carrying `index` so stream 0 is answered and non-zero streams report zero), so availability flips exactly as the non-indexed path does; and the stale comment at 1561-1564 is deleted.

**Closed — the indexed query pair routes to the same recorder as the plain pair (it lives in infinigpu_query.c now), so availability flips and GetQueryPoolResults stops reporting NOT_READY forever; the xfb stream is recorded at begin and a non-zero stream answers zero, which is its true value here; the stale 'query pools cannot be created at all' comment is gone**

### [x] A072 — `guest/icd/infinigpu_descriptor.c:115` — 🔴 risk · effort small

infinigpu_CreateSampler derives the entire filter state from one field: `s->linear = (pCreateInfo->magFilter == VK_FILTER_LINEAR)`. minFilter and mipmapMode are read nowhere in the ICD.

**Why it is not final.** `grep -n 'minFilter|mipmapMode' guest/icd/*.c` matches nothing outside the tests; infinigpu_private.h:389 documents the field as "magFilter == VK_FILTER_LINEAR" and stops there. The long comment above it justifies dropping addressModeW in detail and never mentions minFilter, so this is an omission rather than a decision. The common GL_TEXTURE_MIN_FILTER=LINEAR / GL_TEXTURE_MAG_FILTER=NEAREST sampler (and its inverse) is therefore replayed with the wrong filter on the axis that matters, which is aliasing on every minified texture.

**Final code would be.** Capture minFilter into its own `bool linear_min` and forward it as a second sampler_flags bit (INFINIGPU_SAMPLER_LINEAR_MIN) so the host sets magFilter/minFilter independently on its VkSampler — the same per-axis split ABI 0.21 already made for the U/V wrap modes. mipmapMode can stay unforwarded and documented as such, since the driver backs only level 0.

**Closed — ABI 0.29 splits minFilter from magFilter (sampler_flags::FILTER_MIN + LINEAR_MIN, marker-gated like the 0.21 per-axis wrap); captured in the ICD, emitted on the wire, applied at both host sampler sites, and folded into tex_key so two min filters cannot share a VkSampler**

### [x] A073 — `guest/icd/infinigpu_descriptor.c:453` — 🔴 risk · effort medium

VK_DESCRIPTOR_TYPE_STORAGE_BUFFER writes are stored into a single per-set slot (set->ssbo_buffer/offset/range/binding), unconditionally overwriting whatever was there, so a set holding two or more SSBOs keeps only the last one written.

**Why it is not final.** This is the one-of-several case the file already fixed for UBOs and did not fix here: infinigpu_ubo_slot (:384) keys UBOs by dstBinding into an 8-entry array precisely because "keeping only one collapses gl_Position" (infinigpu_private.h:411-413), while the SSBO arm four lines below writes bare scalars. maxPerStageDescriptorStorageBuffers and maxDescriptorSetStorageBuffers are both advertised as 1024 (infinigpu_physical_device.c:429/437). A shader with two SSBOs gets one of them bound — at whichever binding won the race — and reads the wrong data with no diagnostic.

**Final code would be.** Mirror the UBO path exactly: `#define INFINIGPU_MAX_SET_SSBOS 8`, a `struct infinigpu_desc_ssbo ssbos[]` + `ssbo_count` on the set, an `infinigpu_ssbo_slot(set, binding)` lookup, and a self-describing multi-SSBO block on the wire built the same way infinigpu_encode_forwarded_cmdlist already builds the multi-UBO block (infinigpu_forwarded.c:139-141).

**Closed — descriptor wave — first SSBO in a set wins; a second binding is dropped and reported**

### [x] A074 — `guest/icd/infinigpu_descriptor.c:457` — 🟡 provisional · effort medium

A descriptor set stores exactly ONE storage buffer — `set->ssbo_buffer/_offset/_range/_binding` are scalars, so a second STORAGE_BUFFER write at a different binding overwrites the first — and `infinigpu_snapshot_descriptors` (infinigpu_cmd_buffer.c:353-362) then keeps only the first bound set's.

**Why it is not final.** "the wire carries exactly one, so the first bound set holding one wins" (cmd_buffer.c:350). The UBO and texture sides both got per-binding slot arrays (`infinigpu_ubo_slot`, `infinigpu_tex_slot`); the SSBO side was left as the easy single case even though `VkDescriptorSetLayout` allows any number and the comment at 454 names DXVK structured SRVs and skinning palettes as the intended consumers. A shader declaring two storage blocks gets one of them bound at the wrong binding and the other zero-sealed by the host, silently.

**Final code would be.** `infinigpu_ssbo_slot(set, binding)` mirroring `infinigpu_ubo_slot`, an `INFINIGPU_MAX_SET_SSBOS` array in the snapshot, and a self-describing `[set][binding][len][bytes]` SSBO block on the wire (the same record shape the UBO block already uses).

**Closed — descriptor wave — the wire carries one SSBO, and the limit is now announced**

### [x] A075 — `guest/icd/infinigpu_descriptor.c:464` — 🔴 risk · effort medium

VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC and VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC fall into `default: break` in infinigpu_apply_descriptor, and CmdBindDescriptorSets' dynamicOffsetCount/pDynamicOffsets (infinigpu_cmd_buffer.c:1000) are never read — a dynamic UBO/SSBO binds nothing at all.

**Why it is not final.** The comments say it: "dynamic offsets from CmdBindDescriptorSets are unsupported this iteration" (:443) and "dynamic offsets are a follow-up" (:455). Meanwhile the device advertises maxDescriptorSetUniformBuffersDynamic = 8 and maxDescriptorSetStorageBuffersDynamic = 8 (infinigpu_physical_device.c:436/438), and infinigpu_GetDescriptorSetLayoutSupport (:87) reports supported = VK_TRUE for any layout including one built entirely from dynamic bindings. An app taking that at its word gets a shader reading an unbound uniform block with no error anywhere.

**Final code would be.** Handle both dynamic types in infinigpu_apply_descriptor exactly like their static siblings, record the per-set dynamic offsets from CmdBindDescriptorSets in the command buffer, and add them to the UBO/SSBO offset in the submit-time gather. If that is deferred, report maxDescriptorSet{Uniform,Storage}BuffersDynamic = 0 and maxPerStageDescriptor*Dynamic = 0 so a layout using them is rejected by GetDescriptorSetLayoutSupport rather than accepted and ignored.

**Closed — dynamic UBO/SSBO descriptors are implemented end to end: the layout records its dynamic bindings in ascending order (the order pDynamicOffsets is consumed in, which is a property of the layout, not of what was written), the set holds a ref to it, CmdBindDescriptorSets places each offset on the matching slot, and the capture adds it to the buffer offset — so a rebind at a different offset also splits the draw segment**

### [x] A076 — `guest/icd/infinigpu_descriptor.c:464` — 🔴 risk · effort medium

`infinigpu_apply_descriptor`'s `default:` arm silently drops UNIFORM_BUFFER_DYNAMIC, STORAGE_BUFFER_DYNAMIC, STORAGE_IMAGE and texel-buffer descriptors, and `infinigpu_CmdBindDescriptorSets` (infinigpu_cmd_buffer.c:1000-1022) ignores `dynamicOffsetCount`/`pDynamicOffsets` completely — the parameters are never read.

**Why it is not final.** Marked "not forwarded yet" at line 465 and "dynamic offsets ... are a follow-up" at line 455. The combination is a silent wrong answer for a very ordinary Vulkan guest: an engine that binds its per-object UBO as UNIFORM_BUFFER_DYNAMIC gets NOTHING captured at that binding, the host's zero-seal writes a zeroed descriptor, and the shader reads an all-zero MVP — geometry collapses to a point with no error on any layer. Unlike compute pipelines, texel buffers and occlusion queries, this path has no `IGPU_UNIMPLEMENTED_ONCE` to announce itself.

**Final code would be.** The two dynamic buffer types are captured like their non-dynamic siblings, `CmdBindDescriptorSets` records `pDynamicOffsets` per set and the submit adds them to the captured buffer offset; anything still unsupported (STORAGE_IMAGE) calls `IGPU_UNIMPLEMENTED_ONCE` with its consequence instead of falling out of a bare `default:`.

**Closed — descriptor wave — default: reports the dropped type, once per type**

### [x] A077 — `guest/icd/infinigpu_descriptor.c:465` — 🟡 provisional · effort medium

`infinigpu_apply_descriptor`'s `default: break;` silently discards writes of VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, STORAGE_BUFFER_DYNAMIC, STORAGE_IMAGE and INPUT_ATTACHMENT.

**Why it is not final.** The comment on the arm is literally "not forwarded yet", and the UBO arm above says "dynamic offsets from CmdBindDescriptorSets are unsupported this iteration". Meanwhile the limits block advertises `maxDescriptorSetUniformBuffersDynamic = 8`, `maxDescriptorSetStorageBuffersDynamic = 8`, `maxPerStageDescriptorStorageImages = 1024` and `maxPerStageDescriptorInputAttachments = 1024` (infinigpu_physical_device.c:436-441).

**Final code would be.** Report 0 for the dynamic/storage-image/input-attachment limits so no client can legally build such a set, and IGPU_REFUSE (or at minimum IGPU_TRACE + a perf counter) on a write whose type this arm cannot represent. A descriptor the app was told it could bind and that the driver then drops without a word is the same silent-wrong-pixel class the VkBufferView refusal in infinigpu_image.c:318-330 was written to avoid.

**Closed — descriptor wave — same**

### [x] A078 — `guest/icd/infinigpu_descriptor.c:475` — 🔴 risk · effort medium

infinigpu_UpdateDescriptorSets applies exactly one descriptor per VkWriteDescriptorSet — it passes wr->pImageInfo/wr->pBufferInfo (element 0) and wr->dstBinding, ignoring wr->descriptorCount > 1 and wr->dstArrayElement entirely; descriptorCopyCount/pDescriptorCopies are discarded outright at :484-486.

**Why it is not final.** The guard is `if (!set || wr->descriptorCount == 0) continue;` followed by a single unlooped call, so a write of `sampler2D tex[4]` in one call binds element 0 and leaves 1-3 unbound. The header comment at :404 describes the behaviour as "array elements collapse onto the binding (last wins)" — but on this path it is *first* wins, so even the documented approximation does not match the code. The copy path is dismissed with "unused by the apps we forward today", which is a statement about current callers, not about the ABI. maxDescriptorSetSampledImages is advertised as 1024.

**Final code would be.** Loop `for (uint32_t e = 0; e < wr->descriptorCount; e++)` calling infinigpu_apply_descriptor with binding `wr->dstBinding` and array index `wr->dstArrayElement + e` (adding an array-element field to infinigpu_desc_texture/desc_ubo and to TextureDescWire's identity, which already carries set+binding). Implement pDescriptorCopies by re-reading the source set's slots, or refuse the call loudly via IGPU_UNIMPLEMENTED_ONCE instead of returning as if it happened.

**Closed — descriptor wave — descriptorCount>1 / dstArrayElement!=0 are reported**

### [x] A079 — `guest/icd/infinigpu_descriptor.c:480` — 🔴 risk · effort medium

`vkUpdateDescriptorSets` calls `infinigpu_apply_descriptor` once per write with `wr->pImageInfo` — element 0 only — ignoring `wr->descriptorCount` and `wr->dstArrayElement` entirely; the template path (line 507-512) does iterate `array_count` but writes every element to the same `entry->binding`.

**Why it is not final.** The function header admits it: "Single-resource capture; array elements collapse onto the binding (last wins)" (line 404). A descriptor ARRAY (`uniform sampler2D tex[4]`, legal in GLES 3.0 and universal in DXVK/vkd3d) therefore binds one image for the whole array — and the two update paths disagree about WHICH one (plain write keeps element 0, the template keeps the last). Every array element past the first samples a foreign texture with no error, no counter and no log; this is the same class of wrong-pixels bug the ABI 0.19 (set,binding) identity work was done to eliminate, left open one level down. `descriptorCopyCount` at line 484-486 is silently discarded for the same reason ("unused by the apps we forward today").

**Final code would be.** `infinigpu_desc_texture`/`infinigpu_desc_ubo` are keyed by (binding, array_element); the plain-write loop iterates `wr->descriptorCount` from `wr->dstArrayElement`, the template loop adds `j` to the element index rather than reusing the binding, both forward the element index on the wire next to (set, binding), and `VkCopyDescriptorSet` is implemented (or refused with a real VkResult) instead of dropped.

**Closed — descriptor wave — the template path now applies element 0 like the write path**

### [x] A080 — `guest/icd/infinigpu_descriptor.c:480` — 🔴 risk · effort small

`infinigpu_UpdateDescriptorSets` calls `infinigpu_apply_descriptor` exactly once per `VkWriteDescriptorSet`, passing only `wr->pImageInfo` / `wr->pBufferInfo` (i.e. element 0) and `wr->dstBinding`, after merely testing `wr->descriptorCount == 0`.

**Why it is not final.** The sibling template path immediately below (lines 505-511) loops `for (j = 0; j < entry->array_count; j++)` over the same helper, and its own comment claims both paths "reuse the exact same per-descriptor capture" — they do not. A write with `descriptorCount = N` is core Vulkan 1.0, needs no feature bit, and this driver advertises `maxPerStageDescriptorSampledImages = 1024`.

**Final code would be.** Loop `for (uint32_t e = 0; e < wr->descriptorCount; e++)` and apply `pImageInfo[e]` / `pBufferInfo[e]`, resolving the target binding from `dstBinding` + `dstArrayElement` + e against the layout (spilling into the next binding when the array is exhausted, as the spec requires). If arrayed descriptors are genuinely out of scope for the wire, the write must be refused via IGPU_REFUSE rather than partially applied — today elements 1..N-1 are dropped with no diagnostic and the shader samples the 1x1 white placeholder or a stale slot.

**Closed — descriptor wave — same**

### [x] A081 — `guest/icd/infinigpu_image.c:68` — 🔴 risk · effort small

infinigpu_image_create sizes every image as `row_pitch * block_rows * arrayLayers` — extent.depth is not in the formula — and vkCreateImage never inspects pCreateInfo->imageType, so a VK_IMAGE_TYPE_3D image is backed by a BO holding a single Z slice.

**Why it is not final.** The nearby comment at :36-48 walks through the block-size arithmetic in detail and never mentions depth; the mip-level omission is caught and mitigated everywhere downstream (CmdBeginRendering:264, CmdCopyBufferToImage2:1273 both drop level > 0) but there is no equivalent guard for depth. The only place 3D is rejected is GetPhysicalDeviceImageFormatProperties2:1423, which is a *query* — an app that creates the image without querying (GTK4 talks Vulkan directly to this ICD, per the extension-table note at infinigpu_physical_device.c:264) gets VK_SUCCESS and a mapping w*h*bpp bytes long for a w*h*d image. Every subsequent upload or CPU copy then writes past the mmap.

**Final code would be.** Reject non-2D images at creation: `if (pCreateInfo->imageType != VK_IMAGE_TYPE_2D) return IGPU_REFUSE(device, VK_ERROR_FORMAT_NOT_SUPPORTED, "...")`, matching what GetPhysicalDeviceImageFormatProperties2 already promises, and multiply by extent.depth in the size formula so the invariant holds even if 3D is later accepted. Same treatment for mipLevels > 1: either size the full chain or refuse, rather than relying on every consumer remembering to drop level > 0.

**Closed — vkCreateImage now honours the answer GetPhysicalDeviceImageFormatProperties2 already gives — non-2D imageTypes are refused instead of returning SUCCESS with a one-Z-slice mapping — and extent.depth is in the size formula so the allocation is correct by construction rather than by the refusal remembering to be there; mipLevels > 1 is reported (level 0 is the only level backed)**

### [x] A082 — `guest/icd/infinigpu_physical_device.c:206` — 🟡 provisional · effort medium

VK_EXT_custom_border_color, VK_EXT_line_rasterization and VK_EXT_depth_clip_enable are enumerated as supported with their features set true (.customBorderColors/.customBorderColorWithoutFormat/.rectangularLines/.bresenhamLines/.depthClipEnable at :705-716), but none of the state reaches the wire: infinigpu_CreateSampler never reads VkSamplerCustomBorderColorCreateInfoEXT (infinigpu_descriptor.c:134 folds every custom colour into opaque black) and no line-rasterization mode is captured anywhere.

**Why it is not final.** The extension-table note says it plainly — "the border-colour / line-mode STATE is a wire-forwarding follow-up" (:207) — and the feature note repeats it: "an app that actually uses a CUSTOM border colour or a non-default line mode gets the default ... until that state is forwarded — a follow-up" (:704-710). These were turned on to stop zink's base-requirement warning, which is exactly the trade the fillModeNonSolid note at :677-681 identifies as the mistake to avoid: 'zink would have started emitting LINE/POINT pipelines and the host would have rasterized every one of them filled, which is silent wrongness, not a no-op.' The same reasoning applies unchanged here.

**Final code would be.** Follow the fillModeNonSolid precedent that is already in this file: add the four border-colour floats to the sampler wire (they fit where the 3-value border preset sits today) and a 2-bit line mode to raster_flags, capture them in infinigpu_CreateSampler / infinigpu_graphics_pipeline_init, and only then leave these features true. depthClipEnable is already half-done — infinigpu_pipeline.c:283 parses VkPipelineRasterizationDepthClipStateCreateInfoEXT into INFINIGPU_RASTER_DEPTH_CLAMP — so that one should have its stale 'wire follow-up' comment corrected rather than the code changed.


**Closed (ABI 0.33).** Both halves, following the `fillModeNonSolid` precedent this finding names.

`TextureDescWire` grew a four-float `border_color` (36 → 52 B) and the 2-bit preset field gained a
fourth value, `border_color::CUSTOM`, meaning "read the floats". `infinigpu_CreateSampler` now reads
the chained `VkSamplerCustomBorderColorCreateInfoEXT` instead of folding every custom colour into
opaque black; an `INT_CUSTOM` colour converts to float (exact for every format this driver samples),
and a CUSTOM border with no struct chained — a spec violation — falls back to opaque black and says
so. Host-side `map_sampler_address` maps CUSTOM to `FLOAT_CUSTOM_EXT` and `custom_border_of` chains
the create-info, but ONLY for a sampler that actually clamps to border with the CUSTOM preset, so
every ordinary sampler builds exactly the create-info it built before.

Line rasterization: a 2-bit `line_mode` in `raster_flags2`, captured in
`infinigpu_graphics_pipeline_init` from `VkPipelineRasterizationLineStateCreateInfoEXT`. The host
chains it only when the guest named a mode AND `VK_EXT_line_rasterization` is enabled on this device;
`.smoothLines` is advertised FALSE, so a SMOOTH request degrades to its non-smooth base rather than
asking the host for a capability we did not promise — the same clamp-DOWN rule `raster_samples` uses.

`depthClipEnable` needed no code change, as this finding says: `infinigpu_pipeline.c` has parsed
`VkPipelineRasterizationDepthClipStateCreateInfoEXT` into `INFINIGPU_RASTER_DEPTH_CLAMP` since 0.15.
### [x] A083 — `guest/icd/infinigpu_physical_device.c:423` — 🟡 provisional · effort large

The limits block advertises `maxPerStageDescriptorSampledImages = 1024` and `maxDescriptorSetStorageBuffers = 1024` while the wire carries at most 8 textures (INFINIGPU_MAX_SET_TEXTURES) and exactly 1 SSBO; the excess is dropped without a diagnostic at infinigpu_cmd_buffer.c:303-307 (loop bounded by `n < INFINIGPU_MAX_SET_TEXTURES`) and at infinigpu_private.h:492 ("the first bound set holding one wins").

**Why it is not final.** The comment itself defers it: "Deeper wire limits (one descriptor set, one UBO/SSBO, <=8 textures, one color target) are an M2 correctness matter, not a device-selection or sizing limit." It is also partly stale — `maxBoundDescriptorSets` is 8 now, not one.

**Final code would be.** Report the limits the wire can actually honour (sampled images = INFINIGPU_MAX_SET_TEXTURES, storage buffers = 1) so the client is never told it may bind more, mirroring what was already done for `maxViewports = 1` (line 394) and `maxVertexInputAttributes = INFINIGPU_MAX_ATTRS`. If the tail must still be dropped, count it (IGPU_PERF) and trace it, so "the 9th texture sampled white" is diagnosable from a log instead of by bisection.

**Closed — the descriptor limits are now the wire's own, and the wire was RAISED to clear OpenGL 3.1
rather than the advertisement lowered to match it.** `INFINIGPU_MAX_SET_TEXTURES` 8 → 32 and
`INFINIGPU_MAX_SET_UBOS` 8 → 32 (with `infinigpu_replay::MAX_TEXTURES` following, since the host
decode is the trust boundary for the same number), so the gather no longer truncates: GL 3.1 wants
`GL_MAX_TEXTURE_IMAGE_UNITS >= 16` and `GL_MAX_*_UNIFORM_BLOCKS >= 12` per stage, and the limits block
now reports exactly that — 16 per stage, 32 per set, spelled as expressions over the two constants so
they cannot drift apart. The two types the wire carries NONE of (storage images, input attachments)
report 0 instead of 1024, and `maxPerStageResources` is the honest sum. Storage buffers report 1, the
one the wire carries: SSBOs are a GL 4.3 feature and appear nowhere on the GL 3.1 list, so that one is
an ANNOUNCED limit — the end state this audit accepts short of implementing — rather than a forfeited
requirement. The raise was affordable because A085 landed first: the arrays that grew with these
constants are no longer inline in every command buffer.

### [x] A084 — `guest/icd/infinigpu_pipeline.c:191` — 🔴 risk · effort medium

infinigpu_graphics_pipeline_init walks pVertexInputState's bindings and attributes but never looks for VkPipelineVertexInputDivisorStateCreateInfoEXT in vi->pNext — the per-binding attribute divisor is dropped on the floor, so every instanced binding is replayed as divisor 1.

**Why it is not final.** The driver advertises .EXT_vertex_attribute_divisor = true (infinigpu_physical_device.c:232), .vertexAttributeInstanceRateDivisor = true (:721) and .maxVertexAttribDivisor = 0xFFFFFFFF (:583), while `grep -n 'VkPipelineVertexInputDivisor|pVertexBindingDivisors' guest/icd/*.c *.h` returns nothing. The physical-device note says out loud: "the per-binding instance DIVISOR state is a wire follow-up ... only a non-default attribute divisor falls back to the default meanwhile" (:225-227). This is the exact failure the ABI 0.23 note in infinigpu_sync.c:1236 says it fixed for input-rate — 'instanced arrays were advertised and silently corrupt' — left unfixed for the divisor half. glVertexAttribDivisor(loc, 2) draws twice as many distinct instances' worth of data, silently.

**Final code would be.** Parse VkPipelineVertexInputDivisorStateCreateInfoEXT into a `uint32_t binding_divisor[INFINIGPU_MAX_VBINDINGS]` (default 1), carry it in VertexAttrWire alongside INFINIGPU_ATTR_PER_INSTANCE, and have the submit-time per-instance gather in infinigpu_sync.c emit element floor(instance/divisor) instead of element instance. Until that ships, drop .EXT_vertex_attribute_divisor / .vertexAttributeInstanceRateDivisor and report maxVertexAttribDivisor = 1 — under-advertising costs GL_ARB_instanced_arrays, silently wrong geometry costs correctness.

**Closed — VkPipelineVertexInputDivisorStateCreateInfoEXT is parsed into a per-binding divisor (default 1) and honoured in BOTH places it matters: the stream-capacity check counts instances rather than elements, so a valid divisor-4 draw is no longer refused as a 4x overrun, and the instance repack reads source element floor(instance/divisor) — divisor 0 pins every instance to element 0. No wire change: the packed instance stream is one element per instance by construction, so the divisor resolves entirely on the read side**

### [x] A085 — `guest/icd/infinigpu_private.h:157` — 🟡 provisional · effort medium

The per-command-buffer recording arrays are fixed ceilings (INFINIGPU_MAX_DRAWS 4096, MAX_COPIES 4096, MAX_UPLOADS 1024, MAX_IMAGE_COPIES 256, MAX_RENDER_PASSES 512) allocated inline in struct infinigpu_cmd_buffer; overflowing any of them makes vkEndCommandBuffer return VK_ERROR_OUT_OF_HOST_MEMORY and zink discard the whole frame.

**Why it is not final.** Marked verbatim: "TODO(perf): make these grow dynamically + coalesce adjacent copy boxes, and cap present to ~60fps in the device server so the forwarded copy volume is bounded regardless of compositor repaint rate." The caps were already raised once after the previous values (DRAWS 512, COPIES 4, UPLOADS 8) produced a black screen on a real 4K compositor frame, which is direct evidence that the ceiling is workload-dependent rather than a structural bound — the next raise is a code change, not a config change. The arrays also make struct infinigpu_cmd_buffer several megabytes, allocated per command buffer.

**Final code would be.** Replace each fixed array with a growable vector (vk_alloc + doubling, or a per-command-buffer arena the reset path rewinds), so recording capacity is bounded by host memory rather than by a constant, and coalesce adjacent damage boxes in CmdCopyImageToBuffer2/CmdCopyBufferToImage2 before they consume a slot. Keeping a fixed cap is defensible only if it is chosen from an advertised limit the app can query — which none of these are.

**Closed — the recording arrays grow instead of failing.** `draws`, `uploads`, `copies`,
`image_copies`, `ops` and `passes` are heap blocks grown by doubling
(`infinigpu_recording_reserve`), freed with the command buffer and KEPT across resets, so a
per-frame command buffer stops reallocating after its first few frames and the steady state costs the
same compare-and-increment the fixed ceilings did. A legal command buffer is no longer refused for
being large: only a real allocation failure sets the error. `struct infinigpu_cmd_buffer` went from
1 508 696 bytes to 9 624 — measured, not estimated — which is also what made A083's 4x raise of the
descriptor counts affordable. The constants survive as documented FIRST sizes and were renamed
`INFINIGPU_INIT_*` so the names stop claiming to be ceilings.

The TODO's second half is done too: `infinigpu_region_extends` folds a buffer↔image region into its
predecessor when the two describe exactly one taller box — the shape a compositor's row-band damage
actually takes — which removes a wire record and a submit-time row loop per box. Only an EXACT union
merges, and only when the previous copy is still the last recorded operation, because a general rect
merge would touch pixels the app never named and folding across an intervening draw would reorder it.
(The third clause, capping present rate in the device server, is a host-side matter and is not part of
this finding.)

### [x] A086 — `guest/icd/infinigpu_private.h:157` — 🔵 polish · effort medium

Every VkCommandBuffer carries fixed-size arrays inline: draws[4096], passes[512] (each ~1.3 KB with its own push_const[256] and desc_snapshot), copies[4096], uploads[1024], image_copies[256] and ops[5888] — well over a megabyte of guest RAM per command buffer, vk_alloc'd eagerly in `infinigpu_create_cmd_buffer`.

**Why it is not final.** Labelled `TODO(perf): make these grow dynamically + coalesce adjacent copy boxes, and cap present to ~60fps in the device server so the forwarded copy volume is bounded regardless of compositor repaint rate." The caps were raised from (512, 4, 8) to (4096, 4096, 1024) purely to stop overflows, without changing the storage strategy.

**Final code would be.** Back draws/copies/uploads/image_copies/passes with growable arrays (util_dynarray or a simple realloc-doubling helper) sized from the recording, so a triangle test allocates hundreds of bytes and a 4K compositor frame grows to what it needs. That also removes the fixed ceiling, so a frame beyond 4096 draws stops failing closed. Coalescing adjacent damage boxes into one copy is the second half of the same TODO and directly reduces forwarded payload bytes per frame.

**Closed by A085** — same defect from the memory-footprint angle; the arrays are heap-grown now and
`struct infinigpu_cmd_buffer` is 9 624 bytes instead of 1 508 696.

### [x] A087 — `guest/icd/infinigpu_sync.c:233` — 🔴 risk · effort small

`infinigpu_sync_import_sync_file` polls the imported fence fd with a 1000 ms timeout and then unconditionally calls `infinigpu_sync_signal`, discarding `r` — timeout, POLLERR and poll failure are indistinguishable from a real signal.

**Why it is not final.** The comment covers WHY the wait happens here ("best-effort, bounded poll") but not the failure branch: on timeout the driver tells Vulkan a foreign producer's work is complete when it demonstrably is not, so the guest samples a half-written imported dma-buf and gets torn or stale pixels with nothing logged — precisely the "fallback that hides a real failure" shape. It also blocks the calling thread for up to a full second on the compositor's acquire path.

**Final code would be.** The poll result is checked: `r > 0 && (revents & POLLIN)` signals; a timeout or error signals only after logging (rate-limited) and returns VK_ERROR_UNKNOWN where the vk_sync contract permits it, so a stuck producer is reported rather than papered over.

**Closed — the poll result decides: a timeout or POLLERR is reported once per process (IGPU_IMPORTED_FENCE_UNRESOLVED) instead of being indistinguishable from a real signal. It still signals afterwards — a CPU binary sync cannot defer a foreign fence, and not signalling would hang every later wait rather than degrade one frame — but the frame that may sample a half-written dma-buf now says so**

### [x] A088 — `guest/icd/infinigpu_sync.c:324` — 🔴 risk · effort small

infinigpu_run_upload (and its mirror infinigpu_run_copy at :275) memcpy `block_rows` rows of `row_bytes` between a buffer map and an image map using only the app-supplied imageExtent/imageOffset/bufferOffset/bufferRowLength — with no check against buf->total_size, img->size, or mem->map_size.

**Why it is not final.** The guard list at :329 checks only that the pointers are non-NULL. `map_size` is recorded in infinigpu_device_memory but `grep -n map_size guest/icd/*.c` shows it is used nowhere outside infinigpu_memory.c — it is never a bound. The sibling entrypoint infinigpu_CmdCopyBuffer2 (infinigpu_cmd_buffer.c:1311) *does* check ("Skip an out-of-bounds region rather than corrupt host memory"), and CmdUpdateBuffer/CmdFillBuffer check too, so the omission is a gap, not a policy. The comment at :337-340 even names the consequence — "a ~16x over-read past the end of the guest's mapping, which faults the client or silently copies unrelated guest memory into the texture" — and fixes only the block-size instance of it.

**Final code would be.** Compute the exact source and destination spans once (`buffer_offset + (block_rows-1)*row_stride + row_bytes` and `mem_offset + (image_offset.y/bh)*row_pitch + (block_rows-1)*row_pitch + row_bytes`) and skip the region — with an IGPU_TRACE — unless both fit inside buf->total_size / img->mem->map_size respectively, exactly as CmdCopyBuffer2 does. Same clamp in infinigpu_run_copy and infinigpu_run_image_copy.

**Closed — run_copy/run_upload/run_image_copy bound BOTH ends of every strided walk against the recorded map_size with a saturating end-offset helper, and skip the region with a trace instead of reading or writing unrelated guest memory — the same rule CmdCopyBuffer2 already applied; the run_copy trace digest is bounded to the walk too**

### [x] A089 — `guest/icd/infinigpu_sync.c:536` — 🔵 polish · effort large

Every forwarded submit against a sub-allocated image pays a full DRM dumb-BO alloc + mmap + (optional) seed blit + ioctl + full-frame CPU blit back + munmap + gem_close, once per segment.

**Why it is not final.** Labelled `TODO(perf): add a bo_offset field to drm_infinigpu_submit_forwarded so the KMD can patch scanout_addr = dma_addr + mem_offset and the host writes straight to base+mem_offset — dropping the scratch BO + per-draw blit." zink sub-allocates its colour images, so this is the common path, not the edge case — the code even instruments it separately (IGPU_CNT_SCRATCH_PATH / IGPU_PERF_SCRATCH) because the cost was known to be significant.

**Final code would be.** Add the `bo_offset` field to the SUBMIT_FORWARDED uAPI, have the KMD patch `scanout_addr = dma_addr + bo_offset`, and delete the whole scratch branch so both cases take the direct, zero-copy ioctl.

**The stated interim landed (2026-07-30); the finding stays OPEN for the uAPI fix.** The scratch is now
ONE BO per device (`infinigpu_device::fwd_scratch_bo`), grown on demand and never shrunk, mapped once
and kept for the device's lifetime. A compositor's segments are all against the same handful of surface
sizes, so it settles on the first frame: the ~8.7 alloc/mmap/munmap/gem_close round trips per pass drop
to zero after that.

Guarded by its own mutex rather than assuming submits are serialized — zink submits from a gallium
driver thread and nothing in this ICD promises there is only one, so a shared scratch without a lock
would let two submits render into the same pixels. Every exit path between lock and unlock releases it,
and an assert pins the grow-if-smaller size contract the blits depend on.

The two full-frame memcpys per segment are NOT removed by this; only the uAPI change removes them.
Validated on the live desktop: session restarts clean, 209 frames flow, and a decoded frame shows dock,
wallpaper, top bar and window content correct — no corruption from sharing one scratch across segments.

**Closed — the uAPI carries `bo_offset`, and a sub-allocated colour image now renders into its own
pixels.** `drm_infinigpu_submit_forwarded` grew a `__u64 bo_offset` (24 B → 32 B, pinned by
`BUILD_BUG_ON` on both the size and the new field's offset); the KMD checks the render fits in the
object FROM that offset and patches `scanout_addr = dma_addr + bo_offset`. The bound is written as
`bo_offset > size || need > size - bo_offset` rather than as a sum, because both operands are u64
under userspace control and the sum is exactly what would wrap — the whole reason the KMD overwrites
these fields in the first place is that a hostile guest must not be able to make the host DMA past
the target. On a LOAD the host now preloads from the address it is about to render into, i.e. the
image's own pixels, so the SEED blit disappears along with the writeback blit.

**Gated, because a grown ioctl is silently compatible in the DANGEROUS direction.** DRM copies
whatever userspace sends and an older module simply never reads the tail, so a newer ICD against an
older module would get its render placed at the buffer's base — pixels in the wrong place AND the
neighbouring sub-allocation clobbered — with no error anywhere. That pairing is not hypothetical: the
guest module is DKMS-built in-guest and survives an ICD reinstall. `INFINIGPU_PARAM_SUBMIT_BO_OFFSET`
answers it, the -EINVAL an older module returns for an unknown param being itself the answer, and the
ICD reads it once at enumeration. Any failure means no, and no means the old detour.

**The detour stays, for the two cases that genuinely need a repack** — a target whose rows are not
packed, and that older module. `infinigpu_image_renders_direct` is now the one predicate for both,
which also LIFTED the batching exclusion: it was spelled `mem_offset != 0` only because a
sub-allocated image had no direct path, so a compositor's sub-allocated surfaces now batch like any
other segment.

**What this does NOT buy, stated plainly.** The finding's premise — "zink sub-allocates its colour
images, so this is the common path" — stopped being true when the ICD started advertising
`VK_KHR_dedicated_allocation` to force `ZINK_ALLOC_NO_SUBALLOC`; the ICD's own instrumentation says
the live compositor takes the scratch path for 0 of ~7000 segments. So this is not a frame-time win
on today's desktop. What it removes is a `TODO(perf)` that named its own fix, and a CONSTRAINT: the
dedicated-allocation advertisement was load-bearing for correctness and is now only a preference, and
any client that does sub-allocate is fast rather than merely survivable.

**Validated live on the A5000, and the first version of the test was WRONG.** `infinigpu_suballoc_test`
ships in the guest bundle: it binds a 256×256 image at offset 262144 of a 524288 B allocation, stamps
the whole allocation with a sentinel, renders twice with different colours, and checks the image's own
corners AND that every byte below its offset is untouched. Its first version cleared without drawing
and passed on a path that never left the guest — the profiler said `cpu_clear`, not `ioctl` — which
would have passed on a driver ignoring `bo_offset` entirely. With a real draw the counters read
`direct_path 2 · ioctls 2 · scratch_path 0`, the pixels are right and the neighbour is intact. The
live desktop after the module reload renders wallpaper, dock, top bar and clock correctly.

### [x] A090 — `guest/icd/infinigpu_sync.c:578` — 🔴 risk · effort medium

The sub-allocated-image path of `infinigpu_forward_to_image` allocates its scratch render BO as `width * height * 4` and blits back `width * 4` bytes per row (lines 578, 616-620), regardless of the render target's actual format — while the very same function's other branch, the batch encoder (`infinigpu_render_target_format`, line 1088) and the KMD (`igpu_fwd_target_bpp`, guest/linux/infinigpu.c:633) are all fully format-aware since ABI 0.16.

**Why it is not final.** The constant `4u` appears three times (578, 602, 618) with the comment "The scratch is 4 bytes/pixel by construction". The seed loop at 599 was given a guard (`row_pitch >= width*4`) but the write-back loop at 619-620 was not, and the KMD comment at infinigpu.c:622-627 explicitly records that assuming 4 bpp "was wrong in both directions" — that fix was applied to the kernel and to the batch header, but never to this scratch path.

**Final code would be.** Derive `bpp` once from `vk_format_get_blocksize(img->vk.format)` (or `infinigpu_tex_format_image_bytes_pitched` on the tag `infinigpu_render_target_format` already computes), size `fb_bytes` as `width * height * bpp`, use `rb = width * bpp` for both the seed and the write-back loop, and keep the existing `row_pitch >= rb` guard on BOTH loops so a narrow-pitch image is refused rather than overrun. Today an fp16 FBO (8 bpp) gets a half-sized scratch, the KMD's `need = w*h*8` check refuses it with -EINVAL, the ICD turns that into VK_ERROR_DEVICE_LOST and — per the comment at line 556 — one refused submit blacks out every later frame in the process; an R8 glyph atlas (1 bpp, exactly the WebRender case the KMD fix was written for) passes the KMD check and then the write-back loop memcpy's `width*4` bytes into rows spaced `row_pitch ≈ width` apart, running ~3*width bytes past the image into the neighbouring sub-allocations of the shared VkDeviceMemory.


## Guest KMD (the DRM kernel module)

**Closed — the sub-allocated scratch path derives bytes-per-pixel from the target format instead of assuming 4 — matching the KMD, the batch encoder and infinigpu_render_target_format — and the row_pitch guard now covers the WRITE-BACK loop as well as the seed; a non-renderable or block-compressed target is refused rather than given a plausible byte count**

### [x] A091 — `guest/linux/infinigpu.c:208` — 🟡 provisional · effort small

The entire real-ring path — and with it all four render-node ioctls, which return -ENODEV without it (lines 535, 667, 772, 802) — is gated behind a module parameter that defaults to off, rather than on the DEV_CAPS bit the driver already reads.

**Why it is not final.** The comment at lines 205-207 is an explicit bring-up gate: "PR4 real ring-drainer path is off by default (bring-up gate) ... Enable with infinigpu.ring_drainer=1 once a host advertising the drainer is running, so nothing regresses on today's stack." The capability negotiation this should use already exists and is already used twice in the same probe: caps is read at line 1366 and drives accel_2d (CAP_DISPLAY_ACCEL) and accel_cursor (CAP_CURSOR_PLANE), and infinigpu-abi defines caps::POLL_SUBMIT (1<<4) as exactly "host polls the shared index page for submissions". Shipping means a guest that boots without a hand-typed modprobe argument has no 3D at all.

**Final code would be.** idev->ring_drainer = !!(caps & CAP_POLL_SUBMIT) (with CAP_POLL_SUBMIT (1u << 4) added to the caps block at lines 116-117), so the drainer turns on exactly when the host advertises it. Keep the module param only as an override that can force it off for debugging, documented as such — not as the enable.

**Closed — the drainer is negotiated, not configured.** `idev->ring_drainer` follows
`CAP_POLL_SUBMIT` in `DEV_CAPS`, exactly as `accel_2d` follows `CAP_DISPLAY_ACCEL` and
`accel_cursor` follows `CAP_CURSOR_PLANE`. The shipped device advertises the bit in every
configuration (`PHASE0_DEV_CAPS` is part of both `PHASE1_` and `PHASE2_DEV_CAPS`), so a guest now
boots with 3D and no module argument at all — where before, a VM installed without a hand-typed
`infinigpu.ring_drainer=1` had all four render-node ioctls returning `-ENODEV` and nothing in dmesg
saying why. The parameter survives as a debugging OVERRIDE and is a tristate: `-1` (default) follows
the capability bit, `0` forces the legacy path, `1` forces the drainer on against a host that does not
advertise it — and a forced value is logged next to what `DEV_CAPS` actually said. `install.sh` no
longer writes `options infinigpu ring_drainer=1`, and REMOVES the file if an earlier version left one,
since it would now override the negotiation it was standing in for.

### [x] A092 — `guest/linux/infinigpu.c:401` — 🔵 polish · effort small

The ring2 producer synchronises with the host using smp_load_acquire/smp_store_release (lines 401, 424, 442, 462, 514, 599) and plain loads/stores for the other shared index-page fields (`u32 tail = idx->tail;` line 400, `idx->seqno_submit = seq;` line 423, and the before/after reads at lines 496-498).

**Why it is not final.** The peer here is a host user-space process, not a CPU in this guest's coherency domain. On a kernel built with CONFIG_SMP=n — a single-vCPU VDI guest is a normal deployment — the smp_* family degrades to compiler barriers only, so the tail publish is no longer ordered against the descriptor and payload writes and the host can drain a half-written slot. This is the same hazard virtio solved with the virt_mb()/virt_store_release() family, and it is why virtio never uses smp_* for device-shared rings. The plain accesses to idx fields the host also touches are likewise missing READ_ONCE/WRITE_ONCE.

**Final code would be.** Use virt_store_release()/virt_load_acquire() (asm/barrier.h, as virtio_config.h does) for the tail publish and the head/seqno_retired observations, and WRITE_ONCE/READ_ONCE for idx->seqno_submit and idx->tail, so the ordering survives a UP build and the compiler cannot tear or hoist accesses to host-visible memory.

**Closed — the ring uses the `virt_*` family, like virtio.** Every `smp_load_acquire`/
`smp_store_release` over the shared index page is now `virt_load_acquire`/`virt_store_release`, and
every plain access to a host-touched field goes through `READ_ONCE`/`WRITE_ONCE`. The peer across that
cacheline is a host user-space process, not a CPU in this guest's coherency domain: on a
`CONFIG_SMP=n` build — an ordinary single-vCPU VDI guest — `smp_store_release` degrades to a bare
compiler barrier, so the tail publish was no longer ordered against the descriptor and payload writes
it publishes and the host could drain a half-written slot. The reasoning is recorded once, on the
`igpu_ring_indices` declaration, and the conformance crate's reference producer comment was corrected
to match.

### [x] A093 — `guest/linux/infinigpu.c:413` — 🔴 risk · effort small

Ring seqnos are derived from the 32-bit tail (`seq = (u64)tail + 1` at lines 413 and 452) and then compared as u64 against seqno_retired with a plain `>=` at lines 514 and 599; igpu_ring2_push additionally truncates the retired seqno to u32 on return (line 427).

**Why it is not final.** tail is a u32 that wraps. After 2^32 pushes seq restarts at 1 while the host's seqno_retired sits near 2^32, so `smp_load_acquire(&idev->ring2_idx->seqno_retired) >= want` is satisfied instantly and forever: igpu_submit_3d and igpu_submit_forwarded return 0 (success) without the host having rendered anything, and userspace reads whatever stale bytes are in the target BO. That is a silent wrong answer, not a failure — and every display flip pushes 1-3 descriptors, so the counter advances continuously for the life of the VM.

**Final code would be.** Keep a genuine 64-bit monotonic submit counter in struct igpu_device, write it to idx->seqno_submit and the descriptor's seqno, and compare completion with wrap-safe signed arithmetic ((s64)(retired - want) >= 0). Drop the (u32) cast on the retired value returned from igpu_ring2_push/igpu_ring2_push_abs.

**Closed — both ring producers derive the seqno from seqno_submit instead of the 32-bit tail, so it no longer restarts every 2^32 pushes and strands every u64 wait; comparisons go through the wrap-safe igpu_seqno_passed. Same fix the Rust producer took, so the two describe one numbering**

### [x] A094 — `guest/linux/infinigpu.c:513` — 🔴 risk · effort large

Both submit paths busy-wait for host retire with `for (i = 0; i < 20000; i++) { ...; udelay(100); }` — up to 2 s of hard CPU spin (plus 64 x udelay(50) in the ring-full retry at lines 492-507 and 578-593) inside an ioctl, with no signal check and no sleeping.

**Why it is not final.** udelay() is a hard spin, not a sleep: on the per-frame SUBMIT_FORWARDED path this pins a whole vCPU for up to two seconds whenever the host is slow, and the loop tests neither signal_pending() nor fatal_signal_pending(), so the process is unkillable for the duration. The reason it polls at all is that the driver implements no interrupt at any point (no pci_alloc_irq_vectors, no handler, and REG_IRQ_STATUS/IRQ_MASK at ABI offsets 0x0030/0x0034 are not even defined in this file) — the ~2 s bound and the comment "bounded belt-and-suspenders wait" (line 471) are a stand-in for completion signalling.

**Final code would be.** Request the device's MSI-X completion vector, have the ISR/threaded handler wake a waitqueue, and replace both loops with wait_event_interruptible_timeout() on `seqno_retired >= want`. Until the interrupt exists, at minimum read_poll_timeout() with usleep_range(50, 200) plus a fatal_signal_pending() bail returning -ERESTARTSYS, so the guest can kill a stuck client and the vCPU is yielded.

**Closed — igpu_wait_retire spins ~64 x 10us (steady-state retire lands inside that) and then SLEEPS to a ktime deadline, checking fatal_signal_pending — replacing 20000 x udelay(100), which pinned a CPU for two seconds per stalled submit and left a killed task unkillable because udelay does not schedule**

### [x] A095 — `guest/linux/infinigpu.c:686` — 🔴 risk · effort medium

Every SUBMIT_FORWARDED ioctl does a dma_alloc_coherent() of up to 4 MiB of physically-contiguous memory and frees it again at line 733 — an order-10 allocation and free on the per-draw hot path, unbounded in aggregate across concurrent callers.

**Why it is not final.** The comment at lines 606-614 concedes the sizing is reactive ("JUST overflowed the old 1 MiB cap", raised to 4 MiB, "A frame that outgrows this needs the vertex/SSBO data moved by-reference too (a follow-up)") and claims it "Still bounds a hostile allocation" — but it bounds only the per-call size, not the rate or the concurrency: N guest threads each hold 4 MiB of CMA/contiguous memory simultaneously, and there is no accounting against the calling process. On a fragmented long-running guest this alloc simply fails, which the header comment itself traces to -EINVAL -> VK_ERROR_DEVICE_LOST -> permanent black screen.

**Final code would be.** A per-drm_file staging buffer allocated once (lazily grown to the observed high-water mark, capped at IGPU_FWD_MAX_PAYLOAD) and reused across submits, so the steady-state per-frame cost is a copy_from_user and nothing else; plus a device-wide cap on outstanding staging bytes so one client cannot exhaust contiguous memory. Longer term, a scatter-gather payload descriptor removes the contiguity requirement entirely.

**Closed — staging buffers are pooled (power-of-two sized, up to 4 spare) instead of dma_alloc_coherent'd and freed per ioctl — an order-10 contiguous allocation on the per-frame hot path, which is both slow and the request that fails first under fragmentation, turning a transient allocator state into a lost device. The pool also makes the A096 quarantine free: a stalled buffer returns to circulation rather than being freed and re-allocated**

### [x] A096 — `guest/linux/infinigpu.c:733` — 🔴 risk · effort medium

igpu_ioctl_submit_forwarded unconditionally dma_free_coherent()s the staging payload buffer, including on the -ETIMEDOUT path from igpu_submit_forwarded (line 603), while the descriptor it published is still live in the ring with d->payload_addr == staging_dma.

**Why it is not final.** igpu_ring2_push_abs (line 459) publishes the absolute GPA and the tail; nothing retracts the descriptor when the retire poll times out. The function header at line 434 states the contract — "the caller ... must keep `payload_dma` alive until the submit retires" — and the timeout path is exactly the case where it did not retire. The host then DMA-reads the recycled pages and takes wl.scanout_addr out of them, so it DMA-writes width*height*bpp bytes of rendered pixels to an arbitrary guest-physical address. A render-node client can force the timeout just by flooding the 16-slot ring.

**Final code would be.** Either the submit must be synchronous-or-cancelled (host acks consumption of the descriptor before the ioctl returns, e.g. a per-descriptor 'consumed' word in the index page), or the staging buffer must be owned by a per-file pool whose lifetime is the drm_file, freed only after seqno_retired has passed that descriptor's seqno. On -ETIMEDOUT: leak-and-quarantine the buffer on a device-level reclaim list drained when seqno_retired advances, and mark the device wedged — never hand the pages back to the allocator while a descriptor points at them.

**Closed — a staging buffer whose submit did not retire is quarantined on a device list and freed only once seqno_retired passes its descriptor, instead of being handed back to the allocator while the ring still points at it — which a render-node client could force by flooding the 16-slot ring and turn into an arbitrary guest-physical DMA write. Drained on later submits and at teardown; an untrackable buffer is deliberately leaked and logged rather than freed**

### [x] A097 — `guest/linux/infinigpu.c:750` — 🔴 risk · effort medium

igpu_blob_register and igpu_resource_register (lines 750, 754, 836, 840, 849) treat igpu_ring2_push()'s return value as a boolean success flag, but that function returns the host's *retired* seqno, and on partial failure they return 0 without undoing the RESOURCE_CREATE_BLOB they already pushed.

**Why it is not final.** igpu_ring2_push returns 0 for "ring full" but otherwise returns smp_load_acquire(&idx->seqno_retired) (line 427), which is legitimately 0 before the host has retired anything. The author documents this exact unsoundness 260 lines earlier, at lines 488-491: "igpu_ring2_push returns the *retired* seqno, which can legitimately be 0 right after a valid push — so its return can't distinguish 'pushed' from 'full'" — and then still uses `if (!igpu_ring2_push(...))` as the failure test in the resource path. Separately, when ATTACH_BACKING or SET_SCANOUT_BLOB genuinely fails on a full ring, the function returns 0 with the res_id already consumed and CREATE_BLOB already on the wire: the host holds a blob that is never DESTROYed and the fbcache never records it, so every subsequent flip mints another orphan — an unbounded host-side ResourceTable leak driven by ring pressure.

**Final code would be.** igpu_ring2_push returns int (0 or -ENOSPC/-EMSGSIZE) and the retired seqno is read explicitly by the callers that need it. The two register helpers reserve ring space for the whole CREATE_BLOB+ATTACH_BACKING(+SET_SCANOUT_BLOB) sequence up front (tail-head >= 3) so it is all-or-nothing, and on any mid-sequence failure push RESOURCE_DESTROY(res_id) to roll back before returning 0.

**Closed — igpu_ring2_push returns whether it PUSHED, not the retired seqno callers were testing as a success flag (0 is both a legitimate early retired seqno and a full ring); and every partial registration unwinds — a CREATE_BLOB that lands without its ATTACH_BACKING, or a blob backed but never bound, now destroys the resource instead of orphaning it host-side for the lifetime of the VM**

### [x] A098 — `guest/linux/infinigpu.c:797` — 🔴 risk · effort large

igpu_ioctl_unregister_blob takes any res_id from any DRM_RENDER_ALLOW client and pushes MSG_RESOURCE_DESTROY for it, with no check that the calling drm_file ever created that resource; and there is no .postclose, so blobs registered by a client that crashes are never destroyed.

**Why it is not final.** res_ids come from one device-global counter (idev->next_res_id, line 747 and line 833) shared between the render-node blob path and the display fbcache. Nothing associates a res_id with a drm_file. An unprivileged process holding /dev/dri/renderD128 can call UNREGISTER_BLOB(res_id=1..N) in a loop and destroy the scanout blob and every other process's textures — the host drops the binding and the whole VM's display goes stale/black. The mirror-image gap: drm_driver has no .postclose (line 1266), so the ICD's unregister never runs for a killed client and the host ResourceTable — which the header comment at guest/include/infinigpu_drm.h:77 says must not leak — leaks for the life of the VM.

**Final code would be.** A per-drm_file IDR/xarray of owned res_ids populated by igpu_ioctl_register_blob; unregister looks the id up in the *caller's* table and returns -ENOENT if absent; a .postclose (or drm_driver.postclose) walks the file's table and pushes RESOURCE_DESTROY for each. Display fbcache res_ids live in a separate namespace or are marked kernel-owned and rejected by the ioctl. Also reject non-zero drm_infinigpu_unregister_blob.pad, which the uAPI documents as "must be 0".

**Closed — blobs belong to the drm_file that registered them: UNREGISTER_BLOB refuses a res_id this client does not own (it could previously destroy another client's textures, or the display path's scanout blob, by walking the dense id space), and a new .postclose destroys whatever a client — including a crashed one — still held**

### [x] A099 — `guest/linux/infinigpu.c:860` — 🟡 provisional · effort small

The fbcache eviction guard `if (old == idev->scanout_res_id) idev->scanout_res_id = 0;` can never be true, because line 851 has already assigned idev->scanout_res_id = res_id (the newly created resource) nine lines earlier.

**Why it is not final.** `old` is the evicted slot's res_id and is by construction different from the res_id just minted at line 833, so the comparison is dead. The comment at lines 857-859 asserts it is protective — "If the buffer we're evicting is the one currently bound to the head, forget the binding so the next flip re-issues SET_SCANOUT_BLOB (the res is about to be DESTROYed host-side)" — which is precisely the dead-code-kept-in-case pattern: it reads as a live safety check while doing nothing, so a future reordering of the bind will silently lose the protection the comment promises.

**Final code would be.** Delete the guard and the comment, since the unconditional rebind at line 849-851 already guarantees the evicted resource is not the bound one. If the bind is ever made conditional, hoist the eviction above the bind so the check is genuinely reachable.

**Closed — the dead guard is gone, and why it is dead is written down.** The bind above it is
unconditional and has just set `scanout_res_id` to a freshly-minted `res_id` that no cache slot can
hold, so `old == idev->scanout_res_id` could never be true; it read like a live safety check while
doing nothing. The replacement comment also records why the eviction cannot simply move above the
bind to make such a check reachable — the three pushes unwind on failure, so evicting first would
destroy a live resource and leave its cache slot naming it — and what to restore if the bind ever
becomes conditional.

### [x] A100 — `guest/linux/infinigpu.c:1364` — 🔴 risk · effort small

igpu_probe reads REG_ABI_VERSION into `abi`, prints it at line 1371, and never compares it against anything — only DEV_MAGIC is validated before the driver starts exchanging hand-mirrored wire structs with the host.

**Why it is not final.** The file header (line 25) states "The register + wire layout mirrors crates/infinigpu-abi (kept in sync manually)", and the struct comments record live ABI churn — "ABI 0.16 took over the old _pad slot" (line 136), "ABI 0.14 res_id blobs" (line 608). A guest module built for one ABI loaded against a host serving another will not fail; it will mis-parse every descriptor and workload — the exact failure the BUILD_BUG_ONs at lines 1323-1348 are there to prevent at compile time, left unprotected at run time.

**Final code would be.** A compiled-in IGPU_ABI_VERSION constant next to the wire structs, and a probe check that rejects the device (dev_err + -EPROTO) when the host's major differs, or when its minor is below the minimum this driver's messages require — with the ring_drainer/blob paths additionally gated on the minor that introduced them.

**Closed — probe now refuses a host whose wire ABI major differs or whose minor is below what the driver's hand-mirrored structs assume, instead of reading the register, printing it, and exchanging messages at possibly-wrong offsets**

### [x] A101 — `guest/linux/infinigpu.c:1474` — 🟡 provisional · effort small

igpu_probe calls igpu_kms_selftest() on every successful probe of the shipping (non-ring_drainer) configuration, which allocates a DMA buffer, presents a 128x128 gradient through the real display ring, and logs PASS/FAIL.

**Why it is not final.** This is test-only code on the production probe path: it drives a user-visible present at every boot, and its failure branch (lines 1308-1310) only dev_err()s — probe returns 0 and the driver comes up as if nothing were wrong, so the "deterministic bring-up check" the comment at line 1279 claims it is cannot actually gate anything. It is also asymmetric: the ring_drainer path skips it entirely (line 1470-1473), so the configuration that ships with 3D enabled has no equivalent check.

**Final code would be.** Remove it from probe. If a bring-up present is still wanted, expose it behind a debugfs entry or a default-off module parameter so it runs only when asked; and if it is meant to be a gate, make the FAIL branch return an error from probe rather than logging and continuing.

**Closed — the self-test is off the probe path and is now a real gate when asked for.** It runs only
under `infinigpu.selftest=1`, and it returns an errno that FAILS THE PROBE, because a check whose
failure branch only logs is a message, not a check. It was also unreachable in practice as of A091:
it needs the legacy single-descriptor submit (which reprograms `CMD_RING_BASE` away from the real
ring), and the drainer is now negotiated on for every shipped host — so what it actually did on a
production VM was paint a gradient at boot. The ring2 path is covered off-hardware by the
guest-conformance interop test.

### [x] A102 — `guest/linux/infinigpu.c:1487` — 🔴 risk · effort medium

igpu_remove/igpu_shutdown only unregister the DRM device and run drm_atomic_helper_shutdown; they never quiesce the hardware — GLOBAL_CTRL is left enabled, CMD_RING_BASE/CMD_RING_INDEX still point at the ring and index page, bus mastering is left on, and no registered blob or scanout binding is torn down.

**Why it is not final.** Immediately after igpu_remove returns, devres unwinds and dmam_alloc_coherent frees idev->ring, idev->ring2 and idev->ring2_idx (allocated at lines 1387, 1399, 1401) and pcim unmaps BAR0, while the host still holds those guest-physical addresses, still has scanout head 0 bound to a blob backed by now-freed framebuffer pages, and still has DEVICE_ENABLE set. The host's persistent scanout/encoder keeps DMA-reading (and the drainer keeps DMA-writing the index page) into memory the guest kernel has handed back to the page allocator. The same hole exists on every probe error path after line 1419. The ABI even exposes REG_DEVICE_RESET (0x0028) and GLOBAL_STATUS, neither of which this driver references.

**Final code would be.** A shared igpu_quiesce(idev) called from remove(), shutdown() and every post-enable probe error path: destroy all fbcache/blob resources and unbind scanout head 0, write 0 to CMD_RING_INDEX_LO/HI and CMD_RING_BASE_LO/HI, write 0 to GLOBAL_CTRL (or kick DEVICE_RESET) and read back to flush the posted writes, then pci_clear_master(). Registered as a devm action so it runs before the managed DMA frees, not after.

**Closed — igpu_quiesce points the device away from the ring (CMD_RING_INDEX/BASE zeroed), disables GLOBAL_CTRL and drops bus mastering on both remove and shutdown, so devres-freed coherent pages cannot still be DMA targets — which on kexec are the pages the next kernel is loading into**

### [x] A103 — `guest/linux/install.sh:297` — 🟡 provisional · effort small

Section 5c removed the COGL_DRIVER=gles2 pin (the file `$ENVD/95-infinigpu-cogl-driver.conf` is no longer written anywhere in the script), but line 297-298 still chmods that never-created path and line 300 still logs "[OK] Cogl backend pinned to gles2 (mutter must not auto-migrate to gl3 at GL >= 3.1)".

**Why it is not final.** An incomplete edit: `grep -n 95-infinigpu-cogl` matches exactly one line — the chmod — and the surrounding 40-line comment explains at length why the pin was dropped, directly contradicting the log line 2 lines below it.

**Final code would be.** Drop `$ENVD/95-infinigpu-cogl-driver.conf` from the chmod list, delete or rewrite the line-300 log message to say the Cogl backend is now auto-selected (gl3), and — since the script is documented as "Idempotent; safe to re-run" and is run on upgrade — `rm -f "$ENVD/95-infinigpu-cogl-driver.conf"` so a machine provisioned by an earlier version does not keep silently pinning mutter to gles2 forever, which is precisely the regression the comment says will present as a rendering result and not a crash.


**Closed — the incomplete edit is finished.** The `chmod` no longer names the never-written
`95-infinigpu-cogl-driver.conf`, the log line no longer claims a `gles2` pin the script stopped
writing, and the script now `rm -f`s that file — so a machine provisioned by an earlier version stops
pinning mutter to `gles2` on the next run, instead of keeping a stale override forever. That mattered
because the script is documented as safe to re-run, which is worth nothing if re-running cannot undo
what it used to write, and because the symptom would have been a rendering RESULT with clean logs.

## Wire ABI and ring

### [ ] A001 — `crates/infinigpu-abi/src/ids.rs:6` — 🟡 provisional · effort large

The shipping PCI identity is `1B36:0110` — Red Hat/QEMU's vendor ID with an unallocated device ID the project picked for itself.

**Why it is not final.** The comment is an explicit temporary marker: "a safe development-time placeholder. Apply for a real PCI-SIG vendor ID before GA." The device ID note (line 10) records that this already went wrong once — the original placeholder `0x0100` collides with QEMU's QXL (`1b36:0100`) "whose in-tree driver would try to bind ours" — and `0x0110` carries the identical exposure: it is squatting in a namespace QEMU allocates from, so any future QEMU device on that DID makes an in-tree guest driver bind an infinigpu, or an infinigpu KMD bind someone else's device. The `DEV_MAGIC` check in the guest probe limits the damage to a failed probe but does not prevent the wrong driver claiming the PCI function first.

**Final code would be.** A PCI-SIG vendor ID (or a formally reserved device ID under 1B36 obtained from QEMU upstream) replaces the placeholder before GA, with the constants and the generated C header regenerated together; until then the constant carries a compile-time gate (a `ga` feature or a `#[deprecated]`-style build warning) so shipping a GA build on a squatted ID cannot happen by omission.

### [x] A002 — `crates/infinigpu-abi/src/ids.rs:284` — 🔴 risk · effort medium

`ABI_MINOR = 28` is exported and mirrored into the `ABI_VERSION` BAR0 register, and the ABI docs mandate "gate on `negotiated_minor >= N`" in nine separate places (wire.rs:413, 1123, 1215, 1228, 1583, 1598; ids.rs 0.14/0.19/…/0.28) — but nothing on either side of the wire ever performs that gate.

**Why it is not final.** `wire::Negotiate` (wire.rs:223) and `msg_type::NEGOTIATE` (wire.rs:18) have zero references outside this crate's own `size_of` assert — the device's descriptor dispatch handles only SUBMIT_CMD/CURSOR_UPDATE/resource messages (infinigpu-device/src/lib.rs:2162-2358). `regs::ctrl::CMD_RING_CAPSET` and the whole `wire::capset` module have zero references in the entire tree (host or guest). The guest KMD reads the register at guest/linux/infinigpu.c:1365 and only `dev_info()`s it, checking `DEV_MAGIC` alone. Meanwhile `ForwardedCmdListTail` grew 100→120→128→132→136 B, `DrawCmdWire` 48→60→64 B and `TextureDescWire` 20→28→32→36 B — eight incompatible layout changes — while `ABI_MAJOR` stayed `0`, so a peer has no structural field to gate on either. The deployment shape guarantees drift: the ICD ships as a prebuilt `.so` inside `source.tar.gz` and installed VMs keep whatever they installed (deploy/build-into.sh:85-92), so a guest one minor behind will carve `draw_count * 64` out of a 60-byte-stride array and misparse every trailing section including the SPIR-V.

**Final code would be.** `ids.rs` gains `pub const ABI_MIN_COMPAT_MINOR: u16` plus `pub const fn is_compatible(peer_version: u32) -> bool`, and both ends enforce it: the guest `igpu_probe` refuses to bind (`-ENODEV` with a log naming both versions) when `ioread32(REG_ABI_VERSION)` falls outside the window, and the device rejects SUBMIT_CMD on a ring whose negotiated version was never programmed. Either implement the `NEGOTIATE`/`CMD_RING_CAPSET` path the ABI already declares, or delete `Negotiate`/`capset`/`GET_CAPSETS` and make the register comparison the single documented mechanism — the current state advertises a negotiation that does not exist.

**Closed — the negotiated_minor gate exists on both sides and reaches the component that actually encodes. ids.rs gains ABI_MIN_COMPAT_MINOR + is_compatible(peer_version) — the single number every 'gate on negotiated_minor >= N' note compares against, with the window EXACT in both directions because nothing on this wire is self-describing (a newer host is as unparseable as an older one). The KMD refuses to bind outside it (major + floor, already landed in debe76c), and a new DRM_IOCTL_INFINIGPU_GET_PARAM / INFINIGPU_PARAM_ABI_VERSION carries the host's version out to userspace, which is what was missing: the ICD had nothing to gate on because the version lives in a BAR0 register only the kernel can read. The ICD now refuses to OFFER a VkPhysicalDevice for an incompatible host, so the app falls back to llvmpipe with one line naming both versions instead of getting a lost device and a black window; it also records pdev->negotiated_minor for the per-field gates a wider window will need. The declared-but-unbuilt negotiation is no longer advertised as if it worked: NEGOTIATE/GET_CAPSETS/GET_DEVICE_INFO/CTX_*, Negotiate, CtxCreate, capset, api_type and CMD_RING_CAPSET are each marked RESERVED, NOT IMPLEMENTED, pointing at the register+ioctl mechanism that is real — and the opcodes are kept rather than deleted, because a freed number is one a later message can collide with (the rule MEDIA_REGION already states)**

### [x] A003 — `crates/infinigpu-abi/src/wire.rs:788` — 🔴 risk · effort medium

`vk_topology` documents "Phase 1 only needs the triangle list; unknown values map to it", and `vk_vformat` (line 476) documents "Unknown values map host-side to the widest float" — both fail OPEN, and the host honours it verbatim (`_ => TRIANGLE_LIST` at infinigpu-replay/src/lib.rs:646, `_ => R32G32B32A32_SFLOAT` at :689, `_ => LESS_OR_EQUAL` for `depth_compare` at :699).

**Why it is not final.** Every field added since ABI 0.16 fails CLOSED and the ABI says so explicitly: `polygon_mode::MAX` (wire.rs:1151) — "A host MUST reject anything above this rather than clamp: … rasterizing filled 'just in case' is the silent-wrongness outcome the field exists to prevent"; `tex_swizzle::is_valid`; `tex_format::bytes_per_pixel` returning 0. These two survivors contradict that rule, and this exact fallback has already shipped two real bugs that the file itself records: wire.rs:794 ("a 4-vertex fan replayed as a single triangle and a full-screen background quad rendered as exactly HALF the screen") and wire.rs:494-499 (the widest-float fallback "does not degrade gracefully … a 4-byte attribute described as 16 bytes makes a bound buffer look a whole element short, which the guest's fail-closed stream check then refuses — losing the device and blanking the process"), which directly refutes the "(fail-safe: …)" claim still standing at line 476. A newer guest sending a topology or attribute format this host has not learned gets silently wrong pixels instead of a rejected submit.

**Final code would be.** `vk_topology` and `vk_vformat` each gain a `MAX` constant and a `pub const fn is_valid(tag: u32) -> bool`, mirroring `polygon_mode::MAX` / `tex_swizzle::is_valid`; the doc comments are rewritten to say a host MUST reject an unknown tag; the host's `map_topology`/`map_vformat`/`map_compare` return `Option<vk::…>` and the decode fails the submit closed (fence still retired) rather than substituting a default. Same treatment for `depth_compare`, `index_type` and `cull_mode`.

**Closed — the topology and every vertex-attribute format are bounded at the DECODE boundary (vk_topology::MAX / vk_vformat::MAX) instead of failing open deeper in. Neither fold was a fail-safe: an unknown topology mapped to TRIANGLE_LIST turns 'we do not know this' into 'we are sure it is a list' AND DRAWS — the item-6 fan-as-one-triangle bug is exactly that fold — and an unknown vertex format mapped to RGBA32F makes the host fetch 16 bytes per vertex from a stream sized for 4, which robustBufferAccess answers with zeros: a mesh that renders, collapsed onto the origin**

### [x] A004 — `crates/infinigpu-abi/src/wire.rs:1462` — 🔴 risk · effort small

`packed_row_pitch` computes `width * bytes_per_pixel(tag)` (and `width.div_ceil(4) * block_bytes(tag)`) in `u32` on a fully guest-controlled `TextureDescWire::width`, and `row_pitch_is_valid` (line 1488) validates the guest's declared pitch against that result.

**Why it is not final.** The sibling helper `image_bytes` was deliberately widened for exactly this — "Returns a `u64` because a 16 B/px RGBA32 target at 16384x16384 overflows `u32`" (line 1447) — but the pitch pair was left at `u32`. `td.width` reaches both unclamped from the wire (infinigpu-device/src/lib.rs:1209 and :1225; the only prior check is `w == 0 || h == 0`). The workspace release profile sets no `overflow-checks`, so at 16 B/px a width ≥ 2^28 wraps to a small value: `row_pitch >= packed_row_pitch(...)` then passes trivially, i.e. the validator documented as the reason a pitch is safe to hand to `VkBufferImageCopy::bufferRowLength` can approve a pitch smaller than one row. In a debug or `cargo test` build the same expression is a guest-reachable arithmetic-overflow panic in a process serving untrusted VMs.

**Final code would be.** `packed_row_pitch` returns `u64` (matching `image_bytes`) or `Option<u32>` via `checked_mul`, `row_pitch_is_valid` compares in `u64`, and the callers in infinigpu-device propagate the `None`/zero as the existing fail-closed reject — no `u32` arithmetic anywhere on a guest-supplied extent.

**Closed — 0a4cc67 — packed_row_pitch/row_pitch_is_valid compute and compare in u64**

### [x] A052 — `crates/infinigpu-ring/src/lib.rs:71` — 🔴 risk · effort medium

`unsafe impl<T: Send> Sync for Slot<T>` is justified by "SPSC discipline … serialises all access to a given slot through the tail/head Release/Acquire edges; no two threads ever alias one slot", and `pop` reads the slot with a plain non-atomic `p.read()` (line 253) — but in production the producer is the untrusted guest and the slots live in guest RAM.

**Why it is not final.** The soundness argument assumes a cooperative producer. A hostile guest can publish `tail`, then keep rewriting the same descriptor slot while the host reads it — nothing in the shared mapping prevents it. That is a data race (UB), not merely a stale value, and the device's own drainer already knows the guest does this: infinigpu-device/src/drain.rs:54-55 reads "the descriptor slot is guest-writable (TOCTOU) and we never trust its order". The loom model checks a well-behaved SPSC pair, so it cannot catch this; the guarantee the comment states is simply not one this deployment can hold.

**Final code would be.** The shared-memory consumer path reads the descriptor with `ptr::read_volatile` (or per-word relaxed atomic loads over a `repr(C)` view), so a concurrent guest write yields an arbitrary-but-defined value that the existing downstream validation already rejects; the SAFETY comment is rewritten to state that the consumer tolerates concurrent producer writes rather than asserting they cannot occur, and it distinguishes the trusted in-process producer (`push`) from the untrusted shared-memory one.

**Closed — Slot::pop reads with ptr::read_volatile, and the soundness argument now matches the threat model instead of contradicting it: the SPSC edges order every protocol-abiding access, but the producer is a GUEST and may keep rewriting a slot it already published, so 'no two threads ever alias one slot' was false where it mattered most. A concurrent rewrite now yields an arbitrary-but-defined value that downstream validation already rejects, rather than a data race. The requirement that makes that true — every bit pattern of T must be a valid T — is written down on Ring and on ring_over_shared's safety contract, since Copy alone does not give it**

### [x] A053 — `crates/infinigpu-ring/src/lib.rs:230` — 🔴 risk · effort small

`push` derives the completion seqno from the 32-bit ring index — `let seqno = tail.wrapping_add(1) as u64` — while `RingIndices::seqno_submit`/`seqno_retired` are `u64` and the crate header calls it a "monotonic retired seqno".

**Why it is not final.** The value wraps back to 1 after 2^32 submits, and `is_fence_signaled` (line 282) resolves fences with `self.retired() >= seqno`, so every fence outstanding across the wrap never signals again — a hung guest, not a dropped frame. At the segment-batching rates this ABI is built for (wire.rs:388 measures 8.7 segments per render pass) 2^32 is reachable by a long-lived VDI session. The same predicate is self-contradicting: its doc says "wrap-safe over the 64-bit space" but the `&& self.retired() >= seqno` clause defeats the `wrapping_sub(seqno) < 1<<63` test it is ANDed with, and it loads the atomic twice so the two halves can observe different values.

**Final code would be.** The producer keeps its own `u64` monotonic counter (or widens `tail` bookkeeping) so `seqno_submit` uses the full 64-bit space the wire struct already reserves; `is_fence_signaled` loads `retired()` exactly once into a local and returns `retired.wrapping_sub(seqno) < (1u64 << 63)` alone — the genuinely wrap-safe form its doc claims.

**Closed — 0a4cc67 — push derives the seqno from seqno_submit, not the 32-bit ring index**


## Host device server (vfio-user PCI model)

### [x] A005 — `crates/infinigpu-device/src/dma.rs:53` — 🔴 risk · effort small

`DmaTable::map` inserts the new `Mapping` into the BTreeMap keyed by `iova` without unmapping whatever occupied that key, and `Mapping` has no `Drop` — only `unmap()`/`clear()` ever call `munmap` — so a re-MAP at a live iova leaks the previous mmap for the process lifetime, and an overlapping map at a different base is accepted silently.

**Why it is not final.** The type's own doc asserts an invariant nothing enforces: 'A set of non-overlapping guest-physical → host-virtual mappings', and the `_fd` comment notes 'The mmap keeps the pages alive independently' — which is exactly why the replaced `Mapping` being dropped does not release it.

**Final code would be.** `map()` first unmaps any existing entry at `iova`, then rejects (or unmaps) any entry whose interval overlaps `[iova, iova+size)`, returning an `io::Error` so the condition is reported rather than absorbed. Failure today: QEMU re-registers guest RAM without a preceding `DMA_UNMAP` (guest reboot / memory re-registration) — GBs of host VA are leaked, and if the new base differs, `resolve()`'s `range(..=addr).next_back()` can pick the stale interval, pass its bounds check, and let every subsequent present read and every writeback write the dead pages: wrong or torn frames with no error anywhere in the stack.

**Closed — 15e405d — DmaTable::map unmaps first, refuses overlapping intervals**

### [x] A006 — `crates/infinigpu-device/src/lib.rs:1133` — 🔴 risk · effort medium

`DrawCmd::count`, `first`, `vertex_offset` and `first_instance` are decoded straight from the wire and passed unvalidated to `cmd_draw`/`cmd_draw_indexed` (replay/src/lib.rs:10362-10372); nothing checks them against the forwarded vertex/instance/index stream lengths.

**Why it is not final.** The decoder comment at 1131-1134 states that an out-of-range `first_instance` "is caught by the vertex-input bound check below (`inst_count`), not by guessing here" — there is no `inst_count` anywhere in either crate (`rg -n 'inst_count'` matches only this comment). The actual protection is that `HostGpu::open` enables the full `get_physical_device_features` set (replay/src/lib.rs:3429/3461), which happens to include `robustBufferAccess`; that is an implicit, undocumented dependency, and nothing states it or asserts it.

**Final code would be.** Either validate at the trust boundary in `decode_forwarded_cmdlist` — reject when `first + count` exceeds `vdata_len/stride` (or `idata_len/idx_stride` for an indexed draw) or `first_instance + instance_count` exceeds `inst_data_len/inst_stride`, the check the comment already promises — or, at minimum, assert `core_features.robust_buffer_access == vk::TRUE` at device-create time and fail `open()` loudly if the physical device does not report it, so the safety argument is enforced rather than assumed.

**Closed — every draw is bounded against the streams its own tail declares, in the right index space: an indexed draw's first+count against the forwarded INDICES, a non-indexed one's against the VERTICES, and first_instance+max(instance_count,1) against the INSTANCES — summed at 64 bits so it cannot wrap into a passing value. robustBufferAccess bounds the FETCH, not the DRAW, so count=4e9 was still four billion vertices of zeroes; it stays as the backstop for the one thing the decoder cannot see, an indexed draw's index VALUES. An absent stream bounds nothing (a bufferless gl_VertexIndex draw, a draw with no per-instance attributes) rather than getting an invented cap. The guest side was made exact to match: an indexed draw's count is now clamped into the forwarded index span the same way its first is rebased into it — and reported once — because that span is clamped to what the bound index buffer holds, so an app drawing past its own index buffer used to leave the wire asking for indices the payload never carried**

### [x] A007 — `crates/infinigpu-device/src/lib.rs:1402` — 🟡 provisional · effort small

BAR0 offsets 0x0F00/0x0F04/0x0F08 give the guest an arbitrary 32-bit peek/poke into its own RAM through the device: program `dbg::DMA_ADDR_LO/HI`, then a read of `dbg::DMA_DATA` does `self.dma.read_u32(self.dbg_dma_addr)` (lib.rs:2014) and a write does `self.dma.write_u32` (lib.rs:2082).

**Why it is not final.** The module's own doc says it: 'Test/debug scaffolding registers in a reserved BAR0 sub-range. These let the loopback test drive DMA through the seam; they are **not** part of the guest ABI and will be removed once the real ring decoder lands.' The real ring decoder landed (`drain.rs` + `drain_ctx`), and the only consumer in the tree is `tests/loopback.rs:167-184` — this is test-only code sitting in the guest-reachable production register file.

**Final code would be.** `pub mod dbg`, the `dbg_dma_addr` field and the three arms in `bar0_read_u32`/`bar0_write_u32` are gone, and loopback.rs proves zero-copy DMA through the real descriptor ring the way `tests/pr4_vfio_user.rs` already does. If bring-up still needs the poke registers, they live behind a `#[cfg(feature = "dbg-regs")]` that is off in the shipped binary.

**Closed — the debug peek/poke registers are gone from the register file.** `pub mod dbg`, the
`dbg_dma_addr` field and the three `bar0_read_u32`/`bar0_write_u32` arms are deleted: every shipped
device was exposing an arbitrary 32-bit read/write into the VM's own RAM through BAR0 for the benefit
of one test assertion. `loopback.rs`'s section (c) went with them, and nothing is lost —
`pr4_vfio_user.rs` proves the same seam through the REAL path (a DMA-mapped memfd holding a live SPSC
ring, the doorbell rung, the drained head and retired fence written back into the guest's own index
page), which is a strictly stronger statement made over the interface the guest actually uses.

### [ ] A008 — `crates/infinigpu-device/src/lib.rs:2036` — 🟡 provisional · effort large

The trapped doorbell write runs the entire ring drain inline on the single vfio-user callback thread — payload DMA read, decode, broker run-lock wait, vkQueueSubmit, fence wait and writeback — so the guest vCPU and QEMU's BQL are parked for the whole GPU round trip (measured elsewhere in this file at multiple ms/frame).

**Why it is not final.** `src/mailbox.rs` is 206 lines of fully unit-tested infrastructure written for exactly this and has ZERO callers anywhere in the repo (only `pub mod mailbox;` at lib.rs:20). Its module doc states the rule this path breaks: 'GPU convert/composite work must **never** run on the single vfio-user callback thread: parking that thread across a GPU submit + broker throttle freezes the guest vCPU and QEMU's BQL … The fix is to hand each present off to a per-VM worker thread and let the callback thread return immediately.' And `serve()` admits it at lib.rs:4271-4272: 'The proper fix — running the whole GPU drain on a worker thread so the callback never blocks — is a follow-up.'

**Final code would be.** `drain_ctx` pops the bounded batch on the callback thread (that part is cheap and already borrow-split for it) and `mailbox::Sender::post`s the owned batch to a per-VM worker thread that owns the SharedGpu handle, the VmTicket and the present; the callback returns immediately, and the worker publishes the retired seqno on the shared index page + the register mirror when the submit completes. The alternative final state is deleting mailbox.rs and withdrawing its module doc — but shipping both the rule and its violation is not a final state.

### [x] A009 — `crates/infinigpu-device/src/lib.rs:2344` — 🔵 polish · effort small

`execute_descriptor` heap-allocates and zero-fills a fresh `vec![0u8; len]` for every drained descriptor — up to the 64 MiB `MAX_PAYLOAD` cap — and the very next line overwrites all of it with `self.dma.read`.

**Why it is not final.** This is the exact pattern the crate diagnosed and fixed twice already, but never applied here: `preload_buf` (lib.rs:239-248 — 'This used to be a fresh `vec![0u8; w*h*4]` per LOAD segment: at 1080p that is an 8.3 MB `mmap`, ~2000 minor page faults … Measured at **3.5 ms per preload**') and `present_read_buf` (lib.rs:249-253). The descriptor payload is the hottest of the three — it carries every forwarded submit's SPIR-V + vertex/index + inline texture bytes, once per submit, on the same parked callback thread.

**Final code would be.** A persistent `desc_payload_buf: Vec<u8>` field, `std::mem::take`n for the duration of the descriptor (the same dance `preload_buf` uses to keep `&mut self` available for `execute_resource`/`dispatch_submit`), grown only past its high-water mark, sliced as `&buf[..len]` so a larger predecessor's tail is never visible, and moved back before any return.

**Closed — the drained descriptor's payload is read into a PERSISTENT grow-only desc_payload_buf, taken out for the duration (the preload_buf dance) so &mut self stays available to dispatch_submit, and put back on every exit path. It was a fresh vec![0u8; len] per descriptor — the third and hottest instance of a pattern this file had already diagnosed and fixed twice, carrying every forwarded submit's SPIR-V, vertex/index and inline texture bytes on the parked vfio-user callback thread, with the kernel zeroing pages the very next DMA read overwrites in full. Sliced as [..len] so a larger predecessor's tail is never visible**

### [x] A010 — `crates/infinigpu-device/src/lib.rs:2344` — 🔵 polish · effort small

`execute_descriptor` does `let mut payload = vec![0u8; len];` for every drained descriptor — a fresh zeroed allocation (up to the 64 MiB cap, in practice hundreds of KiB to megabytes of SPIR-V + vertex + texture bytes per 3D submit) that is freed at the end of the call.

**Why it is not final.** This runs inline on the single vfio-user callback thread with the guest vCPU parked, on the 3D hot path. This file already identified and fixed exactly this pattern one function away: `present_read_buf` (line 3623) and `preload_buf` (line 2874/2891) are persistent high-water buffers precisely because "a `vec![0u8; fb_bytes]` here was an 8.3 MB calloc-and-free per present ... the kernel zeroes pages the very next line overwrites in full, and the map/fault/unmap churn lands in the tail" — and it notes the cost was being misattributed to the DMA hop. The submit path pays the same cost, unmeasured.

**Final code would be.** Add a persistent `submit_payload_buf: Vec<u8>` to `InfinigpuBackend`, grow-only (`if buf.len() < len { buf.resize(len, 0) }`), DMA-read into `&mut buf[..len]`, and pass `&buf[..len]` onward — the same shape as `present_read_buf`. Take the buffer out with `std::mem::take` around the `&mut self` dispatch and put it back, exactly as `preload_buf` already does.

**Closed — the drained descriptor's payload is read into a PERSISTENT grow-only desc_payload_buf, taken out for the duration (the preload_buf dance) so &mut self stays available to dispatch_submit, and put back on every exit path. It was a fresh vec![0u8; len] per descriptor — the third and hottest instance of a pattern this file had already diagnosed and fixed twice, carrying every forwarded submit's SPIR-V, vertex/index and inline texture bytes on the parked vfio-user callback thread, with the kernel zeroing pages the very next DMA read overwrites in full. Sliced as [..len] so a larger predecessor's tail is never visible**

### [x] A011 — `crates/infinigpu-device/src/lib.rs:2434` — 🟡 provisional · effort small

`present_resource_flush` (2434) and `map_resource_pixels` (2555) each re-derive the one-contiguous-segment rule inline with a `_ =>` arm: a multi-segment resource silently skips the present, and a multi-segment texture silently degrades to a 1×1 opaque-white placeholder.

**Why it is not final.** Both arms are labelled as unfinished — 'segment scatter-gather is a later rung' (2433) and 'multi-segment scatter is a later rung' (2554) — and they are now redundant: `resource.rs` enforces the contract once at `attach_backing` (`ResourceError::BackingNotContiguous`) and documents `backing_range()` as 'The one accessor for a blob's backing address … callers do not re-check it'. These two sites are precisely the callers still re-checking it, and their skip paths turn a rejected attach into an unexplained dropped frame.

**Final code would be.** Both sites read `let seg = self.resources.backing_range(res_id)?;` (with `map_resource_pixels` keeping its `seg.len >= len` coverage check), the local `match r.backing.as_slice()` blocks and the two 'later rung' comments are deleted, and the only place a multi-segment payload is refused — with a named error — is `attach_backing`.

**Closed — the one-contiguous-segment rule is enforced ONCE, at attach_backing, with a named error (ResourceError::BackingNotContiguous) — and the two sites that used to re-derive it inline now read it through backing_range(), so a rejected resource is a refusal at the boundary instead of a dropped frame (present) or a 1x1 white placeholder (texture) with nothing logged. Closed as a GENUINE limit rather than as multi-segment support: the data plane is built on one host mapping per blob, and the guest KMD allocates blob backing with a single dma_alloc_coherent and sends num_entries = 1 at both emit sites (infinigpu.c:990, 1233), so a multi-segment payload is malformed, not unsupported. Both remaining skip paths (no scanout binding, no backing attached) log with the res_id**

### [x] A012 — `crates/infinigpu-device/src/lib.rs:2434` — 🟡 provisional · effort medium

`present_resource_flush` resolves the scanout blob's address with `match r.backing.as_slice() { [seg] => seg.addr, _ => { warn; return } }` — a non-single-segment blob makes the whole present return without presenting.

**Why it is not final.** "Phase-1 shortcut: a single contiguous backing segment (dma_alloc_coherent). Multi-segment scatter-gather is a later rung." The consequence is worse than the texture case at line 2555: the frame is dropped entirely, so a guest whose framebuffer blob is scatter-backed shows a frozen display while its fences keep retiring in `drain_ctx` and everything reports healthy — the failure surfaces only as one `log::warn!` per frame.

**Final code would be.** The present path walks the segment list (the damage rect already restricts which segments are touched) and patches each segment's contribution into the persistent `ScanoutBuffer`; a genuinely unresolvable backing raises a device-level error rather than silently skipping a present.

**Closed — the one-contiguous-segment rule is enforced ONCE, at attach_backing, with a named error (ResourceError::BackingNotContiguous) — and the two sites that used to re-derive it inline now read it through backing_range(), so a rejected resource is a refusal at the boundary instead of a dropped frame (present) or a 1x1 white placeholder (texture) with nothing logged. Closed as a GENUINE limit rather than as multi-segment support: the data plane is built on one host mapping per blob, and the guest KMD allocates blob backing with a single dma_alloc_coherent and sends num_entries = 1 at both emit sites (infinigpu.c:990, 1233), so a multi-segment payload is malformed, not unsupported. Both remaining skip paths (no scanout binding, no backing attached) log with the res_id**

### [x] A013 — `crates/infinigpu-device/src/lib.rs:2555` — 🟡 provisional · effort medium

`map_resource_pixels` resolves a by-res_id texture only when its guest backing is a single contiguous segment: `match r.backing.as_slice() { [seg] if seg.len >= len => seg.addr, _ => return None }`.

**Why it is not final.** The comment states the shortcut outright: "Single contiguous backing only (CMA GEM), covering the whole texture — same shortcut as present_resource_flush; multi-segment scatter is a later rung." Multi-segment backings are a first-class wire case, not hypothetical: `RESOURCE_ATTACH_BACKING` accepts up to the `MAX_MEM_ENTRIES` cap and `ResourceTable::attach_backing` stores a `Vec<BackingSegment>` (crates/infinigpu-device/src/resource.rs:33, 98) with a dedicated multi-segment test at resource.rs:223-233. A scatter-backed texture takes the `!ok` branch at line 2522 and becomes a 1x1 opaque-white image — the exact silent failure mode that made every accelerated client window composite as a white rectangle before ABI 0.27, with nothing logged at any level.

**Final code would be.** Multi-segment backings resolve too: either gather-copy the segments into the staging buffer the upload path already owns, or issue one `VkBufferImageCopy` region per segment; the 1x1 placeholder is reserved for genuinely unmappable resources, and taking it logs (rate-limited) with the res_id and segment count.

**Closed — the one-contiguous-segment rule is enforced ONCE, at attach_backing, with a named error (ResourceError::BackingNotContiguous) — and the two sites that used to re-derive it inline now read it through backing_range(), so a rejected resource is a refusal at the boundary instead of a dropped frame (present) or a 1x1 white placeholder (texture) with nothing logged. Closed as a GENUINE limit rather than as multi-segment support: the data plane is built on one host mapping per blob, and the guest KMD allocates blob backing with a single dma_alloc_coherent and sends num_entries = 1 at both emit sites (infinigpu.c:990, 1233), so a multi-segment payload is malformed, not unsupported. Both remaining skip paths (no scanout binding, no backing attached) log with the res_id**

### [x] A014 — `crates/infinigpu-device/src/lib.rs:3206` — 🟡 provisional · effort small

In `submit_vulkan`'s non-cmdlist arm, the op dispatch is `match op { vk_op::TRIANGLE => render_triangle, _ => render_clear }` — every unrecognised op word silently renders a solid clear and DMA-writes it over the guest's scanout, then retires the fence as a success.

**Why it is not final.** The comment labels it "vk_op::CLEAR + forward-compat default", but forward-compat here means overwriting the guest's framebuffer with a colour it never asked for and reporting completion. Every other unknown wire value in this same decode spine is refused with a stated reason and a log line — unknown render-target format (lib.rs:2658), unknown swizzle code (1217), unknown polygon mode (1326), unknown row pitch (1225), unsupported encoding (2228), unsupported batch segment op (2827) — each with a comment saying a value neither side names is a disagreement about the encoding, not a value to round off.

**Final code would be.** `match op { vk_op::TRIANGLE => ..., vk_op::CLEAR => ..., other => { log::warn!("vulkan submit ctx={ctx}: unknown op {other} — dropped"); self.ring_retired[ctx] = sc.seqno; return; } }` — drop the submit, retire the fence so the ring cannot wedge, and leave the guest's scanout untouched.

**Closed — an op word neither side names is a disagreement about the encoding, so submit_vulkan drops it and says so instead of falling through to render_clear — which overwrote the guest's whole framebuffer with a colour it never asked for and then retired the fence as a success. The fence still retires, so the ring cannot wedge behind the dropped submit; the scanout is left untouched. Now matches what every other unknown value in this decode spine already did**

### [x] A015 — `crates/infinigpu-device/src/lib.rs:3250` — 🔵 polish · effort small

The profiler's `zerocopy` counter is bumped from the OUTER `use_zerocopy` (2785), which is only an eligibility flag: the inner shadow at 3007 (`&& fwd.geometry.is_none() && cfmt_is_rgba8`), a `None` from `host_ptr`, and a failed zero-copy render that latches the feature off (3046-3051) all leave the counter incremented for a submit that actually took the one-copy present.

**Why it is not final.** The code contradicts the invariant its own comment claims at 2782-2784: 'Excluded here rather than only inside the branch so the counter at the bottom cannot over-report it.' The neighbouring `seed_zc`/`wb_zc` counters are set from the fact (`guest_pages.is_some()`, `guest_dst.is_some()`), which is the correct pattern already present in the same function.

**Final code would be.** A `did_zerocopy` bool set where `zc_result = Some(..)` is assigned, and `c.zerocopy += 1` driven from it — so the counter reports what happened, like `seed_zc`/`wb_zc`, rather than what was permitted.

**Closed — the zerocopy counter is driven by did_zerocopy, set where the zero-copy render actually succeeds, instead of by the outer eligibility flag — which the inner shadow narrows further (bufferless + RGBA8), a declined host_ptr import bypasses, and a failed render latches off while falling back that same frame. It now reports what happened, like seed_zerocopy/wb_zerocopy beside it, which is what the comment next to the flag already claimed**

### [x] A016 — `crates/infinigpu-device/src/lib.rs:3295` — 🔴 risk · effort small

`present_scanout` (the full-frame `DISPLAY_SCANOUT` path) consumes a guest-drawn framebuffer without calling `invalidate_elision()`, so neither the forwarded-frame elision cache nor the host's PASS-RESIDENCY claim on that scanout address is dropped.

**Why it is not final.** Every other path that observes the guest touching a scanout invalidates — `present_scanout_damaged` (3466), `present_resource_flush` (2447), `render_clear_present` (4007), `dma_map` (4114), `dma_unmap` (4140). The full-frame twin of 3466 is the only one that does not, and the justification written at 3466 ('a damaged 2D present can overwrite a cached forwarded buffer') applies verbatim to a full-frame present.

**Final code would be.** `present_scanout` opens with the same two lines as `present_scanout_damaged`: take the residency snapshot, then `self.invalidate_elision();` (which also drops `forget_resident_targets`), before any read or stream. Concrete failure today: a forwarded frame is rendered into scanout A (host records `last_forwarded_hash[A]` and keeps A resident); the guest then CPU-draws into A and issues `DISPLAY_SCANOUT`; both stale claims survive, so with `INFINIGPU_ELIDE_UNCHANGED=1` the next identical forwarded payload for A is elided against pixels that are no longer there, and the next `FORWARDED_CMDLIST_LOAD` segment for A loads the stale host-resident surface instead of the guest's — silently discarding the guest's 2D content with no log line.

**Closed — present_scanout drops the host's claims on the address before it overwrites it — invalidate_elision() at the top, exactly what its damaged twin and every other guest-touches-a-scanout path already did; without it the elision cache still held the hash of the last RENDERED frame (so a later matching forwarded frame was elided into a frame that never appears) and the pass-residency claim survived to seed a LOAD segment from an image guest memory no longer matched**

### [x] A017 — `crates/infinigpu-device/src/lib.rs:3322` — 🔵 polish · effort small

The full-frame present allocates and zero-fills the whole framebuffer read buffer per frame (`vec![0u8; total]`, up to the 64 MiB cap) plus a `w*h*4` BGRA buffer (3352) and a `w*h*3` RGB buffer (3351), all on the guest-blocking callback thread, and then discards the BGRA at the end of the call.

**Why it is not final.** `self.present_read_buf` and `self.last_scanout` exist for exactly this cost and are used by the damage path (3620-3624, 3633-3641) with the reasoning spelled out at 3612-3621 ('a `vec![0u8; fb_bytes]` here was an 8.3 MB calloc-and-free per present on the vfio-user callback thread with the guest vCPU parked'). `present_scanout` was never converted, and it additionally throws the persistent surface away at 3336 (`self.last_scanout = None`), so it can neither reuse one nor leave one behind.

**Final code would be.** `present_scanout` reads into `self.present_read_buf` (grown to high-water, as at 3620-3624) and swizzles into the persistent `ScanoutBuffer` through the same take-and-reuse path the full-damage branch uses, keeping `last_scanout` valid for the next present instead of nulling it and re-allocating three Vecs every frame.

**Closed — present_scanout reads into the persistent present_read_buf and swizzles into a persistent present_bgra_buf, both grown to high-water and moved out for the duration so &mut self stays available (the preload_buf dance), put back on every exit. It was three fresh Vecs per frame — an 8.3 MB calloc-and-free at 1080p plus a w*h*4 BGRA — on the vfio-user callback thread with the guest vCPU parked, which is exactly the cost the damaged path had already been rewritten to remove. The RGB buffer stays per-call and says why: it is only built under present_dir, a dev-only dump path**

### [x] A018 — `crates/infinigpu-device/src/lib.rs:3665` — 🔵 polish · effort small

The incremental damage branch of `present_scanout_damaged` allocates `let mut rows = vec![0u8; dw*dh*4];` per present, plus `let mut scratch = vec![0u8; dw*4]` at 3679 (and the full-rebuild branch allocates its own `scratch` at 3645).

**Why it is not final.** Same guest-blocking vfio-user callback thread, same per-frame calloc-and-free the sibling branch was explicitly rewritten to eliminate (line 3613-3622: "Persistent, exactly as `preload_buf` — and for the same reason ... an 8.3 MB calloc-and-free per present on the vfio-user callback thread with the guest vCPU parked"). The fix was applied to `present_read_buf` on the full path and to the row scratch nowhere; on a drag/scroll the damage rect is routinely several MB, and the allocation sits inside the `t_read` window so it is again reported as DMA time rather than allocation.

**Final code would be.** Reuse the existing `present_read_buf` (grow-only) for the damaged-rows staging instead of a fresh `rows` Vec, and hold the one-row `scratch` as a persistent grow-only field on the backend rather than allocating it per present on both branches.

**Closed — the damaged present's per-frame allocations are gone from both branches: the damaged ROWS staging (dw*dh*4 — routinely several MB on a drag or scroll, and allocated inside the t_read window so its cost was reported as DMA time) now comes from the persistent present_read_buf, and the one-row tracking scratch from a new persistent present_scratch_row. The full-rebuild branch hoists present_hint into a local so the loop holds one borrow of self instead of two**

### [x] A019 — `crates/infinigpu-device/src/lib.rs:3919` — 🟡 provisional · effort medium

A `CURSOR_UPDATE` carrying its sprite by resource id (`cursor_flags::SHAPE_BY_RESID`) is dropped on the floor — no DEFINE and no MOVE reaches the viewer, so the client-side cursor plane freezes on whatever shape it last had.

**Why it is not final.** The comment states the dependency and that it is unmet — 'res_id shapes need PR4's ResourceTable; not resolvable yet — drop' — but PR4's ResourceTable is a field of this very struct (`self.resources`), and `map_resource_pixels` (2551) already performs exactly the res_id → bounds-checked host address resolve that this needs for by-resid textures.

**Final code would be.** The by-resid branch resolves the sprite through the same accessor (`backing_range` + `DmaTable::host_ptr`, sized `pitch * height` and already bounded by `cursor_shape_ok`'s 256×256 / `CURSOR_MAX_BYTES` caps), de-pitches into the existing tightly-packed BGRA body and calls `send_plane` on the same DEFINE path as an inline shape; a genuinely unresolvable res_id logs and drops, exactly as the unmapped `shape_ref` case at 3947 already does.

**Closed — a CURSOR_UPDATE carrying its sprite by res_id resolves through the same accessor by-resid textures use (backing_range, length-checked against pitch*height, on top of cursor_shape_ok's 256x256 / CURSOR_MAX_BYTES bound) and takes the ordinary DEFINE path. It used to be dropped outright — no DEFINE and no MOVE reached the viewer, so the client-side cursor plane froze on its last shape — on the grounds that it needs PR4's ResourceTable, which is a field of that same struct. An unresolvable or short res_id logs and drops, exactly as the unmapped-address case beside it. The shape cache is keyed by the RESOLVED address so a res_id and a raw address sharing a numeric value cannot alias**

### [x] A020 — `crates/infinigpu-device/src/profile.rs:129` — 🔵 polish · effort small

`Counters::texture_bytes` is never incremented anywhere in the crate, yet `flush()` prints it as `tex={:.1}MiB` (profile.rs:383) in the same line as real measurements.

**Why it is not final.** There are exactly two references to the field in the whole workspace: its declaration (129) and its format argument (383). Every report therefore carries `tex=0.0MiB`, which reads as a measured zero rather than an absent measurement — the failure mode this file elsewhere explicitly guards against ('a probe that returns a structural zero … looks like an answer', lib.rs:3477-3479).

**Final code would be.** Either the counter is fed where the byte counts are already known — the inline-pixel branch of `decode_forwarded_cmdlist` and `resolve_resid_textures`, which returns its total — or the field and its column are deleted, so no line in the perf report is a permanent zero pretending to be data.

**Closed — texture_bytes is fed from the inline texture pixels each segment carries (Self::inline_texture_bytes), the twin of the by-res_id bytes tex_resid already reports — so tex=...MiB is a measurement instead of a permanent structural zero sitting in a column of real ones**

### [x] A021 — `crates/infinigpu-device/src/resource.rs:158` — 🔴 risk · effort small

`set_scanout` validates that `stride >= width*4` and that the dimensions are in range, but never checks that the bound resource's declared `size` (and therefore its attached backing) actually covers `stride * height`.

**Why it is not final.** `present_resource_flush` (device/src/lib.rs:2456-2467) builds a `ScanoutPresentDamaged` from the binding's `width/height/stride` aimed at `backing_addr`, and `present_scanout_damaged` then DMA-reads `pitch * height` bytes from it. `attach_backing` only guarantees `seg.len >= res.size`. A guest that creates a 4 KiB blob, attaches 4 KiB of backing, and binds it as a 1920x1080 scanout makes the host read ~8 MB starting at that blob — `DmaTable::read` succeeds because the whole range is inside the guest-RAM mapping — and streams those bytes to the infiniPixel viewer. Unrelated guest memory is disclosed to the display stream, which is watched by operators, not only by the VM's owner.

**Final code would be.** In `set_scanout`, after the dims/stride checks: `let need = (stride as u64).checked_mul(height as u64).ok_or(ResourceError::BadDims)?;` and reject with `ResourceError::BackingTooSmall` when the resource's `size` is smaller. Re-check on `attach_backing` too, since the binding may precede the backing. This is the same fail-closed "the declared geometry must fit what the guest actually provided" rule `attach_backing` already enforces for the blob itself.

**Closed — 15e405d — set_scanout rejects a scanout claiming more than its blob holds**


## Host replay (Vulkan execution on the real GPU)

### [x] A030 — `crates/infinigpu-replay/src/lib.rs:308` — 🔵 polish · effort small

`Geometry::uniforms` is `Vec<UniformBlock<'a>>` while every other payload field on the same struct is a borrowed slice (`vertex_data`, `attrs`, `draws`, `push_constants`, `textures`, …). The device consequently builds that Vec per segment per submit (`infinigpu-device/src/lib.rs:753-757`, a `.iter().map().collect()`).

**Why it is not final.** The owned `Vec` buys nothing — the elements are themselves `Copy` borrows into memory the caller already owns for the whole submit — and it forces one heap allocation on the hot path per segment, ~8 per frame at ~60 fps, in the same function that goes to lengths to borrow everything else. The `textures` field shows the intended pattern: the device materialises `textures_view()` into a `Vec` the caller keeps alive and hands `Geometry` a `&[Texture]`.

**Final code would be.** `pub uniforms: &'a [UniformBlock<'a>]`, with `OwnedForwardedDraw` growing a `uniforms_view()` that mirrors `textures_view()` — the Vec lives beside the textures Vec in the caller's frame and `as_draw` borrows it, so a submit allocates nothing here.

**Closed — `Geometry::uniforms` is a borrowed slice like every other payload field.** The device
materialises it as `uniforms_view()` beside `textures_view()`/`extra_targets_view()` and `as_draw`
borrows it, so a submit allocates nothing here — it used to build one `Vec` per segment per frame
(~8/frame at 60 fps) holding nothing but `Copy` borrows into memory the submit already owned. The
tests that built uniform blocks inline now hoist them next to the fixtures they borrow, which is the
same lifetime rule the texture views already followed.

### [x] A031 — `crates/infinigpu-replay/src/lib.rs:1755` — 🔵 polish · effort medium · CLOSED 2026-07-30

`desc_sig_of` runs `spirv_reflect::reflect` over BOTH forwarded SPIR-V blobs on every call, and it is called once per segment per submit (line 7428 for a batch, 6954 for a single segment). Each `reflect` walks the whole module and builds six fresh `HashMap`s plus two `Vec`s; the guest ICD re-sends the full SPIR-V every frame, so nothing is reused.

**Why it is not final.** The result is a pure function of the two blobs and is already keyed elsewhere by content: `pipeline_for` computes `hash_spirv(vs)`/`hash_spirv(fs)` ten lines later (4459-4460) and uses them to memoize the far more expensive pipeline. A live batch of ~8 segments therefore walks the SPIR-V words 32 times per frame (2 reflects + 2 hashes per segment) and allocates ~48 HashMaps, to produce a `DescriptorSig` that is byte-identical to the previous frame's in steady state — the same redundancy `GpuObjCache`, `GeomCache`, `TexCache` and `HashMemo` were each built to remove, on the one input that was left out.

**What it is now.** `HostGpu::desc_sig_for` keys the reflection by `(hash_spirv(vs), hash_spirv(fs))`
against a `desc_sigs` map bounded at `MAX_DESC_SIGS = 256` (evict-all, like the other bounded caches
here). All three call sites go through it. In steady state no SPIR-V is reflected at all, where before
a batch of ~8 segments walked both whole modules once per segment per submit and built ~48 HashMaps
to reproduce the previous frame's answer byte for byte.

The memo lives INSIDE `GpuObjCache` rather than in its own field, so the same `clear` that destroys the
shader modules these hashes name empties it too — one lifetime instead of two that can drift apart and
let a stale entry answer for a hash a different module has since taken.

The reflection is computed with the cache lock held. Dropping it to reflect and retaking would let two
threads reflect the same pair concurrently, and this is a submit-path lock those same threads serialize
on for the pipeline cache a few lines later regardless.

`pipeline_for` still computes its own hashes; hoisting them is the remaining sliver and it is not worth
threading two more parameters through for one FNV pass over each blob, which allocates nothing. Validated
on the A5000: 57/57 GPU tests pass, including `render_forwarded_colors_are_correct_and_deterministic`
and the zero-copy ones.

### [x] A032 — `crates/infinigpu-replay/src/lib.rs:1761` — 🔴 risk · effort small

When merging the two stages' reflected resources, a `(set, binding)` declared by both stages is folded with `res[i].stages |= f.stages` — the vertex declaration's type and count are kept and the fragment stage is added to its visibility mask, with no comparison of `ty` or `count`.

**Why it is not final.** The comment immediately above (lines 1758-1760) claims this handles "a type/count disagreement at the same slot" by "keep[ing] the vertex stage's declaration" — but nothing in the code ever looks at `f.ty` or `f.count`. A guest that forwards a vertex shader declaring `set 0, binding 0` as a UNIFORM_BUFFER and a fragment shader declaring the same slot as a COMBINED_IMAGE_SAMPLER produces one layout binding of type UNIFORM_BUFFER with `VERTEX|FRAGMENT` visibility, which is exactly the "two conflicting bindings" the comment says it is avoiding — just expressed as a single wrong one. That layout is then handed to `vkCreateGraphicsPipelines` with a fragment module that samples it; with no validation layers on the shared device this is undefined behaviour in the vendor driver, not a returned error.

**Final code would be.** On a hit, compare `(ty, count)` first. Equal ⇒ OR the stage flags (the real shared-descriptor case). Unequal ⇒ the two modules were compiled against different layouts: reject the whole signature (return `None` from `desc_sig_of`, dropping the submit fail-closed) rather than emit a binding that no shader actually declares. This is the same rule the wire decoders already apply to swizzle, row pitch and polygon mode.

**Closed — the merge takes the LARGER count when both stages declare the same slot (one layout must satisfy both; over-declaring costs unused slots, under-declaring is an out-of-bounds descriptor read), and a type conflict — which no single binding can satisfy — is reported once instead of being resolved in favour of the vertex stage in silence**

### [x] A033 — `crates/infinigpu-replay/src/lib.rs:2648` — 🟡 provisional · effort small

`ResidentGeometry::bytes`, and `ResidentTexture::{width, height, bytes}` (lines 2661-2668), are all `#[allow(dead_code)]` — written on insert and never read; the cache's VRAM bound is enforced entirely by the running `GeomCache::bytes`/`TexCache::bytes` totals.

**Why it is not final.** The doc states the reason outright: "this per-entry copy documents intent / a future per-entry LRU". They are fields kept for a design that has not been built — and they are not free of consequence: a per-entry byte figure that nothing reconciles against the running total is exactly the kind of shadow accounting that goes stale the next time an entry is refreshed in place rather than replaced (`resolve_frame_textures`' refresh path already charges `c.bytes` without touching `ResidentTexture::bytes`, so the two have already diverged).

**Final code would be.** Drop the four fields and the `#[allow(dead_code)]` attributes; the caches keep their running totals, which is what actually bounds them. When a per-entry LRU is written it reintroduces the field it needs, correct at that point, instead of inheriting one that has been silently drifting.

**Closed — the shadow accounting is gone.** `ResidentGeometry::bytes` and `ResidentTexture::{width,
height, bytes}` are deleted with their `#[allow(dead_code)]`. The caches keep their running
`bytes` totals, which is what actually bounds them; the per-entry copies were written on insert,
never reconciled, and had already diverged (the in-place refresh path charges the running total
without touching the entry's own figure). A per-entry LRU will reintroduce the field it needs,
correct at that point, rather than inherit one that has been drifting.

### [x] A034 — `crates/infinigpu-replay/src/lib.rs:2903` — 🟡 provisional · effort small

`UploadCtx::fence` is created in `ensure_upload_ctx` (line 8715) and destroyed in `UploadCtx::destroy` (line 2914), but it is never reset, never passed to `vkQueueSubmit`, and never waited on anywhere in the crate — texture uploads ride the frame's command buffer and the frame's fence (`take_upload_cmd` → the caller's single `queue_submit` at 7190/7638).

**Why it is not final.** The field's doc comment — "Kept for the fallback: still used when uploads cannot ride the frame submit" — asserts a fallback path that does not exist: `record_and_submit_uploads` only records, and there is no second submit anywhere. This is a leftover of the pre-shared-submit design kept in case, and its comment actively misleads the next reader about the upload path's synchronisation.

**Final code would be.** Delete the `fence` field, its `create_fence` in `ensure_upload_ctx` (and that call's error arm, which then collapses into the command-buffer arm), and its `destroy_fence`. If a separate upload submit is ever reintroduced it brings its own fence with it, at which point the comment describes real code.

**Closed — `UploadCtx::fence` is deleted**, with its `create_fence` (whose error arm collapsed into
the command-buffer arm) and its `destroy_fence`. Its doc claimed a fallback submit that does not
exist anywhere in the crate: uploads ride the frame's command buffer and the frame's fence. A fence
created, destroyed, and never submitted or waited on told the next reader the upload path
synchronises somewhere it does not.

### [x] A035 — `crates/infinigpu-replay/src/lib.rs:3654` — 🟡 provisional · effort medium · CLOSED 2026-07-30

`exportable_scanout_handles`, `exportable_buffer_handles`, `export_scanout_fd`, `export_frame_semaphore` (+ `destroy_exported_semaphore` and the `ExportedSurface` type) are ~180 lines of public API with zero callers anywhere in the workspace outside this file's tests — no encoder consumes an exported surface today.

**Why it is not final.** This is capability groundwork for an encoder that does not exist yet, kept in the shipping library in case: `exportable_buffer_handles`' own doc says it exists because "Nothing in this crate probed the buffer case, so any plan that reached for one was reaching for an untested capability" — i.e. it answers a question for a design still being formed. Meanwhile `export_scanout_fd` hands out an OWNED fd with a leak-on-misuse contract and no `Drop`, and `export_frame_semaphore` hands out a `VkSemaphore` the caller must remember to destroy — live footguns with no user to justify them.

**What it is now.** `exportable_buffer_handles`, `export_scanout_fd`, `export_frame_semaphore`,
`destroy_exported_semaphore` and `ExportedSurface` are behind a new `export-surface` Cargo feature,
off by default, with `test` keeping the capability probes running. Nothing in the process that serves
untrusted VMs hands out an owned fd or a caller-destroyed semaphore until something imports one; that
importer is also what would finally validate the ownership contract these carry. Both configurations
build clean under clippy and 57/57 GPU tests pass.

**The finding was wrong about one of the six, and the correction matters.**
`exportable_scanout_handles` is NOT dead: `build_sized_scratch` calls it on every scratch creation to
choose the external-memory handle type the image is CREATED with — a build-time decision that differs
by vendor (NVIDIA exports `opaque_fd` and refuses `dma_buf` for an OPTIMAL colour attachment; Mesa
exports `dma_buf`). "No callers outside this file's tests" was true only because its caller lives in
the same file. It is a live capability probe, not encoder groundwork, and gating it broke the build
immediately. Two fields it feeds — `HostGpu::ext_sem_fd` and `SizedScratch::export_handle` — are kept
unconditionally with the reason written at their declarations: one is a device capability recorded at
creation, the other a property of an image that already exists and cannot be recovered later, so
dropping it would mean the gated path could never be switched on for an image built while it was off.

### [x] A036 — `crates/infinigpu-replay/src/lib.rs:3963` — 🟡 provisional · effort large

Every attachment `build_render_pass` creates sets `stencil_load_op`/`stencil_store_op` to `DONT_CARE` and `DEPTH_FORMAT` is `D32_SFLOAT`, which carries no stencil aspect — so the depth-residency machinery that the surrounding doc says exists to unblock stencil cannot in fact carry any stencil state.

**Why it is not final.** The doc comment admits the gap and defers it: "Stencil itself is deliberately NOT wired here — the aspect is still DONT_CARE and `DEPTH_FORMAT` carries no stencil; adding it is now a self-contained follow-up." `PassLoad::Resident`'s own doc (line 62) meanwhile already advertises the capability as delivered — "which is what unblocks stencil (a Cogl clip writes stencil in one batch and tests it in a later one)" — so the file states both that stencil works and that it is not implemented.

**Final code would be.** Either the follow-up lands — `DEPTH_FORMAT` becomes a `D32_SFLOAT_S8_UINT`/`D24_UNORM_S8_UINT` probe, the stencil ops mirror the depth ops through the same `depth_load` flag, `depth_key_of` folds the guest's stencil state, and the ABI grows the stencil fields `draw_flags` already reserves headroom for — or the residency doc at line 62 stops claiming stencil is unblocked and says only what is true (depth survives a segment boundary).


**Closed (ABI 0.33) — the follow-up landed rather than the doc being retracted.** `DEPTH_FORMAT` is
gone; the format is PROBED once per device from `DEPTH_STENCIL_CANDIDATES`
(`D32_SFLOAT_S8_UINT` first, `D24_UNORM_S8_UINT` as the guaranteed fallback). `D32_SFLOAT_S8_UINT`
leads specifically so buying stencil does not silently REGRESS depth precision — not a trade this
driver gets to make on an app's behalf.

One format serves every pass, whether or not that submit uses stencil: one scratch image, one view,
one aspect mask (`depth_range()` now names DEPTH|STENCIL, which a combined-format attachment view
must) and one residency story. Picking per submit would mean a pass that starts depth-only and later
tests a clip could not reuse its own attachment. The cost is 8 bytes per pixel on a transient image
that is never read back — 4 MiB at 1080p.

The stencil ops mirror the depth ops through their OWN flag, not depth's: `stencil_flags::LOAD` is a
separate wire bit and `stencil_load` a separate render-pass key field, because a Cogl clip is written
in one batch and tested in later ones that routinely clear depth — folding the two load-ops would
erase the clip on the first such batch. `depth_key_of` also had to learn that a stencil test needs
the attachment even with no depth test at all; before, such a pass got no attachment and the ops
would have had nowhere to land.
### [x] A037 — `crates/infinigpu-replay/src/lib.rs:5262` — 🟡 provisional · effort medium · CLOSED 2026-07-30

`render_triangle_msaa` is ~380 lines that hand-roll an MSAA colour attachment, a single-sample resolve target, a two-attachment render pass with `resolve_attachments`, its own pipeline and its own readback — duplicating what `build_render_pass(format, with_depth, load, depth_load, samples)` (4109-4137) and `build_pipeline`'s `rasterization_samples` (4305) have done since ABI 0.25. It has no caller outside this file's own tests.

**Why it is not final.** Its own doc justifies the duplication with a claim that is now false: "MSAA + a resolve attachment don't fit the cached single-sample `build_render_pass`/`build_pipeline`/`pipeline_for` hot-path, and threading them through would risk that shared path for zero steady-state benefit". The shared path was subsequently threaded through for exactly this, `SizedScratch` grew `msaa_image`/`msaa_view`, and `ScratchKey` grew `samples`. What is left is a second, unvalidated implementation of the resolve rules shipping in the production library (as are `render_to_sampled_texture`, `render_clear_format` and `convert_present_export`, none of which has a non-test caller either).

**What it is now.** `render_triangle_msaa` is a ~20-line wrapper over `render_forwarded_present` with
`samples` and `PassLoad::Clear` over `ForwardedDraw::builtin_triangle()`. 402 lines of parallel resolve
implementation are gone, and `render_triangle_msaa_on_gpu` — which keeps its background/bright/blend
pixel classification unchanged — now proves the code that actually renders frames. Validated on the
A5000: 57/57 GPU tests pass, including that test and
`forwarded_msaa_resolves_and_differs_from_single_sample_on_gpu` alongside it.

The device sample-count check the old body did by hand is not lost: it lives in the shared path's
`effective_samples`, which is the single place that decides it — one implementation of the rule instead
of two that could disagree.

The other proof-only entry points (`render_to_sampled_texture`, `render_clear_format`,
`convert_present_export`) are NOT addressed here. They differ from this one: they exercise capabilities
the shipping executor has no path for at all (render-to-sampled-texture as a two-pass FBO chain,
export-handle probing), so they are proofs of a capability rather than duplicates of a shipping code
path, and gating them is a different decision — the same one A035 just took for the export API.

### [x] A038 — `crates/infinigpu-replay/src/lib.rs:6780` — 🔴 risk · effort small

`verify_scanout` computes `bytes = width*height*4`, then matches a resident scratch surface WITHOUT filtering on format, then builds `slice::from_raw_parts(ss.rb_ptr, bytes)` and reads all of it byte-by-byte at line 6834.

**Why it is not final.** `build_sized_scratch` (lib.rs:10637) sizes the readback mapping as `width*height*format_bpp(format)`, and `format_bpp` returns 1 for `R8_UNORM` and 2 for `R8G8_UNORM`/`R16_*` — all reachable render-target tags (`map_tex_format`, and `submit_vulkan` accepts any tag whose bpp is non-zero). A guest that renders a forwarded submit into an R8 target at its own scanout address and geometry leaves a `w*h`-byte scratch under that key; the next audited present then reads `w*h*4` from it — a 6 MB overread at 1080p. The sibling `capture_scanout_rect` (line 6546) DOES gate on `k.3 == B8G8R8A8_UNORM|_SRGB` for exactly this reason; `verify_scanout` inherited the format-agnostic lookup from `scanout_resident` (which never dereferences) without inheriting a format check.

**Final code would be.** Match the scratch format-agnostically (to keep the probe honest, as documented), but before dereferencing, derive `bytes` from `ss` itself — `bytes = width*height*format_bpp(ss.format)` — and bail with a reported reason when that is not 4, since the guest comparison buffer the caller resolved is `w*h*4`. Same shape as `capture_scanout_rect`: a refusal is a missing measurement, never an out-of-bounds read.

**Closed — verify_scanout refuses to dereference the readback when the matched surface's format is not 4 bytes per texel — the audit's byte count is the caller's w*h*4 while the readback is sized in the SURFACE's format, so the two differ and reading the larger from the smaller is out of bounds. It reports the mismatch instead of comparing: an audit that faults is worse than one that abstains (landed with the present-source repair)**

### [x] A039 — `crates/infinigpu-replay/src/lib.rs:8545` — 🔴 risk · effort medium

`import_texture_src` rounds the texture's host pointer DOWN to `host_ptr_align` and its length UP (lines 8549/8556), then imports `[base, base+span)` as a `TRANSFER_SRC` buffer the GPU DMA-reads from — but the caller only bounds-checked the UNROUNDED `[addr, addr+len)` (the device's `textures_view` resolves `guest_pixels` through `DmaTable::host_ptr`, not through `import_range`).

**Why it is not final.** The sibling importer `import_scanout` devotes 14 lines (8651-8664) to precisely this hazard and states the contract it needs: "the caller's contract is not `[addr, addr+len)` is mapped but the range ROUNDED to `import_align()` is mapped", satisfied by the device's `import_range`, which re-validates the rounded span. The texture importer has no such caller and no such check. It also omits the `host_ptr_align <= 4096` guard that `supports_zerocopy_scanout` (line 3851) documents as the thing that keeps an import from "reference[ing] a page past what the device validated". On NVIDIA (align 4096, page-granular guest mmaps) this is latent; on any driver reporting a larger `minImportedHostPointerAlignment` — the AMD/Intel direction the project commits to — it is a GPU DMA read of unmapped host memory, i.e. device loss.

**Final code would be.** `import_texture_src` refuses when `self.host_ptr_align > 4096`, matching `supports_zerocopy_scanout`; and the texture-by-reference address the device hands over is resolved through `InfinigpuBackend::import_range` (which bounds-checks the rounded span) rather than bare `host_ptr`, so the range this function imports is the range that was validated. Every refusal already degrades to the staged copy, so both are pure fallbacks.

**Closed — import_texture_src refuses any host_ptr_align above one page. The rounding (base DOWN, span UP) is what vkImportMemoryHostPointerInfoEXT demands, and it is safe exactly while the alignment is page-sized, because guest mappings are page-granular so the rounded span cannot leave the mapping DmaTable::host_ptr already bounds-checked. Above a page it could, and the GPU would DMA-read unmapped host memory — not a wrong texel but a device loss for every tenant on the shared VkDevice. NVIDIA reports 4096; AMD and Intel are not required to, so this refuses rather than assumes (landed in 15e405d)**

### [x] A040 — `crates/infinigpu-replay/src/lib.rs:8556` — 🔴 risk · effort medium

`import_texture_src` rounds a guest texture's host address DOWN to `host_ptr_align` and its length UP to a page multiple, then hands `[base, base+span)` to `vkImportMemoryHostPointerInfoEXT` — but the only range anyone validated is the exact, unrounded `[addr, addr+len)`.

**Why it is not final.** The sibling `import_scanout` (lib.rs:8649-8663) spells out this exact hazard verbatim — "**The rounding leaves the range the caller had validated.** ... a span that runs off the end of the guest's mapping has the GPU DMA into unmapped host memory — which is not a wrong pixel, it is a device loss" — and states the caller's contract is "the range ROUNDED to `import_align()` is mapped", established by `InfinigpuBackend::import_range` (device/src/lib.rs:2609). `import_texture_src` performs the identical rounding but its producer chain is `resolve_resid_textures` → `map_resource_pixels` (device/src/lib.rs:2551), which calls `dma.host_ptr(addr, len)` with the EXACT len only. The SAFETY comment at 8567 asserts the unrounded check as if it covered the rounded span.

**Final code would be.** Either (a) route by-resid textures through an `import_range`-style helper on the device side so the rounded span is what `DmaTable::host_ptr` bounds-checks, and carry `(ptr, span)` through `guest_pixels` alongside the exact len; or (b) re-validate here by refusing when `base < mapping_start || base+span > mapping_end`. Refusing costs one staged copy; the alternative is documented, in this same file, as a device loss that blanks every later frame for every tenant on the shared VkDevice.

**Closed — import_texture_src refuses any host_ptr_align above one page. The rounding (base DOWN, span UP) is what vkImportMemoryHostPointerInfoEXT demands, and it is safe exactly while the alignment is page-sized, because guest mappings are page-granular so the rounded span cannot leave the mapping DmaTable::host_ptr already bounds-checked. Above a page it could, and the GPU would DMA-read unmapped host memory — not a wrong texel but a device loss for every tenant on the shared VkDevice. NVIDIA reports 4096; AMD and Intel are not required to, so this refuses rather than assumes (landed in 15e405d)**

### [x] A041 — `crates/infinigpu-replay/src/lib.rs:9200` — 🟡 provisional · effort small

`upload_texture_into` — the `INFINIGPU_RESOURCE_CACHE=0` per-frame texture path — sizes the expected pixel length with `image_bytes_for` (packed) and rejects any texture whose `rgba.len()` differs; its `BufferImageCopy` at line 9990 sets no `buffer_row_length`.

**Why it is not final.** The primary path, `resolve_frame_textures_inner`, was updated for ABI 0.27 padded pitch: line 8235 uses `image_bytes_pitched_for(tex.format, w, h_px, tex.row_pitch)` and line 8955 sets `.buffer_row_length(row_texels)` from `buffer_row_length_for`. The legacy path was not. Since the device decoder carves inline pixels at `image_bytes_pitched` (device/src/lib.rs:1239) and the device's own comment states "Every accelerated client window is padded, so that is not an edge case — it is every window" (device/src/lib.rs:698), this branch now returns `bad texture 300x300 ... 384000 bytes` and fails the whole submit for every real window — and if the length check were merely relaxed, the pitch-less copy would shear the image.

**Final code would be.** Use `image_bytes_pitched_for(tex.format, w, h, tex.row_pitch)` for `expected`, and set `.buffer_row_length(buffer_row_length_for(tex.format, tex.row_pitch))` on the region at line 9990 — i.e. the same two lines the cached path already has. If this A/B branch is not meant to be maintained to parity, delete it and the `resource_cache_enabled` fork with it rather than keep a second, silently-divergent upload path in a production binary.

**Closed — the A/B path is at parity, and there is now a test that proves it.** `upload_texture_into`
sizes with `image_bytes_pitched_for(..., tex.row_pitch)` and `TextureGpu` carries the row stride in
texels so the deferred copy can set `bufferRowLength` — the two lines the cached path already had.
The stride has to ride on the struct because the copy is recorded later, into the frame's command
buffer, with nothing else in hand. `padded_texture_uploads_identically_with_the_cache_off` renders a
row-padded texture through both paths and asserts they agree pixel for pixel, that all four real
texels appear, and that the (deliberately magenta) padding is never sampled — the assertion that
fails loudly on either half of the old bug: the length check rejected every real window outright, and
relaxing it alone would have sheared each row.

### [x] A042 — `crates/infinigpu-replay/src/lib.rs:9527` — 🔴 risk · effort medium

UBOs are routed to a host descriptor set by BINDING NUMBER alone — `route(&sets, UNIFORM_BUFFER, u.binding, "ubo")` picks `sig.buffer_set(ty, binding)`, the lowest set declaring that binding — because the wire record is `[binding][len][bytes]` with no set index (`struct ForwardedUbo`, guest/icd/infinigpu_forwarded.h:434).

**Why it is not final.** Admitted on both sides. Guest: "the wire has no set index, so two sets that bind a uniform block at the SAME binding number still collide on the host — that needs a wire change and is out of scope here" (guest/icd/infinigpu_sync.c:1941-1944). Host: "zink puts the per-stage default uniform block in the push set (set 0, binding = stage) and user uniform blocks in set 1 at stage*PIPE_MAX_CONSTANT_BUFFERS + index — so a program can genuinely declare UNIFORM_BUFFER at BOTH (0,4) and (1,4). The wire carries only the binding number, so both arrive as 4 and `route` sends both to the lowest declaring set" (lib.rs:9460-9472). Only the undefined-descriptor half was fixed (the zero-seal); the routing itself still delivers one block's bytes to the other block's descriptor, last write wins, and the loser reads zeros. Textures got exactly this fix in ABI 0.19; the buffer side never did.

**Final code would be.** `ForwardedUbo` (and the SSBO record) carry `set` + a DESC_IDENTITY-style marker exactly as `TextureDescWire` does since 0.19; `route` keys on (set, type, binding) and falls back to binding-only routing only for a pre-identity payload.

**Closed — ABI 0.31 gives each UBO record a leading set word, so the host routes uniforms by (set, binding) instead of guessing the lowest set that declares the binding — the same correction DESC_IDENTITY made for textures in 0.19. zink binds a per-draw push set AND a material set, both using binding 0, so the guess wrote one into the other and a draw read another draw's matrices. A payload without the set keeps the old lowest-set behaviour; a set the shaders do not declare is dropped and reported rather than re-guessed**

### [x] A043 — `crates/infinigpu-replay/src/lib.rs:9723` — 🔴 risk · effort small

The padding list that fills every DECLARED-but-unclaimed sampler slot with a 1x1 white texture is truncated with `.take(MAX_TEXTURES)` (= 8), so if the shaders declare more than 8 sampler slots, the surplus slots are left with no descriptor write at all.

**Why it is not final.** `MAX_TEXTURES` is the cap on the WIRE's forwarded texture count (enforced separately at line 9354, `if textures.len() > MAX_TEXTURES`), not on how many samplers a shader may declare. The comment at 9717 ("Capped at `MAX_TEXTURES`, the same bound the wire's own texture count carries") conflates the two. A fragment shader legally declares 16+ combined samplers (GL guarantees 16 texture image units/stage; zink's `stage*32 + index` binding space allows 32). With, say, 12 declared slots and 2 forwarded textures, 10 are unclaimed, only 8 get padded, and 2 declared descriptors the shader statically reads are never written — which is exactly the undefined-descriptor hazard the 15-line comment block at 9699-9713 exists to eliminate ("the pool is created and destroyed per frame ... the 'undefined' content is literally the PREVIOUS draw's image view"). Guest-reachable, non-deterministic wrong pixels.

**Final code would be.** Drop the `.take(MAX_TEXTURES)` entirely: pad every unclaimed resolvable slot. Nothing downstream caps the padded list (`resolve_frame_textures` has no count limit, and the descriptor pool sizes at 9389-9401 are tallied from `sig.res`, so they already cover every declared slot). The placeholders are the shared `WHITE_1X1` with `ident: None`, so N of them cost one cache entry regardless of N. If a bound is still wanted for a hostile shader, key it off `slots.len()` and return an Err rather than silently under-padding.

**Closed — the padding list is no longer truncated to MAX_TEXTURES — that cap is the wire's per-draw texture COUNT, not a bound on what a shader may declare, and truncating left every surplus declared slot with no descriptor write at all, i.e. the unwritten descriptor this padding exists to prevent. Nothing downstream needed the cap: the pool sizes are tallied from the reflected signature**

### [x] A044 — `crates/infinigpu-replay/src/lib.rs:9933` — 🔵 polish · effort medium · CLOSED 2026-07-31

The write-back always copies the whole surface (`image_extent { width, height, depth: 1 }`) out of the colour image, even when the segment's damage area covered only a small rectangle.

**Why it is not final.** The damage machinery to narrow it already exists and is applied one level up: `segment_render_area` (1905-1947) computes the union of the segment's scissors and clear rect, and `record_forwarded_segment` (10188-10195) uses it to restrict `renderArea` — with the rationale that the live desktop's damage rectangle is "routinely a few hundred pixels square (`present(dmg): damage 602x602`)" against a 1920x1080 target. The copy this line records is the other half of the same traffic, quantified in the crate's own comment at 7250-7251 as "a full-frame device readback + a full-frame DMA write into guest RAM, ~8.3 MB each at 1080p", and it is left at full frame. It is sound to narrow: the readback buffer is per-target and persistent, and the guest's scanout pages already hold the previous frame, so the region outside the damage rect is already correct in the destination.

**Final code would be.** Thread the batch's damage rect (the union of its segments' `segment_render_area` results, which `record_forwarded_frame`/the batch driver already has) into `end_frame_cmd` and emit the copy with `buffer_row_length(width)`, `buffer_image_height(height)`, `image_offset(area.offset)`, `image_extent(area.extent)` and `buffer_offset(dst_offset + (y*width + x) * bpp)` — gated on the same `damage_area_enabled` flag and on the destination being persistent (the readback buffer or a cached guest import), falling back to the full copy otherwise.

**Closed — the copy narrows to the same rectangle the render area does, and the two are now gated
together rather than one at a time.**

`writeback_region` builds the narrowed `VkBufferImageCopy`, and `union_damage` folds the batch's
segments into the rectangle it may narrow to. Both are pure functions and both are tested, because
the arithmetic is the whole risk: a narrowed `image_extent` with `buffer_row_length` left at its
default packs each row tightly to the DAMAGE width, so every row after the first lands at the wrong
destination offset and the frame comes out sheared — a corruption that reads as a rendering bug and
traces back to a copy descriptor.

The safety argument is written into the code where the narrowing happens: the untouched destination
bytes are correct **because the pass LOADED them from those same guest pages**, so the skipped copy
would write them back over themselves. That equivalence is exactly what a full-frame segment breaks,
which is why `union_damage` returns `None` — do not narrow — if ANY segment in the batch rendered
full-frame, and why an empty batch returns `None` too rather than a zero-area copy that would publish
an empty frame. The per-segment rule is recorded AS the segments are recorded, not re-derived
afterwards, so it cannot drift from the rule that was actually applied.

**It ships behind `INFINIGPU_DAMAGE_AREA`, which is still off by default — and that is the point.**
The flag was already the gate for the render-area half, held off because the symptom of getting it
wrong is stale pixels outside the damaged region. Until now turning it on narrowed the RENDER and
still paid the full-frame copy, so the flag only ever bought half of what it promised. Now one
decision turns on one coherent behaviour, and the measurement to make before flipping it is the same
one it always was: a live session with no stale pixels.

### [x] A045 — `crates/infinigpu-replay/src/lib.rs:9942` — 🔴 risk · effort small

`end_frame_cmd` records `vkCmdCopyImageToBuffer` into the host-visible readback buffer (or the imported guest scanout) and then closes the command buffer with no memory barrier making those device writes available to the host — the code relies solely on the fence wait, plus `vkInvalidateMappedMemoryRanges` when the memory is non-coherent.

**Why it is not final.** There is no `VK_ACCESS_HOST_READ_BIT` / `VK_PIPELINE_STAGE_HOST_BIT` anywhere in the crate (grep for `HOST_READ` and `PipelineStageFlags::HOST` returns nothing), yet three separate paths read device-written memory on the host: this one (9934), `render_triangle_inner` (11264), and the zero-copy DMA whose comment at 10576-10578 asserts visibility from hardware properties — "snooped → cache-coherent on x86, so the guest CPU sees it after the fence" — rather than from the API. The Vulkan spec is explicit that waiting on a fence does not by itself make device writes available to the host; a barrier with dstStageMask HOST and dstAccessMask HOST_READ is required, and `vkInvalidateMappedMemoryRanges` supplies only the visibility half for non-coherent memory. Today this is invisible on x86+NVIDIA; the project's stated goal is to also run on AMD and Intel (and the export-handle probing at 10647-10652 is written precisely for that), where a missing availability operation is a silently stale or torn frame, not an error.

**Final code would be.** Inside the `if write_back` block, after `cmd_copy_image_to_buffer`, record a `VkBufferMemoryBarrier` on `dst` (offset `dst_offset`, size `width*height*bpp`) with src TRANSFER_WRITE → dst HOST_READ, `cmd_pipeline_barrier(TRANSFER → HOST)`. Do the same in `render_triangle_inner` before `end_command_buffer`. The `x86 snooping` comment at 10576 then documents a performance property instead of standing in for the required synchronisation.

**Closed — end_frame_cmd records a VkBufferMemoryBarrier TRANSFER_WRITE -> HOST_READ after the copy, so the readback is guaranteed visible to the host CPU rather than relying on the fence alone (landed in 0a4cc67)**

### [x] A046 — `crates/infinigpu-replay/src/lib.rs:10045` — 🔴 risk · effort small

When `import_scanout` refuses a `PassLoad::GuestPages` seed, the fallback stages `n = len.min(ss.size as usize)` bytes from guest RAM into the readback mapping and then seeds the full `width x height` image from that buffer — so if `len` is short, the tail of the seed is whatever the readback buffer happened to hold from an earlier frame.

**Why it is not final.** The comment at 10029-10031 claims the fallback is "byte-for-byte the historical path and never a dropped frame", but the dominant refusal reason is exactly the short-range case: `import_scanout` at 8637-8643 returns `None` after `log::error!("scanout import refused: {len} bytes for a {fmt:?} target that copies {need} — ... (the caller sized the guest range for the wrong format)")`, where `need == ss.size`. The fallback then swallows that logged error and produces a `LOAD_OP_LOAD` pass whose starting pixels are part this frame's guest content and part a stale frame — a silent wrong-answer path layered on top of a condition the code has already diagnosed as a caller bug. (The other direction, `len > ss.size`, is correctly clamped and harmless.)

**Final code would be.** Split the two refusal reasons. If `len < ss.size`, return `Err` from `record_forwarded_segment` (the caller already latches a failed present back onto the copy path and reports it) instead of seeding partially — or, if a frame must still be produced, memcpy the covered prefix and `write_bytes(.., 0, ..)` the remainder so the result is deterministic and obviously wrong rather than intermittently stale. Reserve the silent fallback for the refusals that really are equivalent (extension absent, misaligned pointer, import cache full).

**Closed — a short guest seed zero-fills the remainder instead of leaving the previous frame's readback there — a stale band spliced into a live frame reads as a rendering bug and traces back to nothing, while a black tail is wrong in a way that is obviously wrong — and it is now reported once rather than silently produced**

### [x] A047 — `crates/infinigpu-replay/src/lib.rs:10489` — 🔴 risk · effort small

`render_forwarded_zerocopy`'s safety contract only requires `[guest_ptr, guest_ptr + width*height*4)` to be mapped, but the import it performs allocates `size.div_ceil(align) * align` bytes (line 10424, `align = minImportedHostPointerAlignment`), so `vkAllocateMemory` pins pages past the range the contract covers.

**Why it is not final.** The sibling import path documents this exact hazard at length and handles it: `import_scanout` (8650-8664) rounds `base` down and `span` up and then states "the caller's contract is not `[addr, addr+len)` is mapped but the range ROUNDED to `import_align()` is mapped", pointing at `InfinigpuBackend::import_range` which rounds first and bounds-checks the rounded span. This function's doc comment (10488-10491) never got the same treatment, and the actual caller (`crates/infinigpu-device/src/lib.rs:3012`) hardcodes `(w*h*bpp + 4095) & !4095` instead of using the `import_align()` accessor it already exposes at line 438. On NVIDIA `minImportedHostPointerAlignment` is 4096 and the two agree by luck; on a driver reporting a larger value the replay side rounds past what the device bounds-checked, and the frame sizes that are not page multiples (e.g. 1366x768x4 = 4196352) already round up by 2 KiB today.

**Final code would be.** State the rounded-span requirement in the `# Safety` block (mirroring `import_scanout`'s wording), and have the caller round with `shared_gpu.import_align()` rather than a literal 4096 so the two roundings are the same arithmetic by construction. Optionally assert it here: reject the import when `size.div_ceil(align)*align` exceeds a length the caller passes in as validated.

**Closed — the page-alignment ceiling moved INSIDE render_forwarded_zerocopy instead of living only in supports_zerocopy_scanout, and the safety contract now states that the import covers a ROUNDED span rather than exactly the range the caller guarantees — a safety property that holds only when every caller remembers to ask first is not a safety property**

### [x] A048 — `crates/infinigpu-replay/src/lib.rs:10500` — 🟡 provisional · effort small

`render_forwarded_zerocopy` hardcodes `const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM` and computes `size = width * height * 4` (line 10509), so the whole zero-copy scanout path only exists for one of the several colour formats the rest of the crate handles.

**Why it is not final.** Every neighbouring path is format-parametric: `build_sized_scratch(width, height, format, samples)` takes the format and derives bpp via `format_bpp` (10633), refusing a tag with no texel size; `import_scanout` (8618) takes `fmt` and validates `bufferOffset` against the real texel size; `render_triangle_inner` takes `format` and sizes with `format_bpp(format)` (11025); `scratch_key` is keyed on format. Only this function is pinned. The consequence is visible in the caller: `crates/infinigpu-device/src/lib.rs:3007` gates it with `use_zerocopy && ... && cfmt_is_rgba8`, so a BGRA8 scanout — the channel order the GNOME desktop actually presents in, per the `build_sized_scratch` comment at 10622-10624 about Ubuntu orange coming out blue — silently falls back to the one-copy present and pays the ~1 ms/frame CPU copy this function was written to remove. The comment at 10501-10505 justifies rejecting *geometry*, but nothing justifies the format pin.

**Final code would be.** Take `format: vk::Format` as a parameter, compute `size = width as u64 * height as u64 * format_bpp(format) as u64` and reject `format_bpp == 0` the same way `build_sized_scratch` does, pass `format` to `pipeline_for`/`scratch_key`/`build_sized_scratch`, and drop the `cfmt_is_rgba8` gate in the device caller so BGRA8 and the GLES3 render-target formats get the zero-copy DMA too.

**Closed — the zero-copy scanout is format-parametric, and the RGBA8 gate in the device is gone.**
`render_forwarded_zerocopy` takes the wire `tex_format` tag (the same shape every neighbouring entry
point takes), sizes the import from `bytes_per_pixel`, rejects an unknown tag, and passes the format
to `pipeline_for`/`scratch_key`/`build_sized_scratch`. The device forwards `cfmt_tag` and no longer
tests `cfmt_is_rgba8`, so a **BGRA8 scanout — which is what the GNOME desktop actually presents in —
now gets the DMA straight into the guest's pages** instead of the one-copy present it was forced onto,
worth ~1.07 ms/batch of CPU memcpy on the measured nine-pass 1080p compositor frame.

`zerocopy_scanout_honours_a_bgra8_target` is the gate, and it asserts the channel ORDER rather than
merely that a frame appears: a format argument accepted and then ignored would produce bytes identical
to the RGBA8 run, which the test rejects explicitly.

### [x] A049 — `crates/infinigpu-replay/src/lib.rs:11416` — 🔴 risk · effort small

`Drop for HostGpu` calls `self.device.destroy_device(None)` after tearing down only some of its child objects: the whole `scratch_cache` (every `SizedScratch` — colour image + memory, MSAA and depth attachments, two framebuffers, the permanently-mapped readback buffer, command pool, fence), the whole `obj_cache` (pipelines, pipeline layouts, shader modules, render passes) and `self.pipeline_cache` are never destroyed.

**Why it is not final.** The teardown is visibly partial rather than deliberate: it carefully destroys the descriptor-set-layout cache (11370), the texture cache (11380), the mesh cache (11389), the upload context (11393), the descriptor pools and buffer arena (11413-11414) and the guest imports (11367) — and then stops. The two destructors it skips already exist and are used elsewhere: `GpuObjCache::clear(dev)` (2018, called on cache overflow at 4483 and at 7914) and `SizedScratch::destroy(dev)` (3120, called from `make_room_for_scratch` at 6870). `save_pipeline_cache` (3862-3879) also creates and destroys a temporary `VkPipelineCache` but never destroys `self.pipeline_cache`. Destroying a VkDevice with live child objects is invalid usage; concretely it also leaks a persistent `vkMapMemory` mapping per resident surface (up to `MAX_RESIDENT_SCRATCH` = 16 full frames of host-visible memory) on every device teardown, and a device process is torn down and respawned per VM.

**Final code would be.** Before `destroy_device`, add: drain `self.scratch_cache` and `ss.destroy(&self.device)` each entry; `self.obj_cache.lock()...clear(&self.device)`; and `if self.pipeline_cache != vk::PipelineCache::null() { self.device.destroy_pipeline_cache(self.pipeline_cache, None) }` — all after the existing `device_wait_idle` at 11364, in the same style as the caches already handled.

**Closed — Drop for HostGpu drains scratch_cache, clears obj_cache and destroys the pipeline cache before destroy_device, so no child object outlives the device (landed in 0a4cc67)**

### [ ] A050 — `crates/infinigpu-replay/src/process.rs:24` — 🟡 provisional · effort large

The per-VM jailed replay process — ADR-0003's isolation half — implements a two-opcode protocol (`TAG_CLEAR`, `TAG_TRIANGLE`) that can serve only the Phase-0 bring-up workloads; there is no forwarded/cmdlist/batch request at all, and `apply_jail` is three `setrlimit` calls.

**Why it is not final.** Its own module doc says "Jailing today is `setrlimit` ...; namespaces + seccomp are the documented hardening step", and `apply_jail`'s doc says "**Not** a full sandbox — the strong version adds a mount/PID/net namespace ... both are the documented next step". Meanwhile device/src/lib.rs:894-897 states the live path runs "one VkDevice across tenants (ADR-0003 per-VM jailed replay process is the deferred real isolation)" and that an adversarial-but-well-formed SPIR-V module "can still hang/crash the compiler ... that would wedge co-tenants", with "Full validation (spirv-val) / process isolation is tracked for a later phase". The module is reachable only from `bin/jailed_replay_demo.rs` and `bin/replay_server.rs` — it is shipped scaffolding for a boundary the production path does not have.

**Final code would be.** Either finish it — extend the protocol to carry the real forwarded payload so a VM's replay genuinely runs in its own process, and add the namespace/seccomp jail the doc names — or remove `process.rs` and its two binaries from the shipped crate so nothing advertises an isolation boundary that does not exist. Additionally, `read_response` (line 119) sizes the error buffer `len.min(4096)` and then `read_exact`s only that much, leaving the declared remainder in the stream and desynchronising every subsequent response; it must consume or discard the full declared length.

### [x] A051 — `crates/infinigpu-replay/src/spirv_reflect.rs:246` — 🔴 risk · effort small

Array lengths from guest `OpConstant`s are folded into `ReflectedRes::count` with only a `saturating_mul`, so a guest module can declare `count` up to `u32::MAX`; that value flows unchanged into `vk::DescriptorSetLayoutBinding::descriptor_count` (lib.rs:9150) and into the per-segment fallback pool's `vk::DescriptorPoolSize::descriptor_count` (lib.rs:9392-9400).

**Why it is not final.** The sibling field two declarations up is explicitly capped for exactly this reason — `MAX_DESCRIPTOR_SET` (line 80) exists because "an untrusted module must not be able to name set 0xFFFF_FFFE and turn that into a multi-GB allocation in the shared device process". `count` is equally guest-controlled, is fed to allocation-sizing Vulkan parameters, and has no cap at all. A shader declaring `layout(set=2, binding=128) uniform sampler2D s[1<<20];` makes every segment of every frame call `vkCreateDescriptorPool` with a million COMBINED_IMAGE_SAMPLERs in a process that serves other VMs.

**Final code would be.** A `MAX_DESCRIPTOR_COUNT` constant beside `MAX_DESCRIPTOR_SET` (a few thousand is far above anything zink or DXVK emits), applied where the array length is folded in: a declared count above it abandons the walk (`return None`) exactly as an over-range `DescriptorSet` decoration does, so the caller falls back to the legacy set-0 synthesis instead of sizing driver allocations from a hostile literal.

**Closed — 15e405d — MAX_DESCRIPTOR_COUNT caps reflected array lengths**


## Encode and viewer

### [x] A024 — `crates/infinigpu-pixel/src/lib.rs:482` — 🔴 risk · effort medium

`Encoder::spawn` sets `.stderr(Stdio::null())`, and both reap sites (`Encoder::drop` line 653, `EncoderSession::shutdown` line 1316) do `let _ = child.wait()` — the exit status is discarded too.

**Why it is not final.** ffmpeg spawns successfully even when `h264_nvenc` is unavailable, the session cap is hit, or the driver mismatches; it then prints the actual cause to stderr and exits non-zero. Both are thrown away, so the only signal that survives is the generic `"hardware NVENC produced no output — falling back to software x264"` at line 1623, and `hardware_failed` latches for the whole process lifetime. This is a fallback that hides the real failure: an operator sees a CPU-encoded (or dead) stream with nothing in the log explaining why.

**Final code would be.** `.stderr(Stdio::piped())` with a small reader thread that keeps the last N lines in an `Arc<Mutex<VecDeque<String>>>`; on abnormal exit (`child.wait()` status non-zero, or the hardware-produced-nothing latch) log the captured tail and the `ExitStatus` at `warn`/`error`. The A/B knobs in this file already prove the pattern of keeping the diagnostic reachable.

**Closed — ffmpeg's stderr is captured as a bounded tail instead of Stdio::null(), and an abnormal exit reports the status with that tail — the hardware-fallback path used to fire with no evidence at all of why NVENC refused**

### [x] A025 — `crates/infinigpu-pixel/src/lib.rs:894` — 🔵 polish · effort medium · CLOSED 2026-07-30

`Hub::broadcast` deep-clones the whole framed access unit once per connected client (`c.q.push(msg.clone(), ...)`), plus one more full clone into `st.last_keyframe` at line 881; `broadcast_control` does the same at line 945.

**Why it is not final.** `msg` is a `Vec<u8>` holding header + the entire Annex-B access unit — a 1080p IDR is hundreds of KB to megabytes. Every broadcast therefore memcpys the AU N+1 times on the drain thread, per frame, for data that is immutable from the moment it is framed. The queue never mutates the bytes; only ownership is needed.

**What it is now.** `ClientQueue` holds `Arc<[u8]>`. `broadcast` and `broadcast_control` take the
message once, share it with a single `Arc::from`, and hand out refcount bumps — per client, into
`last_keyframe`, and into each `PlaneCache` entry. The late-join priming path clones the cached `Arc`s
rather than the bytes. The N+1 deep copies per frame on the drain thread are gone.

One copy remains, and it is worth being precise about rather than claiming zero: tungstenite's
`Message::Binary` owns its payload on the pinned version, so the send thread does `msg.to_vec()`. That
is one copy per client paid ON THAT CLIENT'S OWN THREAD, instead of N copies on the single drain thread
every client's latency runs through — which is the property that actually mattered. Removing it needs
tungstenite's `Bytes` payload, i.e. a dependency bump, and that is a separate decision from this one.

### [x] A026 — `crates/infinigpu-pixel/src/lib.rs:968` — 🔵 polish · effort small

`Hub::register` never calls `set_nodelay(true)` on the accepted `TcpStream`, so the server→client video direction runs with Nagle's algorithm enabled.

**Why it is not final.** The client side of this exact socket sets it and documents why: `stream.rs:132-136` — "disable Nagle so a small frame or an input event isn't held for delayed-ACK coalescing (up to ~40ms of avoidable tail latency)". The reasoning applies at least as strongly to the video direction, where small inter-frame P-frames on an otherwise idle desktop are precisely the packets Nagle holds behind an unacked segment. For a datapath whose stated purpose is beating SPICE on latency, this is up to ~40 ms of tail added for free.

**Final code would be.** In `register`, immediately after accepting and before the tungstenite handshake: `let _ = stream.set_nodelay(true);` — matching `stream.rs:135`, with the same one-line rationale comment.

### [x] A027 — `crates/infinigpu-pixel/src/lib.rs:973` — 🔴 risk · effort medium

`Hub::register` runs `tungstenite::accept(stream)` on a raw `TcpStream` with no read timeout, no write timeout and no cap on concurrent clients, on a `0.0.0.0` listener.

**Why it is not final.** A TCP connection that completes the handshake but never sends the HTTP upgrade parks the spawned thread in `accept` forever — one leaked OS thread per connection, unbounded, in the process that serves the VM. Symmetrically, a client that black-holes (half-open link, suspended laptop) leaves the send thread blocked in `ws.send` indefinitely; `alive` is only cleared *after* `ws.send` returns, so `broadcast`'s `retain` never evicts it and the `ClientQueue` keeps being filled. The bounded queue caps memory but nothing caps threads or client entries.

**Final code would be.** Before `tungstenite::accept`: `stream.set_read_timeout(Some(Duration::from_secs(10)))` for the handshake (cleared or lengthened afterwards) and `stream.set_write_timeout(Some(Duration::from_secs(5)))`, with the send loop treating `WouldBlock`/`TimedOut` as client-dead (clear `alive`, close the queue, break). `accept_loop` refuses (or immediately closes) connections past a `MAX_CLIENTS` bound.

**Closed — the WS handshake and every frame write are bounded by timeouts, and concurrent clients are capped — a peer that connects and sends nothing used to block the accepting thread forever (the handshake runs inline in accept_loop, so ONE such peer stopped the hub taking any client), and a client that stopped reading wedged its send thread indefinitely**

### [x] A028 — `crates/infinigpu-pixel/src/lib.rs:1009` — 🔴 risk · effort medium

The per-client thread spawned by `Hub::register` only ever calls `ws.send(...)`; it never calls `ws.read()`. The Hub is a write-only WebSocket endpoint.

**Why it is not final.** `infinigpu-viewer`'s windowed path always creates an input channel and forwards `{"t":"m",...}` text frames on the *same* socket (`stream.rs:162`), and README.md:95 documents pointing it straight at this Hub (`--port 8090`). Those bytes are never recv()'d, so the kernel receive buffer fills (~3–4 s of mouse motion at ~36 B/event), TCP advertises a zero window, and the viewer's blocking `ws.send` parks forever — the stream thread stops reading frames, video freezes permanently, and the viewer's unbounded `mpsc` input channel (`window.rs:39`) then grows without bound behind it. The same gap means a client `Ping` is never answered and a client `Close` frame is never acknowledged.

**Final code would be.** `register` runs a read pump for each client — either a second thread or a non-blocking `ws.read()` interleaved in the send loop — that answers `Ping` with `Pong`, breaks on `Close`, and discards (or dispatches) inbound `Text`. A WebSocket server must drain its peer; the send-only loop is not a valid endpoint.

**Closed — the send loop now polls ws.read() between frames, so a client's Ping is answered and its Close is seen. Browsers ping idle sockets and drop the connection when no pong arrives — a viewer that disconnected itself after a quiet minute — and an unread Close left the thread alive until the next send happened to fail**

### [x] A029 — `crates/infinigpu-pixel/src/lib.rs:1269` — 🔴 risk · effort small

`EncoderSession` owns the ffmpeg `Child` plus the feeder and drain `JoinHandle`s, but implements no `Drop`; the process/threads are only reaped by the explicit `shutdown()` called from `ensure_encoder`.

**Why it is not final.** `Encoder::drop` (line 645) exists precisely because a `Child` that is merely dropped is neither killed nor reaped, and its comment states "A session that took the child via `take_child` owns this itself" — but the owner never implements the corresponding cleanup. Any drop of a `PixelStreamer` while `self.enc` is `Some` (device teardown, an error path in `start()` after `new()` bound the port, a test) orphans an ffmpeg process, and leaves the feeder parked in `mailbox.take_timeout` and the drain parked in `rx.recv()` forever, since nothing closes the mailbox or EOFs ffmpeg's stdout.

**Final code would be.** `impl Drop for EncoderSession` that performs the same `mailbox.close(); child.kill(); child.wait(); feeder.join(); drain.join()` sequence, with `shutdown()` reduced to "consume self, then read `produced`" so the reap logic lives in exactly one place. `PixelStreamer` additionally gets a `Drop`/`shutdown` that closes the listener and stops the accept loop so the port is released.

**Closed — EncoderSession has a Drop that runs the same idempotent reap as shutdown(); shutdown was the only reap path and is called from exactly one place, so any other way a session went away — a panic unwinding, the streamer being dropped at VM teardown — orphaned ffmpeg holding the GPU's encode session plus its two helper threads, one process per VM**

### [x] A057 — `crates/infinigpu-viewer/src/stream.rs:264` — 🔵 polish · effort medium · CLOSED 2026-07-30

Every decoded frame allocates a fresh `vec![0u8; w*h*4]` for the RGBA output, which `FrameSlot::put` then drops (freeing the previous one); `window.rs:705` runs a second full-frame pass converting RGBA→BGRA into `clean_frame`, and `composite_into_staging` (`window.rs:484`) copies that whole buffer a third time into the staging mapping.

**Why it is not final.** That is an 8 MB map/fault/free cycle plus three full-surface passes per 1080p frame at up to 60 Hz — the exact cost the server side of this same repo went to lengths to eliminate (`Mailbox`'s `free` pool, `MAX_FREE_FRAMES`, and the `mailbox_recycles_frame_buffers_instead_of_reallocating` test, whose comment states it is "the allocator churn — not the copy — that produced the tens-of-milliseconds outliers"). The client path never got the same treatment.

**Half of it is done (2026-07-30); the finding stays OPEN because the other half is not.**

DONE — the allocator churn, which is the part the server-side measurement actually blamed. `FrameSlot`
now owns a bounded free list (`MAX_FREE_FRAMES = 3`) with `take_buf`/`recycle`, mirroring `Mailbox`.
Both ends feed it: `put` reclaims the frame it displaces, and the render loop hands back the decode
buffer the instant its pixels are in `clean_frame`. `run_stream` takes the pool as a parameter, so the
headless path — a handful of frames, then exit — keeps plain per-frame allocation instead of carrying a
recycler it does not need. Steady state allocates nothing.

**Closed — the swizzle is folded into the colour conversion, and 1080p now costs TWO full-frame
passes instead of three, with no second code path at all.**

The shape this entry rejected was "swizzle straight into staging, skipping `clean_frame`", which
only works while no cursor is active and therefore needs a divergent path with a mid-stream handover.
That is not what was built. The channel order is decided ONE function earlier instead:
`stream::write_bgra8` is openh264's own `write_rgba8` with the store order changed — same BT.601
coefficients, same `mul_add`, same truncating `as u8` — so the decoder writes B,G,R,A directly and
there is nothing left to swizzle. `clean_frame` keeps its exact role as the cursor-free reference and
the cursor blend is untouched, so there is no handover to get wrong.

The pass that walked 2 073 600 pixels to swap R and B is gone entirely, and with it the copy it
performed: the renderer now `std::mem::swap`s the decoded buffer into `clean_frame` in three pointer
writes and recycles the displaced one, so the frame pool this entry's first half introduced still
circulates a single allocation. Remaining per-frame full-surface work: the YUV→BGRA conversion, and
`composite_into_staging`.

The gate is `bgra_conversion_matches_openh264_rgba_with_the_channels_swapped`, which encodes a
chroma-rich picture, decodes it through the very decoder the viewer uses, and asserts our output is
upstream's byte for byte with R and B exchanged. It runs on a real decoded frame rather than a
synthetic YUV plane on purpose: a decoder's planes are stride-padded, and misreading that padding is
the likeliest way this conversion goes wrong. Drifted arithmetic would otherwise show up as video
that is merely "a bit off-colour", which nobody traces back to a converter.

`write_ppm` in the headless client was corrected in the same change — PPM is RGB-ordered, so it now
reverses the channels instead of writing the first three bytes verbatim, which would have saved every
diagnostic image with red and blue swapped.

### [x] A058 — `crates/infinigpu-viewer/src/window.rs:168` — 🔵 polish · effort small

`RedrawRequested` unconditionally calls `win.request_redraw()` at the end of every draw, and `run()` sets `ControlFlow::Poll` — so the viewer re-acquires, re-blits and re-presents continuously even when no new frame and no cursor motion arrived.

**Why it is not final.** The code already computes `need_composite` to skip the CPU composite when nothing changed, but the swapchain acquire + `cmd_blit_image` of the full frame + `queue_present` run regardless. With MAILBOX or IMMEDIATE present mode (preferred at lines 559-565) nothing throttles this, so a completely static remote desktop pegs a CPU core and re-blits the same pixels at thousands of frames per second. The stream thread already calls `proxy.request_redraw()` on every decoded frame (line 134), so the wake-up source exists.

**Final code would be.** `ControlFlow::Wait`, and the trailing `request_redraw()` at line 168 issued only when something changed — a new frame was taken from the slot, `need_composite` fired, or `self.dirty` is set. Cursor motion already arrives as a `CursorMoved` event, which requests its own redraw. Idle cost drops to zero draws.

### [x] A059 — `crates/infinigpu-viewer/src/window.rs:735` — 🔴 risk · effort small

`draw()` writes the composited frame into the host-mapped staging buffer (`composite_into_staging`, line 731) and may free the frame `vk::Image`+`vk::DeviceMemory`+staging buffer (`ensure_frame_image` → `destroy_frame_image`, line 701) *before* it waits on the `in_flight` fence at line 735.

**Why it is not final.** The previous submission's command buffer does `cmd_copy_buffer_to_image` from `fi.staging` and `cmd_blit_image` from `fi.image`; nothing guarantees it has retired when line 731 memcpys 8 MB over that same staging allocation, or when line 606 calls `destroy_buffer`/`free_memory`/`destroy_image` on objects the GPU is still reading. `ensure_frame_image` never calls `device_wait_idle` and `record()` is the only place that touches the fence-protected region. Write-after-read tearing on every frame; a resolution change (guest scanout resize) frees live objects → validation error / `VK_ERROR_DEVICE_LOST`.

**Final code would be.** Move `self.device.wait_for_fences(&[self.in_flight], true, u64::MAX)?` to the very top of `draw()`, before the `new_frame` ingest block — so the frame-image (re)creation, the RGBA→BGRA pass and `composite_into_staging` all run after the prior submission has retired. `ensure_frame_image` additionally gets a `device_wait_idle()` before `destroy_frame_image`, since a resize can also race the *presenting* swapchain image.


**Closed — `set_nodelay(true)` on the accepted socket**, matching what the viewer already does on the
same connection and for the stronger reason: a small inter-frame P-frame on an otherwise idle desktop
is exactly the packet Nagle holds behind an unacked segment, and this is the direction that carries
video. Best-effort, so a socket that refuses the option is still served.

**Closed — the viewer parks when idle.** `ControlFlow::Wait`, and the trailing `request_redraw()` is
gone: `draw` now returns whether ANOTHER draw is required (only when the swapchain must be rebuilt,
which nothing else would schedule). Every real redraw source is explicit — a decoded frame wakes the
loop from the stream thread as it already did, `CursorMoved` and `Resized` ask for their own repaint,
and a cursor-sideband update now wakes the loop too (`run_stream` gained an `on_cursor` callback,
because a shape or visibility change carries no video frame and the parked loop had no other way to
hear about it). Under `Poll` with MAILBOX/IMMEDIATE present mode nothing throttled the loop, so a
completely static remote desktop re-acquired, re-blitted and re-presented the same pixels at thousands
of frames per second and pegged a CPU core.

## Other crates

**Closed — draw() waits on the in_flight fence FIRST, before the ingest block can destroy the frame image, its memory and the staging buffer or rewrite that staging buffer — all of which the previous frame's command buffer may still be reading. The window is a resize, where the symptom reads as 'the viewer died when I resized it' rather than as a synchronisation bug**

### [x] A022 — `crates/infinigpu-hal/src/lib.rs:87` — 🟡 provisional · effort large

`GpuBackend` and `MediaEncoder` (line 115) each expose exactly one method, `caps()`; neither carries a render, encode, or export operation, so no backend can actually be substituted through them.

**Why it is not final.** The crate header claims "consumers query capabilities — never a vendor by name — so adding AMD … is a new backend, not a rewrite" and "consumers program against the traits", but every consumer uses the concrete `HostGpu`/`Encoder` types directly. The only non-test reader of `GpuCaps`/`CodecCaps` in the whole tree is infinigpu-device/src/bin/broker_demo.rs:123, which prints them; `GpuCaps::can_render` and `CodecCaps::can_encode` have no production callers at all. `GpuCaps::timestamp_queries` (line 69) documents itself as "the authoritative GPU-time currency the ADR-0007 scheduler debits (vs. the wall-clock proxy used until this is wired)" — an in-crate admission it is not load-bearing — and the sole implementation hardcodes `timestamp_queries: true, external_memory: true` without probing the device (infinigpu-replay/src/lib.rs:11351-11352), so the capability report is untrue as well as unread.

**Final code would be.** Either the operations the stack actually calls move onto the traits (replay a forwarded submit, encode a frame, export a dma-buf) and the device holds a `Box<dyn GpuBackend>` / `Box<dyn MediaEncoder>` chosen at open time — which is what makes a second vendor a backend — or the traits are deleted and the crate keeps only the capability *types* it really provides, with the doc rewritten to say so. Alongside that, `HostGpu::caps` reports `timestamp_queries`/`external_memory` from the real device query (`limits.timestampComputeAndGraphics` / the `VK_EXT_external_memory_host` probe it already performs at replay:3395) instead of literals.

**HALF LANDED (2026-07-31): the capability report is now PROBED, not asserted.** That half was
unambiguous — the finding's own words are "the capability report is untrue as well as unread", and a
report nobody can trust is worse than none, because the ADR-0007 scheduler is meant to debit GPU time
against it. `HostGpu::open` now takes `timestamp_queries` from
`limits.timestampComputeAndGraphics && limits.timestampPeriod > 0` (both, because ticks with a zero
period are meaningless even when the flag is set), `external_memory` from whether this device
actually got the `VK_KHR_external_memory_fd` loader — which is exactly the condition under which an
export can succeed — and `global_priority` from the EXTENSION probe rather than from a list of
vendors that usually have it. Gated by
`the_capability_report_is_probed_from_the_device_not_asserted`, which runs against a real GPU and
checks each answer against the same source the driver reads, since a constant that happens to be
right on this device is indistinguishable from a probe unless you compare them.

**The finding STAYS OPEN for the other half, and that half needs an owner ruling.** The finding
offers two end states — move the real operations onto the traits so the device holds a
`Box<dyn GpuBackend>`, or delete the two one-method traits and keep only the capability TYPES the
crate really provides. Both are defensible and they are opposite; picking one is a design call about
where the vendor-neutrality boundary lives, and this stack already has an owner rule in that area.
**RULED (2026-07-31, owner): move the OPERATIONS onto the traits** — the device holds a
`Box<dyn GpuBackend>` / `Box<dyn MediaEncoder>` chosen at open, which is what makes a second vendor a
backend rather than a rewrite, and gives `MediaEncoder::request_keyframe()` a home (A111's real fix).

**Step 1 landed: the entry points are OBJECT-SAFE.** `render_forwarded_present_into` and
`render_forwarded_batch_present_into` were generic over `F: FnOnce(&[u8]) -> bool`, and a generic
method cannot sit on a `dyn` trait — that was the actual blocker, not the trait's shape. The whole
present chain now takes `&mut dyn FnMut(&[u8]) -> bool` (five functions in replay, two wrappers in
the device). No behaviour change: the callback is still called at most once on the copy path and not
at all on the zero-copy path.

**The surface the trait must carry is measured, not guessed** — it is exactly what the device calls
on `HostGpu` today:

```
caps, device_name, driver_id
render_clear, render_clear_present, render_triangle,
render_forwarded, render_forwarded_format,
render_forwarded_present_into, render_forwarded_batch_present_into,
render_forwarded_zerocopy (unsafe)
supports_zerocopy_scanout, import_align, scanout_resident, resident_scanout_keys,
pass_resident, verify_scanout
forget_resident_targets, forget_resident_depth, forget_all_guest_imports
cache_stats, tex_cache_stats
```

**Step 2 is blocked on a dependency direction, and that is the finding's real cost.** Those
signatures speak in `ForwardedDraw`, `Geometry`, `Texture`, `UniformBlock`, `PassLoad`,
`BatchSegment`, `Frame`, `PresentStats`, `VerifyReport`, `SpecConsts` and `ash::vk` types — all of
which live in **infinigpu-replay**, which DEPENDS on infinigpu-hal. A trait in hal cannot name them
without inverting that edge. So the operations can only move onto the trait once the VOCABULARY moves
into hal alongside it, which also means hal gains an `ash` dependency and stops being the "no GPU
deps, pure trait + capability definitions" crate its own manifest describes.

That is a real architectural step, not a mechanical one, and it is why the trait ended up carrying
`caps()` alone: the crate boundary was drawn before the vocabulary existed. Doing it in one pass is
what closes this finding; doing it halfway would leave the tree unbuildable, so step 1 stopped at the
last point where everything compiles and all 141 tests pass.

**Closed — the operations moved onto the trait that has a second implementer, and the other trait is
documented as finished at `caps()` because it does not.** The owner ruling was "move the operations
onto the traits"; carrying it out required deciding, per trait, what a second backend actually IS,
and the two halves gave opposite answers.

*The encoder half got the operations.* `MediaEncoder` now carries `submit_bgra`, `poll_access_unit`
and `request_keyframe` over an `AccessUnit { data, keyframe, seq }` vocabulary that needs no `ash`
and no dependency inversion — infinigpu-pixel's `EncodedAu` converts into it field-for-field, which
is the evidence the vocabulary is the codec's and not one backend's. NVENC-through-an-ffmpeg-child,
VA-API and `VK_KHR_video_encode_queue` are three genuinely different implementations of one job, so
`Box<dyn MediaEncoder>` buys a real substitution. `a_second_encode_backend_is_a_drop_in` exercises a
VA-API-shaped backend through the `dyn` — one that encodes AV1, which GA102's NVENC block cannot, so
the test fails if anything reintroduces a vendor assumption — and a `const` coercion in
infinigpu-pixel pins that the shipping `Encoder` stays object-safe.

`request_keyframe` is where A111 stops being a comment: the ffmpeg-child backend answers **`false`**,
truthfully, because the only way to ask that process for an out-of-GOP IDR is a respawn, and
respawning on the vfio-user callback thread is the multi-second freeze already fixed. A caller can
now branch on the answer instead of assuming one.

*The render half kept `caps()` alone, and that is the finished shape.* The finding's premise was that
a second vendor means a second implementation; counting says otherwise for rendering. The entire
replay path names a vendor exactly ONCE — a device-SELECTION score that prefers a discrete NVIDIA
part when several GPUs are present — because AMD and Intel are Vulkan too: `HostGpu` already runs on
RADV and ANV, and what genuinely differs between them (which external-memory handle type exports,
which extensions exist, whether timestamps are usable) is a RUNTIME PROBE inside the one backend,
which is where it belongs. Putting the 22 methods behind a trait object would buy an indirection with
no second implementer and would drag `ForwardedDraw`, `PassLoad`, `BatchSegment` and `ash::vk` into
the crate whose manifest promises no GPU deps. The reasoning is now in the trait's own doc, so the
next reader finds an argument rather than an omission.

*And the report is READ.* The finding's sharpest line was that `GpuCaps` had no production consumer
and `can_render`/`can_encode` had none at all. `SharedGpu` had NINE hand-copied lazy-open blocks
that had drifted apart — six logged the device, three said nothing, one swallowed the open error —
and they are now one `ensure_open`, which logs the full capability line (vendor, driver, timestamps,
external memory, priority) once at open and refuses a device that answers `!can_render()`. `HostGpu`
answers `true` by construction, so the gate costs nothing today; the point is that the refusal is
written for the day a backend answers otherwise, and that the capability report is consulted on the
one path every render goes through.

### [x] A023 — `crates/infinigpu-nvml/src/lib.rs:74` — 🔴 risk · effort small

`snapshot` propagates `utilization_rates()`, `name()` and `running_graphics_processes()` failures with `?`, so an unsupported telemetry query discards the capacity fields (`total_mb`/`free_mb`) that were read successfully one line earlier; `snapshot_all` (line 96) collects into a `Result`, so one bad GPU makes the call fail for every GPU.

**Why it is not final.** The crate header states the contract this violates: "on a host without NVIDIA/NVML, `NvmlProbe::open` returns an error and the caller falls back to configured policy (fail-open for *capacity discovery*, never for admission)". Only `encoder_sessions` is treated as optional (line 81, with the comment "may be unsupported on some driver/GPU combos"); the same reasoning applies to utilization, which is pure telemetry. The consumer at infinigpu-device/src/lib.rs:1737 takes any `Err` as "NVML unavailable" and silently reverts the admission ledger to a hardcoded `total_vram_mb` — a fallback that hides a partial failure as a total one, on a host where the real number was available.

**Final code would be.** The capacity fields are read and returned unconditionally; every non-capacity field is `Option` (`gpu_util_pct`/`mem_util_pct` become `Option<u32>` obtained via `.ok()`, as `encoder_sessions` already is), and `snapshot_all` returns per-GPU results so one unsupported device does not blank the rest — capacity discovery degrades exactly as the crate doc promises.

**Closed — only the device handle and its memory info are fatal; utilization, name and the process count degrade to defaults instead of discarding the capacity numbers that were already read successfully. graphics_processes is Option so 'unsupported here' stays distinguishable from 'zero processes running'. snapshot_all no longer drops every GPU because one is unreadable**

### [x] A054 — `crates/infinigpu-sched/src/lib.rs:109` — 🟡 provisional · effort small

`PriorityTier::Batch` returns the same refill multiplier (256 = 1.0×) as `PriorityTier::Normal`, so the `Batch` tier has zero effect anywhere in the scheduler.

**Why it is not final.** `boost_num` is the *only* place `PriorityTier` influences behaviour — it feeds `effective_weight_num`, which drives the refill rate, the throttle wait, and the vruntime yardstick alike. With `Batch == Normal` a department configured as batch is scheduled identically to a normal one; the comment `// 1.0× (throttled elsewhere by low weight)` defers the differentiation to a separate knob that this enum does not set. A three-value public enum where two values are indistinguishable is an inert config surface: an admin flips it and nothing changes.

**Final code would be.** `PriorityTier::Batch => 128` (0.5×, the symmetric counterpart of Interactive's 1.5×) so a batch tenant genuinely refills slower and loses the run-lock race against interactive desktops — with the ratio asserted by a fair-share test alongside the existing weight-3-vs-weight-1 one. If a de-prioritised tier is genuinely not wanted, the variant should be removed rather than left as a no-op.

**Closed — `Batch` is 128 (0.5×), the symmetric counterpart of `Interactive`'s 1.5×.** It returned
256, identical to `Normal`, and `boost_num` is the ONLY place the tier influences anything — so a
three-value public enum had two indistinguishable values and an admin could move a department to Batch
with no effect whatsoever.

The existing `interactive_priority_boosts_share` test was itself evidence of the bug: it asserted the
1.5× boost by measuring Interactive against **Batch**, which only worked because Batch was Normal
under another name. It now measures against Normal, and a new
`the_priority_tier_actually_changes_the_share` pins the Interactive/Batch spread at ≈3× and asserts
that neither tier's multiplier equals Normal's.

### [x] A055 — `crates/infinigpu-sched/src/lib.rs:143` — 🔴 risk · effort small

`VmConfig::effective_weight_num()` computes `self.weight as u64 * boost` with no floor, and `GpuBroker::record` (line 584) divides by it: `gpu_us as u128 * 256 / vm.cfg.effective_weight_num() as u128`.

**Why it is not final.** `VmConfig`'s fields are all `pub`, so a caller constructing it with a struct literal — legal, and the natural thing to do when mapping the `Department` Prisma row where `gpuTimeWeight` could be 0 or unset — bypasses `VmConfig::new`'s `weight.max(1)` clamp. `effective_weight_num()` then returns 0 and `record` panics with a divide-by-zero on the render completion path, inside the broker that arbitrates every VM on the host. `begin()` is protected by an incidental `.max(1)` at line 567; `record()` is not.

**Final code would be.** `fn effective_weight_num(&self) -> u64 { self.weight.max(1) as u64 * self.priority.boost_num() }` — the clamp lives in the one function whose result is used as a divisor, so no construction path can produce a zero yardstick, and `VmConfig::new`'s clamp becomes belt-and-braces rather than the sole guard.

**Closed — effective_weight_num floors at 1. It is a DIVISOR in GpuBroker::record and the token refill rate, and a configured weight of 0 — an ordinary way to spell 'do not schedule this VM' — panicked the accounting path in debug and divided by zero in release, taking the broker down for every tenant rather than starving one**

### [x] A056 — `crates/infinigpu-sched/src/lib.rs:529` — 🔴 risk · effort small

`GpuBroker::adjust_vram` returns `Err(AdmitError::AlreadyAdmitted)` when the VM is *not* in `st.vms`.

**Why it is not final.** The trailing comment `// not admitted / already reaped` admits the variant does not describe the condition. The caller (and `AdmitError`'s own `Display`, line 282) renders this as "VM already admitted" for the exact opposite state — a VM that was never admitted or has been reaped. Any caller branching on the error, or any operator reading the log, is told the wrong thing; the crate already has a dedicated `NotAdmitted` type (line 293) that is not used here.

**Final code would be.** Add `AdmitError::NotAdmitted` (with a `Display` of "VM is not admitted") and return it here, or change the signature to `Result<u64, VramAdjustError>` with distinct `NotAdmitted` / `InsufficientVram` variants. `VmTicket::adjust_vram` propagates the same.


## Guest Windows IDD

**Closed — adjust_vram answers a VM that is not admitted with AdmitError::NotAdmitted instead of AlreadyAdmitted — its exact opposite, which would send a caller matching on the error to do the one thing guaranteed not to help**

### [x] A104 — `guest/windows/infinigpu-idd/Driver.cpp:117` — 🟡 provisional · effort small · CLOSED 2026-07-30 (not compiled — see below)

The IddCx render loop constructs `RealHostLink` and, if the companion device cannot be opened, silently substitutes `StubHostLink`, whose `SubmitFrame` returns true after doing nothing (guest/windows/infinigpu-idd/HostLink.h:25-30).

**Why it is not final.** HostLink.h states it plainly: "Bring-up stub: accepts and drops every frame" and "the companion (infinigpu-kmdf) is not written yet, so only StubHostLink is functional". Bring-up scaffolding is selected automatically on the runtime path, and it reports success — the display driver enumerates, acquires and "submits" frames at full rate while no pixel ever reaches the host, so the only symptom is a permanently black remote console with a healthy-looking driver. `RealHostLink::SubmitFrame` additionally computes `pitch * height` in 32-bit and resizes an unbounded `thread_local` vector per frame.

**What it is now.** `StubHostLink` is behind `#ifdef INFINIGPU_IDD_ALLOW_STUB`, which no build defines,
and is never selected automatically. Failing to open the companion is a hard init failure: `Run()` logs
which symlink it could not open and why that matters, then returns without starting the render loop.
`RealHostLink::SubmitFrame` computes its byte count in 64-bit (`pitch` comes from D3D11's staging row
pitch — a value this code does not choose — and a wrapped 32-bit count would size the buffer SHORT and
then memcpy a full frame into it), refuses anything that does not fit the IOCTL's DWORD length rather
than truncating, and only ever GROWS its thread-local buffer instead of resizing per frame.

⚠ **NOT COMPILED.** This whole directory is marked "VALIDATE ON WINDOWS — not compiled" and there is no
Windows toolchain in this environment, so the change is reviewed but unbuilt. It needs a compile pass
before anyone relies on it. Note the fix makes the driver refuse to start where it previously ran
silently, which is the intended behaviour but is a behaviour CHANGE on a path nobody has executed yet:
the companion (infinigpu-kmdf) is still unwritten, so on today's tree the IddCx driver will now decline
to run at all rather than pretend. That is the point — a black console that looks healthy cost more than
a driver that says it is missing its companion.


## Deploy and packaging

### [x] A060 — `deploy/build-into.sh:24` — 🟡 provisional · effort small

QEMU + its shared-library closure are republished only when `${OUT}/bin/qemu-system-x86_64` does not already exist, so the output volume is never reconciled against the QEMU the builder image actually contains.

**Why it is not final.** `QEMU_VER=10.1.5` lives in deploy/Dockerfile.builder; bumping it and rebuilding the image changes nothing at runtime, because the file still exists and the branch is skipped forever. The comment names the manual escape hatch instead of fixing it: "Force a re-publish by deleting ${OUT}/bin/qemu-system-x86_64 (or wiping the volume)". Every host silently keeps running the old QEMU after a version bump, with the log line at :38 claiming this is the normal device-only path. The ETXTBSY concern the skip exists for is already solved 30 lines below for the device binary (temp file + `mv -f`, lines 56-58), so the skip is not the only way to get it.

**Final code would be.** Write `${QEMU_VER}` into `${OUT}/bin/.qemu-version` at publish time and re-publish whenever it differs from the image's `${QEMU_VER}` (or the stamp is absent), using the same `install` to a dotted temp name + `patchelf` + `mv -f` atomic-rename the device binary uses, so a running VM keeps its old inode while the next spawn gets the new one. No manual delete step.

### [x] A061 — `deploy/build-into.sh:36` — 🔴 risk · effort small

Both `patchelf --set-rpath '$ORIGIN/../lib'` calls (lines 36 and 57) and both shared-library copies (lines 33 and 53) end in `|| true`, and the only post-conditions are `test -x` existence checks (lines 60-61) plus a version echo that cannot fail.

**Why it is not final.** A failed rpath patch publishes a QEMU or device binary that cannot resolve its bundled libs inside the backend container — the exact failure the bundling exists to prevent — and the script reports success. The one apparent smoke test, `echo ">> done: $("${OUT}/bin/qemu-system-x86_64" --version | head -1)"` (line 62), is a command substitution inside `echo`'s argument, so under `set -euo pipefail` the failing binary is swallowed and `echo` returns 0: a broken QEMU prints `>> done: ` and the build passes. The device binary is never executed at all.

**Final code would be.** Drop `|| true` from both `patchelf` invocations and from the closure `cp`s (a lib that cannot be copied is a fatal packaging error, not a note), and verify by running each published binary as its own statement under `set -e` — `"${OUT}/bin/qemu-system-x86_64" --version >/dev/null` and an equivalent for `infinigpu-device` — plus `ldd -r` to catch unresolved symbols, so a mis-rpath'd artifact fails the build where it was produced.

**Closed — the dependency copies and rpath patches no longer end in '|| true', and both published binaries are checked with ldd for unresolved libraries — a build that could not resolve its own dependencies used to 'succeed' and surface an hour later as a device server that would not start**

**Closed — QEMU republishes when its VERSION changes, not merely when the binary is absent.**
`${OUT}/bin/.qemu-version` is stamped at publish time (LAST, so an interrupted publish re-runs) and
compared against the image's `${QEMU_VER}`. Bumping `QEMU_VER` in `Dockerfile.builder` used to change
nothing at runtime — the file existed, the branch was skipped forever, and every host silently kept
the old QEMU while the log claimed the normal device-only path; the documented fix was "delete the
file by hand".

The ETXTBSY hazard the skip existed for is handled the way the device binary already handled it:
everything outside `bin/` is data and copied in place, while each executable and each bundled library
goes through a temp name + `patchelf` + `mv -f`, so a running VM keeps its old inode and the next spawn
gets the new one.

### [x] A062 — `deploy/build-into.sh:85` — 🟡 provisional · effort medium

The guest driver bundle is tarred and published to the path the backend serves (`${GD_BASE}/source.tar.gz`, line 92) unconditionally, whether or not the prebuilt Vulkan ICD was found at `${SRC}/target/icd/`; a missing ICD only prints a note (line 90) and the build still exits 0.

**Why it is not final.** Line 90 reads `>> (no prebuilt ICD at ${SRC}/target/icd — guest gets the DRM module only; run guest/icd/build.sh + stage-icd.sh)` — the script depends on a manual, out-of-band step it does not perform, and papers over its absence by shipping a partial artifact. The result is a GPU VM that installs a KMD with no Vulkan ICD at all, i.e. no GPU, and the failure surfaces in-guest much later with nothing pointing back here. The viewer staging at lines 98-106 is the same shape and says so outright: "the in-container cross-build is a follow-up. Non-fatal — viewer download 404s until staged."

**Final code would be.** Building the ICD is a step of this script (invoke `guest/icd/build.sh` in the builder image, which already carries the toolchain), or — if it must stay an external artifact — the absence of `libvulkan_infinigpu.so`/`infinigpu_icd.json` is fatal: `echo "!! prebuilt ICD missing …"; exit 1` before anything is written to `${GD_BASE}`. A partial bundle is never published to a serve path; the same rule applies to the viewer.


## Cross-cutting (build hygiene)

**Closed — `build-into.sh` is a publisher, and a publisher that cannot publish a whole artifact fails.**
Both host-built inputs (the Vulkan ICD + manifest + validation app, and the native viewer) are now
checked BEFORE anything is written, and their absence exits 1 naming the missing paths and the two
commands that produce them. The note-and-ship-anyway branch is gone, so a guest bundle can no longer
reach the serve path with a kernel module and no Vulkan driver.

Two things came with it, because they are the same rule:

- **The manual step is now performed by the pipeline.** The tracker's other option — build the ICD
  inside `Dockerfile.builder` — contradicts a settled decision (roadmap item 12: *"The ICD is a **host**
  artifact bundled by `deploy/build-into.sh` (not built inside the Docker builder), so provisioning
  belongs at the host build"*). So the sequencing moved to where sequencing lives: `iby gpu build` runs
  `guest/icd/stage-icd.sh` and `cargo build --release -p infinigpu-viewer` before invoking the
  container builder, each with its own actionable error. Forgetting the out-of-band step is no longer
  possible, which is what makes the new hard failure reasonable rather than obstructive.
- **The publish is atomic.** `${GD_BASE}` is a SERVE path — the backend streams it to a booting GPU VM
  at `GET /gpu-driver/linux/source`. `tar -czf` straight into it meant a guest that started downloading
  mid-build got a truncated archive and failed `tar xzf` with no useful error. The tarball and the
  viewer are now written to a temp name IN THE DESTINATION DIRECTORY (same filesystem, so the rename is
  atomic) and `mv -f`'d into place. Also `guest/linux/install.sh` no longer reports a bundle with no ICD
  as `[INFO] DRM display only` — that made a broken deploy read like a supported mode while the VM came
  up with a display and no GPU; it is now a `[WARN]` that names the cause and the fix.

### [x] A105 — `crates/` (workspace-wide) — 🔵 polish · effort medium

`cargo clippy --workspace --all-targets` reported 153 warnings and `cargo doc --workspace --no-deps` another 33, so neither tool could be used as a gate: a warning introduced by the next change would arrive into a screenful of pre-existing ones and be invisible.

**Why it is not final.** Two of the categories were not style at all. 125 of the clippy warnings were `doc_lazy_continuation`, and the cause in four places was a doc line that happened to start with `+ ` — markdown reads that as a bullet, so the entire ABI-version changelog in `ids.rs` (70+ lines) rendered as ONE giant list item, and the `ForwardedCmdListTail` layout diagram had its array subscripts (`attrs[attr_count]`) parsed as broken links. 33 rustdoc warnings were unresolved intra-doc links — `[`VulkanWorkload`]` written from inside a nested module, `[`tex_format`]` written from another crate — which render as inert text, and one of them (`HostGpu::audit_capture`) named a method that does not exist under that name.

**Final code would be.** Both commands clean, so both can gate. The auto-fixable lints applied; the ones that are a genuine judgment call (`too_many_arguments` on two functions whose arguments have no natural grouping) carry an `#[allow]` with the reasoning written next to it, not a bare suppression. Prose that markdown would misread is rewrapped or fenced rather than indented to satisfy the linter — clippy's own suggestion for the `+ ` case was to indent 70 lines of prose under a phantom bullet, which would have made the rendering worse while making the warning go away.

**Closed — cargo clippy --workspace --all-targets and cargo doc --workspace --no-deps both report ZERO warnings, so both are usable as gates now. Fixed rather than suppressed: four doc lines starting with '+ ' (markdown bullets that swallowed the ABI changelog and a layout diagram), the diagram and the input-protocol shape fenced as code, real lists separated from the prose paragraphs that follow them, 33 intra-doc links qualified (crate::wire::X inside nested modules, infinigpu_abi::wire::X across crates) and one that named a method that never existed (HostGpu::audit_capture → the private image_capture, in code font). The judgment calls are documented where they are made: two #[allow(clippy::too_many_arguments)] with the reasoning, and one #![allow(rustdoc::private_intra_doc_links)] per crate saying these docs are internal engineering documentation whose most useful cross-references point at private items**

## Found while validating the live desktop (2026-07-30)

These four came out of a live GNOME session on the A5000, not from reading. They are recorded here
because three of them are exactly the shape this audit exists to remove — a documented invariant that
was applied to one type and not to the one next to it, and two numbers that disagree with each other
while every log stays clean.

### [x] A106 — `guest/icd/infinigpu_private.h:644` + `infinigpu_sync.c:2141` — 🔴 risk · effort medium

The segment descriptor snapshot stored uniform and storage buffers as REFERENCES — a
`struct infinigpu_buffer *` plus offset/range — and the submit-time gather dereferenced that pointer,
milliseconds later, to read `->map` and `->total_size`.

**Why it was not final.** The snapshot type exists precisely to stop this. Its own comment says so:
*"Capturing the set POINTERS is not enough — zink rewrites and recycles set objects between the record
and the submit, so a segment that only holds pointers gathers whatever those sets were rebuilt into
later"*, and the texture slots follow it (they resolve the view down to an image + a packed swizzle at
capture). The buffer slots did not. The invariant was stated once and implemented for half the fields.

It crashed a live desktop. Launching Firefox in a GNOME session on the A5000 killed `gnome-shell` with
`SIGSEGV` (`org.gnome.Shell@ubuntu.service: Main process exited, code=dumped, status=11/SEGV`), taking
the whole session back to the greeter. The backtrace names the line:

```
#6  memcpy (__dest=0x78a6ce4f69b0, __src=0xd901, __len=16)
#7  infinigpu_replay_cmdlist (...) at infinigpu_sync.c:2168
#8  infinigpu_forward_current_pass (...)
#11 infinigpu_queue_submit (...)
```

`__src=0xd901` is not an address, it is a leftover value: the buffer object had been recycled between
capture and submit, and its `map` field now held whatever the allocator left there. Every validity
check the gather performs — `map != NULL`, `offset < total_size`, the range clamp — passed, because
those checks can only test the CONTENTS of a struct they have already been handed, never whether it is
still a buffer. `INFINIGPU_DEBUG` decided only WHICH read faulted first (the four-float trace at 2168
rather than the encoder's copy of the whole block); it was not the cause.

**Closed — the snapshot holds values for buffers too.** New `struct infinigpu_snap_ubo` carries
`{data, len, binding, set}`; the map/offset/range validity and the OOB clamp moved into
`infinigpu_resolve_bound_range()`, called from `infinigpu_capture_bindings` where the buffer is
reachable from a live descriptor set by construction. Submit now consumes a pointer and a length it
does not have to trust — it dereferences no descriptor and no buffer object. The SSBO got the same
treatment (`ssbo_data` / `ssbo_len` replace `ssbo_buffer` / `ssbo_offset` / `ssbo_range`). A slot that
cannot yield bytes is dropped at capture instead of carried and skipped at submit, because after the
resolve "unusable" is only decidable where the buffer still exists; the forwarded count is unchanged,
since submit skipped those slots anyway. `memcmp`-ability is preserved: the fields are assigned
individually into a `memset`-zeroed snapshot, and `data`/`len` are deterministic functions of the same
inputs the old identity fields were, so `infinigpu_state_differs` splits segments exactly where it did.

Validated live: `gnome-shell` now survives launching Firefox (same pid before and after, 13 Firefox
processes, no new `/var/crash` entry), and `infinigpu-tri-test` returns bit-identical pixel counts
(11858 lit / 53678 background) — the UBO path renders the same, it just no longer trusts a stale
pointer. What remains required is only that the MAPPING stay valid from record to submit, which is the
same, far narrower requirement the vertex and index data have always had.

### [x] A107 — `guest/icd/infinigpu_private.h:630` — 🟡 provisional · effort large · CLOSED 2026-07-30

The same snapshot still holds `struct infinigpu_image *` and `struct infinigpu_sampler *` as pointers,
and submit dereferences both (`ti->vk.format`, the sampler state, the blob `res_id` cached on the
image).

**Why it is not final.** It is the residual half of A106's class, and it is NOT closable the same way.
Images cannot be resolved to values: the gather deliberately MUTATES the image at submit (the host blob
`res_id` is cached on it, which is what lets an 8 MiB window texture be forwarded by reference instead
of blowing the 1 MiB contiguous-DMA cap), so the object itself is load-bearing, not just its contents.
So this one rests on a real Vulkan guarantee — an app must not destroy an image or sampler referenced by
a recorded command buffer — where A106 rested on an unstated hope about buffer recycling.

**What it is now.** The guarantee is written at the declaration, together with why this type cannot
take the values treatment (the gather MUTATES the image — the host blob `res_id` is cached on it — so the
object is load-bearing, not just its contents) and the instruction that a future crash here is answered
with a keep-alive reference, never a value copy.

A116 turned the guarantee from a hope into an enforced one, which is what actually closes this. The
promise "an app must not destroy an image a recorded command buffer references" covers the descriptors
the pipeline STATICALLY USES and no others — and until A116 the gather recorded images out of every
bound set, including slots no shader declared, which the promise says nothing about. That is exactly how
the UBO pointer next door came to reference a freed mapping, twice. The gather now records only declared
descriptors, so these pointers are covered by the spec rather than by luck.

### [x] A108 — `crates/infinigpu-pixel` + the encoder's frame pacing — 🟡 provisional · effort medium · CLOSED 2026-07-31

The console stream advertises three different frame rates at once. Measured on a live 1080p desktop
(424 access units captured from `ws://…:6120` over 6.00 s):

| what | value |
|---|---|
| delivery (wall clock) | **70.6 fps** |
| the stream's own PTS timeline | **60.0 fps** (p50 step 16666 µs) |
| the SPS's declared frame rate | **25 fps** |

**Why it is not final.** Any client has to reconcile them and every way of doing so is visible. Pacing
on PTS means dropping ~10 frames a second; rendering on arrival runs 17.6 % fast and then has to
correct; trusting the SPS gives 25 fps against a 71 fps arrival rate. Inter-arrival was p50 13 ms,
p95 17 ms, p99 30 ms and **max 251 ms** — a quarter-second stall inside a six-second window — and the
sequence numbers show 2 gaps, i.e. frames dropped server-side. Content is NOT the problem: per-frame
average luma across the same 423 decoded frames stayed within 62.06–62.20 (range 0.14/255, max
frame-to-frame step 0.13), so the encoded pixels are steady and any flicker a viewer shows is
introduced downstream of the encoder.

**Final code would be.** One rate, asserted in one place: the SPS timing, the PTS step and the emission
cadence all derive from the same configured target, with a test that captures N access units and fails
if the three disagree. The 251 ms outlier is a separate measurement — it wants the stall located
(encoder respawn, WS backpressure, or a present that missed) before anything is changed.

**MEASURED, and the finding's own premise was wrong (2026-07-30).**

**THE SPS NEVER SAID 25 fps.** A 303-frame capture under real motion (a GTK4 app launched via
`dbus-run-session`, which is what actually animates an idle desktop) shows `tbr = 120` — and the
pre-change capture shows `r_frame_rate=120/1` too, so it predates any change here. That 120 IS the VUI
timing: `time_scale / num_units_in_tick`, which at 60 fps is 120. The `25 fps` in `ffprobe` output is
**the raw H.264 demuxer's own default**, applied because an Annex-B stream on its own has no container
to state a rate. Probing a bare elementary stream and reading its default back as the encoder's claim is
what produced the third rate; there were only ever two.

So the third row of the table above is a measurement artifact and should not have been counted. The
change that stands from this pass is smaller than it looked and is kept for a different reason:
`h264_metadata=aud=insert:tick_rate={fps*2}` makes the SPS timing derive EXPLICITLY from the same
`cfg.fps` the PTS step comes from, instead of implicitly from whatever the encoder chose. That is
literally the "one rate, asserted in one place" this finding asks for — it just turns out the value was
already right, so it pins a correct value rather than fixing a wrong one.

Verified in the same capture: 12 keyframes in 303 frames — one every ~25 — which confirms A111's 0.5 s
recovery budget is live end to end (`-g 30` at 60 fps).

**Closed — the delivery half is fixed by ARRIVAL-TIMESTAMPING, which is the honest half of the
choice the finding offered.**

`pts_us` was `seq * (1_000_000 / fps)`: a timeline invented from the configured rate, correct only if
the producer delivers at exactly that rate. It does not — 70.6 fps measured against a 60 fps step —
so the stream's own clock fell ~176 ms behind the wall clock it claims to describe **every second,
without bound, for as long as the session lasts**. Any client pacing on it either drops ~10 frames a
second or runs fast and corrects forever, which is the "every way of reconciling them is visible"
this finding opened with.

Pacing the producer down to `fps` was the other option and is the wrong one here: frames arrive when
the guest presents them, and throwing away real frames to make a synthetic clock true is fixing the
measurement rather than the thing. So the timestamp now says when the frame was actually handed to
the encoder. `push_feed_stamp` records one stamp per `submit_bgra` (including the idle re-feed, which
is a real submit) and `au_pts` pops one per access unit — exact rather than approximate, because this
encoder is configured zero-latency with no B-frames, so input frames and output access units are
one-to-one and in order. The synthetic value survives only as the fallback for an empty queue, which
cannot happen in this configuration but is defined rather than a panic if it ever does.

Gated by `au_pts_reports_feed_time_not_a_timeline_invented_from_the_configured_rate`, which drives the
rule directly with 24 arrivals 12 ms apart against a 10 fps configuration and asserts both that every
access unit carries its own feed time and that the span is nowhere near the synthetic one. **Verified
to FAIL on the old rule** — the first attempt at this test did not, because it went through ffmpeg
and a socket and silently measured an empty stream, which is precisely the shape of "passes by
measuring nothing" this audit exists to remove.

Note the delivery rate itself may now be different for an unrelated reason: A109 gave the guest a real
60 Hz vblank where it previously reported a constant sequence 0, so the 70.6 fps figure predates a
change that directly affects compositor pacing. Worth re-measuring, but it no longer matters for
correctness — the timeline is measured now rather than assumed, at whatever rate frames arrive.

**Re-measured live on the deployed build (2026-07-31), and the fix holds where it matters.** 358 access
units over 11.67 s under a 60 Hz GTK4 animation on the GPU VM: delivery **30.6 fps**, the stream's own
PTS timeline **30.0 fps** — the two agree to **2.0 %**, and the residue is receive-side buffering at the
tail of the window, not unbounded drift. Per-frame steps are irregular (13158, 141050, 188905, 17095,
22410, 32283, 45874 µs …) rather than a constant 16666, which is what proves the timestamps are
measured and not synthesised. The device server configures 60 fps (`INFINIGPU_STREAM_FPS`, default 60 —
`crates/infinigpu-device/src/lib.rs`), so the old rule would have stamped 16666 µs steps and claimed
**5.9 s of video for 11.67 s of wall clock — a clock running 2× fast**. The delivery rate itself moved
70.6 → 30.6 fps between the two measurements, but the workloads differ (idle desktop vs a fullscreen
animation the guest cannot yet feed at 60) and the guest-side submit cost is a separate, already-tracked
concern; the point here is only that the timeline now follows delivery instead of contradicting it.

One thing the re-measurement exposed that is worth knowing when reading this stream: connecting
restarts the encoder session, so a client can receive the tail of the previous session (high `pts_us`,
high `frame_seq`) immediately before a fresh session that starts near zero. That is correct behaviour —
a new client needs its own IDR-led session — but a naive reader that assumes monotonic timestamps
across a connect will compute a negative span. Clients should segment on a `pts_us` regression.

The 251 ms inter-arrival outlier is untouched and stays a separate measurement, as the finding said.

### [x] A109 — `guest/linux/infinigpu.c` (KMS vblank reporting) — 🟡 provisional · effort medium · CLOSED 2026-07-30

mutter logs `Invalid sequence for VSYNC frame info` against our KMS driver during a normal desktop
session.

**Why it is not final.** mutter's frame clock paces composition on the vblank sequence and timestamp it
reads back from the driver; a sequence it rejects means it falls back to a guessed cadence, which is a
plausible cause of visible judder that leaves every log clean and every submit-level statistic healthy —
the exact failure shape this audit was written to remove. It is also cheap to be wrong about: the
message is a mutter-side complaint, so the first step is establishing which of our vblank fields it
objects to, not changing them.

**The field is identified (2026-07-30). The finding stays OPEN because the change is not safe to make
blind.**

The driver never calls `drm_vblank_init()`. `infinigpu.c:1448` and `:1597` hand flips straight to
`drm_crtc_send_vblank_event()`, whose kernel implementation is:

```c
if (drm_dev_has_vblank(dev)) seq = drm_vblank_count_and_time(dev, pipe, &now);
else                       { seq = 0; now = ktime_get(); }
```

`drm_dev_has_vblank()` is false without `drm_vblank_init()`, so **every flip reports sequence 0**. A
sequence that never increases is precisely what mutter's frame clock rejects — this is the field, and it
is established from the kernel's own code plus ours rather than from a log line, which is stronger than
the finding asked for. The timestamp is `ktime_get()`, i.e. already `CLOCK_MONOTONIC`, so the timestamp
half is fine.

**Why it is not being changed yet.** The fix is not a one-liner: `drm_vblank_init(dev, 1)`, then
`drm_crtc_vblank_on`/`off` around CRTC enable/disable, `drm_crtc_arm_vblank_event()` in place of
`send_vblank_event`, and a `drm_crtc_handle_vblank()` driven from the point the flip actually completes
(the doorbell round-trip, which IS the flip sync here). Get any of that wrong and flip events stop being
delivered, which hangs the compositor — in the one VM that is also the owner's test bed. And the symptom
could not be reproduced on the current session to verify against: the message is absent from this boot's
journal, and a full-journal search across boots does not complete inside the agent's command channel.

So the remaining work is: reproduce the message on a live session, then make the change and confirm it
is gone — not make the change and hope. Note the count that looks like a reproduction is a trap this
session fell into twice: `infiniservice` echoes every agent command into the journal, so grepping for a
string makes the grep itself match. Filter out `infiniservice` lines before believing any count.

**Closed — the CRTC reports a real, advancing vblank sequence, reproduced first and verified after.**

Reproduced on a live boot (1 occurrence from `gnome-shell`, `infiniservice` lines filtered out as the
note above demands), then fixed, then confirmed gone across three reboots.

`drm_vblank_init(dev, 1)`, `drm_crtc_vblank_on`/`off` bracketing the CRTC, and — the part that is not
obvious, and that two measured failures forced — **a generated cadence rather than a flip-driven
tick**. Initialising vblank clears `drm_crtc_state.no_vblank`, and from that moment
`drm_atomic_helper_wait_for_vblanks()` waits for a vblank that arrives AFTER the commit: it samples
the count once the commit is done and then waits for it to change again. Raising one from the flush
path therefore does not satisfy it, and that attempt warned "vblank wait timed out" 57 times in a
single boot. A second warning, at drm_vblank.c, caught a double put — `drm_crtc_arm_vblank_event()`
consumes the reference it is handed. Both attempts and why they fail are written where the code
lives, so nobody retries them.

What ships is the model every virtual display driver uses, vkms included: one hrtimer at the mode's
own refresh rate, started by `.enable_vblank` and stopped by `.disable_vblank`, so an idle CRTC costs
nothing. Flip events are still sent the instant the host has the frame — unchanged, and the lowest
latency this device can offer — but `drm_crtc_send_vblank_event()` now reads a live count instead of
taking its `seq = 0` branch.

Measured after, with the module rebuilt by DKMS from the published source rather than by hand:
`drmCrtcGetSequence` returns 2104 → 2134 over 0.5 s — **exactly 60 Hz, where it used to be a constant
0** — zero "Invalid sequence" complaints, zero kernel warnings, and the session composites normally.

### [x] A110 — `client/infinipixel.html` (the TEST page, not the shipped viewer) — 🔴 risk · effort small

**Scope, stated up front because it was reported wrongly once.** `client/infinipixel.html` is a
dev/reference page referenced only by `scripts/infinipixel-test.sh`, `scripts/guest-kms-pixel-test.sh`
and the docs. It is not served by the app and no user ever runs it: `GpuStreamPanel.jsx` contains no
`VideoDecoder`, no `<video>` and no canvas — it shows the ws:// URL and a download button. The ONLY
viewer users get is the native `crates/infinigpu-viewer`, and this finding never touched it.

That is not a gap in the native viewer, and the difference is structural rather than accidental. The
loss this fixes is CLIENT-SIDE: WebCodecs decodes asynchronously, so an overlong `decodeQueueSize`
sheds frames inside the browser. The native viewer decodes synchronously with openh264 and has no such
queue, the transport is TCP so nothing is lost in flight, and the server's `ClientQueue` is bounded
**drop-to-keyframe** (infinigpu-pixel/src/lib.rs:777-825 — a `dropping` flag skips every frame until
the next keyframe, explicitly "never drop an arbitrary mid-GOP P-frame"). A mid-chain gap therefore
cannot reach the native viewer. Its one latent weakness is that it detects lost sync only from an
openh264 error and never compares `frame_seq` against the previous one — worth adding as a loud
assertion if the server's guarantee ever regresses, but it is defence against a condition the protocol
prevents, not an open defect.

The WebCodecs viewer configured its `VideoDecoder` **once, forever** (`configured = true` latched), never
bounded its decode backlog, and never rebuilt the decoder after an error. The owner reported the desktop
as "no muy bonito" with screenshots showing new text ghosted on top of old — two scroll positions of a
terminal legible at once, while the wallpaper and dock behind them stayed clean.

**Why it was not final.** The encoded stream is NOT what is wrong, and that had to be established before
touching anything: a frame decoded straight off the wire is pixel-perfect, 423 consecutive frames hold
their average luma inside 0.14/255, and the sequence numbers show no mid-chain loss — the two apparent
"gaps" are the encoder restarting its session (seq → 0) and each is followed immediately by an IDR, so
the server's `ClientQueue` drop-to-keyframe discipline is intact. The artifact was then **reproduced by
construction**: delete three P-frames from that same perfect capture and the decode shows exactly the
reported signature — moving content double-exposed, static content clean. So frames were being lost
between the socket and the canvas, i.e. in the client.

Two mechanisms, both in this file:

- **No resync across encode sessions.** A live capture showed `frame_seq` resetting to 0 twice inside six
  seconds, each with a new SPS and an IDR. The client kept feeding the new session's chunks to a decoder
  still holding the old session's parameter sets and reference pictures. A decoder cannot report that —
  it decodes deltas against the wrong picture and returns frames that look like a double exposure.
- **No backlog bound.** The stream arrived at 70.6 fps while its own PTS timeline said 60 (A108, since
  fixed — the timeline is arrival-stamped now, so the two agree; the backlog bound below is still
  required, because a client can always decode slower than the wire delivers), so the
  decode queue grows without limit and the browser sheds work wherever it likes. For H.264 that means
  losing a P-frame mid-chain, which is not a dropped frame — it is a corrupt picture that persists until
  the next IDR, measured at 120 frames ≈ 1.7 s. The old code even computed the backlog to display it
  (`frames - decoded`) and did nothing with it.

**Closed.** `resetDecoder()` tears the decoder down and re-gates on a keyframe; it fires when `frame_seq`
goes backwards (a new session), when `decode()` throws, and from the decoder's own error callback — the
last of which previously froze the viewer permanently, since `configured` stayed latched and every later
chunk went to a closed decoder. A `dropping` flag mirrors the SERVER's own rule exactly: once
`decodeQueueSize` exceeds `MAX_DECODE_QUEUE`, shed whole runs and rejoin at a keyframe, so the decoder is
never handed a delta whose reference we skipped. That trades a brief freeze — bounded by the IDR interval,
see A111 — for a corrupt picture that outlives it. The stats line now reports the decoder's real backlog
plus a shed count, instead of `frames - decoded`, which counted deliberately-shed chunks and made a
healthy client that had just resynced look permanently behind.

### [ ] A111 — `crates/infinigpu-pixel/src/lib.rs:812` — 🟡 provisional · effort medium

`ClientQueue::push` documents its return value two ways in the same function. The doc comment says the
caller "uses that only for observability — the client resyncs on its own at the next periodic IDR;
forcing one would respawn ffmpeg on the vfio-user callback thread and stall the guest", while the
`return true` at the overflow site says `// ask the producer to emit a fresh IDR now`.

**Why it is not final.** The doc is the accurate one, and the consequence is a measured user-visible
defect rather than a documentation nit: after a shed, `dropping` discards everything until the next
**periodic** IDR, and the IDR interval measured live is 120 frames ≈ **1.7 s**. So every queue overflow
freezes that viewer for up to 1.7 seconds and then snaps — which is the rhythm the owner reported as
"parpadea mucho". The shed logic itself is right (delivering part of a backlog would desync the decoder
anyway); the recovery latency is what is wrong, and the reason it is long is a real constraint that was
worked around rather than solved: an IDR is requested by respawning ffmpeg, and respawning ffmpeg on the
vfio-user callback thread caused the multi-second cursor freezes fixed earlier.

**Final code would be.** An IDR that can be requested WITHOUT a respawn — ffmpeg's `-force_key_frames`
expression driven over its control pipe, or the encoder moved behind the trait boundary the vendor-
neutrality rule already calls for, where a `request_keyframe()` is a method and not a process lifecycle
event. Then `push` returning `true` means what its call site says, recovery is one frame instead of 1.7
seconds, and the two comments agree.

**The stated interim landed in full (2026-07-30); the finding stays OPEN for the real fix.** The GOP is
no longer `fps * 2` inherited from an encoder default — `idr_interval_secs()` makes it a declared
recovery-latency budget, 0.5 s by default and tunable with `INFINIPIXEL_IDR_SECS`, so the worst-case
freeze after a shed drops from ~1.7 s to ~0.5 s. The trade is written down where the constant lives: an
IDR is several times a P-frame, so a shorter interval spends bandwidth continuously to bound a latency
paid only on overflow, and half a second is where a snap reads as a hitch rather than a hang. The
contradictory `// ask the producer to emit a fresh IDR now` at the `return true` is gone, replaced by
what actually happens and why nothing acts on it.

What is NOT done is the part that removes the trade entirely: on-demand IDR. It is blocked on the same
constraint the finding names — the only way to ask this encoder for one is to respawn ffmpeg, and
respawning on the vfio-user callback thread is what caused the multi-second cursor freezes fixed
earlier — so it properly belongs with moving the encoder behind the vendor-neutral trait, where
`request_keyframe()` is a method rather than a process lifecycle event.

### [ ] A112 — `guest/linux/infinigpu.c:1709` (render node + PRIME) — 🔴 risk · effort large

A guest client that shares its window buffer as a **dma-buf allocated on our render node** renders
INVISIBLE: the compositor draws the window frame and its shadow, and the window's content area shows
whatever is behind it.

**Reproduced and isolated on a live desktop (2026-07-30).** Firefox on Wayland, in the GPU VM:

| run | result |
|---|---|
| default | window invisible; main process holds **6 fds on `/dev/dri/render*`** |
| `MOZ_DISABLE_DMABUF=1` | window renders **correctly** (tab bar, toolbar, URL bar, content); **zero** DRI fds |
| `gfx.webrender.compositor=false` | no effect — the pref was ruled out by removing it and re-testing |

Two facts narrow it sharply. First, Firefox's own log says `Renderer: Software WebRender`,
`is_software: true` — it paints with the CPU and never asks our driver to render anything, so this is
NOT a rendering bug; the only thing our stack does with that buffer is share and sample it. Second,
disabling dma-buf changes exactly one thing: Firefox stops allocating through GBM on our render node
and uses `wl_shm` instead. So the failing path is allocation-and-sharing, not drawing.

That also explains the owner's second observation — *"es como si clonara lo que está detrás y de a
momentos lo clona mal, pareciendo como si la ventana de atrás se moviera"*. An imported buffer that
does not alias the pages the client wrote shows whatever those pages already held: zeros read as
transparent black (the window vanishes), and recycled memory reads as a stale copy of the screen.

**Why it is not final.** `driver_features` advertises `DRIVER_RENDER` and the driver takes
`DRM_GEM_DMA_DRIVER_OPS`, so PRIME export/import callbacks exist and every ioctl SUCCEEDS — the client
gets a buffer, the compositor gets a texture, nothing returns an error anywhere. This is the exact
failure shape this audit exists to remove: an advertised capability whose implementation is not
load-bearing, failing as a rendering RESULT with clean logs. It is filed 🔴 because advertising
`DRIVER_RENDER` invites every Wayland client on the system down this path, and the whole desktop's
application compatibility rests on it — Firefox is the reporter, not the special case.

**ROOT CAUSE FOUND (the reproducer was run).** It is not a PRIME/coherency defect. A client cannot
allocate on our render node AT ALL. Measured in the guest with GBM directly:

```
/dev/dri/renderD128 -> gbm_create_device OK | gbm_bo_create NULL
/dev/dri/card0      -> gbm_create_device OK | gbm_bo_create OK
KMS: DRM_IOCTL_MODE_CREATE_DUMB failed: Permission denied
pci id for fd 4: 1b36:0110, driver (null)
```

Two things compose into that NULL. Mesa cannot map our PCI ID to a DRI driver (`driver (null)`), so
GBM falls back to its generic dumb-buffer path; and the DRM core forbids `DRM_IOCTL_MODE_CREATE_DUMB`
to render clients — `drm_ioctl.c` defines it without `DRM_RENDER_ALLOW`, which is kernel policy a
driver cannot override. The ioctl table on the render node has no allocation entry of its own, so
there is nothing left to try. And because `gbm_create_device` SUCCEEDS, the client has no way to
detect the gap until the allocation silently returns NULL — which is how an application ends up
presenting a window it never filled.

**AND THE OBVIOUS FIX IS WRONG — this was tried and reverted, do not repeat it.** Dropping
`DRIVER_RENDER` so the node is not advertised (the audit's own "do not advertise what nothing
implements" rule) makes the compositor unable to scan out:

```
Failed to ensure KMS FB ID on /dev/dri/card0: drmModeAddFB failed: No such file or directory
```

repeated per frame, with the display frozen on the last pre-session framebuffer while the session
itself stayed healthy — autologin fine, gnome-shell holding five fds on card0, no other error. So
mutter's own scanout buffers depend on the render node existing even though a client's dmabuf
allocation on it fails. Those are two different paths and only one of them works; **establishing why
is the next step**, and it has to come before this line is touched again. (Validated by reverting:
the desktop returned immediately, 192 frames in 4 s under an animating client.)

**NO MESA DRIVER IS NEEDED — the first measurement was taken in the wrong environment.** The GBM probe
above ran in a root shell, which does not get `/etc/environment.d`, so it ran WITHOUT
`MESA_LOADER_DRIVER_OVERRIDE=zink`. Re-run with the override the desktop session actually uses:

```
                          without override        with MESA_LOADER_DRIVER_OVERRIDE=zink
/dev/dri/renderD128       bo NULL                 bo OK | dma-buf fd 8
/dev/dri/card0            bo OK                   bo OK | dma-buf fd 11
```

So GBM allocation AND dma-buf export already work on our render node, served by zink over the Vulkan
ICD we ship. `driver (null)` is Mesa's *loader* line, not a verdict: pointed at zink it resolves. The
weeks-long project this finding seemed to imply — a gallium/DRI driver registered for `1b36:0110` —
is not the work. That also retroactively explains why removing `DRIVER_RENDER` broke mutter: the node
is not dead weight, it is a working allocation path for anything whose loader is configured.

**WHAT ACTUALLY BLOCKS FIREFOX, measured with the session's real environment.** Launched with
gnome-shell's own environ (so the zink override reaches the snap — verified inside `/proc/PID/environ`:
`MESA_LOADER_DRIVER_OVERRIDE=zink`, `VK_DRIVER_FILES=…`), Firefox holds 6 fds on `/dev/dri/render*`,
gnome-shell survives, and Firefox logs exactly one graphics error:

```
[GFX1-]: Failed to create EGLContext!: 0x3009
```

`0x3009` is `EGL_BAD_MATCH`. WebRender never initialises after it — the log has no `Renderer:` line at
all — so the window has no content and never appears. Every earlier run in this investigation used a
minimal root environment and therefore fell back to Software WebRender, which is why they showed a
*painted-but-empty* window instead: two different failure modes that look alike from outside.

**Final code would be.** The EGLConfig/context attributes Firefox asks for, honoured. `EGL_BAD_MATCH`
on `eglCreateContext` means the requested client API and version are not available for the chosen
config — and we advertise GL 3.1 core / GLES 3.0 (measured), which is the floor, not the ceiling a
2026 browser asks for. This lands squarely on the owner's standing ruling: close the gap by RAISING
what the ICD implements, never by lowering what it advertises. The first step is capturing which
attribute list is being rejected (an `EGL_LOG_LEVEL=debug` run, or a minimal eglCreateContext probe
walking versions), because that names the exact capability to build. What is NOT acceptable is
shipping `MOZ_DISABLE_DMABUF=1` in `guest/linux/install.sh` — a per-application workaround that
silently degrades every other client, and the next application to hit this has no such knob.

**THE EGL REJECTION IS FIXED AND VALIDATED (commit `cead9cb`, 2026-07-30).** The probe named the
capability: `EGL_CONTEXT_OPENGL_ROBUST_ACCESS_EXT` was rejected with BAD_CONFIG while
`EGL_EXT_create_context_robustness` was advertised, and Firefox requests robust access on every
context whenever that extension is present. The gate is `robustBufferAccess && robustImageAccess2`
(zink_screen.c → `disp->RobustBufferAccess` in egl_dri2.c); both were reported false, core
robustBufferAccess despite the host already REFUSING a device that does not report it. The host now
enables VK_EXT_robustness2 (and refuses to open without it, since the guest ICD advertises the pair
unconditionally) and the ICD reports all three truthfully. Measured after: `GLES3 + robust access
(EXT) ok`, and Firefox initialises HARDWARE WebRender —
`Renderer: zink Vulkan 1.3(infinigpu (A5000 remote))`, `is_software: false`, GLES 3.0 — where before
it had no GL context at all.

**THE WINDOW IS STILL NOT VISIBLE, and today's controls move the blame decisively.** Every claim
below is a measurement taken on the live desktop the same afternoon, captured off the console stream.

| control | result |
|---|---|
| Nautilus (GTK4/GSK on zink → our ICD) | window renders **perfectly** — full content, correct colour |
| `es2gears_wayland` (plain EGL/Wayland window, our ICD) | window renders **perfectly**, animating |
| dma-buf probe, CLIENT half: allocate a GBM bo → EGLImage → FBO → clear → `gbm_bo_map` | **passes** — `glReadPixels` red AND 0/65536 zero pixels in the shared mapping |
| dma-buf probe, COMPOSITOR half: CPU-fill a bo → import as EGLImage → sample a CROPPED sub-rect onto another buffer | **passes** — sampled blue, opaque |
| dma-buf probe, CROSS-PROCESS: one process GL-renders a bo and keeps submitting, another receives the fd over SCM_RIGHTS and samples it | **passes** — reader got the writer's green |
| Firefox, hardware WebRender (our ICD) | toplevel mapped, **invisible** |
| Firefox, `MOZ_DISABLE_DMABUF=1` + hardware WebRender | **invisible** — so dma-buf is NOT the variable |
| Firefox, `LIBGL_ALWAYS_SOFTWARE=1` (off our driver entirely) | window renders **perfectly**, full chrome |

Three things follow, and each retires an earlier theory in this entry.

*It is our stack.* The only difference between the last two rows is whether Firefox's GL goes through
this driver. Everything else — same compositor, same session, same window manager, same snap.

*It is not the dma-buf sharing path, and it is not PRIME.* The probe renders into a buffer the client
allocated on our render node and reads the result back out of the pages a compositor would import;
every pixel is there. `MOZ_DISABLE_DMABUF=1` no longer changes the outcome either — it only appeared
to fix things earlier because it ALSO forced Software WebRender, which is the variable that actually
matters. The "allocation-and-sharing, not drawing" conclusion above is therefore withdrawn.

*It is not the EGL/WSI window path.* `es2gears_wayland` is that path with nothing else in it.

*And the window is genuinely mapped* — this is not a client that failed to come up. From
`WAYLAND_DEBUG=1`: `xdg_wm_base.get_xdg_surface` → `get_toplevel` → `set_title("Mozilla Firefox")`,
`set_app_id("firefox_firefox")`, `set_maximized`; mutter replies `configure(1853, 1048)`; Firefox
`ack_configure`s all three configures, attaches, damages the full 1853×1048 and commits — and mutter
sends **`wl_buffer.release()`**, so it consumed the buffer. The client keeps committing at 60 Hz with
frame callbacks being answered for the lifetime of the window. Protocol-wise nothing is missing.

**Final code would be.** What mutter samples for that surface, established at the host. The shape
that is left — compositor imports the client's buffer, gets a texture, composites it, and the result
is fully transparent — is the same family as the open item in the GNOME-on-GPU work ("one texture
family samples NOISE") and as A113's damage-aligned ghosting: a buffer whose host-side texture does
not carry what the client wrote. The next step is to name WHICH import it is, by dumping the host
texture mutter binds for the Firefox surface and comparing it against the guest pages the client
committed, rather than by reasoning from the protocol trace — the trace is now known to be clean, so
the answer is not in it.

The compositor half of the probe was written specifically to test the `wp_viewport` crop — Firefox's
content buffer is 1905×1100 while its surface is 1853×1048, and none of the passing controls set a
viewport, so mutter samples a sub-rectangle of the texture for this window and for no other. It
samples correctly. That suspicion is therefore retired too, and with it the last theory that lives
purely in the buffer plumbing.

Cross-process was the last mechanism left, and it passes too: a writer process GL-renders a bo and
keeps submitting while a reader receives the fd over `SCM_RIGHTS`, imports it and samples it — the
reader gets the writer's pixels. **Every mechanism this failure could be built from has now been
isolated and each one works.** Client renders into a shared bo; compositor imports a foreign bo and
samples it; the sample is cropped; the two live in different processes and different GPU contexts.

**So the next step is instrumentation, not another probe.** What is left is specific to the LIVE
compositor — the state mutter is in when it composites this particular window, which no standalone
program reproduces. Concretely: dump, from the host, the image mutter binds for the Firefox surface
at composite time and compare it against the guest pages Firefox committed.

One thing that stands out and should be checked FIRST because it is nearly free: Firefox re-attaches
the SAME `wl_buffer` for the lifetime of the window (`attach(wl_buffer@85)` over and over for
minutes), which no passing control does — every other client hands over a fresh buffer per frame — so
it is the one client whose content changes under a STABLE IDENTITY, and identity is what the
resident-texture cache keys on. `ResidentTexture::content` is the stamp that decides whether a
same-identity lookup re-uploads, so "did mutter's texture for this window ever refresh after the
first, empty, upload?" is one counter away.

**That said, the obvious form of that theory is already disproved, so do not stop at it.** Forcing
every client to reallocate — `gsettings set org.gnome.desktop.interface text-scaling-factor 1.25`,
which reconfigures and resizes every window — did NOT make the Firefox window appear. A cache frozen
on a stale identity would have been broken by exactly that. (The same run did clear A113's ghosting
in the Nautilus sidebar, which is a datum for that entry: the ghosting survives ordinary damage and
dies on a full reallocation.)

**Do not re-test what is listed in the table.** Each row cost a live run, and re-deriving them is how
this entry accumulated three withdrawn theories already.


### [ ] A113 — render path (glyph/damage blending) — 🟡 provisional · effort medium

Repainted rows of a terminal come out BRIGHTER than the rest: sharp-edged rectangular bands, aligned
to the text rows that were just redrawn, sitting over otherwise-correct output.

**Why it is not final.** The owner supplied the bisect that makes this actionable: *"en Firefox, que
asumo usa otra librería a la de gnome-shell, no parpadea"*. Firefox's own log says
`Renderer: Software WebRender`, `is_software: true` — it rasterises on the CPU and never touches our
driver. gnome-shell and the GTK terminal render through zink onto the A5000. So the split is not
between font libraries, it is between CPU-rendered and GPU-rendered clients, and only ours glitches.
The rectangular, damage-aligned shape says a repainted region is being composited with the wrong
blend — a region blended twice, or a coverage value applied as colour. `dualSrcBlend` is NOT the
cause: it is nowhere in the ICD, so it is reported false and subpixel-coverage blending is not being
requested of us.

**Final code would be.** The blend state a damaged region is composited with, established against a
known-good reference rather than by eye: render the same two-pass overlap (opaque fill, then a
partial repaint of the same rect) on the A5000 through our path and through a control, and compare
pixels. The audit's existing MSAA/blend GPU tests are the place it belongs, so a regression shows up
as a failing assert instead of as a screenshot someone happens to look at.

**ISOLATED TO THE CLIPPED-REDRAW PATH, and it is not a blend problem (2026-07-30).** The entry above
reasoned from "brighter bands" toward a blend defect. With a reproducer that names the pixels instead
of describing them — a terminal printing numbered lines — what is actually on screen is sharper and
different: rows from TWO scroll positions at once, with a run simply missing. One captured frame reads

```
linea 1130 … linea 1131  linea 1132  linea 1141  linea 1142 …
```

so rows 1133–1140 were never repainted and still carry older content. Nothing is blended wrongly;
some rows are STALE.

**It is not the stream.** Losing P-frames produces the same look (that is A110's signature), so the
last IDR was extracted from the capture and decoded IN ISOLATION — one access unit, no reference
chain to inherit anything from. It shows the same broken row sequence (4645–4655 then 4672–4683). The
host composited that frame.

**It is the compositor's PARTIAL repaint.** Setting `CLUTTER_PAINT=disable-clipped-redraws` — which
makes mutter repaint whole stage frames instead of only damaged clips, and nothing else — makes the
rows contiguous (1285…1306, with only the newest line differing, which is a live scroll doing its
job). Removed again immediately: it is a diagnostic, and shipping it would be exactly the kind of
global workaround this audit exists to remove.

So the defect is that **when the compositor repaints only PART of its buffer, the untouched part does
not come back correctly**.

**NARROWED AGAIN, to BUFFER AGE.** `COGL_DEBUG=disable-buffer-age` — which leaves clipped redraws
fully enabled and disables only the "how old is this buffer?" query mutter uses to decide how far
back to repaint — makes the rows contiguous on its own (1312…1334, not one gap). So the clip is not
the problem; what the compositor is told about a RECYCLED BUFFER is. Mutter renders into a buffer of
age N and repaints only what changed in the last N frames, trusting that buffer still holds frame
N−N. On this stack it does not.

**The number that makes it concrete.** The device log's scanout addresses show mutter cycling through
**five to six distinct scanout targets** in steady state (`0x102000000`, `0x105400000`, `0x103e00000`,
`0x105200000`, `0x100d00000`, `0x105800000`, …), and **61 distinct targets** across the session.
`MAX_RESIDENT_SCRATCH` is 16 — and that cache is shared with EVERY render target, not just scanouts,
so a busy frame can evict a scanout surface that mutter still believes it can resume from. A target
whose surface was evicted is re-seeded from its guest pages, which are only correct if every frame
rendered into that buffer was also written back there.

**The write-back half is already answered — do not chase it.** A frame sourced from the resident image
DOES still reach the buffer's own guest pages: `write_back` is `seg_last` (the segment that closes the
pass) and the present closure runs `dma.write(scanout_addr, px)` unconditionally for a non-zero
scanout, so every frame lands in the pages of the buffer it was rendered for. The live audit agrees —
where it could measure at all, the resident image and guest memory were byte-identical. So an evicted
scanout surface re-seeds from pages that hold that buffer's own last frame, which is exactly what the
compositor expects, and eviction alone therefore does not explain the picture.

**THE AGE IS NOT LYING, AND PARTIAL REPAINT ITSELF IS SOUND.** Two probes were written to test the
contract directly on this stack rather than reason about it, and both pass:

- *Is a buffer of age N the frame drawn N swaps ago?* Stamp every frame with its own index, and
  before drawing frame `i` read back what the buffer about to be drawn into already holds; it must
  equal `i - age`. Driven with a real rotation (swap → lock front → release after two more frames).
  **37 of 37 agreed**, with two frames correctly reported age 0.
- *Does the untouched part of a RECYCLED buffer survive a partial repaint?* The surface is eight
  stripes, frame `i` damages stripe `i mod 8`, a buffer reported age 0 is repainted in full and a
  buffer of age N gets exactly the last N stripes — the compositor's own rule. Then every stripe is
  read back and none may carry a stamp older than one cycle. **44 frames checked, zero stale
  stripes**, and identically so with `GBM_BO_USE_SCANOUT` and on `card0` rather than the render node.

So EGL_BUFFER_AGE_EXT, the age bookkeeping, and preservation across recycling are all correct in
isolation. Whatever breaks needs the real KMS present, which those probes cannot drive (the session
holds DRM master).

**And the 2D damage path already guards the obvious version of this.** `present_scanout_damaged`
forces a full rebuild whenever the scanout address differs from the last present's
(`let need_full = full_damage || !same_buffer || …`), and its comment names this very failure —
"patching B's damage over A's content is the buffer-age bug". Since mutter rotates a different buffer
almost every frame, that guard fires constantly and the merged surface is rebuilt in full. It is not
the leak.

**ONE CONTRIBUTING CAUSE FOUND AND FIXED: the resident cache was evicting exactly what it exists to
hold.** The device already logs this and nobody had read it. `[PRESENT-VRAM] miss #2400 — present
wants 0x100300000 1920x1080 …, res_before=false; host holds 16 resident surface(s): [(…,63,26,…),
(…,74,26,…), (…,11,26,…), (…,60,60,…), (…,6,6,…), (…,1,7,…), (…,36,38,…), …]`. The cache sat pinned
at its 16-entry cap holding GNOME's glyph atlases, shadows and icons, while the 1080p scanouts the
present needs were gone — **2400 presents that wanted a resident scanout and did not find one**.

The cause is the eviction rule, not the size. Victims were chosen by pure recency, and a compositor
frame touches dozens of tiny offscreen targets between two uses of the SAME scanout, so the scanouts
were permanently the oldest entries and permanently the victims. The byte budget was never close to
binding (six 1080p scanouts are ~150 MiB of 512 MiB); the COUNT was, and recency spent those slots on
the cheapest possible entries.

Fixed by making the two bounds pick opposite victims, which is what they actually want
(`pick_scratch_victim`): **bytes binding → least-recently-used**, because memory has to be freed and
the oldest large entry is the right loss; **count binding → cheapest to rebuild**, oldest first among
equals, because a slot is a slot and giving up a 6×6 atlas costs a trivial re-seed where giving up a
1080p scanout costs an 8 MiB preload. Gated by
`a_tiny_surface_is_given_up_before_a_scanout_when_slots_are_what_bind`, which reproduces the measured
shape — scanouts oldest, tiny surfaces newest, no byte pressure — and would have failed on the old
rule.

Measured live after the change, same desktop and same scrolling workload: **misses collapse from
2400 to the 120-frame cold start** (`host holds 0 resident surface(s)`, which is simply the cache
warming), and the present audit goes from `hit=677/700 exact=634/700` to `hit=110/114 exact=110/114`
— every hit exact.

**A113 STAYS OPEN: the picture improved a lot and is not clean.** Before, one keyframe lost 1133–1140
and another lost 4656–4671; after, the same reproducer gives 1563–1573 and 1581–1592 — a single
seven-row gap instead of several larger ones. So the eviction was a contributing cause and not the
whole of it. What remains to establish is whether the residue has the same shape (a scanout resuming
from something that is not its own last frame) or a different one, and the honest next step is to
instrument the LOAD decision itself: for each forwarded segment into a scanout target, record whether
it resumed from the resident surface or from guest pages, and which frame that source actually held.

**Two things ruled out on the way, so nobody re-runs them.** The damage-area render-pass narrowing is
NOT involved: `INFINIGPU_DAMAGE_AREA` defaults off and is unset in the running device, so the render
area is always full frame. And the present source is NOT stale: with `INFINIGPU_PRESENT_VERIFY=30`
live, 700 audits gave `hit=677 exact=634`, and every one of the 43 non-exact audits carries
`valid=false` — the surface held no finished render, so nothing was compared. "Not measured", not
"diverged".

**A SECOND, SEPARATE DEFECT is visible in the same captures and does NOT respond to the redraw
change**: the window's titlebar comes out doubled, with a fan of diagonal streaks across the title and
the three window buttons rendered as white blobs. It survives forcing full redraws, so it is not the
stale-region problem and should not be folded into it.

### [x] A114 — `guest/icd/infinigpu_cmd_buffer.c:522` (descriptor capture) — 🟠 hardening · effort medium · CLOSED 2026-07-30 · **ROOT CAUSE CORRECTED, see A116**

The record-time capture dereferenced `struct infinigpu_buffer *` out of a bound descriptor set. It
crashed a live GNOME session: `memcpy(dst, src=0x3e800000933, 16)` at `infinigpu_forwarded.c:311`,
inside the encoder's UBO block. This is A106's sibling one level up — A106 moved that dereference off
the SUBMIT path and this one stayed on the CAPTURE path.

**CORRECTION, same day.** The root cause written below is WRONG and the crash it claims to close
recurred with this fix deployed (12:02:38, same site, line numbers matching the patched build). The
error was mine and it was a misread of the evidence: I took `$_siginfo._sifields._sigfault.si_addr`
from the core as the faulting address. The signal arrives via `raise()` — apport re-raising after the
handler — so that siginfo is a KILL siginfo and those words are `si_pid`/`si_uid`. Both crashes read
`0x3e8_xxxxxxxx`: `0x3e8` = 1000 = the uid, and the low half = 2355 and 17133 = each run's own
gnome-shell PID. It was never a pointer. **When a core's crash frame is `raise`, read the faulting
operands out of the REGISTERS at the memcpy frame, not out of siginfo.**

The registers say something different and A116 acts on it: destination in bounds, source a perfectly
plausible address that `x/4xb` reports as `Cannot access memory` — an UNMAPPED page, not garbage. The
memory was freed, not the struct recycled.

What survives of this entry: resolving at `vkUpdateDescriptorSets` is still the right place, because
it stops the capture dereferencing a foreign object at all, and the values it records are cheaper to
carry. It is hardening, not the fix.

**Why it was not final.** The comment stated the premise out loud: *"the buffer object is alive at
this point by construction (we are reading the set it is bound in)"*. A descriptor set does not OWN
what it names. `vkDestroyBuffer` is legal while a set still holds a descriptor pointing at that
buffer, provided no submitted command uses that binding — and zink relies on it, leaving stale
descriptors in bindings the bound pipeline never reads. The capture walks EVERY ubo of EVERY bound
set, so it dereferenced exactly those. The core is unambiguous about which object died: `set`,
`binding` and `len` all came out clean (`hdr = {0, 4, 16}`), so the set was intact and only the buffer
under it was gone — freed, its heap chunk reused, `map` reading back as two unrelated u32s. Every
validity check passed on that garbage, for the reason A106 already records: a check can only test the
CONTENTS of a struct it was handed, never whether it is still a buffer.

**What it is now.** The resolve happens at `vkUpdateDescriptorSets`, the one moment Vulkan REQUIRES
the buffer to exist and be bound to memory (VUID-VkDescriptorBufferInfo-buffer-02998). What it yields
stays valid too: `map` is a persistent mapping of the VkDeviceMemory taken at BindBufferMemory, not a
transient `vkMapMemory`, so the pointer lives exactly as long as the descriptor may legally be used.
`struct infinigpu_desc_ubo` holds `base`/`avail`/`range` — values — and the set holds
`ssbo_base`/`ssbo_avail`/`ssbo_range` in place of the buffer pointer. Capture became
`infinigpu_slice_resolved`: pure arithmetic that applies the dynamic bind offset and clamps, touching
no foreign object. No path in the ICD dereferences a descriptor's buffer after the write that made
it. The dead `infinigpu_desc_ubo::set` field (never written, never read) went with it.

### [x] A115 — `guest/icd/infinigpu_sync.c:2164` (payload reservation) — 🟠 silent-drop · effort small · CLOSED 2026-07-30

Found while reading the A114 crash frame. The segment's `cap` — the worst-case payload size the batch
is reserved against — under-counted the wire in two places, and the encoder refuses outright
(`total > cap` ⇒ return 0) rather than overrunning. A refused segment is a draw that never reaches
the GPU: for a compositor, a window that stops repainting, with no error anywhere.

**Why it was not final.** The UBO term counted `8u + len` per record with the comment *"wire record =
[binding u32][len u32] + bytes"* — but the header grew to three words in ABI 0.31 (`hdr[3] = {set,
binding, len}`), so `cap` came out 4 bytes short PER UBO. Separately the ABI 0.32 extra colour
attachments were on the wire but absent from `cap` entirely. Both were masked by a 256-byte slack
constant, which is exactly what makes this class of bug surface late and at random: 32 UBOs plus a
few MRT targets is where the slack runs out.

**What it is now.** `12u + len` per UBO record, matching `infinigpu_encode_forwarded_cmdlist`'s own
`ubo_bytes`, and `cmd->extra_color_count * sizeof(struct ColorAttachmentWire)` added to `cap` — the
pass's attachment count is an upper bound on the encoded `extra_count`, which is not built until
further down, and `cap` is a worst case by contract.


### [x] A116 — `guest/icd/infinigpu_cmd_buffer.c` (the descriptor gather) — 🔴 crash · effort medium · CLOSED 2026-07-30

The gather forwarded EVERY descriptor of EVERY bound set. Two live GNOME sessions died on it, both as
`memcpy` in the encoder's UBO block (`infinigpu_forwarded.c:311`) reading a source address the core
reports as unmapped. A114 moved *where* the pointer is taken; this removes the reason we hold a
pointer to that slot at all.

**Why it was not final.** Vulkan guarantees a descriptor is valid only where a draw STATICALLY USES
it. Destroying a buffer while a bound set still names it, at a binding no pipeline reads, is legal —
and zink relies on it: it writes sets out of a pool and leaves earlier pipelines' slots behind. The
gather had no way to tell those apart from the real ones, so it read them, and when the owning
suballocation had been freed the whole mapping was gone. Reproducing it took a while precisely because
it depends on an unrelated allocation dying at the right moment; ten stress cycles missed it, and
launching one GTK4 app under its own D-Bus session hit it in about fourteen seconds.

**What it is now.** The pipeline reflects its SPIR-V at creation — one linear pass collecting
`OpDecorate <id> DescriptorSet` / `Binding`, the two decorations that appear together on nothing but a
descriptor — into `infinigpu_pipeline::decl_descs`. All three walks (textures, UBOs, SSBO) skip any
`(set, binding)` the bound pipeline does not declare. DECLARED is a superset of statically-used, since
SPIR-V below 1.4 does not list descriptors in `OpEntryPoint` and proving "used" needs a reachability
walk; the gap is harmless here, because what made the gather unsafe was reading slots the shader knows
nothing about, and a declared-but-unread slot is one zink populated for this very pipeline. A module
that cannot be parsed clears `decl_complete`, which restores the unfiltered gather and says so once —
the filter is never partially applied, because dropping a descriptor an unparsed stage really reads
would trade a crash for silently wrong pixels.

This is also the structural answer to A107: the images and samplers the snapshot holds by pointer are
now only ever ones the shader declares, so the same use-after-free is no longer reachable through them
either.

### [x] A117 — `guest/icd/infinigpu_descriptor.c:669` + `TextureDescWire` — 🔴 wrong-pixels · effort large · CLOSED 2026-07-31

**Every GTK4 app's window decorations render as a blank white bar.** No title text, no window
buttons, wrong background colour. Found live on the GPU VM on 2026-07-31 with a GTK4 window whose
client area — an animated cairo surface — renders perfectly in the same frame.

**Isolated to one path by three controls, same app, same compositor, same stream:**

| `GSK_RENDERER` | how it reaches the GPU | titlebar | ICD "not implemented" reports |
|---|---|---|---|
| `cairo` | CPU, no GPU at all | **correct** | none |
| `gl` | zink → our ICD | **correct** | none |
| default (`vulkan`) | GSK's own Vulkan backend → our ICD | **blank white** | exactly one |

So it is not the compositor, not the stream, not glyph rendering in general, and not the ICD's
texture path as such — zink drives the same textures through the same ICD and the titlebar is
perfect. It is specifically what GSK's Vulkan backend asks for and we drop. The one report is:

```
[infinigpu] descriptor arrays (a write covering several elements): not implemented yet —
            only the first element of each write reaches the shader
```

**What GSK actually declares, read out of its shipped SPIR-V rather than guessed** (extracted from
`libgtk-4.so.1`'s gresources, all 21 Vulkan fragment shaders, GTK 4.22.4 — every one identical):

```
set=0 binding=0 count=3 type=SampledImage name=GSK_TEXTURE0_ARRAY
set=1 binding=0 count=3 type=SampledImage name=GSK_TEXTURE1_ARRAY
```

Two descriptor ARRAYS of three combined image samplers, both at binding 0. No descriptor-indexing
capability is declared, so the index is dynamically uniform — but it is still an index, and elements
1 and 2 are the ones our ICD throws away. The shader samples a descriptor that was never written.

**Why it is not final.** The comment at `infinigpu_descriptor.c:554-559` states the limit honestly
("a descriptor ARRAY has nowhere to go … raising it is an ABI change") and the drop is announced,
which is why this is not a silent-wrongness finding. But the audit's rule is that announcing is a
legitimate end state only for a limit that is genuine. This one is not: descriptor arrays are core
Vulkan 1.0, the host already builds the array layout correctly from its own SPIR-V reflection
(`desc_set_layouts` passes `descriptor_count(r.count)` straight through), and the missing piece is
only that the wire has no element index and the guest's slot table is keyed by binding alone. Every
GTK4 app on the platform renders its chrome wrong until this is built — which makes it the single
largest gap between this stack and a usable desktop.

There is a second, sharper reason it cannot stay: a descriptor the shader statically uses and nobody
wrote is UNDEFINED, not empty. What lands on screen is whatever that descriptor slot happened to
hold, which is exactly the class of failure this audit exists to remove — and it is undefined even
when it looks stable.

**Final code would be.**
- `TextureDescWire` grows `element: u32` (32 → 36 B), ABI 0.34 → 0.35 in the four places the window
  requires (`ids.rs` ×2, `IGPU_ABI_MINOR_MIN`, `INFINIGPU_ABI_MINOR`).
- `infinigpu_desc_texture` is keyed by `(binding, element)`, and `infinigpu_tex_slot` looks up both.
- `vkUpdateDescriptorSets` and `vkUpdateDescriptorSetWithTemplate` walk all `descriptorCount`
  elements from `dstArrayElement`, instead of reporting and dropping.
- The host's `TexSlot` carries the element and `write_texture_descriptor` sets `dst_array_element`.
- Any element of a declared array the guest did NOT bind is written as a NULL descriptor rather than
  left undefined — `nullDescriptor` is exactly the robustness2 feature for this, and reading zeros is
  defined behaviour where reading an unwritten slot is not.

**BUILT AND VALIDATED ON THE LIVE DESKTOP (ABI 0.35, commit 460a434).** Everything above landed as
described, with one improvement on the last bullet: an unbound element does not need a NULL
descriptor, because expanding the reflected `count` into one SLOT PER ELEMENT puts each element
through the padding path the host already had — so it gets the same 1x1-white write a declared-but-
unbound binding has always got. Defined, and consistent with the existing convention rather than a
second one beside it.

Proof it works, from the deployed build under a live GTK4 app:
- The ICD's report is GONE. That run emits no `[infinigpu]` line at all, where every previous one
  emitted `descriptor arrays … only the first element of each write reaches the shader`.
- The host now routes all three: `[DESC] … the shaders declare 6 and the wire's 3 forwarded
  texture(s) claimed 3 of them`. Six declared slots is the two `sampler2D[3]` arrays expanded; the
  three claimed are set 0's elements 0, 1 and 2, each landing on its own descriptor. Before, those
  three textures had one slot between them and two of the six descriptors were never written.
- Gated by `a_sampler_array_is_one_slot_per_element_and_each_element_routes_to_its_own` (the routing)
  and `c_encoder_carries_a_descriptor_array_element_per_texture` (the C encoder's 56-byte stride, via
  the real guest encoder rather than a hand-built payload).

**The visible symptom this finding was FOUND through is NOT fixed by it, and that is now understood:
see A118.** The blank titlebar was never the descriptor array — it is that GSK's shaders are built
around SPECIALIZATION CONSTANTS this stack does not forward. Both were real; only one was the cause
of the picture. Recorded rather than quietly reassigned, because "the fix I made did not fix the
thing I was looking at" is exactly the fact a later reader needs.

### [x] A118 — `guest/icd/infinigpu_pipeline.c` + the forwarded-SPIR-V wire — 🔴 silent-wrong-pixels · effort large · CLOSED 2026-07-31

**`VkSpecializationInfo` is not forwarded, anywhere.** `grep -rn Specialization` over the guest ICD,
the wire ABI and the host replay returns NOTHING. The ICD never reads
`VkPipelineShaderStageCreateInfo::pSpecializationInfo`, the wire has no field for it, and the host
compiles every module with its DEFAULT constant values — silently, with no report.

Specialization constants are core Vulkan 1.0. This is not a limit that was announced; it is a
parameter the driver accepts and discards, which makes it the audit's worst class: the app gets
`VK_SUCCESS`, a pipeline, and a picture — just not the one it asked for.

**Found by bisecting a real symptom to a real shader.** Every GTK4 window's titlebar and every button
draws with NO BACKGROUND: on a probe whose CSS sets the window body to opaque red and the headerbar to
opaque green, the body composites solid red (232,0,1 through the H.264 round trip — correct) and the
headerbar composites the WALLPAPER, with the title text and the window buttons drawn on top of it. So
this is not the glyphs (they render pixel-perfect at 14, 24 and 48 px), not the compositor, and not
alpha in general — one class of fill draws and another does not.

Reading GSK's shipped SPIR-V says which class and why:

```
gskgpucolor.vert         inputs = [(0, in_rect), (1, in_color)]                    <- DRAWS
gskgpuroundedcolor.vert  inputs = [(0, in_outline), (3, in_color)]                 <- DRAWS NOTHING
gskgpuborder.vert        inputs = [(0, in_outline), (3..8, colors/widths/offset)]  <- DRAWS NOTHING
```

and — the actual cause — **every one of the 21 GSK fragment shaders and their vertex shaders is
built around three specialization constants**:

```
GSK_FLAGS       SpecId 0     (carries the CLIP MODE: none / rect / rounded)
GSK_COLOR_STATES SpecId 1    (the colour-space conversion the op needs)
GSK_VARIATION   SpecId 2     (which variant of the op this pipeline is)
```

GSK ships ONE module per op and specializes it per pipeline — that is the whole design. With the
specialization dropped, every pipeline is the default variant: the rounded-clip coverage that the
headerbar's background depends on is not the code that runs, so the fill produces nothing while the
plain-rect fill in the same frame is unaffected. It also means every colour-state conversion in the
toolkit is running as whatever `GSK_COLOR_STATES = 0` means rather than what the op asked for.

The vertex attributes were checked first and are NOT the problem: the ICD captures all 9 locations
including the three a `mat3x4` `in_outline` spans, with the right formats, offsets and instance rate
(`cap attr0..3 … attr_off=0/16/32/48 stride=64 rate=instance`, measured live under `INFINIGPU_DEBUG=1`).

**Final code would be.** Carry the specialization data per stage, exactly as the SPIR-V blobs are
carried today:
- `ForwardedCmdListTail` grows `vs_spec_count` / `fs_spec_count` and a trailing array of
  `SpecConstWire { id: u32, offset: u32, size: u32 }` per stage plus the raw data blob, with the ABI
  bumped in the four places the window requires. The entries are the app's `pMapEntries` verbatim and
  the blob is its `pData`, so the host rebuilds a `VkSpecializationInfo` byte-for-byte.
- The ICD copies both at `vkCreateGraphicsPipelines`, where the app's memory is live — the same rule
  the descriptor writes follow, and for the same reason: a pointer captured there and read at submit
  is a use-after-free waiting to happen.
- The host's `PipelineKey` must include the specialization data's hash. Two pipelines from the SAME
  SPIR-V with different constants are different pipelines, and a cache keyed on the module alone
  would hand the second one the first one's compiled code — a wrong-pixels bug that would look
  exactly like this finding and be much harder to see, because it would depend on draw order.
- An app that supplies a `pSpecializationInfo` this wire cannot carry (too many entries, too large a
  blob) must be REPORTED, not silently defaulted.

**This is very likely the same root cause as A112.** Firefox's window renders invisible on this stack
while `LIBGL_ALWAYS_SOFTWARE=1` makes it correct — and zink specializes its shaders too. A118 should
be built and A112 re-measured against it before A112 is investigated any further.

**BUILT AND VALIDATED END TO END (ABI 0.36, commits 9f4112a + the `[SPEC]` log).** Everything above
landed as described. The proof that it ARRIVES, from the deployed build under a live GTK4 app:

```
[SPEC] vs=[(0, 0, 4), (1, 4, 4), (2, 8, 4)] fs=[(0, 0, 4), (1, 4, 4), (2, 8, 4)] data=24B
```

That is exactly GSK's three constants — SpecId 0, 1 and 2, four bytes each — reaching
`VkSpecializationInfo` on both stages, through the guest ICD's capture, the wire, the host's decode
and the pipeline build. Before this the host compiled all eight of that frame's pipelines with
defaults and said nothing.

`the_same_spirv_with_different_constants_is_a_different_pipeline` gates the half a picture cannot
show: the constants are consumed at COMPILE time, so `vs_hash`/`fs_hash` are identical between
variants and without `spec_hash` the pipeline cache would serve the second variant the first one's
code — a wrong-pixels bug whose outcome depends on draw order.

**And, as with A117, the symptom it was found through is STILL NOT FIXED.** The headerbar's green
background does not draw, with the specialization live and confirmed arriving. So the finding was
real, core Vulkan, and worth building — but it is not the cause of the picture either. **See A119**,
which carries everything these two passes have now ruled out.

### [x] A119 — the rounded-rect / border fill draws nothing — 🔴 wrong-pixels · effort large

**Every GTK4 window's titlebar and every button draws with NO background**, while the plain-rect fill
beside it in the same frame is perfect. Measured, not eyeballed: a probe whose CSS sets the window
body to opaque red and the headerbar to opaque green composites the body at **(232, 0, 1)** — correct
red through the H.264 round trip — and the headerbar at the WALLPAPER, with the title text and the
three window buttons drawn on top of it. So the fill never ran; it is not an alpha or a blend
problem, and the glyphs and icons in the same region are fine.

**This finding exists to carry what is already RULED OUT**, because two full passes were spent
finding real defects that turned out not to be this one. Do not re-investigate:

- **Not the compositor, the stream or the encoder.** `GSK_RENDERER=cairo` renders the same window
  correctly through the same mutter, the same infiniPixel stream and the same capture.
- **Not glyph rendering.** Text renders pixel-perfect at 14, 24 and 48 px in the same window, and the
  titlebar's own title and window-control icons draw — it is only the FILL underneath them missing.
- **Not the vertex attributes.** Measured live under `INFINIGPU_DEBUG=1`: the ICD captures all 9
  locations of `gskgpuborder.vert`, including the three that a `mat3x4 in_outline` spans, with the
  right formats, offsets, stride and instance rate (`cap attr0..3 … attr_off=0/16/32/48 stride=64
  rate=instance`).
- **Not descriptor arrays** (A117). Built, deployed, validated — the host now routes all three
  elements of GSK's `sampler2D[3]` to their own descriptors — and the titlebar was unchanged.
- **Not specialization constants** (A118). Built, deployed, and confirmed ARRIVING with the host's own
  `[SPEC] vs=[(0,0,4),(1,4,4),(2,8,4)] fs=[…] data=24B` — and the titlebar was unchanged.
- **Not the descriptor-set layout or the sampler padding.** The host reports every declared slot
  claimed or padded, with no `UNMATCHED`/`collided`/`anonymous` counts.

**What separates the two cases, from GSK's shipped SPIR-V** (extracted from `libgtk-4.so.1`):

```
gskgpucolor.vert         inputs = [(0, in_rect), (1, in_color)]                    <- DRAWS
gskgpuroundedcolor.vert  inputs = [(0, in_outline), (3, in_color)]                 <- DRAWS NOTHING
gskgpuborder.vert        inputs = [(0, in_outline), (3..8, colors/widths/offset)]  <- DRAWS NOTHING
```

The failing pair is exactly the shaders whose vertex input is a MULTI-LOCATION attribute — an
`in_outline` spanning locations 0, 1 and 2 — and whose fragment shader derives coverage from a
rounded-rect SDF rather than filling the primitive.

**Where to look next, in order.**
1. **Does the draw reach the GPU at all?** Instrument the host to dump the per-segment draw list for
   the app's own pipelines and check a rounded-colour draw is recorded, not dropped upstream — that
   splits "the fill ran and produced nothing" from "the fill never ran", which every measurement so
   far leaves open.
2. **If it runs: read back what the shader received.** The `in_outline` rows arrive as three separate
   attributes; a self-contained host test that feeds a known `mat3x4` through the same repack the
   ICD does and reads the interpolated value back would settle whether the three rows land in the
   right order — the packing is CORRECT per the trace above, but the trace shows what was CAPTURED,
   not what the shader read.
3. **The fragment side.** `gskgpuroundedcolor.frag` computes coverage with derivatives (`fwidth`) for
   antialiasing. A degenerate derivative — which is what a wrong `_pos` varying would produce — gives
   coverage 0 everywhere, i.e. exactly this picture.

**A112 (invisible Firefox) may still be the same defect** and should be re-measured once this is
understood, rather than investigated separately.

---

**MEASURED 2026-07-31 — step 1 is ANSWERED and step 2's premise is now data, not inference.** The host
logs the vertex input, the specialization VALUES and the push constants once per compiled pipeline
(`[VIN]` / `[SPEC]` / `[PUSH]`, cache-miss path, so they cost nothing in steady state). Running the
red/green probe against them:

```
[VIN]  vs=adef52e6cbfe6ae0 attrs=[(0,1,3,0),(1,1,3,16),(2,1,3,32),(3,1,3,48)]
       vstride=0 istride=64 draws=1 first=(count 6, instances 1)
       inst0=[14.0, 12.0, 800.0, 37.0,  0,0,0,0,  0,0,0,0,  0.7, 0.7, 0.7, 1.0]
[PUSH] 128B  mvp + clip(29,12,770,400) + scale(1,1)
[SPEC] vs=[(0,"0"),(1,"4"),(2,"0")]  fs=[(0,"0"),(1,"4"),(2,"0")]  (FLAGS=0 ⇒ CLIP_NONE)
```

**The fill RUNS, and every input it runs on is correct.** That is `gskgpuroundedcolor`: four
attributes at locations 0–3 against the instance binding, `in_outline`'s first row carrying the
titlebar's real rect (14, 12, 800, 37), its corner rows zero, and `in_color` an opaque grey
(0.7, 0.7, 0.7, 1). One draw, six vertices, one instance. So "the fill never ran" is DEAD — it runs,
with the right geometry, the right colour, a sane mvp and clip, and the right specialization; and it
produces nothing. Whatever remains is in the SHADER EXECUTION or in what it writes, not in the data
we hand it.

**And the split is not GL-vs-Vulkan-in-general — it is GTK's OWN SPIR-V.** A/B'd in one session, same
window, same mutter, same stream:

- `GSK_RENDERER=ngl` (GSK's GL renderer → zink → our ICD): the titlebar renders **correctly** — grey
  fill, title text, all three window buttons.
- `GSK_RENDERER=vulkan` (GTK's shipped SPIR-V straight to our ICD): the titlebar shows the WALLPAPER,
  with the title and buttons ghosted over it. The rounded CORNER arcs do draw.

Both paths end in the same ICD, the same host, the same A5000. zink's generated SPIR-V for the same
rounded-rect drawing works; GTK's does not. That removes a whole class of suspects — it is not
derivatives being unavailable, not the blend state, not the render target, not the compositor — and it
makes the remaining work REPRODUCIBLE OFF THE DESKTOP: we now hold GTK's SPIR-V (extractable from
`libgtk-4.so.1` with `gresource`), the exact instance bytes, the exact specialization values and the
exact push-constant block. A host-side test that replays that one draw and reads the pixels back is
the next step, and it turns this from a screenshot into an assert.

**THAT TEST NOW EXISTS, AND THE HOST IS EXONERATED (2026-07-31).**
`gsk_rounded_color_covers_its_rect_like_the_plain_one` replays GTK's own
`gskgpuroundedcolor` — the real shipped SPIR-V, `GSK_FLAGS=0 / GSK_COLOR_STATES=4 /
GSK_VARIATION=0`, the live `raster_flags = 0x41c20e1c` (cull NONE, FRONT_FACE_CW, blend ON with
ONE / ONE_MINUS_SRC_ALPHA), the same three forwarded textures the live path sends, and one instance
element carrying the rect and an opaque colour — against `gskgpucolor` given the SAME rect and colour
as the control. Corner radii are zero, which makes the two fills mathematically identical. Result:
**plain 9280/9280, rounded 9280/9280.** The shader pair, the specialization, the multi-location
`mat3x4` vertex input, the multi-location `_outline` varying, the blend equation and the descriptor
padding are all EXONERATED — every one of them was a live suspect, and none of them is it. GTK's
shaders are not vendored (they are LGPL and belong to whatever GTK is installed); point
`INFINIGPU_GSK_SPV_DIR` at a `gresource extract`'d directory or the test skips.

**So the defect is upstream of the host, and per-draw capture says where.**
`INFINIGPU_LOG_DRAWS=1` logs every replayed draw with its rect, colour, viewport and scissor — the
per-pipeline `[VIN]` line fires only on a cache MISS, so the draw at issue, which reuses a pipeline
compiled for an earlier one, never appeared there. That was the reason two passes read the wrong
bytes: `firstInstance` is NON-ZERO on the live desktop (GSK uses it as the index of the operation
being drawn), so the "correct data" measured earlier was element 0 — a different operation entirely.

With the right element, the failing frame reads:

```
[DRAW] gskgpucolor        6v @62  sc=[  0,12, 29,400]  el=[ 14, 12, 15, 15,   0,1,0,1]   green corner
[DRAW] gskgpucolor        6v @84  sc=[799,12, 29,400]  el=[799, 12, 15, 15,   0,1,0,1]   green corner
[DRAW] gskgpuroundedcolor 6v @11  sc=[ 29,12,770,400]  el=[711, 18, 24, 24, …, 0.2,0.2,0.2,0.1]  button
[DRAW] gskgpuborder      48v @0   sc=[ 29,12,770,400]  el=[ 14, 12,800, 37, …, 0.7,0.7,0.7,1.0]  border
[DRAW] gskgpuglyph        6v ×11  sc=[ 29,12,770,400]  el=[373, 27,  7,  9, …]                   title text
```

**There is no fill for the headerbar's MIDDLE anywhere in the frame.** The probe's green appears
exactly twice, as two 15×15 CORNER boxes scissored to the 29-pixel strips at either edge; the
770-pixel middle between them is drawn by nothing. The window body's red is the same shape of
absence — `gskgpuroundedcolor` with the body rect appears only under the two side scissors, never
under the middle one — and yet the body IS red on screen. So a wide interior fill is not reaching the
host AS A DRAW at all; it arrives some other way (a pass clear, or a segment not on this path), and
that other way works for the body and not for the titlebar.

Ruled out along the way, each with a measurement rather than an argument:
- **Not partial redraw / damage.** `GSK_DEBUG=full-redraw` leaves the picture identical.
- **Not the guest ICD dropping it.** A full `INFINIGPU_DEBUG=1` trace of the probe contains zero
  refusals, drops, fallbacks or failures.
- **Not the host replay.** See the test above.

**And the frame's SHAPE says where to look next.** With `[BATCH]`/`[SEG]` alongside the per-draw
lines, the GTK window's whole frame is one batch of 26 segments into an 828×429 target, one draw per
segment, and every segment's scissor is one of exactly five rectangles — the window sliced into a
middle and four border strips:

```
[BATCH] 26 segment(s) into target 0x103400000 828x429 seed=GUEST-PAGES(import)
  sc=[ 29, 12,770,400]  middle  → border, title glyphs, three button circles.  NO BACKGROUND FILL.
  sc=[  0, 12, 29,400]  left    → shadow, border, body red, GREEN corner, grey corner, border
  sc=[799, 12, 29,400]  right   → the same set, mirrored
  sc=[  0,  0,828, 12]  top     → shadow, border
  sc=[  0,412,828, 17]  bottom  → shadow, border
```

**The background is emitted for four of the five regions and not for the middle.** The probe's green
appears exactly twice, as 15×15 corner boxes in the left and right strips; the body's red likewise
appears only in those strips. Both are missing from the 770-pixel middle — which is precisely the
region that renders as wallpaper on screen, with the title text and buttons floating over it.

`seed=GUEST-PAGES(import)` says the target is NOT being cleared: the batch is seeded from the
window's own previous contents, imported from its guest pages. So the middle keeps whatever was there
before — and for this window there is nothing before, because in a ten-second run with the window
visible there is exactly ONE batch for it. A static GTK4 window renders one frame, and in that one
frame GTK skipped the middle's background as though it were already painted.

**So the question is no longer "why does the fill not draw" — it is "why does GTK think the middle is
already painted on its first frame".** That is damage tracking / buffer age, which is WSI territory
(guest/icd/infinigpu_wsi.c and Mesa's common WSI), not the replay path this finding has been walking.
`GSK_DEBUG=full-redraw` did not change the picture, which is itself a datum worth re-checking: either
the flag is not honoured by GTK's Vulkan renderer in this version, or the region GTK skips is not
chosen by the damage path at all.

The instrumentation stays, all of it behind `INFINIGPU_LOG_DRAWS` (off by default, and expensive —
a compositor issues thousands of draws per second).

**AND THE SPLIT IS NOT GSK'S DECISION (2026-07-31).** Ubuntu ships lavapipe, so the same GTK, the same
`GskVulkanRenderer`, the same compositor and the same window can be run against a second Vulkan driver
in the same session. On **lavapipe the titlebar renders correctly**; on ours it does not. Two things
follow, both measured:

- **GSK's render-node tree is IDENTICAL on both.** `GSK_DEBUG=diff:opacity` prints the same list
  byte-for-byte, `GskRoundedClipNode 15 0 770 400` — the middle — with its `GskColorNode` inside it.
  So GTK decides the same thing either way; the divergence is in how the Vulkan renderer LOWERS that
  node to draws, which is where device capabilities enter.
- **It is not GDK's feature set.** GDK reports exactly three differences (`dual-source-blend`,
  `incremental-present`, `swapchain-maintenance` — all ✓ on lavapipe, ✗ on ours). Turning ALL THREE
  off on lavapipe with `GDK_VULKAN_DISABLE` leaves the titlebar correct, so none of them is it.

**The fill was never a draw — it is a clear, and we were losing it (A121).** GSK paints its large
opaque fills as `vkCmdClearAttachments`, not as geometry, which is why no amount of looking at the
draws found it. The probe frame emits three clears; the wire carried one; the other two were realised
as guest CPU memsets that the host's own write-back then wiped. That is fixed and validated — the
clears now ride the wire as clear-only segments, in order, and the batch seeds from the guest's pages
instead of starting from a full-frame clear to transparent black.

**And the clear that DID ride the wire was painting transparent black (A122).** `VulkanWorkload::bg`
is two things — the load-op's clear value and the RECT clear's colour — and the device flattened it to
`[0,0,0,0]` on every LOAD segment. A rect clear can only ride a LOAD segment, so every one of them lost
its colour. With A121 alone the probe showed the red clear only in the shadow margin; with A122 the
colour arrives (`[SEG] #0 bg=[1.00, 0.00, 0.00, 1.00]`) and the picture completes.

**Closed — the window is pixel-identical to the lavapipe control**, taken in the same session, the same
compositor, the same stream: red body, the titlebar with its background, the title text, and all three
window-control glyphs. Neither of the two defects was in the draws, which is why two earlier passes
looking at draws (A117, A118) found real bugs and not this one.

Note when re-measuring: the desktop's present path freezes intermittently (a separate open issue), so a
capture whose clock has not advanced between two grabs is STALE and says nothing. Check the clock — and
take several grabs, because a single one can land mid-render (one of ours caught the buttons before
their glyphs and briefly looked like a difference that was not there).

### [x] A120 — `guest/icd/infinigpu_instance.c:24` — 🔴 wrong-behaviour · effort small

`VK_KHR_get_physical_device_properties2` was not in the instance extension table, so with this ICD as
the ONLY installed Vulkan driver — which is the shipping configuration of a GPU VM — **no GTK4
application could create a Vulkan instance at all**.

**Why it was not final.** `gdk_display_create_vulkan_instance` puts the string in its REQUIRED list and
hands it to `vkCreateInstance` verbatim. The loader validates that list against what the ICDs
*enumerate*, not against what they can *do*, so the call failed with `VK_ERROR_EXTENSION_NOT_PRESENT`;
GTK logged "Not using Vulkan" and every GTK4 window silently fell back to the GL renderer. The
extension is core in 1.1 and this driver exposes 1.3, so the capability was there the whole time — only
the advertisement was missing, which is this repo's advertise==implement rule failing in the direction
that is easy to miss: we under-promised something we do.

It went unnoticed because the dev VM also has lavapipe installed, whose ICD enumerated the string on
everyone's behalf — producing an instance whose extension set came from one driver while GTK went on to
render on THIS device. A VM with only our ICD had no such cover.

**Closed — both capability extensions are advertised, and the entrypoints were already there.**
`KHR_get_physical_device_properties2`: five of its six entrypoints are this driver's own
(`GetPhysicalDevice{FormatProperties2, ImageFormatProperties2, MemoryProperties2,
QueueFamilyProperties2, SparseImageFormatProperties2}`) and `Properties2`/`Features2` come from Mesa's
runtime `vk_common_*`, which is where this driver's flat `vk_properties` and feature tables are read
from anyway. `KHR_external_memory_capabilities` went in beside it by the same rule the file already
applies to `KHR_external_semaphore_capabilities`: the device advertises `KHR_external_memory` +
`KHR_external_memory_fd` + `EXT_external_memory_dma_buf`, and this is their instance-side half; its
entrypoint `vkGetPhysicalDeviceExternalBufferProperties` is implemented in
`infinigpu_physical_device.c`.

Validated in the guest: `vulkaninfo` with only our ICD lists both (13 → 15 instance extensions), and
`GSK_DEBUG=renderer` goes from *"Failed to realize renderer 'GskVulkanRenderer' … A requested extension
is not supported"* to *"Using renderer 'GskVulkanRenderer'"*. It is NOT A119's cause — the titlebar is
unchanged — and that was checked rather than assumed.

### [x] A121 — a displaced clear was realised as a guest CPU memset, and lost — 🔴 wrong-pixels · effort large

The wire carries ONE clear rect per segment. When an app issued more clears in a render pass than the
segments could own — GSK paints its opaque fills as `vkCmdClearAttachments` and issues several per
GTK4 frame — the ICD kept the last one and realised the displaced ones as a **CPU fill of the
attachment's host-mapped memory** (`infinigpu_run_clear`). That looked equivalent to a hardware clear
for a synchronous driver, and it was not: a fill writes GUEST RAM, so the host's resident render target
never sees it, and the pass's own write-back lands on top.

**Measured, not reasoned.** A GTK4 probe (window body opaque red, headerbar opaque green) emitted
exactly two displaced clears per frame:

```
draw-less clear -> CPU fill: rect=0,0   828x429 rgba=1.00,0.00,0.00,1.00 gem=5 off=0
draw-less clear -> CPU fill: rect=29,12 770x37  rgba=0.00,1.00,0.00,1.00 gem=5 off=0
   fill probe @414,214: before=00000000 after=0000ffff      <- the fill LANDS in guest RAM (BGRA red)
   fill probe @414,30:  before=0000ffff after=00ff00ff      <- and so does the green
   fill probe @414,30 at submit end: 00000000               <- and both are GONE by the end of the submit
```

The host log named the mechanism: `[BATCH] 13 segment(s) … 828x429 seed=CLEAR` with every segment's
`bg=[0.00, 0.00, 0.00, 0.00]`. The batch began by clearing the target to transparent black, because the
one clear that did ride the wire was the pass's own load-op clear — so the two fills the guest had just
written were wiped before the first draw.

The mitigation that existed for this — `infinigpu_break_pass_residency`, which closed the host's
resident window around every CPU fill at the cost of an extra write-back plus re-seed per clear — was
treating the symptom. It could not work: the fill is invisible to the resident target no matter when
the window is closed, because the target is seeded once and the fill is not in it.

**Closed by making a clear a first-class operation on the wire instead of an out-of-band memset.** A
**CLEAR-ONLY SEGMENT** is a forwarded submit with a rect clear, no draws, no shaders, no entry points
and no streams. It joins the same batch as the pass's draw segments, so it lands in the order the app
recorded it, and it takes the LOAD op so everything outside its rect survives.

- Guest: `infinigpu_forward_clear_only` encodes and forwards it; `infinigpu_flush_pending_clear` and
  `CmdEndRendering` record it like any other segment (`first_in_pass` from the pass, `last_in_pass`
  left to `CmdEndRendering`). `infinigpu_run_clear`, `infinigpu_pack_clear_texel` and
  `infinigpu_break_pass_residency` are deleted — with the clear in band there is nothing left for them
  to do, and the profiler's `cpu_clear` stage is now `clear_seg`.
- Wire: the encoder accepts the shape and refuses every near miss (a shader with no draw, an entry
  point with no shader, a stream with no draw, a clear with no rect).
- Host: `decode_forwarded_cmdlist` admits exactly that shape at the trust boundary — every length that
  describes a draw must be zero AND the rect must be real, or it is rejected like anything else;
  `pipeline_for` returns a null pipeline for it (render pass only, resolved through the same cache);
  `record_forwarded_segment` reads a null pipeline as "clear and close the pass". `segment_render_area`
  bounds such a segment by its rect. A batch's sample count is now read off the first segment that
  actually DRAWS, so a leading clear (which carries no pipeline) cannot flatten a multisampled pass to
  single-sample.

**No ABI bump.** Every field the shape uses already exists; what changed is which combinations are
legal, on both sides, in step.

Validated: `clear_only_segment_decodes_and_rejects_near_misses` (decode + four near misses, no GPU);
both host suites green; in the guest on the real A5000, `infinigpu-tri-test` and
`infinigpu-suballoc-test` still pass; and live, the probe's batch went from `13 segment(s) … seed=CLEAR`
to `28 segment(s) … seed=GUEST-PAGES(import)` — the two clears now ride the wire and the target is no
longer wiped. **This does not close A119 on its own**: the GTK4 window still does not compose
correctly, and what is left of that symptom is recorded there.

### [x] A122 — a rect clear painted transparent black, never its colour — 🔴 wrong-pixels · effort small

`VulkanWorkload::bg` carries two different things: the LOAD-OP's clear value, and — since ABI 0.20 —
the colour of the segment's RECT clear. The device flattened it to `[0,0,0,0]` for every LOAD segment,
on the rule *"a LOAD segment's clear value is ignored"*.

**Why it was not final.** That rule was true when only a load-op could clear. A rect clear can ONLY
ride a LOAD segment — the load-op is all-or-nothing, so a clear covering less than the render area
cannot ride it — so the flattening hit precisely the case it was never meant to cover. Every rect clear
in the tree has been clearing to transparent black instead of its own colour since 0.20: zink's
`clear_in_rp`, `zink_clear_texture_dynamic`'s sub-box clear, and (once A121 landed) every clear-only
segment.

Caught on the live desktop rather than by reading: the GTK4 probe forwards
`clear-only segment: … rgba=1.00,0.00,0.00,1.00` and the host logs `[SEG] #0 bg=[0.00, 0.00, 0.00,
0.00]` for the same segment. The same frame showed a `bg=[0.92, 0.92, 0.92, 1.00]` rect clear on a
segment WITH draws — GTK's own titlebar background — being flattened too, so this was never specific
to A121's new shape.

**Closed.** The rule is now `segment_clear_color(is_load, has_rect_clear, wire_bg)`, called by both the
single-segment path and the batch path. It was decided twice before, in two places that had already
worded it differently; one function is what keeps them from drifting again. Unit-tested over all four
combinations. Validated live: the colours arrive, and the probe window became pixel-identical to the
lavapipe control — which is what closed A119.
