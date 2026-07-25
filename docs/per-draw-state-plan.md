# Per-draw state capture — the fix for the black GNOME desktop (item 6, gate 6)

**Status:** root-caused + designed 2026-07-24 (live on VM `4f5498a8`, A5000). Stage 1 **partially
implemented** — see *Progress* at the bottom. **Do not deploy yet**: the guest half is in, the host half
is not, so segments after the first would still clear and wipe the earlier ones.

## Root cause (proven, stop re-investigating anything else)

The guest ICD captures render state **per render pass, not per draw**. `struct infinigpu_draw`
(`guest/icd/infinigpu_private.h:312-319`) holds ONLY geometry — `count`, `instance_count`, `first`,
`vertex_offset`, `indexed`, `viewport`. Everything else (pipeline, vertex-buffer bindings, index buffer,
descriptor set / textures / UBOs, push constants, dynamic state) lives in
`struct infinigpu_render_pass` (`:330-359`), snapshotted ONCE at `CmdEndRendering` — i.e. the LAST state of
the pass — and then applied to EVERY draw of that pass at submit (`infinigpu_load_pass` +
`infinigpu_forward_current_pass`, `guest/icd/infinigpu_sync.c:938-971`).

Real content rebinds state between draws. GNOME's top bar is **11 draws in ONE pass** (bar background,
icons, glyph runs — each with its own vertex buffer and glyph atlas), so 10 of the 11 are forwarded with the
wrong bindings. Host-side `[DIAG-DUMP]` of that pass: `1923x35 draws=11 vstride=24 ntex=1`, with valid
position + colour (`13 13 13 ff` = `#131313`) but the **UV attribute slot all-zeros or literal ASCII shader
source** (`!iconTex`, ` null;`) — the packed gather (`infinigpu_sync.c:503-545`) resolves every attribute
against the LAST bound binding, and an unbound / zero-stride binding is zero-filled (`:525`, `:533-534`).
All-zero UVs ⇒ every fragment samples one texel ⇒ **flat** output: top bar flat black, dock flat white ⇒ the
composite sampling them is a black desktop with a white top-bar band.

Proven NOT broken (do not re-investigate): writeback plumbing (the top bar's render target address equals the
address the composite samples, `0x102700000`, holding `(0,0,0,255)` — alpha 255 proves the host wrote it);
present (`read_addr` equals the composite's write target); `CmdBindVertexBuffers2` (records `firstBinding`,
all bindings, strides); `infinigpu_load_pass` (memcpy's all vbufs/offsets/strides).

## Design

Two stages. Stage 1 makes the desktop render correctly; stage 2 makes it fast. Ship stage 1 first.

### Stage 1 — segment each pass by state, one forwarded submit per segment

`struct infinigpu_render_pass` already holds exactly the state a submit needs, and `passes[]` +
`infinigpu_load_pass` + `infinigpu_forward_current_pass` already forward one such snapshot. So reuse them:
make `passes[]` a list of **(state, draw-range) segments** instead of one entry per render pass.

1. **ICD — segment on state change.** In the draw recorder (`infinigpu_cmd_buffer.c:220`), before appending
   a draw, compare the live state against the segment currently open (pipeline, `vbufs`/`vbuf_offsets`/
   `vbuf_strides`, `ibuf`/`ibuf_offset`/`index_type`, `bound_desc_set`, push constants, dynamic state). If it
   differs and the open segment already has draws, close the segment (snapshot exactly as `CmdEndRendering`
   does today) and open a new one with the same `color_att`/`render_area`. `CmdBeginRendering` /
   `CmdEndRendering` keep closing/opening segments as they do now. Consecutive draws with byte-identical
   state stay in ONE segment, so simple content still forwards as a single submit.
2. **Only the first segment of a pass clears.** Set `has_clear` on the first segment only; later segments in
   the same pass must PRESERVE what the earlier ones drew.
3. **Wire — a new op, no struct change.** `VulkanWorkload` (`crates/infinigpu-abi/src/wire.rs:554-569`) has
   no spare field, but `op` is a u32 enum: add `vk_op::FORWARDED_CMDLIST_LOAD`, identical payload to
   `FORWARDED_CMDLIST` but meaning *load the render target's existing contents instead of clearing to `bg`*.
   No size change, no `_Static_assert` churn; an old host simply never sees the new op.
4. **Host — honour the load op.** In `submit_vulkan` (`crates/infinigpu-device/src/lib.rs`), for the LOAD op
   `dma.read(scanout_addr, w*h*bpp)` the target's current bytes and hand them to the replay as the colour
   image's initial content (upload → `LOAD_OP_LOAD` instead of `CLEAR`), then render + DMA back as usual.
   This is a new entry point next to `render_forwarded_present` in `crates/infinigpu-replay`; everything
   else (pipeline cache, descriptor path, writeback) is unchanged.

Cost: N submits + N target uploads per pass instead of 1. Correct, and acceptable for offscreen passes
(the top bar is 1923×35 ≈ 269 KiB). Stage 2 removes it.

### Stage 2 — per-draw state inside ONE submit (the real architecture, also what OpenGL 3.0+ needs)

Extend `FORWARDED_CMDLIST` so one submit carries **arrays** of per-draw resources — SPIR-V pairs, packed
vertex ranges, texture sets, UBO sets, push-constant ranges — with each `DrawCmdWire` referencing them by
index. The host binds per draw inside ONE render pass: one clear, no reloads, no extra round-trips. Do NOT
emit one forwarded submit per draw without the LOAD op — the host clears per submit and would wipe the
previous draw.

## Validation

Live on the GPU VM: `[DIAG-DUMP]` should show each segment with a coherent state (UV bytes are real floats,
never ASCII); the top-bar buffer at its render address stops being uniform `(0,0,0,255)`; and the composite
buffer (`op=3 1920x1080 → scanout …`) shows real desktop content. Read the buffers host-side without a
rebuild: the GPU QEMU's guest RAM is a memfd at `/proc/<qemu_pid>/fd/<N>` (`ls -l /proc/<pid>/fd | grep
memory-backend-memfd`), guest-phys `P >= 4 GiB` maps to memfd offset `0x80000000 + (P - 0x100000000)`.
Then confirm on screen with the headless viewer inside the backend container
(`podman cp target/release/infinigpu-viewer <cid>:/tmp/ivw` → `/tmp/ivw --headless --frames 1 --url
ws://127.0.0.1:7000 --out /tmp/f.ppm`) — but ALWAYS inspect the saved PPM's actual colours: the viewer's
"non-black" counter uses a `>8` threshold, so a uniform `#101010` frame reports as fully non-blank.

## Progress (2026-07-24)

DONE (uncommitted, builds clean):

- **Guest ICD — draw segmentation.** `struct infinigpu_cmd_buffer` gained `seg_open` + `seg_state`
  (`infinigpu_private.h`, after `cur_pass_draw_start`). `infinigpu_cmd_buffer.c` gained three helpers —
  `infinigpu_capture_state` (the old inline `CmdEndRendering` snapshot, extracted),
  `infinigpu_state_differs` (compares pipeline, every vertex binding buffer/offset/stride, index buffer,
  descriptor set, push constants, EDS1 dynamic state — deliberately NOT the colour attachment/render area,
  which are per-pass), and `infinigpu_close_segment` (appends `seg_state` + its draw range to `passes[]`,
  fail-closed on overflow). `infinigpu_record_draw` now closes the open segment when the live state differs,
  opens a new one capturing state at the segment's FIRST draw, and consumes `has_clear` into that first
  segment. `CmdEndRendering` closes the open segment and emits a draw-less entry when the pass only cleared.
  `reset_state` clears `seg_open`. Builds via `guest/icd/stage-icd.sh` (staged to `target/icd/`).
- **Wire — `vk_op::FORWARDED_CMDLIST_LOAD = 4`** added in `crates/infinigpu-abi/src/wire.rs` (same payload as
  `FORWARDED_CMDLIST`, load-op instead of clear). No struct-size change.

ALSO DONE (stage 1 is now complete end-to-end and deployed live on VM `4f5498a8`):

- **Wire C mirror + emit.** `INFINIGPU_VK_OP_FORWARDED_CMDLIST_LOAD` + the inline
  `infinigpu_forwarded_set_load_op()` in `guest/icd/infinigpu_forwarded.h`; `infinigpu_sync.c` applies it
  whenever `!cmd->has_clear`, which covers both the later segments of a pass and any pass the app opened
  with `LOAD_OP_LOAD` (previously flattened to a clear, discarding earlier draws).
- **Host.** `submit_vulkan` accepts the op and disables zero-copy for it (that DMAs straight into guest RAM,
  leaving no host image to seed). SUPERSEDED: the first cut cleared to transparent and CPU-composited the
  result over the target with Porter-Duff *over*, using the rendered ALPHA as the coverage mask — but the
  guest's scanout is effectively X8, every rendered pixel came back `alpha=0`, so every pixel was skipped and
  the target stayed black. Alpha is not a valid coverage mask here. Replaced by a **real
  `VK_ATTACHMENT_LOAD_OP_LOAD`**: the device reads the target's current pixels and passes them as a `preload`,
  the host copies them into the color image before the pass (`record_forwarded_frame`), the pass is built with
  `load_op(LOAD)` + `initial_layout(TRANSFER_DST_OPTIMAL)` (`build_render_pass(.., load)`), and the writeback
  is a plain full `dma.write` for both the LOAD and non-LOAD cases. `composite_over` is gone.

MEASURED live after deploying all of it: the top-bar pass now forwards as **`draws=1` segments** (was
`draws=11` sharing one state), per-segment `raster_flags` genuinely differ (`0x4` vs `0x41c20e1c`), the ASCII
shader-source garbage in the forwarded vertex data is **gone**, and `bg=[0,0,0,0]` confirms the LOAD op is
emitted. **But the desktop is still black** — the top-bar buffer reads `(0,0,0,255)` and the 1920×1080
composite reads `(0,0,0)`. So per-draw *geometry/raster* state is now correct, yet the draws still do not
produce pixels. Open leads, in order:

1. Textured segments (`vstride=24 ntex=1`) still forward an **all-zero UV attribute**. Per the gather
   (`infinigpu_sync.c:503-545`) that means the UV attribute's binding has no buffer/map, `bstride == 0`, or
   `first_byte + asize > bb->total_size` so the per-vertex clamp zero-fills it. Next step: an ICD-side
   `IGPU_TRACE` dumping the pipeline's attribute table (location/binding/offset/format) next to each
   binding's buffer pointer/offset/stride/`total_size`.
2. Even **untextured solid-colour** segments (`vstride=16`, vertex colour `13 13 13 ff` = `#131313`, the bar
   background) do not land, so something beyond UVs kills the draw. Vertex positions are large world coords
   (`-51.59, 25.76, -50.37`) that need the MVP from a UBO — and `seg_state` stores `bound_desc_set` as a
   **pointer**. If zink mutates a descriptor set's *contents* between draws instead of binding a distinct
   set, every segment still resolves to the final contents. Capture the resolved UBO bytes + textures at
   draw time rather than the set pointer.
3. Geometry transformed off-screen by a wrong/stale MVP (follows from 2).

REMAINING for stage 1 (superseded — kept for history):

1. Mirror the new op constant in the guest C header (`guest/icd/infinigpu_forwarded.h`) — regenerate with
   `scripts/gen-abi-header.sh` if that's what owns it.
2. **ICD:** emit `FORWARDED_CMDLIST_LOAD` for every segment of a pass except the first (the encoder that
   builds the workload currently always writes `FORWARDED_CMDLIST`). The "is this the first segment of the
   pass" bit can ride on the segment snapshot (e.g. reuse `has_clear`, which is already true only for the
   first).
3. **Host:** accept the new op in `submit_vulkan` (`crates/infinigpu-device/src/lib.rs`) alongside
   `FORWARDED_CMDLIST`, `dma.read` the target's current `w*h*bpp` bytes, and pass them to a new
   `infinigpu-replay` entry point that uploads them into the colour image and uses `LOAD_OP_LOAD` instead of
   clearing to `bg`. Everything else (SPIR-V compile + pipeline cache, descriptors, DMA writeback) unchanged.
4. Rebuild + deploy (`stage-icd.sh` → `iby gpu build` → guest re-install of the `.so` + `sync`, then a VM
   power-cycle so the new device-server binary is used) and validate per the section above.

## Cleanup owed

The device crate currently carries uncommitted diagnostics that must be removed before any commit:
`[DIAG-A]` (per-composite sampled-texture mode/res_id/addr/nonblank) and `[DIAG-RT]` / `[DIAG-DUMP]`
(offscreen render targets + full decoded draw) in `submit_vulkan`, and `[DIAG read_addr=…]` in
`present_scanout_damaged`. In the guest, `/etc/environment.d/92-infinigpu-debug.conf` (`INFINIGPU_DEBUG=1`)
and `90-infinigpu-swcursor.conf` (`MUTTER_DEBUG_DISABLE_HW_CURSOR=1`, a workaround for a separate
cursor-plane `drmModeAtomicCommit` EINVAL that intermittently freezes present).
