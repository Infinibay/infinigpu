# Desktop Acceleration Roadmap — remaining work

**Goal:** everything drawn to the screen inside a GPU‑VM is accelerated on the host A5000 via
the guest zink→infinigpu stack (NOT passthrough), shared across many VMs. This file tracks
*everything still missing* to get there, ordered by leverage, and is worked **one item at a time**.

Last updated: 2026‑07‑22 (session `013bXZVtMfRFoVnvKj13cBGU`).

---

## Where we are (what already works)

Render path for real GL/GLES apps is **solved** and validated on the A5000 (guest `glReadPixels`
+ host `nvidia-smi` + forwarded draws to `infinigpu-device`):

| Commit | Unblocked |
|---|---|
| `a94cb11` | Multiple UBOs per draw (ABI 0.14) |
| `3720d3e` | **Multi‑binding vertex gather** — real multi‑attribute shaders (pos+normal+uv…) render |
| `3533dcb` | **`independentBlend`** — GL 1.5→2.1 + **GLES 2.0** configs (was the whole‑desktop‑on‑CPU cause) |
| `2f661a9` | **`VK_EXT_depth_clip_enable`** — removes the per‑context mis‑render warning |
| `6cae301` | **Wayland WSI platform + `VK_KHR_wayland_surface`** — windowed apps now *render* on the A5000 |

Proven: GLES2 and desktop‑GL (2.1; GLSL up to 4.60 with `MESA_GL_VERSION_OVERRIDE`) shader
triangles/quads, interleaved **and** separate‑VBO attributes, indexed + non‑indexed, render
pixel‑perfect on the A5000 through zink→infinigpu.

## The wall (what's missing)

**Render is on the GPU; on‑screen DELIVERY is not.** A windowed Wayland app renders frame 1 on
the A5000 then **deadlocks** on a software `wl_shm` present (single‑buffered, ~0.08 fps). The native
dmabuf swapchain is gated by EGL's `dri2_setup_device`. The compositor (gnome‑shell) itself runs on
llvmpipe. Details per item below.

Legend — **Effort**: S/M/L/XL. **Risk**: low/med/high. **Status**: ☐ todo / ◐ in‑progress / ☑ done.

---

## 1. Get the guest's real Mesa 26.0.3 source  ☑ DONE  (Effort S, Risk low)  ← PREREQUISITE
Cloned mesa‑26.0.3 (exact guest tag) at `~/.cache/infinigpu/mesa-2603` (read‑only reference).


We can only read Mesa **25.0.7** on the host (`~/.cache/infinigpu/mesa`), but the guest runs
**Mesa 26.0.3‑1ubuntu1** (Ubuntu *plucky*). The EGL‑Wayland / kopper / WSI code paths differ enough
that the 25.0.7 tree gives contradictions when reasoning about item 2. Fetch the exact source.

- **Steps:** clone Mesa at the matching tag/branch, or `apt-get source` the plucky `mesa` package,
  into `~/.cache/infinigpu/mesa-2603` (read‑only reference — do NOT build against it).
- **Verify:** the file:line for `dri2_setup_device`, `dri2_initialize_wayland*`, and the kopper
  swrast‑vs‑native decision match the guest runtime behavior observed via strace/WAYLAND_DEBUG.
- **Files:** none in‑repo (reference checkout only).

## 2. Windowed native dmabuf present — crack the zink/kopper/EGL shm fallback  ◐  (Effort L, Risk med)  ← CRITICAL

**REFRAMED by item 5:** the native Vulkan Wayland present path WORKS end‑to‑end on the A5000 via
dmabuf (`vkcube --wsi wayland` presents 180 frames, dmabuf buffers, proper releases, clean exit) —
so our WSI, guest DRM PRIME export, and dmabuf handling are all correct. The es2gears deadlock is
therefore **purely in the zink→kopper→EGL layer**, which chooses the software `wl_shm` present
instead of creating a native Vulkan swapchain on the Wayland surface. Narrowed target: why kopper
does not take the native path on the EGL Wayland platform (use the `mesa-2603` source now).

Windowed GL apps render on the A5000 but present via software `wl_shm` (single‑buffered → deadlock).
EGL logs `DRI2: failed to setup EGLDevice`; `dri2_initialize_wayland_drm` fails at `dri2_setup_device`
(egl_dri2.c) → falls back to `dri2_initialize_wayland_swrast` (shm). The native Vulkan swapchain is
never created for the GL/zink path.

**Investigation (26.0.3 source `mesa-2603` + guest runtime) — everything checks out yet it still
fails, so the last step needs instrumented libEGL:**
- `dri2_dpy->kopper` IS set true for zink (`dri2_detect_swrast_kopper`: driver_name=="zink"), so it
  *wants* the native path — but `dri2_setup_device` returning false forces the swrast fallback.
- `dri2_setup_device` → `loader_is_device_render_capable(card0)` returns TRUE (our device has a render
  node) → `_eglFindDevice(card0)` must match an entry in `_eglGlobal.DeviceList`.
- Verified at runtime: `drmGetDevice2(card0)` = PCI `0000:00:05.0`, render node present;
  `drmGetDevices2()` (what `_eglDeviceRefreshList` uses) returns our device with correct PCI +
  primary=card0 + render=renderD128; EGL enumerates it (`eglQueryDevicesEXT` → 2 devices, ours with
  `render_node=/dev/dri/renderD128`). `eglInitialize` calls `_eglDeviceRefreshList()` first, and
  `_eglAddDRMDevice` has no rejection filter. So `_eglFindDevice` *should* return our device.
- The contradiction (all preconditions pass, but `dri2_setup_device` still fails) can only be resolved
  by instrumenting the stripped guest libEGL — ltrace is absent and the functions are static.
- **NEXT:** build a debug libEGL from `mesa-2603` with a print in `dri2_setup_device`/`_eglFindDevice`
  (or a minimal EGL‑Wayland reproducer that pre‑calls `eglQueryDevicesEXT` to test a device‑list race);
  OR sidestep via item 6 (compositor on the same GPU may make same‑GPU client present just work).
- NOTE the client opens `/dev/dri/card0` (primary, following gnome‑shell's advertised device), never
  renderD128 — consistent with `loader_is_device_render_capable(card0)`==true using card0 directly.

- **Hypotheses to test (with item 1's source):** (a) `loader_is_device_render_capable(card0)` /
  `dri_query_compatible_render_only_device_fd` behavior for our primary node; (b) whether the client
  must use renderD128; (c) whether gnome‑shell‑on‑llvmpipe's `dmabuf_feedback` `main_device`
  advertisement blocks the client's HW device match; (d) whether kopper even attempts
  `vkCreateWaylandSurfaceKHR` now that it's advertised (add an IGPU_TRACE / breakpoint).
- **Verify (success):** `WAYLAND_DEBUG` shows `zwp_linux_buffer_params` (dmabuf), NOT
  `wl_shm_pool.create_buffer`; interactive fps; draws keep climbing.
- **Files:** `guest/icd/infinigpu_wsi.c`, `guest/icd/infinigpu_memory.c`, possibly
  `guest/linux/infinigpu.c` (render‑node/PRIME) and env/loader knobs.

## 3. Runtime‑verify guest DRM PRIME export  ☑ DONE  (Effort S, Risk low)
Validated indirectly + strongly by item 5: `vkcube --wsi wayland` creates dmabuf swapchain buffers
(`zwp_linux_buffer_params`), the compositor imports them and sends `wl_buffer.release` (174×) — so
`vkGetMemoryFdKHR`→PRIME‑export of the dumb BO returns a usable, importable, coherent fd. (A direct
mmap round‑trip test can still be added if a regression is suspected.)


`vkGetMemoryFdKHR` → `DRM_IOCTL_PRIME_HANDLE_TO_FD` on a `MODE_CREATE_DUMB` handle is *asserted* to
work (`DRM_GEM_DMA_DRIVER_OPS` carries PRIME export) but never smoke‑tested. The whole native‑present
path (item 2) depends on it returning a usable, host‑mappable, coherent fd.

- **Steps:** minimal in‑guest test — allocate a device‑local image, `vkGetMemoryFdKHR`, `mmap` the
  fd, cross‑check the bytes the host wrote (reuse the forward‑to‑image blit that `glReadPixels`
  already proves coherent).
- **Files:** `guest/icd/infinigpu_kmd.c`, `guest/icd/infinigpu_memory.c`, `guest/linux/infinigpu.c`.

## 4. Harden the native present round‑trip  ☐  (Effort M, Risk med)  ← after 2

Once native present is selected, make it robust: verify `wsi_wl_use_explicit_sync` degrades to
implicit `wl_buffer.release` sync given `infinigpu_sync.c`'s syncobj support and the compositor's
`wp_linux_drm_syncobj` advertisement; verify `same_gpu` (client+compositor on the one infinigpu
device) so no cross‑GPU blit is attempted; confirm mutter accepts the INVALID‑modifier LINEAR
`wl_buffer` (else emit explicit modifier‑0 → pulls in item 8).

- **Files:** `guest/icd/infinigpu_sync.c`, `guest/icd/infinigpu_wsi.c`.

## 5. Vulkan‑native windowed apps (games) — `vkcube --wsi wayland`  ☑ DONE  (Effort S, Risk low)

**WORKS.** `vkcube --wsi wayland` creates a native Wayland Vulkan surface + swapchain, presents 180
frames via **dmabuf** (0 shm), buffers cycle with releases + presentation feedback, clean exit — all
on the A5000 through our ICD. This is the DXVK/VKD3D games path (windowed); fullscreen already works
via `VK_KHR_display`. Confirms `6cae301` and the whole native present pipeline.

## 6. mutter/gnome‑shell compositing on the A5000  ☐  (Effort XL, Risk high)  ← ULTIMATE GOAL

The whole desktop on the GPU: mutter renders the composited framebuffer on zink→infinigpu and
page‑flips to KMS scanout (the already‑proven single‑consumer delivery the host encoder reads). GBM
EGL already loads zink→infinigpu. Sub‑blockers: (a) mutter's GBM/KMS *scanout* surface (not
surfaceless) on zink; (b) importing client dmabufs on the GPU is blocked by item 7 (`driverID`);
(c) it needs GLES3 (item 9?) — TBD. **Test SAFELY first** (`gnome-shell --headless
--virtual-monitor`, or `--nested`) before touching the live session (risk: black console).

- **Files:** none in‑repo initially (config/experiment); then likely `infinigpu_physical_device.c`.

## 7. Unblock zink INVALID‑modifier dmabuf import (`driverID`)  ☐  (Effort S–XL, Risk med)

zink refuses INVALID‑modifier dmabuf **import** unless `driverID ∈ {LLVMPIPE,TURNIP,NVK}`
(`can_do_invalid_linear_modifier`); we report `driverID=(VkDriverId)0`. Needed for a GPU‑accelerated
mutter (item 6) to import client windows. **Quick experiment:** spoof `VK_DRIVER_ID_MESA_LLVMPIPE`
(hacky — may drag in llvmpipe assumptions). **Proper fix:** item 8.

- **Files:** `guest/icd/infinigpu_physical_device.c` (`.driverID` at ~:312).

## 8. Implement `VK_EXT_image_drm_format_modifier`  ☐  (Effort XL, Risk high)

The clean way to do explicit‑modifier (LINEAR) dmabuf export/import — needed if the no‑modifier
scanout path (item 2) proves insufficient, and for a correct mutter import (item 7). Requires:
`GetPhysicalDeviceFormatProperties2` → `VkDrmFormatModifierPropertiesListEXT`;
`GetPhysicalDeviceImageFormatProperties2` honoring `VkPhysicalDeviceImageDrmFormatModifierInfoEXT`;
`VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT` + `VkImageDrmFormatModifier{List,Explicit}CreateInfoEXT` in
`CreateImage`; `vkGetImageDrmFormatModifierPropertiesEXT`; set `wsi_device.supports_modifiers`.

- **Files:** `guest/icd/infinigpu_physical_device.c`, `guest/icd/infinigpu_image.c`,
  possibly the host replay for modifier‑tiled images.

## 9. Broaden render: GL 2.1→3.0 / GLES 2.0→3.0  ☐  (Effort L, Risk med)

Format‑property expansion so zink advertises GL 3.0 / GLES 3.0 (modern GNOME/apps may require it).
Mesa's `ver_3_0` gate needs: `ARB_texture_float`, `ARB_texture_rg`, `ARB_depth_buffer_float`,
`ARB_texture_compression_rgtc`, `EXT_packed_float`, `EXT_texture_shared_exponent`,
`EXT_texture_integer`, `EXT_texture_array`, `EXT_framebuffer_sRGB`, `EXT_transform_feedback`,
`NV_conditional_render` + limits `MaxColorAttachments ≥ 4`, `MaxSamples ≥ 4`. Most come from
expanding `GetPhysicalDeviceFormatProperties2` (the "expand format‑props incl fp16" work).

- **Files:** `guest/icd/infinigpu_physical_device.c`.

## 10. Forward per‑pipeline BLEND state  ☑  (Effort M, Risk low) — DONE

`independentBlend` is advertised (item done) but `raster_flags` used to carry a single blend‑enable
bit, so the host hardcoded src‑alpha‑over. Any app using a different equation/factors (additive,
premultiplied, min/max, separate RGB vs alpha) got the wrong composite.

**Done (ABI 0.15, no tail‑size change):** the six colour‑blend params (srcColor/dstColor/colorOp +
srcAlpha/dstAlpha/alphaOp) now ride in the previously‑reserved bits 4–30 of `raster_flags` as
`VkBlendFactor`/`VkBlendOp` values stored directly (mirroring how the cull field carries
`VkCullModeFlagBits`). A `BLEND_CUSTOM` marker (bit 30) distinguishes "full equation packed" from the
legacy "blend on, default equation" — so an older host, or a pipeline whose op is an advanced/
unrepresentable `_EXT` op, safely keeps the src‑alpha‑over default. The guest guards on basic ops
(`≤ VK_BLEND_OP_MAX`) + 5‑bit factors before packing. The host `build_pipeline` unpacks with
range‑checked fallbacks. Also fixed a latent bug: the EDS1 resolver (`infinigpu_resolve_forwarded_state`)
rebuilt `raster_flags` from scratch when cull/front‑face were dynamic, which would have wiped the packed
equation — it now mutates only the cull/front bits in place. Attachment 0 only (single colour target);
true per‑attachment `independentBlend` is deferred (needs MRT on the wire).

- **Files:** `crates/infinigpu-abi/src/wire.rs` (`raster_flags` module + struct doc),
  `guest/icd/infinigpu_forwarded.h` (macro mirror), `guest/icd/infinigpu_pipeline.c` (capture),
  `guest/icd/infinigpu_forwarded.c` (resolver preserve‑bits fix), `crates/infinigpu-replay/src/lib.rs`
  (`map_blend_factor`/`map_blend_op` + `build_pipeline` unpack).
- **Tests:** `infinigpu-abi` pack/unpack round‑trip; `infinigpu-guest-conformance`
  `dynamic_cull_preserves_packed_blend_equation` (drives the real C resolver). **Runtime‑validated on
  the A5000:** `forwarded_custom_blend_equation_additive` (src ONE + dst ONE renders magenta = red+blue
  sum, which the old hardcoded src‑alpha‑over could never produce).

## 11. Forward depth‑clip / border‑color / line‑rasterization state  ◐  (Effort M, Risk low) — 2 of 3 DONE

Three features are advertised to unblock zink but their STATE wasn't forwarded (defaults applied):
`depthClipEnable` (clip‑vs‑clamp), `customBorderColor`, line‑rasterization mode.

**Done — depth clamp/clip (ABI 0.15):** the guest captures `depthClampEnable` (and an explicit
`VkPipelineRasterizationDepthClipStateCreateInfoEXT` that disables clip) into `raster_flags` bit 31
(`DEPTH_CLAMP`, disjoint from the blend field). The host sets `depthClampEnable`, which in core Vulkan
also disables depth clipping — geometry past near/far is kept & clamped (skyboxes, shadow/decal
volumes) instead of dropped. Uses only the core `depthClamp` feature (already enabled), no EXT.

**Done — clamp‑to‑border + border colour (ABI 0.15):** `sampler_flags` gained a `CLAMP_TO_BORDER` bit
+ a 2‑bit border‑colour preset (bits 3–4) for the three standard `VkBorderColor` FLOAT presets
(transparent/opaque black, opaque white). `CLAMP_TO_BORDER` used to silently degrade to
clamp‑to‑edge, bleeding the edge texel across the margin (visible in shadow maps / decal atlases). The
guest `CreateSampler` maps the app's border colour to a preset (custom float/int borders → opaque
black, the safe neutral); the host applies the real address mode + border colour at both sampler sites
and folds them into the texture‑cache key. No `TextureDescWire` size change. Custom (non‑preset) border
colours via `VK_EXT_custom_border_color` are deferred (needs the colour on the wire — a texdesc growth).

**Deferred — line rasterization:** the device feature is enabled but forwarding the mode needs
`VkPipelineRasterizationLineStateCreateInfoEXT` on the pipeline **and** a line‑topology draw; desktop
compositors / zink's fill path don't use smooth/Bresenham lines, so this is the lowest‑value slice and
is left for a dedicated pass if a real app needs it.

- **Files:** `crates/infinigpu-abi/src/wire.rs` (`raster_flags::DEPTH_CLAMP`, `sampler_flags` border),
  `guest/icd/infinigpu_forwarded.h` (mirrors), `guest/icd/infinigpu_pipeline.c` (depth‑clamp capture),
  `guest/icd/infinigpu_descriptor.c` (border capture), `guest/icd/infinigpu_sync.c` (pack),
  `crates/infinigpu-device/src/lib.rs` (decode → `OwnedTexture`/`SamplerCfg`),
  `crates/infinigpu-replay/src/lib.rs` (`map_sampler_address`, `build_pipeline` depth‑clamp, cache key).
- **Tests:** `infinigpu-abi` sampler‑border round‑trip. **Runtime‑validated on the A5000:**
  `forwarded_depth_clamp_keeps_geometry_past_far_plane` (a triangle at clip‑z=2 is clipped away with
  clamp off, rasterizes green with clamp on) and `forwarded_clamp_to_border_returns_border_colour`
  (UV outside `[0,1]` returns the white border under clamp‑to‑border, the red edge texel otherwise).

## 12. Build/deploy reproducibility for the Wayland WSI  ☑  (Effort S, Risk low) — DONE

`build.sh` auto‑detected a local extracted‑deb wayland prefix but a clean machine still needed the
manual `apt-get download` + `dpkg-deb -x` + `.pc` prefix‑rewrite dance, or it silently built a
headless ICD (windowed present → swrast/wl_shm).

**Done:** `guest/icd/provision-wayland-deps.sh` automates that whole recipe — un‑privileged
(`apt-get download` + `dpkg-deb -x` into `~/.cache/infinigpu/…`, `.pc` prefix rewrite), idempotent
(no‑ops when the system `-dev` packages resolve or the prefix is already populated), and covers both
the Wayland deps (libwayland‑dev/bin + the runtime `.so.N` + wayland‑protocols + libffi‑dev) and the
libdrm prefix. `build.sh` calls it best‑effort before its pkg‑config gate (opt out with
`INFINIGPU_NO_PROVISION=1`); if it can't run (no apt‑get / no network / a sandbox) the existing
headless‑build‑with‑warning fallback still fires. So `stage-icd.sh` → `iby gpu build` on a clean host
now produces the Wayland‑enabled ICD with zero manual steps. The ICD is a **host** artifact bundled by
`deploy/build-into.sh` (not built inside the Docker builder), so provisioning belongs at the host
build, not in `Dockerfile.builder`.

- **Files:** `guest/icd/provision-wayland-deps.sh` (new), `guest/icd/build.sh` (best‑effort call).

## 13. End‑to‑end runtime validation  ◐  (Effort M, Risk low)  ← last

Once delivery works: validate the full desktop under multi‑VM load — a real app windowed +
accelerated + streamed to the web console, and (goal) the whole gnome desktop composited on the
A5000. Capture fps and confirm zero‑copy where claimed.

**Partial (render‑path features, no VM needed):** the host replay runs directly on this host's A5000,
so the new pipeline/sampler state from items 10–11 is runtime‑validated on real silicon via the
`#[ignore]` GPU tests (`cargo test -p infinigpu-replay --release -- --ignored --test-threads=1`):
custom additive blend → magenta sum, depth‑clamp keeps past‑far geometry, clamp‑to‑border returns the
border colour — each discriminating against the pre‑change default. **Remaining (needs a live GPU VM +
the delivery wall, item 2):** the full windowed‑app‑streamed‑to‑console and composited‑desktop runs.

---

### Suggested execution order
1 → 2 → 3 → 5 (quick win) → 4 → 7 (quick experiment) → 6 → 9 → 8 → 10 → 11 → 12 → 13.
Items 9/10/11 are independent of the delivery wall and can be done anytime as lower‑risk fill‑in.
