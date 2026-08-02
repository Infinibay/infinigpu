# Desktop Acceleration Roadmap — remaining work

**Goal:** everything drawn to the screen inside a GPU‑VM is accelerated on the host A5000 via
the guest zink→infinigpu stack (NOT passthrough), shared across many VMs. This file tracks
*everything still missing* to get there, ordered by leverage, and is worked **one item at a time**.

Last updated: 2026‑08‑01 (evidence reconciliation; historical investigation below is retained).

---

## Authoritative current baseline — do not infer across layers

This section supersedes contradictory DONE/in-progress wording in the dated investigation log below. The code-quality denominator is **116/122 closed**, with exactly these six findings still open: **A001, A008, A050, A111, A112 and A113**. Their current classifications are:

| Finding | Status now | Closure condition |
|---|---|---|
| A001 | **FAIL** | Complete the coordinated fixed-capacity/wire work recorded in the audit. |
| A008 | **FAIL** | Complete and execute the host-device work recorded in the audit. |
| A050 | **FAIL** | Complete replay process isolation/lifecycle work. |
| A111 | **FAIL** | Complete the outstanding pixel/encode work. |
| A112 | **FAIL** | Firefox must show a correct visible window with hardware WebRender; context creation alone does not close it. |
| A113 | **FAIL** | Supply a complete glyph/damage graphical-oracle result. |

**INFRA is not a seventh open finding.** It means this evidence pass lacked the guest VM, permissions, toolkit or complete hardware bundle needed to decide a layer. Details and exact commands are in `CODE-QUALITY-AUDIT.md`.

### Executed evidence snapshot

* `python3 scripts/capability_gate/verify_repository.py` executes the capability-gate suite with bytecode generation disabled and writes normalized, reviewable evidence to `scripts/capability_gate/verification.json`. The recorded run contains **22/22 PASS**, a zero `__pycache__` directory count and `git diff --check` exit 0. This proves only the seven-probe gate behavior, including classification of the original `EGL_BAD_MATCH` after passing GLES2/GLES3 controls, rejection of software renderers and fail-closed artifact handling. Two source-contract regressions require the guest robustness advertisement to remain aligned with replay's required/enabled robustness features and both guest/wire ABI minors to remain **0.36**; these are structural contract checks, not target runtime proof.
* `guest/diagnostics/egl_device_probe.c` compiled with `-Wall -Wextra -Werror`. On the development host, its GLES2 control, GLES3 control and Firefox-style GLES3 robust-EXT request each created a context deterministically. The final target verdict is nevertheless **INFRA**: `/dev/dri/card0` returned EACCES and the renderer was native NVIDIA rather than Zink/infinigpu.
* The source associated with the original `EGL_BAD_MATCH` is the generic capability boundary `guest/icd/infinigpu_physical_device.c::infinigpu_get_features`. It contains no Firefox/toolkit/vendor special case, advertises no new unsupported capability, and changes no wire structure; ABI remains **0.36** (ICD compatibility floor remains 0.32). However, the historical capability change is **not functionally demonstrated as the fix** on Zink→infinigpu. There is currently no runnable target guest in this lab, and the sole stopped libvirt domain has no infinigpu/vfio-user device. Robust-context creation, hardware-Zink renderer identity, DRM-device match and clear/readback on infinigpu therefore all remain unverified. This is **INFRA**, not PASS, and A112 remains open.
* Headless WSI and KMS/native-buffer observations are not substituted for EGL evidence. A pbuffer result likewise does not prove Wayland presentation or scanout.

### Desktop capability matrix

A desktop row receives PASS only when the **same evidence run** supplies all four columns: renderer identity, DRM/native-buffer path, real GPU activity, and a graphical oracle. Package presence, a renderer string, process survival, WSI alone, or KMS alone is insufficient.

| Layer / client | Renderer identity | DRM/native-buffer evidence | Real GPU activity | Graphical oracle | Current verdict |
|---|---|---|---|---|---|
| Headless Vulkan WSI regression | infinigpu ICD | headless/synthetic only | replay GPU tests pass separately | acquire/present assertions | **PASS only for headless WSI** |
| Host EGL robust pbuffer control | native NVIDIA; non-Zink rejected | card0 EACCES | not infinigpu | distinctive clear/readback passes | **INFRA for infinigpu** |
| Guest EGL robust pbuffer | not collected | not collected | not collected | not run | **INFRA** |
| GTK4 Wayland desktop | historical partial identity | no single closed bundle | no paired measurement | known visual defects | **FAIL / not demonstrated** |
| Qt6 Wayland desktop | no run | no run | no run | no frame oracle | **INFRA; not demonstrated** |
| Firefox + hardware WebRender | prerequisite observed historically | compositor consumption is not proof | historical activity is not pixel correctness | hardware window remains invisible | **FAIL; A112 remains open** |

### Evidence provenance

The repositories are intentionally recorded separately. On re-inspection, the nested `/home/andres/lxd/repos/infinigpu` checkout was on `main`, 103 commits ahead of `origin/main`, with **ten tracked modifications** and these untracked paths: `scripts/a5000-gate/`, `scripts/a5000_gate/`, `scripts/capability-gate/`, `scripts/capability_gate/` and `scripts/kms_oracle.py`. The outer `/home/andres/lxd/repos` checkout separately had `docker-compose.yml` modified and `.infinidev/` untracked. Neither dirty-tree state is represented as a committed fix, and an outer diagnostic change cannot establish that the nested GPU implementation changed.

---

## Where we are (historical evidence; apply the baseline above)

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

**⚠️ CORRECTION (2026‑07‑24 later): item 6 is NOT done — the "desktop on GPU" claim below was retracted.**
The queue_family_foreign fix (item 6/7) is real and necessary — it makes gbm allocate GPU (zink) buffers
instead of falling back to dumb buffers. But that exposed the ACTUAL scanout blocker: with a zink buffer,
gnome‑shell's `drmModeAddFB` on card0 fails with `Invalid argument` — our infinigpu KMS driver rejects
the zink scanout buffer, so the compositor never flips a framebuffer → **black screen, no scanout**. On
llvmpipe (dumb buffers) `drmModeAddFB` succeeds, which is why the desktop is only ever visible on llvmpipe.
The earlier "live‑validated" evidence was collected while the host **device server had already died**
(its log had no render activity), so the guest‑side signals (`Created gbm renderer`, `GL_RENDERER`
string, gnome‑shell alive) did NOT prove on‑screen GPU rendering. See item 6 for the real remaining work.

**Also windowed *client* present (item 2).** A windowed Wayland app renders frame 1 on the
A5000 then **deadlocks** on a software `wl_shm` present (single‑buffered, ~0.08 fps). **Root cause found
(item 2):** the swrast fallback was caused by the **compositor** advertising only `zwp_linux_dmabuf`
**v3** (no v4 feedback) and no `wl_drm`, so the EGL/zink client can't learn a render device
(`fd_render_gpu` stays −1) and `dri2_setup_device` fails. The device match itself is fine (proven by
`guest/diagnostics/egl_device_probe.c`), and the ICD/WSI is fine (`vkcube` presents via dmabuf). The fix
was getting the **compositor** onto zink→infinigpu (item 6, now DONE) — so it should now advertise the
render device; verify the client‑present path (item 2) next. Details per item below.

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

## 2. Windowed native dmabuf present — ROOT CAUSE FOUND: it's the COMPOSITOR, not the client  ◐  (Effort L, Risk med)  ← now depends on item 6

**BREAKTHROUGH (session `013bXZVtMfRFoVnvKj13cBGU`, live GPU VM):** the windowed‑GL swrast fallback is
**not** a client/ICD bug and **not** the EGL device‑list match the earlier investigation suspected —
it is the **compositor advertising no usable render device**. Chain, proven end‑to‑end:

1. **Disproved the device‑match hypothesis.** `guest/diagnostics/egl_device_probe.c` replays
   `dri2_setup_device`'s exact libdrm decisions (`loader_is_device_render_capable` +
   `_eglFindDevice`'s `drmDevicesEqual` loop). Run in the guest against card0 **and** renderD128:
   both report `bustype=PCI 0000:00:05.0`, `available_nodes=0x5` (primary+render),
   **`drmDevicesEqual = 1 → MATCH`** → `dri2_setup_device` *would* return TRUE. So the device match is
   fine — the roadmap's whole "instrument libEGL to see why `_eglFindDevice` fails" plan was chasing a
   non‑bug.
2. **The real trigger (mesa‑2603 `platform_wayland.c`).** `dri2_initialize_wayland_drm_extensions`
   only learns the render device from **dma‑buf feedback**, gated on `zwp_linux_dmabuf` **version ≥ 4**;
   otherwise it needs **`wl_drm`**. Runtime `WAYLAND_DEBUG` shows our compositor advertises
   `zwp_linux_dmabuf_v1` **version 3** and **no `wl_drm`** global. So `fd_render_gpu` is never set
   (stays −1), and `dri2_setup_device(disp, false)` fails on fd −1 → **swrast/wl_shm fallback → the
   single‑buffered deadlock**. `loader_get_user_preferred_fd` can't rescue it either — with input
   `fd_render_gpu == −1`, `drm_get_id_path_tag_for_fd(−1)` is NULL → `err`, so even `DRI_PRIME` is a
   dead end. **There is no client‑side workaround.**
3. **Why `vkcube --wsi wayland` works but zink/EGL doesn't (item 5 vs 2).** Vulkan WSI (our ICD) picks
   the infinigpu device **itself** and hands the compositor a dma‑buf to import (v3 import is fine).
   EGL/zink instead **depends on the compositor to advertise the render device** — which a
   software/limited compositor does not do.

**So the delivery wall for windowed GL is the compositor.** The fix is **item 6**: put mutter's own
GL renderer on zink→infinigpu so it advertises the hardware render device (dma‑buf feedback v4 / or
`wl_drm`) to clients. NOTE also that `/etc/profile.d/90-infinigpu-zink.sh` is currently **`.off`**
(disabled), so the whole desktop runs GL on llvmpipe today; re‑enabling zink for the compositor is the
crux of item 6 and must be tested SAFELY (headless / nested — risk: black console).

- **Verify (success, unchanged):** `WAYLAND_DEBUG` shows `zwp_linux_buffer_params` (dmabuf), NOT
  `wl_shm_pool.create_buffer`; the compositor advertises `zwp_linux_dmabuf_v1` **v4** with a
  `main_device` = infinigpu; interactive fps.
- **Diagnostic tool:** `guest/diagnostics/egl_device_probe.c` (build on host vs the extracted libdrm
  prefix, run in guest) — re‑confirms the device match in seconds without a Mesa rebuild.
- **Files:** now primarily item 6 (compositor renderer); the ICD/WSI (`infinigpu_wsi.c`) is NOT at
  fault (item 5 proves it).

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

## 6. mutter/gnome‑shell compositing on the A5000  ◐  (Effort XL, Risk high)  ← ULTIMATE GOAL — blocker chain; #4 root‑caused to the 1 MiB payload cap → fix = zero‑copy blob textures

> **BLOCKER CHAIN (2026‑07‑24) — three gates CLEARED, now stuck on a HOST‑REPLAY GPU FAULT.** Getting the
> real compositor onto the GPU is not one fix but a series; progress so far, each live‑validated on the A5000:
> 1. ✅ gbm allocates GPU buffers — `VK_EXT_queue_family_foreign` (`4f4d2f7`).
> 2. ✅ zink scanout buffer scans out — `VK_EXT_image_drm_format_modifier` (`4fcf8db`): `drmModeAddFB` on a
>    zink gbm buffer went from 102 failures/boot to 0; gbm_bo_get_fd/handle now valid (isolated + live).
> 3. ✅ command buffer holds a real frame — caps raised (`4878355`): COPIES 4→4096 etc.; `vkEndCommandBuffer
>    VK_ERROR_OUT_OF_HOST_MEMORY` (the "> 100 copy boxes" overflow) went to 0.
> 4. ❌ **DEVICE_LOST — ROOT CAUSE CONFIRMED (2026‑07‑23): the 1 MiB forwarded‑payload cap, NOT a GPU fault.**
>    With 1–3 fixed the compositor actually forwards render work (device server logged one real
>    `3D: replaying Vulkan workload op=3 1600x900 → scanout` — a light login frame), but the next
>    texture‑laden submit returns **`VK_ERROR_DEVICE_LOST`** from vkQueueSubmit; the VkDevice is then lost so
>    every following submit fails, zink SIGSEGVs in libgallium (doesn't handle DEVICE_LOST) and gnome‑shell
>    crash‑loops. The A5000 is **NOT** faulted: host `kern.log` shows **zero NVIDIA Xid**, and the device
>    server logs no error/panic (7000 stays up). The DEVICE_LOST is manufactured in the guest:
>    `infinigpu_sync.c:280/306` returns it whenever the `SUBMIT_FORWARDED` ioctl returns non‑zero, and the
>    ioctl returns **`-EINVAL`** because `args->payload_len > IGPU_FWD_MAX_PAYLOAD` (`guest/linux/infinigpu.c`
>    :601 `= 1 MiB`; enforced :628‑630). WHY the payload exceeds 1 MiB: the ICD's texture gather
>    (`infinigpu_sync.c:554‑576`) **inlines every sampled texture's FULL pixels** into the payload — one
>    1080p window texture = 1920×1080×4 = **8.3 MiB ≫ 1 MiB**. A compositor frame samples window textures +
>    wallpaper, so it can NEVER fit. The one submit that succeeded was the light login screen (no big textures).
>
>    **Why not just raise the cap:** the driver is a **PCI device** (`dma_set_mask_and_coherent(DMA_BIT_MASK(64))`
>    :1220) and stages the payload in ONE `dma_alloc_coherent` (:644) — physically‑contiguous, buddy‑allocator
>    capped at `MAX_ORDER` (~4 MiB, no CMA). Raising `IGPU_FWD_MAX_PAYLOAD` just trades `-EINVAL` for `-ENOMEM`,
>    and re‑uploading every texture each frame is GB/s at 60fps — the wrong design.
>
>    **FIX (chosen): zero‑copy blob‑referenced textures — reuse the scanout coherency model.** Scanout FBs
>    (8 MiB) already move guest→host zero‑copy via `CREATE_BLOB`+`ATTACH_BACKING` (`igpu_resource_register`
>    :685) — guest backing pages mapped by the host, no contiguity needed. Make sampled textures ride the same
>    path: register a texture's backing memory as a host blob ONCE, put its `res_id` in the wire instead of
>    inline pixels; the host samples from the live‑mapped guest pages. This (a) drops the payload back under
>    1 MiB → the existing contiguous staging path works with NO kernel cap change, (b) is zero‑copy so the
>    host always reads current content → automatic coherency, no per‑frame generation tracking (same as
>    scanout), and (c) IS the #1 perf win from the cmdstream‑optimization workflow. Spans guest ICD + guest
>    kernel + host Rust + wire ABI (touchpoint map in progress). Desktop stays on llvmpipe until this lands.
>
> --- earlier analysis (KMS AddFB gate, now item 3 above — CLEARED) retained below ---
>
> **PARTIAL (2026‑07‑24, commit `4f4d2f7`) — one gate cleared, ONE MORE FOUND. The "DONE/live‑validated"
> claim in an earlier revision of this file was RETRACTED.** What is actually true:
>
> **Cleared:** gbm buffer allocation. zink derives `PIPE_CAP_DMABUF` from THREE device extensions —
> `KHR_external_memory_fd && EXT_external_memory_dma_buf && EXT_queue_family_foreign` (zink_screen.c
> :1179‑1184). We advertised the first two but NOT `queue_family_foreign`, so `caps.dmabuf==0` → gbm's DRI
> backend fell to `create_dumb` (gbm_dri.c:876) → every `gbm_bo_create` returned NULL → kopper NULL‑deref'd
> the missing scanout image (kopper.c:210/221). FIX (real, keep it): advertise `VK_EXT_queue_family_foreign`
> (no entrypoints/feature struct — safe) + `driverID=MESA_NVK` (item 7, for INVALID‑modifier import).
> Confirmed in isolation with a ctypes `gbm_bo_create` harness: all NULL before, all OK after
> (modifier=INVALID, linear stride). This part is solid.
>
> **NEW real blocker — KMS scanout:** with a zink gbm buffer, gnome‑shell's `drmModeAddFB` on card0 fails:
> `Failed to ensure KMS FB ID on /dev/dri/card0: drmModeAddFB failed: Invalid argument` (repeats forever).
> Our infinigpu KMS driver (`guest/linux/infinigpu.c`) rejects the zink buffer as a scanout framebuffer, so
> the compositor never flips → **black screen, no scanout**. On llvmpipe (dumb buffers) `drmModeAddFB`
> succeeds — which is the ONLY reason the desktop is ever visible. So `queue_family_foreign` alone makes
> things WORSE for on‑screen (GPU buffers can't be scanned out); the desktop must stay on llvmpipe until
> this is fixed. Likely causes to investigate: legacy `drmModeAddFB` (no modifiers) vs. the zink buffer's
> pitch/format/handle; may need the compositor/driver to use `AddFB2` + a valid format, or the KMS driver
> to accept the zink BO's layout, or implement `VK_EXT_image_drm_format_modifier` (item 8) so the buffer
> carries an explicit LINEAR modifier the KMS path accepts.
>
> **Why the earlier claim was wrong:** the "live‑validated" evidence (`Created gbm renderer`, `GL_RENDERER`
> string, gnome‑shell alive, gbm_bo_create OK) is ALL guest‑side and does NOT require a live host device
> server — and it was in fact collected while the **device server had already died** (its `gpu.sock.log`
> showed zero render activity: no `3D: replaying`, no new `present(dmg)`). Lesson: to prove on‑screen GPU
> rendering, watch the HOST device‑server log for `3D: replaying Vulkan workload` + advancing `present(dmg)`
> frames AND confirm `drmModeAddFB` succeeds (no repeating KMS FB errors) — guest‑side strings are not proof.
>
> **Also observed:** the device server can die mid‑session (last log line before death was a `3D: replaying
> Vulkan workload op=3 300x300` — possibly crashes replaying certain 3D). When it dies the stream's upstream
> (127.0.0.1:7000) goes `ECONNREFUSED` and the viewer shows "connected → ended"; recover by power‑cycling
> the VM (if the backend powerOn handler wedges, restart the backend container + clean stale `*.gpu.sock*`).


**Item 2's proof promotes this from "ultimate goal" to "the unblock for windowed present too":** a
compositor on zink→infinigpu will advertise `zwp_linux_dmabuf` **v4 feedback** with a `main_device` =
infinigpu (or `wl_drm`), which is exactly the render‑device advertisement windowed GL clients need to
escape the swrast/shm fallback (item 2). Today mutter holds `card0` (KMS master, 4 fds) but advertises
only dma‑buf **v3** and no `wl_drm` — the signature of a renderer that isn't doing hardware GL/EGL
dma‑buf. The zink override (`/etc/profile.d/90-infinigpu-zink.sh`) is currently **`.off`**, so mutter's
GL is on llvmpipe.

**CONFIRMED BLOCKER (nested‑shell test, session `013bXZVtMfRFoVnvKj13cBGU`) → item 6 needs item 9 (GLES3).**
A safe headless `gnome-shell --headless --virtual-monitor` on zink→infinigpu (live session untouched)
got *most* of the way: mutter **selects our device** (`Added device '/dev/dri/renderD128' (infinigpu)`,
`Created gbm renderer`, `GPU … selected as primary`) — so device selection + GBM are fine — but then
`Failed to setup: The GPU /dev/dri/renderD128 chosen as primary is not supported by EGL`. With
`EGL_LOG_LEVEL=debug` the cause is exact: `attribute 0x3040 (EGL_RENDERABLE_TYPE) value 0xd
(ES1|ES2|GL) did not meet criteria 0x40 (EGL_OPENGL_ES3_BIT)` — **mutter demands GLES3, zink→infinigpu
only advertises GLES2.** It also logs `No DRI config supports native format R8/R16/GR88/…/fp16/10‑bit`
(the format‑props gap). So **item 6 is blocked on item 9**, and the true critical path to the desktop
is **item 9 (GLES3 + format‑props) → item 6 (compositor advertises HW device + dma‑buf v4) → item 2
(windowed present works)**. Device selection/GBM/KMS‑master are NOT blockers.

The whole desktop on the GPU: mutter renders the composited framebuffer on zink→infinigpu and
page‑flips to KMS scanout (the already‑proven single‑consumer delivery the host encoder reads). GBM
EGL already loads zink→infinigpu. Sub‑blockers: (a) mutter's GBM/KMS *scanout* surface (not
surfaceless) on zink; (b) importing client dmabufs on the GPU is blocked by item 7 (`driverID`);
(c) it needs GLES3 (item 9?) — TBD. **Test SAFELY first** — the concrete next experiment: launch a
**nested/headless** shell on zink and confirm it advertises dma‑buf v4 feedback:
`env MESA_LOADER_DRIVER_OVERRIDE=zink GALLIUM_DRIVER=zink dbus-run-session -- gnome-shell --headless
--virtual-monitor 1280x720` (or `--nested`), then run `es2gears_wayland` against THAT shell's
`WAYLAND_DISPLAY` and check `WAYLAND_DEBUG` for `zwp_linux_buffer_params` (dmabuf) vs `wl_shm`. Never
touch the live session first (risk: black console).

- **Files:** none in‑repo initially (config/experiment: the `.off` zink profile, a nested‑shell
  harness); then likely `infinigpu_physical_device.c` (GLES3 / driverID for item 7).

## 7. Unblock zink INVALID‑modifier dmabuf import (`driverID`)  ✅ **DONE** (2026‑07‑24, commit `4f4d2f7`)

Resolved as a co‑fix of item 6. zink refuses INVALID‑modifier dmabuf **import** unless
`driverID ∈ {LLVMPIPE,TURNIP,NVK}` (`can_do_invalid_linear_modifier`, zink_screen.c:3029‑3037); we
reported `driverID=0`, so `zink_resource_from_handle` returned NULL for our no‑modifier linear scanout
BOs. Set `driverID=VK_DRIVER_ID_MESA_NVK` — the honest choice (backing IS an NVIDIA A5000) with the
fewest side effects: NVK avoids LLVMPIPE's `disable_optimized_compile` (would ship un‑optimized SPIR‑V
to the host) and `track_renderpasses`; its only other workaround arm is `general_depth_layout=true`
(permissive GENERAL depth layout, safe for the forwarded‑replay model). The NVIDIA_PROPRIETARY‑keyed
arms don't apply to MESA_NVK. Live‑confirmed: `GL_RENDERER` now ends `(MESA_NVK)`.

- **Files:** `guest/icd/infinigpu_physical_device.c` (`.driverID`).

## 8. Implement `VK_EXT_image_drm_format_modifier`  ☐  (Effort XL, Risk high)

The clean way to do explicit‑modifier (LINEAR) dmabuf export/import — needed if the no‑modifier
scanout path (item 2) proves insufficient, and for a correct mutter import (item 7). Requires:
`GetPhysicalDeviceFormatProperties2` → `VkDrmFormatModifierPropertiesListEXT`;
`GetPhysicalDeviceImageFormatProperties2` honoring `VkPhysicalDeviceImageDrmFormatModifierInfoEXT`;
`VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT` + `VkImageDrmFormatModifier{List,Explicit}CreateInfoEXT` in
`CreateImage`; `vkGetImageDrmFormatModifierPropertiesEXT`; set `wsi_device.supports_modifiers`.

- **Files:** `guest/icd/infinigpu_physical_device.c`, `guest/icd/infinigpu_image.c`,
  possibly the host replay for modifier‑tiled images.

## 9. Broaden render: GL 2.1→3.0 / GLES 2.0→3.0  ✅ **DONE + LIVE‑VALIDATED** (2026‑07‑23)

**zink now reports `OpenGL ES profile version: OpenGL ES 3.0` on the A5000 remote in the GPU VM**
(eglinfo, stderr clean). The whole `ver_3_0` gate (Mesa `version.c:488‑512`) is closed. Commits on
`main`: `6aa8256` (last texture formats — wire tags 10‑13: `B10G11R11` renderable, `A2B10G10R10`,
sampled‑only `E5B9G9R9`/`RGBA8_SNORM`) + `9590caf` (the final two gates: `VK_EXT_transform_feedback`
→ `GL_EXT_transform_feedback` and `VK_EXT_vertex_attribute_divisor` → `GL_ARB_instanced_arrays`; the
6 TF command entrypoints stubbed no‑op to avoid the NULL‑dispatch SIGSEGV that advertising alone
triggered). **KEY CORRECTION:** `EXT_color_buffer_float` / `OES_texture_float_linear` are ES **3.2**
(version.c 539/1132), NOT 3.0 — the real ver_3_0 list is 488‑512; don't chase the 3.2 ones for the
desktop. Follow‑ups (NOT gating the desktop): real xfb capture/writeback, per‑binding instance
divisor state, `sampleCounts≥4` (ES 3.1). **This unblocks item 6** — mutter's prior blocker was
exactly `EGL_OPENGL_ES3_BIT`.

<details><summary>Original item‑9 plan (kept for history)</summary>

**Promoted to critical path (item 6's nested‑shell test):** mutter refuses our device with
`EGL_RENDERABLE_TYPE 0xd (ES1|ES2|GL) did not meet 0x40 (EGL_OPENGL_ES3_BIT)` — it demands **GLES3**,
and zink→infinigpu tops out at **GLES2 / GL 2.1**. So GLES3 is the gate for a GPU compositor (item 6),
which is the gate for windowed present (item 2). No longer a "lower‑risk fill‑in": it is the unblock.

Format‑property expansion so zink advertises GL 3.0 / GLES 3.0 (modern GNOME/apps require it).
Mesa's `ver_3_0` gate needs: `ARB_texture_float`, `ARB_texture_rg`, `ARB_depth_buffer_float`,
`ARB_texture_compression_rgtc`, `EXT_packed_float`, `EXT_texture_shared_exponent`,
`EXT_texture_integer`, `EXT_texture_array`, `EXT_framebuffer_sRGB`, `EXT_transform_feedback`,
`NV_conditional_render` + limits `MaxColorAttachments ≥ 4`, `MaxSamples ≥ 4`.

**MEASURED IN‑GUEST (session `013bXZVtMfRFoVnvKj13cBGU`, zink forced surfaceless):** baseline is GL 2.1 /
GLES 2.0. A surgical audit (`glGetString(GL_EXTENSIONS)` + limits) showed the ONLY missing `ver_3_0`
pieces are the **format‑driven extensions** (`texture_float`, `texture_rg`, `packed_float`,
`shared_exponent`, `texture_integer`, `rgtc`) and **`MaxSamples ≥ 4`** (reported 0). Adding those
VkFormats to `GetPhysicalDeviceFormatProperties2` (fp16/fp32, R/RG unorm, integer, packed‑float,
shared‑exp) **enabled ALL the missing extensions** (verified: every one flipped to YES, incl.
`ARB_color_buffer_float`, `ARB_half_float_vertex`). So after that change the SOLE remaining `ver_3_0`
gate is **`MaxSamples ≥ 4`**.

**BUT — that guest‑only change is UNSAFE and was reverted.** Advertising the new formats as
`COLOR_ATTACHMENT` lets zink RENDER to them, but the host forwarded‑render executor hardcodes
`R8G8B8A8_UNORM` (`crates/infinigpu-replay/src/lib.rs:2069` & `:2739`, plus RGBA8 texture views). A
forwarded draw to a non‑RGBA8 target mismatches the host → `VK_ERROR_DEVICE_LOST` (observed: a
surfaceless pbuffer whose config selection picked a new format lost the device; also confirms the
existing guest `glReadPixels` "delivery wall"). **So item 9 is genuinely host‑side XL:** prerequisites
are (a) a **format‑flexible forwarded‑render** (build the render pass + color image from the forwarded
format, not a hardcoded RGBA8) so float/RG/integer render targets work — **DONE** (increments 1 & 2);
(b) **MSAA** render pass + resolve to report `MaxSamples ≥ 4` — **DONE** (increment 3); (c) **wire
support for non‑RGBA8 texture pixels** (today
`TextureDescWire` is RGBA8‑only, so sampled float/integer textures aren't representable). Only with the
host backing them is it safe to advertise the formats. The guest‑side format table (which extensions
each VkFormat unlocks) is now known exactly, so the guest half is a 30‑line follow‑on once the host
lands.

**Host groundwork STARTED + validated on the A5000 (no VM needed):** the host render/copy/readback
machinery is now format‑parameterized — `HostGpu::render_clear_format(w, h, clear, format, bpp)`
(`render_clear` delegates to it with RGBA8/4, byte‑compatible). GPU test
`render_clear_fp16_target_on_gpu` clears an `R16G16B16A16_SFLOAT` target and decodes the half‑float
readback (`[0.5,0.25,1.0,1.0]` round‑trips), **proving the A5000 renders into and reads back a
non‑RGBA8 (fp16) target** — exactly the capability the `DEVICE_LOST` above was missing.

**Increment 2 done + validated:** the forwarded‑DRAW color format is now threaded through the
non‑cached executor (`render_triangle_inner` + `format_bpp` + the public
`HostGpu::render_forwarded_format(...)`; the four RGBA8 callers pass the scanout format, byte‑compatible).
GPU test `render_forwarded_triangle_to_fp16_on_gpu` rasterizes the built‑in shader triangle onto an
`R16G16B16A16_SFLOAT` target (bg=3374 / triangle=722 px), proving the pipeline + render‑pass + executor
path — not just the attachment — is format‑flexible. Regression‑checked (RGBA8 forwarded / deterministic /
dma‑buf export all still pass).

**Increment 3 done + validated — the last `ver_3_0` limit (`MaxSamples ≥ 4`):** the host now
rasterizes + resolves **4× MSAA** on the A5000. New self‑contained `HostGpu::render_triangle_msaa(w, h,
bg, samples)` builds an inline MSAA render pass (multisample color attachment 0 + a single‑sample
**resolve** attachment 1, `resolve_attachments`), a pipeline with `rasterizationSamples = N`, draws the
built‑in triangle, and the subpass end auto‑resolves into the readback target. Fail‑closed on
`framebufferColorSampleCounts` (queried live). Kept off the cached single‑sample hot‑path on purpose
(MSAA targets are created on demand, not per frame); cleanup reuses `RenderScratch`'s generic slots
(resolve→`image`, MSAA→`depth_image`, both freed by the type‑generic `Drop`). GPU test
`render_triangle_msaa_on_gpu` renders the triangle single‑sample **and** at 4× and asserts the resolve
adds partial‑coverage edge pixels the hard edge can't (measured: single‑sample blend=50 → 4× blend=125,
**AA edge gain = 75 px** around the perimeter). This is the Vulkan capability zink reads `GL_MAX_SAMPLES`
from, so with the guest advertising `sampleCounts ≥ 4` the `MaxSamples ≥ 4` gate is satisfied.

**Increment 4 done + validated — render‑to‑texture / FBO datapath (the "architecturally deep" piece):**
the host now proves the core GLES3 framebuffer‑object flow on the A5000 — the output of one pass becomes
the texture input of the next, in VRAM. New self‑contained `HostGpu::render_to_sampled_texture(...)`:
**pass 1** draws the built‑in triangle into an offscreen image created `COLOR_ATTACHMENT | SAMPLED`, whose
render‑pass `finalLayout = SHADER_READ_ONLY_OPTIMAL` + a subpass dependency into `FRAGMENT_SHADER` hands
it to **pass 2** (a textured fullscreen quad that `textureSample`s the offscreen image) with no manual
barrier and no readback between passes. A dedicated `FboScratch` (+ type‑generic `Drop`) owns the ~two‑pass
object set (2 images/views, 2 render passes/framebuffers/pipelines/layouts, a descriptor set‑layout + pool
+ sampler, quad vertex/index buffers, 3 shader modules) so every early `?` frees on the shared device.
GPU test `render_to_sampled_texture_on_gpu` asserts the composite reproduces all three triangle vertex
colours (red=762 / green=753 / blue=753 px) over the pass‑1 dark background (13 496 px) with the pass‑2
magenta clear **fully overdrawn** (0 leftover px) — i.e. the quad really sampled the GPU‑rendered FBO.

**HOST FOUNDATION for item 9 is now COMPLETE** — the four host capabilities behind GLES3 are all
proven on the A5000 directly (no VM): format‑flexible clear (inc. 1), format‑flexible forwarded draw
to an offscreen non‑RGBA8 target (inc. 2), 4× MSAA render+resolve for `MaxSamples ≥ 4` (inc. 3), and
render‑to‑texture/FBO (inc. 4). *Not* a remaining item: the **cached present** hot‑path stays RGBA8 on
purpose — it copies pixels straight into the guest **scanout** (RGBA8/BGRA), so a non‑RGBA8 format there
has no valid consumer; offscreen non‑RGBA8 targets are served by the non‑cached `render_forwarded_format`.
Changing the perf‑critical size‑keyed scratch‑cache key for a format no production caller can present would
add 3D‑submit hot‑path risk for zero upside, so it was deliberately left alone.

**IMPORTANT — the "delivery wall" is NOT a device coherency bug (disproven).**
`guest/icd/infinigpu_coherency_test.c` ran on a live A5000 GPU VM (2026‑07‑22): a forwarded triangle
rendered into a LINEAR dumb‑BO image, read back guest‑CPU via `vkMapMemory`, rewritten 8× — **8/8 fresh,
0 stale.** Host‑write→guest‑CPU‑read is fully coherent (shared `memory‑backend‑memfd,share=on`; x86 PCIe
writes snoop‑coherent). So windowed/compositor accel is **not** architecturally blocked; the real gate is
this item (GLES3 advertise) → item 6 (mutter on zink) → item 2. The historical "zink glReadPixels stale"
was a zink‑layer artifact off the compositor's path (a GL compositor **samples** its FBOs GPU‑side and
page‑flips only the final composite to scanout — the proven single‑consumer delivery — so it never CPU‑reads
render targets in the hot path).

Remaining item‑9 work is **wire‑ABI + guest‑ICD**; each is IMPLEMENTED + built + unit/host‑tested, with the
guest *runtime* validated once the VM is restarted:

2. **Non‑RGBA8 texture pixels on the wire — DONE (`7b10a4a`).** `TextureDescWire.format` (ABI 0.16, 20 B;
   `tex_format` module; `data_len = w*h*bpp`); guest forwards real pixels, device decodes/size‑checks by bpp
   + `map_tex_format`, host uploads/samples in that format. **A5000‑validated**
   (`forwarded_samples_non_rgba8_texture_on_gpu`, `R8G8`) + guest‑C→host interop.
1. **Render‑target format on the forwarded‑submit wire — DONE (`cb39aa7`).** `VulkanWorkload`'s ex‑`_pad`
   slot → `color_format`; both C encoders + the submit path pass the render‑target image's own format;
   the device renders a non‑RGBA8 FBO via `render_forwarded_format` → `dma.write` (RGBA8 zero‑copy/cached
   hot path untouched). Round‑trip test `c_encoder_sets_render_target_color_format`; 10‑tag format map
   verified consistent (guest ↔ `map_tex_format`→`format_bpp` ↔ `bytes_per_pixel`). **Adversarially
   reviewed (3 lenses) → SAFE.**
4a. **Guest advertises the non‑RGBA8 formats as SAMPLED *and* RENDERABLE — DONE (`44a9990` + `55201b2`).**
   With the host now rendering the guest's chosen format, `COLOR_ATTACHMENT` (+ BLIT_DST; + FILTER_LINEAR &
   BLEND for ≤16‑bit) is advertised for the `tex_format` set — this is what makes zink build the
   R8/R16/GR88/fp16 DRI configs mutter's GLES3 gate demands. Safe by construction (advertise==implement).

Still TODO:
3. FBO **resource references** on the wire (bind offscreen target of draw A as the sampled input of draw B,
   keeping it host‑VRAM‑resident across submits — the host proves it intra‑submit via `render_to_sampled_
   texture`). Optimization: today an offscreen FBO round‑trips through the guest BO (works, coherent — just
   an extra copy vs. keeping it in host VRAM). Needs the per‑VM `ResourceTable` extended to color images.
4b. Guest advertise `sampleCounts ≥ 4` (limits) — SAFE only once the forwarded submit path renders MSAA
   (host has `render_triangle_msaa` but it isn't wired into `render_forwarded` yet), else advertise==implement
   is violated (an MSAA FBO would mismatch the host's single‑sample render pass → DEVICE_LOST).
- 10‑bit (`B10G11R11`) + `R16`/`GR88`‑unorm render‑target tags (the last of mutter's "native format" list)
  are a mechanical follow‑on to the tex_format table.

**Next end‑to‑end step (needs the VM restarted):** boot the GPU VM, force zink→infinigpu, and check whether
mutter now passes its `EGL_OPENGL_ES3_BIT` gate (the format‑props/DRI‑config it was missing) → then attempt
item 6 (mutter's GBM/KMS scanout surface on zink).

- **Files:** host `crates/infinigpu-replay/src/lib.rs`; wire `crates/infinigpu-abi/src/wire.rs`; device
  `crates/infinigpu-device/src/lib.rs`; guest `guest/icd/{infinigpu_sync.c,infinigpu_forwarded.c,
  infinigpu_physical_device.c}`.

</details>

**✅ RESOLVED (2026‑07‑23):** the "next end‑to‑end step" above is DONE — the GPU VM booted, zink was
forced, and eglinfo reported **OpenGL ES 3.0** (see the DONE banner at the top of this item). The
`cmd_buffer.c` TF entrypoints joined the file list. **The critical path now advances to item 6.**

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
