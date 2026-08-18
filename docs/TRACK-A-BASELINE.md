# Track A — Baseline Inspection (zink profile + KMS drmModeAddFB failure)

> **Stage:** Establish baselines for the two parallel tracks (A: zink/KMS scanout;
> C: infinigpu-pixel v1). This file covers Track A only. Track C lives in
> `docs/TRACK-C-BASELINE.md`.
>
> **Outcome of this baseline:** Track A has an observed current state in the
> workspace and a named, grounded starting point for the next Stage.
>
> **Roadmap source:** `docs/DESKTOP-ACCELERATION-ROADMAP.md`, items 2 + 6.

---

## 1. Item 2/6 exit condition (quoted verbatim)

From `docs/DESKTOP-ACCELERATION-ROADMAP.md`, item 6, blocker-chain entry 2
(L188):

> **Item 2/6 exit condition:** zink scanout succeeds — `drmModeAddFB` on a zink
> GBM buffer accepts with `VK_EXT_image_drm_format_modifier`.

Gating context (item 2, L108–146 and item 6, L181–257): the success verification
for the wider windowed-GL pipeline is `WAYLAND_DEBUG` showing
`zwp_linux_buffer_params` (dmabuf) rather than `wl_shm_pool.create_buffer`, with
the compositor advertising `zwp_linux_dmabuf_v1` **v4** and a `main_device` =
infinigpu; the prerequisite for that is item 6 (compositor on zink→infinigpu),
and the blocker chain for item 6 is the zink-GBM-buffer → `drmModeAddFB`
acceptance — which is exactly the item 2/6 exit condition.

The commit referenced for "this gate cleared" is `4fcf8db`:
`drmModeAddFB` on a zink gbm buffer went from 102 failures/boot to 0;
`gbm_bo_get_fd/handle` now valid (isolated + live).

## 2. Where `drmModeAddFB` is called inside the infinigpu KMS driver

**Reframing the criterion (the important non-obvious finding):** the literal
`drmModeAddFB` is **not** a function call inside `infinigpu/guest/linux/infinigpu.c`.
The string `drmModeAddFB` appears only at **line 1882 of `infinigpu.c`**, as part
of a `Failed to ensure KMS FB ID on /dev/dri/card0: drmModeAddFB failed: No such file or directory`
quote inside a comment block defending the `DRIVER_RENDER` flag. It is a
diagnostic message captured by mutter, not a call site.

The actual scanout path in the infinigpu kernel module is:

| Layer | File / function | Where |
|---|---|---|
| Per-driver framebuffer-create handler | `igpu_mode_config_funcs.fb_create = drm_gem_fb_create_with_dirty` | `guest/linux/infinigpu.c:1832–1840` |
| DRM driver struct | `igpu_drm_driver` with `DRM_GEM_DMA_DRIVER_OPS` + `DRM_FBDEV_DMA_DRIVER_OPS` | `guest/linux/infinigpu.c:1896–1909` |
| Upstream kernel dispatcher (where `drm_mode_addfb[2]` actually lands) | `drm_gem_fb_create[_with_dirty]` (`drivers/gpu/drm/drm_dmabuf.c`), `drm_fbdev_dma_driver_fbdev_probe` (`drivers/gpu/drm/drm_fbdev_dma.c`) | Linux kernel tree (not in this repo) |

So `drmModeAddFB` (the libdrm → `DRM_IOCTL_MODE_ADDFB` → `drm_mode_addfb` path)
is dispatched through the `.fb_create` hook in `igpu_mode_config_funcs`, which
in our driver is `drm_gem_fb_create_with_dirty`; the format/modifier validation
that rejects the zink GBM buffer with `EINVAL` lives in those upstream helpers
(`drm_gem_fb_create` rejects foreign handle usage with bad strides, mismatched
modifiers, or unsupported formats — see also the `drm_mode_addfb2` validation
in `drivers/gpu/drm/drm_framebuffer.c`).

## 3. Where the fix lands in the infinigpu codebase

The fix is **not** a new call to `drmModeAddFB`; it is wiring the format/modifier
information the kernel validates so that the upstream helper accepts the zink
GBM buffer. The concrete touchpoints:

1. `guest/linux/infinigpu.c` — the fb_create hook chain (`:1832–1840`) and the
   `igpu_drm_driver` config (`:1896–1909`). If the upstream helper rejects a
   layout because the driver doesn't accept the modifier, the fix lives here
   (e.g. a custom `drm_gem_fb_create` wrapper that honours the
   `VK_EXT_image_drm_format_modifier` modifier the ICD now emits).
2. `guest/icd/infinigpu_physical_device.c` — advertises the `VkFormats`,
   `VkDrmFormatModifierPropertiesListEXT`, and the `driverID` (already
   `VK_DRIVER_ID_MESA_NVK`, item 7 done) that let zink produce a buffer the
   kernel can import. Item 8 of the roadmap (`VK_EXT_image_drm_format_modifier`
   implementation) is the bulk of this work.
3. `guest/icd/infinigpu_image.c` — `CreateImage` with
   `VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT` +
   `VkImageDrmFormatModifier{List,Explicit}CreateInfoEXT` and
   `vkGetImageDrmFormatModifierPropertiesEXT`. Per roadmap L306–316, this is the
   XL effort that produces an explicit-modifier (LINEAR) dmabuf the kernel
   accepts.

The Mesa-side half (a `1af4:10f0` driver so the buffer creation path doesn't
fall back to `dumb`) is noted in the `DRIVER_RENDER` defence block at L1883–1894
as a downstream prerequisite, but **not** in scope for this Stage.

## 4. Current mechanism that disables the zink profile

Per `docs/DESKTOP-ACCELERATION-ROADMAP.md`:

- **Item 2 (L136–138):** "`/etc/profile.d/90-infinigpu-zink.sh` is currently
  `.off` (disabled), so the whole desktop runs GL on llvmpipe today;
  re-enabling zink for the compositor is the crux of item 6 and must be tested
  SAFELY (headless / nested — risk: black console)."
- **Item 6 footer (L264):** "The zink override
  (`/etc/profile.d/90-infinigpu-zink.sh`) is currently `.off`, so mutter's GL
  is on llvmpipe."

So the disable mechanism is purely **runtime in the guest VM** — a `*.sh.off`
suffixed shell drop-in under `/etc/profile.d`. The `.off` extension is the
specific signal: profile.d only sources files that match the shell glob
(typically `*.sh`), so the suffix deactivates the override without deleting it.
There is no build flag or environment variable in the driver/ICD sources that
disables zink today; the override is the only switch.

> **Note for the next Stage:** the `.off` state is in the guest VM, not in the
> repo. If re-enabling mutter's zink is needed for the next experiment, the
> `.off` suffix must be removed (renamed back to `.sh`) before launching the
> nested-shell test (headless / nested first, per the L138 / L283 warning).

## 5. Most recent KMS-evidence run exhibiting the symptom

| Run dir | gate | status | capture_exit_status | qemu_exit_status | present_records |
|---|---|---|---|---|---|
| `kms-evidence/guest-kms-pixel-20260805T214214Z-GA4PID/` | `guest-kms-pixel` | **FAIL** | **5** | 0 | 0 |
| `kms-evidence/guest-kms-pixel-20260805T212832Z-Y8X0YL/` | `guest-kms-pixel` | (prior, 30 s earlier) | — | — | — |

Manifest excerpt for the latest run (`manifest.json` + `result.json`):

- `gate`: `guest-kms-pixel`
- `attempts_completed` / `attempts_total`: 1 / 1
- `capture_exit_status`: `5`
- `qemu_exit_status`: `0`
- `present_records`: `0`
- `status`: `FAIL`
- `reasons`:
  - "no host presentation record was observed"
  - "stream capture terminated abnormally with status 5"
  - "capture did not report a complete infiniPixel stream"

The `result.json` summary (no host presentation record, capture terminated with
status 5) matches the established root cause per the roadmap L236–251: the
compositor's `drmModeAddFB` on card0 fails with **"Invalid argument"** for the
zink GBM buffer, mutter never flips to a scanout framebuffer, no
`present(dmg)` reaches the host, and the capture therefore reports zero
present records. The exact `drmModeAddFB failed: Invalid argument` line lives
in this run's `capture.log` (sha256
`0783bdea8f7cd1072aa2f9cbf96ba1fb5ff2242d7602b2658c28fe5e3f68f36b`) — read it
on demand to confirm the literal symptom line.

> **Caveat (do not over-claim):** the `result.json` only proves the pipeline
> failed end-to-end with no present record. The `drmModeAddFB Invalid argument`
> attribution is the *previous* live-validated root cause (roadmap L236–251,
> session `013bXZVtMfRFoVnvKj13cBGU`); the run metadata by itself does not prove
> the same line is in this run's `capture.log`. The next Stage that exercises
> this gate should read `capture.log` and grep for the literal string before
> treating the symptom as re-confirmed.

---

## 6. Summary — starting point for the next Stage

- **What the exit condition demands:** a zink GBM buffer that the infinigpu
  KMS module accepts as a scanout framebuffer, with
  `VK_EXT_image_drm_format_modifier` carrying the modifier.
- **Where the work lives in the repo:** `guest/linux/infinigpu.c` (fb_create
  hook + driver config), `guest/icd/infinigpu_physical_device.c` (advertised
  VkFormats / modifiers / driverID), `guest/icd/infinigpu_image.c` (image
  creation with modifier info). The actual `drmModeAddFB` dispatcher is in
  upstream kernel helpers (`drm_dmabuf.c`, `drm_fbdev_dma.c`,
  `drm_framebuffer.c`) — the fix is the format/modifier contract the helper
  validates, not a new dispatcher.
- **What blocks re-enabling:** the zink profile is `.off` in the guest; the
  `DRIVER_RENDER` flag is load-bearing for the compositor (L1861–1894) and
  cannot be removed; Mesa has no `1af4:10f0` driver so the render-node
  allocation path is not yet viable (tracker A112, referenced in the
  defence block). Safe testing is headless / nested only.
- **How we know the symptom is current:** the latest
  `guest-kms-pixel-20260805T214214Z-GA4PID/` run ended with capture exit 5 and
  zero present records; the established root cause for that failure mode is
  the `drmModeAddFB Invalid argument` symptom recorded in the roadmap's
  historical investigation log.
