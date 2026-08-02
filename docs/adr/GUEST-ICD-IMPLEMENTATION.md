# ADR: infinigpu guest Vulkan ICD (own thin driver on Mesa's runtime)

**Status:** ACCEPTED (direction); Phase 0 + Phase 1 **IMPLEMENTED** (builds + links clean via
`guest/icd/build.sh`; host smoke binds; the guest-VM triangle render is owner-validated). Supersedes the "reuse Mesa Venus"
option for 3D — see [`../spikes/venus-nvidia-a5000.md`](../spikes/venus-nvidia-a5000.md).

## Context

Today the guest reaches the A5000 for 3D through **one hand-rolled ioctl**
(`DRM_IOCTL_INFINIGPU_SUBMIT3D`, `guest/include/infinigpu_drm.h`): userspace names a *fixed*
workload (`CLEAR`/`TRIANGLE`) and the host replays it (`infinigpu-device::submit_vulkan` →
`infinigpu-replay::HostGpu`). Real guest apps still fall back to **lavapipe (llvmpipe, CPU)** — there
is no hardware Vulkan ICD bound to our device. This ADR is the plan to close that: a real (thin)
guest **Vulkan ICD** so unmodified apps (`vulkaninfo` → `vkcube` → DXVK) drive the A5000.

### Why not reuse Mesa Venus (Path A — rejected here)

The Venus-on-NVIDIA de-risk spike (2026-07-18) found Path A is a **conditional NO-GO on this host**:
the host driver **550.163.01** cannot CPU-`mmap` exported host-visible memory (venus needs it;
lands reliably only in **570.86.10**), and the host also misses the venus-on-NVIDIA-Intel floors
(kernel 6.16+, QEMU 11+, virglrenderer 1.2+). Path A also re-introduces the exact venus/virglrenderer
dependency infinigpu exists to eliminate, and pins us to NVIDIA's undocumented, still-buggy venus
support. Full evidence + sources: [`../spikes/venus-nvidia-a5000.md`](../spikes/venus-nvidia-a5000.md).
Path B (own ICD + own decoder) **already runs on the current 550 / 6.14 / vfio-user-QEMU stack**.

## Decision

Build **our own thin Vulkan ICD (Path B')** on **Mesa's `src/vulkan/runtime` common framework** —
using Mesa's driver *scaffolding* (loader glue, dispatch codegen, `vk_*` base objects, `vk_common_*`
fallbacks, later `wsi_common`), **not** Mesa's venus *ICD* and **not** virglrenderer. The ICD
serializes guest Vulkan into **our own wire** (an extension of `SUBMIT_CMD`/`VulkanWorkload`), which
the host replays on the A5000 via the existing `HostGpu` (ash) executor.

### Build placement — in-tree Mesa fork (the crux)

Mesa's Vulkan runtime is shipped **only** as internal static archives (`static_library()` +
`declare_dependency` + `link_whole`) — **never installed**, no `libvulkan_runtime.so`, no headers, no
pkg-config, no stable ABI (verified against tag `mesa-25.0.7`; no `libvulkan_util*`/`libvulkan_runtime*`
on this host). **There is no supported out-of-tree path.** Every shipping Mesa Vulkan driver (anv,
radv, nvk, panvk, venus, lavapipe, …) lives in-tree under `src/*/vulkan`.

Therefore:

- The ICD is a **new driver dir `src/infinigpu/vulkan/`** built inside a **Mesa fork pinned to the
  tag `mesa-25.0.7`** (matches the host's Mesa 25.0.7, so the guest venus/host loader versions line
  up), maintained as a **rebasable branch / patch series** — the same way NVK/PanVK were developed.
- **Our ICD source lives in THIS repo** under `guest/icd/` (reviewable, versioned with the wire it
  speaks). A build harness (`guest/icd/build.sh`) clones/pins Mesa into `~/.cache/infinigpu/mesa`,
  injects `guest/icd/` as `src/infinigpu/vulkan/`, registers `-Dvulkan-drivers=infinigpu`, and builds
  `libvulkan_infinigpu.so` + its ICD manifest. We do **not** vendor the ~500 MB Mesa tree.

Crib the build+ICD shape from **venus** (`src/virtio/vulkan/meson.build`, the 26-line `vn_icd.c`,
`idep_vulkan_lite_runtime`) and the runtime-object idioms from **lavapipe** (`lvp_device.c`).

### Wire architecture — narrow faithful serialization (not fat replay, not full Venus)

- **Fat replay** (today's named workloads) has **no migration path** to arbitrary apps — the host
  would need to understand every pipeline state up front. Rejected as the end state.
- **Full Venus** (1:1 encoders for ~200 calls) is too big.
- **Chosen:** a **narrow 1:1 wire** for exactly the objects a triangle needs (memory, image, buffer,
  pipeline, ~8 leaf commands, submit) + a **guest↔host handle table**, grown **per app** (each new
  app fails on a missing opcode → add that encoder/decoder). This is "the seed of Venus at ~5% of the
  surface." **SPIR-V is forwarded untouched** + pipeline/layout state; the host's real NVIDIA driver
  compiles it (SPIR-V is vendor-neutral). The hard part is handle mapping, not the shader bytes.

## Plan (phased)

### Phase 0 — Mesa fork + skeleton → `vulkaninfo` binds infinigpu  *(bring-up)*

Fork Mesa 25.0.7, add `src/infinigpu/vulkan/` (~6 files) + the meson registration. Implement the
**~10 hand-written entrypoints** for load → enumerate → create-device (the rest resolve NULL via
`--weak` and the runtime fills `vk_common_*`):

`vk_icdGetInstanceProcAddr`/`infinigpu_GetInstanceProcAddr`, `CreateInstance`, `DestroyInstance`,
the `physical_devices.enumerate` callback (opens `/dev/dri/renderD128`, checks `drmGetVersion()->name
== "infinigpu"`, adds one device), `GetPhysicalDeviceProperties2`/`Features2`/
`QueueFamilyProperties2`/`MemoryProperties2`, `CreateDevice`, `DestroyDevice`, a stub
`infinigpu_queue_submit` (`vk_queue.driver_submit`).

**Deliverable:** `VK_DRIVER_FILES=…/infinigpu_icd.json vulkaninfo` shows `driverID`/`deviceName` =
infinigpu on the A5000-backed render node, not lavapipe. Proves the ICD loads + binds our device.

### Phase 1 — First triangle, no WSI (narrow-faithful wire)  *(the real 3D rung)*

Implement the ~20 entrypoints for render-to-image + readback (agent-scoped): `AllocateMemory` +
`MapMemory2KHR` (→ our GEM BO mmap), `CreateImage`/`ImageView` + memreq/bind, a readback
`CreateBuffer` + bind, `CreateDescriptorSetLayout` (trivial), `CreateGraphicsPipelines` (forward
SPIR-V + `vk_graphics_pipeline_state`), the leaf commands (`BeginCommandBuffer`, `CmdBeginRendering`,
`CmdBindPipeline`, `CmdSetViewport/Scissor`, `CmdDraw`, `CmdEndRendering`, `CmdPipelineBarrier2`,
`CmdCopyImageToBuffer2`, `EndCommandBuffer`), and `driver_submit` → **wire flush**. Use **dynamic
rendering** (skip render-pass/framebuffer objects).

In parallel, host + wire + guest-KMD work:
- **Wire:** extend the `SUBMIT_CMD` trailing region into a structured op stream + a handle table
  (`infinigpu-abi`).
- **Host:** generalize `submit_vulkan`/`HostGpu` to accept **forwarded SPIR-V + pipeline state + the
  op stream** (today it renders a fixed `TRIANGLE_SPV`; the machinery — SPIR-V→module→pipeline→
  submit→readback — already exists in `render_triangle_inner`).
- **Guest KMD:** a richer submit ioctl carrying the serialized stream + referenced BO handles.

**Deliverable:** a real Vulkan program renders a triangle **through the ICD**, read back = lit
pixels, GPU-executed on the A5000 — **replacing `submit3d_test.c` with the real Vulkan API**.

**Status: IMPLEMENTED.** As-built notes (where the plan was refined):
- **Runtime:** stays on `idep_vulkan_lite_runtime`. Shader-module / graphics-pipeline / pipeline-cache
  are hand-written (the lite runtime doesn't backfill them — their `vk_common` lives in the full
  runtime, which would drag in nir/vtn; a *forwarding* driver must not compile SPIR-V, so this is
  correct). `PipelineLayout`/`RenderPass2`/`Framebuffer`/`SetViewport`/`SetScissor` come free from
  `vk_common`. Files: `infinigpu_{memory,image,pipeline,cmd_buffer,sync,kmd}.c`.
- **Transport (the plan's "richer submit ioctl"):** the forwarded body carries the app's SPIR-V (KBs),
  too large for the command ring's 128 B inline slot — so it travels **out-of-line**: ABI v7 adds
  `desc_flags::PAYLOAD_ABS` (host DMA-reads the body from an absolute guest address, like a scanout
  target). The KMD's `DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED` stages `[submit_cmd][body]`, overwrites
  the workload's width/height/scanout_addr from the validated args + BO `dma_addr` (fail-closed
  writeback bound), and publishes it via `igpu_ring2_push_abs`.
- **Host:** `submit_vulkan` already generalized (`decode_forwarded` → `HostGpu::render_forwarded`),
  compiling the forwarded vertex+fragment SPIR-V into a pipeline and DMA-writing the result back.
- **Sync:** a binary CPU sync in **IMMEDIATE** submit mode — `driver_submit` runs synchronously and
  the forwarded-draw ioctl blocks until the host GPU DMA-write completes, so fences signal right
  after. `CmdCopyImageToBuffer2` is deferred to submit (runs after the render). Emulated timeline +
  `timelineSemaphore` are a conformance follow-up.
- **Linear color image:** row pitch is **packed** (`width*bpp`) so the host's tightly-packed writeback
  lands exactly and `GetImageSubresourceLayout` reports the same stride for readback.

**Validate in the guest VM** (the DRM node must be `infinigpu`, i.e. boot with the module +
`infinigpu.ring_drainer=1`, and the VM must have the GPU attached — setup-complete):
```
# 1) build + install the ICD (guest/icd/build.sh drops libvulkan_infinigpu.so + the ICD json)
# 2) build the validation app against the guest's Vulkan loader:
cc -O2 -o infinigpu_tri_test guest/icd/infinigpu_tri_test.c -Iguest/icd -lvulkan
# 3) run it, pointing the loader at the infinigpu ICD:
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/infinigpu_icd.x86_64.json ./infinigpu_tri_test
# expect: "PASS", "lit (non-background) pixels: >0", and infinigpu_tri.ppm = an RGB triangle.
```
It forwards the same triangle SPIR-V the host replay is unit-tested against (`vs_main`/`fs_main`), so
a PASS proves guest ICD + KMD + host agree end to end. First-milestone limits: color image must be a
**dedicated allocation at offset 0**, format `R8G8B8A8_UNORM` (host writes that byte order),
shaders ≤ 1 MiB.

### Phase 2 — WSI → `vkcube`  *(present path)*

Reuse Mesa `wsi_common` with a **headless / `VK_KHR_display`** backend (`wsi_device_init` + a few
callbacks), mapping *present* onto our existing DRM scanout/remoting path — **not** a hand-rolled
`VK_KHR_swapchain`. **Deliverable:** `vkcube` runs in the guest on the A5000; frames flow to the
infiniPixel stream.

#### Reproducible Phase 2 evidence and current external boundary

The three relevant paths are tested independently so a software fallback cannot masquerade as a
complete presentation path:

| Layer | Observed development-host result | What it proves / does not prove |
|---|---|---|
| ICD + Mesa headless WSI | PASS, exit `0`; 4 images, acquire index 0 with semaphore, present global/per-swapchain results both `0`, ownership released | Proves swapchain state, synchronization plumbing, acquire and present through `wsi_common`; not guest KMS or streamed scanout |
| `HostGpu.convert_present` | PASS; 5 CPU validation tests and 2 real-GPU exact-content tests | Proves the replay conversion used after present, including RGBA→BGRA and padded rows; does not replace WSI |
| DRM + EGL/Zink probe | FAIL, exit `1`; first failure is host DRM `EACCES`, then explicitly selected Mesa exposes llvmpipe and is rejected | Establishes a concrete OS-permission/guest-device boundary; does not prove or disprove accelerated guest Zink |

**ICD/WSI command and observed output.** From the repository root:

```bash
cc -std=c11 -O2 -Wall -Wextra -Werror \
  -I$HOME/.cache/infinigpu/mesa/include \
  guest/icd/infinigpu_wsi_test.c -Wl,-l:libvulkan.so.1 \
  -o /tmp/infinigpu_wsi_test
/tmp/infinigpu_wsi_test --fault-self-test
VK_DRIVER_FILES=$HOME/.cache/infinigpu/mesa/build-infinigpu/src/infinigpu/vulkan/infinigpu_devenv_icd.x86_64.json \
INFINIGPU_SMOKE_ANY_NODE=1 /tmp/infinigpu_wsi_test
```

All commands exited `0`. The self-test's injected negative cases intentionally emit `FAIL ...`
lines while asserting that failures propagate; its final verdict is `PASS fault self-test`. The real
run reported `ok  4 swapchain images`, `ok  tracked acquire image 0 with semaphore synchronization`,
`ok  tracked present = 0, pResults[0] = 0, released=yes`, then `FULL WSI OK`. There is no path that
turns swapchain creation, acquire, global present, or per-swapchain present failure into success.

**Host replay conversion command and observed output.** These tests execute the same geometry the ICD
passes to `HostGpu.convert_present`:

```bash
cargo test -p infinigpu-replay convert_present -- --nocapture
cargo test -p infinigpu-replay tests::convert_present_bgra_on_gpu -- --ignored --nocapture
cargo test -p infinigpu-replay tests::convert_present_strips_row_padding -- --ignored --nocapture
```

The focused CPU command exited `0` with five tests passed. The two explicitly selected ignored tests
also each exited `0` on the host's real Vulkan GPU and compare exact output bytes: the first verifies
RGBA→BGRA conversion, while the second verifies row-padding removal. Invalid geometry (zero size,
overflowing width, short pitch, or short source) is rejected before a Vulkan resource is created.

**EGL/Zink diagnostic command and observed first failure.**
`guest/diagnostics/egl_device_probe.c` separates DRM discovery, runtime loading, display selection,
display initialization, config/context creation, renderer identity, draw/readback, and pbuffer swap.
It returns zero only if the libdrm match and all EGL/Zink render stages pass. Build and force Mesa:

```bash
DRM_PREFIX=$HOME/.cache/infinigpu/deps/drm-prefix/usr
cc -std=c11 -O2 -Wall -Wextra -Werror -o /tmp/egl_device_probe \
  guest/diagnostics/egl_device_probe.c \
  -I$DRM_PREFIX/include/libdrm -I$DRM_PREFIX/include \
  -L$DRM_PREFIX/lib/x86_64-linux-gnu \
  -Wl,-rpath,$DRM_PREFIX/lib/x86_64-linux-gnu -ldrm -ldl
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
EGL_PLATFORM=surfaceless MESA_LOADER_DRIVER_OVERRIDE=zink \
  /tmp/egl_device_probe /dev/dri/card0
```

Compilation exited `0`; the probe exited `1`. The first observed failure was exactly
`FAIL [DRM open] open(/dev/dri/card0): Permission denied`: the development user belongs to neither
`video` nor `render`, and this host has no guest infinigpu node. The probe continued far enough to
initialize Mesa EGL 1.5 and create a pbuffer/context, but stage 6 reported
`GL_RENDERER = llvmpipe (LLVM 20.1.2, 256 bits)` and rejected the software fallback. A native GLVND
control selected `NVIDIA RTX A5000/PCIe/SSE2` and was likewise rejected because it was not Zink.
Therefore the first host-side blocker is external DRM-node access/device topology, not a
demonstrated failure in ICD→WSI→host replay or EGL code.

**Later live-VM result — device match cleared, Wayland capability boundary observed.** The host
`EACCES` result above remains a reproducible development-host boundary, but it is not the first
failure in the configured guest. In that VM the following commands were run:

```bash
MESA_LOADER_DRIVER_OVERRIDE=zink ./egl_device_probe /dev/dri/card0
MESA_LOADER_DRIVER_OVERRIDE=zink ./egl_device_probe /dev/dri/renderD128
WAYLAND_DEBUG=1 MESA_LOADER_DRIVER_OVERRIDE=zink eglinfo 2>&1 | tee /tmp/eglinfo-wayland.log
```

For both DRM nodes the probe observed PCI `0000:00:05.0`, `available_nodes=0x5` (primary and
render), and `drmDevicesEqual(this-fd, list[0]) = 1 MATCH`; `_eglFindDevice`-style matching is
therefore not the blocker. The windowed trace observed `zwp_linux_dmabuf_v1` **version 3** and no
`wl_drm` global from the running compositor. Mesa consequently retained `fd_render_gpu = -1`,
could not derive a render-device identity, and fell back to swrast plus
`wl_shm_pool.create_buffer` rather than selecting Zink/dma-buf.

That compositor advertisement is the first observed external boundary in the live
ICD→window-system→EGL route. It does not implicate the ICD acquire/present state machine, host
`HostGpu.convert_present`, or DRM matching. A separate live run of `vkcube --wsi wayland`
presented 180 frames through dma-buf, proving the Vulkan-native Wayland WSI route while leaving the
EGL render-device selection failure intact.

The unresolved accelerated EGL acceptance run must use a configured guest whose compositor
advertises either linux-dmabuf v4 device feedback or `wl_drm`, as a user able to open the
infinigpu nodes. Exit `0`, a renderer containing Zink but no known software renderer, and the
expected readback pixel would prove accelerated pbuffer rendering. Pbuffer `eglSwapBuffers` still
does not prove window-system/KMS presentation: that requires a guest display surface (`vkcube`,
gamescope, or equivalent), DRM master, and observation of the streamed frame. The project makes no
stronger Phase 2 claim until that evidence exists.

### Phase 3 — Broaden → DXVK / vkd3d-proton  *(Windows apps on Linux guest)*

Grow the faithful op-set per app (descriptor updates, dynamic state, more pipelines). Gate on the
`vulkaninfo` extension list; DXVK stresses BDA/descriptor-indexing/timeline-semaphore — add as demanded.

## Consequences

- **New build surface:** a C Mesa-fork ICD alongside the Rust stack + the C KMD. Bounded to
  `guest/icd/` + a rebasable Mesa branch; rebasing onto newer Mesa tags touches only our ~6 files
  (the runtime API is internal and does churn — the main ongoing cost).
- **No external runtime dependency** at product runtime: the shipped `libvulkan_infinigpu.so`
  statically links Mesa's runtime; no venus/virglrenderer, runs on the current host driver.
- Handle-table + faithful wire built once in Phase 1 pays off for every later app.

## Build harness (no-sudo on this host)

meson/ninja/gcc/bison/flex present. Missing deps resolved without sudo: `mako` via `pip --user`/uv
venv; `libdrm-dev` headers extracted from the `.deb` into a local prefix on `PKG_CONFIG_PATH`;
wayland/x11/glx/gallium disabled in a minimal configure (`-Dvulkan-drivers=infinigpu
-Dgallium-drivers= -Dplatforms=... -Dglx=disabled`). See `guest/icd/build.sh`.

## References

- Spike ledger: [`../spikes/venus-nvidia-a5000.md`](../spikes/venus-nvidia-a5000.md)
- 3D accel ADR (venus-path, now superseded for the product path): [`3D-ACCEL-IMPLEMENTATION.md`](3D-ACCEL-IMPLEMENTATION.md)
- Mesa Vulkan runtime: https://docs.mesa3d.org/vulkan/index.html · dispatch · base-objs · graphics-state
- Vulkan-Loader driver interface: https://github.com/KhronosGroup/Vulkan-Loader/blob/main/docs/LoaderDriverInterface.md
- Crib sources (tag mesa-25.0.7): `src/virtio/vulkan/{meson.build,vn_icd.c}`, `src/gallium/frontends/lavapipe/lvp_device.c`
