# infinigpu guest Vulkan ICD

Our own thin Vulkan **ICD** (Installable Client Driver) so guest apps drive the A5000 through
the infinigpu device instead of falling back to lavapipe (CPU). Full plan + rationale:
[`../../docs/adr/GUEST-ICD-IMPLEMENTATION.md`](../../docs/adr/GUEST-ICD-IMPLEMENTATION.md).

Mesa's Vulkan runtime is static-only / never installed, so there is **no out-of-tree build**.
The driver source lives **here** and is injected into a pinned Mesa checkout as
`src/infinigpu/vulkan/` by `build.sh` — we don't vendor the Mesa tree.

## Status — Phase 0 + Phase 1 implemented

`vulkaninfo` binds the ICD and reports `deviceName = infinigpu (A5000 remote)` (not lavapipe),
and the owner-validated guest triangle test renders through the forwarded Vulkan path. Phase 2 WSI
has reproducible host-side headless coverage; guest KMS/window-system validation remains pending.
The matrix below records exactly what was observed and deliberately does not promote pbuffer or
headless success into a claim about guest scanout.

## Observed WSI / replay / EGL validation ledger

The commands in this section were run from the repository root on the development host. They form a
layered diagnosis: WSI tests the guest ICD and Mesa common WSI; replay tests the host Vulkan
presentation conversion; EGL tests Mesa's device selection and Zink path. A failure in a later row
does not erase an earlier pass, and an earlier pass does not prove a later layer.

### 1. ICD + Mesa headless WSI — observed PASS

```bash
cc -std=c11 -O2 -Wall -Wextra -Werror \
  -I$HOME/.cache/infinigpu/mesa/include \
  guest/icd/infinigpu_wsi_test.c -Wl,-l:libvulkan.so.1 \
  -o /tmp/infinigpu_wsi_test
/tmp/infinigpu_wsi_test --fault-self-test
VK_DRIVER_FILES=$HOME/.cache/infinigpu/mesa/build-infinigpu/src/infinigpu/vulkan/infinigpu_devenv_icd.x86_64.json \
INFINIGPU_SMOKE_ANY_NODE=1 /tmp/infinigpu_wsi_test
```

Observed result: all three commands exited `0`. The injected test printed its final `PASS`; its
intentional negative cases also print `FAIL ...` diagnostics to stderr, but are assertions that the
error remains an error rather than a simulated success. The real WSI run reported four swapchain
images, acquired image `0` with a semaphore, then reported
`tracked present = 0, pResults[0] = 0, released=yes` and `FULL WSI OK`. Thus acquisition and
presentation preserve ownership, pass synchronization objects, propagate both Vulkan result
channels, and only release an image after complete success. This is a Mesa **headless surface** on
the development ICD; it does not exercise guest DRM master, KMS, Wayland/X11, or streamed scanout.

### 2. Host `HostGpu.convert_present` — observed PASS on a real Vulkan GPU

```bash
cargo test -p infinigpu-replay convert_present -- --nocapture
cargo test -p infinigpu-replay tests::convert_present_bgra_on_gpu -- --ignored --nocapture
cargo test -p infinigpu-replay tests::convert_present_strips_row_padding -- --ignored --nocapture
```

Observed result: the first command exited `0` with five geometry-validation tests passed and the
GPU tests filtered/ignored. Each explicit ignored test then exited `0` on this host. They compare
exact output bytes for the ICD's RGBA-to-BGRA conversion and prove that padded input rows are stripped.
The CPU tests reject zero dimensions, `width * 4` overflow, pitch smaller than a packed row, and a
source shorter than `pitch * height` before Vulkan work starts. These tests exercise
`crates/infinigpu-replay/src/lib.rs`; they do not replace the ICD WSI route.

### 3. EGL device selection + Zink — observed external host boundary

Build the staged probe without requiring EGL/GLES development headers:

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

Observed result: compilation exited `0`; the probe exited `1`. Its **first failure** was
`FAIL [DRM open] open(/dev/dri/card0): Permission denied`. The host user is not a member of the
`video` or `render` groups, so the operating-system DRM node permissions are the concrete external
boundary: this machine cannot reproduce Mesa's match against an infinigpu guest node. EGL still
initialized through explicitly selected Mesa, but selected
`GL_RENDERER = llvmpipe (LLVM 20.1.2, 256 bits)`; stage 6 correctly rejected that software fallback.
A control run through native GLVND reached `NVIDIA RTX A5000/PCIe/SSE2` and was also rejected because
it was not Zink. Neither negative result identifies an ICD, WSI, replay, or EGL implementation bug.

### 4. Live-guest windowed EGL boundary — DRM match PASS, compositor capability FAIL

A later run inside the configured VM removed the host-permission ambiguity. The same probe was run
against both infinigpu nodes:

```bash
MESA_LOADER_DRIVER_OVERRIDE=zink ./egl_device_probe /dev/dri/card0
MESA_LOADER_DRIVER_OVERRIDE=zink ./egl_device_probe /dev/dri/renderD128
WAYLAND_DEBUG=1 MESA_LOADER_DRIVER_OVERRIDE=zink eglinfo 2>&1 | tee /tmp/eglinfo-wayland.log
```

Observed result: both probe invocations identified PCI device `0000:00:05.0`, reported
`available_nodes=0x5` (primary plus render), and printed
`drmDevicesEqual(this-fd, list[0]) = 1 MATCH`. This proves that libdrm/Mesa can match the guest
infinigpu device; the earlier host `EACCES` is not the guest failure. The windowed EGL trace then
showed the compositor advertising `zwp_linux_dmabuf_v1` at **version 3** and no `wl_drm` global.
Mesa's Wayland platform therefore left `fd_render_gpu = -1`, could not derive a render-device ID,
and selected the swrast/`wl_shm_pool.create_buffer` fallback instead of a dma-buf Zink path.

This is the first observed external boundary on the live ICD→window-system→EGL route: the running
Wayland compositor does not advertise either linux-dmabuf v4 device feedback or `wl_drm`, which
Mesa needs to select the render GPU. It is not evidence of a failure in ICD swapchain acquisition,
host `convert_present`, or DRM-device matching. Conversely, the separate observed success of
`vkcube --wsi wayland` (180 frames through dma-buf) proves Vulkan-native Wayland WSI, but does not
make the blocked EGL device-selection path succeed.

The unresolved accelerated EGL acceptance run must occur **inside a configured guest whose
compositor advertises a render device**, with the caller able to open the infinigpu nodes:

```bash
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
EGL_PLATFORM=surfaceless MESA_LOADER_DRIVER_OVERRIDE=zink \
  ./egl_device_probe /dev/dri/card0
```

Exit `0`, a `GL_RENDERER` containing Zink but no known software renderer, and a matching readback
would prove accelerated EGL/Zink pbuffer rendering through infinigpu. It still would not prove
window-system/KMS presentation; that requires the WSI test (or a real client such as `vkcube`) on a
guest display surface and observation of the streamed frame.

## Build

Prereqs (no sudo needed — extract from `.deb` into a prefix if not installed): a Mesa **tag
`mesa-25.0.7`** checkout at `~/.cache/infinigpu/mesa`, `meson`/`ninja`/`gcc`, python `mako`, and
`libdrm` on `PKG_CONFIG_PATH`.

```bash
# one-time: clone the pinned Mesa (blobless sparse is enough)
git clone --filter=blob:none --sparse --branch mesa-25.0.7 \
  https://gitlab.freedesktop.org/mesa/mesa.git ~/.cache/infinigpu/mesa
git -C ~/.cache/infinigpu/mesa sparse-checkout set src include bin

# build the driver (injects into Mesa, registers -Dvulkan-drivers=infinigpu, builds)
PKG_CONFIG_PATH=/path/to/libdrm/pkgconfig ./build.sh
```

Output: `~/.cache/infinigpu/mesa/build-infinigpu/src/infinigpu/vulkan/libvulkan_infinigpu.so`
+ `infinigpu_devenv_icd.<arch>.json`.

## Smoke-test on the host

The real infinigpu DRM node only exists inside a guest VM; a bare host has none. Set
`INFINIGPU_SMOKE_ANY_NODE=1` to fabricate a device (no backing fd — Phase 0 renders nothing) so the
whole load → enumerate → create-device → property-query path can be exercised here:

```bash
BUILD=~/.cache/infinigpu/mesa/build-infinigpu
VK_DRIVER_FILES=$BUILD/src/infinigpu/vulkan/infinigpu_devenv_icd.$(uname -m).json \
INFINIGPU_SMOKE_ANY_NODE=1 vulkaninfo --summary   # → deviceName = infinigpu (A5000 remote)
```

Inside the guest (real infinigpu renderD128) drop `INFINIGPU_SMOKE_ANY_NODE`; the name check binds
the actual device. `INFINIGPU_DEBUG=1` traces bring-up.
