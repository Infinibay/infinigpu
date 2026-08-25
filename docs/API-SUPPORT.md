# Graphics API support estimate

This matrix answers “how much OpenGL, Vulkan, and DirectX works today?” without treating an advertised
version as conformance. Percentages are **engineering estimates**, not Khronos/Microsoft certification
scores.

## Denominator

The implementation estimate uses ten equally weighted capability families needed by the project's desktop
and translated-game workloads:

1. device discovery and memory;
2. shaders and graphics pipelines;
3. vertex/index drawing and indirect drawing;
4. textures, copies, and render targets;
5. descriptors and resource binding;
6. synchronization and queue submission;
7. presentation/WSI;
8. compute;
9. advanced graphics (MRT, tessellation/geometry, queries, broad dynamic state);
10. end-to-end application and conformance validation.

A family scores `1` when the repository implements and exercises the intended path, `0.5` when only a
bounded subset is implemented or validation stops at a lower layer, and `0` when no executable guest path
exists. The rounded percentage is the sum divided by 10. This denominator measures fitness for
infinigpu's stated workload; it is **not** the percentage of API commands, CTS cases, extensions, or games.

## Current matrix

| API | Current estimate | How it executes | What the number means | Confidence |
|---|---:|---|---|---|
| **OpenGL 3.1 / OpenGL ES 3.0** | **~70% workload completeness**; **100% of the targeted version-exposure gate** | **Translated:** Mesa Zink turns GL into Vulkan, then the infinigpu guest ICD forwards bounded Vulkan work to host replay. | Device/memory, shaders, draws, textures/FBOs, bounded descriptors, sync, and headless/native-Vulkan WSI foundations exist. GLES 3.0 was measured in-guest; project notes also record the GL 3.1 floor. The discount covers incomplete advanced state/resource semantics, no independent GL conformance result, and the still-uncertified compositor/KMS streamed path. | **Medium.** Version exposure has live evidence; broad application correctness and physical end-to-end certification do not. |
| **Vulkan 1.3 advertised subset** | **~70% workload completeness** | **Implemented directly:** the custom Mesa ICD records a deliberately bounded Vulkan subset; Rust device decode and `ash` replay execute it on the host Vulkan driver. | Strong coverage exists for discovery/memory, graphics pipelines, vertex/index and multi-draw, textures/render targets, fixed descriptor models, synchronization, and WSI plumbing. Partial credit reflects fixed wire limits and lower-layer-only WSI evidence; compute, complete advanced graphics semantics, CTS, and complete Vulkan are not claimed. | **Medium-high for implemented slices; low for full Vulkan.** Native builds and focused host/ICD tests are extensive, but the README explicitly excludes complete Vulkan certification. |
| **DirectX 9–11 via DXVK** | **0% end-to-end today**; **~60% host/transport prerequisites** | **Planned translation:** DXVK would translate D3D to Vulkan; there is no native D3D remoting path. | Several Vulkan features and resource paths needed by DXVK are implemented, but the Windows WDDM render miniport and runnable Windows guest Vulkan path do not exist. Therefore no DirectX application can currently use infinigpu hardware acceleration. The prerequisite percentage must not be presented as DirectX support. | **High** for the 0% end-to-end conclusion; **low-medium** for the prerequisite estimate until a DXVK capability probe runs. |
| **DirectX 12 via vkd3d-proton** | **0% end-to-end today**; **~40% host/transport prerequisites** | **Planned translation:** vkd3d-proton would translate D3D12 to Vulkan. | The host replay enables several required Vulkan prerequisites, including synchronization2, multiview, draw-indirect-count, renderpass2, and depth/stencil resolve. Bindless/descriptor indexing, the Windows render driver, and a validated vkd3d-proton guest path remain absent, so actual D3D12 support is zero. | **High** for the 0% end-to-end conclusion; **low-medium** for the prerequisite estimate. |

### Scorecard behind the estimates

`1` = implemented and exercised, `½` = bounded subset or lower-layer evidence, `0` = absent. For the
DirectX rows this scorecard measures **reusable Vulkan prerequisites only**; the missing executable Windows
render path fixes user-visible DirectX support at 0% regardless of the subtotal.

| Capability family | OpenGL via Zink | Vulkan ICD | DXVK prerequisites | vkd3d-proton prerequisites |
|---|---:|---:|---:|---:|
| Discovery and memory | 1 | 1 | 1 | 1 |
| Shaders and graphics pipelines | 1 | 1 | 1 | ½ |
| Vertex/index/indirect drawing | 1 | 1 | 1 | ½ |
| Textures, copies, render targets | 1 | 1 | 1 | ½ |
| Descriptors/resource binding | ½ | ½ | ½ | 0 |
| Synchronization/queues | ½ | 1 | ½ | ½ |
| Presentation/WSI | ½ | ½ | ½ | ½ |
| Compute | 0 | 0 | 0 | 0 |
| Advanced graphics | ½ | ½ | ½ | ½ |
| End-to-end/conformance evidence | 1 | ½ | 0 | 0 |
| **Subtotal** | **7/10** | **7/10** | **6/10** | **4/10** |
| **User-visible support** | **~70% estimate** | **~70% estimate** | **0% today** | **0% today** |

The OpenGL end-to-end point reflects the measured in-guest version/execution evidence, not CTS. Vulkan
gets half a point because focused guest/host paths run but complete physical GPU-VM certification and CTS
do not. These judgment calls are intentionally visible so future evidence can change a row rather than
silently changing a headline.

## Evidence and boundaries

- [`README.md`](../README.md#what-works-today) documents the working Linux DRM/KMS, host replay, and
  streaming stack, while its certification boundary explicitly excludes complete Vulkan and Windows/D3D.
- [`guest/icd/README.md`](../guest/icd/README.md#status--phase-0--phase-1-implemented) records ICD loading,
  an owner-validated guest Vulkan triangle, reproducible headless WSI, native-Vulkan Wayland success, and
  the remaining EGL/compositor and guest-scanout boundaries.
- [`docs/DESKTOP-ACCELERATION-ROADMAP.md`](DESKTOP-ACCELERATION-ROADMAP.md#9-broaden-render-gl-2130--gles-2030--done--livevalidated-20260723)
  records live in-guest OpenGL ES 3.0 exposure and the format, MSAA, and render-to-texture work behind it.
- [`docs/3D-COMPLETENESS-ROADMAP.md`](3D-COMPLETENESS-ROADMAP.md#implementation-status-updated-as-phases-land)
  inventories implemented vertex/index drawing, command lists, depth, push constants, textures, UBOs,
  bounded multi-texture/SSBO handling, dynamic state, and WSI, together with remaining wire limits.
- [`CONTINUE.md`](../CONTINUE.md#real-3d-frontier-genuinely-not-done) lists the remaining real-3D frontier
  and states that physical end-to-end GPU-VM certification has not run in the current evidence bundle.
- [`docs/ROADMAP.md`](ROADMAP.md#phase-3--windows-hardware-3d-the-frontier) places the Windows WDDM render
  miniport, DXVK, and vkd3d-proton in a future phase; the public README labels the existing Windows code a
  display-only skeleton.

## Interpretation rules

- “Advertises Vulkan 1.3” or “Zink reports GL 3.1/GLES 3.0” means the loader/version gate is available;
  it does **not** mean the complete specification or CTS passes.
- OpenGL is translated through Zink; DirectX is intended to be translated through DXVK/vkd3d-proton.
  Only Vulkan has a repository-owned guest command implementation today.
- The DirectX prerequisite figures describe reusable Vulkan groundwork, not user-visible DirectX support.
  Until a Windows render driver and an application-level DXVK/vkd3d run exist, DirectX remains **0%**.
- Recalculate these estimates when a capability family gains an end-to-end test; do not increase them from
  extension-name presence or compilation alone.
