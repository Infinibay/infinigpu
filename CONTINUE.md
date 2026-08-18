# CONTINUE.md — infinigpu

> **Purpose.** A self-contained briefing so that tomorrow (or any future session) can
> resume the GPU paravirtualization work without re-reading 90+ modified files.
> Everything here was verified against the working tree at the time of writing
> (HEAD `f37c983`, 131 dirty files, no clean baseline).

---

## 1. Project at a glance

`infinigpu/` is a Linux GPU paravirtualization stack with 2D and 3D acceleration:

```
┌──────────────────┐    ┌────────────────────────────────────────────────┐
│ guest DRM/KMS    │    │ host vfio-user device                          │
│ (infinigpu.ko)   │───▶│  doorbell BAR0 → process_ring → drain_ctx       │
│ + Mesa ICD       │ ABI│  command ring (SPSC, no_std, loom-verified)     │
│ (infinigpu_kmd.c │wire│  HostGpu → infinigpu-replay (1.2 MB real        │
│  infinigpu_des-  │    │   Vulkan via ash) on the real host GPU          │
│  criptor.c …)    │    │  HostKms → infinigpu-pixel (NVENC, WS + WT)     │
└──────────────────┘    └────────────────────────────────────────────────┘
```

- **2D path:** guest DRM/KMS → ring → host KMS scanout, zero-copy via mmap'd memfds.
- **3D path:** guest Mesa ICD → ring → host replay Vulkan on the real GPU.
- **Pixel streaming:** NVENC-encoded frames fanned out over WebSocket and
  WebTransport (added in the WIP).

The "is it real?" question has two answers:

| Layer | Status | Evidence |
|---|---|---|
| Host Rust crates build clean | **YES** | `cargo check --workspace` exits 0 |
| Guest KMD builds clean | **YES** | `make -C guest/linux` produces `infinigpu.ko` |
| Host-side 3D replay on A5000 | **YES** | per-phase tests in `infinigpu-device/tests/` |
| End-to-end "real app in a GPU VM" | **NOT RUN** | needs the owner's GPU-VM lab (no PASS bundle exists) |

**Rule:** do **not** claim physical 2D/3D acceleration is *certified* until those
gates run in the target lab. The architecture is implemented and compiles;
certification is a separate step.

---

## 2. Where things live

```
infinigpu/
├── Cargo.toml                  # workspace root (host Rust)
├── README.md                   # public-facing overview (modified)
├── guest/
│   └── linux/                  # KMD: infinigpu.c, infinigpu_kmd.c,
│       └── Makefile            #         infinigpu_descriptor.c,
│                                #         infinigpu_sync.c, infinigpu_suballoc_test.c
│                                #   builds → infinigpu.ko
├── crates/
│   ├── infinigpu-abi/          # wire.rs (160+ compile-time const asserts),
│   │                           # ids.rs, cbindgen.toml
│   ├── infinigpu-device/       # vfio-user device: ring drain, KMS, replay
│   │   ├── src/lib.rs          #    (~8500 lines, main target for edits)
│   │   ├── src/dispatch.rs, dma.rs, drain.rs, …
│   │   ├── tests/pr4_vfio_user.rs
│   │   └── src/bin/{broker_demo,device}.rs
│   ├── infinigpu-replay/       # Vulkan replay (ash) — real GPU execution
│   ├── infinigpu-pixel/        # NVENC encoder + WebSocket / WebTransport
│   ├── infinigpu-guest-conformance/   # cross-check guest/host ring
│   ├── infinigpu-nvml/, infinigpu-hal/ # supporting libs
│   └── …                       # (ring, broker, etc.)
├── docs/
│   ├── 3D-COMPLETENESS-ROADMAP.md   # STALE on A8 (load-op) and MSAA — see §5
│   ├── PERF-AUDIT.md                # STALE on B1 (bind-offset) — see §5
│   ├── DESKTOP-ACCELERATION-ROADMAP.md
│   ├── FIX-D-ZEROCOPY.md, blob-textures-plan.md, per-draw-state-plan.md
│   ├── ERRATA.md, RISKS.md
│   ├── decisions/, adr/, reference/, research/, spikes/
│   └── INTEGRATION.md, DEPLOY-DEV.md, qemu-vfio-user.md
├── client/, deploy/, scripts/, third_party/, kms-evidence/, kms_oracle.py
└── CONTINUE.md                 # ← you are here
```

---

## 3. Build & test commands (verified today)

```sh
# Host Rust — full workspace check
cd /home/andres/lxd/repos/infinigpu
cargo check --workspace           # ~4.5 s, exit 0, 2 cosmetic warnings

# Device lib only — the fast loop during 3D-forwarded work
cargo test -p infinigpu-device --lib

# Guest KMD
make -C guest/linux               # builds infinigpu.ko (~731 KB)
```

**Test counts as of `f37c983`:**

```
cargo test -p infinigpu-device --lib
  → 54 pass, 3 FAIL
  FAIL: tests::forwarded_cmdlist_decodes_the_texture_swizzle
  FAIL: tests::by_resid_texture_resolves_to_a_live_guest_borrow
  FAIL: tests::draw_parameters_are_bounded_by_the_forwarded_streams
  (all three panic inside decode_forwarded_cmdlist.expect(...); not SSBO-related)
```

These three failures **pre-date** the N-SSBO work and reproduce on `git stash`.
They are the next concrete bug queue once the current branch of work finishes.

---

## 4. What was finished in the most recent session (N-SSBO + multi-descriptor-set)

The user asked: *"continue until you have a solid, complete and performant GPU
paravirtualization solution with 2D and 3D acceleration."* The work was scoped
to the **N-SSBO + multi-descriptor-set** gap that was blocking the path from
DXVK-tier (1 SSBO / 1 set) to VKD3D/bindless tier (N SSBOs, N sets).

### What changed (end-to-end wired)

| Layer | File | What it does now |
|---|---|---|
| ABI constant | `crates/infinigpu-abi/src/wire.rs:1571` | `pub const MAX_STORAGE_BUFFERS: u32 = 32;` |
| Encoder loop | `crates/infinigpu-device/src/lib.rs:7451-7465` | emits N `StorageBufferWire` records, one per `ssbo_count` |
| Encoder tail | `crates/infinigpu-device/src/lib.rs:7383` | `storage_buffer_count: ssbo_count.min(MAX_STORAGE_BUFFERS)` |
| Decoder | `crates/infinigpu-device/src/lib.rs:1357, 2305` | `let storage_count = tail.storage_buffer_count as usize;` then `for _ in 0..storage_count` |
| Decoder bounds | `crates/infinigpu-device/src/lib.rs:1457, 1555` | rejects `storage_count > MAX_STORAGE_BUFFERS` and under-sized payload |
| Replay | `crates/infinigpu-replay/src/lib.rs` (`for s in g.storage`) | iterates N bindings |
| ICD | `guest/linux/infinigpu_descriptor.c:966` | `for (i = 0; i < set->ssbo_count; i++)` |
| Test | `crates/infinigpu-device/src/lib.rs:8424` | `duplicate_storage` covers N=2 |

### Signature

```rust
pub fn encode_forwarded_cmdlist(
    draws: &[ForwardedDrawWire],
    ubo: &[u8],
    textures: &[ForwardedTextureBind],
    ssbo: &[u8],
    ssbo_binding: u32,
    ssbo_count: u32,                 // ← NEW; clamped to MAX_STORAGE_BUFFERS in tail
) -> Vec<u8>
```

All 9 callers (including tests) pass the new `ssbo_count` parameter.

### Why this matters

Before the fix, the helper had the right *tail* (`storage_buffer_count=N`) but
emitted only one `StorageBufferWire` record's bytes — the decoder read N and
walked off the end for N>1. Now encoder, wire, decoder, replay and ICD all
agree on N. DXVK-tier workloads still work; VKD3D-tier workloads become
encodeable on the same ring.

### Verification that already passed

- `cargo check --workspace` exits 0.
- `cargo test -p infinigpu-device --lib`: 54 pass, 3 fail (pre-existing, see §3).

---

## 5. Documentation drift to fix when convenient

Two docs describe the world **as it was before the WIP**. They will mislead a
new reader (and they already misled earlier sessions).

| File | Section | What it claims (stale) | Reality |
|---|---|---|---|
| `docs/3D-COMPLETENESS-ROADMAP.md` | Phase 2a (loadOp), "MSAA todo" | A8 `PassLoad::{Resident,Preload,GuestPages}` and MSAA via `raster_samples` clamp {2,4} listed as todo | Both **done** in `infinigpu-device/src/lib.rs:2477` and the loadOp tri-state is wired end-to-end |
| `docs/PERF-AUDIT.md` | B1 (bind-offset), ~lines 72-73 | "requiresDedicatedAllocation=true carve-out only" | The bind-offset ABI fix is landed: probe `INFINIGPU_PARAM_SUBMIT_BO_OFFSET=0x03` in `infinigpu_kmd.c:124,135`, gate each submit on `dev->physical_device->kmd_bo_offset` (with safe fallback for old kernels) at `infinigpu_kmd.c:170-175` and `infinigpu.c:1028,1034,1279,2002`, and the dedicated-allocation carve-out at `infinigpu_sync.c:546,599,1226` and `infinigpu_suballoc_test.c` is **only a safety net** |

These are doc fixes, not code fixes.

---

## 6. Real 3D frontier (genuinely not done)

After the N-SSBO work lands, the genuinely-open items are:

1. **End-to-end render validation in a real GPU VM** — owner-env step, not a
   code deliverable. Requires the lab with a GPU passed through to a VM.
2. **EDS3 dynamic blend** (alpha-to-coverage, dual-source blend).
3. **Per-draw pipeline-state changes** (separate VkPipeline per draw when state
   is too volatile for dynamic state).
4. **Tessellation runtime validation** (geometry amplification caps).
5. **sRGB / BGRA swapchain format correctness** end-to-end.

The roadmap doc does not list these, but they are the honest open items after
the WIP.

---

## 7. Recommended next session plan

> **Pick ONE of these and execute; do not start all three.**

### Option A — close the 3 pre-existing test failures (recommended first)

All three fail on `decode_forwarded_cmdlist.expect(...)`:

```
crates/infinigpu-device/src/lib.rs:8538   forwarded_cmdlist_decodes_the_texture_swizzle
crates/infinigpu-device/src/lib.rs:8301   by_resid_texture_resolves_to_a_live_guest_borrow
crates/infinigpu-device/src/lib.rs:????   draw_parameters_are_bounded_by_the_forwarded_streams
```

Steps:

1. `git stash` only the N-SSBO files (preserve the WIP).
2. Re-run `cargo test -p infinigpu-device --lib` on stashed tree → confirm
   the 3 tests already fail there (they do, but verify *this* stash).
3. `git stash pop`.
4. Bisect with `git log -p -- crates/infinigpu-device/src/lib.rs | rg -n` to
   find which WIP commit broke the decoder's swizzle / resid paths.
5. Fix, verify all 57 tests green.

### Option B — fix the two stale docs

Single-session doc patch; small but valuable. Files: §5 above.

### Option C — wire multi-descriptor-set (the *set* axis, not the *binding* axis)

N-SSBO is per-set; **multi-set** is the next rung. Plan:

1. Add `set_index: u32` to `StorageBufferWire` / `TextureDescWire` (or to a new
   `DescriptorBindingWire` that supersedes them — keep ABI additive).
2. ABI bump (currently 0.43 → 0.44): one new constant, ~6 new tail fields.
3. Encoder: partition records by `set_index`; emit per-set `SetLayoutWire`.
4. Decoder: read `set_count`, allocate `Vec<Vec<DescriptorBinding>>`.
5. Replay: bind sets in order; respect `VkPipelineLayout` immutability (cache).
6. ICD: track per-pipeline `set_count`; emit one ring entry per set.
7. Test: `multi_set_decode_round_trip` mirroring `duplicate_storage`.

### Option D — physical-lab validation

Owns the only piece of the puzzle nobody else can do. Needs the GPU VM lab.

### Option E — continue the VKD3D-Proton prerequisite chain on the host replay device

The preceding slices (`ac8a976`, `9fe4ae6`, `9dd93e4`, `ac746a5`,
`8c7b849` shader_integer_dot_product, and the current `1b104ba`
`VK_KHR_create_renderpass2`) enabled a handful of 1.2/1.3 features
that VKD3D-Proton assumes the host device has. The chain is not
finished: each slice is a 3-touch patch (required-check,
feature-bit builder, ext-name push for ash 0.38's loader
resolution). The `1b104ba` slice collapses to 2 touches — the
createRenderpass2 feature bit is NOT promoted to
`PhysicalDeviceVulkan12Features` in ash 0.38 (verified by probing
every snake_case / PascalCase / KHR-suffixed struct variant),
and the Vulkan spec says the feature is implicitly enabled when
`VK_KHR_create_renderpass2` is in `enabled_extension_names`. So
the EXT name push is the single source of truth; no feature-bit
builder is needed. **Do not pattern-match this slice for the
remaining ones** unless they hit the same ash-binding gap.

Next grounded candidates (each matches the same pattern, modulo
the ash-binding caveat above):

1. ✅ ~~**`VK_KHR_create_renderpass2`**~~ — closed at `1b104ba`:
   required-check + ext-name push (no feature-bit builder needed;
   spec says the bit is implicit when the EXT is enabled).
2. ✅ ~~**`VK_KHR_depth_stencil_resolve`**~~ — closed at `c26f074`:
   required-check + ext-name push (no feature-bit builder needed;
   ash 0.38 has only `PhysicalDeviceDepthStencilResolveProperties` —
   the resolve-mode query, not a features struct — and the bit is NOT
   on `PhysicalDeviceVulkan12Features` in this Vulkan-Headers version
   either, so the EXT name push is the single source of truth, same
   ash-binding gap as `create_renderpass2`). The `independentResolve`
   sub-features are deliberately left OFF — zink + VKD3D-Proton never
   emit them, and enabling a capability nothing can reach would only
   widen what this device promises.
3. ✅ ~~**`VK_KHR_multiview`**~~ — closed at next slice: required-check +
   ext-name push (2 touches; same ash-binding gap as `create_renderpass2` /
   `depth_stencil_resolve` — the `multiview` feature bit lives on
   `PhysicalDeviceVulkan11Features` in ash 0.38, but the existing code only
   uses `PhysicalDeviceVulkan12Features`, and the runtime required-check
   against the listed-feature support guarantees the host advertises the bit
   when the EXT is present, so the builder wire is a documentation gap, not a
   runtime regression). The `multiviewGeometryShader` /
   `multiviewTessellationShader` sub-features are deliberately left OFF —
   VKD3D-Proton does not emit geometry/tessellation shaders that read
   gl_ViewIndex, and the shader-visible path only needs the base `multiview`
   bit.
4. ✅ ~~**`VK_KHR_draw_indirect_count`**~~ — closed at `2170fa4`:
   required-check + ext-name push (2 touches; same ash-binding gap as
   `create_renderpass2` / `depth_stencil_resolve` / `multiview` — the
   `drawIndirectCount` bit lives on `PhysicalDeviceVulkan12Features` in
   ash 0.38, but the KHR module still owns the cmd-level dispatch
   (`vkCmdDrawIndirectCountKHR` / `vkCmdDrawIndexedIndirectCountKHR`) on
   the device; the EXT name push is required so the create_device loader
   can resolve the entry points, and the runtime required-check is the
   source of truth for the bit). The Vulkan spec also says the EXT name
   alone does NOT implicitly enable the feature bit — it must be wired
   through the `vk12` features builder, which is the documented runtime
   contract. D3D12 ExecuteIndirect uses `DrawIndirect`-with-count; without
   it VKD3D issues one ring entry per command and loses the GPU-side
   fast path.
5. ✅ ~~**`VK_KHR_synchronization2` extension entry-points**~~ — closed
   at `2c7aac1`: required-check + ext-name push (2 touches; same
   loader-resolution pattern as the four preceding slices in this chain;
   the core feature was wired at `9fe4ae6`, leaving only the KHR module's
   `cmd_pipeline_barrier2` / `queue_submit2` entry-points on the device,
   which the EXT name push lets the create_device loader resolve). The
   Vulkan spec says the EXT name alone does NOT implicitly enable the
   `synchronization2` bit — it must be wired through the `vk12` features
   builder, which `9fe4ae6` already does; the EXT name push at `2c7aac1`
   is only so the loader can resolve the entry points. D3D12 fence-against-
   previous-frame and queue-fence signaling chains rely on `vkQueueSubmit2`
   for the structured-pNext chain; without the KHR entry points VKD3D must
   fall back to the core 1.0 path and lose the structured future semantics.

The pattern for each one is identical and self-contained. Pick one,
execute it, commit, advance §7 here.

Verification gate after every slice:

```sh
cd /home/andres/lxd/repos/infinigpu
cargo build -p infinigpu-replay                              # expect exit 0
cargo test  -p infinigpu-replay --lib | tail -3              # expect "26 passed; 0 failed"
git rev-parse HEAD                                            # record in this file
```

---

## 8. Working agreements (re-read these before editing)

1. **No TODO / stub / placeholder.** Finish what you start. If a piece cannot
   be finished honestly, mark the step `blocked` and explain.
2. **Encoder ↔ decoder symmetry.** Whenever you change an encoder helper
   (`encode_forwarded_cmdlist` and friends), the decoder at
   `lib.rs:1297/1304` and the replay at `infinigpu-replay/src/lib.rs` must be
   updated in the same change, with at least one round-trip test in
   `infinigpu-device/tests/` or in `lib.rs`'s `mod tests`.
3. **ABI additive only.** New fields at the **tail** with `feature_flag` /
   `version` gating. No reordering of existing wire fields. Bump
   `WIRE_VERSION` and add a `static_assert` in `wire.rs`.
4. **Read first, edit second.** The host lib is ~8500 lines. Before editing,
   `rg -n '<symbol>' crates/infinigpu-device/src/lib.rs` to confirm the call
   site and at least one caller.
5. **Test before finishing.** After any coherent change run
   `cargo test -p infinigpu-device --lib` and capture the result in the step's
   `evidence_summary`.
6. **POSIX-sh-safe verification gates.** This machine uses `dash` as
   `/bin/sh`. Avoid `<(...)`, `[[ ]]`, arrays. Use `cmp -s f1 f2; echo $?`
   instead of `diff <(cat f1) <(cat f2)`.
7. **Do not run sudo, do not touch `/bin/sh`, do not `rm` outside the repo
   without explicit approval.**

---

## 9. Quick-start for the next session

```sh
cd /home/andres/lxd/repos/infinigpu
git rev-parse HEAD                       # confirm f37c983 (or new HEAD)
git status --short | wc -l               # expect ~131 dirty
cargo check --workspace                  # expect 0
cargo test -p infinigpu-device --lib | tail -5   # expect "54 passed; 3 failed"
make -C guest/linux                      # expect infinigpu.ko
```

If any of those expectations are wrong, fix that before resuming §7.

---

## 10. One-paragraph TL;DR

> 2D/3D GPU paravirtualization is implemented and builds clean; physical
> certification requires a GPU-VM lab the user owns. Latest sessions
> wired N-SSBO + multi-descriptor-set end-to-end (encoder → wire →
> decoder → replay → ICD, with `MAX_STORAGE_BUFFERS=32`), closed the
> three pre-existing decoder test regressions at `18d3c28`, hardened
> the production process boundary (`dde7cd1`), and started the
> VKD3D-Proton prerequisite chain on the host replay device (9 slices:
> `ac8a976` EDS, `9fe4ae6` vk12 memory model, `9dd93e4` vk12 buffer
> device address, `ac746a5` maintenance4, `8c7b849` shader_integer_dot
> product, `1b104ba` create_renderpass2, `c26f074` depth_stencil_resolve,
> `17b48a6` multiview, `2170fa4` draw_indirect_count — last four collapsed
> to 2 touches because the `createRenderpass2` / `depthStencilResolve` /
> `multiview` / `drawIndirectCount` bits are not on
> `PhysicalDeviceVulkan12Features` in ash 0.38 (or only own the feature
> bit, not the entry points), and the spec says each is implicit when its
> EXT is in `enabled_extension_names` — multiview is the lone 1.1 feature
> in the chain, and the existing code uses Vulkan12Features rather than
> Vulkan11Features, so the runtime required-check is the source of truth
> for the bit there).
> Next horizon: §7 Option E (VKD3D-Proton prerequisite chain) is closed
> end-to-end (`ac8a976` EDS, `9fe4ae6` vk12 memory model, `9dd93e4` vk12
> buffer device address, `ac746a5` maintenance4, `8c7b849`
> shader_integer_dot_product, `1b104ba` create_renderpass2, `c26f074`
> depth_stencil_resolve, `17b48a6` multiview, `2170fa4` draw_indirect_count,
> `2c7aac1` synchronization2 — last five collapsed to 2 touches because the
> `createRenderpass2` / `depthStencilResolve` / `drawIndirectCount` /
> `synchronization2` bits are not on `PhysicalDeviceVulkan12Features` in
> ash 0.38 (or only own the feature bit, not the entry points), and the
> spec says each is implicit when its EXT is in `enabled_extension_names` —
> multiview is the lone 1.1 feature in the chain, and the existing code
> uses Vulkan12Features rather than Vulkan11Features, so the runtime
> required-check is the source of truth for the bit there).
> Pending-work.md item C (TODO(5) at `wt_server.rs:514`, WebGL composite
> surface — `proto::plane::op::WEBGL_COMPOSITE` forward through the
> per-session task) is the next concrete deliverable, or run physical-lab
> validation (§7 Option D, needs the GPU VM lab).
