# Zero-copy blob-referenced textures — implementation plan

**Goal:** unblock item-6 gate 4 (DEVICE_LOST). A forwarded compositor submit inlines every sampled
texture's full pixels (`infinigpu_sync.c:554-576`), so one 1080p window texture (8.3 MiB) blows the guest
kernel's 1 MiB `IGPU_FWD_MAX_PAYLOAD` contiguous-DMA staging cap (`guest/linux/infinigpu.c:601/628-630`)
→ `-EINVAL` → the ICD manufactures `VK_ERROR_DEVICE_LOST` (`infinigpu_sync.c:280/306`). The cap can't be
raised (PCI device, one `dma_alloc_coherent`, MAX_ORDER ~4 MiB, no CMA). Fix: forward textures by
**reference** (a host-mapped guest-page blob), not by value — the same zero-copy path scanout already uses.

Root cause + evidence: `docs/DESKTOP-ACCELERATION-ROADMAP.md` item 6, gate 4. Confirmed NOT a GPU fault
(zero NVIDIA Xid, device server logs no error).

## Locked design decisions

- **D1 — per-image blob.** New guest uAPI ioctl `DRM_IOCTL_INFINIGPU_REGISTER_BLOB(gem_handle, offset,
  size) → res_id`, reusing a bind-less split of `igpu_resource_register` (`infinigpu.c:685-739`) that emits
  `CREATE_BLOB` + `ATTACH_BACKING{MemEntry{dma_obj->dma_addr + offset, size}}` on ring2 but NOT
  `SET_SCANOUT_BLOB` and NOT the 4-slot fbcache. `res_id` is cached on `infinigpu_image` (per sub-region,
  since zink sub-allocates many images from one `VkDeviceMemory` at distinct `mem_offset`s — the
  `dma_addr + mem_offset` MemEntry makes the blob cover exactly the texture, so no offset field is needed
  on the wire). Registered lazily on first sampled use; `RESOURCE_DESTROY` on image free.
- **D2 — wire Option A (20 bytes, backward-checkable).** Add `sampler_flags` bit
  `PIXELS_BY_RESID = 1 << 5` (bits 0-4 taken: LINEAR/REPEAT/CLAMP_TO_BORDER/BORDER hi/lo). When set,
  `TextureDescWire.data_len` is reinterpreted as a `u32 res_id` and the texture contributes ZERO bytes to
  the trailing inline-pixel region. `TextureDescWire` stays 20 bytes → every size/offset `_Static_assert`
  (C: `abi_conformance.c:76-79`, `infinigpu_forwarded.c:25`) and Rust `layout_asserts` (`lib.rs:91-93`)
  are unchanged. Mirrors the proven `CursorUpdate.shape_ref` + `SHAPE_BY_RESID` precedent (`wire.rs:112`).
- **D3 — host Tier B (staging copy from mapped blob).** In `submit_vulkan`/`textures_view`
  (`infinigpu-device/src/lib.rs:405-427,1983`), for a `PIXELS_BY_RESID` texture, resolve
  `res_id → ResourceTable::get(res_id).backing[0].addr → DmaTable::host_ptr(addr, w*h*bpp)` (new helper
  `resource_host_slice(res_id, off, len) -> Option<&[u8]>`, composed exactly like `present_resource_flush`
  :1786-1792) and point `Texture.rgba` at that live guest-page slice. The existing
  `alloc_resident_texture` staging copy + `TexCache` + descriptor write path is UNCHANGED — only where
  `rgba` points changes. This removes the ring payload (the blocker); one host-side CPU copy remains.
  **Tier A** (import guest pages as `VK_EXT_external_memory_host` `VkDeviceMemory`, alias a LINEAR SAMPLED
  image, zero copy — mirror `import_guest_buffer` replay:5323-5384) is a follow-up perf step, deferred:
  needs NVK LINEAR-sampled + `minImportedHostPointerAlignment=4096` sub-page-offset verification.
- **D4 — ABI version.** `ABI_MINOR` (`ids.rs:73`) is STALE at 13 while the wire is really at 0.16
  (`TextureDescWire.format`, `VulkanWorkload.color_format`). Reconcile to 16, then bump to **17** for this
  feature; update the `abi_version()==0x0000_00XX` assert (`lib.rs:131-137`). Guest ICD and host
  device-server are built + deployed together here, so no runtime negotiation is required for validation;
  the bump is hygiene. (If skew ever matters: the `PIXELS_BY_RESID` bit is NOT ignore-safe — an old host
  reads `data_len=0` → empty texture — so a real `negotiated_minor >= 17` gate would be needed. Out of
  scope for first light.)
- **D5 — cache.** Keep the content-addressed `TexCache` (`content_hash`, `tex_key` replay:1222/1273) as-is
  for first light; the per-frame re-hash of an 8 MiB texture is CPU cost, not a blocker. Switching
  `tex_key` to O(1) `(res_id, generation)` is a follow-up perf step (the code's own Tier-4 TODO, :1214).

## Security / correctness invariants (must hold)
- Host reads texture bytes only through `DmaTable::resolve` (fail-closed, bounds-checked) via a
  `ResourceTable` backing addr the guest supplied through `ATTACH_BACKING` (coverage-validated
  `sum(len) >= size`). A bad addr fails the resolve → fall back to the 1×1 placeholder, never OOB.
- Validate `w*h*bpp <= blob.size` in `resource_host_slice` before the GPU sees it (dims from the wire are
  untrusted).
- Blob-texture imports/mappings must be dropped on DMA remap (hook the existing
  `forget_all_guest_imports`, replay:5464) and on `RESOURCE_DESTROY`, so a freed/re-created blob can't be
  sampled through a stale mapping.
- Single-segment backing only (contiguous CMA GEM). Multi-segment scatter is a later rung (host already
  parses it, `dispatch.rs:64-86`, but `present_resource_flush`/the new helper handle `[seg]` only).

## Status (2026-07-23): steps 1–5 DONE + validated offline; only step 6 (deploy) remains
Commits on `main` (local): `dca1d71` (wire ABI), `2e6aa35` (host decode+resolve + conformance test),
`627220b` (guest kernel ioctl), `42aab31` (guest ICD). Every layer builds/tests green WITHOUT touching
the VM: `infinigpu-abi` 9 tests (abi_version 0x0E), `infinigpu-device` 44 tests, the
`c_cmdlist_encoder_pixels_by_resid_decode` conformance test (C↔Rust wire proven), the kernel module
compiles vs 6.14 headers, and the ICD links into the Mesa substrate. The host change is
backward-compatible (the by-resid branch only fires when `PIXELS_BY_RESID` is set, which the old ICD
never does), so a new host device-server can run against the current old-ICD guest unchanged. Remaining:
deploy BOTH sides on ABI 0.14 (host device-server rebuild + guest DKMS kernel reload + ICD push) and
flip the guest to zink, then live-validate the desktop renders on the A5000 (needs a human at the screen).

## Build order (each step independently checkable)
1. **Wire ABI** (`crates/infinigpu-abi`): add `sampler_flags::PIXELS_BY_RESID`; doc the `data_len`↔`res_id`
   reuse on `TextureDescWire`; reconcile+bump `ABI_MINOR`; update asserts; regen C header
   (`scripts/gen-abi-header.sh`); mirror the flag in `guest/icd/infinigpu_forwarded.h`. Struct size
   unchanged → `cargo build` + existing asserts pass. ← host-only, no guest deploy.
2. **Host decode + resolve** (`crates/infinigpu-device`): `resource_host_slice` helper; branch the
   `decode_forwarded_cmdlist` texture loop (:750-788) to carry `res_id` (skip the `data_len==w*h*bpp`
   check + inline carve when the bit is set); resolve in `submit_vulkan`/`textures_view`. ← host-only.
3. **Interop test** (`infinigpu-guest-conformance`): drive the C encoder with a `PIXELS_BY_RESID` texture
   through the real Rust decoder + a stub ResourceTable; assert the resolved bytes match. ← proves the
   wire C↔Rust with NO guest VM. Milestone: de-risks everything before the kernel-reload deploy.
4. **Guest kernel** (`guest/linux/infinigpu.c` + `guest/include/infinigpu_drm.h`): `REGISTER_BLOB` ioctl +
   uAPI struct + bind-less `igpu_resource_register` split + res_id destroy on free. DKMS rebuild + module
   reload (stop gdm → rmmod/insmod → start gdm; or reboot).
5. **Guest ICD** (`guest/icd/infinigpu_{memory,image,sync,kmd}.c`): lazy `REGISTER_BLOB` on first sampled
   use, cache `res_id` on `infinigpu_image`, `RESOURCE_DESTROY` on free; in the `infinigpu_sync.c:566-611`
   gather set the bit + res_id and skip the `memcpy` into `texpix` (shrinking `texpix_len`); keep the 1×1
   placeholder branch for unmapped/SMOKE(`drm_fd<0`, `gem_handle==0`) fallback.
6. **Deploy + live-validate**: push ICD, reload kernel module, enable zink in guest `/etc/environment`.
   Prove GPU render: HOST device-server log `3D: replaying Vulkan workload` + advancing `present(dmg)` +
   zero drmModeAddFB errors + **zero DEVICE_LOST**. ← ping the user for eyes on the desktop.
