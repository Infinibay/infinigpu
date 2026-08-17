# 3D-submit performance audit

Audit of the own-remoting 3D hot path
(`guest ICD → DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED → device server (vfio-user) → NVIDIA Vulkan → DMA writeback`).

> For the **reusable method** behind this audit — how to measure, the traps, the hardware truths, the
> technique menu — see [`MICRO-OPT-PLAYBOOK.md`](./MICRO-OPT-PLAYBOOK.md).

**Public performance gate:** `IG-P60-CADENCE` and `IG-P60-LATENCY` in
[`scripts/capability_gate/GATES.md`](../scripts/capability_gate/GATES.md) require five valid bundles
from the fixed Linux/A5000/QEMU profile. Those bundles must contain fresh-frame IDs, deadlines,
input→display percentiles, drops and queue depths. No such five-bundle set exists yet, so this audit
makes no certified 60 FPS or low-latency claim; `FAIL` or `INFRA_ERROR` enables none.

**Metric that matters:** the *queue tail* (p99/p999) under **multi-VM** load, as a share of the frame
budget — not a single-VM µs mean. **Golden rule:** the data plane is already zero-copy (guest RAM is a
`memory-backend-memfd,share=on` mapped once; the vfio-user socket carries only control; completion is an
8-byte store in the RingIndices page) — do **not** touch it. The dominant cost is per-submit work.

## Load-bearing reframe: the multi-VM mediation layer is inert in production

infinization spawns **one `infinigpu-device` process per GPU VM** (`InfinigpuDeviceServer`), and
`device.rs::main` calls **`serve()`** (not `serve_with_broker()`), which builds a `GpuBroker` +
`SharedGpu` (its own `VkDevice`) + `run_lock` + `VmConfig("vm",1,4096)` **per process**. `serve_with_broker`
(the shared-broker path) is only used by `broker_demo`.

Consequences:
- The `run_lock` (`infinigpu-sched`) is **per-process**, not fleet-global — near-uncontended in prod
  (one ring thread per VM). Findings **6** and **9** are **latent** (only bite once a shared broker is
  adopted); Fix C has ~0 multi-VM benefit as shipped.
- Admission fail-closed + fair-share + VRAM ledger + concurrency caps are **inert** — each process thinks
  it owns the whole GPU at weight 1, so **VRAM overcommit is never rejected** and there is no cross-tenant QoS.
- Real cross-VM interference flows through: N independent `VkDevice`s hammering the one physical GPU with no
  cooperative serialization, NUMA misplacement, CPU contention, and **N× redundant identical pipeline compiles**.

## Findings (all confirmed), ranked by tail impact in the shipped topology

| # | Finding | Symbol | Fix | Status |
|---|---------|--------|-----|--------|
| 1 | Pipeline+shader compile every submit (`PipelineCache::null`, 2× `create_shader_module`) | `HostGpu::render_triangle_inner` (`infinigpu-replay`) | **A** | ✅ done (`INFINIGPU_PIPELINE_CACHE`) |
| — | *(bug)* broker per-process → admission/fair-share/ledger inert | `serve` / `InfinigpuDeviceServer` | shared host-broker | ⏳ owner decision |
| 7 | Doorbell is a synchronous trapped write → inline replay on the socket thread; vCPU parked the whole submit; ioeventfd rejected; guest retires via `udelay` busy-wait, no MSI-X | `Device::bar0_write_u32`/`submit_vulkan`; `infinigpu.c` | **F** (ioeventfd + IRQ) | ⏳ gated on measurement |
| 8 | NUMA not enforced: device server, memfd, CPU-pinning are GPU-node-oblivious | `InfinigpuDeviceServer.ts`, `QemuCommandBuilder.ts`, `CpuPinningAdapter.ts` | **E** | ⏳ gated on measurement |
| 2 | Per-frame Vulkan alloc churn (`RenderScratch` built+dropped each render) | `render_triangle_inner` | **B** (host) | ✅ done (`INFINIGPU_SCRATCH_CACHE`, off) |
| 8 | NUMA (memfd bind + prealloc, device-server membind) | `QemuCommandBuilder.ts`, `InfinigpuDeviceServer.ts` | **E** | ✅ done (`INFINIGPU_NUMA_NODE`, off) |
| 3 | `dma_alloc_coherent(total_len, GFP_KERNEL)` per submit (fragmentation) | `igpu_ioctl_submit_forwarded` (`guest/linux/infinigpu.c`) | **B** (KMD pool) | 📐 designed — needs a guest build/test env (KMD DMA/concurrency) |
| 4 | ICD re-serializes full SPIR-V + malloc/free per submit | `guest/icd/infinigpu_sync.c`, `infinigpu_forwarded.c` | **B** (ICD payload cache) | 📐 designed — guest build/test env |
| 5 | Two CPU copies of the frame (`map`+`to_vec`, then `dma.write`) + a per-frame heap alloc of the whole frame; dma-buf export unused | `render_forwarded_present` / `render_forwarded_zerocopy`; `submit_vulkan` | **D** | ✅ one-copy (dma-write from the readback mapping) **and** ✅ zero-copy (Fix D: GPU DMAs straight into the imported guest scanout — no CPU copy). Zero-copy gated `INFINIGPU_ZEROCOPY_SCANOUT`, GPU core validated on A5000 (p99 −60%, p999 −86% @1080p); needs full-stack validation — see [`FIX-D-ZEROCOPY.md`](./FIX-D-ZEROCOPY.md) |
| 6 | run_lock over the whole compile+render, inline on the trap thread | `GpuBroker::run` (`infinigpu-sched:590`) | **C** | latent (per-process lock) |
| 9 | Token-bucket `thread::sleep` up to 50ms on the inline thread (before the lock) | `GpuBroker::run` (`infinigpu-sched:583`) | yield/async | latent |

### Correctness bugs fixed (2D/3D), on `main`
- `render_clear` / `convert_present_inner` leaked every Vulkan object on error paths → RAII guards.
- ICD `BindBufferMemory2` dereferenced null `mem->map` → guarded.
- KMD `igpu_resource_register` fbcache key omitted `w` → wrong scanout binding on collision → added `w`.
- `present_scanout_damaged` left a partial (torn) update on a mid-rect DMA failure → read-all-then-write.
- 3D render pass lacked the external `SubpassDependency` (color-write → transfer-read) → added (in Fix A).

Resolved: **bind-offset ABI bug** — the render writeback now honours the image's bind offset, matching the
readback path. The fix is the `INFINIGPU_PARAM_SUBMIT_BO_OFFSET=0x03` probe (guest KMD `infinigpu_kmd.c`)
and the per-submit gate on `dev->physical_device->kmd_bo_offset` (with a safe fallback for old kernels that
do not advertise the param). The `requiresDedicatedAllocation=true` carve-out in `infinigpu_sync.c` is now a
**safety net**, not a workaround. Needs full-stack GPU validation to confirm the suballocator / VMA path is
unchanged on a real host.

## Measured impact (RTX A5000, `bench_forwarded`)

`render_forwarded` (builtin triangle, 256×256) latency. Reproduce with
`cargo run --release -p infinigpu-replay --bin bench_forwarded` (see the bin's header for env).

**Single VkDevice** (2000 iters):

| Config | p50 | p99 | submit/s | cache hit |
|--------|----:|----:|---------:|----------:|
| baseline (`INFINIGPU_PIPELINE_CACHE=0`) | 1764µs | 2268µs | 556 | 0% |
| Fix A (pipeline cache) | 1195µs | 1814µs | 818 | 100% |
| Fix A + cached readback | 784µs | 1226µs | 1211 | 100% |
| **Fix A + Fix B + cached readback** | **119µs** | **185µs (−92%)** | **7396 (13×)** | 100% |

**4 concurrent VkDevices on one GPU = the multi-VM tail** (1500 iters each), fleet **worst** p99:

| Config | worst-VM p99 | % of a 60 Hz frame |
|--------|-------------:|-------------------:|
| baseline (cache off) | 3931µs | 23.6% |
| Fix A + cached readback | 3396µs | 20.4% |
| **Fix A + Fix B + cached readback** | **660µs** | **4.0% (−83%)** |

Key findings, confirmed by a per-phase breakdown (`INFINIGPU_BREAKDOWN=1`):
1. Under multi-VM contention the per-submit **allocation** churn (finding #2) dominates — Fix A alone barely
   moves the fleet worst-p99 (the N processes still contend on the driver allocator); Fix B (allocation-free
   hot path) collapses it. Deploy **both**.
2. The frame **readback copy** was ~72% of a small single-VM frame (221µs for 256 KB) because the readback
   buffer was HOST_COHERENT → write-combined/**uncached** on NVIDIA. Switching it to **HOST_CACHED** (+
   invalidate) cut the copy to ~32µs (−86%) and roughly halves the multi-VM tail again.
3. After those, the remaining single-VM cost is `submit + fence-wait` (~78µs GPU round-trip). Most of that
   is the **sleep+wakeup context switch** of a blocking `vkWaitForFences`, not GPU work — a short spin on
   `vkGetFenceStatus` before blocking removes it (fence-spin, below) without the larger async-submit change (Fix F).

Render output validated identical to the reference (`render_forwarded_matches_builtin`) with all of the above.

### Fence-spin (context-switch elimination)

`HostGpu::wait_fence` spin-polls `vkGetFenceStatus` for up to `INFINIGPU_FENCE_SPIN_US` µs before falling
back to a blocking `vkWaitForFences`. When the GPU finishes within the window (the common case for a small
frame), it skips the ~50–80µs sleep/wakeup entirely. All three readback paths (default 3D, `render_clear`,
`convert_present`) and the Fix-B cached path route through it. Measured on the A5000 (`bench_forwarded`,
256×256, 3000 iters), single VkDevice:

| Path | spin | p50 | p99 | submit/s |
|------|-----:|----:|----:|---------:|
| default (scratch off, alloc-bound) | 0 | 750µs | 1225µs | 1273 |
| default | 100µs | 739µs | **870µs (−29%)** | 1345 |
| **Fix B (scratch on)** | 0 | 145µs | 160µs | 7806 |
| **Fix B** | **100µs** | **78µs (−46%)** | **84µs (−48%)** | **12502 (+60%)** |

The win is largest on the cheap Fix-B path, where the fence-wait is the dominant remaining cost — p99 falls
to **84µs = 0.5% of a 60 Hz frame**. Multi-VM: at 4 VMs the win narrows (worst p99 637→588µs) because the
shared GPU is genuinely busy so the spin usually times out and blocks; at 12 VMs oversubscribed (48-CPU host)
it still helps slightly (2145→1979µs) with no regression. **Caveat:** the spin busy-waits, so on a
CPU-oversubscribed host (VMs > cores) it steals cycles a vCPU could use — hence **default 0 (off)**; enable a
small value (50–100µs) on well-provisioned hosts. Render validated identical with spin on.

### One-copy present (Fix D, host half)

The frame used to be copied **twice** on the CPU: `render_forwarded` `map`+`to_vec`'d the GPU readback into
an owned `Frame` Vec (copy 1 + a per-frame heap alloc of the whole frame), then the device `dma.write`'d that
Vec into the guest scanout (copy 2). `HostGpu::render_forwarded_present` takes a `present: FnOnce(&[u8])`
closure and calls it **once, on the persistent readback mapping, while the cache mutex is held**, so the
device copies straight readback→guest — **one copy, zero per-frame allocation**. It rides the Fix-B scratch
cache (which owns the persistent mapping); with the cache off it falls back to the old render-then-present
(unchanged 2 copies). The win scales with frame size — negligible at 256×256 (fixed overheads dominate,
both copies are cache-hot), decisive at desktop resolutions:

| Res | Path | p50 | p99 | p999 | submit/s |
|-----|------|----:|----:|-----:|---------:|
| 1080p (8 MB) | 2-copy | 3041µs | 3453µs | 9147µs | 324 |
| 1080p | **1-copy** | **2077µs (−32%)** | **2489µs (−28%)** | **3528µs (−61%)** | **471 (+45%)** |
| 720p (3.5 MB) | 2-copy | 1365µs | 1655µs | 3427µs | 725 |
| 720p | **1-copy** | **1110µs (−19%)** | **1180µs (−29%)** | 3124µs | **943 (+30%)** |

**4 VkDevices @1080p (the multi-VM tail):** worst-VM **p99 11816→7658µs (−35%)**, worst **p999 14475→11439µs
(−21%)**, and the per-VM latency distribution **collapses from a wild 5.4–11.8 ms spread to a tight, fair
~7.35 ms** across all VMs. The 2-copy path `mmap`/`munmap`s an 8 MB Vec every frame → page-fault tail spikes
**and** unfairness (one VM raced ahead while the others starved); removing the alloc makes the tail both lower
and predictable. Render validated identical (`render_forwarded_matches_builtin`).

### Where the time is now (phase attribution — the micro-opt surface is exhausted)

After Fix A + Fix B + one-copy present + fence-spin, a per-phase breakdown at **1080p** (`INFINIGPU_BREAKDOWN=1`)
shows only two phases matter; the rest are noise:

| Phase | Solo | 4-VM | Notes |
|-------|-----:|-----:|-------|
| setup | ~8µs | ~8µs | mutex + SPIR-V hash + lookups — **0.4%**, flat under load |
| record | ~22µs | ~23µs | ~11 command-buffer calls — **~0.5%**, flat under load |
| **gpu(submit+wait)** | **~1.29ms** | **~3.92ms (3×)** | dominated by the **8 MB device→host readback DMA over PCIe** + GPU exec; the 3× growth is shared-GPU contention |
| **copy (present)** | **~1.0–1.15ms** | **~0.88ms** | **99.98% CPU memcpy** (8 MB, cache-cold ≈ 7 GB/s); the per-frame `vkInvalidateMappedMemoryRanges` is **216 ns** (a noop on NVIDIA); per-process, does not grow under contention |

So every cheap lever is spent — allocation churn (Fix B), the second CPU copy (one-copy present), the
fence-wait context switch (fence-spin), and the compile (Fix A) are all gone; `setup`+`record`+`invalidate`
are together **<1.5%** and not worth touching. The two remaining costs are **structural**, and each maps to
one of the already-designed architectural fixes:

- **`gpu` (1.3–3.9 ms)** → **Fix F (async submit)**: overlap frame N+1's GPU work with N's readback+copy so the
  PCIe DMA and the copy are hidden behind the next submit. Under multi-VM it is ultimately GPU-contention-bound
  (a shared broker + real serialization is the QoS lever, not a micro-opt).
- **`copy` (~1 ms pure memcpy)** → **Fix D (zero-copy)** — **IMPLEMENTED + core-validated.** Import the guest
  scanout host pointer via `VK_EXT_external_memory_host` and `cmd_copy_image_to_buffer` **straight into guest
  RAM**, removing both the CPU memcpy *and* the intermediate readback buffer. Shell-validated on the A5000
  (byte-identical render + p99 −60%, p999 −86%, ×2.4 throughput @1080p); gated `INFINIGPU_ZEROCOPY_SCANOUT`,
  pending only full-stack (real guest) validation. See [`FIX-D-ZEROCOPY.md`](./FIX-D-ZEROCOPY.md).

`gpu` still needs the owner's host + a decision (async submit / shared broker). This was the honest stop line
for shell-*measurable* micro-opts; Fix D turned out to be shell-*validatable* (import a page-aligned host
buffer standing in for guest RAM), so it got implemented and measured rather than just designed.

## Post-audit fixes (multi-agent 3D-accel audit)

A follow-up 5-lens audit (completeness / host correctness / micro-opts / guest / ABI) surfaced a **live**
throttle that no `bench_forwarded` run could see (the bench drives `HostGpu` directly, bypassing the broker):

- **Token-bucket throttle capped every production VM (fixed).** `GpuBroker::run_timed` debits the render's
  **wall-clock** and refills only 200 ms of GPU-time per wall-second (`infinigpu-sched:185`), so a GPU-bound VM
  was hard-capped at **~20% GPU duty** and slept up to 50 ms **on the vfio-user doorbell-drain thread** (parking
  the vCPU). The bucket enforces *cross-tenant* share, but the shipped topology is **one device process per VM**,
  so it only ever throttled the lone VM it was meant to protect — and under multi-VM it debited
  contention-inflated wall-clock as "usage", amplifying the very tail this audit targets. Fixed: a new
  `BrokerConfig.throttle_enabled` (default on for the shared broker + tests) is set **off** in the per-process
  `broker_config_from_nvml`, so a single-tenant broker never back-pressures its VM (`throttle_disabled_never_blocks_a_lone_vm`).
- **Fix B (`INFINIGPU_SCRATCH_CACHE`) promoted to default-on** — the audit's largest measured win; render
  validated identical on the A5000 with it default-on and with `=0`.
- **Zero-copy fallback + alignment (fixed).** `submit_vulkan` now falls back to the one-copy present (and latches
  zero-copy off) if an import/zero-copy render fails, instead of dropping the frame forever; and
  `supports_zerocopy_scanout` requires `minImportedHostPointerAlignment ≤ 4096` so an import can't reference a
  page past the device-validated region.
- **`memoryOffset` writeback landmine (interim fix).** The guest ICD now advertises `requiresDedicatedAllocation=true`
  so images bind at offset 0 — the host writeback ignores `memoryOffset` while the read paths honor it, which
  would silently corrupt any sub-allocated (VMA) image. Full fix (thread `memoryOffset` through the ioctl) tracked
  in [`3D-COMPLETENESS-ROADMAP.md`](./3D-COMPLETENESS-ROADMAP.md).

3D-accel **completeness** (vertex/index buffers, descriptors/UBO/textures, multi-draw, depth, formats) is a
separate feature track — see [`3D-COMPLETENESS-ROADMAP.md`](./3D-COMPLETENESS-ROADMAP.md).

### Creative micro-opts (both opt-in, both measured)

Two ideas beyond the standard fixes, attacking metrics *adjacent* to the steady-state tail (which is now
architecture-bound: shared broker + async submit):

- **Idle-frame elision** (`INFINIGPU_ELIDE_UNCHANGED`) — skip the whole submit for a byte-identical repeat frame
  (own-remoting forwards the complete input, so identical payload ⇒ the buffer already holds the pixels). Under
  mixed multi-VM load, eliding idle VMs' redundant frames frees the shared GPU and lowers the *active* VMs' tail.
  Hash cost ~0.5–3µs for typical payloads vs a ~1.3ms submit; keyed per scanout_addr (double-buffer safe),
  fail-safe, invalidated on any other scanout write. End-to-end win is workload-dependent (idle-heavy = high).
- **Shared on-disk `VkPipelineCache`** (`INFINIGPU_PIPELINE_CACHE_FILE`) — one blob shared across VM processes,
  warm-starting pipeline creation from other VMs / prior boots (the N× redundant-compile cost). Measured on the
  A5000 (first-render latency, single pipeline): **~6.3× faster (10ms → 1.6ms) even with the NVIDIA driver disk
  cache on** — the driver cache warms the shader *compile*, this warms the *pipeline-object* creation the driver
  cache doesn't cover (they're complementary); ~8.5× (22ms → 2.7ms) with the driver cache off. A real app
  (hundreds of DXVK pipelines) compounds this into the boot-storm cost. Always correct; helps cold-start /
  first-frame, not the steady-state tail.

## Desktop-fluidity audit (2026-07-25) — the live GNOME session, end to end

The audit above measures the **render hop in isolation** (`bench_forwarded` drives `HostGpu` directly).
This one measures the **live compositor**: a real GNOME session on the A5000, instrumented on both sides,
under a scripted window-drag workload. It answers a different question — *why is the desktop not fluid* —
and the answer is not in the render hop.

### New instrumentation

| Where | Flag | What it reports |
|-------|------|-----------------|
| **Guest ICD** (`guest/icd/infinigpu_perf.{c,h}`) | `INFINIGPU_ICD_PERF=1` (`_EVERY`, `_BUDGET_US`) | Per-stage histograms of the submit path *inside the guest*: `submit(total)`, `gap(idle)`, `segment`, `loadpass`, `vtxpack`, `idxcheck`, `texgather`, `gather_other`, `serialize`, **`IOCTL(host)`**, `scratch_bo`, the CPU blits. Plus counters (segments/draws/indices/vtx+tex+SPIR-V+payload bytes, blob register vs cache hit, first/last-in-pass) and a **per-workload-kind** table keyed on render-target geometry. Windowed: each report covers the interval since the last one. |
| **Device server** (`crates/infinigpu-device/src/profile.rs`) | `INFINIGPU_PROFILE=1` | Extended: new `preload` hop (the LOAD-segment guest-RAM read), the whole **2D present half** (`p_read`/`p_swizzle`/`p_encode`), a per-workload-kind table, and counters (elided, zerocopy, preloads, payload/texture bytes, pipeline hit/miss, resident-texture hit/miss). |
| **Replay** (`crates/infinigpu-replay/src/lib.rs`) | `INFINIGPU_BREAKDOWN=1` | Split further: `setup(preload)`, `record(resources, cmdrec)`, `gpu(submit, fence_wait)`, `copy(memcpy, invalidate)`. |

All three are off by default and cost one predictable branch when off. The ICD probe is the load-bearing
one: the device server replays **inline on the vfio-user callback thread with the guest vCPU parked**, so
the blocking `SUBMIT_FORWARDED` ioctl measured from the guest *is* the entire host round trip as the
application experiences it — the true boundary.

### Measured: scripted window drag, 2850 `vkQueueSubmit` / 5993 forwarded segments

Per `vkQueueSubmit` (≈ one compositor frame). **60 fps budget = 16 667 µs.**

| Stage | µs/submit | % of submit | p50 | p95 | p99 | max |
|-------|----------:|------------:|----:|----:|----:|----:|
| **`submit(total)`** | **15 329** | 100% | 50µs | 33.3ms | 50.0ms | **149ms** |
| ├ **`IOCTL(host)`** (host round trip) | **13 804** | **90.0%** | 6.0ms | 16.7ms | 22.0ms | 126ms |
| ├ `gather_other` | 64 | 0.4% | 50µs | 100µs | 100µs | 308µs |
| ├ `vtxpack` (vertex repack) | 51 | 0.3% | 20µs | 50µs | 50µs | 578µs |
| ├ `texgather` | 20 | 0.1% | 10µs | 20µs | 20µs | 408µs |
| ├ `serialize` (wire encode) | 9 | 0.1% | 5µs | 5µs | 5µs | 740µs |
| └ `idxcheck` + `loadpass` | 2 | 0.0% | — | — | — | 14µs |

**The entire guest-side gather+serialize is 146 µs = 0.95 % of the frame.** It is not the problem, and no
amount of ICD micro-optimization moves the desktop. 90 % of the frame is one blocking ioctl.

Fan-out: **2.10 segments per submit** (max 50), of which **2.01 are 1920×1080 full-screen composites** —
98.6 % of all segment time. A 1920×1080 segment costs **p50 6.0 ms, p99 22.0 ms, max 126 ms**.

### Where the 6 ms per 1080p segment goes

`bench_forwarded` at 1920×1080, one-copy present (the production path), same GPU, VM idle:
**p50 2 202 µs, p99 3 263 µs**. With `INFINIGPU_BREAKDOWN=1` that 2.2 ms is **53 % the 8.3 MB present
memcpy, 44 % the fence wait, ~3 % everything else** (`setup` 10µs, `cmdrec` 47µs, `queue_submit` 19µs,
`resources` 0.2µs, `invalidate` 0.2µs). Zero-copy (`INFINIGPU_ZEROCOPY_SCANOUT=1`) takes it to
**p50 1 336 µs, p99 2 023 µs (−39 % / −38 %)**.

So **~3.7 ms per segment is host work outside the render hop.** Two counters name it:

1. **By-resid textures are re-read out of guest RAM on every segment: 8.18 MiB per frame / 3.89 MiB per
   segment** (`tex_resid_bytes`), while `tex_bytes` (pixels actually on the wire) is **0**. ABI 0.14
   forwarding by `res_id` keeps the pixels off the wire, but `Device::resolve_resid_textures` →
   `read_resource_pixels` still materialises every one of them into an owned `Vec` per submit — a
   `resize`-with-zero **plus** a `DmaTable::read`, i.e. **two full passes** over the texture, ~7.8 MiB of
   memory traffic per segment. It happens *before* `infinigpu-replay`'s resident-texture cache is
   consulted, so the cache can never save it.
2. **The LOAD preload allocates and zeroes a whole frame.** 25 % of segments are `first_in_pass`; each
   does `vec![0u8; w*h*4]` (8.3 MB mmap + zero-fill) + a full `dma.read` + a full copy into the readback
   mapping — the exact "large allocations are syscalls in disguise" pattern the playbook warns about.

Independent confirmation from `/proc`: the device server's vfio-user thread burns **4.6–6.8 ms of CPU per
forwarded submit** (44–50 % of a core) during the drag, and QEMU burns another 5.4–17 ms/submit of vCPU
time in the KMD's `udelay(100)` retire poll. **The host round trip is CPU-bound, not GPU-bound.**

### Frame-budget verdict

| Stage | Fits in 16.7 ms? |
|---|---|
| Guest ICD gather + serialize (146 µs) | ✅ 0.9 % |
| Host render hop alone (2.2 ms, or 1.3 ms zero-copy) | ✅ 13 % |
| **Host round trip as the guest sees it (13.8 ms mean, 22 ms p99 per 1080p segment)** | ❌ |
| **A whole compositor frame (15.3 ms mean, 33 ms p95, 50 ms p99, 149 ms max)** | ❌ **92 % of budget at the mean; 3× over at p99** |

Observed end to end: **~30 `vkQueueSubmit`/s during a drag; 12–20 presented fps** (device log
`present(dmg)` over sustained interaction). Target is 60 fps / <50 ms; the p99 frame alone is 50 ms.

### Ranked by measured cost

1. **By-resid texture re-read per segment — 3.89 MiB/segment, ~7.8 MiB of memory traffic, ~1.5 ms.**
   Cache the resolved pixels host-side keyed by `res_id` + a generation/dirty stamp, or hand the blob's
   guest pages to the uploader without an owned `Vec`. Biggest single lever, and it is pure waste.
2. **The 8.3 MB present memcpy — 53 % of the render hop.** `INFINIGPU_ZEROCOPY_SCANOUT` already removes
   it and is measured at −39 % p50 / −38 % p99 at 1080p; it is implemented and gated off pending
   full-stack validation. Turning it on is the cheapest real win available.
3. **2.01 full-screen 1080p segments per frame.** Pass residency already avoids the writeback for
   mid-pass segments, but each segment is still a full doorbell + decode + texture resolve + submit +
   fence round trip. Fewer, fatter segments (per-draw state inside one submit) attacks the multiplier.
4. **The LOAD preload's whole-frame alloc+zero+read on 25 % of segments (~4 ms when it fires).**
   Reuse a persistent preload buffer; skip the zero-fill (`dma.read` overwrites it).
5. **The synchronous trapped doorbell + `udelay(100)` retire poll** (finding #7 above) — now quantified:
   5.4–17 ms of vCPU CPU burned per submit. Real, but rank it after the memcpy work.

Not the problem, measured: guest ICD gather/serialize (0.95 %), the index-overrun scan (0.0 %), the
pipeline cache (99.3 % hit), inline texture bytes on the wire (0), the sub-allocated scratch-BO detour
(0 segments took it), H.264 encode / WebSocket / viewer decode (owner-confirmed fluid on video).

## Segment batching (ABI 0.24) — one guest render pass, one ioctl, one fence

**The target.** After two rounds of optimisation the live 1080p segment cost 3 407 µs as the guest sees it
(`IOCTL(host)`), of which 2 594 µs is the host hop and ~813 µs is guest/KMD per-ioctl overhead. The
structural multiplier on top of that is **8.15 segments per guest render pass** — the ICD cuts a pass on
every state change, and ABI 0.18 residency already spared a mid-pass segment its guest-RAM read and its
write-back, but each segment was still its **own submission**.

**What is actually fixed per submission** (live `INFINIGPU_BREAKDOWN=1`, all render-target sizes):

> ⚠️ **DO NOT RE-QUOTE THE µs/segment COLUMN BELOW AGAINST ANYTHING BATCHED.** These are *pre-0.24
> single-segment* figures. Two instrumentation bugs, both found and fixed in
> [Descriptor arena](#descriptor-arena--stop-allocating-vulkan-objects-per-segment), mean there was
> never a valid batched counterpart to compare them with:
> 1. **The batch path never printed the breakdown line at all** — the report lived inline in
>    `render_forwarded_cached_present`, so the moment ABI 0.24 sent every live submit through
>    `render_forwarded_batch_present`, the line stopped being emitted on a running desktop (the live
>    log had `INFINIGPU_BREAKDOWN=1` and *zero* breakdown lines).
> 2. **The batch fold divided by the segment count twice** — it pre-divided each value by `n` *and*
>    advanced `count` by `n`, so every batched figure would have read ~8× low.
>
> In particular `resources = 1 142 µs` is **segment 0 of a single-segment submit**, not a per-segment
> mean of a batch. The fixed instrumentation reports both: `resources` (segment 0, unchanged, for
> continuity) and **`res_all`** (every segment — what a batch actually pays).

| phase | µs/segment | fixed per SUBMISSION? |
|---|---:|---|
| `setup` (incl. preload staging) | 214 | no |
| `record` → `resources` (geometry upload + descriptor pool/UBO allocs) | 1 142 | **no** — per-segment state |
| `record` → `cmdrec` | 38 | no |
| `gpu` → `submit` + `fence_wait` | **710** | **yes** |
| `copy` (present memcpy) | 172 | no (write-back segments only) |
| guest/KMD: `dma_alloc_coherent` + `copy_from_user` + doorbell trap + `udelay(100)` retire poll | **~813** | **yes** |

So ~1 520 µs of a 3 407 µs segment is paid *for being a separate submission*, and it is multiplied by
8.15. That is the term batching deletes.

**Note the surprise, because it changes what to do next:** the earlier `bench_forwarded` attribution
("44 % fence wait") does not hold for the live compositor. `resources` — per-segment `vkAllocateMemory` +
`vkCreateDescriptorPool` + the geometry/texture cache key hashes — is **50 %** of a segment and is
*not* fixed per submission. Batching cannot touch it; killing the per-segment descriptor/UBO allocation
churn is the next lever, and it is bigger than what batching removes.

> ⚠️ *That "50 %" is the same pre-0.24 number as the table above and carries the same warning.* The
> conclusion it drove — go kill the per-segment allocation churn — was still the right call, and the
> arena work below did it. But the **magnitude** was never verified against a batched baseline, and
> when the fixed instrumentation finally reported one, the split inside `resources` turned out to be
> ~74 % **`content_hash` over by-resid texture pixels**, not the Vulkan allocations. See
> [Descriptor arena](#descriptor-arena--stop-allocating-vulkan-objects-per-segment).

**Design.** A new op, `vk_op::FORWARDED_CMDLIST_BATCH`, whose payload is
`[VulkanWorkload][ForwardedBatchTail][u32 seg_len[]] … [sub-payload]…` — each sub-payload a **complete,
unmodified** `FORWARDED_CMDLIST`/`_LOAD` payload at a 4-aligned offset, carrying its own op word (its own
load-op and its own `pass_flags`) and its own tail. The host decodes each with the unmodified
single-segment decoder and records them into ONE command buffer between one `begin_command_buffer` and
one `end_command_buffer`, submits once and waits one fence; only the last segment writes back. The outer
header owns `width`/`height`/`scanout_addr` because that is what the guest KMD patches (it sees one
ioctl, one target BO) — sound because a batch is one residency window, hence one attachment.

*Rejected alternative — pipelining the fence instead of batching.* It attacks strictly less: the guest
would still issue N ioctls, N `dma_alloc_coherent`s and N doorbell traps (~813 µs each), so it leaves the
larger half of the fixed cost on the table. It is also **harder** to make correct, needing N command
buffers + N fences + deferred destruction of each segment's descriptor pool and mesh, where batching
needs one of each. Batching subsumes it: N segments in one command buffer is one fence by construction.

**Invariants, each enforced rather than assumed** (guest `infinigpu_batch_*`, `guest/icd/infinigpu_sync.c`):
1. **Never across a pass boundary.** The batch closes at `last_in_pass` and flushes immediately. Crossing
   would put pass A's write-back and pass B's guest-RAM preload in one command buffer, and B would
   preload bytes the host has not written back yet.
2. **Never across an intervening op.** The ordered replay flushes before every upload/copy/image-copy and
   before the draw-less CPU clear, so record order is preserved without relying on "a copy cannot appear
   mid-pass" staying true.
3. **Inside what the KMD can stage.** Cut when the next segment's *worst-case* encoded size would cross
   `INFINIGPU_ICD_BATCH_BYTES` (default **2 MiB** — order-9, the allocation order this driver already
   runs at; the KMD's hard cap is 4 MiB / order-10). Measured payload is ~381 KiB/segment, so the default
   holds ~5 segments.
4. **Excluded, kept on the single-segment wire:** a sub-allocated image (`mem_offset != 0`, its scratch
   detour reads the payload's leading op word), the bufferless `FORWARDED` op, and a batch of one (shipped
   as a bare single-segment payload — the pre-0.24 wire byte for byte).

**Flags:** `INFINIGPU_ICD_BATCH=0` (guest) disables it exactly — every segment ships alone, byte-identical
to ABI 0.23; `INFINIGPU_ICD_BATCH_BYTES` / `INFINIGPU_ICD_BATCH_MAX` tune the cut.

**Control counters — read these before believing any per-segment mean.** Guest: `ioctls`, `batches`,
`batched_segments`, `batch_cut_budget`, `batch_cut_full`, plus the payload composition (`idx_bytes`,
`ubo_bytes`, `ssbo_bytes`). Host: `batches=N (segs=M, M/N per batch)` on the profile counters line.
`segments / ioctls` is the batching factor; without it a falling per-segment latency cannot be told apart
from having fewer segments.

**Correctness net:** `forwarded_batch_matches_sequential_segments_on_gpu` renders a 3-segment pass both
ways on the A5000 and requires the two frames to be **bit-identical**; the C↔Rust interop tests prove a
batched segment is byte-for-byte the segment sent alone and that `split_forwarded_batch` fails closed
(all-or-nothing) on every malformed header.

### First live run: a GPU MMU fault, its root cause, and the finding underneath it

The first batched deploy rendered the desktop and a GTK4 window correctly, batched at **7.18
segments/batch**, and then at ~40 s the A5000 raised
**`Xid 31 — MMU Fault, ENGINE GRAPHICS GPCCLIENT_PE_0, FAULT_PTE ACCESS_TYPE_VIRT_READ`**, after which
every submit returned `VK_ERROR_DEVICE_LOST`.

**Root cause (mine, introduced by batching).** `get_or_upload_geometry` bulk-drained the geometry cache
*inline*, on the insert that crossed its cap, under the written assumption *"this frame binds only the
mesh we are about to insert."* True while one submit meant one mesh; false for a batch, which records N
segments into one command buffer before submitting any. Segment *i*'s cache miss freed the vertex/index
buffers segments 0…*i−1* were already recorded to bind, so the submit's vertex fetch read freed device
memory — exactly the engine and access type in the Xid. Fixed by hoisting the eviction to `trim_geom_cache`
at frame start, which is the discipline `trim_tex_cache` already documented; `reserve_pipeline_room`
closes the same hole in the (evict-all) pipeline cache. **The rule is now uniform: no GPU-resource cache
may free anything between the first record and the fence.**

Guarded by `batch_survives_a_geometry_cache_eviction_mid_record` (8 distinct meshes,
`INFINIGPU_MAX_CACHED_GEOM=2`). Verified to have teeth: with the inline eviction restored it fails with
**32 640 of 65 536 bytes differing** — note it did *not* fault at that size, it silently rendered wrong
pixels, which is the worse of the two outcomes and the reason the test asserts bit-identity rather than
"it didn't crash."

**The finding underneath it — the payload is ~99 % index bytes.** The new composition counters say
`idx_bytes` = **1 048 576 B per segment, exactly**, out of a 1 056 228 B payload. The ICD forwards the
**whole bound index buffer** from its bind offset (`ilen = ((total_size - ibuf_offset)/istride)*istride`)
on **every segment**, however few indices the draws actually touch — so zink's 1 MiB streaming index
buffer is re-sent 8× per render pass, through a guest `malloc`, the KMD's contiguous
`dma_alloc_coherent` + `copy_from_user`, and the host decode.

This throttles batching directly: at ~1 MiB/segment the 2 MiB batch budget holds **one** segment, and
`batch_cut_budget` fired on essentially every add once the workload warmed up (7.18 segments/batch during
boot → 1 afterwards). **Forwarding only the index range the draws reference is now the top-ranked lever:**
it is ~99 % of every payload, the ICD's fail-closed overrun scan already computes that exact range, and
batching cannot deliver its designed win until the payload fits a batch.

## Index span — stop forwarding the whole index buffer on every segment

**The waste.** The guest ICD forwarded the entire bound index buffer, from its bind offset to the end,
on **every segment**:

```c
ilen = (uint32_t)((iavail / istride) * istride);   /* iavail = ib->total_size - cmd->ibuf_offset */
```

zink hands out one large streaming index buffer and sub-allocates each draw inside it, so the new
composition counters measured that at **1 048 576 B per segment — 99.3 % of the whole forwarded
payload** (`ubo_bytes` ≈ 240 B, `ssbo_bytes` 0), re-sent ~8× per render pass through a guest `malloc`,
the KMD's physically-contiguous `dma_alloc_coherent` + `copy_from_user`, and the host decode. It also
throttled ABI 0.24 batching to one segment per batch: a 1 MiB segment does not fit a 2 MiB budget twice.

**The fix.** Forward only `[min(first), max(first + count))` over the segment's INDEXED draws, in
elements, and rebase each indexed draw's wire `first` into that span.

**No wire change was needed, and that is the point.** `DrawCmdWire::first` has always meant "offset into
the forwarded index data"; that data merely used to start at element 0. The host binds the forwarded
buffer at offset 0 and passes `first` as `firstIndex`, so shipping a sub-range with a rebased `first` is
exactly equivalent. `vertex_offset` is untouched — it biases the fetched VERTEX index, not the position
in the index buffer — and a NON-indexed draw's `first` is a vertex index in a different index space, so
it is forwarded verbatim.

**One number, three consumers.** `idx_lo` is computed once and drives (a) the forwarded pointer/length,
(b) the fail-closed overrun scan's element addressing, and (c) the wire rebase — so the scan cannot end
up validating bytes the host never receives. The scan already decoded exactly this range; it was reused
rather than re-derived.

Edge cases handled: a `count == 0` draw is skipped by the span's `min` (it reads nothing and would widen
the span for free) and its wire `first` is clamped so the subtraction cannot wrap; the span is clamped to
the elements the buffer actually holds, the same boundary the scan stops at; 16- and 32-bit strides go
through the same element→byte conversion. Draws with **disjoint** ranges yield one min/max span covering
the gap — never less than the draws need, and `idx_full_bytes` vs `idx_bytes` is the counter that says
whether that is ever pathological in practice.

**Correctness:** `forwarded_index_span_rebase_matches_the_whole_buffer_on_gpu` renders the same draw both
ways on the A5000 (whole buffer + original `firstIndex` vs. rebased span + `firstIndex` 0) for **both**
`u16` and `u32`, and requires bit-identity. The fixture's leading 300 index elements point at a
differently-coloured decoy triangle, so a missing or wrong rebase draws the decoy — a frame that still
looks plausible — and the test asserts the drawn colour too, so the equivalence cannot pass vacuously.

### Measured together (live GNOME drag, A5000) — index span + segment batching

Same `measure.sh` workload as the `pre24` baseline. **Read the batching factor first: the win is fewer
submissions carrying the same segments, not fewer segments.**

| control counter | pre24 | after |
|---|---:|---:|
| segments | 7 384 | 7 468 |
| segments per render pass | 8.15 | 8.72 |
| **SUBMIT_FORWARDED ioctls** | **7 384** | **856** |
| **segments per batch** | 1 | **8.82** (ceiling 8.72/pass) |
| `batch_cut_budget` / `batch_cut_full` | — | **0 / 0** |
| index bytes per segment | 352 146 (`idx_full_bytes`) | **18.7** |
| payload bytes per segment | 380 826 | **61 020 (−84 %)** |

The segment count is unchanged (+1 %); the ioctl count fell **8.6×**. With the index span removing 99.995 %
of the index traffic, the 2 MiB batch budget never cut a batch once — every guest render pass now ships
as exactly one ioctl, one host command buffer and one fence.

| stage | pre24 | after | Δ |
|---|---:|---:|---:|
| `IOCTL(host)` per segment (mean) | 3 406 µs | **2 347 µs** | −31 % |
| `segment` per segment (mean) | 3 556 µs | **2 516 µs** | −29 % |
| **`submit(total)` per compositor frame** | **17 760 µs** | **12 644 µs** | **−29 %** |
| `submit(total)` p95 / p99 / max | 50.0 / 100.0 / 195.8 ms | **33.3 / 33.3 / 103.3 ms** | −33 % / −67 % / −47 % |
| `serialize` per segment | 48.9 µs | 10.8 µs | −78 % |

Device hops, per segment (host window ÷ 9.0 segments per submission, its measured ratio):

| hop | pre24 | after |
|---|---:|---:|
| decode | 42 µs | 15 µs |
| preload | 179 µs | 166 µs |
| **render** | **2 210 µs** | **1 667 µs** |
| dma_write | 159 µs | 148 µs |

**Frame-budget verdict: 107 % → 76 % of the 16.7 ms 60 fps budget at the mean — under budget for the
first time.** The tail is still over (p99 33.3 ms = 200 %, down from 600 %).

**Read the per-SEGMENT percentiles with care and do not quote them as a win.** `IOCTL(host)` is now
recorded once per *ioctl*, so its `n` fell from 7 384 to 856 and its percentiles changed unit. The
per-segment distribution also went bimodal — ~7.8 cheap segments plus the one that carries the batch's
ioctl — which is why `segment` p50 reads 100 µs. The comparable figures are the per-segment **means** and
the per-frame `submit(total)` percentiles, both above.

**Payload composition is now inverted:** vertex gather 55 670 B/segment (91 %), SPIR-V 4 880 B (8 %),
indices 18.7 B, UBO 146 B. The next payload lever is the vertex stream, and after it the SPIR-V re-sent
every segment at a 99.8 % host pipeline-cache hit rate.

**Correctness:** Cogl conformance **41/46** (control 44/46) — the required baseline exactly, with zero
regressions and two tests (`blend-strings`, `depth-test`) newly passing from the uncommitted 0.21/0.22
work. 44 GPU tests green on the A5000. Desktop capture verified: wallpaper, dock, top bar, and GTK4
window content (header bar, buttons, title, text area, caret) all correct. Zero Xid, zero
`DEVICE_LOST`, zero dropped batches across the run.

## Descriptor arena — stop allocating Vulkan objects per segment

**The target.** With batching and the index span landed, `resources` was the largest single item left in
a segment — **1 142 µs, ~50 % of it** — and none of it is GPU work. Per segment the host did:

* one `vkCreateDescriptorPool` + `vkAllocateDescriptorSets`, destroyed after the fence;
* per uniform block, a `vkCreateBuffer` + **`vkAllocateMemory`** + `vkBindBufferMemory` + `vkMapMemory` +
  a ~150-byte memcpy + `vkUnmapMemory`, then `vkDestroyBuffer` + `vkFreeMemory` after the fence — and the
  same again for every *declared but unwritten* binding the seal fills in;
* `content_hash` over every forwarded texture's pixels to build the resident-cache key — **1.93 MiB per
  segment** on the live composite (`tex_resid` ÷ segments), for a lookup that hits **96 %** of the time.

`vkAllocateMemory` is a kernel-level allocation on the NVIDIA driver; a segment did two to four of them
for a few hundred bytes, ~8 segments to a submit.

**The fix — the shape the tree already uses,** applied to the two things that had escaped it:

* **`DescPools`** — persistent `VkDescriptorPool`s, `vkResetDescriptorPool`'d at frame start and allocated
  from during the frame.
* **`BufArena`** — persistent, permanently-mapped `HOST_VISIBLE|HOST_COHERENT` chunks that every UBO and
  SSBO of a submit is bump-suballocated from. The descriptor names `(buffer, offset)` instead of a fresh
  buffer at 0; nothing is created, mapped, unmapped or freed per segment.
* **A shared zero seal.** Every uniform seal points at one process-wide 256-byte zero block. Sound
  *because it is a uniform buffer* — no shader stage can write one, so the zeros stay zeros. A **storage**
  seal deliberately does not share it (a shader may write a storage buffer) and gets its own range.
* **`HashMemo`** — a submit-scoped memo of `content_hash`, keyed by the exact `(address, length)` hashed,
  so a texture or mesh re-sent by several segments of one batch is walked **once per submit** instead of
  once per segment. It is a **local of the render call**, never a field of `HostGpu`: a by-resid texture
  is borrowed from guest RAM the guest can mutate in place, and the window in which those bytes are known
  to be still is exactly one submit (the guest vCPU is blocked in its trapped doorbell ioctl). A memo that
  outlived a submit would return a stale hash and the cache would serve the *previous* image.

**Everything declines rather than fails.** An oversized block, an exhausted cap or a descriptor type the
arena pools do not stock falls back to the historical per-segment allocation, freed after the fence. The
worst case is the old speed, never a wrong pixel. `INFINIGPU_DESC_ARENA=0` forces that path for an A/B on
one binary; `INFINIGPU_ARENA_POOL_SETS` / `INFINIGPU_ARENA_CHUNK_BYTES` exist so the regression test can
force a spill.

**Constraint 1 restated, because this is the third cache to meet it.** *No GPU-resource cache may free —
or recycle — anything between the first record and the fence.* `vkResetDescriptorPool` invalidates every
set allocated from the pool and a rewound bump cursor hands the next segment memory an earlier one is
already recorded to read; a batch records N segments into ONE command buffer, so either mid-batch would be
`trim_geom_cache`'s `Xid 31` bug with a different name. Recycling happens only in `begin_frame_pools()`,
called from exactly where `trim_tex_cache`/`trim_geom_cache` are. A pool that runs out mid-frame **spills
to the next pool** and is never reset.

**Correctness:**

* `descriptor_arena_matches_the_per_segment_allocation_path_on_gpu` renders the same 6-segment pass on two
  `HostGpu`s — `INFINIGPU_DESC_ARENA=0` and `=1` — and requires **bit-identity**. Each band's colour comes
  from its own UBO, so a dropped/misaligned suballocation offset paints a wrong band rather than nothing.
  *Teeth verified:* writing `offset(0)` instead of the suballocated offset fails it with **38 400 of
  65 536 bytes differing**.
* `batch_survives_a_descriptor_arena_spill_mid_record` shrinks the arena below one segment
  (`INFINIGPU_ARENA_POOL_SETS=1`, `INFINIGPU_ARENA_CHUNK_BYTES=256`) so an 8-segment batch spills pools and
  chunks and then falls past both caps, and requires bit-identity with the sequential run. *Teeth
  verified:* rewinding the arena between segments fails it with **40 320 of 65 536 bytes differing — and
  it does not crash**, which is exactly why the assertion is byte equality and not "it survived".
* `hash_memo_returns_exactly_the_walked_hash` pins the memoized `tex_key`/`geom_key` to the unmemoized
  ones. A memoized key that differed by one bit would either miss forever or collide onto another resource.

### Two instrumentation bugs found while measuring this (read before quoting any batched breakdown)

1. **The batch path never printed the breakdown line.** The `INFINIGPU_BREAKDOWN` report lived inline in
   `render_forwarded_cached_present`. Once ABI 0.24 sent every live submit down
   `render_forwarded_batch_present`, the line stopped being emitted on a running desktop — the log has
   `INFINIGPU_BREAKDOWN=1` set and **zero** breakdown lines. Now shared (`Breakdown::report`) and triggered
   on *crossing* a multiple of 1000, since a batch advances the count ~8 at a time.
2. **The batch fold divided by the segment count twice.** It pre-divided each value by `n` *and* advanced
   `count` by `n`, so every batched figure would have read ~8× low. Now the batch adds its whole cost and
   `count` advances by `n`, making `Σ cost / Σ segments` the true per-segment mean — the same convention
   the single-segment path already used.

Consequently **the `resources = 1 142 µs` figure is pre-0.24 single-segment accounting and is not
like-for-like with a batched one.** The comparable measurements are the guest-side per-frame
`submit(total)` percentiles and the device-side per-hop `render`, both from the same `measure.sh`
workload. `resources` (segment 0 only, unchanged) and the new `res_all` (every segment) are reported side
by side so the difference is visible rather than assumed, alongside `hash=<B>/seg` and `memo_hits` as the
control counters for the hashing half, and a `desc arena: sets N pooled / M fallback; buffers …` line on
teardown as the control counter for the pooling half — a high `fallback` means the arena is declining real
work and the win is smaller than the design implies.

### Measured live — and why no speed claim is made from it

The arena shipped in the same deploy as ABI 0.25 (desktop GL 3.1). **That changed the workload so far
that the before/after is not a comparison, and the honest answer is "unattributable".** Both runs are the
same `measure.sh` / `drive.py drag 70`, aggregated over ACTIVE windows only (`agg_active.py`, one idle
window dropped from each, windows are a fixed 50 submits):

| control counter (per segment unless noted) | BEFORE | AFTER | |
|---|---:|---:|---|
| segments | 7 437 | 5 267 | −29 % |
| **segments per batch** | **8.98** | **4.00** | **−55 %** |
| **`SUBMIT_FORWARDED` ioctls** | **829** | **2 109** | **+154 %** |
| draws | 1.00 | 0.80 | |
| **vertex bytes** | **23 616** | **311** | **−98.7 %** |
| payload bytes | 28 933 | 5 357 | −81 % |
| **by-resid texture bytes** | **2.05 MiB** | **3.26 MiB** | **+59 %** |
| UBO bytes | 145.8 | 127.9 | |
| guest `cpu_upload` stage | *absent* | **1 055 × 2 729 µs** | new |

GL 3.1 put GNOME on a different compositing path: essentially no vertex geometry, one big textured quad
per segment, half the segments per batch, 2.5× the ioctls, and a new multi-millisecond guest-side CPU
upload. Timing moved with it (`submit(total)` 11 430 → 14 983 µs/submit; device `render` 15 772 → 12 413
µs per *submission* but 1 532 → 4 339 µs per *segment*). **None of that is attributable to the arena in
either direction.**

**What the falsification counters do say, and they are workload-independent:**

| counter | value | reading |
|---|---:|---|
| `hash` | **4.04 MB/segment** | every by-resid pixel is still walked once per segment |
| `memo_hits` | **19 in 9 002 segments** | the submit-scoped memo is a **measured no-op** here |
| `res_all` | **638 µs/segment** | the true per-segment resource cost (`resources`, segment-0 only, reads 280 µs — the 2.3× under-report the accounting fix exposes) |
| `content_hash` @ 4.04 MB, cold | **471 µs** (8.6 GB/s, measured on this host streaming from DRAM) | **~74 % of `res_all` is the hash** |
| residual | **~167 µs/segment** | everything else: geometry cache, layouts, set allocation, UBO staging, descriptor writes, texture lookups |

**The memo lost, and that is the useful result.** After 0.25 each segment forwards ~0.8 by-resid textures
of ~4 MB each, and each appears **once per submit** — so a per-submit memo has nothing to hit. The
repetition that gives the resident-texture cache its 99.6 % hit rate (`tex_cache 9 535 h / 36 m`) is
**cross-submit**, which the memo may not exploit: those pixels are borrowed guest RAM. Closing it needs
what the earlier ranking already called for — a **guest `res_id` + generation/dirty stamp on the wire**,
turning a 471 µs walk into an O(1) lookup. That is now the single largest item in `resources`.

**The ~167 µs residual is the only evidence the pooling half works, and it is inference, not the counter
that was promised.** A `vkAllocateMemory` on this driver is 50-300 µs and the old path did one per
uniform block per segment plus a pool create+destroy, which 167 µs for *all* remaining resource work is
not consistent with. But **the `desc arena: sets N pooled / M fallback` line was put on `Drop`, i.e. it
only prints at VM teardown** — the same mistake as bug 1 above, one section after documenting it. It
belongs on the periodic breakdown line; until it is moved, capture it from the device log after the next
power-off.

**Frame-budget verdict:** mean 14 983 µs = **90 %** of 16.7 ms (BEFORE 11 430 µs = 69 %); p99 **33 333 µs
= 200 %**, *identical before and after*. p99 is pinned at exactly 2 × 16.667 ms — a missed-vsync stall,
not per-segment cost. **This work moved neither the tail nor (attributably) the mean.** The tail was never
something a per-segment allocation change could reach.

**Correctness:** Cogl **41/46** under gles2 (real failures: `backface-culling`,
`offscreen-texture-formats`, `point-sprite-known-failure`, `wrap-modes`, `pipeline-state-known-failure`) —
the baseline exactly, zero regressions. 42 GPU tests green. Zero Xid, zero `DEVICE_LOST`, zero replay
errors across the run.

**RESOLVED — and it was neither the arena nor zerocopy nor MSAA.** After this deploy the live desktop
composited **black** (wallpaper, dock icons and window content all `(16,16,16)`, panel chrome still
drawing). The arena was correctly exonerated at the time — Cogl held at 41/46 and
`descriptor_arena_matches_on_a_textured_multi_segment_batch_on_gpu` renders the compositor's exact shape
bit-identically with the arena on and off. Two hypotheses that followed were **wrong and are recorded
here so nobody re-runs them**: `INFINIGPU_ZEROCOPY_SCANOUT=0` produced a byte-identical black frame, and
implementing the whole host MSAA path did not fix it either.

The actual cause is a *path change*, not a wrong pixel. Cogl chooses its renderer by walking an ordered
list (mutter `cogl/cogl/cogl-renderer.c:57-65`: GL3, GLES2, NOP) and `cogl-driver-gl3.c` takes the first
that initializes, requiring desktop GL ≥ 3.1. Raising `MaxSamples` to 4 lifted the advertised GL version
past 3.1, which silently migrated gnome-shell off the gles2 driver — our good path — onto the gl3 driver,
which we render wrong (39/92 vs the llvmpipe control's 43/92). Proven by an A/B with the ICD held constant
and only `COGL_DRIVER` moved: `gles2` → correct desktop, `gl3` → the identical black frame.

Fixed by pinning `COGL_DRIVER=gles2` from `guest/linux/install.sh`, which costs nothing (mutter was
already on gles2 at GL 2.1) and leaves full GL 3.1 to Firefox, GTK4 and games. **Unpin only when the gl3
Cogl path reaches parity, and re-verify by LOOKING at a frame** — this failure keeps every log clean and
every submit statistic healthy, which is precisely why it took three wrong hypotheses to find.

## Fix A (done)

`HostGpu` owns a real `VkPipelineCache` + a SPIR-V-hash-keyed memo (`GpuObjCache`) of shader modules, render
passes, and pipelines, reused across submits. The pipeline uses **dynamic viewport+scissor** so one entry
serves every resolution. Bounded fail-closed. Gated by `INFINIGPU_PIPELINE_CACHE` (default on; `=0` restores
the per-submit compile path). **Needs render-validation on the A5000** (GPU tests are `#[ignore]`d).

## How to measure (Phase 2)

Instrumentation is opt-in and zero-cost when off. Set on the **device-server env** (inherited from the backend):

- `INFINIGPU_PROFILE=1` — log p50/p99/p999 per hop (`decode`, `runlock_wait`, `render`, `dma_write`, `total`)
  every `INFINIGPU_PROFILE_EVERY` submits (default 300), plus p99 as a share of `INFINIGPU_FRAME_BUDGET_US`
  (default 16667 = one 60 Hz frame). Also logged on VM teardown.
- Pipeline-cache hit rate is logged every 120 submits (`pipeline cache: N hit / M miss (X% hit)`).

**Before/after Fix A on ONE binary, under N concurrent GPU VMs:**

```
INFINIGPU_PROFILE=1 INFINIGPU_PIPELINE_CACHE=0   # baseline: compile every submit
INFINIGPU_PROFILE=1 INFINIGPU_PIPELINE_CACHE=1   # Fix A
```

Compare the `render` and `total` **p99** (and its % of frame). Expect `render` p99 to collapse in steady
state and the cache hit rate to approach 100%.

### All perf flags (each independent; default off unless noted; A/B on one binary)

| Flag | Fix | Effect |
|------|-----|--------|
| `INFINIGPU_PIPELINE_CACHE` (default **on**) | A | Cache pipelines/shaders across submits; `=0` restores per-submit compile |
| `INFINIGPU_SCRATCH_CACHE` (default **on**) | B (host) | Reuse per-(w,h) image/memory/framebuffer/readback (persistent map); `=0` restores the per-frame-alloc path. Needs pipeline cache on |
| `INFINIGPU_NUMA_NODE=<n>` (infinization) | E | Bind guest RAM + device-server CPU/mem to the GPU's NUMA node + prealloc |
| `INFINIGPU_FENCE_SPIN_US=<n>` (default **0**) | — | Spin-poll the fence up to `n` µs before blocking; skips the sleep/wakeup for fast frames. 50–100µs on well-provisioned hosts; leave 0 if VMs > CPU cores |
| `INFINIGPU_ZEROCOPY_SCANOUT=1` (default off) | D | GPU DMAs the frame straight into the imported guest scanout (`VK_EXT_external_memory_host`) — no CPU copy. Needs the scratch cache + a page-aligned mapped scanout; falls back to one-copy present otherwise. Core-validated on A5000; needs full-stack validation |
| `INFINIGPU_ELIDE_UNCHANGED=1` (default off) | — | Skip the whole GPU submit + DMA when a forwarded frame is byte-identical to the last one rendered into the same scanout buffer (own-remoting forwards the complete input, so identical payload ⇒ identical pixels already in the buffer). Frees the shared GPU for busy VMs under mixed multi-VM load. Keyed per scanout_addr (double-buffer safe); invalidated on any non-forwarded scanout write / DMA remap / reset. Fail-safe (a hash collision repaints a stale frame, never UB) |
| `INFINIGPU_DESC_ARENA` (default **on**) | — | Pool descriptor sets across submits + suballocate every UBO/SSBO from a persistent mapped arena, instead of a `vkCreateDescriptorPool` + `vkAllocateMemory` per segment; `=0` restores the per-segment allocate-and-free path for an A/B. `INFINIGPU_ARENA_POOL_SETS` / `INFINIGPU_ARENA_CHUNK_BYTES` shrink the arenas so the spill regression test can fire |
| `INFINIGPU_PIPELINE_CACHE_FILE=<path>` (default unset) | — | Load/merge a **shared on-disk `VkPipelineCache`** across all VM device processes: warm-start pipeline creation from other VMs (and prior boots), cutting first-frame/boot-storm latency (the N× redundant-compile cross-VM cost). Always correct (the driver ignores a mismatched blob); merged+saved atomically on drop so concurrent writers never lose entries. The device server should point this at a shared host path |

Land each remaining fix (B KMD/ICD, D-full, F) **only** once its own before/after p99 justifies it (golden
rule). The gated fixes above are implemented but need A5000 render-validation + a measured win before their
flags become the default.
