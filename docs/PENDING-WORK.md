# Pending work — HEAD fd89e7a snapshot

Generated from a repo-wide static scan (TODO / FIXME / XXX / HACK + untracked
dead code) at the time of last verification. Refresh by re-running the scan
when the HEAD moves; the line numbers below drift as new commits land.

## Real TODOs in source (2 — TRACK-C v1 surfaces)

The dependencies (`wtransport`, `quinn`, `rustls`, `ring`, `tokio`) and the
`transport-webtransport` module gate are already in place per audits 35 and
36. Audit 36 (commit `b0e8b9a`) closed TODO(2) by landing the control lane
at `wt_server.rs:366-439` — the `session.open_bi().await` call and the
`Hub::broadcast_control` bridge (`cq_clone.pop_control()` drain). The
TODO(2) marker at L480-484 is **stale documentation**: the comment block
at L478-518 was not refreshed when audit 36 landed. The two remaining
items are the v1 surface implementations themselves.

- `crates/infinigpu-pixel/src/wt_server.rs` — **both closed at HEAD `84ac7ec`**:
  - TODO(4) GDR priming: `hub.request_keyframe()` is called inside the
    per-session task spawned by `serve` at `wt_server.rs:665` (audit 38 §1.2
    row 5; closed in commit `0e8153e`).
  - TODO(5) WebGL composite: incoming datagrams whose `PlaneHeader` parses
    with `op == WEBGL_COMPOSITE` are fanned out through
    `Hub::broadcast_control` at `wt_server.rs:691-713` instead of being
    echoed on `send_datagram`. The originating session receives the bytes
    through the registered Hub client queue, but emits nothing back on its
    own QUIC datagram surface, so there is no self-echo.

## Stale comment markers (0 — closed at `e2d053b`)

Previously listed one stale `TODO(2)` marker at `wt_server.rs`. Closed
in commit `e2d053b` by replacing the stale "Pending v1 surfaces (still
TODO)" header + `TODO(2)` paragraph at L573-579 with a "v1 surface #2
(control plane) — closed at L391-409" pointer (audit 36, commit
`b0e8b9a`). The earlier line refs (L478-518 / L480-484) in the prior
revision of this section were stale by ~100 lines; the actual marker
was at L573-579.

## Trivial TODOs (0 — verified absent)

- The `infinicommand` crate referenced in earlier inventories of this
  document is not present in the current source tree
  (`find -type d -name 'infinicommand*'` returns empty). The three
  `XXXXXX` mktemp template literals previously attributed to it have
  been removed or the crate was renamed. No false-positive surface
  remains.

## FIXME / XXX / HACK

None in source.

## Dead / disconnected code

- `crates/infinigpu-pixel/src/nvenc.rs` (~590 lines): declared `mod nvenc` in
  `lib.rs` (gated on the `direct-nvenc` feature) with `cudarc 0.19` and
  `moq-nvenc =0.0.1` pinned in `Cargo.toml`. Wired through `Encoder::spawn`
  at commits `758fbcc` + `77c747e` + `1bc1e6d` + `c41d145`. The Direct-NVENC
  worker recycles finished `MailboxFrame`s straight into the producer-side
  `Mailbox`'s free pool (`Encoder::spawn_with_mailbox` +
  `mailbox.recycle(bytes)`), so the steady-state allocator churn on a
  Direct session matches the Ffmpeg backend's zero-alloc contract. The
  `recycle_tx` channel fallback is retained so the test stub at
  `nvenc.rs::tests::stub_with_recycled` can exercise `drain_recycled`
  without a physical NVENC session.
- `crates/infinigpu-device/src/async_backend.rs` (1087 lines):
  **closed at commit `0e8153e`**. The `mod async_backend;` declaration is
  present at `crates/infinigpu-device/src/lib.rs:22` (from `ff820af` /
  `4d5322c`, audit 37 §3.1); the remaining gap was pure git hygiene —
  `git add crates/infinigpu-device/src/async_backend.rs`. Lib tests
  jumped from `56/0/5` → `58/0/6` (the two new pass tests assert (a) the
  worker holds the doorbell callback and (b) the mailbox coalesces wake
  tokens without dropping ring contents).

## Doc drift

Closed at this point in the audit log.

- `docs/API-SUPPORT.md` — an explicit ten-family scorecard now distinguishes workload-completeness
  estimates from API conformance and separates translated OpenGL, the bounded native Vulkan ICD,
  and future DirectX translation paths. It is linked from the public README.
- `docs/3D-COMPLETENESS-ROADMAP.md` — loadOp tri-state (single-segment
  L3774–3779, batch L4062–4069) and MSAA clamp `{1,2,4}` (L2017–2019)
  reconciled to source.
- `docs/PERF-AUDIT.md` — B1 bind-offset has landed.

## Current guest ICD hardening horizon

The broad image, memory, buffer, and descriptor capability/bounds audit is now implemented in the
working tree and has been repeatedly validated through fresh ICD reinjection/builds, the focused
`infinigpu-copy-bounds` Meson test, and path-specific live Vulkan regressions. The latest completed
slice makes descriptor-pool and descriptor-set lifetimes consistently use the pool's captured
allocation callbacks, including rollback, individual free, reset, and destruction.

The descriptor-set bind and eager fill/update command gaps are now closed in the working tree.
`infinigpu_CmdBindDescriptorSets` preflights counted descriptor-set and dynamic-offset inputs and
consumes the exact layout-derived dynamic-offset count before changing bound state. `CmdFillBuffer`
and `CmdUpdateBuffer` now enforce Vulkan alignment/size rules and complete mapped-buffer bounds
before any eager write; the update path also rejects missing payloads and sizes above 64 KiB.

The eager buffer-copy gap is now closed. `infinigpu_CmdCopyBuffer2` preflights every region's source
and destination span before the first write and rejects overlapping same-buffer source/destination
unions, so malformed late regions cannot partially apply the command and no undefined `memcpy`
overlap is possible.

The deferred image-to-image transfer trio is also hardened. `infinigpu_CmdCopyImage2`,
`infinigpu_CmdResolveImage2`, and `infinigpu_CmdBlitImage2` validate every region before the first
reserve or record operation: handles and exact format/aspect semantics, level-0/single-layer
subresources, nonempty bounded 2D rectangles, and operation-specific sample roles must all be
representable. A malformed late region therefore rejects the whole command without leaving an
earlier copy, resolve, or blit recorded. Fresh ICD reinjection/build and the focused
`infinigpu-copy-bounds` Meson test passed, as did the corrected manifest-scoped Rust regressions.

The buffer↔image transfer pair is now hardened as well. `infinigpu_CmdCopyBufferToImage2` and
`infinigpu_CmdCopyImageToBuffer2` preflight every region for exact aspect, level-0/single-layer
subresources, bounded 2D image rectangles, and complete mapped-buffer row spans before the first
coalesce, reserve, append, or operation mutation. A malformed late upload or download therefore
rejects the whole command instead of preserving earlier regions.

`infinigpu_CmdClearAttachments` now validates its complete attachment/rectangle cross product before
closing or appending any render segment. Only color aspect, color attachment zero, base array layer
zero, and one layer are representable; fully scissored supported rectangles remain valid no-ops. Fresh
`INFINIGPU_NO_PROVISION=1 bash guest/icd/build.sh`, the focused
`meson test -C /home/andres/.cache/infinigpu/mesa/build-infinigpu infinigpu-copy-bounds`, and the
manifest-scoped ABI, device, and replay regressions passed.

Transform-feedback lifecycle validation is now closed. `infinigpu_CmdBeginTransformFeedbackEXT`
rejects a nested Begin before staging counter slots, and `infinigpu_CmdEndTransformFeedbackEXT`
rejects an unmatched End before touching counters or `xfb_active`. Focused tests pin all four valid
and invalid transitions.

Dynamic-rendering lifecycle validation is closed as well. A recording-scoped `rendering_active` bit
is reset on command-buffer begin/reset. `infinigpu_CmdBeginRendering` rejects nested Begin before
attachment, render-area, clear, segment, pass, or residency mutation, and
`infinigpu_CmdEndRendering` rejects unmatched End before closing or stamping a segment. Focused tests
pin both valid and invalid transitions. Fresh `INFINIGPU_NO_PROVISION=1 bash guest/icd/build.sh` and
`meson test -C /home/andres/.cache/infinigpu/mesa/build-infinigpu infinigpu-copy-bounds` passed. The
manifest-scoped ABI, device, and replay regressions each ran one named test and passed; the previous
workspace command failed only because `infinigpu-device` is not a valid `-p` package ID.

Command-buffer finalization now rejects all three explicit open lifecycle brackets.
`infinigpu_EndCommandBuffer` checks the shared
`infinigpu_command_buffer_finalization_allowed(rendering_active, xfb_active, query_active)` predicate
and returns `VK_ERROR_UNKNOWN` before `vk_command_buffer_end` if dynamic rendering, transform
feedback, or a plain/indexed query remains active. Query activity is derived from
`cmd->query_pool != NULL`. Focused coverage pins all eight state combinations, and fresh ICD
reinjection/build, the `infinigpu-copy-bounds` Meson test, and the corrected manifest-scoped ABI,
device, and replay regressions passed.

Cross-bracket ordering at `infinigpu_CmdEndRendering` is now closed. The command calls the shared
`infinigpu_rendering_end_allowed` predicate and rejects before clearing `rendering_active` or
closing/stamping a segment while `xfb_active` remains true. A transform-feedback capture therefore
cannot span a dynamic-rendering boundary. Focused coverage pins the valid rendering-only transition
and all rejected state pairs; fresh ICD reinjection/build, the focused `infinigpu-copy-bounds` Meson
test, and all three manifest-scoped Rust regressions passed.

The next unblocked adjacent lifecycle gap is `infinigpu_CmdBeginTransformFeedbackEXT` outside active
dynamic rendering. It currently checks only `xfb_active`, then may stage counters and open the capture
while `rendering_active` is false, although the implemented capture model consumes draws belonging to
a render pass. Rejecting that transition before counter-slot staging will make the inverse bracket
ordering fail closed while preserving the valid rendering-active/inactive-capture Begin.

## Owner-only

- Physical-lab validation on the GPU-VM lab machine. Requires a physical
  GPU and cannot be done from this environment.

## Build status at this snapshot

- `cargo check --workspace` → exit 0
- `crates/infinigpu-replay` lib: 28 passed / 0 failed / 63 ignored
  (the 63 ignored are GPU-required Vulkan golden tests, gated on
  `#[ignore = "needs a Vulkan GPU"]` — includes the new
  `forward_per_draw_blend_enable_toggles_only_targeted_draw` golden
  for the EDS3 blend-enable override at `fd89e7a`)
- `crates/infinigpu-device` lib: 59 passed / 0 failed / 6 ignored
  (the ignored six are GPU-required; `+2` vs the `bafd402` baseline come
  from the `async_backend` integration tests landed at `0e8153e`, `+1`
  ignored is the Vulkan round-trip GPU-required case in
  `async_backend.rs::tests`; the `+1` pass over the prior 58 is the
  `bgra_scanout_format_round_trips_into_the_table` test in
  `resource.rs::tests`, which pins the WSI follow-up the roadmap calls
  out at `docs/3D-COMPLETENESS-ROADMAP.md` L123)
- `crates/infinigpu-device/tests/process_boundary.rs`: 2 passed / 0 failed
- `crates/infinigpu-device/tests/process_boundary.rs`: 2 passed / 0 failed

## Next concrete horizon (pick one)

- **A.** ~~Cosmetic cleanup — drop the stale TODO(2) paragraph at
  `wt_server.rs:480-484`~~ — **closed at commit `e2d053b`**: replaced
  the L573-579 stale "Pending v1 surfaces (still TODO)" header + the
  `TODO(2)` paragraph it enclosed with a "v1 surface #2 (control plane)
  — closed at L391-409" pointer (audit 36, commit `b0e8b9a`). The
  earlier line refs (480-484) in this document were stale by ~100
  lines; the actual marker was at L573-579.
- **B.** ~~Implement TODO(4) at `wt_server.rs:509`~~ — **closed at HEAD**
  `0e8153e`: the per-session active-keyframe call is wired at
  `wt_server.rs:665` (`hub_idr_for_session.request_keyframe();` inside
  the session-join task spawned by `serve`) and the closing comment
  block at `wt_server.rs:606-617` documents the "wired in TWO places"
  contract (`Hub::register_client` at `lib.rs:1419` plus the per-session
  call). Audit 38 §1.2 row 5 documents this as the resolution of the
  "per-session per-transport active-keyframe burst on the WebTransport
  bidi stream" gap.
- **C.** ~~Implement TODO(5) at `wt_server.rs:514`~~ — **closed at HEAD
  `84ac7ec`**: the per-session WEBGL_COMPOSITE forward + per-Hub fan-out
  lands at `wt_server.rs:691-713`. Incoming datagrams whose
  `PlaneHeader` parses with `op == WEBGL_COMPOSITE` are routed through
  `Hub::broadcast_control` instead of being echoed on `send_datagram`,
  so the originating session receives the bytes through its registered
  Hub client queue but emits nothing back on its own QUIC datagram
  surface. The follow-on browser-side `<canvas>` promotion is a separate
  client-only slice (audit 38 §3.3).
- **D.** ~~Wire `async_backend.rs` into `device.rs`~~ — **closed at
  commit `0e8153e`**: the `mod async_backend;` declaration was already
  present at `lib.rs:22` from `ff820af` / `4d5322c` (audit 37 §3.1);
  the remaining gap was pure git hygiene — `git add
  crates/infinigpu-device/src/async_backend.rs`. Lib tests jumped from
  `56/0/5` → `58/0/6` (the two new pass tests assert (a) the worker
  holds the doorbell callback and (b) the mailbox coalesces wake tokens
  without dropping ring contents).
- **E.** GPU-VM physical-lab validation — owner-only, requires hardware.
- **F.** Vulkan EDS3 dynamic-state frontier (colorWriteMask + blend-enable + blend-constants) — **closed at commits `3f8809c` + `46464eb` + `fd89e7a`**. Per-draw `colorWriteMask` override at `lib.rs:12829-12832`; per-draw `colorBlendEnable` at `lib.rs:12853` + `blendConstants` at `lib.rs:12865` (alongside the existing `color_write_mask` emit inside the EDS3 ext-loader block); `vk::DynamicState::COLOR_BLEND_ENABLE_EXT` declared in the pipeline `dyn_states` at `lib.rs:5854`; pipeline bake sets `blendEnable(true)` on non-integer formats at `lib.rs:5940-5960` (MRT mirrors at `lib.rs:5968+`) so the dynamic emit has full control; per-segment `cmd_set_blend_constants` at `lib.rs:14108` kept (segment-wide fallback); helper `color_blend_enable_of` at `lib.rs:2551`; unit test `color_blend_enable_of_returns_the_blend_bit_and_defaults_off_for_bufferless` + the GPU golden `forward_per_draw_blend_enable_toggles_only_targeted_draw`.
