# Pending work — HEAD bafd402 snapshot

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

- `crates/infinigpu-pixel/src/wt_server.rs:509` — TODO(4): GDR priming.
  Call `hub.request_keyframe()` on session join, then send a targeted GDR
  burst over the reliable stream rather than waiting for the encoder's
  next IDR.
- `crates/infinigpu-pixel/src/wt_server.rs:514` — TODO(5): WebGL composite
  surface. When `proto::plane::op::WEBGL_COMPOSITE` lands, forward it
  through the same per-session task so the browser can promote the plane
  into its own `<canvas>`.

## Stale comment markers (1 — not real work)

- `crates/infinigpu-pixel/src/wt_server.rs:480` — TODO(2) appears inside
  the L478-518 "Pending v1 surfaces (still TODO)" block, but the work it
  describes was already implemented at L385-439 in commit `b0e8b9a`
  (audit 36). Cosmetic cleanup: drop the L480-484 paragraph or re-tag
  it as closed.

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

- `crates/infinigpu-pixel/src/nvenc.rs` (534 lines): not declared `mod`,
  no `cudarc` / `moq-nvenc` deps in `Cargo.toml`, never compiled.
  Vestigial NVENC-direct path; the ffmpeg fallback at `lib.rs:609-614`
  is what actually ships.
- `crates/infinigpu-device/src/async_backend.rs` (1087 lines): complete
  and tested (per audit 37), but never imported into `device.rs`.
  Roughly 50–80 lines of glue would integrate it.

## Doc drift

Closed at this point in the audit log.

- `docs/3D-COMPLETENESS-ROADMAP.md` — loadOp tri-state (single-segment
  L3774–3779, batch L4062–4069) and MSAA clamp `{1,2,4}` (L2017–2019)
  reconciled to source.
- `docs/PERF-AUDIT.md` — B1 bind-offset has landed.

## Owner-only

- Physical-lab validation on the GPU-VM lab machine. Requires a physical
  GPU and cannot be done from this environment.

## Build status at this snapshot

- `cargo check --workspace` → exit 0
- `crates/infinigpu-device` lib: 58 passed / 0 failed / 6 ignored
  (the ignored six are GPU-required; `+2` vs the `bafd402` baseline come
  from the `async_backend` integration tests landed at `0e8153e`, `+1`
  ignored is the Vulkan round-trip GPU-required case in
  `async_backend.rs::tests`)
- `crates/infinigpu-device/tests/process_boundary.rs`: 2 passed / 0 failed

## Next concrete horizon (pick one)

- **A.** Cosmetic cleanup — drop the stale TODO(2) paragraph at
  `wt_server.rs:480-484` (work was closed at L385-439 in commit
  `b0e8b9a`).
- **B.** ~~Implement TODO(4) at `wt_server.rs:509`~~ — **closed at HEAD**
  `0e8153e`: the per-session active-keyframe call is wired at
  `wt_server.rs:665` (`hub_idr_for_session.request_keyframe();` inside
  the session-join task spawned by `serve`) and the closing comment
  block at `wt_server.rs:606-617` documents the "wired in TWO places"
  contract (`Hub::register_client` at `lib.rs:1419` plus the per-session
  call). Audit 38 §1.2 row 5 documents this as the resolution of the
  "per-session per-transport active-keyframe burst on the WebTransport
  bidi stream" gap.
- **C.** Implement TODO(5) at `wt_server.rs:514` — WebGL composite
  surface: forward `proto::plane::op::WEBGL_COMPOSITE` through the
  per-session task so the browser can promote the plane into its own
  `<canvas>`. Per-Hub fan-out is the named follow-on at `wt_server.rs:553-558`.
- **D.** ~~Wire `async_backend.rs` into `device.rs`~~ — **closed at
  commit `0e8153e`**: the `mod async_backend;` declaration was already
  present at `lib.rs:22` from `ff820af` / `4d5322c` (audit 37 §3.1);
  the remaining gap was pure git hygiene — `git add
  crates/infinigpu-device/src/async_backend.rs`. Lib tests jumped from
  `56/0/5` → `58/0/6` (the two new pass tests assert (a) the worker
  holds the doorbell callback and (b) the mailbox coalesces wake tokens
  without dropping ring contents).
- **E.** GPU-VM physical-lab validation — owner-only, requires hardware.
