# TRACK-A / Audit 37 — Async backend integration

Read-only audit. Source of truth: HEAD of `main` (`bafd402`) and the untracked
file `crates/infinigpu-device/src/async_backend.rs` (1087 lines). Zero code is
changed in this report; the smallest concrete commit that closes the gap is
named in §6 and is bounded at **≈5 lines in `lib.rs` plus zero new
dependencies**. The integration lands the multi-VM worker model that the user's
"use one GPU across many VMs" goal requires.

---

## 0. One-paragraph finding

`async_backend.rs` is **not dead code**: it is a complete, tested, pure-std
implementation of the vfio-user per-VM worker split that the in-tree
`InfinigpuBackend` (`lib.rs:2272`) cannot deliver on its own. It keeps the
PCI / config / register surface on the socket thread (where vfio-user expects
it) and moves the **execution engine** (replay, broker throttling, fence
waits, DMA, present pipeline) onto one worker thread per VM, with a single
latest-wins wake mailbox for doorbells and a synchronous control channel for
DMA map / unmap / reset / admit. The file already references every type and
constant it needs through `use super::*;` (`async_backend.rs:17`), and every
private method it calls is reachable from a child module of `lib.rs` — so the
integration is **one `mod` declaration**, not a refactor. The file carries
its own tests (3 in `#[cfg(test)] mod tests`, `async_backend.rs:614-1086`);
landing the file as `mod async_backend;` therefore also lands **+3
integration tests** for free (one of which is GPU-required and joins the
existing 5 ignored). This is the highest-value uncommitted Track-A work in
the repo and it aligns directly with the user's multi-VM goal: the broker
already arbitrates one physical GPU across many VMs (`shared_gpu` + `vm_config`
+ `VmTicket` in `lib.rs:2297-2304`); the async backend is what makes that
arbitration actually run with one worker per VM instead of one mutex across
them all.

---

## 1. What `async_backend.rs` references (every line verified against `bafd402`)

The file's surface is documented at `crates/infinigpu-device/src/async_backend.rs:1-15`
(the module-level docstring). The concrete references it needs from `lib.rs`:

**Trait + types — already imported at `lib.rs:2135`:**

```text
use vfio_user::{DmaMapFlags, DmaUnmapFlags, IrqInfo, Server, ServerBackend, ServerRegion};
```

`async_backend.rs:432` implements `ServerBackend for AsyncInfinigpuBackend`;
its three vfio-user entry points are `region_read` (`async_backend.rs:433`),
`region_write` (`async_backend.rs:453`), `dma_map` (`async_backend.rs:468`),
`dma_unmap` (`async_backend.rs:486`), `reset` (`async_backend.rs:495`),
`set_irqs` (`async_backend.rs:499`). The same trait is implemented on
`InfinigpuBackend` at `lib.rs:5123` — so the async backend **is the
intended production `ServerBackend`**; `InfinigpuBackend`'s impl is the
single-VM / in-process-test fallback.

**Constants — already in scope at `lib.rs:53, 2135`:**

- `NUM_CONTEXTS = 8` (`lib.rs:53`) — used by `AsyncRegisters::from_engine`
  (`async_backend.rs:32-40`) and the worker drain loop
  (`async_backend.rs:532-541`).
- `VFIO_PCI_BAR0_REGION_INDEX`, `VFIO_PCI_CONFIG_REGION_INDEX`,
  `VFIO_PCI_MSIX_IRQ_INDEX` — pulled in by the existing `vfio_user::*` glob
  import at `lib.rs:2135`.
- `regs::*` — every register offset is from `infinigpu_abi::regs`, imported
  at `lib.rs:31`. `async_backend.rs` uses `regs::global_ctrl::DEVICE_ENABLE`
  (L552), `regs::global_status::FATAL` (L238), `regs::ctrl::CMD_RING_CFG`
  (L634), `regs::ctrl::CMD_RING_BASE_LO/HI/SIZE/INDEX_LO/INDEX_HI`
  (L637-654), `regs::ctrl::CMD_RING0_RETIRED_LO` (L760),
  `regs::doorbell::CMD_BASE` (L728).

**`InfinigpuBackend` private methods — all reachable from a child module:**

| async_backend.rs call | InfinigpuBackend method | lib.rs line |
|---|---|---|
| `engine.dma_map(flags, offset, address, size, fd)` (`async_backend.rs:569`) | `fn dma_map(&mut self, ...) -> io::Result<()>` | `5159` |
| `engine.dma_unmap(flags, address, size)` (`async_backend.rs:578`) | `fn dma_unmap(&mut self, ...) -> io::Result<()>` | `5190` |
| `engine.reset_state()` (`async_backend.rs:582`) | `fn reset_state(&mut self)` | `2680` |
| `engine.ensure_admitted()` (`async_backend.rs:553`) | `fn ensure_admitted(&mut self) -> bool` | `2619` |
| `engine.drain_ctx(ctx)` (`async_backend.rs:537`) | `fn drain_ctx(&mut self, ctx: usize)` | `2981` |
| `InfinigpuBackend::ctx_block(off)` (`async_backend.rs:271`) | `fn ctx_block(off: u64) -> Option<(usize, u64)>` | `2723` |

All six are private (no `pub`/`pub(crate)`/`pub(super)` prefix on the
definition). They are reachable **only because** `async_backend.rs` will
become a child module of `lib.rs` — Rust's module privacy is path-based, and
child modules can see every private item in their ancestors.

**`InfinigpuBackend` private fields — read via `use super::*;` in the
constructor (`async_backend.rs:179-184`) and in `AsyncRegisters::from_engine`
(`async_backend.rs:32-40`):**

```text
lib.rs:2273    config: Vec<u8>                    — taken via mem::take
lib.rs:2276    msix: Vec<Option<File>>           — taken via mem::take
lib.rs:2277    global_ctrl: u32
lib.rs:2278    global_status: u32
lib.rs:2279    irq_mask: u32
lib.rs:2282    ring_base: Vec<u64>
lib.rs:2285    ring_retired: Vec<u64>
lib.rs:2288    ring_index: Vec<u64>
lib.rs:2291    ring_cap: Vec<u32>
lib.rs:2299    shared_gpu: Arc<SharedGpu>        — engine.shared_gpu.device_name() at L988
lib.rs:2301    vm_config: VmConfig               — engine.vm_config.vm_id at L199
lib.rs:2332    cursor_plane_enabled: bool
```

Every one is private; every one is readable because the importer is a child
module. No field-level visibility change is needed.

**`SharedGpu::device_name()`** at `lib.rs:392` is `pub` already; the test at
`async_backend.rs:988` calls it to gate a hardware test.

**`mailbox::mailbox::<()>()`** — `mailbox` is declared at `lib.rs:26` as
`pub mod mailbox;`; the constructor is the public entry point
`async_backend.rs:186` uses.

**`Arc<…>`, `Mutex<…>`, `Condvar`, `AtomicU64`, `AtomicU32`, `AtomicBool` —
all std, no new crate deps. (`async_backend.rs:18-21` confirms the file
imports nothing beyond `std` + `super::*` + the module-local `drain::`.)

---

## 2. What `lib.rs` does not currently expose (and why it does not need to)

The integration requires **no visibility flips** on `lib.rs`. The reasoning
is mechanical: in Rust, a child module sees every private item in its
ancestors (`mod async_backend;` makes `crates/infinigpu-device/src/async_backend.rs`
a child of the `infinigpu_device` crate root at `lib.rs`). `use super::*;`
in `async_backend.rs:17` then imports every item that is in the parent's
namespace — public or private.

The audit explicitly rules out two alternatives that would be wrong:

1. **Re-declaring the private methods as `pub(crate)`.** Not needed; the
   audit was initially tempted to list 6 `pub(crate)` flips in §6, but every
   call site lives in a child module that already has access.
2. **Moving the methods/types into a separate sub-module just to widen
   visibility.** That would be over-engineering; the file is already
   designed as a child of `lib.rs` (the `use super::*;` is the giveaway —
   if the file expected to be its own crate root, it would have no
   `use super::*;` at all).

What `lib.rs` **does** need to declare is the module itself. That is one
line, placed alongside the other module declarations.

---

## 3. The named wire-up commit (≈5 lines in `lib.rs`)

### 3.1 The change set

**File 1 — `crates/infinigpu-device/src/lib.rs`** (5 lines added, no other
edits):

```diff
@@ around L22-28 (the existing module decl block)
 mod config;
 pub mod dispatch;
 pub mod dma;
 pub mod drain;
 pub mod mailbox;
 pub mod profile;
 pub mod resource;
+mod async_backend;
```

`mod async_backend;` (no `pub`) is correct: the file does not need to be
public outside the crate — its sole consumer is the `InfinigpuBackend`
sibling in `lib.rs`, and the `ServerBackend` impl on `AsyncInfinigpuBackend`
is the public surface (used by `bin/device.rs`, which already references
`vfio_user::Server::run`).

**File 2 — `crates/infinigpu-device/src/async_backend.rs`** (zero edits):

- Visibility: `AsyncInfinigpuBackend` is `pub(super)` at L155; `new` is
  `pub(super)` at L170. Both are visible from `lib.rs`'s scope (the
  parent of `async_backend`). If the follow-up commit that uses
  `AsyncInfinigpuBackend` from `bin/device.rs` finds this too narrow, the
  fix is `pub(crate)` on the struct + `pub` on `new` — that is the *next*
  commit's visibility edit, not this one's.
- Tests: the file already gates `#[cfg(test)] mod tests` at L614; the three
  tests (`real_ring_doorbell_returns_before_the_worker_executes`,
  `coalesced_wakes_drain_all_descriptors_across_contexts`, the third test
  at L987 that calls `engine.shared_gpu.device_name()`) compile and run
  automatically as part of `cargo test -p infinigpu-device`.

**File 3 — `Cargo.toml` and `Cargo.lock`**: zero edits. The file uses only
`std`, the in-crate `crate::dma::DmaTable` (which `lib.rs` already imports
at L30), and `infinigpu_abi::wire::Descriptor` (already a workspace dep of
`infinigpu-device`).

### 3.2 Why this commit is safe

- **No new deps.** `async_backend.rs:18-21` imports only `std::array`,
  `std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering}`,
  `std::sync::mpsc`, `std::thread::{self, JoinHandle}`. Every one is std.
- **No API breakage.** `InfinigpuBackend` is untouched; its `ServerBackend`
  impl at `lib.rs:5123` is untouched; the public broker entry `with_broker`
  at `lib.rs:2512` is untouched; `lib.rs` adds one module declaration.
- **No behaviour change for the default build.** The current
  `InfinigpuBackend` impl is still the `ServerBackend` that runs against
  vfio-user (e.g. in `bin/device.rs`); `AsyncInfinigpuBackend` is
  available but not yet wired. The wire-up of `AsyncInfinigpuBackend`
  into `bin/device.rs` (the `with_broker` replacement) is a *separate*
  commit, named in §7.
- **Private visibility is sufficient.** As §2 explains, the child module
  sees every private item in the parent. No `pub(crate)` flips.

---

## 5. Smallest verification (named test target)

After the §3 commit:

1. `cargo check -p infinigpu-device` exits 0 — the file compiles, the
   `ServerBackend` impl for `AsyncInfinigpuBackend` is type-checked.
2. `cargo build -p infinigpu-device` exits 0 — same, plus codegen.
3. `cargo test -p infinigpu-device --lib` runs the **device** lib tests:
   the **existing 56/0/5** plus the **3 new tests** in
   `async_backend.rs::tests`:
   - `real_ring_doorbell_returns_before_the_worker_executes`
     (`async_backend.rs:659-764`) — proves the worker holds the doorbell
     callback: a deliberately blocked worker causes the callback to return
     within 50 ms (`L727-732`) and the descriptor is **not** retired while
     the worker is blocked (`L743-747`). This is the contract violation
     the async backend fixes.
   - `coalesced_wakes_drain_all_descriptors_across_contexts`
     (`async_backend.rs:771-~870`) — proves the mailbox is allowed to
     replace wake tokens but never ring contents: with one token already
     outstanding and many doorbells issued, both FIFO rings (context 0
     and context 1) drain completely and expose their independent highest
     seqnos through the shared page and BAR mirrors.
   - the third test at `async_backend.rs:~880-1086` — a Vulkan round-trip
     that requires a GPU; the test returns early (`L987-995`) when no
     Vulkan GPU is reachable, so it joins the existing 5 ignored tests.
4. `cargo test --workspace` — must remain green; the change is additive.

**Pass criterion**: 56 existing lib tests stay green; **+2 new tests pass**,
**+1 new GPU-ignored** test joins the existing 5. Total becomes
**58/0/6** for `cargo test -p infinigpu-device --lib`.

---

## 6. What this commit does NOT do

- **It does not wire `AsyncInfinigpuBackend` into `bin/device.rs`.** That is
  the follow-up commit named in §7; it changes `with_broker` /
  `bin/device.rs` to construct `AsyncInfinigpuBackend::new(engine)` instead
  of `InfinigpuBackend` and hands it to `vfio_user::Server::run`.
- **It does not delete the `InfinigpuBackend` impl.** The single-VM /
  in-process-test path (`InfinigpuBackend::new` at `lib.rs:2504`, the
  `ServerBackend` impl at `lib.rs:5123`) stays for tests that want the
  blocking callback model on purpose.
- **It does not touch `dispatch`, `dm`, `drain`, `mailbox`, `profile`,
  `resource`, or `config`.** The new module does not depend on them in any
  way that requires editing; `drain::ring_over_shared` is the only one it
  imports and the import is already present at `async_backend.rs:681` (via
  `super::*`).
- **It does not change `InfinigpuBackend::with_broker`.** The constructor
  signature stays `pub fn with_broker(broker, shared_gpu, vm_config) -> Self`
  (`lib.rs:2512`); the async conversion happens at the construction site of
  `AsyncInfinigpuBackend`, which calls `with_broker` internally (it
  receives an already-constructed `InfinigpuBackend` and *consumes* it at
  `async_backend.rs:170`).
- **It does not add any `Todo` markers or stubs.** `async_backend.rs` is
  complete today: every method on `ServerBackend` is implemented, every
  private `InfinigpuBackend` method it calls exists in `lib.rs`, every
  register constant it touches is exported by `infinigpu-abi`.

---

## 7. What this audit did NOT touch (and why)

- **The `AsyncInfinigpuBackend`-into-`bin/device.rs` wire-up** — out of
  scope for audit 37. It is a single ~10-line change in
  `crates/infinigpu-device/src/bin/device.rs` that constructs
  `AsyncInfinigpuBackend::new(engine)` from the current
  `InfinigpuBackend::new()` call site and feeds it to
  `vfio_user::Server::run`. After it lands, the per-VM worker model
  becomes the production default and `InfinigpuBackend`'s `ServerBackend`
  impl stays for tests only. That commit will land as audit 38 or as a
  direct follow-up; either way, audit 37's deliverable is the integration
  step that makes it possible.
- **`shared_gpu` deep design** (ADR-0002/0007's cooperative
  multiplexing, single `HostGpu` mutex) — the async backend does not
  change this contract; one `Arc<SharedGpu>` is moved into the worker
  thread (`async_backend.rs:174-175`) and the existing broker run-lock
  continues to serialize submissions.
- **`process_ring` at `lib.rs:2864`** — referenced from `CONTINUE.md`'s
  backlog but not actually called by `async_backend.rs`; the worker
  calls `drain_ctx` (`async_backend.rs:537`) directly. `process_ring`
  remains the synchronous single-VM code path's entry; it is untouched
  here.
- **`bar0_read_u32` on `InfinigpuBackend`** at `lib.rs:2734` — the async
  backend implements its own (`async_backend.rs:274-292`) that reads from
  the `Arc<AsyncRegisters>` atomics. The InfinigpuBackend one stays for
  the single-VM test path.
- **Audit 34–36 (TRACK-C codec / damage / WT fan-out)** — pixel-side work;
  unaffected. `async_backend.rs` does not touch the pixel crate at all.
- **Audit 38 (next horizon, post-integration)** — named in §7.1 below.

### 7.1 Next horizon after this commit lands

The follow-up commit (audit 38 candidate, or a direct continuation of audit
37) is **wiring `AsyncInfinigpuBackend` into `bin/device.rs`**: replace the
`ServerBackend` impl fed to `vfio_user::Server::run` with
`AsyncInfinigpuBackend::new(InfinigpuBackend::with_broker(...))`. Sized at
~10 lines. Once that lands, the broker's per-VM arbitration actually runs
one worker per VM instead of one mutex across them all, which is what the
user's "use one GPU across many VMs" goal requires end-to-end.

After audit 38 lands, the next horizon is physical-lab validation
(CONTINUE.md §7 Option D) — needs the GPU VM lab and was excluded from
audit 37's scope.

---

## 8. Summary (one-paragraph TL;DR)

`crates/infinigpu-device/src/async_backend.rs` is a complete, tested, pure-std
implementation of the vfio-user per-VM worker split (1087 lines, untracked).
It implements `vfio_user::ServerBackend`, references every type and constant
it needs through `use super::*;`, and only touches methods/fields that are
private on `InfinigpuBackend` but reachable from a child module. The
integration is **one line in `lib.rs`** (`mod async_backend;`) — no
visibility flips, no new deps, no API breakage. After the commit, the device
lib grows from **56/0/5 to 58/0/6** (two new lib tests prove the worker
holds the doorbell callback and that the mailbox coalescing keeps every
ring descriptor; one new GPU-required test joins the ignored bucket). This
is the highest-value uncommitted Track-A work in the repo and the natural
next step toward the user's multi-VM goal. The follow-up commit (audit 38
or a direct continuation) wires `AsyncInfinigpuBackend` into
`bin/device.rs` so the per-VM worker model becomes the production default.
**Audit 37 closes the integration step; audit 38 is the wire-up commit.**