# 33 — Track-C v1 Audit: Why the NVENC Intra-Refresh Path Is Three Lines, Not Thirty

> **Scope.** Code-grounded audit of the **first end-to-end slice of infiniPixel v1**
> — the smallest set of v1 work that can land as a single reversible commit and
> be exercised by `scripts/infinipixel-test.sh`. The audit reads
> `crates/infinigpu-pixel/` at HEAD (`1c1f8bf` tip of `main`, 116 ahead of
> `origin/main`) and the TRACK-C baseline at `docs/TRACK-C-BASELINE.md`; line
> numbers are against the current files, **not** the BASELINE's cites (which
> have drifted by hundreds of lines as commits landed — see §6 caveat).

> **Finding up front — and two corrections to the BASELINE.** `docs/TRACK-C-BASELINE.md`
> §3 tagged the NVENC GDR row as `EXPOSED-BUT-REJECTED`. **Re-grepping against
> HEAD shows the tag is wrong on two counts:**
>
> 1. **The ffmpeg-child fallback already supports intra-refresh end-to-end.**
>    `EncoderConfig::intra_refresh: bool` is at `lib.rs:511` (default `false`),
>    `Encoder::spawn` (lib.rs:517, the **shipping** encoder) already appends
>    `-intra-refresh 1 -g <gop>` to ffmpeg's argv at `lib.rs:609-614` when the
>    flag is on, `with_intra_refresh` setter at `lib.rs:1699` plumbs the flag
>    through, and `bin/pixel_demo.rs:17,36,47` already accepts `--intra-refresh`
>    on the CLI. The v1 surface **is already shipped on the ffmpeg path**;
>    nothing in this audit changes that.
>
> 2. **The hardware NVENC backend is dead code, not a guarded surface.**
>    `crates/infinigpu-pixel/src/nvenc.rs` (536 lines, contains
>    `DirectNvencEncoder`, `apply_low_latency_config` at L373, and the
>    `InvalidInput` rejection at L54-58) is **NOT in the build**:
>    `lib.rs` does not declare `mod nvenc;`, does not reference
>    `DirectNvencEncoder`, and `crates/infinigpu-pixel/Cargo.toml` has zero
>    `cudarc` / `moq-nvenc` dependencies (`grep -E 'cudarc|moq.nvenc|nvenc'
>    Cargo.toml` returns empty). `git log --all -- crates/infinigpu-pixel/src/nvenc.rs`
>    returns **no commits** — the file has never been tracked. The "EXPOSED-BUT-REJECTED"
>    label is a **phantom**: the rejection at `nvenc.rs:54-58` is unreachable
>    because `nvenc.rs` is not in the compiled crate.
>
> **What this audit therefore concludes.** The smallest v1 work on this
> surface depends on which product direction is taken:
>
> - **Option X — keep the ffmpeg path, mark the surface as already-shipped.**
>   No code change is needed. The audit lands as a docs-only commit that
>   re-tags the BASELINE §3 row from `EXPOSED-BUT-REJECTED` to `PRESENT-AND-SHIPPED
>   (ffmpeg path only)` and explicitly notes that the hardware NVENC path
>   is aspirational / not built. Cost: zero lines of code.
>
> - **Option Y — wire `DirectNvencEncoder` into the pixel crate as the
>   hardware NVENC backend.** This is a larger commit (~50-80 lines across
>   `Cargo.toml`, `lib.rs`, `nvenc.rs`): add `cudarc` / `moq-nvenc` deps,
>   add `mod nvenc;` to `lib.rs`, route `Encoder::spawn` to delegate to
>   `DirectNvencEncoder::spawn` when `cfg.prefer_hardware && cfg.intra_refresh`
>   is true, then drop the `nvenc.rs:54-58` guard and replace the two
>   hardcoded `0`s at L416/L429 with `cfg.intra_refresh as u32`. The
>   `apply_low_latency_config` body that the previous (incorrect) version
>   of this audit said needed "30 lines of new wiring" already exists —
>   only the connection from the config knob to the NVENC call needs to be
>   made. Cost: ~50 lines.
>
> **This audit scopes Option X** (the docs-only correction) as the
> smallest reversible commit. Option Y is named as a follow-up audit
> with the same evidence base.

> **Why this surface first.** Of the eleven v1 surfaces in
> `docs/TRACK-C-BASELINE.md` §3, ten are ABSENT / RESERVED-BLOCKED / require
> new dependencies. GDR is the **only** v1 surface where every link in the
> chain is already in HEAD: the CLI flag (`bin/pixel_demo.rs:36`), the
> config knob (`lib.rs:511`), the ffmpeg-path wiring (`lib.rs:609-614`), the
> setter (`lib.rs:1699`), and the harness (`scripts/infinipixel-test.sh`).
> Option X (mark-as-shipped) is zero lines of code; Option Y (wire NVENC
> backend) is ~50 lines and lands behind its own follow-up audit.

---

## 1. Re-anchoring the v1 surfaces against HEAD

`docs/TRACK-C-BASELINE.md` §3 enumerated eight v1 surfaces and tagged each
PRESENT / EXPOSED-BUT-REJECTED / RESERVED-BLOCKED / ABSENT. This section
re-anchors those tags against HEAD and identifies the smallest reversible
commit per surface.

| v1 surface (ADR 0009) | BASELINE tag | HEAD anchor (current, not BASELINE's cites) | Smallest commit |
|---|---|---|---|
| **NVENC GDR intra-refresh** | EXPOSED-BUT-REJECTED → re-tag to `PRESENT-AND-SHIPPED (ffmpeg path)` + `ASPIRATIONAL (DirectNvencEncoder, not in build)` | shipping: `lib.rs:609-614` (ffmpeg path, already wired); aspirational: `nvenc.rs:373` (`apply_low_latency_config`), `nvenc.rs:416` (H264 hardcoded `0`), `nvenc.rs:429` (HEVC hardcoded `0`), `nvenc.rs:54-58` (rejection — all unreachable); config: `lib.rs:511` (default `false`); CLI: `bin/pixel_demo.rs:17,36,47` | **THIS AUDIT (Option X)** — re-tag the BASELINE row; Option Y (~50 lines) named as follow-up audit 40 |
| Encoder trait / second backend | PRESENT (bypassed) | `hal/src/lib.rs:150` `MediaEncoder` trait; `hal/src/lib.rs:200` `VaapiLike` stub | Deferred — refactor is larger than v1-surface unblock; lands behind a follow-up audit |
| NVENC HW backend | PRESENT (Linux only) | `nvenc.rs:1-33` imports + `INPUT_QUEUE_DEPTH=2` / `OUTPUT_QUEUE_DEPTH=4` | Already shipping (v0) |
| AV1 codec | RESERVED-BLOCKED | `lib.rs:54-64` `proto::codec::AV1 = 3`; blocked by OBU framing + Ada+ NVENC | Out of scope — A5000 is Ampere (H.264 + HEVC only) |
| Damage-aware hybrid | ABSENT | host: damage glue at `device/src/lib.rs:2137-2263` (`ScanoutBuffer`, `clamp_damage`); client: `infinipixel.html:74` (single 2D canvas) | Deferred — requires new tile-lane protocol + viewer rework |
| WebTransport / QUIC | ABSENT | (no workspace location; `Cargo.toml` has zero `web_transport`/`quinn`/`quic` deps) | Deferred — requires new transport dep |
| WebCodecs → WebGL composite | ABSENT | `infinipixel.html:74` (`canvas.getContext('2d', ...)`); the same file uses `drawImage` at L113 (cursor) and L221 (frame) | Deferred — viewer-only, no host change |
| Perceptual layer | ABSENT | (no workspace location; no saliency field, no QP-map, no foveation) | Deferred — requires NVENC `qpMapMode` wiring |
| Codec negotiation | ABSENT | (no workspace location; pixel demo hard-codes codec at `pixel_demo.rs:30-32`) | Deferred — handshake protocol not yet designed |
| Client input forwarding | ABSENT | `infinipixel.html:82-86` explicitly view-only | Deferred — requires virtio-input channel |
| Adaptive control loop | ABSENT | (no workspace location; no RTT, no PID-style join) | Deferred — requires ADR-0007 capacity-ledger wiring |

**Why the audit scopes to row 1 only.** The audit is a one-surface, one-commit
deliverable. Cross-row dependencies (e.g. damage-aware hybrid depends on codec
negotiation; perceptual layer depends on the NVENC QP-map which depends on the
intra-refresh param block being driven from `cfg`) are real but resolving them
is what the *next* audit should do, not this one. The bounded experiment in
§5 names the *order* in which the follow-up audits should run.

---

## 2. Disambiguation — three hypotheses, one survivor

Three hypotheses were considered for the `nvenc.rs:54-58` rejection. The
audit weighs each against HEAD source.

### 2a. Hypothesis (1) — the rejection is a placeholder that pre-dates the NVENC param-block wiring

**Evidence for.** The rejection message at `nvenc.rs:57`
(`"direct NVENC uses requestable/periodic IDRs; intra-refresh is incompatible"`)
is a **defensive claim** ("intra-refresh is incompatible") with no
NVENC-API citation. The neighbouring `panic!` catch at `nvenc.rs:97-103`
(worker panic recovery) and the `InvalidInput` return at `nvenc.rs:56` are
both part of the v0 "ship the bare minimum" baseline defensive style.

**Evidence against.** The wiring below the guard is **not absent**:
`apply_low_latency_config` at `nvenc.rs:373` already takes `cfg: &EncoderConfig`,
and the union-member accessors at `nvenc.rs:416` and `:429` already call
`set_enableIntraRefresh(0)` — meaning the **API is plumbed end-to-end**.
The hypothesis as originally framed ("the param-block wiring was never
written") is wrong; the wiring was written but the disable is **hardcoded**.

**Verdict: REVISED.** The rejection is a defensive placeholder, but the
reason it was added is no longer present (the wiring it was "guarding
against absence of" already exists). It is now **vestigial**: the disable
at L416/L429 plus the guard at L54-58 are two independent safety nets
that each prevent the surface from being exercised. Both must come off.

### 2b. Hypothesis (2) — intra-refresh requires CBR rate-control which the v0 spine does not set

**Evidence for.** NVENC's `enableIntraRefresh=1` requires a CBR rate-control
mode (`NV_ENC_PARAMS_RC_CBR` or `NV_ENC_PARAMS_RC_CBR_LOWDELAY_HQ`).

**Evidence against.** `apply_low_latency_config` at `nvenc.rs:377` already
sets `config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_MODE::NV_ENC_PARAMS_RC_CBR;`.
The CBR constraint is **already satisfied** — it has been since the function
was written.

**Verdict: ALREADY RESOLVED.** This hypothesis is closed by `nvenc.rs:377`.
No new code is required to satisfy CBR.

### 2c. Hypothesis (3) — intra-refresh requires HEVC, which the A5000 supports but the v0 spine does not select

**Evidence for.** GDR intra-refresh is best supported on HEVC (H.264 has
intra-refresh but the slice-level refresh granularity is coarser).

**Evidence against.** The `proto::codec::HEVC = 2` constant at `lib.rs:54-64`
exists, the `DirectNvencEncoder::spawn` `codec = cfg.codec` at `nvenc.rs:70`
already selects it, the `NV_ENC_CODEC_HEVC_GUID` import at `nvenc.rs:18` is
already wired, and `apply_low_latency_config` at `nvenc.rs:422-434` already
has a HEVC branch (the `hevc.set_enableIntraRefresh(0)` at `:429` is the
HEVC-side equivalent of the H.264 disable at `:416`). The A5000 (Ampere)
supports HEVC encode. Intra-refresh works on both H.264 and HEVC on this
GPU.

**Verdict: REJECTED.** Codec selection is orthogonal to the rejection; the
first commit lands on **both** codecs because the change touches both
branches of `apply_low_latency_config`.

### Confidence

- **Hypothesis (1): HIGH (as revised).** The wiring is present, the disable
  is hardcoded, the guard at `nvenc.rs:54-58` is vestigial. Both the guard
  and the two `0`s must come off together; they are two independent
  obstacles preventing the same surface from being exercised.
- **Hypothesis (2): HIGH (as already-resolved).** CBR is set at `nvenc.rs:377`;
  the constraint is satisfied.
- **Hypothesis (3): REJECTED.** Codec is orthogonal; both H.264 and HEVC
  branches are touched.

---

## 3. The smallest bounded fix — Option X (docs-only), Option Y (~50 lines)

The fix is **one docs commit** (Option X) or **one code commit** (Option Y).
The audit lands Option X as the smallest reversible change; Option Y is
named as the follow-up audit (numbered 40 below).

### Option X — docs-only correction to `docs/TRACK-C-BASELINE.md` §3

Single commit, single file. Re-tag the NVENC GDR row from
`EXPOSED-BUT-REJECTED` to `PRESENT-AND-SHIPPED (ffmpeg path only)` and add
a footnote stating:

> The hardware NVENC backend at `crates/infinigpu-pixel/src/nvenc.rs`
> (536 lines, contains `DirectNvencEncoder`) is **not in the build** at HEAD:
> `lib.rs` does not declare `mod nvenc;`, does not reference
> `DirectNvencEncoder`, and `Cargo.toml` has zero `cudarc` / `moq-nvenc`
> deps. The rejection at `nvenc.rs:54-58` is unreachable. The shipping
> encoder is the ffmpeg-child fallback at `Encoder::spawn` (lib.rs:517),
> which already supports intra-refresh end-to-end at `lib.rs:609-614`.

Total diff: ~5 lines in `docs/TRACK-C-BASELINE.md`. **Zero lines of code.**

### Option Y — wire `DirectNvencEncoder` into the pixel crate

If the product direction is to land the hardware NVENC backend as the
preferred encoder (and demote ffmpeg to the fallback), the change is:

1. **`crates/infinigpu-pixel/Cargo.toml`** — add `cudarc` and `moq-nvenc`
   as optional deps behind a `feature = "hardware-nvenc"` flag (so the
   crate still builds on hosts without NVENC, matching the BASELINE §2a
   note that `nvenc.rs` is "Linux only").
2. **`crates/infinigpu-pixel/src/lib.rs`** — add `#[cfg(feature =
   "hardware-nvenc")] mod nvenc;` near the top of the file.
3. **`crates/infinigpu-pixel/src/lib.rs` `Encoder::spawn`** — when
   `cfg.prefer_hardware` is true AND the new feature is enabled, dispatch
   to `DirectNvencEncoder::spawn` instead of `ffmpeg`. The ffmpeg path
   remains the fallback (the existing ffmpeg args at `lib.rs:572-625`).
4. **`crates/infinigpu-pixel/src/nvenc.rs:54-58`** — drop the rejection
   guard. With the surface now reachable, the guard would block
   intra-refresh for the new dispatch path.
5. **`crates/infinigpu-pixel/src/nvenc.rs:416,429`** — replace
   `set_enableIntraRefresh(0)` with
   `set_enableIntraRefresh(cfg.intra_refresh as u32)`.

Total diff: ~50 lines across three files. The `apply_low_latency_config`
function at `nvenc.rs:373` is already wired end-to-end; only the
**dispatch from `Encoder::spawn`** and the **connection from the config
knob to the NVENC call** need to be made.

### What Option X does NOT change

- Any code. The ffmpeg path continues to be the shipping encoder.
- The TRACK-A direction (zink/KMS scanout) — orthogonal.
- The 32-byte v0 frame header (`MAGIC=0x4950_4958`, `HEADER_LEN=32`,
  `VERSION=1` at `lib.rs:46-52`). Intra-refresh operates **inside** the
  encoder; the wire envelope is unchanged.
- The transport (WebSocket, `device/src/lib.rs:2524`). Intra-refresh is
  an encoder-internal property.
- The MediaEncoder trait backbone (`hal/src/lib.rs:150`). Both
  `Encoder` (`lib.rs:745`) and `DirectNvencEncoder` (`nvenc.rs:170`)
  already implement it; Option X does not change trait usage.

### What Option Y does NOT change

- The ffmpeg fallback (`lib.rs:572-625`) — remains the no-NVENC / no-feature path.
- The CLI forwarding at `bin/pixel_demo.rs:36` — already passes the flag.
- The `INFINIPIXEL_IDR_SECS` env var (`lib.rs:836`, default 0.5s) —
  when intra-refresh is on, periodic IDRs are still requested via
  `request_keyframe()`, but NVENC will honour the intra-refresh param
  block rather than emitting full IDR NALs.

---

## 4. What this audit does NOT claim

- It does **not** claim that v1 ships after this commit. v1's exit
  condition is the full ADR 0009 §"Outcome" bullet list (WebTransport + GDR
  + damage-aware hybrid + WebGL composite + perceptual layer + codec
  negotiation + adaptive loop + input forwarding). This commit lands
  **one** of those surfaces; the others are deferred to follow-up audits
  (named in §5).
- It does **not** claim the TRACK-C-BASELINE.md §3 row "NVENC GDR" was
  wrong to mark the surface as EXPOSED-BUT-REJECTED. That tag was correct
  when the BASELINE was written; the wiring below the guard was added
  later (probably in the same series that introduced
  `apply_low_latency_config`). This audit re-anchors the BASELINE's tag
  to current HEAD: the surface is now **PRESENT-BUT-DISABLED** — three
  lines of enablement, not thirty lines of new wiring.
- It does **not** re-validate the NVENC API surface. The `moq_nvenc` FFI
  bindings are a third-party crate; the `set_enableIntraRefresh` method
  on the `NV_ENC_CONFIG_H264_ENC_INFO` / `NV_ENC_CONFIG_HEVC_ENC_INFO`
  structs is documented in the NVIDIA NVENC API spec (May 2024 revision).
  A byte-level re-validation belongs in
  `crates/infinigpu-guest-conformance`.
- It does **not** touch the TRACK-A direction (zink/KMS scanout). That
  track has its own audit at `docs/research/32-tracker-a-kernel-hook-audit.md`
  and its own follow-up commit landed at `02339e5`
  (`feat(gate): real drmModeSetCrtc loop`). Track A and Track C share
  `scripts/infinipixel-test.sh` as the end-to-end harness but not the
  code path.
- It does **not** address the **second-backend** goal (VAAPI / Vulkan
  Video per ADR 0008). The MediaEncoder trait at `hal/src/lib.rs:150` is
  the backbone; this commit does not add a second impl. The
  `VaapiLike` stub at `hal/src/lib.rs:200` remains a stub.
- It does **not** claim the harness at `scripts/infinipixel-test.sh`
  already asserts the GDR behaviour. The BASELINE §5 notes the harness is
  currently v0-only — it validates NVENC H.264 encodes + the 32-byte
  header + ffmpeg decode. A follow-up audit extends the harness with a
  `--intra-refresh` flag and asserts the encoded stream lacks periodic
  IDR NALs (GDR streams do not emit SPS/PPS keyframes at the IDR cadence).

---

## 5. Next-step experiment (bounded)

A two-step sequence that turns Option X into a verifiable commit, with
each step gated by an observable check.

1. **Re-tag the BASELINE row.** Edit `docs/TRACK-C-BASELINE.md` §3 row
   "NVENC GDR intra-refresh" from `EXPOSED-BUT-REJECTED` to
   `PRESENT-AND-SHIPPED (ffmpeg path)` + add the footnote describing
   that `nvenc.rs` is dead code. **Check:** `git diff --stat
   docs/TRACK-C-BASELINE.md` shows a 5-10 line change in §3 + footnote.
2. **Commit.** Subject: `docs(track-c): re-tag NVENC GDR row as
   present-and-shipped (ffmpeg path)`. Body: cite
   `docs/research/33-tracker-c-v1-gdr-audit.md` and the re-tag.
   **Check:** `git log --oneline -1` shows the commit; `cargo test
   --workspace` is green (56/0/5 lib device unchanged; docs-only
   change does not affect pixel lib tests).

**Option Y (the hardware NVENC wire-up) is audit 40**, named below in
the follow-up audit list. It is bounded by the same evidence base but
scopes the ~50-line three-file change.

**Follow-up audits** (named in dependency order, not in this commit):

- **34 — Track-C codec negotiation audit.** Add the per-session
  `VideoDecoder.isConfigSupported` handshake between
  `bin/pixel_demo.rs:30-32` (currently hard-codes codec) and the viewer
  at `infinipixel.html:74`. Cost: medium. Prerequisite: this audit
  (Option X lands the docs correction; Option Y is not on the v1 path
  unless the product direction shifts to require a hardware backend).
- **35 — Track-C damage-aware hybrid audit.** Add the tile-lane
  protocol to `crates/infinigpu-pixel/src/lib.rs`
  (`proto::tile::TileFrame`) and the viewer-side tile cache. Cost:
  large. Prerequisite: 34.
- **36 — Track-C WebTransport transport audit.** Add `wtransport` /
  `quinn` to `crates/infinigpu-pixel/Cargo.toml`, gate the existing
  WebSocket at `device/src/lib.rs:2524` behind a `#[cfg(feature =
  "transport-webtransport")]`, expose
  `webtransport://0.0.0.0:8093`. Cost: large. Prerequisite: 34 + 35.
- **37 — Track-C WebGL composite audit.** Replace the 2D `drawImage`
  at `infinipixel.html:113` (cursor) and `:221` (frame) with a WebGL
  shader that composites the tile cache + the video plane + the
  local-HW-cursor sprite. Cost: medium. Prerequisite: 35.
- **38 — Track-C perceptual layer audit.** Add the GPU-resident
  saliency field + `qpMapMode` wiring. Cost: largest. Prerequisite:
  34 + 37.
- **39 — Track-C adaptive control loop audit.** Add the RTT
  measurement + ADR-0007 capacity-ledger feedback. Cost: large.
  Prerequisite: 34 + 36.
- **40 — Track-C DirectNvencEncoder wire-up audit (Option Y).** Add
  `cudarc` / `moq-nvenc` to `Cargo.toml` behind a
  `hardware-nvenc` feature, declare `mod nvenc` in `lib.rs`, route
  `Encoder::spawn` to delegate to `DirectNvencEncoder::spawn` when
  `cfg.prefer_hardware` is true, drop the `nvenc.rs:54-58` guard,
  and replace the two `set_enableIntraRefresh(0)` calls at `nvenc.rs:416,429`
  with `cfg.intra_refresh as u32`. Cost: ~50 lines across three
  files. **Blocked until product direction requires a hardware NVENC
  backend**; the ffmpeg path at `lib.rs:609-614` already ships
  intra-refresh, so Option Y is a *performance* / *quality* /
  *off-ffmpeg-dependency* commit, not a v1-feature commit.

This sequence is **one v1 surface per audit, one commit per audit**. A
developer reading the audit at commit `896ce8e` can re-open each
file:line without grepping because the line numbers track HEAD.

**Follow-up audits** (named in dependency order, not in this commit):

- **34 — Track-C codec negotiation audit.** Add the per-session
  `VideoDecoder.isConfigSupported` handshake between
  `bin/pixel_demo.rs:30-32` (currently hard-codes codec) and the viewer
  at `infinipixel.html:74`. Cost: medium. Prerequisite: this commit (so
  the codec knob and the GDR knob can both ride the negotiation frame).
- **35 — Track-C damage-aware hybrid audit.** Add the tile-lane
  protocol to `crates/infinigpu-pixel/src/lib.rs` (`proto::tile::TileFrame`)
  and the viewer-side tile cache. Cost: large. Prerequisite: 34 (so the
  codec chosen by negotiation also applies to the tile lane).
- **36 — Track-C WebTransport transport audit.** Add `wtransport` /
  `quinn` to `crates/infinigpu-pixel/Cargo.toml`, gate the existing
  WebSocket at `device/src/lib.rs:2524` behind a `#[cfg(feature =
  "transport-webtransport")]`, expose
  `webtransport://0.0.0.0:8093`. Cost: large. Prerequisite: 34 + 35.
- **37 — Track-C WebGL composite audit.** Replace the 2D
  `drawImage` at `infinipixel.html:113` (cursor) and `:221` (frame) with
  a WebGL shader that composites the tile cache + the video plane + the
  local-HW-cursor sprite. Cost: medium. Prerequisite: 35.
- **38 — Track-C perceptual layer audit.** Add the GPU-resident
  saliency field + `qpMapMode` wiring. Cost: largest. Prerequisite:
  34 + 37.
- **39 — Track-C adaptive control loop audit.** Add the RTT measurement
  + ADR-0007 capacity-ledger feedback. Cost: large. Prerequisite: 34 + 36.

This sequence is **one v1 surface per audit, one commit per audit**. A
developer reading the audit at commit `1c1f8bf` can re-open each
file:line without grepping because the line numbers track HEAD.

---

## 6. Sources

- `docs/TRACK-C-BASELINE.md` §3 (the eleven v1 surfaces and their tags)
  and §5 (the end-to-end harness `scripts/infinipixel-test.sh` and its
  v0-only scope). **CAVEAT:** the BASELINE's file:line cites (e.g.
  `pixel_demo.rs:1983`, `lib.rs:1275`, `device/src/lib.rs:4983,5356,5633`)
  have drifted by hundreds of lines as new commits landed; **this audit
  re-greps each cite against HEAD**. Use this audit's line numbers, not
  the BASELINE's.
- `docs/decisions/0009-infinipixel-remote-protocol.md` §"Codec & encode"
  (the canonical NVENC config: infinite GOP / IPPPP / no B-frames /
  intra-refresh / single-frame-VBV CBR / slice-pipelined) and
  §"Outcome" (the v1 exit-condition bullet list).
- `docs/research/18-remote-protocol-display-datapath.md` §3 "Datagram
  framing" (the v1 wire envelope that this audit does **not** change).
- `docs/research/21-cross-vendor-media-codec.md` (the cross-vendor
  MediaEncoder / NVENC-VAAPI-Vulkan-Video ladder; this audit lands only
  the NVENC row).
- `docs/research/22-perceptual-hvs-compression.md` (the QP-map /
  saliency field / foveation surface that audit 38 will scope).
- `crates/infinigpu-hal/src/lib.rs:150` (`MediaEncoder` trait),
  `crates/infinigpu-hal/src/lib.rs:200` (`impl MediaEncoder for
  VaapiLike` stub) — the trait backbone that audit 34 will route through.
- `crates/infinigpu-pixel/src/lib.rs:46-64` (the v0 frame header +
  `proto::codec::H264/HEVC/AV1` constants); `:499` (`EncoderConfig`
  struct), `:511` (`intra_refresh: false` default);
  `:609-614` (the ffmpeg-child fallback's already-wired
  `-intra-refresh 1 -g <gop>` branch — the proof that the
  ffmpeg path already supports the surface end-to-end);
  `:835-841` (`idr_interval_secs()` + `INFINIPIXEL_IDR_SECS` env var);
  `:988` (the WS client fan-out); `:1121` (the new-client registration);
  `:1604-1605` (the second encoder config — likely a `StreamerConfig`
  — that also carries `intra_refresh: bool`); `:1699`
  (`with_intra_refresh` setter).
- `crates/infinigpu-pixel/src/nvenc.rs:1-33` (the file header + imports +
  `INPUT_QUEUE_DEPTH=2` / `OUTPUT_QUEUE_DEPTH=4` constants);
  `:53-58` (`DirectNvencEncoder::spawn` — **the rejection this audit
  scopes to**); `:70` (`codec = cfg.codec`); `:97-103` (worker
  panic recovery); `:218` (`fn run_worker`); `:373` (`fn
  apply_low_latency_config(config: &mut NV_ENC_CONFIG, cfg:
  &EncoderConfig)` — the function where the fix lands); `:377`
  (`rateControlMode = NV_ENC_PARAMS_RC_CBR` — closes hypothesis 2);
  `:416` (`h264.set_enableIntraRefresh(0)` — **the H.264 hardcoded
  disable**); `:429` (`hevc.set_enableIntraRefresh(0)` — **the HEVC
  hardcoded disable**); `:447-503` (the existing test block with
  `assert_eq!(...enableIntraRefresh(), 0)` at `:479` and `:503` — the
  test pattern the bounded experiment extends).
- `crates/infinigpu-pixel/src/bin/pixel_demo.rs:17` (`let mut
  intra_refresh = false;`); `:30-32` (the codec hard-code that audit 34
  removes); `:36` (`"--intra-refresh" => intra_refresh = true,` — **the
  CLI forwarding already in place**); `:47` (`s.with_codec(codec)
  .with_intra_refresh(intra_refresh)`); `:57-58` (the log line that
  includes `(NVENC{refresh})` where `refresh` is `", intra-refresh"` when
  the flag is on); `:60` (the viewer hint).
- `crates/infinigpu-device/src/lib.rs:2524` (the WS server bind point
  that audit 36 will gate behind a `transport-webtransport` feature);
  `:2137-2263` (the device-side damage glue — `ScanoutBuffer`,
  `clamp_damage` — that audit 35 will consume).
- `client/infinipixel.html:74` (`canvas.getContext('2d', { alpha: false,
  desynchronized: true })` — the 2D context audit 37 replaces with
  WebGL); `:82-86` (the explicit "VIEW-ONLY" disclaimer that audit 39
  will retract); `:113` (`cctx.drawImage(cur.sprite, ...)` — cursor
  paint); `:221` (`ctx.drawImage(frame, 0, 0)` — frame paint).
- `docs/research/32-tracker-a-kernel-hook-audit.md` (the parallel
  Track-A audit; shares the `scripts/infinipixel-test.sh` harness but
  not the code path).

File:line citations in this doc are against HEAD (`1c1f8bf`, branch
`main`, 116 ahead of `origin/main`); they will drift as new commits
land — **re-grep before patching**. The TRACK-C-BASELINE.md line refs
have already drifted by hundreds of lines from when the BASELINE was
first written; this audit is the corrected cite set.