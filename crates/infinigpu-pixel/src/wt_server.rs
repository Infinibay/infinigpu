//! # infiniPixel v1 — WebTransport/QUIC transport (ADR-0009)
//!
//! This module is the **v1** transport rung for infiniPixel, gated behind the
//! `transport-webtransport` cargo feature so the default build keeps linking
//! only the WebSocket rung and the wtransport → quinn → rustls → ring stack is
//! resolved into `Cargo.lock` only when an operator opts in:
//!
//! ```text
//! cargo run  -p infinigpu-pixel-demo --features infinigpu-pixel/transport-webtransport
//! ```
//!
//! ## What this module ships today (the v1 skeleton)
//!
//! - A [`serve`] entry point that builds a `wtransport::Endpoint` from a local
//!   PEM-encoded TLS certificate (self-signed is fine for the dev path; a real
//!   deployment is expected to load a real cert) and accepts incoming
//!   HTTP/3 sessions on the requested UDP port.
//! - On a completed handshake the new session's stable connection index and
//!   peer UDP address are logged at `info` level, matching the contract the
//!   WebSocket path already uses (`log::info!("infiniPixel: client … connected")`).
//! - The same `Arc<Hub>` that the WebSocket rung uses is **already wired** —
//!   the WebTransport accept loop holds it, and the future v1 surfaces below
//!   will broadcast into it through the same `Hub::broadcast` /
//!   `Hub::broadcast_control` path that the WebSocket rung already uses, so a
//!   single encoder feeds both transports without a fork.
//!
//! ## v1 transport surfaces and remaining extensions
//!
//! The video, control, and bounded damage-tile send paths below are live. The
//! remaining notes describe extensions to those paths rather than missing
//! transport plumbing.
//!
//! 1. **Unreliable datagrams** for per-tile damage P-frames.
//!    - The v0 video lane is TCP-shaped (tungstenite over TCP), which is the
//!      reason the v1 ADR schedules damage here. Datagrams in QUIC are bounded
//!      by `max_datagram_frame_size` (typically ~1200 B on Ethernet) and
//!      unordered; the encoder must slice damage P-frames at the tile
//!      boundary, not at the access-unit boundary.
//!    - Sender-side wiring (audit 38 horizon δ, closed): the per-session
//!      `DamageLane` task spawned inside the handshake closure (search this
//!      file for `damage lane active`) bridges `ClientQueue::pop_damage()`
//!      into `session.send_datagram(proto::damage::Datagram::DamageTile {
//!      x, y, w, h, payload }.encode())`. The wire envelope (`u32×4 LE` rect
//!      prefix + payload bytes) lives at `lib.rs::proto::damage`, the per-client
//!      damage FIFO lives at `lib.rs::ClientQueueInner::damage`, and the
//!      hub fan-out method lives at `lib.rs::Hub::broadcast_with_damage`.
//!      Producer-side tile slicing is also live: the device passes its already-clamped
//!      changed rectangle to `PixelStreamer::submit_bgra_hinted_damage`, which emits a
//!      bounded, independently framed `XIPD` BGRA8 tile through
//!      `broadcast_with_damage`. Full-frame and over-budget regions remain exclusively
//!      on reliable video.
//!    - File: this module (DamageLane task) and `lib.rs` (wire + hub method).
//!
//! 2. **Reliable bidirectional streams** for control + keyframe priming.
//!    - The v0 cursor / plane sideband rides the same TCP socket as video;
//!      over WebTransport it must move to a dedicated bidirectional stream so
//!      a stalled datagram sender cannot head-of-line-block the cursor.
//!    - Surface: `let mut ctrl = session.open_bi(...).await?; ctrl.write_all(&plane_msg).await?;`
//!      mirroring the existing `ClientQueue::push_control` path on the WebSocket
//!      side — i.e. `Hub::broadcast_control` becomes a thin fan-out into both
//!      transports' per-client queues.
//!
//! 3. **Damage lanes** (independent streams per damage region).
//!    - The v1 ADR's headline win over SPICE: idle ⇒ ~0 bits. The lanes are
//!      owned by a per-session `DamageRouter` that subscribes to the
//!      `Hub::broadcast_with_damage` callback and routes each `(damage_rect, au_bytes)`
//!      pair to the lane whose viewport covers the rect. Sender-side plumbing
//!      is wired (see #1); the classifier itself lives in
//!      `crates/infinigpu-pixel/src/damage.rs` and classifies RECEIVED
//!      datagrams (peer → server) today. The routing-back-to-lane path on
//!      the receive side is the dual of #1.
//!    - File: `crates/infinigpu-pixel/src/damage.rs` (classifier) + this
//!      module (per-session routing).
//!
//! 4. **GDR (Gradual Decoder Refresh) / intra-refresh over the live lane.**
//!    - v0 has `EncoderConfig::intra_refresh` for NVENC. That setting still
//!      exists in v1, but the recovery story changes: instead of "client
//!      joins ⇒ wait up to one GOP for the next IDR", a WebTransport client
//!      receives a targeted GDR burst over the reliable stream when it joins,
//!      using the same `Hub::request_keyframe` primitive the WebSocket path
//!      already calls (`register`).
//!
//! 5. **WebGL composite surface** for browser-side cursor/UI overlay.
//!    - The current `proto::plane` sideband is sufficient for the
//!      rasterised-cursor path; the v1 plan is to add an optional
//!      `WebGL_COMPOSITE` plane type so the browser can promote a plane into
//!      a dedicated `<canvas>` and composite it on the GPU. This belongs in
//!      `proto::plane` (the wire contract) before it lands here.
//!
//! Surfaces (#1), (#2), and (#5) have their sender-side plumbing shipped —
//! see the `Hub::broadcast_*` doc-comments in `lib.rs` and the per-session
//! spawn block in this file's handshake closure. (#3) classifier + receiver-
//! side dispatch is shipped (see `damage.rs` and the datagram-echo loop below);
//! the producer-side tile slicing is the only remaining piece (audit 38 §4.1).
//! (#4) is a switch-over from "client joins ⇒ IDR" to "client joins ⇒
//! `request_keyframe` ⇒ IDR" — both surfaces already call the same primitive.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use wtransport::tls::error::PemLoadError;
use wtransport::tls::Identity;
use wtransport::Endpoint;

use crate::damage::{DamageClass, DamageRect, DamageRouter};
use crate::Hub;

/// Size in bytes of a wire-encoded [`DamageRect`] over the v1 transport —
/// four `u32` little-endian fields (`x`, `y`, `w`, `h`). Anything received
/// on a datagram that does not match this length falls back to the v0 echo
/// path so the v1 skeleton harness (`scripts/infinipixel-v1-test.sh`)
/// keeps asserting the unreliable surface end-to-end.
pub const DAMAGE_RECT_WIRE_LEN: usize = 16;

/// Maximum time we are willing to wait for the QUIC handshake to complete on
/// the server side. Mirrors the `WS_HANDSHAKE_TIMEOUT` discipline the
/// WebSocket rung uses: an open-but-stalled UDP flow must not wedge the
/// accept loop the way an open-but-stalled TCP flow used to.
pub const WT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Error type for [`serve`]. Thin wrapper over `wtransport`'s PEM-load error
/// so the v0 `PixelStreamer::new` signature stays untouched — the
/// WebTransport rung is opted into explicitly, not folded into the default
/// `new`.
#[derive(Debug)]
pub enum WtServeError {
    /// `wtransport` failed to read the PEM cert/key (missing file, malformed
    /// PEM, cert/key mismatch, etc.).
    Pem(PemLoadError),
    /// `Endpoint::server` or `local_addr()` failed — typically a UDP bind
    /// conflict or a runtime-construction failure.
    Io(std::io::Error),
    /// Caller passed a path that does not exist or is not a file. Detected
    /// before wtransport tries to read it, so the error message can name the
    /// exact path that was missing.
    CertMissing(PathBuf),
}

impl std::fmt::Display for WtServeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pem(e) => write!(f, "webtransport PEM load: {e}"),
            Self::Io(e) => write!(f, "webtransport endpoint: {e}"),
            Self::CertMissing(p) => write!(f, "TLS certificate not found at {}", p.display()),
        }
    }
}

impl std::error::Error for WtServeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Pem(e) => Some(e),
            Self::Io(e) => Some(e),
            Self::CertMissing(_) => None,
        }
    }
}

impl From<std::io::Error> for WtServeError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Bind a WebTransport/QUIC endpoint on `bind` (UDP), using the PEM-encoded
/// certificate at `cert_path` + private key at `key_path`, then enter an
/// accept loop that hands every successfully-handshaken session a spawned
/// task. The task body is the v1 skeleton: log the handshake completion,
/// then do nothing further (the v1 surfaces in the module-level docstring
/// will fill this in next).
///
/// Returns the **local UDP socket address the endpoint is bound to** — the
/// caller's only durable handle, because `wtransport::Endpoint` is not
/// `Clone` and must be kept alive by the spawned accept thread (the thread
/// runs forever; if it ever exits the endpoint drops and accepting stops).
/// A future `PixelStreamer::with_webtransport(...)` constructor will hold the
/// endpoint in a field whose lifetime ties to the streamer; for now the demo
/// binary calls this directly under `--features transport-webtransport`.
///
/// `hub` is the same `Arc<Hub>` the WebSocket rung already uses. The v1
/// damage/datagram surfaces (TODOs above) will broadcast into it; today the
/// parameter is held only so the accept loop can log a connection count
/// alongside the handshake and so the future change is local to this file.
pub async fn serve(
    hub: Arc<Hub>,
    bind: SocketAddr,
    cert_path: &Path,
    key_path: &Path,
) -> Result<SocketAddr, WtServeError> {
    if !cert_path.is_file() {
        return Err(WtServeError::CertMissing(cert_path.to_path_buf()));
    }
    if !key_path.is_file() {
        return Err(WtServeError::CertMissing(key_path.to_path_buf()));
    }

    // Self-signed dev path: `wtransport::tls::Identity::load_pemfiles` reads
    // the PEM bundle asynchronously and validates the cert + key together.
    // A real deployment swaps this for a managed cert; the wire-level
    // surface does not change.
    let identity = Identity::load_pemfiles(cert_path, key_path)
        .await
        .map_err(WtServeError::Pem)?;

    let config = wtransport::ServerConfig::builder()
        .with_bind_address(bind)
        .with_identity(identity)
        .build();

    let endpoint = Endpoint::server(config)?;
    let bound = endpoint.local_addr()?;
    log::info!(
        "infiniPixel WebTransport server on https://{bound} (UDP) — awaiting browser WebCodecs clients"
    );

    // The accept loop owns the endpoint for its entire lifetime; the endpoint
    // is not Clone, so we move it into the OS thread we spawn and run a
    // dedicated single-threaded Tokio runtime there. That is wasteful but
    // honest: it works, the connection handshake completes, and the v1
    // surfaces will replace this with a properly-runtime'd driver (likely a
    // small `#[tokio::main]` in the demo binary) when they land.
    let hub_for_loop = Arc::clone(&hub);
    std::thread::Builder::new()
        .name("infinigpu-pixel-wt-accept".into())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    log::error!("infiniPixel WebTransport: cannot start Tokio runtime: {e}");
                    return;
                }
            };
            rt.block_on(async move {
                loop {
                    let incoming = endpoint.accept().await;
                    // Per-session handshake task. v1 surfaces (damage router,
                    // datagram lane, control stream) will be added here; for
                    // now the task exists only to log the completed
                    // handshake, satisfying the v1-skeleton contract.
                    let hub_for_session = Arc::clone(&hub_for_loop);
                    // Per-session IDR-trigger handle: `Hub::register_client` already fires
                    // `request_keyframe()` for every transport-agnostic join (lib.rs:1230) and the
                    // GDR_PRIME sentinel that primes the control FIFO (lib.rs:1229). This explicit
                    // re-fire is the per-session per-transport symmetric piece that the lib.rs:1224
                    // doc-comment calls "TODO(4) at wt_server.rs:509" — it makes the WebTransport
                    // rung's encoder-side IDR burst explicit (so the IDR lands even if the encoder
                    // was idle at registration time), and gives a parseable log line a harness can
                    // assert. `request_keyframe()` is idempotent (AtomicBool set), so duplicating
                    // the Hub-path call costs one store and zero encoder work.
                    let hub_idr_for_session = Arc::clone(&hub_for_session);
                    let handshake = async move {
                        let request = match incoming.await {
                            Ok(r) => r,
                            Err(e) => {
                                log::warn!(
                                    "infiniPixel WebTransport: handshake failed: {e}"
                                );
                                return;
                            }
                        };
                        let session = match request.accept().await {
                            Ok(s) => s,
                            Err(e) => {
                                log::warn!(
                                    "infiniPixel WebTransport: session accept failed: {e}"
                                );
                                return;
                            }
                        };
                        // Stable QUIC connection id + peer UDP address —
                        // same shape as the WebSocket rung's `peer_addr()`
                        // log, modulo protocol.
                        let conn_idx = session.stable_id();
                        let peer = session.remote_address();
                        log::info!(
                            "infiniPixel WebTransport: handshake completed \
                             (conn={conn_idx}, peer={peer}, total clients={})",
                            hub_for_session.client_count()
                        );

                        // ---- v1 video lane: register as a Hub client and
                        // stream encoded frames onto a reliable bidi stream.
                        //
                        // This is the change that turns the WebTransport
                        // rung from a handshake/datagram-echo skeleton into
                        // a real display transport. `Hub::register_client`
                        // is the transport-agnostic twin of the WebSocket
                        // path's `Hub::register`: it primes the late client
                        // with the cached keyframe + plane state under the
                        // one Hub lock and requests a fresh IDR, then hands
                        // back a bounded `ClientQueue` + alive flag. A
                        // single NVENC encoder now feeds BOTH transports
                        // through the same `Hub::broadcast` fan-out.
                        //
                        // The draining is async (the queue's `pop()` is a
                        // blocking condvar wait), so a dedicated Tokio task
                        // bridges it: it loops `spawn_blocking(q.pop())`
                        // and forwards each framed access unit over a Tokio
                        // mpsc to a writer task that owns one reliable bidi
                        // stream for the lifetime of the session. Two tasks
                        // because the blocking-pop and the async
                        // stream-write have different driver models and
                        // neither should block the other.
                        //
                        // On any stream write failure the video lane tears
                        // itself down: it marks `alive=false` and closes the
                        // queue (mirroring the WebSocket send thread's
                        // eviction contract), so the Hub reaps the client on
                        // its next broadcast and the encoder's IDR flag is
                        // not held by a dead session.
                        let registered = hub_for_session.register_client();
                        let (video_tx, video_task) = match registered {
                            Some((q, alive)) => {
                                let (tx, mut rx) =
                                    tokio::sync::mpsc::channel::<Arc<[u8]>>(8);
                                // Bridge: blocking queue pop -> async mpsc.
                                // `spawn_blocking` parks the blocking wait on
                                // the Tokio blocking-pool thread instead of
                                // the current-thread runtime, so the writer
                                // task below keeps making progress.
                                let tx_clone = tx.clone();
                                let q_clone: Arc<crate::ClientQueue> = Arc::clone(&q);
                                tokio::task::spawn_blocking(move || {
                                    while let Some(msg) = q_clone.pop() {
                                        // `blocking_send` applies backpressure
                                        // when the mpsc is full; `None` means
                                        // the writer went away (session
                                        // closed) so stop draining.
                                        if tx_clone.blocking_send(msg).is_err() {
                                            break;
                                        }
                                    }
                                });
                                // Writer: own one reliable bidi stream and
                                // pump framed access units onto it. The stream
                                // stays open for the whole session; closing
                                // the session or a write error ends the task
                                // and tears down the client.
                                let session_clone = session.clone();
                                let alive_clone: Arc<AtomicBool> = Arc::clone(&alive);
                                let q_clone2: Arc<crate::ClientQueue> = Arc::clone(&q);
                                let writer = tokio::spawn(async move {
                                    let mut send = match session_clone.open_bi().await {
                                        Ok(opening) => match opening.await {
                                            Ok((send, _recv)) => send,
                                            Err(e) => {
                                                log::warn!(
                                                    "infiniPixel WebTransport: video stream \
                                                     open failed (conn={conn_idx}): {e}"
                                                );
                                                alive_clone.store(false, Ordering::Release);
                                                q_clone2.close();
                                                return;
                                            }
                                        },
                                        Err(e) => {
                                            log::warn!(
                                                "infiniPixel WebTransport: video stream \
                                                 open failed (conn={conn_idx}): {e}"
                                            );
                                            alive_clone.store(false, Ordering::Release);
                                            q_clone2.close();
                                            return;
                                        }
                                    };
                                    log::info!(
                                        "infiniPixel WebTransport: video lane active \
                                         (conn={conn_idx}, peer={peer})"
                                    );
                                    while let Some(msg) = rx.recv().await {
                                        if send.write_all(msg.as_ref()).await.is_err() {
                                            log::warn!(
                                                "infiniPixel WebTransport: video stream write \
                                                 failed (conn={conn_idx}) — ending video lane"
                                            );
                                            alive_clone.store(false, Ordering::Release);
                                            q_clone2.close();
                                            break;
                                        }
                                    }
                                    // Drained cleanly (bridge ended because the
                                    // queue closed) — finish the send half.
                                    let _ = send.finish().await;
                                });

                                // ---- Control plane (audit 36, TODO(2)). ----
                                //
                                // A SECOND reliable bidi stream that carries only plane-sideband
                                // (cursor / future media) messages. It is the bridge of
                                // `Hub::broadcast_control` to the browser — the same `Hub` the
                                // WebSocket rung already drains, just on a separate sink so a
                                // video overflow shed (which only clears
                                // `ClientQueueInner::items`, not `.control`) cannot drop the
                                // cursor while the downlink is congested.
                                //
                                // Same bridge pattern as the video lane above, but drains
                                // `pop_control()` instead of `pop()`. The two FIFOs share one
                                // `Arc<ClientQueue>`; cloning it here is a refcount bump. On any
                                // stream failure the control lane marks `alive=false` and closes
                                // the queue, mirroring the video lane's teardown contract — so
                                // the Hub reaps the client on its next broadcast regardless of
                                // which lane failed.
                                //
                                // Closes `wt_server.rs` TODO(2) at lines 402-408.
                                let (ctx, mut crx) =
                                    tokio::sync::mpsc::channel::<Arc<[u8]>>(8);
                                let ctx_clone = ctx.clone();
                                let cq_clone: Arc<crate::ClientQueue> = Arc::clone(&q);
                                tokio::task::spawn_blocking(move || {
                                    while let Some(msg) = cq_clone.pop_control() {
                                        if ctx_clone.blocking_send(msg).is_err() {
                                            break;
                                        }
                                    }
                                });
                                let session_ctrl = session.clone();
                                let alive_ctrl: Arc<AtomicBool> = Arc::clone(&alive);
                                let cq_clone2: Arc<crate::ClientQueue> = Arc::clone(&q);
                                let _control_writer = tokio::spawn(async move {
                                    let mut send = match session_ctrl.open_bi().await {
                                        Ok(opening) => match opening.await {
                                            Ok((send, _recv)) => send,
                                            Err(e) => {
                                                log::warn!(
                                                    "infiniPixel WebTransport: control stream \
                                                     open failed (conn={conn_idx}): {e}"
                                                );
                                                alive_ctrl.store(false, Ordering::Release);
                                                cq_clone2.close();
                                                return;
                                            }
                                        },
                                        Err(e) => {
                                            log::warn!(
                                                "infiniPixel WebTransport: control stream \
                                                 open failed (conn={conn_idx}): {e}"
                                            );
                                            alive_ctrl.store(false, Ordering::Release);
                                            cq_clone2.close();
                                            return;
                                        }
                                    };
                                    log::info!(
                                        "infiniPixel WebTransport: control lane active \
                                         (conn={conn_idx})"
                                    );
                                    while let Some(msg) = crx.recv().await {
                                        if send.write_all(msg.as_ref()).await.is_err() {
                                            log::warn!(
                                                "infiniPixel WebTransport: control stream \
                                                 write failed (conn={conn_idx}) — ending control lane"
                                            );
                                            alive_ctrl.store(false, Ordering::Release);
                                            cq_clone2.close();
                                            break;
                                        }
                                    }
                                    let _ = send.finish().await;
                                });

                                // ---- v1 surface #1 + #3: damage-tile lane (sender). ----
                                //
                                // Same bridge pattern as the video/control lanes, but drains
                                // `pop_damage()` (the third FIFO on `ClientQueueInner`) and forwards
                                // each (rect, payload) pair to a writer task that ships it as a
                                // [`proto::damage::Datagram::DamageTile`] on the QUIC unreliable
                                // surface (`session.send_datagram`). The wire shape is 16 bytes of
                                // `x, y, w, h` (LE u32 × 4) followed by the framed XIPD payload; the
                                // browser reads the prefix and dispatches the remainder to its tile
                                // decoder. Same per-session teardown contract as the other lanes
                                // (mark alive=false + close the queue on the first write failure).
                                //
                                // The device's changed-region present path now calls
                                // `PixelStreamer::submit_bgra_hinted_damage`; bounded raw-BGRA tiles
                                // reach this queue while the complete encoded frame remains on the
                                // reliable video lane. Oversized/full-frame regions deliberately fall
                                // back to reliable video and never enter this task.
                                let (dtx, mut drx) =
                                    tokio::sync::mpsc::channel::<(crate::damage::DamageRect, Arc<[u8]>)>(8);
                                let dtx_clone = dtx.clone();
                                let dq_clone: Arc<crate::ClientQueue> = Arc::clone(&q);
                                tokio::task::spawn_blocking(move || {
                                    while let Some(t) = dq_clone.pop_damage() {
                                        if dtx_clone.blocking_send(t).is_err() {
                                            break;
                                        }
                                    }
                                });
                                let session_dl = session.clone();
                                let alive_dl: Arc<AtomicBool> = Arc::clone(&alive);
                                let dq_clone2: Arc<crate::ClientQueue> = Arc::clone(&q);
                                let _damage_writer = tokio::spawn(async move {
                                    log::info!(
                                        "infiniPixel WebTransport: damage lane active \
                                         (conn={conn_idx}, peer={peer})"
                                    );
                                    while let Some((rect, payload)) = drx.recv().await {
                                        let Some(encoded_len) = damage_datagram_len(payload.len()) else {
                                            log::warn!(
                                                "infiniPixel WebTransport: damage tile length overflow \
                                                 (conn={conn_idx}, peer={peer}, rect={},{},{},{}) — dropping tile",
                                                rect.x, rect.y, rect.w, rect.h
                                            );
                                            continue;
                                        };
                                        let max_datagram_size = session_dl.max_datagram_size();
                                        if !datagram_fits(encoded_len, max_datagram_size) {
                                            log::warn!(
                                                "infiniPixel WebTransport: damage tile exceeds negotiated \
                                                 datagram limit (conn={conn_idx}, peer={peer}, \
                                                 rect={},{},{},{}, bytes={encoded_len}, max={:?}) — dropping tile",
                                                rect.x, rect.y, rect.w, rect.h, max_datagram_size
                                            );
                                            continue;
                                        }
                                        let dt = crate::proto::damage::Datagram::DamageTile {
                                            x: rect.x,
                                            y: rect.y,
                                            w: rect.w,
                                            h: rect.h,
                                            payload,
                                        };
                                        let bytes = dt.encode();
                                        debug_assert_eq!(bytes.len(), encoded_len);
                                        if session_dl.send_datagram(&bytes).is_err() {
                                            log::warn!(
                                                "infiniPixel WebTransport: damage datagram \
                                                 send failed (conn={conn_idx}, peer={peer}, \
                                                 rect={},{},{},{}) — ending damage lane",
                                                rect.x, rect.y, rect.w, rect.h
                                            );
                                            alive_dl.store(false, Ordering::Release);
                                            dq_clone2.close();
                                            return;
                                        }
                                        log::info!(
                                            "infiniPixel WebTransport: damage tile sent \
                                             (conn={conn_idx}, peer={peer}, \
                                             rect={},{},{},{}, bytes={})",
                                            rect.x, rect.y, rect.w, rect.h,
                                            bytes.len()
                                        );
                                    }
                                    log::info!(
                                        "infiniPixel WebTransport: damage lane ended \
                                         (conn={conn_idx}, queue drained/closed)"
                                    );
                                });

                                (tx, writer)
                            }
                            None => {
                                log::warn!(
                                    "infiniPixel WebTransport: refusing video lane — \
                                     client limit reached (conn={conn_idx})"
                                );
                                // No queue, no video lane; the datagram task
                                // below still runs so the handshake contract
                                // (datagram echo) is preserved.
                                let (tx, _rx) = tokio::sync::mpsc::channel(1);
                                (tx, tokio::spawn(async {}))
                            }
                        };
                        let _ = video_tx; // held by the bridge via clone

                        // ---- v1 surface #1: inbound unreliable datagram router. ----
                        //
                        // Outbound changed-region tiles are handled by the DamageLane above. This
                        // independent receive loop classifies peer datagrams and preserves the
                        // legacy bounded echo path for payloads that do not name a routed surface.
                        //
                        // The session is moved into the spawned task
                        // because `Connection` is not `Clone`; moving it
                        // lets the accept-loop handshake await the next
                        // incoming request immediately. The task holds the
                        // session until the peer disconnects, then drops
                        // it.
                        //
                        // v1 surface #2 (control plane) — closed at L391-409.
                        //
                        // The reliable bidi stream that bridges
                        // `Hub::broadcast_control` to the browser lives
                        // there; L409 itself reads "Closes `wt_server.rs`
                        // TODO(2) at lines 402-408." (audit 36, commit
                        // b0e8b9a). No v1 surface is still TODO — see the
                        // v1 surface #3 / #4 / #5 markers below.
                        //
                        // ---- v1 surface #3: damage lanes. ----
                        //
                        // A per-session `DamageRouter` classifies every
                        // datagram whose payload is exactly 16 bytes as a
                        // little-endian `DamageRect{x,y,w,h}`. The classifier
                        // picks one of two lanes:
                        //
                        // * `DamageClass::Dynamic`   -> re-emitted on the
                        //   unreliable QUIC datagram surface (the same
                        //   `send_datagram` the echo below uses).
                        // * `DamageClass::UiStatic`  -> opened as a fresh
                        //   reliable bidirectional stream via
                        //   `session.open_bi().await` and written via
                        //   `SendStream::write_all`, then finished.
                        //
                        // Payloads that are NOT 16 bytes fall through to
                        // the v0 datagram-echo path below so the v1
                        // skeleton harness keeps asserting the unreliable
                        // surface end-to-end. The router is a pure
                        // classifier; it never inspects a clock, so the
                        // routing decision is deterministic and parseable
                        // from the logs.
                        //
                        // v1 surface #4 (GDR priming — wired): the wire-level
                        //   "expect IDR soon" hint lives on the control FIFO the
                        //   Hub primes at registration; see `Hub::register_client`
                        //   (lib.rs:1229) and `proto::control::GDR_PRIME`. The browser
                        //   reads it as a 1-byte marker before the 4-byte magic
                        //   parser and resets its decoder, so the encoder's
                        //   respawned IDR configures cleanly. The encoder-side
                        //   `request_keyframe()` call is wired in TWO places
                        //   now: (a) inside `Hub::register_client` at lib.rs:1230
                        //   (transport-agnostic, fires for every joining client);
                        //   (b) explicitly inside the per-session tokio::spawn below
                        //   (transport-specific, fires once each WebTransport
                        //   session completes its handshake — see the
                        //   `hub_idr_for_session.request_keyframe()` call a few
                        //   lines down). The pair is redundant by design: (a)
                        //   covers all transports and (b) is the parseable
                        //   per-WebTransport-session hook a harness asserts
                        //   against (audit 38 horizon β).
                        //
                        // v1 surface #5 (WEBGL_COMPOSITE — fan-out shipped):
                        //   incoming datagrams whose `PlaneHeader` parses with
                        //   `op == WEBGL_COMPOSITE` are no longer echoed on the
                        //   originating `send_datagram` surface — they are
                        //   fanned out through `Hub::broadcast_control`, the
                        //   transport-agnostic plane sideband the WebSocket
                        //   path already uses (`PixelStreamer::send_plane` at
                        //   lib.rs:2184). `WEBGL_COMPOSITE` falls into the
                        //   `_ => {}` cache arm of `broadcast_control`, so no
                        //   Hub-side priming cache is mutated — every plane is
                        //   a transient broadcast only. The originating
                        //   session receives the bytes on its own registered
                        //   `q` (because `broadcast_control` is server-wide
                        //   fan-out) but emits nothing back on its QUIC
                        //   datagram surface, because the WebTransport
                        //   per-session task has no `q`-drain attached to the
                        //   QUIC session — the bytes stay buffered and never
                        //   reach the browser twice (natural self-suppression;
                        //   if a QUIC drain lands later as part of horizon δ,
                        //   it will need to suppress self-echo explicitly).
                        //   WebSocket clients pick up the plane through their
                        //   existing drain threads, unchanged. The browser
                        //   side at a69c6a9 already promotes the body into
                        //   its own `<canvas>`, so multi-client VM GPU
                        //   access works end-to-end once more than one
                        //   session is connected. (audit 38 horizon γ)
                        tokio::spawn(async move {
                            // v1 surface #4 (GDR priming): explicitly ask the
                            // active encoder to emit a fresh IDR on the next
                            // submitted frame for THIS WebTransport session.
                            // The Hub path also fired inside `register_client`
                            // (lib.rs:1230), so this call is the redundant
                            // per-transport symmetric piece documented in the
                            // v1 surface #4 block above — it makes the
                            // WebTransport-rung IDR burst explicit and gives
                            // the harness a parseable per-session log line to
                            // assert (audit 38 horizon β).
                            //
                            // `Hub::request_keyframe()` is `&self` + an
                            // `AtomicBool` store (`Ordering::Release`), so it
                            // is safe to call from the per-session task and
                            // idempotent against the Hub path's call.
                            hub_idr_for_session.request_keyframe();
                            log::info!(
                                "infiniPixel WebTransport: gdr_prime_idr_requested \
                                 (peer={peer}, conn={conn_idx}, total clients={})",
                                hub_idr_for_session.client_count()
                            );

                            // Per-session damage classifier. State is local
                            // to this task; the router is `Send` but not
                            // `Sync`, and we never share it across tasks.
                            let mut router = DamageRouter::new();
                            loop {
                                match session.receive_datagram().await {
                                    Ok(datagram) => {
                                        let payload = datagram.payload();
                                        let size = payload.len();
                                        // v1 surface #5: WEBGL_COMPOSITE.
                                        // If the datagram parses as a plane
                                        // header whose op is WEBGL_COMPOSITE,
                                        // fan out the framed payload through
                                        // `Hub::broadcast_control` (see the v1
                                        // surface #5 block in the spawn-block
                                        // docstring above for the rationale
                                        // and the natural self-suppression
                                        // argument).
                                        if is_webgl_composite_datagram(payload.as_ref()) {
                                            let Some((plane_hdr, _rgba)) =
                                                crate::parse_webgl_composite_message(payload.as_ref())
                                            else {
                                                log::warn!(
                                                    "infiniPixel WebTransport: rejected malformed \
                                                     webgl_composite (peer={peer}, size={size}, \
                                                     conn={conn_idx})"
                                                );
                                                continue;
                                            };
                                            // Fan-out via the Hub
                                            // (`broadcast_control`) instead of
                                            // `session.send_datagram`. The payload
                                            // is the already-framed wire bytes
                                            // (header + body) — we forward them
                                            // verbatim so WS clients' drain
                                            // threads see the same wire shape
                                            // they would from `send_plane`. See
                                            // the v1 surface #5 comment block
                                            // above for the self-suppression
                                            // argument.
                                            hub_idr_for_session
                                                .broadcast_control(payload.as_ref().to_vec());
                                            log::info!(
                                                "infiniPixel WebTransport: webgl_composite broadcast \
                                                 (peer={peer}, size={size}, conn={conn_idx}, \
                                                 plane_id={}, payload_len={}, total clients={})",
                                                plane_hdr.plane_id,
                                                plane_hdr.payload_len,
                                                hub_idr_for_session.client_count()
                                            );
                                            continue;
                                        }
                                        // v1 surface #3: damage lanes. If
                                        // the payload parses as a
                                        // little-endian `DamageRect`, route
                                        // it onto the lane the classifier
                                        // picks. Otherwise fall back to the
                                        // v0 datagram-echo path below.
                                        if size == DAMAGE_RECT_WIRE_LEN {
                                            if let Some(rect) =
                                                decode_damage_rect(payload.as_ref())
                                            {
                                                match router.classify(&rect) {
                                                    DamageClass::Dynamic => {
                                                        let max_datagram_size =
                                                            session.max_datagram_size();
                                                        if !datagram_fits(size, max_datagram_size) {
                                                            log::warn!(
                                                                "infiniPixel WebTransport: dynamic damage exceeds \
                                                                 negotiated datagram limit (peer={peer}, \
                                                                 size={size}, max={max_datagram_size:?}, \
                                                                 conn={conn_idx}, rect={},{},{},{}) — dropping",
                                                                rect.x,
                                                                rect.y,
                                                                rect.w,
                                                                rect.h
                                                            );
                                                            continue;
                                                        }
                                                        if session
                                                            .send_datagram(payload.as_ref())
                                                            .is_ok()
                                                        {
                                                            log::info!("infiniPixel WebTransport: damage lane=ui_dynamic (peer={}, size={}, conn={}, rect={},{},{},{})", peer, size, conn_idx, rect.x, rect.y, rect.w, rect.h);
                                                        } else {
                                                            log::warn!(
                                                                "infiniPixel WebTransport: damage datagram send \
                                                                 failed (peer={peer}, size={size}, \
                                                                 conn={conn_idx}, \
                                                                 rect={},{},{},{}) — ending damage loop",
                                                                rect.x,
                                                                rect.y,
                                                                rect.w,
                                                                rect.h
                                                            );
                                                            break;
                                                        }
                                                    }
                                                    DamageClass::UiStatic => {
                                                        // Reliable lane: open
                                                        // a fresh bidirectional
                                                        // stream per UI tile.
                                                        // Fire-and-forget on
                                                        // the recv half; the
                                                        // v1 rung does not
                                                        // expect a client
                                                        // response.
                                                        // `Connection::open_bi` returns the
                                                        // `OpeningBiStream`
                                                        // future; awaiting it
                                                        // resolves to
                                                        // `(SendStream,
                                                        // RecvStream)`. We
                                                        // bind the outer
                                                        // future, then await
                                                        // the inner one, then
                                                        // match on the
                                                        // `(send, recv)`
                                                        // pair.
                                                        let open_bi = session
                                                            .open_bi()
                                                            .await;
                                                        match open_bi {
                                                            Ok(opening) => {
                                                                match opening.await {
                                                                    Ok((mut send, _recv)) => {
                                                                        let write_ok = send
                                                                            .write_all(
                                                                                payload.as_ref(),
                                                                            )
                                                                            .await
                                                                            .is_ok();
                                                                        if write_ok {
                                                                            let _ = send.finish().await;
                                                                            log::info!("infiniPixel WebTransport: damage lane=ui_static (peer={}, size={}, conn={}, rect={},{},{},{})", peer, size, conn_idx, rect.x, rect.y, rect.w, rect.h);
                                                                        } else {
                                                                            log::warn!(
                                                                                "infiniPixel WebTransport: damage reliable write \
                                                                                 failed (peer={peer}, size={size}, \
                                                                                 conn={conn_idx}, \
                                                                                 rect={},{},{},{}) — ending damage loop",
                                                                                rect.x,
                                                                                rect.y,
                                                                                rect.w,
                                                                                rect.h
                                                                            );
                                                                            break;
                                                                        }
                                                                    }
                                                                    Err(e) => {
                                                                        log::warn!(
                                                                            "infiniPixel WebTransport: damage open_bi await failed \
                                                                             (peer={peer}, size={size}, \
                                                                             conn={conn_idx}, \
                                                                             rect={},{},{},{}, reason={e}) — ending damage loop",
                                                                            rect.x,
                                                                            rect.y,
                                                                            rect.w,
                                                                            rect.h
                                                                        );
                                                                        break;
                                                                    }
                                                                }
                                                            }
                                                            Err(e) => {
                                                                log::warn!(
                                                                    "infiniPixel WebTransport: damage open_bi \
                                                                     failed (peer={peer}, size={size}, \
                                                                     conn={conn_idx}, \
                                                                     rect={},{},{},{}, reason={e}) — ending damage loop",
                                                                    rect.x,
                                                                    rect.y,
                                                                    rect.w,
                                                                    rect.h
                                                                );
                                                                break;
                                                            }
                                                        }
                                                    }
                                                }
                                                continue;
                                            }
                                        }
                                        // v0 path: datagram echo for any
                                        // payload that is not a damage
                                        // rect. Preserved textually from
                                        // Stage 3 so the v1 skeleton
                                        // harness keeps asserting the
                                        // unreliable surface end-to-end.
                                        let max_datagram_size = session.max_datagram_size();
                                        if !datagram_fits(size, max_datagram_size) {
                                            log::warn!(
                                                "infiniPixel WebTransport: echo exceeds negotiated \
                                                 datagram limit (peer={peer}, size={size}, \
                                                 max={max_datagram_size:?}, conn={conn_idx}) — dropping"
                                            );
                                            continue;
                                        }
                                        if session
                                            .send_datagram(payload.as_ref())
                                            .is_ok()
                                        {
                                            log::info!("infiniPixel WebTransport: datagram echoed (peer={}, size={}, conn={})", peer, size, conn_idx);
                                        } else {
                                            log::warn!(
                                                "infiniPixel WebTransport: datagram send \
                                                 failed (peer={peer}, size={size}, \
                                                 conn={conn_idx}) — ending echo loop"
                                            );
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        log::info!(
                                            "infiniPixel WebTransport: datagram echo loop \
                                             ended (conn={conn_idx}, reason={e})"
                                        );
                                        break;
                                    }
                                }
                            }
                            // Hold the session until the peer closes, then
                            // drop it. `closed()` resolves when either side
                            // initiates close; we await it and let the
                            // session drop, mirroring the v0 WebSocket rung.
                            let _ = session.closed().await;
                            log::info!(
                                "infiniPixel WebTransport: session closed (conn={conn_idx})"
                            );
                        });
                        // Wait for the video writer to finish (stream error or
                        // session close) before the handshake task returns, so
                        // the per-session bookkeeping is consistent with the
                        // datagram task's `session.closed()` await above.
                        let _ = video_task.await;
                    };
                    // Bound the handshake so an open-but-stalled UDP flow
                    // can't wedge the accept loop, matching the WS rung.
                    if tokio::time::timeout(WT_HANDSHAKE_TIMEOUT, handshake)
                        .await
                        .is_err()
                    {
                        log::warn!(
                            "infiniPixel WebTransport: handshake timed out after {:?}",
                            WT_HANDSHAKE_TIMEOUT
                        );
                    }
                }
            });
        })
        .expect("spawn infinigpu-pixel-wt-accept thread");

    Ok(bound)
}

/// Identify the WebGL-composite datagram family before strict header parsing, so malformed
/// version/reserved encodings are dropped rather than falling through to the legacy echo path.
fn is_webgl_composite_datagram(buf: &[u8]) -> bool {
    buf.get(..4) == Some(crate::proto::plane::MAGIC.to_le_bytes().as_slice())
        && buf.get(5) == Some(&crate::proto::plane::op::WEBGL_COMPOSITE)
}

/// Compute the complete damage datagram size without allocating its wire envelope.
fn damage_datagram_len(payload_len: usize) -> Option<usize> {
    DAMAGE_RECT_WIRE_LEN.checked_add(payload_len)
}

/// Whether an outgoing datagram fits this connection's currently negotiated QUIC limit.
///
/// Incoming and outgoing limits may be asymmetric, so even an echoed payload is checked here.
/// `None` means outgoing datagram support is unavailable; callers drop unreliable work while
/// leaving the session's reliable streams alive.
fn datagram_fits(encoded_len: usize, max_datagram_size: Option<usize>) -> bool {
    max_datagram_size.is_some_and(|max| encoded_len <= max)
}

/// Decode a 16-byte little-endian `DamageRect{x,y,w,h}` from a datagram
/// payload. Returns `None` when the buffer is not exactly
/// [`DAMAGE_RECT_WIRE_LEN`] bytes — the caller treats that as "not a
/// damage rect" and falls through to the v0 echo path. The wire layout
/// matches the field order in [`DamageRect`].
fn decode_damage_rect(buf: &[u8]) -> Option<DamageRect> {
    if buf.len() != DAMAGE_RECT_WIRE_LEN {
        return None;
    }
    let read_u32 = |off: usize| -> Option<u32> {
        let bytes: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    };
    Some(DamageRect {
        x: read_u32(0)?,
        y: read_u32(4)?,
        w: read_u32(8)?,
        h: read_u32(12)?,
    })
}

#[cfg(test)]
#[cfg(feature = "transport-webtransport")]
mod tests {
    use super::*;

    fn composite_message(flags: u8) -> Vec<u8> {
        let hdr = crate::PlaneHeader {
            op: crate::proto::plane::op::WEBGL_COMPOSITE,
            plane_kind: crate::proto::plane::kind::VIDEO,
            flags,
            plane_id: 7,
            codec_or_format: crate::proto::plane::webgl_composite::FORMAT_RGBA8,
            z_order: 3,
            width: 2,
            height: 1,
            hot_x: 0,
            hot_y: 0,
            pos_x: 0,
            pos_y: 0,
            payload_len: 8,
        };
        hdr.message(&[1, 2, 3, 255, 4, 5, 6, 255])
    }

    #[test]
    fn webgl_composite_ingress_accepts_only_canonical_messages() {
        for flags in [0, crate::proto::plane::flags::PREMULTIPLIED] {
            let message = composite_message(flags);
            assert_eq!(crate::parse_webgl_composite_message(&message).unwrap().0.flags, flags);
        }

        for (offset, bytes) in [
            (5, vec![crate::proto::plane::op::DATA]),
            (6, vec![crate::proto::plane::kind::CURSOR]),
            (7, vec![crate::proto::plane::flags::VISIBLE]),
            (12, vec![2]),
            (16, 0u16.to_le_bytes().to_vec()),
            (16, 4097u16.to_le_bytes().to_vec()),
            (20, 1u16.to_le_bytes().to_vec()),
            (24, 1i32.to_le_bytes().to_vec()),
            (32, 7u32.to_le_bytes().to_vec()),
        ] {
            let mut message = composite_message(0);
            message[offset..offset + bytes.len()].copy_from_slice(&bytes);
            assert!(
                crate::parse_webgl_composite_message(&message).is_none(),
                "accepted mutation at {offset}"
            );
        }

        let mut truncated = composite_message(0);
        truncated.pop();
        assert!(crate::parse_webgl_composite_message(&truncated).is_none());
        let mut trailing = composite_message(0);
        trailing.push(0);
        assert!(crate::parse_webgl_composite_message(&trailing).is_none());

        let mut bad_version = composite_message(0);
        bad_version[4] = crate::proto::plane::VERSION.wrapping_add(1);
        assert!(is_webgl_composite_datagram(&bad_version));
        assert!(crate::parse_webgl_composite_message(&bad_version).is_none());
        let mut reserved = composite_message(0);
        reserved[14] = 1;
        assert!(is_webgl_composite_datagram(&reserved));
        assert!(crate::parse_webgl_composite_message(&reserved).is_none());
        let data = {
            let mut message = composite_message(0);
            message[5] = crate::proto::plane::op::DATA;
            message
        };
        assert!(!is_webgl_composite_datagram(&data));
    }

    #[test]
    fn damage_lane_enforces_the_negotiated_datagram_ceiling() {
        let payload_len = 1184;
        let encoded_len = damage_datagram_len(payload_len).expect("small tile length");
        assert_eq!(encoded_len, 1200);
        assert!(datagram_fits(encoded_len, Some(1200)));
        assert!(!datagram_fits(encoded_len, Some(1199)));
        assert!(!datagram_fits(encoded_len, None));
        assert_eq!(damage_datagram_len(usize::MAX), None);
    }

    #[test]
    fn decode_damage_rect_round_trips_le() {
        let r = DamageRect {
            x: 0x0102_0304,
            y: 0x0506_0708,
            w: 0x090a_0b0c,
            h: 0x0d0e_0f10,
        };
        let mut buf = [0u8; DAMAGE_RECT_WIRE_LEN];
        buf[0..4].copy_from_slice(&r.x.to_le_bytes());
        buf[4..8].copy_from_slice(&r.y.to_le_bytes());
        buf[8..12].copy_from_slice(&r.w.to_le_bytes());
        buf[12..16].copy_from_slice(&r.h.to_le_bytes());
        let out = decode_damage_rect(&buf).expect("16-byte buffer must decode");
        assert_eq!(out, r);
    }

    #[test]
    fn decode_damage_rect_rejects_wrong_length() {
        assert!(decode_damage_rect(&[]).is_none());
        assert!(decode_damage_rect(&[0u8; 8]).is_none());
        assert!(decode_damage_rect(&[0u8; 15]).is_none());
        assert!(decode_damage_rect(&[0u8; 17]).is_none());
        // The 28-byte v1 echo probe payload must NOT decode as a rect,
        // so it falls through to the v0 echo path.
        let probe = b"infiniPixel-v1-datagram-echo";
        assert_eq!(probe.len(), 28);
        assert!(decode_damage_rect(probe).is_none());
    }
}