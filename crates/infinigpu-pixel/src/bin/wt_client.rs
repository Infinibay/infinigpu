//! `infinigpu-pixel-wt-client --url <https://host:port> --fingerprint <sha256-hex>`
//!
//! infiniPixel v1 WebTransport/QUIC **client** rung (ADR-0009). Dials the URL
//! over HTTP/3 with the SHA-256 fingerprint of the server's certificate pinned
//! via `ClientConfigBuilder::with_server_certificate_hashes`, then prints
//! exactly one of:
//!
//! - `HANDSHAKE_OK`  on stdout + exit 0 — the QUIC handshake completed and the
//!   WebTransport session was established.
//! - `DATAGRAM_ECHO_OK: sent=<N> recv=<N>` on stdout + exit 0 — a fixed
//!   unreliable datagram was sent to the server and the server echoed it back
//!   within the 2 s timeout. The byte counts match the wire payload length.
//!   The client then closes the session cleanly so the harness gets a
//!   deterministic exit.
//! - `HANDSHAKE_FAIL: <reason>` on stdout + non-zero exit code — any failure
//!   from arg parsing, URL validation, fingerprint parsing, endpoint creation,
//!   or the `Endpoint::connect(...).await` call itself. The reason is the
//!   `Display` form of the underlying `wtransport::ConnectingError` (or of the
//!   arg-parse message), so the harness can pipe it to log without a second
//!   tool.
//! - `DATAGRAM_ECHO_FAIL: <reason>` on stdout + non-zero exit code — the
//!   handshake succeeded but the datagram round-trip did not. `<reason>` is
//!   one of: `send_datagram error: ...`, `receive_datagram error: ...`,
//!   `timed out after 2s waiting for echo`, or `payload mismatch (got N bytes,
//!   expected M bytes)`.
//!
//! After DATAGRAM_ECHO_OK the client drives two concurrent tasks to verify
//! the damage-aware lane split (ADR-0009 follow-on):
//!
//! - `TILE_LANE_OK: tiles=<N> bytes=<M>` on stdout — at least one reliable
//!   bidirectional stream was accepted by the server and at least one payload
//!   was fully read. The client spawns a tight `accept_bi()` loop with a short
//!   timeout (3 s) and per-stream readers that sum bytes received.
//! - `TILE_LANE_FAIL: <reason>` on stdout — no stream opened, recv error, or
//!   timeout. `<reason>` is one of `timeout after 3s waiting for stream`,
//!   `accept_bi error: ...`, `stream read error: ...`.
//! - `DYNAMIC_LANE_OK: rects=<N> bytes=<M>` on stdout — at least one extra
//!   datagram beyond the initial echo was received before the 2 s timeout.
//! - `DYNAMIC_LANE_FAIL: <reason>` on stdout — none received. `<reason>` is
//!   one of `timeout after 2s waiting for datagram`, `receive_datagram error: ...`.
//!
//! The two lane tasks are spawned concurrently from the main task after the
//! sequential handshake + datagram-echo prints, and the main task awaits both
//! before closing the session so the stdout order is deterministic:
//!
//! This binary is **not** part of the default build; it is gated by the
//! `transport-webtransport` cargo feature for the same reason the demo server
//! is — the wtransport + quinn + ring stack only resolves into the link graph
//! when the operator explicitly opts in:
//!
//! ```text
//! cargo run  -p infinigpu-pixel-wt-client --features transport-webtransport -- \
//!     --url https://127.0.0.1:4443 \
//!     --fingerprint '<XX:XX:...:XX from openssl x509 -fingerprint -sha256 -noout>'
//! ```
//!
//! The matching server is `infinigpu-pixel-wt-demo`. `scripts/infinipixel-v1-test.sh`
//! drives both end-to-end and asserts the handshake line on the server log.
//!
//! ## Why a Rust client (not Node/curl)?
//!
//! The v0 harness uses a Node WebSocket client because browsers/Node already
//! speak WebSocket. WebTransport (= HTTP/3 + QUIC) sits at a layer the
//! default environment doesn't have: no Chromium, no `globalThis.WebTransport`
//! in Node 22 by default. Rather than pull a Node-side HTTP/3 stack as a test
//! dep, the v1 harness reuses the same `wtransport` crate the server already
//! pulls in — the same binary handles its own QUIC handshake and the harness
//! only has to grep a single stdout line. The next agent that lands the
//! browser path can pair this client's contract with
//! `client/infinipixel-v1.html` to add a real `<canvas>` / WebCodecs renderer
//! without changing the server contract.

#![cfg(feature = "transport-webtransport")]

use std::process::ExitCode;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use wtransport::tls::Sha256Digest;
use wtransport::ClientConfig;
use wtransport::Endpoint;

#[tokio::main]
async fn main() -> ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    // ------------------------------------------------------------
    // Arg parsing. No third-party arg parser — the harness only
    // needs two flags and a --help. Keeps the link graph identical
    // to wt_demo.rs.
    // ------------------------------------------------------------
    let mut url: Option<String> = None;
    let mut fingerprint: Option<String> = None;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--url" => {
                url = args.next();
            }
            "--fingerprint" => {
                fingerprint = args.next();
            }
            "--help" | "-h" => {
                eprintln!(
                    "infinigpu-pixel-wt-client --url <https://host:port> \
                     --fingerprint <sha256-hex>"
                );
                eprintln!("  --url          WebTransport endpoint to dial (https URL, REQUIRED)");
                eprintln!("  --fingerprint  SHA-256 fingerprint of the server cert, in");
                eprintln!("                 the same `XX:XX:...:XX` form produced by");
                eprintln!("                 `openssl x509 -fingerprint -sha256 -noout`");
                eprintln!("                 (REQUIRED — the dev cert is self-signed).");
                eprintln!();
                eprintln!("On success: prints HANDSHAKE_OK on stdout,");
                eprintln!("  then DATAGRAM_ECHO_OK: sent=<N> recv=<N> on stdout, and exits 0.");
                eprintln!("On failure: prints HANDSHAKE_FAIL: <reason> or");
                eprintln!("  DATAGRAM_ECHO_FAIL: <reason> on stdout and exits non-zero.");
                return ExitCode::SUCCESS;
            }
            other => {
                println!("HANDSHAKE_FAIL: unknown argument {other:?}");
                return ExitCode::from(2);
            }
        }
    }

    let url = match url {
        Some(u) => u,
        None => {
            println!("HANDSHAKE_FAIL: --url is required");
            return ExitCode::from(2);
        }
    };
    let fingerprint = match fingerprint {
        Some(f) => f,
        None => {
            println!("HANDSHAKE_FAIL: --fingerprint is required");
            return ExitCode::from(2);
        }
    };

    // ------------------------------------------------------------
    // Cert pin: wtransport 0.7.1's `Sha256Digest::from_str` accepts
    // BOTH the `[N, N, ...]` bytes-array form and the
    // `XX:XX:...:XX` dotted-hex form (the one `openssl x509
    // -fingerprint -sha256 -noout` produces). The v1-test harness
    // pipes the raw `openssl` output stripped of the
    // `SHA256 Fingerprint=` prefix, so we parse the dotted-hex
    // shape directly without reformatting.
    //
    // The harness generates a fresh cert per run via
    // `openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1`
    // because wtransport's ServerHashVerification also requires:
    //   - ECDSA-secp256r1 (P-256) public key
    //   - validity period ≤ 14 days
    //   - cert within its validity window
    // (See wtransport/src/tls.rs `ServerHashVerification` notes.)
    // ------------------------------------------------------------
    let digest = match Sha256Digest::from_str(&fingerprint) {
        Ok(d) => d,
        Err(e) => {
            println!("HANDSHAKE_FAIL: cannot parse --fingerprint ({}): {e}", fingerprint);
            return ExitCode::from(2);
        }
    };

    // ------------------------------------------------------------
    // Client endpoint. `ClientConfig::default()` is the wtransport
    // entry point — it returns a `ClientConfigBuilder` via the
    // type-state pattern, and `with_server_certificate_hashes`
    // terminates the build with the verifier wired in. We then
    // materialise the endpoint and dial the URL.
    // ------------------------------------------------------------
    let config = ClientConfig::builder()
        .with_bind_default() // client-side: "no bind address specified" → kernel picks an ephemeral UDP port
        .with_server_certificate_hashes([digest])
        .build();

    let endpoint = match Endpoint::client(config) {
        Ok(e) => e,
        Err(e) => {
            println!("HANDSHAKE_FAIL: cannot construct client endpoint: {e}");
            return ExitCode::from(1);
        }
    };

    // ------------------------------------------------------------
    // Dial. `Endpoint::connect` accepts anything implementing
    // `IntoConnectOptions`; a bare `&str` URL is the simplest
    // form. On success we get a `Connection` whose
    // `stable_id()` mirrors the `conn=<n>` the server logs.
    // ------------------------------------------------------------
    let connection = match endpoint.connect(&url).await {
        Ok(c) => c,
        Err(e) => {
            println!("HANDSHAKE_FAIL: {e}");
            return ExitCode::from(1);
        }
    };

    let conn_idx = connection.stable_id();
    let peer = connection.remote_address();
    println!("HANDSHAKE_OK: conn={conn_idx} peer={peer}");

    // ------------------------------------------------------------
    // v1 surface #1 (client side): unreliable datagram round-trip.
    //
    // The server's per-session task (wt_server.rs) echoes every
    // datagram it receives back to the peer with a parseable log
    // line keyed by `(peer, size, conn)`. The client below sends a
    // fixed payload, awaits the echo with a tight 2 s timeout, and
    // prints one of:
    //
    //   DATAGRAM_ECHO_OK:  sent=<N> recv=<N>   — bytes match, round-trip within timeout
    //   DATAGRAM_ECHO_FAIL: <reason>           — timeout, send error, recv error, or payload mismatch
    //
    // The timeout is short on purpose: a working round-trip on the
    // same host completes in single-digit milliseconds, so a 2 s
    // budget leaves headroom for the harness's per-iteration
    // startup (cert gen, etc.) without dragging the test out when
    // the echo is broken. A working build returns exit 0; a working
    // handshake with a broken datagram surface returns exit non-zero
    // with a parseable reason — distinct exit codes for distinct
    // failures so the harness can tell them apart.
    // ------------------------------------------------------------
    const DATAGRAM_PAYLOAD: &[u8] = b"infiniPixel-v1-datagram-echo";
    const DATAGRAM_ECHO_TIMEOUT: Duration = Duration::from_secs(2);

    if let Err(e) = connection.send_datagram(DATAGRAM_PAYLOAD) {
        println!("DATAGRAM_ECHO_FAIL: send_datagram error: {e}");
        let _ = connection.close(0u32.into(), b"client done (datagram send failed)");
        return ExitCode::from(1);
    }

    let echoed = match tokio::time::timeout(
        DATAGRAM_ECHO_TIMEOUT,
        connection.receive_datagram(),
    )
    .await
    {
        Ok(Ok(datagram)) => datagram.payload().to_vec(),
        Ok(Err(e)) => {
            println!("DATAGRAM_ECHO_FAIL: receive_datagram error: {e}");
            let _ = connection.close(0u32.into(), b"client done (datagram recv failed)");
            return ExitCode::from(1);
        }
        Err(_elapsed) => {
            println!(
                "DATAGRAM_ECHO_FAIL: timed out after {:?} waiting for echo",
                DATAGRAM_ECHO_TIMEOUT
            );
            let _ = connection.close(0u32.into(), b"client done (datagram timeout)");
            return ExitCode::from(1);
        }
    };

    if echoed.as_slice() != DATAGRAM_PAYLOAD {
        println!(
            "DATAGRAM_ECHO_FAIL: payload mismatch (got {} bytes, expected {} bytes)",
            echoed.len(),
            DATAGRAM_PAYLOAD.len()
        );
        let _ = connection.close(0u32.into(), b"client done (datagram mismatch)");
        return ExitCode::from(1);
    }

    println!(
        "DATAGRAM_ECHO_OK: sent={} recv={}",
        DATAGRAM_PAYLOAD.len(),
        echoed.len()
    );

    // ------------------------------------------------------------
    // v1 surface #3 prep (client side): drive the server's damage-router
    // by sending 16-byte little-endian `DamageRect` payloads BEFORE the
    // lane-receiver tasks are spawned. The server's `decode_damage_rect`
    // (wt_server.rs) only treats a datagram as a rect when its payload
    // length is exactly `DAMAGE_RECT_WIRE_LEN` (= 16). The wire layout is
    // u32 LE `x, y, w, h` at offsets 0/4/8/12 — the same field order as
    // `DamageRect`. No `encode_damage_rect` helper is exported across the
    // bin/lib boundary (`wt_server::DAMAGE_RECT_WIRE_LEN` is gated behind
    // the same `transport-webtransport` feature the bin already requires),
    // so we encode inline with `u32::to_le_bytes`.
    //
    // Two distinct rects are sent to deterministically exercise both
    // server-side lanes per `DamageRouter::classify` (crates/infinigpu-
    // pixel/src/damage.rs):
    //
    //   - 1×  600×600 → 360000 px² > STATIC_MAX_AREA (256*256 = 65536).
    //                  `classify` unconditionally returns
    //                  `DamageClass::Dynamic` on the first observation
    //                  (no history needed). Server log:
    //                  `damage lane=ui_dynamic` (1×, server-side echo
    //                  via `session.send_datagram`).
    //
    //   - 5×  32×32   → 1024 px² ≤ STATIC_MAX_AREA. The router needs
    //                  STABILITY_HITS (4) prior observations at
    //                  overlap_ratio ≥ STABILITY_OVERLAP (0.9) before
    //                  classifying `UiStatic`. Identical rects overlap
    //                  1.0, so the 5th observation sees 4 prior
    //                  identical hits and is classified `UiStatic`.
    //                  Server log: `damage lane=ui_static` (1×, on the
    //                  5th hit; the first 4 hits are classified
    //                  `Dynamic` and server-side echoed as datagrams —
    //                  counted by the dynamic-lane receiver below).
    //
    // Order: the 5 small rects are sent FIRST so the router history is
    // populated by the time the 5th arrives, then the big rect.
    //
    // Failure handling: `send_datagram` may fail if the connection's
    // congestion window is full or the peer resets. We print the
    // matching `*_FAIL` line on stdout but DO NOT bail — the handshake
    // and datagram-echo already passed, and the lane prints are
    // informational (the v1-lanes harness asserts them by grep, not by
    // exit code). The session is closed cleanly afterwards so the
    // server's per-session task observes a graceful shutdown.
    // ------------------------------------------------------------
    let encode_damage_rect = |x: u32, y: u32, w: u32, h: u32| -> [u8; 16] {
        let mut buf = [0u8; 16];
        buf[0..4].copy_from_slice(&x.to_le_bytes());
        buf[4..8].copy_from_slice(&y.to_le_bytes());
        buf[8..12].copy_from_slice(&w.to_le_bytes());
        buf[12..16].copy_from_slice(&h.to_le_bytes());
        buf
    };

    let uistatic_rect = encode_damage_rect(0, 0, 32, 32);
    for i in 0..5 {
        if let Err(e) = connection.send_datagram(&uistatic_rect) {
            println!(
                "TILE_LANE_FAIL: send_datagram (uistatic rect #{} of 5) error: {e}",
                i + 1
            );
            break;
        }
    }
    let dynamic_rect = encode_damage_rect(0, 0, 600, 600);
    if let Err(e) = connection.send_datagram(&dynamic_rect) {
        println!("DYNAMIC_LANE_FAIL: send_datagram (dynamic rect) error: {e}");
    }

    // ------------------------------------------------------------
    // v1 surface #2/#3 (client side): damage-aware lanes.
    //
    // The server's per-session task (wt_server.rs) splits incoming
    // `DamageRect`s into two lanes per ADR-0009 follow-on:
    //
    //   DamageClass::Dynamic   → `session.send_datagram` (unreliable)
    //   DamageClass::UiStatic  → `session.open_bi().await` (reliable bidi)
    //
    // The client mirrors the surface by:
    //
    //   (a) Tile-lane (reliable): tokio::spawn of an `accept_bi()` loop
    //       with a 3 s timeout. Each successful accept spawns a per-stream
    //       reader that streams bytes to completion and accumulates a
    //       `u64` total. After the timeout we PRINT (does NOT return — the
    //       handshake + datagram-echo already passed) one of:
    //
    //         TILE_LANE_OK:    tiles=<N> bytes=<M>   if N >= 1 and M > 0
    //         TILE_LANE_FAIL:  <reason>              otherwise
    //
    //   (b) Dynamic-lane (unreliable): loop over `connection.receive_datagram()`
    //       with a 2 s timeout. We count datagrams strictly greater than the
    //       echo we already consumed (the server's echo dispatcher only sends
    //       datagrams for `DamageClass::Dynamic`, so any extra datagram we
    //       observe in-window is a genuine damage-lane signal). After the
    //       timeout we print one of:
    //
    //         DYNAMIC_LANE_OK:   rects=<N> bytes=<M>  if N >= 1
    //         DYNAMIC_LANE_FAIL: <reason>             otherwise
    //
    // Both tasks are spawned concurrently and awaited via `tokio::join!` so
    // the four stdout lines (`HANDSHAKE_OK`, `DATAGRAM_ECHO_OK`,
    // `TILE_LANE_*`, `DYNAMIC_LANE_*`) are emitted in a deterministic order
    // before the session is closed. The lane prints are informational; the
    // exit code stays 0 because the harness historically cares about the
    // handshake + datagram-echo as the gating signals — the lanes are
    // asserted by grep on stdout, not by exit code.
    // ------------------------------------------------------------
    const TILE_LANE_TIMEOUT: Duration = Duration::from_secs(3);
    const DYNAMIC_LANE_TIMEOUT: Duration = Duration::from_secs(2);

    let tile_lane = {
        let conn = connection.clone();
        tokio::spawn(async move {
            // The outer task counts streams opened (`tiles`) and bytes received
            // across all of them (`bytes`). The per-stream reader spawned below
            // pushes its byte count into the shared `Arc<AtomicU64>`, so when
            // the deadline elapses we can decide TILE_LANE_OK vs TILE_LANE_FAIL
            // from a single consistent snapshot.
            let tiles = Arc::new(AtomicU64::new(0));
            let bytes = Arc::new(AtomicU64::new(0));
            let deadline = tokio::time::Instant::now() + TILE_LANE_TIMEOUT;
            let mut fail_reason: Option<String> = None;

            loop {
                let now = tokio::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let remaining = deadline - now;

                match tokio::time::timeout(remaining, conn.accept_bi()).await {
                    Ok(Ok((mut send, mut recv))) => {
                        tiles.fetch_add(1, Ordering::Relaxed);
                        // Per-stream reader: drain `recv` until EOF / err,
                        // mirroring each chunk back on `send` and summing the
                        // bytes into the shared counter.
                        let bytes_ref = bytes.clone();
                        tokio::spawn(async move {
                            let mut buf = [0u8; 4096];
                            loop {
                                match recv.read(&mut buf).await {
                                    Ok(Some(0)) | Ok(None) => break,
                                    Ok(Some(n)) => {
                                        bytes_ref.fetch_add(n as u64, Ordering::Relaxed);
                                        let _ = send.write_all(&buf[..n]).await;
                                    }
                                    Err(_) => break,
                                }
                            }
                            let _ = send.finish().await;
                        });
                    }
                    Ok(Err(e)) => {
                        fail_reason = Some(format!("accept_bi error: {e}"));
                        break;
                    }
                    Err(_elapsed) => {
                        // Deadline reached without a new accept — fall
                        // through to the OK/FAIL decision below.
                        break;
                    }
                }
            }

            let tiles_n = tiles.load(Ordering::Relaxed);
            let bytes_n = bytes.load(Ordering::Relaxed);
            if tiles_n >= 1 && bytes_n > 0 {
                println!("TILE_LANE_OK: tiles={tiles_n} bytes={bytes_n}");
            } else {
                let reason = fail_reason.unwrap_or_else(|| {
                    format!("timeout after {:?} waiting for stream", TILE_LANE_TIMEOUT)
                });
                println!("TILE_LANE_FAIL: {reason}");
            }
        })
    };

    let dynamic_lane = {
        let conn = connection.clone();
        tokio::spawn(async move {
            let mut rects: u64 = 0;
            let mut bytes: u64 = 0;
            let res = tokio::time::timeout(DYNAMIC_LANE_TIMEOUT, async {
                loop {
                    match conn.receive_datagram().await {
                        Ok(d) => {
                            let n = d.payload().len() as u64;
                            rects += 1;
                            bytes += n;
                        }
                        Err(e) => {
                            return Err::<(), String>(format!("receive_datagram error: {e}"));
                        }
                    }
                }
            })
            .await;

            match res {
                Ok(Ok(())) => {
                    // unreachable: inner loop never returns Ok
                    println!("DYNAMIC_LANE_OK: rects={rects} bytes={bytes}");
                }
                Ok(Err(reason)) => {
                    println!("DYNAMIC_LANE_FAIL: {reason}");
                }
                Err(_elapsed) => {
                    if rects >= 1 {
                        println!("DYNAMIC_LANE_OK: rects={rects} bytes={bytes}");
                    } else {
                        println!(
                            "DYNAMIC_LANE_FAIL: timeout after {:?} waiting for datagram",
                            DYNAMIC_LANE_TIMEOUT
                        );
                    }
                }
            }
        })
    };

    // Await both lane tasks so the four stdout lines are emitted in
    // deterministic order before the session close below.
    let _ = tile_lane.await;
    let _ = dynamic_lane.await;

    // Close the session cleanly so the v1-skeleton's per-session
    // task observes a graceful close and the harness's wait loop
    // for the server log completes deterministically. The error
    // from `close()` is information-only — we already handshake-OKd
    // and the datagram round-trip is verified.
    let _ = connection.close(0u32.into(), b"client done");

    ExitCode::SUCCESS
}
