//! `infinigpu-pixel-wt-demo [--bind-host HOST] [--wt-port P] [--cert PATH] [--key PATH]`
//!
//! infiniPixel v1 WebTransport/QUIC transport rung (ADR-0009). Binds a UDP
//! endpoint with the supplied PEM cert/key, accepts HTTP/3 sessions, and logs
//! every completed QUIC handshake. The body of each per-session task is the
//! v1 skeleton — the actual damage/datagram/control surfaces are TODOs in
//! `wt_server.rs` and will be added by the next agent.
//!
//! This binary is **not** part of the default build; it is gated by the
//! `transport-webtransport` cargo feature so a workstation without the
//! rustls/quinn/ring stack can still `cargo build -p infinigpu-pixel` and run
//! the WebSocket demo. Enable it explicitly:
//!
//! ```text
//! cargo run  -p infinigpu-pixel-wt-demo --features transport-webtransport
//! ```
//!
//! The corresponding client binary is `infinigpu-pixel-wt-client` (also
//! gated). `scripts/infinipixel-v1-test.sh` exercises both ends.

#![cfg(feature = "transport-webtransport")]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use infinigpu_pixel::wt_server;
use infinigpu_pixel::Hub;

#[tokio::main]
async fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut bind_host: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let mut wt_port: u16 = 4443;
    let mut cert_path: Option<PathBuf> = None;
    let mut key_path: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--bind-host" => {
                bind_host = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(bind_host);
            }
            "--wt-port" => {
                wt_port = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(wt_port);
            }
            "--cert" => {
                cert_path = args.next().map(PathBuf::from);
            }
            "--key" => {
                key_path = args.next().map(PathBuf::from);
            }
            "--help" | "-h" => {
                eprintln!(
                    "infinigpu-pixel-wt-demo [--bind-host HOST] [--wt-port P] \
                     [--cert CERT.pem] [--key KEY.pem]"
                );
                eprintln!("  default: bind 127.0.0.1:4443 over UDP/QUIC");
                eprintln!("  --cert and --key are REQUIRED (self-signed dev cert OK)");
                return;
            }
            other => {
                eprintln!("infinigpu-pixel-wt-demo: unknown argument {other:?}");
                std::process::exit(2);
            }
        }
    }

    let cert_path = match cert_path {
        Some(p) => p,
        None => {
            eprintln!("infinigpu-pixel-wt-demo: --cert <path> is required");
            std::process::exit(2);
        }
    };
    let key_path = match key_path {
        Some(p) => p,
        None => {
            eprintln!("infinigpu-pixel-wt-demo: --key <path> is required");
            std::process::exit(2);
        }
    };

    let bind = SocketAddr::new(bind_host, wt_port);
    let hub = Hub::new();

    let bound = match wt_server::serve(hub.clone(), bind, &cert_path, &key_path).await {
        Ok(addr) => addr,
        Err(e) => {
            eprintln!("infinigpu-pixel-wt-demo: failed to start WebTransport server: {e}");
            std::process::exit(1);
        }
    };

    // `wt_server::serve` already logged the bind line. Print a second
    // operator-friendly line that includes the URL a browser / the matching
    // `infinigpu-pixel-wt-client` should dial, then park so the accept thread
    // keeps owning the endpoint. The harness kills us via SIGTERM.
    eprintln!(
        ">> infiniPixel WebTransport: serving on https://{bound} \
         (run `infinigpu-pixel-wt-client --url https://127.0.0.1:{wt_port}` to dial)"
    );

    // Park forever. The accept thread inside `wt_server::serve` is the one
    // that does all the QUIC work; this future just keeps the Tokio runtime
    // alive long enough that the accept loop keeps running. SIGTERM tears
    // the process down and drops the endpoint. We block the current-thread
    // runtime on a parking syscall so Ctrl-C / SIGTERM land on the process
    // and the runtime shuts down cleanly without depending on the `signal`
    // tokio feature (which we deliberately do not enable).
    std::thread::park();
}