use crate::file_bridge::FileTransferSession;
use crate::nvenc_encoder::{
    generate_test_frame_bgra, EncoderStatsSnapshot, ExternalFrameSlot, FramePixelFormat,
    GlobalEncoderStats, NvencEncoder,
};
use crate::rfb_bridge::{
    probe_rfb_reachable, scale_bgra_nearest, BridgeStatus, DisplayBridge, VmBridgeRegistry,
};
use crate::spice_audio::{derive_spice_addr_from_rfb, SpiceAudioRegistry};
use crate::usb_bridge::UsbRedirSession;
use crate::vulkan_engine::VulkanEngine;
use infinigpu_proto::{
    decode_file_transfer_chunk, decode_usb_redir_data, now_us, verify_ticket, AudioPacket,
    AuthAck, AuthHello, ClientKind, FileTransferAck, FileTransferEnd, FileTransferStart, Frame,
    GpuRpcRequest, GpuRpcResponse, GpuTelemetryEntry, InputEvent, MsgType, PingPong,
    UsbRedirAction, UsbRedirControl, VideoCodec, VideoFramePacket, VramReclaimAck,
    VramReclaimRequest,
};
use log::{debug, error, info, warn};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const MAX_CONCURRENT_CONNECTIONS: usize = 128;
const PRE_AUTH_READ_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_HTTP_HEADERS: usize = 64;
const MAX_HEADER_LINE_LEN: usize = 8192;
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024;
/// Kernel TCP send buffer size for viewer streams (large enough for a few keyframes without
/// introducing multi-megabyte bufferbloat on congested links).
const VIEWER_TCP_SNDBUF_BYTES: i32 = 1024 * 1024;
/// Upper bound on blocking writes for a viewer socket before disconnecting a wedged peer.
const VIEWER_TCP_WRITE_TIMEOUT: Duration = Duration::from_secs(2);
/// Drop newly encoded video frames (and force IDR on recovery) when this many bytes are already
/// sitting unsent in the kernel TCP send queue, keeping latency low and leaving headroom for
/// audio, cursor, and control packets.
const VIEWER_DROP_QUEUE_BYTES: usize = 512 * 1024;

fn tune_viewer_tcp_stream(stream: &TcpStream) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(VIEWER_TCP_WRITE_TIMEOUT));
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let fd = stream.as_raw_fd();
        let val: libc::c_int = VIEWER_TCP_SNDBUF_BYTES;
        unsafe {
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_SNDBUF,
                (&val as *const libc::c_int).cast::<libc::c_void>(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
        }
    }
}

fn tcp_unsent_bytes(stream: &TcpStream) -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let mut unsent: libc::c_int = 0;
        let rc = unsafe { libc::ioctl(stream.as_raw_fd(), libc::TIOCOUTQ, &mut unsent) };
        if rc == 0 && unsent >= 0 {
            Some(unsent as usize)
        } else {
            None
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = stream;
        None
    }
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub http_bind_addr: String,
    pub secret: Option<String>,
    pub dev_no_auth: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionRecord {
    pub session_id: String,
    #[serde(skip)]
    pub lease_id: u64,
    pub vm_id: String,
    pub client_kind: ClientKind,
    pub gpu_index: u32,
    pub gpu_name: String,
    pub vram_min_mb: u64,
    pub vram_max_mb: u64,
    pub vram_current_mb: u64,
    pub codec: VideoCodec,
    pub width: u16,
    pub height: u16,
    pub fps: u16,
    pub connected_at_us: u64,
}

#[derive(Debug, Serialize)]
pub struct TelemetryResponse {
    pub gpus: Vec<GpuTelemetryEntry>,
    pub active_sessions: Vec<SessionRecord>,
    pub encoder_stats: EncoderStatsSnapshot,
    pub attached_bridges: Vec<BridgeStatus>,
}

#[derive(Debug, Deserialize)]
struct AttachVmRequest {
    rfb_addr: String,
    #[serde(default)]
    width: Option<u16>,
    #[serde(default)]
    height: Option<u16>,
    #[serde(default)]
    gpu_index: Option<u32>,
    #[serde(default)]
    render_node: Option<String>,
}

#[derive(Debug, Serialize)]
struct AttachVmResponse {
    status: &'static str,
    vm_id: String,
    rfb_addr: String,
}

#[derive(Debug, Deserialize)]
struct UpdateVramPolicyRequest {
    vram_min_mb: u64,
    vram_max_mb: u64,
}

#[derive(Debug, Serialize)]
struct UpdateVramPolicyResponse {
    status: &'static str,
    vm_id: String,
    vram_min_mb: u64,
    vram_max_mb: u64,
    updated_leases: usize,
}

#[derive(Debug, Serialize)]
struct DetachVmResponse {
    status: &'static str,
    vm_id: String,
    was_attached: bool,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    gpus: usize,
    active_sessions: usize,
    host_vram_reserve_mb: u64,
    total_vram_usable_mb: u64,
    total_vram_reserved_min_mb: u64,
    total_vram_allocated_current_mb: u64,
    total_vram_burst_free_mb: u64,
}

pub struct HostState {
    pub engine: Arc<VulkanEngine>,
    pub encoder_stats: Arc<GlobalEncoderStats>,
    pub bridges: VmBridgeRegistry,
    pub audio_bridges: SpiceAudioRegistry,
    pub secret: Option<String>,
    pub dev_no_auth: bool,
    sessions: Mutex<HashMap<String, SessionRecord>>,
    vm_frame_slots: Mutex<HashMap<String, ExternalFrameSlot>>,
    vm_vram_policies: Mutex<HashMap<String, (u64, u64)>>,
    next_session_id: AtomicU64,
    active_connections: AtomicUsize,
}

impl HostState {
    pub fn new(engine: Arc<VulkanEngine>, secret: Option<String>, dev_no_auth: bool) -> Self {
        Self {
            engine,
            encoder_stats: Arc::new(GlobalEncoderStats::default()),
            bridges: VmBridgeRegistry::new(),
            audio_bridges: SpiceAudioRegistry::new(),
            secret,
            dev_no_auth,
            sessions: Mutex::new(HashMap::new()),
            vm_frame_slots: Mutex::new(HashMap::new()),
            vm_vram_policies: Mutex::new(HashMap::new()),
            next_session_id: AtomicU64::new(1),
            active_connections: AtomicUsize::new(0),
        }
    }

    fn try_acquire_connection(self: &Arc<Self>) -> Option<ConnectionGuard> {
        self.active_connections
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                if cur < MAX_CONCURRENT_CONNECTIONS {
                    Some(cur + 1)
                } else {
                    None
                }
            })
            .ok()
            .map(|_| ConnectionGuard {
                state: Arc::clone(self),
            })
    }

    fn alloc_session_id(&self) -> String {
        let id = self.next_session_id.fetch_add(1, Ordering::Relaxed);
        format!("sess-{id:06}")
    }

    fn register_session(&self, rec: SessionRecord) {
        if let Ok(mut map) = self.sessions.lock() {
            map.insert(rec.session_id.clone(), rec);
        }
    }

    fn unregister_session(&self, session_id: &str) {
        if let Ok(mut map) = self.sessions.lock() {
            map.remove(session_id);
        }
    }

    fn vm_frame_slot(&self, vm_id: &str) -> ExternalFrameSlot {
        let mut map = self
            .vm_frame_slots
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        map.entry(vm_id.to_string()).or_default().clone()
    }

    pub fn attach_vm_bridge(
        &self,
        vm_id: String,
        rfb_addr: String,
        target_width: u16,
        target_height: u16,
        gpu_index: u32,
    ) -> DisplayBridge {
        let audio_publish: Option<crate::dbus_bridge::AudioPublishFn> =
            if std::env::var("INFINIGPU_AUDIO_DISABLED").as_deref() != Ok("true") {
                if rfb_addr.starts_with("dbus:") {
                    let hub = self.audio_bridges.hub(&vm_id);
                    Some(Arc::new(move |pkt| hub.publish(Arc::new(pkt))))
                } else {
                    if let Some(spice_addr) = derive_spice_addr_from_rfb(&rfb_addr) {
                        self.audio_bridges.attach(vm_id.clone(), spice_addr);
                    }
                    None
                }
            } else {
                None
            };
        let slot = self.vm_frame_slot(&vm_id);
        self.bridges.attach(
            vm_id,
            rfb_addr,
            gpu_index,
            slot,
            target_width,
            target_height,
            audio_publish,
        )
    }

    pub fn detach_vm_bridge(&self, vm_id: &str) -> bool {
        self.audio_bridges.detach(vm_id);
        let was_attached = self.bridges.detach(vm_id);
        if was_attached {
            self.vm_frame_slot(vm_id).clear();
        }
        was_attached
    }

    pub fn update_vm_vram_policy(
        &self,
        vm_id: &str,
        vram_min_mb: u64,
        vram_max_mb: u64,
    ) -> Result<usize, String> {
        if vram_min_mb < 512 || vram_max_mb < vram_min_mb {
            return Err("invalid VRAM policy: require 512 <= vram_min_mb <= vram_max_mb".into());
        }
        let lease_ids: Vec<u64> = self
            .sessions
            .lock()
            .map(|m| {
                m.values()
                    .filter(|s| s.vm_id == vm_id && s.client_kind != ClientKind::Viewer)
                    .map(|s| s.lease_id)
                    .collect()
            })
            .unwrap_or_default();

        let updated = self
            .engine
            .update_lease_vram_policy(&lease_ids, vram_min_mb, vram_max_mb)
            .map_err(|e| e.to_string())?;

        if let Ok(mut policies) = self.vm_vram_policies.lock() {
            policies.insert(vm_id.to_string(), (vram_min_mb, vram_max_mb));
        }
        if let Ok(mut sessions) = self.sessions.lock() {
            for rec in sessions.values_mut() {
                if rec.vm_id == vm_id && rec.client_kind != ClientKind::Viewer {
                    rec.vram_min_mb = vram_min_mb;
                    rec.vram_max_mb = vram_max_mb;
                    rec.vram_current_mb = rec.vram_current_mb.clamp(vram_min_mb, vram_max_mb);
                }
            }
        }
        info!(
            "Updated elastic VRAM policy for vm={}: min={} MiB, max={} MiB (updated_leases={})",
            vm_id, vram_min_mb, vram_max_mb, updated
        );
        Ok(updated)
    }

    pub fn active_sessions(&self) -> Vec<SessionRecord> {
        self.sessions
            .lock()
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default()
    }

    pub fn telemetry_snapshot(&self) -> TelemetryResponse {
        TelemetryResponse {
            gpus: self.engine.telemetry(),
            active_sessions: self.active_sessions(),
            encoder_stats: self.encoder_stats.snapshot(),
            attached_bridges: self.bridges.list(),
        }
    }
}

struct ConnectionGuard {
    state: Arc<HostState>,
}

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        self.state.active_connections.fetch_sub(1, Ordering::AcqRel);
    }
}

struct SessionGuard {
    state: Arc<HostState>,
    session_id: String,
    lease_id: u64,
    gpu_index: u32,
}

impl Drop for SessionGuard {
    fn drop(&mut self) {
        self.state.unregister_session(&self.session_id);
        self.state.engine.release_session_gpu(self.lease_id);
        info!(
            "Session {} disconnected (released GPU {}, lease {})",
            self.session_id, self.gpu_index, self.lease_id
        );
    }
}

pub fn run_servers(config: ServerConfig, state: Arc<HostState>) -> std::io::Result<()> {
    let http_listener = TcpListener::bind(&config.http_bind_addr)?;
    let tcp_listener = TcpListener::bind(&config.bind_addr)?;

    info!("InfiniGPU binary TCP server listening on {}", config.bind_addr);
    info!(
        "InfiniGPU HTTP telemetry/health server listening on {}",
        config.http_bind_addr
    );

    let http_state = state.clone();
    thread::spawn(move || {
        serve_http_loop(http_listener, http_state);
    });

    serve_tcp_loop(tcp_listener, state);
    Ok(())
}

pub fn serve_tcp_loop(listener: TcpListener, state: Arc<HostState>) {
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let Some(conn_guard) = state.try_acquire_connection() else {
                    warn!(
                        "Max concurrent connections ({}) reached; dropping TCP connection",
                        MAX_CONCURRENT_CONNECTIONS
                    );
                    drop(stream);
                    continue;
                };
                let st = state.clone();
                thread::spawn(move || {
                    let _conn_guard = conn_guard;
                    if let Err(e) = handle_tcp_client(stream, st) {
                        debug!("TCP client closed: {}", e);
                    }
                });
            }
            Err(e) => {
                error!("TCP accept error: {}", e);
            }
        }
    }
}

pub fn serve_http_loop(listener: TcpListener, state: Arc<HostState>) {
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let Some(conn_guard) = state.try_acquire_connection() else {
                    warn!(
                        "Max concurrent connections ({}) reached; dropping HTTP connection",
                        MAX_CONCURRENT_CONNECTIONS
                    );
                    drop(stream);
                    continue;
                };
                let st = state.clone();
                thread::spawn(move || {
                    let _conn_guard = conn_guard;
                    handle_http_client(stream, st);
                });
            }
            Err(e) => {
                error!("HTTP accept error: {}", e);
            }
        }
    }
}

fn parse_vm_attach_route(path: &str) -> Option<&str> {
    let clean = path.split('?').next().unwrap_or(path);
    let inner = clean.strip_prefix("/vm/")?.strip_suffix("/attach")?;
    if inner.is_empty()
        || inner.starts_with('.')
        || inner.contains('/')
        || inner.contains('\\')
        || inner.contains('\0')
        || inner.contains("..")
    {
        return None;
    }
    Some(inner)
}

fn parse_vm_vram_policy_route(path: &str) -> Option<&str> {
    let clean = path.split('?').next().unwrap_or(path);
    let inner = clean.strip_prefix("/vm/")?.strip_suffix("/vram-policy")?;
    if inner.is_empty()
        || inner.starts_with('.')
        || inner.contains('/')
        || inner.contains('\\')
        || inner.contains('\0')
        || inner.contains("..")
    {
        return None;
    }
    Some(inner)
}

enum BoundedLine {
    Eof,
    Line(String),
    TooLong,
    IoError,
}

fn read_bounded_line(reader: &mut impl BufRead, max_len: usize) -> BoundedLine {
    let mut line = String::new();
    match reader.take((max_len + 1) as u64).read_line(&mut line) {
        Ok(0) => BoundedLine::Eof,
        Ok(_) => {
            if line.len() > max_len {
                BoundedLine::TooLong
            } else {
                BoundedLine::Line(line)
            }
        }
        Err(_) => BoundedLine::IoError,
    }
}

fn is_loopback_or_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback() || v4.is_private(),
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6
                    .to_ipv4_mapped()
                    .is_some_and(|v4| v4.is_loopback() || v4.is_private())
        }
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter()
        .zip(b.iter())
        .fold(0u8, |acc, (&x, &y)| acc | (x ^ y))
        == 0
}

fn is_control_plane_authorized(
    peer_ip: Option<IpAddr>,
    provided_secret: Option<&str>,
    state: &HostState,
) -> bool {
    if peer_ip.is_some_and(is_loopback_or_private_ip) {
        return true;
    }
    if let (Some(expected), Some(actual)) = (state.secret.as_deref(), provided_secret) {
        return !expected.is_empty() && constant_time_eq(expected.as_bytes(), actual.as_bytes());
    }
    false
}

/// Validates an RFB target address (`host:port`) to prevent SSRF:
/// allows only `localhost`, loopback (`127.0.0.1`, `::1`), or RFC1918 private IPs.
fn validate_rfb_addr(addr: &str) -> Result<String, &'static str> {
    let trimmed = addr.trim();
    if trimmed.is_empty() {
        return Err("rfb_addr must not be empty");
    }

    // Allow local QEMU D-Bus display sockets under /tmp/infinigpu-dbus/ or /run/infinigpu-dbus/.
    if let Some(sock) = trimmed.strip_prefix("dbus:") {
        if sock.contains("..")
            || sock.contains('\\')
            || sock.contains('\0')
            || (!sock.starts_with("/tmp/infinigpu-dbus/") && !sock.starts_with("/run/infinigpu-dbus/"))
        {
            return Err("dbus socket path must be under /tmp/infinigpu-dbus/ or /run/infinigpu-dbus/");
        }
        return Ok(trimmed.to_string());
    }

    let (host, port_str) = if let Some(rest) = trimmed.strip_prefix('[') {
        rest.split_once("]:")
            .ok_or("invalid IPv6 rfb_addr; expected [host]:port")?
    } else {
        trimmed
            .rsplit_once(':')
            .ok_or("invalid rfb_addr; expected host:port")?
    };

    let port: u16 = port_str.parse().map_err(|_| "invalid rfb_addr port")?;
    if port == 0 {
        return Err("rfb_addr port must be non-zero");
    }

    if host.eq_ignore_ascii_case("localhost") {
        return Ok(trimmed.to_string());
    }

    let ip: IpAddr = host
        .parse()
        .map_err(|_| "rfb_addr must use localhost, loopback, or RFC1918 private IP")?;
    if !is_loopback_or_private_ip(ip) {
        return Err("rfb_addr must target loopback or RFC1918 private IP");
    }

    Ok(trimmed.to_string())
}

fn write_http_response(stream: &mut TcpStream, status: &str, body: &str) {
    let http_resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(http_resp.as_bytes());
    let _ = stream.flush();
}

fn handle_http_client(mut stream: TcpStream, state: Arc<HostState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let peer_ip = stream.peer_addr().ok().map(|a| a.ip());

    let mut reader = BufReader::new(&stream);
    let request_line = match read_bounded_line(&mut reader, MAX_HEADER_LINE_LEN) {
        BoundedLine::Line(line) => line,
        BoundedLine::TooLong => {
            write_http_response(
                &mut stream,
                "431 Request Header Fields Too Large",
                r#"{"error":"request line too long"}"#,
            );
            return;
        }
        BoundedLine::Eof | BoundedLine::IoError => return,
    };

    // Read headers with strict count and line-length bounds.
    let mut content_length: usize = 0;
    let mut provided_secret: Option<String> = None;
    let mut header_count: usize = 0;
    loop {
        match read_bounded_line(&mut reader, MAX_HEADER_LINE_LEN) {
            BoundedLine::Eof => break,
            BoundedLine::TooLong => {
                write_http_response(
                    &mut stream,
                    "431 Request Header Fields Too Large",
                    r#"{"error":"header line too long"}"#,
                );
                return;
            }
            BoundedLine::IoError => return,
            BoundedLine::Line(header_line) => {
                let trimmed = header_line.trim();
                if trimmed.is_empty() {
                    break;
                }
                header_count += 1;
                if header_count > MAX_HTTP_HEADERS {
                    write_http_response(
                        &mut stream,
                        "431 Request Header Fields Too Large",
                        r#"{"error":"too many headers"}"#,
                    );
                    return;
                }
                if let Some((k, v)) = trimmed.split_once(':') {
                    if k.eq_ignore_ascii_case("content-length") {
                        match v.trim().parse::<usize>() {
                            Ok(len) if len <= MAX_HTTP_BODY_BYTES => {
                                content_length = len;
                            }
                            Ok(_) => {
                                write_http_response(
                                    &mut stream,
                                    "413 Payload Too Large",
                                    r#"{"error":"request body exceeds 64 KiB limit"}"#,
                                );
                                return;
                            }
                            Err(_) => {
                                write_http_response(
                                    &mut stream,
                                    "400 Bad Request",
                                    r#"{"error":"invalid Content-Length header"}"#,
                                );
                                return;
                            }
                        }
                    } else if k.eq_ignore_ascii_case("x-infinigpu-secret") {
                        provided_secret = Some(v.trim().to_string());
                    }
                }
            }
        }
    }

    let mut req_body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut req_body).is_err() {
        return;
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    let (status, body) = match (method, path) {
        ("GET", "/health") => {
            let gpu_telem = state.engine.telemetry();
            let total_vram_usable_mb = gpu_telem.iter().map(|g| g.vram_usable_mb).sum();
            let total_vram_reserved_min_mb = gpu_telem.iter().map(|g| g.vram_reserved_min_mb).sum();
            let total_vram_allocated_current_mb =
                gpu_telem.iter().map(|g| g.vram_allocated_current_mb).sum();
            let total_vram_burst_free_mb = gpu_telem.iter().map(|g| g.vram_burst_free_mb).sum();
            let resp = HealthResponse {
                status: "ok",
                gpus: state.engine.gpu_count(),
                active_sessions: state.active_sessions().len(),
                host_vram_reserve_mb: state.engine.host_vram_reserve_mb(),
                total_vram_usable_mb,
                total_vram_reserved_min_mb,
                total_vram_allocated_current_mb,
                total_vram_burst_free_mb,
            };
            ("200 OK", serde_json::to_string(&resp).unwrap_or_else(|_| "{}".into()))
        }
        ("GET", "/telemetry") => {
            let resp = state.telemetry_snapshot();
            ("200 OK", serde_json::to_string(&resp).unwrap_or_else(|_| "{}".into()))
        }
        ("POST", p) => {
            if let Some(vm_id) = parse_vm_attach_route(p) {
                if !is_control_plane_authorized(peer_ip, provided_secret.as_deref(), &state) {
                    (
                        "403 Forbidden",
                        r#"{"error":"control plane access denied"}"#.to_string(),
                    )
                } else {
                    let vm_id = vm_id.to_string();
                    match serde_json::from_slice::<AttachVmRequest>(&req_body) {
                        Ok(req) => match validate_rfb_addr(&req.rfb_addr) {
                            Ok(rfb_addr) => {
                                let resolved_gpu = req
                                    .render_node
                                    .as_deref()
                                    .and_then(|rn| {
                                        state
                                            .engine
                                            .enumerate_devices()
                                            .into_iter()
                                            .find(|d| d.render_node == rn)
                                            .map(|d| d.gpu_index)
                                    })
                                    .or(req.gpu_index)
                                    .unwrap_or(0);
                                state.attach_vm_bridge(
                                    vm_id.clone(),
                                    rfb_addr.clone(),
                                    req.width.unwrap_or(0),
                                    req.height.unwrap_or(0),
                                    resolved_gpu,
                                );
                                let resp = AttachVmResponse {
                                    status: "attached",
                                    vm_id,
                                    rfb_addr,
                                };
                                (
                                    "200 OK",
                                    serde_json::to_string(&resp).unwrap_or_else(|_| "{}".into()),
                                )
                            }
                            Err(msg) => (
                                "400 Bad Request",
                                serde_json::json!({ "error": msg }).to_string(),
                            ),
                        },
                            Err(e) => (
                                "400 Bad Request",
                                serde_json::json!({ "error": format!("invalid JSON body: {e}") })
                                    .to_string(),
                            ),
                        }
                    }
                } else if let Some(vm_id) = parse_vm_vram_policy_route(p) {
                    if !is_control_plane_authorized(peer_ip, provided_secret.as_deref(), &state) {
                        (
                            "403 Forbidden",
                            r#"{"error":"control plane access denied"}"#.to_string(),
                        )
                    } else {
                        match serde_json::from_slice::<UpdateVramPolicyRequest>(&req_body) {
                            Ok(req) => match state.update_vm_vram_policy(
                                vm_id,
                                req.vram_min_mb,
                                req.vram_max_mb,
                            ) {
                                Ok(updated_leases) => {
                                    let resp = UpdateVramPolicyResponse {
                                        status: "updated",
                                        vm_id: vm_id.to_string(),
                                        vram_min_mb: req.vram_min_mb,
                                        vram_max_mb: req.vram_max_mb,
                                        updated_leases,
                                    };
                                    (
                                        "200 OK",
                                        serde_json::to_string(&resp)
                                            .unwrap_or_else(|_| "{}".into()),
                                    )
                                }
                                Err(msg) => (
                                    "400 Bad Request",
                                    serde_json::json!({ "error": msg }).to_string(),
                                ),
                            },
                            Err(e) => (
                                "400 Bad Request",
                                serde_json::json!({ "error": format!("invalid JSON body: {e}") })
                                    .to_string(),
                            ),
                        }
                    }
                } else {
                    ("404 Not Found", r#"{"error":"not found"}"#.to_string())
                }
        }
        ("DELETE", p) => {
            if let Some(vm_id) = parse_vm_attach_route(p) {
                if !is_control_plane_authorized(peer_ip, provided_secret.as_deref(), &state) {
                    (
                        "403 Forbidden",
                        r#"{"error":"control plane access denied"}"#.to_string(),
                    )
                } else {
                    let vm_id = vm_id.to_string();
                    let was_attached = state.detach_vm_bridge(&vm_id);
                    let resp = DetachVmResponse {
                        status: "detached",
                        vm_id,
                        was_attached,
                    };
                    (
                        "200 OK",
                        serde_json::to_string(&resp).unwrap_or_else(|_| "{}".into()),
                    )
                }
            } else {
                ("404 Not Found", r#"{"error":"not found"}"#.to_string())
            }
        }
        _ => ("404 Not Found", r#"{"error":"not found"}"#.to_string()),
    };

    write_http_response(&mut stream, status, &body);
}

fn send_auth_error(stream: &mut TcpStream, seq: u32, msg: &str) {
    let ack = AuthAck {
        ok: false,
        session_id: String::new(),
        gpu_index: 0,
        gpu_name: String::new(),
        render_node: String::new(),
        vram_quota_mb: 0,
        vram_min_mb: 0,
        vram_max_mb: 0,
        vram_current_mb: 0,
        codec: VideoCodec::H264,
        width: 0,
        height: 0,
        fps: 0,
        error: Some(msg.to_string()),
    };
    if let Ok(f) = Frame::json(MsgType::AuthAck, seq, &ack) {
        let _ = f.write_to(stream);
    }
}

fn handle_tcp_client(mut stream: TcpStream, state: Arc<HostState>) -> Result<(), String> {
    stream.set_nodelay(true).map_err(|e| e.to_string())?;
    // Enforce pre-auth read timeout to prevent slowloris / unauthenticated connection stalls.
    stream
        .set_read_timeout(Some(PRE_AUTH_READ_TIMEOUT))
        .map_err(|e| e.to_string())?;
    let peer = stream
        .peer_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| "unknown".into());

    // 1. Read AuthHello
    let first = Frame::read_from(&mut stream).map_err(|e| format!("read AuthHello: {e}"))?;
    if first.msg_type != MsgType::AuthHello {
        return Err(format!("expected AuthHello, got {:?}", first.msg_type));
    }
    let hello: AuthHello =
        serde_json::from_slice(&first.payload).map_err(|e| format!("parse AuthHello: {e}"))?;

    // 2. Fail-closed HMAC ticket verification + vm_id binding.
    // Whenever a non-empty secret is configured, HMAC verification is ALWAYS enforced
    // even if dev_no_auth was set, preventing accidental auth bypass in production.
    let has_secret = state.secret.as_deref().is_some_and(|s| !s.is_empty());
    if has_secret || !state.dev_no_auth {
        let secret = match state.secret.as_deref() {
            Some(s) if !s.is_empty() => s,
            _ => {
                send_auth_error(
                    &mut stream,
                    first.seq,
                    "server misconfigured: missing authentication secret",
                );
                return Err("authentication secret not configured".into());
            }
        };
        match verify_ticket(secret, &hello.ticket) {
            None => {
                send_auth_error(
                    &mut stream,
                    first.seq,
                    "authentication failed: invalid or expired ticket",
                );
                return Err("authentication failed".into());
            }
            Some((verified_vm_id, _exp)) if verified_vm_id != hello.vm_id => {
                send_auth_error(&mut stream, first.seq, "ticket vm_id mismatch");
                return Err("ticket vm_id mismatch".into());
            }
            Some(_) => {}
        }
    }

    // Clear pre-auth read timeout once authentication succeeds.
    stream.set_read_timeout(None).map_err(|e| e.to_string())?;

    // 3. Assign GPU via VRAM-guaranteed elastic least-loaded scheduler.
    let saved_policy = state
        .vm_vram_policies
        .lock()
        .ok()
        .and_then(|m| m.get(&hello.vm_id).copied());
    let req_vram_min = match hello.client_kind {
        ClientKind::Viewer => hello.vram_min_mb.or(Some(0)),
        ClientKind::GuestIcd | ClientKind::GuestAgent => {
            hello.vram_min_mb.or_else(|| saved_policy.map(|p| p.0))
        }
    };
    let req_vram_max = match hello.client_kind {
        ClientKind::Viewer => hello.vram_max_mb,
        ClientKind::GuestIcd | ClientKind::GuestAgent => {
            hello.vram_max_mb.or_else(|| saved_policy.map(|p| p.1))
        }
    };
    let alloc = match state
        .engine
        .acquire_session_gpu(hello.preferred_gpu, req_vram_min, req_vram_max)
    {
        Ok(a) => a,
        Err(e) => {
            let ack = AuthAck {
                ok: false,
                session_id: String::new(),
                gpu_index: 0,
                gpu_name: String::new(),
                render_node: String::new(),
                vram_quota_mb: 0,
                vram_min_mb: 0,
                vram_max_mb: 0,
                vram_current_mb: 0,
                codec: VideoCodec::H264,
                width: 0,
                height: 0,
                fps: 0,
                error: Some(e.to_string()),
            };
            if let Ok(f) = Frame::json(MsgType::AuthAck, first.seq, &ack) {
                let _ = f.write_to(&mut stream);
            }
            return Err(e.to_string());
        }
    };
    let gpu_info = alloc.info;

    let session_id = state.alloc_session_id();
    let codec = hello.preferred_codec.unwrap_or(VideoCodec::H264);
    let width = (hello.width.unwrap_or(1280).clamp(64, 3840)) & !1;
    let height = (hello.height.unwrap_or(720).clamp(64, 2160)) & !1;
    let fps = hello.fps.unwrap_or(60).clamp(1, 240);

    let _guard = SessionGuard {
        state: state.clone(),
        session_id: session_id.clone(),
        lease_id: alloc.lease_id,
        gpu_index: gpu_info.gpu_index,
    };

    state.register_session(SessionRecord {
        session_id: session_id.clone(),
        lease_id: alloc.lease_id,
        vm_id: hello.vm_id.clone(),
        client_kind: hello.client_kind,
        gpu_index: gpu_info.gpu_index,
        gpu_name: gpu_info.device_name.clone(),
        vram_min_mb: alloc.vram_min_mb,
        vram_max_mb: alloc.vram_max_mb,
        vram_current_mb: alloc.vram_current_mb,
        codec,
        width,
        height,
        fps,
        connected_at_us: now_us(),
    });

    info!(
        "Session {} ({:?}, vm={}, peer={}) -> GPU {} ({}) VRAM={}..{} MiB (cur={}) {:?} {}x{}@{}fps",
        session_id,
        hello.client_kind,
        hello.vm_id,
        peer,
        gpu_info.gpu_index,
        gpu_info.device_name,
        alloc.vram_min_mb,
        alloc.vram_max_mb,
        alloc.vram_current_mb,
        codec,
        width,
        height,
        fps
    );

    let ack = AuthAck {
        ok: true,
        session_id: session_id.clone(),
        gpu_index: gpu_info.gpu_index,
        gpu_name: gpu_info.device_name.clone(),
        render_node: gpu_info.render_node.clone(),
        vram_quota_mb: alloc.vram_current_mb,
        vram_min_mb: alloc.vram_min_mb,
        vram_max_mb: alloc.vram_max_mb,
        vram_current_mb: alloc.vram_current_mb,
        codec,
        width,
        height,
        fps,
        error: None,
    };
    let ack_frame = Frame::json(MsgType::AuthAck, first.seq, &ack).map_err(|e| e.to_string())?;
    ack_frame.write_to(&mut stream).map_err(|e| e.to_string())?;

    match hello.client_kind {
        ClientKind::Viewer => handle_viewer_session(
            stream,
            state,
            hello.vm_id,
            alloc.lease_id,
            gpu_info.gpu_index,
            codec,
            width,
            height,
            fps,
        ),
        ClientKind::GuestIcd | ClientKind::GuestAgent => handle_guest_session(
            stream,
            state,
            hello.vm_id,
            alloc.lease_id,
            gpu_info.gpu_index,
            codec,
            fps,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_viewer_session(
    mut reader_stream: TcpStream,
    state: Arc<HostState>,
    vm_id: String,
    lease_id: u64,
    gpu_index: u32,
    codec: VideoCodec,
    init_width: u16,
    init_height: u16,
    fps: u16,
) -> Result<(), String> {
    let writer_stream = reader_stream.try_clone().map_err(|e| e.to_string())?;
    tune_viewer_tcp_stream(&writer_stream);
    let writer = Arc::new(Mutex::new(writer_stream));
    let stop = Arc::new(AtomicBool::new(false));
    let resize_req: Arc<Mutex<Option<(u16, u16)>>> = Arc::new(Mutex::new(None));
    let video_seq = Arc::new(AtomicU32::new(1));

    let slot = state.vm_frame_slot(&vm_id);

    // Auto-attach fallback RFB bridge if no bridge is attached yet and INFINIGPU_DEFAULT_RFB_ADDR
    // (default 127.0.0.1:6000) accepts a TCP connection within 100ms.
    if let Some(existing) = state.bridges.get(&vm_id) {
        existing.set_target_size(init_width, init_height);
    } else {
        let default_rfb = std::env::var("INFINIGPU_DEFAULT_RFB_ADDR")
            .unwrap_or_else(|_| "127.0.0.1:6000".to_string());
        let default_rfb = default_rfb.trim();
        if !default_rfb.is_empty() && probe_rfb_reachable(default_rfb, Duration::from_millis(100)) {
            info!(
                "Auto-attaching default RFB bridge for vm={} -> {}",
                vm_id, default_rfb
            );
            state.attach_vm_bridge(
                vm_id.clone(),
                default_rfb.to_string(),
                init_width,
                init_height,
                gpu_index,
            );
        }
    }

    let stream_writer = writer.clone();
    let stream_stop = stop.clone();
    let stream_resize = resize_req.clone();
    let stream_stats = state.encoder_stats.clone();
    let stream_seq = video_seq.clone();

    let audio_rx = state.audio_bridges.subscribe(&vm_id);
    let audio_writer = writer.clone();
    let audio_stop = stop.clone();
    let audio_seq = video_seq.clone();
    let cursor_state = state.clone();
    let cursor_vm_id = vm_id.clone();
    let clipboard_hub = state.audio_bridges.clipboard(&vm_id);
    let audio_thread = thread::spawn(move || {
        let mut last_cursor_gen: u64 = 0;
        let mut last_guest_clip_gen: u64 = 0;
        while !audio_stop.load(Ordering::Relaxed) {
            if let Some(bridge) = cursor_state.bridges.get(&cursor_vm_id) {
                if let Some((gen, cursor_pkt)) =
                    bridge.cursor_slot().snapshot_if_newer(last_cursor_gen)
                {
                    last_cursor_gen = gen;
                    let seq = audio_seq.fetch_add(1, Ordering::Relaxed);
                    let frame = Frame::new(MsgType::CursorShape, seq, cursor_pkt.encode());
                    match audio_writer.lock() {
                        Ok(mut w) => {
                            if frame.write_to(&mut *w).is_err() {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
            if let Some((gen, text)) = clipboard_hub.snapshot_guest_if_newer(last_guest_clip_gen) {
                last_guest_clip_gen = gen;
                let seq = audio_seq.fetch_add(1, Ordering::Relaxed);
                let frame = Frame::new(MsgType::ClipboardUpdate, seq, text.into_bytes());
                match audio_writer.lock() {
                    Ok(mut w) => {
                        if frame.write_to(&mut *w).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            match audio_rx.recv_timeout(Duration::from_millis(25)) {
                Ok(pkt) => {
                    let seq = audio_seq.fetch_add(1, Ordering::Relaxed);
                    let frame = Frame::new(MsgType::AudioPacket, seq, pkt.encode());
                    match audio_writer.lock() {
                        Ok(mut w) => {
                            if frame.write_to(&mut *w).is_err() {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    });

    let video_slot = slot.clone();
    let video_thread = thread::spawn(move || {
        let mut cur_w = init_width;
        let mut cur_h = init_height;
        let mut encoder = match NvencEncoder::new(
            gpu_index,
            cur_w,
            cur_h,
            fps,
            codec,
            Some(stream_stats.clone()),
        ) {
            Ok(enc) => enc,
            Err(e) => {
                error!("Failed to initialize encoder for viewer: {}", e);
                return;
            }
        };

        // Wait for genuinely new frames (wakes immediately via condvar on every VM frame),
        // falling back to a low-rate 250ms keepalive when idle so the NVENC encoder is always
        // 100% idle and ready the instant a new frame arrives (zero duplicate-frame queue stall).
        let keepalive_interval = Duration::from_millis(250);
        let mut last_gen: u64 = 0;
        let mut frame_idx: u64 = 0;
        let mut encoded_buf: Vec<u8> = Vec::with_capacity(256 * 1024);
        let mut force_next_idr = false;

        while !stream_stop.load(Ordering::Relaxed) {
            let wait_timeout = if frame_idx == 0 {
                Duration::from_millis(16)
            } else {
                keepalive_interval
            };
            let frame_opt = video_slot.wait_for_frame_with_format(last_gen, wait_timeout);
            if stream_stop.load(Ordering::Relaxed) {
                break;
            }

            // Check if client requested a resize.
            if let Ok(mut req) = stream_resize.lock() {
                if let Some((nw, nh)) = req.take() {
                    let nw = nw.clamp(640, 3840) & !1;
                    let nh = nh.clamp(480, 2160) & !1;
                    if nw != cur_w || nh != cur_h {
                        if let Ok(new_enc) = NvencEncoder::new(
                            gpu_index,
                            nw,
                            nh,
                            fps,
                            codec,
                            Some(stream_stats.clone()),
                        ) {
                            encoder = new_enc;
                            cur_w = nw;
                            cur_h = nh;
                            force_next_idr = false;
                        }
                    }
                }
            }

            let encoded_res = match frame_opt {
                Some((gen, ew, eh, fmt, data)) => {
                    last_gen = gen;
                    let res = if ew == cur_w && eh == cur_h {
                        encoder.encode_frame_into(&data, fmt, force_next_idr, &mut encoded_buf)
                    } else if ew > 0 && eh > 0 {
                        // scale_bgra_nearest copies 4-byte pixels verbatim, preserving Bgra/Rgba.
                        let scaled = scale_bgra_nearest(&data, ew, eh, cur_w, cur_h);
                        encoder.encode_frame_into(&scaled, fmt, force_next_idr, &mut encoded_buf)
                    } else {
                        let bgra = generate_test_frame_bgra(cur_w, cur_h, frame_idx, gpu_index);
                        encoder.encode_frame_into(
                            &bgra,
                            FramePixelFormat::Bgra,
                            force_next_idr,
                            &mut encoded_buf,
                        )
                    };
                    video_slot.recycle_arc(data);
                    res
                }
                None => {
                    let bgra = generate_test_frame_bgra(cur_w, cur_h, frame_idx, gpu_index);
                    encoder.encode_frame_into(
                        &bgra,
                        FramePixelFormat::Bgra,
                        force_next_idr,
                        &mut encoded_buf,
                    )
                }
            };
            force_next_idr = false;

            match encoded_res {
                Ok(enc) => {
                    let seq = stream_seq.fetch_add(1, Ordering::Relaxed);
                    let Ok(mut w) = stream_writer.lock() else {
                        break;
                    };
                    // If the TCP send queue is backed up, drop this frame cleanly before writing
                    // any bytes (preserving framing) and force an IDR once the queue drains.
                    if tcp_unsent_bytes(&w).is_some_and(|u| u >= VIEWER_DROP_QUEUE_BYTES) {
                        drop(w);
                        force_next_idr = true;
                        debug!(
                            "Dropped video frame {} due to backed-up TCP send queue; forcing next IDR",
                            enc.frame_id
                        );
                        continue;
                    }
                    let write_res = VideoFramePacket::write_framed_to(
                        &mut *w,
                        seq,
                        enc.frame_id,
                        now_us(),
                        enc.encode_us,
                        enc.width,
                        enc.height,
                        enc.codec,
                        enc.is_keyframe,
                        &encoded_buf,
                    );
                    if write_res.is_err() {
                        break;
                    }
                }
                Err(e) => {
                    warn!("Encoder frame error: {}", e);
                    break;
                }
            }

            frame_idx += 1;
        }
    });

    let mut usb_session = UsbRedirSession::new(vm_id.clone(), writer.clone(), video_seq.clone());
    let mut file_session = FileTransferSession::new(vm_id.clone());
    let mut audio_in_packets: u64 = 0;
    let mut audio_in_unsupported_logged = false;

    // Reader loop: concurrently handle InputEvent, AudioInPacket, USB redir,
    // FileTransfer, Ping, and GpuRpcRequest.
    let read_result = loop {
        match Frame::read_from(&mut reader_stream) {
            Ok(frame) => match frame.msg_type {
                MsgType::InputEvent => {
                    if let Ok(evt) = serde_json::from_slice::<InputEvent>(&frame.payload) {
                        if let InputEvent::Resize { width, height } = evt {
                            let w = width.clamp(640, 3840) & !1;
                            let h = height.clamp(480, 2160) & !1;
                            if let Ok(mut r) = resize_req.lock() {
                                *r = Some((w, h));
                            }
                            slot.notify_waiters();
                        } else if let InputEvent::Clipboard { ref text } = evt {
                            state
                                .audio_bridges
                                .set_host_clipboard(&vm_id, text.clone());
                        }
                        if let Some(bridge) = state.bridges.get(&vm_id) {
                            bridge.send_input(&evt);
                        } else {
                            debug!("Viewer input event: {:?}", evt);
                        }
                    }
                }
                MsgType::AudioInPacket => {
                    if let Ok(pkt) = AudioPacket::decode_owned(frame.payload) {
                        audio_in_packets = audio_in_packets.saturating_add(1);
                        let delivered = state
                            .bridges
                            .get(&vm_id)
                            .map(|b| b.send_audio_in(&pkt))
                            .unwrap_or(false);
                        if !delivered && !audio_in_unsupported_logged {
                            audio_in_unsupported_logged = true;
                            debug!(
                                "Viewer mic AudioInPacket received for vm={} ({}Hz {}ch), \
                                 but active display bridge does not support D-Bus audio-in",
                                vm_id, pkt.sample_rate, pkt.channels
                            );
                        }
                    }
                }
                MsgType::UsbRedirControl => {
                    let reply = match serde_json::from_slice::<UsbRedirControl>(&frame.payload) {
                        Ok(ctrl) => usb_session.handle_control(ctrl),
                        Err(e) => UsbRedirControl {
                            slot: 0,
                            action: UsbRedirAction::Error,
                            vendor_id: None,
                            product_id: None,
                            label: Some(format!("invalid UsbRedirControl payload: {e}")),
                        },
                    };
                    if let Ok(resp_frame) = Frame::json(MsgType::UsbRedirControl, frame.seq, &reply) {
                        let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
                        if resp_frame.write_to(&mut *w).is_err() {
                            break Ok(());
                        }
                    }
                }
                MsgType::UsbRedirData => {
                    if let Ok((slot, data)) = decode_usb_redir_data(&frame.payload) {
                        usb_session.handle_data(slot, data);
                    }
                }
                MsgType::FileTransferStart => {
                    let ack_opt = match serde_json::from_slice::<FileTransferStart>(&frame.payload) {
                        Ok(req) => file_session.handle_start(req),
                        Err(e) => Some(FileTransferAck {
                            transfer_id: 0,
                            ok: false,
                            message: format!("invalid FileTransferStart payload: {e}"),
                            guest_path: None,
                        }),
                    };
                    if let Some(ack) = ack_opt {
                        if let Ok(ack_frame) = Frame::json(MsgType::FileTransferAck, frame.seq, &ack) {
                            let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
                            if ack_frame.write_to(&mut *w).is_err() {
                                break Ok(());
                            }
                        }
                    }
                }
                MsgType::FileTransferChunk => {
                    let ack_opt = match decode_file_transfer_chunk(&frame.payload) {
                        Ok((transfer_id, data)) => file_session.handle_chunk(transfer_id, data),
                        Err(e) => Some(FileTransferAck {
                            transfer_id: 0,
                            ok: false,
                            message: format!("invalid FileTransferChunk payload: {e}"),
                            guest_path: None,
                        }),
                    };
                    if let Some(ack) = ack_opt {
                        if let Ok(ack_frame) = Frame::json(MsgType::FileTransferAck, frame.seq, &ack) {
                            let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
                            if ack_frame.write_to(&mut *w).is_err() {
                                break Ok(());
                            }
                        }
                    }
                }
                MsgType::FileTransferEnd => {
                    let ack = match serde_json::from_slice::<FileTransferEnd>(&frame.payload) {
                        Ok(req) => file_session.handle_end(req.transfer_id),
                        Err(e) => FileTransferAck {
                            transfer_id: 0,
                            ok: false,
                            message: format!("invalid FileTransferEnd payload: {e}"),
                            guest_path: None,
                        },
                    };
                    if let Ok(ack_frame) = Frame::json(MsgType::FileTransferAck, frame.seq, &ack) {
                        let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
                        if ack_frame.write_to(&mut *w).is_err() {
                            break Ok(());
                        }
                    }
                }
                MsgType::Ping => {
                    if let Ok(mut ping) = serde_json::from_slice::<PingPong>(&frame.payload) {
                        ping.server_ts_us = now_us();
                        if let Ok(pong_frame) = Frame::json(MsgType::Pong, frame.seq, &ping) {
                            let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
                            if pong_frame.write_to(&mut *w).is_err() {
                                break Ok(());
                            }
                        }
                    }
                }
                MsgType::GpuRpcRequest => {
                    let resp = match serde_json::from_slice::<GpuRpcRequest>(&frame.payload) {
                        Ok(req) => state.engine.handle_rpc_for_session(req, Some(lease_id)),
                        Err(e) => GpuRpcResponse::Error {
                            vk_result: -13,
                            message: format!("invalid RPC payload: {e}"),
                        },
                    };
                    if let Ok(resp_frame) = Frame::json(MsgType::GpuRpcResponse, frame.seq, &resp) {
                        let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
                        if resp_frame.write_to(&mut *w).is_err() {
                            break Ok(());
                        }
                    }
                }
                MsgType::VramReclaimAck => {
                    if let Ok(ack) = serde_json::from_slice::<VramReclaimAck>(&frame.payload) {
                        state.engine.handle_reclaim_ack(ack);
                    }
                }
                _ => {}
            },
            Err(_) => break Ok(()),
        }
    };

    if audio_in_packets > 0 {
        debug!(
            "Viewer session ended for vm={} after {} AudioInPacket(s)",
            vm_id, audio_in_packets
        );
    }
    drop(usb_session);
    drop(file_session);

    stop.store(true, Ordering::Relaxed);
    slot.notify_waiters();
    let _ = video_thread.join();
    let _ = audio_thread.join();
    read_result
}

fn handle_guest_session(
    mut reader_stream: TcpStream,
    state: Arc<HostState>,
    vm_id: String,
    lease_id: u64,
    gpu_index: u32,
    codec: VideoCodec,
    fps: u16,
) -> Result<(), String> {
    let writer_stream = reader_stream.try_clone().map_err(|e| e.to_string())?;
    let writer = Arc::new(Mutex::new(writer_stream));
    let mut present_encoder: Option<NvencEncoder> = None;
    let slot = state.vm_frame_slot(&vm_id);
    let mut owned_contexts: Vec<u64> = Vec::new();

    let res = loop {
        let frame = match Frame::read_from(&mut reader_stream) {
            Ok(f) => f,
            Err(_) => break Ok(()),
        };

        match frame.msg_type {
            MsgType::Ping => {
                if let Ok(mut ping) = serde_json::from_slice::<PingPong>(&frame.payload) {
                    ping.server_ts_us = now_us();
                    let pong = Frame::json(MsgType::Pong, frame.seq, &ping)
                        .map_err(|e| e.to_string())?;
                    let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
                    if let Err(e) = pong.write_to(&mut *w) {
                        break Err(e.to_string());
                    }
                }
            }
            MsgType::VramReclaimAck => {
                if let Ok(ack) = serde_json::from_slice::<VramReclaimAck>(&frame.payload) {
                    debug!(
                        "Received VramReclaimAck from vm={} ctx={} released={} MiB new_current={} MiB",
                        vm_id, ack.context_id, ack.released_mb, ack.new_current_mb
                    );
                    state.engine.handle_reclaim_ack(ack);
                }
            }
            MsgType::GpuRpcRequest => {
                let resp = match serde_json::from_slice::<GpuRpcRequest>(&frame.payload) {
                    Ok(GpuRpcRequest::PresentFrame {
                        context_id: _,
                        width,
                        height,
                        frame_index,
                    }) => {
                        let w = width.clamp(64, 3840) & !1;
                        let h = height.clamp(64, 2160) & !1;
                        let need_new = present_encoder
                            .as_ref()
                            .map(|e| e.width() != w || e.height() != h)
                            .unwrap_or(true);
                        if need_new {
                            present_encoder = NvencEncoder::new(
                                gpu_index,
                                w,
                                h,
                                fps,
                                codec,
                                Some(state.encoder_stats.clone()),
                            )
                            .ok();
                        }
                        let bgra = generate_test_frame_bgra(w, h, frame_index, gpu_index);
                        slot.push(w, h, bgra.clone());
                        match present_encoder.as_mut() {
                            Some(enc) => match enc.encode_frame(&bgra) {
                                Ok(ef) => GpuRpcResponse::FramePresented {
                                    frame_id: frame_index,
                                    encode_us: ef.encode_us,
                                    encoded_bytes: ef.data.len(),
                                },
                                Err(e) => GpuRpcResponse::Error {
                                    vk_result: -13,
                                    message: e.to_string(),
                                },
                            },
                            None => GpuRpcResponse::Error {
                                vk_result: -13,
                                message: "failed to initialize present encoder".into(),
                            },
                        }
                    }
                    Ok(req) => {
                        let destroy_cid = match &req {
                            GpuRpcRequest::DestroyContext { context_id } => Some(*context_id),
                            _ => None,
                        };
                        let resp = state.engine.handle_rpc_for_session(req, Some(lease_id));
                        if let GpuRpcResponse::ContextCreated { context_id, .. } = &resp {
                            let cid = *context_id;
                            let w_clone = writer.clone();
                            state.engine.register_reclaim_notifier(
                                cid,
                                Arc::new(move |reclaim_req: VramReclaimRequest| {
                                    if let Ok(f) =
                                        Frame::json(MsgType::VramReclaimRequest, 0, &reclaim_req)
                                    {
                                        if let Ok(mut guard) = w_clone.lock() {
                                            return f.write_to(&mut *guard).is_ok();
                                        }
                                    }
                                    false
                                }),
                            );
                            owned_contexts.push(cid);
                        }
                        if let Some(cid) = destroy_cid {
                            owned_contexts.retain(|&c| c != cid);
                            state.engine.unregister_reclaim_notifier(cid);
                        }
                        resp
                    }
                    Err(e) => GpuRpcResponse::Error {
                        vk_result: -13,
                        message: format!("invalid RPC payload: {e}"),
                    },
                };

                let resp_frame = Frame::json(MsgType::GpuRpcResponse, frame.seq, &resp)
                    .map_err(|e| e.to_string())?;
                let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
                if let Err(e) = resp_frame.write_to(&mut *w) {
                    break Err(e.to_string());
                }
            }
            _ => {}
        }
    };

    for cid in owned_contexts {
        state.engine.unregister_reclaim_notifier(cid);
        let _ = state.engine.destroy_context(cid);
    }

    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan_engine::DEFAULT_HOST_VRAM_RESERVE_MB;
    use infinigpu_proto::sign_ticket;
    use std::io::Read;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn tcp_guest_rpc_and_viewer_stream_end_to_end() {
        let engine = Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
        let secret = "test-hmac-secret".to_string();
        let state = Arc::new(HostState::new(engine, Some(secret.clone()), false));

        let tcp_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let tcp_addr = tcp_listener.local_addr().unwrap();
        let http_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let http_addr = http_listener.local_addr().unwrap();

        let st_tcp = state.clone();
        thread::spawn(move || serve_tcp_loop(tcp_listener, st_tcp));
        let st_http = state.clone();
        thread::spawn(move || serve_http_loop(http_listener, st_http));

        let now_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let ticket = sign_ticket(&secret, "vm-test-1", now_s + 60);

        // 1. Test GuestIcd auth + EnumeratePhysicalDevices + CreateContext + RunComputeVerify
        let mut guest = TcpStream::connect(tcp_addr).unwrap();
        guest.set_nodelay(true).unwrap();
        let hello = AuthHello {
            ticket: ticket.clone(),
            client_kind: ClientKind::GuestIcd,
            vm_id: "vm-test-1".into(),
            preferred_gpu: Some(0),
            preferred_codec: Some(VideoCodec::H264),
            width: Some(640),
            height: Some(360),
            fps: Some(60),
            vram_min_mb: Some(2048),
            vram_max_mb: Some(8192),
        };
        Frame::json(MsgType::AuthHello, 1, &hello)
            .unwrap()
            .write_to(&mut guest)
            .unwrap();
        let ack_frame = Frame::read_from(&mut guest).unwrap();
        assert_eq!(ack_frame.msg_type, MsgType::AuthAck);
        let ack: AuthAck = serde_json::from_slice(&ack_frame.payload).unwrap();
        assert!(ack.ok, "AuthAck failed: {:?}", ack.error);
        assert_eq!(ack.vram_min_mb, 2048);
        assert_eq!(ack.vram_max_mb, 8192);
        assert_eq!(ack.vram_current_mb, 2048);
        assert_eq!(ack.vram_quota_mb, 2048);

        // CreateContext
        Frame::json(
            MsgType::GpuRpcRequest,
            2,
            &GpuRpcRequest::CreateContext {
                gpu_index: ack.gpu_index,
                vram_quota_mb: Some(512),
                vram_min_mb: None,
                vram_max_mb: None,
            },
        )
        .unwrap()
        .write_to(&mut guest)
        .unwrap();
        let ctx_frame = Frame::read_from(&mut guest).unwrap();
        let ctx_resp: GpuRpcResponse = serde_json::from_slice(&ctx_frame.payload).unwrap();
        let ctx_id = match ctx_resp {
            GpuRpcResponse::ContextCreated { context_id, .. } => context_id,
            other => panic!("expected ContextCreated, got {:?}", other),
        };

        // RunComputeVerify over TCP
        Frame::json(
            MsgType::GpuRpcRequest,
            3,
            &GpuRpcRequest::RunComputeVerify {
                context_id: ctx_id,
                elements: 4096,
                multiplier: 2.0,
            },
        )
        .unwrap()
        .write_to(&mut guest)
        .unwrap();
        let comp_frame = Frame::read_from(&mut guest).unwrap();
        let comp_resp: GpuRpcResponse = serde_json::from_slice(&comp_frame.payload).unwrap();
        match comp_resp {
            GpuRpcResponse::ComputeVerified {
                hardware_vulkan,
                elements,
                checksum,
                ..
            } => {
                assert!(hardware_vulkan);
                assert_eq!(elements, 4096);
                assert!(checksum > 0.0);
            }
            other => panic!("expected ComputeVerified, got {:?}", other),
        }

        // 2. Test HTTP /health and /telemetry expose elastic VRAM fields
        let mut http = TcpStream::connect(http_addr).unwrap();
        http.write_all(b"GET /telemetry HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut resp_str = String::new();
        http.read_to_string(&mut resp_str).unwrap();
        assert!(resp_str.starts_with("HTTP/1.1 200 OK"));
        assert!(resp_str.contains("vram_usable_mb"));
        assert!(resp_str.contains("vram_reserved_min_mb"));
        assert!(resp_str.contains("vram_allocated_current_mb"));
        assert!(resp_str.contains("vram_burst_free_mb"));

        let mut http_health = TcpStream::connect(http_addr).unwrap();
        http_health
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut health_str = String::new();
        http_health.read_to_string(&mut health_str).unwrap();
        assert!(health_str.starts_with("HTTP/1.1 200 OK"));
        assert!(health_str.contains("total_vram_usable_mb"));
        assert!(health_str.contains("total_vram_burst_free_mb"));

        // 3. Test Viewer stream + Ping/Pong concurrently
        let mut viewer = TcpStream::connect(tcp_addr).unwrap();
        viewer.set_nodelay(true).unwrap();
        let v_hello = AuthHello {
            ticket,
            client_kind: ClientKind::Viewer,
            vm_id: "vm-test-1".into(),
            preferred_gpu: None,
            preferred_codec: Some(VideoCodec::H264),
            width: Some(640),
            height: Some(360),
            fps: Some(60),
            vram_min_mb: None,
            vram_max_mb: None,
        };
        Frame::json(MsgType::AuthHello, 10, &v_hello)
            .unwrap()
            .write_to(&mut viewer)
            .unwrap();
        let v_ack_frame = Frame::read_from(&mut viewer).unwrap();
        let v_ack: AuthAck = serde_json::from_slice(&v_ack_frame.payload).unwrap();
        assert!(v_ack.ok);

        // Send a Ping while video frames are streaming.
        Frame::json(
            MsgType::Ping,
            99,
            &PingPong {
                client_ts_us: now_us(),
                server_ts_us: 0,
            },
        )
        .unwrap()
        .write_to(&mut viewer)
        .unwrap();

        let mut got_video = false;
        let mut got_pong = false;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            let f = Frame::read_from(&mut viewer).unwrap();
            match f.msg_type {
                MsgType::VideoFrame => {
                    let pkt = VideoFramePacket::decode(&f.payload).unwrap();
                    assert!(!pkt.data.is_empty());
                    got_video = true;
                }
                MsgType::Pong => {
                    let pp: PingPong = serde_json::from_slice(&f.payload).unwrap();
                    assert!(pp.server_ts_us > 0);
                    got_pong = true;
                }
                _ => {}
            }
            if got_video && got_pong {
                break;
            }
        }
        assert!(got_video, "viewer must receive live VideoFrame packets");
        assert!(got_pong, "viewer must receive Pong concurrently with video stream");
    }

    #[test]
    fn tcp_bidirectional_vram_reclaim_request_and_ack() {
        // Reserve all but 10 GiB on GPU 0 so 2 VMs (2 GB min / 8 GB max) trigger live reclaim.
        let probe = VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("probe");
        let gpu0_total = probe.get_gpu_info(0).expect("gpu0").vram_total_mb;
        let usable_mb = 10 * 1024u64;
        assert!(gpu0_total >= usable_mb);
        let reserve_mb = gpu0_total - usable_mb;
        drop(probe);

        let engine = Arc::new(VulkanEngine::new(reserve_mb).expect("VulkanEngine"));
        let state = Arc::new(HostState::new(engine.clone(), None, true));

        let tcp_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let tcp_addr = tcp_listener.local_addr().unwrap();
        let st_tcp = state.clone();
        thread::spawn(move || serve_tcp_loop(tcp_listener, st_tcp));

        // Connect VM 1 (donor)
        let mut vm1 = TcpStream::connect(tcp_addr).unwrap();
        vm1.set_nodelay(true).unwrap();
        Frame::json(
            MsgType::AuthHello,
            1,
            &AuthHello {
                ticket: String::new(),
                client_kind: ClientKind::GuestIcd,
                vm_id: "vm-donor".into(),
                preferred_gpu: Some(0),
                preferred_codec: None,
                width: None,
                height: None,
                fps: None,
                vram_min_mb: Some(2048),
                vram_max_mb: Some(8192),
            },
        )
        .unwrap()
        .write_to(&mut vm1)
        .unwrap();
        let _ack1 = Frame::read_from(&mut vm1).unwrap();

        // VM 1 creates context and bursts to 8 GB
        Frame::json(
            MsgType::GpuRpcRequest,
            2,
            &GpuRpcRequest::CreateContext {
                gpu_index: 0,
                vram_quota_mb: None,
                vram_min_mb: Some(2048),
                vram_max_mb: Some(8192),
            },
        )
        .unwrap()
        .write_to(&mut vm1)
        .unwrap();
        let ctx1_frame = Frame::read_from(&mut vm1).unwrap();
        let ctx1_id = match serde_json::from_slice::<GpuRpcResponse>(&ctx1_frame.payload).unwrap() {
            GpuRpcResponse::ContextCreated { context_id, .. } => context_id,
            other => panic!("expected ContextCreated, got {:?}", other),
        };

        Frame::json(
            MsgType::GpuRpcRequest,
            3,
            &GpuRpcRequest::RequestVram {
                context_id: ctx1_id,
                target_mb: 8192,
            },
        )
        .unwrap()
        .write_to(&mut vm1)
        .unwrap();
        let burst1_frame = Frame::read_from(&mut vm1).unwrap();
        match serde_json::from_slice::<GpuRpcResponse>(&burst1_frame.payload).unwrap() {
            GpuRpcResponse::VramAdjusted { current_mb, .. } => assert_eq!(current_mb, 8192),
            other => panic!("expected VramAdjusted, got {:?}", other),
        }

        // Spawn VM 1 listener thread that cooperates with VramReclaimRequest -> VramReclaimAck
        let donor_thread = thread::spawn(move || {
            vm1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let f = Frame::read_from(&mut vm1).expect("donor must receive VramReclaimRequest");
            assert_eq!(f.msg_type, MsgType::VramReclaimRequest);
            let req: VramReclaimRequest = serde_json::from_slice(&f.payload).unwrap();
            assert_eq!(req.context_id, ctx1_id);
            assert!(req.target_mb >= 2048);

            let ack = VramReclaimAck {
                context_id: req.context_id,
                released_mb: req.reclaim_mb,
                new_current_mb: req.target_mb,
            };
            Frame::json(MsgType::VramReclaimAck, f.seq, &ack)
                .unwrap()
                .write_to(&mut vm1)
                .unwrap();
            (req, vm1)
        });

        // Connect VM 2 (requester) on GPU 0 and request 6 GB -> must trigger reclaim from VM 1!
        let mut vm2 = TcpStream::connect(tcp_addr).unwrap();
        vm2.set_nodelay(true).unwrap();
        Frame::json(
            MsgType::AuthHello,
            1,
            &AuthHello {
                ticket: String::new(),
                client_kind: ClientKind::GuestIcd,
                vm_id: "vm-requester".into(),
                preferred_gpu: Some(0),
                preferred_codec: None,
                width: None,
                height: None,
                fps: None,
                vram_min_mb: Some(2048),
                vram_max_mb: Some(8192),
            },
        )
        .unwrap()
        .write_to(&mut vm2)
        .unwrap();
        let _ack2 = Frame::read_from(&mut vm2).unwrap();

        Frame::json(
            MsgType::GpuRpcRequest,
            2,
            &GpuRpcRequest::CreateContext {
                gpu_index: 0,
                vram_quota_mb: None,
                vram_min_mb: Some(2048),
                vram_max_mb: Some(8192),
            },
        )
        .unwrap()
        .write_to(&mut vm2)
        .unwrap();
        let ctx2_frame = Frame::read_from(&mut vm2).unwrap();
        let ctx2_id = match serde_json::from_slice::<GpuRpcResponse>(&ctx2_frame.payload).unwrap() {
            GpuRpcResponse::ContextCreated { context_id, .. } => context_id,
            other => panic!("expected ContextCreated, got {:?}", other),
        };

        Frame::json(
            MsgType::GpuRpcRequest,
            3,
            &GpuRpcRequest::RequestVram {
                context_id: ctx2_id,
                target_mb: 6144,
            },
        )
        .unwrap()
        .write_to(&mut vm2)
        .unwrap();
        let burst2_frame = Frame::read_from(&mut vm2).unwrap();
        match serde_json::from_slice::<GpuRpcResponse>(&burst2_frame.payload).unwrap() {
            GpuRpcResponse::VramAdjusted {
                current_mb,
                granted_mb,
                reclaimed_from_peers_mb,
                ..
            } => {
                assert_eq!(current_mb, 6144);
                assert_eq!(granted_mb, 4096);
                assert_eq!(reclaimed_from_peers_mb, 4096);
            }
            other => panic!("expected VramAdjusted, got {:?}", other),
        }

        let (received_req, _vm1_alive) = donor_thread.join().expect("donor thread");
        assert_eq!(received_req.reclaim_mb, 4096);
        assert_eq!(received_req.target_mb, 4096);
    }

    #[test]
    fn http_vm_attach_and_detach_endpoints() {
        let engine = Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
        let state = Arc::new(HostState::new(engine, None, true));

        let http_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let http_addr = http_listener.local_addr().unwrap();
        let st_http = state.clone();
        thread::spawn(move || serve_http_loop(http_listener, st_http));

        // POST /vm/vm-qemu-1/attach
        let body = r#"{"rfb_addr":"127.0.0.1:1"}"#;
        let req = format!(
            "POST /vm/vm-qemu-1/attach HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let mut s = TcpStream::connect(http_addr).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "resp: {resp}");
        assert!(resp.contains(r#""status":"attached""#));
        assert!(state.bridges.get("vm-qemu-1").is_some());

        // DELETE /vm/vm-qemu-1/attach
        let mut s2 = TcpStream::connect(http_addr).unwrap();
        s2.write_all(b"DELETE /vm/vm-qemu-1/attach HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut resp2 = String::new();
        s2.read_to_string(&mut resp2).unwrap();
        assert!(resp2.starts_with("HTTP/1.1 200 OK"), "resp2: {resp2}");
        assert!(resp2.contains(r#""was_attached":true"#));
        assert!(state.bridges.get("vm-qemu-1").is_none());
    }

    #[test]
    fn tcp_rejects_ticket_vm_id_mismatch_and_fail_closed_missing_secret() {
        let engine = Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
        let secret = "test-binding-secret".to_string();
        let state = Arc::new(HostState::new(engine.clone(), Some(secret.clone()), false));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let st = state.clone();
        thread::spawn(move || serve_tcp_loop(listener, st));

        let now_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        // Ticket signed for vm-alpha, but client claims vm-beta.
        let ticket = sign_ticket(&secret, "vm-alpha", now_s + 60);
        let mut client = TcpStream::connect(addr).unwrap();
        let hello = AuthHello {
            ticket,
            client_kind: ClientKind::Viewer,
            vm_id: "vm-beta".into(),
            preferred_gpu: None,
            preferred_codec: None,
            width: None,
            height: None,
            fps: None,
            vram_min_mb: None,
            vram_max_mb: None,
        };
        Frame::json(MsgType::AuthHello, 1, &hello)
            .unwrap()
            .write_to(&mut client)
            .unwrap();
        let ack_frame = Frame::read_from(&mut client).unwrap();
        let ack: AuthAck = serde_json::from_slice(&ack_frame.payload).unwrap();
        assert!(!ack.ok);
        assert_eq!(ack.error.as_deref(), Some("ticket vm_id mismatch"));

        // Fail-closed: dev_no_auth=false with secret=None must reject.
        let fc_state = Arc::new(HostState::new(engine, None, false));
        let fc_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let fc_addr = fc_listener.local_addr().unwrap();
        let fc_st = fc_state.clone();
        thread::spawn(move || serve_tcp_loop(fc_listener, fc_st));

        let mut client2 = TcpStream::connect(fc_addr).unwrap();
        Frame::json(MsgType::AuthHello, 2, &hello)
            .unwrap()
            .write_to(&mut client2)
            .unwrap();
        let ack_frame2 = Frame::read_from(&mut client2).unwrap();
        let ack2: AuthAck = serde_json::from_slice(&ack_frame2.payload).unwrap();
        assert!(!ack2.ok);
        assert!(ack2
            .error
            .as_deref()
            .unwrap_or("")
            .contains("missing authentication secret"));
    }

    #[test]
    fn rfb_addr_validation_blocks_ssrf_and_allows_local_private() {
        assert!(validate_rfb_addr("127.0.0.1:5900").is_ok());
        assert!(validate_rfb_addr("localhost:6000").is_ok());
        assert!(validate_rfb_addr("[::1]:5900").is_ok());
        assert!(validate_rfb_addr("10.0.0.5:5900").is_ok());
        assert!(validate_rfb_addr("172.17.0.2:5900").is_ok());
        assert!(validate_rfb_addr("192.168.1.20:5900").is_ok());

        // Block cloud metadata IP, public IPs, zero port, and arbitrary hostnames.
        assert!(validate_rfb_addr("169.254.169.254:80").is_err());
        assert!(validate_rfb_addr("8.8.8.8:5900").is_err());
        assert!(validate_rfb_addr("0.0.0.0:5900").is_err());
        assert!(validate_rfb_addr("127.0.0.1:0").is_err());
        assert!(validate_rfb_addr("evil.example.com:5900").is_err());
    }

    #[test]
    fn tcp_enforces_hmac_when_secret_is_set_even_if_dev_no_auth_true() {
        let engine = Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
        let secret = "prod-secret-must-win".to_string();
        let state = Arc::new(HostState::new(engine, Some(secret), true));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let st = state.clone();
        thread::spawn(move || serve_tcp_loop(listener, st));

        let mut client = TcpStream::connect(addr).unwrap();
        let hello = AuthHello {
            ticket: "forged.0.deadbeef".into(),
            client_kind: ClientKind::Viewer,
            vm_id: "vm-prod".into(),
            preferred_gpu: None,
            preferred_codec: None,
            width: None,
            height: None,
            fps: None,
            vram_min_mb: None,
            vram_max_mb: None,
        };
        Frame::json(MsgType::AuthHello, 1, &hello)
            .unwrap()
            .write_to(&mut client)
            .unwrap();
        let ack_frame = Frame::read_from(&mut client).unwrap();
        let ack: AuthAck = serde_json::from_slice(&ack_frame.payload).unwrap();
        assert!(!ack.ok);
        assert!(ack
            .error
            .as_deref()
            .unwrap_or("")
            .contains("authentication failed"));
    }
}
