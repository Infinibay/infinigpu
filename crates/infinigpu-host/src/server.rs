use crate::abr::AbrController;
use crate::cuda_dispatcher::CudaSessionState;
use crate::file_bridge::FileTransferSession;
use crate::frame_arbiter::FramePayload;
#[cfg(unix)]
use crate::helios_present::GpuDirectEncoder;
use crate::helios_present::{
    spawn_helios_present_server, HeliosPresentRegistry, HeliosPresentTelemetry,
};
use crate::nvenc_encoder::{
    generate_test_frame_bgra, EncoderStatsSnapshot, ExternalFrameSlot, FramePixelFormat,
    GlobalEncoderStats, NvencEncoder, ResolvedGpuTarget,
};
use crate::rfb_bridge::{
    probe_rfb_reachable, scale_bgra_nearest_into, BridgeStatus, DisplayBridge, VmBridgeRegistry,
};
use crate::spice_audio::{derive_spice_addr_from_rfb, SpiceAudioRegistry};
use crate::usb_bridge::UsbRedirSession;
use crate::vk_dispatcher::request_context_id;
use crate::vulkan_engine::VulkanEngine;
use infinigpu_proto::cuda_rpc::{CudaRpcReq, CudaRpcResp};
use infinigpu_proto::tls::{
    complete_handshake_and_split, ensure_crypto_provider, split_plain, StreamReader, StreamWriter,
};
use infinigpu_proto::vk_rpc::{VkRpcReq, VkRpcResp};
use infinigpu_proto::{
    decode_file_transfer_chunk, decode_usb_redir_data, is_valid_vm_id, now_us,
    verify_ticket_claims, AudioPacket, AuthAck, AuthHello, BitrateFeedback, ClientKind,
    ClipboardPayload, FileTransferAck, FileTransferCancel, FileTransferEnd, FileTransferStart,
    Frame, GpuRpcRequest, GpuRpcResponse, GpuTelemetryEntry, InputEvent, MonitorInfo,
    MonitorLayoutMsg, MsgType, PingPong, UsbRedirAction, UsbRedirControl, VideoCodec,
    VideoFramePacket, VramReclaimAck, VramReclaimRequest, PRE_AUTH_MAX_PAYLOAD_LEN,
};
use log::{debug, error, info, warn};
use rand::RngCore;
use rustls::{
    Connection as RustlsConnection, ServerConfig as RustlsServerConfig, ServerConnection,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_CONCURRENT_CONNECTIONS: usize = 128;
const PRE_AUTH_READ_TIMEOUT: Duration = Duration::from_secs(5);
const SESSION_TOKEN_TTL: Duration = Duration::from_secs(15 * 60);
const MAX_TRACKED_TOKENS: usize = 10_000;
const MAX_HTTP_HEADERS: usize = 64;
const MAX_HEADER_LINE_LEN: usize = 8192;
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024;
/// Kernel TCP send buffer size for viewer streams (large enough for a few keyframes without
/// introducing multi-megabyte bufferbloat on congested links).
const VIEWER_TCP_SNDBUF_BYTES: i32 = 1024 * 1024;
/// Upper bound on blocking writes for a viewer socket before disconnecting a wedged peer.
const VIEWER_TCP_WRITE_TIMEOUT: Duration = Duration::from_secs(2);
/// Upper bound on waiting for a viewer's `video_thread` to exit during disconnect teardown so
/// `SessionGuard` and `ConnectionGuard` can never leak behind a stalled GPU driver call.
const VIEWER_VIDEO_JOIN_TIMEOUT: Duration = Duration::from_secs(2);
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

fn tune_viewer_stream(reader: &StreamReader, writer: &StreamWriter) {
    let tcp = match reader {
        StreamReader::Plain(s) => s,
        StreamReader::Tls(r) => r.tcp_ref(),
    };
    tune_viewer_tcp_stream(tcp);
    let _ = writer.set_write_timeout(Some(VIEWER_TCP_WRITE_TIMEOUT));
}

fn stream_unsent_bytes(writer: &StreamWriter) -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let mut unsent: libc::c_int = 0;
        let rc = unsafe { libc::ioctl(writer.raw_fd(), libc::TIOCOUTQ, &mut unsent) };
        if rc == 0 && unsent >= 0 {
            Some(unsent as usize)
        } else {
            None
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = writer;
        None
    }
}

/// Loads an optional `rustls::ServerConfig` from `INFINIGPU_TLS_CERT` and `INFINIGPU_TLS_KEY`.
///
/// If neither variable is set and `INFINIGPU_REQUIRE_TLS=true`, returns an error.
/// Otherwise logs a warning once and returns `Ok(None)` (plaintext mode).
pub fn load_tls_config_from_env() -> io::Result<Option<Arc<RustlsServerConfig>>> {
    let cert_path = std::env::var("INFINIGPU_TLS_CERT")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let key_path = std::env::var("INFINIGPU_TLS_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let require_tls = std::env::var("INFINIGPU_REQUIRE_TLS")
        .ok()
        .is_some_and(|v| {
            let t = v.trim();
            t.eq_ignore_ascii_case("true") || t == "1"
        });

    match (cert_path, key_path) {
        (Some(cert_path), Some(key_path)) => {
            ensure_crypto_provider();
            let cert_file = File::open(&cert_path).map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!("failed to open INFINIGPU_TLS_CERT ({cert_path}): {e}"),
                )
            })?;
            let certs: Vec<_> = rustls_pemfile::certs(&mut BufReader::new(cert_file))
                .collect::<Result<_, _>>()
                .map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("failed to parse TLS certificates from {cert_path}: {e}"),
                    )
                })?;
            if certs.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("no TLS certificates found in {cert_path}"),
                ));
            }

            let key_file = File::open(&key_path).map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!("failed to open INFINIGPU_TLS_KEY ({key_path}): {e}"),
                )
            })?;
            let key = rustls_pemfile::private_key(&mut BufReader::new(key_file))
                .map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("failed to parse TLS private key from {key_path}: {e}"),
                    )
                })?
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("no TLS private key found in {key_path}"),
                    )
                })?;

            #[allow(deprecated)]
            let provider = Arc::new(rustls::crypto::ring::default_provider());
            let cfg = RustlsServerConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid TLS protocol versions: {e}"),
                    )
                })?
                .with_no_client_auth()
                .with_single_cert(certs, key)
                .map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid TLS certificate/key configuration: {e}"),
                    )
                })?;
            info!("InfiniGPU TLS enabled (cert={})", cert_path);
            Ok(Some(Arc::new(cfg)))
        }
        (Some(_), None) | (None, Some(_)) => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "both INFINIGPU_TLS_CERT and INFINIGPU_TLS_KEY must be set to enable TLS",
        )),
        (None, None) => {
            if require_tls {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "INFINIGPU_REQUIRE_TLS is enabled, but INFINIGPU_TLS_CERT and INFINIGPU_TLS_KEY are not set",
                ));
            }
            warn!("TLS disabled: set INFINIGPU_TLS_CERT and INFINIGPU_TLS_KEY for production");
            Ok(None)
        }
    }
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub http_bind_addr: String,
    pub internal_bind_addr: Option<String>,
    pub helios_present_sock: Option<std::path::PathBuf>,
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
    pub helios_present: HeliosPresentTelemetry,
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
    pub helios_present: Arc<HeliosPresentRegistry>,
    pub bridges: VmBridgeRegistry,
    pub audio_bridges: SpiceAudioRegistry,
    pub thumbnail_cache: crate::thumbnail::ThumbnailCache,
    pub secret: Option<String>,
    pub dev_no_auth: bool,
    pub tls_config: Option<Arc<RustlsServerConfig>>,
    /// Optional `ivshmem-plain` shared memory region loaded from `INFINIGPU_IVSHMEM_PATH`.
    pub ivshmem: Option<Arc<IvshmemRegion>>,
    /// Set when a dedicated guest-only listener (`INFINIGPU_INTERNAL_BIND` or `AF_VSOCK`) is active,
    /// causing the public viewer listener to reject `GuestIcd`/`GuestAgent` connections.
    pub dedicated_guest_listener: AtomicBool,
    sessions: Mutex<HashMap<String, SessionRecord>>,
    vm_frame_slots: Mutex<HashMap<String, ExternalFrameSlot>>,
    vm_vram_policies: Mutex<HashMap<String, (u64, u64)>>,
    consumed_jtis: Mutex<HashMap<String, Instant>>,
    session_tokens: Mutex<HashMap<String, (String, Instant)>>,
    next_session_id: AtomicU64,
    active_connections: AtomicUsize,
}

impl HostState {
    pub fn new(engine: Arc<VulkanEngine>, secret: Option<String>, dev_no_auth: bool) -> Self {
        Self {
            engine,
            encoder_stats: Arc::new(GlobalEncoderStats::default()),
            helios_present: Arc::new(HeliosPresentRegistry::new()),
            bridges: VmBridgeRegistry::new(),
            audio_bridges: SpiceAudioRegistry::new(),
            thumbnail_cache: crate::thumbnail::ThumbnailCache::from_env(),
            secret,
            dev_no_auth,
            tls_config: None,
            ivshmem: load_ivshmem_from_env().unwrap_or_else(|e| {
                warn!("Failed to map INFINIGPU_IVSHMEM_PATH: {e}");
                None
            }),
            dedicated_guest_listener: AtomicBool::new(false),
            sessions: Mutex::new(HashMap::new()),
            vm_frame_slots: Mutex::new(HashMap::new()),
            vm_vram_policies: Mutex::new(HashMap::new()),
            consumed_jtis: Mutex::new(HashMap::new()),
            session_tokens: Mutex::new(HashMap::new()),
            next_session_id: AtomicU64::new(1),
            active_connections: AtomicUsize::new(0),
        }
    }

    pub fn with_tls_config(mut self, tls_config: Option<Arc<RustlsServerConfig>>) -> Self {
        self.tls_config = tls_config;
        self
    }

    fn consume_session_token(&self, token: &str, vm_id: &str) -> bool {
        let now = Instant::now();
        let Ok(mut map) = self.session_tokens.lock() else {
            return false;
        };
        map.retain(|_, (_, exp)| *exp > now);
        let matches = map
            .get(token)
            .is_some_and(|(tok_vm, exp)| tok_vm == vm_id && *exp > now);
        if matches {
            map.remove(token);
        }
        matches
    }

    fn issue_session_token(&self, vm_id: &str) -> String {
        use std::fmt::Write as _;
        let mut bytes = [0u8; 32];
        rand::rngs::OsRng.fill_bytes(&mut bytes);
        let mut tok = String::with_capacity(64);
        for b in bytes {
            let _ = write!(&mut tok, "{b:02x}");
        }
        let now = Instant::now();
        if let Ok(mut map) = self.session_tokens.lock() {
            map.retain(|_, (_, exp)| *exp > now);
            while map.len() >= MAX_TRACKED_TOKENS {
                let Some(oldest) = map
                    .iter()
                    .min_by_key(|(_, (_, exp))| *exp)
                    .map(|(k, _)| k.clone())
                else {
                    break;
                };
                map.remove(&oldest);
            }
            map.insert(tok.clone(), (vm_id.to_string(), now + SESSION_TOKEN_TTL));
        }
        tok
    }

    fn check_and_consume_jti(&self, jti: &str, exp_s: u64) -> bool {
        let now = Instant::now();
        let Ok(mut map) = self.consumed_jtis.lock() else {
            return false;
        };
        map.retain(|_, exp| *exp > now);
        if map.contains_key(jti) {
            return false;
        }
        while map.len() >= MAX_TRACKED_TOKENS {
            let Some(oldest) = map
                .iter()
                .min_by_key(|(_, exp)| **exp)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            map.remove(&oldest);
        }
        let now_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let ttl_s = exp_s.saturating_sub(now_s).max(60);
        map.insert(jti.to_string(), now + Duration::from_secs(ttl_s));
        true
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

    pub fn vm_frame_slot(&self, vm_id: &str) -> ExternalFrameSlot {
        let mut map = self
            .vm_frame_slots
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        map.entry(vm_id.to_string()).or_default().clone()
    }

    /// Returns `true` if at least one `ClientKind::Viewer` session is currently attached to `vm_id`.
    /// Used by HPRS to short-circuit to pure GPU-only timeline pass-through when 0 viewers exist.
    pub fn has_active_viewer(&self, vm_id: &str) -> bool {
        self.sessions.lock().ok().is_some_and(|map| {
            map.values()
                .any(|s| s.vm_id == vm_id && s.client_kind == ClientKind::Viewer)
        })
    }

    /// Returns `(target_refresh_mhz, client_vrr_enabled)` for the active viewer of `vm_id`,
    /// defaulting to 60 Hz (`60_000` mHz) when no viewer is connected.
    pub fn viewer_target_refresh_mhz(&self, vm_id: &str) -> (u32, bool) {
        let fps = self
            .sessions
            .lock()
            .ok()
            .and_then(|map| {
                map.values()
                    .find(|s| s.vm_id == vm_id && s.client_kind == ClientKind::Viewer)
                    .map(|s| s.fps)
            })
            .unwrap_or(60);
        ((fps.max(1) as u32).saturating_mul(1_000), false)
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
                if rfb_addr.starts_with("dbus:") || rfb_addr.starts_with("hyperion:") {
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
        self.thumbnail_cache.invalidate_vm(vm_id);
        let was_attached = self.bridges.detach(vm_id);
        let has_active_sessions = self
            .sessions
            .lock()
            .ok()
            .is_some_and(|m| m.values().any(|s| s.vm_id == vm_id));
        if let Ok(mut slots) = self.vm_frame_slots.lock() {
            if let Some(slot) = slots.get(vm_id) {
                slot.clear();
            }
            if !has_active_sessions {
                slots.remove(vm_id);
            }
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
            helios_present: self.helios_present.telemetry(),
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

    info!(
        "InfiniGPU binary TCP server listening on {}",
        config.bind_addr
    );
    info!(
        "InfiniGPU HTTP telemetry/health server listening on {}",
        config.http_bind_addr
    );

    let http_state = state.clone();
    thread::spawn(move || {
        serve_http_loop(http_listener, http_state);
    });

    if let Some(ref internal_addr) = config.internal_bind_addr {
        let internal_listener = TcpListener::bind(internal_addr)?;
        state
            .dedicated_guest_listener
            .store(true, Ordering::Release);
        info!(
            "InfiniGPU internal guest-only plaintext TCP server listening on {}",
            internal_addr
        );
        let internal_state = state.clone();
        thread::spawn(move || {
            serve_tcp_loop_with_mode(internal_listener, internal_state, true);
        });
    } else if state.tls_config.is_some() {
        warn!(
            "TLS is enabled on the primary listener and INFINIGPU_INTERNAL_BIND is unset; guest infinigpu-vk-icd connections require INFINIGPU_INTERNAL_BIND until guest ICD supports TLS"
        );
    }

    #[cfg(target_os = "linux")]
    if let Ok(port_str) = std::env::var("INFINIGPU_VSOCK_PORT") {
        if let Ok(port) = port_str.trim().parse::<u32>() {
            if port > 0 {
                let vsock_state = state.clone();
                match vsock::spawn_vsock_listener(port, vsock_state) {
                    Ok(()) => {
                        state
                            .dedicated_guest_listener
                            .store(true, Ordering::Release);
                        info!(
                            "InfiniGPU guest-only AF_VSOCK server listening on VMADDR_CID_ANY:{}",
                            port
                        );
                    }
                    Err(e) => warn!("Failed to start AF_VSOCK listener on port {}: {}", port, e),
                }
            }
        }
    }

    let _helios_present_guard = if let Some(ref sock_path) = config.helios_present_sock {
        match spawn_helios_present_server(sock_path.clone(), Arc::clone(&state)) {
            Ok(srv) => Some(srv),
            Err(e) => {
                warn!(
                    "Failed to start Helios zero-copy present HPRS server on {}: {}",
                    sock_path.display(),
                    e
                );
                None
            }
        }
    } else {
        None
    };

    serve_tcp_loop(tcp_listener, state);
    Ok(())
}

pub fn serve_tcp_loop(listener: TcpListener, state: Arc<HostState>) {
    serve_tcp_loop_with_mode(listener, state, false);
}

fn serve_tcp_loop_with_mode(
    listener: TcpListener,
    state: Arc<HostState>,
    internal_guest_only: bool,
) {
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
                    if let Err(e) = handle_tcp_client(stream, st, internal_guest_only) {
                        debug!("TCP client closed: {}", e);
                    }
                });
            }
            Err(e) => {
                error!("TCP accept error: {}", e);
                thread::sleep(Duration::from_millis(50));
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
                thread::sleep(Duration::from_millis(50));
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

fn parse_vm_thumbnail_route(path: &str) -> Option<&str> {
    let clean = path.split('?').next().unwrap_or(path);
    let inner = clean.strip_prefix("/vm/")?.strip_suffix("/thumbnail")?;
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

fn is_loopback_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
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
    // Allow host/sidecar loopback (`127.0.0.1` / `::1`) OR valid `X-InfiniGPU-Secret`.
    // NEVER bypass auth for arbitrary RFC1918 private IPs (`10/8`, `172.16/12`, `192.168/16`).
    if peer_ip.is_some_and(is_loopback_ip) {
        return true;
    }
    if let (Some(expected), Some(actual)) = (state.secret.as_deref(), provided_secret) {
        return !expected.is_empty() && constant_time_eq(expected.as_bytes(), actual.as_bytes());
    }
    false
}

/// Validates an RFB or QEMU D-Bus target address to prevent SSRF and D-Bus address injection.
fn validate_rfb_addr(addr: &str) -> Result<String, &'static str> {
    let trimmed = addr.trim();
    if trimmed.is_empty() {
        return Err("rfb_addr must not be empty");
    }

    // Allow local QEMU D-Bus display sockets strictly as a single safe filename under
    // /tmp/infinigpu-dbus/ or /run/infinigpu-dbus/, with no D-Bus delimiters (';', ',') or symlinks.
    if let Some(sock) = trimmed.strip_prefix("dbus:") {
        let (dir_prefix, filename) = if let Some(rest) = sock.strip_prefix("/tmp/infinigpu-dbus/") {
            ("/tmp/infinigpu-dbus", rest)
        } else if let Some(rest) = sock.strip_prefix("/run/infinigpu-dbus/") {
            ("/run/infinigpu-dbus", rest)
        } else {
            return Err(
                "dbus socket path must be under /tmp/infinigpu-dbus/ or /run/infinigpu-dbus/",
            );
        };
        if filename.is_empty()
            || filename.len() > 128
            || filename.starts_with('.')
            || filename.contains("..")
            || !filename
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err("dbus socket filename contains disallowed characters");
        }
        if let Ok(meta) = std::fs::symlink_metadata(dir_prefix) {
            if meta.file_type().is_symlink() {
                return Err("dbus socket directory must not be a symbolic link");
            }
        }
        if let Ok(meta) = std::fs::symlink_metadata(sock) {
            if meta.file_type().is_symlink() {
                return Err("dbus socket path must not be a symbolic link");
            }
        }
        return Ok(trimmed.to_string());
    }

    // Allow local HyperionCtl Unix sockets strictly under /run/hyperion/, /tmp/, or
    // /var/lib/infinibay/ (matching core's qmpSocketDir), with no traversal or symlinks.
    if let Some(sock) = trimmed.strip_prefix("hyperion:") {
        crate::hyperion_bridge::validate_hyperion_ctl_path(sock)?;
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

fn write_http_binary_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    extra_headers: &[(&str, String)],
    body: &[u8],
) {
    let mut head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    head.push_str("Connection: close\r\n\r\n");
    let _ = stream.write_all(head.as_bytes());
    if !body.is_empty() {
        let _ = stream.write_all(body);
    }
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
    let mut if_none_match: Option<String> = None;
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
                    } else if k.eq_ignore_ascii_case("if-none-match") {
                        if_none_match = Some(v.trim().to_string());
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

    // Binary image thumbnail endpoint: `GET` or `POST /vm/:id/thumbnail`
    if matches!(method, "GET" | "POST") {
        if let Some(vm_id) = parse_vm_thumbnail_route(path) {
            if !is_control_plane_authorized(peer_ip, provided_secret.as_deref(), &state) {
                write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    r#"{"error":"control plane access denied"}"#,
                );
                return;
            }
            let thumb_req: crate::thumbnail::ThumbnailRequest = if req_body.is_empty() {
                Default::default()
            } else {
                match serde_json::from_slice(&req_body) {
                    Ok(r) => r,
                    Err(e) => {
                        write_http_response(
                            &mut stream,
                            "400 Bad Request",
                            &serde_json::json!({ "error": format!("invalid JSON body: {e}") })
                                .to_string(),
                        );
                        return;
                    }
                }
            };
            let existing_slot = state
                .vm_frame_slots
                .lock()
                .ok()
                .and_then(|map| map.get(vm_id).cloned());
            match crate::thumbnail::capture_or_cached_thumbnail(
                vm_id,
                existing_slot.as_ref(),
                &state.thumbnail_cache,
                &thumb_req,
            ) {
                Ok(thumb) => {
                    let headers = vec![
                        ("ETag", thumb.etag.clone()),
                        ("X-Infinibay-Frame-Seq", thumb.frame_seq.to_string()),
                        (
                            "X-Infinibay-Privacy-Applied",
                            thumb.privacy_applied.as_header_value().to_string(),
                        ),
                        ("X-Infinibay-Captured-At", thumb.captured_at_ms.to_string()),
                        (
                            "X-Infinibay-Cache",
                            if thumb.cache_hit { "hit" } else { "miss" }.to_string(),
                        ),
                        ("X-Infinibay-Thumb-Width", thumb.width.to_string()),
                        ("X-Infinibay-Thumb-Height", thumb.height.to_string()),
                    ];
                    if if_none_match.as_deref() == Some(thumb.etag.as_str()) {
                        write_http_binary_response(
                            &mut stream,
                            "304 Not Modified",
                            thumb.format.content_type(),
                            &headers,
                            &[],
                        );
                    } else {
                        write_http_binary_response(
                            &mut stream,
                            "200 OK",
                            thumb.format.content_type(),
                            &headers,
                            &thumb.bytes,
                        );
                    }
                }
                Err(msg) => {
                    write_http_response(
                        &mut stream,
                        "404 Not Found",
                        &serde_json::json!({ "error": msg }).to_string(),
                    );
                }
            }
            return;
        }
    }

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
            (
                "200 OK",
                serde_json::to_string(&resp).unwrap_or_else(|_| "{}".into()),
            )
        }
        ("GET", "/telemetry") => {
            if !is_control_plane_authorized(peer_ip, provided_secret.as_deref(), &state) {
                (
                    "403 Forbidden",
                    r#"{"error":"control plane access denied"}"#.to_string(),
                )
            } else {
                let resp = state.telemetry_snapshot();
                (
                    "200 OK",
                    serde_json::to_string(&resp).unwrap_or_else(|_| "{}".into()),
                )
            }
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

fn send_auth_error<W: Write>(stream: &mut W, seq: u32, msg: &str) {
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
        session_token: None,
    };
    if let Ok(f) = Frame::json(MsgType::AuthAck, seq, &ack) {
        let _ = f.write_to(stream);
    }
}

fn handle_tcp_client(
    stream: TcpStream,
    state: Arc<HostState>,
    internal_guest_only: bool,
) -> Result<(), String> {
    stream.set_nodelay(true).map_err(|e| e.to_string())?;
    // Enforce pre-auth timeouts to prevent slowloris / stalled TLS handshakes.
    stream
        .set_read_timeout(Some(PRE_AUTH_READ_TIMEOUT))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(PRE_AUTH_READ_TIMEOUT))
        .map_err(|e| e.to_string())?;
    let peer = stream
        .peer_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| "unknown".into());

    let (mut reader, mut writer) = if internal_guest_only {
        split_plain(stream).map_err(|e| e.to_string())?
    } else if let Some(ref tls_cfg) = state.tls_config {
        let conn = ServerConnection::new(Arc::clone(tls_cfg))
            .map_err(|e| format!("TLS server connection init: {e}"))?;
        let (tls_r, tls_w, proto_ver) =
            complete_handshake_and_split(stream, RustlsConnection::Server(conn))
                .map_err(|e| format!("TLS handshake failed ({peer}): {e}"))?;
        debug!(
            "TLS handshake completed for peer={} ({:?})",
            peer, proto_ver
        );
        (StreamReader::Tls(tls_r), StreamWriter::Tls(tls_w))
    } else {
        split_plain(stream).map_err(|e| e.to_string())?
    };

    // 1. Read AuthHello (strictly bounded before authentication)
    let first = Frame::read_from_limited(&mut reader, PRE_AUTH_MAX_PAYLOAD_LEN)
        .map_err(|e| format!("read AuthHello: {e}"))?;
    if first.msg_type != MsgType::AuthHello {
        return Err(format!("expected AuthHello, got {:?}", first.msg_type));
    }
    let hello: AuthHello =
        serde_json::from_slice(&first.payload).map_err(|e| format!("parse AuthHello: {e}"))?;

    if !is_valid_vm_id(&hello.vm_id) {
        send_auth_error(&mut writer, first.seq, "invalid vm_id");
        return Err("invalid vm_id".into());
    }

    if internal_guest_only && hello.client_kind == ClientKind::Viewer {
        send_auth_error(
            &mut writer,
            first.seq,
            "internal listener accepts guest clients only",
        );
        return Err("internal listener accepts guest clients only".into());
    }

    if !internal_guest_only
        && hello.client_kind != ClientKind::Viewer
        && state.dedicated_guest_listener.load(Ordering::Acquire)
    {
        send_auth_error(
            &mut writer,
            first.seq,
            "guest clients must connect via dedicated internal/vsock listener",
        );
        return Err("guest clients rejected on public viewer listener".into());
    }

    // 2. Reconnect token OR fail-closed HMAC ticket verification + vm_id binding + single-use jti.
    // Whenever a non-empty secret is configured, HMAC verification is ALWAYS enforced
    // even if dev_no_auth was set, preventing accidental auth bypass in production.
    let reconnected_with_token = if hello.client_kind == ClientKind::Viewer {
        hello
            .session_token
            .as_deref()
            .filter(|t| !t.is_empty())
            .is_some_and(|t| state.consume_session_token(t, &hello.vm_id))
    } else {
        false
    };

    let has_secret = state.secret.as_deref().is_some_and(|s| !s.is_empty());
    if !reconnected_with_token && (has_secret || !state.dev_no_auth) {
        let secret = match state.secret.as_deref() {
            Some(s) if !s.is_empty() => s,
            _ => {
                send_auth_error(
                    &mut writer,
                    first.seq,
                    "server misconfigured: missing authentication secret",
                );
                return Err("authentication secret not configured".into());
            }
        };
        match verify_ticket_claims(secret, &hello.ticket) {
            None => {
                send_auth_error(
                    &mut writer,
                    first.seq,
                    "authentication failed: invalid or expired ticket",
                );
                return Err("authentication failed".into());
            }
            Some(claims) if claims.vm_id != hello.vm_id => {
                send_auth_error(&mut writer, first.seq, "ticket vm_id mismatch");
                return Err("ticket vm_id mismatch".into());
            }
            Some(claims) if !claims.scope.allows(hello.client_kind) => {
                send_auth_error(
                    &mut writer,
                    first.seq,
                    "ticket scope does not permit requested client kind",
                );
                return Err("ticket scope mismatch".into());
            }
            Some(claims) => {
                if let Some(ref jti) = claims.jti {
                    if !state.check_and_consume_jti(jti, claims.exp_s) {
                        send_auth_error(&mut writer, first.seq, "ticket already used");
                        return Err("ticket already used".into());
                    }
                }
            }
        }
    }

    // Clear pre-auth timeouts once authentication succeeds.
    reader.set_read_timeout(None).map_err(|e| e.to_string())?;
    writer.set_write_timeout(None).map_err(|e| e.to_string())?;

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
    let alloc =
        match state
            .engine
            .acquire_session_gpu(hello.preferred_gpu, req_vram_min, req_vram_max)
        {
            Ok(a) => a,
            Err(e) => {
                send_auth_error(&mut writer, first.seq, &e.to_string());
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

    let issued_session_token = if hello.client_kind == ClientKind::Viewer {
        Some(state.issue_session_token(&hello.vm_id))
    } else {
        None
    };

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
        session_token: issued_session_token,
    };
    let ack_frame = Frame::json(MsgType::AuthAck, first.seq, &ack).map_err(|e| e.to_string())?;
    ack_frame.write_to(&mut writer).map_err(|e| e.to_string())?;

    match hello.client_kind {
        ClientKind::Viewer => handle_viewer_session(
            reader,
            writer,
            state,
            session_id,
            hello.vm_id,
            alloc.lease_id,
            gpu_info.gpu_index,
            codec,
            width,
            height,
            fps,
        ),
        ClientKind::GuestIcd | ClientKind::GuestAgent => handle_guest_session(
            reader,
            writer,
            state,
            hello.vm_id,
            alloc.lease_id,
            gpu_info.gpu_index,
            alloc.vram_current_mb,
            codec,
            fps,
        ),
    }
}

struct ThreadDoneSignal {
    state: Mutex<bool>,
    cv: Condvar,
}

impl ThreadDoneSignal {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(false),
            cv: Condvar::new(),
        })
    }

    fn mark_done(&self) {
        if let Ok(mut done) = self.state.lock() {
            *done = true;
            self.cv.notify_all();
        }
    }

    fn wait_timeout(&self, timeout: Duration) -> bool {
        let Ok(mut done) = self.state.lock() else {
            return true;
        };
        if *done {
            return true;
        }
        let deadline = Instant::now() + timeout;
        while !*done {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return false;
            }
            match self.cv.wait_timeout(done, rem) {
                Ok((g, res)) => {
                    done = g;
                    if res.timed_out() {
                        return *done;
                    }
                }
                Err(_) => return true,
            }
        }
        true
    }
}

struct ThreadDoneGuard(Arc<ThreadDoneSignal>);

impl Drop for ThreadDoneGuard {
    fn drop(&mut self) {
        self.0.mark_done();
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_viewer_session(
    mut reader_stream: StreamReader,
    writer_stream: StreamWriter,
    state: Arc<HostState>,
    session_id: String,
    vm_id: String,
    lease_id: u64,
    gpu_index: u32,
    codec: VideoCodec,
    init_width: u16,
    init_height: u16,
    fps: u16,
) -> Result<(), String> {
    tune_viewer_stream(&reader_stream, &writer_stream);
    let writer = Arc::new(Mutex::new(writer_stream));
    let stop = Arc::new(AtomicBool::new(false));
    let resize_req: Arc<Mutex<Option<(u16, u16)>>> = Arc::new(Mutex::new(None));
    let session_stream_size = Arc::new(AtomicU32::new(
        ((init_width as u32) << 16) | (init_height as u32),
    ));
    let video_seq = Arc::new(AtomicU32::new(1));

    let slot = state.vm_frame_slot(&vm_id);

    // Opt-in dev auto-attach ONLY when `--dev-no-auth` is active AND `INFINIGPU_DEFAULT_RFB_ADDR`
    // is explicitly configured (never silently attach 127.0.0.1:6000 in production).
    if state.dev_no_auth && state.bridges.get(&vm_id).is_none() {
        if let Ok(raw_default_rfb) = std::env::var("INFINIGPU_DEFAULT_RFB_ADDR") {
            let default_rfb = raw_default_rfb.trim();
            if !default_rfb.is_empty()
                && validate_rfb_addr(default_rfb).is_ok()
                && probe_rfb_reachable(default_rfb, Duration::from_millis(100))
            {
                info!(
                    "Auto-attaching explicit INFINIGPU_DEFAULT_RFB_ADDR bridge for vm={} -> {}",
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
    }

    let stream_writer = writer.clone();
    let stream_stop = stop.clone();
    let stream_resize = resize_req.clone();
    let stream_stats = state.encoder_stats.clone();
    let stream_seq = video_seq.clone();
    let abr = Arc::new(Mutex::new(AbrController::new(init_width, init_height)));
    let target_bitrate_kbps = Arc::new(AtomicU32::new(AbrController::initial_bitrate_kbps(
        init_width,
        init_height,
    )));
    let stream_abr = abr.clone();
    let stream_target_bitrate = target_bitrate_kbps.clone();
    let force_idr_requested = Arc::new(AtomicBool::new(false));
    let stream_force_idr = force_idr_requested.clone();
    let resolved_gpu_target = state.engine.get_gpu_info(gpu_index).map(|info| ResolvedGpuTarget {
        render_node: info.render_node,
        vendor_id: info.vendor_id,
        pci_bus: info.pci_bus,
    });
    let stream_gpu_target = resolved_gpu_target.clone();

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
        let mut last_guest_rich_clip_gen: u64 = 0;
        let mut last_monitors: Vec<MonitorInfo> = Vec::new();
        while !audio_stop.load(Ordering::Relaxed) {
            if let Some(bridge) = cursor_state.bridges.get(&cursor_vm_id) {
                let monitors = bridge.monitor_layout();
                if !monitors.is_empty() && monitors != last_monitors {
                    last_monitors = monitors.clone();
                    let seq = audio_seq.fetch_add(1, Ordering::Relaxed);
                    if let Ok(frame) =
                        Frame::json(MsgType::MonitorLayout, seq, &MonitorLayoutMsg { monitors })
                    {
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
            if let Some((gen, item)) =
                clipboard_hub.snapshot_guest_rich_if_newer(last_guest_rich_clip_gen)
            {
                last_guest_rich_clip_gen = gen;
                let clip_pkt = ClipboardPayload {
                    mime: item.mime,
                    data: item.data,
                };
                if let Ok(encoded) = clip_pkt.encode() {
                    let seq = audio_seq.fetch_add(1, Ordering::Relaxed);
                    let frame = Frame::new(MsgType::ClipboardData, seq, encoded);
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
    let video_stream_size = session_stream_size.clone();
    let video_done = ThreadDoneSignal::new();
    let video_done_worker = Arc::clone(&video_done);
    let video_thread = thread::spawn(move || {
        let _done_guard = ThreadDoneGuard(video_done_worker);
        let mut cur_w = init_width;
        let mut cur_h = init_height;
        let mut encoder: Option<NvencEncoder> = match NvencEncoder::new_with_target(
            gpu_index,
            stream_gpu_target.clone(),
            cur_w,
            cur_h,
            fps,
            codec,
            Some(stream_stats.clone()),
        ) {
            Ok(enc) => Some(enc),
            Err(e) => {
                error!("Failed to initialize encoder for viewer: {}", e);
                stream_stop.store(true, Ordering::Relaxed);
                if let Ok(w) = stream_writer.lock() {
                    w.shutdown();
                }
                return;
            }
        };

        // Wait for genuinely new frames (wakes immediately via condvar on every VM frame),
        // pacing output to `min_frame_interval = 1s / fps` so bursts coalesce cleanly and
        // falling back to a low-rate 250ms keepalive when idle.
        let keepalive_interval = Duration::from_millis(250);
        let min_frame_interval = Duration::from_secs_f64(1.0 / (fps.max(1) as f64));
        let mut last_sent_at: Option<Instant> = None;
        let mut last_gen: u64 = 0;
        let mut last_force_idr_epoch: u64 = video_slot.force_idr_epoch();
        let mut frame_idx: u64 = 0;
        let mut encoded_buf: Vec<u8> = Vec::with_capacity(256 * 1024);
        let mut scale_buf: Vec<u8> = Vec::new();
        let mut force_next_idr = false;
        let mut last_applied_kbps: u32 = 0;
        #[cfg(unix)]
        let mut gpu_direct_enc: Option<GpuDirectEncoder> = None;
        #[cfg(unix)]
        let mut last_gpu_direct_kbps: u32 = 0;
        let mut last_was_gpu_direct = false;

        while !stream_stop.load(Ordering::Relaxed) {
            // Pace consecutive frames to the negotiated FPS so newer slot frames coalesce.
            if let Some(prev_at) = last_sent_at {
                let elapsed = prev_at.elapsed();
                if elapsed < min_frame_interval {
                    thread::sleep((min_frame_interval - elapsed).min(Duration::from_millis(8)));
                    if stream_stop.load(Ordering::Relaxed) {
                        break;
                    }
                }
            }

            let wait_timeout = if frame_idx == 0 {
                Duration::from_millis(16)
            } else {
                keepalive_interval
            };
            let mut payload_opt = video_slot.wait_for_payload(last_gen, wait_timeout);
            if stream_stop.load(Ordering::Relaxed) {
                break;
            }

            let idr_epoch = video_slot.force_idr_epoch();
            if idr_epoch != last_force_idr_epoch {
                last_force_idr_epoch = idr_epoch;
                force_next_idr = true;
            }
            if stream_force_idr.swap(false, Ordering::AcqRel) {
                force_next_idr = true;
            }

            // Check if client requested a resize; drop old encoders BEFORE allocating the new one.
            let mut resized_this_tick = false;
            if let Ok(mut req) = stream_resize.lock() {
                if let Some((nw, nh)) = req.take() {
                    let nw = nw.clamp(640, 3840) & !1;
                    let nh = nh.clamp(480, 2160) & !1;
                    if nw != cur_w || nh != cur_h {
                        // Release any dequeued GpuFrameHandle timeline BEFORE destroying
                        // `gpu_direct_enc` (`nvEncDestroyEncoder`/`cuMemFree`/`cuStreamDestroy`
                        // sync `gpu.ctx`), otherwise a superseded frame waiting on `gpu.stream`
                        // deadlocks against the unsignaled handle on this thread's stack.
                        #[cfg(unix)]
                        if let Some((_, FramePayload::GpuDirect(ref handle))) = payload_opt {
                            handle.release_gpu_timeline();
                        }
                        payload_opt = None;
                        drop(encoder.take());
                        #[cfg(unix)]
                        {
                            drop(gpu_direct_enc.take());
                            last_gpu_direct_kbps = 0;
                        }
                        match NvencEncoder::new_with_target(
                            gpu_index,
                            stream_gpu_target.clone(),
                            nw,
                            nh,
                            fps,
                            codec,
                            Some(stream_stats.clone()),
                        ) {
                            Ok(new_enc) => {
                                encoder = Some(new_enc);
                                cur_w = nw;
                                cur_h = nh;
                                video_stream_size.store(
                                    ((cur_w as u32) << 16) | (cur_h as u32),
                                    Ordering::Relaxed,
                                );
                                force_next_idr = false;
                                last_applied_kbps = 0;
                                resized_this_tick = true;
                                if let Ok(mut ctrl) = stream_abr.lock() {
                                    ctrl.on_resize(nw, nh);
                                    stream_target_bitrate
                                        .store(ctrl.target_kbps(), Ordering::Relaxed);
                                }
                            }
                            Err(e) => {
                                warn!(
                                    "Resize encoder init ({nw}x{nh}) failed: {e}; restoring {cur_w}x{cur_h}"
                                );
                                match NvencEncoder::new_with_target(
                                    gpu_index,
                                    stream_gpu_target.clone(),
                                    cur_w,
                                    cur_h,
                                    fps,
                                    codec,
                                    Some(stream_stats.clone()),
                                ) {
                                    Ok(restored) => {
                                        encoder = Some(restored);
                                        last_applied_kbps = 0;
                                        resized_this_tick = true;
                                    }
                                    Err(e2) => {
                                        error!("Failed to restore viewer encoder: {e2}");
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let Some(ref mut enc_ref) = encoder else {
                break;
            };

            let desired_kbps = stream_target_bitrate.load(Ordering::Relaxed);
            if AbrController::should_reconfigure(last_applied_kbps, desired_kbps) {
                enc_ref.set_target_bitrate_kbps(desired_kbps);
                last_applied_kbps = desired_kbps;
            }

            let encoded_res = match payload_opt {
                #[cfg(unix)]
                Some((gen, FramePayload::GpuDirect(handle))) => {
                    if !last_was_gpu_direct {
                        force_next_idr = true;
                        last_was_gpu_direct = true;
                    }
                    let is_static_keepalive =
                        gen == last_gen && frame_idx > 0 && !resized_this_tick;
                    last_gen = gen;
                    let needs_init = !gpu_direct_enc
                        .as_ref()
                        .is_some_and(|e| e.matches_handle(&handle, cur_w, cur_h, fps, codec));
                    if needs_init {
                        // Release this frame's timeline BEFORE creating/destroying NVENC on
                        // `gpu.ctx` so a superseded frame queued on `gpu.stream` cannot deadlock
                        // against NVENC/CUDA context synchronization during initialization.
                        handle.release_gpu_timeline();
                        drop(gpu_direct_enc.take());
                        match GpuDirectEncoder::new_for_handle(
                            &handle,
                            cur_w,
                            cur_h,
                            fps,
                            codec,
                            desired_kbps,
                            Some(stream_stats.clone()),
                        ) {
                            Ok(enc) => {
                                gpu_direct_enc = Some(enc);
                                last_gpu_direct_kbps = desired_kbps;
                                force_next_idr = true;
                            }
                            Err(e) => {
                                warn!(
                                    "GpuDirectEncoder init failed (gpu={}): {e}",
                                    handle.gpu_index
                                );
                            }
                        }
                        continue;
                    }
                    if let Some(ref mut direct) = gpu_direct_enc {
                        if !is_static_keepalive && direct.needs_array_cache_maintenance(&handle) {
                            handle.release_gpu_timeline();
                            direct.maintain_array_cache_for_handle(&handle);
                            continue;
                        }
                        if AbrController::should_reconfigure(last_gpu_direct_kbps, desired_kbps) {
                            direct.set_target_bitrate_kbps(desired_kbps);
                            last_gpu_direct_kbps = desired_kbps;
                        }
                        let res = direct.encode_gpu_frame_into(
                            &handle,
                            force_next_idr,
                            is_static_keepalive,
                            &stream_stop,
                            &mut encoded_buf,
                        );
                        match res {
                            Ok(meta) => Ok(meta),
                            Err(e) => {
                                if stream_stop.load(Ordering::Acquire) {
                                    handle.release_gpu_timeline();
                                    drop(gpu_direct_enc.take());
                                    break;
                                }
                                warn!(
                                    "GpuDirectEncoder frame error (surface={:?}, aborted={}): {}",
                                    handle.surface_key,
                                    handle.is_aborted(),
                                    e
                                );
                                handle.release_gpu_timeline();
                                // Only demote HPRS override back to desktop when the surface was
                                // actually aborted/unregistered (never on a single slow frame or
                                // transient encoder recreate).
                                if handle.is_aborted() {
                                    video_slot.release_hprs_override(Some(handle.surface_key));
                                    last_was_gpu_direct = false;
                                }
                                drop(gpu_direct_enc.take());
                                last_gpu_direct_kbps = 0;
                                force_next_idr = true;
                                last_sent_at = Some(Instant::now());
                                continue;
                            }
                        }
                    } else {
                        handle.release_gpu_timeline();
                        last_sent_at = Some(Instant::now());
                        continue;
                    }
                }
                Some((
                    gen,
                    FramePayload::CpuRgbx {
                        width: ew,
                        height: eh,
                        format: fmt,
                        data,
                    },
                )) => {
                    if last_was_gpu_direct {
                        force_next_idr = true;
                        last_was_gpu_direct = false;
                        #[cfg(unix)]
                        if let Some(ref mut direct) = gpu_direct_enc {
                            direct.prune_stale_array_cache(None);
                        }
                    }
                    let is_static_keepalive =
                        gen == last_gen && frame_idx > 0 && !resized_this_tick;
                    last_gen = gen;
                    let res = if ew == cur_w && eh == cur_h {
                        enc_ref.encode_frame_into_ex(
                            &data,
                            fmt,
                            force_next_idr,
                            is_static_keepalive,
                            &mut encoded_buf,
                        )
                    } else if ew > 0 && eh > 0 {
                        // Reuse per-viewer `scale_buf` and skip rescaling on static keepalives.
                        if !is_static_keepalive
                            || scale_buf.len() != (cur_w as usize) * (cur_h as usize) * 4
                        {
                            scale_bgra_nearest_into(&data, ew, eh, cur_w, cur_h, &mut scale_buf);
                        }
                        enc_ref.encode_frame_into_ex(
                            &scale_buf,
                            fmt,
                            force_next_idr,
                            is_static_keepalive,
                            &mut encoded_buf,
                        )
                    } else {
                        let bgra = generate_test_frame_bgra(cur_w, cur_h, frame_idx, gpu_index);
                        enc_ref.encode_frame_into_ex(
                            &bgra,
                            FramePixelFormat::Bgra,
                            force_next_idr,
                            false,
                            &mut encoded_buf,
                        )
                    };
                    video_slot.recycle_arc(data);
                    res
                }
                None => {
                    if last_was_gpu_direct {
                        force_next_idr = true;
                        last_was_gpu_direct = false;
                        #[cfg(unix)]
                        if let Some(ref mut direct) = gpu_direct_enc {
                            direct.prune_stale_array_cache(None);
                        }
                    }
                    let bgra = generate_test_frame_bgra(cur_w, cur_h, frame_idx, gpu_index);
                    enc_ref.encode_frame_into_ex(
                        &bgra,
                        FramePixelFormat::Bgra,
                        force_next_idr,
                        false,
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
                    // any bytes (preserving framing), notify ABR, and force an IDR once drained.
                    // Use one strictly monotonic stream-level `frame_idx` across desktop
                    // `NvencEncoder` and HPRS `GpuDirectEncoder` so `frame_id` never jumps backward.
                    let stream_frame_id = frame_idx;
                    if let Some(unsent) =
                        stream_unsent_bytes(&w).filter(|&u| u >= VIEWER_DROP_QUEUE_BYTES)
                    {
                        drop(w);
                        force_next_idr = true;
                        if let Ok(mut ctrl) = stream_abr.lock() {
                            let new_kbps = ctrl.on_feedback(1, 0, unsent);
                            stream_target_bitrate.store(new_kbps, Ordering::Relaxed);
                        }
                        debug!(
                            "Dropped video frame {} due to backed-up TCP send queue ({} B); forcing next IDR",
                            stream_frame_id, unsent
                        );
                        last_sent_at = Some(Instant::now());
                        frame_idx += 1;
                        continue;
                    }
                    let write_res = VideoFramePacket::write_framed_to(
                        &mut *w,
                        seq,
                        stream_frame_id,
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
                    last_sent_at = Some(Instant::now());
                }
                Err(e) => {
                    warn!("Encoder frame error: {}", e);
                    break;
                }
            }

            frame_idx += 1;
        }

        // Signal reader and audio threads to tear down promptly if video_thread exited first.
        stream_stop.store(true, Ordering::Relaxed);
        if let Ok(w) = stream_writer.lock() {
            w.shutdown();
        }
    });

    let _ = lease_id;
    let mut usb_session = UsbRedirSession::new(vm_id.clone(), writer.clone(), video_seq.clone());
    let mut file_session = FileTransferSession::new(vm_id.clone());
    let mut audio_in_packets: u64 = 0;
    let mut audio_in_unsupported_logged = false;
    let mut held_keys: HashSet<u32> = HashSet::new();
    let mut held_buttons: HashSet<u8> = HashSet::new();

    // Reader loop: concurrently handle InputEvent, AudioInPacket, USB redir,
    // FileTransfer, Ping, BitrateFeedback, and ClipboardData.
    let read_result = loop {
        match Frame::read_from(&mut reader_stream) {
            Ok(frame) => match frame.msg_type {
                MsgType::InputEvent => {
                    if let Ok(evt) = serde_json::from_slice::<InputEvent>(&frame.payload) {
                        match evt {
                            InputEvent::Resize { width, height } => {
                                let w = width.clamp(640, 3840) & !1;
                                let h = height.clamp(480, 2160) & !1;
                                if let Ok(mut r) = resize_req.lock() {
                                    *r = Some((w, h));
                                }
                                slot.notify_waiters();
                            }
                            InputEvent::Clipboard { ref text } => {
                                state.audio_bridges.set_host_clipboard(&vm_id, text.clone());
                            }
                            InputEvent::Key { scancode, pressed } => {
                                if pressed {
                                    held_keys.insert(scancode);
                                } else {
                                    held_keys.remove(&scancode);
                                }
                            }
                            InputEvent::MouseButton { button, pressed } => {
                                if pressed {
                                    held_buttons.insert(button);
                                } else {
                                    held_buttons.remove(&button);
                                }
                            }
                            _ => {}
                        }
                        if let Some(bridge) = state.bridges.get(&vm_id) {
                            let packed = session_stream_size.load(Ordering::Relaxed);
                            let sw = (packed >> 16) as u16;
                            let sh = (packed & 0xFFFF) as u16;
                            bridge.send_input_with_source_size(&evt, Some((sw, sh)));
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
                                 but active display bridge does not support audio-in",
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
                    if let Ok(resp_frame) = Frame::json(MsgType::UsbRedirControl, frame.seq, &reply)
                    {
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
                    let ack_opt = match serde_json::from_slice::<FileTransferStart>(&frame.payload)
                    {
                        Ok(req) => file_session.handle_start(req),
                        Err(e) => Some(FileTransferAck {
                            transfer_id: 0,
                            ok: false,
                            message: format!("invalid FileTransferStart payload: {e}"),
                            guest_path: None,
                        }),
                    };
                    if let Some(ack) = ack_opt {
                        if let Ok(ack_frame) =
                            Frame::json(MsgType::FileTransferAck, frame.seq, &ack)
                        {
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
                        if let Ok(ack_frame) =
                            Frame::json(MsgType::FileTransferAck, frame.seq, &ack)
                        {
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
                MsgType::FileTransferCancel => {
                    let ack = match serde_json::from_slice::<FileTransferCancel>(&frame.payload) {
                        Ok(req) => {
                            let cancelled = file_session.cancel_transfer(req.transfer_id);
                            debug!(
                                "File transfer cancel vm={} id={} active={}",
                                vm_id, req.transfer_id, cancelled
                            );
                            FileTransferAck {
                                transfer_id: req.transfer_id,
                                ok: false,
                                message: if cancelled {
                                    "cancelled".into()
                                } else {
                                    "transfer not active".into()
                                },
                                guest_path: None,
                            }
                        }
                        Err(e) => FileTransferAck {
                            transfer_id: 0,
                            ok: false,
                            message: format!("invalid FileTransferCancel payload: {e}"),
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
                    // Viewer sessions are strictly forbidden from invoking guest GPU RPCs.
                    let resp = GpuRpcResponse::Error {
                        vk_result: -3,
                        message: "GPU RPC is not permitted on viewer sessions".into(),
                    };
                    if let Ok(resp_frame) = Frame::json(MsgType::GpuRpcResponse, frame.seq, &resp) {
                        let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
                        if resp_frame.write_to(&mut *w).is_err() {
                            break Ok(());
                        }
                    }
                }
                MsgType::VramReclaimAck => {
                    // Reject/ignore VramReclaimAck on viewer sessions so viewers cannot forge
                    // donor VRAM acknowledgements for other tenants' contexts.
                    debug!("Ignoring VramReclaimAck on viewer session for vm={}", vm_id);
                }
                MsgType::BitrateFeedback => {
                    if let Ok(fb) = serde_json::from_slice::<BitrateFeedback>(&frame.payload) {
                        if fb.dropped_frames > 0 {
                            force_idr_requested.store(true, Ordering::Release);
                        }
                        let unsent = writer
                            .lock()
                            .ok()
                            .and_then(|w| stream_unsent_bytes(&w))
                            .unwrap_or(0);
                        if let Ok(mut ctrl) = abr.lock() {
                            let new_kbps = ctrl.record_feedback(&fb, unsent);
                            target_bitrate_kbps.store(new_kbps, Ordering::Relaxed);
                        }
                    }
                }
                MsgType::ClipboardData => {
                    if let Ok(clip) = ClipboardPayload::decode(&frame.payload) {
                        if clip.mime.starts_with("text/") {
                            if let Ok(text) = String::from_utf8(clip.data) {
                                state.audio_bridges.set_host_clipboard(&vm_id, text.clone());
                                if let Some(bridge) = state.bridges.get(&vm_id) {
                                    bridge.send_input(&InputEvent::Clipboard { text });
                                }
                            }
                        } else if clip.mime.eq_ignore_ascii_case("image/png") {
                            state
                                .audio_bridges
                                .set_host_clipboard_data(&vm_id, clip.mime, clip.data);
                        } else {
                            debug!(
                                "Ignoring unsupported clipboard mime vm={} mime={} bytes={}",
                                vm_id,
                                clip.mime,
                                clip.data.len()
                            );
                        }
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

    // Release any keys or mouse buttons still held when the viewer disconnected so the
    // guest VM never gets stuck keys/buttons.
    if !held_keys.is_empty() || !held_buttons.is_empty() {
        if let Some(bridge) = state.bridges.get(&vm_id) {
            for scancode in held_keys.drain() {
                bridge.send_input(&InputEvent::Key {
                    scancode,
                    pressed: false,
                });
            }
            for button in held_buttons.drain() {
                bridge.send_input(&InputEvent::MouseButton {
                    button,
                    pressed: false,
                });
            }
        }
    }

    // Eagerly unregister this viewer session immediately upon TCP disconnect so `active_sessions`
    // and `has_active_viewer` drop to zero right away even while worker threads finish teardown.
    state.unregister_session(&session_id);

    // Signal stop, wake frame slot, and shutdown writer BEFORE tearing down USB/threads so
    // any blocked TCP write or render-timeline wait unblocks immediately.
    stop.store(true, Ordering::Release);
    slot.notify_waiters();
    if let Ok(w) = writer.lock() {
        w.shutdown();
    }

    drop(usb_session);
    drop(file_session);
    let _ = audio_thread.join();
    if video_done.wait_timeout(VIEWER_VIDEO_JOIN_TIMEOUT) {
        let _ = video_thread.join();
    } else {
        warn!(
            "Viewer video_thread for session={} did not exit within {:?}; detaching to release GPU lease cleanly",
            session_id, VIEWER_VIDEO_JOIN_TIMEOUT
        );
    }
    read_result
}

#[allow(clippy::too_many_arguments)]
fn handle_guest_session<R: Read, W: Write + Send + 'static>(
    mut reader_stream: R,
    writer_stream: W,
    state: Arc<HostState>,
    vm_id: String,
    lease_id: u64,
    gpu_index: u32,
    vram_current_mb: u64,
    codec: VideoCodec,
    fps: u16,
) -> Result<(), String> {
    let writer = Arc::new(Mutex::new(writer_stream));
    let mut present_encoder: Option<NvencEncoder> = None;
    let slot = state.vm_frame_slot(&vm_id);
    let mut owned_contexts: Vec<u64> = Vec::new();
    let mut cuda_session =
        CudaSessionState::new_for_gpu(gpu_index, vram_current_mb.saturating_mul(1024 * 1024));

    let res = loop {
        let frame = match Frame::read_from(&mut reader_stream) {
            Ok(f) => f,
            Err(_) => break Ok(()),
        };

        match frame.msg_type {
            MsgType::Ping => {
                if let Ok(mut ping) = serde_json::from_slice::<PingPong>(&frame.payload) {
                    ping.server_ts_us = now_us();
                    let pong =
                        Frame::json(MsgType::Pong, frame.seq, &ping).map_err(|e| e.to_string())?;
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
                    if state
                        .engine
                        .handle_reclaim_ack_for_session(ack, Some(lease_id))
                    {
                        if let Some(cur_mb) = state.engine.session_current_vram_mb(lease_id) {
                            cuda_session.set_vram_quota_bytes(cur_mb.saturating_mul(1024 * 1024));
                        }
                    }
                }
            }
            MsgType::GpuRpcRequest => {
                let resp = match serde_json::from_slice::<GpuRpcRequest>(&frame.payload) {
                    Ok(GpuRpcRequest::PresentFrame {
                        context_id,
                        width,
                        height,
                        frame_index,
                    }) => {
                        if context_id != 0 && !owned_contexts.contains(&context_id) {
                            GpuRpcResponse::Error {
                                vk_result: -3,
                                message: format!(
                                    "context {context_id} does not belong to this session"
                                ),
                            }
                        } else {
                            let w = width.clamp(64, 3840) & !1;
                            let h = height.clamp(64, 2160) & !1;
                            let need_new = present_encoder
                                .as_ref()
                                .map(|e| e.width() != w || e.height() != h)
                                .unwrap_or(true);
                            if need_new {
                                drop(present_encoder.take());
                                let target = state.engine.get_gpu_info(gpu_index).map(|info| {
                                    ResolvedGpuTarget {
                                        render_node: info.render_node,
                                        vendor_id: info.vendor_id,
                                        pci_bus: info.pci_bus,
                                    }
                                });
                                present_encoder = NvencEncoder::new_with_target(
                                    gpu_index,
                                    target,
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
                        if let GpuRpcResponse::VramAdjusted { current_mb, .. } = &resp {
                            cuda_session
                                .set_vram_quota_bytes(current_mb.saturating_mul(1024 * 1024));
                        }
                        if let Some(cid) = destroy_cid {
                            if matches!(resp, GpuRpcResponse::Ok { .. }) {
                                owned_contexts.retain(|&c| c != cid);
                                state.engine.unregister_reclaim_notifier(cid);
                            }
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
            MsgType::GpuVkBinReq => {
                let resp = match VkRpcReq::decode_frame(&frame) {
                    Ok(req) => {
                        if let Some(cid) = request_context_id(&req) {
                            if !owned_contexts.contains(&cid) {
                                VkRpcResp::Error {
                                    vk_result: -3, // VK_ERROR_INITIALIZATION_FAILED
                                    message: format!(
                                        "context {cid} does not belong to this session"
                                    ),
                                }
                            } else {
                                // Push raw guest pixels directly into the shared frame slot so
                                // connected viewers encode once without throwaway double-encoding.
                                let mut on_direct =
                                    |pw: u32, ph: u32, fmt: i32, pixels: Vec<u8>, _fid: u64| {
                                        let (Ok(w16), Ok(h16)) =
                                            (u16::try_from(pw), u16::try_from(ph))
                                        else {
                                            return;
                                        };
                                        let pix_fmt = match fmt {
                                            44 | 50 => FramePixelFormat::Bgra, // B8G8R8A8_UNORM / SRGB
                                            _ => FramePixelFormat::Rgba,
                                        };
                                        slot.push_with_format(w16, h16, pix_fmt, pixels);
                                    };
                                state.engine.handle_vk_bin(req, Some(&mut on_direct))
                            }
                        } else {
                            state.engine.handle_vk_bin(req, None)
                        }
                    }
                    Err(e) => VkRpcResp::Error {
                        vk_result: -13, // VK_ERROR_UNKNOWN
                        message: format!("invalid binary Vulkan RPC payload: {e}"),
                    },
                };

                let resp_frame = match resp.encode_frame(frame.seq) {
                    Ok(f) => f,
                    Err(e) => VkRpcResp::Error {
                        vk_result: -13,
                        message: format!("failed to encode binary Vulkan RPC response: {e}"),
                    }
                    .encode_frame(frame.seq)
                    .map_err(|err| err.to_string())?,
                };
                let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
                if let Err(e) = resp_frame.write_to(&mut *w) {
                    break Err(e.to_string());
                }
            }
            MsgType::CudaRpcReq => {
                // Keep CUDA VRAM quota synchronized with live elastic VRAM policy & peer reclaims.
                if let Some(cur_mb) = state.engine.session_current_vram_mb(lease_id) {
                    cuda_session.set_vram_quota_bytes(cur_mb.saturating_mul(1024 * 1024));
                }
                let resp = match CudaRpcReq::decode_frame(&frame) {
                    Ok(req) => cuda_session.dispatch(req),
                    Err(e) => CudaRpcResp::Error {
                        cu_result: crate::cuda_dispatcher::CUDA_ERROR_INVALID_VALUE,
                        message: format!("invalid CUDA RPC payload: {e}"),
                    },
                };
                let resp_frame = match resp.encode_frame(frame.seq) {
                    Ok(f) => f,
                    Err(e) => CudaRpcResp::Error {
                        cu_result: crate::cuda_dispatcher::CUDA_ERROR_UNKNOWN,
                        message: format!("failed to encode CUDA RPC response: {e}"),
                    }
                    .encode_frame(frame.seq)
                    .map_err(|err| err.to_string())?,
                };
                let mut w = writer.lock().map_err(|_| "writer lock".to_string())?;
                if let Err(e) = resp_frame.write_to(&mut *w) {
                    break Err(e.to_string());
                }
            }
            _ => {}
        }
    };

    cuda_session.destroy_all();
    for cid in owned_contexts {
        state.engine.unregister_reclaim_notifier(cid);
        let _ = state.engine.destroy_context(cid);
    }

    res
}

// ---------------------------------------------------------------------------
// Optional `ivshmem-plain` shared memory mapping (`INFINIGPU_IVSHMEM_PATH`)
// ---------------------------------------------------------------------------

/// Bounds-checked `MAP_SHARED` mapping of an `ivshmem-plain` backing file (e.g. `/dev/shm/ivshmem`
/// or `/dev/uio0`) shared between QEMU guests and `infinigpu-host`.
pub struct IvshmemRegion {
    #[cfg(target_os = "linux")]
    ptr: *mut u8,
    len: usize,
    path: String,
}

unsafe impl Send for IvshmemRegion {}
unsafe impl Sync for IvshmemRegion {}

impl IvshmemRegion {
    pub fn open(path: &str) -> io::Result<Self> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = path;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "ivshmem-plain mapping is only supported on Linux",
            ))
        }
        #[cfg(target_os = "linux")]
        {
            use std::fs::OpenOptions;
            use std::os::unix::io::AsRawFd;

            let file = OpenOptions::new().read(true).write(true).open(path)?;
            let mut size = file.metadata()?.len() as usize;
            if size == 0 {
                if let Some(name) = std::path::Path::new(path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .filter(|s| s.starts_with("uio"))
                {
                    let sys_path = format!("/sys/class/uio/{name}/maps/map0/size");
                    if let Ok(text) = std::fs::read_to_string(&sys_path) {
                        let trimmed = text.trim();
                        if let Some(hex) = trimmed.strip_prefix("0x") {
                            size = usize::from_str_radix(hex, 16).unwrap_or(0);
                        } else {
                            size = trimmed.parse::<usize>().unwrap_or(0);
                        }
                    }
                }
            }
            const PAGE_SIZE: usize = 4096;
            let len = size & !(PAGE_SIZE - 1);
            if len < PAGE_SIZE {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("ivshmem file {path} too small ({size} bytes; need >= {PAGE_SIZE})"),
                ));
            }
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return Err(io::Error::last_os_error());
            }
            info!("Mapped ivshmem-plain region {} ({} bytes)", path, len);
            Ok(Self {
                ptr: ptr as *mut u8,
                len,
                path: path.to_string(),
            })
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn read_slice(&self, offset: usize, dst: &mut [u8]) -> bool {
        if offset
            .checked_add(dst.len())
            .is_none_or(|end| end > self.len)
        {
            return false;
        }
        #[cfg(target_os = "linux")]
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.add(offset), dst.as_mut_ptr(), dst.len());
            true
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    pub fn write_slice(&self, offset: usize, src: &[u8]) -> bool {
        if offset
            .checked_add(src.len())
            .is_none_or(|end| end > self.len)
        {
            return false;
        }
        #[cfg(target_os = "linux")]
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len());
            true
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }
}

impl Drop for IvshmemRegion {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

fn load_ivshmem_from_env() -> io::Result<Option<Arc<IvshmemRegion>>> {
    let Ok(raw) = std::env::var("INFINIGPU_IVSHMEM_PATH") else {
        return Ok(None);
    };
    let path = raw.trim();
    if path.is_empty() {
        return Ok(None);
    }
    Ok(Some(Arc::new(IvshmemRegion::open(path)?)))
}

// ---------------------------------------------------------------------------
// Optional Linux `AF_VSOCK` guest-only listener (`INFINIGPU_VSOCK_PORT`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod vsock {
    use super::*;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    struct VsockStream(OwnedFd);

    impl VsockStream {
        fn set_timeout(&self, opt: libc::c_int, dur: Option<Duration>) -> io::Result<()> {
            let tv = match dur {
                Some(d) => libc::timeval {
                    tv_sec: d.as_secs() as libc::time_t,
                    tv_usec: d.subsec_micros() as libc::suseconds_t,
                },
                None => libc::timeval {
                    tv_sec: 0,
                    tv_usec: 0,
                },
            };
            let rc = unsafe {
                libc::setsockopt(
                    self.0.as_raw_fd(),
                    libc::SOL_SOCKET,
                    opt,
                    (&tv as *const libc::timeval) as *const libc::c_void,
                    std::mem::size_of::<libc::timeval>() as libc::socklen_t,
                )
            };
            if rc < 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        fn try_clone(&self) -> io::Result<Self> {
            let dup = unsafe { libc::fcntl(self.0.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
            if dup < 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(Self(unsafe { OwnedFd::from_raw_fd(dup) }))
            }
        }
    }

    impl Read for VsockStream {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            loop {
                let n = unsafe {
                    libc::read(
                        self.0.as_raw_fd(),
                        buf.as_mut_ptr() as *mut libc::c_void,
                        buf.len(),
                    )
                };
                if n >= 0 {
                    return Ok(n as usize);
                }
                let err = io::Error::last_os_error();
                if err.kind() != io::ErrorKind::Interrupted {
                    return Err(err);
                }
            }
        }
    }

    impl Write for VsockStream {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            loop {
                let n = unsafe {
                    libc::write(
                        self.0.as_raw_fd(),
                        buf.as_ptr() as *const libc::c_void,
                        buf.len(),
                    )
                };
                if n >= 0 {
                    return Ok(n as usize);
                }
                let err = io::Error::last_os_error();
                if err.kind() != io::ErrorKind::Interrupted {
                    return Err(err);
                }
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    pub(super) fn spawn_vsock_listener(port: u32, state: Arc<HostState>) -> io::Result<()> {
        let fd = unsafe { libc::socket(libc::AF_VSOCK, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let listener = unsafe { OwnedFd::from_raw_fd(fd) };

        let mut addr: libc::sockaddr_vm = unsafe { std::mem::zeroed() };
        addr.svm_family = libc::AF_VSOCK as libc::sa_family_t;
        addr.svm_port = port;
        addr.svm_cid = libc::VMADDR_CID_ANY;

        let rc = unsafe {
            libc::bind(
                listener.as_raw_fd(),
                (&addr as *const libc::sockaddr_vm) as *const libc::sockaddr,
                std::mem::size_of::<libc::sockaddr_vm>() as libc::socklen_t,
            )
        };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }
        let rc = unsafe { libc::listen(listener.as_raw_fd(), 64) };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }

        thread::spawn(move || loop {
            let mut peer: libc::sockaddr_vm = unsafe { std::mem::zeroed() };
            let mut peer_len = std::mem::size_of::<libc::sockaddr_vm>() as libc::socklen_t;
            let client_fd = unsafe {
                libc::accept4(
                    listener.as_raw_fd(),
                    (&mut peer as *mut libc::sockaddr_vm) as *mut libc::sockaddr,
                    &mut peer_len,
                    libc::SOCK_CLOEXEC,
                )
            };
            if client_fd < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                error!("AF_VSOCK accept error: {}", err);
                thread::sleep(Duration::from_millis(50));
                continue;
            }
            let stream = VsockStream(unsafe { OwnedFd::from_raw_fd(client_fd) });
            let Some(conn_guard) = state.try_acquire_connection() else {
                warn!("Max concurrent connections reached; dropping AF_VSOCK connection");
                drop(stream);
                continue;
            };
            let st = state.clone();
            let peer_cid = peer.svm_cid;
            thread::spawn(move || {
                let _conn_guard = conn_guard;
                if let Err(e) = handle_vsock_client(stream, peer_cid, st) {
                    debug!("AF_VSOCK client (cid={}) closed: {}", peer_cid, e);
                }
            });
        });

        Ok(())
    }

    fn handle_vsock_client(
        stream: VsockStream,
        peer_cid: u32,
        state: Arc<HostState>,
    ) -> Result<(), String> {
        stream
            .set_timeout(libc::SO_RCVTIMEO, Some(PRE_AUTH_READ_TIMEOUT))
            .map_err(|e| e.to_string())?;
        stream
            .set_timeout(libc::SO_SNDTIMEO, Some(PRE_AUTH_READ_TIMEOUT))
            .map_err(|e| e.to_string())?;
        let mut reader = stream;
        let mut writer = reader.try_clone().map_err(|e| e.to_string())?;

        let first = Frame::read_from_limited(&mut reader, PRE_AUTH_MAX_PAYLOAD_LEN)
            .map_err(|e| format!("read AuthHello: {e}"))?;
        if first.msg_type != MsgType::AuthHello {
            return Err(format!("expected AuthHello, got {:?}", first.msg_type));
        }
        let hello: AuthHello =
            serde_json::from_slice(&first.payload).map_err(|e| format!("parse AuthHello: {e}"))?;

        if !is_valid_vm_id(&hello.vm_id) {
            send_auth_error(&mut writer, first.seq, "invalid vm_id");
            return Err("invalid vm_id".into());
        }

        // AF_VSOCK listener is strictly guest-only (`internal_guest_only = true`).
        if hello.client_kind == ClientKind::Viewer {
            send_auth_error(
                &mut writer,
                first.seq,
                "vsock listener accepts guest clients only",
            );
            return Err("vsock listener accepts guest clients only".into());
        }

        let has_secret = state.secret.as_deref().is_some_and(|s| !s.is_empty());
        if has_secret || !state.dev_no_auth {
            let secret = match state.secret.as_deref() {
                Some(s) if !s.is_empty() => s,
                _ => {
                    send_auth_error(
                        &mut writer,
                        first.seq,
                        "server misconfigured: missing authentication secret",
                    );
                    return Err("authentication secret not configured".into());
                }
            };
            match verify_ticket_claims(secret, &hello.ticket) {
                None => {
                    send_auth_error(
                        &mut writer,
                        first.seq,
                        "authentication failed: invalid or expired ticket",
                    );
                    return Err("authentication failed".into());
                }
                Some(claims) if claims.vm_id != hello.vm_id => {
                    send_auth_error(&mut writer, first.seq, "ticket vm_id mismatch");
                    return Err("ticket vm_id mismatch".into());
                }
                Some(claims) if !claims.scope.allows(hello.client_kind) => {
                    send_auth_error(
                        &mut writer,
                        first.seq,
                        "ticket scope does not permit requested client kind",
                    );
                    return Err("ticket scope mismatch".into());
                }
                Some(claims) => {
                    if let Some(ref jti) = claims.jti {
                        if !state.check_and_consume_jti(jti, claims.exp_s) {
                            send_auth_error(&mut writer, first.seq, "ticket already used");
                            return Err("ticket already used".into());
                        }
                    }
                }
            }
        }

        let _ = reader.set_timeout(libc::SO_RCVTIMEO, None);
        let _ = writer.set_timeout(libc::SO_SNDTIMEO, None);

        let saved_policy = state
            .vm_vram_policies
            .lock()
            .ok()
            .and_then(|m| m.get(&hello.vm_id).copied());
        let req_vram_min = hello.vram_min_mb.or_else(|| saved_policy.map(|p| p.0));
        let req_vram_max = hello.vram_max_mb.or_else(|| saved_policy.map(|p| p.1));
        let alloc =
            match state
                .engine
                .acquire_session_gpu(hello.preferred_gpu, req_vram_min, req_vram_max)
            {
                Ok(a) => a,
                Err(e) => {
                    send_auth_error(&mut writer, first.seq, &e.to_string());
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
            "AF_VSOCK session {} ({:?}, vm={}, cid={}) -> GPU {} ({})",
            session_id,
            hello.client_kind,
            hello.vm_id,
            peer_cid,
            gpu_info.gpu_index,
            gpu_info.device_name
        );

        let ack = AuthAck {
            ok: true,
            session_id,
            gpu_index: gpu_info.gpu_index,
            gpu_name: gpu_info.device_name,
            render_node: gpu_info.render_node,
            vram_quota_mb: alloc.vram_current_mb,
            vram_min_mb: alloc.vram_min_mb,
            vram_max_mb: alloc.vram_max_mb,
            vram_current_mb: alloc.vram_current_mb,
            codec,
            width,
            height,
            fps,
            error: None,
            session_token: None,
        };
        let ack_frame =
            Frame::json(MsgType::AuthAck, first.seq, &ack).map_err(|e| e.to_string())?;
        ack_frame.write_to(&mut writer).map_err(|e| e.to_string())?;

        handle_guest_session(
            reader,
            writer,
            state,
            hello.vm_id,
            alloc.lease_id,
            gpu_info.gpu_index,
            alloc.vram_current_mb,
            codec,
            fps,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan_engine::DEFAULT_HOST_VRAM_RESERVE_MB;
    use infinigpu_proto::{sign_ticket, sign_ticket_with_scope, TicketScope};
    use std::io::Read;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn tcp_guest_rpc_and_viewer_stream_end_to_end() {
        let engine =
            Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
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
        let guest_ticket =
            sign_ticket_with_scope(&secret, "vm-test-1", now_s + 60, TicketScope::Guest);
        let viewer_ticket = sign_ticket(&secret, "vm-test-1", now_s + 60);

        // 1. Test GuestIcd auth + EnumeratePhysicalDevices + CreateContext + RunComputeVerify
        let mut guest = TcpStream::connect(tcp_addr).unwrap();
        guest.set_nodelay(true).unwrap();
        let hello = AuthHello {
            ticket: guest_ticket,
            client_kind: ClientKind::GuestIcd,
            vm_id: "vm-test-1".into(),
            preferred_gpu: Some(0),
            preferred_codec: Some(VideoCodec::H264),
            width: Some(640),
            height: Some(360),
            fps: Some(60),
            vram_min_mb: Some(2048),
            vram_max_mb: Some(8192),
            session_token: None,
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
            ticket: viewer_ticket,
            client_kind: ClientKind::Viewer,
            vm_id: "vm-test-1".into(),
            preferred_gpu: None,
            preferred_codec: Some(VideoCodec::H264),
            width: Some(640),
            height: Some(360),
            fps: Some(60),
            vram_min_mb: None,
            vram_max_mb: None,
            session_token: None,
        };
        Frame::json(MsgType::AuthHello, 10, &v_hello)
            .unwrap()
            .write_to(&mut viewer)
            .unwrap();
        let v_ack_frame = Frame::read_from(&mut viewer).unwrap();
        let v_ack: AuthAck = serde_json::from_slice(&v_ack_frame.payload).unwrap();
        assert!(v_ack.ok);
        assert!(v_ack.session_token.is_some());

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
        assert!(
            got_pong,
            "viewer must receive Pong concurrently with video stream"
        );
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
                session_token: None,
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
                session_token: None,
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
        let engine =
            Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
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
    fn http_vm_thumbnail_endpoint_enforces_auth_applies_privacy_blur_and_supports_etag() {
        let engine =
            Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
        let secret = "thumb-test-secret".to_string();
        let state = Arc::new(HostState::new(engine, Some(secret.clone()), false));

        // Seed an in-RAM desktop frame on vm-thumb-1
        let slot = state.vm_frame_slot("vm-thumb-1");
        let raw = vec![128u8; 320 * 180 * 4];
        slot.push_with_format(320, 180, FramePixelFormat::Bgra, raw);

        let http_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let http_addr = http_listener.local_addr().unwrap();
        let st_http = state.clone();
        thread::spawn(move || serve_http_loop(http_listener, st_http));

        // 1. Control-plane auth rejects non-loopback without secret, accepts with valid secret
        assert!(!is_control_plane_authorized(
            Some("10.0.0.5".parse().unwrap()),
            None,
            &state
        ));
        assert!(is_control_plane_authorized(
            Some("10.0.0.5".parse().unwrap()),
            Some(&secret),
            &state
        ));

        // 1b. GET with no window geometry -> 200 OK fail-closed full_fallback
        let mut s_get = TcpStream::connect(http_addr).unwrap();
        s_get
            .write_all(b"GET /vm/vm-thumb-1/thumbnail HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut raw_get = Vec::new();
        s_get.read_to_end(&mut raw_get).unwrap();
        let split_get = raw_get
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("GET header separator");
        let head_get = String::from_utf8_lossy(&raw_get[..split_get]);
        assert!(head_get.starts_with("HTTP/1.1 200 OK"), "head: {head_get}");
        assert!(
            head_get.contains("X-Infinibay-Privacy-Applied: full_fallback"),
            "head: {head_get}"
        );

        // 2. Authorized POST with reliable window geometry -> 200 OK image/jpeg + windows blur
        let body = serde_json::json!({
            "width": 320,
            "height": 180,
            "format": "jpeg",
            "privacy_mode": "windows",
            "windows": {
                "screen_width": 1920,
                "screen_height": 1080,
                "reliable": true,
                "rects": [
                    { "x": 100, "y": 80, "width": 800, "height": 600, "kind": "app" },
                    { "x": 0, "y": 1040, "width": 1920, "height": 40, "kind": "dock" }
                ]
            }
        })
        .to_string();
        let req = format!(
            "POST /vm/vm-thumb-1/thumbnail HTTP/1.1\r\nHost: localhost\r\nX-InfiniGPU-Secret: {secret}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let mut s_ok = TcpStream::connect(http_addr).unwrap();
        s_ok.write_all(req.as_bytes()).unwrap();
        let mut raw_resp = Vec::new();
        s_ok.read_to_end(&mut raw_resp).unwrap();
        let split = raw_resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        let head = String::from_utf8_lossy(&raw_resp[..split]);
        let img = &raw_resp[split + 4..];
        assert!(head.starts_with("HTTP/1.1 200 OK"), "head: {head}");
        assert!(head.contains("Content-Type: image/jpeg"), "head: {head}");
        assert!(
            head.contains("X-Infinibay-Privacy-Applied: windows"),
            "head: {head}"
        );
        assert_eq!(&img[0..3], &[0xFF, 0xD8, 0xFF]);

        let etag = head
            .lines()
            .find_map(|l| l.strip_prefix("ETag: "))
            .expect("ETag header")
            .trim()
            .to_string();

        // 3. Matching If-None-Match -> 304 Not Modified with 0 body bytes
        let req_304 = format!(
            "POST /vm/vm-thumb-1/thumbnail HTTP/1.1\r\nHost: localhost\r\nX-InfiniGPU-Secret: {secret}\r\nIf-None-Match: {etag}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let mut s_304 = TcpStream::connect(http_addr).unwrap();
        s_304.write_all(req_304.as_bytes()).unwrap();
        let mut raw_304 = Vec::new();
        s_304.read_to_end(&mut raw_304).unwrap();
        let split_304 = raw_304
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP 304 header separator");
        let head_304 = String::from_utf8_lossy(&raw_304[..split_304]);
        assert!(head_304.starts_with("HTTP/1.1 304 Not Modified"), "head: {head_304}");
        assert!(raw_304[split_304 + 4..].is_empty());
    }

    #[test]
    fn tcp_rejects_ticket_vm_id_mismatch_and_fail_closed_missing_secret() {
        let engine =
            Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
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
            session_token: None,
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
        let engine =
            Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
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
            session_token: None,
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

    fn base64url_encode(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let mut out = String::with_capacity((input.len() * 4).div_ceil(3));
        let mut i = 0;
        while i + 3 <= input.len() {
            let n =
                ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
            out.push(TABLE[(n & 63) as usize] as char);
            i += 3;
        }
        match input.len() - i {
            1 => {
                let n = (input[i] as u32) << 16;
                out.push(TABLE[((n >> 18) & 63) as usize] as char);
                out.push(TABLE[((n >> 12) & 63) as usize] as char);
            }
            2 => {
                let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
                out.push(TABLE[((n >> 18) & 63) as usize] as char);
                out.push(TABLE[((n >> 12) & 63) as usize] as char);
                out.push(TABLE[((n >> 6) & 63) as usize] as char);
            }
            _ => {}
        }
        out
    }

    fn sha256(data: &[u8]) -> [u8; 32] {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let bit_len = (data.len() as u64) * 8;
        let mut msg = data.to_vec();
        msg.push(0x80);
        while (msg.len() % 64) != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in msg.as_chunks::<64>().0 {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            for (slot, val) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
                *slot = slot.wrapping_add(val);
            }
        }
        let mut out = [0u8; 32];
        for (i, word) in h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn sign_backend_jti_ticket(secret: &str, vm_id: &str, jti: &str, exp_s: u64) -> String {
        let payload_json = format!(
            r#"{{"mid":"{vm_id}","jti":"{jti}","exp":{}}}"#,
            exp_s * 1000
        );
        let payload_b64 = base64url_encode(payload_json.as_bytes());
        let mut key_block = [0u8; 64];
        let kb = secret.as_bytes();
        if kb.len() > 64 {
            key_block[..32].copy_from_slice(&sha256(kb));
        } else {
            key_block[..kb.len()].copy_from_slice(kb);
        }
        let mut ipad = [0x36u8; 64];
        let mut opad = [0x5cu8; 64];
        for i in 0..64 {
            ipad[i] ^= key_block[i];
            opad[i] ^= key_block[i];
        }
        let mut inner = Vec::with_capacity(64 + payload_b64.len());
        inner.extend_from_slice(&ipad);
        inner.extend_from_slice(payload_b64.as_bytes());
        let inner_hash = sha256(&inner);
        let mut outer = Vec::with_capacity(64 + 32);
        outer.extend_from_slice(&opad);
        outer.extend_from_slice(&inner_hash);
        let sig_b64 = base64url_encode(&sha256(&outer));
        format!("{payload_b64}.{sig_b64}")
    }

    #[test]
    fn tcp_jti_ticket_replay_rejected_and_session_token_reconnects() {
        let engine =
            Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
        let secret = "jti-replay-secret".to_string();
        let state = Arc::new(HostState::new(engine, Some(secret.clone()), false));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let st = state.clone();
        thread::spawn(move || serve_tcp_loop(listener, st));

        let now_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let ticket = sign_backend_jti_ticket(&secret, "vm-jti-1", "unique-jti-001", now_s + 120);

        // 1. First viewer auth with jti ticket succeeds and issues a session_token.
        let mut c1 = TcpStream::connect(addr).unwrap();
        let hello1 = AuthHello {
            ticket: ticket.clone(),
            client_kind: ClientKind::Viewer,
            vm_id: "vm-jti-1".into(),
            preferred_gpu: None,
            preferred_codec: Some(VideoCodec::H264),
            width: Some(640),
            height: Some(360),
            fps: Some(30),
            vram_min_mb: None,
            vram_max_mb: None,
            session_token: None,
        };
        Frame::json(MsgType::AuthHello, 1, &hello1)
            .unwrap()
            .write_to(&mut c1)
            .unwrap();
        let ack1: AuthAck =
            serde_json::from_slice(&Frame::read_from(&mut c1).unwrap().payload).unwrap();
        assert!(ack1.ok, "first auth failed: {:?}", ack1.error);
        let session_token = ack1
            .session_token
            .expect("viewer AuthAck must include session_token");
        assert_eq!(session_token.len(), 64);
        drop(c1);

        // 2. Replaying the exact same jti ticket is rejected.
        let mut c2 = TcpStream::connect(addr).unwrap();
        Frame::json(MsgType::AuthHello, 2, &hello1)
            .unwrap()
            .write_to(&mut c2)
            .unwrap();
        let ack2: AuthAck =
            serde_json::from_slice(&Frame::read_from(&mut c2).unwrap().payload).unwrap();
        assert!(!ack2.ok);
        assert_eq!(ack2.error.as_deref(), Some("ticket already used"));
        drop(c2);

        // 3. Reconnecting with the issued session_token succeeds (even without a valid ticket).
        let mut c3 = TcpStream::connect(addr).unwrap();
        let hello3 = AuthHello {
            ticket: String::new(),
            client_kind: ClientKind::Viewer,
            vm_id: "vm-jti-1".into(),
            preferred_gpu: None,
            preferred_codec: Some(VideoCodec::H264),
            width: Some(640),
            height: Some(360),
            fps: Some(30),
            vram_min_mb: None,
            vram_max_mb: None,
            session_token: Some(session_token.clone()),
        };
        Frame::json(MsgType::AuthHello, 3, &hello3)
            .unwrap()
            .write_to(&mut c3)
            .unwrap();
        let ack3: AuthAck =
            serde_json::from_slice(&Frame::read_from(&mut c3).unwrap().payload).unwrap();
        assert!(ack3.ok, "reconnect auth failed: {:?}", ack3.error);
        let rotated_token = ack3
            .session_token
            .expect("reconnect AuthAck must include rotated session_token");
        assert_eq!(rotated_token.len(), 64);
        assert_ne!(
            rotated_token, session_token,
            "session_token must rotate on reconnect"
        );
        drop(c3);

        // 3b. Reusing the previous session_token is rejected.
        let mut c3b = TcpStream::connect(addr).unwrap();
        Frame::json(MsgType::AuthHello, 31, &hello3)
            .unwrap()
            .write_to(&mut c3b)
            .unwrap();
        let ack3b: AuthAck =
            serde_json::from_slice(&Frame::read_from(&mut c3b).unwrap().payload).unwrap();
        assert!(!ack3b.ok, "previous session_token must be rejected");
        drop(c3b);

        // 4. Reconnecting with the rotated session_token for a different vm_id is rejected.
        let mut c4 = TcpStream::connect(addr).unwrap();
        let hello4 = AuthHello {
            ticket: String::new(),
            client_kind: ClientKind::Viewer,
            vm_id: "vm-other".into(),
            preferred_gpu: None,
            preferred_codec: None,
            width: None,
            height: None,
            fps: None,
            vram_min_mb: None,
            vram_max_mb: None,
            session_token: Some(rotated_token),
        };
        Frame::json(MsgType::AuthHello, 4, &hello4)
            .unwrap()
            .write_to(&mut c4)
            .unwrap();
        let ack4: AuthAck =
            serde_json::from_slice(&Frame::read_from(&mut c4).unwrap().payload).unwrap();
        assert!(!ack4.ok);
    }

    #[test]
    fn internal_listener_rejects_viewer_and_accepts_guest() {
        let engine =
            Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
        let state = Arc::new(HostState::new(engine, None, true));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let st = state.clone();
        thread::spawn(move || serve_tcp_loop_with_mode(listener, st, true));

        // Viewer must be rejected on internal listener.
        let mut viewer = TcpStream::connect(addr).unwrap();
        let v_hello = AuthHello {
            ticket: String::new(),
            client_kind: ClientKind::Viewer,
            vm_id: "vm-int-1".into(),
            preferred_gpu: None,
            preferred_codec: None,
            width: None,
            height: None,
            fps: None,
            vram_min_mb: None,
            vram_max_mb: None,
            session_token: None,
        };
        Frame::json(MsgType::AuthHello, 1, &v_hello)
            .unwrap()
            .write_to(&mut viewer)
            .unwrap();
        let v_ack: AuthAck =
            serde_json::from_slice(&Frame::read_from(&mut viewer).unwrap().payload).unwrap();
        assert!(!v_ack.ok);
        assert_eq!(
            v_ack.error.as_deref(),
            Some("internal listener accepts guest clients only")
        );

        // GuestIcd is accepted over plaintext on internal listener.
        let mut guest = TcpStream::connect(addr).unwrap();
        let g_hello = AuthHello {
            client_kind: ClientKind::GuestIcd,
            ..v_hello
        };
        Frame::json(MsgType::AuthHello, 2, &g_hello)
            .unwrap()
            .write_to(&mut guest)
            .unwrap();
        let g_ack: AuthAck =
            serde_json::from_slice(&Frame::read_from(&mut guest).unwrap().payload).unwrap();
        assert!(g_ack.ok, "guest auth failed: {:?}", g_ack.error);
    }

    #[test]
    fn viewer_ticket_cannot_auth_as_guest_and_viewer_cannot_invoke_gpu_rpc() {
        let engine =
            Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
        let secret = "scope-hardening-secret";
        let state = Arc::new(HostState::new(engine, Some(secret.to_string()), false));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let st = state.clone();
        thread::spawn(move || serve_tcp_loop(listener, st));

        // 1. Viewer-scoped ticket MUST be rejected when claiming ClientKind::GuestIcd.
        let future_s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 120;
        let viewer_ticket = infinigpu_proto::sign_ticket(secret, "vm-scope-1", future_s);
        let mut bad_guest = TcpStream::connect(addr).unwrap();
        Frame::json(
            MsgType::AuthHello,
            1,
            &AuthHello {
                ticket: viewer_ticket.clone(),
                client_kind: ClientKind::GuestIcd,
                vm_id: "vm-scope-1".into(),
                preferred_gpu: None,
                preferred_codec: None,
                width: None,
                height: None,
                fps: None,
                vram_min_mb: None,
                vram_max_mb: None,
                session_token: None,
            },
        )
        .unwrap()
        .write_to(&mut bad_guest)
        .unwrap();
        let bad_ack: AuthAck =
            serde_json::from_slice(&Frame::read_from(&mut bad_guest).unwrap().payload).unwrap();
        assert!(!bad_ack.ok);

        // 2. Same viewer ticket succeeds for ClientKind::Viewer, but GpuRpcRequest is rejected.
        let mut viewer = TcpStream::connect(addr).unwrap();
        viewer
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        Frame::json(
            MsgType::AuthHello,
            1,
            &AuthHello {
                ticket: viewer_ticket,
                client_kind: ClientKind::Viewer,
                vm_id: "vm-scope-1".into(),
                preferred_gpu: None,
                preferred_codec: Some(VideoCodec::RawBgra),
                width: Some(64),
                height: Some(64),
                fps: Some(15),
                vram_min_mb: None,
                vram_max_mb: None,
                session_token: None,
            },
        )
        .unwrap()
        .write_to(&mut viewer)
        .unwrap();
        let ok_ack: AuthAck =
            serde_json::from_slice(&Frame::read_from(&mut viewer).unwrap().payload).unwrap();
        assert!(ok_ack.ok);

        Frame::json(
            MsgType::GpuRpcRequest,
            2,
            &GpuRpcRequest::EnumeratePhysicalDevices,
        )
        .unwrap()
        .write_to(&mut viewer)
        .unwrap();
        let mut got_rpc_err = false;
        for _ in 0..32 {
            let f = Frame::read_from(&mut viewer).unwrap();
            if f.msg_type == MsgType::GpuRpcResponse {
                let resp: GpuRpcResponse = serde_json::from_slice(&f.payload).unwrap();
                assert!(matches!(resp, GpuRpcResponse::Error { .. }));
                got_rpc_err = true;
                break;
            }
        }
        assert!(
            got_rpc_err,
            "viewer GpuRpcRequest must receive Error response"
        );
    }

    #[test]
    fn control_plane_auth_rejects_rfc1918_and_blocks_dbus_injection() {
        let engine =
            Arc::new(VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine"));
        let state = HostState::new(engine, Some("ctrl-secret".to_string()), false);

        let loopback: IpAddr = "127.0.0.1".parse().unwrap();
        let rfc1918: IpAddr = "172.18.0.5".parse().unwrap();

        // Loopback allowed without secret (service:backend compat); RFC1918 denied without secret.
        assert!(is_control_plane_authorized(Some(loopback), None, &state));
        assert!(!is_control_plane_authorized(Some(rfc1918), None, &state));
        assert!(!is_control_plane_authorized(
            Some(rfc1918),
            Some("wrong-secret"),
            &state
        ));
        assert!(is_control_plane_authorized(
            Some(rfc1918),
            Some("ctrl-secret"),
            &state
        ));

        // D-Bus address injection attempts must be blocked by validate_rfb_addr.
        assert!(validate_rfb_addr("dbus:/run/infinibay/vm-1.sock;unix:path=/etc/passwd").is_err());
        assert!(validate_rfb_addr("dbus:/run/infinibay/vm-1.sock,guid=1234").is_err());
        assert!(validate_rfb_addr("dbus:/run/infinibay/../evil.sock").is_err());
        assert!(validate_rfb_addr("dbus:/run/infinibay/.hidden.sock").is_err());

        // HyperionCtl Unix socket validation: allow safe local directories, block traversal/injection.
        assert!(validate_rfb_addr("hyperion:/run/hyperion/vm-1.ctl").is_ok());
        assert!(validate_rfb_addr("hyperion:/tmp/hyperion/vm-1.sock").is_ok());
        assert!(validate_rfb_addr("hyperion:/var/lib/infinibay/sockets/vm-1.sock").is_ok());
        assert!(validate_rfb_addr("hyperion:/etc/passwd").is_err());
        assert!(validate_rfb_addr("hyperion:/run/hyperion/../evil.ctl").is_err());
        assert!(validate_rfb_addr("hyperion:/run/hyperion/.hidden.ctl").is_err());
        assert!(validate_rfb_addr("hyperion:/run/hyperion/vm-1.ctl;evil").is_err());
    }
}
