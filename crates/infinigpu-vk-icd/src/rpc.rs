//! Persistent thread-safe RPC client for `infinigpu-host` supporting `TCP_NODELAY`
//! (plaintext or optional TLS) and Linux `AF_VSOCK` (`INFINIGPU_ICD_VSOCK=cid:port`),
//! using compact binary Vulkan RPC (`MsgType::GpuVkBinReq` / `MsgType::GpuVkBinResp`).

use infinigpu_proto::tls::{
    complete_handshake_and_split, ensure_crypto_provider, split_plain, StreamReader, StreamWriter,
};
use infinigpu_proto::vk_rpc::{VkRpcReq, VkRpcResp};
use infinigpu_proto::{
    is_loopback_host, parse_connection_uri, AuthAck, AuthHello, ClientKind, Frame, GpuRpcRequest,
    GpuRpcResponse, MsgType, ProtoError, VramReclaimAck, VramReclaimRequest,
};
use rustls::pki_types::ServerName;
use rustls::RootCertStore;
use std::fmt;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

const DEFAULT_HOST: &str = "127.0.0.1:9443";
const DEFAULT_PORT: u16 = 9443;
const DEFAULT_VM_ID: &str = "infinigpu-guest";
const IO_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug)]
pub enum IcdError {
    Proto(ProtoError),
    Io(std::io::Error),
    Serde(serde_json::Error),
    AuthRejected(String),
    UnexpectedResponse(String),
    HostError { vk_result: i32, message: String },
}

impl fmt::Display for IcdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Proto(e) => write!(f, "protocol error: {e}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Serde(e) => write!(f, "JSON error: {e}"),
            Self::AuthRejected(msg) => write!(f, "authentication rejected: {msg}"),
            Self::UnexpectedResponse(msg) => write!(f, "unexpected RPC response: {msg}"),
            Self::HostError { vk_result, message } => {
                write!(f, "host RPC error (VkResult={vk_result}): {message}")
            }
        }
    }
}

impl std::error::Error for IcdError {}

impl From<ProtoError> for IcdError {
    fn from(e: ProtoError) -> Self {
        Self::Proto(e)
    }
}

impl From<infinigpu_proto::vk_rpc::VkCodecError> for IcdError {
    fn from(e: infinigpu_proto::vk_rpc::VkCodecError) -> Self {
        Self::Proto(ProtoError::from(e))
    }
}

impl From<std::io::Error> for IcdError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for IcdError {
    fn from(e: serde_json::Error) -> Self {
        Self::Serde(e)
    }
}

fn parse_env_bool(name: &str) -> Option<bool> {
    let raw = std::env::var(name).ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn split_host_from_addr(addr: &str) -> String {
    if let Some(rest) = addr.strip_prefix('[') {
        if let Some((host, _)) = rest.split_once(']') {
            return host.to_string();
        }
    }
    if let Some((host, _)) = addr.rsplit_once(':') {
        host.to_string()
    } else {
        addr.to_string()
    }
}

fn build_tls_client_config() -> Result<Arc<rustls::ClientConfig>, std::io::Error> {
    static CACHED: OnceLock<Result<Arc<rustls::ClientConfig>, String>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            ensure_crypto_provider();
            let mut root_store = RootCertStore::empty();
            let cert_res = rustls_native_certs::load_native_certs();
            for cert in cert_res.certs {
                let _ = root_store.add(cert);
            }
            if root_store.is_empty() && !cert_res.errors.is_empty() {
                return Err(format!(
                    "failed to load native root certificates: {:?}",
                    cert_res.errors
                ));
            }
            #[allow(deprecated)]
            let cfg = rustls::ClientConfig::builder()
                .with_root_certificates(root_store)
                .with_no_client_auth();
            Ok(Arc::new(cfg))
        })
        .clone()
        .map_err(std::io::Error::other)
}

/// Parses a `cid:port` string for `INFINIGPU_ICD_VSOCK` (e.g. `2:9447` for `VMADDR_CID_HOST`).
pub fn parse_vsock_addr(raw: &str) -> Option<(u32, u32)> {
    let trimmed = raw.trim();
    let (cid_str, port_str) = trimmed.split_once(':')?;
    let cid = cid_str.trim().parse::<u32>().ok()?;
    let port = port_str.trim().parse::<u32>().ok()?;
    if port == 0 {
        return None;
    }
    Some((cid, port))
}

#[derive(Debug, Clone)]
pub struct RpcConfig {
    pub addr: String,
    pub host: String,
    pub ticket: String,
    pub vm_id: String,
    pub use_tls: bool,
    pub vsock: Option<(u32, u32)>,
    pub vram_min_mb: Option<u64>,
    pub vram_max_mb: Option<u64>,
}

impl RpcConfig {
    pub fn from_env() -> Self {
        let raw_host = std::env::var("INFINIGPU_HOST").unwrap_or_else(|_| DEFAULT_HOST.to_string());
        let env_ticket = std::env::var("INFINIGPU_TICKET").ok();
        let vm_id = std::env::var("INFINIGPU_VM_ID")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_VM_ID.to_string());

        let mut cfg = Self::parse(&raw_host, env_ticket.as_deref(), Some(&vm_id));
        if let Some(tls_override) = parse_env_bool("INFINIGPU_ICD_TLS") {
            cfg.use_tls = tls_override;
        }
        cfg.vsock = std::env::var("INFINIGPU_ICD_VSOCK")
            .ok()
            .as_deref()
            .and_then(parse_vsock_addr);
        cfg.vram_min_mb = std::env::var("INFINIGPU_VRAM_MIN_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok());
        cfg.vram_max_mb = std::env::var("INFINIGPU_VRAM_MAX_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok());
        cfg
    }

    pub fn parse(raw_host: &str, ticket: Option<&str>, vm_id: Option<&str>) -> Self {
        let trimmed = raw_host.trim();
        let is_infinibay_uri = trimmed.starts_with("infinibay://");
        let (addr, host, uri_ticket, uri_vm) =
            if is_infinibay_uri || trimmed.starts_with("infinigpu://") {
                match parse_connection_uri(trimmed) {
                    Ok(u) => {
                        let addr = if u.host.contains(':') && !u.host.starts_with('[') {
                            format!("[{}]:{}", u.host, u.port)
                        } else {
                            format!("{}:{}", u.host, u.port)
                        };
                        (
                            addr,
                            u.host,
                            Some(u.ticket),
                            u.vm_id.filter(|s| !s.is_empty()),
                        )
                    }
                    Err(_) => (
                        DEFAULT_HOST.to_string(),
                        "127.0.0.1".to_string(),
                        None,
                        None,
                    ),
                }
            } else if trimmed.is_empty() {
                (
                    DEFAULT_HOST.to_string(),
                    "127.0.0.1".to_string(),
                    None,
                    None,
                )
            } else if trimmed.starts_with('[') {
                if trimmed.contains("]:") {
                    (
                        trimmed.to_string(),
                        split_host_from_addr(trimmed),
                        None,
                        None,
                    )
                } else {
                    (
                        format!("{trimmed}:{DEFAULT_PORT}"),
                        trimmed.trim_matches(&['[', ']'][..]).to_string(),
                        None,
                        None,
                    )
                }
            } else if trimmed.contains(':') {
                (
                    trimmed.to_string(),
                    split_host_from_addr(trimmed),
                    None,
                    None,
                )
            } else {
                (
                    format!("{trimmed}:{DEFAULT_PORT}"),
                    trimmed.to_string(),
                    None,
                    None,
                )
            };

        let resolved_ticket = ticket
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| uri_ticket.filter(|s| !s.is_empty()))
            .unwrap_or_default();

        let resolved_vm_id = vm_id
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .or(uri_vm)
            .unwrap_or_else(|| DEFAULT_VM_ID.to_string());

        // Default to TLS only for non-loopback `infinibay://` URIs; keep plaintext default for
        // loopback, `INFINIGPU_INTERNAL_BIND`, plain `host:port`, and legacy `infinigpu://`.
        let use_tls = is_infinibay_uri && !is_loopback_host(&host);

        Self {
            addr,
            host,
            ticket: resolved_ticket,
            vm_id: resolved_vm_id,
            use_tls,
            vsock: None,
            vram_min_mb: None,
            vram_max_mb: None,
        }
    }
}

#[cfg(target_os = "linux")]
mod vsock {
    use std::ffi::{c_int, c_long, c_void};
    use std::io::{self, Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::time::Duration;

    const AF_VSOCK: c_int = 40;
    const SOCK_STREAM: c_int = 1;
    const SOCK_CLOEXEC: c_int = 0o200_0000;
    const SOL_SOCKET: c_int = 1;
    const SO_RCVTIMEO: c_int = 20;
    const SO_SNDTIMEO: c_int = 21;
    const SHUT_RDWR: c_int = 2;

    #[repr(C)]
    struct SockAddrVm {
        svm_family: u16,
        svm_reserved1: u16,
        svm_port: u32,
        svm_cid: u32,
        svm_flags: u8,
        svm_zero: [u8; 3],
    }

    #[repr(C)]
    struct TimeVal {
        tv_sec: c_long,
        tv_usec: c_long,
    }

    extern "C" {
        fn socket(domain: c_int, ty: c_int, protocol: c_int) -> c_int;
        fn connect(fd: c_int, addr: *const c_void, len: u32) -> c_int;
        fn setsockopt(
            fd: c_int,
            level: c_int,
            optname: c_int,
            optval: *const c_void,
            optlen: u32,
        ) -> c_int;
        fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
        fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
        fn shutdown(fd: c_int, how: c_int) -> c_int;
    }

    /// Minimal `OwnedFd`-backed Linux `AF_VSOCK` stream implementing `Read` and `Write`.
    pub(super) struct VsockStream {
        fd: OwnedFd,
    }

    impl VsockStream {
        pub(super) fn connect(cid: u32, port: u32) -> io::Result<Self> {
            let raw_fd = unsafe { socket(AF_VSOCK, SOCK_STREAM | SOCK_CLOEXEC, 0) };
            if raw_fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `raw_fd` is a newly created valid socket descriptor.
            let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            let addr = SockAddrVm {
                svm_family: AF_VSOCK as u16,
                svm_reserved1: 0,
                svm_port: port,
                svm_cid: cid,
                svm_flags: 0,
                svm_zero: [0; 3],
            };
            loop {
                let rc = unsafe {
                    connect(
                        fd.as_raw_fd(),
                        (&addr as *const SockAddrVm).cast::<c_void>(),
                        std::mem::size_of::<SockAddrVm>() as u32,
                    )
                };
                if rc == 0 {
                    break;
                }
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            Ok(Self { fd })
        }

        pub(super) fn try_clone(&self) -> io::Result<Self> {
            Ok(Self {
                fd: self.fd.try_clone()?,
            })
        }

        pub(super) fn set_timeout(&self, opt: c_int, dur: Option<Duration>) -> io::Result<()> {
            let tv = match dur {
                Some(d) => TimeVal {
                    tv_sec: d.as_secs() as c_long,
                    tv_usec: d.subsec_micros() as c_long,
                },
                None => TimeVal {
                    tv_sec: 0,
                    tv_usec: 0,
                },
            };
            let rc = unsafe {
                setsockopt(
                    self.fd.as_raw_fd(),
                    SOL_SOCKET,
                    opt,
                    (&tv as *const TimeVal).cast::<c_void>(),
                    std::mem::size_of::<TimeVal>() as u32,
                )
            };
            if rc < 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        pub(super) fn set_read_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
            self.set_timeout(SO_RCVTIMEO, dur)
        }

        pub(super) fn set_write_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
            self.set_timeout(SO_SNDTIMEO, dur)
        }
    }

    impl Drop for VsockStream {
        fn drop(&mut self) {
            unsafe {
                shutdown(self.fd.as_raw_fd(), SHUT_RDWR);
            }
        }
    }

    impl Read for VsockStream {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            loop {
                let n = unsafe { read(self.fd.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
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
                let n = unsafe { write(self.fd.as_raw_fd(), buf.as_ptr().cast(), buf.len()) };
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
}

enum RpcReader {
    Tcp(StreamReader),
    #[cfg(target_os = "linux")]
    Vsock(vsock::VsockStream),
}

impl RpcReader {
    fn set_read_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        match self {
            Self::Tcp(r) => r.set_read_timeout(dur),
            #[cfg(target_os = "linux")]
            Self::Vsock(v) => v.set_read_timeout(dur),
        }
    }
}

impl Read for RpcReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(r) => r.read(buf),
            #[cfg(target_os = "linux")]
            Self::Vsock(v) => v.read(buf),
        }
    }
}

enum RpcWriter {
    Tcp(StreamWriter),
    #[cfg(target_os = "linux")]
    Vsock(vsock::VsockStream),
}

impl RpcWriter {
    fn set_write_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        match self {
            Self::Tcp(w) => w.set_write_timeout(dur),
            #[cfg(target_os = "linux")]
            Self::Vsock(v) => v.set_write_timeout(dur),
        }
    }
}

impl Write for RpcWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(w) => w.write(buf),
            #[cfg(target_os = "linux")]
            Self::Vsock(v) => v.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Tcp(w) => w.flush(),
            #[cfg(target_os = "linux")]
            Self::Vsock(v) => v.flush(),
        }
    }
}

struct RpcConn {
    reader: RpcReader,
    writer: RpcWriter,
    next_seq: u32,
    #[allow(dead_code)]
    ack: AuthAck,
}

impl RpcConn {
    fn alloc_seq(&mut self) -> u32 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        seq
    }
}

struct RpcInner {
    config: Option<RpcConfig>,
    conn: Option<RpcConn>,
}

pub struct RpcClient {
    inner: Mutex<RpcInner>,
}

impl RpcClient {
    pub fn new(config: Option<RpcConfig>) -> Self {
        Self {
            inner: Mutex::new(RpcInner { config, conn: None }),
        }
    }

    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<RpcClient> = OnceLock::new();
        GLOBAL.get_or_init(|| RpcClient::new(None))
    }

    /// Overrides the RPC endpoint configuration and resets any active TCP/TLS session.
    pub fn reconfigure(&self, config: RpcConfig) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.config = Some(config);
            guard.conn = None;
        }
    }

    /// Clears explicit configuration so the next call re-reads environment variables.
    pub fn reset_to_env(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.config = None;
            guard.conn = None;
        }
    }

    fn with_conn<T, F>(&self, mut f: F) -> Result<T, IcdError>
    where
        F: FnMut(&mut RpcConn) -> Result<T, IcdError>,
    {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let cfg = guard.config.clone().unwrap_or_else(RpcConfig::from_env);

        for attempt in 0..2 {
            if guard.conn.is_none() {
                guard.conn = Some(Self::connect_and_auth(&cfg)?);
            }
            let Some(conn) = guard.conn.as_mut() else {
                return Err(IcdError::UnexpectedResponse(
                    "connection not initialized".into(),
                ));
            };
            match f(conn) {
                Ok(resp) => return Ok(resp),
                Err(e) => {
                    guard.conn = None;
                    if attempt == 1 {
                        return Err(e);
                    }
                }
            }
        }
        Err(IcdError::UnexpectedResponse(
            "RPC retry loop exhausted".into(),
        ))
    }

    /// Sends a legacy JSON `GpuRpcRequest` over the persistent connection and waits for
    /// the matching `GpuRpcResponse`. Automatically reconnects once on broken pipe/EOF.
    pub fn call(&self, req: &GpuRpcRequest) -> Result<GpuRpcResponse, IcdError> {
        self.with_conn(|conn| Self::send_and_recv_json(conn, req))
    }

    /// Sends a compact binary `VkRpcReq` (`MsgType::GpuVkBinReq`) and waits for
    /// the matching `VkRpcResp` (`MsgType::GpuVkBinResp`).
    pub fn call_vk_bin(&self, req: &VkRpcReq) -> Result<VkRpcResp, IcdError> {
        let payload = req.encode()?;
        self.with_conn(|conn| Self::send_and_recv_bin(conn, &payload))
    }

    /// Requests elastic VRAM expansion for `context_id` up to `target_mb`.
    pub fn request_vram(&self, context_id: u64, target_mb: u64) -> Result<GpuRpcResponse, IcdError> {
        self.call(&GpuRpcRequest::RequestVram {
            context_id,
            target_mb,
        })
    }

    /// Cooperatively releases unused burst VRAM for `context_id` back toward `target_mb`.
    pub fn release_vram(&self, context_id: u64, target_mb: u64) -> Result<GpuRpcResponse, IcdError> {
        self.call(&GpuRpcRequest::ReleaseVram {
            context_id,
            target_mb,
        })
    }

    fn connect_and_auth(cfg: &RpcConfig) -> Result<RpcConn, IcdError> {
        let (mut reader, mut writer) = Self::open_transport(cfg)?;
        let _ = reader.set_read_timeout(Some(IO_TIMEOUT));
        let _ = writer.set_write_timeout(Some(IO_TIMEOUT));

        let hello = AuthHello {
            ticket: cfg.ticket.clone(),
            client_kind: ClientKind::GuestIcd,
            vm_id: cfg.vm_id.clone(),
            preferred_gpu: None,
            preferred_codec: None,
            width: None,
            height: None,
            fps: None,
            vram_min_mb: cfg.vram_min_mb,
            vram_max_mb: cfg.vram_max_mb,
            session_token: None,
        };
        let frame = Frame::json(MsgType::AuthHello, 1, &hello)?;
        frame.write_to(&mut writer)?;

        let ack_frame = Frame::read_from(&mut reader)?;
        if ack_frame.msg_type != MsgType::AuthAck {
            return Err(IcdError::UnexpectedResponse(format!(
                "expected AuthAck, got {:?}",
                ack_frame.msg_type
            )));
        }
        let ack: AuthAck = serde_json::from_slice(&ack_frame.payload)?;
        if !ack.ok {
            return Err(IcdError::AuthRejected(
                ack.error
                    .unwrap_or_else(|| "host rejected GuestIcd authentication".to_string()),
            ));
        }

        Ok(RpcConn {
            reader,
            writer,
            next_seq: 2,
            ack,
        })
    }

    fn open_transport(cfg: &RpcConfig) -> Result<(RpcReader, RpcWriter), IcdError> {
        #[cfg(target_os = "linux")]
        if let Some((cid, port)) = cfg.vsock {
            let rx = vsock::VsockStream::connect(cid, port)?;
            let tx = rx.try_clone()?;
            return Ok((RpcReader::Vsock(rx), RpcWriter::Vsock(tx)));
        }

        let stream = TcpStream::connect(&cfg.addr)?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
        let _ = stream.set_write_timeout(Some(IO_TIMEOUT));

        let (reader, writer) = if cfg.use_tls {
            let tls_cfg = build_tls_client_config()?;
            let host_clean = cfg
                .host
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .unwrap_or(&cfg.host)
                .to_string();
            let server_name = ServerName::try_from(host_clean).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("invalid TLS server name '{}'", cfg.host),
                )
            })?;
            let tls_conn = rustls::ClientConnection::new(tls_cfg, server_name)
                .map_err(std::io::Error::other)?;
            let (r, w, _ver) =
                complete_handshake_and_split(stream, rustls::Connection::Client(tls_conn))?;
            (StreamReader::Tls(r), StreamWriter::Tls(w))
        } else {
            split_plain(stream)?
        };
        Ok((RpcReader::Tcp(reader), RpcWriter::Tcp(writer)))
    }

    fn handle_control_frame(conn: &mut RpcConn, frame: &Frame) -> Result<bool, IcdError> {
        match frame.msg_type {
            MsgType::VramReclaimRequest => {
                if let Ok(reclaim_req) =
                    serde_json::from_slice::<VramReclaimRequest>(&frame.payload)
                {
                    let ack = VramReclaimAck {
                        context_id: reclaim_req.context_id,
                        released_mb: reclaim_req.reclaim_mb,
                        new_current_mb: reclaim_req.target_mb,
                    };
                    let ack_frame = Frame::json(MsgType::VramReclaimAck, frame.seq, &ack)?;
                    ack_frame.write_to(&mut conn.writer)?;
                }
                Ok(true)
            }
            MsgType::Pong => Ok(true),
            _ => Ok(false),
        }
    }

    fn send_and_recv_json(
        conn: &mut RpcConn,
        req: &GpuRpcRequest,
    ) -> Result<GpuRpcResponse, IcdError> {
        let seq = conn.alloc_seq();
        let frame = Frame::json(MsgType::GpuRpcRequest, seq, req)?;
        frame.write_to(&mut conn.writer)?;

        loop {
            let resp_frame = Frame::read_from(&mut conn.reader)?;
            if resp_frame.msg_type == MsgType::GpuRpcResponse {
                let resp: GpuRpcResponse = serde_json::from_slice(&resp_frame.payload)?;
                return Ok(resp);
            }
            if !Self::handle_control_frame(conn, &resp_frame)? {
                return Err(IcdError::UnexpectedResponse(format!(
                    "expected GpuRpcResponse, got {:?}",
                    resp_frame.msg_type
                )));
            }
        }
    }

    fn send_and_recv_bin(conn: &mut RpcConn, payload: &[u8]) -> Result<VkRpcResp, IcdError> {
        let seq = conn.alloc_seq();
        let frame = Frame::new(MsgType::GpuVkBinReq, seq, payload.to_vec());
        frame.write_to(&mut conn.writer)?;

        loop {
            let resp_frame = Frame::read_from(&mut conn.reader)?;
            if resp_frame.msg_type == MsgType::GpuVkBinResp {
                return Ok(VkRpcResp::decode(&resp_frame.payload)?);
            }
            if !Self::handle_control_frame(conn, &resp_frame)? {
                return Err(IcdError::UnexpectedResponse(format!(
                    "expected GpuVkBinResp, got {:?}",
                    resp_frame.msg_type
                )));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_vsock_addr_valid_and_invalid() {
        assert_eq!(parse_vsock_addr("2:9447"), Some((2, 9447)));
        assert_eq!(parse_vsock_addr(" 2 : 1234 "), Some((2, 1234)));
        assert_eq!(parse_vsock_addr("4294967295:9447"), Some((u32::MAX, 9447)));
        assert_eq!(parse_vsock_addr("2:0"), None);
        assert_eq!(parse_vsock_addr(""), None);
        assert_eq!(parse_vsock_addr("2"), None);
        assert_eq!(parse_vsock_addr("abc:9447"), None);
        assert_eq!(parse_vsock_addr("2:abc"), None);
        assert_eq!(parse_vsock_addr("2:9447:extra"), None);
    }

    #[test]
    fn rpc_config_parse_ipv6_uris_and_tls_defaults() {
        let c_empty = RpcConfig::parse("", None, None);
        assert_eq!(c_empty.addr, DEFAULT_HOST);
        assert_eq!(c_empty.host, "127.0.0.1");
        assert!(!c_empty.use_tls);

        let c_ipv6 = RpcConfig::parse("[::1]", Some("tok"), Some("vm-ipv6"));
        assert_eq!(c_ipv6.addr, "[::1]:9443");
        assert_eq!(c_ipv6.host, "::1");
        assert_eq!(c_ipv6.ticket, "tok");
        assert_eq!(c_ipv6.vm_id, "vm-ipv6");
        assert!(!c_ipv6.use_tls);

        let c_ipv6_port = RpcConfig::parse("[2001:db8::1]:9500", None, None);
        assert_eq!(c_ipv6_port.addr, "[2001:db8::1]:9500");
        assert_eq!(c_ipv6_port.host, "2001:db8::1");

        let c_plain_host = RpcConfig::parse("gpu.internal", None, None);
        assert_eq!(c_plain_host.addr, "gpu.internal:9443");
        assert_eq!(c_plain_host.host, "gpu.internal");
        assert!(!c_plain_host.use_tls);

        let c_remote_uri = RpcConfig::parse(
            "infinibay://connect?host=gpu.example.com&port=9443&vm=vm-rem&ticket=t123",
            None,
            None,
        );
        assert!(c_remote_uri.use_tls);
        assert_eq!(c_remote_uri.addr, "gpu.example.com:9443");
        assert_eq!(c_remote_uri.ticket, "t123");
        assert_eq!(c_remote_uri.vm_id, "vm-rem");

        let c_loopback_uri = RpcConfig::parse(
            "infinibay://connect?host=localhost&port=9443&vm=vm-loc&ticket=t123",
            None,
            None,
        );
        assert!(!c_loopback_uri.use_tls);

        let c_legacy = RpcConfig::parse("infinigpu://tok@10.0.0.2:9444/vm-leg", None, None);
        assert!(!c_legacy.use_tls);
        assert_eq!(c_legacy.addr, "10.0.0.2:9444");
        assert_eq!(c_legacy.ticket, "tok");
        assert_eq!(c_legacy.vm_id, "vm-leg");
    }

    #[test]
    fn rpc_client_reconnects_once_and_handles_vram_reclaim_and_auth_reject() {
        use infinigpu_proto::VideoCodec;
        use std::net::TcpListener;
        use std::thread;

        let make_ack = |ok: bool, err: Option<&str>| AuthAck {
            ok,
            session_id: "vk-s1".into(),
            gpu_index: 0,
            gpu_name: "Mock GPU".into(),
            render_node: "/dev/dri/renderD128".into(),
            vram_quota_mb: 8192,
            vram_min_mb: 1024,
            vram_max_mb: 8192,
            vram_current_mb: 1024,
            codec: VideoCodec::H264,
            width: 1920,
            height: 1080,
            fps: 60,
            error: err.map(str::to_string),
            session_token: None,
        };

        // 1. Auth rejection
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a1 = l1.local_addr().unwrap();
        let t1 = thread::spawn(move || {
            let (mut s, _) = l1.accept().unwrap();
            let h = Frame::read_from(&mut s).unwrap();
            Frame::json(MsgType::AuthAck, h.seq, &make_ack(false, Some("denied")))
                .unwrap()
                .write_to(&mut s)
                .unwrap();
        });
        let client = RpcClient::new(Some(RpcConfig::parse(&a1.to_string(), Some("bad"), Some("vm"))));
        let err = client.call(&GpuRpcRequest::GetTelemetry).unwrap_err();
        assert!(matches!(err, IcdError::AuthRejected(m) if m.contains("denied")));
        t1.join().unwrap();

        // 2. First connection drops on first request -> client automatically reconnects once,
        // handles interleaved VramReclaimRequest & Pong, then returns response.
        let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a2 = l2.local_addr().unwrap();
        let t2 = thread::spawn(move || {
            // Attempt 1: accept auth, then drop socket before replying to request
            let (mut s1, _) = l2.accept().unwrap();
            let h1 = Frame::read_from(&mut s1).unwrap();
            Frame::json(MsgType::AuthAck, h1.seq, &make_ack(true, None))
                .unwrap()
                .write_to(&mut s1)
                .unwrap();
            let _req1 = Frame::read_from(&mut s1).unwrap();
            drop(s1);

            // Attempt 2: accept auth, send VramReclaimRequest + Pong, then real VkRpcResp
            let (mut s2, _) = l2.accept().unwrap();
            let h2 = Frame::read_from(&mut s2).unwrap();
            Frame::json(MsgType::AuthAck, h2.seq, &make_ack(true, None))
                .unwrap()
                .write_to(&mut s2)
                .unwrap();
            let req2 = Frame::read_from(&mut s2).unwrap();
            assert_eq!(req2.msg_type, MsgType::GpuVkBinReq);

            let reclaim = VramReclaimRequest {
                context_id: 9,
                current_mb: 4096,
                target_mb: 2048,
                reclaim_mb: 2048,
                urgency: 2,
            };
            Frame::json(MsgType::VramReclaimRequest, 50, &reclaim)
                .unwrap()
                .write_to(&mut s2)
                .unwrap();
            let rack_f = Frame::read_from(&mut s2).unwrap();
            assert_eq!(rack_f.msg_type, MsgType::VramReclaimAck);
            let rack: VramReclaimAck = serde_json::from_slice(&rack_f.payload).unwrap();
            assert_eq!(rack.released_mb, 2048);

            Frame::new(MsgType::Pong, 51, vec![]).write_to(&mut s2).unwrap();
            VkRpcResp::Ok
                .encode_frame(req2.seq)
                .unwrap()
                .write_to(&mut s2)
                .unwrap();

            // Also handle request_vram and release_vram JSON RPCs
            for _ in 0..2 {
                let jf = Frame::read_from(&mut s2).unwrap();
                assert_eq!(jf.msg_type, MsgType::GpuRpcRequest);
                Frame::json(MsgType::GpuRpcResponse, jf.seq, &GpuRpcResponse::Ok { exec_us: 1 })
                    .unwrap()
                    .write_to(&mut s2)
                    .unwrap();
            }
        });

        client.reconfigure(RpcConfig::parse(&a2.to_string(), Some("ok"), Some("vm")));
        let resp = client
            .call_vk_bin(&VkRpcReq::DeviceWaitIdle { context_id: 1 })
            .unwrap();
        assert_eq!(resp, VkRpcResp::Ok);
        assert!(matches!(
            client.request_vram(1, 2048).unwrap(),
            GpuRpcResponse::Ok { .. }
        ));
        assert!(matches!(
            client.release_vram(1, 1024).unwrap(),
            GpuRpcResponse::Ok { .. }
        ));
        client.reset_to_env();
        t2.join().unwrap();
    }
}
