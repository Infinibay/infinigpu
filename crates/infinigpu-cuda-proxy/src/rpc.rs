//! Lightweight persistent thread-safe binary RPC client for `infinigpu-host`
//! (`ClientKind::GuestIcd`) supporting Linux `AF_VSOCK` and TCP transports.

use infinigpu_proto::cuda_rpc::{CudaRpcReq, CudaRpcResp};
use infinigpu_proto::vk_rpc::VkCodecError;
use infinigpu_proto::{
    parse_connection_uri, AuthAck, AuthHello, ClientKind, Frame, MsgType, ProtoError,
    VramReclaimAck, VramReclaimRequest, PRE_AUTH_MAX_PAYLOAD_LEN,
};
use std::fmt;
use std::io::{self, IoSlice, Read, Write};
use std::net::TcpStream;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

const DEFAULT_ADDR: &str = "127.0.0.1:9443";
const DEFAULT_PORT: u16 = 9443;
const DEFAULT_VM_ID: &str = "infinigpu-guest";
const IO_TIMEOUT: Duration = Duration::from_secs(30);

/// Transport endpoint for connecting to `infinigpu-host`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Endpoint {
    /// Linux virtio-vsock (`cid:port`, e.g. `2:9447` for host CID `VMADDR_CID_HOST = 2`).
    Vsock { cid: u32, port: u32 },
    /// Plain TCP `host:port` (e.g. `127.0.0.1:9443` or internal bridge address).
    Tcp(String),
}

/// Configuration for [`RpcClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpcConfig {
    pub endpoint: Endpoint,
    pub ticket: String,
    pub vm_id: String,
    pub vram_min_mb: Option<u64>,
    pub vram_max_mb: Option<u64>,
}

impl RpcConfig {
    /// Reads RPC endpoint configuration from environment variables:
    /// 1. `INFINIGPU_ICD_VSOCK=cid:port` (Linux `AF_VSOCK`)
    /// 2. `INFINIGPU_ICD_URI` (`infinibay://...`, `infinigpu://...`, or `host:port`)
    /// 3. `INFINIGPU_ICD_ADDR` (`host:port` or URI)
    /// 4. `INFINIGPU_HOST` (fallback shared with `infinigpu-vk-icd`)
    /// 5. Default `127.0.0.1:9443`
    pub fn from_env() -> Self {
        let env_ticket = non_empty_env("INFINIGPU_TICKET");
        let env_vm_id = non_empty_env("INFINIGPU_VM_ID");
        let vram_min_mb = std::env::var("INFINIGPU_VRAM_MIN_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok());
        let vram_max_mb = std::env::var("INFINIGPU_VRAM_MAX_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok());

        if let Some(raw_vsock) = non_empty_env("INFINIGPU_ICD_VSOCK") {
            if let Some((cid, port)) = parse_vsock_addr(&raw_vsock) {
                return Self {
                    endpoint: Endpoint::Vsock { cid, port },
                    ticket: env_ticket.unwrap_or_default(),
                    vm_id: env_vm_id.unwrap_or_else(|| DEFAULT_VM_ID.to_string()),
                    vram_min_mb,
                    vram_max_mb,
                };
            }
        }

        let raw_addr = non_empty_env("INFINIGPU_ICD_URI")
            .or_else(|| non_empty_env("INFINIGPU_ICD_ADDR"))
            .or_else(|| non_empty_env("INFINIGPU_HOST"))
            .unwrap_or_else(|| DEFAULT_ADDR.to_string());

        let mut cfg = Self::parse_tcp(&raw_addr, env_ticket.as_deref(), env_vm_id.as_deref());
        cfg.vram_min_mb = vram_min_mb;
        cfg.vram_max_mb = vram_max_mb;
        cfg
    }

    /// Parses a TCP address or `infinibay://` / `infinigpu://` URI into an [`RpcConfig`].
    pub fn parse_tcp(raw: &str, ticket: Option<&str>, vm_id: Option<&str>) -> Self {
        let trimmed = raw.trim();
        let (addr, uri_ticket, uri_vm) =
            if trimmed.starts_with("infinibay://") || trimmed.starts_with("infinigpu://") {
                match parse_connection_uri(trimmed) {
                    Ok(u) => {
                        let addr = if u.host.contains(':') && !u.host.starts_with('[') {
                            format!("[{}]:{}", u.host, u.port)
                        } else {
                            format!("{}:{}", u.host, u.port)
                        };
                        (
                            addr,
                            Some(u.ticket),
                            u.vm_id.filter(|s| !s.trim().is_empty()),
                        )
                    }
                    Err(_) => (DEFAULT_ADDR.to_string(), None, None),
                }
            } else if trimmed.is_empty() {
                (DEFAULT_ADDR.to_string(), None, None)
            } else if trimmed.starts_with('[') {
                if trimmed.contains("]:") {
                    (trimmed.to_string(), None, None)
                } else {
                    (format!("{trimmed}:{DEFAULT_PORT}"), None, None)
                }
            } else if trimmed.contains(':') {
                (trimmed.to_string(), None, None)
            } else {
                (format!("{trimmed}:{DEFAULT_PORT}"), None, None)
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

        Self {
            endpoint: Endpoint::Tcp(addr),
            ticket: resolved_ticket,
            vm_id: resolved_vm_id,
            vram_min_mb: None,
            vram_max_mb: None,
        }
    }
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Parses `cid:port` (e.g. `2:9447`).
pub fn parse_vsock_addr(raw: &str) -> Option<(u32, u32)> {
    let (cid_s, port_s) = raw.trim().split_once(':')?;
    let cid = cid_s.trim().parse::<u32>().ok()?;
    let port = port_s.trim().parse::<u32>().ok()?;
    Some((cid, port))
}

#[derive(Debug)]
pub enum RpcError {
    Io(io::Error),
    Proto(ProtoError),
    Codec(VkCodecError),
    Serde(serde_json::Error),
    AuthRejected(String),
    UnexpectedResponse(String),
}

impl fmt::Display for RpcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Proto(e) => write!(f, "protocol error: {e}"),
            Self::Codec(e) => write!(f, "CUDA codec error: {e}"),
            Self::Serde(e) => write!(f, "JSON error: {e}"),
            Self::AuthRejected(msg) => write!(f, "authentication rejected: {msg}"),
            Self::UnexpectedResponse(msg) => write!(f, "unexpected RPC response: {msg}"),
        }
    }
}

impl std::error::Error for RpcError {}

impl From<io::Error> for RpcError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<ProtoError> for RpcError {
    fn from(e: ProtoError) -> Self {
        Self::Proto(e)
    }
}

impl From<VkCodecError> for RpcError {
    fn from(e: VkCodecError) -> Self {
        Self::Codec(e)
    }
}

impl From<serde_json::Error> for RpcError {
    fn from(e: serde_json::Error) -> Self {
        Self::Serde(e)
    }
}

#[cfg(target_os = "linux")]
mod vsock {
    use std::io::{self, Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::time::Duration;

    pub struct VsockStream(OwnedFd);

    impl VsockStream {
        pub fn connect(cid: u32, port: u32, timeout: Duration) -> io::Result<Self> {
            // SAFETY: libc::socket returns a valid fd or -1 with errno set.
            let raw_fd = unsafe { libc::socket(libc::AF_VSOCK, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0) };
            if raw_fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: raw_fd was just created and is owned exclusively by us.
            let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

            let tv = libc::timeval {
                tv_sec: timeout.as_secs() as libc::time_t,
                tv_usec: timeout.subsec_micros() as libc::suseconds_t,
            };
            // SAFETY: tv is a valid initialized timeval for the duration of setsockopt.
            unsafe {
                let _ = libc::setsockopt(
                    fd.as_raw_fd(),
                    libc::SOL_SOCKET,
                    libc::SO_RCVTIMEO,
                    (&tv as *const libc::timeval).cast(),
                    std::mem::size_of::<libc::timeval>() as libc::socklen_t,
                );
                let _ = libc::setsockopt(
                    fd.as_raw_fd(),
                    libc::SOL_SOCKET,
                    libc::SO_SNDTIMEO,
                    (&tv as *const libc::timeval).cast(),
                    std::mem::size_of::<libc::timeval>() as libc::socklen_t,
                );
            }

            // SAFETY: sockaddr_vm is a C POD struct; zero-init clears padding/reserved fields.
            let mut addr: libc::sockaddr_vm = unsafe { std::mem::zeroed() };
            addr.svm_family = libc::AF_VSOCK as libc::sa_family_t;
            addr.svm_port = port;
            addr.svm_cid = cid;

            loop {
                // SAFETY: addr is valid for the duration of connect.
                let rc = unsafe {
                    libc::connect(
                        fd.as_raw_fd(),
                        (&addr as *const libc::sockaddr_vm).cast::<libc::sockaddr>(),
                        std::mem::size_of::<libc::sockaddr_vm>() as libc::socklen_t,
                    )
                };
                if rc == 0 {
                    return Ok(Self(fd));
                }
                let err = io::Error::last_os_error();
                if err.kind() != io::ErrorKind::Interrupted {
                    return Err(err);
                }
            }
        }
    }

    impl Read for VsockStream {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            loop {
                // SAFETY: buf is valid for writing up to buf.len() bytes.
                let n = unsafe { libc::read(self.0.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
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
                // SAFETY: buf is valid for reading up to buf.len() bytes.
                let n = unsafe { libc::write(self.0.as_raw_fd(), buf.as_ptr().cast(), buf.len()) };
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

    impl Drop for VsockStream {
        fn drop(&mut self) {
            // SAFETY: best-effort shutdown before OwnedFd closes the descriptor.
            unsafe {
                let _ = libc::shutdown(self.0.as_raw_fd(), libc::SHUT_RDWR);
            }
        }
    }
}

enum Transport {
    Tcp(TcpStream),
    #[cfg(target_os = "linux")]
    Vsock(vsock::VsockStream),
}

impl Read for Transport {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(buf),
            #[cfg(target_os = "linux")]
            Self::Vsock(s) => s.read(buf),
        }
    }
}

impl Write for Transport {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(buf),
            #[cfg(target_os = "linux")]
            Self::Vsock(s) => s.write(buf),
        }
    }

    fn write_vectored(&mut self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write_vectored(bufs),
            #[cfg(target_os = "linux")]
            Self::Vsock(s) => {
                let first = bufs.iter().find(|b| !b.is_empty()).map_or(&[][..], |b| &**b);
                s.write(first)
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            #[cfg(target_os = "linux")]
            Self::Vsock(s) => s.flush(),
        }
    }
}

struct RpcConn {
    transport: Transport,
    next_seq: u32,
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

/// Persistent mutex-guarded CUDA RPC client.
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

    /// Overrides the endpoint configuration and drops any active connection.
    pub fn reconfigure(&self, config: RpcConfig) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.config = Some(config);
        guard.conn = None;
    }

    /// Clears explicit configuration so the next call reads environment variables.
    pub fn reset_to_env(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.config = None;
        guard.conn = None;
    }

    /// Closes any active connection without clearing the configuration.
    pub fn disconnect(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.conn = None;
    }

    /// Sends a [`CudaRpcReq`] and waits for the matching [`CudaRpcResp`].
    ///
    /// Does not silently reconnect mid-call on I/O failure because host-side CUDA
    /// handles (`ctx_id`, `device_ptr`, etc.) are scoped to the connection.
    pub fn call(&self, req: &CudaRpcReq) -> Result<CudaRpcResp, RpcError> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        if guard.conn.is_none() {
            let cfg = guard.config.clone().unwrap_or_else(RpcConfig::from_env);
            guard.conn = Some(Self::connect_and_auth(&cfg)?);
        }

        let conn = guard.conn.as_mut().expect("connection just initialized");
        let res = Self::send_and_recv(conn, req);
        if matches!(res, Err(RpcError::Io(_))) {
            guard.conn = None;
        }
        res
    }

    fn connect_and_auth(cfg: &RpcConfig) -> Result<RpcConn, RpcError> {
        let mut transport = match &cfg.endpoint {
            Endpoint::Tcp(addr) => {
                let stream = TcpStream::connect(addr)?;
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
                let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
                Transport::Tcp(stream)
            }
            Endpoint::Vsock { cid, port } => {
                #[cfg(target_os = "linux")]
                {
                    Transport::Vsock(vsock::VsockStream::connect(*cid, *port, IO_TIMEOUT)?)
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = (cid, port);
                    return Err(RpcError::Io(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "AF_VSOCK is only supported on Linux",
                    )));
                }
            }
        };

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
        let hello_frame = Frame::json(MsgType::AuthHello, 1, &hello)?;
        hello_frame.write_to(&mut transport)?;

        let ack_frame = Frame::read_from_limited(&mut transport, PRE_AUTH_MAX_PAYLOAD_LEN)?;
        if ack_frame.msg_type != MsgType::AuthAck {
            return Err(RpcError::UnexpectedResponse(format!(
                "expected AuthAck, got {:?}",
                ack_frame.msg_type
            )));
        }
        let ack: AuthAck = serde_json::from_slice(&ack_frame.payload)?;
        if !ack.ok {
            return Err(RpcError::AuthRejected(
                ack.error
                    .unwrap_or_else(|| "host rejected GuestIcd authentication".to_string()),
            ));
        }

        Ok(RpcConn {
            transport,
            next_seq: 2,
        })
    }

    fn send_and_recv(conn: &mut RpcConn, req: &CudaRpcReq) -> Result<CudaRpcResp, RpcError> {
        let seq = conn.alloc_seq();
        let frame = req.encode_frame(seq)?;
        frame.write_to(&mut conn.transport)?;

        loop {
            let resp_frame = Frame::read_from(&mut conn.transport)?;
            match resp_frame.msg_type {
                MsgType::CudaRpcResp => return Ok(CudaRpcResp::decode_frame(&resp_frame)?),
                MsgType::VramReclaimRequest => {
                    if let Ok(reclaim) =
                        serde_json::from_slice::<VramReclaimRequest>(&resp_frame.payload)
                    {
                        let ack = VramReclaimAck {
                            context_id: reclaim.context_id,
                            released_mb: reclaim.reclaim_mb,
                            new_current_mb: reclaim.target_mb,
                        };
                        let ack_frame = Frame::json(MsgType::VramReclaimAck, resp_frame.seq, &ack)?;
                        ack_frame.write_to(&mut conn.transport)?;
                    }
                }
                MsgType::Ping => {
                    let pong = Frame::new(MsgType::Pong, resp_frame.seq, Vec::new());
                    pong.write_to(&mut conn.transport)?;
                }
                MsgType::Pong => {}
                other => {
                    return Err(RpcError::UnexpectedResponse(format!(
                        "expected CudaRpcResp, got {other:?}"
                    )));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infinigpu_proto::VideoCodec;
    use std::net::TcpListener;
    use std::thread;

    fn sample_auth_ack(ok: bool, error: Option<&str>) -> AuthAck {
        AuthAck {
            ok,
            session_id: "sess-cuda".into(),
            gpu_index: 0,
            gpu_name: "Mock GPU".into(),
            render_node: "/dev/dri/renderD128".into(),
            vram_quota_mb: 4096,
            vram_min_mb: 512,
            vram_max_mb: 4096,
            vram_current_mb: 512,
            codec: VideoCodec::H264,
            width: 1920,
            height: 1080,
            fps: 60,
            error: error.map(str::to_string),
            session_token: None,
        }
    }

    #[test]
    fn parse_vsock_and_tcp_configs() {
        assert_eq!(parse_vsock_addr("2:9447"), Some((2, 9447)));
        assert_eq!(parse_vsock_addr(" 3 : 100 "), Some((3, 100)));
        assert_eq!(parse_vsock_addr(""), None);
        assert_eq!(parse_vsock_addr("2"), None);
        assert_eq!(parse_vsock_addr("bad:10"), None);
        assert_eq!(parse_vsock_addr("2:bad"), None);

        let c1 = RpcConfig::parse_tcp("10.0.0.5", None, None);
        assert_eq!(c1.endpoint, Endpoint::Tcp("10.0.0.5:9443".into()));
        assert_eq!(c1.vm_id, DEFAULT_VM_ID);

        let c2 = RpcConfig::parse_tcp("[::1]", Some("t1"), Some("vm1"));
        assert_eq!(c2.endpoint, Endpoint::Tcp("[::1]:9443".into()));
        assert_eq!(c2.ticket, "t1");
        assert_eq!(c2.vm_id, "vm1");

        let c3 = RpcConfig::parse_tcp("[::1]:9555", None, None);
        assert_eq!(c3.endpoint, Endpoint::Tcp("[::1]:9555".into()));

        let c4 = RpcConfig::parse_tcp("", None, None);
        assert_eq!(c4.endpoint, Endpoint::Tcp(DEFAULT_ADDR.into()));

        let c5 = RpcConfig::parse_tcp(
            "infinibay://connect?host=gpu.local&port=9445&vm=vm-uri&ticket=uri-tok",
            None,
            None,
        );
        assert_eq!(c5.endpoint, Endpoint::Tcp("gpu.local:9445".into()));
        assert_eq!(c5.ticket, "uri-tok");
        assert_eq!(c5.vm_id, "vm-uri");

        let c6 = RpcConfig::parse_tcp(
            "infinigpu://uri-tok@10.0.0.9:9448/vm-uri",
            Some("override-tok"),
            Some("override-vm"),
        );
        assert_eq!(c6.endpoint, Endpoint::Tcp("10.0.0.9:9448".into()));
        assert_eq!(c6.ticket, "override-tok");
        assert_eq!(c6.vm_id, "override-vm");

        let c7 = RpcConfig::parse_tcp("infinibay://bad-uri", None, None);
        assert_eq!(c7.endpoint, Endpoint::Tcp(DEFAULT_ADDR.into()));
    }

    #[test]
    fn rpc_error_display_and_conversions() {
        let e_io = RpcError::from(io::Error::new(io::ErrorKind::BrokenPipe, "pipe"));
        assert!(e_io.to_string().contains("I/O error"));
        let e_proto = RpcError::from(ProtoError::InvalidMagic);
        assert!(e_proto.to_string().contains("protocol error"));
        let e_codec = RpcError::from(VkCodecError::UnknownOpcode(0x99));
        assert!(e_codec.to_string().contains("CUDA codec error"));
        let e_auth = RpcError::AuthRejected("bad ticket".into());
        assert!(e_auth.to_string().contains("bad ticket"));
        let e_unexp = RpcError::UnexpectedResponse("wrong frame".into());
        assert!(e_unexp.to_string().contains("wrong frame"));
    }

    #[test]
    fn rpc_client_handles_ping_vram_reclaim_auth_rejection_and_disconnect() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let reject_srv = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let hello = Frame::read_from(&mut s).unwrap();
            assert_eq!(hello.msg_type, MsgType::AuthHello);
            let ack = sample_auth_ack(false, Some("invalid scope"));
            Frame::json(MsgType::AuthAck, hello.seq, &ack)
                .unwrap()
                .write_to(&mut s)
                .unwrap();
        });
        let client = RpcClient::new(Some(RpcConfig {
            endpoint: Endpoint::Tcp(addr.to_string()),
            ticket: "bad".into(),
            vm_id: "vm-1".into(),
            vram_min_mb: Some(512),
            vram_max_mb: Some(2048),
        }));
        let err = client.call(&CudaRpcReq::DriverGetVersion).unwrap_err();
        assert!(matches!(err, RpcError::AuthRejected(msg) if msg.contains("invalid scope")));
        reject_srv.join().unwrap();

        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let ctrl_srv = thread::spawn(move || {
            let (mut s, _) = listener2.accept().unwrap();
            let hello = Frame::read_from(&mut s).unwrap();
            Frame::json(MsgType::AuthAck, hello.seq, &sample_auth_ack(true, None))
                .unwrap()
                .write_to(&mut s)
                .unwrap();

            let req_frame = Frame::read_from(&mut s).unwrap();
            assert_eq!(
                CudaRpcReq::decode_frame(&req_frame).unwrap(),
                CudaRpcReq::DriverGetVersion
            );

            Frame::new(MsgType::Ping, 99, vec![]).write_to(&mut s).unwrap();
            let pong = Frame::read_from(&mut s).unwrap();
            assert_eq!(pong.msg_type, MsgType::Pong);
            assert_eq!(pong.seq, 99);

            let reclaim = VramReclaimRequest {
                context_id: 5,
                current_mb: 2048,
                target_mb: 1024,
                reclaim_mb: 1024,
                urgency: 1,
            };
            Frame::json(MsgType::VramReclaimRequest, 100, &reclaim)
                .unwrap()
                .write_to(&mut s)
                .unwrap();
            let ack_frame = Frame::read_from(&mut s).unwrap();
            assert_eq!(ack_frame.msg_type, MsgType::VramReclaimAck);
            let rack: VramReclaimAck = serde_json::from_slice(&ack_frame.payload).unwrap();
            assert_eq!(rack.context_id, 5);
            assert_eq!(rack.released_mb, 1024);
            assert_eq!(rack.new_current_mb, 1024);

            Frame::new(MsgType::Pong, 101, vec![]).write_to(&mut s).unwrap();
            CudaRpcResp::DriverVersion { version: 12040 }
                .encode_frame(req_frame.seq)
                .unwrap()
                .write_to(&mut s)
                .unwrap();

            let req2 = Frame::read_from(&mut s).unwrap();
            Frame::new(MsgType::CursorShape, req2.seq, vec![])
                .write_to(&mut s)
                .unwrap();
        });

        client.reconfigure(RpcConfig {
            endpoint: Endpoint::Tcp(addr2.to_string()),
            ticket: "ok".into(),
            vm_id: "vm-1".into(),
            vram_min_mb: None,
            vram_max_mb: None,
        });
        assert_eq!(
            client.call(&CudaRpcReq::DriverGetVersion).unwrap(),
            CudaRpcResp::DriverVersion { version: 12040 }
        );
        let unexp = client.call(&CudaRpcReq::DeviceGetCount).unwrap_err();
        assert!(matches!(unexp, RpcError::UnexpectedResponse(_)));
        client.disconnect();
        client.reset_to_env();
        ctrl_srv.join().unwrap();
    }
}
