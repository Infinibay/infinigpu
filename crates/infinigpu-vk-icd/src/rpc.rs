//! Persistent thread-safe TCP_NODELAY RPC client for `infinigpu-host`.

use infinigpu_proto::{
    parse_infinigpu_uri, AuthAck, AuthHello, ClientKind, Frame, GpuRpcRequest, GpuRpcResponse,
    MsgType, ProtoError, VramReclaimAck, VramReclaimRequest,
};
use std::fmt;
use std::net::TcpStream;
use std::sync::{Mutex, OnceLock};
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

#[derive(Debug, Clone)]
pub struct RpcConfig {
    pub addr: String,
    pub ticket: String,
    pub vm_id: String,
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
        let (addr, uri_ticket) = if trimmed.starts_with("infinigpu://") {
            match parse_infinigpu_uri(trimmed) {
                Ok(u) => (format!("{}:{}", u.host, u.port), Some(u.ticket)),
                Err(_) => (DEFAULT_HOST.to_string(), None),
            }
        } else if trimmed.is_empty() {
            (DEFAULT_HOST.to_string(), None)
        } else if trimmed.contains(':') {
            (trimmed.to_string(), None)
        } else {
            (format!("{trimmed}:{DEFAULT_PORT}"), None)
        };

        let resolved_ticket = ticket
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| uri_ticket.filter(|s| !s.is_empty()))
            .unwrap_or_default();

        let resolved_vm_id = vm_id
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| DEFAULT_VM_ID.to_string());

        Self {
            addr,
            ticket: resolved_ticket,
            vm_id: resolved_vm_id,
            vram_min_mb: None,
            vram_max_mb: None,
        }
    }
}

struct RpcConn {
    stream: TcpStream,
    next_seq: u32,
    #[allow(dead_code)]
    ack: AuthAck,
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

    /// Overrides the RPC endpoint configuration and resets any active TCP session.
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

    /// Sends a `GpuRpcRequest` over the persistent TCP_NODELAY connection and waits for
    /// the matching `GpuRpcResponse`. Automatically reconnects once on broken pipe/EOF.
    pub fn call(&self, req: &GpuRpcRequest) -> Result<GpuRpcResponse, IcdError> {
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
            match Self::send_and_recv(conn, req) {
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
        let mut stream = TcpStream::connect(&cfg.addr)?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
        let _ = stream.set_write_timeout(Some(IO_TIMEOUT));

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
        };
        let frame = Frame::json(MsgType::AuthHello, 1, &hello)?;
        frame.write_to(&mut stream)?;

        let ack_frame = Frame::read_from(&mut stream)?;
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
            stream,
            next_seq: 2,
            ack,
        })
    }

    fn send_and_recv(conn: &mut RpcConn, req: &GpuRpcRequest) -> Result<GpuRpcResponse, IcdError> {
        let seq = conn.next_seq;
        conn.next_seq = conn.next_seq.wrapping_add(1).max(1);

        let frame = Frame::json(MsgType::GpuRpcRequest, seq, req)?;
        frame.write_to(&mut conn.stream)?;

        loop {
            let resp_frame = Frame::read_from(&mut conn.stream)?;
            match resp_frame.msg_type {
                MsgType::GpuRpcResponse => {
                    let resp: GpuRpcResponse = serde_json::from_slice(&resp_frame.payload)?;
                    return Ok(resp);
                }
                MsgType::VramReclaimRequest => {
                    if let Ok(reclaim_req) =
                        serde_json::from_slice::<VramReclaimRequest>(&resp_frame.payload)
                    {
                        let ack = VramReclaimAck {
                            context_id: reclaim_req.context_id,
                            released_mb: reclaim_req.reclaim_mb,
                            new_current_mb: reclaim_req.target_mb,
                        };
                        let ack_frame = Frame::json(MsgType::VramReclaimAck, resp_frame.seq, &ack)?;
                        ack_frame.write_to(&mut conn.stream)?;
                    }
                    continue;
                }
                MsgType::Pong => continue,
                other => {
                    return Err(IcdError::UnexpectedResponse(format!(
                        "expected GpuRpcResponse, got {other:?}"
                    )));
                }
            }
        }
    }
}
