use crate::audio::AudioPlayer;
use crate::cli::ClientConfig;
use crate::stats::{validate_video_packet, ComputeVerifyReport, SessionMetrics};
use infinigpu_proto::tls::{
    complete_handshake_and_split, ensure_crypto_provider, split_plain, StreamReader, StreamWriter,
};
use infinigpu_proto::{
    encode_file_transfer_chunk, encode_usb_redir_data, is_loopback_host, now_us, AudioPacket,
    AuthAck, AuthHello, BitrateFeedback, ClientKind, ClipboardPayload, CursorShapePacket,
    FileTransferAck, FileTransferCancel, FileTransferEnd, FileTransferStart, Frame, GpuRpcRequest,
    GpuRpcResponse, InputEvent, MonitorLayoutMsg, MsgType, PingPong, ProtoError, UsbRedirControl,
    UsbRedirDataPacket, VideoCodec, VideoFramePacket, VramReclaimAck, VramReclaimRequest,
    HEADER_LEN,
};
use rustls::pki_types::ServerName;
use rustls::RootCertStore;
use std::collections::VecDeque;
use std::io::{BufReader, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};
use thiserror::Error;

/// Builds (and caches) a `rustls::ClientConfig` trusting the OS native certificate store
/// (public CAs and enterprise/AD root CAs).
pub fn build_tls_client_config() -> Result<Arc<rustls::ClientConfig>, String> {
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
}

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("connection failed to {endpoint}: {source}")]
    Connect {
        endpoint: String,
        #[source]
        source: std::io::Error,
    },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("protocol error: {0}")]
    Proto(#[from] ProtoError),
    #[error("authentication rejected: {0}")]
    AuthRejected(String),
    #[error("unexpected frame during handshake: {0:?}")]
    UnexpectedHandshakeFrame(MsgType),
    #[error("RPC timed out waiting for {0}")]
    RpcTimeout(String),
    #[error("disconnected: {0}")]
    Disconnected(String),
}

impl ProtocolError {
    /// Returns true if the error is transient and eligible for automatic reconnection.
    pub fn is_transient(&self) -> bool {
        !matches!(self, ProtocolError::AuthRejected(_))
    }
}

#[derive(Debug)]
pub enum ServerEvent {
    VideoFrame(VideoFramePacket),
    CursorShape(CursorShapePacket),
    ClipboardUpdate(String),
    ClipboardData(ClipboardPayload),
    MonitorLayout(MonitorLayoutMsg),
    FileTransferAck(FileTransferAck),
    UsbRedirControl(UsbRedirControl),
    UsbRedirData {
        slot: u8,
        data: Vec<u8>,
    },
    Pong {
        pong: PingPong,
        received_us: u64,
    },
    GpuRpcResponse(GpuRpcResponse),
    Disconnected(String),
}

const MAX_BULK_WRITE_QUEUE: usize = 8;
const VIDEO_CHANNEL_CAPACITY: usize = 64;
const DROP_FEEDBACK_MIN_INTERVAL: Duration = Duration::from_millis(150);

#[inline]
fn is_high_priority_msg(msg_type: MsgType) -> bool {
    matches!(
        msg_type,
        MsgType::InputEvent
            | MsgType::Ping
            | MsgType::BitrateFeedback
            | MsgType::VramReclaimAck
            | MsgType::GpuRpcRequest
            | MsgType::AuthHello
    )
}

struct PriorityWriteState {
    high: VecDeque<Vec<u8>>,
    bulk: VecDeque<Vec<u8>>,
    closed: bool,
    last_error: Option<String>,
}

struct PriorityWriteQueue {
    state: Mutex<PriorityWriteState>,
    work_cvar: Condvar,
    space_cvar: Condvar,
}

impl PriorityWriteQueue {
    fn new() -> Self {
        Self {
            state: Mutex::new(PriorityWriteState {
                high: VecDeque::with_capacity(16),
                bulk: VecDeque::with_capacity(MAX_BULK_WRITE_QUEUE),
                closed: false,
                last_error: None,
            }),
            work_cvar: Condvar::new(),
            space_cvar: Condvar::new(),
        }
    }

    fn enqueue(&self, high_priority: bool, bytes: Vec<u8>) -> Result<(), ProtocolError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| ProtocolError::Disconnected("writer queue poisoned".into()))?;
        if !high_priority {
            while !guard.closed && guard.bulk.len() >= MAX_BULK_WRITE_QUEUE {
                guard = self
                    .space_cvar
                    .wait(guard)
                    .map_err(|_| ProtocolError::Disconnected("writer queue poisoned".into()))?;
            }
        }
        if guard.closed {
            let reason = guard
                .last_error
                .clone()
                .unwrap_or_else(|| "writer closed".into());
            return Err(ProtocolError::Disconnected(reason));
        }
        if high_priority {
            guard.high.push_back(bytes);
        } else {
            guard.bulk.push_back(bytes);
        }
        self.work_cvar.notify_one();
        Ok(())
    }

    fn pop_next(&self) -> Option<Vec<u8>> {
        let mut guard = self.state.lock().ok()?;
        loop {
            if let Some(buf) = guard.high.pop_front() {
                return Some(buf);
            }
            if let Some(buf) = guard.bulk.pop_front() {
                self.space_cvar.notify_one();
                return Some(buf);
            }
            if guard.closed {
                return None;
            }
            guard = self.work_cvar.wait(guard).ok()?;
        }
    }

    fn close_with_error(&self, err: Option<String>) {
        if let Ok(mut guard) = self.state.lock() {
            guard.closed = true;
            if guard.last_error.is_none() {
                guard.last_error = err;
            }
            self.work_cvar.notify_all();
            self.space_cvar.notify_all();
        }
    }
}

#[derive(Clone)]
pub struct ClientWriter {
    stream: Arc<Mutex<StreamWriter>>,
    queue: Arc<PriorityWriteQueue>,
    seq: Arc<AtomicU32>,
}

impl ClientWriter {
    fn start(write_stream: StreamWriter, start_seq: u32) -> (Self, thread::JoinHandle<()>) {
        let stream = Arc::new(Mutex::new(write_stream));
        let queue = Arc::new(PriorityWriteQueue::new());
        let w_stream = Arc::clone(&stream);
        let w_queue = Arc::clone(&queue);
        let handle = thread::Builder::new()
            .name("infinigpu-writer".into())
            .spawn(move || {
                while let Some(buf) = w_queue.pop_next() {
                    let write_res = match w_stream.lock() {
                        Ok(mut guard) => guard.write_all(&buf),
                        Err(_) => {
                            w_queue.close_with_error(Some("writer mutex poisoned".into()));
                            break;
                        }
                    };
                    if let Err(e) = write_res {
                        w_queue.close_with_error(Some(e.to_string()));
                        break;
                    }
                }
            })
            .expect("failed to spawn infinigpu-writer thread");
        let writer = Self {
            stream,
            queue,
            seq: Arc::new(AtomicU32::new(start_seq)),
        };
        (writer, handle)
    }

    fn next_seq(&self) -> u32 {
        self.seq.fetch_add(1, Ordering::Relaxed)
    }

    pub fn send_frame(&self, frame: &Frame) -> Result<(), ProtocolError> {
        // Coalesce 16-byte header + payload into a single buffer so TCP_NODELAY sends one
        // segment, and enqueue on the priority lane so Input/Ping/Feedback preempt bulk chunks.
        const HEADER_LEN: usize = 16;
        let total = HEADER_LEN + frame.payload.len();
        let mut buf = Vec::with_capacity(total);
        frame.write_to(&mut buf)?;
        self.queue.enqueue(is_high_priority_msg(frame.msg_type), buf)
    }

    pub fn send_ping(&self) -> Result<u32, ProtocolError> {
        let seq = self.next_seq();
        let ping = PingPong {
            client_ts_us: now_us(),
            server_ts_us: 0,
        };
        let frame = Frame::json(MsgType::Ping, seq, &ping)?;
        self.send_frame(&frame)?;
        Ok(seq)
    }

    pub fn send_input(&self, event: &InputEvent) -> Result<u32, ProtocolError> {
        let seq = self.next_seq();
        let frame = Frame::json(MsgType::InputEvent, seq, event)?;
        self.send_frame(&frame)?;
        Ok(seq)
    }

    pub fn send_gpu_rpc(&self, req: &GpuRpcRequest) -> Result<u32, ProtocolError> {
        let seq = self.next_seq();
        let frame = Frame::json(MsgType::GpuRpcRequest, seq, req)?;
        self.send_frame(&frame)?;
        Ok(seq)
    }

    #[allow(dead_code)]
    pub fn request_vram(&self, context_id: u64, target_mb: u64) -> Result<u32, ProtocolError> {
        self.send_gpu_rpc(&GpuRpcRequest::RequestVram {
            context_id,
            target_mb,
        })
    }

    #[allow(dead_code)]
    pub fn release_vram(&self, context_id: u64, target_mb: u64) -> Result<u32, ProtocolError> {
        self.send_gpu_rpc(&GpuRpcRequest::ReleaseVram {
            context_id,
            target_mb,
        })
    }

    pub fn send_vram_reclaim_ack(
        &self,
        seq: u32,
        ack: &VramReclaimAck,
    ) -> Result<(), ProtocolError> {
        let frame = Frame::json(MsgType::VramReclaimAck, seq, ack)?;
        self.send_frame(&frame)
    }

    pub fn send_audio_in(&self, pkt: &AudioPacket) -> Result<u32, ProtocolError> {
        let seq = self.next_seq();
        let frame = Frame::new(MsgType::AudioInPacket, seq, pkt.encode());
        self.send_frame(&frame)?;
        Ok(seq)
    }

    pub fn send_file_transfer_start(&self, msg: &FileTransferStart) -> Result<u32, ProtocolError> {
        let seq = self.next_seq();
        let frame = Frame::json(MsgType::FileTransferStart, seq, msg)?;
        self.send_frame(&frame)?;
        Ok(seq)
    }

    pub fn send_file_transfer_chunk(
        &self,
        transfer_id: u32,
        data: &[u8],
    ) -> Result<u32, ProtocolError> {
        let seq = self.next_seq();
        let payload = encode_file_transfer_chunk(transfer_id, data);
        let frame = Frame::new(MsgType::FileTransferChunk, seq, payload);
        self.send_frame(&frame)?;
        Ok(seq)
    }

    pub fn send_file_transfer_end(&self, msg: &FileTransferEnd) -> Result<u32, ProtocolError> {
        let seq = self.next_seq();
        let frame = Frame::json(MsgType::FileTransferEnd, seq, msg)?;
        self.send_frame(&frame)?;
        Ok(seq)
    }

    pub fn send_file_transfer_cancel(
        &self,
        msg: &FileTransferCancel,
    ) -> Result<u32, ProtocolError> {
        let seq = self.next_seq();
        let frame = Frame::json(MsgType::FileTransferCancel, seq, msg)?;
        self.send_frame(&frame)?;
        Ok(seq)
    }

    pub fn send_usb_redir_control(&self, ctrl: &UsbRedirControl) -> Result<u32, ProtocolError> {
        let seq = self.next_seq();
        let frame = Frame::json(MsgType::UsbRedirControl, seq, ctrl)?;
        self.send_frame(&frame)?;
        Ok(seq)
    }

    pub fn send_usb_redir_data(&self, slot: u8, data: &[u8]) -> Result<u32, ProtocolError> {
        let seq = self.next_seq();
        let payload = encode_usb_redir_data(slot, data);
        let frame = Frame::new(MsgType::UsbRedirData, seq, payload);
        self.send_frame(&frame)?;
        Ok(seq)
    }

    #[allow(dead_code)]
    pub fn send_clipboard_data(&self, payload: &ClipboardPayload) -> Result<u32, ProtocolError> {
        let seq = self.next_seq();
        let bytes = payload.encode()?;
        let frame = Frame::new(MsgType::ClipboardData, seq, bytes);
        self.send_frame(&frame)?;
        Ok(seq)
    }

    pub fn send_bitrate_feedback(
        &self,
        feedback: &BitrateFeedback,
    ) -> Result<u32, ProtocolError> {
        let seq = self.next_seq();
        let frame = Frame::json(MsgType::BitrateFeedback, seq, feedback)?;
        self.send_frame(&frame)?;
        Ok(seq)
    }

    pub fn shutdown(&self) {
        self.queue.close_with_error(None);
        if let Ok(guard) = self.stream.lock() {
            guard.shutdown();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VideoDispatchStatus {
    Delivered,
    DroppedNeedKeyframe,
    SkippedWaitingKeyframe,
    Disconnected,
}

/// Dispatches an incoming `VideoFramePacket` onto the bounded event channel.
/// When a non-keyframe packet is dropped because the channel is full, sets `*need_keyframe = true`
/// so subsequent P-frames are skipped until the next keyframe arrives (preventing decoder corruption),
/// and reports `DroppedNeedKeyframe` so the caller can immediately request an IDR from the host.
fn dispatch_video_packet(
    tx: &mpsc::SyncSender<ServerEvent>,
    pkt: VideoFramePacket,
    need_keyframe: &mut bool,
    dropped_frames: &AtomicU64,
    queued_video_frames: &AtomicUsize,
) -> VideoDispatchStatus {
    if pkt.is_keyframe || pkt.codec == VideoCodec::RawBgra {
        *need_keyframe = false;
        queued_video_frames.fetch_add(1, Ordering::AcqRel);
        if tx.send(ServerEvent::VideoFrame(pkt)).is_ok() {
            VideoDispatchStatus::Delivered
        } else {
            queued_video_frames.fetch_sub(1, Ordering::AcqRel);
            VideoDispatchStatus::Disconnected
        }
    } else if *need_keyframe {
        dropped_frames.fetch_add(1, Ordering::Relaxed);
        log::debug!("dropping non-keyframe video packet while waiting for next keyframe");
        VideoDispatchStatus::SkippedWaitingKeyframe
    } else {
        queued_video_frames.fetch_add(1, Ordering::AcqRel);
        match tx.try_send(ServerEvent::VideoFrame(pkt)) {
            Ok(()) => VideoDispatchStatus::Delivered,
            Err(mpsc::TrySendError::Full(_)) => {
                queued_video_frames.fetch_sub(1, Ordering::AcqRel);
                *need_keyframe = true;
                dropped_frames.fetch_add(1, Ordering::Relaxed);
                log::debug!(
                    "dropping stale non-keyframe video packet (channel full); waiting for next keyframe"
                );
                VideoDispatchStatus::DroppedNeedKeyframe
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                queued_video_frames.fetch_sub(1, Ordering::AcqRel);
                VideoDispatchStatus::Disconnected
            }
        }
    }
}

pub struct ClientConnection {
    pub ack: AuthAck,
    pub writer: ClientWriter,
    pub rx: Option<mpsc::Receiver<ServerEvent>>,
    pub audio: Arc<AudioPlayer>,
    pub tls_active: bool,
    pub dropped_frames: Arc<AtomicU64>,
    pub queued_video_frames: Arc<AtomicUsize>,
    pub rx_bytes_total: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
    reader_handle: Option<thread::JoinHandle<()>>,
    writer_handle: Option<thread::JoinHandle<()>>,
}

impl ClientConnection {
    pub fn connect(cfg: &ClientConfig) -> Result<Self, ProtocolError> {
        let endpoint = cfg.endpoint();
        let addrs: Vec<_> = endpoint
            .to_socket_addrs()
            .map_err(|e| ProtocolError::Connect {
                endpoint: endpoint.clone(),
                source: e,
            })?
            .collect();

        let mut last_err = None;
        let mut connected = None;
        for addr in addrs {
            match TcpStream::connect_timeout(&addr, Duration::from_secs(10)) {
                Ok(stream) => {
                    connected = Some(stream);
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }

        let tcp = connected.ok_or_else(|| ProtocolError::Connect {
            endpoint: endpoint.clone(),
            source: last_err.unwrap_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::AddrNotAvailable, "no resolved address")
            }),
        })?;

        tcp.set_nodelay(true)?;
        tcp.set_read_timeout(Some(Duration::from_secs(10)))?;
        tcp.set_write_timeout(Some(Duration::from_secs(10)))?;

        let use_plaintext = cfg.allow_plaintext && is_loopback_host(&cfg.host);
        if cfg.allow_plaintext && !is_loopback_host(&cfg.host) {
            return Err(ProtocolError::AuthRejected(
                "plaintext connections are only permitted to loopback hosts".into(),
            ));
        }

        let (mut read_stream, mut write_stream, tls_active) = if use_plaintext {
            log::warn!("Connecting to {} WITHOUT TLS (--insecure-allow-plaintext)", endpoint);
            let (r, w) = split_plain(tcp)?;
            (r, w, false)
        } else {
            let tls_cfg = build_tls_client_config()
                .map_err(|e| ProtocolError::Io(std::io::Error::other(e)))?;
            let host_clean = cfg
                .host
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .unwrap_or(&cfg.host)
                .to_string();
            let server_name = ServerName::try_from(host_clean).map_err(|_| {
                ProtocolError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("invalid TLS server name '{}'", cfg.host),
                ))
            })?;
            let tls_conn = rustls::ClientConnection::new(tls_cfg, server_name)
                .map_err(|e| ProtocolError::Io(std::io::Error::other(e)))?;
            let (r, w, ver) =
                complete_handshake_and_split(tcp, rustls::Connection::Client(tls_conn))?;
            log::info!("TLS handshake complete with {} ({:?})", endpoint, ver);
            (StreamReader::Tls(r), StreamWriter::Tls(w), true)
        };

        let hello = AuthHello {
            ticket: cfg.ticket.clone(),
            client_kind: ClientKind::Viewer,
            vm_id: cfg.vm_id.clone(),
            preferred_gpu: cfg.preferred_gpu,
            preferred_codec: cfg.preferred_codec,
            width: cfg.width,
            height: cfg.height,
            fps: cfg.fps,
            vram_min_mb: cfg.vram_min_mb,
            vram_max_mb: cfg.vram_max_mb,
            session_token: cfg.reconnect_token.clone(),
        };
        let hello_frame = Frame::json(MsgType::AuthHello, 1, &hello)?;
        hello_frame.write_to(&mut write_stream)?;

        let ack_frame = Frame::read_from(&mut read_stream)?;
        if ack_frame.msg_type != MsgType::AuthAck {
            return Err(ProtocolError::UnexpectedHandshakeFrame(ack_frame.msg_type));
        }
        let ack: AuthAck = serde_json::from_slice(&ack_frame.payload).map_err(ProtoError::from)?;
        if !ack.ok {
            return Err(ProtocolError::AuthRejected(
                ack.error
                    .unwrap_or_else(|| "host rejected authentication".to_string()),
            ));
        }

        // Clear read timeout for continuous streaming; reader thread exits on EOF or shutdown.
        read_stream.set_read_timeout(None)?;
        write_stream.set_write_timeout(Some(Duration::from_secs(5)))?;

        let (writer, writer_handle) = ClientWriter::start(write_stream, 2);

        let (tx, rx) = mpsc::sync_channel::<ServerEvent>(VIDEO_CHANNEL_CAPACITY);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let dropped_frames = Arc::new(AtomicU64::new(0));
        let dropped_clone = Arc::clone(&dropped_frames);
        let queued_video_frames = Arc::new(AtomicUsize::new(0));
        let queued_clone = Arc::clone(&queued_video_frames);
        let rx_bytes_total = Arc::new(AtomicU64::new(0));
        let rx_bytes_clone = Arc::clone(&rx_bytes_total);
        let reader_writer = writer.clone();
        let audio = AudioPlayer::start(!cfg.headless);
        let reader_audio = Arc::clone(&audio);

        let reader_handle = thread::Builder::new()
            .name("infinigpu-reader".into())
            .spawn(move || {
                let mut reader = BufReader::with_capacity(256 * 1024, read_stream);
                let mut need_keyframe = false;
                let mut last_drop_feedback: Option<Instant> = None;
                loop {
                    if stop_clone.load(Ordering::Relaxed) {
                        break;
                    }
                    match Frame::read_from(&mut reader) {
                        Ok(frame) => {
                            let wire_bytes = (HEADER_LEN + frame.payload.len()) as u64;
                            rx_bytes_clone.fetch_add(wire_bytes, Ordering::Relaxed);
                            match frame.msg_type {
                            MsgType::VideoFrame => match VideoFramePacket::decode_owned(frame.payload) {
                                Ok(pkt) => {
                                    match dispatch_video_packet(
                                        &tx,
                                        pkt,
                                        &mut need_keyframe,
                                        &dropped_clone,
                                        &queued_clone,
                                    ) {
                                        VideoDispatchStatus::Disconnected => break,
                                        VideoDispatchStatus::DroppedNeedKeyframe => {
                                            let should_notify = last_drop_feedback
                                                .is_none_or(|t| t.elapsed() >= DROP_FEEDBACK_MIN_INTERVAL);
                                            if should_notify {
                                                last_drop_feedback = Some(Instant::now());
                                                let fb = BitrateFeedback {
                                                    target_kbps: 0,
                                                    dropped_frames: 1,
                                                    rtt_us: 0,
                                                };
                                                let _ = reader_writer.send_bitrate_feedback(&fb);
                                            }
                                        }
                                        VideoDispatchStatus::Delivered
                                        | VideoDispatchStatus::SkippedWaitingKeyframe => {}
                                    }
                                }
                                Err(e) => {
                                    log::warn!("failed to decode VideoFramePacket: {e}");
                                }
                            },
                            MsgType::Pong => {
                                let received_us = now_us();
                                match serde_json::from_slice::<PingPong>(&frame.payload) {
                                    Ok(pong) => {
                                        if tx
                                            .send(ServerEvent::Pong { pong, received_us })
                                            .is_err()
                                        {
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        log::warn!("failed to decode Pong payload: {e}");
                                    }
                                }
                            }
                            MsgType::GpuRpcResponse => {
                                match serde_json::from_slice::<GpuRpcResponse>(&frame.payload) {
                                    Ok(response) => {
                                        if tx.send(ServerEvent::GpuRpcResponse(response)).is_err() {
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        log::warn!("failed to decode GpuRpcResponse: {e}");
                                    }
                                }
                            }
                            MsgType::VramReclaimRequest => {
                                match serde_json::from_slice::<VramReclaimRequest>(&frame.payload) {
                                    Ok(req) => {
                                        let ack = VramReclaimAck {
                                            context_id: req.context_id,
                                            released_mb: req.reclaim_mb,
                                            new_current_mb: req.target_mb,
                                        };
                                        if let Err(e) =
                                            reader_writer.send_vram_reclaim_ack(frame.seq, &ack)
                                        {
                                            log::warn!("failed to send VramReclaimAck: {e}");
                                        }
                                    }
                                    Err(e) => {
                                        log::warn!("failed to decode VramReclaimRequest: {e}");
                                    }
                                }
                            }
                            MsgType::AudioPacket => match AudioPacket::decode_owned(frame.payload) {
                                Ok(pkt) => {
                                    reader_audio.push_packet(&pkt);
                                }
                                Err(e) => {
                                    log::debug!("failed to decode AudioPacket: {e}");
                                }
                            },
                            MsgType::CursorShape => {
                                match CursorShapePacket::decode_owned(frame.payload) {
                                    Ok(pkt) => {
                                        let _ = tx.try_send(ServerEvent::CursorShape(pkt));
                                    }
                                    Err(e) => {
                                        log::debug!("failed to decode CursorShapePacket: {e}");
                                    }
                                }
                            }
                            MsgType::ClipboardUpdate => {
                                if let Ok(text) = String::from_utf8(frame.payload) {
                                    let _ = tx.try_send(ServerEvent::ClipboardUpdate(text));
                                }
                            }
                            MsgType::ClipboardData => {
                                match ClipboardPayload::decode_owned(frame.payload) {
                                    Ok(payload) => {
                                        let _ = tx.try_send(ServerEvent::ClipboardData(payload));
                                    }
                                    Err(e) => {
                                        log::debug!("failed to decode ClipboardPayload: {e}");
                                    }
                                }
                            }
                            MsgType::MonitorLayout => {
                                match serde_json::from_slice::<MonitorLayoutMsg>(&frame.payload) {
                                    Ok(layout) => {
                                        if tx.send(ServerEvent::MonitorLayout(layout)).is_err() {
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        log::warn!("failed to decode MonitorLayoutMsg: {e}");
                                    }
                                }
                            }
                            MsgType::FileTransferAck => {
                                match serde_json::from_slice::<FileTransferAck>(&frame.payload) {
                                    Ok(ack) => {
                                        if tx.send(ServerEvent::FileTransferAck(ack)).is_err() {
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        log::warn!("failed to decode FileTransferAck: {e}");
                                    }
                                }
                            }
                            MsgType::UsbRedirControl => {
                                match serde_json::from_slice::<UsbRedirControl>(&frame.payload) {
                                    Ok(ctrl) => {
                                        if tx.send(ServerEvent::UsbRedirControl(ctrl)).is_err() {
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        log::warn!("failed to decode UsbRedirControl: {e}");
                                    }
                                }
                            }
                            MsgType::UsbRedirData => {
                                match UsbRedirDataPacket::decode_owned(frame.payload) {
                                    Ok(pkt) => {
                                        if tx
                                            .send(ServerEvent::UsbRedirData {
                                                slot: pkt.slot,
                                                data: pkt.data,
                                            })
                                            .is_err()
                                        {
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        log::debug!("failed to decode UsbRedirDataPacket: {e}");
                                    }
                                }
                            }
                            other => {
                                log::debug!("ignoring unexpected server message: {other:?}");
                            }
                            }
                        }
                        Err(e) => {
                            if !stop_clone.load(Ordering::Relaxed) {
                                let _ = tx.send(ServerEvent::Disconnected(e.to_string()));
                            }
                            break;
                        }
                    }
                }
            })?;

        Ok(Self {
            ack,
            writer,
            rx: Some(rx),
            audio,
            tls_active,
            dropped_frames,
            queued_video_frames,
            rx_bytes_total,
            stop_flag,
            reader_handle: Some(reader_handle),
            writer_handle: Some(writer_handle),
        })
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Result<ServerEvent, mpsc::RecvTimeoutError> {
        match &self.rx {
            Some(rx) => rx.recv_timeout(timeout),
            None => Err(mpsc::RecvTimeoutError::Disconnected),
        }
    }

    pub fn close(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.writer.shutdown();
        // Drop the receiver BEFORE joining the reader thread so any blocked `tx.send(...)`
        // on the bounded sync_channel immediately unblocks with Disconnected instead of deadlocking.
        drop(self.rx.take());
        if let Some(handle) = self.reader_handle.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.writer_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ClientConnection {
    fn drop(&mut self) {
        self.close();
    }
}

/// Sends a synthetic input validation sequence (mouse move, button, wheel, key, resize).
pub fn send_synthetic_input_sequence(
    writer: &ClientWriter,
    metrics: &mut SessionMetrics,
    width: u16,
    height: u16,
) -> Result<(), ProtocolError> {
    let cx = (width as i32) / 2;
    let cy = (height as i32) / 2;
    let events = [
        InputEvent::MouseMove {
            x: cx,
            y: cy,
            absolute: true,
        },
        InputEvent::MouseButton {
            button: 1,
            pressed: true,
        },
        InputEvent::MouseButton {
            button: 1,
            pressed: false,
        },
        InputEvent::MouseWheel { dx: 0, dy: 1 },
        InputEvent::Key {
            scancode: 0x1E, // 'A'
            pressed: true,
        },
        InputEvent::Key {
            scancode: 0x1E,
            pressed: false,
        },
        InputEvent::Resize { width, height },
    ];
    for ev in &events {
        writer.send_input(ev)?;
        metrics.input_events_sent += 1;
    }
    Ok(())
}

/// Waits for a `GpuRpcResponse` while still accounting for any interleaved `VideoFrame`
/// or `Pong` messages arriving on the same stream.
fn wait_for_rpc_response(
    conn: &ClientConnection,
    metrics: &mut SessionMetrics,
    label: &str,
    timeout: Duration,
) -> Result<GpuRpcResponse, ProtocolError> {
    let deadline = Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(ProtocolError::RpcTimeout(label.to_string()));
        }
        match conn.recv_timeout(remaining) {
            Ok(ServerEvent::GpuRpcResponse(response)) => return Ok(response),
            Ok(ServerEvent::VideoFrame(pkt)) => {
                let valid = validate_video_packet(&pkt).is_ok();
                metrics.record_frame(&pkt, valid);
            }
            Ok(ServerEvent::CursorShape(_))
            | Ok(ServerEvent::ClipboardUpdate(_))
            | Ok(ServerEvent::ClipboardData(_))
            | Ok(ServerEvent::MonitorLayout(_))
            | Ok(ServerEvent::FileTransferAck(_))
            | Ok(ServerEvent::UsbRedirControl(_))
            | Ok(ServerEvent::UsbRedirData { .. }) => {}
            Ok(ServerEvent::Pong { pong, received_us }) => {
                metrics.record_rtt(received_us.saturating_sub(pong.client_ts_us));
            }
            Ok(ServerEvent::Disconnected(reason)) => {
                return Err(ProtocolError::Disconnected(reason));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                return Err(ProtocolError::RpcTimeout(label.to_string()));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(ProtocolError::Disconnected(
                    "reader channel closed".to_string(),
                ));
            }
        }
    }
}

/// Executes the end-to-end remote Vulkan compute verification RPC sequence:
/// `EnumeratePhysicalDevices` -> `CreateContext` -> `RunComputeVerify` -> `DestroyContext`.
pub fn run_compute_verification(
    conn: &ClientConnection,
    metrics: &mut SessionMetrics,
    preferred_gpu: Option<u32>,
) -> ComputeVerifyReport {
    let rpc_timeout = Duration::from_secs(15);
    let mut report = ComputeVerifyReport {
        ok: false,
        devices_found: 0,
        selected_gpu_index: preferred_gpu.unwrap_or(conn.ack.gpu_index),
        gpu_name: conn.ack.gpu_name.clone(),
        context_id: 0,
        elements: 65_536,
        checksum: 0.0,
        hardware_vulkan: false,
        enumerate_exec_us: 0,
        create_ctx_exec_us: 0,
        compute_exec_us: 0,
        destroy_ctx_exec_us: 0,
        error: None,
    };

    // 1. EnumeratePhysicalDevices
    if let Err(e) = conn
        .writer
        .send_gpu_rpc(&GpuRpcRequest::EnumeratePhysicalDevices)
    {
        report.error = Some(format!("EnumeratePhysicalDevices send error: {e}"));
        return report;
    }
    match wait_for_rpc_response(conn, metrics, "EnumeratePhysicalDevices", rpc_timeout) {
        Ok(GpuRpcResponse::Devices { devices, exec_us }) => {
            report.devices_found = devices.len();
            report.enumerate_exec_us = exec_us;
            if let Some(dev) = devices
                .iter()
                .find(|d| d.gpu_index == report.selected_gpu_index)
                .or_else(|| devices.first())
            {
                report.selected_gpu_index = dev.gpu_index;
                report.gpu_name = dev.device_name.clone();
            }
        }
        Ok(GpuRpcResponse::Error { vk_result, message }) => {
            report.error = Some(format!(
                "EnumeratePhysicalDevices error (vk={vk_result}): {message}"
            ));
            return report;
        }
        Ok(other) => {
            report.error = Some(format!(
                "EnumeratePhysicalDevices unexpected response: {other:?}"
            ));
            return report;
        }
        Err(e) => {
            report.error = Some(e.to_string());
            return report;
        }
    }

    // 2. CreateContext
    if let Err(e) = conn.writer.send_gpu_rpc(&GpuRpcRequest::CreateContext {
        gpu_index: report.selected_gpu_index,
        vram_quota_mb: None,
        vram_min_mb: None,
        vram_max_mb: None,
    }) {
        report.error = Some(format!("CreateContext send error: {e}"));
        return report;
    }
    let context_id = match wait_for_rpc_response(conn, metrics, "CreateContext", rpc_timeout) {
        Ok(GpuRpcResponse::ContextCreated {
            context_id,
            gpu_index,
            gpu_name,
            exec_us,
            ..
        }) => {
            report.context_id = context_id;
            report.selected_gpu_index = gpu_index;
            report.gpu_name = gpu_name;
            report.create_ctx_exec_us = exec_us;
            context_id
        }
        Ok(GpuRpcResponse::Error { vk_result, message }) => {
            report.error = Some(format!("CreateContext error (vk={vk_result}): {message}"));
            return report;
        }
        Ok(other) => {
            report.error = Some(format!("CreateContext unexpected response: {other:?}"));
            return report;
        }
        Err(e) => {
            report.error = Some(e.to_string());
            return report;
        }
    };

    // 3. RunComputeVerify
    let elements = report.elements;
    let multiplier = 2.5_f32;
    let mut compute_err: Option<String> = None;
    if let Err(e) = conn.writer.send_gpu_rpc(&GpuRpcRequest::RunComputeVerify {
        context_id,
        elements,
        multiplier,
    }) {
        compute_err = Some(format!("RunComputeVerify send error: {e}"));
    } else {
        match wait_for_rpc_response(conn, metrics, "RunComputeVerify", rpc_timeout) {
            Ok(GpuRpcResponse::ComputeVerified {
                gpu_name,
                elements,
                checksum,
                hardware_vulkan,
                exec_us,
            }) => {
                report.gpu_name = gpu_name;
                report.elements = elements;
                report.checksum = checksum;
                report.hardware_vulkan = hardware_vulkan;
                report.compute_exec_us = exec_us;
            }
            Ok(GpuRpcResponse::Error { vk_result, message }) => {
                compute_err = Some(format!("RunComputeVerify error (vk={vk_result}): {message}"));
            }
            Ok(other) => {
                compute_err = Some(format!("RunComputeVerify unexpected response: {other:?}"));
            }
            Err(e) => {
                compute_err = Some(e.to_string());
            }
        }
    }

    // 4. DestroyContext (always attempt cleanup)
    if let Err(e) = conn
        .writer
        .send_gpu_rpc(&GpuRpcRequest::DestroyContext { context_id })
    {
        if compute_err.is_none() {
            compute_err = Some(format!("DestroyContext send error: {e}"));
        }
    } else {
        match wait_for_rpc_response(conn, metrics, "DestroyContext", rpc_timeout) {
            Ok(GpuRpcResponse::Ok { exec_us }) => {
                report.destroy_ctx_exec_us = exec_us;
            }
            Ok(GpuRpcResponse::Error { vk_result, message }) => {
                if compute_err.is_none() {
                    compute_err = Some(format!("DestroyContext error (vk={vk_result}): {message}"));
                }
            }
            Ok(other) => {
                if compute_err.is_none() {
                    compute_err = Some(format!("DestroyContext unexpected response: {other:?}"));
                }
            }
            Err(e) => {
                if compute_err.is_none() {
                    compute_err = Some(e.to_string());
                }
            }
        }
    }

    if let Some(err) = compute_err {
        report.error = Some(err);
        report.ok = false;
    } else {
        report.ok = true;
    }

    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn make_pkt(frame_id: u64, is_keyframe: bool) -> VideoFramePacket {
        VideoFramePacket {
            frame_id,
            timestamp_us: 0,
            encode_us: 100,
            width: 640,
            height: 360,
            codec: VideoCodec::H264,
            is_keyframe,
            data: vec![0, 0, 0, 1, if is_keyframe { 0x65 } else { 0x41 }],
        }
    }

    #[test]
    fn video_drop_sets_need_keyframe_and_recovers_on_idr() {
        let (tx, rx) = mpsc::sync_channel::<ServerEvent>(1);
        let dropped = AtomicU64::new(0);
        let queued = AtomicUsize::new(0);
        let mut need_kf = false;

        // Fill channel with keyframe #1.
        assert_eq!(
            dispatch_video_packet(&tx, make_pkt(1, true), &mut need_kf, &dropped, &queued),
            VideoDispatchStatus::Delivered
        );
        assert!(!need_kf);
        assert_eq!(queued.load(Ordering::Relaxed), 1);

        // Channel is now full: non-keyframe #2 must drop and arm `need_keyframe`.
        assert_eq!(
            dispatch_video_packet(&tx, make_pkt(2, false), &mut need_kf, &dropped, &queued),
            VideoDispatchStatus::DroppedNeedKeyframe
        );
        assert!(need_kf);
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
        assert_eq!(queued.load(Ordering::Relaxed), 1);

        // Drain #1 so channel has room again.
        let _ = rx.recv().unwrap();
        queued.fetch_sub(1, Ordering::AcqRel);

        // Even with room in the channel, non-keyframe #3 must still be dropped until a keyframe arrives.
        assert_eq!(
            dispatch_video_packet(&tx, make_pkt(3, false), &mut need_kf, &dropped, &queued),
            VideoDispatchStatus::SkippedWaitingKeyframe
        );
        assert!(need_kf);
        assert_eq!(dropped.load(Ordering::Relaxed), 2);
        assert!(rx.try_recv().is_err());

        // Keyframe #4 clears `need_keyframe` and is delivered cleanly.
        assert_eq!(
            dispatch_video_packet(&tx, make_pkt(4, true), &mut need_kf, &dropped, &queued),
            VideoDispatchStatus::Delivered
        );
        assert!(!need_kf);
        match rx.try_recv().unwrap() {
            ServerEvent::VideoFrame(p) => assert_eq!(p.frame_id, 4),
            other => panic!("expected keyframe #4, got {other:?}"),
        }
        queued.fetch_sub(1, Ordering::AcqRel);

        // Subsequent P-frame #5 flows normally.
        assert_eq!(
            dispatch_video_packet(&tx, make_pkt(5, false), &mut need_kf, &dropped, &queued),
            VideoDispatchStatus::Delivered
        );
        match rx.try_recv().unwrap() {
            ServerEvent::VideoFrame(p) => assert_eq!(p.frame_id, 5),
            other => panic!("expected P-frame #5, got {other:?}"),
        }
    }

    #[test]
    fn priority_writer_queue_preempts_bulk_chunks_for_input() {
        let q = PriorityWriteQueue::new();
        q.enqueue(false, vec![1; 10]).unwrap();
        q.enqueue(false, vec![2; 10]).unwrap();
        q.enqueue(true, vec![99]).unwrap();
        // High-priority input must pop ahead of both queued bulk file chunks.
        assert_eq!(q.pop_next(), Some(vec![99]));
        assert_eq!(q.pop_next(), Some(vec![1; 10]));
        assert_eq!(q.pop_next(), Some(vec![2; 10]));
    }

    #[test]
    fn close_drops_rx_before_join_preventing_deadlock_on_full_channel() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server_handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let hello_frame = Frame::read_from(&mut stream).unwrap();
            let hello: AuthHello = serde_json::from_slice(&hello_frame.payload).unwrap();
            // Verify GraphQL api_auth_token was NOT sent as AuthHello.session_token!
            assert_eq!(hello.session_token, None);

            let ack = AuthAck {
                ok: true,
                session_id: "s-close".into(),
                gpu_index: 0,
                gpu_name: "Test GPU".into(),
                render_node: "/dev/dri/renderD128".into(),
                vram_quota_mb: 2048,
                vram_min_mb: 2048,
                vram_max_mb: 2048,
                vram_current_mb: 2048,
                codec: VideoCodec::H264,
                width: 640,
                height: 360,
                fps: 60,
                error: None,
                session_token: Some("host_reconnect_tok".into()),
            };
            Frame::json(MsgType::AuthAck, 1, &ack)
                .unwrap()
                .write_to(&mut stream)
                .unwrap();

            // Blast enough keyframes so the client reader thread blocks inside `tx.send(...)`
            // on its bounded sync_channel while nobody drains `rx`.
            for i in 0..(VIDEO_CHANNEL_CAPACITY as u64 + 16) {
                let pkt = make_pkt(i + 1, true);
                let frame = Frame::new(MsgType::VideoFrame, (i + 10) as u32, pkt.encode());
                if frame.write_to(&mut stream).is_err() {
                    break;
                }
            }
            // Keep socket open briefly so reader stays blocked on `tx.send(...)` rather than EOF.
            thread::sleep(Duration::from_millis(400));
        });

        let cfg = ClientConfig {
            host: "127.0.0.1".into(),
            port: addr.port(),
            ticket: "tkt".into(),
            vm_id: "vm-close".into(),
            vm_name: None,
            allow_plaintext: true,
            initial_server_url: Some("https://api.example.com".into()),
            api_auth_token: Some("secret-graphql-jwt".into()),
            reconnect_token: None,
            preferred_gpu: None,
            preferred_codec: Some(VideoCodec::H264),
            width: Some(640),
            height: Some(360),
            fps: Some(60),
            vram_min_mb: None,
            vram_max_mb: None,
            headless: true,
            target_frames: None,
            verify_compute: false,
            json_output: false,
            auto_reconnect: false,
            ping_interval_ms: 1000,
            timeout_secs: 5,
            launch_picker: false,
            usb_devices: Vec::new(),
            upload_paths: Vec::new(),
            share_dir: None,
            mic_enabled: false,
        };

        let mut conn = ClientConnection::connect(&cfg).expect("connect");
        // Give reader thread time to fill the channel and block on `tx.send(...)`.
        thread::sleep(Duration::from_millis(50));

        let (done_tx, done_rx) = mpsc::channel();
        let closer = thread::spawn(move || {
            conn.close();
            let _ = done_tx.send(());
        });
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("ClientConnection::close() deadlocked while reader was blocked on full sync_channel!");
        let _ = closer.join();
        let _ = server_handle.join();
    }

    #[test]
    fn connect_rejects_auth_error_and_writer_sends_control_frames() {
        // 1. Host rejects AuthHello -> ClientConnection::connect returns AuthRejected
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a1 = l1.local_addr().unwrap();
        let s1 = thread::spawn(move || {
            let (mut sock, _) = l1.accept().unwrap();
            let _ = Frame::read_from(&mut sock).unwrap();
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
                error: Some("ticket expired".into()),
                session_token: None,
            };
            Frame::json(MsgType::AuthAck, 1, &ack)
                .unwrap()
                .write_to(&mut sock)
                .unwrap();
        });
        let mut cfg = ClientConfig {
            host: "127.0.0.1".into(),
            port: a1.port(),
            ticket: "tkt".into(),
            vm_id: "vm-ctrl".into(),
            vm_name: None,
            allow_plaintext: true,
            initial_server_url: None,
            api_auth_token: None,
            reconnect_token: None,
            preferred_gpu: None,
            preferred_codec: Some(VideoCodec::H264),
            width: Some(1280),
            height: Some(720),
            fps: Some(60),
            vram_min_mb: None,
            vram_max_mb: None,
            headless: true,
            target_frames: None,
            verify_compute: false,
            json_output: false,
            auto_reconnect: false,
            ping_interval_ms: 1000,
            timeout_secs: 3,
            launch_picker: false,
            usb_devices: Vec::new(),
            upload_paths: Vec::new(),
            share_dir: None,
            mic_enabled: false,
        };
        let err = match ClientConnection::connect(&cfg) {
            Ok(_) => panic!("expected AuthRejected error"),
            Err(e) => e,
        };
        assert!(matches!(err, ProtocolError::AuthRejected(m) if m.contains("ticket expired")));
        s1.join().unwrap();

        // 2. Roundtrip control frames (Ping, BitrateFeedback, ClipboardData, MonitorLayout, CursorShape)
        let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a2 = l2.local_addr().unwrap();
        let s2 = thread::spawn(move || {
            let (mut sock, _) = l2.accept().unwrap();
            let _ = Frame::read_from(&mut sock).unwrap();
            let ack = AuthAck {
                ok: true,
                session_id: "s-ctrl".into(),
                gpu_index: 0,
                gpu_name: "Mock GPU".into(),
                render_node: "/dev/dri/renderD128".into(),
                vram_quota_mb: 2048,
                vram_min_mb: 1024,
                vram_max_mb: 2048,
                vram_current_mb: 1024,
                codec: VideoCodec::H264,
                width: 1280,
                height: 720,
                fps: 60,
                error: None,
                session_token: None,
            };
            Frame::json(MsgType::AuthAck, 1, &ack)
                .unwrap()
                .write_to(&mut sock)
                .unwrap();

            // Send MonitorLayout and CursorShape to client
            let layout = MonitorLayoutMsg {
                monitors: vec![infinigpu_proto::MonitorInfo {
                    id: 0,
                    name: "DP-1".into(),
                    width: 1280,
                    height: 720,
                    x: 0,
                    y: 0,
                    primary: true,
                }],
            };
            Frame::json(MsgType::MonitorLayout, 2, &layout)
                .unwrap()
                .write_to(&mut sock)
                .unwrap();

            let cursor = CursorShapePacket {
                width: 1,
                height: 1,
                hotspot_x: 0,
                hotspot_y: 0,
                visible: true,
                rgba: vec![255, 255, 255, 255],
            };
            Frame::new(MsgType::CursorShape, 3, cursor.encode())
                .write_to(&mut sock)
                .unwrap();

            // Read 2 frames sent by client writer
            let f1 = Frame::read_from(&mut sock).unwrap();
            assert_eq!(f1.msg_type, MsgType::BitrateFeedback);
            let f2 = Frame::read_from(&mut sock).unwrap();
            assert_eq!(f2.msg_type, MsgType::ClipboardData);
        });

        cfg.port = a2.port();
        let mut conn = ClientConnection::connect(&cfg).unwrap();
        conn.writer
            .send_bitrate_feedback(&BitrateFeedback {
                target_kbps: 6000,
                dropped_frames: 0,
                rtt_us: 4000,
            })
            .unwrap();
        conn.writer
            .send_clipboard_data(&ClipboardPayload {
                mime: "text/plain".into(),
                data: b"abc".to_vec(),
            })
            .unwrap();

        let ev1 = conn.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(matches!(ev1, ServerEvent::MonitorLayout(_)));
        let ev2 = conn.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(matches!(ev2, ServerEvent::CursorShape(_)));

        conn.close();
        s2.join().unwrap();
    }
}
