use infinigpu_proto::{AudioCodec, AudioPacket};
use log::{debug, info, warn};
use rsa::pkcs8::DecodePublicKey;
use rsa::{Oaep, RsaPublicKey};
use sha1::Sha1;
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const SPICE_MAGIC: [u8; 4] = *b"REDQ";
const SPICE_VERSION_MAJOR: u32 = 2;
const SPICE_VERSION_MINOR: u32 = 2;

const SPICE_CHANNEL_MAIN: u8 = 1;
const SPICE_CHANNEL_PLAYBACK: u8 = 5;

const SPICE_COMMON_CAP_PROTOCOL_AUTH_SELECTION: u32 = 1 << 0;
const SPICE_COMMON_CAP_AUTH_SPICE: u32 = 1 << 1;
const SPICE_COMMON_CAP_MINI_HEADER: u32 = 1 << 3;

const SPICE_MSG_PING: u16 = 4;
const SPICE_MSGC_PONG: u16 = 3;

const SPICE_MSG_MAIN_INIT: u16 = 103;
const SPICE_MSG_MAIN_AGENT_CONNECTED: u16 = 109;
const SPICE_MSG_MAIN_AGENT_DISCONNECTED: u16 = 110;
const SPICE_MSG_MAIN_AGENT_TOKEN: u16 = 111;
const SPICE_MSG_MAIN_AGENT_DATA: u16 = 112;
const SPICE_MSG_MAIN_AGENT_CONNECTED_TOKENS: u16 = 115;

const SPICE_MSGC_MAIN_AGENT_START: u16 = 103;
const SPICE_MSGC_MAIN_AGENT_DATA: u16 = 104;
const SPICE_MSGC_MAIN_AGENT_TOKEN: u16 = 105;

const VD_AGENT_PROTOCOL: u32 = 1;
const VD_AGENT_CLIPBOARD: u32 = 4;
const VD_AGENT_ANNOUNCE_CAPABILITIES: u32 = 6;
const VD_AGENT_CLIPBOARD_GRAB: u32 = 7;
const VD_AGENT_CLIPBOARD_REQUEST: u32 = 8;

const VD_AGENT_CLIPBOARD_UTF8_TEXT: u32 = 1;
const VD_AGENT_CLIPBOARD_SELECTION_CLIPBOARD: u8 = 0;

const VD_AGENT_CAP_CLIPBOARD_BY_DEMAND: u32 = 1 << 5;
const VD_AGENT_CAP_CLIPBOARD_SELECTION: u32 = 1 << 6;
const VD_AGENT_MAX_DATA_SIZE: usize = 2048;
const MAX_CLIPBOARD_BYTES: usize = 1024 * 1024; // 1 MiB

const SPICE_MSG_PLAYBACK_DATA: u16 = 101;
const SPICE_MSG_PLAYBACK_MODE: u16 = 102;
const SPICE_MSG_PLAYBACK_START: u16 = 103;
const SPICE_MSG_PLAYBACK_STOP: u16 = 104;

const SPICE_AUDIO_DATA_MODE_RAW: u16 = 1;
const SPICE_AUDIO_FMT_S16: u16 = 1;

const SPICE_TICKET_PUBKEY_BYTES: usize = 162;
const SPICE_TICKET_KEY_PAIR_BYTES: usize = 128;
const MAX_SPICE_MSG_BYTES: usize = 4 * 1024 * 1024;

/// Per-VM audio fanout hub. Viewers subscribe to receive `Arc<AudioPacket>`
/// chunks without blocking the SPICE audio reader thread.
#[derive(Default)]
pub struct AudioHub {
    subscribers: Mutex<Vec<SyncSender<Arc<AudioPacket>>>>,
}

impl AudioHub {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn subscribe(&self) -> Receiver<Arc<AudioPacket>> {
        // Bounded queue (~80-160ms of audio) so slow viewers drop stale audio
        // rather than accumulating latency or stalling the reader.
        let (tx, rx) = mpsc::sync_channel(8);
        if let Ok(mut subs) = self.subscribers.lock() {
            subs.push(tx);
        }
        rx
    }

    pub fn publish(&self, pkt: Arc<AudioPacket>) {
        if let Ok(mut subs) = self.subscribers.lock() {
            subs.retain(|tx| match tx.try_send(pkt.clone()) {
                Ok(()) => true,
                Err(TrySendError::Full(_)) => true, // drop packet for slow viewer, keep subscribed
                Err(TrySendError::Disconnected(_)) => false,
            });
        }
    }
}

struct SpiceAudioEntry {
    addr: String,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl SpiceAudioEntry {
    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Per-VM bidirectional clipboard hub shared between SPICE `vdagent` (guest)
/// and connected InfiniGPU viewers (host).
#[derive(Default)]
pub struct ClipboardHub {
    /// Latest text copied INSIDE the guest VM (VM -> Host).
    guest_text: Mutex<(u64, Option<String>)>,
    /// Latest text copied on the HOST client (Host -> VM).
    host_text: Mutex<(u64, Option<String>)>,
}

impl ClipboardHub {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn publish_from_guest(&self, text: String) {
        if text.len() > MAX_CLIPBOARD_BYTES {
            return;
        }
        if let Ok(mut g) = self.guest_text.lock() {
            if g.1.as_deref() == Some(text.as_str()) {
                return;
            }
            g.0 = g.0.wrapping_add(1);
            g.1 = Some(text);
        }
    }

    pub fn snapshot_guest_if_newer(&self, last_gen: u64) -> Option<(u64, String)> {
        let g = self.guest_text.lock().ok()?;
        if g.0 != last_gen {
            g.1.as_ref().map(|t| (g.0, t.clone()))
        } else {
            None
        }
    }

    pub fn publish_from_host(&self, text: String) {
        if text.len() > MAX_CLIPBOARD_BYTES {
            return;
        }
        if let Ok(mut h) = self.host_text.lock() {
            h.0 = h.0.wrapping_add(1);
            h.1 = Some(text);
        }
    }

    pub fn snapshot_host_if_newer(&self, last_gen: u64) -> Option<(u64, String)> {
        let h = self.host_text.lock().ok()?;
        if h.0 != last_gen {
            h.1.as_ref().map(|t| (h.0, t.clone()))
        } else {
            None
        }
    }

    pub fn current_host_text(&self) -> Option<String> {
        self.host_text.lock().ok().and_then(|h| h.1.clone())
    }
}

/// Manages background SPICE playback-channel audio + vdagent clipboard bridges keyed by `vm_id`.
#[derive(Default)]
pub struct SpiceAudioRegistry {
    hubs: Mutex<HashMap<String, Arc<AudioHub>>>,
    clipboards: Mutex<HashMap<String, Arc<ClipboardHub>>>,
    bridges: Mutex<HashMap<String, SpiceAudioEntry>>,
}

impl SpiceAudioRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn hub(&self, vm_id: &str) -> Arc<AudioHub> {
        let mut guard = self.hubs.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(vm_id.to_string())
            .or_insert_with(|| Arc::new(AudioHub::new()))
            .clone()
    }

    pub fn clipboard(&self, vm_id: &str) -> Arc<ClipboardHub> {
        let mut guard = self.clipboards.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(vm_id.to_string())
            .or_insert_with(|| Arc::new(ClipboardHub::new()))
            .clone()
    }

    pub fn set_host_clipboard(&self, vm_id: &str, text: String) {
        self.clipboard(vm_id).publish_from_host(text);
    }

    pub fn subscribe(&self, vm_id: &str) -> Receiver<Arc<AudioPacket>> {
        self.hub(vm_id).subscribe()
    }

    pub fn attach(&self, vm_id: String, spice_addr: String) {
        let hub = self.hub(&vm_id);
        let clipboard = self.clipboard(&vm_id);
        let mut bridges = self.bridges.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = bridges.get(&vm_id) {
            if existing.addr == spice_addr && !existing.stop.load(Ordering::Relaxed) {
                return;
            }
        }
        if let Some(mut old) = bridges.remove(&vm_id) {
            old.shutdown();
        }

        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = stop.clone();
        let addr_clone = spice_addr.clone();
        let vm_clone = vm_id.clone();

        let handle = thread::spawn(move || {
            run_spice_audio_loop(&vm_clone, &addr_clone, hub, clipboard, stop_clone);
        });

        info!(
            "Attached SPICE audio bridge for vm={} -> {}",
            vm_id, spice_addr
        );
        bridges.insert(
            vm_id,
            SpiceAudioEntry {
                addr: spice_addr,
                stop,
                handle: Some(handle),
            },
        );
    }

    pub fn detach(&self, vm_id: &str) {
        let mut bridges = self.bridges.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut entry) = bridges.remove(vm_id) {
            entry.shutdown();
            info!("Detached SPICE audio bridge for vm={}", vm_id);
        }
    }
}

/// Derives the default SPICE audio address from an RFB address.
/// Infinibay maps VNC port `6000 + N` to SPICE port `5900 + N` on the same host.
pub fn derive_spice_addr_from_rfb(rfb_addr: &str) -> Option<String> {
    let (host, port_str) = rfb_addr.rsplit_once(':')?;
    let rfb_port: u16 = port_str.parse().ok()?;
    let spice_port = if rfb_port >= 6000 {
        5900 + (rfb_port - 6000)
    } else {
        return None;
    };
    Some(format!("{host}:{spice_port}"))
}

fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

fn run_spice_audio_loop(
    vm_id: &str,
    addr: &str,
    hub: Arc<AudioHub>,
    clipboard: Arc<ClipboardHub>,
    stop: Arc<AtomicBool>,
) {
    let mut backoff_ms: u64 = 500;
    let mut consecutive_failures: u32 = 0;

    while !stop.load(Ordering::Relaxed) {
        match run_spice_audio_session(vm_id, addr, &hub, &clipboard, &stop) {
            Ok(()) => {
                backoff_ms = 500;
                consecutive_failures = 0;
            }
            Err(e) => {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                consecutive_failures = consecutive_failures.saturating_add(1);
                if consecutive_failures <= 3 || consecutive_failures.is_multiple_of(12) {
                    warn!(
                        "SPICE audio bridge (vm={}, {}) disconnected: {} — reconnecting in {}ms",
                        vm_id, addr, e, backoff_ms
                    );
                } else {
                    debug!(
                        "SPICE audio bridge (vm={}, {}) retry #{}: {} (next {}ms)",
                        vm_id, addr, consecutive_failures, e, backoff_ms
                    );
                }
            }
        }

        let mut slept = 0u64;
        while slept < backoff_ms && !stop.load(Ordering::Relaxed) {
            let chunk = (backoff_ms - slept).min(100);
            thread::sleep(Duration::from_millis(chunk));
            slept += chunk;
        }
        backoff_ms = (backoff_ms * 2).min(5000);
    }
}

struct SpiceConn {
    stream: TcpStream,
    mini_header: bool,
    serial: u64,
}

impl SpiceConn {
    fn connect(addr: &str, connection_id: u32, channel_type: u8, channel_id: u8) -> io::Result<Self> {
        let mut stream = TcpStream::connect(addr)?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

        // Build SpiceLinkMess (18 bytes) + 1 common_cap u32 (4 bytes) = 22 bytes.
        let common_caps: u32 = SPICE_COMMON_CAP_PROTOCOL_AUTH_SELECTION
            | SPICE_COMMON_CAP_AUTH_SPICE
            | SPICE_COMMON_CAP_MINI_HEADER;
        let mut mess = Vec::with_capacity(22);
        mess.extend_from_slice(&connection_id.to_le_bytes());
        mess.push(channel_type);
        mess.push(channel_id);
        mess.extend_from_slice(&1u32.to_le_bytes()); // num_common_caps
        mess.extend_from_slice(&0u32.to_le_bytes()); // num_channel_caps (0 => raw PCM S16LE)
        mess.extend_from_slice(&18u32.to_le_bytes()); // caps_offset
        mess.extend_from_slice(&common_caps.to_le_bytes());

        // SpiceLinkHeader (16 bytes)
        let mut hdr = Vec::with_capacity(16 + mess.len());
        hdr.extend_from_slice(&SPICE_MAGIC);
        hdr.extend_from_slice(&SPICE_VERSION_MAJOR.to_le_bytes());
        hdr.extend_from_slice(&SPICE_VERSION_MINOR.to_le_bytes());
        hdr.extend_from_slice(&(mess.len() as u32).to_le_bytes());
        hdr.extend_from_slice(&mess);
        stream.write_all(&hdr)?;

        // Read server SpiceLinkHeader (16 bytes)
        let mut srv_hdr = [0u8; 16];
        stream.read_exact(&mut srv_hdr)?;
        if srv_hdr[0..4] != SPICE_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid SPICE magic",
            ));
        }
        let reply_size = u32::from_le_bytes(srv_hdr[12..16].try_into().unwrap()) as usize;
        if !(4 + SPICE_TICKET_PUBKEY_BYTES + 12..=64 * 1024).contains(&reply_size) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid SPICE link reply size: {reply_size}"),
            ));
        }

        let mut reply = vec![0u8; reply_size];
        stream.read_exact(&mut reply)?;
        let link_err = u32::from_le_bytes(reply[0..4].try_into().unwrap());
        if link_err != 0 {
            return Err(io::Error::other(format!("SPICE link error {link_err}")));
        }

        let num_common_caps = u32::from_le_bytes(
            reply[4 + SPICE_TICKET_PUBKEY_BYTES..8 + SPICE_TICKET_PUBKEY_BYTES]
                .try_into()
                .unwrap(),
        ) as usize;
        let caps_offset = u32::from_le_bytes(
            reply[12 + SPICE_TICKET_PUBKEY_BYTES..16 + SPICE_TICKET_PUBKEY_BYTES]
                .try_into()
                .unwrap(),
        ) as usize;

        let mut server_common_caps = 0u32;
        if num_common_caps >= 1 && caps_offset + 4 <= reply.len() {
            server_common_caps =
                u32::from_le_bytes(reply[caps_offset..caps_offset + 4].try_into().unwrap());
        }

        // Send auth mechanism selection if server supports it.
        if (server_common_caps & SPICE_COMMON_CAP_PROTOCOL_AUTH_SELECTION) != 0 {
            // SPICE_COMMON_CAP_AUTH_SPICE = 1 (bit index 1)
            stream.write_all(&1u32.to_le_bytes())?;
        }

        // Encrypt the empty NUL-terminated ticket with the server's RSA-1024 public key
        // using RSA-OAEP (SHA-1), as required by libspice-server even with disable-ticketing=on.
        let pub_key_der = &reply[4..4 + SPICE_TICKET_PUBKEY_BYTES];
        let pub_key = RsaPublicKey::from_public_key_der(pub_key_der).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid SPICE RSA public key: {e}"),
            )
        })?;
        let mut rng = rand::thread_rng();
        let ticket = pub_key
            .encrypt(&mut rng, Oaep::new::<Sha1>(), b"\0")
            .map_err(|e| io::Error::other(format!("SPICE RSA-OAEP encrypt failed: {e}")))?;
        if ticket.len() != SPICE_TICKET_KEY_PAIR_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected SPICE encrypted ticket size: {}", ticket.len()),
            ));
        }
        stream.write_all(&ticket)?;

        let mut auth_result = [0u8; 4];
        stream.read_exact(&mut auth_result)?;
        let auth_err = u32::from_le_bytes(auth_result);
        if auth_err != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("SPICE auth rejected (code {auth_err}; ensure disable-ticketing=on)"),
            ));
        }

        let mini_header = (server_common_caps & SPICE_COMMON_CAP_MINI_HEADER) != 0;
        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
        Ok(Self {
            stream,
            mini_header,
            serial: 1,
        })
    }

    fn read_msg(&mut self) -> io::Result<Option<(u16, Vec<u8>)>> {
        let (msg_type, msg_size) = if self.mini_header {
            let mut hdr = [0u8; 6];
            match self.stream.read_exact(&mut hdr) {
                Ok(()) => {}
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut =>
                {
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
            let t = u16::from_le_bytes(hdr[0..2].try_into().unwrap());
            let sz = u32::from_le_bytes(hdr[2..6].try_into().unwrap()) as usize;
            (t, sz)
        } else {
            let mut hdr = [0u8; 18];
            match self.stream.read_exact(&mut hdr) {
                Ok(()) => {}
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut =>
                {
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
            let t = u16::from_le_bytes(hdr[8..10].try_into().unwrap());
            let sz = u32::from_le_bytes(hdr[10..14].try_into().unwrap()) as usize;
            (t, sz)
        };

        if msg_size > MAX_SPICE_MSG_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("SPICE message too large: {msg_size}"),
            ));
        }

        let mut payload = vec![0u8; msg_size];
        if msg_size > 0 {
            // Ensure we finish reading the payload even if timeout ticks mid-message.
            let mut read = 0;
            while read < msg_size {
                match self.stream.read(&mut payload[read..]) {
                    Ok(0) => {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "SPICE socket closed mid-message",
                        ));
                    }
                    Ok(n) => read += n,
                    Err(e)
                        if e.kind() == io::ErrorKind::WouldBlock
                            || e.kind() == io::ErrorKind::TimedOut =>
                    {
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(Some((msg_type, payload)))
    }

    fn write_msg(&mut self, msg_type: u16, payload: &[u8]) -> io::Result<()> {
        if self.mini_header {
            let mut hdr = [0u8; 6];
            hdr[0..2].copy_from_slice(&msg_type.to_le_bytes());
            hdr[2..6].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            self.stream.write_all(&hdr)?;
        } else {
            let mut hdr = [0u8; 18];
            hdr[0..8].copy_from_slice(&self.serial.to_le_bytes());
            hdr[8..10].copy_from_slice(&msg_type.to_le_bytes());
            hdr[10..14].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            self.serial = self.serial.wrapping_add(1);
            self.stream.write_all(&hdr)?;
        }
        if !payload.is_empty() {
            self.stream.write_all(payload)?;
        }
        Ok(())
    }

    fn handle_ping(&mut self, payload: &[u8]) -> io::Result<()> {
        if payload.len() >= 12 {
            // SPICE_MSGC_PONG echoes id (u32) + timestamp (u64).
            self.write_msg(SPICE_MSGC_PONG, &payload[0..12])?;
        }
        Ok(())
    }
}

fn send_vdagent_msg(conn: &mut SpiceConn, msg_type: u32, body: &[u8]) -> io::Result<()> {
    // VDAgentMessage header: protocol(u32), type(u32), opaque(u64), size(u32) = 20 bytes
    let mut full = Vec::with_capacity(20 + body.len());
    full.extend_from_slice(&VD_AGENT_PROTOCOL.to_le_bytes());
    full.extend_from_slice(&msg_type.to_le_bytes());
    full.extend_from_slice(&0u64.to_le_bytes());
    full.extend_from_slice(&(body.len() as u32).to_le_bytes());
    full.extend_from_slice(body);

    for chunk in full.chunks(VD_AGENT_MAX_DATA_SIZE) {
        conn.write_msg(SPICE_MSGC_MAIN_AGENT_DATA, chunk)?;
    }
    Ok(())
}

fn send_vdagent_announce_caps(conn: &mut SpiceConn, request: u32) -> io::Result<()> {
    let caps: u32 = VD_AGENT_CAP_CLIPBOARD_BY_DEMAND | VD_AGENT_CAP_CLIPBOARD_SELECTION;
    let mut body = Vec::with_capacity(8);
    body.extend_from_slice(&request.to_le_bytes());
    body.extend_from_slice(&caps.to_le_bytes());
    send_vdagent_msg(conn, VD_AGENT_ANNOUNCE_CAPABILITIES, &body)
}

fn send_vdagent_clipboard_grab(conn: &mut SpiceConn, use_selection: bool) -> io::Result<()> {
    let mut body = Vec::with_capacity(8);
    if use_selection {
        body.extend_from_slice(&[VD_AGENT_CLIPBOARD_SELECTION_CLIPBOARD, 0, 0, 0]);
    }
    body.extend_from_slice(&VD_AGENT_CLIPBOARD_UTF8_TEXT.to_le_bytes());
    send_vdagent_msg(conn, VD_AGENT_CLIPBOARD_GRAB, &body)
}

fn send_vdagent_clipboard_request(conn: &mut SpiceConn, use_selection: bool) -> io::Result<()> {
    let mut body = Vec::with_capacity(8);
    if use_selection {
        body.extend_from_slice(&[VD_AGENT_CLIPBOARD_SELECTION_CLIPBOARD, 0, 0, 0]);
    }
    body.extend_from_slice(&VD_AGENT_CLIPBOARD_UTF8_TEXT.to_le_bytes());
    send_vdagent_msg(conn, VD_AGENT_CLIPBOARD_REQUEST, &body)
}

fn send_vdagent_clipboard_data(
    conn: &mut SpiceConn,
    use_selection: bool,
    text: &str,
) -> io::Result<()> {
    let bytes = text.as_bytes();
    let mut body = Vec::with_capacity(8 + bytes.len());
    if use_selection {
        body.extend_from_slice(&[VD_AGENT_CLIPBOARD_SELECTION_CLIPBOARD, 0, 0, 0]);
    }
    body.extend_from_slice(&VD_AGENT_CLIPBOARD_UTF8_TEXT.to_le_bytes());
    body.extend_from_slice(bytes);
    send_vdagent_msg(conn, VD_AGENT_CLIPBOARD, &body)
}

fn run_spice_audio_session(
    vm_id: &str,
    addr: &str,
    hub: &Arc<AudioHub>,
    clipboard: &Arc<ClipboardHub>,
    stop: &Arc<AtomicBool>,
) -> io::Result<()> {
    // 1. Connect SPICE MAIN channel to obtain session_id (connection_id) and bridge vdagent clipboard.
    let mut main_conn = SpiceConn::connect(addr, 0, SPICE_CHANNEL_MAIN, 0)?;

    let mut session_id: Option<u32> = None;
    let mut init_agent_connected = false;
    for _ in 0..20 {
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        if let Some((msg_type, payload)) = main_conn.read_msg()? {
            if msg_type == SPICE_MSG_MAIN_INIT && payload.len() >= 4 {
                session_id = Some(u32::from_le_bytes(payload[0..4].try_into().unwrap()));
                if payload.len() >= 20 {
                    init_agent_connected =
                        u32::from_le_bytes(payload[16..20].try_into().unwrap()) != 0;
                }
                break;
            } else if msg_type == SPICE_MSG_PING {
                let _ = main_conn.handle_ping(&payload);
            }
        }
    }
    let session_id = session_id.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::TimedOut,
            "did not receive SPICE_MSG_MAIN_INIT",
        )
    })?;

    // 2. Connect SPICE PLAYBACK channel using session_id.
    let mut playback_conn = SpiceConn::connect(addr, session_id, SPICE_CHANNEL_PLAYBACK, 0)?;
    info!(
        "SPICE audio+clipboard connected for vm={} ({}, session_id={:#x}, agent={})",
        vm_id, addr, session_id, init_agent_connected
    );

    // Keep MAIN channel alive in background: answer PINGs and bridge bidirectional
    // SPICE vdagent clipboard (Host <-> Guest).
    let main_stop = Arc::new(AtomicBool::new(false));
    let main_stop_clone = main_stop.clone();
    let global_stop = stop.clone();
    let main_clipboard = Arc::clone(clipboard);
    let main_vm_id = vm_id.to_string();
    let main_thread = thread::spawn(move || {
        let _ = main_conn
            .stream
            .set_read_timeout(Some(Duration::from_millis(50)));
        let mut agent_ready = init_agent_connected;
        let mut use_selection = true;
        let mut last_host_clip_gen: u64 = 0;
        let mut agent_rx_buf: Vec<u8> = Vec::new();
        let mut agent_expected_total: Option<usize> = None;

        if agent_ready {
            let _ = main_conn.write_msg(SPICE_MSGC_MAIN_AGENT_START, &16u32.to_le_bytes());
            let _ = send_vdagent_announce_caps(&mut main_conn, 1);
        }

        while !main_stop_clone.load(Ordering::Relaxed) && !global_stop.load(Ordering::Relaxed) {
            // If host copied new text, grab guest clipboard so Ctrl+V in the VM fetches it.
            if agent_ready {
                if let Some((gen, _)) = main_clipboard.snapshot_host_if_newer(last_host_clip_gen) {
                    last_host_clip_gen = gen;
                    if let Err(e) = send_vdagent_clipboard_grab(&mut main_conn, use_selection) {
                        debug!("SPICE vdagent clipboard grab failed (vm={}): {}", main_vm_id, e);
                    }
                }
            }

            match main_conn.read_msg() {
                Ok(Some((SPICE_MSG_PING, payload))) => {
                    if main_conn.handle_ping(&payload).is_err() {
                        break;
                    }
                }
                Ok(Some((SPICE_MSG_MAIN_AGENT_CONNECTED, _)))
                | Ok(Some((SPICE_MSG_MAIN_AGENT_CONNECTED_TOKENS, _))) => {
                    agent_ready = true;
                    agent_rx_buf.clear();
                    agent_expected_total = None;
                    let _ = main_conn.write_msg(SPICE_MSGC_MAIN_AGENT_START, &16u32.to_le_bytes());
                    let _ = send_vdagent_announce_caps(&mut main_conn, 1);
                    info!("SPICE vdagent clipboard connected for vm={}", main_vm_id);
                }
                Ok(Some((SPICE_MSG_MAIN_AGENT_DISCONNECTED, _))) => {
                    agent_ready = false;
                    agent_rx_buf.clear();
                    agent_expected_total = None;
                }
                Ok(Some((SPICE_MSG_MAIN_AGENT_TOKEN, _))) => {}
                Ok(Some((SPICE_MSG_MAIN_AGENT_DATA, payload))) => {
                    // Return 1 flow-control token per chunk so vdagent never stalls.
                    let _ = main_conn.write_msg(SPICE_MSGC_MAIN_AGENT_TOKEN, &1u32.to_le_bytes());
                    if agent_rx_buf.len() + payload.len() > MAX_CLIPBOARD_BYTES + 64 {
                        agent_rx_buf.clear();
                        agent_expected_total = None;
                        continue;
                    }
                    agent_rx_buf.extend_from_slice(&payload);
                    if agent_expected_total.is_none() && agent_rx_buf.len() >= 20 {
                        let body_sz = u32::from_le_bytes(agent_rx_buf[16..20].try_into().unwrap())
                            as usize;
                        if body_sz > MAX_CLIPBOARD_BYTES {
                            agent_rx_buf.clear();
                            continue;
                        }
                        agent_expected_total = Some(20 + body_sz);
                    }
                    if let Some(total) = agent_expected_total {
                        if agent_rx_buf.len() >= total {
                            let msg_type =
                                u32::from_le_bytes(agent_rx_buf[4..8].try_into().unwrap());
                            let body = &agent_rx_buf[20..total];
                            match msg_type {
                                VD_AGENT_ANNOUNCE_CAPABILITIES => {
                                    if body.len() >= 8 {
                                        let req = u32::from_le_bytes(body[0..4].try_into().unwrap());
                                        let caps =
                                            u32::from_le_bytes(body[4..8].try_into().unwrap());
                                        use_selection =
                                            (caps & VD_AGENT_CAP_CLIPBOARD_SELECTION) != 0;
                                        if req != 0 {
                                            let _ = send_vdagent_announce_caps(&mut main_conn, 0);
                                        }
                                    }
                                }
                                VD_AGENT_CLIPBOARD_GRAB => {
                                    let (sel_ok, types_slice) = if use_selection {
                                        if body.len() >= 4 {
                                            (
                                                body[0] == VD_AGENT_CLIPBOARD_SELECTION_CLIPBOARD,
                                                &body[4..],
                                            )
                                        } else {
                                            (false, &[][..])
                                        }
                                    } else {
                                        (true, body)
                                    };
                                    if sel_ok {
                                        let has_utf8 = types_slice.as_chunks::<4>().0.iter().any(|c| {
                                            u32::from_le_bytes(*c) == VD_AGENT_CLIPBOARD_UTF8_TEXT
                                        });
                                        if has_utf8 {
                                            let _ = send_vdagent_clipboard_request(
                                                &mut main_conn,
                                                use_selection,
                                            );
                                        }
                                    }
                                }
                                VD_AGENT_CLIPBOARD => {
                                    let (sel_ok, rest) = if use_selection {
                                        if body.len() >= 8 {
                                            (
                                                body[0] == VD_AGENT_CLIPBOARD_SELECTION_CLIPBOARD,
                                                &body[4..],
                                            )
                                        } else {
                                            (false, &[][..])
                                        }
                                    } else {
                                        (body.len() >= 4, body)
                                    };
                                    if sel_ok && rest.len() >= 4 {
                                        let clip_type =
                                            u32::from_le_bytes(rest[0..4].try_into().unwrap());
                                        if clip_type == VD_AGENT_CLIPBOARD_UTF8_TEXT {
                                            let text = String::from_utf8_lossy(&rest[4..])
                                                .trim_end_matches('\0')
                                                .to_string();
                                            main_clipboard.publish_from_guest(text);
                                        }
                                    }
                                }
                                VD_AGENT_CLIPBOARD_REQUEST => {
                                    let (sel_ok, rest) = if use_selection {
                                        if body.len() >= 8 {
                                            (
                                                body[0] == VD_AGENT_CLIPBOARD_SELECTION_CLIPBOARD,
                                                &body[4..],
                                            )
                                        } else {
                                            (false, &[][..])
                                        }
                                    } else {
                                        (body.len() >= 4, body)
                                    };
                                    if sel_ok && rest.len() >= 4 {
                                        let req_type =
                                            u32::from_le_bytes(rest[0..4].try_into().unwrap());
                                        if req_type == VD_AGENT_CLIPBOARD_UTF8_TEXT {
                                            let text = main_clipboard
                                                .current_host_text()
                                                .unwrap_or_default();
                                            let _ = send_vdagent_clipboard_data(
                                                &mut main_conn,
                                                use_selection,
                                                &text,
                                            );
                                        }
                                    }
                                }
                                _ => {}
                            }
                            agent_rx_buf.drain(..total);
                            agent_expected_total = None;
                        }
                    }
                }
                Ok(Some(_)) | Ok(None) => {}
                Err(_) => break,
            }
        }
    });

    // 3. Stream SPICE PLAYBACK PCM chunks to subscribed InfiniGPU viewers.
    let mut channels: u8 = 2;
    let mut sample_rate: u32 = 48_000;
    let mut raw_mode = true;

    let result = loop {
        if stop.load(Ordering::Relaxed) {
            break Ok(());
        }
        match playback_conn.read_msg() {
            Ok(None) => continue,
            Ok(Some((SPICE_MSG_PING, payload))) => {
                if let Err(e) = playback_conn.handle_ping(&payload) {
                    break Err(e);
                }
            }
            Ok(Some((SPICE_MSG_PLAYBACK_MODE, payload))) => {
                if payload.len() >= 6 {
                    let mode = u16::from_le_bytes(payload[4..6].try_into().unwrap());
                    raw_mode = mode == SPICE_AUDIO_DATA_MODE_RAW;
                    debug!(
                        "SPICE audio (vm={}) playback mode={} (raw={})",
                        vm_id, mode, raw_mode
                    );
                }
            }
            Ok(Some((SPICE_MSG_PLAYBACK_START, payload))) => {
                if payload.len() >= 10 {
                    let ch = u32::from_le_bytes(payload[0..4].try_into().unwrap());
                    let fmt = u16::from_le_bytes(payload[4..6].try_into().unwrap());
                    let freq = u32::from_le_bytes(payload[6..10].try_into().unwrap());
                    if fmt == SPICE_AUDIO_FMT_S16 && (1..=2).contains(&ch) && (8000..=192_000).contains(&freq) {
                        channels = ch as u8;
                        sample_rate = freq;
                        info!(
                            "SPICE audio (vm={}) playback started: {}ch {}Hz S16LE",
                            vm_id, channels, sample_rate
                        );
                    }
                }
            }
            Ok(Some((SPICE_MSG_PLAYBACK_STOP, _))) => {
                debug!("SPICE audio (vm={}) playback stopped", vm_id);
            }
            Ok(Some((SPICE_MSG_PLAYBACK_DATA, payload))) => {
                if raw_mode && payload.len() > 4 {
                    let pcm = payload[4..].to_vec();
                    let pkt = Arc::new(AudioPacket {
                        codec: AudioCodec::PcmS16Le,
                        channels,
                        sample_rate,
                        timestamp_us: now_us(),
                        data: pcm,
                    });
                    hub.publish(pkt);
                }
            }
            Ok(Some(_)) => {}
            Err(e) => break Err(e),
        }
    };

    main_stop.store(true, Ordering::SeqCst);
    let _ = main_thread.join();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_spice_addr_maps_vnc_6000_to_spice_5900() {
        assert_eq!(
            derive_spice_addr_from_rfb("127.0.0.1:6000").as_deref(),
            Some("127.0.0.1:5900")
        );
        assert_eq!(
            derive_spice_addr_from_rfb("127.0.0.1:6005").as_deref(),
            Some("127.0.0.1:5905")
        );
        assert_eq!(derive_spice_addr_from_rfb("127.0.0.1:5900"), None);
    }
}
