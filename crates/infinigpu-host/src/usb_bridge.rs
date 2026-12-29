//! Per-viewer USB Redirection bridge forwarding raw `usbredir` protocol bytes
//! between an `infinigpu-client` TCP session and QEMU's `-device usb-redir`
//! Unix sockets at `<dbus_dir>/<vm_id>-usb<slot>.sock` (slots 0..=3).

use infinigpu_proto::tls::StreamWriter;
use infinigpu_proto::{
    encode_usb_redir_data, Frame, MsgType, UsbRedirAction, UsbRedirControl,
};
use log::{debug, info, warn};
use std::collections::{HashMap, HashSet};
use std::io::{self, Read, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub const DEFAULT_HOST_DBUS_DIR: &str = "/tmp/infinigpu-dbus";
pub const MAX_USB_SLOTS: u8 = infinigpu_proto::MAX_USB_SLOTS as u8; // slots 0..=3
const USB_READ_BUF_LEN: usize = 64 * 1024;
const USB_WRITE_QUEUE_DEPTH: usize = 64;

fn claimed_usb_slots() -> &'static Mutex<HashSet<(String, u8)>> {
    static CLAIMED: OnceLock<Mutex<HashSet<(String, u8)>>> = OnceLock::new();
    CLAIMED.get_or_init(|| Mutex::new(HashSet::new()))
}

struct UsbSlotClaim {
    vm_id: String,
    slot: u8,
}

impl UsbSlotClaim {
    fn try_acquire(vm_id: &str, slot: u8) -> Option<Self> {
        let mut set = claimed_usb_slots()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let key = (vm_id.to_string(), slot);
        if set.insert(key) {
            Some(Self {
                vm_id: vm_id.to_string(),
                slot,
            })
        } else {
            None
        }
    }
}

impl Drop for UsbSlotClaim {
    fn drop(&mut self) {
        if let Ok(mut set) = claimed_usb_slots().lock() {
            set.remove(&(self.vm_id.clone(), self.slot));
        }
    }
}

/// Returns the host directory used for per-VM QEMU D-Bus, USB redir sockets,
/// and 9p client-share directories (`INFINIGPU_HOST_DBUS_DIR` or `/tmp/infinigpu-dbus`).
pub fn host_dbus_dir() -> PathBuf {
    std::env::var("INFINIGPU_HOST_DBUS_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_HOST_DBUS_DIR))
}

fn is_safe_vm_id(vm_id: &str) -> bool {
    !vm_id.is_empty()
        && vm_id.len() <= 128
        && !vm_id.starts_with('.')
        && !vm_id.contains("..")
        && vm_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
}

/// Computes the Unix socket path `<dbus_dir>/<vm_id>-usb<slot>.sock` for a VM and slot.
pub fn usb_socket_path(dbus_dir: &Path, vm_id: &str, slot: u8) -> Result<PathBuf, String> {
    if !is_safe_vm_id(vm_id) {
        return Err(format!("invalid vm_id for USB socket: {vm_id:?}"));
    }
    if slot >= MAX_USB_SLOTS {
        return Err(format!(
            "USB slot {slot} out of range (expected 0..={})",
            MAX_USB_SLOTS - 1
        ));
    }
    Ok(dbus_dir.join(format!("{vm_id}-usb{slot}.sock")))
}

struct ActiveUsbSlot {
    stream: UnixStream,
    tx: Option<SyncSender<Vec<u8>>>,
    stop: Arc<AtomicBool>,
    reader: Option<JoinHandle<()>>,
    writer_thread: Option<JoinHandle<()>>,
    _claim: UsbSlotClaim,
}

impl ActiveUsbSlot {
    fn close(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        drop(self.tx.take());
        let _ = self.stream.shutdown(Shutdown::Both);
        if let Some(handle) = self.writer_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.reader.take() {
            let _ = handle.join();
        }
    }
}

/// Per-viewer-session manager for active QEMU `usb-redir` Unix socket connections.
/// Dropping this struct shuts down and closes all active USB sockets so QEMU
/// cleanly unplugs every virtual USB device on client disconnect.
pub struct UsbRedirSession {
    vm_id: String,
    dbus_dir: PathBuf,
    writer: Arc<Mutex<StreamWriter>>,
    seq: Arc<AtomicU32>,
    slots: HashMap<u8, ActiveUsbSlot>,
}

impl UsbRedirSession {
    pub fn new(
        vm_id: String,
        writer: Arc<Mutex<StreamWriter>>,
        seq: Arc<AtomicU32>,
    ) -> Self {
        Self::with_dbus_dir(vm_id, host_dbus_dir(), writer, seq)
    }

    pub fn with_dbus_dir(
        vm_id: String,
        dbus_dir: PathBuf,
        writer: Arc<Mutex<StreamWriter>>,
        seq: Arc<AtomicU32>,
    ) -> Self {
        Self {
            vm_id,
            dbus_dir,
            writer,
            seq,
            slots: HashMap::new(),
        }
    }

    /// Handles an incoming `UsbRedirControl` message from the client and returns
    /// the `UsbRedirControl` reply (`Ack` or `Error`) to send back.
    pub fn handle_control(&mut self, ctrl: UsbRedirControl) -> UsbRedirControl {
        match ctrl.action {
            UsbRedirAction::Attach => self.attach(ctrl),
            UsbRedirAction::Detach => self.detach(ctrl),
            UsbRedirAction::Ack | UsbRedirAction::Error => UsbRedirControl {
                slot: ctrl.slot,
                action: UsbRedirAction::Ack,
                vendor_id: ctrl.vendor_id,
                product_id: ctrl.product_id,
                label: ctrl.label,
            },
        }
    }

    fn attach(&mut self, ctrl: UsbRedirControl) -> UsbRedirControl {
        let sock_path = match usb_socket_path(&self.dbus_dir, &self.vm_id, ctrl.slot) {
            Ok(p) => p,
            Err(msg) => {
                return UsbRedirControl {
                    slot: ctrl.slot,
                    action: UsbRedirAction::Error,
                    vendor_id: ctrl.vendor_id,
                    product_id: ctrl.product_id,
                    label: Some(msg),
                };
            }
        };

        // Detach any existing connection on this slot owned by this session before re-attaching.
        if let Some(prev) = self.slots.remove(&ctrl.slot) {
            prev.close();
        }

        // Enforce exclusive ownership of `(vm_id, slot)` across concurrent viewer sessions.
        let Some(claim) = UsbSlotClaim::try_acquire(&self.vm_id, ctrl.slot) else {
            return UsbRedirControl {
                slot: ctrl.slot,
                action: UsbRedirAction::Error,
                vendor_id: ctrl.vendor_id,
                product_id: ctrl.product_id,
                label: Some(format!(
                    "USB slot {} for vm {} is already attached by another viewer",
                    ctrl.slot, self.vm_id
                )),
            };
        };

        // Refuse to follow symbolic links for the QEMU USB socket path.
        if let Ok(meta) = std::fs::symlink_metadata(&sock_path) {
            if meta.file_type().is_symlink() {
                warn!(
                    "Rejected symlink USB socket for vm={} slot={} ({})",
                    self.vm_id,
                    ctrl.slot,
                    sock_path.display()
                );
                return UsbRedirControl {
                    slot: ctrl.slot,
                    action: UsbRedirAction::Error,
                    vendor_id: ctrl.vendor_id,
                    product_id: ctrl.product_id,
                    label: Some("USB socket path must not be a symbolic link".into()),
                };
            }
        }

        let stream = match UnixStream::connect(&sock_path) {
            Ok(s) => s,
            Err(e) => {
                warn!(
                    "USB redir connect failed for vm={} slot={} ({}): {}",
                    self.vm_id,
                    ctrl.slot,
                    sock_path.display(),
                    e
                );
                return UsbRedirControl {
                    slot: ctrl.slot,
                    action: UsbRedirAction::Error,
                    vendor_id: ctrl.vendor_id,
                    product_id: ctrl.product_id,
                    label: Some(format!(
                        "failed to connect USB socket {}: {}",
                        sock_path.display(),
                        e
                    )),
                };
            }
        };

        let mut read_stream = match stream.try_clone() {
            Ok(s) => s,
            Err(e) => {
                return UsbRedirControl {
                    slot: ctrl.slot,
                    action: UsbRedirAction::Error,
                    vendor_id: ctrl.vendor_id,
                    product_id: ctrl.product_id,
                    label: Some(format!("failed to clone USB socket: {e}")),
                };
            }
        };

        let mut write_stream = match stream.try_clone() {
            Ok(s) => s,
            Err(e) => {
                return UsbRedirControl {
                    slot: ctrl.slot,
                    action: UsbRedirAction::Error,
                    vendor_id: ctrl.vendor_id,
                    product_id: ctrl.product_id,
                    label: Some(format!("failed to clone USB write socket: {e}")),
                };
            }
        };

        let _ = read_stream.set_read_timeout(Some(Duration::from_millis(200)));
        let _ = write_stream.set_write_timeout(Some(Duration::from_secs(2)));

        let stop = Arc::new(AtomicBool::new(false));
        let stop_t = stop.clone();
        let stop_w = stop.clone();
        let writer_t = self.writer.clone();
        let seq_t = self.seq.clone();
        let slot = ctrl.slot;
        let vm_id_t = self.vm_id.clone();
        let vm_id_w = self.vm_id.clone();
        let ctrl_vid = ctrl.vendor_id;
        let ctrl_pid = ctrl.product_id;

        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(USB_WRITE_QUEUE_DEPTH);
        let writer_thread = match thread::Builder::new()
            .name(format!("usb-redir-tx-{}-{}", self.vm_id, slot))
            .spawn(move || {
                while !stop_w.load(Ordering::Relaxed) {
                    let Ok(chunk) = rx.recv() else {
                        break;
                    };
                    if let Err(e) = write_stream.write_all(&chunk) {
                        if !stop_w.load(Ordering::Relaxed) {
                            warn!(
                                "USB redir async write failed for vm={} slot={}: {}",
                                vm_id_w, slot, e
                            );
                            let _ = write_stream.shutdown(Shutdown::Both);
                        }
                        break;
                    }
                }
            }) {
            Ok(h) => h,
            Err(e) => {
                return UsbRedirControl {
                    slot: ctrl.slot,
                    action: UsbRedirAction::Error,
                    vendor_id: ctrl.vendor_id,
                    product_id: ctrl.product_id,
                    label: Some(format!("failed to spawn USB writer thread: {e}")),
                };
            }
        };

        let reader = match thread::Builder::new()
            .name(format!("usb-redir-{}-{}", self.vm_id, slot))
            .spawn(move || {
                let mut buf = vec![0u8; USB_READ_BUF_LEN];
                let mut notify_detach = false;
                while !stop_t.load(Ordering::Relaxed) {
                    match read_stream.read(&mut buf) {
                        Ok(0) => {
                            debug!("QEMU USB redir EOF for vm={} slot={}", vm_id_t, slot);
                            notify_detach = !stop_t.load(Ordering::Relaxed);
                            break;
                        }
                        Ok(n) => {
                            let payload = encode_usb_redir_data(slot, &buf[..n]);
                            let seq = seq_t.fetch_add(1, Ordering::Relaxed);
                            let frame = Frame::new(MsgType::UsbRedirData, seq, payload);
                            let write_ok = writer_t
                                .lock()
                                .ok()
                                .map(|mut w| frame.write_to(&mut *w).is_ok())
                                .unwrap_or(false);
                            if !write_ok {
                                break;
                            }
                        }
                        Err(ref e)
                            if e.kind() == io::ErrorKind::WouldBlock
                                || e.kind() == io::ErrorKind::TimedOut
                                || e.kind() == io::ErrorKind::Interrupted =>
                        {
                            continue;
                        }
                        Err(e) => {
                            if !stop_t.load(Ordering::Relaxed) {
                                debug!(
                                    "QEMU USB redir read error for vm={} slot={}: {}",
                                    vm_id_t, slot, e
                                );
                                notify_detach = true;
                            }
                            break;
                        }
                    }
                }
                if notify_detach {
                    let detach_ctrl = UsbRedirControl {
                        slot,
                        action: UsbRedirAction::Detach,
                        vendor_id: ctrl_vid,
                        product_id: ctrl_pid,
                        label: Some("QEMU USB slot closed".into()),
                    };
                    let seq = seq_t.fetch_add(1, Ordering::Relaxed);
                    if let Ok(frame) = Frame::json(MsgType::UsbRedirControl, seq, &detach_ctrl) {
                        if let Ok(mut w) = writer_t.lock() {
                            let _ = frame.write_to(&mut *w);
                        }
                    }
                }
            }) {
            Ok(h) => h,
            Err(e) => {
                stop.store(true, Ordering::SeqCst);
                drop(tx);
                let _ = stream.shutdown(Shutdown::Both);
                let _ = writer_thread.join();
                return UsbRedirControl {
                    slot: ctrl.slot,
                    action: UsbRedirAction::Error,
                    vendor_id: ctrl.vendor_id,
                    product_id: ctrl.product_id,
                    label: Some(format!("failed to spawn USB reader thread: {e}")),
                };
            }
        };

        self.slots.insert(
            slot,
            ActiveUsbSlot {
                stream,
                tx: Some(tx),
                stop,
                reader: Some(reader),
                writer_thread: Some(writer_thread),
                _claim: claim,
            },
        );
        info!(
            "USB redir attached vm={} slot={} socket={} label={:?}",
            self.vm_id,
            slot,
            sock_path.display(),
            ctrl.label
        );
        UsbRedirControl {
            slot,
            action: UsbRedirAction::Ack,
            vendor_id: ctrl.vendor_id,
            product_id: ctrl.product_id,
            label: ctrl.label,
        }
    }

    fn detach(&mut self, ctrl: UsbRedirControl) -> UsbRedirControl {
        if let Some(active) = self.slots.remove(&ctrl.slot) {
            active.close();
            info!("USB redir detached vm={} slot={}", self.vm_id, ctrl.slot);
        }
        UsbRedirControl {
            slot: ctrl.slot,
            action: UsbRedirAction::Ack,
            vendor_id: ctrl.vendor_id,
            product_id: ctrl.product_id,
            label: ctrl.label,
        }
    }

    /// Enqueues raw `usbredir` bytes to the slot's non-blocking writer queue so stalled
    /// QEMU USB sockets never block the viewer's mouse/keyboard input reader thread.
    pub fn handle_data(&mut self, slot: u8, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let detach_reason = if let Some(active) = self.slots.get(&slot) {
            if let Some(ref tx) = active.tx {
                match tx.try_send(data.to_vec()) {
                    Ok(()) => None,
                    Err(TrySendError::Full(_)) => Some("USB write queue full".to_string()),
                    Err(TrySendError::Disconnected(_)) => {
                        Some("USB writer thread exited".to_string())
                    }
                }
            } else {
                Some("USB slot closed".to_string())
            }
        } else {
            debug!(
                "Ignoring UsbRedirData for unattached slot={} vm={}",
                slot, self.vm_id
            );
            return;
        };

        if let Some(reason) = detach_reason {
            warn!(
                "USB redir enqueue failed for vm={} slot={}: {} — detaching slot",
                self.vm_id, slot, reason
            );
            if let Some(active) = self.slots.remove(&slot) {
                active.close();
            }
        }
    }

    /// Shuts down and drops all active USB redirection sockets.
    pub fn detach_all(&mut self) {
        for (slot, active) in self.slots.drain() {
            debug!("Closing USB redir slot={} for vm={}", slot, self.vm_id);
            active.close();
        }
    }
}

impl Drop for UsbRedirSession {
    fn drop(&mut self) {
        self.detach_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infinigpu_proto::decode_usb_redir_data;
    use std::net::{TcpListener, TcpStream};
    use std::os::unix::net::UnixListener;

    #[test]
    fn usb_socket_path_validation() {
        let base = Path::new("/tmp/infinigpu-dbus");
        assert_eq!(
            usb_socket_path(base, "vm-123", 0).unwrap(),
            PathBuf::from("/tmp/infinigpu-dbus/vm-123-usb0.sock")
        );
        assert_eq!(
            usb_socket_path(base, "vm-123", 3).unwrap(),
            PathBuf::from("/tmp/infinigpu-dbus/vm-123-usb3.sock")
        );
        assert!(usb_socket_path(base, "vm-123", 4).is_err());
        assert!(usb_socket_path(base, "vm-123", 255).is_err());
        assert!(usb_socket_path(base, "../escape", 0).is_err());
        assert!(usb_socket_path(base, "..\\escape", 0).is_err());
        assert!(usb_socket_path(base, "vm/sub", 0).is_err());
        assert!(usb_socket_path(base, "vm\0id", 0).is_err());
        assert!(usb_socket_path(base, ".hidden", 0).is_err());
        assert!(usb_socket_path(base, "vm..id", 0).is_err());
        assert!(usb_socket_path(base, "vm id", 0).is_err());
        assert!(usb_socket_path(base, "", 0).is_err());
    }

    #[test]
    fn usb_bridge_roundtrip_over_unix_socket() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "infinigpu-usb-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let sock_path = tmp_dir.join("vm-test-usb1.sock");
        let unix_listener = UnixListener::bind(&sock_path).unwrap();

        // Echo server simulating QEMU's `-device usb-redir` Unix socket.
        let qemu_thread = thread::spawn(move || {
            let (mut conn, _) = unix_listener.accept().unwrap();
            let mut buf = [0u8; 64];
            let n = conn.read(&mut buf).unwrap();
            assert_eq!(&buf[..n], b"usbredir-hello");
            conn.write_all(b"qemu-ack").unwrap();
            // Wait until client disconnects.
            let _ = conn.read(&mut buf);
        });

        let tcp_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = tcp_listener.local_addr().unwrap();
        let mut client_tcp = TcpStream::connect(addr).unwrap();
        client_tcp
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let (server_tcp, _) = tcp_listener.accept().unwrap();

        let writer = Arc::new(Mutex::new(StreamWriter::Plain(server_tcp)));
        let seq = Arc::new(AtomicU32::new(1));
        let mut session = UsbRedirSession::with_dbus_dir(
            "vm-test".into(),
            tmp_dir.clone(),
            writer,
            seq,
        );

        let ack = session.handle_control(UsbRedirControl {
            slot: 1,
            action: UsbRedirAction::Attach,
            vendor_id: Some(0x1234),
            product_id: Some(0x5678),
            label: Some("Test USB".into()),
        });
        assert_eq!(ack.action, UsbRedirAction::Ack);
        assert_eq!(ack.slot, 1);

        session.handle_data(1, b"usbredir-hello");

        let frame = Frame::read_from(&mut client_tcp).unwrap();
        assert_eq!(frame.msg_type, MsgType::UsbRedirData);
        let (slot, payload) = decode_usb_redir_data(&frame.payload).unwrap();
        assert_eq!(slot, 1);
        assert_eq!(payload, b"qemu-ack");

        // Detach cleanly closes the Unix socket.
        let det_ack = session.handle_control(UsbRedirControl {
            slot: 1,
            action: UsbRedirAction::Detach,
            vendor_id: None,
            product_id: None,
            label: None,
        });
        assert_eq!(det_ack.action, UsbRedirAction::Ack);

        qemu_thread.join().unwrap();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn usb_bridge_rejects_invalid_slots_and_missing_sockets() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "infinigpu-usb-err-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let tcp_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = tcp_listener.local_addr().unwrap();
        let _client_tcp = TcpStream::connect(addr).unwrap();
        let (server_tcp, _) = tcp_listener.accept().unwrap();

        let writer = Arc::new(Mutex::new(StreamWriter::Plain(server_tcp)));
        let seq = Arc::new(AtomicU32::new(1));
        let mut session = UsbRedirSession::with_dbus_dir(
            "vm-missing".into(),
            tmp_dir.clone(),
            writer,
            seq,
        );

        // Slot >= MAX_USB_SLOTS returns Error
        let bad_slot = session.handle_control(UsbRedirControl {
            slot: 9,
            action: UsbRedirAction::Attach,
            vendor_id: None,
            product_id: None,
            label: None,
        });
        assert_eq!(bad_slot.action, UsbRedirAction::Error);

        // Missing QEMU Unix socket returns Error
        let missing = session.handle_control(UsbRedirControl {
            slot: 0,
            action: UsbRedirAction::Attach,
            vendor_id: Some(0x1111),
            product_id: Some(0x2222),
            label: None,
        });
        assert_eq!(missing.action, UsbRedirAction::Error);

        // Sending data or detaching an unattached slot is a safe no-op / Ack
        session.handle_data(0, b"orphan");
        let det = session.handle_control(UsbRedirControl {
            slot: 0,
            action: UsbRedirAction::Detach,
            vendor_id: None,
            product_id: None,
            label: None,
        });
        assert_eq!(det.action, UsbRedirAction::Ack);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
