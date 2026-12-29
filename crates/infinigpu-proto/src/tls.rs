//! Full-duplex synchronous TLS stream wrapper built on `rustls` and `std::net::TcpStream`.
//!
//! Lock ordering invariant: whenever both `tx_tcp` and `conn` are needed, **`tx_tcp` is always
//! locked before `conn`**. This guarantees that TLS encryption and TCP transmission stay strictly
//! serialized (preventing out-of-order TLS records / `bad record mac`), while `SplitTlsReader`
//! reads ciphertext from `rx_tcp` **without** holding either lock.

use rustls::{Connection, ProtocolVersion};
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
#[cfg(unix)]
use std::os::unix::io::{AsRawFd, RawFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Installs the `ring` crypto provider for `rustls` once (idempotent).
pub fn ensure_crypto_provider() {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
}

struct SplitTlsInner {
    tx_tcp: Mutex<TcpStream>,
    conn: Mutex<Connection>,
    peer_closed: AtomicBool,
    #[cfg(unix)]
    tx_fd: RawFd,
}

fn drain_wants_write(conn: &mut Connection) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    while conn.wants_write() {
        let n = conn.write_tls(&mut out)?;
        if n == 0 {
            break;
        }
    }
    Ok(out)
}

fn read_plaintext(conn: &mut Connection, buf: &mut [u8]) -> io::Result<usize> {
    match conn {
        Connection::Client(c) => c.reader().read(buf),
        Connection::Server(s) => s.reader().read(buf),
    }
}

fn write_plaintext(conn: &mut Connection, buf: &[u8]) -> io::Result<usize> {
    match conn {
        Connection::Client(c) => c.writer().write(buf),
        Connection::Server(s) => s.writer().write(buf),
    }
}

fn flush_plaintext(conn: &mut Connection) -> io::Result<()> {
    match conn {
        Connection::Client(c) => c.writer().flush(),
        Connection::Server(s) => s.writer().flush(),
    }
}

pub struct SplitTlsReader {
    inner: Arc<SplitTlsInner>,
    rx_tcp: TcpStream,
    raw_buf: Vec<u8>,
    raw_pos: usize,
    raw_len: usize,
}

#[derive(Clone)]
pub struct SplitTlsWriter {
    inner: Arc<SplitTlsInner>,
}

impl SplitTlsReader {
    pub fn tcp_ref(&self) -> &TcpStream {
        &self.rx_tcp
    }
}

impl SplitTlsWriter {
    pub fn shutdown(&self) {
        if let Ok(mut tx) = self.inner.tx_tcp.lock() {
            let encrypted = if let Ok(mut conn) = self.inner.conn.lock() {
                conn.send_close_notify();
                drain_wants_write(&mut conn).ok()
            } else {
                None
            };
            if let Some(out) = encrypted {
                if !out.is_empty() {
                    let _ = tx.write_all(&out);
                    let _ = tx.flush();
                }
            }
            let _ = tx.shutdown(Shutdown::Both);
        }
    }

    pub fn set_write_timeout(&self, dur: Option<std::time::Duration>) -> io::Result<()> {
        let tx = self
            .inner
            .tx_tcp
            .lock()
            .map_err(|_| io::Error::other("TLS tx lock poisoned"))?;
        tx.set_write_timeout(dur)
    }

    /// Returns the raw file descriptor of the underlying TCP socket for non-blocking ioctl queries
    /// (such as `TIOCOUTQ`) without acquiring the write mutex.
    #[cfg(unix)]
    pub fn raw_fd(&self) -> RawFd {
        self.inner.tx_fd
    }
}

impl Read for SplitTlsReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            {
                let mut conn = self
                    .inner
                    .conn
                    .lock()
                    .map_err(|_| io::Error::other("TLS conn lock poisoned"))?;
                match read_plaintext(&mut conn, buf) {
                    Ok(n) => return Ok(n),
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {}
                    Err(e) => return Err(e),
                }
            }

            if self.raw_pos >= self.raw_len {
                // Read ciphertext from the socket WITHOUT holding either mutex.
                let n = match self.rx_tcp.read(&mut self.raw_buf) {
                    Ok(0) => {
                        if self.inner.peer_closed.load(Ordering::Acquire) {
                            return Ok(0);
                        }
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "TLS peer closed connection without close_notify",
                        ));
                    }
                    Ok(n) => n,
                    Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                };
                self.raw_pos = 0;
                self.raw_len = n;
            }

            // Process one chunk of incoming TLS bytes under `conn` only so slow outgoing video
            // writes holding `tx_tcp` cannot stall mouse/keyboard reads, then loop back to drain
            // decrypted plaintext before feeding additional records (preventing rustls's
            // "received plaintext buffer full" error on multi-record TCP reads).
            let needs_write = {
                let mut conn = self
                    .inner
                    .conn
                    .lock()
                    .map_err(|_| io::Error::other("TLS conn lock poisoned"))?;
                let mut slice = &self.raw_buf[self.raw_pos..self.raw_len];
                let consumed = conn.read_tls(&mut slice)?;
                if consumed == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "TLS connection stopped consuming incoming bytes",
                    ));
                }
                self.raw_pos += consumed;
                let io_state = conn
                    .process_new_packets()
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                if io_state.peer_has_closed() {
                    self.inner.peer_closed.store(true, Ordering::Release);
                }
                conn.wants_write()
            };
            // Only acquire `tx_tcp` -> `conn` (preserving lock ordering) when rustls actually
            // queued a post-handshake message or alert to transmit.
            if needs_write {
                let mut tx = self
                    .inner
                    .tx_tcp
                    .lock()
                    .map_err(|_| io::Error::other("TLS tx lock poisoned"))?;
                let to_send = {
                    let mut conn = self
                        .inner
                        .conn
                        .lock()
                        .map_err(|_| io::Error::other("TLS conn lock poisoned"))?;
                    drain_wants_write(&mut conn)?
                };
                if !to_send.is_empty() {
                    tx.write_all(&to_send)?;
                    tx.flush()?;
                }
            }
        }
    }
}

impl Write for SplitTlsWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        // Hold `tx_tcp` across encrypt + write so TLS records can never be reordered on the wire.
        let mut tx = self
            .inner
            .tx_tcp
            .lock()
            .map_err(|_| io::Error::other("TLS tx lock poisoned"))?;
        let (written, encrypted) = {
            let mut conn = self
                .inner
                .conn
                .lock()
                .map_err(|_| io::Error::other("TLS conn lock poisoned"))?;
            let n = write_plaintext(&mut conn, buf)?;
            let enc = drain_wants_write(&mut conn)?;
            (n, enc)
        };
        if !encrypted.is_empty() {
            tx.write_all(&encrypted)?;
            tx.flush()?;
        }
        Ok(written)
    }

    fn write_vectored(&mut self, bufs: &[io::IoSlice<'_>]) -> io::Result<usize> {
        let mut tx = self
            .inner
            .tx_tcp
            .lock()
            .map_err(|_| io::Error::other("TLS tx lock poisoned"))?;
        let (written, encrypted) = {
            let mut conn = self
                .inner
                .conn
                .lock()
                .map_err(|_| io::Error::other("TLS conn lock poisoned"))?;
            let mut total = 0usize;
            for slice in bufs {
                let mut rem: &[u8] = slice;
                while !rem.is_empty() {
                    let n = write_plaintext(&mut conn, rem)?;
                    if n == 0 {
                        break;
                    }
                    total += n;
                    rem = &rem[n..];
                }
            }
            let enc = drain_wants_write(&mut conn)?;
            (total, enc)
        };
        if !encrypted.is_empty() {
            tx.write_all(&encrypted)?;
            tx.flush()?;
        }
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut tx = self
            .inner
            .tx_tcp
            .lock()
            .map_err(|_| io::Error::other("TLS tx lock poisoned"))?;
        let encrypted = {
            let mut conn = self
                .inner
                .conn
                .lock()
                .map_err(|_| io::Error::other("TLS conn lock poisoned"))?;
            flush_plaintext(&mut conn)?;
            drain_wants_write(&mut conn)?
        };
        if !encrypted.is_empty() {
            tx.write_all(&encrypted)?;
        }
        tx.flush()
    }
}

/// Completes the TLS handshake on `tcp` and returns split full-duplex reader/writer handles.
pub fn complete_handshake_and_split(
    mut tcp: TcpStream,
    mut conn: Connection,
) -> io::Result<(SplitTlsReader, SplitTlsWriter, Option<ProtocolVersion>)> {
    while conn.is_handshaking() {
        while conn.wants_write() {
            conn.write_tls(&mut tcp)?;
        }
        tcp.flush()?;
        if conn.wants_read() {
            let n = conn.read_tls(&mut tcp)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "EOF during TLS handshake",
                ));
            }
            conn.process_new_packets()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        }
    }
    while conn.wants_write() {
        conn.write_tls(&mut tcp)?;
    }
    tcp.flush()?;

    let version = conn.protocol_version();
    let tx_tcp = tcp.try_clone()?;
    #[cfg(unix)]
    let tx_fd = tx_tcp.as_raw_fd();
    let inner = Arc::new(SplitTlsInner {
        tx_tcp: Mutex::new(tx_tcp),
        conn: Mutex::new(conn),
        peer_closed: AtomicBool::new(false),
        #[cfg(unix)]
        tx_fd,
    });
    let reader = SplitTlsReader {
        inner: Arc::clone(&inner),
        rx_tcp: tcp,
        raw_buf: vec![0u8; 32 * 1024],
        raw_pos: 0,
        raw_len: 0,
    };
    let writer = SplitTlsWriter { inner };
    Ok((reader, writer, version))
}

/// Unified reader supporting both plaintext TCP (local dev) and TLS 1.2/1.3.
pub enum StreamReader {
    Plain(TcpStream),
    Tls(SplitTlsReader),
}

impl StreamReader {
    pub fn is_tls(&self) -> bool {
        matches!(self, Self::Tls(_))
    }

    pub fn set_read_timeout(&self, dur: Option<std::time::Duration>) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.set_read_timeout(dur),
            Self::Tls(r) => r.tcp_ref().set_read_timeout(dur),
        }
    }
}

impl Read for StreamReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(r) => r.read(buf),
        }
    }
}

/// Unified writer supporting both plaintext TCP (local dev) and TLS 1.2/1.3.
pub enum StreamWriter {
    Plain(TcpStream),
    Tls(SplitTlsWriter),
}

impl StreamWriter {
    pub fn is_tls(&self) -> bool {
        matches!(self, Self::Tls(_))
    }

    pub fn shutdown(&self) {
        match self {
            Self::Plain(s) => {
                let _ = s.shutdown(Shutdown::Both);
            }
            Self::Tls(w) => w.shutdown(),
        }
    }

    pub fn try_clone(&self) -> io::Result<Self> {
        match self {
            Self::Plain(s) => Ok(Self::Plain(s.try_clone()?)),
            Self::Tls(w) => Ok(Self::Tls(w.clone())),
        }
    }

    pub fn set_write_timeout(&self, dur: Option<std::time::Duration>) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.set_write_timeout(dur),
            Self::Tls(w) => w.set_write_timeout(dur),
        }
    }

    #[cfg(unix)]
    pub fn raw_fd(&self) -> RawFd {
        match self {
            Self::Plain(s) => s.as_raw_fd(),
            Self::Tls(w) => w.raw_fd(),
        }
    }
}

impl Write for StreamWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(w) => w.write(buf),
        }
    }

    fn write_vectored(&mut self, bufs: &[io::IoSlice<'_>]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.write_vectored(bufs),
            Self::Tls(w) => w.write_vectored(bufs),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(w) => w.flush(),
        }
    }
}

/// Splits a plaintext `TcpStream` into `StreamReader` / `StreamWriter`.
pub fn split_plain(tcp: TcpStream) -> io::Result<(StreamReader, StreamWriter)> {
    let tx = tcp.try_clone()?;
    Ok((StreamReader::Plain(tcp), StreamWriter::Plain(tx)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName};
    use rustls::{ClientConfig, ClientConnection, RootCertStore, ServerConfig, ServerConnection};
    use std::io::IoSlice;
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    // Test CA + Server EC P-256 certificate chain for `localhost` / `127.0.0.1` (valid 2020..2100).
    const TEST_CA_DER: &[u8] = &[
        48, 130, 1, 95, 48, 130, 1, 5, 160, 3, 2, 1, 2, 2, 20, 91, 13, 203, 220, 10, 79, 173, 213,
        212, 187, 152, 226, 205, 30, 72, 85, 114, 162, 198, 139, 48, 10, 6, 8, 42, 134, 72, 206,
        61, 4, 3, 2, 48, 28, 49, 26, 48, 24, 6, 3, 85, 4, 3, 12, 17, 73, 110, 102, 105, 110, 105,
        71, 80, 85, 32, 84, 101, 115, 116, 32, 67, 65, 48, 32, 23, 13, 50, 48, 48, 49, 48, 49, 48,
        48, 48, 48, 48, 48, 90, 24, 15, 50, 49, 48, 48, 48, 49, 48, 49, 48, 48, 48, 48, 48, 48, 90,
        48, 28, 49, 26, 48, 24, 6, 3, 85, 4, 3, 12, 17, 73, 110, 102, 105, 110, 105, 71, 80, 85,
        32, 84, 101, 115, 116, 32, 67, 65, 48, 89, 48, 19, 6, 7, 42, 134, 72, 206, 61, 2, 1, 6, 8,
        42, 134, 72, 206, 61, 3, 1, 7, 3, 66, 0, 4, 19, 83, 199, 232, 140, 125, 177, 127, 78, 108,
        254, 77, 178, 10, 143, 17, 64, 75, 74, 214, 50, 196, 254, 130, 137, 213, 37, 105, 84, 4,
        229, 112, 227, 238, 249, 103, 79, 232, 207, 238, 158, 79, 251, 145, 244, 109, 78, 152, 207,
        109, 195, 120, 44, 86, 64, 31, 122, 170, 12, 3, 169, 115, 86, 254, 163, 35, 48, 33, 48, 15,
        6, 3, 85, 29, 19, 1, 1, 255, 4, 5, 48, 3, 1, 1, 255, 48, 14, 6, 3, 85, 29, 15, 1, 1, 255,
        4, 4, 3, 2, 1, 6, 48, 10, 6, 8, 42, 134, 72, 206, 61, 4, 3, 2, 3, 72, 0, 48, 69, 2, 32,
        120, 177, 202, 53, 103, 167, 59, 229, 116, 130, 118, 41, 139, 42, 13, 25, 244, 126, 82, 75,
        76, 235, 159, 208, 174, 211, 100, 26, 0, 86, 205, 211, 2, 33, 0, 136, 79, 76, 127, 152,
        248, 164, 218, 225, 110, 193, 40, 34, 209, 113, 50, 200, 142, 218, 34, 14, 69, 49, 124,
        240, 242, 251, 153, 27, 214, 222, 25,
    ];

    const TEST_SRV_DER: &[u8] = &[
        48, 130, 1, 134, 48, 130, 1, 43, 160, 3, 2, 1, 2, 2, 20, 111, 180, 164, 35, 4, 14, 245,
        105, 27, 185, 184, 172, 168, 25, 101, 63, 109, 80, 232, 72, 48, 10, 6, 8, 42, 134, 72, 206,
        61, 4, 3, 2, 48, 28, 49, 26, 48, 24, 6, 3, 85, 4, 3, 12, 17, 73, 110, 102, 105, 110, 105,
        71, 80, 85, 32, 84, 101, 115, 116, 32, 67, 65, 48, 32, 23, 13, 50, 48, 48, 49, 48, 49, 48,
        48, 48, 48, 48, 48, 90, 24, 15, 50, 49, 48, 48, 48, 49, 48, 49, 48, 48, 48, 48, 48, 48, 90,
        48, 20, 49, 18, 48, 16, 6, 3, 85, 4, 3, 12, 9, 108, 111, 99, 97, 108, 104, 111, 115, 116,
        48, 89, 48, 19, 6, 7, 42, 134, 72, 206, 61, 2, 1, 6, 8, 42, 134, 72, 206, 61, 3, 1, 7, 3,
        66, 0, 4, 244, 44, 253, 187, 178, 37, 101, 24, 9, 214, 114, 97, 185, 244, 213, 189, 86,
        122, 252, 121, 4, 164, 75, 170, 77, 106, 162, 121, 155, 177, 158, 68, 65, 164, 203, 121,
        208, 70, 70, 168, 203, 147, 171, 112, 83, 157, 172, 49, 17, 45, 235, 10, 152, 255, 73, 113,
        147, 211, 159, 1, 71, 96, 192, 184, 163, 81, 48, 79, 48, 12, 6, 3, 85, 29, 19, 1, 1, 255,
        4, 2, 48, 0, 48, 14, 6, 3, 85, 29, 15, 1, 1, 255, 4, 4, 3, 2, 7, 128, 48, 19, 6, 3, 85, 29,
        37, 4, 12, 48, 10, 6, 8, 43, 6, 1, 5, 5, 7, 3, 1, 48, 26, 6, 3, 85, 29, 17, 4, 19, 48, 17,
        130, 9, 108, 111, 99, 97, 108, 104, 111, 115, 116, 135, 4, 127, 0, 0, 1, 48, 10, 6, 8, 42,
        134, 72, 206, 61, 4, 3, 2, 3, 73, 0, 48, 70, 2, 33, 0, 237, 14, 193, 181, 137, 247, 154,
        219, 99, 134, 197, 2, 156, 195, 140, 132, 214, 242, 0, 113, 229, 174, 111, 85, 112, 208,
        149, 251, 175, 23, 208, 47, 2, 33, 0, 185, 11, 16, 98, 18, 49, 3, 72, 147, 163, 21, 33, 7,
        237, 69, 53, 143, 183, 64, 44, 179, 75, 242, 147, 179, 69, 114, 56, 95, 212, 232, 148,
    ];

    const TEST_KEY_DER: &[u8] = &[
        48, 129, 135, 2, 1, 0, 48, 19, 6, 7, 42, 134, 72, 206, 61, 2, 1, 6, 8, 42, 134, 72, 206,
        61, 3, 1, 7, 4, 109, 48, 107, 2, 1, 1, 4, 32, 2, 73, 220, 50, 141, 125, 9, 246, 42, 208,
        56, 123, 45, 255, 89, 78, 220, 70, 60, 179, 159, 43, 36, 147, 14, 185, 206, 73, 222, 59,
        251, 78, 161, 68, 3, 66, 0, 4, 244, 44, 253, 187, 178, 37, 101, 24, 9, 214, 114, 97, 185,
        244, 213, 189, 86, 122, 252, 121, 4, 164, 75, 170, 77, 106, 162, 121, 155, 177, 158, 68,
        65, 164, 203, 121, 208, 70, 70, 168, 203, 147, 171, 112, 83, 157, 172, 49, 17, 45, 235, 10,
        152, 255, 73, 113, 147, 211, 159, 1, 71, 96, 192, 184,
    ];

    fn make_tls_configs() -> (Arc<ServerConfig>, Arc<ClientConfig>) {
        ensure_crypto_provider();
        let ca_cert = CertificateDer::from(TEST_CA_DER.to_vec());
        let srv_cert = CertificateDer::from(TEST_SRV_DER.to_vec());
        let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(TEST_KEY_DER.to_vec()));
        #[allow(deprecated)]
        let server_cfg = ServerConfig::builder()
            .with_no_client_auth()
            .with_single_cert(vec![srv_cert, ca_cert.clone()], key)
            .expect("build server TLS config");
        let mut roots = RootCertStore::empty();
        roots.add(ca_cert).expect("add test root CA cert");
        #[allow(deprecated)]
        let client_cfg = ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth();
        (Arc::new(server_cfg), Arc::new(client_cfg))
    }

    #[test]
    fn split_plain_full_duplex_and_controls() {
        ensure_crypto_provider();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let (mut r, w) = split_plain(sock).unwrap();
            assert!(!r.is_tls());
            assert!(!w.is_tls());
            r.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            w.set_write_timeout(Some(Duration::from_secs(2))).unwrap();
            #[cfg(unix)]
            assert!(w.raw_fd() >= 0);

            let mut buf = [0u8; 11];
            r.read_exact(&mut buf).unwrap();
            assert_eq!(&buf, b"hello plain");

            let mut w2 = w.try_clone().unwrap();
            let bufs = [IoSlice::new(b"reply "), IoSlice::new(b"vectored")];
            let n = w2.write_vectored(&bufs).unwrap();
            assert!(n > 0);
            if n < 14 {
                w2.write_all(&b"reply vectored"[n..]).unwrap();
            }
            w2.flush().unwrap();
            w.shutdown();
        });

        let sock = TcpStream::connect(addr).unwrap();
        let (mut r, mut w) = split_plain(sock).unwrap();
        w.write_all(b"hello plain").unwrap();
        w.flush().unwrap();

        let mut reply = [0u8; 14];
        r.read_exact(&mut reply).unwrap();
        assert_eq!(&reply, b"reply vectored");
        server.join().unwrap();
    }

    #[test]
    fn tls_handshake_split_full_duplex_large_transfer_and_close_notify() {
        let (server_cfg, client_cfg) = make_tls_configs();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let large_payload: Vec<u8> = (0..96 * 1024).map(|i| (i % 251) as u8).collect();
        let expected_large = large_payload.clone();

        let server = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let conn = Connection::Server(ServerConnection::new(server_cfg).unwrap());
            let (r, w, ver) = complete_handshake_and_split(sock, conn).unwrap();
            assert!(matches!(
                ver,
                Some(ProtocolVersion::TLSv1_3 | ProtocolVersion::TLSv1_2)
            ));
            let mut sr = StreamReader::Tls(r);
            let mut sw = StreamWriter::Tls(w);
            assert!(sr.is_tls());
            assert!(sw.is_tls());
            sr.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            sw.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
            #[cfg(unix)]
            assert!(sw.raw_fd() >= 0);

            // Empty read/write are no-ops.
            assert_eq!(sr.read(&mut []).unwrap(), 0);
            assert_eq!(sw.write(&[]).unwrap(), 0);

            // Receive multi-record payload (> 32 KiB raw_buf).
            let mut got = vec![0u8; expected_large.len()];
            sr.read_exact(&mut got).unwrap();
            assert_eq!(got, expected_large);

            // Reply using cloned writer + write_vectored.
            let mut sw2 = sw.try_clone().unwrap();
            let bufs = [IoSlice::new(b"tls-"), IoSlice::new(b"ack-ok")];
            let written = sw2.write_vectored(&bufs).unwrap();
            assert_eq!(written, 10);
            sw2.flush().unwrap();

            // Send close_notify and shut down cleanly.
            sw.shutdown();
        });

        let sock = TcpStream::connect(addr).unwrap();
        let server_name = ServerName::try_from("localhost").unwrap();
        let conn = Connection::Client(ClientConnection::new(client_cfg, server_name).unwrap());
        let (r, w, ver) = complete_handshake_and_split(sock, conn).unwrap();
        assert!(matches!(
            ver,
            Some(ProtocolVersion::TLSv1_3 | ProtocolVersion::TLSv1_2)
        ));
        let mut cr = StreamReader::Tls(r);
        let mut cw = StreamWriter::Tls(w);

        cw.write_all(&large_payload).unwrap();
        cw.flush().unwrap();

        let mut ack = [0u8; 10];
        cr.read_exact(&mut ack).unwrap();
        assert_eq!(&ack, b"tls-ack-ok");

        // Peer sent close_notify, so subsequent read returns clean EOF (Ok(0)).
        let mut tail = [0u8; 8];
        assert_eq!(cr.read(&mut tail).unwrap(), 0);

        server.join().unwrap();
    }

    #[test]
    fn tls_handshake_eof_and_unclean_peer_close_return_unexpected_eof() {
        let (server_cfg, client_cfg) = make_tls_configs();

        // 1. Peer closes immediately during handshake.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let drop_peer = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            drop(sock);
        });
        let sock = TcpStream::connect(addr).unwrap();
        let conn = Connection::Client(
            ClientConnection::new(Arc::clone(&client_cfg), ServerName::try_from("localhost").unwrap())
                .unwrap(),
        );
        let err = match complete_handshake_and_split(sock, conn) {
            Ok(_) => panic!("expected EOF error during TLS handshake"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        drop_peer.join().unwrap();

        // 2. Peer drops TCP after handshake without sending close_notify.
        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let abrupt_server = thread::spawn(move || {
            let (sock, _) = listener2.accept().unwrap();
            let conn = Connection::Server(ServerConnection::new(server_cfg).unwrap());
            let (r, w, _) = complete_handshake_and_split(sock, conn).unwrap();
            // Drop without calling `w.shutdown()` (no close_notify).
            drop(r);
            drop(w);
        });
        let sock2 = TcpStream::connect(addr2).unwrap();
        let conn2 = Connection::Client(
            ClientConnection::new(client_cfg, ServerName::try_from("localhost").unwrap()).unwrap(),
        );
        let (mut cr, _cw, _) = complete_handshake_and_split(sock2, conn2).unwrap();
        let mut buf = [0u8; 16];
        let err = cr.read(&mut buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        abrupt_server.join().unwrap();
    }
}
