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

            let mut offset = 0;
            while offset < n {
                // Process incoming TLS bytes under `conn` only so slow outgoing video writes
                // holding `tx_tcp` cannot stall mouse/keyboard reads.
                let needs_write = {
                    let mut conn = self
                        .inner
                        .conn
                        .lock()
                        .map_err(|_| io::Error::other("TLS conn lock poisoned"))?;
                    let mut slice = &self.raw_buf[offset..n];
                    let consumed = conn.read_tls(&mut slice)?;
                    if consumed == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "TLS connection stopped consuming incoming bytes",
                        ));
                    }
                    offset += consumed;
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
