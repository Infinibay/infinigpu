//! Unix `SOCK_SEQPACKET` + `SO_PEERCRED` + `SCM_RIGHTS` server for the Helios Present (`HPRS`)
//! zero-copy presentation socket (`/run/helios/present.sock`).

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

#[cfg(unix)]
use std::collections::HashSet;
#[cfg(unix)]
use std::mem::size_of;
#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
#[cfg(unix)]
use std::thread;

#[cfg(unix)]
use log::{debug, info, warn};

use crate::server::HostState;

use super::registry::HeliosPresentRegistry;
use super::wire::DEFAULT_HELIOS_PRESENT_SOCK;

#[cfg(unix)]
use super::wire::{
    read_u16_le, ExtraPlaneLayout, PresentSlot, RegisterSwapchainImage, SetCursorHeader,
    UnregisterSurface, HELIOS_PRESENT_MAGIC, HPRS_MSG_PRESENT_SLOT,
    HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE, HPRS_MSG_SET_CURSOR, HPRS_MSG_UNREGISTER_SURFACE,
    MAX_EXTRA_PLANES, MAX_HPRS_CURSOR_DIM, PRESENT_FLAG_HAS_SYNC_FD, REG_FLAG_MULTI_PLANE,
};

/// Resolves the HPRS socket path from `HELIOS_PRESENT_SOCK`, returning `None` if explicitly
/// disabled (`""` or `"none"`).
pub fn present_sock_path_from_env() -> Option<PathBuf> {
    match std::env::var("HELIOS_PRESENT_SOCK") {
        Ok(v) => {
            let trimmed = v.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        }
        Err(_) => Some(PathBuf::from(DEFAULT_HELIOS_PRESENT_SOCK)),
    }
}

#[cfg(unix)]
#[repr(C, align(8))]
struct CmsgBuf([u8; 64]);

#[cfg(unix)]
fn bind_seqpacket_listener(path: &Path) -> io::Result<OwnedFd> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }

    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_socket() {
            std::fs::remove_file(path)?;
        } else {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{} exists and is not a Unix socket", path.display()),
            ));
        }
    }

    let raw_bytes = path.as_os_str().as_bytes();
    let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    if raw_bytes.len() >= addr.sun_path.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("present socket path too long: {}", path.display()),
        ));
    }
    for (i, &b) in raw_bytes.iter().enumerate() {
        addr.sun_path[i] = b as libc::c_char;
    }

    let fd = unsafe {
        libc::socket(
            libc::AF_UNIX,
            libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK,
            0,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };

    let rc = unsafe {
        libc::bind(
            owned.as_raw_fd(),
            (&addr as *const libc::sockaddr_un).cast(),
            size_of::<libc::sockaddr_un>() as libc::socklen_t,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }

    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o660));

    let rc = unsafe { libc::listen(owned.as_raw_fd(), 16) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }

    Ok(owned)
}

#[cfg(target_os = "linux")]
fn verify_peer_cred(fd: RawFd) -> io::Result<libc::ucred> {
    let mut cred = libc::ucred {
        pid: 0,
        uid: u32::MAX,
        gid: u32::MAX,
    };
    let mut len = size_of::<libc::ucred>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let my_uid = unsafe { libc::geteuid() };
    if cred.uid != 0 && cred.uid != my_uid {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "SO_PEERCRED rejected peer pid={} uid={} (expected uid=0 or {})",
                cred.pid, cred.uid, my_uid
            ),
        ));
    }
    Ok(cred)
}

#[cfg(all(unix, not(target_os = "linux")))]
fn verify_peer_cred(_fd: RawFd) -> io::Result<()> {
    Ok(())
}

#[cfg(unix)]
fn recv_seqpacket_with_fds(sock: RawFd, buf: &mut [u8]) -> io::Result<(usize, Vec<OwnedFd>)> {
    let mut iov = libc::iovec {
        iov_base: buf.as_mut_ptr().cast(),
        iov_len: buf.len(),
    };
    let mut cmsg_buf = CmsgBuf([0u8; 64]);
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.0.as_mut_ptr().cast();
    msg.msg_controllen = cmsg_buf.0.len() as _;

    #[cfg(target_os = "linux")]
    let flags = libc::MSG_CMSG_CLOEXEC;
    #[cfg(not(target_os = "linux"))]
    let flags = 0;

    let n = unsafe { libc::recvmsg(sock, &mut msg, flags) };
    if n < 0 {
        return Err(io::Error::last_os_error());
    }

    let mut fds = Vec::new();
    unsafe {
        let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let hdr_len = libc::CMSG_LEN(0) as usize;
                let total_len = (*cmsg).cmsg_len as usize;
                if total_len >= hdr_len {
                    let count = (total_len - hdr_len) / size_of::<RawFd>();
                    let data_ptr = libc::CMSG_DATA(cmsg);
                    for i in 0..count {
                        let mut raw_fd: RawFd = -1;
                        std::ptr::copy_nonoverlapping(
                            data_ptr.add(i * size_of::<RawFd>()),
                            (&mut raw_fd as *mut RawFd).cast::<u8>(),
                            size_of::<RawFd>(),
                        );
                        if raw_fd >= 0 {
                            fds.push(OwnedFd::from_raw_fd(raw_fd));
                        }
                    }
                }
            }
            cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
        }
    }

    Ok((n as usize, fds))
}

#[cfg(unix)]
fn send_seqpacket(sock: RawFd, payload: &[u8]) -> io::Result<()> {
    let sent = unsafe {
        libc::send(
            sock,
            payload.as_ptr().cast(),
            payload.len(),
            libc::MSG_NOSIGNAL,
        )
    };
    if sent < 0 {
        return Err(io::Error::last_os_error());
    }
    if sent as usize != payload.len() {
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            format!("short HPRS send ({sent} != {})", payload.len()),
        ));
    }
    Ok(())
}

#[cfg(unix)]
fn handle_client_connection(
    client: OwnedFd,
    registry: Arc<HeliosPresentRegistry>,
    host_state: Option<Arc<HostState>>,
    stop: Arc<AtomicBool>,
) {
    let tv = libc::timeval {
        tv_sec: 0,
        tv_usec: 250_000,
    };
    unsafe {
        libc::setsockopt(
            client.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_RCVTIMEO,
            (&tv as *const libc::timeval).cast(),
            size_of::<libc::timeval>() as libc::socklen_t,
        );
    }

    let client_id = registry.alloc_client_id();
    let mut owned_surfaces: HashSet<(u64, u64)> = HashSet::new();
    let max_pkt_bytes = (SetCursorHeader::SIZE
        + (MAX_HPRS_CURSOR_DIM as usize) * (MAX_HPRS_CURSOR_DIM as usize) * 4)
        .max(RegisterSwapchainImage::SIZE + MAX_EXTRA_PLANES * ExtraPlaneLayout::SIZE + 64);
    let mut pkt_buf = vec![0u8; max_pkt_bytes];

    while !stop.load(Ordering::Acquire) {
        let (n, fds) = match recv_seqpacket_with_fds(client.as_raw_fd(), &mut pkt_buf) {
            Ok((0, _)) => break,
            Ok(res) => res,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut
                    || e.kind() == io::ErrorKind::Interrupted =>
            {
                continue;
            }
            Err(e) => {
                debug!("Helios HPRS client recv ended: {e}");
                break;
            }
        };

        if n < 6 || pkt_buf[0..4] != HELIOS_PRESENT_MAGIC {
            warn!("Helios HPRS: ignoring malformed packet (len={n})");
            drop(fds);
            continue;
        }
        let msg_type = read_u16_le(&pkt_buf, 4);
        match msg_type {
            HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE => {
                let Some(reg) = RegisterSwapchainImage::from_le_bytes(&pkt_buf[..n]) else {
                    warn!("Helios HPRS: truncated RegisterSwapchainImage ({n} B)");
                    drop(fds);
                    continue;
                };
                let mut extra_planes = Vec::new();
                if (reg.flags & REG_FLAG_MULTI_PLANE) != 0 && reg.plane_count > 1 {
                    let extra_count = (reg.plane_count as usize - 1).min(MAX_EXTRA_PLANES);
                    let mut off = reg.extra_planes_offset();
                    for _ in 0..extra_count {
                        if off < n {
                            if let Some(p) = ExtraPlaneLayout::from_le_bytes(&pkt_buf[off..n]) {
                                extra_planes.push(p);
                                off += ExtraPlaneLayout::SIZE;
                            }
                        }
                    }
                }
                match registry.register_swapchain_image_for_client(
                    &reg,
                    extra_planes,
                    fds,
                    client_id,
                    host_state.as_deref(),
                ) {
                    Ok(_) => {
                        owned_surfaces.insert((reg.vm_id_hash, reg.surface_id));
                    }
                    Err(e) => {
                        warn!("Helios HPRS RegisterSwapchainImage rejected: {e}");
                    }
                }
            }
            HPRS_MSG_PRESENT_SLOT => {
                let Some(slot) = PresentSlot::from_le_bytes(&pkt_buf[..n]) else {
                    warn!("Helios HPRS: truncated PresentSlot ({n} B)");
                    drop(fds);
                    continue;
                };
                let sync_fd = if (slot.flags & PRESENT_FLAG_HAS_SYNC_FD) != 0 {
                    fds.into_iter().next()
                } else {
                    drop(fds);
                    None
                };
                let ack = registry.handle_present_slot(&slot, sync_fd, host_state.as_deref());
                if let Err(e) = send_seqpacket(client.as_raw_fd(), &ack.to_le_bytes()) {
                    debug!("Helios HPRS PresentAck send failed: {e}");
                    break;
                }
            }
            HPRS_MSG_UNREGISTER_SURFACE => {
                drop(fds);
                if let Some(unreg) = UnregisterSurface::from_le_bytes(&pkt_buf[..n]) {
                    registry.unregister_surface_for_client(
                        unreg.vm_id_hash,
                        unreg.surface_id,
                        Some(client_id),
                        host_state.as_deref(),
                    );
                    owned_surfaces.remove(&(unreg.vm_id_hash, unreg.surface_id));
                } else {
                    warn!("Helios HPRS: truncated UnregisterSurface ({n} B)");
                }
            }
            HPRS_MSG_SET_CURSOR => {
                drop(fds);
                if let Some(hdr) = SetCursorHeader::from_le_bytes(&pkt_buf[..n]) {
                    registry.handle_set_cursor(
                        &hdr,
                        &pkt_buf[SetCursorHeader::SIZE..n],
                        host_state.as_deref(),
                    );
                } else {
                    warn!("Helios HPRS: truncated SetCursorHeader ({n} B)");
                }
            }
            other => {
                drop(fds);
                warn!("Helios HPRS: unknown msg_type={other} (len={n})");
            }
        }
    }

    // Deterministic cleanup of all surfaces owned by this disconnected client (also restores desktop).
    for (vm_hash, surface_id) in owned_surfaces {
        registry.unregister_surface_for_client(
            vm_hash,
            surface_id,
            Some(client_id),
            host_state.as_deref(),
        );
    }
}

/// Running handle for the Helios `HPRS` Unix `SOCK_SEQPACKET` server.
pub struct HeliosPresentServer {
    sock_path: PathBuf,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl HeliosPresentServer {
    #[cfg(unix)]
    pub fn spawn(
        sock_path: PathBuf,
        registry: Arc<HeliosPresentRegistry>,
        host_state: Option<Arc<HostState>>,
    ) -> io::Result<Self> {
        let listener = bind_seqpacket_listener(&sock_path)?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let path_log = sock_path.clone();

        let join = thread::Builder::new()
            .name("helios-hprs-accept".into())
            .spawn(move || {
                info!(
                    "Helios zero-copy present HPRS server listening on {} (SOCK_SEQPACKET, SO_PEERCRED)",
                    path_log.display()
                );
                let mut client_threads: Vec<JoinHandle<()>> = Vec::new();
                while !stop_bg.load(Ordering::Acquire) {
                    let mut pfd = libc::pollfd {
                        fd: listener.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    let prc = unsafe { libc::poll(&mut pfd, 1, 100) };
                    if prc <= 0 || (pfd.revents & libc::POLLIN) == 0 {
                        continue;
                    }
                    #[cfg(target_os = "linux")]
                    let client_fd = unsafe {
                        libc::accept4(
                            listener.as_raw_fd(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            libc::SOCK_CLOEXEC,
                        )
                    };
                    #[cfg(not(target_os = "linux"))]
                    let client_fd = unsafe {
                        libc::accept(
                            listener.as_raw_fd(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        )
                    };
                    if client_fd < 0 {
                        let err = io::Error::last_os_error();
                        if err.kind() != io::ErrorKind::WouldBlock
                            && err.kind() != io::ErrorKind::Interrupted
                        {
                            warn!("Helios HPRS accept error: {err}");
                        }
                        continue;
                    }
                    let client = unsafe { OwnedFd::from_raw_fd(client_fd) };
                    if let Err(e) = verify_peer_cred(client.as_raw_fd()) {
                        warn!("Helios HPRS rejecting unauthorized peer: {e}");
                        drop(client);
                        continue;
                    }

                    let reg = Arc::clone(&registry);
                    let hs = host_state.clone();
                    let st = Arc::clone(&stop_bg);
                    client_threads.retain(|h| !h.is_finished());
                    if let Ok(h) = thread::Builder::new()
                        .name("helios-hprs-client".into())
                        .spawn(move || handle_client_connection(client, reg, hs, st))
                    {
                        client_threads.push(h);
                    }
                }
                for h in client_threads {
                    let _ = h.join();
                }
            })?;

        Ok(Self {
            sock_path,
            stop,
            join: Some(join),
        })
    }

    #[cfg(not(unix))]
    pub fn spawn(
        sock_path: PathBuf,
        _registry: Arc<HeliosPresentRegistry>,
        _host_state: Option<Arc<HostState>>,
    ) -> io::Result<Self> {
        Ok(Self {
            sock_path,
            stop: Arc::new(AtomicBool::new(true)),
            join: None,
        })
    }

    pub fn sock_path(&self) -> &Path {
        &self.sock_path
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileTypeExt;
            if let Ok(meta) = std::fs::symlink_metadata(&self.sock_path) {
                if meta.file_type().is_socket() {
                    let _ = std::fs::remove_file(&self.sock_path);
                }
            }
        }
    }
}

impl Drop for HeliosPresentServer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Convenience helper for `server.rs` to start the `HPRS` listener in the background.
pub fn spawn_helios_present_server(
    sock_path: PathBuf,
    state: Arc<HostState>,
) -> io::Result<HeliosPresentServer> {
    let registry = Arc::clone(&state.helios_present);
    HeliosPresentServer::spawn(sock_path, registry, Some(state))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn present_server_spawn_binds_socket_and_stop_cleans_up() {
        let sock_path = std::env::temp_dir().join(format!(
            "infinigpu-hprs-srv-unit-{}-{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let registry = Arc::new(HeliosPresentRegistry::new());
        let mut srv = HeliosPresentServer::spawn(sock_path.clone(), registry, None)
            .expect("spawn HPRS seqpacket server");
        assert_eq!(srv.sock_path(), sock_path.as_path());
        assert!(sock_path.exists());

        // Second stop is idempotent and removes the socket file
        srv.stop();
        assert!(!sock_path.exists());
        srv.stop();

        // present_sock_path_from_env returns None when disabled or Some(non-empty path)
        if let Some(p) = present_sock_path_from_env() {
            assert!(!p.as_os_str().is_empty());
        }
    }
}
