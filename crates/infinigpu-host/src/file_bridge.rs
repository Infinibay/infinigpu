//! Per-viewer Client File Upload & Directory Sync receiver.
//!
//! Streams files safely into `<dbus_dir>/shares/<vm_id>/<rel_path>`, which QEMU
//! exposes to the guest VM via `virtio-9p-pci` at `/mnt/client-share`.

use crate::usb_bridge::host_dbus_dir;
use infinigpu_proto::{has_disallowed_control_chars, FileTransferAck, FileTransferStart};
use log::{debug, info, warn};
use std::collections::HashMap;
#[cfg(not(unix))]
use std::fs::OpenOptions;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

/// Maximum size accepted for a single uploaded file (2 GiB).
pub const MAX_FILE_TRANSFER_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Maximum concurrent in-flight uploads per viewer session (prevents FD exhaustion DoS).
pub const MAX_CONCURRENT_TRANSFERS: usize = 16;

/// Default per-VM share directory quota (10 GiB), overrideable via `INFINIGPU_SHARE_QUOTA_BYTES`.
pub const DEFAULT_VM_SHARE_QUOTA_BYTES: u64 = 10 * 1024 * 1024 * 1024;

/// Guest mount point for the QEMU `virtio-9p-pci` client share.
pub const GUEST_SHARE_MOUNT: &str = "/mnt/client-share";

/// Returns the configured per-VM share directory quota in bytes.
pub fn configured_vm_share_quota_bytes() -> u64 {
    std::env::var("INFINIGPU_SHARE_QUOTA_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_VM_SHARE_QUOTA_BYTES)
}

/// Computes the total size in bytes of regular files under `root` without following symlinks.
fn dir_size_bytes(root: &Path) -> u64 {
    let mut total: u64 = 0;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            } else if meta.is_dir() {
                stack.push(path);
            }
        }
    }
    total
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

#[cfg(not(unix))]
/// Ensures no existing component along `clean_rel` under `canon_base` is a symbolic link.
/// Prevents a guest VM with write access to the 9p share from planting symlinks that
/// redirect host uploads, temp files, or deletions outside `canon_base`.
fn verify_no_symlink_components(canon_base: &Path, clean_rel: &Path) -> Result<(), String> {
    let components: Vec<_> = clean_rel.components().collect();
    let mut cur = canon_base.to_path_buf();
    for (idx, comp) in components.iter().enumerate() {
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err("path must not traverse or target a symbolic link".into());
                }
                let is_last = idx + 1 == components.len();
                if !is_last && !meta.is_dir() {
                    return Err("parent path component is not a directory".into());
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Remaining components do not exist yet; nothing further can be a symlink.
                break;
            }
            Err(e) => {
                return Err(format!("failed to inspect path metadata: {e}"));
            }
        }
    }
    Ok(())
}

/// Strictly sanitizes a client-supplied relative path for file transfer / folder sync.
///
/// Rejects empty paths, null bytes, absolute paths, Windows drive prefixes,
/// backslashes, and any `.` or `..` traversal components. Returns the normalized
/// POSIX-style relative string and corresponding `PathBuf`.
pub fn sanitize_rel_path(raw: &str) -> Result<(String, PathBuf), String> {
    if raw.is_empty() {
        return Err("rel_path must not be empty".into());
    }
    if raw.contains('\0') {
        return Err("rel_path must not contain null bytes".into());
    }
    if has_disallowed_control_chars(raw) {
        return Err("rel_path must not contain control or bidi override characters".into());
    }
    if raw.starts_with('/') || raw.starts_with('\\') {
        return Err("rel_path must not be absolute".into());
    }
    if raw.contains('\\') {
        return Err("rel_path must use '/' separators (backslashes rejected)".into());
    }
    // Reject Windows drive prefixes like "C:foo" even on Linux.
    if raw.len() >= 2 && raw.as_bytes()[0].is_ascii_alphabetic() && raw.as_bytes()[1] == b':' {
        return Err("rel_path must not contain a drive prefix".into());
    }

    // Validate raw '/' segments explicitly because `Path::components()` elides interior `.` and `//`.
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(format!("invalid path segment in rel_path: {seg:?}"));
        }
    }

    let mut clean_parts: Vec<&str> = Vec::new();
    let mut clean_path = PathBuf::new();

    for comp in Path::new(raw).components() {
        match comp {
            Component::Normal(os_seg) => {
                let seg = os_seg
                    .to_str()
                    .ok_or_else(|| "rel_path contains invalid UTF-8".to_string())?;
                if seg.is_empty() || seg == "." || seg == ".." {
                    return Err(format!("invalid path segment in rel_path: {seg:?}"));
                }
                clean_parts.push(seg);
                clean_path.push(seg);
            }
            Component::ParentDir => {
                return Err("rel_path must not contain '..' components".into());
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err("rel_path must not be absolute".into());
            }
            Component::CurDir => {
                return Err("rel_path must not contain '.' components".into());
            }
        }
    }

    if clean_parts.is_empty() {
        return Err("rel_path resolves to empty path".into());
    }

    Ok((clean_parts.join("/"), clean_path))
}

#[cfg(unix)]
mod unix_fs {
    use std::ffi::CString;
    use std::fs::File;
    use std::io;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd};
    use std::path::Path;

    pub fn cstr(name: &str) -> Result<CString, String> {
        CString::new(name).map_err(|_| format!("path component contains null byte: {name:?}"))
    }

    fn map_dir_open_err(err: io::Error) -> String {
        match err.raw_os_error() {
            Some(libc::ELOOP) => "path must not traverse or target a symbolic link".into(),
            Some(libc::ENOTDIR) => "parent path component is not a directory".into(),
            _ => format!("failed to open directory: {err}"),
        }
    }

    pub fn open_base_dir(canon_base: &Path) -> Result<OwnedFd, String> {
        let c_path = CString::new(canon_base.as_os_str().as_bytes())
            .map_err(|_| "share base directory contains null byte".to_string())?;
        let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        let fd = unsafe { libc::open(c_path.as_ptr(), flags) };
        if fd < 0 {
            Err(format!(
                "failed to open share dir {}: {}",
                canon_base.display(),
                io::Error::last_os_error()
            ))
        } else {
            Ok(unsafe { OwnedFd::from_raw_fd(fd) })
        }
    }

    /// Walks `parent_components` starting from `base_fd` using `openat` with
    /// `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` at every step so intermediate symlinks
    /// can never be traversed. When `create` is true, missing directories are created
    /// with `mkdirat`. When `create` is false and a component is missing, returns `Ok(None)`.
    pub fn open_parent_dir(
        mut cur: OwnedFd,
        parent_components: &[&str],
        create: bool,
    ) -> Result<Option<OwnedFd>, String> {
        let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        for comp in parent_components {
            let c_name = cstr(comp)?;
            if create {
                let rc = unsafe { libc::mkdirat(cur.as_raw_fd(), c_name.as_ptr(), 0o755) };
                if rc < 0 {
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() != Some(libc::EEXIST) {
                        return Err(format!("failed to create parent directory: {err}"));
                    }
                }
            }
            let fd = unsafe { libc::openat(cur.as_raw_fd(), c_name.as_ptr(), flags) };
            if fd < 0 {
                let err = io::Error::last_os_error();
                if !create && err.kind() == io::ErrorKind::NotFound {
                    return Ok(None);
                }
                return Err(map_dir_open_err(err));
            }
            // Drop closes the previous directory fd automatically.
            cur = unsafe { OwnedFd::from_raw_fd(fd) };
        }
        Ok(Some(cur))
    }

    pub enum EntryKind {
        Missing,
        Symlink,
        Other,
    }

    pub fn entry_kind_at(dir_fd: &OwnedFd, name: &CString) -> io::Result<EntryKind> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::fstatat(
                dir_fd.as_raw_fd(),
                name.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc == 0 {
            if (st.st_mode & libc::S_IFMT) == libc::S_IFLNK {
                Ok(EntryKind::Symlink)
            } else {
                Ok(EntryKind::Other)
            }
        } else {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::NotFound {
                Ok(EntryKind::Missing)
            } else {
                Err(err)
            }
        }
    }

    pub fn create_temp_file_at(dir_fd: &OwnedFd, temp_name: &CString) -> Result<File, String> {
        match entry_kind_at(dir_fd, temp_name) {
            Ok(EntryKind::Symlink) => {
                return Err("temp path must not be a symbolic link".into());
            }
            Ok(EntryKind::Other) => {
                let _ = unlink_at(dir_fd, temp_name);
            }
            Ok(EntryKind::Missing) => {}
            Err(e) => {
                return Err(format!("failed to inspect temp file: {e}"));
            }
        }

        let flags = libc::O_CREAT | libc::O_EXCL | libc::O_WRONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        let fd = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                temp_name.as_ptr(),
                flags,
                0o644 as libc::c_uint,
            )
        };
        if fd < 0 {
            let err = io::Error::last_os_error();
            Err(format!("failed to create temp file: {err}"))
        } else {
            Ok(unsafe { File::from_raw_fd(fd) })
        }
    }

    pub fn rename_at(dir_fd: &OwnedFd, from: &CString, to: &CString) -> io::Result<()> {
        let rc = unsafe {
            libc::renameat(
                dir_fd.as_raw_fd(),
                from.as_ptr(),
                dir_fd.as_raw_fd(),
                to.as_ptr(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    pub fn entry_size_at(dir_fd: &OwnedFd, name: &CString) -> Option<u64> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::fstatat(
                dir_fd.as_raw_fd(),
                name.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc == 0 && (st.st_mode & libc::S_IFMT) == libc::S_IFREG {
            Some(st.st_size.max(0) as u64)
        } else {
            None
        }
    }

    pub fn unlink_at(dir_fd: &OwnedFd, name: &CString) -> io::Result<()> {
        let rc = unsafe { libc::unlinkat(dir_fd.as_raw_fd(), name.as_ptr(), 0) };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

struct InFlightTransfer {
    rel_display: String,
    target_path: PathBuf,
    temp_path: PathBuf,
    #[cfg(unix)]
    parent_fd: std::os::unix::io::OwnedFd,
    #[cfg(unix)]
    temp_name: std::ffi::CString,
    #[cfg(unix)]
    target_name: std::ffi::CString,
    file: File,
    written_bytes: u64,
    expected_bytes: u64,
}

impl InFlightTransfer {
    fn cleanup_temp(self) {
        drop(self.file);
        #[cfg(unix)]
        {
            let _ = unix_fs::unlink_at(&self.parent_fd, &self.temp_name);
        }
        #[cfg(not(unix))]
        {
            let _ = fs::remove_file(&self.temp_path);
        }
    }
}

/// Per-viewer-session file transfer and directory sync receiver.
/// Dropping this struct removes any incomplete temporary files left behind
/// if the client disconnects mid-transfer.
pub struct FileTransferSession {
    vm_id: String,
    base_dir: PathBuf,
    max_file_bytes: u64,
    quota_bytes: u64,
    cached_used_bytes: Option<u64>,
    active: HashMap<u32, InFlightTransfer>,
}

impl FileTransferSession {
    pub fn new(vm_id: String) -> Self {
        let base_dir = host_dbus_dir().join("shares").join(&vm_id);
        Self::with_base_dir(vm_id, base_dir, MAX_FILE_TRANSFER_BYTES)
    }

    pub fn with_base_dir(vm_id: String, base_dir: PathBuf, max_file_bytes: u64) -> Self {
        Self {
            vm_id,
            base_dir,
            max_file_bytes,
            quota_bytes: configured_vm_share_quota_bytes(),
            cached_used_bytes: None,
            active: HashMap::new(),
        }
    }

    /// Overrides the per-VM directory quota (primarily for testing).
    pub fn with_quota(mut self, quota_bytes: u64) -> Self {
        self.quota_bytes = quota_bytes;
        self
    }

    fn ensure_base_dir(&self) -> Result<PathBuf, String> {
        if !is_safe_vm_id(&self.vm_id) {
            return Err(format!("invalid vm_id for file share: {:?}", self.vm_id));
        }
        // Reject symbolic links on `<shares>` parent and `<vm_id>` base directory before creating/opening.
        if let Some(shares_dir) = self.base_dir.parent() {
            if let Ok(meta) = fs::symlink_metadata(shares_dir) {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "share parent dir {} must not be a symbolic link",
                        shares_dir.display()
                    ));
                }
            }
        }
        if let Ok(meta) = fs::symlink_metadata(&self.base_dir) {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "share base dir {} must not be a symbolic link",
                    self.base_dir.display()
                ));
            }
        }
        fs::create_dir_all(&self.base_dir).map_err(|e| {
            format!(
                "failed to create share dir {}: {}",
                self.base_dir.display(),
                e
            )
        })?;
        if let Ok(meta) = fs::symlink_metadata(&self.base_dir) {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "share base dir {} must not be a symbolic link",
                    self.base_dir.display()
                ));
            }
        }
        fs::canonicalize(&self.base_dir).map_err(|e| {
            format!(
                "failed to canonicalize share dir {}: {}",
                self.base_dir.display(),
                e
            )
        })
    }

    fn used_bytes(&mut self, canon_base: &Path) -> u64 {
        if let Some(cached) = self.cached_used_bytes {
            return cached;
        }
        let scanned = dir_size_bytes(canon_base);
        self.cached_used_bytes = Some(scanned);
        scanned
    }

    /// Handles `FileTransferStart`.
    ///
    /// - If `req.delete` is `true`, deletes the target file and returns `Some(FileTransferAck)`.
    /// - If `req.delete` is `false` and setup succeeds, returns `None` (wait for chunks + `End`).
    /// - On any validation or I/O error, returns `Some(FileTransferAck { ok: false, .. })`.
    pub fn handle_start(&mut self, req: FileTransferStart) -> Option<FileTransferAck> {
        let canon_base = match self.ensure_base_dir() {
            Ok(p) => p,
            Err(msg) => {
                return Some(FileTransferAck {
                    transfer_id: req.transfer_id,
                    ok: false,
                    message: msg,
                    guest_path: None,
                });
            }
        };

        let (rel_display, clean_rel) = match sanitize_rel_path(&req.rel_path) {
            Ok(v) => v,
            Err(msg) => {
                warn!(
                    "Rejected unsafe file transfer path for vm={}: {:?} ({})",
                    self.vm_id, req.rel_path, msg
                );
                return Some(FileTransferAck {
                    transfer_id: req.transfer_id,
                    ok: false,
                    message: msg,
                    guest_path: None,
                });
            }
        };

        let target_path = canon_base.join(&clean_rel);
        let guest_path = format!("{GUEST_SHARE_MOUNT}/{rel_display}");

        #[cfg(unix)]
        let (parent_parts, file_name) = {
            let parts: Vec<&str> = rel_display.split('/').collect();
            let (last, parents) = match parts.split_last() {
                Some(pair) => pair,
                None => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: "rel_path resolves to empty path".into(),
                        guest_path: None,
                    });
                }
            };
            (parents.to_vec(), *last)
        };

        #[cfg(unix)]
        if req.delete {
            let base_fd = match unix_fs::open_base_dir(&canon_base) {
                Ok(fd) => fd,
                Err(msg) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: msg,
                        guest_path: None,
                    });
                }
            };
            let parent_fd = match unix_fs::open_parent_dir(base_fd, &parent_parts, false) {
                Ok(Some(fd)) => fd,
                Ok(None) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: true,
                        message: "already absent".into(),
                        guest_path: Some(guest_path),
                    });
                }
                Err(msg) => {
                    warn!(
                        "Rejected symlink path traversal for vm={}: {:?} ({})",
                        self.vm_id, req.rel_path, msg
                    );
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: msg,
                        guest_path: None,
                    });
                }
            };
            let target_cstr = match unix_fs::cstr(file_name) {
                Ok(c) => c,
                Err(msg) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: msg,
                        guest_path: None,
                    });
                }
            };
            match unix_fs::entry_kind_at(&parent_fd, &target_cstr) {
                Ok(unix_fs::EntryKind::Symlink) => {
                    let msg = "path must not traverse or target a symbolic link".to_string();
                    warn!(
                        "Rejected symlink path traversal for vm={}: {:?} ({})",
                        self.vm_id, req.rel_path, msg
                    );
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: msg,
                        guest_path: None,
                    });
                }
                Ok(unix_fs::EntryKind::Missing) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: true,
                        message: "already absent".into(),
                        guest_path: Some(guest_path),
                    });
                }
                Ok(unix_fs::EntryKind::Other) => {}
                Err(e) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: format!("failed to inspect {}: {}", rel_display, e),
                        guest_path: None,
                    });
                }
            }
            let removed_size = unix_fs::entry_size_at(&parent_fd, &target_cstr).unwrap_or(0);
            return Some(match unix_fs::unlink_at(&parent_fd, &target_cstr) {
                Ok(()) => {
                    if let Some(ref mut used) = self.cached_used_bytes {
                        *used = used.saturating_sub(removed_size);
                    }
                    info!(
                        "Deleted synced file vm={} path={}",
                        self.vm_id,
                        target_path.display()
                    );
                    FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: true,
                        message: "deleted".into(),
                        guest_path: Some(guest_path),
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => FileTransferAck {
                    transfer_id: req.transfer_id,
                    ok: true,
                    message: "already absent".into(),
                    guest_path: Some(guest_path),
                },
                Err(e) => FileTransferAck {
                    transfer_id: req.transfer_id,
                    ok: false,
                    message: format!("failed to delete {}: {}", rel_display, e),
                    guest_path: None,
                },
            });
        }

        #[cfg(not(unix))]
        {
            if let Err(msg) = verify_no_symlink_components(&canon_base, &clean_rel) {
                warn!(
                    "Rejected symlink path traversal for vm={}: {:?} ({})",
                    self.vm_id, req.rel_path, msg
                );
                return Some(FileTransferAck {
                    transfer_id: req.transfer_id,
                    ok: false,
                    message: msg,
                    guest_path: None,
                });
            }

            if req.delete {
                return Some(match fs::remove_file(&target_path) {
                    Ok(()) => {
                        info!(
                            "Deleted synced file vm={} path={}",
                            self.vm_id,
                            target_path.display()
                        );
                        FileTransferAck {
                            transfer_id: req.transfer_id,
                            ok: true,
                            message: "deleted".into(),
                            guest_path: Some(guest_path),
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: true,
                        message: "already absent".into(),
                        guest_path: Some(guest_path),
                    },
                    Err(e) => FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: format!("failed to delete {}: {}", rel_display, e),
                        guest_path: None,
                    },
                });
            }
        }

        if req.total_bytes > self.max_file_bytes {
            return Some(FileTransferAck {
                transfer_id: req.transfer_id,
                ok: false,
                message: format!(
                    "file too large: {} bytes exceeds limit of {} bytes",
                    req.total_bytes, self.max_file_bytes
                ),
                guest_path: None,
            });
        }

        // Clean up any stale in-flight transfer with the same ID.
        if let Some(prev) = self.active.remove(&req.transfer_id) {
            prev.cleanup_temp();
        }

        if self.active.len() >= MAX_CONCURRENT_TRANSFERS {
            return Some(FileTransferAck {
                transfer_id: req.transfer_id,
                ok: false,
                message: format!(
                    "too many concurrent file transfers (max {MAX_CONCURRENT_TRANSFERS})"
                ),
                guest_path: None,
            });
        }

        // Enforce per-VM share directory quota (cached + remaining bytes of concurrent uploads).
        let used_bytes = self.used_bytes(&canon_base);
        let in_flight_remaining: u64 = self
            .active
            .values()
            .map(|e| e.expected_bytes)
            .fold(0u64, u64::saturating_add);
        if used_bytes
            .saturating_add(in_flight_remaining)
            .saturating_add(req.total_bytes)
            > self.quota_bytes
        {
            // Re-scan once on quota rejection in case files were deleted inside the guest.
            let fresh_used = dir_size_bytes(&canon_base);
            self.cached_used_bytes = Some(fresh_used);
            if fresh_used
                .saturating_add(in_flight_remaining)
                .saturating_add(req.total_bytes)
                > self.quota_bytes
            {
                return Some(FileTransferAck {
                    transfer_id: req.transfer_id,
                    ok: false,
                    message: format!(
                        "VM share quota exceeded: {} bytes used (+ {} in-flight) + {} requested exceeds {} byte limit",
                        fresh_used, in_flight_remaining, req.total_bytes, self.quota_bytes
                    ),
                    guest_path: None,
                });
            }
        }

        let parent = match target_path.parent() {
            Some(p) => p,
            None => {
                return Some(FileTransferAck {
                    transfer_id: req.transfer_id,
                    ok: false,
                    message: "target path has no parent directory".into(),
                    guest_path: None,
                });
            }
        };

        #[cfg(unix)]
        let (parent_fd, target_name, temp_name, temp_path, file) = {
            let base_fd = match unix_fs::open_base_dir(&canon_base) {
                Ok(fd) => fd,
                Err(msg) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: msg,
                        guest_path: None,
                    });
                }
            };
            let parent_fd = match unix_fs::open_parent_dir(base_fd, &parent_parts, true) {
                Ok(Some(fd)) => fd,
                Ok(None) => unreachable!("create=true always returns Some or Err"),
                Err(msg) => {
                    warn!(
                        "Rejected parent directory traversal for vm={}: {:?} ({})",
                        self.vm_id, req.rel_path, msg
                    );
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: msg,
                        guest_path: None,
                    });
                }
            };
            let target_name = match unix_fs::cstr(file_name) {
                Ok(c) => c,
                Err(msg) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: msg,
                        guest_path: None,
                    });
                }
            };
            match unix_fs::entry_kind_at(&parent_fd, &target_name) {
                Ok(unix_fs::EntryKind::Symlink) => {
                    let msg = "path must not traverse or target a symbolic link".to_string();
                    warn!(
                        "Rejected symlink target for vm={}: {:?} ({})",
                        self.vm_id, req.rel_path, msg
                    );
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: msg,
                        guest_path: None,
                    });
                }
                Ok(unix_fs::EntryKind::Missing | unix_fs::EntryKind::Other) => {}
                Err(e) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: format!("failed to inspect target metadata: {e}"),
                        guest_path: None,
                    });
                }
            }
            // Short temp filename avoids ENAMETOOLONG when uploading files near 255-byte names.
            let temp_file_str = format!(".infinigpu-part-{}", req.transfer_id);
            let temp_name = match unix_fs::cstr(&temp_file_str) {
                Ok(c) => c,
                Err(msg) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: msg,
                        guest_path: None,
                    });
                }
            };
            let file = match unix_fs::create_temp_file_at(&parent_fd, &temp_name) {
                Ok(f) => f,
                Err(msg) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: msg,
                        guest_path: None,
                    });
                }
            };
            (parent_fd, target_name, temp_name, parent.join(temp_file_str), file)
        };

        #[cfg(not(unix))]
        let (temp_path, file) = {
            if let Err(e) = fs::create_dir_all(parent) {
                return Some(FileTransferAck {
                    transfer_id: req.transfer_id,
                    ok: false,
                    message: format!("failed to create parent directory: {e}"),
                    guest_path: None,
                });
            }

            // Verify the canonicalized parent directory remains strictly confined inside canon_base.
            match fs::canonicalize(parent) {
                Ok(canon_parent) if canon_parent.starts_with(&canon_base) => {}
                Ok(_) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: "parent directory escapes share root".into(),
                        guest_path: None,
                    });
                }
                Err(e) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: format!("failed to verify parent directory: {e}"),
                        guest_path: None,
                    });
                }
            }

            let temp_path = parent.join(format!(".infinigpu-part-{}", req.transfer_id));

            if let Ok(meta) = fs::symlink_metadata(&temp_path) {
                if meta.file_type().is_symlink() {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: "temp path must not be a symbolic link".into(),
                        guest_path: None,
                    });
                }
                let _ = fs::remove_file(&temp_path);
            }

            let mut open_opts = OpenOptions::new();
            open_opts.write(true).create_new(true);
            let file = match open_opts.open(&temp_path) {
                Ok(f) => f,
                Err(e) => {
                    return Some(FileTransferAck {
                        transfer_id: req.transfer_id,
                        ok: false,
                        message: format!("failed to create temp file: {e}"),
                        guest_path: None,
                    });
                }
            };
            (temp_path, file)
        };

        debug!(
            "Started file transfer vm={} id={} rel={} expected_bytes={}",
            self.vm_id, req.transfer_id, rel_display, req.total_bytes
        );

        self.active.insert(
            req.transfer_id,
            InFlightTransfer {
                rel_display,
                target_path,
                temp_path,
                #[cfg(unix)]
                parent_fd,
                #[cfg(unix)]
                temp_name,
                #[cfg(unix)]
                target_name,
                file,
                written_bytes: 0,
                expected_bytes: req.total_bytes,
            },
        );
        None
    }

    /// Appends a chunk to an active transfer. Returns `Some(FileTransferAck { ok: false, .. })`
    /// only if an error occurs (unknown transfer, size limit exceeded, or write failure).
    pub fn handle_chunk(&mut self, transfer_id: u32, data: &[u8]) -> Option<FileTransferAck> {
        let max_bytes = self.max_file_bytes;
        let err_msg = match self.active.get_mut(&transfer_id) {
            Some(entry) => {
                let next_total = entry.written_bytes.saturating_add(data.len() as u64);
                if next_total > max_bytes {
                    Some(format!(
                        "file transfer {} exceeded max size limit ({} bytes)",
                        transfer_id, max_bytes
                    ))
                } else if next_total > entry.expected_bytes {
                    Some("file exceeds declared total_bytes".into())
                } else if let Err(e) = entry.file.write_all(data) {
                    Some(format!("write error for transfer {}: {}", transfer_id, e))
                } else {
                    entry.written_bytes = next_total;
                    None
                }
            }
            None => Some(format!("unknown transfer_id {transfer_id}")),
        };

        if let Some(msg) = err_msg {
            if let Some(entry) = self.active.remove(&transfer_id) {
                entry.cleanup_temp();
            }
            return Some(FileTransferAck {
                transfer_id,
                ok: false,
                message: msg,
                guest_path: None,
            });
        }
        None
    }

    /// Flushes and finalizes an active transfer, atomically renaming the temporary
    /// file into `<base_dir>/<rel_path>`, and returns the `FileTransferAck`.
    pub fn handle_end(&mut self, transfer_id: u32) -> FileTransferAck {
        let mut entry = match self.active.remove(&transfer_id) {
            Some(e) => e,
            None => {
                return FileTransferAck {
                    transfer_id,
                    ok: false,
                    message: format!("unknown transfer_id {transfer_id}"),
                    guest_path: None,
                };
            }
        };

        if entry.written_bytes != entry.expected_bytes {
            let written = entry.written_bytes;
            let expected = entry.expected_bytes;
            entry.cleanup_temp();
            return FileTransferAck {
                transfer_id,
                ok: false,
                message: format!(
                    "incomplete file transfer: wrote {written} of {expected} bytes"
                ),
                guest_path: None,
            };
        }

        if let Err(e) = entry.file.flush() {
            entry.cleanup_temp();
            return FileTransferAck {
                transfer_id,
                ok: false,
                message: format!("flush failed: {e}"),
                guest_path: None,
            };
        }

        // Drop file handle before rename.
        let InFlightTransfer {
            rel_display,
            target_path,
            temp_path: _temp_path,
            #[cfg(unix)]
            parent_fd,
            #[cfg(unix)]
            temp_name,
            #[cfg(unix)]
            target_name,
            file,
            written_bytes,
            expected_bytes,
        } = entry;
        drop(file);

        #[cfg(unix)]
        {
            // parent_fd is an open O_DIRECTORY | O_NOFOLLOW descriptor rooted at base_dir,
            // so renameat cannot escape via intermediate symlink swaps. Still refuse if the
            // target entry itself is currently a symlink.
            let target_ok = matches!(
                unix_fs::entry_kind_at(&parent_fd, &target_name),
                Ok(unix_fs::EntryKind::Missing | unix_fs::EntryKind::Other)
            );
            if !target_ok {
                let _ = unix_fs::unlink_at(&parent_fd, &temp_name);
                return FileTransferAck {
                    transfer_id,
                    ok: false,
                    message: "target path failed confinement or symlink check".into(),
                    guest_path: None,
                };
            }
            let prev_size = unix_fs::entry_size_at(&parent_fd, &target_name).unwrap_or(0);
            if let Err(e) = unix_fs::rename_at(&parent_fd, &temp_name, &target_name) {
                let _ = unix_fs::unlink_at(&parent_fd, &temp_name);
                return FileTransferAck {
                    transfer_id,
                    ok: false,
                    message: format!("failed to commit file {}: {}", rel_display, e),
                    guest_path: None,
                };
            }
            if let Some(ref mut used) = self.cached_used_bytes {
                *used = used.saturating_sub(prev_size).saturating_add(written_bytes);
            }
        }

        #[cfg(not(unix))]
        {
            // Re-verify confinement and symlink safety immediately before atomic rename (TOCTOU defense).
            let confined_ok = fs::canonicalize(&self.base_dir)
                .ok()
                .and_then(|canon_base| {
                    let parent = target_path.parent()?;
                    let canon_parent = fs::canonicalize(parent).ok()?;
                    let target_is_symlink = fs::symlink_metadata(&target_path)
                        .map(|m| m.file_type().is_symlink())
                        .unwrap_or(false);
                    Some(canon_parent.starts_with(&canon_base) && !target_is_symlink)
                })
                .unwrap_or(false);
            if !confined_ok {
                let _ = fs::remove_file(&_temp_path);
                return FileTransferAck {
                    transfer_id,
                    ok: false,
                    message: "target path failed confinement or symlink check".into(),
                    guest_path: None,
                };
            }

            if let Err(e) = fs::rename(&_temp_path, &target_path) {
                let _ = fs::remove_file(&_temp_path);
                return FileTransferAck {
                    transfer_id,
                    ok: false,
                    message: format!("failed to commit file {}: {}", rel_display, e),
                    guest_path: None,
                };
            }
        }

        let guest_path = format!("{GUEST_SHARE_MOUNT}/{rel_display}");
        info!(
            "Completed file transfer vm={} id={} bytes={} (expected={}) -> {}",
            self.vm_id,
            transfer_id,
            written_bytes,
            expected_bytes,
            target_path.display()
        );
        FileTransferAck {
            transfer_id,
            ok: true,
            message: format!("saved {written_bytes} bytes"),
            guest_path: Some(guest_path),
        }
    }

    /// Cancels an active in-flight transfer, closing and immediately removing its
    /// temporary file. Returns `true` if an active transfer was found and cancelled.
    pub fn cancel_transfer(&mut self, transfer_id: u32) -> bool {
        if let Some(entry) = self.active.remove(&transfer_id) {
            debug!(
                "Cancelled file transfer vm={} id={} temp={}",
                self.vm_id,
                transfer_id,
                entry.temp_path.display()
            );
            entry.cleanup_temp();
            true
        } else {
            false
        }
    }

    /// Removes all incomplete temporary files.
    pub fn cleanup_partial(&mut self) {
        for (id, entry) in self.active.drain() {
            debug!(
                "Cleaning up partial file transfer vm={} id={} temp={}",
                self.vm_id,
                id,
                entry.temp_path.display()
            );
            entry.cleanup_temp();
        }
    }
}

impl Drop for FileTransferSession {
    fn drop(&mut self) {
        self.cleanup_partial();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_rel_path_cases() {
        let (disp, p) = sanitize_rel_path("notes.txt").unwrap();
        assert_eq!(disp, "notes.txt");
        assert_eq!(p, PathBuf::from("notes.txt"));

        let (disp, p) = sanitize_rel_path("dir/sub/file.bin").unwrap();
        assert_eq!(disp, "dir/sub/file.bin");
        assert_eq!(p, PathBuf::from("dir/sub/file.bin"));

        assert!(sanitize_rel_path("").is_err());
        assert!(sanitize_rel_path("/etc/passwd").is_err());
        assert!(sanitize_rel_path("../escape").is_err());
        assert!(sanitize_rel_path("a/../../escape").is_err());
        assert!(sanitize_rel_path("a/./b").is_err());
        assert!(sanitize_rel_path("bad\0name").is_err());
        assert!(sanitize_rel_path("a\\b").is_err());
        assert!(sanitize_rel_path("C:foo.txt").is_err());
        assert!(sanitize_rel_path("bad\nname.txt").is_err());
        assert!(sanitize_rel_path("bad\x1bname.txt").is_err());
        assert!(sanitize_rel_path("bad\u{202E}name.txt").is_err());
    }

    #[test]
    fn file_transfer_upload_delete_and_cleanup() {
        let base = std::env::temp_dir().join(format!(
            "infinigpu-file-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);

        {
            let mut sess = FileTransferSession::with_base_dir("vm-1".into(), base.clone(), 1024);

            // Upload nested file in two chunks.
            assert!(sess
                .handle_start(FileTransferStart {
                    transfer_id: 1,
                    rel_path: "sub/hello.txt".into(),
                    total_bytes: 11,
                    delete: false,
                })
                .is_none());
            assert!(sess.handle_chunk(1, b"hello ").is_none());
            assert!(sess.handle_chunk(1, b"world").is_none());
            let ack = sess.handle_end(1);
            assert!(ack.ok);
            assert_eq!(
                ack.guest_path.as_deref(),
                Some("/mnt/client-share/sub/hello.txt")
            );
            assert_eq!(
                fs::read_to_string(base.join("sub/hello.txt")).unwrap(),
                "hello world"
            );

            // Enforce size cap on chunks.
            assert!(sess
                .handle_start(FileTransferStart {
                    transfer_id: 2,
                    rel_path: "big.bin".into(),
                    total_bytes: 512,
                    delete: false,
                })
                .is_none());
            let err_ack = sess.handle_chunk(2, &vec![0u8; 2048]).unwrap();
            assert!(!err_ack.ok);

            // Delete synced file.
            let del_ack = sess
                .handle_start(FileTransferStart {
                    transfer_id: 3,
                    rel_path: "sub/hello.txt".into(),
                    total_bytes: 0,
                    delete: true,
                })
                .unwrap();
            assert!(del_ack.ok);
            assert!(!base.join("sub/hello.txt").exists());

            // Start a partial transfer and drop session -> temp file must be cleaned up.
            assert!(sess
                .handle_start(FileTransferStart {
                    transfer_id: 4,
                    rel_path: "partial.dat".into(),
                    total_bytes: 100,
                    delete: false,
                })
                .is_none());
            assert!(sess.handle_chunk(4, b"partial").is_none());
        }

        // Verify partial temp file was removed on Drop.
        assert!(!base.join(".infinigpu-part-4").exists());
        assert!(!base.join("partial.dat").exists());

        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn file_transfer_blocks_symlink_escape() {
        use std::os::unix::fs::symlink;

        let root = std::env::temp_dir().join(format!(
            "infinigpu-file-symlink-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let base = root.join("share");
        let outside = root.join("outside");
        fs::create_dir_all(&base).unwrap();
        fs::create_dir_all(&outside).unwrap();
        let victim = outside.join("secret.txt");
        fs::write(&victim, "keep-me").unwrap();

        // Plant a symlink directory inside the share pointing outside.
        symlink(&outside, base.join("escape_dir")).unwrap();
        // Plant a symlink file inside the share pointing to an outside file.
        symlink(&victim, base.join("escape_file.txt")).unwrap();
        // Plant a symlink at the temp upload path pointing to an outside file.
        symlink(&victim, base.join(".infinigpu-part-99")).unwrap();

        let mut sess = FileTransferSession::with_base_dir("vm-sec".into(), base.clone(), 4096);

        // 1. Upload through symlinked directory must be rejected.
        let ack = sess
            .handle_start(FileTransferStart {
                transfer_id: 10,
                rel_path: "escape_dir/pwn.txt".into(),
                total_bytes: 5,
                delete: false,
            })
            .expect("upload through symlink dir must return error ack");
        assert!(!ack.ok);
        assert!(!outside.join("pwn.txt").exists());

        // 2. Delete through symlinked directory must be rejected.
        let ack = sess
            .handle_start(FileTransferStart {
                transfer_id: 11,
                rel_path: "escape_dir/secret.txt".into(),
                total_bytes: 0,
                delete: true,
            })
            .expect("delete through symlink dir must return error ack");
        assert!(!ack.ok);
        assert!(victim.exists());

        // 3. Upload targeting a symlinked file must be rejected.
        let ack = sess
            .handle_start(FileTransferStart {
                transfer_id: 12,
                rel_path: "escape_file.txt".into(),
                total_bytes: 5,
                delete: false,
            })
            .expect("upload targeting symlink file must return error ack");
        assert!(!ack.ok);
        assert_eq!(fs::read_to_string(&victim).unwrap(), "keep-me");

        // 4. Upload where temp file path is a pre-planted symlink must be rejected.
        let ack = sess
            .handle_start(FileTransferStart {
                transfer_id: 99,
                rel_path: "temp_target.txt".into(),
                total_bytes: 5,
                delete: false,
            })
            .expect("upload with symlinked temp path must return error ack");
        assert!(!ack.ok);
        assert_eq!(fs::read_to_string(&victim).unwrap(), "keep-me");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn file_transfer_cancel_removes_temp_file() {
        let base = std::env::temp_dir().join(format!(
            "infinigpu-file-cancel-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);

        let mut sess = FileTransferSession::with_base_dir("vm-cancel".into(), base.clone(), 4096);
        assert!(sess
            .handle_start(FileTransferStart {
                transfer_id: 7,
                rel_path: "video.bin".into(),
                total_bytes: 1000,
                delete: false,
            })
            .is_none());
        assert!(sess.handle_chunk(7, b"partial-data").is_none());

        let temp_path = base.join(".infinigpu-part-7");
        assert!(temp_path.exists(), "temp file should exist before cancel");

        assert!(sess.cancel_transfer(7));
        assert!(!temp_path.exists(), "temp file must be removed on cancel");
        assert!(!base.join("video.bin").exists());
        assert!(!sess.cancel_transfer(7), "second cancel must return false");

        let end_ack = sess.handle_end(7);
        assert!(!end_ack.ok);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn file_transfer_enforces_vm_share_quota() {
        let base = std::env::temp_dir().join(format!(
            "infinigpu-file-quota-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);

        let mut sess = FileTransferSession::with_base_dir("vm-quota".into(), base.clone(), 4096)
            .with_quota(100);

        // First file (60 bytes) fits within the 100-byte quota.
        assert!(sess
            .handle_start(FileTransferStart {
                transfer_id: 1,
                rel_path: "first.bin".into(),
                total_bytes: 60,
                delete: false,
            })
            .is_none());
        assert!(sess.handle_chunk(1, &[1u8; 60]).is_none());
        assert!(sess.handle_end(1).ok);

        // Second file (50 bytes) exceeds remaining 40 bytes -> rejected at start.
        let ack = sess
            .handle_start(FileTransferStart {
                transfer_id: 2,
                rel_path: "second.bin".into(),
                total_bytes: 50,
                delete: false,
            })
            .expect("quota rejection expected");
        assert!(!ack.ok);
        assert!(
            ack.message.contains("quota"),
            "unexpected message: {}",
            ack.message
        );
        assert!(!base.join(".second.bin.infinigpu-part-2").exists());

        // Under-reported total_bytes (1 byte) attempting to write 50 bytes -> rejected on chunk.
        assert!(sess
            .handle_start(FileTransferStart {
                transfer_id: 3,
                rel_path: "sneaky.bin".into(),
                total_bytes: 1,
                delete: false,
            })
            .is_none());
        let chunk_ack = sess
            .handle_chunk(3, &[2u8; 50])
            .expect("chunk declared-size rejection expected");
        assert!(!chunk_ack.ok);
        assert_eq!(chunk_ack.message, "file exceeds declared total_bytes");
        assert!(!base.join(".sneaky.bin.infinigpu-part-3").exists());

        let _ = fs::remove_dir_all(&base);
    }
}
