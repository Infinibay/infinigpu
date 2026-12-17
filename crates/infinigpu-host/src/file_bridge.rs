//! Per-viewer Client File Upload & Directory Sync receiver.
//!
//! Streams files safely into `<dbus_dir>/shares/<vm_id>/<rel_path>`, which QEMU
//! exposes to the guest VM via `virtio-9p-pci` at `/mnt/client-share`.

use crate::usb_bridge::host_dbus_dir;
use infinigpu_proto::{FileTransferAck, FileTransferStart};
use log::{debug, info, warn};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

/// Maximum size accepted for a single uploaded file (2 GiB).
pub const MAX_FILE_TRANSFER_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Guest mount point for the QEMU `virtio-9p-pci` client share.
pub const GUEST_SHARE_MOUNT: &str = "/mnt/client-share";

fn is_safe_vm_id(vm_id: &str) -> bool {
    !vm_id.is_empty()
        && vm_id.len() <= 128
        && !vm_id.starts_with('.')
        && !vm_id.contains("..")
        && vm_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
}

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

struct InFlightTransfer {
    rel_display: String,
    target_path: PathBuf,
    temp_path: PathBuf,
    file: File,
    written_bytes: u64,
    expected_bytes: u64,
}

/// Per-viewer-session file transfer and directory sync receiver.
/// Dropping this struct removes any incomplete temporary files left behind
/// if the client disconnects mid-transfer.
pub struct FileTransferSession {
    vm_id: String,
    base_dir: PathBuf,
    max_file_bytes: u64,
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
            active: HashMap::new(),
        }
    }

    fn ensure_base_dir(&self) -> Result<PathBuf, String> {
        if !is_safe_vm_id(&self.vm_id) {
            return Err(format!("invalid vm_id for file share: {:?}", self.vm_id));
        }
        fs::create_dir_all(&self.base_dir).map_err(|e| {
            format!(
                "failed to create share dir {}: {}",
                self.base_dir.display(),
                e
            )
        })?;
        fs::canonicalize(&self.base_dir).map_err(|e| {
            format!(
                "failed to canonicalize share dir {}: {}",
                self.base_dir.display(),
                e
            )
        })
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

        let target_path = canon_base.join(&clean_rel);
        let guest_path = format!("{GUEST_SHARE_MOUNT}/{rel_display}");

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
            drop(prev.file);
            let _ = fs::remove_file(&prev.temp_path);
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

        let file_name = target_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("upload");
        let temp_path = parent.join(format!(".{file_name}.infinigpu-part-{}", req.transfer_id));

        // Refuse to follow any pre-existing symlink at temp_path (remove_file unlinks without following).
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

        let file = match OpenOptions::new().write(true).create_new(true).open(&temp_path) {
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
                drop(entry.file);
                let _ = fs::remove_file(&entry.temp_path);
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

        if let Err(e) = entry.file.flush() {
            drop(entry.file);
            let _ = fs::remove_file(&entry.temp_path);
            return FileTransferAck {
                transfer_id,
                ok: false,
                message: format!("flush failed: {e}"),
                guest_path: None,
            };
        }

        // Drop file handle before rename.
        let written_bytes = entry.written_bytes;
        let expected_bytes = entry.expected_bytes;
        let rel_display = entry.rel_display;
        let temp_path = entry.temp_path;
        let target_path = entry.target_path;
        drop(entry.file);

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
            let _ = fs::remove_file(&temp_path);
            return FileTransferAck {
                transfer_id,
                ok: false,
                message: "target path failed confinement or symlink check".into(),
                guest_path: None,
            };
        }

        if let Err(e) = fs::rename(&temp_path, &target_path) {
            let _ = fs::remove_file(&temp_path);
            return FileTransferAck {
                transfer_id,
                ok: false,
                message: format!("failed to commit file {}: {}", rel_display, e),
                guest_path: None,
            };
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

    /// Removes all incomplete temporary files.
    pub fn cleanup_partial(&mut self) {
        for (id, entry) in self.active.drain() {
            debug!(
                "Cleaning up partial file transfer vm={} id={} temp={}",
                self.vm_id,
                id,
                entry.temp_path.display()
            );
            drop(entry.file);
            let _ = fs::remove_file(&entry.temp_path);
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
        assert!(!base.join(".partial.dat.infinigpu-part-4").exists());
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
        symlink(&victim, base.join(".temp_target.txt.infinigpu-part-99")).unwrap();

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
}
