use crate::protocol::ClientWriter;
use infinigpu_proto::{FileTransferEnd, FileTransferStart};
use log::{debug, info, warn};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime};

const CHUNK_SIZE: usize = 64 * 1024;
const POLL_INTERVAL: Duration = Duration::from_secs(2);
const MAX_SYNC_FILE_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB safety cap for automatic dir sync

fn should_skip_dir_name(name: &str) -> bool {
    matches!(name, ".git" | "node_modules" | "target" | ".cache")
}

fn join_rel(base: Option<&str>, name: &str) -> String {
    match base.map(|b| b.trim_matches('/')).filter(|b| !b.is_empty()) {
        Some(b) => format!("{b}/{name}"),
        None => name.to_string(),
    }
}

fn upload_single_file(
    path: &Path,
    rel_path: &str,
    next_id: &AtomicU32,
    writer: &ClientWriter,
) -> Result<(), String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?;
    let total_bytes = meta.len();
    let mut file = File::open(path)
        .map_err(|e| format!("failed to open '{}': {e}", path.display()))?;

    let transfer_id = next_id.fetch_add(1, Ordering::Relaxed);
    let start = FileTransferStart {
        transfer_id,
        rel_path: rel_path.to_string(),
        total_bytes,
        delete: false,
    };
    writer
        .send_file_transfer_start(&start)
        .map_err(|e| format!("failed to send FileTransferStart for '{rel_path}': {e}"))?;

    let mut buf = vec![0u8; CHUNK_SIZE];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
        if n == 0 {
            break;
        }
        writer
            .send_file_transfer_chunk(transfer_id, &buf[..n])
            .map_err(|e| format!("failed to send FileTransferChunk for '{rel_path}': {e}"))?;
    }

    writer
        .send_file_transfer_end(&FileTransferEnd { transfer_id })
        .map_err(|e| format!("failed to send FileTransferEnd for '{rel_path}': {e}"))?;

    info!(
        "Uploaded '{}' -> /mnt/client-share/{} ({} bytes, id={})",
        path.display(),
        rel_path,
        total_bytes,
        transfer_id
    );
    Ok(())
}

/// Uploads a local file or directory recursively to the VM's `/mnt/client-share/`.
///
/// Returns the number of files uploaded.
pub fn upload_path(
    path: &Path,
    base_rel: Option<&str>,
    next_id: &AtomicU32,
    writer: &ClientWriter,
) -> Result<usize, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("failed to inspect '{}': {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        debug!("Skipping symlink '{}'", path.display());
        return Ok(0);
    }

    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("invalid file name for '{}'", path.display()))?;

    if meta.is_file() {
        let rel = join_rel(base_rel, name);
        upload_single_file(path, &rel, next_id, writer)?;
        return Ok(1);
    }

    if meta.is_dir() {
        if should_skip_dir_name(name) {
            debug!("Skipping directory '{}'", path.display());
            return Ok(0);
        }
        let dir_rel = join_rel(base_rel, name);
        let mut uploaded = 0usize;
        let entries = fs::read_dir(path)
            .map_err(|e| format!("failed to read directory '{}': {e}", path.display()))?;
        for entry in entries.flatten() {
            uploaded += upload_path(&entry.path(), Some(&dir_rel), next_id, writer)?;
        }
        return Ok(uploaded);
    }

    Ok(0)
}

fn delete_remote_path(
    rel_path: &str,
    next_id: &AtomicU32,
    writer: &ClientWriter,
) -> Result<(), String> {
    let transfer_id = next_id.fetch_add(1, Ordering::Relaxed);
    let msg = FileTransferStart {
        transfer_id,
        rel_path: rel_path.to_string(),
        total_bytes: 0,
        delete: true,
    };
    writer
        .send_file_transfer_start(&msg)
        .map_err(|e| format!("failed to send delete for '{rel_path}': {e}"))?;
    info!("Deleted remote /mnt/client-share/{rel_path} (id={transfer_id})");
    Ok(())
}

fn scan_dir_recursive(
    root: &Path,
    dir: &Path,
    out: &mut HashMap<String, (PathBuf, u64, SystemTime)>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if meta.is_dir() {
            if should_skip_dir_name(name) {
                continue;
            }
            scan_dir_recursive(root, &path, out);
        } else if meta.is_file() {
            let len = meta.len();
            if len > MAX_SYNC_FILE_BYTES {
                debug!(
                    "DirShareWatcher skipping oversized file '{}' ({} bytes)",
                    path.display(),
                    len
                );
                continue;
            }
            let Ok(rel) = path.strip_prefix(root) else {
                continue;
            };
            let rel_norm = rel
                .components()
                .filter_map(|c| c.as_os_str().to_str())
                .collect::<Vec<_>>()
                .join("/");
            if rel_norm.is_empty() {
                continue;
            }
            let remote_rel = format!("shared/{rel_norm}");
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            out.insert(remote_rel, (path, len, mtime));
        }
    }
}

/// Continuously syncs a local directory into `/mnt/client-share/shared/` inside the VM.
pub struct DirShareWatcher {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl DirShareWatcher {
    pub fn start(local_dir: PathBuf, next_id: Arc<AtomicU32>, writer: ClientWriter) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);

        let handle = thread::Builder::new()
            .name("infinigpu-dir-share".into())
            .spawn(move || {
                if !local_dir.is_dir() {
                    warn!(
                        "DirShareWatcher: '{}' is not a directory; skipping sync",
                        local_dir.display()
                    );
                    return;
                }
                info!(
                    "DirShareWatcher active: '{}' -> /mnt/client-share/shared/",
                    local_dir.display()
                );

                let mut prev: HashMap<String, (u64, SystemTime)> = HashMap::new();

                // Initial full sync
                let mut initial = HashMap::new();
                scan_dir_recursive(&local_dir, &local_dir, &mut initial);
                for (remote_rel, (full_path, len, mtime)) in initial {
                    if thread_stop.load(Ordering::Relaxed) {
                        return;
                    }
                    match upload_single_file(&full_path, &remote_rel, &next_id, &writer) {
                        Ok(()) => {
                            prev.insert(remote_rel, (len, mtime));
                        }
                        Err(e) => {
                            warn!("DirShareWatcher initial upload error: {e}");
                        }
                    }
                }

                // Poll every 2 seconds for changes
                let sleep_slice = Duration::from_millis(200);
                while !thread_stop.load(Ordering::Relaxed) {
                    let mut slept = Duration::ZERO;
                    while slept < POLL_INTERVAL {
                        if thread_stop.load(Ordering::Relaxed) {
                            return;
                        }
                        thread::sleep(sleep_slice);
                        slept += sleep_slice;
                    }

                    let mut current = HashMap::new();
                    scan_dir_recursive(&local_dir, &local_dir, &mut current);

                    // Detect created or modified files
                    for (remote_rel, (full_path, len, mtime)) in &current {
                        if thread_stop.load(Ordering::Relaxed) {
                            return;
                        }
                        let changed = match prev.get(remote_rel) {
                            Some(&(old_len, old_mtime)) => old_len != *len || old_mtime != *mtime,
                            None => true,
                        };
                        if changed {
                            match upload_single_file(full_path, remote_rel, &next_id, &writer) {
                                Ok(()) => {
                                    prev.insert(remote_rel.clone(), (*len, *mtime));
                                }
                                Err(e) => {
                                    warn!("DirShareWatcher update error: {e}");
                                }
                            }
                        }
                    }

                    // Detect deleted files
                    let deleted: Vec<String> = prev
                        .keys()
                        .filter(|k| !current.contains_key(*k))
                        .cloned()
                        .collect();
                    for remote_rel in deleted {
                        if thread_stop.load(Ordering::Relaxed) {
                            return;
                        }
                        if let Err(e) = delete_remote_path(&remote_rel, &next_id, &writer) {
                            warn!("DirShareWatcher delete error: {e}");
                        }
                        prev.remove(&remote_rel);
                    }
                }
            })
            .ok();

        Self { stop, handle }
    }
}

impl Drop for DirShareWatcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
