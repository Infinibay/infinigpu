use crate::protocol::ClientWriter;
use infinigpu_proto::{FileTransferCancel, FileTransferEnd, FileTransferStart};
use log::{debug, info, warn};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

const CHUNK_SIZE: usize = 64 * 1024;
const PROGRESS_THROTTLE: Duration = Duration::from_millis(100);
const POLL_INTERVAL: Duration = Duration::from_secs(2);
pub const MAX_SHARE_FILES: usize = 500;
pub const MAX_SHARE_TOTAL_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB
pub const FOLDER_TOO_LARGE_MSG: &str =
    "Folder too large (limit: 500 files / 512 MB). Pick a subfolder.";
pub const TRANSFER_CANCELLED_MSG: &str = "Transfer cancelled";

/// Progress update emitted during file upload (throttled to <= 10 Hz per file).
#[derive(Debug, Clone)]
pub struct UploadProgress {
    #[allow(dead_code)]
    pub transfer_id: u32,
    pub name: String,
    pub bytes_sent: u64,
    pub total_bytes: u64,
}

fn should_skip_name(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            "node_modules" | "target" | "venv" | "__pycache__" | "build" | "dist"
        )
}

fn join_rel(base: Option<&str>, name: &str) -> String {
    match base.map(|b| b.trim_matches('/')).filter(|b| !b.is_empty()) {
        Some(b) => format!("{b}/{name}"),
        None => name.to_string(),
    }
}

fn upload_single_file<F>(
    path: &Path,
    rel_path: &str,
    next_id: &AtomicU32,
    writer: &ClientWriter,
    cancel: &AtomicBool,
    on_progress: &F,
) -> Result<(), String>
where
    F: Fn(UploadProgress),
{
    if cancel.load(Ordering::Relaxed) {
        return Err(TRANSFER_CANCELLED_MSG.to_string());
    }
    let meta = fs::metadata(path)
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?;
    let total_bytes = meta.len();
    let mut file = File::open(path)
        .map_err(|e| format!("failed to open '{}': {e}", path.display()))?;

    if cancel.load(Ordering::Relaxed) {
        return Err(TRANSFER_CANCELLED_MSG.to_string());
    }

    let transfer_id = next_id.fetch_add(1, Ordering::Relaxed);
    let display_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(rel_path)
        .to_string();
    let start = FileTransferStart {
        transfer_id,
        rel_path: rel_path.to_string(),
        total_bytes,
        delete: false,
    };
    writer
        .send_file_transfer_start(&start)
        .map_err(|e| format!("failed to send FileTransferStart for '{rel_path}': {e}"))?;

    on_progress(UploadProgress {
        transfer_id,
        name: display_name.clone(),
        bytes_sent: 0,
        total_bytes,
    });
    let mut last_emit = Instant::now();
    let mut last_pct: u64 = 0;
    let mut bytes_sent: u64 = 0;

    let mut buf = vec![0u8; CHUNK_SIZE];
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = writer.send_file_transfer_cancel(&FileTransferCancel { transfer_id });
            return Err(TRANSFER_CANCELLED_MSG.to_string());
        }
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
        if n == 0 {
            break;
        }
        if cancel.load(Ordering::Relaxed) {
            let _ = writer.send_file_transfer_cancel(&FileTransferCancel { transfer_id });
            return Err(TRANSFER_CANCELLED_MSG.to_string());
        }
        writer
            .send_file_transfer_chunk(transfer_id, &buf[..n])
            .map_err(|e| format!("failed to send FileTransferChunk for '{rel_path}': {e}"))?;
        bytes_sent = bytes_sent.saturating_add(n as u64);
        let pct = if total_bytes > 0 {
            (bytes_sent.saturating_mul(100)) / total_bytes
        } else {
            100
        };
        if last_emit.elapsed() >= PROGRESS_THROTTLE || pct > last_pct || bytes_sent >= total_bytes {
            last_emit = Instant::now();
            last_pct = pct;
            on_progress(UploadProgress {
                transfer_id,
                name: display_name.clone(),
                bytes_sent,
                total_bytes,
            });
        }
    }

    if cancel.load(Ordering::Relaxed) {
        let _ = writer.send_file_transfer_cancel(&FileTransferCancel { transfer_id });
        return Err(TRANSFER_CANCELLED_MSG.to_string());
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

/// Uploads a local file or directory recursively to the VM's `/mnt/client-share/`,
/// reporting throttled byte progress and sending `FileTransferCancel` if cancelled mid-stream.
pub fn upload_path_with_progress<F>(
    path: &Path,
    base_rel: Option<&str>,
    next_id: &AtomicU32,
    writer: &ClientWriter,
    cancel: &AtomicBool,
    on_progress: F,
) -> Result<usize, String>
where
    F: Fn(UploadProgress),
{
    if cancel.load(Ordering::Relaxed) {
        return Err(TRANSFER_CANCELLED_MSG.to_string());
    }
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
        upload_single_file(path, &rel, next_id, writer, cancel, &on_progress)?;
        return Ok(1);
    }

    if meta.is_dir() {
        if should_skip_name(name) {
            debug!("Skipping directory '{}'", path.display());
            return Ok(0);
        }
        let dir_rel = join_rel(base_rel, name);
        let mut files = HashMap::new();
        let mut total_bytes = 0u64;
        scan_dir_recursive(path, path, &dir_rel, cancel, &mut total_bytes, &mut files)?;

        let mut entries: Vec<(String, PathBuf)> = files
            .into_iter()
            .map(|(rel, (full_path, _, _))| (rel, full_path))
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));

        let mut uploaded = 0usize;
        for (rel, full_path) in entries {
            if cancel.load(Ordering::Relaxed) {
                return Err(TRANSFER_CANCELLED_MSG.to_string());
            }
            upload_single_file(&full_path, &rel, next_id, writer, cancel, &on_progress)?;
            uploaded += 1;
        }
        return Ok(uploaded);
    }

    Ok(0)
}

/// Uploads a local file or directory recursively to the VM's `/mnt/client-share/`,
/// stopping early if `cancel` is set or if a directory exceeds share limits.
///
/// Returns the number of files uploaded.
pub fn upload_path_cancelable(
    path: &Path,
    base_rel: Option<&str>,
    next_id: &AtomicU32,
    writer: &ClientWriter,
    cancel: &AtomicBool,
) -> Result<usize, String> {
    upload_path_with_progress(path, base_rel, next_id, writer, cancel, |_| {})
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
    let cancel = AtomicBool::new(false);
    upload_path_cancelable(path, base_rel, next_id, writer, &cancel)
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
    prefix: &str,
    cancel: &AtomicBool,
    total_bytes: &mut u64,
    out: &mut HashMap<String, (PathBuf, u64, SystemTime)>,
) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        return Err(TRANSFER_CANCELLED_MSG.to_string());
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        if cancel.load(Ordering::Relaxed) {
            return Err(TRANSFER_CANCELLED_MSG.to_string());
        }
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
        if should_skip_name(name) {
            debug!("Skipping hidden/excluded entry '{}'", path.display());
            continue;
        }
        if meta.is_dir() {
            scan_dir_recursive(root, &path, prefix, cancel, total_bytes, out)?;
        } else if meta.is_file() {
            let len = meta.len();
            let next_total = total_bytes.saturating_add(len);
            if out.len() + 1 > MAX_SHARE_FILES || next_total > MAX_SHARE_TOTAL_BYTES {
                return Err(FOLDER_TOO_LARGE_MSG.to_string());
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
            *total_bytes = next_total;
            let remote_rel = join_rel(Some(prefix), &rel_norm);
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            out.insert(remote_rel, (path, len, mtime));
        }
    }
    Ok(())
}

/// Lifecycle and progress events emitted by `DirShareWatcher`.
#[derive(Debug, Clone)]
pub enum DirShareEvent {
    SyncStarted { file_count: usize },
    Synced { file_count: usize },
    TooLarge(String),
    Cancelled,
    Error(String),
}

/// Continuously syncs a local directory into `/mnt/client-share/shared/` inside the VM.
pub struct DirShareWatcher {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl DirShareWatcher {
    pub fn start(local_dir: PathBuf, next_id: Arc<AtomicU32>, writer: ClientWriter) -> Self {
        Self::start_with_events(local_dir, next_id, writer, |_| {})
    }

    pub fn start_with_events<F>(
        local_dir: PathBuf,
        next_id: Arc<AtomicU32>,
        writer: ClientWriter,
        on_event: F,
    ) -> Self
    where
        F: Fn(DirShareEvent) + Send + 'static,
    {
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);

        let handle = thread::Builder::new()
            .name("infinigpu-dir-share".into())
            .spawn(move || {
                if !local_dir.is_dir() {
                    let msg = format!("'{}' is not a directory", local_dir.display());
                    warn!("DirShareWatcher: {msg}; skipping sync");
                    on_event(DirShareEvent::Error(msg));
                    return;
                }
                info!(
                    "DirShareWatcher active: '{}' -> /mnt/client-share/shared/",
                    local_dir.display()
                );

                let mut prev: HashMap<String, (u64, SystemTime)> = HashMap::new();

                // Initial full sync
                let mut initial = HashMap::new();
                let mut total_bytes = 0u64;
                if let Err(e) = scan_dir_recursive(
                    &local_dir,
                    &local_dir,
                    "shared",
                    &thread_stop,
                    &mut total_bytes,
                    &mut initial,
                ) {
                    if thread_stop.load(Ordering::Relaxed) {
                        on_event(DirShareEvent::Cancelled);
                    } else if e == FOLDER_TOO_LARGE_MSG {
                        warn!("DirShareWatcher: {e} ('{}')", local_dir.display());
                        on_event(DirShareEvent::TooLarge(e));
                    } else {
                        warn!("DirShareWatcher initial scan error: {e}");
                        on_event(DirShareEvent::Error(e));
                    }
                    return;
                }

                let total_initial = initial.len();
                if total_initial > 0 {
                    on_event(DirShareEvent::SyncStarted {
                        file_count: total_initial,
                    });
                }
                let mut synced_initial = 0usize;
                for (remote_rel, (full_path, len, mtime)) in initial {
                    if thread_stop.load(Ordering::Relaxed) {
                        on_event(DirShareEvent::Cancelled);
                        return;
                    }
                    match upload_single_file(
                        &full_path,
                        &remote_rel,
                        &next_id,
                        &writer,
                        &thread_stop,
                        &|_| {},
                    ) {
                        Ok(()) => {
                            prev.insert(remote_rel, (len, mtime));
                            synced_initial += 1;
                        }
                        Err(e) if thread_stop.load(Ordering::Relaxed) => {
                            debug!("DirShareWatcher initial upload cancelled: {e}");
                            on_event(DirShareEvent::Cancelled);
                            return;
                        }
                        Err(e) => {
                            warn!("DirShareWatcher initial upload error: {e}");
                        }
                    }
                }
                on_event(DirShareEvent::Synced {
                    file_count: synced_initial,
                });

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
                    let mut poll_bytes = 0u64;
                    if let Err(e) = scan_dir_recursive(
                        &local_dir,
                        &local_dir,
                        "shared",
                        &thread_stop,
                        &mut poll_bytes,
                        &mut current,
                    ) {
                        if thread_stop.load(Ordering::Relaxed) {
                            return;
                        }
                        if e == FOLDER_TOO_LARGE_MSG {
                            warn!("DirShareWatcher: {e} ('{}')", local_dir.display());
                            on_event(DirShareEvent::TooLarge(e));
                            return;
                        }
                        warn!("DirShareWatcher scan error: {e}");
                        continue;
                    }

                    // Detect created or modified files
                    let changed_files: Vec<(String, PathBuf, u64, SystemTime)> = current
                        .iter()
                        .filter(|(remote_rel, (_, len, mtime))| match prev.get(*remote_rel) {
                            Some(&(old_len, old_mtime)) => old_len != *len || old_mtime != *mtime,
                            None => true,
                        })
                        .map(|(remote_rel, (full_path, len, mtime))| {
                            (remote_rel.clone(), full_path.clone(), *len, *mtime)
                        })
                        .collect();

                    if !changed_files.is_empty() {
                        on_event(DirShareEvent::SyncStarted {
                            file_count: changed_files.len(),
                        });
                        let mut synced_batch = 0usize;
                        for (remote_rel, full_path, len, mtime) in changed_files {
                            if thread_stop.load(Ordering::Relaxed) {
                                on_event(DirShareEvent::Cancelled);
                                return;
                            }
                            match upload_single_file(
                                &full_path,
                                &remote_rel,
                                &next_id,
                                &writer,
                                &thread_stop,
                                &|_| {},
                            ) {
                                Ok(()) => {
                                    prev.insert(remote_rel, (len, mtime));
                                    synced_batch += 1;
                                }
                                Err(e) if thread_stop.load(Ordering::Relaxed) => {
                                    debug!("DirShareWatcher update cancelled: {e}");
                                    on_event(DirShareEvent::Cancelled);
                                    return;
                                }
                                Err(e) => {
                                    warn!("DirShareWatcher update error: {e}");
                                }
                            }
                        }
                        if synced_batch > 0 {
                            on_event(DirShareEvent::Synced {
                                file_count: synced_batch,
                            });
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

    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    pub fn cancel(&self) {
        self.stop.store(true, Ordering::SeqCst);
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "infinigpu-files-test-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn skips_hidden_and_excluded_entries() {
        let root = make_temp_dir("skip");
        fs::write(root.join("visible.txt"), b"hello").unwrap();
        fs::write(root.join(".env"), b"SECRET=1").unwrap();
        for excluded in [
            ".git",
            ".local",
            ".rustup",
            ".cargo",
            ".gemini",
            ".config",
            ".cache",
            ".steam",
            ".venv",
            "node_modules",
            "target",
            "venv",
            "__pycache__",
            "build",
            "dist",
        ] {
            let sub = root.join(excluded);
            fs::create_dir_all(&sub).unwrap();
            fs::write(sub.join("ignored.txt"), b"nope").unwrap();
        }
        let keep_sub = root.join("src");
        fs::create_dir_all(&keep_sub).unwrap();
        fs::write(keep_sub.join("main.rs"), b"fn main() {}").unwrap();

        let cancel = AtomicBool::new(false);
        let mut total_bytes = 0u64;
        let mut out = HashMap::new();
        scan_dir_recursive(&root, &root, "shared", &cancel, &mut total_bytes, &mut out).unwrap();

        assert_eq!(out.len(), 2);
        assert!(out.contains_key("shared/visible.txt"));
        assert!(out.contains_key("shared/src/main.rs"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn enforces_max_share_files_limit() {
        let root = make_temp_dir("maxfiles");
        for i in 0..=MAX_SHARE_FILES {
            fs::write(root.join(format!("f_{i:04}.txt")), b"x").unwrap();
        }

        let cancel = AtomicBool::new(false);
        let mut total_bytes = 0u64;
        let mut out = HashMap::new();
        let err = scan_dir_recursive(&root, &root, "shared", &cancel, &mut total_bytes, &mut out)
            .unwrap_err();
        assert_eq!(err, FOLDER_TOO_LARGE_MSG);
        assert!(out.len() <= MAX_SHARE_FILES);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn scan_stops_immediately_when_cancelled() {
        let root = make_temp_dir("cancel");
        fs::write(root.join("a.txt"), b"abc").unwrap();

        let cancel = AtomicBool::new(true);
        let mut total_bytes = 0u64;
        let mut out = HashMap::new();
        let err = scan_dir_recursive(&root, &root, "shared", &cancel, &mut total_bytes, &mut out)
            .unwrap_err();
        assert_eq!(err, TRANSFER_CANCELLED_MSG);
        assert!(out.is_empty());

        let _ = fs::remove_dir_all(&root);
    }
}
