//! Guest-side shadow memory manager for `vkMapMemory`, `vkUnmapMemory`,
//! `vkFlushMappedMemoryRanges`, `vkInvalidateMappedMemoryRanges`, and
//! automatic dirty-page flushing for `HOST_COHERENT` mapped allocations.
//!
//! On Linux, when `INFINIGPU_ICD_IVSHMEM` points to an `ivshmem-plain` device
//! (e.g. `/dev/uio0` or a PCI `resource2` file), mapped `HOST_VISIBLE` buffers
//! are allocated from a page-aligned coalescing free-list over that `MAP_SHARED`
//! mapping, falling back automatically to heap `Box<[u8]>` shadow buffers when
//! unset, unavailable, or full.

use crate::rpc::{IcdError, RpcClient};
use crate::vk_types::vk;
use infinigpu_proto::vk_rpc::{VkRpcReq, VkRpcResp};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
#[cfg(target_os = "linux")]
use std::sync::{Arc, OnceLock};

const PAGE_SIZE: usize = 4096;
/// Keep individual flush/invalidate payloads comfortably below `MAX_PAYLOAD_LEN` (64 MiB).
const MAX_CHUNK_SIZE: usize = 32 * 1024 * 1024;

#[inline]
fn hash_page(bytes: &[u8]) -> u64 {
    // Fast FNV-1a 64-bit hash for 4 KiB dirty-page detection.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn compute_page_hashes(data: &[u8]) -> Vec<u64> {
    data.chunks(PAGE_SIZE).map(hash_page).collect()
}

#[cfg(target_os = "linux")]
mod ivshmem {
    use super::PAGE_SIZE;
    use std::ffi::{c_int, c_void};
    use std::fs::{self, OpenOptions};
    use std::io;
    use std::os::fd::AsRawFd;
    use std::path::Path;
    use std::ptr;
    use std::sync::Mutex;

    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const MAP_SHARED: c_int = 0x01;
    const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }

    fn resolve_region_len(path: &Path, meta_len: u64) -> Option<usize> {
        let raw = if meta_len > 0 {
            meta_len
        } else {
            // Character devices like `/dev/uio0` report metadata length 0; read sysfs map0/size.
            let name = path.file_name()?.to_str()?;
            let sysfs = format!("/sys/class/uio/{name}/maps/map0/size");
            let text = fs::read_to_string(sysfs).ok()?;
            let trimmed = text.trim();
            if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
                u64::from_str_radix(hex, 16).ok()?
            } else {
                trimmed.parse::<u64>().ok()?
            }
        };
        let len = usize::try_from(raw).ok()?;
        let usable = len & !(PAGE_SIZE - 1);
        (usable >= PAGE_SIZE).then_some(usable)
    }

    /// `MAP_SHARED` `ivshmem-plain` region with a page-aligned coalescing free-list allocator.
    pub(super) struct IvshmemPool {
        base: *mut u8,
        len: usize,
        /// Sorted list of `(offset, size)` free slabs (both multiples of `PAGE_SIZE`).
        free_blocks: Mutex<Vec<(usize, usize)>>,
    }

    // SAFETY: `base` points to a stable process-wide `MAP_SHARED` mapping for the lifetime of
    // `IvshmemPool`, and `alloc`/`free` serialize slab ownership via `free_blocks`.
    unsafe impl Send for IvshmemPool {}
    unsafe impl Sync for IvshmemPool {}

    impl IvshmemPool {
        pub(super) fn open(path: &Path) -> io::Result<Self> {
            let file = OpenOptions::new().read(true).write(true).open(path)?;
            let meta_len = file.metadata()?.len();
            let len = resolve_region_len(path, meta_len).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "ivshmem region '{}' has unusable size {meta_len}",
                        path.display()
                    ),
                )
            })?;
            // SAFETY: `file` is open read/write and `len >= PAGE_SIZE` is within the region.
            let mapped = unsafe {
                mmap(
                    ptr::null_mut(),
                    len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if mapped == MAP_FAILED || mapped.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                base: mapped.cast::<u8>(),
                len,
                free_blocks: Mutex::new(vec![(0, len)]),
            })
        }

        pub(super) fn alloc(&self, size: usize) -> Option<(usize, usize)> {
            if size == 0 {
                return None;
            }
            let aligned = size.checked_add(PAGE_SIZE - 1)? & !(PAGE_SIZE - 1);
            if aligned == 0 || aligned > self.len {
                return None;
            }
            let mut free = self.free_blocks.lock().unwrap_or_else(|p| p.into_inner());
            for idx in 0..free.len() {
                let (off, blk_size) = free[idx];
                if blk_size >= aligned {
                    let end = off.checked_add(aligned)?;
                    if end > self.len {
                        return None;
                    }
                    if blk_size == aligned {
                        free.remove(idx);
                    } else {
                        free[idx] = (end, blk_size - aligned);
                    }
                    return Some((off, aligned));
                }
            }
            None
        }

        pub(super) fn free(&self, offset: usize, size: usize) {
            if size == 0 || !offset.is_multiple_of(PAGE_SIZE) || !size.is_multiple_of(PAGE_SIZE) {
                return;
            }
            let Some(end) = offset.checked_add(size) else {
                return;
            };
            if end > self.len {
                return;
            }
            let mut free = self.free_blocks.lock().unwrap_or_else(|p| p.into_inner());
            let pos = free.partition_point(|&(o, _)| o < offset);
            free.insert(pos, (offset, size));

            // Coalesce with next block.
            if pos + 1 < free.len() && free[pos].0 + free[pos].1 == free[pos + 1].0 {
                let next_size = free.remove(pos + 1).1;
                free[pos].1 += next_size;
            }
            // Coalesce with previous block.
            if pos > 0 && free[pos - 1].0 + free[pos - 1].1 == free[pos].0 {
                let cur_size = free.remove(pos).1;
                free[pos - 1].1 += cur_size;
            }
        }

        #[inline]
        pub(super) fn ptr_at(&self, offset: usize, len: usize) -> *mut u8 {
            assert!(
                offset.checked_add(len).is_some_and(|e| e <= self.len),
                "ivshmem slice out of bounds"
            );
            // SAFETY: Bounds checked against `self.len`.
            unsafe { self.base.add(offset) }
        }

        #[cfg(test)]
        pub(super) fn len(&self) -> usize {
            self.len
        }
    }

    impl Drop for IvshmemPool {
        fn drop(&mut self) {
            // SAFETY: `self.base` and `self.len` came from a successful `mmap`.
            unsafe {
                let _ = munmap(self.base.cast::<c_void>(), self.len);
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn global_ivshmem() -> Option<Arc<ivshmem::IvshmemPool>> {
    static POOL: OnceLock<Option<Arc<ivshmem::IvshmemPool>>> = OnceLock::new();
    POOL.get_or_init(|| {
        let path = std::env::var("INFINIGPU_ICD_IVSHMEM").ok()?;
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return None;
        }
        ivshmem::IvshmemPool::open(std::path::Path::new(trimmed))
            .ok()
            .map(Arc::new)
    })
    .clone()
}

enum ShadowBacking {
    /// Boxed slice guarantees the pointer never moves due to reallocation while mapped.
    Heap(Box<[u8]>),
    #[cfg(target_os = "linux")]
    /// Page-aligned slab inside an `ivshmem-plain` `MAP_SHARED` region.
    Ivshmem {
        pool: Arc<ivshmem::IvshmemPool>,
        offset: usize,
        alloc_size: usize,
        len: usize,
    },
}

impl ShadowBacking {
    fn from_initial(
        #[cfg(target_os = "linux")] pool: Option<&Arc<ivshmem::IvshmemPool>>,
        initial: Vec<u8>,
    ) -> Self {
        #[cfg(target_os = "linux")]
        if let Some(p) = pool {
            let len = initial.len();
            if let Some((offset, alloc_size)) = p.alloc(len) {
                let dst = p.ptr_at(offset, len);
                // SAFETY: Exclusive slab ownership with `len <= alloc_size <= pool.len`.
                unsafe {
                    std::ptr::copy_nonoverlapping(initial.as_ptr(), dst, len);
                }
                return Self::Ivshmem {
                    pool: Arc::clone(p),
                    offset,
                    alloc_size,
                    len,
                };
            }
        }
        Self::Heap(initial.into_boxed_slice())
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Heap(b) => b,
            #[cfg(target_os = "linux")]
            Self::Ivshmem {
                pool, offset, len, ..
            } => {
                // SAFETY: Exclusive slab owned by this `ShadowBacking`, bounds checked in `ptr_at`.
                unsafe { std::slice::from_raw_parts(pool.ptr_at(*offset, *len), *len) }
            }
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Heap(b) => b,
            #[cfg(target_os = "linux")]
            Self::Ivshmem {
                pool, offset, len, ..
            } => {
                // SAFETY: Exclusive slab owned by this `ShadowBacking`, bounds checked in `ptr_at`.
                unsafe { std::slice::from_raw_parts_mut(pool.ptr_at(*offset, *len), *len) }
            }
        }
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.as_mut_slice().as_mut_ptr()
    }
}

impl Drop for ShadowBacking {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Self::Ivshmem {
            pool,
            offset,
            alloc_size,
            ..
        } = self
        {
            pool.free(*offset, *alloc_size);
        }
    }
}

struct MappedRegion {
    offset: u64,
    size: u64,
    shadow: ShadowBacking,
    /// Per-4 KiB page hashes for coalesced dirty-range flushing of `HOST_COHERENT` memory.
    page_hashes: Vec<u64>,
}

impl MappedRegion {
    fn update_hashes_for_range(&mut self, local_start: usize, local_end: usize) {
        let bytes = self.shadow.as_slice();
        if local_start >= local_end || local_end > bytes.len() {
            return;
        }
        let first_page = local_start / PAGE_SIZE;
        let last_page = (local_end - 1) / PAGE_SIZE;
        for (p, hash_slot) in self
            .page_hashes
            .iter_mut()
            .enumerate()
            .take(last_page + 1)
            .skip(first_page)
        {
            let p_start = p * PAGE_SIZE;
            let p_end = (p_start + PAGE_SIZE).min(bytes.len());
            *hash_slot = hash_page(&bytes[p_start..p_end]);
        }
    }

    fn collect_dirty_ranges(&mut self) -> Vec<(u64, Vec<u8>)> {
        let bytes = self.shadow.as_slice();
        let mut out = Vec::new();
        let num_pages = self.page_hashes.len();
        let mut p = 0;
        while p < num_pages {
            let p_start = p * PAGE_SIZE;
            let p_end = (p_start + PAGE_SIZE).min(bytes.len());
            let h = hash_page(&bytes[p_start..p_end]);
            if h == self.page_hashes[p] {
                p += 1;
                continue;
            }
            let run_start = p_start;
            let mut run_end = p_end;
            self.page_hashes[p] = h;
            p += 1;
            while p < num_pages {
                let ns = p * PAGE_SIZE;
                let ne = (ns + PAGE_SIZE).min(bytes.len());
                let nh = hash_page(&bytes[ns..ne]);
                if nh == self.page_hashes[p] {
                    break;
                }
                self.page_hashes[p] = nh;
                run_end = ne;
                p += 1;
            }
            out.push((
                self.offset + run_start as u64,
                bytes[run_start..run_end].to_vec(),
            ));
        }
        out
    }
}

struct MemoryAllocation {
    size: u64,
    is_host_visible: bool,
    is_host_coherent: bool,
    mapping: Option<MappedRegion>,
}

pub(crate) struct MemoryManager {
    context_id: u64,
    memory_types: Vec<vk::MemoryPropertyFlags>,
    allocs: Mutex<HashMap<u64, MemoryAllocation>>,
    #[cfg(target_os = "linux")]
    ivshmem: Option<Arc<ivshmem::IvshmemPool>>,
}

fn flush_chunked(context_id: u64, mem_id: u64, offset: u64, data: &[u8]) -> Result<(), IcdError> {
    if data.is_empty() {
        return Ok(());
    }
    let client = RpcClient::global();
    let mut pos = 0usize;
    while pos < data.len() {
        let end = (pos + MAX_CHUNK_SIZE).min(data.len());
        match client.call_vk_bin(&VkRpcReq::FlushMemory {
            context_id,
            mem_id,
            offset: offset + pos as u64,
            data: data[pos..end].to_vec(),
        })? {
            VkRpcResp::Ok => {}
            VkRpcResp::Error { vk_result, message } => {
                return Err(IcdError::HostError { vk_result, message });
            }
            other => {
                return Err(IcdError::UnexpectedResponse(format!(
                    "expected Ok for FlushMemory, got {other:?}"
                )));
            }
        }
        pos = end;
    }
    Ok(())
}

fn invalidate_chunked(
    context_id: u64,
    mem_id: u64,
    offset: u64,
    size: usize,
) -> Result<Vec<u8>, IcdError> {
    let mut out = vec![0u8; size];
    if size == 0 {
        return Ok(out);
    }
    let client = RpcClient::global();
    let mut pos = 0usize;
    while pos < size {
        let chunk = (size - pos).min(MAX_CHUNK_SIZE);
        match client.call_vk_bin(&VkRpcReq::InvalidateMemory {
            context_id,
            mem_id,
            offset: offset + pos as u64,
            size: chunk as u64,
        })? {
            VkRpcResp::MemoryData { data } => {
                if data.len() != chunk {
                    return Err(IcdError::UnexpectedResponse(format!(
                        "InvalidateMemory returned {} bytes, expected {chunk}",
                        data.len()
                    )));
                }
                out[pos..pos + chunk].copy_from_slice(&data);
            }
            VkRpcResp::Error { vk_result, message } => {
                return Err(IcdError::HostError { vk_result, message });
            }
            other => {
                return Err(IcdError::UnexpectedResponse(format!(
                    "expected MemoryData for InvalidateMemory, got {other:?}"
                )));
            }
        }
        pos += chunk;
    }
    Ok(out)
}

impl MemoryManager {
    pub(crate) fn new(context_id: u64, memory_types: Vec<vk::MemoryPropertyFlags>) -> Self {
        Self {
            context_id,
            memory_types,
            allocs: Mutex::new(HashMap::new()),
            #[cfg(target_os = "linux")]
            ivshmem: global_ivshmem(),
        }
    }

    pub(crate) fn register_allocation(&self, mem_id: u64, size: u64, memory_type_index: u32) {
        let flags = self
            .memory_types
            .get(memory_type_index as usize)
            .copied()
            .unwrap_or(vk::MemoryPropertyFlags::empty());
        let is_host_visible = flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let is_host_coherent = flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        let mut guard = self.allocs.lock().unwrap_or_else(|p| p.into_inner());
        guard.insert(
            mem_id,
            MemoryAllocation {
                size,
                is_host_visible,
                is_host_coherent,
                mapping: None,
            },
        );
    }

    pub(crate) fn remove_allocation(&self, mem_id: u64) {
        // Flush any dirty coherent mapping before freeing.
        let pending = {
            let mut guard = self.allocs.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(mut alloc) = guard.remove(&mem_id) {
                if alloc.is_host_coherent {
                    alloc
                        .mapping
                        .as_mut()
                        .map(|m| m.collect_dirty_ranges())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            }
        };
        for (offset, data) in pending {
            let _ = flush_chunked(self.context_id, mem_id, offset, &data);
        }
    }

    pub(crate) fn map_memory(
        &self,
        mem_id: u64,
        offset: u64,
        size: u64,
    ) -> Result<*mut c_void, vk::Result> {
        let map_size = {
            let guard = self.allocs.lock().unwrap_or_else(|p| p.into_inner());
            let Some(alloc) = guard.get(&mem_id) else {
                return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
            };
            if !alloc.is_host_visible || alloc.mapping.is_some() {
                return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
            }
            if offset > alloc.size {
                return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
            }
            let resolved = if size == vk::WHOLE_SIZE {
                alloc.size - offset
            } else {
                size
            };
            if resolved == 0 {
                return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
            }
            let Some(end) = offset.checked_add(resolved) else {
                return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
            };
            if end > alloc.size || resolved > usize::MAX as u64 {
                return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
            }
            resolved as usize
        };

        // Fetch initial contents from the host so GPU writes or previous mappings are visible.
        let initial = invalidate_chunked(self.context_id, mem_id, offset, map_size)
            .map_err(|e| crate::vk_result_from_err(&e, vk::Result::ERROR_MEMORY_MAP_FAILED))?;
        let page_hashes = compute_page_hashes(&initial);
        #[cfg(target_os = "linux")]
        let mut shadow = ShadowBacking::from_initial(self.ivshmem.as_ref(), initial);
        #[cfg(not(target_os = "linux"))]
        let mut shadow = ShadowBacking::from_initial(initial);
        let ptr = shadow.as_mut_ptr() as *mut c_void;

        let mut guard = self.allocs.lock().unwrap_or_else(|p| p.into_inner());
        let Some(alloc) = guard.get_mut(&mem_id) else {
            return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
        };
        if alloc.mapping.is_some() {
            return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
        }
        alloc.mapping = Some(MappedRegion {
            offset,
            size: map_size as u64,
            shadow,
            page_hashes,
        });
        Ok(ptr)
    }

    pub(crate) fn unmap_memory(&self, mem_id: u64) {
        let pending = {
            let mut guard = self.allocs.lock().unwrap_or_else(|p| p.into_inner());
            let Some(alloc) = guard.get_mut(&mem_id) else {
                return;
            };
            let Some(mut region) = alloc.mapping.take() else {
                return;
            };
            if alloc.is_host_coherent {
                region.collect_dirty_ranges()
            } else {
                Vec::new()
            }
        };
        for (offset, data) in pending {
            let _ = flush_chunked(self.context_id, mem_id, offset, &data);
        }
    }

    pub(crate) fn flush_ranges(&self, ranges: &[vk::MappedMemoryRange<'_>]) -> vk::Result {
        use vk::Handle;
        let mut pending: Vec<(u64, u64, Vec<u8>)> = Vec::with_capacity(ranges.len());
        {
            let mut guard = self.allocs.lock().unwrap_or_else(|p| p.into_inner());
            for r in ranges {
                let mem_id = r.memory.as_raw();
                let Some(alloc) = guard.get_mut(&mem_id) else {
                    continue;
                };
                let Some(region) = alloc.mapping.as_mut() else {
                    continue;
                };
                let map_end = region.offset + region.size;
                let req_start = r.offset.max(region.offset);
                let req_end = if r.size == vk::WHOLE_SIZE {
                    map_end
                } else {
                    r.offset.saturating_add(r.size).min(map_end)
                };
                if req_start >= req_end {
                    continue;
                }
                let local_start = (req_start - region.offset) as usize;
                let local_end = (req_end - region.offset) as usize;
                region.update_hashes_for_range(local_start, local_end);
                pending.push((
                    mem_id,
                    req_start,
                    region.shadow.as_slice()[local_start..local_end].to_vec(),
                ));
            }
        }

        for (mem_id, offset, data) in pending {
            if let Err(e) = flush_chunked(self.context_id, mem_id, offset, &data) {
                return crate::vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST);
            }
        }
        vk::Result::SUCCESS
    }

    pub(crate) fn invalidate_ranges(&self, ranges: &[vk::MappedMemoryRange<'_>]) -> vk::Result {
        use vk::Handle;
        let mut requests: Vec<(u64, u64, usize)> = Vec::with_capacity(ranges.len());
        {
            let guard = self.allocs.lock().unwrap_or_else(|p| p.into_inner());
            for r in ranges {
                let mem_id = r.memory.as_raw();
                let Some(alloc) = guard.get(&mem_id) else {
                    continue;
                };
                let Some(region) = alloc.mapping.as_ref() else {
                    continue;
                };
                let map_end = region.offset + region.size;
                let req_start = r.offset.max(region.offset);
                let req_end = if r.size == vk::WHOLE_SIZE {
                    map_end
                } else {
                    r.offset.saturating_add(r.size).min(map_end)
                };
                if req_start >= req_end {
                    continue;
                }
                requests.push((mem_id, req_start, (req_end - req_start) as usize));
            }
        }

        let mut fetched: Vec<(u64, u64, Vec<u8>)> = Vec::with_capacity(requests.len());
        for (mem_id, offset, size) in requests {
            match invalidate_chunked(self.context_id, mem_id, offset, size) {
                Ok(data) => fetched.push((mem_id, offset, data)),
                Err(e) => return crate::vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            }
        }

        let mut guard = self.allocs.lock().unwrap_or_else(|p| p.into_inner());
        for (mem_id, offset, data) in fetched {
            let Some(alloc) = guard.get_mut(&mem_id) else {
                continue;
            };
            let Some(region) = alloc.mapping.as_mut() else {
                continue;
            };
            let map_end = region.offset + region.size;
            if offset < region.offset || offset.saturating_add(data.len() as u64) > map_end {
                continue;
            }
            let local_start = (offset - region.offset) as usize;
            let local_end = local_start + data.len();
            region.shadow.as_mut_slice()[local_start..local_end].copy_from_slice(&data);
            region.update_hashes_for_range(local_start, local_end);
        }
        vk::Result::SUCCESS
    }

    /// Flushes dirty 4 KiB pages of all currently mapped `HOST_COHERENT` allocations.
    /// Called automatically before `vkQueueSubmit` / `vkQueueSubmit2`.
    pub(crate) fn flush_all_coherent(&self) -> Result<(), IcdError> {
        let mut pending: Vec<(u64, u64, Vec<u8>)> = Vec::new();
        {
            let mut guard = self.allocs.lock().unwrap_or_else(|p| p.into_inner());
            for (&mem_id, alloc) in guard.iter_mut() {
                if !alloc.is_host_coherent {
                    continue;
                }
                if let Some(region) = alloc.mapping.as_mut() {
                    for (offset, data) in region.collect_dirty_ranges() {
                        pending.push((mem_id, offset, data));
                    }
                }
            }
        }
        for (mem_id, offset, data) in pending {
            flush_chunked(self.context_id, mem_id, offset, &data)?;
        }
        Ok(())
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::fs::{self, File};
    use std::io::Read;

    fn temp_ivshmem_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "infinigpu-ivshmem-test-{}-{tag}.bin",
            std::process::id()
        ))
    }

    #[test]
    fn ivshmem_slab_alloc_reuse_coalesce_and_fallback() {
        let path = temp_ivshmem_path("slab");
        let _ = fs::remove_file(&path);
        let f = File::create(&path).unwrap();
        // 4 pages (16 KiB) + 123 trailing unaligned bytes (must be truncated to 16 KiB).
        f.set_len((4 * PAGE_SIZE + 123) as u64).unwrap();
        drop(f);

        let pool = Arc::new(ivshmem::IvshmemPool::open(&path).unwrap());
        assert_eq!(pool.len(), 4 * PAGE_SIZE);

        // Allocate 2 unaligned slabs: 100 bytes -> 1 page, 5000 bytes -> 2 pages.
        let mut s1 = ShadowBacking::from_initial(Some(&pool), vec![0xAA; 100]);
        let s2 = ShadowBacking::from_initial(Some(&pool), vec![0xBB; 5000]);
        assert!(matches!(s1, ShadowBacking::Ivshmem { offset: 0, alloc_size: 4096, len: 100, .. }));
        assert!(matches!(s2, ShadowBacking::Ivshmem { offset: 4096, alloc_size: 8192, len: 5000, .. }));

        // Only 1 page left; requesting 2 pages must fall back to Heap.
        let s_fallback = ShadowBacking::from_initial(Some(&pool), vec![0xCC; 5000]);
        assert!(matches!(s_fallback, ShadowBacking::Heap(_)));
        assert_eq!(s_fallback.as_slice().len(), 5000);

        // Mutate s1 and verify the write is visible in the underlying MAP_SHARED file.
        s1.as_mut_slice()[0] = 0x42;
        let mut verify_file = File::open(&path).unwrap();
        let mut first_byte = [0u8; 1];
        verify_file.read_exact(&mut first_byte).unwrap();
        assert_eq!(first_byte[0], 0x42);

        // Drop s1 (page 0) and s2 (pages 1..3); free-list must coalesce back to all 4 pages.
        drop(s1);
        drop(s2);
        let s_full = ShadowBacking::from_initial(Some(&pool), vec![0xDD; 4 * PAGE_SIZE]);
        assert!(matches!(
            s_full,
            ShadowBacking::Ivshmem {
                offset: 0,
                alloc_size: 16384,
                ..
            }
        ));

        // Out-of-bounds / unaligned frees are safely ignored.
        pool.free(123, PAGE_SIZE);
        pool.free(usize::MAX - PAGE_SIZE + 1, PAGE_SIZE);
        pool.free(4 * PAGE_SIZE, PAGE_SIZE);

        drop(s_full);
        drop(pool);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn ivshmem_rejects_tiny_or_empty_file() {
        let path = temp_ivshmem_path("tiny");
        let _ = fs::remove_file(&path);
        let f = File::create(&path).unwrap();
        f.set_len(1024).unwrap();
        drop(f);
        assert!(ivshmem::IvshmemPool::open(&path).is_err());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn mapped_region_dirty_page_coalescing_and_hash_updates() {
        let initial = vec![0u8; 4 * PAGE_SIZE + 512];
        let page_hashes = compute_page_hashes(&initial);
        assert_eq!(page_hashes.len(), 5);

        let mut region = MappedRegion {
            offset: 8192,
            size: initial.len() as u64,
            shadow: ShadowBacking::Heap(initial.into_boxed_slice()),
            page_hashes,
        };

        // No writes yet -> no dirty ranges.
        assert!(region.collect_dirty_ranges().is_empty());

        // Mutate pages 0 and 1 (adjacent -> coalesced into one range) and page 4 (partial tail page).
        region.shadow.as_mut_slice()[10] = 0xAB;
        region.shadow.as_mut_slice()[PAGE_SIZE + 20] = 0xCD;
        region.shadow.as_mut_slice()[4 * PAGE_SIZE + 100] = 0xEF;

        let dirty = region.collect_dirty_ranges();
        assert_eq!(dirty.len(), 2);
        assert_eq!(dirty[0].0, 8192);
        assert_eq!(dirty[0].1.len(), 2 * PAGE_SIZE);
        assert_eq!(dirty[1].0, 8192 + (4 * PAGE_SIZE) as u64);
        assert_eq!(dirty[1].1.len(), 512);

        // Immediately re-collecting yields no dirty ranges (hashes updated).
        assert!(region.collect_dirty_ranges().is_empty());

        // Mutate page 2 then explicitly update its hash -> should NOT appear dirty.
        region.shadow.as_mut_slice()[2 * PAGE_SIZE + 5] = 0x77;
        region.update_hashes_for_range(2 * PAGE_SIZE, 3 * PAGE_SIZE);
        assert!(region.collect_dirty_ranges().is_empty());
    }

    #[test]
    fn memory_manager_validation_errors_without_rpc() {
        let mgr = MemoryManager::new(
            1,
            vec![
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ],
        );
        mgr.register_allocation(10, 4096, 0); // not host-visible
        mgr.register_allocation(20, 4096, 1); // host-visible

        // Unknown allocation, non-host-visible, out-of-bounds offset, zero size, overflow
        assert_eq!(mgr.map_memory(999, 0, 64), Err(vk::Result::ERROR_MEMORY_MAP_FAILED));
        assert_eq!(mgr.map_memory(10, 0, 64), Err(vk::Result::ERROR_MEMORY_MAP_FAILED));
        assert_eq!(mgr.map_memory(20, 8192, 64), Err(vk::Result::ERROR_MEMORY_MAP_FAILED));
        assert_eq!(mgr.map_memory(20, 0, 0), Err(vk::Result::ERROR_MEMORY_MAP_FAILED));
        assert_eq!(
            mgr.map_memory(20, 4096, vk::WHOLE_SIZE),
            Err(vk::Result::ERROR_MEMORY_MAP_FAILED)
        );
        assert_eq!(
            mgr.map_memory(20, 2048, 4096),
            Err(vk::Result::ERROR_MEMORY_MAP_FAILED)
        );

        // Unmapping / removing unmapped allocations and flushing empty ranges are safe no-ops.
        mgr.unmap_memory(20);
        mgr.unmap_memory(999);
        assert_eq!(mgr.flush_ranges(&[]), vk::Result::SUCCESS);
        assert_eq!(mgr.invalidate_ranges(&[]), vk::Result::SUCCESS);
        assert!(mgr.flush_all_coherent().is_ok());
        mgr.remove_allocation(10);
        mgr.remove_allocation(20);
    }
}
