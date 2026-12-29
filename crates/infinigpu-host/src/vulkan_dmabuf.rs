//! Vulkan DMA-BUF importer for zero-timer QEMU `-display dbus,gl=on` GPU scanouts.
//!
//! Imports `virtio-vga-gl` DMA-BUF file descriptors directly on the host GPU using
//! `VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf` +
//! `VK_EXT_image_drm_format_modifier`, supporting both linear and vendor-tiled
//! DRM modifiers (NVIDIA block-linear, AMD DCC, Intel CCS).
//!
//! Key performance optimizations:
//! - Small LRU cache of imported DMA-BUF scanouts keyed by Linux `(st_dev, st_ino)` +
//!   geometry/format/modifier so triple-buffering does not thrash `vkCreateImage` /
//!   `vkAllocateMemory(ImportMemoryFdInfoKHR)` on every page flip.
//! - Double-buffered persistent `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` staging
//!   buffers so GPU DMA readback (~0.3ms at 1080p) can complete and unblock QEMU while
//!   a background thread performs CPU copy/swizzle/scaling/publish on the other slot.
//! - Persistent lightweight `RowWorkerPool` eliminating per-frame `std::thread::scope`
//!   OS thread spawn/join overhead.

use ash::khr::external_memory_fd;
use ash::vk;
use log::{debug, info, warn};
use std::ffi::CStr;
use std::os::unix::io::RawFd;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

// Common DRM FourCC formats emitted by QEMU virtio-vga-gl / EGL
const DRM_FORMAT_XRGB8888: u32 = u32::from_le_bytes(*b"XR24");
const DRM_FORMAT_ARGB8888: u32 = u32::from_le_bytes(*b"AR24");
const DRM_FORMAT_XBGR8888: u32 = u32::from_le_bytes(*b"XB24");
const DRM_FORMAT_ABGR8888: u32 = u32::from_le_bytes(*b"AB24");
const DRM_FORMAT_MOD_LINEAR: u64 = 0;
const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;
const MAX_DMABUF_WIDTH: u32 = 7680;
const MAX_DMABUF_HEIGHT: u32 = 4320;

/// Number of persistent staging buffers for ping-ponging GPU readback and CPU publish.
pub const STAGING_SLOTS: usize = 2;

/// Maximum number of imported DMA-BUF scanouts retained at the current resolution.
/// Covers double/triple/quad-buffered swapchains without pinning excessive VRAM;
/// the entire cache is flushed whenever dimensions change or the display disables.
const SCANOUT_CACHE_CAP: usize = 6;

/// Persistent thread pool for row-parallel pixel loops (copy/swap_rb/nearest-scale).
/// Avoids spawning and joining OS threads 60-240+ times per second.
#[derive(Clone, Copy)]
struct RowJob {
    run: unsafe fn(*const (), usize, usize),
    ctx: *const (),
    total_rows: usize,
    rows_per_chunk: usize,
    num_chunks: usize,
}

unsafe impl Send for RowJob {}

struct RowPoolState {
    generation: u64,
    job: Option<RowJob>,
    active_workers: usize,
}

struct RowWorkerPool {
    dispatch_mu: Mutex<()>,
    state: Arc<(Mutex<RowPoolState>, Condvar, Condvar)>,
    num_workers: usize,
}

impl RowWorkerPool {
    fn new() -> Self {
        // Memory bandwidth for 8-33MB pixel loops saturates around 4-6 threads;
        // keeping the worker count modest minimizes futex wake latency.
        let total_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 6))
            .unwrap_or(1);
        let num_workers = total_threads.saturating_sub(1);
        let state = Arc::new((
            Mutex::new(RowPoolState {
                generation: 0,
                job: None,
                active_workers: 0,
            }),
            Condvar::new(),
            Condvar::new(),
        ));

        let mut spawned = 0usize;
        for worker_id in 0..num_workers {
            let shared = Arc::clone(&state);
            let res = std::thread::Builder::new()
                .name(format!("infinigpu-px-{}", worker_id + 1))
                .spawn(move || {
                    let (lock, work_cvar, done_cvar) = &*shared;
                    let mut last_gen = 0u64;
                    loop {
                        let (job, gen) = {
                            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                            while st.generation == last_gen {
                                st = work_cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            (st.job, st.generation)
                        };
                        last_gen = gen;
                        if let Some(j) = job {
                            let chunk_idx = worker_id + 1; // chunk 0 runs on caller thread
                            if chunk_idx < j.num_chunks {
                                let start = chunk_idx * j.rows_per_chunk;
                                let end = (start + j.rows_per_chunk).min(j.total_rows);
                                if start < end {
                                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                        || unsafe { (j.run)(j.ctx, start, end) },
                                    ));
                                }
                            }
                        }
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        st.active_workers -= 1;
                        if st.active_workers == 0 {
                            done_cvar.notify_one();
                        }
                    }
                });
            if res.is_ok() {
                spawned += 1;
            }
        }

        Self {
            dispatch_mu: Mutex::new(()),
            state,
            num_workers: spawned,
        }
    }

    fn parallel_for<F: Fn(usize, usize) + Sync>(
        &self,
        total_rows: usize,
        min_rows_per_thread: usize,
        f: F,
    ) {
        if total_rows == 0 {
            return;
        }
        let min_rows = min_rows_per_thread.max(1);
        if self.num_workers == 0 || total_rows < min_rows * 2 {
            f(0, total_rows);
            return;
        }
        let _dispatch = self.dispatch_mu.lock().unwrap_or_else(|e| e.into_inner());
        let num_chunks = (total_rows / min_rows).clamp(1, self.num_workers + 1);
        if num_chunks <= 1 {
            f(0, total_rows);
            return;
        }
        let rows_per_chunk = total_rows.div_ceil(num_chunks);

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
            let f = unsafe { &*ctx.cast::<F>() };
            f(start, end);
        }

        let (lock, work_cvar, _) = &*self.state;
        {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.generation = st.generation.wrapping_add(1);
            st.active_workers = self.num_workers;
            st.job = Some(RowJob {
                run: trampoline::<F>,
                ctx: (&f as *const F).cast::<()>(),
                total_rows,
                rows_per_chunk,
                num_chunks,
            });
            work_cvar.notify_all();
        }

        // Guard ensures all workers finish referencing `f` even if chunk 0 unwinds.
        struct WaitGuard<'a> {
            state: &'a (Mutex<RowPoolState>, Condvar, Condvar),
        }
        impl Drop for WaitGuard<'_> {
            fn drop(&mut self) {
                let (lock, _, done_cvar) = self.state;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                while st.active_workers > 0 {
                    st = done_cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                st.job = None;
            }
        }

        let _guard = WaitGuard { state: &self.state };
        f(0, rows_per_chunk.min(total_rows));
    }
}

/// Runs `f(start_row, end_row)` across disjoint row ranges covering `0..total_rows`
/// using the persistent process-wide pixel worker pool.
pub(crate) fn parallel_for_rows<F: Fn(usize, usize) + Sync>(
    total_rows: usize,
    min_rows_per_thread: usize,
    f: F,
) {
    static POOL: OnceLock<RowWorkerPool> = OnceLock::new();
    POOL.get_or_init(RowWorkerPool::new)
        .parallel_for(total_rows, min_rows_per_thread, f);
}

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut u8);
unsafe impl Sync for SyncMutPtr {}
impl SyncMutPtr {
    #[inline]
    fn get(self) -> *mut u8 {
        self.0
    }
}

struct StagingSlot {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *const u8,
}

struct StagingBank {
    slots: [StagingSlot; STAGING_SLOTS],
    width: u32,
    height: u32,
    _cached: bool,
}

/// Descriptor for a completed GPU->staging DMA copy awaiting CPU copy/swizzle.
#[derive(Clone, Copy, Debug)]
pub struct StagedFrame {
    pub slot: usize,
    pub width: u32,
    pub height: u32,
    pub y0_top: bool,
    pub swap_rb: bool,
    ptr: usize,
    len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScanoutKey {
    dev: u64,
    ino: u64,
    width: u32,
    height: u32,
    stride: u32,
    offset: u32,
    fourcc: u32,
    modifier: u64,
}

struct ImportedScanout {
    image: vk::Image,
    memory: vk::DeviceMemory,
    width: u32,
    height: u32,
    y0_top: bool,
    swap_rb: bool,
}

struct CachedScanout {
    key: Option<ScanoutKey>,
    scanout: ImportedScanout,
    last_used: u64,
}

fn fstat_dmabuf(fd: RawFd) -> Option<(u64, u64)> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::fstat(fd, &mut st) };
    if rc == 0 && st.st_ino != 0 {
        Some((st.st_dev as u64, st.st_ino as u64))
    } else {
        None
    }
}

/// Copies a completed [`StagedFrame`] into `dst` (BGRA8 little-endian, top-down),
/// swapping R/B if `staged.swap_rb` is set, and reusing `dst`'s capacity without
/// zero-filling when possible.
///
/// # Safety
/// The caller must ensure `staged`'s underlying staging buffer inside the originating
/// [`VulkanDmabufImporter`] remains alive, mapped, and unmodified (i.e. not overwritten
/// by `copy_to_staging(staged.slot)` and not reallocated/dropped) until this call returns.
pub unsafe fn copy_staged_to_bgra(staged: &StagedFrame, dst: &mut Vec<u8>) {
    unsafe { copy_staged_impl(staged, dst, staged.swap_rb) };
}

/// Copies a completed [`StagedFrame`] into `dst` (top-down) preserving its native 32-bit
/// channel order (`RGBA` when `staged.swap_rb` is true, `BGRA` otherwise) so callers backed
/// by an RGBA-capable encoder pipeline can skip CPU R/B swizzling completely.
///
/// # Safety
/// Same requirements as [`copy_staged_to_bgra`].
pub unsafe fn copy_staged_raw(staged: &StagedFrame, dst: &mut Vec<u8>) {
    unsafe { copy_staged_impl(staged, dst, false) };
}

unsafe fn copy_staged_impl(staged: &StagedFrame, dst: &mut Vec<u8>, swap_rb: bool) {
    let w = staged.width as usize;
    let h = staged.height as usize;
    let row_bytes = w * 4;
    let total = row_bytes * h;
    if total == 0 || total > staged.len {
        dst.clear();
        return;
    }

    if dst.capacity() < total {
        dst.clear();
        dst.reserve_exact(total);
    }
    // SAFETY: Every byte in `0..total` is overwritten below before returning.
    unsafe { dst.set_len(total) };

    let src = unsafe { std::slice::from_raw_parts(staged.ptr as *const u8, total) };
    // QEMU's virtio-vga-gl ScanoutDMABUF reports OpenGL-origin y0_top opposite to
    // Vulkan's linear row-0-at-top layout after vkCmdCopyImageToBuffer.
    let flip_y = staged.y0_top;
    copy_pixels_to_bgra(src, dst, w, h, flip_y, swap_rb);
}

fn copy_pixels_to_bgra(src: &[u8], dst: &mut [u8], w: usize, h: usize, flip_y: bool, swap_rb: bool) {
    let row_bytes = w * 4;
    if !flip_y && !swap_rb {
        if w * h < 640 * 480 {
            dst.copy_from_slice(src);
        } else {
            let dst_base = SyncMutPtr(dst.as_mut_ptr());
            parallel_for_rows(h, 64, |start, end| {
                let off = start * row_bytes;
                let len = (end - start) * row_bytes;
                let d = unsafe { std::slice::from_raw_parts_mut(dst_base.get().add(off), len) };
                d.copy_from_slice(&src[off..off + len]);
            });
        }
        return;
    }

    let copy_range = |dst_base: *mut u8, start: usize, end: usize| {
        for row in start..end {
            let src_row = if flip_y { h - 1 - row } else { row };
            let s = &src[src_row * row_bytes..(src_row + 1) * row_bytes];
            let d = unsafe { std::slice::from_raw_parts_mut(dst_base.add(row * row_bytes), row_bytes) };
            if !swap_rb {
                d.copy_from_slice(s);
            } else {
                for (sp, dp) in s
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(d.as_chunks_mut::<4>().0.iter_mut())
                {
                    let px = u32::from_le_bytes(*sp);
                    let swapped =
                        (px & 0xFF00_FF00) | ((px & 0x00FF_0000) >> 16) | ((px & 0x0000_00FF) << 16);
                    *dp = swapped.to_le_bytes();
                }
            }
        }
    };

    if w * h < 640 * 480 {
        copy_range(dst.as_mut_ptr(), 0, h);
    } else {
        let dst_base = SyncMutPtr(dst.as_mut_ptr());
        parallel_for_rows(h, 64, |start, end| copy_range(dst_base.get(), start, end));
    }
}

pub struct VulkanDmabufImporter {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    ext_mem_fd: external_memory_fd::Device,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    qf_index: u32,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    staging: Option<StagingBank>,
    scanout_cache: Vec<CachedScanout>,
    current_idx: Option<usize>,
    cache_clock: u64,
    cache_hits: u64,
    cache_misses: u64,
}

unsafe impl Send for VulkanDmabufImporter {}
unsafe impl Sync for VulkanDmabufImporter {}

fn dmabuf_device_type_rank(dt: vk::PhysicalDeviceType) -> u8 {
    match dt {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::OTHER => 3,
        vk::PhysicalDeviceType::CPU => 4,
        _ => 5,
    }
}

fn is_cpu_or_software_renderer(device_type: vk::PhysicalDeviceType, name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    device_type == vk::PhysicalDeviceType::CPU
        || lower.contains("llvmpipe")
        || lower.contains("lavapipe")
}

#[derive(Debug, Clone)]
struct DmabufCandidate<T> {
    handle: T,
    device_type: vk::PhysicalDeviceType,
    pci_bus: Option<String>,
    name: String,
    is_cpu: bool,
}

fn filter_and_sort_dmabuf_candidates<T>(candidates: Vec<DmabufCandidate<T>>) -> Vec<DmabufCandidate<T>> {
    let has_hw = candidates.iter().any(|c| !c.is_cpu);
    let mut filtered: Vec<DmabufCandidate<T>> = if has_hw {
        candidates.into_iter().filter(|c| !c.is_cpu).collect()
    } else {
        candidates
    };
    filtered.sort_by(|a, b| {
        dmabuf_device_type_rank(a.device_type)
            .cmp(&dmabuf_device_type_rank(b.device_type))
            .then_with(|| {
                a.pci_bus
                    .as_deref()
                    .unwrap_or("zzzz")
                    .cmp(b.pci_bus.as_deref().unwrap_or("zzzz"))
            })
            .then_with(|| a.name.cmp(&b.name))
    });
    filtered
}

fn query_dmabuf_vk_pci_bus(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> Option<String> {
    let exts = unsafe { instance.enumerate_device_extension_properties(pdev).ok()? };
    let has_pci = exts.iter().any(|e| {
        let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
        name == ash::ext::pci_bus_info::NAME
    });
    if !has_pci {
        return None;
    }
    let mut pci_props = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pci_props);
    unsafe {
        instance.get_physical_device_properties2(pdev, &mut props2);
    }
    Some(format!(
        "{:04x}:{:02x}:{:02x}.{:x}",
        pci_props.pci_domain, pci_props.pci_bus, pci_props.pci_device, pci_props.pci_function
    ))
}

impl VulkanDmabufImporter {
    pub fn new(gpu_index: u32) -> Result<Self, String> {
        let entry = unsafe { ash::Entry::load().map_err(|e| format!("Vulkan load: {e}"))? };
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"infinigpu-dmabuf")
            .api_version(vk::make_api_version(0, 1, 2, 0));
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe {
            entry
                .create_instance(&create_info, None)
                .map_err(|e| format!("vkCreateInstance: {e}"))?
        };

        let phys_devs = match unsafe { instance.enumerate_physical_devices() } {
            Ok(d) => d,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(format!("enumerate_physical_devices: {e}"));
            }
        };
        let raw_candidates: Vec<DmabufCandidate<vk::PhysicalDevice>> = phys_devs
            .into_iter()
            .map(|pdev| {
                let props = unsafe { instance.get_physical_device_properties(pdev) };
                let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                let is_cpu = is_cpu_or_software_renderer(props.device_type, &name);
                let pci_bus = query_dmabuf_vk_pci_bus(&instance, pdev);
                DmabufCandidate {
                    handle: pdev,
                    device_type: props.device_type,
                    pci_bus,
                    name,
                    is_cpu,
                }
            })
            .collect();
        let ordered = filter_and_sort_dmabuf_candidates(raw_candidates);
        let Some(selected) = ordered
            .get(gpu_index as usize)
            .or_else(|| ordered.first())
        else {
            unsafe { instance.destroy_instance(None) };
            return Err("no Vulkan physical devices found".to_string());
        };
        let phys = selected.handle;

        let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };
        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(phys) };
        let Some(qf_index) = qf_props
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::TRANSFER))
            .or_else(|| {
                qf_props
                    .iter()
                    .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            })
            .map(|i| i as u32)
        else {
            unsafe { instance.destroy_instance(None) };
            return Err("no transfer/graphics queue family".to_string());
        };

        // Verify required DMA-BUF extensions exist.
        let avail = match unsafe { instance.enumerate_device_extension_properties(phys) } {
            Ok(a) => a,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(format!("enumerate_device_extension_properties: {e}"));
            }
        };
        let has_ext = |name: &CStr| {
            avail.iter().any(|p| {
                let ext_name = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
                ext_name == name
            })
        };
        let req_exts: &[&CStr] = &[
            ash::khr::external_memory_fd::NAME,
            ash::ext::external_memory_dma_buf::NAME,
            ash::ext::image_drm_format_modifier::NAME,
        ];
        for ext in req_exts {
            if !has_ext(ext) {
                unsafe { instance.destroy_instance(None) };
                return Err(format!("missing Vulkan extension {:?}", ext));
            }
        }
        let ext_ptrs: Vec<*const i8> = req_exts.iter().map(|e| e.as_ptr()).collect();

        let priorities = [1.0f32];
        let q_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qf_index)
            .queue_priorities(&priorities)];
        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_info)
            .enabled_extension_names(&ext_ptrs);
        let device = match unsafe { instance.create_device(phys, &dev_info, None) } {
            Ok(d) => d,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(format!("vkCreateDevice: {e}"));
            }
        };
        let ext_mem_fd = external_memory_fd::Device::new(&instance, &device);
        let queue = unsafe { device.get_device_queue(qf_index, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(qf_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(format!("vkCreateCommandPool: {e}"));
            }
        };
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd_buf = match unsafe { device.allocate_command_buffers(&alloc_info) } {
            Ok(mut bufs) if !bufs.is_empty() => bufs.remove(0),
            Ok(_) => {
                unsafe {
                    device.destroy_command_pool(cmd_pool, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err("vkAllocateCommandBuffers returned empty vec".to_string());
            }
            Err(e) => {
                unsafe {
                    device.destroy_command_pool(cmd_pool, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(format!("vkAllocateCommandBuffers: {e}"));
            }
        };
        let fence_info = vk::FenceCreateInfo::default();
        let fence = match unsafe { device.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(e) => {
                unsafe {
                    device.destroy_command_pool(cmd_pool, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(format!("vkCreateFence: {e}"));
            }
        };

        Ok(Self {
            _entry: entry,
            instance,
            device,
            ext_mem_fd,
            mem_props,
            qf_index,
            queue,
            cmd_pool,
            cmd_buf,
            fence,
            staging: None,
            scanout_cache: Vec::with_capacity(SCANOUT_CACHE_CAP),
            current_idx: None,
            cache_clock: 0,
            cache_hits: 0,
            cache_misses: 0,
        })
    }

    /// Returns `true` if a DMA-BUF scanout is currently imported and ready for readback.
    pub fn has_active_scanout(&self) -> bool {
        self.current_idx
            .is_some_and(|i| i < self.scanout_cache.len())
    }

    /// Returns the dimensions of the currently allocated staging buffers, if any.
    pub fn staging_dims(&self) -> Option<(u32, u32)> {
        self.staging.as_ref().map(|s| (s.width, s.height))
    }

    fn find_memory_type(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        for i in 0..self.mem_props.memory_type_count {
            let mt = self.mem_props.memory_types[i as usize];
            if (type_bits & (1 << i)) != 0 && mt.property_flags.contains(flags) {
                return Some(i);
            }
        }
        None
    }

    fn destroy_scanout(&self, scanout: ImportedScanout) {
        unsafe {
            self.device.destroy_image(scanout.image, None);
            self.device.free_memory(scanout.memory, None);
        }
    }

    /// Destroys all cached imported DMA-BUF scanouts (e.g. on resize or display disable)
    /// so stale-resolution VRAM is never pinned.
    pub fn clear_scanout_cache(&mut self) {
        self.current_idx = None;
        for entry in self.scanout_cache.drain(..) {
            unsafe {
                self.device.destroy_image(entry.scanout.image, None);
                self.device.free_memory(entry.scanout.memory, None);
            }
        }
    }

    fn destroy_staging(&mut self) {
        if let Some(bank) = self.staging.take() {
            for st in bank.slots {
                unsafe {
                    self.device.unmap_memory(st.mem);
                    self.device.destroy_buffer(st.buf, None);
                    self.device.free_memory(st.mem, None);
                }
            }
        }
    }

    fn allocate_staging_slot(&self, byte_size: u64) -> Result<(StagingSlot, bool), String> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(byte_size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let staging_buf = unsafe {
            self.device
                .create_buffer(&buf_info, None)
                .map_err(|e| format!("vkCreateBuffer(staging): {e}"))?
        };
        let buf_reqs = unsafe { self.device.get_buffer_memory_requirements(staging_buf) };
        let (staging_type, cached) = match self.find_memory_type(
            buf_reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        ) {
            Some(idx) => (idx, true),
            None => match self.find_memory_type(
                buf_reqs.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ) {
                Some(idx) => (idx, false),
                None => {
                    unsafe { self.device.destroy_buffer(staging_buf, None) };
                    return Err("no HOST_VISIBLE staging memory type".to_string());
                }
            },
        };
        let staging_alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(buf_reqs.size)
            .memory_type_index(staging_type);
        let staging_mem = match unsafe { self.device.allocate_memory(&staging_alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(staging_buf, None) };
                return Err(format!("vkAllocateMemory(staging): {e}"));
            }
        };
        if let Err(e) = unsafe { self.device.bind_buffer_memory(staging_buf, staging_mem, 0) } {
            unsafe {
                self.device.destroy_buffer(staging_buf, None);
                self.device.free_memory(staging_mem, None);
            }
            return Err(format!("vkBindBufferMemory(staging): {e}"));
        }
        let staging_ptr = match unsafe {
            self.device
                .map_memory(staging_mem, 0, byte_size, vk::MemoryMapFlags::empty())
        } {
            Ok(p) => p as *const u8,
            Err(e) => {
                unsafe {
                    self.device.destroy_buffer(staging_buf, None);
                    self.device.free_memory(staging_mem, None);
                }
                return Err(format!("vkMapMemory(staging): {e}"));
            }
        };
        Ok((
            StagingSlot {
                buf: staging_buf,
                mem: staging_mem,
                ptr: staging_ptr,
            },
            cached,
        ))
    }

    fn ensure_staging(
        &mut self,
        width: u32,
        height: u32,
        fourcc: u32,
        swap_rb: bool,
        modifier: u64,
        y0_top: bool,
    ) -> Result<(), String> {
        let needs_staging = self
            .staging
            .as_ref()
            .is_none_or(|s| s.width != width || s.height != height);
        if !needs_staging {
            return Ok(());
        }
        // Flush cached scanouts from the previous resolution so VRAM isn't pinned.
        self.clear_scanout_cache();
        self.destroy_staging();

        let byte_size = (width as u64) * (height as u64) * 4;
        let (slot0, cached0) = self.allocate_staging_slot(byte_size)?;
        let (slot1, cached1) = match self.allocate_staging_slot(byte_size) {
            Ok(pair) => pair,
            Err(e) => {
                unsafe {
                    self.device.unmap_memory(slot0.mem);
                    self.device.destroy_buffer(slot0.buf, None);
                    self.device.free_memory(slot0.mem, None);
                }
                return Err(e);
            }
        };
        let cached = cached0 && cached1;
        info!(
            "Allocated {}x DMA-BUF staging buffers {}x{} (cached={}, fourcc=0x{:08x}, swap_rb={}, mod=0x{:x}, y0_top={})",
            STAGING_SLOTS, width, height, cached, fourcc, swap_rb, modifier, y0_top
        );
        self.staging = Some(StagingBank {
            slots: [slot0, slot1],
            width,
            height,
            _cached: cached,
        });
        Ok(())
    }

    /// Imports (or selects from the LRU cache) a single-plane DMA-BUF scanout fd from QEMU.
    #[allow(clippy::too_many_arguments)]
    pub fn set_scanout(
        &mut self,
        raw_fd: RawFd,
        width: u32,
        height: u32,
        stride: u32,
        offset: u32,
        fourcc: u32,
        modifier: u64,
        y0_top: bool,
    ) -> Result<(), String> {
        self.set_scanout_planes(
            raw_fd,
            width,
            height,
            &[stride],
            &[offset],
            1,
            fourcc,
            modifier,
            y0_top,
        )
    }

    /// Imports (or selects from the LRU cache) a single- or multi-plane DMA-BUF scanout fd from
    /// QEMU (`ScanoutDMABUF`), properly handling `DRM_FORMAT_MOD_INVALID` linear stride/offset
    /// and multi-plane modifiers (e.g. AMD DCC / Intel CCS aux planes).
    #[allow(clippy::too_many_arguments)]
    pub fn set_scanout_planes(
        &mut self,
        raw_fd: RawFd,
        width: u32,
        height: u32,
        strides: &[u32],
        offsets: &[u32],
        num_planes: u32,
        fourcc: u32,
        modifier: u64,
        y0_top: bool,
    ) -> Result<(), String> {
        if raw_fd < 0
            || width == 0
            || height == 0
            || width > MAX_DMABUF_WIDTH
            || height > MAX_DMABUF_HEIGHT
        {
            self.current_idx = None;
            return Err(format!(
                "invalid DMA-BUF scanout parameters (fd={raw_fd}, dims={width}x{height})"
            ));
        }
        let stride = strides.first().copied().unwrap_or(0);
        let offset = offsets.first().copied().unwrap_or(0);
        let plane_count = (num_planes as usize).clamp(1, strides.len().min(offsets.len()).max(1));

        let (vk_format, swap_rb) = match fourcc {
            DRM_FORMAT_XRGB8888 | DRM_FORMAT_ARGB8888 => (vk::Format::B8G8R8A8_UNORM, false),
            DRM_FORMAT_XBGR8888 | DRM_FORMAT_ABGR8888 => (vk::Format::R8G8B8A8_UNORM, true),
            other => {
                debug!("Unknown DMA-BUF fourcc 0x{other:08x}; defaulting to B8G8R8A8_UNORM");
                (vk::Format::B8G8R8A8_UNORM, false)
            }
        };

        // Ensure staging buffers match dimensions first (clears cache on resize).
        self.ensure_staging(width, height, fourcc, swap_rb, modifier, y0_top)?;

        // Auto-disable multi-entry caching if the driver assigns a fresh dma_buf inode on
        // every export (e.g. NVIDIA eglExportDMABUFImageMESA), avoiding fstat + extra VRAM.
        let cache_enabled = self.cache_hits > 0 || self.cache_misses < 64;
        let cache_key = if cache_enabled {
            fstat_dmabuf(raw_fd).map(|(dev, ino)| ScanoutKey {
                dev,
                ino,
                width,
                height,
                stride,
                offset,
                fourcc,
                modifier,
            })
        } else {
            None
        };

        // Fast path: reuse previously imported VkImage + VkDeviceMemory on inode hit.
        if let Some(key) = cache_key {
            if let Some(idx) = self.scanout_cache.iter().position(|e| e.key == Some(key)) {
                self.cache_clock = self.cache_clock.wrapping_add(1);
                self.cache_hits = self.cache_hits.wrapping_add(1);
                let entry = &mut self.scanout_cache[idx];
                entry.last_used = self.cache_clock;
                entry.scanout.y0_top = y0_top;
                self.current_idx = Some(idx);
                return Ok(());
            }
        }

        // Cache miss: drop any uncached entry first, then duplicate fd for Vulkan import.
        self.cache_misses = self.cache_misses.wrapping_add(1);
        let dup_fd = unsafe { libc::dup(raw_fd) };
        if dup_fd < 0 {
            return Err(format!(
                "dup(dmabuf_fd) failed: {}",
                std::io::Error::last_os_error()
            ));
        }

        let mut plane_layouts: Vec<vk::SubresourceLayout> = Vec::with_capacity(plane_count);
        for p in 0..plane_count {
            plane_layouts.push(vk::SubresourceLayout {
                offset: offsets.get(p).copied().unwrap_or(0) as u64,
                size: 0,
                row_pitch: strides.get(p).copied().unwrap_or(0) as u64,
                array_pitch: 0,
                depth_pitch: 0,
            });
        }

        // For DRM_FORMAT_MOD_INVALID (implicit linear), prefer DRM_FORMAT_MOD_LINEAR with
        // explicit stride/offset layout so Vulkan honors the exact DMA-BUF pitch and offset;
        // fall back to VK_IMAGE_TILING_LINEAR only if the driver rejects explicit linear modifier.
        let effective_modifier = if modifier == DRM_FORMAT_MOD_INVALID {
            DRM_FORMAT_MOD_LINEAR
        } else {
            modifier
        };

        let create_with_explicit_mod = |mod_val: u64, layouts: &[vk::SubresourceLayout]| {
            let mut ext_img_info = vk::ExternalMemoryImageCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let mut drm_mod_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
                .drm_format_modifier(mod_val)
                .plane_layouts(layouts);
            let img_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk_format)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                .usage(vk::ImageUsageFlags::TRANSFER_SRC)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut ext_img_info)
                .push_next(&mut drm_mod_info);
            unsafe { self.device.create_image(&img_info, None) }
        };

        let (image, bind_offset) = match create_with_explicit_mod(effective_modifier, &plane_layouts) {
            Ok(img) => (img, 0u64),
            Err(mod_err) if modifier == DRM_FORMAT_MOD_INVALID => {
                // Fallback to VK_IMAGE_TILING_LINEAR and validate driver subresource layout.
                let mut ext_img_info = vk::ExternalMemoryImageCreateInfo::default()
                    .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
                let img_info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk_format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::LINEAR)
                    .usage(vk::ImageUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .push_next(&mut ext_img_info);
                match unsafe { self.device.create_image(&img_info, None) } {
                    Ok(img) => {
                        let sub = vk::ImageSubresource {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            array_layer: 0,
                        };
                        let layout = unsafe { self.device.get_image_subresource_layout(img, sub) };
                        if stride > 0 && layout.row_pitch != stride as u64 {
                            debug!(
                                "DMA-BUF LINEAR fallback stride mismatch (vk={} vs dmabuf={}) after explicit linear err: {}",
                                layout.row_pitch, stride, mod_err
                            );
                        }
                        (img, offset as u64)
                    }
                    Err(lin_err) => {
                        unsafe { libc::close(dup_fd) };
                        return Err(format!(
                            "vkCreateImage(DMA-BUF mod=INVALID: linear_mod={mod_err}, linear={lin_err})"
                        ));
                    }
                }
            }
            Err(e) => {
                unsafe { libc::close(dup_fd) };
                return Err(format!("vkCreateImage(DMA-BUF mod=0x{modifier:x}): {e}"));
            }
        };

        let mem_reqs = unsafe { self.device.get_image_memory_requirements(image) };
        let fd_props = unsafe {
            let mut props = vk::MemoryFdPropertiesKHR::default();
            let res = self.ext_mem_fd.get_memory_fd_properties(
                vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                dup_fd,
                &mut props,
            );
            if let Err(e) = res {
                self.device.destroy_image(image, None);
                libc::close(dup_fd);
                return Err(format!("vkGetMemoryFdPropertiesKHR: {e}"));
            }
            props
        };

        let type_bits = mem_reqs.memory_type_bits & fd_props.memory_type_bits;
        let mem_type = self
            .find_memory_type(type_bits, vk::MemoryPropertyFlags::empty())
            .ok_or_else(|| {
                unsafe {
                    self.device.destroy_image(image, None);
                    libc::close(dup_fd);
                }
                "no compatible Vulkan memory type for DMA-BUF".to_string()
            })?;

        let alloc_size = mem_reqs.size.saturating_add(bind_offset);
        let mut import_info = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
            .fd(dup_fd);
        let mut ded_info = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(alloc_size)
            .memory_type_index(mem_type)
            .push_next(&mut import_info);
        if bind_offset == 0 {
            alloc_info = alloc_info.push_next(&mut ded_info);
        }

        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    self.device.destroy_image(image, None);
                    libc::close(dup_fd);
                }
                return Err(format!("vkAllocateMemory(DMA-BUF): {e}"));
            }
        };
        if let Err(e) = unsafe { self.device.bind_image_memory(image, memory, bind_offset) } {
            unsafe {
                self.device.destroy_image(image, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("vkBindImageMemory(DMA-BUF): {e}"));
        }

        let scanout = ImportedScanout {
            image,
            memory,
            width,
            height,
            y0_top,
            swap_rb,
        };
        self.cache_clock = self.cache_clock.wrapping_add(1);
        let entry = CachedScanout {
            key: cache_key,
            scanout,
            last_used: self.cache_clock,
        };

        let single_slot = cache_key.is_none() || (self.cache_misses >= 64 && self.cache_hits == 0);
        if single_slot && self.scanout_cache.len() > 1 {
            info!(
                "DMA-BUF inode cache had 0 hits after {} imports; capping scanout cache to 1 entry to save VRAM",
                self.cache_misses
            );
        }
        let idx = if single_slot {
            // Retain only the active scanout when fstat is unavailable or the driver never
            // reuses dma_buf inodes (AMD/Intel keep the 6-entry LRU cache).
            self.clear_scanout_cache();
            self.scanout_cache.push(entry);
            0
        } else if self.scanout_cache.len() < SCANOUT_CACHE_CAP {
            self.scanout_cache.push(entry);
            self.scanout_cache.len() - 1
        } else {
            // Evict least-recently-used entry (safe because copy_to_staging awaits the fence).
            let evict_idx = self
                .scanout_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
                .unwrap_or(0);
            let old = std::mem::replace(&mut self.scanout_cache[evict_idx], entry);
            self.destroy_scanout(old.scanout);
            evict_idx
        };
        self.current_idx = Some(idx);

        debug!(
            "Imported QEMU DMA-BUF scanout {}x{} (stride={}, mod=0x{:x}, y0_top={}, cache={}/{}, hits={}, misses={})",
            width,
            height,
            stride,
            modifier,
            y0_top,
            self.scanout_cache.len(),
            SCANOUT_CACHE_CAP,
            self.cache_hits,
            self.cache_misses
        );
        Ok(())
    }

    /// Executes the GPU -> staging-buffer DMA transfer of the active DMA-BUF scanout into
    /// `slot` (`0..STAGING_SLOTS`) and waits for the transfer fence so QEMU may immediately
    /// reuse/render into the DMA-BUF after this call returns.
    pub fn copy_to_staging(&self, slot: usize) -> Result<StagedFrame, String> {
        if slot >= STAGING_SLOTS {
            return Err(format!("invalid staging slot {slot}"));
        }
        let cur = self
            .current_idx
            .and_then(|i| self.scanout_cache.get(i))
            .map(|e| &e.scanout)
            .ok_or_else(|| "no active DMA-BUF scanout".to_string())?;
        let bank = self
            .staging
            .as_ref()
            .ok_or_else(|| "no active staging buffer".to_string())?;
        let st = &bank.slots[slot];

        unsafe {
            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("reset_fences: {e}"))?;
            self.device
                .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {e}"))?;

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(self.cmd_buf, &begin_info)
                .map_err(|e| format!("begin_command_buffer: {e}"))?;

            let barrier = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                .dst_queue_family_index(self.qf_index)
                .image(cur.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );

            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(cur.width)
                .buffer_image_height(cur.height)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: cur.width,
                    height: cur.height,
                    depth: 1,
                });
            self.device.cmd_copy_image_to_buffer(
                self.cmd_buf,
                cur.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                st.buf,
                &[region],
            );

            // Release image back to GENERAL/EXTERNAL for QEMU's next virtio-vga-gl render.
            let release_barrier = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(self.qf_index)
                .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                .image(cur.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[release_barrier],
            );

            self.device
                .end_command_buffer(self.cmd_buf)
                .map_err(|e| format!("end_command_buffer: {e}"))?;

            let cmd_bufs = [self.cmd_buf];
            let submit = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
            self.device
                .queue_submit(self.queue, &[submit], self.fence)
                .map_err(|e| format!("queue_submit: {e}"))?;
            self.device
                .wait_for_fences(&[self.fence], true, 1_000_000_000)
                .map_err(|e| format!("wait_for_fences: {e}"))?;
        }

        let len = (cur.width as usize) * (cur.height as usize) * 4;
        Ok(StagedFrame {
            slot,
            width: cur.width,
            height: cur.height,
            y0_top: cur.y0_top,
            swap_rb: cur.swap_rb,
            ptr: st.ptr as usize,
            len,
        })
    }

    /// Synchronous convenience helper: GPU DMA readback + CPU copy/swizzle into `dst` (BGRA8).
    #[allow(dead_code)]
    pub fn readback_bgra(&self, dst: &mut Vec<u8>) -> Result<(u16, u16), String> {
        let staged = self.copy_to_staging(0)?;
        // SAFETY: `self` is borrowed exclusively for this synchronous call; no other reader
        // touches slot 0 and `self` cannot be dropped or reallocated until after this returns.
        unsafe { copy_staged_to_bgra(&staged, dst) };
        Ok((staged.width as u16, staged.height as u16))
    }
}

impl Drop for VulkanDmabufImporter {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        self.clear_scanout_cache();
        self.destroy_staging();
        unsafe {
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
        warn!(
            "VulkanDmabufImporter dropped (cache_hits={}, cache_misses={})",
            self.cache_hits, self.cache_misses
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_pixels_swaps_rb_and_flips_y() {
        // 2x2 RGBA:
        // row 0: [R=1,G=2,B=3,A=4], [R=5,G=6,B=7,A=8]
        // row 1: [R=9,G=10,B=11,A=12], [R=13,G=14,B=15,A=16]
        let src = [
            1u8, 2, 3, 4, 5, 6, 7, 8, //
            9, 10, 11, 12, 13, 14, 15, 16,
        ];
        let mut dst = vec![0u8; src.len()];
        copy_pixels_to_bgra(&src, &mut dst, 2, 2, true, true);
        assert_eq!(
            dst,
            [
                11, 10, 9, 12, 15, 14, 13, 16, //
                3, 2, 1, 4, 7, 6, 5, 8,
            ]
        );
    }

    #[test]
    fn parallel_for_rows_covers_every_row_once() {
        let h = 1080usize;
        let w = 640usize;
        let mut src = vec![0u8; w * h * 4];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let mut dst = vec![0u8; src.len()];
        copy_pixels_to_bgra(&src, &mut dst, w, h, false, true);
        for (sp, dp) in src.as_chunks::<4>().0.iter().zip(dst.as_chunks::<4>().0.iter()) {
            assert_eq!(*dp, [sp[2], sp[1], sp[0], sp[3]]);
        }
    }

    #[test]
    fn filter_and_sort_dmabuf_candidates_drops_llvmpipe_and_orders_deterministically() {
        let candidates = vec![
            DmabufCandidate {
                handle: "cpu-llvmpipe",
                device_type: vk::PhysicalDeviceType::CPU,
                pci_bus: None,
                name: "llvmpipe (LLVM 19.1.7, 256 bits)".into(),
                is_cpu: is_cpu_or_software_renderer(
                    vk::PhysicalDeviceType::CPU,
                    "llvmpipe (LLVM 19.1.7, 256 bits)",
                ),
            },
            DmabufCandidate {
                handle: "igpu-intel",
                device_type: vk::PhysicalDeviceType::INTEGRATED_GPU,
                pci_bus: Some("0000:00:02.0".into()),
                name: "Intel UHD Graphics 770".into(),
                is_cpu: is_cpu_or_software_renderer(
                    vk::PhysicalDeviceType::INTEGRATED_GPU,
                    "Intel UHD Graphics 770",
                ),
            },
            DmabufCandidate {
                handle: "sw-lavapipe",
                device_type: vk::PhysicalDeviceType::OTHER,
                pci_bus: None,
                name: "Mesa lavapipe".into(),
                is_cpu: is_cpu_or_software_renderer(
                    vk::PhysicalDeviceType::OTHER,
                    "Mesa lavapipe",
                ),
            },
            DmabufCandidate {
                handle: "dgpu-amd",
                device_type: vk::PhysicalDeviceType::DISCRETE_GPU,
                pci_bus: Some("0000:03:00.0".into()),
                name: "AMD Radeon RX 7900 XTX".into(),
                is_cpu: is_cpu_or_software_renderer(
                    vk::PhysicalDeviceType::DISCRETE_GPU,
                    "AMD Radeon RX 7900 XTX",
                ),
            },
            DmabufCandidate {
                handle: "dgpu-nvidia",
                device_type: vk::PhysicalDeviceType::DISCRETE_GPU,
                pci_bus: Some("0000:01:00.0".into()),
                name: "NVIDIA RTX A5000".into(),
                is_cpu: is_cpu_or_software_renderer(
                    vk::PhysicalDeviceType::DISCRETE_GPU,
                    "NVIDIA RTX A5000",
                ),
            },
        ];

        let ordered: Vec<&str> = filter_and_sort_dmabuf_candidates(candidates)
            .into_iter()
            .map(|c| c.handle)
            .collect();
        assert_eq!(ordered, vec!["dgpu-nvidia", "dgpu-amd", "igpu-intel"]);

        // CPU-only environment still falls back cleanly instead of returning empty.
        let cpu_only = vec![DmabufCandidate {
            handle: "only-cpu",
            device_type: vk::PhysicalDeviceType::CPU,
            pci_bus: None,
            name: "llvmpipe".into(),
            is_cpu: true,
        }];
        let ordered_cpu: Vec<&str> = filter_and_sort_dmabuf_candidates(cpu_only)
            .into_iter()
            .map(|c| c.handle)
            .collect();
        assert_eq!(ordered_cpu, vec!["only-cpu"]);
    }
}
