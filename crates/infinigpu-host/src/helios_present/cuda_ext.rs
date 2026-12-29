//! Safe RAII wrappers for CUDA external memory, timeline semaphores, texture objects,
//! and crash-safe [`GpuFrameHandle`] ownership for zero-copy HPRS GPU-resident presentation.

use std::ffi::{c_int, CString};
use std::os::fd::{IntoRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use log::{error, warn};

pub use super::cuda_ffi::*;

/// Offloads destruction of CUDA external-memory/semaphore resources off latency-sensitive threads
/// (`helios-hprs-client` IPC thread and viewer encode loop) so teardown and slot replacement never
/// stall packet handling.
pub(crate) fn enqueue_deferred_drop<T: Send + 'static>(val: T) {
    static REAPER: OnceLock<mpsc::Sender<Box<dyn Send + 'static>>> = OnceLock::new();
    let tx = REAPER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Box<dyn Send + 'static>>();
        let _ = std::thread::Builder::new()
            .name("helios-hprs-reaper".into())
            .spawn(move || {
                while let Ok(item) = rx.recv() {
                    drop(item);
                }
            });
        tx
    });
    if tx.send(Box::new(val)).is_err() {
        // Fallback only if reaper thread could not spawn (never expected).
    }
}

/// Bounded timeout used when draining `gpu.stream` / `recovery_stream` before destroying an
/// external CUDA semaphore that had async waits/signals queued on those streams.
pub const STREAM_DRAIN_ON_DROP_TIMEOUT: Duration = Duration::from_millis(100);

/// Maximum time `CudaDirectNvenc` waits for a single guest render timeline semaphore before
/// treating the frame as stalled. Must be comfortably above real-world 3D game shader-compile /
/// level-load spikes (0.3–5 s) while staying below `HPRS_OVERRIDE_LEASE` (10 s). Viewer
/// disconnect (`stop`) and `UnregisterSurface` / HPRS EOF (`surface_aborted`) still abort within
/// `RENDER_WAIT_POLL_SLEEP` (250 µs).
pub const RENDER_WAIT_TIMEOUT: Duration = Duration::from_secs(8);
/// Number of consecutive `RENDER_WAIT_TIMEOUT` stalls before permanently aborting a surface and
/// instructing `helios-host` to fall back to staging (`PRESENT_ACK_STATUS_FALLBACK_STAGING`).
pub const MAX_CONSECUTIVE_RENDER_TIMEOUTS: u32 = 2;
/// Sleep granularity during bounded `cuEventQuery` polling after the initial short spin.
pub const RENDER_WAIT_POLL_SLEEP: Duration = Duration::from_micros(250);
const RENDER_WAIT_SPIN_ITERS: usize = 16;

/// Outcome of a bounded, cancellation-aware render-timeline wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderWaitOutcome {
    Ready,
    TimedOut,
    Aborted,
}

/// Polls `query_ready` with a brief initial spin followed by `RENDER_WAIT_POLL_SLEEP` sleeps,
/// returning immediately when `stop` or `surface_aborted` is set or when `timeout` elapses.
pub fn poll_render_ready<F>(
    mut query_ready: F,
    timeout: Duration,
    stop: &AtomicBool,
    surface_aborted: &AtomicBool,
) -> RenderWaitOutcome
where
    F: FnMut() -> Result<bool, String>,
{
    let deadline = Instant::now() + timeout;
    let mut iter: usize = 0;
    loop {
        if stop.load(Ordering::Acquire) || surface_aborted.load(Ordering::Acquire) {
            return RenderWaitOutcome::Aborted;
        }
        match query_ready() {
            Ok(true) => return RenderWaitOutcome::Ready,
            Ok(false) => {}
            Err(_) => return RenderWaitOutcome::Aborted,
        }
        let now = Instant::now();
        if now >= deadline {
            return RenderWaitOutcome::TimedOut;
        }
        if iter < RENDER_WAIT_SPIN_ITERS {
            std::hint::spin_loop();
        } else {
            let rem = deadline.saturating_duration_since(now);
            std::thread::sleep(rem.min(RENDER_WAIT_POLL_SLEEP));
        }
        iter = iter.saturating_add(1);
    }
}

pub struct CudaGpuContext {
    pub lib: &'static CudaExtLib,
    pub gpu_index: u32,
    pub device: CuDevice,
    pub ctx: CuContext,
    owns_dedicated_ctx: bool,
    /// Boxed so its address stays stable if bound to `nvEncSetIOCudaStreams`.
    pub stream: Box<CuStream>,
    pub stream_lock: Mutex<()>,
    /// Dedicated unstalled non-blocking stream used strictly to force-signal abandoned external
    /// timeline semaphores during crash/OOM recovery so stalled streams drain immediately.
    pub recovery_stream: Box<CuStream>,
    pub recovery_lock: Mutex<()>,
    pub ptx_converter: OnceLock<Result<super::ptx_convert::PtxNv12Converter, String>>,
    /// Set to `true` if a sticky fatal CUDA context/MMU error (e.g. `rc=700`) is ever observed.
    poisoned: AtomicBool,
}

unsafe impl Send for CudaGpuContext {}
unsafe impl Sync for CudaGpuContext {}

impl CudaGpuContext {
    /// Retains the primary CUDA context matching (in priority order):
    /// 1. Exact 16-byte Vulkan `VkPhysicalDeviceIDProperties::deviceUUID` via `cuDeviceGetUuid`
    ///    (100% immune to multi-GPU Vulkan/CUDA enumeration order differences).
    /// 2. PCI bus address (`cuDeviceGetByPCIBusId`) from `VulkanEngine::gpu_pci_bus(gpu_index)`.
    /// 3. Fallback ordinal `cuDeviceGet(gpu_index)`.
    pub fn retain(
        gpu_index: u32,
        pci_bus_id: Option<&str>,
        device_uuid: Option<[u8; 16]>,
    ) -> Result<Self, String> {
        let lib =
            load().ok_or_else(|| "libcuda.so.1 external-memory API unavailable".to_string())?;
        unsafe {
            let mut count: c_int = 0;
            let rc = (lib.cu_device_get_count)(&mut count);
            if rc != CUDA_SUCCESS || count <= 0 {
                return Err(format!("cuDeviceGetCount failed (rc={rc}, count={count})"));
            }

            let mut device: CuDevice = -1;
            if let (Some(target_uuid), Some(get_uuid)) = (
                device_uuid.filter(|u| u.iter().any(|&b| b != 0)),
                lib.cu_device_get_uuid,
            ) {
                for ordinal in 0..count {
                    let mut cand: CuDevice = -1;
                    if (lib.cu_device_get)(&mut cand, ordinal) == CUDA_SUCCESS && cand >= 0 {
                        let mut cand_uuid = [0u8; 16];
                        if get_uuid(&mut cand_uuid, cand) == CUDA_SUCCESS
                            && cand_uuid == target_uuid
                        {
                            device = cand;
                            break;
                        }
                    }
                }
            }
            if device < 0 {
                if let (Some(pci), Some(get_by_pci)) = (pci_bus_id, lib.cu_device_get_by_pci_bus_id)
                {
                    let trimmed = pci.trim();
                    if !trimmed.is_empty() {
                        if let Ok(c_pci) = CString::new(trimmed) {
                            let rc = get_by_pci(&mut device, c_pci.as_ptr());
                            if rc != CUDA_SUCCESS {
                                device = -1;
                            }
                        }
                    }
                }
            }
            if device < 0 {
                if gpu_index as c_int >= count {
                    return Err(format!(
                        "gpu_index {gpu_index} out of range for CUDA device count {count}"
                    ));
                }
                let rc = (lib.cu_device_get)(&mut device, gpu_index as c_int);
                if rc != CUDA_SUCCESS {
                    return Err(format!("cuDeviceGet({gpu_index}) failed: rc={rc}"));
                }
            }

            // Prefer a dedicated non-primary context with CU_CTX_SCHED_BLOCKING_SYNC so HPRS
            // external-semaphore waits are completely isolated from desktop NvencEncoder's primary
            // CUDA context and never busy-spin at 100% CPU.
            let _lifecycle = crate::nvenc_encoder::nvenc_lifecycle_lock()
                .write()
                .unwrap_or_else(|p| p.into_inner());
            let mut ctx: CuContext = std::ptr::null_mut();
            let mut owns_dedicated_ctx = false;
            if let (Some(ctx_create), Some(_)) = (lib.cu_ctx_create, lib.cu_ctx_destroy) {
                let rc = ctx_create(&mut ctx, CU_CTX_SCHED_BLOCKING_SYNC, device);
                if rc == CUDA_SUCCESS && !ctx.is_null() {
                    owns_dedicated_ctx = true;
                } else {
                    ctx = std::ptr::null_mut();
                }
            }
            if !owns_dedicated_ctx {
                let rc = (lib.cu_device_primary_ctx_retain)(&mut ctx, device);
                if rc != CUDA_SUCCESS || ctx.is_null() {
                    return Err(format!("cuDevicePrimaryCtxRetain failed: rc={rc}"));
                }
                let rc = (lib.cu_ctx_push_current)(ctx);
                if rc != CUDA_SUCCESS {
                    let _ = (lib.cu_device_primary_ctx_release)(device);
                    return Err(format!("cuCtxPushCurrent failed: rc={rc}"));
                }
            }
            let release_ctx = |lib: &CudaExtLib, ctx: CuContext, dedicated: bool| {
                if dedicated {
                    if let Some(destroy) = lib.cu_ctx_destroy {
                        let _ = destroy(ctx);
                    }
                } else {
                    let _ = (lib.cu_device_primary_ctx_release)(device);
                }
            };
            let mut raw_stream: CuStream = std::ptr::null_mut();
            let mut raw_recovery_stream: CuStream = std::ptr::null_mut();
            // CU_STREAM_NON_BLOCKING = 0x1
            let stream_rc = (lib.cu_stream_create)(&mut raw_stream, 0x1);
            let rec_rc = if stream_rc == CUDA_SUCCESS && !raw_stream.is_null() {
                (lib.cu_stream_create)(&mut raw_recovery_stream, 0x1)
            } else {
                stream_rc
            };
            let mut popped: CuContext = std::ptr::null_mut();
            let _ = (lib.cu_ctx_pop_current)(&mut popped);
            if stream_rc != CUDA_SUCCESS || raw_stream.is_null() {
                release_ctx(lib, ctx, owns_dedicated_ctx);
                return Err(format!("cuStreamCreate failed: rc={stream_rc}"));
            }
            if rec_rc != CUDA_SUCCESS || raw_recovery_stream.is_null() {
                let _ = (lib.cu_ctx_push_current)(ctx);
                let _ = (lib.cu_stream_destroy)(raw_stream);
                let mut popped2: CuContext = std::ptr::null_mut();
                let _ = (lib.cu_ctx_pop_current)(&mut popped2);
                release_ctx(lib, ctx, owns_dedicated_ctx);
                return Err(format!("cuStreamCreate(recovery) failed: rc={rec_rc}"));
            }
            Ok(Self {
                lib,
                gpu_index,
                device,
                ctx,
                owns_dedicated_ctx,
                stream: Box::new(raw_stream),
                stream_lock: Mutex::new(()),
                recovery_stream: Box::new(raw_recovery_stream),
                recovery_lock: Mutex::new(()),
                ptx_converter: OnceLock::new(),
                poisoned: AtomicBool::new(false),
            })
        }
    }

    #[inline]
    pub fn stream_raw(&self) -> CuStream {
        *self.stream
    }

    #[inline]
    pub fn recovery_stream_raw(&self) -> CuStream {
        *self.recovery_stream
    }

    #[inline]
    pub fn uses_dedicated_context(&self) -> bool {
        self.owns_dedicated_ctx
    }

    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    #[inline]
    pub fn mark_poisoned(&self, rc: CuResult, op: &str) {
        if !self.poisoned.swap(true, Ordering::AcqRel) {
            error!(
                "Helios HPRS CUDA context on gpu_index={} (cuda_dev={}) poisoned by fatal error rc={} during {}",
                self.gpu_index, self.device, rc, op
            );
        }
    }

    #[inline]
    pub fn check_fatal_rc(&self, rc: CuResult, op: &str) {
        if is_cuda_ctx_fatal_error(rc) {
            self.mark_poisoned(rc, op);
        }
    }

    /// Queries the 16-byte CUDA/Vulkan device UUID for `self.device` (if driver supports it).
    pub fn device_uuid(&self) -> Option<[u8; 16]> {
        let get_uuid = self.lib.cu_device_get_uuid?;
        let mut uuid = [0u8; 16];
        // SAFETY: `uuid` is a valid 16-byte buffer and `self.device` is a valid `CUdevice`.
        let rc = unsafe { get_uuid(&mut uuid, self.device) };
        if rc == CUDA_SUCCESS && uuid.iter().any(|&b| b != 0) {
            Some(uuid)
        } else {
            None
        }
    }

    #[inline]
    pub fn with_ctx<T>(&self, f: impl FnOnce(&CudaExtLib) -> T) -> T {
        unsafe {
            let push_rc = (self.lib.cu_ctx_push_current)(self.ctx);
            if push_rc != CUDA_SUCCESS {
                self.check_fatal_rc(push_rc, "cuCtxPushCurrent");
            }
            let out = f(self.lib);
            if push_rc == CUDA_SUCCESS {
                let mut popped: CuContext = std::ptr::null_mut();
                let _ = (self.lib.cu_ctx_pop_current)(&mut popped);
            }
            out
        }
    }

    /// Records a short-lived event on `stream` (optionally holding `stream_lock` strictly around
    /// `cuEventRecord`, NEVER across the wait) and polls boundedly until `stream` reaches that
    /// point or `timeout` elapses. Returns `true` iff the stream drained cleanly.
    ///
    /// # Safety
    /// `stream` must be a valid `CUstream` belonging to `self.ctx` (or null).
    pub unsafe fn drain_stream_bounded(
        &self,
        stream: CuStream,
        lock: Option<&Mutex<()>>,
        timeout: Duration,
    ) -> bool {
        if self.is_poisoned() || stream.is_null() {
            return false;
        }
        let (Some(ev_create), Some(ev_record), Some(ev_query), Some(ev_destroy)) = (
            self.lib.cu_event_create,
            self.lib.cu_event_record,
            self.lib.cu_event_query,
            self.lib.cu_event_destroy,
        ) else {
            let rc = self.with_ctx(|lib| unsafe { (lib.cu_stream_synchronize)(stream) });
            self.check_fatal_rc(rc, "cuStreamSynchronize(drain)");
            return rc == CUDA_SUCCESS;
        };

        let ev = {
            let _guard = lock.map(|m| m.lock().unwrap_or_else(|p| p.into_inner()));
            self.with_ctx(|_| unsafe {
                let mut ev: CuEvent = std::ptr::null_mut();
                let rc = ev_create(&mut ev, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING);
                if rc != CUDA_SUCCESS || ev.is_null() {
                    self.check_fatal_rc(rc, "cuEventCreate(drain)");
                    return std::ptr::null_mut();
                }
                let rec_rc = ev_record(ev, stream);
                if rec_rc != CUDA_SUCCESS {
                    self.check_fatal_rc(rec_rc, "cuEventRecord(drain)");
                    let _ = ev_destroy(ev);
                    return std::ptr::null_mut();
                }
                ev
            })
        };
        if ev.is_null() {
            return false;
        }

        let never = AtomicBool::new(false);
        let outcome = poll_render_ready(
            || {
                self.with_ctx(|_| unsafe {
                    match ev_query(ev) {
                        CUDA_SUCCESS => Ok(true),
                        CUDA_ERROR_NOT_READY => Ok(false),
                        rc => {
                            self.check_fatal_rc(rc, "cuEventQuery(drain)");
                            Err(format!("cuEventQuery(drain) failed: rc={rc}"))
                        }
                    }
                })
            },
            timeout,
            &never,
            &never,
        );
        self.with_ctx(|_| unsafe {
            let _ = ev_destroy(ev);
        });
        outcome == RenderWaitOutcome::Ready
    }

    /// Bounded non-blocking drain of `self.stream` (`gpu.stream`).
    pub fn drain_gpu_stream_bounded(&self, timeout: Duration) -> bool {
        // SAFETY: `self.stream` belongs to `self.ctx` and outlives `&self`.
        unsafe { self.drain_stream_bounded(*self.stream, Some(&self.stream_lock), timeout) }
    }

    /// Bounded non-blocking drain of `self.recovery_stream`.
    pub fn drain_recovery_stream_bounded(&self, timeout: Duration) -> bool {
        // SAFETY: `self.recovery_stream` belongs to `self.ctx` and outlives `&self`.
        unsafe {
            self.drain_stream_bounded(
                *self.recovery_stream,
                Some(&self.recovery_lock),
                timeout,
            )
        }
    }

    pub fn ptx_converter(&self) -> Result<&super::ptx_convert::PtxNv12Converter, String> {
        self.ptx_converter
            .get_or_init(|| super::ptx_convert::PtxNv12Converter::load(self))
            .as_ref()
            .map_err(|e| e.clone())
    }
}

impl Drop for CudaGpuContext {
    fn drop(&mut self) {
        let _lifecycle = crate::nvenc_encoder::nvenc_lifecycle_lock()
            .write()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(Ok(mut conv)) = self.ptx_converter.take() {
            conv.unload(self);
        }
        unsafe {
            let _ = (self.lib.cu_ctx_push_current)(self.ctx);
            if !self.stream.is_null() {
                let _ = (self.lib.cu_stream_destroy)(*self.stream);
            }
            if !self.recovery_stream.is_null() {
                let _ = (self.lib.cu_stream_destroy)(*self.recovery_stream);
            }
            let mut popped: CuContext = std::ptr::null_mut();
            let _ = (self.lib.cu_ctx_pop_current)(&mut popped);
            if self.owns_dedicated_ctx {
                if let Some(destroy) = self.lib.cu_ctx_destroy {
                    let _ = destroy(self.ctx);
                }
            } else {
                let _ = (self.lib.cu_device_primary_ctx_release)(self.device);
            }
        }
    }
}

fn fd_identity(fd: RawFd) -> Option<(u64, u64)> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::fstat(fd, &mut st) };
    if rc == 0 {
        Some((st.st_dev as u64, st.st_ino as u64))
    } else {
        None
    }
}

fn close_if_still_same_fd(fd: RawFd, orig_id: Option<(u64, u64)>) {
    if let Some(expected) = orig_id {
        if fd_identity(fd) == Some(expected) {
            unsafe {
                libc::close(fd);
            }
        }
    }
}

pub struct CudaImportedImage {
    pub gpu: Arc<CudaGpuContext>,
    pub ext_mem: CuExternalMemory,
    pub mip_array: CuMipmappedArray,
    pub array: CuArray,
    pub owns_standalone_array: bool,
    pub tex_obj: CuTexObject,
    pub width: u32,
    pub height: u32,
    pub format: CudaImageFormat,
}

unsafe impl Send for CudaImportedImage {}
unsafe impl Sync for CudaImportedImage {}

pub(super) fn create_tex_object_for_array(
    gpu: &CudaGpuContext,
    array: CuArray,
    format: CudaImageFormat,
) -> Result<CuTexObject, String> {
    let (filter_mode, flags) = match format {
        CudaImageFormat::Bgra8 | CudaImageFormat::Rgba8 | CudaImageFormat::Rgba16F => {
            (CU_TR_FILTER_MODE_LINEAR, CU_TRSF_NORMALIZED_COORDINATES)
        }
        CudaImageFormat::Rgb10A2 => (CU_TR_FILTER_MODE_POINT, CU_TRSF_READ_AS_INTEGER),
    };
    let res_desc = CudaResourceDesc {
        res_type: CU_RESOURCE_TYPE_ARRAY,
        _pad0: 0,
        array,
        _union_pad: [0; 15],
        flags: 0,
        _pad1: 0,
    };
    let tex_desc = CudaTextureDesc {
        address_mode: [
            CU_TR_ADDRESS_MODE_CLAMP,
            CU_TR_ADDRESS_MODE_CLAMP,
            CU_TR_ADDRESS_MODE_CLAMP,
        ],
        filter_mode,
        flags,
        max_anisotropy: 0,
        mipmap_filter_mode: CU_TR_FILTER_MODE_POINT,
        mipmap_level_bias: 0.0,
        min_mipmap_level_clamp: 0.0,
        max_mipmap_level_clamp: 0.0,
        border_color: [0.0; 4],
        reserved: [0; 12],
    };
    gpu.with_ctx(|lib| unsafe {
        let mut tex: CuTexObject = 0;
        let rc = (lib.cu_tex_object_create)(&mut tex, &res_desc, &tex_desc, std::ptr::null());
        if rc != CUDA_SUCCESS || tex == 0 {
            Err(format!("cuTexObjectCreate failed: rc={rc}"))
        } else {
            Ok(tex)
        }
    })
}

impl CudaImportedImage {
    /// Imports a Vulkan `OPAQUE_FD` into CUDA external memory, maps its level-0 `CUarray`, and
    /// creates a reusable hardware-filtered `CUtexObject` for zero-PCIe scaling/conversion.
    pub fn import_opaque_fd(
        gpu: Arc<CudaGpuContext>,
        fd: OwnedFd,
        allocation_size: u64,
        offset: u64,
        width: u32,
        height: u32,
        vk_format: i32,
    ) -> Result<Self, String> {
        if allocation_size == 0 {
            return Err("allocation_size must be non-zero".into());
        }
        let format = CudaImageFormat::from_vk_format(vk_format)
            .ok_or_else(|| format!("unsupported Vulkan format {vk_format} for CUDA HPRS import"))?;
        let (cu_fmt, num_channels) = format.cuda_array_spec();

        let raw_fd = fd.into_raw_fd();
        let orig_id = fd_identity(raw_fd);
        let res = gpu.with_ctx(|lib| unsafe {
            let mut ext_mem: CuExternalMemory = std::ptr::null_mut();
            let mut desc = CudaExternalMemoryHandleDesc {
                handle_type: CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
                handle: ExternalHandleUnion { fd: raw_fd },
                size: allocation_size,
                flags: CUDA_EXTERNAL_MEMORY_DEDICATED,
                reserved: [0; 16],
            };
            let mut rc = (lib.cu_import_external_memory)(&mut ext_mem, &desc);
            if rc != CUDA_SUCCESS && orig_id.is_some() && fd_identity(raw_fd) == orig_id {
                desc.flags = 0;
                rc = (lib.cu_import_external_memory)(&mut ext_mem, &desc);
            }
            if rc != CUDA_SUCCESS || ext_mem.is_null() {
                gpu.check_fatal_rc(rc, "cuImportExternalMemory");
                close_if_still_same_fd(raw_fd, orig_id);
                return Err(format!("cuImportExternalMemory(OPAQUE_FD) failed: rc={rc}"));
            }

            let mip_desc = CudaExternalMemoryMipmappedArrayDesc {
                offset,
                array_desc: CudaArray3dDescriptor {
                    width: width as usize,
                    height: height as usize,
                    depth: 0,
                    format: cu_fmt,
                    num_channels,
                    flags: CUDA_ARRAY3D_COLOR_ATTACHMENT,
                },
                num_levels: 1,
                reserved: [0; 16],
            };
            let mut mip_array: CuMipmappedArray = std::ptr::null_mut();
            let rc = (lib.cu_external_memory_get_mapped_mipmapped_array)(
                &mut mip_array,
                ext_mem,
                &mip_desc,
            );
            if rc != CUDA_SUCCESS || mip_array.is_null() {
                gpu.check_fatal_rc(rc, "cuExternalMemoryGetMappedMipmappedArray");
                let _ = (lib.cu_destroy_external_memory)(ext_mem);
                return Err(format!(
                    "cuExternalMemoryGetMappedMipmappedArray failed: rc={rc}"
                ));
            }

            let mut array: CuArray = std::ptr::null_mut();
            let rc = (lib.cu_mipmapped_array_get_level)(&mut array, mip_array, 0);
            if rc != CUDA_SUCCESS || array.is_null() {
                gpu.check_fatal_rc(rc, "cuMipmappedArrayGetLevel");
                let _ = (lib.cu_mipmapped_array_destroy)(mip_array);
                let _ = (lib.cu_destroy_external_memory)(ext_mem);
                return Err(format!("cuMipmappedArrayGetLevel(0) failed: rc={rc}"));
            }

            Ok((ext_mem, mip_array, array))
        });

        let (ext_mem, mip_array, array) = res?;
        let tex_obj = create_tex_object_for_array(&gpu, array, format).unwrap_or(0);
        Ok(Self {
            gpu,
            ext_mem,
            mip_array,
            array,
            owns_standalone_array: false,
            tex_obj,
            width,
            height,
            format,
        })
    }

    /// Creates a standalone CUDA-owned 2D `CUarray` populated from `host_bytes` (used by live
    /// GPU integration tests to exercise both PTX scaling and `CudaDirectNvenc` without Vulkan).
    #[cfg(test)]
    pub fn from_host_pixels_for_test(
        gpu: Arc<CudaGpuContext>,
        width: u32,
        height: u32,
        format: CudaImageFormat,
        host_bytes: &[u8],
    ) -> Result<Self, String> {
        let bpp = format.bytes_per_pixel();
        let row_bytes = (width as usize) * bpp;
        let expected = row_bytes * (height as usize);
        if host_bytes.len() < expected {
            return Err(format!(
                "host_bytes too small: need {expected}, got {}",
                host_bytes.len()
            ));
        }
        let (cu_fmt, num_channels) = format.cuda_array_spec();
        let array = gpu.with_ctx(|lib| unsafe {
            let desc = CudaArray3dDescriptor {
                width: width as usize,
                height: height as usize,
                depth: 0,
                format: cu_fmt,
                num_channels,
                flags: 0,
            };
            let mut arr: CuArray = std::ptr::null_mut();
            let rc = (lib.cu_array_3d_create)(&mut arr, &desc);
            if rc != CUDA_SUCCESS || arr.is_null() {
                return Err(format!("cuArray3DCreate_v2 failed: rc={rc}"));
            }
            let cp = CudaMemcpy2d {
                src_x_in_bytes: 0,
                src_y: 0,
                src_memory_type: CU_MEMORYTYPE_HOST,
                src_host: host_bytes.as_ptr().cast(),
                src_device: 0,
                src_array: std::ptr::null_mut(),
                src_pitch: row_bytes,
                dst_x_in_bytes: 0,
                dst_y: 0,
                dst_memory_type: CU_MEMORYTYPE_ARRAY,
                dst_host: std::ptr::null_mut(),
                dst_device: 0,
                dst_array: arr,
                dst_pitch: 0,
                width_in_bytes: row_bytes,
                height: height as usize,
            };
            let rc = (lib.cu_memcpy_2d_async)(&cp, gpu.stream_raw());
            if rc != CUDA_SUCCESS {
                let _ = (lib.cu_array_destroy)(arr);
                return Err(format!("cuMemcpy2DAsync_v2(H->A) failed: rc={rc}"));
            }
            let rc = (lib.cu_stream_synchronize)(gpu.stream_raw());
            if rc != CUDA_SUCCESS {
                let _ = (lib.cu_array_destroy)(arr);
                return Err(format!("cuStreamSynchronize failed: rc={rc}"));
            }
            Ok(arr)
        })?;
        let tex_obj = create_tex_object_for_array(&gpu, array, format)?;
        Ok(Self {
            gpu,
            ext_mem: std::ptr::null_mut(),
            mip_array: std::ptr::null_mut(),
            array,
            owns_standalone_array: true,
            tex_obj,
            width,
            height,
            format,
        })
    }
}

impl Drop for CudaImportedImage {
    fn drop(&mut self) {
        // Do NOT lock `self.gpu.stream_lock`: CUDA resource destruction does not touch
        // `self.gpu.stream`, and holding `stream_lock` here could stall other surfaces.
        self.gpu.with_ctx(|lib| unsafe {
            if self.tex_obj != 0 {
                let _ = (lib.cu_tex_object_destroy)(self.tex_obj);
            }
            if self.owns_standalone_array && !self.array.is_null() {
                let _ = (lib.cu_array_destroy)(self.array);
            }
            if !self.mip_array.is_null() {
                let _ = (lib.cu_mipmapped_array_destroy)(self.mip_array);
            }
            if !self.ext_mem.is_null() {
                let _ = (lib.cu_destroy_external_memory)(self.ext_mem);
            }
        });
    }
}

pub struct CudaImportedTimelineSemaphore {
    pub gpu: Arc<CudaGpuContext>,
    pub ext_sem: CuExternalSemaphore,
    max_used_value: AtomicU64,
    used_on_gpu_stream: AtomicBool,
    used_on_recovery_stream: AtomicBool,
}

unsafe impl Send for CudaImportedTimelineSemaphore {}
unsafe impl Sync for CudaImportedTimelineSemaphore {}

impl CudaImportedTimelineSemaphore {
    pub fn import_timeline_fd(gpu: Arc<CudaGpuContext>, fd: OwnedFd) -> Result<Self, String> {
        let raw_fd = fd.into_raw_fd();
        let orig_id = fd_identity(raw_fd);
        let res = gpu.with_ctx(|lib| unsafe {
            let mut ext_sem: CuExternalSemaphore = std::ptr::null_mut();
            let desc = CudaExternalSemaphoreHandleDesc {
                handle_type: CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD,
                handle: ExternalHandleUnion { fd: raw_fd },
                flags: 0,
                reserved: [0; 16],
            };
            let rc = (lib.cu_import_external_semaphore)(&mut ext_sem, &desc);
            if rc != CUDA_SUCCESS || ext_sem.is_null() {
                gpu.check_fatal_rc(rc, "cuImportExternalSemaphore");
                close_if_still_same_fd(raw_fd, orig_id);
                return Err(format!(
                    "cuImportExternalSemaphore(TIMELINE_SEMAPHORE_FD) failed: rc={rc}"
                ));
            }
            Ok(ext_sem)
        });
        let ext_sem = res?;
        Ok(Self {
            gpu,
            ext_sem,
            max_used_value: AtomicU64::new(0),
            used_on_gpu_stream: AtomicBool::new(false),
            used_on_recovery_stream: AtomicBool::new(false),
        })
    }

    /// Enqueues a non-blocking GPU wait on `wait_value` on `stream`.
    ///
    /// # Safety
    /// Caller must hold `self.gpu.ctx` current on the calling thread and pass a valid `CuStream`
    /// belonging to the same CUDA context.
    pub unsafe fn enqueue_wait_on_stream(
        &self,
        lib: &CudaExtLib,
        stream: CuStream,
        wait_value: u64,
    ) -> Result<(), String> {
        if wait_value == 0 {
            return Ok(());
        }
        self.max_used_value.fetch_max(wait_value, Ordering::AcqRel);
        let params = CudaExternalSemaphoreWaitParams {
            params: CudaExternalSemaphoreWaitParamsInner {
                fence_value: wait_value,
                nv_sci_sync: 0,
                keyed_mutex_key: 0,
                keyed_mutex_timeout_ms: 0,
                _pad_keyed_mutex: 0,
                reserved: [0; 10],
            },
            flags: 0,
            reserved: [0; 16],
        };
        let rc = (lib.cu_wait_external_semaphores_async)(&self.ext_sem, &params, 1, stream);
        if rc != CUDA_SUCCESS {
            self.gpu.check_fatal_rc(rc, "cuWaitExternalSemaphoresAsync");
            Err(format!("cuWaitExternalSemaphoresAsync failed: rc={rc}"))
        } else {
            Ok(())
        }
    }

    /// Enqueues a non-blocking GPU signal of `signal_value` on `stream`.
    ///
    /// # Safety
    /// Caller must hold `self.gpu.ctx` current on the calling thread and pass a valid `CuStream`
    /// belonging to the same CUDA context.
    pub unsafe fn enqueue_signal_on_stream(
        &self,
        lib: &CudaExtLib,
        stream: CuStream,
        signal_value: u64,
    ) -> Result<(), String> {
        if signal_value == 0 {
            return Ok(());
        }
        self.max_used_value
            .fetch_max(signal_value, Ordering::AcqRel);
        let params = CudaExternalSemaphoreSignalParams {
            params: CudaExternalSemaphoreSignalParamsInner {
                fence_value: signal_value,
                nv_sci_sync: 0,
                keyed_mutex_key: 0,
                reserved: [0; 12],
            },
            flags: 0,
            reserved: [0; 16],
        };
        let rc = (lib.cu_signal_external_semaphores_async)(&self.ext_sem, &params, 1, stream);
        if rc != CUDA_SUCCESS {
            self.gpu
                .check_fatal_rc(rc, "cuSignalExternalSemaphoresAsync");
            Err(format!("cuSignalExternalSemaphoresAsync failed: rc={rc}"))
        } else {
            Ok(())
        }
    }

    /// Pure async GPU timeline pass-through (`wait -> signal`, ZERO `cuStreamSynchronize`!).
    /// Used when 0 viewers are connected or when a superseded/dropped frame releases its slot.
    pub fn passthrough_async(&self, wait_value: u64, signal_value: u64) -> Result<(), String> {
        self.used_on_gpu_stream.store(true, Ordering::Release);
        let _guard = self
            .gpu
            .stream_lock
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let stream = self.gpu.stream_raw();
        self.gpu.with_ctx(|lib| unsafe {
            self.enqueue_wait_on_stream(lib, stream, wait_value)?;
            self.enqueue_signal_on_stream(lib, stream, signal_value)?;
            Ok(())
        })
    }

    /// Force-signals `signal_value` on the unstalled `recovery_stream` WITHOUT waiting first.
    /// Used on surface teardown / render-wait timeout so any GPU stream blocked on an abandoned
    /// `cuWaitExternalSemaphoresAsync(<= signal_value)` unblocks immediately.
    pub fn force_signal_on_recovery_stream(&self, signal_value: u64) -> Result<(), String> {
        if signal_value == 0 {
            return Ok(());
        }
        self.used_on_recovery_stream.store(true, Ordering::Release);
        let _guard = self
            .gpu
            .recovery_lock
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let stream = self.gpu.recovery_stream_raw();
        self.gpu
            .with_ctx(|lib| unsafe { self.enqueue_signal_on_stream(lib, stream, signal_value) })
    }
}

impl Drop for CudaImportedTimelineSemaphore {
    fn drop(&mut self) {
        if self.ext_sem.is_null() {
            return;
        }
        // Ensure no async `cuWaitExternalSemaphoresAsync` / `cuSignalExternalSemaphoresAsync`
        // remains in-flight on `recovery_stream` or `gpu.stream` before destroying `ext_sem`.
        let mut safe_to_destroy = true;
        if !self.gpu.is_poisoned() {
            let used_gpu = self.used_on_gpu_stream.load(Ordering::Acquire);
            let mut used_rec = self.used_on_recovery_stream.load(Ordering::Acquire);
            if used_gpu {
                // `Arc` strong count is already 0 (surface unregistered & all handles dropped), so
                // force-signaling `max_used_value` on `recovery_stream` unblocks any abandoned wait
                // on `gpu.stream` for this semaphore before we drain `gpu.stream`.
                let max_val = self.max_used_value.load(Ordering::Acquire);
                if max_val > 0 {
                    let _ = self.force_signal_on_recovery_stream(max_val);
                    used_rec = true;
                }
            }
            if used_rec
                && !self
                    .gpu
                    .drain_recovery_stream_bounded(STREAM_DRAIN_ON_DROP_TIMEOUT)
            {
                safe_to_destroy = false;
            }
            if used_gpu
                && !self
                    .gpu
                    .drain_gpu_stream_bounded(STREAM_DRAIN_ON_DROP_TIMEOUT)
            {
                safe_to_destroy = false;
            }
        }
        if !safe_to_destroy && !self.gpu.is_poisoned() {
            warn!(
                "Skipping cuDestroyExternalSemaphore on gpu_index={} because CUDA stream did not drain within {:?}",
                self.gpu.gpu_index, STREAM_DRAIN_ON_DROP_TIMEOUT
            );
            return;
        }
        self.gpu.with_ctx(|lib| unsafe {
            let _ = (lib.cu_destroy_external_semaphore)(self.ext_sem);
        });
    }
}

/// Multi-vendor GPU-resident frame payload handed from HPRS to the viewer encoder.
pub enum GpuFramePayload {
    Cuda {
        image: Arc<CudaImportedImage>,
        sem: Option<Arc<CudaImportedTimelineSemaphore>>,
    },
    /// Test-only callback payload verifying RAII drop-signal semantics without a real Vulkan FD.
    #[cfg(test)]
    TestHook {
        on_release: Arc<dyn Fn(u64, u64) + Send + Sync>,
    },
}

/// RAII handle for an in-flight GPU-resident swapchain frame.
///
/// Guarantees that the Vulkan/CUDA timeline semaphore transitions `wait_timeline_value ->
/// signal_timeline_value` **exactly once** even if the frame is overwritten/coalesced in
/// `ExternalFrameSlot`, the viewer disconnects, or direct GPU encoding fails.
pub struct GpuFrameHandle {
    pub payload: GpuFramePayload,
    pub surface_key: (u64, u64),
    pub width: u32,
    pub height: u32,
    pub vk_format: i32,
    pub gpu_index: u32,
    pub wait_timeline_value: u64,
    pub signal_timeline_value: u64,
    /// Shared cancellation/unhealthy flag toggled on `UnregisterSurface`, HPRS EOF, or repeated
    /// catastrophic render-wait stalls.
    pub surface_aborted: Arc<AtomicBool>,
    /// Shared counter of consecutive `RENDER_WAIT_TIMEOUT` stalls on this surface (reset to 0 on
    /// every ready frame; only marks `surface_aborted` at `MAX_CONSECUTIVE_RENDER_TIMEOUTS`).
    pub surface_timeouts: Arc<AtomicU32>,
    signaled: AtomicBool,
}

impl GpuFrameHandle {
    #[allow(clippy::too_many_arguments)]
    pub fn new_cuda(
        image: Arc<CudaImportedImage>,
        sem: Option<Arc<CudaImportedTimelineSemaphore>>,
        surface_key: (u64, u64),
        width: u32,
        height: u32,
        vk_format: i32,
        gpu_index: u32,
        wait_timeline_value: u64,
        signal_timeline_value: u64,
        surface_aborted: Arc<AtomicBool>,
        surface_timeouts: Arc<AtomicU32>,
    ) -> Self {
        Self {
            payload: GpuFramePayload::Cuda { image, sem },
            surface_key,
            width,
            height,
            vk_format,
            gpu_index,
            wait_timeline_value,
            signal_timeline_value,
            surface_aborted,
            surface_timeouts,
            signaled: AtomicBool::new(false),
        }
    }

    #[cfg(test)]
    pub fn new_test_hook(
        surface_key: (u64, u64),
        width: u32,
        height: u32,
        wait_timeline_value: u64,
        signal_timeline_value: u64,
        on_release: Arc<dyn Fn(u64, u64) + Send + Sync>,
    ) -> Self {
        Self {
            payload: GpuFramePayload::TestHook { on_release },
            surface_key,
            width,
            height,
            vk_format: 44,
            gpu_index: 0,
            wait_timeline_value,
            signal_timeline_value,
            surface_aborted: Arc::new(AtomicBool::new(false)),
            surface_timeouts: Arc::new(AtomicU32::new(0)),
            signaled: AtomicBool::new(false),
        }
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.surface_aborted.load(Ordering::Acquire)
    }

    #[inline]
    pub fn mark_aborted(&self) {
        self.surface_aborted.store(true, Ordering::Release);
    }

    /// Marks the timeline semaphore as already signaled by the encoder's GPU stream so `Drop`
    /// will not emit a duplicate signal.
    #[inline]
    pub fn mark_signaled(&self) {
        self.signaled.store(true, Ordering::Release);
    }

    /// Idempotently releases the guest swapchain image on the GPU timeline (`wait -> signal`,
    /// or signal-only on `recovery_stream` if the surface has already been aborted).
    pub fn release_gpu_timeline(&self) {
        if self.signaled.swap(true, Ordering::AcqRel) {
            return;
        }
        match &self.payload {
            GpuFramePayload::Cuda { sem: Some(s), .. } => {
                if self.is_aborted() {
                    let target = self.wait_timeline_value.max(self.signal_timeline_value);
                    let _ = s.force_signal_on_recovery_stream(target);
                } else {
                    let _ =
                        s.passthrough_async(self.wait_timeline_value, self.signal_timeline_value);
                }
            }
            GpuFramePayload::Cuda { sem: None, .. } => {}
            #[cfg(test)]
            GpuFramePayload::TestHook { on_release } => {
                on_release(self.wait_timeline_value, self.signal_timeline_value);
            }
        }
    }
}

impl Drop for GpuFrameHandle {
    fn drop(&mut self) {
        self.release_gpu_timeline();
        // If this handle holds the final strong reference to a CUDA image or timeline semaphore
        // (e.g. after `UnregisterSurface` removed the surface from `Registry`), offload CUDA
        // resource teardown to `helios-hprs-reaper` so neither the HPRS IPC thread nor the viewer
        // encode loop ever blocks on stream-drain / external-memory unmap.
        #[allow(irrefutable_let_patterns)]
        if let GpuFramePayload::Cuda { image, sem } = &mut self.payload {
            if let Some(s) = sem.take() {
                if Arc::strong_count(&s) == 1 {
                    enqueue_deferred_drop(s);
                }
            }
            if Arc::strong_count(image) == 1 {
                enqueue_deferred_drop(Arc::clone(image));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn poll_render_ready_outcomes_and_cancellation() {
        let stop = AtomicBool::new(false);
        let aborted = AtomicBool::new(false);

        // Immediate ready
        assert_eq!(
            poll_render_ready(|| Ok(true), Duration::from_millis(50), &stop, &aborted),
            RenderWaitOutcome::Ready
        );

        // Ready after several polls
        let mut calls = 0usize;
        assert_eq!(
            poll_render_ready(
                || {
                    calls += 1;
                    Ok(calls >= 20)
                },
                Duration::from_millis(100),
                &stop,
                &aborted,
            ),
            RenderWaitOutcome::Ready
        );

        // Query error returns Aborted
        assert_eq!(
            poll_render_ready(
                || Err("gpu fault".into()),
                Duration::from_millis(50),
                &stop,
                &aborted,
            ),
            RenderWaitOutcome::Aborted
        );

        // Timeout returns TimedOut
        assert_eq!(
            poll_render_ready(|| Ok(false), Duration::from_millis(2), &stop, &aborted),
            RenderWaitOutcome::TimedOut
        );

        // Cancellation via stop or surface_aborted returns Aborted immediately
        stop.store(true, Ordering::Release);
        assert_eq!(
            poll_render_ready(|| Ok(false), Duration::from_secs(5), &stop, &aborted),
            RenderWaitOutcome::Aborted
        );
        stop.store(false, Ordering::Release);
        aborted.store(true, Ordering::Release);
        assert_eq!(
            poll_render_ready(|| Ok(false), Duration::from_secs(5), &stop, &aborted),
            RenderWaitOutcome::Aborted
        );
    }

    #[test]
    fn gpu_frame_handle_release_is_idempotent_and_reaper_drops_items() {
        let count = Arc::new(AtomicUsize::new(0));
        let last_vals = Arc::new(Mutex::new((0u64, 0u64)));
        {
            let c = Arc::clone(&count);
            let lv = Arc::clone(&last_vals);
            let h = GpuFrameHandle::new_test_hook(
                (1, 2),
                1280,
                720,
                10,
                11,
                Arc::new(move |w, s| {
                    c.fetch_add(1, Ordering::SeqCst);
                    *lv.lock().unwrap() = (w, s);
                }),
            );
            assert!(!h.is_aborted());
            h.mark_aborted();
            assert!(h.is_aborted());
            h.release_gpu_timeline();
            h.release_gpu_timeline(); // second call must be a no-op
        }
        // Drop after explicit release must NOT fire a second time
        assert_eq!(count.load(Ordering::SeqCst), 1);
        assert_eq!(*last_vals.lock().unwrap(), (10, 11));

        // mark_signaled prevents Drop from firing release callback
        let c2 = Arc::new(AtomicUsize::new(0));
        {
            let c2c = Arc::clone(&c2);
            let h = GpuFrameHandle::new_test_hook(
                (1, 3),
                640,
                480,
                1,
                2,
                Arc::new(move |_, _| {
                    c2c.fetch_add(1, Ordering::SeqCst);
                }),
            );
            h.mark_signaled();
        }
        assert_eq!(c2.load(Ordering::SeqCst), 0);

        // enqueue_deferred_drop runs Drop asynchronously on the reaper thread
        struct DropSignal(Arc<AtomicBool>);
        impl Drop for DropSignal {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let dropped = Arc::new(AtomicBool::new(false));
        enqueue_deferred_drop(DropSignal(Arc::clone(&dropped)));
        let start = Instant::now();
        while !dropped.load(Ordering::Acquire) && start.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(dropped.load(Ordering::Acquire));
    }
}
