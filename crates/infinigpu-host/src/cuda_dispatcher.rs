//! Host-side CUDA Driver API binary RPC dispatcher (`infinigpu_proto::cuda_rpc`).
//!
//! Dynamically loads `libcuda.so.1` via `dlopen` (zero CUDA SDK compile-time dependency).
//! Each guest session owns a [`CudaSessionState`] with per-VM VRAM quota enforcement,
//! allocation-bounds checking on every memory copy/set, and strict deterministic
//! reverse-order cleanup on `CtxDestroy` or TCP/vsock disconnect.

use infinigpu_proto::cuda_rpc::{CudaKernelParams, CudaRpcReq, CudaRpcResp};
use infinigpu_proto::MAX_PAYLOAD_LEN;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::OnceLock;

/// Standard CUDA Driver API `CUresult` codes.
pub const CUDA_SUCCESS: i32 = 0;
pub const CUDA_ERROR_INVALID_VALUE: i32 = 1;
pub const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
pub const CUDA_ERROR_NO_DEVICE: i32 = 100;
pub const CUDA_ERROR_INVALID_DEVICE: i32 = 101;
pub const CUDA_ERROR_INVALID_CONTEXT: i32 = 201;
pub const CUDA_ERROR_INVALID_HANDLE: i32 = 400;
pub const CUDA_ERROR_UNKNOWN: i32 = 999;

const CU_LAUNCH_PARAM_END: *mut c_void = std::ptr::null_mut();
const CU_LAUNCH_PARAM_BUFFER_POINTER: *mut c_void = std::ptr::without_provenance_mut(1);
const CU_LAUNCH_PARAM_BUFFER_SIZE: *mut c_void = std::ptr::without_provenance_mut(2);

/// Maximum bytes returned in a single `MemcpyDtoH` response (headroom for framing).
const MAX_CUDA_READBACK_BYTES: u64 = (MAX_PAYLOAD_LEN - 64) as u64;

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
type CuEvent = *mut c_void;
type CuDevicePtr = u64;

#[cfg(unix)]
struct CudaLib {
    _handle: *mut c_void,
    cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
    cu_driver_get_version: unsafe extern "C" fn(*mut c_int) -> CuResult,
    cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    cu_device_total_mem: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult,
    cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    cu_ctx_create: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
    cu_ctx_destroy: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_ctx_push_current: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_ctx_pop_current: unsafe extern "C" fn(*mut CuContext) -> CuResult,
    cu_ctx_synchronize: unsafe extern "C" fn() -> CuResult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cu_memcpy_dtod: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult,
    cu_memset_d8: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult,
    cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    cu_module_get_function:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    cu_stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    cu_stream_destroy: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_event_create: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    cu_event_destroy: unsafe extern "C" fn(CuEvent) -> CuResult,
    cu_event_record: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    cu_event_synchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    cu_event_elapsed_time: unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
}

#[cfg(unix)]
unsafe impl Send for CudaLib {}
#[cfg(unix)]
unsafe impl Sync for CudaLib {}

#[cfg(unix)]
unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
    let ptr = libc::dlsym(handle, name.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&ptr))
    }
}

#[cfg(unix)]
fn cuda_lib() -> Option<&'static CudaLib> {
    static LIB: OnceLock<Option<CudaLib>> = OnceLock::new();
    LIB.get_or_init(|| unsafe {
        let handle = libc::dlopen(
            c"libcuda.so.1".as_ptr(),
            libc::RTLD_LAZY | libc::RTLD_LOCAL,
        );
        if handle.is_null() {
            return None;
        }
        let load = || -> Option<CudaLib> {
            Some(CudaLib {
                _handle: handle,
                cu_init: load_sym(handle, c"cuInit")?,
                cu_driver_get_version: load_sym(handle, c"cuDriverGetVersion")?,
                cu_device_get_count: load_sym(handle, c"cuDeviceGetCount")?,
                cu_device_get: load_sym(handle, c"cuDeviceGet")?,
                cu_device_get_name: load_sym(handle, c"cuDeviceGetName")?,
                cu_device_total_mem: load_sym(handle, c"cuDeviceTotalMem_v2")?,
                cu_device_get_attribute: load_sym(handle, c"cuDeviceGetAttribute")?,
                cu_ctx_create: load_sym(handle, c"cuCtxCreate_v2")?,
                cu_ctx_destroy: load_sym(handle, c"cuCtxDestroy_v2")?,
                cu_ctx_push_current: load_sym(handle, c"cuCtxPushCurrent_v2")?,
                cu_ctx_pop_current: load_sym(handle, c"cuCtxPopCurrent_v2")?,
                cu_ctx_synchronize: load_sym(handle, c"cuCtxSynchronize")?,
                cu_mem_alloc: load_sym(handle, c"cuMemAlloc_v2")?,
                cu_mem_free: load_sym(handle, c"cuMemFree_v2")?,
                cu_memcpy_htod: load_sym(handle, c"cuMemcpyHtoD_v2")?,
                cu_memcpy_dtoh: load_sym(handle, c"cuMemcpyDtoH_v2")?,
                cu_memcpy_dtod: load_sym(handle, c"cuMemcpyDtoD_v2")?,
                cu_memset_d8: load_sym(handle, c"cuMemsetD8_v2")?,
                cu_module_load_data: load_sym(handle, c"cuModuleLoadData")?,
                cu_module_unload: load_sym(handle, c"cuModuleUnload")?,
                cu_module_get_function: load_sym(handle, c"cuModuleGetFunction")?,
                cu_launch_kernel: load_sym(handle, c"cuLaunchKernel")?,
                cu_stream_create: load_sym(handle, c"cuStreamCreate")?,
                cu_stream_destroy: load_sym(handle, c"cuStreamDestroy_v2")?,
                cu_stream_synchronize: load_sym(handle, c"cuStreamSynchronize")?,
                cu_event_create: load_sym(handle, c"cuEventCreate")?,
                cu_event_destroy: load_sym(handle, c"cuEventDestroy_v2")?,
                cu_event_record: load_sym(handle, c"cuEventRecord")?,
                cu_event_synchronize: load_sym(handle, c"cuEventSynchronize")?,
                cu_event_elapsed_time: load_sym(handle, c"cuEventElapsedTime")?,
            })
        };
        match load() {
            Some(lib) => Some(lib),
            None => {
                libc::dlclose(handle);
                None
            }
        }
    })
    .as_ref()
}

/// Returns `true` if `libcuda.so.1` was loaded with all required Driver API symbols.
pub fn is_cuda_available() -> bool {
    #[cfg(unix)]
    {
        cuda_lib().is_some()
    }
    #[cfg(not(unix))]
    {
        false
    }
}

#[inline]
fn cu_err(code: i32, msg: impl Into<String>) -> CudaRpcResp {
    CudaRpcResp::Error {
        cu_result: code,
        message: msg.into(),
    }
}

#[cfg(unix)]
struct CtxGuard<'a> {
    lib: &'a CudaLib,
}

#[cfg(unix)]
impl<'a> CtxGuard<'a> {
    fn push(lib: &'a CudaLib, ctx: CuContext) -> Result<Self, i32> {
        let rc = unsafe { (lib.cu_ctx_push_current)(ctx) };
        if rc == CUDA_SUCCESS {
            Ok(Self { lib })
        } else {
            Err(rc)
        }
    }
}

#[cfg(unix)]
impl Drop for CtxGuard<'_> {
    fn drop(&mut self) {
        let mut popped: CuContext = std::ptr::null_mut();
        unsafe {
            let _ = (self.lib.cu_ctx_pop_current)(&mut popped);
        }
    }
}

struct CudaContextEntry {
    ctx: CuContext,
    /// Owned `device_ptr -> byte_size` allocations.
    allocs: HashMap<u64, u64>,
    modules: HashMap<u64, CuModule>,
    functions: HashMap<u64, (u64, CuFunction)>,
    streams: HashMap<u64, CuStream>,
    events: HashMap<u64, CuEvent>,
}

/// Checks that `[ptr, ptr + len)` lies completely within an allocation owned by this context.
fn is_range_owned(allocs: &HashMap<u64, u64>, ptr: u64, len: u64) -> bool {
    if ptr == 0 {
        return false;
    }
    if len == 0 {
        return allocs
            .iter()
            .any(|(&base, &size)| ptr >= base && ptr - base <= size);
    }
    let Some(end) = ptr.checked_add(len) else {
        return false;
    };
    allocs.iter().any(|(&base, &size)| {
        base.checked_add(size)
            .is_some_and(|alloc_end| ptr >= base && end <= alloc_end)
    })
}

/// Per-guest-session CUDA Driver API state with assigned-GPU isolation, VRAM quota,
/// and automatic reverse-order cleanup.
pub struct CudaSessionState {
    assigned_gpu_index: u32,
    vram_quota_bytes: u64,
    allocated_bytes: u64,
    next_handle: u64,
    contexts: HashMap<u64, CudaContextEntry>,
}

unsafe impl Send for CudaSessionState {}

impl CudaSessionState {
    pub fn new(vram_quota_bytes: u64) -> Self {
        Self::new_for_gpu(0, vram_quota_bytes)
    }

    pub fn new_for_gpu(assigned_gpu_index: u32, vram_quota_bytes: u64) -> Self {
        Self {
            assigned_gpu_index,
            vram_quota_bytes,
            allocated_bytes: 0,
            next_handle: 1,
            contexts: HashMap::new(),
        }
    }

    pub fn assigned_gpu_index(&self) -> u32 {
        self.assigned_gpu_index
    }

    pub fn set_vram_quota_bytes(&mut self, quota_bytes: u64) {
        self.vram_quota_bytes = quota_bytes;
    }

    pub fn vram_quota_bytes(&self) -> u64 {
        self.vram_quota_bytes
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    /// Resolves guest virtual ordinal `0` to the session's assigned physical GPU index.
    /// Rejects any other ordinal so a guest cannot escape to another tenant's GPU.
    #[cfg(unix)]
    fn resolve_assigned_device(&self, lib: &CudaLib, ordinal: i32) -> Result<CuDevice, CudaRpcResp> {
        if ordinal != 0 {
            return Err(cu_err(
                CUDA_ERROR_INVALID_DEVICE,
                format!("guest ordinal {ordinal} out of range (session bound to single assigned GPU)"),
            ));
        }
        let mut dev: CuDevice = 0;
        let target = i32::try_from(self.assigned_gpu_index).map_err(|_| {
            cu_err(CUDA_ERROR_INVALID_DEVICE, "assigned GPU index overflow")
        })?;
        let rc = unsafe { (lib.cu_device_get)(&mut dev, target) };
        if rc != CUDA_SUCCESS {
            return Err(cu_err(
                rc,
                format!("cuDeviceGet(assigned={}) failed: {rc}", self.assigned_gpu_index),
            ));
        }
        Ok(dev)
    }

    #[inline]
    fn alloc_id(&mut self) -> u64 {
        let id = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(1);
        id
    }

    /// Destroys a single context's resources in deterministic reverse order and returns bytes freed.
    #[cfg(unix)]
    fn destroy_context_entry(lib: &CudaLib, mut entry: CudaContextEntry) -> u64 {
        let mut freed = 0u64;
        if let Ok(_guard) = CtxGuard::push(lib, entry.ctx) {
            unsafe {
                let _ = (lib.cu_ctx_synchronize)();
                for (_, ev) in entry.events.drain() {
                    let _ = (lib.cu_event_destroy)(ev);
                }
                for (_, st) in entry.streams.drain() {
                    let _ = (lib.cu_stream_destroy)(st);
                }
                entry.functions.clear();
                for (_, m) in entry.modules.drain() {
                    let _ = (lib.cu_module_unload)(m);
                }
                for (ptr, size) in entry.allocs.drain() {
                    let _ = (lib.cu_mem_free)(ptr);
                    freed = freed.saturating_add(size);
                }
            }
        } else {
            for (_, size) in entry.allocs.drain() {
                freed = freed.saturating_add(size);
            }
        }
        {
            let _lifecycle = crate::nvenc_encoder::nvenc_lifecycle_lock()
                .write()
                .unwrap_or_else(|p| p.into_inner());
            unsafe {
                let _ = (lib.cu_ctx_destroy)(entry.ctx);
            }
        }
        freed
    }

    /// Destroys all CUDA contexts and resources owned by this session.
    pub fn destroy_all(&mut self) {
        #[cfg(unix)]
        if let Some(lib) = cuda_lib() {
            for (_, entry) in self.contexts.drain() {
                let freed = Self::destroy_context_entry(lib, entry);
                self.allocated_bytes = self.allocated_bytes.saturating_sub(freed);
            }
            return;
        }
        self.contexts.clear();
        self.allocated_bytes = 0;
    }

    pub fn dispatch(&mut self, req: CudaRpcReq) -> CudaRpcResp {
        #[cfg(not(unix))]
        {
            let _ = req;
            cu_err(CUDA_ERROR_NO_DEVICE, "CUDA Driver API is only supported on Unix hosts")
        }
        #[cfg(unix)]
        {
            let Some(lib) = cuda_lib() else {
                return cu_err(CUDA_ERROR_NO_DEVICE, "libcuda.so.1 not available on host");
            };
            self.dispatch_unix(lib, req)
        }
    }

    #[cfg(unix)]
    fn dispatch_unix(&mut self, lib: &CudaLib, req: CudaRpcReq) -> CudaRpcResp {
        match req {
            CudaRpcReq::Init { flags } => {
                let rc = unsafe { (lib.cu_init)(flags) };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuInit failed: {rc}"))
                }
            }
            CudaRpcReq::DriverGetVersion => {
                let mut version: c_int = 0;
                let rc = unsafe { (lib.cu_driver_get_version)(&mut version) };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::DriverVersion { version }
                } else {
                    cu_err(rc, format!("cuDriverGetVersion failed: {rc}"))
                }
            }
            CudaRpcReq::DeviceGetCount => {
                let mut host_count: c_int = 0;
                let rc = unsafe { (lib.cu_device_get_count)(&mut host_count) };
                if rc == CUDA_SUCCESS {
                    // Expose only the single GPU assigned to this session (virtual ordinal 0).
                    let visible = if host_count > 0 && (self.assigned_gpu_index as c_int) < host_count {
                        1
                    } else {
                        0
                    };
                    CudaRpcResp::DeviceCount { count: visible }
                } else {
                    cu_err(rc, format!("cuDeviceGetCount failed: {rc}"))
                }
            }
            CudaRpcReq::DeviceGetName { ordinal } => {
                let dev = match self.resolve_assigned_device(lib, ordinal) {
                    Ok(d) => d,
                    Err(e) => return e,
                };
                let mut buf = [0u8; 256];
                let rc = unsafe {
                    (lib.cu_device_get_name)(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, dev)
                };
                if rc != CUDA_SUCCESS {
                    return cu_err(rc, format!("cuDeviceGetName failed: {rc}"));
                }
                let name = CStr::from_bytes_until_nul(&buf)
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| String::from_utf8_lossy(&buf).into_owned());
                CudaRpcResp::DeviceName { name }
            }
            CudaRpcReq::DeviceTotalMem { ordinal } => {
                let dev = match self.resolve_assigned_device(lib, ordinal) {
                    Ok(d) => d,
                    Err(e) => return e,
                };
                let mut bytes: usize = 0;
                let rc = unsafe { (lib.cu_device_total_mem)(&mut bytes, dev) };
                if rc != CUDA_SUCCESS {
                    return cu_err(rc, format!("cuDeviceTotalMem_v2 failed: {rc}"));
                }
                let reported = (bytes as u64).min(self.vram_quota_bytes);
                CudaRpcResp::DeviceTotalMem { bytes: reported }
            }
            CudaRpcReq::DeviceGetAttribute { ordinal, attrib } => {
                let dev = match self.resolve_assigned_device(lib, ordinal) {
                    Ok(d) => d,
                    Err(e) => return e,
                };
                let mut value: c_int = 0;
                let rc = unsafe { (lib.cu_device_get_attribute)(&mut value, attrib, dev) };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::DeviceAttribute { value }
                } else {
                    cu_err(rc, format!("cuDeviceGetAttribute failed: {rc}"))
                }
            }
            CudaRpcReq::CtxCreate { flags, ordinal } => {
                let dev = match self.resolve_assigned_device(lib, ordinal) {
                    Ok(d) => d,
                    Err(e) => return e,
                };
                let mut ctx: CuContext = std::ptr::null_mut();
                let rc = {
                    let _lifecycle = crate::nvenc_encoder::nvenc_lifecycle_lock()
                        .write()
                        .unwrap_or_else(|p| p.into_inner());
                    let rc = unsafe { (lib.cu_ctx_create)(&mut ctx, flags, dev) };
                    if rc == CUDA_SUCCESS {
                        // Pop newly created context off the current thread so threads stay clean.
                        let mut popped: CuContext = std::ptr::null_mut();
                        unsafe {
                            let _ = (lib.cu_ctx_pop_current)(&mut popped);
                        }
                    }
                    rc
                };
                if rc != CUDA_SUCCESS {
                    return cu_err(rc, format!("cuCtxCreate_v2 failed: {rc}"));
                }
                let ctx_id = self.alloc_id();
                self.contexts.insert(
                    ctx_id,
                    CudaContextEntry {
                        ctx,
                        allocs: HashMap::new(),
                        modules: HashMap::new(),
                        functions: HashMap::new(),
                        streams: HashMap::new(),
                        events: HashMap::new(),
                    },
                );
                CudaRpcResp::CtxCreated { ctx_id }
            }
            CudaRpcReq::CtxDestroy { ctx_id } => {
                let Some(entry) = self.contexts.remove(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let freed = Self::destroy_context_entry(lib, entry);
                self.allocated_bytes = self.allocated_bytes.saturating_sub(freed);
                CudaRpcResp::Ok
            }
            CudaRpcReq::CtxSynchronize { ctx_id } => {
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let rc = unsafe { (lib.cu_ctx_synchronize)() };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuCtxSynchronize failed: {rc}"))
                }
            }
            CudaRpcReq::MemAlloc { ctx_id, byte_size } => {
                if byte_size == 0 {
                    return cu_err(CUDA_ERROR_INVALID_VALUE, "MemAlloc byte_size must be > 0");
                }
                if self.allocated_bytes.saturating_add(byte_size) > self.vram_quota_bytes {
                    return cu_err(
                        CUDA_ERROR_OUT_OF_MEMORY,
                        format!(
                            "CUDA VRAM quota exceeded: requested {byte_size}, used {}/{}",
                            self.allocated_bytes, self.vram_quota_bytes
                        ),
                    );
                }
                let Some(entry) = self.contexts.get_mut(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let mut dptr: CuDevicePtr = 0;
                let rc = unsafe { (lib.cu_mem_alloc)(&mut dptr, byte_size as usize) };
                if rc != CUDA_SUCCESS {
                    return cu_err(rc, format!("cuMemAlloc_v2 failed: {rc}"));
                }
                entry.allocs.insert(dptr, byte_size);
                self.allocated_bytes = self.allocated_bytes.saturating_add(byte_size);
                CudaRpcResp::MemAllocated { device_ptr: dptr }
            }
            CudaRpcReq::MemFree { ctx_id, device_ptr } => {
                if device_ptr == 0 {
                    return CudaRpcResp::Ok;
                }
                let Some(entry) = self.contexts.get_mut(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let Some(size) = entry.allocs.remove(&device_ptr) else {
                    return cu_err(
                        CUDA_ERROR_INVALID_VALUE,
                        format!("unknown or unowned device_ptr: 0x{device_ptr:x}"),
                    );
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let rc = unsafe { (lib.cu_mem_free)(device_ptr) };
                self.allocated_bytes = self.allocated_bytes.saturating_sub(size);
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuMemFree_v2 failed: {rc}"))
                }
            }
            CudaRpcReq::MemcpyHtoD {
                ctx_id,
                dst_device,
                data,
            } => {
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                if !is_range_owned(&entry.allocs, dst_device, data.len() as u64) {
                    return cu_err(
                        CUDA_ERROR_INVALID_VALUE,
                        "MemcpyHtoD target range outside owned allocations",
                    );
                }
                if data.is_empty() {
                    return CudaRpcResp::Ok;
                }
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let rc = unsafe {
                    (lib.cu_memcpy_htod)(dst_device, data.as_ptr() as *const c_void, data.len())
                };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuMemcpyHtoD_v2 failed: {rc}"))
                }
            }
            CudaRpcReq::MemcpyDtoH {
                ctx_id,
                src_device,
                byte_count,
            } => {
                if byte_count > MAX_CUDA_READBACK_BYTES {
                    return cu_err(
                        CUDA_ERROR_OUT_OF_MEMORY,
                        format!("MemcpyDtoH byte_count {byte_count} exceeds max payload"),
                    );
                }
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                if !is_range_owned(&entry.allocs, src_device, byte_count) {
                    return cu_err(
                        CUDA_ERROR_INVALID_VALUE,
                        "MemcpyDtoH source range outside owned allocations",
                    );
                }
                if byte_count == 0 {
                    return CudaRpcResp::MemData { data: Vec::new() };
                }
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let mut data = vec![0u8; byte_count as usize];
                let rc = unsafe {
                    (lib.cu_memcpy_dtoh)(data.as_mut_ptr() as *mut c_void, src_device, data.len())
                };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::MemData { data }
                } else {
                    cu_err(rc, format!("cuMemcpyDtoH_v2 failed: {rc}"))
                }
            }
            CudaRpcReq::MemcpyDtoD {
                ctx_id,
                dst_device,
                src_device,
                byte_count,
            } => {
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                if !is_range_owned(&entry.allocs, dst_device, byte_count)
                    || !is_range_owned(&entry.allocs, src_device, byte_count)
                {
                    return cu_err(
                        CUDA_ERROR_INVALID_VALUE,
                        "MemcpyDtoD range outside owned allocations",
                    );
                }
                if byte_count == 0 {
                    return CudaRpcResp::Ok;
                }
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let rc =
                    unsafe { (lib.cu_memcpy_dtod)(dst_device, src_device, byte_count as usize) };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuMemcpyDtoD_v2 failed: {rc}"))
                }
            }
            CudaRpcReq::MemsetD8 {
                ctx_id,
                dst_device,
                value,
                count,
            } => {
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                if !is_range_owned(&entry.allocs, dst_device, count) {
                    return cu_err(
                        CUDA_ERROR_INVALID_VALUE,
                        "MemsetD8 range outside owned allocations",
                    );
                }
                if count == 0 {
                    return CudaRpcResp::Ok;
                }
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let rc = unsafe { (lib.cu_memset_d8)(dst_device, value, count as usize) };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuMemsetD8_v2 failed: {rc}"))
                }
            }
            CudaRpcReq::ModuleLoadData { ctx_id, mut image } => {
                if image.is_empty() {
                    return cu_err(CUDA_ERROR_INVALID_VALUE, "empty module image");
                }
                // PTX images must be NUL-terminated; appending 0 is harmless for ELF cubins/fatbins.
                if image.last() != Some(&0) {
                    image.push(0);
                }
                let Some(entry) = self.contexts.get_mut(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let mut module: CuModule = std::ptr::null_mut();
                let rc = unsafe {
                    (lib.cu_module_load_data)(&mut module, image.as_ptr() as *const c_void)
                };
                if rc != CUDA_SUCCESS {
                    return cu_err(rc, format!("cuModuleLoadData failed: {rc}"));
                }
                drop(_guard);
                let module_id = self.alloc_id();
                if let Some(entry) = self.contexts.get_mut(&ctx_id) {
                    entry.modules.insert(module_id, module);
                }
                CudaRpcResp::ModuleLoaded { module_id }
            }
            CudaRpcReq::ModuleUnload { ctx_id, module_id } => {
                let Some(entry) = self.contexts.get_mut(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let Some(module) = entry.modules.remove(&module_id) else {
                    return cu_err(CUDA_ERROR_INVALID_HANDLE, format!("unknown module_id: {module_id}"));
                };
                entry.functions.retain(|_, (mid, _)| *mid != module_id);
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let rc = unsafe { (lib.cu_module_unload)(module) };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuModuleUnload failed: {rc}"))
                }
            }
            CudaRpcReq::ModuleGetFunction {
                ctx_id,
                module_id,
                name,
            } => {
                let Ok(cname) = CString::new(name) else {
                    return cu_err(CUDA_ERROR_INVALID_VALUE, "function name contains interior NUL");
                };
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let Some(&module) = entry.modules.get(&module_id) else {
                    return cu_err(CUDA_ERROR_INVALID_HANDLE, format!("unknown module_id: {module_id}"));
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let mut func: CuFunction = std::ptr::null_mut();
                let rc = unsafe { (lib.cu_module_get_function)(&mut func, module, cname.as_ptr()) };
                drop(_guard);
                if rc != CUDA_SUCCESS {
                    return cu_err(rc, format!("cuModuleGetFunction failed: {rc}"));
                }
                let func_id = self.alloc_id();
                if let Some(entry) = self.contexts.get_mut(&ctx_id) {
                    entry.functions.insert(func_id, (module_id, func));
                }
                CudaRpcResp::FunctionLoaded { func_id }
            }
            CudaRpcReq::LaunchKernel {
                ctx_id,
                func_id,
                grid_dim,
                block_dim,
                shared_mem_bytes,
                stream_id,
                params,
            } => {
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let Some(&(_, func)) = entry.functions.get(&func_id) else {
                    return cu_err(CUDA_ERROR_INVALID_HANDLE, format!("unknown func_id: {func_id}"));
                };
                let stream = if stream_id == 0 {
                    std::ptr::null_mut()
                } else {
                    let Some(&s) = entry.streams.get(&stream_id) else {
                        return cu_err(
                            CUDA_ERROR_INVALID_HANDLE,
                            format!("unknown stream_id: {stream_id}"),
                        );
                    };
                    s
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let rc = match params {
                    CudaKernelParams::None => unsafe {
                        (lib.cu_launch_kernel)(
                            func,
                            grid_dim[0],
                            grid_dim[1],
                            grid_dim[2],
                            block_dim[0],
                            block_dim[1],
                            block_dim[2],
                            shared_mem_bytes,
                            stream,
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        )
                    },
                    CudaKernelParams::ExtraBuffer(mut buf) => {
                        let mut size: usize = buf.len();
                        let mut extra: [*mut c_void; 5] = [
                            CU_LAUNCH_PARAM_BUFFER_POINTER,
                            buf.as_mut_ptr() as *mut c_void,
                            CU_LAUNCH_PARAM_BUFFER_SIZE,
                            (&mut size as *mut usize) as *mut c_void,
                            CU_LAUNCH_PARAM_END,
                        ];
                        unsafe {
                            (lib.cu_launch_kernel)(
                                func,
                                grid_dim[0],
                                grid_dim[1],
                                grid_dim[2],
                                block_dim[0],
                                block_dim[1],
                                block_dim[2],
                                shared_mem_bytes,
                                stream,
                                std::ptr::null_mut(),
                                extra.as_mut_ptr(),
                            )
                        }
                    }
                    CudaKernelParams::Params(mut vecs) => {
                        let mut ptrs: Vec<*mut c_void> = vecs
                            .iter_mut()
                            .map(|v| v.as_mut_ptr() as *mut c_void)
                            .collect();
                        unsafe {
                            (lib.cu_launch_kernel)(
                                func,
                                grid_dim[0],
                                grid_dim[1],
                                grid_dim[2],
                                block_dim[0],
                                block_dim[1],
                                block_dim[2],
                                shared_mem_bytes,
                                stream,
                                ptrs.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        }
                    }
                };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuLaunchKernel failed: {rc}"))
                }
            }
            CudaRpcReq::StreamCreate { ctx_id, flags } => {
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let mut stream: CuStream = std::ptr::null_mut();
                let rc = unsafe { (lib.cu_stream_create)(&mut stream, flags) };
                drop(_guard);
                if rc != CUDA_SUCCESS {
                    return cu_err(rc, format!("cuStreamCreate failed: {rc}"));
                }
                let stream_id = self.alloc_id();
                if let Some(entry) = self.contexts.get_mut(&ctx_id) {
                    entry.streams.insert(stream_id, stream);
                }
                CudaRpcResp::StreamCreated { stream_id }
            }
            CudaRpcReq::StreamDestroy { ctx_id, stream_id } => {
                if stream_id == 0 {
                    return CudaRpcResp::Ok;
                }
                let Some(entry) = self.contexts.get_mut(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let Some(stream) = entry.streams.remove(&stream_id) else {
                    return cu_err(
                        CUDA_ERROR_INVALID_HANDLE,
                        format!("unknown stream_id: {stream_id}"),
                    );
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let rc = unsafe { (lib.cu_stream_destroy)(stream) };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuStreamDestroy_v2 failed: {rc}"))
                }
            }
            CudaRpcReq::StreamSynchronize { ctx_id, stream_id } => {
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let stream = if stream_id == 0 {
                    std::ptr::null_mut()
                } else {
                    let Some(&s) = entry.streams.get(&stream_id) else {
                        return cu_err(
                            CUDA_ERROR_INVALID_HANDLE,
                            format!("unknown stream_id: {stream_id}"),
                        );
                    };
                    s
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let rc = unsafe { (lib.cu_stream_synchronize)(stream) };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuStreamSynchronize failed: {rc}"))
                }
            }
            CudaRpcReq::EventCreate { ctx_id, flags } => {
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let mut event: CuEvent = std::ptr::null_mut();
                let rc = unsafe { (lib.cu_event_create)(&mut event, flags) };
                drop(_guard);
                if rc != CUDA_SUCCESS {
                    return cu_err(rc, format!("cuEventCreate failed: {rc}"));
                }
                let event_id = self.alloc_id();
                if let Some(entry) = self.contexts.get_mut(&ctx_id) {
                    entry.events.insert(event_id, event);
                }
                CudaRpcResp::EventCreated { event_id }
            }
            CudaRpcReq::EventDestroy { ctx_id, event_id } => {
                if event_id == 0 {
                    return CudaRpcResp::Ok;
                }
                let Some(entry) = self.contexts.get_mut(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let Some(event) = entry.events.remove(&event_id) else {
                    return cu_err(
                        CUDA_ERROR_INVALID_HANDLE,
                        format!("unknown event_id: {event_id}"),
                    );
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let rc = unsafe { (lib.cu_event_destroy)(event) };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuEventDestroy_v2 failed: {rc}"))
                }
            }
            CudaRpcReq::EventRecord {
                ctx_id,
                event_id,
                stream_id,
            } => {
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let Some(&event) = entry.events.get(&event_id) else {
                    return cu_err(
                        CUDA_ERROR_INVALID_HANDLE,
                        format!("unknown event_id: {event_id}"),
                    );
                };
                let stream = if stream_id == 0 {
                    std::ptr::null_mut()
                } else {
                    let Some(&s) = entry.streams.get(&stream_id) else {
                        return cu_err(
                            CUDA_ERROR_INVALID_HANDLE,
                            format!("unknown stream_id: {stream_id}"),
                        );
                    };
                    s
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let rc = unsafe { (lib.cu_event_record)(event, stream) };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuEventRecord failed: {rc}"))
                }
            }
            CudaRpcReq::EventSynchronize { ctx_id, event_id } => {
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let Some(&event) = entry.events.get(&event_id) else {
                    return cu_err(
                        CUDA_ERROR_INVALID_HANDLE,
                        format!("unknown event_id: {event_id}"),
                    );
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let rc = unsafe { (lib.cu_event_synchronize)(event) };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::Ok
                } else {
                    cu_err(rc, format!("cuEventSynchronize failed: {rc}"))
                }
            }
            CudaRpcReq::EventElapsedTime {
                ctx_id,
                start_event_id,
                end_event_id,
            } => {
                let Some(entry) = self.contexts.get(&ctx_id) else {
                    return cu_err(CUDA_ERROR_INVALID_CONTEXT, format!("unknown ctx_id: {ctx_id}"));
                };
                let Some(&start) = entry.events.get(&start_event_id) else {
                    return cu_err(
                        CUDA_ERROR_INVALID_HANDLE,
                        format!("unknown start_event_id: {start_event_id}"),
                    );
                };
                let Some(&end) = entry.events.get(&end_event_id) else {
                    return cu_err(
                        CUDA_ERROR_INVALID_HANDLE,
                        format!("unknown end_event_id: {end_event_id}"),
                    );
                };
                let _guard = match CtxGuard::push(lib, entry.ctx) {
                    Ok(g) => g,
                    Err(rc) => return cu_err(rc, format!("cuCtxPushCurrent failed: {rc}")),
                };
                let mut ms: f32 = 0.0;
                let rc = unsafe { (lib.cu_event_elapsed_time)(&mut ms, start, end) };
                if rc == CUDA_SUCCESS {
                    CudaRpcResp::EventElapsed { milliseconds: ms }
                } else {
                    cu_err(rc, format!("cuEventElapsedTime failed: {rc}"))
                }
            }
        }
    }
}

impl Drop for CudaSessionState {
    fn drop(&mut self) {
        self.destroy_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_dispatcher_range_ownership_checks() {
        let mut allocs = HashMap::new();
        allocs.insert(0x1000, 256);
        assert!(is_range_owned(&allocs, 0x1000, 256));
        assert!(is_range_owned(&allocs, 0x1010, 16));
        assert!(is_range_owned(&allocs, 0x1100, 0));
        assert!(!is_range_owned(&allocs, 0x1000, 257));
        assert!(!is_range_owned(&allocs, 0x0FFF, 2));
        assert!(!is_range_owned(&allocs, 0, 4));
        assert!(!is_range_owned(&allocs, u64::MAX, 4));
    }

    #[test]
    fn cuda_dispatcher_real_gpu_lifecycle_and_quota() {
        if !is_cuda_available() {
            eprintln!("skipping: libcuda.so.1 not available");
            return;
        }
        let mut session = CudaSessionState::new(64 * 1024 * 1024); // 64 MiB quota
        assert!(matches!(
            session.dispatch(CudaRpcReq::Init { flags: 0 }),
            CudaRpcResp::Ok
        ));

        let CudaRpcResp::DeviceCount { count } = session.dispatch(CudaRpcReq::DeviceGetCount) else {
            panic!("expected DeviceCount");
        };
        if count == 0 {
            eprintln!("skipping: 0 CUDA devices");
            return;
        }

        let CudaRpcResp::DeviceName { name } =
            session.dispatch(CudaRpcReq::DeviceGetName { ordinal: 0 })
        else {
            panic!("expected DeviceName");
        };
        assert!(!name.is_empty());

        let CudaRpcResp::DeviceTotalMem { bytes } =
            session.dispatch(CudaRpcReq::DeviceTotalMem { ordinal: 0 })
        else {
            panic!("expected DeviceTotalMem");
        };
        assert!(bytes > 0 && bytes <= 64 * 1024 * 1024);

        let CudaRpcResp::CtxCreated { ctx_id } = session.dispatch(CudaRpcReq::CtxCreate {
            flags: 0,
            ordinal: 0,
        }) else {
            panic!("expected CtxCreated");
        };

        let CudaRpcResp::MemAllocated { device_ptr } = session.dispatch(CudaRpcReq::MemAlloc {
            ctx_id,
            byte_size: 4096,
        }) else {
            panic!("expected MemAllocated");
        };
        assert_eq!(session.allocated_bytes(), 4096);

        // Quota exceeded.
        let oom = session.dispatch(CudaRpcReq::MemAlloc {
            ctx_id,
            byte_size: 128 * 1024 * 1024,
        });
        assert!(matches!(
            oom,
            CudaRpcResp::Error {
                cu_result: CUDA_ERROR_OUT_OF_MEMORY,
                ..
            }
        ));

        // HtoD -> DtoH roundtrip.
        let payload = b"InfiniGPU CUDA proxy roundtrip!";
        assert!(matches!(
            session.dispatch(CudaRpcReq::MemcpyHtoD {
                ctx_id,
                dst_device: device_ptr + 16,
                data: payload.to_vec(),
            }),
            CudaRpcResp::Ok
        ));
        let CudaRpcResp::MemData { data } = session.dispatch(CudaRpcReq::MemcpyDtoH {
            ctx_id,
            src_device: device_ptr + 16,
            byte_count: payload.len() as u64,
        }) else {
            panic!("expected MemData");
        };
        assert_eq!(data, payload);

        // Out-of-bounds copy rejected.
        let oob = session.dispatch(CudaRpcReq::MemcpyDtoH {
            ctx_id,
            src_device: device_ptr + 4090,
            byte_count: 16,
        });
        assert!(matches!(
            oob,
            CudaRpcResp::Error {
                cu_result: CUDA_ERROR_INVALID_VALUE,
                ..
            }
        ));

        // MemsetD8.
        assert!(matches!(
            session.dispatch(CudaRpcReq::MemsetD8 {
                ctx_id,
                dst_device: device_ptr,
                value: 0xAB,
                count: 8,
            }),
            CudaRpcResp::Ok
        ));
        let CudaRpcResp::MemData { data } = session.dispatch(CudaRpcReq::MemcpyDtoH {
            ctx_id,
            src_device: device_ptr,
            byte_count: 8,
        }) else {
            panic!("expected MemData after memset");
        };
        assert_eq!(data, vec![0xAB; 8]);

        // Stream & Event.
        let CudaRpcResp::StreamCreated { stream_id } = session.dispatch(CudaRpcReq::StreamCreate {
            ctx_id,
            flags: 0,
        }) else {
            panic!("expected StreamCreated");
        };
        let CudaRpcResp::EventCreated { event_id: ev1 } =
            session.dispatch(CudaRpcReq::EventCreate { ctx_id, flags: 0 })
        else {
            panic!("expected EventCreated");
        };
        assert!(matches!(
            session.dispatch(CudaRpcReq::EventRecord {
                ctx_id,
                event_id: ev1,
                stream_id,
            }),
            CudaRpcResp::Ok
        ));
        assert!(matches!(
            session.dispatch(CudaRpcReq::EventSynchronize {
                ctx_id,
                event_id: ev1,
            }),
            CudaRpcResp::Ok
        ));

        // Destroy context (reverse-order cleanup frees remaining stream/event/memory).
        assert!(matches!(
            session.dispatch(CudaRpcReq::CtxDestroy { ctx_id }),
            CudaRpcResp::Ok
        ));
        assert_eq!(session.allocated_bytes(), 0);
    }

    #[test]
    fn cuda_session_enforces_assigned_gpu_ordinal_isolation() {
        let mut session = CudaSessionState::new_for_gpu(0, 64 * 1024 * 1024);
        match session.dispatch(CudaRpcReq::Init { flags: 0 }) {
            CudaRpcResp::Ok => {}
            CudaRpcResp::Error { .. } => return, // no libcuda on this machine
            other => panic!("unexpected Init response: {other:?}"),
        }
        // Guest sees at most 1 virtual GPU (ordinal 0 mapped to assigned_gpu_index).
        if let CudaRpcResp::DeviceCount { count } = session.dispatch(CudaRpcReq::DeviceGetCount) {
            assert!(count <= 1, "isolated guest must see at most 1 GPU, saw {count}");
        }
        // Attempting to access ordinal 1 must always be rejected.
        assert!(matches!(
            session.dispatch(CudaRpcReq::DeviceGetName { ordinal: 1 }),
            CudaRpcResp::Error { .. }
        ));
        assert!(matches!(
            session.dispatch(CudaRpcReq::CtxCreate {
                ordinal: 1,
                flags: 0,
            }),
            CudaRpcResp::Error { .. }
        ));
    }
}
