//! Guest CUDA Driver API proxy (`libinfinigpu_cuda.so` / `libcuda.so.1`).
//!
//! Exports panic-guarded (`catch_unwind`) C ABI symbols for the core CUDA Driver API
//! and forwards calls to `infinigpu-host` over the compact binary `CudaRpcReq` /
//! `CudaRpcResp` protocol (`MsgType::CudaRpcReq = 0x36`, `MsgType::CudaRpcResp = 0x37`).
//!
//! # `cuLaunchKernel` `kernelParams` ABI Limitation
//!
//! The CUDA Driver API's `kernelParams` argument is a raw `void **` array with **no**
//! element count or per-parameter byte size (native `libcuda` inspects host-side
//! ELF/PTX metadata). Because this proxy does not hold compiled kernel metadata:
//!
//! - **Recommended:** pass a packed parameter buffer via `extra` using
//!   `CU_LAUNCH_PARAM_BUFFER_POINTER`, `CU_LAUNCH_PARAM_BUFFER_SIZE`, and
//!   `CU_LAUNCH_PARAM_END`. This supports arbitrary argument counts and sizes
//!   (including structs larger than 8 bytes).
//! - **Fallback (`kernelParams`):** the array must be **NULL-terminated** and each
//!   non-null entry is read as a fixed **8-byte** scalar or device-pointer value
//!   (up to [`MAX_KERNEL_PARAMS`] entries). Passing both `kernelParams` and `extra`,
//!   or exceeding [`MAX_KERNEL_PARAMS`], returns `CUDA_ERROR_INVALID_VALUE`.

#![allow(clippy::missing_safety_doc)]

pub mod rpc;

use infinigpu_proto::cuda_rpc::{CudaKernelParams, CudaRpcReq, CudaRpcResp, MAX_KERNEL_PARAMS};
use infinigpu_proto::MAX_PAYLOAD_LEN;
use rpc::RpcClient;
use std::cell::Cell;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};

// ---------------------------------------------------------------------------
// CUDA Driver API C types & constants
// ---------------------------------------------------------------------------

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
#[allow(non_camel_case_types)]
pub type CUjit_option = c_uint;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
pub const CUDA_ERROR_NOT_INITIALIZED: CUresult = 3;
pub const CUDA_ERROR_DEINITIALIZED: CUresult = 4;
pub const CUDA_ERROR_NO_DEVICE: CUresult = 100;
pub const CUDA_ERROR_INVALID_DEVICE: CUresult = 101;
pub const CUDA_ERROR_INVALID_IMAGE: CUresult = 200;
pub const CUDA_ERROR_INVALID_CONTEXT: CUresult = 201;
pub const CUDA_ERROR_INVALID_PTX: CUresult = 218;
pub const CUDA_ERROR_INVALID_HANDLE: CUresult = 400;
pub const CUDA_ERROR_NOT_FOUND: CUresult = 500;
pub const CUDA_ERROR_NOT_READY: CUresult = 600;
pub const CUDA_ERROR_LAUNCH_FAILED: CUresult = 719;
pub const CUDA_ERROR_NOT_SUPPORTED: CUresult = 801;
pub const CUDA_ERROR_UNKNOWN: CUresult = 999;

pub const CU_LAUNCH_PARAM_END: *mut c_void = ptr::null_mut();
pub const CU_LAUNCH_PARAM_BUFFER_POINTER: *mut c_void = ptr::without_provenance_mut(1);
pub const CU_LAUNCH_PARAM_BUFFER_SIZE: *mut c_void = ptr::without_provenance_mut(2);

const CU_GET_PROC_ADDRESS_SUCCESS: c_int = 0;
const CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND: c_int = 1;

/// Maximum bytes copied per `MemcpyHtoD` / `MemcpyDtoH` RPC (leaves headroom under 64 MiB frame cap).
const MAX_COPY_CHUNK: usize = 32 * 1024 * 1024;
/// Maximum size of a serialized `cuModuleLoadData` image.
const MAX_MODULE_IMAGE_LEN: usize = MAX_PAYLOAD_LEN - 4096;
/// Maximum size of a packed `CU_LAUNCH_PARAM_BUFFER_POINTER` payload (matches CUDA constant param bank).
const MAX_EXTRA_PARAM_BYTES: usize = 64 * 1024;
/// Maximum tag-value pairs scanned in `extra` before rejecting as malformed.
const MAX_EXTRA_PAIRS: usize = 64;
/// Fixed byte size read per entry when `kernelParams` is used.
const KERNEL_PARAM_SLOT_BYTES: usize = 8;

static INITIALIZED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static CURRENT_CTX: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn ffi_guard<F: FnOnce() -> CUresult>(f: F) -> CUresult {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(CUDA_ERROR_UNKNOWN)
}

#[inline]
fn id_to_ptr(id: u64) -> *mut c_void {
    (id as usize) as *mut c_void
}

#[inline]
fn ptr_to_id(p: *mut c_void) -> u64 {
    (p as usize) as u64
}

fn require_initialized() -> Result<(), CUresult> {
    if INITIALIZED.load(Ordering::Acquire) {
        Ok(())
    } else {
        Err(CUDA_ERROR_NOT_INITIALIZED)
    }
}

fn current_ctx_id() -> Result<u64, CUresult> {
    require_initialized()?;
    let id = CURRENT_CTX.with(Cell::get);
    if id == 0 {
        Err(CUDA_ERROR_INVALID_CONTEXT)
    } else {
        Ok(id)
    }
}

fn rpc_call(req: &CudaRpcReq) -> Result<CudaRpcResp, CUresult> {
    match RpcClient::global().call(req) {
        Ok(CudaRpcResp::Error { cu_result, .. }) => Err(cu_result),
        Ok(resp) => Ok(resp),
        Err(rpc::RpcError::Io(_)) => Err(CUDA_ERROR_NO_DEVICE),
        Err(_) => Err(CUDA_ERROR_UNKNOWN),
    }
}

fn expect_ok(resp: CudaRpcResp) -> CUresult {
    match resp {
        CudaRpcResp::Ok => CUDA_SUCCESS,
        CudaRpcResp::Error { cu_result, .. } => cu_result,
        _ => CUDA_ERROR_UNKNOWN,
    }
}

/// Resets proxy initialization flag and calling thread's current context (for tests).
#[cfg(test)]
fn reset_proxy_state() {
    INITIALIZED.store(false, Ordering::Release);
    CURRENT_CTX.with(|c| c.set(0));
}

// ---------------------------------------------------------------------------
// Module image & launch param helpers
// ---------------------------------------------------------------------------

/// Computes the byte length of a `cuModuleLoadData` image (ELF/CUBIN, CUDA fatbin,
/// or NUL-terminated PTX string) and copies it into an owned buffer.
///
/// # Safety
/// `image` must point to a valid ELF64 CUBIN, CUDA fatbin (`0xba55ed50`), or
/// NUL-terminated PTX string readable for its entire length.
pub(crate) unsafe fn read_module_image(image: *const c_void) -> Result<Vec<u8>, CUresult> {
    if image.is_null() {
        return Err(CUDA_ERROR_INVALID_VALUE);
    }
    let base = image.cast::<u8>();

    // Inspect the first 4 bytes to distinguish binary containers from PTX text.
    // Note: even a 1-char NUL-terminated PTX string has at least 2 bytes, so read byte 0 first.
    let b0 = *base;
    if b0 == 0 {
        return Err(CUDA_ERROR_INVALID_IMAGE);
    }

    // 1. ELF64 / CUBIN: starts with "\x7fELF"
    if b0 == 0x7f
        && *base.add(1) == b'E'
        && *base.add(2) == b'L'
        && *base.add(3) == b'F'
    {
        // ELF64 header is 64 bytes.
        let hdr = std::slice::from_raw_parts(base, 64);
        let ei_class = hdr[4];
        if ei_class != 2 {
            // Only ELF64 is supported for CUBINs.
            return Err(CUDA_ERROR_INVALID_IMAGE);
        }
        let e_phoff = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
        let e_shoff = u64::from_le_bytes(hdr[40..48].try_into().unwrap());
        let e_phentsize = u16::from_le_bytes(hdr[54..56].try_into().unwrap()) as u64;
        let e_phnum = u16::from_le_bytes(hdr[56..58].try_into().unwrap()) as u64;
        let e_shentsize = u16::from_le_bytes(hdr[58..60].try_into().unwrap()) as u64;
        let e_shnum = u16::from_le_bytes(hdr[60..62].try_into().unwrap()) as u64;

        let ph_end = e_phoff
            .checked_add(e_phentsize.checked_mul(e_phnum).ok_or(CUDA_ERROR_INVALID_IMAGE)?)
            .ok_or(CUDA_ERROR_INVALID_IMAGE)?;
        let sh_end = e_shoff
            .checked_add(e_shentsize.checked_mul(e_shnum).ok_or(CUDA_ERROR_INVALID_IMAGE)?)
            .ok_or(CUDA_ERROR_INVALID_IMAGE)?;
        let mut total = 64u64.max(ph_end).max(sh_end);

        // Also inspect section headers (if within cap) to cover trailing section bodies.
        if e_shoff > 0 && e_shentsize >= 64 && sh_end <= MAX_MODULE_IMAGE_LEN as u64 {
            for i in 0..e_shnum {
                let off = (e_shoff + i * e_shentsize) as usize;
                let sh = std::slice::from_raw_parts(base.add(off), 64);
                let sh_type = u32::from_le_bytes(sh[4..8].try_into().unwrap());
                if sh_type == 8 {
                    // SHT_NOBITS occupies no file space.
                    continue;
                }
                let s_off = u64::from_le_bytes(sh[24..32].try_into().unwrap());
                let s_sz = u64::from_le_bytes(sh[32..40].try_into().unwrap());
                if let Some(end) = s_off.checked_add(s_sz) {
                    total = total.max(end);
                }
            }
        }

        let total_usize = usize::try_from(total)
            .ok()
            .filter(|&n| n <= MAX_MODULE_IMAGE_LEN)
            .ok_or(CUDA_ERROR_INVALID_IMAGE)?;
        return Ok(std::slice::from_raw_parts(base, total_usize).to_vec());
    }

    // 2. CUDA fatbin (`fatBinaryHeader`): magic 0xba55ed50 (LE: 50 ed 55 ba)
    if b0 == 0x50
        && *base.add(1) == 0xed
        && *base.add(2) == 0x55
        && *base.add(3) == 0xba
    {
        let hdr = std::slice::from_raw_parts(base, 16);
        let header_size = u16::from_le_bytes(hdr[6..8].try_into().unwrap()) as u64;
        let fat_size = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let total = header_size
            .checked_add(fat_size)
            .ok_or(CUDA_ERROR_INVALID_IMAGE)?;
        if header_size < 16 {
            return Err(CUDA_ERROR_INVALID_IMAGE);
        }
        let total_usize = usize::try_from(total)
            .ok()
            .filter(|&n| n <= MAX_MODULE_IMAGE_LEN)
            .ok_or(CUDA_ERROR_INVALID_IMAGE)?;
        return Ok(std::slice::from_raw_parts(base, total_usize).to_vec());
    }

    // 3. NUL-terminated PTX source string (bounded scan).
    let mut len = 1usize;
    while len < MAX_MODULE_IMAGE_LEN {
        if *base.add(len) == 0 {
            // Include trailing NUL so host libcuda sees a terminated PTX string.
            return Ok(std::slice::from_raw_parts(base, len + 1).to_vec());
        }
        len += 1;
    }
    Err(CUDA_ERROR_INVALID_IMAGE)
}

/// Serializes `cuLaunchKernel`'s `kernelParams` or `extra` argument into [`CudaKernelParams`].
///
/// # Safety
/// - If `extra` is non-null, it must be terminated by `CU_LAUNCH_PARAM_END`, with
///   `CU_LAUNCH_PARAM_BUFFER_POINTER` pointing to at least `*size` readable bytes.
/// - If `kernel_params` is non-null, it must be a NULL-terminated array of pointers,
///   each pointing to at least 8 readable bytes (see crate-level ABI limitation note).
pub(crate) unsafe fn serialize_launch_params(
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> Result<CudaKernelParams, CUresult> {
    if !kernel_params.is_null() && !extra.is_null() {
        return Err(CUDA_ERROR_INVALID_VALUE);
    }

    if !extra.is_null() {
        let mut buf_ptr: Option<*const u8> = None;
        let mut buf_size: Option<usize> = None;
        let mut idx = 0usize;
        let mut pairs = 0usize;

        loop {
            let tag = *extra.add(idx);
            if tag == CU_LAUNCH_PARAM_END {
                break;
            }
            if pairs >= MAX_EXTRA_PAIRS {
                return Err(CUDA_ERROR_INVALID_VALUE);
            }
            let val = *extra.add(idx + 1);
            if tag == CU_LAUNCH_PARAM_BUFFER_POINTER {
                if val.is_null() {
                    return Err(CUDA_ERROR_INVALID_VALUE);
                }
                buf_ptr = Some(val.cast::<u8>());
            } else if tag == CU_LAUNCH_PARAM_BUFFER_SIZE {
                if val.is_null() {
                    return Err(CUDA_ERROR_INVALID_VALUE);
                }
                buf_size = Some(ptr::read_unaligned(val.cast::<usize>()));
            } else {
                return Err(CUDA_ERROR_INVALID_VALUE);
            }
            idx += 2;
            pairs += 1;
        }

        return match (buf_ptr, buf_size) {
            (None, None) => Ok(CudaKernelParams::None),
            (Some(p), Some(sz)) => {
                if sz > MAX_EXTRA_PARAM_BYTES {
                    return Err(CUDA_ERROR_INVALID_VALUE);
                }
                if sz == 0 {
                    Ok(CudaKernelParams::ExtraBuffer(Vec::new()))
                } else {
                    Ok(CudaKernelParams::ExtraBuffer(
                        std::slice::from_raw_parts(p, sz).to_vec(),
                    ))
                }
            }
            _ => Err(CUDA_ERROR_INVALID_VALUE),
        };
    }

    if !kernel_params.is_null() {
        let mut params = Vec::new();
        loop {
            let entry = *kernel_params.add(params.len());
            if entry.is_null() {
                break;
            }
            if params.len() >= MAX_KERNEL_PARAMS {
                return Err(CUDA_ERROR_INVALID_VALUE);
            }
            let slot = ptr::read_unaligned(entry.cast::<[u8; KERNEL_PARAM_SLOT_BYTES]>());
            params.push(slot.to_vec());
        }
        return if params.is_empty() {
            Ok(CudaKernelParams::None)
        } else {
            Ok(CudaKernelParams::Params(params))
        };
    }

    Ok(CudaKernelParams::None)
}

// ---------------------------------------------------------------------------
// Initialization, Version & Error Handling
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn cuInit(flags: c_uint) -> CUresult {
    ffi_guard(|| {
        if flags != 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match rpc_call(&CudaRpcReq::Init { flags }) {
            Ok(resp) => {
                let rc = expect_ok(resp);
                if rc == CUDA_SUCCESS {
                    INITIALIZED.store(true, Ordering::Release);
                }
                rc
            }
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuDriverGetVersion(driver_version: *mut c_int) -> CUresult {
    ffi_guard(|| {
        if driver_version.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match rpc_call(&CudaRpcReq::DriverGetVersion) {
            Ok(CudaRpcResp::DriverVersion { version }) => {
                *driver_version = version;
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

fn error_name_cstr(error: CUresult) -> Option<&'static CStr> {
    Some(match error {
        CUDA_SUCCESS => c"CUDA_SUCCESS",
        CUDA_ERROR_INVALID_VALUE => c"CUDA_ERROR_INVALID_VALUE",
        CUDA_ERROR_OUT_OF_MEMORY => c"CUDA_ERROR_OUT_OF_MEMORY",
        CUDA_ERROR_NOT_INITIALIZED => c"CUDA_ERROR_NOT_INITIALIZED",
        CUDA_ERROR_DEINITIALIZED => c"CUDA_ERROR_DEINITIALIZED",
        CUDA_ERROR_NO_DEVICE => c"CUDA_ERROR_NO_DEVICE",
        CUDA_ERROR_INVALID_DEVICE => c"CUDA_ERROR_INVALID_DEVICE",
        CUDA_ERROR_INVALID_IMAGE => c"CUDA_ERROR_INVALID_IMAGE",
        CUDA_ERROR_INVALID_CONTEXT => c"CUDA_ERROR_INVALID_CONTEXT",
        CUDA_ERROR_INVALID_PTX => c"CUDA_ERROR_INVALID_PTX",
        CUDA_ERROR_INVALID_HANDLE => c"CUDA_ERROR_INVALID_HANDLE",
        CUDA_ERROR_NOT_FOUND => c"CUDA_ERROR_NOT_FOUND",
        CUDA_ERROR_NOT_READY => c"CUDA_ERROR_NOT_READY",
        CUDA_ERROR_LAUNCH_FAILED => c"CUDA_ERROR_LAUNCH_FAILED",
        CUDA_ERROR_NOT_SUPPORTED => c"CUDA_ERROR_NOT_SUPPORTED",
        CUDA_ERROR_UNKNOWN => c"CUDA_ERROR_UNKNOWN",
        _ => return None,
    })
}

fn error_string_cstr(error: CUresult) -> Option<&'static CStr> {
    Some(match error {
        CUDA_SUCCESS => c"no error",
        CUDA_ERROR_INVALID_VALUE => c"invalid argument",
        CUDA_ERROR_OUT_OF_MEMORY => c"out of memory",
        CUDA_ERROR_NOT_INITIALIZED => c"initialization error",
        CUDA_ERROR_DEINITIALIZED => c"driver shutting down",
        CUDA_ERROR_NO_DEVICE => c"no CUDA-capable device is detected",
        CUDA_ERROR_INVALID_DEVICE => c"invalid device ordinal",
        CUDA_ERROR_INVALID_IMAGE => c"device kernel image is invalid",
        CUDA_ERROR_INVALID_CONTEXT => c"invalid device context",
        CUDA_ERROR_INVALID_PTX => c"a PTX JIT compilation failed",
        CUDA_ERROR_INVALID_HANDLE => c"invalid resource handle",
        CUDA_ERROR_NOT_FOUND => c"named symbol not found",
        CUDA_ERROR_NOT_READY => c"device not ready",
        CUDA_ERROR_LAUNCH_FAILED => c"unspecified launch failure",
        CUDA_ERROR_NOT_SUPPORTED => c"operation not supported",
        CUDA_ERROR_UNKNOWN => c"unknown error",
        _ => return None,
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuGetErrorName(error: CUresult, p_str: *mut *const c_char) -> CUresult {
    ffi_guard(|| {
        if p_str.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match error_name_cstr(error) {
            Some(s) => {
                *p_str = s.as_ptr();
                CUDA_SUCCESS
            }
            None => {
                *p_str = ptr::null();
                CUDA_ERROR_INVALID_VALUE
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuGetErrorString(error: CUresult, p_str: *mut *const c_char) -> CUresult {
    ffi_guard(|| {
        if p_str.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match error_string_cstr(error) {
            Some(s) => {
                *p_str = s.as_ptr();
                CUDA_SUCCESS
            }
            None => {
                *p_str = ptr::null();
                CUDA_ERROR_INVALID_VALUE
            }
        }
    })
}

// ---------------------------------------------------------------------------
// Device Management
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetCount(count: *mut c_int) -> CUresult {
    ffi_guard(|| {
        if count.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if let Err(e) = require_initialized() {
            return e;
        }
        match rpc_call(&CudaRpcReq::DeviceGetCount) {
            Ok(CudaRpcResp::DeviceCount { count: n }) => {
                *count = n;
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult {
    ffi_guard(|| {
        if device.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if let Err(e) = require_initialized() {
            return e;
        }
        if ordinal < 0 {
            return CUDA_ERROR_INVALID_DEVICE;
        }
        match rpc_call(&CudaRpcReq::DeviceGetCount) {
            Ok(CudaRpcResp::DeviceCount { count }) => {
                if ordinal >= count {
                    return CUDA_ERROR_INVALID_DEVICE;
                }
                *device = ordinal;
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetName(
    name: *mut c_char,
    len: c_int,
    dev: CUdevice,
) -> CUresult {
    ffi_guard(|| {
        if name.is_null() || len <= 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if let Err(e) = require_initialized() {
            return e;
        }
        match rpc_call(&CudaRpcReq::DeviceGetName { ordinal: dev }) {
            Ok(CudaRpcResp::DeviceName { name: dev_name }) => {
                let bytes = dev_name.as_bytes();
                let max_copy = (len as usize).saturating_sub(1);
                let n = bytes.len().min(max_copy);
                if n > 0 {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), name.cast::<u8>(), n);
                }
                *name.add(n) = 0;
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult {
    ffi_guard(|| {
        if bytes.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if let Err(e) = require_initialized() {
            return e;
        }
        match rpc_call(&CudaRpcReq::DeviceTotalMem { ordinal: dev }) {
            Ok(CudaRpcResp::DeviceTotalMem { bytes: total }) => {
                *bytes = total as usize;
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetAttribute(
    pi: *mut c_int,
    attrib: c_int,
    dev: CUdevice,
) -> CUresult {
    ffi_guard(|| {
        if pi.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if let Err(e) = require_initialized() {
            return e;
        }
        match rpc_call(&CudaRpcReq::DeviceGetAttribute {
            ordinal: dev,
            attrib,
        }) {
            Ok(CudaRpcResp::DeviceAttribute { value }) => {
                *pi = value;
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

// ---------------------------------------------------------------------------
// Context Management
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn cuCtxCreate_v2(
    pctx: *mut CUcontext,
    flags: c_uint,
    dev: CUdevice,
) -> CUresult {
    ffi_guard(|| {
        if pctx.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if let Err(e) = require_initialized() {
            return e;
        }
        match rpc_call(&CudaRpcReq::CtxCreate {
            flags,
            ordinal: dev,
        }) {
            Ok(CudaRpcResp::CtxCreated { ctx_id }) => {
                *pctx = id_to_ptr(ctx_id);
                CURRENT_CTX.with(|c| c.set(ctx_id));
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult {
    ffi_guard(|| {
        if ctx.is_null() {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        if let Err(e) = require_initialized() {
            return e;
        }
        let ctx_id = ptr_to_id(ctx);
        match rpc_call(&CudaRpcReq::CtxDestroy { ctx_id }) {
            Ok(resp) => {
                let rc = expect_ok(resp);
                if rc == CUDA_SUCCESS {
                    CURRENT_CTX.with(|c| {
                        if c.get() == ctx_id {
                            c.set(0);
                        }
                    });
                }
                rc
            }
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult {
    ffi_guard(|| {
        if let Err(e) = require_initialized() {
            return e;
        }
        CURRENT_CTX.with(|c| c.set(ptr_to_id(ctx)));
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuCtxGetCurrent(pctx: *mut CUcontext) -> CUresult {
    ffi_guard(|| {
        if pctx.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if let Err(e) = require_initialized() {
            return e;
        }
        let ctx_id = CURRENT_CTX.with(Cell::get);
        *pctx = id_to_ptr(ctx_id);
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub extern "C" fn cuCtxSynchronize() -> CUresult {
    ffi_guard(|| {
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::CtxSynchronize { ctx_id }) {
            Ok(resp) => expect_ok(resp),
            Err(e) => e,
        }
    })
}

// ---------------------------------------------------------------------------
// Memory Management
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, byte_size: usize) -> CUresult {
    ffi_guard(|| {
        if dptr.is_null() || byte_size == 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::MemAlloc {
            ctx_id,
            byte_size: byte_size as u64,
        }) {
            Ok(CudaRpcResp::MemAllocated { device_ptr }) => {
                *dptr = device_ptr;
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub extern "C" fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult {
    ffi_guard(|| {
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        if dptr == 0 {
            return CUDA_SUCCESS;
        }
        match rpc_call(&CudaRpcReq::MemFree {
            ctx_id,
            device_ptr: dptr,
        }) {
            Ok(resp) => expect_ok(resp),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyHtoD_v2(
    dst_device: CUdeviceptr,
    src_host: *const c_void,
    byte_count: usize,
) -> CUresult {
    ffi_guard(|| {
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        if byte_count == 0 {
            return CUDA_SUCCESS;
        }
        if src_host.is_null() || dst_device == 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let src = std::slice::from_raw_parts(src_host.cast::<u8>(), byte_count);
        let mut offset = 0usize;
        while offset < byte_count {
            let chunk_len = (byte_count - offset).min(MAX_COPY_CHUNK);
            let dst_off = match dst_device.checked_add(offset as u64) {
                Some(v) => v,
                None => return CUDA_ERROR_INVALID_VALUE,
            };
            match rpc_call(&CudaRpcReq::MemcpyHtoD {
                ctx_id,
                dst_device: dst_off,
                data: src[offset..offset + chunk_len].to_vec(),
            }) {
                Ok(resp) => {
                    let rc = expect_ok(resp);
                    if rc != CUDA_SUCCESS {
                        return rc;
                    }
                }
                Err(e) => return e,
            }
            offset += chunk_len;
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoH_v2(
    dst_host: *mut c_void,
    src_device: CUdeviceptr,
    byte_count: usize,
) -> CUresult {
    ffi_guard(|| {
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        if byte_count == 0 {
            return CUDA_SUCCESS;
        }
        if dst_host.is_null() || src_device == 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let dst = dst_host.cast::<u8>();
        let mut offset = 0usize;
        while offset < byte_count {
            let chunk_len = (byte_count - offset).min(MAX_COPY_CHUNK);
            let src_off = match src_device.checked_add(offset as u64) {
                Some(v) => v,
                None => return CUDA_ERROR_INVALID_VALUE,
            };
            match rpc_call(&CudaRpcReq::MemcpyDtoH {
                ctx_id,
                src_device: src_off,
                byte_count: chunk_len as u64,
            }) {
                Ok(CudaRpcResp::MemData { data }) => {
                    if data.len() != chunk_len {
                        return CUDA_ERROR_UNKNOWN;
                    }
                    ptr::copy_nonoverlapping(data.as_ptr(), dst.add(offset), chunk_len);
                }
                Ok(other) => return expect_ok(other),
                Err(e) => return e,
            }
            offset += chunk_len;
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyDtoD_v2(
    dst_device: CUdeviceptr,
    src_device: CUdeviceptr,
    byte_count: usize,
) -> CUresult {
    ffi_guard(|| {
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        if byte_count == 0 {
            return CUDA_SUCCESS;
        }
        if dst_device == 0 || src_device == 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match rpc_call(&CudaRpcReq::MemcpyDtoD {
            ctx_id,
            dst_device,
            src_device,
            byte_count: byte_count as u64,
        }) {
            Ok(resp) => expect_ok(resp),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub extern "C" fn cuMemsetD8_v2(dst_device: CUdeviceptr, uc: u8, n: usize) -> CUresult {
    ffi_guard(|| {
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        if n == 0 {
            return CUDA_SUCCESS;
        }
        if dst_device == 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match rpc_call(&CudaRpcReq::MemsetD8 {
            ctx_id,
            dst_device,
            value: uc,
            count: n as u64,
        }) {
            Ok(resp) => expect_ok(resp),
            Err(e) => e,
        }
    })
}

// ---------------------------------------------------------------------------
// Module Management
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult {
    ffi_guard(|| {
        if module.is_null() || image.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        let bytes = match read_module_image(image) {
            Ok(b) => b,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::ModuleLoadData {
            ctx_id,
            image: bytes,
        }) {
            Ok(CudaRpcResp::ModuleLoaded { module_id }) => {
                *module = id_to_ptr(module_id);
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuModuleLoadDataEx(
    module: *mut CUmodule,
    image: *const c_void,
    num_options: c_uint,
    options: *mut CUjit_option,
    _option_values: *mut *mut c_void,
) -> CUresult {
    ffi_guard(|| {
        if num_options > 0 && options.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        cuModuleLoadData(module, image)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuModuleUnload(hmod: CUmodule) -> CUresult {
    ffi_guard(|| {
        if hmod.is_null() {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::ModuleUnload {
            ctx_id,
            module_id: ptr_to_id(hmod),
        }) {
            Ok(resp) => expect_ok(resp),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuModuleGetFunction(
    hfunc: *mut CUfunction,
    hmod: CUmodule,
    name: *const c_char,
) -> CUresult {
    ffi_guard(|| {
        if hfunc.is_null() || name.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if hmod.is_null() {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        let fn_name = match CStr::from_ptr(name).to_str() {
            Ok(s) if !s.is_empty() => s.to_string(),
            _ => return CUDA_ERROR_INVALID_VALUE,
        };
        match rpc_call(&CudaRpcReq::ModuleGetFunction {
            ctx_id,
            module_id: ptr_to_id(hmod),
            name: fn_name,
        }) {
            Ok(CudaRpcResp::FunctionLoaded { func_id }) => {
                *hfunc = id_to_ptr(func_id);
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

// ---------------------------------------------------------------------------
// Execution Control
// ---------------------------------------------------------------------------

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cuLaunchKernel(
    f: CUfunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    h_stream: CUstream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CUresult {
    ffi_guard(|| {
        if f.is_null() {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        if grid_dim_x == 0
            || grid_dim_y == 0
            || grid_dim_z == 0
            || block_dim_x == 0
            || block_dim_y == 0
            || block_dim_z == 0
        {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        let params = match serialize_launch_params(kernel_params, extra) {
            Ok(p) => p,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::LaunchKernel {
            ctx_id,
            func_id: ptr_to_id(f),
            grid_dim: [grid_dim_x, grid_dim_y, grid_dim_z],
            block_dim: [block_dim_x, block_dim_y, block_dim_z],
            shared_mem_bytes,
            stream_id: ptr_to_id(h_stream),
            params,
        }) {
            Ok(resp) => expect_ok(resp),
            Err(e) => e,
        }
    })
}

// ---------------------------------------------------------------------------
// Stream Management
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn cuStreamCreate(ph_stream: *mut CUstream, flags: c_uint) -> CUresult {
    ffi_guard(|| {
        if ph_stream.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::StreamCreate { ctx_id, flags }) {
            Ok(CudaRpcResp::StreamCreated { stream_id }) => {
                *ph_stream = id_to_ptr(stream_id);
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuStreamDestroy_v2(h_stream: CUstream) -> CUresult {
    ffi_guard(|| {
        if h_stream.is_null() {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::StreamDestroy {
            ctx_id,
            stream_id: ptr_to_id(h_stream),
        }) {
            Ok(resp) => expect_ok(resp),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuStreamSynchronize(h_stream: CUstream) -> CUresult {
    ffi_guard(|| {
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::StreamSynchronize {
            ctx_id,
            stream_id: ptr_to_id(h_stream),
        }) {
            Ok(resp) => expect_ok(resp),
            Err(e) => e,
        }
    })
}

// ---------------------------------------------------------------------------
// Event Management
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn cuEventCreate(ph_event: *mut CUevent, flags: c_uint) -> CUresult {
    ffi_guard(|| {
        if ph_event.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::EventCreate { ctx_id, flags }) {
            Ok(CudaRpcResp::EventCreated { event_id }) => {
                *ph_event = id_to_ptr(event_id);
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuEventDestroy_v2(h_event: CUevent) -> CUresult {
    ffi_guard(|| {
        if h_event.is_null() {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::EventDestroy {
            ctx_id,
            event_id: ptr_to_id(h_event),
        }) {
            Ok(resp) => expect_ok(resp),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuEventRecord(h_event: CUevent, h_stream: CUstream) -> CUresult {
    ffi_guard(|| {
        if h_event.is_null() {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::EventRecord {
            ctx_id,
            event_id: ptr_to_id(h_event),
            stream_id: ptr_to_id(h_stream),
        }) {
            Ok(resp) => expect_ok(resp),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuEventSynchronize(h_event: CUevent) -> CUresult {
    ffi_guard(|| {
        if h_event.is_null() {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::EventSynchronize {
            ctx_id,
            event_id: ptr_to_id(h_event),
        }) {
            Ok(resp) => expect_ok(resp),
            Err(e) => e,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuEventElapsedTime(
    p_milliseconds: *mut f32,
    h_start: CUevent,
    h_end: CUevent,
) -> CUresult {
    ffi_guard(|| {
        if p_milliseconds.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if h_start.is_null() || h_end.is_null() {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        let ctx_id = match current_ctx_id() {
            Ok(id) => id,
            Err(e) => return e,
        };
        match rpc_call(&CudaRpcReq::EventElapsedTime {
            ctx_id,
            start_event_id: ptr_to_id(h_start),
            end_event_id: ptr_to_id(h_end),
        }) {
            Ok(CudaRpcResp::EventElapsed { milliseconds }) => {
                *p_milliseconds = milliseconds;
                CUDA_SUCCESS
            }
            Ok(other) => expect_ok(other),
            Err(e) => e,
        }
    })
}

// ---------------------------------------------------------------------------
// Driver Entry Point Access
// ---------------------------------------------------------------------------

fn lookup_proc(name: &str) -> Option<*mut c_void> {
    let ptr: *const c_void = match name {
        "cuInit" => cuInit as *const c_void,
        "cuDriverGetVersion" => cuDriverGetVersion as *const c_void,
        "cuGetErrorName" => cuGetErrorName as *const c_void,
        "cuGetErrorString" => cuGetErrorString as *const c_void,
        "cuDeviceGetCount" => cuDeviceGetCount as *const c_void,
        "cuDeviceGet" => cuDeviceGet as *const c_void,
        "cuDeviceGetName" => cuDeviceGetName as *const c_void,
        "cuDeviceTotalMem" | "cuDeviceTotalMem_v2" => cuDeviceTotalMem_v2 as *const c_void,
        "cuDeviceGetAttribute" => cuDeviceGetAttribute as *const c_void,
        "cuCtxCreate" | "cuCtxCreate_v2" => cuCtxCreate_v2 as *const c_void,
        "cuCtxDestroy" | "cuCtxDestroy_v2" => cuCtxDestroy_v2 as *const c_void,
        "cuCtxSetCurrent" => cuCtxSetCurrent as *const c_void,
        "cuCtxGetCurrent" => cuCtxGetCurrent as *const c_void,
        "cuCtxSynchronize" => cuCtxSynchronize as *const c_void,
        "cuMemAlloc" | "cuMemAlloc_v2" => cuMemAlloc_v2 as *const c_void,
        "cuMemFree" | "cuMemFree_v2" => cuMemFree_v2 as *const c_void,
        "cuMemcpyHtoD" | "cuMemcpyHtoD_v2" => cuMemcpyHtoD_v2 as *const c_void,
        "cuMemcpyDtoH" | "cuMemcpyDtoH_v2" => cuMemcpyDtoH_v2 as *const c_void,
        "cuMemcpyDtoD" | "cuMemcpyDtoD_v2" => cuMemcpyDtoD_v2 as *const c_void,
        "cuMemsetD8" | "cuMemsetD8_v2" => cuMemsetD8_v2 as *const c_void,
        "cuModuleLoadData" => cuModuleLoadData as *const c_void,
        "cuModuleLoadDataEx" => cuModuleLoadDataEx as *const c_void,
        "cuModuleUnload" => cuModuleUnload as *const c_void,
        "cuModuleGetFunction" => cuModuleGetFunction as *const c_void,
        "cuLaunchKernel" => cuLaunchKernel as *const c_void,
        "cuStreamCreate" => cuStreamCreate as *const c_void,
        "cuStreamDestroy" | "cuStreamDestroy_v2" => cuStreamDestroy_v2 as *const c_void,
        "cuStreamSynchronize" => cuStreamSynchronize as *const c_void,
        "cuEventCreate" => cuEventCreate as *const c_void,
        "cuEventDestroy" | "cuEventDestroy_v2" => cuEventDestroy_v2 as *const c_void,
        "cuEventRecord" => cuEventRecord as *const c_void,
        "cuEventSynchronize" => cuEventSynchronize as *const c_void,
        "cuEventElapsedTime" => cuEventElapsedTime as *const c_void,
        "cuGetProcAddress" => cuGetProcAddress as *const c_void,
        "cuGetProcAddress_v2" => cuGetProcAddress_v2 as *const c_void,
        _ => return None,
    };
    Some(ptr as *mut c_void)
}

#[no_mangle]
pub unsafe extern "C" fn cuGetProcAddress(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    cuda_version: c_int,
    flags: u64,
) -> CUresult {
    cuGetProcAddress_v2(symbol, pfn, cuda_version, flags, ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn cuGetProcAddress_v2(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    _cuda_version: c_int,
    _flags: u64,
    symbol_status: *mut c_int,
) -> CUresult {
    ffi_guard(|| {
        if symbol.is_null() || pfn.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let Ok(name) = CStr::from_ptr(symbol).to_str() else {
            *pfn = ptr::null_mut();
            if !symbol_status.is_null() {
                *symbol_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
            }
            return CUDA_ERROR_INVALID_VALUE;
        };
        match lookup_proc(name) {
            Some(addr) => {
                *pfn = addr;
                if !symbol_status.is_null() {
                    *symbol_status = CU_GET_PROC_ADDRESS_SUCCESS;
                }
                CUDA_SUCCESS
            }
            None => {
                *pfn = ptr::null_mut();
                if !symbol_status.is_null() {
                    *symbol_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
                }
                CUDA_ERROR_NOT_FOUND
            }
        }
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use infinigpu_proto::{AuthAck, AuthHello, ClientKind, Frame, MsgType, VideoCodec};
    use rpc::{parse_vsock_addr, Endpoint, RpcConfig};
    use std::collections::HashMap;
    use std::net::TcpListener;
    use std::sync::Mutex;
    use std::thread;

    /// Serializes tests that touch `RpcClient::global()` / `INITIALIZED`.
    static GLOBAL_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn config_parsing_tcp_uri_and_vsock() {
        assert_eq!(parse_vsock_addr("2:9447"), Some((2, 9447)));
        assert_eq!(parse_vsock_addr(" 2 : 9447 "), Some((2, 9447)));
        assert_eq!(parse_vsock_addr("bad"), None);
        assert_eq!(parse_vsock_addr("2:notaport"), None);

        let cfg = RpcConfig::parse_tcp("10.0.0.5:9445", Some("tok"), Some("vm-7"));
        assert_eq!(cfg.endpoint, Endpoint::Tcp("10.0.0.5:9445".into()));
        assert_eq!(cfg.ticket, "tok");
        assert_eq!(cfg.vm_id, "vm-7");

        let cfg_uri = RpcConfig::parse_tcp(
            "infinibay://connect?host=192.168.1.10&port=9443&vm=vm-9&ticket=abc123",
            None,
            None,
        );
        assert_eq!(cfg_uri.endpoint, Endpoint::Tcp("192.168.1.10:9443".into()));
        assert_eq!(cfg_uri.ticket, "abc123");
        assert_eq!(cfg_uri.vm_id, "vm-9");

        let cfg_v6 = RpcConfig::parse_tcp("[::1]", None, None);
        assert_eq!(cfg_v6.endpoint, Endpoint::Tcp("[::1]:9443".into()));
    }

    #[test]
    fn launch_params_serialization() {
        unsafe {
            // Both null -> None
            assert_eq!(
                serialize_launch_params(ptr::null_mut(), ptr::null_mut()),
                Ok(CudaKernelParams::None)
            );

            // Both non-null -> INVALID_VALUE
            let mut dummy: *mut c_void = ptr::null_mut();
            assert_eq!(
                serialize_launch_params(&mut dummy, &mut dummy),
                Err(CUDA_ERROR_INVALID_VALUE)
            );

            // Extra buffer valid
            let mut payload = [0x11u8, 0x22, 0x33, 0x44, 0x55];
            let mut sz: usize = payload.len();
            let mut extra = [
                CU_LAUNCH_PARAM_BUFFER_POINTER,
                payload.as_mut_ptr().cast::<c_void>(),
                CU_LAUNCH_PARAM_BUFFER_SIZE,
                (&mut sz as *mut usize).cast::<c_void>(),
                CU_LAUNCH_PARAM_END,
            ];
            assert_eq!(
                serialize_launch_params(ptr::null_mut(), extra.as_mut_ptr()),
                Ok(CudaKernelParams::ExtraBuffer(payload.to_vec()))
            );

            // Extra buffer missing size -> INVALID_VALUE
            let mut extra_missing = [
                CU_LAUNCH_PARAM_BUFFER_POINTER,
                payload.as_mut_ptr().cast::<c_void>(),
                CU_LAUNCH_PARAM_END,
            ];
            assert_eq!(
                serialize_launch_params(ptr::null_mut(), extra_missing.as_mut_ptr()),
                Err(CUDA_ERROR_INVALID_VALUE)
            );

            // Extra buffer null pointer value -> INVALID_VALUE
            let mut extra_null_val = [
                CU_LAUNCH_PARAM_BUFFER_POINTER,
                ptr::null_mut(),
                CU_LAUNCH_PARAM_BUFFER_SIZE,
                (&mut sz as *mut usize).cast::<c_void>(),
                CU_LAUNCH_PARAM_END,
            ];
            assert_eq!(
                serialize_launch_params(ptr::null_mut(), extra_null_val.as_mut_ptr()),
                Err(CUDA_ERROR_INVALID_VALUE)
            );

            // kernelParams valid (NULL-terminated, 8-byte slots)
            let mut a: u64 = 0xdead_beef_cafe_babe;
            let mut b: u64 = 42;
            let mut kparams = [
                (&mut a as *mut u64).cast::<c_void>(),
                (&mut b as *mut u64).cast::<c_void>(),
                ptr::null_mut(),
            ];
            assert_eq!(
                serialize_launch_params(kparams.as_mut_ptr(), ptr::null_mut()),
                Ok(CudaKernelParams::Params(vec![
                    a.to_le_bytes().to_vec(),
                    b.to_le_bytes().to_vec(),
                ]))
            );

            // kernelParams empty (just NULL) -> None
            let mut empty_kparams = [ptr::null_mut()];
            assert_eq!(
                serialize_launch_params(empty_kparams.as_mut_ptr(), ptr::null_mut()),
                Ok(CudaKernelParams::None)
            );
        }
    }

    #[test]
    fn module_image_detection() {
        unsafe {
            assert_eq!(read_module_image(ptr::null()), Err(CUDA_ERROR_INVALID_VALUE));

            // PTX string
            let ptx = c".version 7.0\n.target sm_80\n";
            let read_ptx = read_module_image(ptx.as_ptr().cast()).unwrap();
            assert_eq!(read_ptx, ptx.to_bytes_with_nul());

            // Fatbin header (16-byte header + 4-byte body)
            let mut fatbin = vec![0u8; 20];
            fatbin[0..4].copy_from_slice(&0xba55_ed50u32.to_le_bytes());
            fatbin[4..6].copy_from_slice(&1u16.to_le_bytes());
            fatbin[6..8].copy_from_slice(&16u16.to_le_bytes());
            fatbin[8..16].copy_from_slice(&4u64.to_le_bytes());
            fatbin[16..20].copy_from_slice(&[1, 2, 3, 4]);
            assert_eq!(read_module_image(fatbin.as_ptr().cast()).unwrap(), fatbin);

            // Minimal ELF64 header (64 bytes, no sections)
            let mut elf = vec![0u8; 64];
            elf[0..4].copy_from_slice(b"\x7fELF");
            elf[4] = 2; // ELFCLASS64
            assert_eq!(read_module_image(elf.as_ptr().cast()).unwrap(), elf);
        }
    }

    #[test]
    fn error_strings_and_proc_address() {
        unsafe {
            let mut s: *const c_char = ptr::null();
            assert_eq!(cuGetErrorName(CUDA_SUCCESS, &mut s), CUDA_SUCCESS);
            assert_eq!(CStr::from_ptr(s), c"CUDA_SUCCESS");
            assert_eq!(cuGetErrorString(CUDA_ERROR_NOT_FOUND, &mut s), CUDA_SUCCESS);
            assert_eq!(CStr::from_ptr(s), c"named symbol not found");
            assert_eq!(cuGetErrorName(123456, &mut s), CUDA_ERROR_INVALID_VALUE);
            assert!(s.is_null());

            let mut pfn: *mut c_void = ptr::null_mut();
            let mut status: c_int = -1;
            assert_eq!(
                cuGetProcAddress_v2(c"cuMemAlloc".as_ptr(), &mut pfn, 12000, 0, &mut status),
                CUDA_SUCCESS
            );
            assert_eq!(pfn, cuMemAlloc_v2 as *mut c_void);
            assert_eq!(status, CU_GET_PROC_ADDRESS_SUCCESS);

            assert_eq!(
                cuGetProcAddress_v2(
                    c"cuGraphInstantiateWithParams".as_ptr(),
                    &mut pfn,
                    12000,
                    0,
                    &mut status
                ),
                CUDA_ERROR_NOT_FOUND
            );
            assert!(pfn.is_null());
            assert_eq!(status, CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND);
        }
    }

    #[test]
    fn mock_host_full_roundtrip() {
        let _guard = GLOBAL_TEST_LOCK.lock().unwrap();
        reset_proxy_state();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();

            // Auth handshake
            let hello_frame = Frame::read_from(&mut stream).unwrap();
            assert_eq!(hello_frame.msg_type, MsgType::AuthHello);
            let hello: AuthHello = serde_json::from_slice(&hello_frame.payload).unwrap();
            assert_eq!(hello.client_kind, ClientKind::GuestIcd);
            assert_eq!(hello.ticket, "test-ticket");

            let ack = AuthAck {
                ok: true,
                session_id: "sess-1".into(),
                gpu_index: 0,
                gpu_name: "Mock RTX A5000".into(),
                render_node: "/dev/dri/renderD128".into(),
                vram_quota_mb: 8192,
                vram_min_mb: 1024,
                vram_max_mb: 8192,
                vram_current_mb: 1024,
                codec: VideoCodec::H264,
                width: 1920,
                height: 1080,
                fps: 60,
                error: None,
                session_token: None,
            };
            Frame::json(MsgType::AuthAck, hello_frame.seq, &ack)
                .unwrap()
                .write_to(&mut stream)
                .unwrap();

            let mut mem: HashMap<u64, Vec<u8>> = HashMap::new();
            let mut next_ptr: u64 = 0x1000_0000;

            while let Ok(frame) = Frame::read_from(&mut stream) {
                let req = CudaRpcReq::decode_frame(&frame).unwrap();
                let resp = match req {
                    CudaRpcReq::Init { flags: 0 } => CudaRpcResp::Ok,
                    CudaRpcReq::DeviceGetCount => CudaRpcResp::DeviceCount { count: 2 },
                    CudaRpcReq::DeviceGetName { ordinal: 0 } => CudaRpcResp::DeviceName {
                        name: "Mock RTX A5000".into(),
                    },
                    CudaRpcReq::CtxCreate { ordinal: 0, .. } => {
                        CudaRpcResp::CtxCreated { ctx_id: 77 }
                    }
                    CudaRpcReq::MemAlloc {
                        ctx_id: 77,
                        byte_size,
                    } => {
                        let p = next_ptr;
                        next_ptr += (byte_size + 255) & !255;
                        mem.insert(p, vec![0u8; byte_size as usize]);
                        CudaRpcResp::MemAllocated { device_ptr: p }
                    }
                    CudaRpcReq::MemcpyHtoD {
                        ctx_id: 77,
                        dst_device,
                        data,
                    } => {
                        let buf = mem.get_mut(&dst_device).unwrap();
                        buf[..data.len()].copy_from_slice(&data);
                        CudaRpcResp::Ok
                    }
                    CudaRpcReq::MemcpyDtoH {
                        ctx_id: 77,
                        src_device,
                        byte_count,
                    } => {
                        let buf = mem.get(&src_device).unwrap();
                        CudaRpcResp::MemData {
                            data: buf[..byte_count as usize].to_vec(),
                        }
                    }
                    CudaRpcReq::MemFree {
                        ctx_id: 77,
                        device_ptr,
                    } => {
                        mem.remove(&device_ptr);
                        CudaRpcResp::Ok
                    }
                    CudaRpcReq::CtxDestroy { ctx_id: 77 } => CudaRpcResp::Ok,
                    other => CudaRpcResp::Error {
                        cu_result: CUDA_ERROR_NOT_SUPPORTED,
                        message: format!("unexpected: {other:?}"),
                    },
                };
                resp.encode_frame(frame.seq)
                    .unwrap()
                    .write_to(&mut stream)
                    .unwrap();
            }
        });

        RpcClient::global().reconfigure(RpcConfig {
            endpoint: Endpoint::Tcp(addr.to_string()),
            ticket: "test-ticket".into(),
            vm_id: "vm-test".into(),
            vram_min_mb: None,
            vram_max_mb: None,
        });

        unsafe {
            // Before cuInit, cuDeviceGetCount must fail with NOT_INITIALIZED.
            let mut count = -1;
            assert_eq!(cuDeviceGetCount(&mut count), CUDA_ERROR_NOT_INITIALIZED);

            // cuInit rejects non-zero flags.
            assert_eq!(cuInit(1), CUDA_ERROR_INVALID_VALUE);
            assert_eq!(cuInit(0), CUDA_SUCCESS);

            // Device enumeration
            assert_eq!(cuDeviceGetCount(&mut count), CUDA_SUCCESS);
            assert_eq!(count, 2);

            let mut dev: CUdevice = -1;
            assert_eq!(cuDeviceGet(&mut dev, 0), CUDA_SUCCESS);
            assert_eq!(dev, 0);
            assert_eq!(cuDeviceGet(&mut dev, 2), CUDA_ERROR_INVALID_DEVICE);

            let mut name_buf = [0 as c_char; 64];
            assert_eq!(cuDeviceGetName(name_buf.as_mut_ptr(), 64, dev), CUDA_SUCCESS);
            assert_eq!(CStr::from_ptr(name_buf.as_ptr()), c"Mock RTX A5000");

            // Context create / current
            let mut ctx: CUcontext = ptr::null_mut();
            assert_eq!(cuCtxCreate_v2(&mut ctx, 0, dev), CUDA_SUCCESS);
            assert!(!ctx.is_null());

            let mut cur: CUcontext = ptr::null_mut();
            assert_eq!(cuCtxGetCurrent(&mut cur), CUDA_SUCCESS);
            assert_eq!(cur, ctx);

            // Alloc -> HtoD -> DtoH -> Free
            let mut dptr: CUdeviceptr = 0;
            assert_eq!(cuMemAlloc_v2(&mut dptr, 16), CUDA_SUCCESS);
            assert_ne!(dptr, 0);

            let src: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
            assert_eq!(cuMemcpyHtoD_v2(dptr, src.as_ptr().cast(), src.len()), CUDA_SUCCESS);

            let mut dst = [0u8; 16];
            assert_eq!(cuMemcpyDtoH_v2(dst.as_mut_ptr().cast(), dptr, dst.len()), CUDA_SUCCESS);
            assert_eq!(dst, src);

            assert_eq!(cuMemFree_v2(dptr), CUDA_SUCCESS);

            // Destroy context clears current context
            assert_eq!(cuCtxDestroy_v2(ctx), CUDA_SUCCESS);
            assert_eq!(cuCtxGetCurrent(&mut cur), CUDA_SUCCESS);
            assert!(cur.is_null());
        }

        RpcClient::global().reset_to_env();
        reset_proxy_state();
        server.join().unwrap();
    }
}
