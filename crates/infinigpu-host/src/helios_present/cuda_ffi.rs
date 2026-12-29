//! Raw `libcuda.so.1` C ABI structs, constants, layout assertions, and dynamic loader
//! for HPRS zero-copy external memory, timeline semaphores, textures, and PTX kernels.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::mem::{offset_of, size_of};
use std::sync::OnceLock;

pub const CUDA_SUCCESS: c_int = 0;
pub const CUDA_ERROR_NOT_READY: c_int = 600;
pub const CUDA_ERROR_ILLEGAL_ADDRESS: c_int = 700;
pub const CUDA_ERROR_LAUNCH_TIMEOUT: c_int = 702;
pub const CUDA_ERROR_CONTEXT_IS_DESTROYED: c_int = 709;
pub const CUDA_ERROR_ILLEGAL_INSTRUCTION: c_int = 715;
pub const CUDA_ERROR_MISALIGNED_ADDRESS: c_int = 716;
pub const CUDA_ERROR_LAUNCH_FAILED: c_int = 719;

/// Returns `true` when `rc` indicates a sticky fatal CUDA context/MMU fault that permanently
/// poisons the owning `CUcontext`.
#[inline]
pub const fn is_cuda_ctx_fatal_error(rc: CuResult) -> bool {
    matches!(
        rc,
        CUDA_ERROR_ILLEGAL_ADDRESS
            | CUDA_ERROR_LAUNCH_TIMEOUT
            | CUDA_ERROR_CONTEXT_IS_DESTROYED
            | CUDA_ERROR_ILLEGAL_INSTRUCTION
            | CUDA_ERROR_MISALIGNED_ADDRESS
            | CUDA_ERROR_LAUNCH_FAILED
    )
}
pub const CU_CTX_SCHED_BLOCKING_SYNC: c_uint = 0x04;
pub const CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: c_uint = 1;
pub const CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD: c_uint = 9;
pub const CUDA_EXTERNAL_MEMORY_DEDICATED: c_uint = 0x1;

// CUarray_format values (cuda.h)
pub const CU_AD_FORMAT_UNSIGNED_INT8: c_uint = 0x01;
pub const CU_AD_FORMAT_UNSIGNED_INT32: c_uint = 0x03;
pub const CU_AD_FORMAT_HALF: c_uint = 0x10;

pub const CUDA_ARRAY3D_COLOR_ATTACHMENT: c_uint = 0x20;
pub const CU_MEMORYTYPE_HOST: c_uint = 0x01;
pub const CU_MEMORYTYPE_DEVICE: c_uint = 0x02;
pub const CU_MEMORYTYPE_ARRAY: c_uint = 0x03;

// Texture object constants (cuda.h)
pub const CU_RESOURCE_TYPE_ARRAY: c_uint = 0x00;
pub const CU_TR_ADDRESS_MODE_CLAMP: c_uint = 1;
pub const CU_TR_FILTER_MODE_POINT: c_uint = 0;
pub const CU_TR_FILTER_MODE_LINEAR: c_uint = 1;
pub const CU_TRSF_READ_AS_INTEGER: c_uint = 0x01;
pub const CU_TRSF_NORMALIZED_COORDINATES: c_uint = 0x02;

// Event flags (cuda.h)
pub const CU_EVENT_BLOCKING_SYNC: c_uint = 0x01;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuExternalMemory = *mut c_void;
pub type CuExternalSemaphore = *mut c_void;
pub type CuMipmappedArray = *mut c_void;
pub type CuArray = *mut c_void;
pub type CuTexObject = u64;
pub type CuDevicePtr = u64;

/// Vulkan swapchain pixel format mapped to CUDA array/texture descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaImageFormat {
    /// `VK_FORMAT_B8G8R8A8_UNORM` / `B8G8R8A8_SRGB` (4×u8 BGRA)
    Bgra8,
    /// `VK_FORMAT_R8G8R8A8_UNORM` / `R8G8R8A8_SRGB` (4×u8 RGBA)
    Rgba8,
    /// `VK_FORMAT_A2B10G10R10_UNORM_PACK32` (packed 10:10:10:2 RGB10A2)
    Rgb10A2,
    /// `VK_FORMAT_R16G16B16A16_SFLOAT` (4×f16 HDR linear)
    Rgba16F,
}

impl CudaImageFormat {
    /// Maps a Vulkan `VkFormat` raw integer to its CUDA array format (returns `None` if unsupported).
    pub fn from_vk_format(vk_format: i32) -> Option<Self> {
        match vk_format {
            // B8G8R8A8_UNORM (44) .. B8G8R8A8_SRGB (50)
            44..=50 => Some(Self::Bgra8),
            // R8G8R8A8_UNORM (37) .. R8G8R8A8_SRGB (43)
            37..=43 => Some(Self::Rgba8),
            // A2B10G10R10_UNORM_PACK32 (64)
            64 => Some(Self::Rgb10A2),
            // R16G16B16A16_SFLOAT (97)
            97 => Some(Self::Rgba16F),
            _ => None,
        }
    }

    /// Returns `(cu_array_format, num_channels)` for `CUDA_ARRAY3D_DESCRIPTOR`.
    pub const fn cuda_array_spec(self) -> (c_uint, c_uint) {
        match self {
            Self::Bgra8 | Self::Rgba8 => (CU_AD_FORMAT_UNSIGNED_INT8, 4),
            Self::Rgb10A2 => (CU_AD_FORMAT_UNSIGNED_INT32, 1),
            Self::Rgba16F => (CU_AD_FORMAT_HALF, 4),
        }
    }

    /// Returns `true` if NVENC can consume this `CUarray` directly at 1:1 resolution via
    /// `NV_ENC_INPUT_RESOURCE_TYPE_CUDAARRAY` + hardware RGB->NV12 CSC (`ARGB`/`ABGR`).
    pub const fn supports_direct_nvenc_cuda_array(self) -> bool {
        matches!(self, Self::Bgra8 | Self::Rgba8)
    }

    /// PTX conversion mode selector matching `ptx_convert.rs`.
    pub const fn ptx_mode(self) -> u32 {
        match self {
            Self::Bgra8 => 0,
            Self::Rgba8 => 1,
            Self::Rgba16F => 2,
            Self::Rgb10A2 => 3,
        }
    }

    /// Bytes per pixel for host-readback / stride calculations.
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Bgra8 | Self::Rgba8 | Self::Rgb10A2 => 4,
            Self::Rgba16F => 8,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union ExternalHandleUnion {
    pub fd: c_int,
    pub win32: [*mut c_void; 2],
}

#[repr(C)]
pub struct CudaExternalMemoryHandleDesc {
    pub handle_type: c_uint,
    pub handle: ExternalHandleUnion,
    pub size: u64,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

#[repr(C)]
pub struct CudaArray3dDescriptor {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub format: c_uint,
    pub num_channels: c_uint,
    pub flags: c_uint,
}

#[repr(C)]
pub struct CudaExternalMemoryMipmappedArrayDesc {
    pub offset: u64,
    pub array_desc: CudaArray3dDescriptor,
    pub num_levels: c_uint,
    pub reserved: [c_uint; 16],
}

#[repr(C)]
pub struct CudaExternalSemaphoreHandleDesc {
    pub handle_type: c_uint,
    pub handle: ExternalHandleUnion,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

#[repr(C)]
pub struct CudaExternalSemaphoreSignalParamsInner {
    pub fence_value: u64,
    pub nv_sci_sync: u64,
    pub keyed_mutex_key: u64,
    pub reserved: [c_uint; 12],
}

#[repr(C)]
pub struct CudaExternalSemaphoreSignalParams {
    pub params: CudaExternalSemaphoreSignalParamsInner,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

#[repr(C)]
pub struct CudaExternalSemaphoreWaitParamsInner {
    pub fence_value: u64,
    pub nv_sci_sync: u64,
    pub keyed_mutex_key: u64,
    pub keyed_mutex_timeout_ms: c_uint,
    pub _pad_keyed_mutex: c_uint,
    pub reserved: [c_uint; 10],
}

#[repr(C)]
pub struct CudaExternalSemaphoreWaitParams {
    pub params: CudaExternalSemaphoreWaitParamsInner,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

#[repr(C)]
pub struct CudaMemcpy2d {
    pub src_x_in_bytes: usize,
    pub src_y: usize,
    pub src_memory_type: c_uint,
    pub src_host: *const c_void,
    pub src_device: CuDevicePtr,
    pub src_array: CuArray,
    pub src_pitch: usize,
    pub dst_x_in_bytes: usize,
    pub dst_y: usize,
    pub dst_memory_type: c_uint,
    pub dst_host: *mut c_void,
    pub dst_device: CuDevicePtr,
    pub dst_array: CuArray,
    pub dst_pitch: usize,
    pub width_in_bytes: usize,
    pub height: usize,
}

/// `CUDA_RESOURCE_DESC` (144 B on x86_64) for `cuTexObjectCreate`.
#[repr(C)]
pub struct CudaResourceDesc {
    pub res_type: c_uint,
    pub _pad0: c_uint,
    pub array: CuArray,
    pub _union_pad: [u64; 15],
    pub flags: c_uint,
    pub _pad1: c_uint,
}

/// `CUDA_TEXTURE_DESC` (104 B) for `cuTexObjectCreate`.
#[repr(C)]
pub struct CudaTextureDesc {
    pub address_mode: [c_uint; 3],
    pub filter_mode: c_uint,
    pub flags: c_uint,
    pub max_anisotropy: c_uint,
    pub mipmap_filter_mode: c_uint,
    pub mipmap_level_bias: f32,
    pub min_mipmap_level_clamp: f32,
    pub max_mipmap_level_clamp: f32,
    pub border_color: [f32; 4],
    pub reserved: [c_int; 12],
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<CudaExternalMemoryHandleDesc>() == 104);
    assert!(offset_of!(CudaExternalMemoryHandleDesc, handle) == 8);
    assert!(offset_of!(CudaExternalMemoryHandleDesc, size) == 24);
    assert!(offset_of!(CudaExternalMemoryHandleDesc, flags) == 32);

    assert!(size_of::<CudaExternalMemoryMipmappedArrayDesc>() == 120);
    assert!(offset_of!(CudaExternalMemoryMipmappedArrayDesc, array_desc) == 8);
    assert!(offset_of!(CudaExternalMemoryMipmappedArrayDesc, num_levels) == 48);
    assert!(offset_of!(CudaExternalMemoryMipmappedArrayDesc, reserved) == 52);

    assert!(size_of::<CudaExternalSemaphoreHandleDesc>() == 96);
    assert!(offset_of!(CudaExternalSemaphoreHandleDesc, handle) == 8);
    assert!(offset_of!(CudaExternalSemaphoreHandleDesc, flags) == 24);
    assert!(offset_of!(CudaExternalSemaphoreHandleDesc, reserved) == 28);

    assert!(size_of::<CudaExternalSemaphoreSignalParams>() == 144);
    assert!(offset_of!(CudaExternalSemaphoreSignalParams, flags) == 72);
    assert!(offset_of!(CudaExternalSemaphoreSignalParams, reserved) == 76);

    assert!(size_of::<CudaExternalSemaphoreWaitParams>() == 144);
    assert!(offset_of!(CudaExternalSemaphoreWaitParams, flags) == 72);
    assert!(offset_of!(CudaExternalSemaphoreWaitParams, reserved) == 76);

    assert!(size_of::<CudaMemcpy2d>() == 128);
    assert!(offset_of!(CudaMemcpy2d, src_array) == 40);
    assert!(offset_of!(CudaMemcpy2d, dst_host) == 80);
    assert!(offset_of!(CudaMemcpy2d, width_in_bytes) == 112);
    assert!(offset_of!(CudaMemcpy2d, height) == 120);

    assert!(size_of::<CudaResourceDesc>() == 144);
    assert!(offset_of!(CudaResourceDesc, array) == 8);
    assert!(offset_of!(CudaResourceDesc, flags) == 136);

    assert!(size_of::<CudaTextureDesc>() == 104);
    assert!(offset_of!(CudaTextureDesc, filter_mode) == 12);
    assert!(offset_of!(CudaTextureDesc, flags) == 16);
    assert!(offset_of!(CudaTextureDesc, border_color) == 40);
    assert!(offset_of!(CudaTextureDesc, reserved) == 56);
};

pub struct CudaExtLib {
    _handle: *mut c_void,
    pub cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
    pub cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    pub cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    pub cu_device_get_uuid: Option<unsafe extern "C" fn(*mut [u8; 16], CuDevice) -> CuResult>,
    pub cu_device_get_by_pci_bus_id:
        Option<unsafe extern "C" fn(*mut CuDevice, *const c_char) -> CuResult>,
    pub cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    pub cu_device_primary_ctx_release: unsafe extern "C" fn(CuDevice) -> CuResult,
    pub cu_ctx_create: Option<unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult>,
    pub cu_ctx_destroy: Option<unsafe extern "C" fn(CuContext) -> CuResult>,
    pub cu_ctx_push_current: unsafe extern "C" fn(CuContext) -> CuResult,
    pub cu_ctx_pop_current: unsafe extern "C" fn(*mut CuContext) -> CuResult,
    pub cu_stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    pub cu_stream_destroy: unsafe extern "C" fn(CuStream) -> CuResult,
    pub cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    pub cu_event_create: Option<unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult>,
    pub cu_event_destroy: Option<unsafe extern "C" fn(CuEvent) -> CuResult>,
    pub cu_event_record: Option<unsafe extern "C" fn(CuEvent, CuStream) -> CuResult>,
    pub cu_event_query: Option<unsafe extern "C" fn(CuEvent) -> CuResult>,
    pub cu_event_synchronize: Option<unsafe extern "C" fn(CuEvent) -> CuResult>,
    pub cu_mem_alloc_pitch:
        unsafe extern "C" fn(*mut CuDevicePtr, *mut usize, usize, usize, c_uint) -> CuResult,
    pub cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    pub cu_array_3d_create:
        unsafe extern "C" fn(*mut CuArray, *const CudaArray3dDescriptor) -> CuResult,
    pub cu_array_destroy: unsafe extern "C" fn(CuArray) -> CuResult,
    pub cu_tex_object_create: unsafe extern "C" fn(
        *mut CuTexObject,
        *const CudaResourceDesc,
        *const CudaTextureDesc,
        *const c_void,
    ) -> CuResult,
    pub cu_tex_object_destroy: unsafe extern "C" fn(CuTexObject) -> CuResult,
    pub cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    pub cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    pub cu_module_get_function:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    pub cu_launch_kernel: unsafe extern "C" fn(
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
    pub cu_import_external_memory: unsafe extern "C" fn(
        *mut CuExternalMemory,
        *const CudaExternalMemoryHandleDesc,
    ) -> CuResult,
    pub cu_destroy_external_memory: unsafe extern "C" fn(CuExternalMemory) -> CuResult,
    pub cu_external_memory_get_mapped_mipmapped_array: unsafe extern "C" fn(
        *mut CuMipmappedArray,
        CuExternalMemory,
        *const CudaExternalMemoryMipmappedArrayDesc,
    ) -> CuResult,
    pub cu_mipmapped_array_get_level:
        unsafe extern "C" fn(*mut CuArray, CuMipmappedArray, c_uint) -> CuResult,
    pub cu_mipmapped_array_destroy: unsafe extern "C" fn(CuMipmappedArray) -> CuResult,
    pub cu_import_external_semaphore: unsafe extern "C" fn(
        *mut CuExternalSemaphore,
        *const CudaExternalSemaphoreHandleDesc,
    ) -> CuResult,
    pub cu_destroy_external_semaphore: unsafe extern "C" fn(CuExternalSemaphore) -> CuResult,
    pub cu_wait_external_semaphores_async: unsafe extern "C" fn(
        *const CuExternalSemaphore,
        *const CudaExternalSemaphoreWaitParams,
        c_uint,
        CuStream,
    ) -> CuResult,
    pub cu_signal_external_semaphores_async: unsafe extern "C" fn(
        *const CuExternalSemaphore,
        *const CudaExternalSemaphoreSignalParams,
        c_uint,
        CuStream,
    ) -> CuResult,
    pub cu_memcpy_2d_async: unsafe extern "C" fn(*const CudaMemcpy2d, CuStream) -> CuResult,
}

unsafe impl Send for CudaExtLib {}
unsafe impl Sync for CudaExtLib {}

unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
    let ptr = libc::dlsym(handle, name.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&ptr))
    }
}

pub fn load() -> Option<&'static CudaExtLib> {
    static LIB: OnceLock<Option<CudaExtLib>> = OnceLock::new();
    LIB.get_or_init(|| unsafe {
        let handle = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
        if handle.is_null() {
            return None;
        }
        let try_load = || -> Option<CudaExtLib> {
            Some(CudaExtLib {
                _handle: handle,
                cu_init: load_sym(handle, c"cuInit")?,
                cu_device_get_count: load_sym(handle, c"cuDeviceGetCount")?,
                cu_device_get: load_sym(handle, c"cuDeviceGet")?,
                cu_device_get_uuid: load_sym(handle, c"cuDeviceGetUuid_v2")
                    .or_else(|| load_sym(handle, c"cuDeviceGetUuid")),
                cu_device_get_by_pci_bus_id: load_sym(handle, c"cuDeviceGetByPCIBusId"),
                cu_device_primary_ctx_retain: load_sym(handle, c"cuDevicePrimaryCtxRetain")?,
                cu_device_primary_ctx_release: load_sym(handle, c"cuDevicePrimaryCtxRelease_v2")
                    .or_else(|| load_sym(handle, c"cuDevicePrimaryCtxRelease"))?,
                cu_ctx_create: load_sym(handle, c"cuCtxCreate_v2")
                    .or_else(|| load_sym(handle, c"cuCtxCreate")),
                cu_ctx_destroy: load_sym(handle, c"cuCtxDestroy_v2")
                    .or_else(|| load_sym(handle, c"cuCtxDestroy")),
                cu_ctx_push_current: load_sym(handle, c"cuCtxPushCurrent_v2")?,
                cu_ctx_pop_current: load_sym(handle, c"cuCtxPopCurrent_v2")?,
                cu_stream_create: load_sym(handle, c"cuStreamCreate")?,
                cu_stream_destroy: load_sym(handle, c"cuStreamDestroy_v2")?,
                cu_stream_synchronize: load_sym(handle, c"cuStreamSynchronize")?,
                cu_event_create: load_sym(handle, c"cuEventCreate"),
                cu_event_destroy: load_sym(handle, c"cuEventDestroy_v2")
                    .or_else(|| load_sym(handle, c"cuEventDestroy")),
                cu_event_record: load_sym(handle, c"cuEventRecord"),
                cu_event_query: load_sym(handle, c"cuEventQuery"),
                cu_event_synchronize: load_sym(handle, c"cuEventSynchronize"),
                cu_mem_alloc_pitch: load_sym(handle, c"cuMemAllocPitch_v2")?,
                cu_mem_free: load_sym(handle, c"cuMemFree_v2")?,
                cu_array_3d_create: load_sym(handle, c"cuArray3DCreate_v2")?,
                cu_array_destroy: load_sym(handle, c"cuArrayDestroy")?,
                cu_tex_object_create: load_sym(handle, c"cuTexObjectCreate")?,
                cu_tex_object_destroy: load_sym(handle, c"cuTexObjectDestroy")?,
                cu_module_load_data: load_sym(handle, c"cuModuleLoadData")?,
                cu_module_unload: load_sym(handle, c"cuModuleUnload")?,
                cu_module_get_function: load_sym(handle, c"cuModuleGetFunction")?,
                cu_launch_kernel: load_sym(handle, c"cuLaunchKernel")?,
                cu_import_external_memory: load_sym(handle, c"cuImportExternalMemory")?,
                cu_destroy_external_memory: load_sym(handle, c"cuDestroyExternalMemory")?,
                cu_external_memory_get_mapped_mipmapped_array: load_sym(
                    handle,
                    c"cuExternalMemoryGetMappedMipmappedArray",
                )?,
                cu_mipmapped_array_get_level: load_sym(handle, c"cuMipmappedArrayGetLevel")?,
                cu_mipmapped_array_destroy: load_sym(handle, c"cuMipmappedArrayDestroy")?,
                cu_import_external_semaphore: load_sym(handle, c"cuImportExternalSemaphore")?,
                cu_destroy_external_semaphore: load_sym(handle, c"cuDestroyExternalSemaphore")?,
                cu_wait_external_semaphores_async: load_sym(
                    handle,
                    c"cuWaitExternalSemaphoresAsync",
                )?,
                cu_signal_external_semaphores_async: load_sym(
                    handle,
                    c"cuSignalExternalSemaphoresAsync",
                )?,
                cu_memcpy_2d_async: load_sym(handle, c"cuMemcpy2DAsync_v2")?,
            })
        };
        match try_load() {
            Some(lib) if (lib.cu_init)(0) == CUDA_SUCCESS => Some(lib),
            _ => {
                libc::dlclose(handle);
                None
            }
        }
    })
    .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fatal_cuda_error_classification() {
        for fatal in [
            CUDA_ERROR_ILLEGAL_ADDRESS,
            CUDA_ERROR_LAUNCH_TIMEOUT,
            CUDA_ERROR_CONTEXT_IS_DESTROYED,
            CUDA_ERROR_ILLEGAL_INSTRUCTION,
            CUDA_ERROR_MISALIGNED_ADDRESS,
            CUDA_ERROR_LAUNCH_FAILED,
        ] {
            assert!(is_cuda_ctx_fatal_error(fatal));
        }
        for non_fatal in [CUDA_SUCCESS, CUDA_ERROR_NOT_READY, 1, 2, 100, 999] {
            assert!(!is_cuda_ctx_fatal_error(non_fatal));
        }
    }

    #[test]
    fn cuda_image_format_mapping_and_specs() {
        for fmt in 44..=50 {
            assert_eq!(CudaImageFormat::from_vk_format(fmt), Some(CudaImageFormat::Bgra8));
        }
        for fmt in 37..=43 {
            assert_eq!(CudaImageFormat::from_vk_format(fmt), Some(CudaImageFormat::Rgba8));
        }
        assert_eq!(CudaImageFormat::from_vk_format(64), Some(CudaImageFormat::Rgb10A2));
        assert_eq!(CudaImageFormat::from_vk_format(97), Some(CudaImageFormat::Rgba16F));
        assert_eq!(CudaImageFormat::from_vk_format(0), None);
        assert_eq!(CudaImageFormat::from_vk_format(1234), None);

        assert_eq!(CudaImageFormat::Bgra8.cuda_array_spec(), (CU_AD_FORMAT_UNSIGNED_INT8, 4));
        assert_eq!(CudaImageFormat::Rgba8.cuda_array_spec(), (CU_AD_FORMAT_UNSIGNED_INT8, 4));
        assert_eq!(CudaImageFormat::Rgb10A2.cuda_array_spec(), (CU_AD_FORMAT_UNSIGNED_INT32, 1));
        assert_eq!(CudaImageFormat::Rgba16F.cuda_array_spec(), (CU_AD_FORMAT_HALF, 4));

        assert!(CudaImageFormat::Bgra8.supports_direct_nvenc_cuda_array());
        assert!(CudaImageFormat::Rgba8.supports_direct_nvenc_cuda_array());
        assert!(!CudaImageFormat::Rgb10A2.supports_direct_nvenc_cuda_array());
        assert!(!CudaImageFormat::Rgba16F.supports_direct_nvenc_cuda_array());

        assert_eq!(CudaImageFormat::Bgra8.ptx_mode(), 0);
        assert_eq!(CudaImageFormat::Rgba8.ptx_mode(), 1);
        assert_eq!(CudaImageFormat::Rgba16F.ptx_mode(), 2);
        assert_eq!(CudaImageFormat::Rgb10A2.ptx_mode(), 3);

        assert_eq!(CudaImageFormat::Bgra8.bytes_per_pixel(), 4);
        assert_eq!(CudaImageFormat::Rgb10A2.bytes_per_pixel(), 4);
        assert_eq!(CudaImageFormat::Rgba16F.bytes_per_pixel(), 8);
    }
}
