//! Helios Zero-Copy Present (`HPRS`) IPC server for `infinigpu-host`.
//!
//! Listens on a host-local Unix `SOCK_SEQPACKET` socket (`HELIOS_PRESENT_SOCK`,
//! default `/run/helios/present.sock`, mode `0660`, verified via `SO_PEERCRED`
//! for same-UID or root peers) and implements the exact wire protocol defined in
//! Helios Specs 04 §2.3–2.5 & 05 §4.3:
//!
//! - `RegisterSwapchainImage` (152 B + optional `ExtraPlaneLayout`s + `SCM_RIGHTS` FDs)
//! - `PresentSlot` (64 B + optional VAAPI `sync_fd`) -> replies `PresentAck` (48 B)
//! - `UnregisterSurface` (24 B)
//!
//! Zero-copy import paths:
//! - **NVIDIA (`REG_FLAG_OPAQUE_FD`):** Dynamically `dlopen`s `libcuda.so.1` and
//!   imports `image_fd` via `cuImportExternalMemory(CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD)`
//!   and `timeline_sem_fd` via
//!   `cuImportExternalSemaphore(CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD)`.
//! - **AMD / Intel (DMA-BUF):** Explicit-modifier `VADRMPRIMESurfaceDescriptor` hook
//!   (rejects `DRM_FORMAT_MOD_INVALID`) ready for direct `libva`/Vulkan Video encode;
//!   returns `PRESENT_ACK_FALLBACK_STAGING` whenever direct zero-copy import is not
//!   active on the current encoder so `helios-host` transparently uses tight-stride staging.

use crate::nvenc_encoder::FramePixelFormat;
use crate::server::HostState;
use crate::vaapi_encoder::{detect_gpu_by_index, GpuVendor};
use log::{debug, info, warn};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_int, c_uint, c_void, CStr};
use std::io;
use std::mem::{align_of, offset_of, size_of};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd, RawFd};

pub const DEFAULT_HELIOS_PRESENT_SOCK: &str = "/run/helios/present.sock";

pub const HELIOS_PRESENT_MAGIC: [u8; 4] = *b"HPRS";

pub const HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE: u16 = 1;
pub const HPRS_MSG_PRESENT_SLOT: u16 = 2;
pub const HPRS_MSG_PRESENT_ACK: u16 = 3;
pub const HPRS_MSG_UNREGISTER_SURFACE: u16 = 4;

// RegisterSwapchainImage::flags bits
pub const REG_FLAG_OPAQUE_FD: u16 = 1 << 0;
pub const REG_FLAG_HAS_TIMELINE_SEM: u16 = 1 << 1;
pub const REG_FLAG_MULTI_PLANE: u16 = 1 << 2;

// PresentSlot::flags bits
pub const PRESENT_FLAG_FORCE_IDR: u16 = 1 << 0;
pub const PRESENT_FLAG_RESIZE_PENDING: u16 = 1 << 1;
pub const PRESENT_FLAG_HAS_SYNC_FD: u16 = 1 << 2;
pub const PRESENT_FLAG_HDR10: u16 = 1 << 3;

// PresentAck::status values
pub const PRESENT_ACK_STATUS_OK: u16 = 0;
pub const PRESENT_ACK_STATUS_FALLBACK_STAGING: u16 = 1;
pub const PRESENT_ACK_FALLBACK_STAGING: u16 = PRESENT_ACK_STATUS_FALLBACK_STAGING;
pub const PRESENT_ACK_STATUS_SURFACE_NOT_FOUND: u16 = 2;

// PresentAck::reserved bits
pub const PRESENT_ACK_RESERVED_CLIENT_VRR: u32 = 1 << 0;

/// Explicitly forbidden modifier for DMA-BUF exports (`DRM_FORMAT_MOD_INVALID`).
pub const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

pub const MAX_SWAPCHAIN_DIM: u32 = 16_384;
pub const MAX_SWAPCHAIN_IMAGES: u32 = 16;
pub const MAX_EXTRA_PLANES: usize = 3;

// ---------------------------------------------------------------------------
// Exact HPRS Wire Structs (byte-for-byte match with helios-shm/src/layout.rs)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterSwapchainImage {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub flags: u16,
    pub vm_id_hash: u64,
    pub vm_id: [u8; 64],
    pub surface_id: u64,
    pub image_index: u32,
    pub width: u32,
    pub height: u32,
    pub vk_format: i32,
    pub drm_fourcc: u32,
    pub _pad_fourcc: u32,
    pub drm_modifier: u64,
    pub stride: u32,
    pub plane_count: u8,
    pub _pad_stride: [u8; 3],
    pub offset: u64,
    pub allocation_size: u64,
    pub memory_type_index: u32,
    pub gpu_index: u32,
}

const _: () = {
    assert!(size_of::<RegisterSwapchainImage>() == 152);
    assert!(align_of::<RegisterSwapchainImage>() == 8);
    assert!(offset_of!(RegisterSwapchainImage, magic) == 0);
    assert!(offset_of!(RegisterSwapchainImage, msg_type) == 4);
    assert!(offset_of!(RegisterSwapchainImage, flags) == 6);
    assert!(offset_of!(RegisterSwapchainImage, vm_id_hash) == 8);
    assert!(offset_of!(RegisterSwapchainImage, vm_id) == 16);
    assert!(offset_of!(RegisterSwapchainImage, surface_id) == 80);
    assert!(offset_of!(RegisterSwapchainImage, image_index) == 88);
    assert!(offset_of!(RegisterSwapchainImage, width) == 92);
    assert!(offset_of!(RegisterSwapchainImage, height) == 96);
    assert!(offset_of!(RegisterSwapchainImage, vk_format) == 100);
    assert!(offset_of!(RegisterSwapchainImage, drm_fourcc) == 104);
    assert!(offset_of!(RegisterSwapchainImage, _pad_fourcc) == 108);
    assert!(offset_of!(RegisterSwapchainImage, drm_modifier) == 112);
    assert!(offset_of!(RegisterSwapchainImage, stride) == 120);
    assert!(offset_of!(RegisterSwapchainImage, plane_count) == 124);
    assert!(offset_of!(RegisterSwapchainImage, _pad_stride) == 125);
    assert!(offset_of!(RegisterSwapchainImage, offset) == 128);
    assert!(offset_of!(RegisterSwapchainImage, allocation_size) == 136);
    assert!(offset_of!(RegisterSwapchainImage, memory_type_index) == 144);
    assert!(offset_of!(RegisterSwapchainImage, gpu_index) == 148);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtraPlaneLayout {
    pub offset: u64,
    pub stride: u32,
    pub _pad: u32,
}

const _: () = {
    assert!(size_of::<ExtraPlaneLayout>() == 16);
    assert!(align_of::<ExtraPlaneLayout>() == 8);
    assert!(offset_of!(ExtraPlaneLayout, offset) == 0);
    assert!(offset_of!(ExtraPlaneLayout, stride) == 8);
    assert!(offset_of!(ExtraPlaneLayout, _pad) == 12);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PresentSlot {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub flags: u16,
    pub vm_id_hash: u64,
    pub surface_id: u64,
    pub image_index: u32,
    pub reserved: u32,
    pub wait_timeline_value: u64,
    pub signal_timeline_value: u64,
    pub present_id: u64,
    pub guest_submit_ns: u64,
}

const _: () = {
    assert!(size_of::<PresentSlot>() == 64);
    assert!(align_of::<PresentSlot>() == 8);
    assert!(offset_of!(PresentSlot, magic) == 0);
    assert!(offset_of!(PresentSlot, msg_type) == 4);
    assert!(offset_of!(PresentSlot, flags) == 6);
    assert!(offset_of!(PresentSlot, vm_id_hash) == 8);
    assert!(offset_of!(PresentSlot, surface_id) == 16);
    assert!(offset_of!(PresentSlot, image_index) == 24);
    assert!(offset_of!(PresentSlot, reserved) == 28);
    assert!(offset_of!(PresentSlot, wait_timeline_value) == 32);
    assert!(offset_of!(PresentSlot, signal_timeline_value) == 40);
    assert!(offset_of!(PresentSlot, present_id) == 48);
    assert!(offset_of!(PresentSlot, guest_submit_ns) == 56);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PresentAck {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub status: u16,
    pub surface_id: u64,
    pub image_index: u32,
    pub encoder_queue_depth: u32,
    pub present_id: u64,
    pub encode_complete_ns: u64,
    pub target_refresh_mhz: u32,
    pub reserved: u32,
}

const _: () = {
    assert!(size_of::<PresentAck>() == 48);
    assert!(align_of::<PresentAck>() == 8);
    assert!(offset_of!(PresentAck, magic) == 0);
    assert!(offset_of!(PresentAck, msg_type) == 4);
    assert!(offset_of!(PresentAck, status) == 6);
    assert!(offset_of!(PresentAck, surface_id) == 8);
    assert!(offset_of!(PresentAck, image_index) == 16);
    assert!(offset_of!(PresentAck, encoder_queue_depth) == 20);
    assert!(offset_of!(PresentAck, present_id) == 24);
    assert!(offset_of!(PresentAck, encode_complete_ns) == 32);
    assert!(offset_of!(PresentAck, target_refresh_mhz) == 40);
    assert!(offset_of!(PresentAck, reserved) == 44);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnregisterSurface {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub flags: u16,
    pub vm_id_hash: u64,
    pub surface_id: u64,
}

const _: () = {
    assert!(size_of::<UnregisterSurface>() == 24);
    assert!(align_of::<UnregisterSurface>() == 8);
    assert!(offset_of!(UnregisterSurface, magic) == 0);
    assert!(offset_of!(UnregisterSurface, msg_type) == 4);
    assert!(offset_of!(UnregisterSurface, flags) == 6);
    assert!(offset_of!(UnregisterSurface, vm_id_hash) == 8);
    assert!(offset_of!(UnregisterSurface, surface_id) == 16);
};

// ---------------------------------------------------------------------------
// Explicit Little-Endian Wire Codecs (Zero Unsafe Transmutes)
// ---------------------------------------------------------------------------

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

impl RegisterSwapchainImage {
    pub const SIZE: usize = size_of::<Self>();

    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < Self::SIZE {
            return None;
        }
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&b[0..4]);
        let mut vm_id = [0u8; 64];
        vm_id.copy_from_slice(&b[16..80]);
        let mut pad_stride = [0u8; 3];
        pad_stride.copy_from_slice(&b[125..128]);
        Some(Self {
            magic,
            msg_type: read_u16_le(b, 4),
            flags: read_u16_le(b, 6),
            vm_id_hash: read_u64_le(b, 8),
            vm_id,
            surface_id: read_u64_le(b, 80),
            image_index: read_u32_le(b, 88),
            width: read_u32_le(b, 92),
            height: read_u32_le(b, 96),
            vk_format: read_i32_le(b, 100),
            drm_fourcc: read_u32_le(b, 104),
            _pad_fourcc: read_u32_le(b, 108),
            drm_modifier: read_u64_le(b, 112),
            stride: read_u32_le(b, 120),
            plane_count: b[124],
            _pad_stride: pad_stride,
            offset: read_u64_le(b, 128),
            allocation_size: read_u64_le(b, 136),
            memory_type_index: read_u32_le(b, 144),
            gpu_index: read_u32_le(b, 148),
        })
    }

    pub fn to_le_bytes(&self) -> [u8; Self::SIZE] {
        let mut b = [0u8; Self::SIZE];
        b[0..4].copy_from_slice(&self.magic);
        b[4..6].copy_from_slice(&self.msg_type.to_le_bytes());
        b[6..8].copy_from_slice(&self.flags.to_le_bytes());
        b[8..16].copy_from_slice(&self.vm_id_hash.to_le_bytes());
        b[16..80].copy_from_slice(&self.vm_id);
        b[80..88].copy_from_slice(&self.surface_id.to_le_bytes());
        b[88..92].copy_from_slice(&self.image_index.to_le_bytes());
        b[92..96].copy_from_slice(&self.width.to_le_bytes());
        b[96..100].copy_from_slice(&self.height.to_le_bytes());
        b[100..104].copy_from_slice(&self.vk_format.to_le_bytes());
        b[104..108].copy_from_slice(&self.drm_fourcc.to_le_bytes());
        b[108..112].copy_from_slice(&self._pad_fourcc.to_le_bytes());
        b[112..120].copy_from_slice(&self.drm_modifier.to_le_bytes());
        b[120..124].copy_from_slice(&self.stride.to_le_bytes());
        b[124] = self.plane_count;
        b[125..128].copy_from_slice(&self._pad_stride);
        b[128..136].copy_from_slice(&self.offset.to_le_bytes());
        b[136..144].copy_from_slice(&self.allocation_size.to_le_bytes());
        b[144..148].copy_from_slice(&self.memory_type_index.to_le_bytes());
        b[148..152].copy_from_slice(&self.gpu_index.to_le_bytes());
        b
    }

    pub fn vm_id_str(&self) -> String {
        let end = self
            .vm_id
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(self.vm_id.len());
        String::from_utf8_lossy(&self.vm_id[..end]).into_owned()
    }
}

impl ExtraPlaneLayout {
    pub const SIZE: usize = size_of::<Self>();

    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            offset: read_u64_le(b, 0),
            stride: read_u32_le(b, 8),
            _pad: read_u32_le(b, 12),
        })
    }

    pub fn to_le_bytes(&self) -> [u8; Self::SIZE] {
        let mut b = [0u8; Self::SIZE];
        b[0..8].copy_from_slice(&self.offset.to_le_bytes());
        b[8..12].copy_from_slice(&self.stride.to_le_bytes());
        b[12..16].copy_from_slice(&self._pad.to_le_bytes());
        b
    }
}

impl PresentSlot {
    pub const SIZE: usize = size_of::<Self>();

    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < Self::SIZE {
            return None;
        }
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&b[0..4]);
        Some(Self {
            magic,
            msg_type: read_u16_le(b, 4),
            flags: read_u16_le(b, 6),
            vm_id_hash: read_u64_le(b, 8),
            surface_id: read_u64_le(b, 16),
            image_index: read_u32_le(b, 24),
            reserved: read_u32_le(b, 28),
            wait_timeline_value: read_u64_le(b, 32),
            signal_timeline_value: read_u64_le(b, 40),
            present_id: read_u64_le(b, 48),
            guest_submit_ns: read_u64_le(b, 56),
        })
    }

    pub fn to_le_bytes(&self) -> [u8; Self::SIZE] {
        let mut b = [0u8; Self::SIZE];
        b[0..4].copy_from_slice(&self.magic);
        b[4..6].copy_from_slice(&self.msg_type.to_le_bytes());
        b[6..8].copy_from_slice(&self.flags.to_le_bytes());
        b[8..16].copy_from_slice(&self.vm_id_hash.to_le_bytes());
        b[16..24].copy_from_slice(&self.surface_id.to_le_bytes());
        b[24..28].copy_from_slice(&self.image_index.to_le_bytes());
        b[28..32].copy_from_slice(&self.reserved.to_le_bytes());
        b[32..40].copy_from_slice(&self.wait_timeline_value.to_le_bytes());
        b[40..48].copy_from_slice(&self.signal_timeline_value.to_le_bytes());
        b[48..56].copy_from_slice(&self.present_id.to_le_bytes());
        b[56..64].copy_from_slice(&self.guest_submit_ns.to_le_bytes());
        b
    }
}

impl PresentAck {
    pub const SIZE: usize = size_of::<Self>();

    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < Self::SIZE {
            return None;
        }
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&b[0..4]);
        Some(Self {
            magic,
            msg_type: read_u16_le(b, 4),
            status: read_u16_le(b, 6),
            surface_id: read_u64_le(b, 8),
            image_index: read_u32_le(b, 16),
            encoder_queue_depth: read_u32_le(b, 20),
            present_id: read_u64_le(b, 24),
            encode_complete_ns: read_u64_le(b, 32),
            target_refresh_mhz: read_u32_le(b, 40),
            reserved: read_u32_le(b, 44),
        })
    }

    pub fn to_le_bytes(&self) -> [u8; Self::SIZE] {
        let mut b = [0u8; Self::SIZE];
        b[0..4].copy_from_slice(&self.magic);
        b[4..6].copy_from_slice(&self.msg_type.to_le_bytes());
        b[6..8].copy_from_slice(&self.status.to_le_bytes());
        b[8..16].copy_from_slice(&self.surface_id.to_le_bytes());
        b[16..20].copy_from_slice(&self.image_index.to_le_bytes());
        b[20..24].copy_from_slice(&self.encoder_queue_depth.to_le_bytes());
        b[24..32].copy_from_slice(&self.present_id.to_le_bytes());
        b[32..40].copy_from_slice(&self.encode_complete_ns.to_le_bytes());
        b[40..44].copy_from_slice(&self.target_refresh_mhz.to_le_bytes());
        b[44..48].copy_from_slice(&self.reserved.to_le_bytes());
        b
    }
}

impl UnregisterSurface {
    pub const SIZE: usize = size_of::<Self>();

    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < Self::SIZE {
            return None;
        }
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&b[0..4]);
        Some(Self {
            magic,
            msg_type: read_u16_le(b, 4),
            flags: read_u16_le(b, 6),
            vm_id_hash: read_u64_le(b, 8),
            surface_id: read_u64_le(b, 16),
        })
    }

    pub fn to_le_bytes(&self) -> [u8; Self::SIZE] {
        let mut b = [0u8; Self::SIZE];
        b[0..4].copy_from_slice(&self.magic);
        b[4..6].copy_from_slice(&self.msg_type.to_le_bytes());
        b[6..8].copy_from_slice(&self.flags.to_le_bytes());
        b[8..16].copy_from_slice(&self.vm_id_hash.to_le_bytes());
        b[16..24].copy_from_slice(&self.surface_id.to_le_bytes());
        b
    }
}

// ---------------------------------------------------------------------------
// Dynamic CUDA External Memory / Timeline Semaphore Loader (`libcuda.so.1`)
// ---------------------------------------------------------------------------

#[cfg(unix)]
mod cuda_ext {
    use super::*;

    pub const CUDA_SUCCESS: c_int = 0;
    pub const CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: c_uint = 1;
    pub const CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD: c_uint = 9;
    pub const CUDA_EXTERNAL_MEMORY_DEDICATED: c_uint = 0x1;
    pub const CU_AD_FORMAT_UNSIGNED_INT8: c_uint = 0x01;
    pub const CUDA_ARRAY3D_COLOR_ATTACHMENT: c_uint = 0x20;
    pub const CU_MEMORYTYPE_HOST: c_uint = 0x01;
    pub const CU_MEMORYTYPE_ARRAY: c_uint = 0x03;

    pub type CuResult = c_int;
    pub type CuDevice = c_int;
    pub type CuContext = *mut c_void;
    pub type CuStream = *mut c_void;
    pub type CuExternalMemory = *mut c_void;
    pub type CuExternalSemaphore = *mut c_void;
    pub type CuMipmappedArray = *mut c_void;
    pub type CuArray = *mut c_void;
    pub type CuDevicePtr = u64;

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
        /// Explicit 4-byte trailing pad of C `struct { unsigned long long key; unsigned int timeoutMs; } keyedMutex`.
        pub _pad_keyed_mutex: c_uint,
        pub reserved: [c_uint; 10],
    }

    #[repr(C)]
    pub struct CudaExternalSemaphoreWaitParams {
        pub params: CudaExternalSemaphoreWaitParamsInner,
        pub flags: c_uint,
        pub reserved: [c_uint; 16],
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
    };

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

    pub struct CudaExtLib {
        _handle: *mut c_void,
        pub cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
        pub cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
        pub cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
        pub cu_device_primary_ctx_retain:
            unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
        pub cu_device_primary_ctx_release: unsafe extern "C" fn(CuDevice) -> CuResult,
        pub cu_ctx_push_current: unsafe extern "C" fn(CuContext) -> CuResult,
        pub cu_ctx_pop_current: unsafe extern "C" fn(*mut CuContext) -> CuResult,
        pub cu_stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
        pub cu_stream_destroy: unsafe extern "C" fn(CuStream) -> CuResult,
        pub cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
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
            let handle =
                libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
            if handle.is_null() {
                return None;
            }
            let try_load = || -> Option<CudaExtLib> {
                Some(CudaExtLib {
                    _handle: handle,
                    cu_init: load_sym(handle, c"cuInit")?,
                    cu_device_get_count: load_sym(handle, c"cuDeviceGetCount")?,
                    cu_device_get: load_sym(handle, c"cuDeviceGet")?,
                    cu_device_primary_ctx_retain: load_sym(handle, c"cuDevicePrimaryCtxRetain")?,
                    cu_device_primary_ctx_release: load_sym(
                        handle,
                        c"cuDevicePrimaryCtxRelease_v2",
                    )
                    .or_else(|| load_sym(handle, c"cuDevicePrimaryCtxRelease"))?,
                    cu_ctx_push_current: load_sym(handle, c"cuCtxPushCurrent_v2")?,
                    cu_ctx_pop_current: load_sym(handle, c"cuCtxPopCurrent_v2")?,
                    cu_stream_create: load_sym(handle, c"cuStreamCreate")?,
                    cu_stream_destroy: load_sym(handle, c"cuStreamDestroy_v2")?,
                    cu_stream_synchronize: load_sym(handle, c"cuStreamSynchronize")?,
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

    pub struct CudaGpuContext {
        pub lib: &'static CudaExtLib,
        pub device: CuDevice,
        pub ctx: CuContext,
        pub stream: CuStream,
        pub stream_lock: Mutex<()>,
    }

    unsafe impl Send for CudaGpuContext {}
    unsafe impl Sync for CudaGpuContext {}

    impl CudaGpuContext {
        pub fn retain(gpu_index: u32) -> Result<Self, String> {
            let lib = load().ok_or_else(|| "libcuda.so.1 external-memory API unavailable".to_string())?;
            unsafe {
                let mut count: c_int = 0;
                let rc = (lib.cu_device_get_count)(&mut count);
                if rc != CUDA_SUCCESS || count <= 0 {
                    return Err(format!("cuDeviceGetCount failed (rc={rc}, count={count})"));
                }
                if gpu_index as c_int >= count {
                    return Err(format!(
                        "gpu_index {gpu_index} out of range for CUDA device count {count}"
                    ));
                }
                let mut device: CuDevice = 0;
                let rc = (lib.cu_device_get)(&mut device, gpu_index as c_int);
                if rc != CUDA_SUCCESS {
                    return Err(format!("cuDeviceGet({gpu_index}) failed: rc={rc}"));
                }
                let mut ctx: CuContext = std::ptr::null_mut();
                let rc = (lib.cu_device_primary_ctx_retain)(&mut ctx, device);
                if rc != CUDA_SUCCESS || ctx.is_null() {
                    return Err(format!("cuDevicePrimaryCtxRetain failed: rc={rc}"));
                }
                let rc = (lib.cu_ctx_push_current)(ctx);
                if rc != CUDA_SUCCESS {
                    let _ = (lib.cu_device_primary_ctx_release)(device);
                    return Err(format!("cuCtxPushCurrent failed: rc={rc}"));
                }
                let mut stream: CuStream = std::ptr::null_mut();
                // CU_STREAM_NON_BLOCKING = 0x1
                let stream_rc = (lib.cu_stream_create)(&mut stream, 0x1);
                let mut popped: CuContext = std::ptr::null_mut();
                let _ = (lib.cu_ctx_pop_current)(&mut popped);
                if stream_rc != CUDA_SUCCESS || stream.is_null() {
                    let _ = (lib.cu_device_primary_ctx_release)(device);
                    return Err(format!("cuStreamCreate failed: rc={stream_rc}"));
                }
                Ok(Self {
                    lib,
                    device,
                    ctx,
                    stream,
                    stream_lock: Mutex::new(()),
                })
            }
        }

        pub fn with_ctx<T>(&self, f: impl FnOnce(&CudaExtLib) -> T) -> T {
            unsafe {
                let _ = (self.lib.cu_ctx_push_current)(self.ctx);
                let out = f(self.lib);
                let mut popped: CuContext = std::ptr::null_mut();
                let _ = (self.lib.cu_ctx_pop_current)(&mut popped);
                out
            }
        }
    }

    impl Drop for CudaGpuContext {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.lib.cu_ctx_push_current)(self.ctx);
                if !self.stream.is_null() {
                    let _ = (self.lib.cu_stream_destroy)(self.stream);
                }
                let mut popped: CuContext = std::ptr::null_mut();
                let _ = (self.lib.cu_ctx_pop_current)(&mut popped);
                let _ = (self.lib.cu_device_primary_ctx_release)(self.device);
            }
        }
    }

    pub struct CudaImportedImage {
        pub gpu: Arc<CudaGpuContext>,
        pub ext_mem: CuExternalMemory,
        pub mip_array: CuMipmappedArray,
        pub array: CuArray,
    }

    unsafe impl Send for CudaImportedImage {}
    unsafe impl Sync for CudaImportedImage {}

    /// Records `(st_dev, st_ino)` of `fd` before handing it to CUDA so we can safely determine
    /// on CUDA failure whether the driver closed `fd` (preventing both FD leaks and double-close).
    fn fd_identity(fd: RawFd) -> Option<(u64, u64)> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstat(fd, &mut st) };
        if rc == 0 {
            Some((st.st_dev as u64, st.st_ino as u64))
        } else {
            None
        }
    }

    /// Closes `fd` ONLY if it is still open and refers to the exact same `(st_dev, st_ino)` as
    /// before the failed CUDA import (protecting against both driver-side close and concurrent FD reuse).
    fn close_if_still_same_fd(fd: RawFd, orig_id: Option<(u64, u64)>) {
        if let Some(expected) = orig_id {
            if fd_identity(fd) == Some(expected) {
                unsafe {
                    libc::close(fd);
                }
            }
        }
    }

    impl CudaImportedImage {
        /// Imports a Vulkan `OPAQUE_FD` into CUDA external memory and maps its level-0 `CUarray`.
        /// Ownership of `fd` is safely transferred to CUDA (handling drivers that close `fd` on
        /// either success or failure without double-closing or leaking).
        pub fn import_opaque_fd(
            gpu: Arc<CudaGpuContext>,
            fd: OwnedFd,
            allocation_size: u64,
            offset: u64,
            width: u32,
            height: u32,
        ) -> Result<Self, String> {
            if allocation_size == 0 {
                return Err("allocation_size must be non-zero".into());
            }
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
                    // Retry without DEDICATED flag only if the driver kept `raw_fd` open.
                    desc.flags = 0;
                    rc = (lib.cu_import_external_memory)(&mut ext_mem, &desc);
                }
                if rc != CUDA_SUCCESS || ext_mem.is_null() {
                    close_if_still_same_fd(raw_fd, orig_id);
                    return Err(format!("cuImportExternalMemory(OPAQUE_FD) failed: rc={rc}"));
                }

                // Ownership of `raw_fd` now belongs to CUDA; `cuDestroyExternalMemory` cleans it up.
                let mip_desc = CudaExternalMemoryMipmappedArrayDesc {
                    offset,
                    array_desc: CudaArray3dDescriptor {
                        width: width as usize,
                        height: height as usize,
                        depth: 0,
                        format: CU_AD_FORMAT_UNSIGNED_INT8,
                        num_channels: 4,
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
                    let _ = (lib.cu_destroy_external_memory)(ext_mem);
                    return Err(format!(
                        "cuExternalMemoryGetMappedMipmappedArray failed: rc={rc}"
                    ));
                }

                let mut array: CuArray = std::ptr::null_mut();
                let rc = (lib.cu_mipmapped_array_get_level)(&mut array, mip_array, 0);
                if rc != CUDA_SUCCESS || array.is_null() {
                    let _ = (lib.cu_mipmapped_array_destroy)(mip_array);
                    let _ = (lib.cu_destroy_external_memory)(ext_mem);
                    return Err(format!("cuMipmappedArrayGetLevel(0) failed: rc={rc}"));
                }

                Ok((ext_mem, mip_array, array))
            });

            let (ext_mem, mip_array, array) = res?;
            Ok(Self {
                gpu,
                ext_mem,
                mip_array,
                array,
            })
        }

        /// Synchronizes on optional timeline semaphore, copies the tiled `CUarray` into `dst`
        /// (tight `width * 4` stride, immune to NVIDIA linear pitch bugs), and signals
        /// `signal_value` immediately on the stream so the guest swapchain image is released.
        pub fn read_frame_with_timeline(
            &self,
            sem: Option<&CudaImportedTimelineSemaphore>,
            wait_value: u64,
            signal_value: u64,
            width: u32,
            height: u32,
            dst: &mut [u8],
        ) -> Result<(), String> {
            let row_bytes = (width as usize).checked_mul(4).ok_or("row overflow")?;
            let total_bytes = row_bytes
                .checked_mul(height as usize)
                .ok_or("frame overflow")?;
            if dst.len() < total_bytes {
                return Err("destination buffer smaller than frame".into());
            }

            let _stream_guard = self.gpu.stream_lock.lock().unwrap_or_else(|p| p.into_inner());
            self.gpu.with_ctx(|lib| unsafe {
                if let Some(s) = sem {
                    if wait_value > 0 {
                        let wait_params = CudaExternalSemaphoreWaitParams {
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
                        let rc = (lib.cu_wait_external_semaphores_async)(
                            &s.ext_sem,
                            &wait_params,
                            1,
                            self.gpu.stream,
                        );
                        if rc != CUDA_SUCCESS {
                            return Err(format!("cuWaitExternalSemaphoresAsync failed: rc={rc}"));
                        }
                    }
                }

                let copy = CudaMemcpy2d {
                    src_x_in_bytes: 0,
                    src_y: 0,
                    src_memory_type: CU_MEMORYTYPE_ARRAY,
                    src_host: std::ptr::null(),
                    src_device: 0,
                    src_array: self.array,
                    src_pitch: 0,
                    dst_x_in_bytes: 0,
                    dst_y: 0,
                    dst_memory_type: CU_MEMORYTYPE_HOST,
                    dst_host: dst.as_mut_ptr().cast(),
                    dst_device: 0,
                    dst_array: std::ptr::null_mut(),
                    dst_pitch: row_bytes,
                    width_in_bytes: row_bytes,
                    height: height as usize,
                };
                let rc = (lib.cu_memcpy_2d_async)(&copy, self.gpu.stream);
                if rc != CUDA_SUCCESS {
                    return Err(format!("cuMemcpy2DAsync_v2 failed: rc={rc}"));
                }

                if let Some(s) = sem {
                    if signal_value > 0 {
                        let sig_params = CudaExternalSemaphoreSignalParams {
                            params: CudaExternalSemaphoreSignalParamsInner {
                                fence_value: signal_value,
                                nv_sci_sync: 0,
                                keyed_mutex_key: 0,
                                reserved: [0; 12],
                            },
                            flags: 0,
                            reserved: [0; 16],
                        };
                        let rc = (lib.cu_signal_external_semaphores_async)(
                            &s.ext_sem,
                            &sig_params,
                            1,
                            self.gpu.stream,
                        );
                        if rc != CUDA_SUCCESS {
                            return Err(format!(
                                "cuSignalExternalSemaphoresAsync failed: rc={rc}"
                            ));
                        }
                    }
                }

                let rc = (lib.cu_stream_synchronize)(self.gpu.stream);
                if rc != CUDA_SUCCESS {
                    return Err(format!("cuStreamSynchronize failed: rc={rc}"));
                }
                Ok(())
            })
        }
    }

    impl Drop for CudaImportedImage {
        fn drop(&mut self) {
            let _stream_guard = self.gpu.stream_lock.lock().unwrap_or_else(|p| p.into_inner());
            self.gpu.with_ctx(|lib| unsafe {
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
    }

    unsafe impl Send for CudaImportedTimelineSemaphore {}
    unsafe impl Sync for CudaImportedTimelineSemaphore {}

    impl CudaImportedTimelineSemaphore {
        /// Imports a Vulkan timeline semaphore FD using
        /// `CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD` (CUDA >= 11.2).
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
                    close_if_still_same_fd(raw_fd, orig_id);
                    return Err(format!(
                        "cuImportExternalSemaphore(TIMELINE_SEMAPHORE_FD) failed: rc={rc}"
                    ));
                }
                Ok(ext_sem)
            });
            let ext_sem = res?;
            Ok(Self { gpu, ext_sem })
        }
    }

    impl Drop for CudaImportedTimelineSemaphore {
        fn drop(&mut self) {
            let _stream_guard = self.gpu.stream_lock.lock().unwrap_or_else(|p| p.into_inner());
            self.gpu.with_ctx(|lib| unsafe {
                if !self.ext_sem.is_null() {
                    let _ = (lib.cu_destroy_external_semaphore)(self.ext_sem);
                }
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-Vendor Surface Registry (NVIDIA CUDA + AMD/Intel VAAPI DMA-BUF Hook)
// ---------------------------------------------------------------------------

/// Hook holding explicit-modifier DMA-BUF descriptor metadata for AMD VCN / Intel QuickSync
/// direct `VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2` import.
#[cfg(unix)]
#[allow(dead_code)]
pub struct VaapiDmaBufSurfaceHook {
    pub render_node: String,
    pub vendor: GpuVendor,
    pub dmabuf_fd: OwnedFd,
    pub drm_fourcc: u32,
    pub drm_modifier: u64,
    pub stride: u32,
    pub offset: u64,
    pub extra_planes: Vec<ExtraPlaneLayout>,
}

#[cfg(unix)]
enum ImportedImageBackend {
    CudaOpaqueFd(Arc<cuda_ext::CudaImportedImage>),
    /// Validated AMD/Intel DMA-BUF hook; ready for direct `libva` PRIME2 encoder import.
    /// Until a direct `libva` encoder backend is attached, `is_zero_copy_active()` reports
    /// `false` so `PresentAck` cleanly signals `PRESENT_ACK_FALLBACK_STAGING`.
    #[allow(dead_code)]
    VaapiDmaBufHook(VaapiDmaBufSurfaceHook),
    FallbackStaging,
}

#[cfg(unix)]
impl ImportedImageBackend {
    fn is_zero_copy_active(&self) -> bool {
        matches!(self, Self::CudaOpaqueFd(_))
    }
}

#[cfg(unix)]
struct RegisteredImageSlot {
    width: u32,
    height: u32,
    vk_format: i32,
    #[allow(dead_code)]
    stride: u32,
    backend: ImportedImageBackend,
}

#[cfg(unix)]
struct RegisteredSurface {
    vm_id: String,
    owner_client_id: u64,
    gpu_index: u32,
    vendor: GpuVendor,
    timeline_sem: Option<Arc<cuda_ext::CudaImportedTimelineSemaphore>>,
    images: HashMap<u32, RegisteredImageSlot>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct HeliosPresentTelemetry {
    pub active_surfaces: usize,
    pub zero_copy_surfaces: usize,
    pub frames_presented: u64,
    pub frames_zero_copy: u64,
    pub frames_fallback_staging: u64,
    pub last_encode_us: u32,
    pub in_flight_presents: u32,
}

/// Thread-safe registry of Helios swapchain surfaces imported over `/run/helios/present.sock`.
pub struct HeliosPresentRegistry {
    #[cfg(unix)]
    surfaces: Mutex<HashMap<(u64, u64), RegisteredSurface>>,
    #[cfg(unix)]
    cuda_ctxs: Mutex<HashMap<u32, Arc<cuda_ext::CudaGpuContext>>>,
    next_client_id: AtomicU64,
    frames_presented: AtomicU64,
    frames_zero_copy: AtomicU64,
    frames_fallback_staging: AtomicU64,
    last_encode_us: AtomicU32,
    in_flight_presents: AtomicU32,
}

impl Default for HeliosPresentRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl HeliosPresentRegistry {
    pub fn new() -> Self {
        Self {
            #[cfg(unix)]
            surfaces: Mutex::new(HashMap::new()),
            #[cfg(unix)]
            cuda_ctxs: Mutex::new(HashMap::new()),
            next_client_id: AtomicU64::new(1),
            frames_presented: AtomicU64::new(0),
            frames_zero_copy: AtomicU64::new(0),
            frames_fallback_staging: AtomicU64::new(0),
            last_encode_us: AtomicU32::new(0),
            in_flight_presents: AtomicU32::new(0),
        }
    }

    #[cfg(unix)]
    pub(crate) fn alloc_client_id(&self) -> u64 {
        self.next_client_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn telemetry(&self) -> HeliosPresentTelemetry {
        #[cfg(unix)]
        let (active_surfaces, zero_copy_surfaces) = self
            .surfaces
            .lock()
            .map(|m| {
                let total = m.len();
                let zc = m
                    .values()
                    .filter(|s| s.images.values().any(|i| i.backend.is_zero_copy_active()))
                    .count();
                (total, zc)
            })
            .unwrap_or((0, 0));
        #[cfg(not(unix))]
        let (active_surfaces, zero_copy_surfaces) = (0, 0);

        HeliosPresentTelemetry {
            active_surfaces,
            zero_copy_surfaces,
            frames_presented: self.frames_presented.load(Ordering::Relaxed),
            frames_zero_copy: self.frames_zero_copy.load(Ordering::Relaxed),
            frames_fallback_staging: self.frames_fallback_staging.load(Ordering::Relaxed),
            last_encode_us: self.last_encode_us.load(Ordering::Relaxed),
            in_flight_presents: self.in_flight_presents.load(Ordering::Relaxed),
        }
    }

    #[cfg(unix)]
    fn get_or_init_cuda_ctx(&self, gpu_index: u32) -> Result<Arc<cuda_ext::CudaGpuContext>, String> {
        let mut map = self
            .cuda_ctxs
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(ctx) = map.get(&gpu_index) {
            return Ok(Arc::clone(ctx));
        }
        let ctx = Arc::new(cuda_ext::CudaGpuContext::retain(gpu_index)?);
        map.insert(gpu_index, Arc::clone(&ctx));
        Ok(ctx)
    }

    /// Registers one swapchain image (and optional timeline semaphore) from a `RegisterSwapchainImage` packet.
    /// Returns `Ok(zero_copy_active)` on valid registration, or `Err(reason)` if packet validation fails.
    #[cfg(unix)]
    pub fn register_swapchain_image(
        &self,
        msg: &RegisterSwapchainImage,
        extra_planes: Vec<ExtraPlaneLayout>,
        fds: Vec<OwnedFd>,
    ) -> Result<bool, String> {
        self.register_swapchain_image_for_client(msg, extra_planes, fds, 0)
    }

    #[cfg(unix)]
    pub fn register_swapchain_image_for_client(
        &self,
        msg: &RegisterSwapchainImage,
        extra_planes: Vec<ExtraPlaneLayout>,
        mut fds: Vec<OwnedFd>,
        client_id: u64,
    ) -> Result<bool, String> {
        if msg.magic != HELIOS_PRESENT_MAGIC || msg.msg_type != HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE {
            return Err("invalid HPRS RegisterSwapchainImage header".into());
        }
        if msg.width == 0
            || msg.height == 0
            || msg.width > MAX_SWAPCHAIN_DIM
            || msg.height > MAX_SWAPCHAIN_DIM
        {
            return Err(format!(
                "swapchain dimensions {}x{} out of range 1..={MAX_SWAPCHAIN_DIM}",
                msg.width, msg.height
            ));
        }
        if msg.image_index >= MAX_SWAPCHAIN_IMAGES {
            return Err(format!(
                "swapchain image_index {} >= {MAX_SWAPCHAIN_IMAGES}",
                msg.image_index
            ));
        }
        if msg.plane_count == 0 || (msg.plane_count as usize) > 1 + MAX_EXTRA_PLANES {
            return Err(format!("invalid plane_count {}", msg.plane_count));
        }

        let image_fd = if !fds.is_empty() {
            Some(fds.remove(0))
        } else {
            None
        };
        let sem_fd = if (msg.flags & REG_FLAG_HAS_TIMELINE_SEM) != 0 && !fds.is_empty() {
            Some(fds.remove(0))
        } else {
            None
        };
        // Drop any unexpected extra FDs immediately so nothing leaks.
        drop(fds);

        let vm_id = msg.vm_id_str();
        let (render_node, vendor) = detect_gpu_by_index(msg.gpu_index);
        let is_opaque_fd = (msg.flags & REG_FLAG_OPAQUE_FD) != 0;

        let mut imported_sem: Option<Arc<cuda_ext::CudaImportedTimelineSemaphore>> = None;
        let backend = match (is_opaque_fd, vendor, image_fd) {
            (true, GpuVendor::Nvidia | GpuVendor::Unknown, Some(img_fd)) => {
                match self.get_or_init_cuda_ctx(msg.gpu_index) {
                    Ok(cuda_ctx) => {
                        if let Some(sfd) = sem_fd {
                            match cuda_ext::CudaImportedTimelineSemaphore::import_timeline_fd(
                                Arc::clone(&cuda_ctx),
                                sfd,
                            ) {
                                Ok(s) => imported_sem = Some(Arc::new(s)),
                                Err(e) => {
                                    debug!(
                                        "Helios HPRS timeline semaphore CUDA import fell back (vm={}, surface={}): {}",
                                        vm_id, msg.surface_id, e
                                    );
                                }
                            }
                        }
                        match cuda_ext::CudaImportedImage::import_opaque_fd(
                            cuda_ctx,
                            img_fd,
                            msg.allocation_size,
                            msg.offset,
                            msg.width,
                            msg.height,
                        ) {
                            Ok(img) => {
                                info!(
                                    "Helios HPRS CUDA zero-copy import active: vm={} surface={} img={} {}x{} gpu={}",
                                    vm_id, msg.surface_id, msg.image_index, msg.width, msg.height, msg.gpu_index
                                );
                                ImportedImageBackend::CudaOpaqueFd(Arc::new(img))
                            }
                            Err(e) => {
                                debug!(
                                    "Helios HPRS CUDA OPAQUE_FD import unavailable (vm={}, surface={}, img={}): {}; falling back to staging",
                                    vm_id, msg.surface_id, msg.image_index, e
                                );
                                ImportedImageBackend::FallbackStaging
                            }
                        }
                    }
                    Err(e) => {
                        debug!(
                            "Helios HPRS CUDA context unavailable on gpu={}: {}; falling back to staging",
                            msg.gpu_index, e
                        );
                        ImportedImageBackend::FallbackStaging
                    }
                }
            }
            (false, GpuVendor::Amd | GpuVendor::Intel, Some(dmabuf_fd)) => {
                if msg.drm_modifier == DRM_FORMAT_MOD_INVALID {
                    warn!(
                        "Helios HPRS rejecting DMA-BUF with DRM_FORMAT_MOD_INVALID (vm={}, surface={}); falling back to staging",
                        vm_id, msg.surface_id
                    );
                    ImportedImageBackend::FallbackStaging
                } else {
                    debug!(
                        "Helios HPRS registered AMD/Intel DMA-BUF hook (node={}, vendor={:?}, fourcc=0x{:08x}, mod=0x{:016x}, stride={}, planes={}); staging fallback active until direct libva PRIME2 encoder is attached",
                        render_node,
                        vendor,
                        msg.drm_fourcc,
                        msg.drm_modifier,
                        msg.stride,
                        1 + extra_planes.len()
                    );
                    ImportedImageBackend::VaapiDmaBufHook(VaapiDmaBufSurfaceHook {
                        render_node,
                        vendor,
                        dmabuf_fd,
                        drm_fourcc: msg.drm_fourcc,
                        drm_modifier: msg.drm_modifier,
                        stride: msg.stride,
                        offset: msg.offset,
                        extra_planes,
                    })
                }
            }
            _ => {
                debug!(
                    "Helios HPRS surface registered in staging-fallback mode (vm={}, surface={}, img={}, opaque={}, vendor={:?})",
                    vm_id, msg.surface_id, msg.image_index, is_opaque_fd, vendor
                );
                ImportedImageBackend::FallbackStaging
            }
        };

        let zero_copy = backend.is_zero_copy_active();
        let key = (msg.vm_id_hash, msg.surface_id);
        let mut surfaces = self.surfaces.lock().unwrap_or_else(|p| p.into_inner());
        let entry = surfaces.entry(key).or_insert_with(|| RegisteredSurface {
            vm_id: vm_id.clone(),
            owner_client_id: client_id,
            gpu_index: msg.gpu_index,
            vendor,
            timeline_sem: None,
            images: HashMap::new(),
        });
        // If a new client re-registers the same surface key, transfer ownership and reset stale slots.
        if entry.owner_client_id != client_id {
            entry.owner_client_id = client_id;
            entry.vm_id = vm_id;
            entry.gpu_index = msg.gpu_index;
            entry.vendor = vendor;
            entry.timeline_sem = None;
            entry.images.clear();
        }
        if imported_sem.is_some() {
            entry.timeline_sem = imported_sem;
        }
        entry.images.insert(
            msg.image_index,
            RegisteredImageSlot {
                width: msg.width,
                height: msg.height,
                vk_format: msg.vk_format,
                stride: msg.stride,
                backend,
            },
        );
        Ok(zero_copy)
    }

    /// Handles a per-frame `PresentSlot` and produces the 48-byte `PresentAck` reply.
    #[cfg(unix)]
    pub fn handle_present_slot(
        &self,
        slot: &PresentSlot,
        sync_fd: Option<OwnedFd>,
        host_state: Option<&HostState>,
    ) -> PresentAck {
        let t0 = Instant::now();
        let in_flight_prev = self.in_flight_presents.fetch_add(1, Ordering::AcqRel);
        let _drop_sync_fd = sync_fd;

        let encoder_q_base = host_state
            .map(|s| s.encoder_stats.in_flight_frames())
            .unwrap_or(0);
        let queue_depth = in_flight_prev.saturating_add(1).saturating_add(encoder_q_base);

        let key = (slot.vm_id_hash, slot.surface_id);
        // Clone lightweight Arc handles and DROP the global `surfaces` lock BEFORE invoking
        // blocking CUDA timeline waits / stream synchronization.
        let snapshot = {
            let surfaces = self.surfaces.lock().unwrap_or_else(|p| p.into_inner());
            let Some(surface) = surfaces.get(&key) else {
                self.in_flight_presents.fetch_sub(1, Ordering::AcqRel);
                return PresentAck {
                    magic: HELIOS_PRESENT_MAGIC,
                    msg_type: HPRS_MSG_PRESENT_ACK,
                    status: PRESENT_ACK_STATUS_SURFACE_NOT_FOUND,
                    surface_id: slot.surface_id,
                    image_index: slot.image_index,
                    encoder_queue_depth: queue_depth,
                    present_id: slot.present_id,
                    encode_complete_ns: monotonic_ns(),
                    target_refresh_mhz: 60_000,
                    reserved: 0,
                };
            };
            let Some(img) = surface.images.get(&slot.image_index) else {
                self.in_flight_presents.fetch_sub(1, Ordering::AcqRel);
                return PresentAck {
                    magic: HELIOS_PRESENT_MAGIC,
                    msg_type: HPRS_MSG_PRESENT_ACK,
                    status: PRESENT_ACK_STATUS_SURFACE_NOT_FOUND,
                    surface_id: slot.surface_id,
                    image_index: slot.image_index,
                    encoder_queue_depth: queue_depth,
                    present_id: slot.present_id,
                    encode_complete_ns: monotonic_ns(),
                    target_refresh_mhz: 60_000,
                    reserved: 0,
                };
            };
            let cuda_img = match &img.backend {
                ImportedImageBackend::CudaOpaqueFd(c) => Some(Arc::clone(c)),
                ImportedImageBackend::VaapiDmaBufHook(_) | ImportedImageBackend::FallbackStaging => {
                    None
                }
            };
            (
                surface.vm_id.clone(),
                surface.gpu_index,
                surface.vendor,
                surface.timeline_sem.clone(),
                img.width,
                img.height,
                img.vk_format,
                cuda_img,
            )
        };

        let (vm_id, gpu_index, vendor, timeline_sem, width, height, vk_format, cuda_img_opt) =
            snapshot;
        let force_idr = (slot.flags & PRESENT_FLAG_FORCE_IDR) != 0;
        let status = if let Some(cuda_img) = cuda_img_opt {
            let frame_bytes = (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(4);
            let mut buf = if let Some(hs) = host_state {
                hs.vm_frame_slot(&vm_id).acquire_buffer(frame_bytes)
            } else {
                vec![0u8; frame_bytes]
            };
            match cuda_img.read_frame_with_timeline(
                timeline_sem.as_deref(),
                slot.wait_timeline_value,
                slot.signal_timeline_value,
                width,
                height,
                &mut buf,
            ) {
                Ok(()) => {
                    if let Some(hs) = host_state {
                        let w = width.min(u16::MAX as u32) as u16;
                        let h = height.min(u16::MAX as u32) as u16;
                        let fmt = FramePixelFormat::from_vk_format(vk_format);
                        let frame_slot = hs.vm_frame_slot(&vm_id);
                        if force_idr {
                            frame_slot.request_force_idr();
                        }
                        frame_slot.push_with_format(w, h, fmt, buf);
                    }
                    self.frames_zero_copy.fetch_add(1, Ordering::Relaxed);
                    PRESENT_ACK_STATUS_OK
                }
                Err(e) => {
                    warn!(
                        "Helios HPRS CUDA present failed (vm={}, surface={}, gpu={}, vendor={:?}): {}; requesting staging fallback",
                        vm_id, slot.surface_id, gpu_index, vendor, e
                    );
                    self.frames_fallback_staging.fetch_add(1, Ordering::Relaxed);
                    PRESENT_ACK_STATUS_FALLBACK_STAGING
                }
            }
        } else {
            if force_idr {
                if let Some(hs) = host_state {
                    hs.vm_frame_slot(&vm_id).request_force_idr();
                }
            }
            self.frames_fallback_staging.fetch_add(1, Ordering::Relaxed);
            PRESENT_ACK_STATUS_FALLBACK_STAGING
        };
        let vm_id_opt = Some(vm_id);

        let handoff_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
        let real_encode_us = host_state
            .map(|hs| {
                let enc_us = hs.encoder_stats.last_encode_us();
                if enc_us > 0 {
                    enc_us
                } else {
                    handoff_us
                }
            })
            .unwrap_or(handoff_us);

        self.frames_presented.fetch_add(1, Ordering::Relaxed);
        self.last_encode_us.store(real_encode_us, Ordering::Relaxed);
        let remaining_depth = self
            .in_flight_presents
            .fetch_sub(1, Ordering::AcqRel)
            .saturating_sub(1)
            .saturating_add(
                host_state
                    .map(|s| s.encoder_stats.in_flight_frames())
                    .unwrap_or(0),
            );

        let (target_refresh_mhz, client_vrr) = match (host_state, vm_id_opt.as_deref()) {
            (Some(hs), Some(vm_id)) => hs.viewer_target_refresh_mhz(vm_id),
            _ => (60_000, false),
        };
        let reserved = if client_vrr {
            PRESENT_ACK_RESERVED_CLIENT_VRR
        } else {
            0
        };

        PresentAck {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_PRESENT_ACK,
            status,
            surface_id: slot.surface_id,
            image_index: slot.image_index,
            encoder_queue_depth: remaining_depth,
            present_id: slot.present_id,
            encode_complete_ns: monotonic_ns(),
            target_refresh_mhz,
            reserved,
        }
    }

    /// Removes a surface and releases all imported GPU memory/semaphore handles & FDs.
    #[cfg(unix)]
    pub fn unregister_surface(&self, vm_id_hash: u64, surface_id: u64) -> bool {
        self.unregister_surface_inner(vm_id_hash, surface_id, None)
    }

    /// Removes a surface only if it is still owned by `client_id`, preventing a stale
    /// disconnected client from clobbering a re-registered surface with the same key.
    #[cfg(unix)]
    pub fn unregister_surface_for_client(
        &self,
        vm_id_hash: u64,
        surface_id: u64,
        client_id: u64,
    ) -> bool {
        self.unregister_surface_inner(vm_id_hash, surface_id, Some(client_id))
    }

    #[cfg(unix)]
    fn unregister_surface_inner(
        &self,
        vm_id_hash: u64,
        surface_id: u64,
        expected_client: Option<u64>,
    ) -> bool {
        let removed = {
            let mut surfaces = self.surfaces.lock().unwrap_or_else(|p| p.into_inner());
            let matches_owner = expected_client.is_none_or(|cid| {
                surfaces
                    .get(&(vm_id_hash, surface_id))
                    .is_some_and(|s| s.owner_client_id == cid)
            });
            if matches_owner {
                surfaces.remove(&(vm_id_hash, surface_id))
            } else {
                None
            }
        };
        if let Some(surface) = removed {
            debug!(
                "Helios HPRS unregistered surface vm={} surface_id={} ({} images)",
                surface.vm_id,
                surface_id,
                surface.images.len()
            );
            drop(surface);
            true
        } else {
            false
        }
    }
}

pub fn monotonic_ns() -> u64 {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid stack `timespec`.
        unsafe {
            libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        }
        (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64)
    }
    #[cfg(not(unix))]
    {
        0
    }
}

/// Reads `HELIOS_PRESENT_SOCK` from the environment (defaults to `/run/helios/present.sock`).
/// Returns `None` if explicitly set to `""` or `"none"`.
pub fn present_sock_path_from_env() -> Option<PathBuf> {
    match std::env::var("HELIOS_PRESENT_SOCK") {
        Ok(v) => {
            let trimmed = v.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        }
        Err(_) => Some(PathBuf::from(DEFAULT_HELIOS_PRESENT_SOCK)),
    }
}

// ---------------------------------------------------------------------------
// Unix `SOCK_SEQPACKET` + `SO_PEERCRED` + `SCM_RIGHTS` Server
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[repr(C, align(8))]
struct CmsgBuf([u8; 64]);

#[cfg(unix)]
fn bind_seqpacket_listener(path: &Path) -> io::Result<OwnedFd> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }

    // Remove a stale socket file if present (refuse to unlink regular files or directories).
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_socket() {
            std::fs::remove_file(path)?;
        } else {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{} exists and is not a Unix socket", path.display()),
            ));
        }
    }

    let raw_bytes = path.as_os_str().as_bytes();
    // SAFETY: `sockaddr_un` is a C POD struct where all-zero is valid.
    let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    if raw_bytes.len() >= addr.sun_path.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("present socket path too long: {}", path.display()),
        ));
    }
    for (i, &b) in raw_bytes.iter().enumerate() {
        addr.sun_path[i] = b as libc::c_char;
    }

    // SAFETY: Standard POSIX socket creation.
    let fd = unsafe {
        libc::socket(
            libc::AF_UNIX,
            libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK,
            0,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` was just returned by `socket`.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };

    // SAFETY: `addr` is properly populated `sockaddr_un`.
    let rc = unsafe {
        libc::bind(
            owned.as_raw_fd(),
            (&addr as *const libc::sockaddr_un).cast(),
            size_of::<libc::sockaddr_un>() as libc::socklen_t,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }

    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o660));

    // SAFETY: `owned` is a bound `SOCK_SEQPACKET` socket.
    let rc = unsafe { libc::listen(owned.as_raw_fd(), 16) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }

    Ok(owned)
}

/// Verifies `SO_PEERCRED` on an accepted Unix domain socket: allows only same-UID or root (`uid == 0`).
#[cfg(target_os = "linux")]
fn verify_peer_cred(fd: RawFd) -> io::Result<libc::ucred> {
    let mut cred = libc::ucred {
        pid: 0,
        uid: u32::MAX,
        gid: u32::MAX,
    };
    let mut len = size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: `fd` is a connected `AF_UNIX` socket and `cred` is writable.
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let my_uid = unsafe { libc::geteuid() };
    if cred.uid != 0 && cred.uid != my_uid {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "SO_PEERCRED rejected peer pid={} uid={} (expected uid=0 or {})",
                cred.pid, cred.uid, my_uid
            ),
        ));
    }
    Ok(cred)
}

#[cfg(all(unix, not(target_os = "linux")))]
fn verify_peer_cred(_fd: RawFd) -> io::Result<()> {
    Ok(())
}

/// Receives one `SOCK_SEQPACKET` datagram together with any `SCM_RIGHTS` file descriptors.
#[cfg(unix)]
fn recv_seqpacket_with_fds(sock: RawFd, buf: &mut [u8]) -> io::Result<(usize, Vec<OwnedFd>)> {
    let mut iov = libc::iovec {
        iov_base: buf.as_mut_ptr().cast(),
        iov_len: buf.len(),
    };
    let mut cmsg_buf = CmsgBuf([0u8; 64]);
    // SAFETY: `msghdr` is a plain C POD struct.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.0.as_mut_ptr().cast();
    msg.msg_controllen = cmsg_buf.0.len() as _;

    #[cfg(target_os = "linux")]
    let flags = libc::MSG_CMSG_CLOEXEC;
    #[cfg(not(target_os = "linux"))]
    let flags = 0;

    // SAFETY: `sock` is a valid connected `SOCK_SEQPACKET` FD and `msg` points to valid buffers.
    let n = unsafe { libc::recvmsg(sock, &mut msg, flags) };
    if n < 0 {
        return Err(io::Error::last_os_error());
    }

    let mut fds = Vec::new();
    // SAFETY: Iterating kernel-populated `cmsghdr` entries inside `cmsg_buf`.
    unsafe {
        let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let hdr_len = libc::CMSG_LEN(0) as usize;
                let total_len = (*cmsg).cmsg_len as usize;
                if total_len >= hdr_len {
                    let data_len = total_len - hdr_len;
                    let count = data_len / size_of::<RawFd>();
                    let data_ptr = libc::CMSG_DATA(cmsg);
                    for i in 0..count {
                        let mut raw_fd: RawFd = -1;
                        std::ptr::copy_nonoverlapping(
                            data_ptr.add(i * size_of::<RawFd>()),
                            (&mut raw_fd as *mut RawFd).cast::<u8>(),
                            size_of::<RawFd>(),
                        );
                        if raw_fd >= 0 {
                            fds.push(OwnedFd::from_raw_fd(raw_fd));
                        }
                    }
                }
            }
            cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
        }
    }

    Ok((n as usize, fds))
}

#[cfg(unix)]
fn send_seqpacket(sock: RawFd, payload: &[u8]) -> io::Result<()> {
    // SAFETY: `sock` is a valid connected `SOCK_SEQPACKET` FD.
    let sent = unsafe {
        libc::send(
            sock,
            payload.as_ptr().cast(),
            payload.len(),
            libc::MSG_NOSIGNAL,
        )
    };
    if sent < 0 {
        return Err(io::Error::last_os_error());
    }
    if sent as usize != payload.len() {
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            format!("short HPRS send ({sent} != {})", payload.len()),
        ));
    }
    Ok(())
}

#[cfg(unix)]
fn handle_client_connection(
    client: OwnedFd,
    registry: Arc<HeliosPresentRegistry>,
    host_state: Option<Arc<HostState>>,
    stop: Arc<AtomicBool>,
) {
    // Set a short read timeout so the handler exits promptly when `stop` is signaled.
    let tv = libc::timeval {
        tv_sec: 0,
        tv_usec: 250_000,
    };
    // SAFETY: Setting `SO_RCVTIMEO` on a valid connected socket.
    unsafe {
        libc::setsockopt(
            client.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_RCVTIMEO,
            (&tv as *const libc::timeval).cast(),
            size_of::<libc::timeval>() as libc::socklen_t,
        );
    }

    let client_id = registry.alloc_client_id();
    let mut owned_surfaces: HashSet<(u64, u64)> = HashSet::new();
    let mut pkt_buf = [0u8; RegisterSwapchainImage::SIZE + MAX_EXTRA_PLANES * ExtraPlaneLayout::SIZE + 64];

    while !stop.load(Ordering::Acquire) {
        let (n, fds) = match recv_seqpacket_with_fds(client.as_raw_fd(), &mut pkt_buf) {
            Ok((0, _)) => break, // Peer closed connection cleanly
            Ok(res) => res,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut
                    || e.kind() == io::ErrorKind::Interrupted =>
            {
                continue;
            }
            Err(e) => {
                debug!("Helios HPRS client recv ended: {e}");
                break;
            }
        };

        if n < 6 || pkt_buf[0..4] != HELIOS_PRESENT_MAGIC {
            warn!("Helios HPRS: ignoring malformed packet (len={n})");
            drop(fds);
            continue;
        }
        let msg_type = read_u16_le(&pkt_buf, 4);
        match msg_type {
            HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE => {
                let Some(reg) = RegisterSwapchainImage::from_le_bytes(&pkt_buf[..n]) else {
                    warn!("Helios HPRS: truncated RegisterSwapchainImage ({n} B)");
                    drop(fds);
                    continue;
                };
                let mut extra_planes = Vec::new();
                if (reg.flags & REG_FLAG_MULTI_PLANE) != 0 && reg.plane_count > 1 {
                    let extra_count = (reg.plane_count as usize - 1).min(MAX_EXTRA_PLANES);
                    let mut off = RegisterSwapchainImage::SIZE;
                    for _ in 0..extra_count {
                        if let Some(p) = ExtraPlaneLayout::from_le_bytes(&pkt_buf[off..n]) {
                            extra_planes.push(p);
                            off += ExtraPlaneLayout::SIZE;
                        }
                    }
                }
                match registry.register_swapchain_image_for_client(&reg, extra_planes, fds, client_id) {
                    Ok(_) => {
                        owned_surfaces.insert((reg.vm_id_hash, reg.surface_id));
                    }
                    Err(e) => {
                        warn!("Helios HPRS RegisterSwapchainImage rejected: {e}");
                    }
                }
            }
            HPRS_MSG_PRESENT_SLOT => {
                let Some(slot) = PresentSlot::from_le_bytes(&pkt_buf[..n]) else {
                    warn!("Helios HPRS: truncated PresentSlot ({n} B)");
                    drop(fds);
                    continue;
                };
                let sync_fd = if (slot.flags & PRESENT_FLAG_HAS_SYNC_FD) != 0 {
                    fds.into_iter().next()
                } else {
                    drop(fds);
                    None
                };
                let ack = registry.handle_present_slot(&slot, sync_fd, host_state.as_deref());
                if let Err(e) = send_seqpacket(client.as_raw_fd(), &ack.to_le_bytes()) {
                    debug!("Helios HPRS PresentAck send failed: {e}");
                    break;
                }
            }
            HPRS_MSG_UNREGISTER_SURFACE => {
                drop(fds);
                if let Some(unreg) = UnregisterSurface::from_le_bytes(&pkt_buf[..n]) {
                    registry.unregister_surface_for_client(
                        unreg.vm_id_hash,
                        unreg.surface_id,
                        client_id,
                    );
                    owned_surfaces.remove(&(unreg.vm_id_hash, unreg.surface_id));
                } else {
                    warn!("Helios HPRS: truncated UnregisterSurface ({n} B)");
                }
            }
            other => {
                drop(fds);
                warn!("Helios HPRS: unknown msg_type={other} (len={n})");
            }
        }
    }

    // Deterministic cleanup of any surfaces still owned by this disconnected client.
    for (vm_hash, surface_id) in owned_surfaces {
        registry.unregister_surface_for_client(vm_hash, surface_id, client_id);
    }
}

/// Running handle for the Helios `HPRS` Unix `SOCK_SEQPACKET` server.
pub struct HeliosPresentServer {
    sock_path: PathBuf,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl HeliosPresentServer {
    /// Spawns the `HPRS` `SOCK_SEQPACKET` server bound to `sock_path`.
    #[cfg(unix)]
    pub fn spawn(
        sock_path: PathBuf,
        registry: Arc<HeliosPresentRegistry>,
        host_state: Option<Arc<HostState>>,
    ) -> io::Result<Self> {
        let listener = bind_seqpacket_listener(&sock_path)?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let path_log = sock_path.clone();

        let join = thread::Builder::new()
            .name("helios-hprs-accept".into())
            .spawn(move || {
                info!(
                    "Helios zero-copy present HPRS server listening on {} (SOCK_SEQPACKET, SO_PEERCRED)",
                    path_log.display()
                );
                let mut client_threads: Vec<JoinHandle<()>> = Vec::new();
                while !stop_bg.load(Ordering::Acquire) {
                    let mut pfd = libc::pollfd {
                        fd: listener.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    // SAFETY: Polling the valid non-blocking listening socket.
                    let prc = unsafe { libc::poll(&mut pfd, 1, 100) };
                    if prc <= 0 {
                        continue;
                    }
                    if (pfd.revents & libc::POLLIN) == 0 {
                        continue;
                    }
                    #[cfg(target_os = "linux")]
                    let client_fd = unsafe {
                        libc::accept4(
                            listener.as_raw_fd(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            libc::SOCK_CLOEXEC,
                        )
                    };
                    #[cfg(not(target_os = "linux"))]
                    let client_fd = unsafe {
                        libc::accept(
                            listener.as_raw_fd(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        )
                    };
                    if client_fd < 0 {
                        let err = io::Error::last_os_error();
                        if err.kind() != io::ErrorKind::WouldBlock
                            && err.kind() != io::ErrorKind::Interrupted
                        {
                            warn!("Helios HPRS accept error: {err}");
                        }
                        continue;
                    }
                    // SAFETY: `client_fd` was just returned by `accept`.
                    let client = unsafe { OwnedFd::from_raw_fd(client_fd) };
                    if let Err(e) = verify_peer_cred(client.as_raw_fd()) {
                        warn!("Helios HPRS rejecting unauthorized peer: {e}");
                        drop(client);
                        continue;
                    }

                    let reg = Arc::clone(&registry);
                    let hs = host_state.clone();
                    let st = Arc::clone(&stop_bg);
                    // Prune exited client handler threads so long-running servers do not accumulate JoinHandles.
                    client_threads.retain(|h| !h.is_finished());
                    if let Ok(h) = thread::Builder::new()
                        .name("helios-hprs-client".into())
                        .spawn(move || handle_client_connection(client, reg, hs, st))
                    {
                        client_threads.push(h);
                    }
                }
                for h in client_threads {
                    let _ = h.join();
                }
            })?;

        Ok(Self {
            sock_path,
            stop,
            join: Some(join),
        })
    }

    #[cfg(not(unix))]
    pub fn spawn(
        sock_path: PathBuf,
        _registry: Arc<HeliosPresentRegistry>,
        _host_state: Option<Arc<HostState>>,
    ) -> io::Result<Self> {
        Ok(Self {
            sock_path,
            stop: Arc::new(AtomicBool::new(true)),
            join: None,
        })
    }

    pub fn sock_path(&self) -> &Path {
        &self.sock_path
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileTypeExt;
            if let Ok(meta) = std::fs::symlink_metadata(&self.sock_path) {
                if meta.file_type().is_socket() {
                    let _ = std::fs::remove_file(&self.sock_path);
                }
            }
        }
    }
}

impl Drop for HeliosPresentServer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Convenience helper for `server.rs` to start the `HPRS` listener in the background.
pub fn spawn_helios_present_server(
    sock_path: PathBuf,
    state: Arc<HostState>,
) -> io::Result<HeliosPresentServer> {
    let registry = Arc::clone(&state.helios_present);
    HeliosPresentServer::spawn(sock_path, registry, Some(state))
}

/// Keep unused `Duration` import clean on non-test builds if needed.
#[allow(dead_code)]
const _DRAIN_TIMEOUT: Duration = Duration::from_millis(250);

// ---------------------------------------------------------------------------
// Unit Tests (`SOCK_SEQPACKET` + `SCM_RIGHTS` Roundtrip & Wire Contract)
// ---------------------------------------------------------------------------

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::ffi::OsStrExt;

    fn connect_test_client(path: &Path) -> OwnedFd {
        let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
        addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
        let bytes = path.as_os_str().as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            addr.sun_path[i] = b as libc::c_char;
        }
        let fd = unsafe {
            libc::socket(
                libc::AF_UNIX,
                libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC,
                0,
            )
        };
        assert!(fd >= 0, "socket failed: {}", io::Error::last_os_error());
        let owned = unsafe { OwnedFd::from_raw_fd(fd) };
        let rc = unsafe {
            libc::connect(
                owned.as_raw_fd(),
                (&addr as *const libc::sockaddr_un).cast(),
                size_of::<libc::sockaddr_un>() as libc::socklen_t,
            )
        };
        assert_eq!(rc, 0, "connect failed: {}", io::Error::last_os_error());
        owned
    }

    fn send_with_fds(sock: RawFd, payload: &[u8], fds: &[RawFd]) {
        let mut iov = libc::iovec {
            iov_base: payload.as_ptr() as *mut c_void,
            iov_len: payload.len(),
        };
        let mut cmsg_buf = CmsgBuf([0u8; 64]);
        let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        if !fds.is_empty() {
            let fd_bytes = std::mem::size_of_val(fds);
            let space = unsafe { libc::CMSG_SPACE(fd_bytes as u32) as usize };
            assert!(space <= cmsg_buf.0.len());
            msg.msg_control = cmsg_buf.0.as_mut_ptr().cast();
            msg.msg_controllen = space as _;
            unsafe {
                let cmsg = libc::CMSG_FIRSTHDR(&msg);
                assert!(!cmsg.is_null());
                (*cmsg).cmsg_level = libc::SOL_SOCKET;
                (*cmsg).cmsg_type = libc::SCM_RIGHTS;
                (*cmsg).cmsg_len = libc::CMSG_LEN(fd_bytes as u32) as _;
                std::ptr::copy_nonoverlapping(
                    fds.as_ptr().cast::<u8>(),
                    libc::CMSG_DATA(cmsg),
                    fd_bytes,
                );
            }
        }
        let sent = unsafe { libc::sendmsg(sock, &msg, libc::MSG_NOSIGNAL) };
        assert_eq!(
            sent,
            payload.len() as isize,
            "sendmsg failed: {}",
            io::Error::last_os_error()
        );
    }

    fn recv_ack(sock: RawFd) -> PresentAck {
        let mut buf = [0u8; PresentAck::SIZE];
        let n = unsafe { libc::recv(sock, buf.as_mut_ptr().cast(), buf.len(), 0) };
        assert_eq!(
            n,
            PresentAck::SIZE as isize,
            "recv PresentAck failed: {}",
            io::Error::last_os_error()
        );
        PresentAck::from_le_bytes(&buf).expect("valid PresentAck")
    }

    fn make_dummy_memfd() -> OwnedFd {
        #[cfg(target_os = "linux")]
        let fd = unsafe { libc::memfd_create(c"helios-hprs-test".as_ptr(), libc::MFD_CLOEXEC) };
        #[cfg(not(target_os = "linux"))]
        let fd = -1;
        assert!(fd >= 0, "memfd_create failed");
        unsafe { OwnedFd::from_raw_fd(fd) }
    }

    #[test]
    fn hprs_wire_structs_roundtrip_exact_sizes() {
        let mut vm_id = [0u8; 64];
        vm_id[..6].copy_from_slice(b"vm-001");
        let reg = RegisterSwapchainImage {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
            flags: REG_FLAG_OPAQUE_FD | REG_FLAG_HAS_TIMELINE_SEM,
            vm_id_hash: 0x1122_3344_5566_7788,
            vm_id,
            surface_id: 42,
            image_index: 1,
            width: 1920,
            height: 1080,
            vk_format: 44,
            drm_fourcc: u32::from_le_bytes(*b"XR24"),
            _pad_fourcc: 0,
            drm_modifier: 0,
            stride: 1920 * 4,
            plane_count: 1,
            _pad_stride: [0; 3],
            offset: 0,
            allocation_size: 1920 * 1080 * 4,
            memory_type_index: 0,
            gpu_index: 0,
        };
        let reg_bytes = reg.to_le_bytes();
        assert_eq!(reg_bytes.len(), 152);
        assert_eq!(RegisterSwapchainImage::from_le_bytes(&reg_bytes), Some(reg));
        assert_eq!(reg.vm_id_str(), "vm-001");

        let slot = PresentSlot {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_PRESENT_SLOT,
            flags: PRESENT_FLAG_FORCE_IDR,
            vm_id_hash: 0x1122_3344_5566_7788,
            surface_id: 42,
            image_index: 1,
            reserved: 0,
            wait_timeline_value: 1,
            signal_timeline_value: 2,
            present_id: 7,
            guest_submit_ns: 123_456_789,
        };
        let slot_bytes = slot.to_le_bytes();
        assert_eq!(slot_bytes.len(), 64);
        assert_eq!(PresentSlot::from_le_bytes(&slot_bytes), Some(slot));

        let ack = PresentAck {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_PRESENT_ACK,
            status: PRESENT_ACK_STATUS_OK,
            surface_id: 42,
            image_index: 1,
            encoder_queue_depth: 0,
            present_id: 7,
            encode_complete_ns: 123_500_000,
            target_refresh_mhz: 120_000,
            reserved: PRESENT_ACK_RESERVED_CLIENT_VRR,
        };
        let ack_bytes = ack.to_le_bytes();
        assert_eq!(ack_bytes.len(), 48);
        assert_eq!(PresentAck::from_le_bytes(&ack_bytes), Some(ack));

        let unreg = UnregisterSurface {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_UNREGISTER_SURFACE,
            flags: 0,
            vm_id_hash: 0x1122_3344_5566_7788,
            surface_id: 42,
        };
        let unreg_bytes = unreg.to_le_bytes();
        assert_eq!(unreg_bytes.len(), 24);
        assert_eq!(UnregisterSurface::from_le_bytes(&unreg_bytes), Some(unreg));
    }

    #[test]
    fn hprs_seqpacket_scm_rights_roundtrip() {
        let sock_path = std::env::temp_dir().join(format!(
            "helios-hprs-test-{}-{}.sock",
            std::process::id(),
            monotonic_ns()
        ));
        let registry = Arc::new(HeliosPresentRegistry::new());
        let mut server =
            HeliosPresentServer::spawn(sock_path.clone(), Arc::clone(&registry), None)
                .expect("spawn HeliosPresentServer");

        let client = connect_test_client(&sock_path);
        let img_fd = make_dummy_memfd();
        let sem_fd = make_dummy_memfd();

        // 1. RegisterSwapchainImage (152 B) + 2 SCM_RIGHTS FDs
        let mut vm_id = [0u8; 64];
        vm_id[..11].copy_from_slice(b"vm-test-hpr");
        let vm_hash = 0xDEAD_BEEF_CAFE_BABE;
        let surface_id = 0x1001;
        let reg = RegisterSwapchainImage {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
            flags: REG_FLAG_OPAQUE_FD | REG_FLAG_HAS_TIMELINE_SEM,
            vm_id_hash: vm_hash,
            vm_id,
            surface_id,
            image_index: 0,
            width: 1280,
            height: 720,
            vk_format: 44, // VK_FORMAT_B8G8R8A8_UNORM
            drm_fourcc: u32::from_le_bytes(*b"XR24"),
            _pad_fourcc: 0,
            drm_modifier: 0,
            stride: 1280 * 4,
            plane_count: 1,
            _pad_stride: [0; 3],
            offset: 0,
            allocation_size: 1280 * 720 * 4,
            memory_type_index: 0,
            gpu_index: 0,
        };
        send_with_fds(
            client.as_raw_fd(),
            &reg.to_le_bytes(),
            &[img_fd.as_raw_fd(), sem_fd.as_raw_fd()],
        );

        // 2. PresentSlot (64 B) -> expects PresentAck (48 B)
        // Because dummy memfd is not a real Vulkan OPAQUE_FD, CUDA import cleanly falls back
        // to PRESENT_ACK_FALLBACK_STAGING (1) without crashing or leaking FDs.
        let slot = PresentSlot {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_PRESENT_SLOT,
            flags: PRESENT_FLAG_FORCE_IDR,
            vm_id_hash: vm_hash,
            surface_id,
            image_index: 0,
            reserved: 0,
            wait_timeline_value: 1,
            signal_timeline_value: 2,
            present_id: 1,
            guest_submit_ns: monotonic_ns(),
        };
        send_with_fds(client.as_raw_fd(), &slot.to_le_bytes(), &[]);
        let ack = recv_ack(client.as_raw_fd());
        assert_eq!(ack.magic, HELIOS_PRESENT_MAGIC);
        assert_eq!(ack.msg_type, HPRS_MSG_PRESENT_ACK);
        assert_eq!(ack.status, PRESENT_ACK_FALLBACK_STAGING);
        assert_eq!(ack.surface_id, surface_id);
        assert_eq!(ack.image_index, 0);
        assert_eq!(ack.present_id, 1);
        assert_eq!(ack.target_refresh_mhz, 60_000);
        assert!(ack.encode_complete_ns >= slot.guest_submit_ns);

        let telem = registry.telemetry();
        assert_eq!(telem.active_surfaces, 1);
        assert_eq!(telem.frames_presented, 1);
        assert_eq!(telem.frames_fallback_staging, 1);

        // 3. UnregisterSurface (24 B)
        let unreg = UnregisterSurface {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_UNREGISTER_SURFACE,
            flags: 0,
            vm_id_hash: vm_hash,
            surface_id,
        };
        send_with_fds(client.as_raw_fd(), &unreg.to_le_bytes(), &[]);

        // 4. Subsequent PresentSlot must return PRESENT_ACK_STATUS_SURFACE_NOT_FOUND (2).
        let slot2 = PresentSlot {
            present_id: 2,
            ..slot
        };
        send_with_fds(client.as_raw_fd(), &slot2.to_le_bytes(), &[]);
        let ack2 = recv_ack(client.as_raw_fd());
        assert_eq!(ack2.status, PRESENT_ACK_STATUS_SURFACE_NOT_FOUND);
        assert_eq!(ack2.surface_id, surface_id);
        assert_eq!(ack2.present_id, 2);

        assert_eq!(registry.telemetry().active_surfaces, 0);

        drop(client);
        server.stop();
        assert!(!sock_path.exists(), "socket file should be removed on stop");
    }

    #[test]
    fn hprs_disconnect_cleans_up_registered_surfaces() {
        let sock_path = std::env::temp_dir().join(format!(
            "helios-hprs-cleanup-{}-{}.sock",
            std::process::id(),
            monotonic_ns()
        ));
        let registry = Arc::new(HeliosPresentRegistry::new());
        let mut server =
            HeliosPresentServer::spawn(sock_path.clone(), Arc::clone(&registry), None)
                .expect("spawn HeliosPresentServer");

        {
            let client = connect_test_client(&sock_path);
            let img_fd = make_dummy_memfd();
            let mut vm_id = [0u8; 64];
            vm_id[..9].copy_from_slice(b"vm-orphan");
            let reg = RegisterSwapchainImage {
                magic: HELIOS_PRESENT_MAGIC,
                msg_type: HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
                flags: REG_FLAG_MULTI_PLANE,
                vm_id_hash: 0xABCD_EF01_2345_6789,
                vm_id,
                surface_id: 77,
                image_index: 0,
                width: 640,
                height: 480,
                vk_format: 37, // VK_FORMAT_R8G8B8A8_UNORM
                drm_fourcc: u32::from_le_bytes(*b"XB24"),
                _pad_fourcc: 0,
                drm_modifier: 0,
                stride: 640 * 4,
                plane_count: 2,
                _pad_stride: [0; 3],
                offset: 0,
                allocation_size: 640 * 480 * 4,
                memory_type_index: 0,
                gpu_index: 0,
            };
            let extra = ExtraPlaneLayout {
                offset: 640 * 480 * 4,
                stride: 640,
                _pad: 0,
            };
            let mut payload = Vec::with_capacity(RegisterSwapchainImage::SIZE + ExtraPlaneLayout::SIZE);
            payload.extend_from_slice(&reg.to_le_bytes());
            payload.extend_from_slice(&extra.to_le_bytes());
            send_with_fds(client.as_raw_fd(), &payload, &[img_fd.as_raw_fd()]);

            let slot = PresentSlot {
                magic: HELIOS_PRESENT_MAGIC,
                msg_type: HPRS_MSG_PRESENT_SLOT,
                flags: 0,
                vm_id_hash: 0xABCD_EF01_2345_6789,
                surface_id: 77,
                image_index: 0,
                reserved: 0,
                wait_timeline_value: 1,
                signal_timeline_value: 2,
                present_id: 1,
                guest_submit_ns: monotonic_ns(),
            };
            send_with_fds(client.as_raw_fd(), &slot.to_le_bytes(), &[]);
            let ack = recv_ack(client.as_raw_fd());
            assert_eq!(ack.status, PRESENT_ACK_FALLBACK_STAGING);
            assert_eq!(registry.telemetry().active_surfaces, 1);
            // Drop client without sending UnregisterSurface
        }

        // Wait briefly for the server thread to observe EOF and run cleanup.
        let deadline = Instant::now() + Duration::from_secs(2);
        while registry.telemetry().active_surfaces > 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(
            registry.telemetry().active_surfaces,
            0,
            "disconnecting client must clean up orphaned surfaces"
        );
        server.stop();
    }
}
