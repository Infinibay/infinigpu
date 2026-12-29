//! Helios Present (`HPRS`) zero-copy GPU-resident swapchain presentation subsystem.
//!
//! Modular layout:
//! - [`wire`]: exact `HPRS` v1 wire protocol structs, constants, and little-endian codecs.
//! - [`cuda_ffi`] / [`cuda_ext`]: dynamic `libcuda.so.1` external memory, timeline semaphore,
//!   texture object, and crash-safe RAII [`GpuFrameHandle`] primitives (Unix).
//! - [`ptx_convert`]: zero-dependency PTX 7.0 GPU bilinear + BT.709/HDR -> NV12 converter (Unix).
//! - [`cuda_nvenc`]: 0-PCIe GPU-resident [`CudaDirectNvenc`] & multi-vendor [`GpuDirectEncoder`] (Unix).
//! - [`registry`]: PCI-safe multi-GPU [`HeliosPresentRegistry`] with `<50 µs` async present ACK.
//! - [`server`]: `SOCK_SEQPACKET` + `SO_PEERCRED` + `SCM_RIGHTS` server.

pub mod wire;

#[cfg(unix)]
pub mod cuda_ext;
#[cfg(unix)]
pub mod cuda_ffi;
#[cfg(unix)]
pub mod cuda_nvenc;
#[cfg(unix)]
pub mod direct_encoder;
#[cfg(unix)]
pub mod ptx_convert;

pub mod registry;
pub mod server;

#[cfg(all(test, unix))]
mod tests;
#[cfg(all(test, unix))]
mod tests_resilience;

pub use registry::{HeliosPresentRegistry, HeliosPresentTelemetry};
pub use server::{present_sock_path_from_env, spawn_helios_present_server, HeliosPresentServer};
pub use wire::{
    ExtraPlaneLayout, PresentAck, PresentSlot, RegisterSwapchainImage, UnregisterSurface,
    DEFAULT_HELIOS_PRESENT_SOCK, DRM_FORMAT_MOD_INVALID, HELIOS_PRESENT_MAGIC,
    HPRS_MSG_PRESENT_ACK, HPRS_MSG_PRESENT_SLOT, HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
    HPRS_MSG_UNREGISTER_SURFACE, MAX_EXTRA_PLANES, MAX_SWAPCHAIN_DIM, MAX_SWAPCHAIN_IMAGES,
    PRESENT_ACK_FALLBACK_STAGING, PRESENT_ACK_RESERVED_CLIENT_VRR,
    PRESENT_ACK_STATUS_FALLBACK_STAGING, PRESENT_ACK_STATUS_OK,
    PRESENT_ACK_STATUS_SURFACE_NOT_FOUND, PRESENT_FLAG_DEMOTE_DESKTOP, PRESENT_FLAG_FORCE_IDR,
    PRESENT_FLAG_HAS_SYNC_FD, PRESENT_FLAG_HDR10, PRESENT_FLAG_RESIZE_PENDING,
    REG_FLAG_HAS_DEVICE_UUID, REG_FLAG_HAS_TIMELINE_SEM, REG_FLAG_MULTI_PLANE, REG_FLAG_OPAQUE_FD,
};

#[cfg(unix)]
pub use cuda_ext::{CudaGpuContext, CudaImageFormat, GpuFrameHandle, GpuFramePayload};
#[cfg(unix)]
pub use cuda_nvenc::CudaDirectNvenc;
#[cfg(unix)]
pub use direct_encoder::GpuDirectEncoder;

#[cfg(test)]
mod mod_tests {
    use super::*;

    #[test]
    fn reexports_and_protocol_constants_are_consistent() {
        assert_eq!(HELIOS_PRESENT_MAGIC, *b"HPRS");
        assert_eq!(PRESENT_ACK_FALLBACK_STAGING, PRESENT_ACK_STATUS_FALLBACK_STAGING);
        assert!(!DEFAULT_HELIOS_PRESENT_SOCK.is_empty());
        let reg = HeliosPresentRegistry::new();
        assert_eq!(reg.telemetry().active_surfaces, 0);
    }
}
