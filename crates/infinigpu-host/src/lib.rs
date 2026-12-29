pub mod abr;
pub mod cuda_dispatcher;
pub mod dbus_bridge;
pub mod file_bridge;
pub mod frame_arbiter;
pub mod helios_present;
pub mod hyperion_bridge;
pub mod nvenc_encoder;
pub mod rfb_bridge;
pub mod server;
pub mod spice_audio;
pub mod thumbnail;
pub mod usb_bridge;
pub mod vaapi_encoder;
pub mod vk_dispatcher;
pub mod vulkan_dmabuf;
pub mod vulkan_engine;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_modules_expose_expected_defaults() {
        assert!(frame_arbiter::HPRS_OVERRIDE_LEASE.as_secs() >= 1);
        assert_eq!(helios_present::HELIOS_PRESENT_MAGIC, *b"HPRS");
        assert!(vulkan_engine::DEFAULT_HOST_VRAM_RESERVE_MB > 0);
    }
}
