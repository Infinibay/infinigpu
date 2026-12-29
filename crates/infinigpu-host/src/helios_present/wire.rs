//! Exact HPRS (`Helios Present`) wire structs and little-endian codecs.
//!
//! Matched byte-for-byte with `helios-shm/src/layout/wire.rs` (Specs 04 §2.3–2.5 & 05 §4.3):
//! - `RegisterSwapchainImage` (152 B + optional `ExtraPlaneLayout`s + `SCM_RIGHTS` FDs)
//! - `PresentSlot` (64 B + optional VAAPI `sync_fd`) -> replies `PresentAck` (48 B)
//! - `UnregisterSurface` (24 B)

use std::mem::{align_of, offset_of, size_of};

pub const DEFAULT_HELIOS_PRESENT_SOCK: &str = "/run/helios/present.sock";

pub const HELIOS_PRESENT_MAGIC: [u8; 4] = *b"HPRS";

pub const HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE: u16 = 1;
pub const HPRS_MSG_PRESENT_SLOT: u16 = 2;
pub const HPRS_MSG_PRESENT_ACK: u16 = 3;
pub const HPRS_MSG_UNREGISTER_SURFACE: u16 = 4;
pub const HPRS_MSG_SET_CURSOR: u16 = 5;

pub const CURSOR_FLAG_VISIBLE: u16 = 1 << 0;
pub const MAX_HPRS_CURSOR_DIM: u16 = 128;

// RegisterSwapchainImage::flags bits
pub const REG_FLAG_OPAQUE_FD: u16 = 1 << 0;
pub const REG_FLAG_HAS_TIMELINE_SEM: u16 = 1 << 1;
pub const REG_FLAG_MULTI_PLANE: u16 = 1 << 2;
/// `RegisterSwapchainImage` carries a 16-byte `VkPhysicalDeviceIDProperties::deviceUUID` at offset 152 (total 168 B).
pub const REG_FLAG_HAS_DEVICE_UUID: u16 = 1 << 3;

// PresentSlot::flags bits
pub const PRESENT_FLAG_FORCE_IDR: u16 = 1 << 0;
pub const PRESENT_FLAG_RESIZE_PENDING: u16 = 1 << 1;
pub const PRESENT_FLAG_HAS_SYNC_FD: u16 = 1 << 2;
pub const PRESENT_FLAG_HDR10: u16 = 1 << 3;
/// Backward-compatible demote notification: guest switched back from `DirectZeroCopy` to
/// windowed `ReadbackShm`, asking `infinigpu-host` to release HPRS desktop override immediately.
pub const PRESENT_FLAG_DEMOTE_DESKTOP: u16 = 1 << 4;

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
    /// Exact Vulkan `VkPhysicalDeviceIDProperties::deviceUUID` of the physical GPU owning this
    /// swapchain (all zeroes when omitted by legacy 152-byte clients).
    pub device_uuid: [u8; 16],
}

const _: () = {
    assert!(size_of::<RegisterSwapchainImage>() == 168);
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
    assert!(offset_of!(RegisterSwapchainImage, device_uuid) == 152);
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
pub(super) fn read_u16_le(b: &[u8], off: usize) -> u16 {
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
    pub const LEGACY_SIZE: usize = 152;

    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < Self::LEGACY_SIZE {
            return None;
        }
        let flags = read_u16_le(b, 6);
        let has_uuid = (flags & REG_FLAG_HAS_DEVICE_UUID) != 0;
        if has_uuid && b.len() < Self::SIZE {
            return None;
        }
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&b[0..4]);
        let mut vm_id = [0u8; 64];
        vm_id.copy_from_slice(&b[16..80]);
        let mut pad_stride = [0u8; 3];
        pad_stride.copy_from_slice(&b[125..128]);
        let mut device_uuid = [0u8; 16];
        if b.len() >= Self::SIZE && (has_uuid || (flags & REG_FLAG_MULTI_PLANE) == 0) {
            device_uuid.copy_from_slice(&b[152..168]);
        }
        Some(Self {
            magic,
            msg_type: read_u16_le(b, 4),
            flags,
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
            device_uuid,
        })
    }

    /// Byte offset where trailing `ExtraPlaneLayout` records begin for this packet.
    pub const fn extra_planes_offset(&self) -> usize {
        if (self.flags & REG_FLAG_HAS_DEVICE_UUID) != 0 {
            Self::SIZE
        } else {
            Self::LEGACY_SIZE
        }
    }

    /// Returns `Some(device_uuid)` if a non-zero Vulkan physical device UUID was provided.
    pub fn device_uuid_opt(&self) -> Option<[u8; 16]> {
        if self.device_uuid.iter().any(|&b| b != 0) {
            Some(self.device_uuid)
        } else {
            None
        }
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
        b[152..168].copy_from_slice(&self.device_uuid);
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

/// Header for `HPRS_MSG_SET_CURSOR` (msg_type = 5), immediately followed in the same
/// `SOCK_SEQPACKET` datagram by `width * height * 4` bytes of `RGBA8` pixels when
/// `(flags & CURSOR_FLAG_VISIBLE) != 0`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SetCursorHeader {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub flags: u16,
    pub vm_id_hash: u64,
    pub surface_id: u64,
    pub width: u16,
    pub height: u16,
    pub hotspot_x: u16,
    pub hotspot_y: u16,
}

const _: () = {
    assert!(size_of::<SetCursorHeader>() == 32);
    assert!(align_of::<SetCursorHeader>() == 8);
    assert!(offset_of!(SetCursorHeader, magic) == 0);
    assert!(offset_of!(SetCursorHeader, msg_type) == 4);
    assert!(offset_of!(SetCursorHeader, flags) == 6);
    assert!(offset_of!(SetCursorHeader, vm_id_hash) == 8);
    assert!(offset_of!(SetCursorHeader, surface_id) == 16);
    assert!(offset_of!(SetCursorHeader, width) == 24);
    assert!(offset_of!(SetCursorHeader, height) == 26);
    assert!(offset_of!(SetCursorHeader, hotspot_x) == 28);
    assert!(offset_of!(SetCursorHeader, hotspot_y) == 30);
};

impl SetCursorHeader {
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
            width: read_u16_le(b, 24),
            height: read_u16_le(b, 26),
            hotspot_x: read_u16_le(b, 28),
            hotspot_y: read_u16_le(b, 30),
        })
    }

    pub fn to_le_bytes(&self) -> [u8; Self::SIZE] {
        let mut b = [0u8; Self::SIZE];
        b[0..4].copy_from_slice(&self.magic);
        b[4..6].copy_from_slice(&self.msg_type.to_le_bytes());
        b[6..8].copy_from_slice(&self.flags.to_le_bytes());
        b[8..16].copy_from_slice(&self.vm_id_hash.to_le_bytes());
        b[16..24].copy_from_slice(&self.surface_id.to_le_bytes());
        b[24..26].copy_from_slice(&self.width.to_le_bytes());
        b[26..28].copy_from_slice(&self.height.to_le_bytes());
        b[28..30].copy_from_slice(&self.hotspot_x.to_le_bytes());
        b[30..32].copy_from_slice(&self.hotspot_y.to_le_bytes());
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_swapchain_image_roundtrip_legacy_and_uuid() {
        let mut vm_id = [0u8; 64];
        vm_id[..5].copy_from_slice(b"vm-42");
        let uuid = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let reg = RegisterSwapchainImage {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
            flags: REG_FLAG_OPAQUE_FD | REG_FLAG_HAS_TIMELINE_SEM | REG_FLAG_HAS_DEVICE_UUID,
            vm_id_hash: 0x1122_3344_5566_7788,
            vm_id,
            surface_id: 7,
            image_index: 2,
            width: 2560,
            height: 1440,
            vk_format: 44,
            drm_fourcc: 0x3432_5258,
            _pad_fourcc: 0,
            drm_modifier: 0x0300_0000_0000_0001,
            stride: 10240,
            plane_count: 1,
            _pad_stride: [0; 3],
            offset: 4096,
            allocation_size: 16 * 1024 * 1024,
            memory_type_index: 0,
            gpu_index: 1,
            device_uuid: uuid,
        };
        let bytes = reg.to_le_bytes();
        assert_eq!(bytes.len(), RegisterSwapchainImage::SIZE);
        let dec = RegisterSwapchainImage::from_le_bytes(&bytes).unwrap();
        assert_eq!(dec, reg);
        assert_eq!(dec.vm_id_str(), "vm-42");
        assert_eq!(dec.device_uuid_opt(), Some(uuid));
        assert_eq!(dec.extra_planes_offset(), RegisterSwapchainImage::SIZE);

        // Missing UUID bytes when REG_FLAG_HAS_DEVICE_UUID is set -> None
        assert!(RegisterSwapchainImage::from_le_bytes(&bytes[..RegisterSwapchainImage::LEGACY_SIZE]).is_none());

        // Legacy 152-byte packet without UUID flag decodes cleanly with zeroed UUID
        let mut legacy = reg;
        legacy.flags = REG_FLAG_OPAQUE_FD;
        legacy.device_uuid = [0; 16];
        let legacy_bytes = legacy.to_le_bytes();
        let dec_legacy =
            RegisterSwapchainImage::from_le_bytes(&legacy_bytes[..RegisterSwapchainImage::LEGACY_SIZE])
                .unwrap();
        assert_eq!(dec_legacy.device_uuid_opt(), None);
        assert_eq!(dec_legacy.extra_planes_offset(), RegisterSwapchainImage::LEGACY_SIZE);

        // Truncated below legacy size -> None
        assert!(RegisterSwapchainImage::from_le_bytes(&legacy_bytes[..100]).is_none());
    }

    #[test]
    fn wire_packets_roundtrip_and_truncation() {
        let ep = ExtraPlaneLayout {
            offset: 8192,
            stride: 2048,
            _pad: 0,
        };
        assert_eq!(ExtraPlaneLayout::from_le_bytes(&ep.to_le_bytes()), Some(ep));
        assert!(ExtraPlaneLayout::from_le_bytes(&[0u8; 8]).is_none());

        let ps = PresentSlot {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_PRESENT_SLOT,
            flags: PRESENT_FLAG_FORCE_IDR | PRESENT_FLAG_HDR10,
            vm_id_hash: 99,
            surface_id: 5,
            image_index: 1,
            reserved: 0,
            wait_timeline_value: 10,
            signal_timeline_value: 11,
            present_id: 1234,
            guest_submit_ns: 999_999,
        };
        assert_eq!(PresentSlot::from_le_bytes(&ps.to_le_bytes()), Some(ps));
        assert!(PresentSlot::from_le_bytes(&[0u8; 32]).is_none());

        let ack = PresentAck {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_PRESENT_ACK,
            status: PRESENT_ACK_STATUS_OK,
            surface_id: 5,
            image_index: 1,
            encoder_queue_depth: 2,
            present_id: 1234,
            encode_complete_ns: 1_234_567,
            target_refresh_mhz: 120_000,
            reserved: PRESENT_ACK_RESERVED_CLIENT_VRR,
        };
        assert_eq!(PresentAck::from_le_bytes(&ack.to_le_bytes()), Some(ack));
        assert!(PresentAck::from_le_bytes(&[0u8; 16]).is_none());

        let unreg = UnregisterSurface {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_UNREGISTER_SURFACE,
            flags: 0,
            vm_id_hash: 99,
            surface_id: 5,
        };
        assert_eq!(
            UnregisterSurface::from_le_bytes(&unreg.to_le_bytes()),
            Some(unreg)
        );
        assert!(UnregisterSurface::from_le_bytes(&[0u8; 12]).is_none());

        let cur = SetCursorHeader {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_SET_CURSOR,
            flags: CURSOR_FLAG_VISIBLE,
            vm_id_hash: 99,
            surface_id: 5,
            width: 32,
            height: 32,
            hotspot_x: 4,
            hotspot_y: 8,
        };
        assert_eq!(SetCursorHeader::from_le_bytes(&cur.to_le_bytes()), Some(cur));
        assert!(SetCursorHeader::from_le_bytes(&[0u8; 16]).is_none());
    }
}
