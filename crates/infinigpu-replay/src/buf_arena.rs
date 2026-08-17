//! Persistent, permanently-mapped host-visible storage for a submit's UBO/SSBO bytes.
//!
//! Carrier of [`BufArena`] and its backing [`BufChunk`]s. The arena is bump-allocated out of
//! fixed-size chunks (each `vk::Buffer` + `vk::DeviceMemory` + permanent `vkMapMemory` pointer)
//! so a frame's descriptor-writes can hand out suballocated ranges without per-segment Vulkan
//! calls. The seal buffer is shared across all UNIFORM_BUFFER descriptors that need a
//! deterministic zeros backing, and the contract around *why* the seal is sound lives in the
//! `seal` field's doc-comment.

use ash::vk;

/// One permanently-mapped host-visible buffer the arena bump-allocates out of.
pub(super) struct BufChunk {
    pub(super) buffer: vk::Buffer,
    pub(super) mem: vk::DeviceMemory,
    /// The persistent mapping, as a `usize` so the arena stays `Send` (a raw pointer is not).
    /// Valid for `size` bytes for the chunk's whole life.
    pub(super) ptr: usize,
    pub(super) size: u64,
    /// Bump cursor; zeroed at frame start.
    pub(super) used: u64,
}

/// Persistent, permanently-mapped host-visible storage for a submit's UBO/SSBO bytes — see the
/// block comment above.
#[derive(Default)]
pub(super) struct BufArena {
    pub(super) chunks: Vec<BufChunk>,
    pub(super) cur: usize,
    /// `max(minUniformBufferOffsetAlignment, minStorageBufferOffsetAlignment)`. Every suballocation
    /// starts on it because a `VkDescriptorBufferInfo::offset` must satisfy whichever of the two
    /// applies, and one arena serves both.
    pub(super) align: u64,
    /// 256 read-only zero bytes shared by every UNIFORM_BUFFER seal. A uniform buffer cannot be
    /// written by any shader stage, so one instance cannot be perturbed by the draws that read it
    /// and the deterministic zeros the seal exists to provide stay deterministic. A STORAGE seal
    /// deliberately does **not** share it — a shader may write a storage buffer.
    pub(super) seal: Option<(vk::Buffer, vk::DeviceMemory)>,
    /// Blocks suballocated from the arena / blocks handed to the per-segment fallback.
    pub(super) suballocs: u64,
    pub(super) fell_back: u64,
}

impl BufArena {
    /// # Safety
    /// `dev` must be the owning device and no submit referencing these buffers may still be in
    /// flight. Freeing mapped memory implicitly unmaps it, so the persistent mappings need no
    /// explicit `vkUnmapMemory`.
    pub(super) unsafe fn destroy(&mut self, dev: &ash::Device) {
        for c in self.chunks.drain(..) {
            dev.destroy_buffer(c.buffer, None);
            dev.free_memory(c.mem, None);
        }
        if let Some((b, m)) = self.seal.take() {
            dev.destroy_buffer(b, None);
            dev.free_memory(m, None);
        }
        self.cur = 0;
    }
}
