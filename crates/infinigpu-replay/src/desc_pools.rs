//! Persistent `VkDescriptorPool`s, `vkResetDescriptorPool`'d at frame start and allocated from
//! during the frame. A pool that runs out mid-frame is **not** reset; the arena spills to the
//! next pool. Resetting mid-batch would invalidate the sets earlier segments of the batch had
//! already allocated. See the block comment in `lib.rs` above [`FrameDescriptors`] for the
//! full per-frame lifecycle context.

use ash::vk;

/// Persistent descriptor pools recycled per frame — see the block comment above.
#[derive(Default)]
pub(super) struct DescPools {
    pub(super) pools: Vec<vk::DescriptorPool>,
    /// The pool being allocated from. Advances on `OUT_OF_POOL_MEMORY`; returns to 0 **only** at
    /// frame start, where nothing is recorded and the previous submit's fence is waited.
    pub(super) cur: usize,
    /// Requests served from the arena / requests handed to the per-segment fallback.
    pub(super) served: u64,
    pub(super) fell_back: u64,
}

impl DescPools {
    /// # Safety
    /// `dev` must be the owning device and no submit referencing sets from these pools may still be
    /// in flight.
    pub(super) unsafe fn destroy(&mut self, dev: &ash::Device) {
        for p in self.pools.drain(..) {
            dev.destroy_descriptor_pool(p, None); // frees every set allocated from it
        }
        self.cur = 0;
    }
}