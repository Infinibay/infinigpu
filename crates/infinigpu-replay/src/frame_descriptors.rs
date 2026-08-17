//! Per-submit descriptor plumbing: the [`FrameDescriptors`] aggregate + the [`TexSlot`] view
//! that locates where a forwarded texture lands inside one descriptor set.
//!
//! Carved out of `lib.rs` so the descriptor-allocation surface lives next to [`DescPools`] (still in
//! `lib.rs` until its own Step) and so a single descriptor-write helper module can depend on it
//! without dragging in the 21k-line replay core.

use ash::vk;

use crate::{StorageGpu, TextureGpu, UniformGpu};

/// All descriptor-side resources one recorded frame's command buffer keeps alive — see the block
/// comment above.
pub(super) struct FrameDescriptors {
    pub(super) pool: vk::DescriptorPool,
    /// One set per index the pipeline layout declares, `sets[i]` being set `i` — bound in a single
    /// `cmd_bind_descriptor_sets` at `first_set = 0`. Index gaps hold a set from the shared EMPTY
    /// layout so the run stays contiguous.
    pub(super) sets: Vec<vk::DescriptorSet>,
    pub(super) ubos: Vec<UniformGpu>,
    pub(super) ssbo: Option<StorageGpu>,
    pub(super) tex: Vec<TextureGpu>,
}

/// Where one forwarded texture lands, resolved from the shaders' own declarations: the descriptor set
/// it is written into, its binding, and which of the two write shapes that binding wants — ONE
/// `COMBINED_IMAGE_SAMPLER` (what zink declares) or the historical `SAMPLED_IMAGE@binding` +
/// `SAMPLER@binding + 1` pair (what the naga material shaders and DXVK declare).
#[derive(Clone, Copy)]
pub(super) struct TexSlot {
    pub(super) set: vk::DescriptorSet,
    pub(super) binding: u32,
    /// Array element inside `binding` — the write's `dstArrayElement` (ABI 0.35). `0` for a plain
    /// declaration, which is what every write was before arrays could be carried.
    pub(super) element: u32,
    pub(super) combined: bool,
}

impl FrameDescriptors {
    /// # Safety
    /// `dev` must be the owning device and no submit referencing these objects may still be in flight.
    pub(super) unsafe fn destroy(&self, dev: &ash::Device) {
        if self.pool != vk::DescriptorPool::null() {
            dev.destroy_descriptor_pool(self.pool, None); // frees the set
        }
        for u in &self.ubos {
            u.destroy(dev);
        }
        if let Some(s) = &self.ssbo {
            s.destroy(dev);
        }
        for t in &self.tex {
            t.destroy(dev);
        }
    }
}
