//! Local zero-RTT `VkCommandBuffer` recorder.
//!
//! `VkCommandPool` and `VkCommandBuffer` live entirely in guest RAM until
//! `vkQueueSubmit` / `vkQueueSubmit2`, which flushes the recorded `Vec<VkCmd>`
//! to `infinigpu-host` in a single binary RPC.

use crate::ffi_guard;
use crate::vk_types::*;
use infinigpu_proto::vk_rpc::{self, VkCmd};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use vk::Handle;

/// Dispatchable `VkCommandBuffer` handle. Offset 0 MUST be `ICD_LOADER_MAGIC`.
#[repr(C)]
pub(crate) struct IcdCommandBuffer {
    pub(crate) loader_magic: usize,
    pub(crate) pool_id: u64,
    pub(crate) level: vk::CommandBufferLevel,
    state: Mutex<CmdBufState>,
}

#[derive(Default)]
struct CmdBufState {
    recording: bool,
    commands: Vec<VkCmd>,
}

impl IcdCommandBuffer {
    fn new(pool_id: u64, level: vk::CommandBufferLevel) -> Self {
        Self {
            loader_magic: ICD_LOADER_MAGIC,
            pool_id,
            level,
            state: Mutex::new(CmdBufState::default()),
        }
    }

    pub(crate) fn begin(&self) {
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        s.commands.clear();
        s.recording = true;
    }

    pub(crate) fn end(&self) {
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        s.recording = false;
    }

    pub(crate) fn reset(&self, release_resources: bool) {
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        s.recording = false;
        s.commands.clear();
        if release_resources {
            s.commands.shrink_to_fit();
        }
    }

    #[inline]
    pub(crate) fn push(&self, cmd: VkCmd) {
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if s.recording {
            s.commands.push(cmd);
        }
    }

    pub(crate) fn clone_commands(&self) -> Vec<VkCmd> {
        let s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        s.commands.clone()
    }
}

pub(crate) struct CommandPoolManager {
    next_pool_id: AtomicU64,
    pools: Mutex<HashMap<u64, HashSet<usize>>>,
}

impl CommandPoolManager {
    pub(crate) fn new() -> Self {
        Self {
            next_pool_id: AtomicU64::new(1),
            pools: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn create_pool(&self) -> u64 {
        let id = self.next_pool_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.pools.lock().unwrap_or_else(|p| p.into_inner());
        guard.insert(id, HashSet::new());
        id
    }

    pub(crate) fn destroy_pool(&self, pool_id: u64) {
        let ptrs = {
            let mut guard = self.pools.lock().unwrap_or_else(|p| p.into_inner());
            guard.remove(&pool_id)
        };
        if let Some(set) = ptrs {
            for addr in set {
                // SAFETY: Every pointer in `set` was created via `Box::into_raw` and removed from the map.
                unsafe {
                    drop(Box::from_raw(addr as *mut IcdCommandBuffer));
                }
            }
        }
    }

    pub(crate) fn reset_pool(&self, pool_id: u64, release_resources: bool) {
        let guard = self.pools.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(set) = guard.get(&pool_id) {
            for &addr in set {
                // SAFETY: Pointer remains owned by `set` while `guard` is held.
                let cb = unsafe { &*(addr as *const IcdCommandBuffer) };
                cb.reset(release_resources);
            }
        }
    }

    pub(crate) fn allocate(
        &self,
        pool_id: u64,
        level: vk::CommandBufferLevel,
        count: usize,
    ) -> Result<Vec<vk::CommandBuffer>, vk::Result> {
        let mut guard = self.pools.lock().unwrap_or_else(|p| p.into_inner());
        let Some(set) = guard.get_mut(&pool_id) else {
            return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        };
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let raw = Box::into_raw(Box::new(IcdCommandBuffer::new(pool_id, level)));
            set.insert(raw as usize);
            out.push(vk::CommandBuffer::from_raw(raw as u64));
        }
        Ok(out)
    }

    pub(crate) fn free(&self, pool_id: u64, buffers: &[vk::CommandBuffer]) {
        let mut to_drop = Vec::with_capacity(buffers.len());
        {
            let mut guard = self.pools.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(set) = guard.get_mut(&pool_id) {
                for &cb in buffers {
                    let addr = cb.as_raw() as usize;
                    if addr != 0 && set.remove(&addr) {
                        to_drop.push(addr);
                    }
                }
            }
        }
        for addr in to_drop {
            // SAFETY: Removed from owning pool set, allocated via `Box::into_raw`.
            unsafe {
                drop(Box::from_raw(addr as *mut IcdCommandBuffer));
            }
        }
    }
}

impl Drop for CommandPoolManager {
    fn drop(&mut self) {
        let guard = self.pools.get_mut().unwrap_or_else(|p| p.into_inner());
        for (_, set) in guard.drain() {
            for addr in set {
                // SAFETY: All remaining command buffers are owned exclusively by this manager.
                unsafe {
                    drop(Box::from_raw(addr as *mut IcdCommandBuffer));
                }
            }
        }
    }
}

#[inline]
pub(crate) unsafe fn cmd_buf_ref<'a>(cb: vk::CommandBuffer) -> Option<&'a IcdCommandBuffer> {
    let raw = cb.as_raw() as *const IcdCommandBuffer;
    if raw.is_null() {
        None
    } else {
        Some(&*raw)
    }
}

#[inline]
unsafe fn slice_from_raw<'a, T>(ptr: *const T, count: u32) -> &'a [T] {
    if count == 0 || ptr.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, count as usize)
    }
}

fn convert_rendering_attachment(
    a: &vk::RenderingAttachmentInfo<'_>,
    is_depth_stencil: bool,
) -> vk_rpc::VkRenderingAttachmentInfo {
    let clear_value = if is_depth_stencil {
        from_vk_clear_value_depth_stencil(a.clear_value)
    } else {
        from_vk_clear_value_color(a.clear_value)
    };
    vk_rpc::VkRenderingAttachmentInfo {
        image_view_id: a.image_view.as_raw(),
        image_layout: a.image_layout.as_raw(),
        resolve_mode: a.resolve_mode.as_raw(),
        resolve_image_view_id: a.resolve_image_view.as_raw(),
        resolve_image_layout: a.resolve_image_layout.as_raw(),
        load_op: a.load_op.as_raw(),
        store_op: a.store_op.as_raw(),
        clear_value,
    }
}

// ---------------------------------------------------------------------------
// Command buffer lifecycle entrypoints
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkBeginCommandBuffer(
    command_buffer: vk::CommandBuffer,
    _p_begin_info: *const vk::CommandBufferBeginInfo<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(cb) = cmd_buf_ref(command_buffer) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        cb.begin();
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEndCommandBuffer(command_buffer: vk::CommandBuffer) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(cb) = cmd_buf_ref(command_buffer) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        cb.end();
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkResetCommandBuffer(
    command_buffer: vk::CommandBuffer,
    flags: vk::CommandBufferResetFlags,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(cb) = cmd_buf_ref(command_buffer) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        cb.reset(flags.contains(vk::CommandBufferResetFlags::RELEASE_RESOURCES));
        vk::Result::SUCCESS
    })
}

// ---------------------------------------------------------------------------
// vkCmd* recording entrypoints
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdBindPipeline(
    command_buffer: vk::CommandBuffer,
    pipeline_bind_point: vk::PipelineBindPoint,
    pipeline: vk::Pipeline,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::BindPipeline {
                pipeline_bind_point: pipeline_bind_point.as_raw(),
                pipeline_id: pipeline.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdBindDescriptorSets(
    command_buffer: vk::CommandBuffer,
    pipeline_bind_point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    first_set: u32,
    descriptor_set_count: u32,
    p_descriptor_sets: *const vk::DescriptorSet,
    dynamic_offset_count: u32,
    p_dynamic_offsets: *const u32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let sets = slice_from_raw(p_descriptor_sets, descriptor_set_count)
                .iter()
                .map(|s| s.as_raw())
                .collect();
            let offsets = slice_from_raw(p_dynamic_offsets, dynamic_offset_count).to_vec();
            cb.push(VkCmd::BindDescriptorSets {
                pipeline_bind_point: pipeline_bind_point.as_raw(),
                layout_id: layout.as_raw(),
                first_set,
                descriptor_set_ids: sets,
                dynamic_offsets: offsets,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdPushConstants(
    command_buffer: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    stage_flags: vk::ShaderStageFlags,
    offset: u32,
    size: u32,
    p_values: *const c_void,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let data = slice_from_raw(p_values as *const u8, size).to_vec();
            cb.push(VkCmd::PushConstants {
                layout_id: layout.as_raw(),
                stage_flags: stage_flags.as_raw(),
                offset,
                data,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdDispatch(
    command_buffer: vk::CommandBuffer,
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::Dispatch {
                group_count_x,
                group_count_y,
                group_count_z,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdDispatchIndirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::DispatchIndirect {
                buffer_id: buffer.as_raw(),
                offset,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdCopyBuffer(
    command_buffer: vk::CommandBuffer,
    src_buffer: vk::Buffer,
    dst_buffer: vk::Buffer,
    region_count: u32,
    p_regions: *const vk::BufferCopy,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let regions = slice_from_raw(p_regions, region_count)
                .iter()
                .map(|r| vk_rpc::VkBufferCopy {
                    src_offset: r.src_offset,
                    dst_offset: r.dst_offset,
                    size: r.size,
                })
                .collect();
            cb.push(VkCmd::CopyBuffer {
                src_buffer_id: src_buffer.as_raw(),
                dst_buffer_id: dst_buffer.as_raw(),
                regions,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdCopyBuffer2(
    command_buffer: vk::CommandBuffer,
    p_copy_buffer_info: *const vk::CopyBufferInfo2<'_>,
) {
    ffi_guard((), || {
        if p_copy_buffer_info.is_null() {
            return;
        }
        let info = &*p_copy_buffer_info;
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let regions = slice_from_raw(info.p_regions, info.region_count)
                .iter()
                .map(|r| vk_rpc::VkBufferCopy {
                    src_offset: r.src_offset,
                    dst_offset: r.dst_offset,
                    size: r.size,
                })
                .collect();
            cb.push(VkCmd::CopyBuffer {
                src_buffer_id: info.src_buffer.as_raw(),
                dst_buffer_id: info.dst_buffer.as_raw(),
                regions,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdFillBuffer(
    command_buffer: vk::CommandBuffer,
    dst_buffer: vk::Buffer,
    dst_offset: vk::DeviceSize,
    size: vk::DeviceSize,
    data: u32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::FillBuffer {
                dst_buffer_id: dst_buffer.as_raw(),
                dst_offset,
                size,
                data,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdUpdateBuffer(
    command_buffer: vk::CommandBuffer,
    dst_buffer: vk::Buffer,
    dst_offset: vk::DeviceSize,
    data_size: vk::DeviceSize,
    p_data: *const c_void,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let len = (data_size as usize).min(65536);
            let data = if len == 0 || p_data.is_null() {
                Vec::new()
            } else {
                std::slice::from_raw_parts(p_data as *const u8, len).to_vec()
            };
            cb.push(VkCmd::UpdateBuffer {
                dst_buffer_id: dst_buffer.as_raw(),
                dst_offset,
                data,
            });
        }
    });
}

fn convert_buffer_image_copy(r: &vk::BufferImageCopy) -> vk_rpc::VkBufferImageCopy {
    vk_rpc::VkBufferImageCopy {
        buffer_offset: r.buffer_offset,
        buffer_row_length: r.buffer_row_length,
        buffer_image_height: r.buffer_image_height,
        image_subresource: from_vk_subresource_layers(r.image_subresource),
        image_offset: from_vk_offset3d(r.image_offset),
        image_extent: from_vk_extent3d(r.image_extent),
    }
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdCopyBufferToImage(
    command_buffer: vk::CommandBuffer,
    src_buffer: vk::Buffer,
    dst_image: vk::Image,
    dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::BufferImageCopy,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let regions = slice_from_raw(p_regions, region_count)
                .iter()
                .map(convert_buffer_image_copy)
                .collect();
            cb.push(VkCmd::CopyBufferToImage {
                src_buffer_id: src_buffer.as_raw(),
                dst_image_id: dst_image.as_raw(),
                dst_image_layout: dst_image_layout.as_raw(),
                regions,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdCopyBufferToImage2(
    command_buffer: vk::CommandBuffer,
    p_info: *const vk::CopyBufferToImageInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        let info = &*p_info;
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let regions = slice_from_raw(info.p_regions, info.region_count)
                .iter()
                .map(|r| vk_rpc::VkBufferImageCopy {
                    buffer_offset: r.buffer_offset,
                    buffer_row_length: r.buffer_row_length,
                    buffer_image_height: r.buffer_image_height,
                    image_subresource: from_vk_subresource_layers(r.image_subresource),
                    image_offset: from_vk_offset3d(r.image_offset),
                    image_extent: from_vk_extent3d(r.image_extent),
                })
                .collect();
            cb.push(VkCmd::CopyBufferToImage {
                src_buffer_id: info.src_buffer.as_raw(),
                dst_image_id: info.dst_image.as_raw(),
                dst_image_layout: info.dst_image_layout.as_raw(),
                regions,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdCopyImageToBuffer(
    command_buffer: vk::CommandBuffer,
    src_image: vk::Image,
    src_image_layout: vk::ImageLayout,
    dst_buffer: vk::Buffer,
    region_count: u32,
    p_regions: *const vk::BufferImageCopy,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let regions = slice_from_raw(p_regions, region_count)
                .iter()
                .map(convert_buffer_image_copy)
                .collect();
            cb.push(VkCmd::CopyImageToBuffer {
                src_image_id: src_image.as_raw(),
                src_image_layout: src_image_layout.as_raw(),
                dst_buffer_id: dst_buffer.as_raw(),
                regions,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdCopyImageToBuffer2(
    command_buffer: vk::CommandBuffer,
    p_info: *const vk::CopyImageToBufferInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        let info = &*p_info;
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let regions = slice_from_raw(info.p_regions, info.region_count)
                .iter()
                .map(|r| vk_rpc::VkBufferImageCopy {
                    buffer_offset: r.buffer_offset,
                    buffer_row_length: r.buffer_row_length,
                    buffer_image_height: r.buffer_image_height,
                    image_subresource: from_vk_subresource_layers(r.image_subresource),
                    image_offset: from_vk_offset3d(r.image_offset),
                    image_extent: from_vk_extent3d(r.image_extent),
                })
                .collect();
            cb.push(VkCmd::CopyImageToBuffer {
                src_image_id: info.src_image.as_raw(),
                src_image_layout: info.src_image_layout.as_raw(),
                dst_buffer_id: info.dst_buffer.as_raw(),
                regions,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdCopyImage(
    command_buffer: vk::CommandBuffer,
    src_image: vk::Image,
    src_image_layout: vk::ImageLayout,
    dst_image: vk::Image,
    dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::ImageCopy,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let regions = slice_from_raw(p_regions, region_count)
                .iter()
                .map(|r| vk_rpc::VkImageCopy {
                    src_subresource: from_vk_subresource_layers(r.src_subresource),
                    src_offset: from_vk_offset3d(r.src_offset),
                    dst_subresource: from_vk_subresource_layers(r.dst_subresource),
                    dst_offset: from_vk_offset3d(r.dst_offset),
                    extent: from_vk_extent3d(r.extent),
                })
                .collect();
            cb.push(VkCmd::CopyImage {
                src_image_id: src_image.as_raw(),
                src_image_layout: src_image_layout.as_raw(),
                dst_image_id: dst_image.as_raw(),
                dst_image_layout: dst_image_layout.as_raw(),
                regions,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdCopyImage2(
    command_buffer: vk::CommandBuffer,
    p_info: *const vk::CopyImageInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        let info = &*p_info;
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let regions = slice_from_raw(info.p_regions, info.region_count)
                .iter()
                .map(|r| vk_rpc::VkImageCopy {
                    src_subresource: from_vk_subresource_layers(r.src_subresource),
                    src_offset: from_vk_offset3d(r.src_offset),
                    dst_subresource: from_vk_subresource_layers(r.dst_subresource),
                    dst_offset: from_vk_offset3d(r.dst_offset),
                    extent: from_vk_extent3d(r.extent),
                })
                .collect();
            cb.push(VkCmd::CopyImage {
                src_image_id: info.src_image.as_raw(),
                src_image_layout: info.src_image_layout.as_raw(),
                dst_image_id: info.dst_image.as_raw(),
                dst_image_layout: info.dst_image_layout.as_raw(),
                regions,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdBlitImage(
    command_buffer: vk::CommandBuffer,
    src_image: vk::Image,
    src_image_layout: vk::ImageLayout,
    dst_image: vk::Image,
    dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::ImageBlit,
    filter: vk::Filter,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let regions = slice_from_raw(p_regions, region_count)
                .iter()
                .map(|r| vk_rpc::VkImageBlit {
                    src_subresource: from_vk_subresource_layers(r.src_subresource),
                    src_offsets: [
                        from_vk_offset3d(r.src_offsets[0]),
                        from_vk_offset3d(r.src_offsets[1]),
                    ],
                    dst_subresource: from_vk_subresource_layers(r.dst_subresource),
                    dst_offsets: [
                        from_vk_offset3d(r.dst_offsets[0]),
                        from_vk_offset3d(r.dst_offsets[1]),
                    ],
                })
                .collect();
            cb.push(VkCmd::BlitImage {
                src_image_id: src_image.as_raw(),
                src_image_layout: src_image_layout.as_raw(),
                dst_image_id: dst_image.as_raw(),
                dst_image_layout: dst_image_layout.as_raw(),
                regions,
                filter: filter.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdBlitImage2(
    command_buffer: vk::CommandBuffer,
    p_info: *const vk::BlitImageInfo2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        let info = &*p_info;
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let regions = slice_from_raw(info.p_regions, info.region_count)
                .iter()
                .map(|r| vk_rpc::VkImageBlit {
                    src_subresource: from_vk_subresource_layers(r.src_subresource),
                    src_offsets: [
                        from_vk_offset3d(r.src_offsets[0]),
                        from_vk_offset3d(r.src_offsets[1]),
                    ],
                    dst_subresource: from_vk_subresource_layers(r.dst_subresource),
                    dst_offsets: [
                        from_vk_offset3d(r.dst_offsets[0]),
                        from_vk_offset3d(r.dst_offsets[1]),
                    ],
                })
                .collect();
            cb.push(VkCmd::BlitImage {
                src_image_id: info.src_image.as_raw(),
                src_image_layout: info.src_image_layout.as_raw(),
                dst_image_id: info.dst_image.as_raw(),
                dst_image_layout: info.dst_image_layout.as_raw(),
                regions,
                filter: info.filter.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdClearColorImage(
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    image_layout: vk::ImageLayout,
    p_color: *const vk::ClearColorValue,
    range_count: u32,
    p_ranges: *const vk::ImageSubresourceRange,
) {
    ffi_guard((), || {
        if p_color.is_null() {
            return;
        }
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let ranges = slice_from_raw(p_ranges, range_count)
                .iter()
                .copied()
                .map(from_vk_subresource_range)
                .collect();
            cb.push(VkCmd::ClearColorImage {
                image_id: image.as_raw(),
                image_layout: image_layout.as_raw(),
                color: from_vk_clear_color(*p_color),
                ranges,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdClearDepthStencilImage(
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    image_layout: vk::ImageLayout,
    p_depth_stencil: *const vk::ClearDepthStencilValue,
    range_count: u32,
    p_ranges: *const vk::ImageSubresourceRange,
) {
    ffi_guard((), || {
        if p_depth_stencil.is_null() {
            return;
        }
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let ranges = slice_from_raw(p_ranges, range_count)
                .iter()
                .copied()
                .map(from_vk_subresource_range)
                .collect();
            cb.push(VkCmd::ClearDepthStencilImage {
                image_id: image.as_raw(),
                image_layout: image_layout.as_raw(),
                depth_stencil: from_vk_clear_depth_stencil(*p_depth_stencil),
                ranges,
            });
        }
    });
}

#[allow(non_snake_case)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn vkCmdPipelineBarrier(
    command_buffer: vk::CommandBuffer,
    src_stage_mask: vk::PipelineStageFlags,
    dst_stage_mask: vk::PipelineStageFlags,
    dependency_flags: vk::DependencyFlags,
    memory_barrier_count: u32,
    p_memory_barriers: *const vk::MemoryBarrier<'_>,
    buffer_memory_barrier_count: u32,
    p_buffer_memory_barriers: *const vk::BufferMemoryBarrier<'_>,
    image_memory_barrier_count: u32,
    p_image_memory_barriers: *const vk::ImageMemoryBarrier<'_>,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let src_s = u64::from(src_stage_mask.as_raw());
            let dst_s = u64::from(dst_stage_mask.as_raw());
            let memory_barriers = slice_from_raw(p_memory_barriers, memory_barrier_count)
                .iter()
                .map(|b| vk_rpc::VkMemoryBarrier {
                    src_stage_mask: src_s,
                    src_access_mask: u64::from(b.src_access_mask.as_raw()),
                    dst_stage_mask: dst_s,
                    dst_access_mask: u64::from(b.dst_access_mask.as_raw()),
                })
                .collect();
            let buffer_memory_barriers =
                slice_from_raw(p_buffer_memory_barriers, buffer_memory_barrier_count)
                    .iter()
                    .map(|b| vk_rpc::VkBufferMemoryBarrier {
                        src_stage_mask: src_s,
                        src_access_mask: u64::from(b.src_access_mask.as_raw()),
                        dst_stage_mask: dst_s,
                        dst_access_mask: u64::from(b.dst_access_mask.as_raw()),
                        src_queue_family_index: b.src_queue_family_index,
                        dst_queue_family_index: b.dst_queue_family_index,
                        buffer_id: b.buffer.as_raw(),
                        offset: b.offset,
                        size: b.size,
                    })
                    .collect();
            let image_memory_barriers =
                slice_from_raw(p_image_memory_barriers, image_memory_barrier_count)
                    .iter()
                    .map(|b| vk_rpc::VkImageMemoryBarrier {
                        src_stage_mask: src_s,
                        src_access_mask: u64::from(b.src_access_mask.as_raw()),
                        dst_stage_mask: dst_s,
                        dst_access_mask: u64::from(b.dst_access_mask.as_raw()),
                        old_layout: b.old_layout.as_raw(),
                        new_layout: b.new_layout.as_raw(),
                        src_queue_family_index: b.src_queue_family_index,
                        dst_queue_family_index: b.dst_queue_family_index,
                        image_id: b.image.as_raw(),
                        subresource_range: from_vk_subresource_range(b.subresource_range),
                    })
                    .collect();
            cb.push(VkCmd::PipelineBarrier {
                src_stage_mask: src_s,
                dst_stage_mask: dst_s,
                dependency_flags: dependency_flags.as_raw(),
                memory_barriers,
                buffer_memory_barriers,
                image_memory_barriers,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdPipelineBarrier2(
    command_buffer: vk::CommandBuffer,
    p_dependency_info: *const vk::DependencyInfo<'_>,
) {
    ffi_guard((), || {
        if p_dependency_info.is_null() {
            return;
        }
        let dep = &*p_dependency_info;
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let mut agg_src = 0u64;
            let mut agg_dst = 0u64;
            let memory_barriers = slice_from_raw(dep.p_memory_barriers, dep.memory_barrier_count)
                .iter()
                .map(|b| {
                    agg_src |= b.src_stage_mask.as_raw();
                    agg_dst |= b.dst_stage_mask.as_raw();
                    vk_rpc::VkMemoryBarrier {
                        src_stage_mask: b.src_stage_mask.as_raw(),
                        src_access_mask: b.src_access_mask.as_raw(),
                        dst_stage_mask: b.dst_stage_mask.as_raw(),
                        dst_access_mask: b.dst_access_mask.as_raw(),
                    }
                })
                .collect();
            let buffer_memory_barriers =
                slice_from_raw(dep.p_buffer_memory_barriers, dep.buffer_memory_barrier_count)
                    .iter()
                    .map(|b| {
                        agg_src |= b.src_stage_mask.as_raw();
                        agg_dst |= b.dst_stage_mask.as_raw();
                        vk_rpc::VkBufferMemoryBarrier {
                            src_stage_mask: b.src_stage_mask.as_raw(),
                            src_access_mask: b.src_access_mask.as_raw(),
                            dst_stage_mask: b.dst_stage_mask.as_raw(),
                            dst_access_mask: b.dst_access_mask.as_raw(),
                            src_queue_family_index: b.src_queue_family_index,
                            dst_queue_family_index: b.dst_queue_family_index,
                            buffer_id: b.buffer.as_raw(),
                            offset: b.offset,
                            size: b.size,
                        }
                    })
                    .collect();
            let image_memory_barriers =
                slice_from_raw(dep.p_image_memory_barriers, dep.image_memory_barrier_count)
                    .iter()
                    .map(|b| {
                        agg_src |= b.src_stage_mask.as_raw();
                        agg_dst |= b.dst_stage_mask.as_raw();
                        vk_rpc::VkImageMemoryBarrier {
                            src_stage_mask: b.src_stage_mask.as_raw(),
                            src_access_mask: b.src_access_mask.as_raw(),
                            dst_stage_mask: b.dst_stage_mask.as_raw(),
                            dst_access_mask: b.dst_access_mask.as_raw(),
                            old_layout: b.old_layout.as_raw(),
                            new_layout: b.new_layout.as_raw(),
                            src_queue_family_index: b.src_queue_family_index,
                            dst_queue_family_index: b.dst_queue_family_index,
                            image_id: b.image.as_raw(),
                            subresource_range: from_vk_subresource_range(b.subresource_range),
                        }
                    })
                    .collect();
            cb.push(VkCmd::PipelineBarrier {
                src_stage_mask: agg_src,
                dst_stage_mask: agg_dst,
                dependency_flags: dep.dependency_flags.as_raw(),
                memory_barriers,
                buffer_memory_barriers,
                image_memory_barriers,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdBeginRenderPass(
    command_buffer: vk::CommandBuffer,
    p_render_pass_begin: *const vk::RenderPassBeginInfo<'_>,
    contents: vk::SubpassContents,
) {
    ffi_guard((), || {
        if p_render_pass_begin.is_null() {
            return;
        }
        let info = &*p_render_pass_begin;
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let clear_values = slice_from_raw(info.p_clear_values, info.clear_value_count)
                .iter()
                .copied()
                .map(from_vk_clear_value_color)
                .collect();
            cb.push(VkCmd::BeginRenderPass {
                render_pass_id: info.render_pass.as_raw(),
                framebuffer_id: info.framebuffer.as_raw(),
                render_area: from_vk_rect2d(info.render_area),
                clear_values,
                contents: contents.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdBeginRenderPass2(
    command_buffer: vk::CommandBuffer,
    p_render_pass_begin: *const vk::RenderPassBeginInfo<'_>,
    p_subpass_begin_info: *const vk::SubpassBeginInfo<'_>,
) {
    ffi_guard((), || {
        let contents = if p_subpass_begin_info.is_null() {
            vk::SubpassContents::INLINE
        } else {
            (*p_subpass_begin_info).contents
        };
        vkCmdBeginRenderPass(command_buffer, p_render_pass_begin, contents);
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdNextSubpass(
    command_buffer: vk::CommandBuffer,
    contents: vk::SubpassContents,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::NextSubpass {
                contents: contents.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdNextSubpass2(
    command_buffer: vk::CommandBuffer,
    p_subpass_begin_info: *const vk::SubpassBeginInfo<'_>,
    _p_subpass_end_info: *const vk::SubpassEndInfo<'_>,
) {
    ffi_guard((), || {
        let contents = if p_subpass_begin_info.is_null() {
            vk::SubpassContents::INLINE
        } else {
            (*p_subpass_begin_info).contents
        };
        vkCmdNextSubpass(command_buffer, contents);
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdEndRenderPass(command_buffer: vk::CommandBuffer) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::EndRenderPass);
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdEndRenderPass2(
    command_buffer: vk::CommandBuffer,
    _p_subpass_end_info: *const vk::SubpassEndInfo<'_>,
) {
    vkCmdEndRenderPass(command_buffer);
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdBeginRendering(
    command_buffer: vk::CommandBuffer,
    p_rendering_info: *const vk::RenderingInfo<'_>,
) {
    ffi_guard((), || {
        if p_rendering_info.is_null() {
            return;
        }
        let info = &*p_rendering_info;
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let color_attachments =
                slice_from_raw(info.p_color_attachments, info.color_attachment_count)
                    .iter()
                    .map(|a| convert_rendering_attachment(a, false))
                    .collect();
            let depth_attachment = if info.p_depth_attachment.is_null() {
                None
            } else {
                Some(convert_rendering_attachment(&*info.p_depth_attachment, true))
            };
            let stencil_attachment = if info.p_stencil_attachment.is_null() {
                None
            } else {
                Some(convert_rendering_attachment(
                    &*info.p_stencil_attachment,
                    true,
                ))
            };
            cb.push(VkCmd::BeginRendering {
                flags: info.flags.as_raw(),
                render_area: from_vk_rect2d(info.render_area),
                layer_count: info.layer_count,
                view_mask: info.view_mask,
                color_attachments,
                depth_attachment,
                stencil_attachment,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdEndRendering(command_buffer: vk::CommandBuffer) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::EndRendering);
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdBindVertexBuffers(
    command_buffer: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    p_buffers: *const vk::Buffer,
    p_offsets: *const vk::DeviceSize,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let buffer_ids = slice_from_raw(p_buffers, binding_count)
                .iter()
                .map(|b| b.as_raw())
                .collect();
            let offsets = slice_from_raw(p_offsets, binding_count).to_vec();
            cb.push(VkCmd::BindVertexBuffers {
                first_binding,
                buffer_ids,
                offsets,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdBindVertexBuffers2(
    command_buffer: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    p_buffers: *const vk::Buffer,
    p_offsets: *const vk::DeviceSize,
    _p_sizes: *const vk::DeviceSize,
    _p_strides: *const vk::DeviceSize,
) {
    vkCmdBindVertexBuffers(
        command_buffer,
        first_binding,
        binding_count,
        p_buffers,
        p_offsets,
    );
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdBindIndexBuffer(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    index_type: vk::IndexType,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::BindIndexBuffer {
                buffer_id: buffer.as_raw(),
                offset,
                index_type: index_type.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdDraw(
    command_buffer: vk::CommandBuffer,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdDrawIndexed(
    command_buffer: vk::CommandBuffer,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdDrawIndirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::DrawIndirect {
                buffer_id: buffer.as_raw(),
                offset,
                draw_count,
                stride,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdDrawIndexedIndirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::DrawIndexedIndirect {
                buffer_id: buffer.as_raw(),
                offset,
                draw_count,
                stride,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdSetViewport(
    command_buffer: vk::CommandBuffer,
    first_viewport: u32,
    viewport_count: u32,
    p_viewports: *const vk::Viewport,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let viewports = slice_from_raw(p_viewports, viewport_count)
                .iter()
                .copied()
                .map(from_vk_viewport)
                .collect();
            cb.push(VkCmd::SetViewport {
                first_viewport,
                viewports,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdSetScissor(
    command_buffer: vk::CommandBuffer,
    first_scissor: u32,
    scissor_count: u32,
    p_scissors: *const vk::Rect2D,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            let scissors = slice_from_raw(p_scissors, scissor_count)
                .iter()
                .copied()
                .map(from_vk_rect2d)
                .collect();
            cb.push(VkCmd::SetScissor {
                first_scissor,
                scissors,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdSetBlendConstants(
    command_buffer: vk::CommandBuffer,
    blend_constants: *const [f32; 4],
) {
    ffi_guard((), || {
        if blend_constants.is_null() {
            return;
        }
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::SetBlendConstants {
                constants: *blend_constants,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdSetLineWidth(
    command_buffer: vk::CommandBuffer,
    line_width: f32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::SetLineWidth { line_width });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdSetCullMode(
    command_buffer: vk::CommandBuffer,
    cull_mode: vk::CullModeFlags,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::SetCullMode {
                cull_mode: cull_mode.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdSetFrontFace(
    command_buffer: vk::CommandBuffer,
    front_face: vk::FrontFace,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::SetFrontFace {
                front_face: front_face.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdSetPrimitiveTopology(
    command_buffer: vk::CommandBuffer,
    primitive_topology: vk::PrimitiveTopology,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::SetPrimitiveTopology {
                primitive_topology: primitive_topology.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdSetDepthTestEnable(
    command_buffer: vk::CommandBuffer,
    depth_test_enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::SetDepthTestEnable {
                enable: depth_test_enable != vk::FALSE,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdSetDepthWriteEnable(
    command_buffer: vk::CommandBuffer,
    depth_write_enable: vk::Bool32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::SetDepthWriteEnable {
                enable: depth_write_enable != vk::FALSE,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdSetDepthCompareOp(
    command_buffer: vk::CommandBuffer,
    depth_compare_op: vk::CompareOp,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::SetDepthCompareOp {
                compare_op: depth_compare_op.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdResetQueryPool(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    first_query: u32,
    query_count: u32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::ResetQueryPool {
                query_pool_id: query_pool.as_raw(),
                first_query,
                query_count,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdBeginQuery(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
    flags: vk::QueryControlFlags,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::BeginQuery {
                query_pool_id: query_pool.as_raw(),
                query,
                flags: flags.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdEndQuery(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::EndQuery {
                query_pool_id: query_pool.as_raw(),
                query,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdWriteTimestamp(
    command_buffer: vk::CommandBuffer,
    pipeline_stage: vk::PipelineStageFlags,
    query_pool: vk::QueryPool,
    query: u32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::WriteTimestamp {
                pipeline_stage: u64::from(pipeline_stage.as_raw()),
                query_pool_id: query_pool.as_raw(),
                query,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdWriteTimestamp2(
    command_buffer: vk::CommandBuffer,
    stage: vk::PipelineStageFlags2,
    query_pool: vk::QueryPool,
    query: u32,
) {
    ffi_guard((), || {
        if let Some(cb) = cmd_buf_ref(command_buffer) {
            cb.push(VkCmd::WriteTimestamp {
                pipeline_stage: stage.as_raw(),
                query_pool_id: query_pool.as_raw(),
                query,
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCmdExecuteCommands(
    command_buffer: vk::CommandBuffer,
    command_buffer_count: u32,
    p_command_buffers: *const vk::CommandBuffer,
) {
    ffi_guard((), || {
        let Some(dst) = cmd_buf_ref(command_buffer) else {
            return;
        };
        for &src_handle in slice_from_raw(p_command_buffers, command_buffer_count) {
            if let Some(src) = cmd_buf_ref(src_handle) {
                if ptr::eq(dst, src) {
                    continue;
                }
                for cmd in src.clone_commands() {
                    dst.push(cmd);
                }
            }
        }
    });
}

pub(crate) fn get_device_proc_addr(name: &str) -> PfnVkVoidFunction {
    match name {
        "vkBeginCommandBuffer" => vkBeginCommandBuffer as *mut c_void,
        "vkEndCommandBuffer" => vkEndCommandBuffer as *mut c_void,
        "vkResetCommandBuffer" => vkResetCommandBuffer as *mut c_void,
        "vkCmdBindPipeline" => vkCmdBindPipeline as *mut c_void,
        "vkCmdBindDescriptorSets" => vkCmdBindDescriptorSets as *mut c_void,
        "vkCmdPushConstants" => vkCmdPushConstants as *mut c_void,
        "vkCmdDispatch" => vkCmdDispatch as *mut c_void,
        "vkCmdDispatchIndirect" => vkCmdDispatchIndirect as *mut c_void,
        "vkCmdCopyBuffer" => vkCmdCopyBuffer as *mut c_void,
        "vkCmdCopyBuffer2" | "vkCmdCopyBuffer2KHR" => vkCmdCopyBuffer2 as *mut c_void,
        "vkCmdFillBuffer" => vkCmdFillBuffer as *mut c_void,
        "vkCmdUpdateBuffer" => vkCmdUpdateBuffer as *mut c_void,
        "vkCmdCopyBufferToImage" => vkCmdCopyBufferToImage as *mut c_void,
        "vkCmdCopyBufferToImage2" | "vkCmdCopyBufferToImage2KHR" => {
            vkCmdCopyBufferToImage2 as *mut c_void
        }
        "vkCmdCopyImageToBuffer" => vkCmdCopyImageToBuffer as *mut c_void,
        "vkCmdCopyImageToBuffer2" | "vkCmdCopyImageToBuffer2KHR" => {
            vkCmdCopyImageToBuffer2 as *mut c_void
        }
        "vkCmdCopyImage" => vkCmdCopyImage as *mut c_void,
        "vkCmdCopyImage2" | "vkCmdCopyImage2KHR" => vkCmdCopyImage2 as *mut c_void,
        "vkCmdBlitImage" => vkCmdBlitImage as *mut c_void,
        "vkCmdBlitImage2" | "vkCmdBlitImage2KHR" => vkCmdBlitImage2 as *mut c_void,
        "vkCmdClearColorImage" => vkCmdClearColorImage as *mut c_void,
        "vkCmdClearDepthStencilImage" => vkCmdClearDepthStencilImage as *mut c_void,
        "vkCmdPipelineBarrier" => vkCmdPipelineBarrier as *mut c_void,
        "vkCmdPipelineBarrier2" | "vkCmdPipelineBarrier2KHR" => {
            vkCmdPipelineBarrier2 as *mut c_void
        }
        "vkCmdBeginRenderPass" => vkCmdBeginRenderPass as *mut c_void,
        "vkCmdBeginRenderPass2" | "vkCmdBeginRenderPass2KHR" => {
            vkCmdBeginRenderPass2 as *mut c_void
        }
        "vkCmdNextSubpass" => vkCmdNextSubpass as *mut c_void,
        "vkCmdNextSubpass2" | "vkCmdNextSubpass2KHR" => vkCmdNextSubpass2 as *mut c_void,
        "vkCmdEndRenderPass" => vkCmdEndRenderPass as *mut c_void,
        "vkCmdEndRenderPass2" | "vkCmdEndRenderPass2KHR" => vkCmdEndRenderPass2 as *mut c_void,
        "vkCmdBeginRendering" | "vkCmdBeginRenderingKHR" => vkCmdBeginRendering as *mut c_void,
        "vkCmdEndRendering" | "vkCmdEndRenderingKHR" => vkCmdEndRendering as *mut c_void,
        "vkCmdBindVertexBuffers" => vkCmdBindVertexBuffers as *mut c_void,
        "vkCmdBindVertexBuffers2" | "vkCmdBindVertexBuffers2EXT" => {
            vkCmdBindVertexBuffers2 as *mut c_void
        }
        "vkCmdBindIndexBuffer" => vkCmdBindIndexBuffer as *mut c_void,
        "vkCmdDraw" => vkCmdDraw as *mut c_void,
        "vkCmdDrawIndexed" => vkCmdDrawIndexed as *mut c_void,
        "vkCmdDrawIndirect" => vkCmdDrawIndirect as *mut c_void,
        "vkCmdDrawIndexedIndirect" => vkCmdDrawIndexedIndirect as *mut c_void,
        "vkCmdSetViewport" => vkCmdSetViewport as *mut c_void,
        "vkCmdSetScissor" => vkCmdSetScissor as *mut c_void,
        "vkCmdSetBlendConstants" => vkCmdSetBlendConstants as *mut c_void,
        "vkCmdSetLineWidth" => vkCmdSetLineWidth as *mut c_void,
        "vkCmdSetCullMode" | "vkCmdSetCullModeEXT" => vkCmdSetCullMode as *mut c_void,
        "vkCmdSetFrontFace" | "vkCmdSetFrontFaceEXT" => vkCmdSetFrontFace as *mut c_void,
        "vkCmdSetPrimitiveTopology" | "vkCmdSetPrimitiveTopologyEXT" => {
            vkCmdSetPrimitiveTopology as *mut c_void
        }
        "vkCmdSetDepthTestEnable" | "vkCmdSetDepthTestEnableEXT" => {
            vkCmdSetDepthTestEnable as *mut c_void
        }
        "vkCmdSetDepthWriteEnable" | "vkCmdSetDepthWriteEnableEXT" => {
            vkCmdSetDepthWriteEnable as *mut c_void
        }
        "vkCmdSetDepthCompareOp" | "vkCmdSetDepthCompareOpEXT" => {
            vkCmdSetDepthCompareOp as *mut c_void
        }
        "vkCmdResetQueryPool" => vkCmdResetQueryPool as *mut c_void,
        "vkCmdBeginQuery" => vkCmdBeginQuery as *mut c_void,
        "vkCmdEndQuery" => vkCmdEndQuery as *mut c_void,
        "vkCmdWriteTimestamp" => vkCmdWriteTimestamp as *mut c_void,
        "vkCmdWriteTimestamp2" | "vkCmdWriteTimestamp2KHR" => vkCmdWriteTimestamp2 as *mut c_void,
        "vkCmdExecuteCommands" => vkCmdExecuteCommands as *mut c_void,
        _ => ptr::null_mut(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_pool_lifecycle_and_recording_state_machine() {
        let mgr = CommandPoolManager::new();
        let pool_id = mgr.create_pool();
        assert!(pool_id >= 1);

        // Allocate 2 buffers (primary + secondary) and verify loader magic
        let prims = mgr
            .allocate(pool_id, vk::CommandBufferLevel::PRIMARY, 1)
            .unwrap();
        let secs = mgr
            .allocate(pool_id, vk::CommandBufferLevel::SECONDARY, 1)
            .unwrap();
        let prim = prims[0];
        let sec = secs[0];

        // Invalid pool id returns error
        assert_eq!(
            mgr.allocate(999_999, vk::CommandBufferLevel::PRIMARY, 1),
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
        );

        unsafe {
            assert_eq!(cmd_buf_ref(prim).unwrap().loader_magic, ICD_LOADER_MAGIC);
            assert!(cmd_buf_ref(vk::CommandBuffer::null()).is_none());

            // Null handles return ERROR_INITIALIZATION_FAILED
            assert_eq!(
                vkBeginCommandBuffer(vk::CommandBuffer::null(), ptr::null()),
                vk::Result::ERROR_INITIALIZATION_FAILED
            );
            assert_eq!(
                vkEndCommandBuffer(vk::CommandBuffer::null()),
                vk::Result::ERROR_INITIALIZATION_FAILED
            );
            assert_eq!(
                vkResetCommandBuffer(vk::CommandBuffer::null(), vk::CommandBufferResetFlags::empty()),
                vk::Result::ERROR_INITIALIZATION_FAILED
            );

            // Commands pushed while NOT recording are ignored
            vkCmdDispatch(prim, 1, 1, 1);
            assert!(cmd_buf_ref(prim).unwrap().clone_commands().is_empty());

            // Record into secondary buffer
            assert_eq!(vkBeginCommandBuffer(sec, ptr::null()), vk::Result::SUCCESS);
            vkCmdBindPipeline(sec, vk::PipelineBindPoint::COMPUTE, vk::Pipeline::from_raw(42));
            vkCmdDispatch(sec, 8, 4, 2);
            vkCmdSetLineWidth(sec, 2.0);
            vkCmdSetCullMode(sec, vk::CullModeFlags::BACK);
            vkCmdSetFrontFace(sec, vk::FrontFace::CLOCKWISE);
            vkCmdSetPrimitiveTopology(sec, vk::PrimitiveTopology::TRIANGLE_LIST);
            vkCmdSetDepthTestEnable(sec, vk::TRUE);
            vkCmdSetDepthWriteEnable(sec, vk::FALSE);
            vkCmdSetDepthCompareOp(sec, vk::CompareOp::LESS);
            assert_eq!(vkEndCommandBuffer(sec), vk::Result::SUCCESS);
            assert_eq!(cmd_buf_ref(sec).unwrap().clone_commands().len(), 9);

            // Record into primary buffer and execute secondary + self-reference guard
            assert_eq!(vkBeginCommandBuffer(prim, ptr::null()), vk::Result::SUCCESS);
            let push_data = [1u8, 2, 3, 4];
            vkCmdPushConstants(
                prim,
                vk::PipelineLayout::from_raw(10),
                vk::ShaderStageFlags::COMPUTE,
                0,
                4,
                push_data.as_ptr().cast(),
            );
            let vp = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: 640.0,
                height: 480.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            vkCmdSetViewport(prim, 0, 1, vp.as_ptr());
            let sc = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 640,
                    height: 480,
                },
            }];
            vkCmdSetScissor(prim, 0, 1, sc.as_ptr());
            vkCmdSetBlendConstants(prim, &[0.1, 0.2, 0.3, 0.4]);
            vkCmdDraw(prim, 3, 1, 0, 0);
            vkCmdDrawIndexed(prim, 6, 1, 0, 0, 0);
            let exec_list = [sec, prim]; // self-reference (`prim`) must be skipped safely
            vkCmdExecuteCommands(prim, exec_list.len() as u32, exec_list.as_ptr());
            assert_eq!(vkEndCommandBuffer(prim), vk::Result::SUCCESS);

            // 6 direct commands + 9 inlined from secondary = 15
            assert_eq!(cmd_buf_ref(prim).unwrap().clone_commands().len(), 15);

            // Reset single buffer
            assert_eq!(
                vkResetCommandBuffer(prim, vk::CommandBufferResetFlags::RELEASE_RESOURCES),
                vk::Result::SUCCESS
            );
            assert!(cmd_buf_ref(prim).unwrap().clone_commands().is_empty());

            // Reset entire pool clears secondary too
            mgr.reset_pool(pool_id, false);
            assert!(cmd_buf_ref(sec).unwrap().clone_commands().is_empty());
        }

        // Free one buffer and destroy pool (frees the other without leaking)
        mgr.free(pool_id, &[sec, vk::CommandBuffer::null()]);
        mgr.destroy_pool(pool_id);
    }

    #[test]
    fn get_device_proc_addr_resolves_core_khr_ext_and_rejects_unknown() {
        for name in [
            "vkBeginCommandBuffer",
            "vkEndCommandBuffer",
            "vkResetCommandBuffer",
            "vkCmdBindPipeline",
            "vkCmdDispatch",
            "vkCmdCopyBuffer2",
            "vkCmdCopyBuffer2KHR",
            "vkCmdPipelineBarrier2",
            "vkCmdPipelineBarrier2KHR",
            "vkCmdBeginRendering",
            "vkCmdBeginRenderingKHR",
            "vkCmdEndRendering",
            "vkCmdBindVertexBuffers2EXT",
            "vkCmdSetCullModeEXT",
            "vkCmdWriteTimestamp2KHR",
            "vkCmdExecuteCommands",
        ] {
            assert!(
                !get_device_proc_addr(name).is_null(),
                "expected non-null proc addr for {name}"
            );
        }
        assert!(get_device_proc_addr("vkCmdDoesNotExist").is_null());
    }
}
