//! Vulkan DMA-BUF importer for zero-timer QEMU `-display dbus,gl=on` GPU scanouts.
//!
//! Imports `virtio-vga-gl` DMA-BUF file descriptors directly on the host GPU using
//! `VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf` +
//! `VK_EXT_image_drm_format_modifier`, supporting both linear and NVIDIA block-linear
//! tiled DRM modifiers, and copies into a persistent host-visible staging buffer (~0.4ms at 1080p).

use ash::khr::external_memory_fd;
use ash::vk;
use log::{debug, info, warn};
use std::ffi::CStr;
use std::os::unix::io::RawFd;

// Common DRM FourCC formats emitted by QEMU virtio-vga-gl / EGL
const DRM_FORMAT_XRGB8888: u32 = u32::from_le_bytes(*b"XR24");
const DRM_FORMAT_ARGB8888: u32 = u32::from_le_bytes(*b"AR24");
const DRM_FORMAT_XBGR8888: u32 = u32::from_le_bytes(*b"XB24");
const DRM_FORMAT_ABGR8888: u32 = u32::from_le_bytes(*b"AB24");
const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

struct StagingBuffer {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *const u8,
    width: u32,
    height: u32,
    _cached: bool,
}

struct ImportedScanout {
    image: vk::Image,
    memory: vk::DeviceMemory,
    width: u32,
    height: u32,
    y0_top: bool,
    swap_rb: bool,
}

unsafe impl Send for ImportedScanout {}
unsafe impl Sync for ImportedScanout {}

pub struct VulkanDmabufImporter {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    ext_mem_fd: external_memory_fd::Device,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    qf_index: u32,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    staging: Option<StagingBuffer>,
    current: Option<ImportedScanout>,
}

unsafe impl Send for VulkanDmabufImporter {}
unsafe impl Sync for VulkanDmabufImporter {}

impl VulkanDmabufImporter {
    pub fn new(gpu_index: u32) -> Result<Self, String> {
        let entry = unsafe { ash::Entry::load().map_err(|e| format!("Vulkan load: {e}"))? };
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"infinigpu-dmabuf")
            .api_version(vk::make_api_version(0, 1, 2, 0));
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe {
            entry
                .create_instance(&create_info, None)
                .map_err(|e| format!("vkCreateInstance: {e}"))?
        };

        let phys_devs = unsafe {
            instance
                .enumerate_physical_devices()
                .map_err(|e| format!("enumerate_physical_devices: {e}"))?
        };
        let phys = *phys_devs
            .get(gpu_index as usize)
            .or_else(|| phys_devs.first())
            .ok_or_else(|| "no Vulkan physical devices found".to_string())?;

        let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };
        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(phys) };
        let qf_index = qf_props
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::TRANSFER))
            .or_else(|| {
                qf_props
                    .iter()
                    .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            })
            .ok_or_else(|| "no transfer/graphics queue family".to_string())?
            as u32;

        // Verify required DMA-BUF extensions exist.
        let avail = unsafe {
            instance
                .enumerate_device_extension_properties(phys)
                .map_err(|e| format!("enumerate_device_extension_properties: {e}"))?
        };
        let has_ext = |name: &CStr| {
            avail.iter().any(|p| {
                let ext_name = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
                ext_name == name
            })
        };
        let req_exts: &[&CStr] = &[
            ash::khr::external_memory_fd::NAME,
            ash::ext::external_memory_dma_buf::NAME,
            ash::ext::image_drm_format_modifier::NAME,
        ];
        for ext in req_exts {
            if !has_ext(ext) {
                unsafe { instance.destroy_instance(None) };
                return Err(format!("missing Vulkan extension {:?}", ext));
            }
        }
        let ext_ptrs: Vec<*const i8> = req_exts.iter().map(|e| e.as_ptr()).collect();

        let priorities = [1.0f32];
        let q_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qf_index)
            .queue_priorities(&priorities)];
        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_info)
            .enabled_extension_names(&ext_ptrs);
        let device = unsafe {
            instance
                .create_device(phys, &dev_info, None)
                .map_err(|e| format!("vkCreateDevice: {e}"))?
        };
        let ext_mem_fd = external_memory_fd::Device::new(&instance, &device);
        let queue = unsafe { device.get_device_queue(qf_index, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(qf_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe {
            device
                .create_command_pool(&pool_info, None)
                .map_err(|e| format!("vkCreateCommandPool: {e}"))?
        };
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd_buf = unsafe {
            device
                .allocate_command_buffers(&alloc_info)
                .map_err(|e| format!("vkAllocateCommandBuffers: {e}"))?[0]
        };
        let fence_info = vk::FenceCreateInfo::default();
        let fence = unsafe {
            device
                .create_fence(&fence_info, None)
                .map_err(|e| format!("vkCreateFence: {e}"))?
        };

        Ok(Self {
            _entry: entry,
            instance,
            device,
            ext_mem_fd,
            mem_props,
            qf_index,
            queue,
            cmd_pool,
            cmd_buf,
            fence,
            staging: None,
            current: None,
        })
    }

    fn find_memory_type(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        for i in 0..self.mem_props.memory_type_count {
            let mt = self.mem_props.memory_types[i as usize];
            if (type_bits & (1 << i)) != 0 && mt.property_flags.contains(flags) {
                return Some(i);
            }
        }
        None
    }

    fn destroy_current(&mut self) {
        if let Some(cur) = self.current.take() {
            unsafe {
                self.device.destroy_image(cur.image, None);
                self.device.free_memory(cur.memory, None);
            }
        }
    }

    fn destroy_staging(&mut self) {
        if let Some(st) = self.staging.take() {
            unsafe {
                self.device.unmap_memory(st.mem);
                self.device.destroy_buffer(st.buf, None);
                self.device.free_memory(st.mem, None);
            }
        }
    }

    /// Imports a new DMA-BUF scanout fd from QEMU (`ScanoutDMABUF`).
    /// Takes ownership of a duplicated fd so caller's `ScanoutDMABUF` Drop can safely close its own fd.
    #[allow(clippy::too_many_arguments)]
    pub fn set_scanout(
        &mut self,
        raw_fd: RawFd,
        width: u32,
        height: u32,
        stride: u32,
        offset: u32,
        fourcc: u32,
        modifier: u64,
        y0_top: bool,
    ) -> Result<(), String> {
        self.destroy_current();
        if raw_fd < 0 || width == 0 || height == 0 {
            return Err("invalid DMA-BUF scanout parameters".into());
        }

        // Duplicate fd because vkAllocateMemory(ImportMemoryFdInfoKHR) takes ownership on success.
        let dup_fd = unsafe { libc::dup(raw_fd) };
        if dup_fd < 0 {
            return Err(format!("dup(dmabuf_fd) failed: {}", std::io::Error::last_os_error()));
        }

        let (vk_format, swap_rb) = match fourcc {
            DRM_FORMAT_XRGB8888 | DRM_FORMAT_ARGB8888 => (vk::Format::B8G8R8A8_UNORM, false),
            DRM_FORMAT_XBGR8888 | DRM_FORMAT_ABGR8888 => (vk::Format::R8G8B8A8_UNORM, true),
            other => {
                debug!("Unknown DMA-BUF fourcc 0x{other:08x}; defaulting to B8G8R8A8_UNORM");
                (vk::Format::B8G8R8A8_UNORM, false)
            }
        };

        let mut ext_img_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);

        let plane_layouts = [vk::SubresourceLayout {
            offset: offset as u64,
            size: 0,
            row_pitch: stride as u64,
            array_pitch: 0,
            depth_pitch: 0,
        }];
        let use_modifier = modifier != DRM_FORMAT_MOD_INVALID;
        let mut drm_mod_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
            .drm_format_modifier(modifier)
            .plane_layouts(&plane_layouts);

        let mut img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(if use_modifier {
                vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT
            } else {
                vk::ImageTiling::LINEAR
            })
            .usage(vk::ImageUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_img_info);
        if use_modifier {
            img_info = img_info.push_next(&mut drm_mod_info);
        }

        let image = match unsafe { self.device.create_image(&img_info, None) } {
            Ok(img) => img,
            Err(e) => {
                unsafe { libc::close(dup_fd) };
                return Err(format!("vkCreateImage(DMA-BUF mod=0x{modifier:x}): {e}"));
            }
        };

        let mem_reqs = unsafe { self.device.get_image_memory_requirements(image) };
        let fd_props = unsafe {
            let mut props = vk::MemoryFdPropertiesKHR::default();
            let res = self.ext_mem_fd.get_memory_fd_properties(
                vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                dup_fd,
                &mut props,
            );
            if let Err(e) = res {
                self.device.destroy_image(image, None);
                libc::close(dup_fd);
                return Err(format!("vkGetMemoryFdPropertiesKHR: {e}"));
            }
            props
        };

        let type_bits = mem_reqs.memory_type_bits & fd_props.memory_type_bits;
        let mem_type = self
            .find_memory_type(type_bits, vk::MemoryPropertyFlags::empty())
            .ok_or_else(|| {
                unsafe {
                    self.device.destroy_image(image, None);
                    libc::close(dup_fd);
                }
                "no compatible Vulkan memory type for DMA-BUF".to_string()
            })?;

        let mut import_info = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
            .fd(dup_fd);
        let mut ded_info = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(mem_type)
            .push_next(&mut import_info)
            .push_next(&mut ded_info);

        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    self.device.destroy_image(image, None);
                    libc::close(dup_fd);
                }
                return Err(format!("vkAllocateMemory(DMA-BUF): {e}"));
            }
        };
        if let Err(e) = unsafe { self.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                self.device.destroy_image(image, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("vkBindImageMemory(DMA-BUF): {e}"));
        }

        // Reuse persistent host-visible + HOST_CACHED staging buffer when dimensions match.
        // Without HOST_CACHED, CPU readback hits uncached write-combined memory over PCIe (~20-50ms).
        let needs_staging = self
            .staging
            .as_ref()
            .is_none_or(|s| s.width != width || s.height != height);
        if needs_staging {
            self.destroy_staging();
            let byte_size = (width as u64) * (height as u64) * 4;
            let buf_info = vk::BufferCreateInfo::default()
                .size(byte_size)
                .usage(vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let staging_buf = unsafe {
                self.device
                    .create_buffer(&buf_info, None)
                    .map_err(|e| format!("vkCreateBuffer(staging): {e}"))?
            };
            let buf_reqs = unsafe { self.device.get_buffer_memory_requirements(staging_buf) };
            let (staging_type, cached) = match self.find_memory_type(
                buf_reqs.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
            ) {
                Some(idx) => (idx, true),
                None => (
                    self.find_memory_type(
                        buf_reqs.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
                    .ok_or_else(|| "no HOST_VISIBLE staging memory type".to_string())?,
                    false,
                ),
            };
            let staging_alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(buf_reqs.size)
                .memory_type_index(staging_type);
            let staging_mem = unsafe {
                self.device
                    .allocate_memory(&staging_alloc, None)
                    .map_err(|e| format!("vkAllocateMemory(staging): {e}"))?
            };
            unsafe {
                self.device
                    .bind_buffer_memory(staging_buf, staging_mem, 0)
                    .map_err(|e| format!("vkBindBufferMemory(staging): {e}"))?;
            }
            let staging_ptr = unsafe {
                self.device
                    .map_memory(staging_mem, 0, byte_size, vk::MemoryMapFlags::empty())
                    .map_err(|e| format!("vkMapMemory(staging): {e}"))? as *const u8
            };
            info!(
                "Allocated DMA-BUF staging buffer {}x{} (cached={}, fourcc=0x{:08x}, swap_rb={}, mod=0x{:x}, y0_top={})",
                width, height, cached, fourcc, swap_rb, modifier, y0_top
            );
            self.staging = Some(StagingBuffer {
                buf: staging_buf,
                mem: staging_mem,
                ptr: staging_ptr,
                width,
                height,
                _cached: cached,
            });
        }

        debug!(
            "Imported QEMU DMA-BUF scanout {}x{} (stride={}, mod=0x{:x}, y0_top={})",
            width, height, stride, modifier, y0_top
        );
        self.current = Some(ImportedScanout {
            image,
            memory,
            width,
            height,
            y0_top,
            swap_rb,
        });
        Ok(())
    }

    /// Executes a GPU -> staging-buffer transfer of the active DMA-BUF scanout into `dst` (BGRA8).
    pub fn readback_bgra(&self, dst: &mut Vec<u8>) -> Result<(u16, u16), String> {
        let cur = self
            .current
            .as_ref()
            .ok_or_else(|| "no active DMA-BUF scanout".to_string())?;
        let st = self
            .staging
            .as_ref()
            .ok_or_else(|| "no active staging buffer".to_string())?;

        unsafe {
            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("reset_fences: {e}"))?;
            self.device
                .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {e}"))?;

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(self.cmd_buf, &begin_info)
                .map_err(|e| format!("begin_command_buffer: {e}"))?;

            let barrier = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                .dst_queue_family_index(self.qf_index)
                .image(cur.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );

            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(cur.width)
                .buffer_image_height(cur.height)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: cur.width,
                    height: cur.height,
                    depth: 1,
                });
            self.device.cmd_copy_image_to_buffer(
                self.cmd_buf,
                cur.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                st.buf,
                &[region],
            );

            // Release image back to GENERAL/EXTERNAL for QEMU's next virtio-vga-gl render.
            let release_barrier = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(self.qf_index)
                .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                .image(cur.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[release_barrier],
            );

            self.device
                .end_command_buffer(self.cmd_buf)
                .map_err(|e| format!("end_command_buffer: {e}"))?;

            let cmd_bufs = [self.cmd_buf];
            let submit = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
            self.device
                .queue_submit(self.queue, &[submit], self.fence)
                .map_err(|e| format!("queue_submit: {e}"))?;
            self.device
                .wait_for_fences(&[self.fence], true, 1_000_000_000)
                .map_err(|e| format!("wait_for_fences: {e}"))?;
        }

        let w = cur.width as usize;
        let h = cur.height as usize;
        let row_bytes = w * 4;
        let total = row_bytes * h;
        dst.resize(total, 0);

        let src = unsafe { std::slice::from_raw_parts(st.ptr, total) };
        // QEMU's virtio-vga-gl ScanoutDMABUF reports OpenGL-origin y0_top opposite to
        // Vulkan's linear row-0-at-top layout after vkCmdCopyImageToBuffer.
        let flip_y = cur.y0_top;
        let swap_rb = cur.swap_rb;
        if !flip_y && !swap_rb {
            dst.copy_from_slice(src);
        } else {
            let n_threads = if w * h >= 640 * 480 {
                std::thread::available_parallelism()
                    .map(|n| n.get().clamp(1, 8))
                    .unwrap_or(1)
            } else {
                1
            };
            let copy_rows = |dst_start_row: usize, dst_chunk: &mut [u8]| {
                let rows = dst_chunk.len() / row_bytes;
                for i in 0..rows {
                    let row = dst_start_row + i;
                    let src_row = if flip_y { h - 1 - row } else { row };
                    let s = &src[src_row * row_bytes..(src_row + 1) * row_bytes];
                    let d = &mut dst_chunk[i * row_bytes..(i + 1) * row_bytes];
                    if !swap_rb {
                        d.copy_from_slice(s);
                    } else {
                        for (sp, dp) in s.as_chunks::<4>().0.iter().zip(d.as_chunks_mut::<4>().0.iter_mut()) {
                            dp[0] = sp[2]; // B <- R
                            dp[1] = sp[1]; // G
                            dp[2] = sp[0]; // R <- B
                            dp[3] = sp[3]; // A
                        }
                    }
                }
            };
            if n_threads <= 1 || h < 64 {
                copy_rows(0, dst);
            } else {
                let rows_per_chunk = h.div_ceil(n_threads);
                let chunk_bytes = rows_per_chunk * row_bytes;
                std::thread::scope(|s| {
                    for (idx, dst_chunk) in dst.chunks_mut(chunk_bytes).enumerate() {
                        let start_row = idx * rows_per_chunk;
                        s.spawn(move || copy_rows(start_row, dst_chunk));
                    }
                });
            }
        }

        Ok((cur.width as u16, cur.height as u16))
    }
}

impl Drop for VulkanDmabufImporter {
    fn drop(&mut self) {
        self.destroy_current();
        self.destroy_staging();
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
        warn!("VulkanDmabufImporter dropped");
    }
}
