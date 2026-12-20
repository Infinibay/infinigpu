//! Host-side Vulkan binary RPC command dispatcher (`infinigpu_proto::vk_rpc`).
//!
//! Each `GpuContext` owns at most one lazily-initialized [`VkContextState`] with its own
//! `ash::Device`, per-queue-family queues & command pools, and handle tables for every
//! Vulkan resource. All resources are destroyed in strict deterministic reverse order on
//! `DestroyContext` or when the guest TCP/TLS session disconnects.

use ash::vk;
use infinigpu_proto::vk_rpc::{
    self as rpc, PresentMode, VkCmd, VkRpcReq, VkRpcResp, SPIRV_MAGIC,
};
use infinigpu_proto::MAX_PAYLOAD_LEN;
use log::debug;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_void, CStr, CString};

/// Maximum response payload bytes we will allocate for `InvalidateMemory` / `GetQueryPoolResults`
/// (leaving headroom for the `vk_rpc` version, opcode, and length prefix).
const MAX_READBACK_BYTES: usize = MAX_PAYLOAD_LEN - 64;

/// Maximum swapchain dimension accepted from a guest.
const MAX_SWAPCHAIN_DIM: u32 = 16384;

/// Maximum swapchain image count.
const MAX_SWAPCHAIN_IMAGES: u32 = 16;

/// Extensions the dispatcher honestly supports when the underlying physical GPU also exposes them.
/// Notably `VK_KHR_buffer_device_address` is intentionally excluded until safe guest<->host
/// virtual address mapping exists.
const SUPPORTED_DEVICE_EXTENSIONS: &[&str] = &[
    "VK_KHR_swapchain",
    "VK_KHR_maintenance1",
    "VK_KHR_maintenance2",
    "VK_KHR_maintenance3",
    "VK_KHR_maintenance4",
    "VK_KHR_timeline_semaphore",
    "VK_KHR_dynamic_rendering",
    "VK_KHR_synchronization2",
    "VK_KHR_shader_float16_int8",
    "VK_KHR_8bit_storage",
    "VK_KHR_16bit_storage",
    "VK_KHR_storage_buffer_storage_class",
    "VK_KHR_scalar_block_layout",
    "VK_KHR_uniform_buffer_standard_layout",
    "VK_KHR_separate_depth_stencil_layouts",
    "VK_KHR_driver_properties",
    "VK_KHR_create_renderpass2",
    "VK_KHR_depth_stencil_resolve",
    "VK_KHR_copy_commands2",
    "VK_KHR_spirv_1_4",
    "VK_KHR_shader_float_controls",
    "VK_KHR_get_memory_requirements2",
    "VK_KHR_bind_memory2",
    "VK_KHR_dedicated_allocation",
    "VK_KHR_image_format_list",
    "VK_KHR_sampler_mirror_clamp_to_edge",
    "VK_KHR_shader_draw_parameters",
    "VK_KHR_variable_pointers",
    "VK_KHR_multiview",
    "VK_KHR_relaxed_block_layout",
    "VK_EXT_scalar_block_layout",
    "VK_EXT_host_query_reset",
    "VK_EXT_subgroup_size_control",
];

/// Callback invoked when `PresentSwapchain` is called with [`PresentMode::DirectStream`].
/// Arguments: `(width, height, vk_format_raw, tight_pixels, frame_id)`.
pub type DirectPresentCallback<'a> = &'a mut dyn FnMut(u32, u32, i32, Vec<u8>, u64);

/// Helper to build a `VkRpcResp::Error` from a `vk::Result`.
#[inline]
fn vk_err(res: vk::Result, msg: impl Into<String>) -> VkRpcResp {
    VkRpcResp::Error {
        vk_result: res.as_raw(),
        message: msg.into(),
    }
}

/// Helper to build a `VkRpcResp::Error` for a missing handle ID.
#[inline]
fn missing_handle(kind: &str, id: u64) -> VkRpcResp {
    vk_err(
        vk::Result::ERROR_INITIALIZATION_FAILED,
        format!("unknown {kind} handle: {id}"),
    )
}

/// Extracts the `context_id` from a `VkRpcReq`, if the request is scoped to a context.
pub fn request_context_id(req: &VkRpcReq) -> Option<u64> {
    match req {
        VkRpcReq::GetPhysicalDeviceInfo { .. }
        | VkRpcReq::GetPhysicalDeviceFormatProperties { .. } => None,
        VkRpcReq::AllocateMemory { context_id, .. }
        | VkRpcReq::FreeMemory { context_id, .. }
        | VkRpcReq::FlushMemory { context_id, .. }
        | VkRpcReq::InvalidateMemory { context_id, .. }
        | VkRpcReq::CreateBuffer { context_id, .. }
        | VkRpcReq::DestroyBuffer { context_id, .. }
        | VkRpcReq::GetBufferMemoryRequirements { context_id, .. }
        | VkRpcReq::BindBufferMemory { context_id, .. }
        | VkRpcReq::CreateImage { context_id, .. }
        | VkRpcReq::DestroyImage { context_id, .. }
        | VkRpcReq::GetImageMemoryRequirements { context_id, .. }
        | VkRpcReq::BindImageMemory { context_id, .. }
        | VkRpcReq::CreateImageView { context_id, .. }
        | VkRpcReq::DestroyImageView { context_id, .. }
        | VkRpcReq::CreateSampler { context_id, .. }
        | VkRpcReq::DestroySampler { context_id, .. }
        | VkRpcReq::CreateShaderModule { context_id, .. }
        | VkRpcReq::DestroyShaderModule { context_id, .. }
        | VkRpcReq::CreateDescriptorSetLayout { context_id, .. }
        | VkRpcReq::DestroyDescriptorSetLayout { context_id, .. }
        | VkRpcReq::CreateDescriptorPool { context_id, .. }
        | VkRpcReq::DestroyDescriptorPool { context_id, .. }
        | VkRpcReq::ResetDescriptorPool { context_id, .. }
        | VkRpcReq::AllocateDescriptorSets { context_id, .. }
        | VkRpcReq::FreeDescriptorSets { context_id, .. }
        | VkRpcReq::UpdateDescriptorSets { context_id, .. }
        | VkRpcReq::CreatePipelineLayout { context_id, .. }
        | VkRpcReq::DestroyPipelineLayout { context_id, .. }
        | VkRpcReq::CreateComputePipelines { context_id, .. }
        | VkRpcReq::CreateGraphicsPipelines { context_id, .. }
        | VkRpcReq::DestroyPipeline { context_id, .. }
        | VkRpcReq::CreateRenderPass { context_id, .. }
        | VkRpcReq::DestroyRenderPass { context_id, .. }
        | VkRpcReq::CreateFramebuffer { context_id, .. }
        | VkRpcReq::DestroyFramebuffer { context_id, .. }
        | VkRpcReq::CreateFence { context_id, .. }
        | VkRpcReq::DestroyFence { context_id, .. }
        | VkRpcReq::WaitForFences { context_id, .. }
        | VkRpcReq::ResetFences { context_id, .. }
        | VkRpcReq::GetFenceStatus { context_id, .. }
        | VkRpcReq::CreateSemaphore { context_id, .. }
        | VkRpcReq::DestroySemaphore { context_id, .. }
        | VkRpcReq::GetSemaphoreCounterValue { context_id, .. }
        | VkRpcReq::WaitSemaphores { context_id, .. }
        | VkRpcReq::SignalSemaphore { context_id, .. }
        | VkRpcReq::CreateQueryPool { context_id, .. }
        | VkRpcReq::DestroyQueryPool { context_id, .. }
        | VkRpcReq::GetQueryPoolResults { context_id, .. }
        | VkRpcReq::QueueWaitIdle { context_id, .. }
        | VkRpcReq::DeviceWaitIdle { context_id }
        | VkRpcReq::QueueSubmit { context_id, .. }
        | VkRpcReq::CreateSwapchain { context_id, .. }
        | VkRpcReq::DestroySwapchain { context_id, .. }
        | VkRpcReq::AcquireNextImage { context_id, .. }
        | VkRpcReq::PresentSwapchain { context_id, .. } => Some(*context_id),
    }
}

// ---------------------------------------------------------------------------
// Physical device queries (stateless, no context required)
// ---------------------------------------------------------------------------

pub fn query_physical_device_format_properties(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    format: i32,
) -> rpc::VkFormatProperties {
    let fp = unsafe {
        instance.get_physical_device_format_properties(pdev, vk::Format::from_raw(format))
    };
    rpc::VkFormatProperties {
        linear_tiling_features: fp.linear_tiling_features.as_raw(),
        optimal_tiling_features: fp.optimal_tiling_features.as_raw(),
        buffer_features: fp.buffer_features.as_raw(),
    }
}

pub fn query_physical_device_info(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
) -> rpc::VkPhysicalDeviceInfo {
    let base_props = unsafe { instance.get_physical_device_properties(pdev) };
    let raw_api = base_props.api_version;
    let supports_1_2 = raw_api >= vk::API_VERSION_1_2;
    let supports_1_3 = raw_api >= vk::API_VERSION_1_3;

    // Cap advertised API version at 1.3 (what this dispatcher exposes).
    let advertised_api = raw_api.min(vk::make_api_version(0, 1, 3, 255));

    let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
    let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
    if supports_1_2 {
        props2 = props2.push_next(&mut driver_props);
    }
    unsafe {
        instance.get_physical_device_properties2(pdev, &mut props2);
    }

    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default();
    if supports_1_2 {
        features2 = features2.push_next(&mut f11).push_next(&mut f12);
    }
    if supports_1_3 {
        features2 = features2.push_next(&mut f13);
    }
    unsafe {
        instance.get_physical_device_features2(pdev, &mut features2);
    }

    // Never advertise features the dispatcher does not safely implement.
    let (features, features11, features12, features13) =
        sanitize_features(features2.features, f11, f12, f13, supports_1_2, supports_1_3);

    let qf_props = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
    let queue_families = qf_props
        .into_iter()
        .map(|q| rpc::VkQueueFamilyProperties {
            queue_flags: q.queue_flags.as_raw(),
            queue_count: q.queue_count,
            timestamp_valid_bits: q.timestamp_valid_bits,
            min_image_transfer_granularity: rpc::VkExtent3D {
                width: q.min_image_transfer_granularity.width,
                height: q.min_image_transfer_granularity.height,
                depth: q.min_image_transfer_granularity.depth,
            },
        })
        .collect();

    let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
    let memory_properties = rpc::VkPhysicalDeviceMemoryProperties {
        memory_types: mem_props.memory_types[..mem_props.memory_type_count as usize]
            .iter()
            .map(|mt| rpc::VkMemoryType {
                property_flags: mt.property_flags.as_raw(),
                heap_index: mt.heap_index,
            })
            .collect(),
        memory_heaps: mem_props.memory_heaps[..mem_props.memory_heap_count as usize]
            .iter()
            .map(|mh| rpc::VkMemoryHeap {
                size: mh.size,
                flags: mh.flags.as_raw(),
            })
            .collect(),
    };

    // Bulk-query all core Vulkan 1.0 formats (1..=184) so the guest ICD has instant cache hits.
    let mut format_properties = Vec::with_capacity(184);
    for fmt in 1..=184i32 {
        let fp = query_physical_device_format_properties(instance, pdev, fmt);
        if fp.linear_tiling_features != 0
            || fp.optimal_tiling_features != 0
            || fp.buffer_features != 0
        {
            format_properties.push(rpc::VkFormatPropertiesEntry {
                format: fmt,
                properties: fp,
            });
        }
    }

    // Intersect host GPU extensions with the allowlist implemented by this dispatcher.
    let allowlist: HashSet<&str> = SUPPORTED_DEVICE_EXTENSIONS.iter().copied().collect();
    let host_exts = unsafe {
        instance
            .enumerate_device_extension_properties(pdev)
            .unwrap_or_default()
    };
    let mut supported_extensions = Vec::new();
    let mut seen_swapchain = false;
    for ext in host_exts {
        let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        if allowlist.contains(name.as_str()) {
            if name == "VK_KHR_swapchain" {
                seen_swapchain = true;
            }
            supported_extensions.push(rpc::VkExtensionProperties {
                extension_name: name,
                spec_version: ext.spec_version,
            });
        }
    }
    // Our dispatcher implements offscreen-backed swapchains even on headless GPUs.
    if !seen_swapchain {
        supported_extensions.push(rpc::VkExtensionProperties {
            extension_name: "VK_KHR_swapchain".to_string(),
            spec_version: 70,
        });
    }

    let device_name = unsafe { CStr::from_ptr(base_props.device_name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let driver_name = if supports_1_2 {
        unsafe { CStr::from_ptr(driver_props.driver_name.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    } else {
        String::new()
    };
    let driver_info = if supports_1_2 {
        unsafe { CStr::from_ptr(driver_props.driver_info.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    } else {
        String::new()
    };

    rpc::VkPhysicalDeviceInfo {
        properties: rpc::VkPhysicalDeviceProperties {
            api_version: advertised_api,
            driver_version: base_props.driver_version,
            vendor_id: base_props.vendor_id,
            device_id: base_props.device_id,
            device_type: base_props.device_type.as_raw(),
            device_name,
            pipeline_cache_uuid: base_props.pipeline_cache_uuid,
            limits: convert_limits(&base_props.limits),
            sparse_properties: rpc::VkPhysicalDeviceSparseProperties {
                residency_standard2_d_block_shape: base_props
                    .sparse_properties
                    .residency_standard2_d_block_shape
                    != 0,
                residency_standard2_d_multisample_block_shape: base_props
                    .sparse_properties
                    .residency_standard2_d_multisample_block_shape
                    != 0,
                residency_standard3_d_block_shape: base_props
                    .sparse_properties
                    .residency_standard3_d_block_shape
                    != 0,
                residency_aligned_mip_size: base_props
                    .sparse_properties
                    .residency_aligned_mip_size
                    != 0,
                residency_non_resident_strict: base_props
                    .sparse_properties
                    .residency_non_resident_strict
                    != 0,
            },
        },
        features: convert_features(&features),
        features11: convert_features11(&features11),
        features12: convert_features12(&features12),
        features13: convert_features13(&features13),
        queue_families,
        memory_properties,
        format_properties,
        supported_extensions,
        driver_properties: rpc::VkPhysicalDeviceDriverProperties {
            driver_id: if supports_1_2 {
                driver_props.driver_id.as_raw()
            } else {
                0
            },
            driver_name,
            driver_info,
            conformance_version: if supports_1_2 {
                let cv = driver_props.conformance_version;
                [cv.major, cv.minor, cv.subminor, cv.patch]
            } else {
                [0; 4]
            },
        },
        subgroup_properties: rpc::VkPhysicalDeviceSubgroupProperties {
            subgroup_size: subgroup_props.subgroup_size,
            supported_stages: subgroup_props.supported_stages.as_raw(),
            supported_operations: subgroup_props.supported_operations.as_raw(),
            quad_operations_in_all_stages: subgroup_props.quad_operations_in_all_stages != 0,
        },
    }
}

fn sanitize_features(
    mut f10: vk::PhysicalDeviceFeatures,
    mut f11: vk::PhysicalDeviceVulkan11Features<'static>,
    mut f12: vk::PhysicalDeviceVulkan12Features<'static>,
    mut f13: vk::PhysicalDeviceVulkan13Features<'static>,
    supports_1_2: bool,
    supports_1_3: bool,
) -> (
    vk::PhysicalDeviceFeatures,
    vk::PhysicalDeviceVulkan11Features<'static>,
    vk::PhysicalDeviceVulkan12Features<'static>,
    vk::PhysicalDeviceVulkan13Features<'static>,
) {
    // Disable sparse binding & protected memory (not exposed).
    f10.sparse_binding = vk::FALSE;
    f10.sparse_residency_buffer = vk::FALSE;
    f10.sparse_residency_image2_d = vk::FALSE;
    f10.sparse_residency_image3_d = vk::FALSE;
    f10.sparse_residency2_samples = vk::FALSE;
    f10.sparse_residency4_samples = vk::FALSE;
    f10.sparse_residency8_samples = vk::FALSE;
    f10.sparse_residency16_samples = vk::FALSE;
    f10.sparse_residency_aliased = vk::FALSE;

    if !supports_1_2 {
        f11 = vk::PhysicalDeviceVulkan11Features::default();
        f12 = vk::PhysicalDeviceVulkan12Features::default();
    } else {
        f11.protected_memory = vk::FALSE;
        // Never advertise buffer_device_address without guest<->host virtual address mapping.
        f12.buffer_device_address = vk::FALSE;
        f12.buffer_device_address_capture_replay = vk::FALSE;
        f12.buffer_device_address_multi_device = vk::FALSE;
    }

    if !supports_1_3 {
        f13 = vk::PhysicalDeviceVulkan13Features::default();
    }

    (f10, f11, f12, f13)
}

fn convert_limits(l: &vk::PhysicalDeviceLimits) -> rpc::VkPhysicalDeviceLimits {
    rpc::VkPhysicalDeviceLimits {
        max_image_dimension1_d: l.max_image_dimension1_d,
        max_image_dimension2_d: l.max_image_dimension2_d,
        max_image_dimension3_d: l.max_image_dimension3_d,
        max_image_dimension_cube: l.max_image_dimension_cube,
        max_image_array_layers: l.max_image_array_layers,
        max_texel_buffer_elements: l.max_texel_buffer_elements,
        max_uniform_buffer_range: l.max_uniform_buffer_range,
        max_storage_buffer_range: l.max_storage_buffer_range,
        max_push_constants_size: l.max_push_constants_size,
        max_memory_allocation_count: l.max_memory_allocation_count,
        max_sampler_allocation_count: l.max_sampler_allocation_count,
        buffer_image_granularity: l.buffer_image_granularity,
        sparse_address_space_size: l.sparse_address_space_size,
        max_bound_descriptor_sets: l.max_bound_descriptor_sets,
        max_per_stage_descriptor_samplers: l.max_per_stage_descriptor_samplers,
        max_per_stage_descriptor_uniform_buffers: l.max_per_stage_descriptor_uniform_buffers,
        max_per_stage_descriptor_storage_buffers: l.max_per_stage_descriptor_storage_buffers,
        max_per_stage_descriptor_sampled_images: l.max_per_stage_descriptor_sampled_images,
        max_per_stage_descriptor_storage_images: l.max_per_stage_descriptor_storage_images,
        max_per_stage_descriptor_input_attachments: l.max_per_stage_descriptor_input_attachments,
        max_per_stage_resources: l.max_per_stage_resources,
        max_descriptor_set_samplers: l.max_descriptor_set_samplers,
        max_descriptor_set_uniform_buffers: l.max_descriptor_set_uniform_buffers,
        max_descriptor_set_uniform_buffers_dynamic: l.max_descriptor_set_uniform_buffers_dynamic,
        max_descriptor_set_storage_buffers: l.max_descriptor_set_storage_buffers,
        max_descriptor_set_storage_buffers_dynamic: l.max_descriptor_set_storage_buffers_dynamic,
        max_descriptor_set_sampled_images: l.max_descriptor_set_sampled_images,
        max_descriptor_set_storage_images: l.max_descriptor_set_storage_images,
        max_descriptor_set_input_attachments: l.max_descriptor_set_input_attachments,
        max_vertex_input_attributes: l.max_vertex_input_attributes,
        max_vertex_input_bindings: l.max_vertex_input_bindings,
        max_vertex_input_attribute_offset: l.max_vertex_input_attribute_offset,
        max_vertex_input_binding_stride: l.max_vertex_input_binding_stride,
        max_vertex_output_components: l.max_vertex_output_components,
        max_tessellation_generation_level: l.max_tessellation_generation_level,
        max_tessellation_patch_size: l.max_tessellation_patch_size,
        max_tessellation_control_per_vertex_input_components: l
            .max_tessellation_control_per_vertex_input_components,
        max_tessellation_control_per_vertex_output_components: l
            .max_tessellation_control_per_vertex_output_components,
        max_tessellation_control_per_patch_output_components: l
            .max_tessellation_control_per_patch_output_components,
        max_tessellation_control_total_output_components: l
            .max_tessellation_control_total_output_components,
        max_tessellation_evaluation_input_components: l
            .max_tessellation_evaluation_input_components,
        max_tessellation_evaluation_output_components: l
            .max_tessellation_evaluation_output_components,
        max_geometry_shader_invocations: l.max_geometry_shader_invocations,
        max_geometry_input_components: l.max_geometry_input_components,
        max_geometry_output_components: l.max_geometry_output_components,
        max_geometry_output_vertices: l.max_geometry_output_vertices,
        max_geometry_total_output_components: l.max_geometry_total_output_components,
        max_fragment_input_components: l.max_fragment_input_components,
        max_fragment_output_attachments: l.max_fragment_output_attachments,
        max_fragment_dual_src_attachments: l.max_fragment_dual_src_attachments,
        max_fragment_combined_output_resources: l.max_fragment_combined_output_resources,
        max_compute_shared_memory_size: l.max_compute_shared_memory_size,
        max_compute_work_group_count: l.max_compute_work_group_count,
        max_compute_work_group_invocations: l.max_compute_work_group_invocations,
        max_compute_work_group_size: l.max_compute_work_group_size,
        sub_pixel_precision_bits: l.sub_pixel_precision_bits,
        sub_texel_precision_bits: l.sub_texel_precision_bits,
        mipmap_precision_bits: l.mipmap_precision_bits,
        max_draw_indexed_index_value: l.max_draw_indexed_index_value,
        max_draw_indirect_count: l.max_draw_indirect_count,
        max_sampler_lod_bias: l.max_sampler_lod_bias,
        max_sampler_anisotropy: l.max_sampler_anisotropy,
        max_viewports: l.max_viewports,
        max_viewport_dimensions: l.max_viewport_dimensions,
        viewport_bounds_range: l.viewport_bounds_range,
        viewport_sub_pixel_bits: l.viewport_sub_pixel_bits,
        min_memory_map_alignment: l.min_memory_map_alignment as u64,
        min_texel_buffer_offset_alignment: l.min_texel_buffer_offset_alignment,
        min_uniform_buffer_offset_alignment: l.min_uniform_buffer_offset_alignment,
        min_storage_buffer_offset_alignment: l.min_storage_buffer_offset_alignment,
        min_texel_offset: l.min_texel_offset,
        max_texel_offset: l.max_texel_offset,
        min_texel_gather_offset: l.min_texel_gather_offset,
        max_texel_gather_offset: l.max_texel_gather_offset,
        min_interpolation_offset: l.min_interpolation_offset,
        max_interpolation_offset: l.max_interpolation_offset,
        sub_pixel_interpolation_offset_bits: l.sub_pixel_interpolation_offset_bits,
        max_framebuffer_width: l.max_framebuffer_width,
        max_framebuffer_height: l.max_framebuffer_height,
        max_framebuffer_layers: l.max_framebuffer_layers,
        framebuffer_color_sample_counts: l.framebuffer_color_sample_counts.as_raw(),
        framebuffer_depth_sample_counts: l.framebuffer_depth_sample_counts.as_raw(),
        framebuffer_stencil_sample_counts: l.framebuffer_stencil_sample_counts.as_raw(),
        framebuffer_no_attachments_sample_counts: l
            .framebuffer_no_attachments_sample_counts
            .as_raw(),
        max_color_attachments: l.max_color_attachments,
        sampled_image_color_sample_counts: l.sampled_image_color_sample_counts.as_raw(),
        sampled_image_integer_sample_counts: l.sampled_image_integer_sample_counts.as_raw(),
        sampled_image_depth_sample_counts: l.sampled_image_depth_sample_counts.as_raw(),
        sampled_image_stencil_sample_counts: l.sampled_image_stencil_sample_counts.as_raw(),
        storage_image_sample_counts: l.storage_image_sample_counts.as_raw(),
        max_sample_mask_words: l.max_sample_mask_words,
        timestamp_compute_and_graphics: l.timestamp_compute_and_graphics != 0,
        timestamp_period: l.timestamp_period,
        max_clip_distances: l.max_clip_distances,
        max_cull_distances: l.max_cull_distances,
        max_combined_clip_and_cull_distances: l.max_combined_clip_and_cull_distances,
        discrete_queue_priorities: l.discrete_queue_priorities,
        point_size_range: l.point_size_range,
        line_width_range: l.line_width_range,
        point_size_granularity: l.point_size_granularity,
        line_width_granularity: l.line_width_granularity,
        strict_lines: l.strict_lines != 0,
        standard_sample_locations: l.standard_sample_locations != 0,
        optimal_buffer_copy_offset_alignment: l.optimal_buffer_copy_offset_alignment,
        optimal_buffer_copy_row_pitch_alignment: l.optimal_buffer_copy_row_pitch_alignment,
        non_coherent_atom_size: l.non_coherent_atom_size,
    }
}

fn convert_features(f: &vk::PhysicalDeviceFeatures) -> rpc::VkPhysicalDeviceFeatures {
    rpc::VkPhysicalDeviceFeatures {
        robust_buffer_access: f.robust_buffer_access != 0,
        full_draw_index_uint32: f.full_draw_index_uint32 != 0,
        image_cube_array: f.image_cube_array != 0,
        independent_blend: f.independent_blend != 0,
        geometry_shader: f.geometry_shader != 0,
        tessellation_shader: f.tessellation_shader != 0,
        sample_rate_shading: f.sample_rate_shading != 0,
        dual_src_blend: f.dual_src_blend != 0,
        logic_op: f.logic_op != 0,
        multi_draw_indirect: f.multi_draw_indirect != 0,
        draw_indirect_first_instance: f.draw_indirect_first_instance != 0,
        depth_clamp: f.depth_clamp != 0,
        depth_bias_clamp: f.depth_bias_clamp != 0,
        fill_mode_non_solid: f.fill_mode_non_solid != 0,
        depth_bounds: f.depth_bounds != 0,
        wide_lines: f.wide_lines != 0,
        large_points: f.large_points != 0,
        alpha_to_one: f.alpha_to_one != 0,
        multi_viewport: f.multi_viewport != 0,
        sampler_anisotropy: f.sampler_anisotropy != 0,
        texture_compression_etc2: f.texture_compression_etc2 != 0,
        texture_compression_astc_ldr: f.texture_compression_astc_ldr != 0,
        texture_compression_bc: f.texture_compression_bc != 0,
        occlusion_query_precise: f.occlusion_query_precise != 0,
        pipeline_statistics_query: f.pipeline_statistics_query != 0,
        vertex_pipeline_stores_and_atomics: f.vertex_pipeline_stores_and_atomics != 0,
        fragment_stores_and_atomics: f.fragment_stores_and_atomics != 0,
        shader_tessellation_and_geometry_point_size: f.shader_tessellation_and_geometry_point_size
            != 0,
        shader_image_gather_extended: f.shader_image_gather_extended != 0,
        shader_storage_image_extended_formats: f.shader_storage_image_extended_formats != 0,
        shader_storage_image_multisample: f.shader_storage_image_multisample != 0,
        shader_storage_image_read_without_format: f.shader_storage_image_read_without_format != 0,
        shader_storage_image_write_without_format: f.shader_storage_image_write_without_format != 0,
        shader_uniform_buffer_array_dynamic_indexing: f.shader_uniform_buffer_array_dynamic_indexing
            != 0,
        shader_sampled_image_array_dynamic_indexing: f.shader_sampled_image_array_dynamic_indexing
            != 0,
        shader_storage_buffer_array_dynamic_indexing: f.shader_storage_buffer_array_dynamic_indexing
            != 0,
        shader_storage_image_array_dynamic_indexing: f.shader_storage_image_array_dynamic_indexing
            != 0,
        shader_clip_distance: f.shader_clip_distance != 0,
        shader_cull_distance: f.shader_cull_distance != 0,
        shader_float64: f.shader_float64 != 0,
        shader_int64: f.shader_int64 != 0,
        shader_int16: f.shader_int16 != 0,
        shader_resource_residency: f.shader_resource_residency != 0,
        shader_resource_min_lod: f.shader_resource_min_lod != 0,
        sparse_binding: f.sparse_binding != 0,
        sparse_residency_buffer: f.sparse_residency_buffer != 0,
        sparse_residency_image2_d: f.sparse_residency_image2_d != 0,
        sparse_residency_image3_d: f.sparse_residency_image3_d != 0,
        sparse_residency2_samples: f.sparse_residency2_samples != 0,
        sparse_residency4_samples: f.sparse_residency4_samples != 0,
        sparse_residency8_samples: f.sparse_residency8_samples != 0,
        sparse_residency16_samples: f.sparse_residency16_samples != 0,
        sparse_residency_aliased: f.sparse_residency_aliased != 0,
        variable_multisample_rate: f.variable_multisample_rate != 0,
        inherited_queries: f.inherited_queries != 0,
    }
}

fn convert_features11(
    f: &vk::PhysicalDeviceVulkan11Features<'_>,
) -> rpc::VkPhysicalDeviceVulkan11Features {
    rpc::VkPhysicalDeviceVulkan11Features {
        storage_buffer16_bit_access: f.storage_buffer16_bit_access != 0,
        uniform_and_storage_buffer16_bit_access: f.uniform_and_storage_buffer16_bit_access != 0,
        storage_push_constant16: f.storage_push_constant16 != 0,
        storage_input_output16: f.storage_input_output16 != 0,
        multiview: f.multiview != 0,
        multiview_geometry_shader: f.multiview_geometry_shader != 0,
        multiview_tessellation_shader: f.multiview_tessellation_shader != 0,
        variable_pointers_storage_buffer: f.variable_pointers_storage_buffer != 0,
        variable_pointers: f.variable_pointers != 0,
        protected_memory: f.protected_memory != 0,
        sampler_ycbcr_conversion: f.sampler_ycbcr_conversion != 0,
        shader_draw_parameters: f.shader_draw_parameters != 0,
    }
}

fn convert_features12(
    f: &vk::PhysicalDeviceVulkan12Features<'_>,
) -> rpc::VkPhysicalDeviceVulkan12Features {
    rpc::VkPhysicalDeviceVulkan12Features {
        sampler_mirror_clamp_to_edge: f.sampler_mirror_clamp_to_edge != 0,
        draw_indirect_count: f.draw_indirect_count != 0,
        storage_buffer8_bit_access: f.storage_buffer8_bit_access != 0,
        uniform_and_storage_buffer8_bit_access: f.uniform_and_storage_buffer8_bit_access != 0,
        storage_push_constant8: f.storage_push_constant8 != 0,
        shader_buffer_int64_atomics: f.shader_buffer_int64_atomics != 0,
        shader_shared_int64_atomics: f.shader_shared_int64_atomics != 0,
        shader_float16: f.shader_float16 != 0,
        shader_int8: f.shader_int8 != 0,
        descriptor_indexing: f.descriptor_indexing != 0,
        shader_input_attachment_array_dynamic_indexing: f
            .shader_input_attachment_array_dynamic_indexing
            != 0,
        shader_uniform_texel_buffer_array_dynamic_indexing: f
            .shader_uniform_texel_buffer_array_dynamic_indexing
            != 0,
        shader_storage_texel_buffer_array_dynamic_indexing: f
            .shader_storage_texel_buffer_array_dynamic_indexing
            != 0,
        shader_uniform_buffer_array_non_uniform_indexing: f
            .shader_uniform_buffer_array_non_uniform_indexing
            != 0,
        shader_sampled_image_array_non_uniform_indexing: f
            .shader_sampled_image_array_non_uniform_indexing
            != 0,
        shader_storage_buffer_array_non_uniform_indexing: f
            .shader_storage_buffer_array_non_uniform_indexing
            != 0,
        shader_storage_image_array_non_uniform_indexing: f
            .shader_storage_image_array_non_uniform_indexing
            != 0,
        shader_input_attachment_array_non_uniform_indexing: f
            .shader_input_attachment_array_non_uniform_indexing
            != 0,
        shader_uniform_texel_buffer_array_non_uniform_indexing: f
            .shader_uniform_texel_buffer_array_non_uniform_indexing
            != 0,
        shader_storage_texel_buffer_array_non_uniform_indexing: f
            .shader_storage_texel_buffer_array_non_uniform_indexing
            != 0,
        descriptor_binding_uniform_buffer_update_after_bind: f
            .descriptor_binding_uniform_buffer_update_after_bind
            != 0,
        descriptor_binding_sampled_image_update_after_bind: f
            .descriptor_binding_sampled_image_update_after_bind
            != 0,
        descriptor_binding_storage_image_update_after_bind: f
            .descriptor_binding_storage_image_update_after_bind
            != 0,
        descriptor_binding_storage_buffer_update_after_bind: f
            .descriptor_binding_storage_buffer_update_after_bind
            != 0,
        descriptor_binding_uniform_texel_buffer_update_after_bind: f
            .descriptor_binding_uniform_texel_buffer_update_after_bind
            != 0,
        descriptor_binding_storage_texel_buffer_update_after_bind: f
            .descriptor_binding_storage_texel_buffer_update_after_bind
            != 0,
        descriptor_binding_update_unused_while_pending: f
            .descriptor_binding_update_unused_while_pending
            != 0,
        descriptor_binding_partially_bound: f.descriptor_binding_partially_bound != 0,
        descriptor_binding_variable_descriptor_count: f
            .descriptor_binding_variable_descriptor_count
            != 0,
        runtime_descriptor_array: f.runtime_descriptor_array != 0,
        sampler_filter_minmax: f.sampler_filter_minmax != 0,
        scalar_block_layout: f.scalar_block_layout != 0,
        imageless_framebuffer: f.imageless_framebuffer != 0,
        uniform_buffer_standard_layout: f.uniform_buffer_standard_layout != 0,
        shader_subgroup_extended_types: f.shader_subgroup_extended_types != 0,
        separate_depth_stencil_layouts: f.separate_depth_stencil_layouts != 0,
        host_query_reset: f.host_query_reset != 0,
        timeline_semaphore: f.timeline_semaphore != 0,
        buffer_device_address: f.buffer_device_address != 0,
        buffer_device_address_capture_replay: f.buffer_device_address_capture_replay != 0,
        buffer_device_address_multi_device: f.buffer_device_address_multi_device != 0,
        vulkan_memory_model: f.vulkan_memory_model != 0,
        vulkan_memory_model_device_scope: f.vulkan_memory_model_device_scope != 0,
        vulkan_memory_model_availability_visibility_chains: f
            .vulkan_memory_model_availability_visibility_chains
            != 0,
        shader_output_viewport_index: f.shader_output_viewport_index != 0,
        shader_output_layer: f.shader_output_layer != 0,
        subgroup_broadcast_dynamic_id: f.subgroup_broadcast_dynamic_id != 0,
    }
}

fn convert_features13(
    f: &vk::PhysicalDeviceVulkan13Features<'_>,
) -> rpc::VkPhysicalDeviceVulkan13Features {
    rpc::VkPhysicalDeviceVulkan13Features {
        robust_image_access: f.robust_image_access != 0,
        inline_uniform_block: f.inline_uniform_block != 0,
        descriptor_binding_inline_uniform_block_update_after_bind: f
            .descriptor_binding_inline_uniform_block_update_after_bind
            != 0,
        pipeline_creation_cache_control: f.pipeline_creation_cache_control != 0,
        private_data: f.private_data != 0,
        shader_demote_to_helper_invocation: f.shader_demote_to_helper_invocation != 0,
        shader_terminate_invocation: f.shader_terminate_invocation != 0,
        subgroup_size_control: f.subgroup_size_control != 0,
        compute_full_subgroups: f.compute_full_subgroups != 0,
        synchronization2: f.synchronization2 != 0,
        texture_compression_astc_hdr: f.texture_compression_astc_hdr != 0,
        shader_zero_initialize_workgroup_memory: f.shader_zero_initialize_workgroup_memory != 0,
        dynamic_rendering: f.dynamic_rendering != 0,
        shader_integer_dot_product: f.shader_integer_dot_product != 0,
        maintenance4: f.maintenance4 != 0,
    }
}

// ---------------------------------------------------------------------------
// Per-context Vulkan state & resource tables
// ---------------------------------------------------------------------------

struct MemoryEntry {
    memory: vk::DeviceMemory,
    size: u64,
    property_flags: vk::MemoryPropertyFlags,
}

struct ImageEntry {
    image: vk::Image,
    owned_by_swapchain: bool,
}

struct DescriptorSetEntry {
    pool_id: u64,
    set: vk::DescriptorSet,
}

struct SemaphoreEntry {
    semaphore: vk::Semaphore,
    is_timeline: bool,
}

struct SwapchainImage {
    image_id: u64,
    image: vk::Image,
    memory: vk::DeviceMemory,
    memory_size: u64,
}

struct SwapchainEntry {
    width: u32,
    height: u32,
    format: i32,
    images: Vec<SwapchainImage>,
    staging_buffer: vk::Buffer,
    staging_memory: vk::DeviceMemory,
    staging_size: u64,
    next_image_index: u32,
    frame_counter: u64,
}

struct PendingSubmit {
    queue_family: u32,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    owns_fence: bool,
    fence_id: u64,
}

/// Per-context Vulkan state executing [`VkRpcReq`] calls on a real `ash::Device`.
pub(crate) struct VkContextState {
    device: ash::Device,
    api_version: u32,
    supports_sync2: bool,
    supports_dynamic_rendering: bool,
    supports_timeline_semaphore: bool,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    non_coherent_atom_size: u64,
    /// Primary queue family (prefers graphics+compute, else compute).
    primary_queue_family: u32,
    primary_queue: vk::Queue,
    /// Per-queue-family `(queues, command_pool)`.
    queue_families: HashMap<u32, (Vec<vk::Queue>, vk::CommandPool)>,
    next_handle: u64,
    destroyed: bool,

    // Resource handle tables (destroyed in strict reverse dependency order).
    memories: HashMap<u64, MemoryEntry>,
    buffers: HashMap<u64, vk::Buffer>,
    images: HashMap<u64, ImageEntry>,
    image_views: HashMap<u64, vk::ImageView>,
    samplers: HashMap<u64, vk::Sampler>,
    shader_modules: HashMap<u64, vk::ShaderModule>,
    descriptor_set_layouts: HashMap<u64, vk::DescriptorSetLayout>,
    descriptor_pools: HashMap<u64, vk::DescriptorPool>,
    descriptor_sets: HashMap<u64, DescriptorSetEntry>,
    pipeline_layouts: HashMap<u64, vk::PipelineLayout>,
    pipelines: HashMap<u64, vk::Pipeline>,
    render_passes: HashMap<u64, vk::RenderPass>,
    framebuffers: HashMap<u64, vk::Framebuffer>,
    fences: HashMap<u64, vk::Fence>,
    semaphores: HashMap<u64, SemaphoreEntry>,
    query_pools: HashMap<u64, vk::QueryPool>,
    swapchains: HashMap<u64, SwapchainEntry>,
    pending_submits: Vec<PendingSubmit>,
}

impl VkContextState {
    pub(crate) fn new(
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
    ) -> Result<Self, vk::Result> {
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(pdev) };
        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let supports_1_2 = props.api_version >= vk::API_VERSION_1_2;
        let supports_1_3 = props.api_version >= vk::API_VERSION_1_3;

        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default();
        if supports_1_2 {
            features2 = features2.push_next(&mut f11).push_next(&mut f12);
        }
        if supports_1_3 {
            features2 = features2.push_next(&mut f13);
        }
        unsafe {
            instance.get_physical_device_features2(pdev, &mut features2);
        }

        let (f10, mut f11, mut f12, mut f13) =
            sanitize_features(features2.features, f11, f12, f13, supports_1_2, supports_1_3);
        f11.p_next = std::ptr::null_mut();
        f12.p_next = std::ptr::null_mut();
        f13.p_next = std::ptr::null_mut();

        let supports_sync2 = supports_1_3 && f13.synchronization2 != 0;
        let supports_dynamic_rendering = supports_1_3 && f13.dynamic_rendering != 0;
        let supports_timeline_semaphore = supports_1_2 && f12.timeline_semaphore != 0;

        // Enable VK_KHR_swapchain when exposed by the host GPU so VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
        // is valid in barriers and render passes.
        let host_exts = unsafe {
            instance
                .enumerate_device_extension_properties(pdev)
                .unwrap_or_default()
        };
        let mut enabled_ext_names: Vec<CString> = Vec::new();
        for ext in &host_exts {
            let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
            if name == ash::khr::swapchain::NAME {
                enabled_ext_names.push(name.to_owned());
            }
        }
        let enabled_ext_ptrs: Vec<*const i8> =
            enabled_ext_names.iter().map(|s| s.as_ptr()).collect();

        // Request up to 4 queues per non-empty queue family.
        let priorities_pool = [1.0f32; 4];
        let mut queue_create_infos = Vec::new();
        let mut created_families: Vec<(u32, u32)> = Vec::new();
        for (idx, qf) in qf_props.iter().enumerate() {
            if qf.queue_count == 0 {
                continue;
            }
            let count = qf.queue_count.min(4);
            let qfi = idx as u32;
            queue_create_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(qfi)
                    .queue_priorities(&priorities_pool[..count as usize]),
            );
            created_families.push((qfi, count));
        }

        let primary_queue_family = qf_props
            .iter()
            .enumerate()
            .find(|(_, q)| {
                q.queue_count > 0
                    && q.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .or_else(|| {
                qf_props
                    .iter()
                    .enumerate()
                    .find(|(_, q)| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            })
            .or_else(|| {
                qf_props
                    .iter()
                    .enumerate()
                    .find(|(_, q)| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            })
            .or_else(|| qf_props.iter().enumerate().find(|(_, q)| q.queue_count > 0))
            .map(|(i, _)| i as u32)
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;

        let mut enable_features2 = vk::PhysicalDeviceFeatures2::default().features(f10);
        if supports_1_2 {
            enable_features2 = enable_features2.push_next(&mut f11).push_next(&mut f12);
        }
        if supports_1_3 {
            enable_features2 = enable_features2.push_next(&mut f13);
        }

        let device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&enabled_ext_ptrs)
            .push_next(&mut enable_features2);

        let device = unsafe { instance.create_device(pdev, &device_create_info, None)? };

        let mut queue_families = HashMap::new();
        for (qfi, count) in created_families {
            let queues: Vec<vk::Queue> = (0..count)
                .map(|qi| unsafe { device.get_device_queue(qfi, qi) })
                .collect();
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(qfi)
                .flags(
                    vk::CommandPoolCreateFlags::TRANSIENT
                        | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                );
            let pool = match unsafe { device.create_command_pool(&pool_info, None) } {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        for (_, (_, existing_pool)) in queue_families.drain() {
                            device.destroy_command_pool(existing_pool, None);
                        }
                        device.destroy_device(None);
                    }
                    return Err(e);
                }
            };
            queue_families.insert(qfi, (queues, pool));
        }

        let primary_queue = queue_families[&primary_queue_family].0[0];

        Ok(Self {
            device,
            api_version: props.api_version,
            supports_sync2,
            supports_dynamic_rendering,
            supports_timeline_semaphore,
            memory_properties,
            non_coherent_atom_size: props.limits.non_coherent_atom_size.max(1),
            primary_queue_family,
            primary_queue,
            queue_families,
            next_handle: 1,
            destroyed: false,
            memories: HashMap::new(),
            buffers: HashMap::new(),
            images: HashMap::new(),
            image_views: HashMap::new(),
            samplers: HashMap::new(),
            shader_modules: HashMap::new(),
            descriptor_set_layouts: HashMap::new(),
            descriptor_pools: HashMap::new(),
            descriptor_sets: HashMap::new(),
            pipeline_layouts: HashMap::new(),
            pipelines: HashMap::new(),
            render_passes: HashMap::new(),
            framebuffers: HashMap::new(),
            fences: HashMap::new(),
            semaphores: HashMap::new(),
            query_pools: HashMap::new(),
            swapchains: HashMap::new(),
            pending_submits: Vec::new(),
        })
    }

    #[inline]
    fn alloc_id(&mut self) -> u64 {
        let id = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(1);
        id
    }

    fn resolve_queue(&self, queue_family: u32, queue_index: u32) -> (u32, vk::Queue) {
        if let Some((queues, _)) = self.queue_families.get(&queue_family) {
            if let Some(&q) = queues.get(queue_index as usize) {
                return (queue_family, q);
            }
            if let Some(&q) = queues.first() {
                return (queue_family, q);
            }
        }
        (self.primary_queue_family, self.primary_queue)
    }

    fn reap_completed_submits(&mut self) {
        let mut i = 0;
        while i < self.pending_submits.len() {
            let done = unsafe { self.device.get_fence_status(self.pending_submits[i].fence) }
                .unwrap_or(true);
            if done {
                let ps = self.pending_submits.swap_remove(i);
                if let Some((_, pool)) = self.queue_families.get(&ps.queue_family) {
                    unsafe {
                        self.device.free_command_buffers(*pool, &[ps.cmd_buf]);
                    }
                }
                if ps.owns_fence {
                    unsafe {
                        self.device.destroy_fence(ps.fence, None);
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    fn wait_and_reap_all_submits(&mut self) {
        let _ = unsafe { self.device.device_wait_idle() };
        for ps in self.pending_submits.drain(..) {
            if let Some((_, pool)) = self.queue_families.get(&ps.queue_family) {
                unsafe {
                    self.device.free_command_buffers(*pool, &[ps.cmd_buf]);
                }
            }
            if ps.owns_fence {
                unsafe {
                    self.device.destroy_fence(ps.fence, None);
                }
            }
        }
    }

    fn wait_and_reap_fence_id(&mut self, fence_id: u64) {
        if fence_id == 0 {
            return;
        }
        let mut i = 0;
        while i < self.pending_submits.len() {
            if self.pending_submits[i].fence_id == fence_id {
                let ps = self.pending_submits.swap_remove(i);
                unsafe {
                    let _ = self.device.wait_for_fences(&[ps.fence], true, 10_000_000_000);
                    if let Some((_, pool)) = self.queue_families.get(&ps.queue_family) {
                        self.device.free_command_buffers(*pool, &[ps.cmd_buf]);
                    }
                    if ps.owns_fence {
                        self.device.destroy_fence(ps.fence, None);
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    /// Deterministic reverse-order cleanup of every Vulkan object owned by this context.
    /// Returns the total bytes of device memory freed (including swapchain backing memory).
    pub(crate) fn destroy(&mut self) -> u64 {
        if self.destroyed {
            return 0;
        }
        self.destroyed = true;
        let mut freed_bytes: u64 = 0;

        unsafe {
            let _ = self.device.device_wait_idle();

            // 0. Pending command buffers & internal fences.
            for ps in self.pending_submits.drain(..) {
                if let Some((_, pool)) = self.queue_families.get(&ps.queue_family) {
                    self.device.free_command_buffers(*pool, &[ps.cmd_buf]);
                }
                if ps.owns_fence {
                    self.device.destroy_fence(ps.fence, None);
                }
            }

            // 1. Framebuffers.
            for (_, fb) in self.framebuffers.drain() {
                self.device.destroy_framebuffer(fb, None);
            }

            // 2. Render passes.
            for (_, rp) in self.render_passes.drain() {
                self.device.destroy_render_pass(rp, None);
            }

            // 3. Pipelines.
            for (_, p) in self.pipelines.drain() {
                self.device.destroy_pipeline(p, None);
            }

            // 4. Pipeline layouts.
            for (_, pl) in self.pipeline_layouts.drain() {
                self.device.destroy_pipeline_layout(pl, None);
            }

            // 5. Descriptor pools (implicitly frees all allocated descriptor sets).
            self.descriptor_sets.clear();
            for (_, dp) in self.descriptor_pools.drain() {
                self.device.destroy_descriptor_pool(dp, None);
            }

            // 6. Descriptor set layouts.
            for (_, dsl) in self.descriptor_set_layouts.drain() {
                self.device.destroy_descriptor_set_layout(dsl, None);
            }

            // 7. Shader modules.
            for (_, sm) in self.shader_modules.drain() {
                self.device.destroy_shader_module(sm, None);
            }

            // 8. Samplers.
            for (_, s) in self.samplers.drain() {
                self.device.destroy_sampler(s, None);
            }

            // 9. Image views (must be destroyed before swapchain and regular images).
            for (_, iv) in self.image_views.drain() {
                self.device.destroy_image_view(iv, None);
            }

            // 10. Swapchains (staging buffers + backing images & memory).
            for (_, sc) in self.swapchains.drain() {
                self.device.destroy_buffer(sc.staging_buffer, None);
                self.device.free_memory(sc.staging_memory, None);
                freed_bytes = freed_bytes.saturating_add(sc.staging_size);
                for img in sc.images {
                    self.images.remove(&img.image_id);
                    self.device.destroy_image(img.image, None);
                    self.device.free_memory(img.memory, None);
                    freed_bytes = freed_bytes.saturating_add(img.memory_size);
                }
            }

            // 11. Images.
            for (_, entry) in self.images.drain() {
                if !entry.owned_by_swapchain {
                    self.device.destroy_image(entry.image, None);
                }
            }

            // 12. Buffers.
            for (_, b) in self.buffers.drain() {
                self.device.destroy_buffer(b, None);
            }

            // 13. Query pools.
            for (_, qp) in self.query_pools.drain() {
                self.device.destroy_query_pool(qp, None);
            }

            // 14. Semaphores.
            for (_, sem) in self.semaphores.drain() {
                self.device.destroy_semaphore(sem.semaphore, None);
            }

            // 15. Fences.
            for (_, f) in self.fences.drain() {
                self.device.destroy_fence(f, None);
            }

            // 16. Device memory.
            for (_, mem) in self.memories.drain() {
                self.device.free_memory(mem.memory, None);
                freed_bytes = freed_bytes.saturating_add(mem.size);
            }

            // 17. Command pools.
            for (_, (_, pool)) in self.queue_families.drain() {
                self.device.destroy_command_pool(pool, None);
            }

            // 18. Logical device.
            self.device.destroy_device(None);
        }

        freed_bytes
    }

    /// Dispatches a context-scoped [`VkRpcReq`].
    pub(crate) fn dispatch(
        &mut self,
        req: VkRpcReq,
        allocated_bytes: &mut u64,
        vram_quota_bytes: u64,
        on_direct_present: Option<DirectPresentCallback<'_>>,
    ) -> VkRpcResp {
        self.reap_completed_submits();

        match req {
            VkRpcReq::GetPhysicalDeviceInfo { .. }
            | VkRpcReq::GetPhysicalDeviceFormatProperties { .. } => vk_err(
                vk::Result::ERROR_UNKNOWN,
                "physical device query must be dispatched at engine level",
            ),

            // -- Memory & Buffers --
            VkRpcReq::AllocateMemory {
                size,
                memory_type_index,
                ..
            } => self.allocate_memory(size, memory_type_index, allocated_bytes, vram_quota_bytes),
            VkRpcReq::FreeMemory { mem_id, .. } => self.free_memory(mem_id, allocated_bytes),
            VkRpcReq::FlushMemory {
                mem_id,
                offset,
                data,
                ..
            } => self.flush_memory(mem_id, offset, &data),
            VkRpcReq::InvalidateMemory {
                mem_id,
                offset,
                size,
                ..
            } => self.invalidate_memory(mem_id, offset, size),
            VkRpcReq::CreateBuffer {
                flags,
                size,
                usage,
                sharing_mode,
                queue_family_indices,
                ..
            } => self.create_buffer(flags, size, usage, sharing_mode, &queue_family_indices),
            VkRpcReq::DestroyBuffer { buffer_id, .. } => {
                if buffer_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(buf) = self.buffers.remove(&buffer_id) {
                    unsafe { self.device.destroy_buffer(buf, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("buffer", buffer_id)
                }
            }
            VkRpcReq::GetBufferMemoryRequirements { buffer_id, .. } => {
                let Some(&buf) = self.buffers.get(&buffer_id) else {
                    return missing_handle("buffer", buffer_id);
                };
                let r = unsafe { self.device.get_buffer_memory_requirements(buf) };
                VkRpcResp::MemoryRequirements(rpc::VkMemoryRequirements {
                    size: r.size,
                    alignment: r.alignment,
                    memory_type_bits: r.memory_type_bits,
                })
            }
            VkRpcReq::BindBufferMemory {
                buffer_id,
                mem_id,
                memory_offset,
                ..
            } => {
                let Some(&buf) = self.buffers.get(&buffer_id) else {
                    return missing_handle("buffer", buffer_id);
                };
                let Some(mem) = self.memories.get(&mem_id) else {
                    return missing_handle("memory", mem_id);
                };
                match unsafe { self.device.bind_buffer_memory(buf, mem.memory, memory_offset) } {
                    Ok(()) => VkRpcResp::Ok,
                    Err(e) => vk_err(e, format!("bind_buffer_memory failed: {e:?}")),
                }
            }

            // -- Images & Samplers --
            VkRpcReq::CreateImage {
                flags,
                image_type,
                format,
                extent,
                mip_levels,
                array_layers,
                samples,
                tiling,
                usage,
                sharing_mode,
                queue_family_indices,
                initial_layout,
                ..
            } => self.create_image(
                flags,
                image_type,
                format,
                extent,
                mip_levels,
                array_layers,
                samples,
                tiling,
                usage,
                sharing_mode,
                &queue_family_indices,
                initial_layout,
            ),
            VkRpcReq::DestroyImage { image_id, .. } => {
                if image_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(entry) = self.images.remove(&image_id) {
                    if entry.owned_by_swapchain {
                        // Re-insert; swapchain owns destruction of its images.
                        self.images.insert(image_id, entry);
                        return vk_err(
                            vk::Result::ERROR_VALIDATION_FAILED_EXT,
                            "cannot destroy swapchain-owned image directly",
                        );
                    }
                    unsafe { self.device.destroy_image(entry.image, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("image", image_id)
                }
            }
            VkRpcReq::GetImageMemoryRequirements { image_id, .. } => {
                let Some(entry) = self.images.get(&image_id) else {
                    return missing_handle("image", image_id);
                };
                let r = unsafe { self.device.get_image_memory_requirements(entry.image) };
                VkRpcResp::MemoryRequirements(rpc::VkMemoryRequirements {
                    size: r.size,
                    alignment: r.alignment,
                    memory_type_bits: r.memory_type_bits,
                })
            }
            VkRpcReq::BindImageMemory {
                image_id,
                mem_id,
                memory_offset,
                ..
            } => {
                let Some(entry) = self.images.get(&image_id) else {
                    return missing_handle("image", image_id);
                };
                let Some(mem) = self.memories.get(&mem_id) else {
                    return missing_handle("memory", mem_id);
                };
                match unsafe { self.device.bind_image_memory(entry.image, mem.memory, memory_offset) }
                {
                    Ok(()) => VkRpcResp::Ok,
                    Err(e) => vk_err(e, format!("bind_image_memory failed: {e:?}")),
                }
            }
            VkRpcReq::CreateImageView {
                flags,
                image_id,
                view_type,
                format,
                components,
                subresource_range,
                ..
            } => {
                let Some(entry) = self.images.get(&image_id) else {
                    return missing_handle("image", image_id);
                };
                let info = vk::ImageViewCreateInfo::default()
                    .flags(vk::ImageViewCreateFlags::from_raw(flags))
                    .image(entry.image)
                    .view_type(vk::ImageViewType::from_raw(view_type))
                    .format(vk::Format::from_raw(format))
                    .components(to_vk_components(components))
                    .subresource_range(to_vk_subresource_range(subresource_range));
                match unsafe { self.device.create_image_view(&info, None) } {
                    Ok(view) => {
                        let view_id = self.alloc_id();
                        self.image_views.insert(view_id, view);
                        VkRpcResp::ImageViewCreated { view_id }
                    }
                    Err(e) => vk_err(e, format!("create_image_view failed: {e:?}")),
                }
            }
            VkRpcReq::DestroyImageView { view_id, .. } => {
                if view_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(view) = self.image_views.remove(&view_id) {
                    unsafe { self.device.destroy_image_view(view, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("image_view", view_id)
                }
            }
            VkRpcReq::CreateSampler {
                flags,
                mag_filter,
                min_filter,
                mipmap_mode,
                address_mode_u,
                address_mode_v,
                address_mode_w,
                mip_lod_bias,
                anisotropy_enable,
                max_anisotropy,
                compare_enable,
                compare_op,
                min_lod,
                max_lod,
                border_color,
                unnormalized_coordinates,
                ..
            } => {
                let info = vk::SamplerCreateInfo::default()
                    .flags(vk::SamplerCreateFlags::from_raw(flags))
                    .mag_filter(vk::Filter::from_raw(mag_filter))
                    .min_filter(vk::Filter::from_raw(min_filter))
                    .mipmap_mode(vk::SamplerMipmapMode::from_raw(mipmap_mode))
                    .address_mode_u(vk::SamplerAddressMode::from_raw(address_mode_u))
                    .address_mode_v(vk::SamplerAddressMode::from_raw(address_mode_v))
                    .address_mode_w(vk::SamplerAddressMode::from_raw(address_mode_w))
                    .mip_lod_bias(mip_lod_bias)
                    .anisotropy_enable(anisotropy_enable)
                    .max_anisotropy(max_anisotropy)
                    .compare_enable(compare_enable)
                    .compare_op(vk::CompareOp::from_raw(compare_op))
                    .min_lod(min_lod)
                    .max_lod(max_lod)
                    .border_color(vk::BorderColor::from_raw(border_color))
                    .unnormalized_coordinates(unnormalized_coordinates);
                match unsafe { self.device.create_sampler(&info, None) } {
                    Ok(sampler) => {
                        let sampler_id = self.alloc_id();
                        self.samplers.insert(sampler_id, sampler);
                        VkRpcResp::SamplerCreated { sampler_id }
                    }
                    Err(e) => vk_err(e, format!("create_sampler failed: {e:?}")),
                }
            }
            VkRpcReq::DestroySampler { sampler_id, .. } => {
                if sampler_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(s) = self.samplers.remove(&sampler_id) {
                    unsafe { self.device.destroy_sampler(s, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("sampler", sampler_id)
                }
            }

            // -- Shaders, Descriptors & Pipelines --
            VkRpcReq::CreateShaderModule { code, .. } => self.create_shader_module(&code),
            VkRpcReq::DestroyShaderModule { module_id, .. } => {
                if module_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(m) = self.shader_modules.remove(&module_id) {
                    unsafe { self.device.destroy_shader_module(m, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("shader_module", module_id)
                }
            }
            VkRpcReq::CreateDescriptorSetLayout {
                flags, bindings, ..
            } => self.create_descriptor_set_layout(flags, &bindings),
            VkRpcReq::DestroyDescriptorSetLayout { layout_id, .. } => {
                if layout_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(l) = self.descriptor_set_layouts.remove(&layout_id) {
                    unsafe { self.device.destroy_descriptor_set_layout(l, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("descriptor_set_layout", layout_id)
                }
            }
            VkRpcReq::CreateDescriptorPool {
                flags,
                max_sets,
                pool_sizes,
                ..
            } => {
                let sizes: Vec<vk::DescriptorPoolSize> = pool_sizes
                    .iter()
                    .map(|ps| vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::from_raw(ps.descriptor_type),
                        descriptor_count: ps.descriptor_count,
                    })
                    .collect();
                let info = vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::from_raw(flags))
                    .max_sets(max_sets)
                    .pool_sizes(&sizes);
                match unsafe { self.device.create_descriptor_pool(&info, None) } {
                    Ok(pool) => {
                        let pool_id = self.alloc_id();
                        self.descriptor_pools.insert(pool_id, pool);
                        VkRpcResp::DescriptorPoolCreated { pool_id }
                    }
                    Err(e) => vk_err(e, format!("create_descriptor_pool failed: {e:?}")),
                }
            }
            VkRpcReq::DestroyDescriptorPool { pool_id, .. } => {
                if pool_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(pool) = self.descriptor_pools.remove(&pool_id) {
                    self.descriptor_sets.retain(|_, v| v.pool_id != pool_id);
                    unsafe { self.device.destroy_descriptor_pool(pool, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("descriptor_pool", pool_id)
                }
            }
            VkRpcReq::ResetDescriptorPool { pool_id, flags, .. } => {
                let Some(&pool) = self.descriptor_pools.get(&pool_id) else {
                    return missing_handle("descriptor_pool", pool_id);
                };
                match unsafe {
                    self.device
                        .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::from_raw(flags))
                } {
                    Ok(()) => {
                        self.descriptor_sets.retain(|_, v| v.pool_id != pool_id);
                        VkRpcResp::Ok
                    }
                    Err(e) => vk_err(e, format!("reset_descriptor_pool failed: {e:?}")),
                }
            }
            VkRpcReq::AllocateDescriptorSets {
                pool_id,
                set_layout_ids,
                ..
            } => {
                let Some(&pool) = self.descriptor_pools.get(&pool_id) else {
                    return missing_handle("descriptor_pool", pool_id);
                };
                let mut layouts = Vec::with_capacity(set_layout_ids.len());
                for &lid in &set_layout_ids {
                    let Some(&l) = self.descriptor_set_layouts.get(&lid) else {
                        return missing_handle("descriptor_set_layout", lid);
                    };
                    layouts.push(l);
                }
                let info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts);
                match unsafe { self.device.allocate_descriptor_sets(&info) } {
                    Ok(sets) => {
                        let mut set_ids = Vec::with_capacity(sets.len());
                        for set in sets {
                            let id = self.alloc_id();
                            self.descriptor_sets
                                .insert(id, DescriptorSetEntry { pool_id, set });
                            set_ids.push(id);
                        }
                        VkRpcResp::DescriptorSetsAllocated { set_ids }
                    }
                    Err(e) => vk_err(e, format!("allocate_descriptor_sets failed: {e:?}")),
                }
            }
            VkRpcReq::FreeDescriptorSets {
                pool_id, set_ids, ..
            } => {
                let Some(&pool) = self.descriptor_pools.get(&pool_id) else {
                    return missing_handle("descriptor_pool", pool_id);
                };
                let mut sets = Vec::with_capacity(set_ids.len());
                for &sid in &set_ids {
                    if sid == 0 {
                        continue;
                    }
                    let Some(entry) = self.descriptor_sets.get(&sid) else {
                        return missing_handle("descriptor_set", sid);
                    };
                    sets.push(entry.set);
                }
                match unsafe { self.device.free_descriptor_sets(pool, &sets) } {
                    Ok(()) => {
                        for sid in set_ids {
                            self.descriptor_sets.remove(&sid);
                        }
                        VkRpcResp::Ok
                    }
                    Err(e) => vk_err(e, format!("free_descriptor_sets failed: {e:?}")),
                }
            }
            VkRpcReq::UpdateDescriptorSets { writes, copies, .. } => {
                self.update_descriptor_sets(&writes, &copies)
            }
            VkRpcReq::CreatePipelineLayout {
                flags,
                set_layout_ids,
                push_constant_ranges,
                ..
            } => {
                let mut layouts = Vec::with_capacity(set_layout_ids.len());
                for &lid in &set_layout_ids {
                    let Some(&l) = self.descriptor_set_layouts.get(&lid) else {
                        return missing_handle("descriptor_set_layout", lid);
                    };
                    layouts.push(l);
                }
                let ranges: Vec<vk::PushConstantRange> = push_constant_ranges
                    .iter()
                    .map(|r| vk::PushConstantRange {
                        stage_flags: vk::ShaderStageFlags::from_raw(r.stage_flags),
                        offset: r.offset,
                        size: r.size,
                    })
                    .collect();
                let info = vk::PipelineLayoutCreateInfo::default()
                    .flags(vk::PipelineLayoutCreateFlags::from_raw(flags))
                    .set_layouts(&layouts)
                    .push_constant_ranges(&ranges);
                match unsafe { self.device.create_pipeline_layout(&info, None) } {
                    Ok(layout) => {
                        let layout_id = self.alloc_id();
                        self.pipeline_layouts.insert(layout_id, layout);
                        VkRpcResp::PipelineLayoutCreated { layout_id }
                    }
                    Err(e) => vk_err(e, format!("create_pipeline_layout failed: {e:?}")),
                }
            }
            VkRpcReq::DestroyPipelineLayout { layout_id, .. } => {
                if layout_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(l) = self.pipeline_layouts.remove(&layout_id) {
                    unsafe { self.device.destroy_pipeline_layout(l, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("pipeline_layout", layout_id)
                }
            }
            VkRpcReq::CreateComputePipelines { create_infos, .. } => {
                self.create_compute_pipelines(&create_infos)
            }
            VkRpcReq::CreateGraphicsPipelines { create_infos, .. } => {
                self.create_graphics_pipelines(&create_infos)
            }
            VkRpcReq::DestroyPipeline { pipeline_id, .. } => {
                if pipeline_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(p) = self.pipelines.remove(&pipeline_id) {
                    unsafe { self.device.destroy_pipeline(p, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("pipeline", pipeline_id)
                }
            }

            // -- RenderPass & Framebuffer --
            VkRpcReq::CreateRenderPass {
                flags,
                attachments,
                subpasses,
                dependencies,
                ..
            } => self.create_render_pass(flags, &attachments, &subpasses, &dependencies),
            VkRpcReq::DestroyRenderPass { render_pass_id, .. } => {
                if render_pass_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(rp) = self.render_passes.remove(&render_pass_id) {
                    unsafe { self.device.destroy_render_pass(rp, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("render_pass", render_pass_id)
                }
            }
            VkRpcReq::CreateFramebuffer {
                flags,
                render_pass_id,
                attachment_view_ids,
                width,
                height,
                layers,
                ..
            } => {
                let Some(&rp) = self.render_passes.get(&render_pass_id) else {
                    return missing_handle("render_pass", render_pass_id);
                };
                let mut views = Vec::with_capacity(attachment_view_ids.len());
                for &vid in &attachment_view_ids {
                    let Some(&v) = self.image_views.get(&vid) else {
                        return missing_handle("image_view", vid);
                    };
                    views.push(v);
                }
                let info = vk::FramebufferCreateInfo::default()
                    .flags(vk::FramebufferCreateFlags::from_raw(flags))
                    .render_pass(rp)
                    .attachments(&views)
                    .width(width)
                    .height(height)
                    .layers(layers);
                match unsafe { self.device.create_framebuffer(&info, None) } {
                    Ok(fb) => {
                        let framebuffer_id = self.alloc_id();
                        self.framebuffers.insert(framebuffer_id, fb);
                        VkRpcResp::FramebufferCreated { framebuffer_id }
                    }
                    Err(e) => vk_err(e, format!("create_framebuffer failed: {e:?}")),
                }
            }
            VkRpcReq::DestroyFramebuffer { framebuffer_id, .. } => {
                if framebuffer_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(fb) = self.framebuffers.remove(&framebuffer_id) {
                    unsafe { self.device.destroy_framebuffer(fb, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("framebuffer", framebuffer_id)
                }
            }

            // -- Sync & Queries --
            VkRpcReq::CreateFence { signaled, .. } => {
                let flags = if signaled {
                    vk::FenceCreateFlags::SIGNALED
                } else {
                    vk::FenceCreateFlags::empty()
                };
                let info = vk::FenceCreateInfo::default().flags(flags);
                match unsafe { self.device.create_fence(&info, None) } {
                    Ok(fence) => {
                        let fence_id = self.alloc_id();
                        self.fences.insert(fence_id, fence);
                        VkRpcResp::FenceCreated { fence_id }
                    }
                    Err(e) => vk_err(e, format!("create_fence failed: {e:?}")),
                }
            }
            VkRpcReq::DestroyFence { fence_id, .. } => {
                if fence_id == 0 {
                    return VkRpcResp::Ok;
                }
                self.wait_and_reap_fence_id(fence_id);
                if let Some(f) = self.fences.remove(&fence_id) {
                    unsafe { self.device.destroy_fence(f, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("fence", fence_id)
                }
            }
            VkRpcReq::WaitForFences {
                fence_ids,
                wait_all,
                timeout_ns,
                ..
            } => {
                let mut fences = Vec::with_capacity(fence_ids.len());
                for &fid in &fence_ids {
                    let Some(&f) = self.fences.get(&fid) else {
                        return missing_handle("fence", fid);
                    };
                    fences.push(f);
                }
                if fences.is_empty() {
                    return VkRpcResp::VkResult {
                        result: vk::Result::SUCCESS.as_raw(),
                    };
                }
                match unsafe { self.device.wait_for_fences(&fences, wait_all, timeout_ns) } {
                    Ok(()) => VkRpcResp::VkResult {
                        result: vk::Result::SUCCESS.as_raw(),
                    },
                    Err(vk::Result::TIMEOUT) => VkRpcResp::VkResult {
                        result: vk::Result::TIMEOUT.as_raw(),
                    },
                    Err(e) => vk_err(e, format!("wait_for_fences failed: {e:?}")),
                }
            }
            VkRpcReq::ResetFences { fence_ids, .. } => {
                for &fid in &fence_ids {
                    self.wait_and_reap_fence_id(fid);
                }
                let mut fences = Vec::with_capacity(fence_ids.len());
                for &fid in &fence_ids {
                    let Some(&f) = self.fences.get(&fid) else {
                        return missing_handle("fence", fid);
                    };
                    fences.push(f);
                }
                if fences.is_empty() {
                    return VkRpcResp::Ok;
                }
                match unsafe { self.device.reset_fences(&fences) } {
                    Ok(()) => VkRpcResp::Ok,
                    Err(e) => vk_err(e, format!("reset_fences failed: {e:?}")),
                }
            }
            VkRpcReq::GetFenceStatus { fence_id, .. } => {
                let Some(&f) = self.fences.get(&fence_id) else {
                    return missing_handle("fence", fence_id);
                };
                match unsafe { self.device.get_fence_status(f) } {
                    Ok(true) => VkRpcResp::VkResult {
                        result: vk::Result::SUCCESS.as_raw(),
                    },
                    Ok(false) => VkRpcResp::VkResult {
                        result: vk::Result::NOT_READY.as_raw(),
                    },
                    Err(e) => vk_err(e, format!("get_fence_status failed: {e:?}")),
                }
            }
            VkRpcReq::CreateSemaphore {
                initial_timeline, ..
            } => {
                let is_timeline = initial_timeline.is_some();
                if is_timeline && !self.supports_timeline_semaphore {
                    return vk_err(
                        vk::Result::ERROR_FEATURE_NOT_PRESENT,
                        "timeline semaphores are not supported on this GPU",
                    );
                }
                let res = if let Some(initial_value) = initial_timeline {
                    let mut type_info = vk::SemaphoreTypeCreateInfo::default()
                        .semaphore_type(vk::SemaphoreType::TIMELINE)
                        .initial_value(initial_value);
                    let info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
                    unsafe { self.device.create_semaphore(&info, None) }
                } else {
                    let info = vk::SemaphoreCreateInfo::default();
                    unsafe { self.device.create_semaphore(&info, None) }
                };
                match res {
                    Ok(semaphore) => {
                        let semaphore_id = self.alloc_id();
                        self.semaphores.insert(
                            semaphore_id,
                            SemaphoreEntry {
                                semaphore,
                                is_timeline,
                            },
                        );
                        VkRpcResp::SemaphoreCreated { semaphore_id }
                    }
                    Err(e) => vk_err(e, format!("create_semaphore failed: {e:?}")),
                }
            }
            VkRpcReq::DestroySemaphore { semaphore_id, .. } => {
                if semaphore_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(sem) = self.semaphores.remove(&semaphore_id) {
                    unsafe { self.device.destroy_semaphore(sem.semaphore, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("semaphore", semaphore_id)
                }
            }
            VkRpcReq::GetSemaphoreCounterValue { semaphore_id, .. } => {
                let Some(sem) = self.semaphores.get(&semaphore_id) else {
                    return missing_handle("semaphore", semaphore_id);
                };
                match unsafe { self.device.get_semaphore_counter_value(sem.semaphore) } {
                    Ok(value) => VkRpcResp::SemaphoreCounterValue { value },
                    Err(e) => vk_err(e, format!("get_semaphore_counter_value failed: {e:?}")),
                }
            }
            VkRpcReq::WaitSemaphores {
                flags,
                semaphore_ids,
                values,
                timeout_ns,
                ..
            } => {
                if semaphore_ids.len() != values.len() {
                    return vk_err(
                        vk::Result::ERROR_VALIDATION_FAILED_EXT,
                        "WaitSemaphores: semaphore_ids and values length mismatch",
                    );
                }
                let mut sems = Vec::with_capacity(semaphore_ids.len());
                for &sid in &semaphore_ids {
                    let Some(sem) = self.semaphores.get(&sid) else {
                        return missing_handle("semaphore", sid);
                    };
                    sems.push(sem.semaphore);
                }
                let info = vk::SemaphoreWaitInfo::default()
                    .flags(vk::SemaphoreWaitFlags::from_raw(flags))
                    .semaphores(&sems)
                    .values(&values);
                match unsafe { self.device.wait_semaphores(&info, timeout_ns) } {
                    Ok(()) => VkRpcResp::VkResult {
                        result: vk::Result::SUCCESS.as_raw(),
                    },
                    Err(vk::Result::TIMEOUT) => VkRpcResp::VkResult {
                        result: vk::Result::TIMEOUT.as_raw(),
                    },
                    Err(e) => vk_err(e, format!("wait_semaphores failed: {e:?}")),
                }
            }
            VkRpcReq::SignalSemaphore {
                semaphore_id,
                value,
                ..
            } => {
                let Some(sem) = self.semaphores.get(&semaphore_id) else {
                    return missing_handle("semaphore", semaphore_id);
                };
                let info = vk::SemaphoreSignalInfo::default()
                    .semaphore(sem.semaphore)
                    .value(value);
                match unsafe { self.device.signal_semaphore(&info) } {
                    Ok(()) => VkRpcResp::Ok,
                    Err(e) => vk_err(e, format!("signal_semaphore failed: {e:?}")),
                }
            }
            VkRpcReq::CreateQueryPool {
                flags,
                query_type,
                query_count,
                pipeline_statistics,
                ..
            } => {
                let info = vk::QueryPoolCreateInfo::default()
                    .flags(vk::QueryPoolCreateFlags::from_raw(flags))
                    .query_type(vk::QueryType::from_raw(query_type))
                    .query_count(query_count)
                    .pipeline_statistics(vk::QueryPipelineStatisticFlags::from_raw(
                        pipeline_statistics,
                    ));
                match unsafe { self.device.create_query_pool(&info, None) } {
                    Ok(pool) => {
                        let query_pool_id = self.alloc_id();
                        self.query_pools.insert(query_pool_id, pool);
                        VkRpcResp::QueryPoolCreated { query_pool_id }
                    }
                    Err(e) => vk_err(e, format!("create_query_pool failed: {e:?}")),
                }
            }
            VkRpcReq::DestroyQueryPool { query_pool_id, .. } => {
                if query_pool_id == 0 {
                    return VkRpcResp::Ok;
                }
                if let Some(qp) = self.query_pools.remove(&query_pool_id) {
                    unsafe { self.device.destroy_query_pool(qp, None) };
                    VkRpcResp::Ok
                } else {
                    missing_handle("query_pool", query_pool_id)
                }
            }
            VkRpcReq::GetQueryPoolResults {
                query_pool_id,
                first_query,
                query_count,
                data_size,
                stride,
                flags,
                ..
            } => {
                let Some(&qp) = self.query_pools.get(&query_pool_id) else {
                    return missing_handle("query_pool", query_pool_id);
                };
                if data_size > MAX_READBACK_BYTES as u64 {
                    return vk_err(
                        vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                        format!("GetQueryPoolResults data_size {data_size} exceeds limit"),
                    );
                }
                let mut data = vec![0u8; data_size as usize];
                let raw = unsafe {
                    (self.device.fp_v1_0().get_query_pool_results)(
                        self.device.handle(),
                        qp,
                        first_query,
                        query_count,
                        data.len(),
                        data.as_mut_ptr() as *mut c_void,
                        stride,
                        vk::QueryResultFlags::from_raw(flags),
                    )
                };
                if raw == vk::Result::SUCCESS || raw == vk::Result::NOT_READY {
                    VkRpcResp::QueryPoolResults {
                        result: raw.as_raw(),
                        data,
                    }
                } else {
                    vk_err(raw, format!("get_query_pool_results failed: {raw:?}"))
                }
            }
            VkRpcReq::QueueWaitIdle {
                queue_family,
                queue_index,
                ..
            } => {
                let (_, queue) = self.resolve_queue(queue_family, queue_index);
                match unsafe { self.device.queue_wait_idle(queue) } {
                    Ok(()) => {
                        self.reap_completed_submits();
                        VkRpcResp::Ok
                    }
                    Err(e) => vk_err(e, format!("queue_wait_idle failed: {e:?}")),
                }
            }
            VkRpcReq::DeviceWaitIdle { .. } => {
                self.wait_and_reap_all_submits();
                VkRpcResp::Ok
            }

            // -- Command Submission --
            VkRpcReq::QueueSubmit {
                queue_family,
                queue_index,
                wait_semaphores,
                signal_semaphores,
                fence_id,
                commands,
                ..
            } => self.queue_submit(
                queue_family,
                queue_index,
                &wait_semaphores,
                &signal_semaphores,
                fence_id,
                &commands,
            ),

            // -- WSI / Swapchain --
            VkRpcReq::CreateSwapchain {
                width,
                height,
                format,
                image_count,
                ..
            } => self.create_swapchain(
                width,
                height,
                format,
                image_count,
                allocated_bytes,
                vram_quota_bytes,
            ),
            VkRpcReq::DestroySwapchain { swapchain_id, .. } => {
                self.destroy_swapchain(swapchain_id, allocated_bytes)
            }
            VkRpcReq::AcquireNextImage {
                swapchain_id,
                semaphore_id,
                fence_id,
                ..
            } => self.acquire_next_image(swapchain_id, semaphore_id, fence_id),
            VkRpcReq::PresentSwapchain {
                swapchain_id,
                image_index,
                wait_semaphores,
                mode,
                ..
            } => self.present_swapchain(
                swapchain_id,
                image_index,
                &wait_semaphores,
                mode,
                on_direct_present,
            ),
        }
    }

    // -----------------------------------------------------------------------
    // Memory & Buffer implementations
    // -----------------------------------------------------------------------

    fn allocate_memory(
        &mut self,
        size: u64,
        memory_type_index: u32,
        allocated_bytes: &mut u64,
        vram_quota_bytes: u64,
    ) -> VkRpcResp {
        if size == 0 {
            return vk_err(
                vk::Result::ERROR_VALIDATION_FAILED_EXT,
                "AllocateMemory size must be > 0",
            );
        }
        if memory_type_index >= self.memory_properties.memory_type_count {
            return vk_err(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                format!("invalid memory_type_index: {memory_type_index}"),
            );
        }
        if allocated_bytes.saturating_add(size) > vram_quota_bytes {
            return vk_err(
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                format!(
                    "VRAM quota exceeded: requested {size} bytes, used {}/{vram_quota_bytes} bytes",
                    *allocated_bytes
                ),
            );
        }

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type_index);
        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => return vk_err(e, format!("allocate_memory failed: {e:?}")),
        };

        let property_flags =
            self.memory_properties.memory_types[memory_type_index as usize].property_flags;
        *allocated_bytes = allocated_bytes.saturating_add(size);
        let mem_id = self.alloc_id();
        self.memories.insert(
            mem_id,
            MemoryEntry {
                memory,
                size,
                property_flags,
            },
        );
        VkRpcResp::MemoryAllocated { mem_id }
    }

    fn free_memory(&mut self, mem_id: u64, allocated_bytes: &mut u64) -> VkRpcResp {
        if mem_id == 0 {
            return VkRpcResp::Ok;
        }
        let Some(entry) = self.memories.remove(&mem_id) else {
            return missing_handle("memory", mem_id);
        };
        unsafe { self.device.free_memory(entry.memory, None) };
        *allocated_bytes = allocated_bytes.saturating_sub(entry.size);
        VkRpcResp::Ok
    }

    fn flush_memory(&mut self, mem_id: u64, offset: u64, data: &[u8]) -> VkRpcResp {
        let Some(entry) = self.memories.get(&mem_id) else {
            return missing_handle("memory", mem_id);
        };
        let len = data.len() as u64;
        if offset.checked_add(len).is_none_or(|end| end > entry.size) {
            return vk_err(
                vk::Result::ERROR_MEMORY_MAP_FAILED,
                format!(
                    "FlushMemory out of bounds: offset={offset} len={len} size={}",
                    entry.size
                ),
            );
        }
        if data.is_empty() {
            return VkRpcResp::Ok;
        }

        if entry
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            let memory = entry.memory;
            let mem_size = entry.size;
            let coherent = entry
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
            let (map_off, map_size) = if coherent {
                (offset, len)
            } else {
                align_non_coherent_range(offset, len, mem_size, self.non_coherent_atom_size)
            };
            let res: Result<(), vk::Result> = (|| unsafe {
                let ptr = self.device.map_memory(
                    memory,
                    map_off,
                    map_size,
                    vk::MemoryMapFlags::empty(),
                )? as *mut u8;
                let dst = ptr.add((offset - map_off) as usize);
                std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                if !coherent {
                    let range = vk::MappedMemoryRange::default()
                        .memory(memory)
                        .offset(map_off)
                        .size(map_size);
                    let _ = self.device.flush_mapped_memory_ranges(&[range]);
                }
                self.device.unmap_memory(memory);
                Ok(())
            })();
            match res {
                Ok(()) => VkRpcResp::Ok,
                Err(e) => vk_err(e, format!("FlushMemory map failed: {e:?}")),
            }
        } else {
            let memory = entry.memory;
            let mem_size = entry.size;
            match self.transfer_via_staging(memory, mem_size, offset, Some(data), len) {
                Ok(_) => VkRpcResp::Ok,
                Err(e) => vk_err(e, format!("FlushMemory staging transfer failed: {e:?}")),
            }
        }
    }

    fn invalidate_memory(&mut self, mem_id: u64, offset: u64, size: u64) -> VkRpcResp {
        let Some(entry) = self.memories.get(&mem_id) else {
            return missing_handle("memory", mem_id);
        };
        if size > MAX_READBACK_BYTES as u64 {
            return vk_err(
                vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                format!("InvalidateMemory size {size} exceeds max payload"),
            );
        }
        if offset.checked_add(size).is_none_or(|end| end > entry.size) {
            return vk_err(
                vk::Result::ERROR_MEMORY_MAP_FAILED,
                format!(
                    "InvalidateMemory out of bounds: offset={offset} size={size} total={}",
                    entry.size
                ),
            );
        }
        if size == 0 {
            return VkRpcResp::MemoryData { data: Vec::new() };
        }

        if entry
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            let memory = entry.memory;
            let mem_size = entry.size;
            let coherent = entry
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
            let (map_off, map_size) = if coherent {
                (offset, size)
            } else {
                align_non_coherent_range(offset, size, mem_size, self.non_coherent_atom_size)
            };
            let mut out = vec![0u8; size as usize];
            let res: Result<(), vk::Result> = (|| unsafe {
                let ptr = self.device.map_memory(
                    memory,
                    map_off,
                    map_size,
                    vk::MemoryMapFlags::empty(),
                )? as *const u8;
                if !coherent {
                    let range = vk::MappedMemoryRange::default()
                        .memory(memory)
                        .offset(map_off)
                        .size(map_size);
                    let _ = self.device.invalidate_mapped_memory_ranges(&[range]);
                }
                let src = ptr.add((offset - map_off) as usize);
                std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), size as usize);
                self.device.unmap_memory(memory);
                Ok(())
            })();
            match res {
                Ok(()) => VkRpcResp::MemoryData { data: out },
                Err(e) => vk_err(e, format!("InvalidateMemory map failed: {e:?}")),
            }
        } else {
            let memory = entry.memory;
            let mem_size = entry.size;
            match self.transfer_via_staging(memory, mem_size, offset, None, size) {
                Ok(data) => VkRpcResp::MemoryData { data },
                Err(e) => vk_err(e, format!("InvalidateMemory staging transfer failed: {e:?}")),
            }
        }
    }

    /// Fallback path for `FlushMemory` / `InvalidateMemory` on non-`HOST_VISIBLE` memory using
    /// a temporary aliased buffer and a temporary host-visible staging buffer.
    fn transfer_via_staging(
        &self,
        device_memory: vk::DeviceMemory,
        mem_size: u64,
        offset: u64,
        upload: Option<&[u8]>,
        len: u64,
    ) -> Result<Vec<u8>, vk::Result> {
        let staging_usage = if upload.is_some() {
            vk::BufferUsageFlags::TRANSFER_SRC
        } else {
            vk::BufferUsageFlags::TRANSFER_DST
        };
        let (staging_buf, staging_mem, _) = self.alloc_staging_buffer(len, staging_usage)?;

        let alias_info = vk::BufferCreateInfo::default()
            .size(mem_size)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let alias_buf = match unsafe { self.device.create_buffer(&alias_info, None) } {
            Ok(b) => b,
            Err(e) => {
                unsafe {
                    self.device.destroy_buffer(staging_buf, None);
                    self.device.free_memory(staging_mem, None);
                }
                return Err(e);
            }
        };

        let result = (|| -> Result<Vec<u8>, vk::Result> {
            unsafe {
                self.device.bind_buffer_memory(alias_buf, device_memory, 0)?;
                if let Some(src_data) = upload {
                    let ptr = self.device.map_memory(
                        staging_mem,
                        0,
                        len,
                        vk::MemoryMapFlags::empty(),
                    )? as *mut u8;
                    std::ptr::copy_nonoverlapping(src_data.as_ptr(), ptr, src_data.len());
                    self.device.unmap_memory(staging_mem);
                }
            }

            self.run_one_time_cmd(self.primary_queue_family, self.primary_queue, &[], |dev, cb| {
                if upload.is_some() {
                    let region = vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: offset,
                        size: len,
                    };
                    unsafe { dev.cmd_copy_buffer(cb, staging_buf, alias_buf, &[region]) };
                } else {
                    let region = vk::BufferCopy {
                        src_offset: offset,
                        dst_offset: 0,
                        size: len,
                    };
                    unsafe { dev.cmd_copy_buffer(cb, alias_buf, staging_buf, &[region]) };
                }
            })?;

            if upload.is_none() {
                let mut out = vec![0u8; len as usize];
                unsafe {
                    let ptr = self.device.map_memory(
                        staging_mem,
                        0,
                        len,
                        vk::MemoryMapFlags::empty(),
                    )? as *const u8;
                    std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), len as usize);
                    self.device.unmap_memory(staging_mem);
                }
                Ok(out)
            } else {
                Ok(Vec::new())
            }
        })();

        unsafe {
            self.device.destroy_buffer(alias_buf, None);
            self.device.destroy_buffer(staging_buf, None);
            self.device.free_memory(staging_mem, None);
        }
        result
    }

    fn alloc_staging_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory, u64), vk::Result> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(size.max(1))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&buf_info, None)? };
        let reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let required = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mem_type = match find_memory_type(&self.memory_properties, reqs.memory_type_bits, required)
        {
            Some(i) => i,
            None => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
            }
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            return Err(e);
        }
        Ok((buffer, memory, reqs.size))
    }

    fn run_one_time_cmd(
        &self,
        queue_family: u32,
        queue: vk::Queue,
        wait_semaphores: &[vk::Semaphore],
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), vk::Result> {
        let pool = self
            .queue_families
            .get(&queue_family)
            .map(|(_, p)| *p)
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cb = unsafe { self.device.allocate_command_buffers(&alloc)?[0] };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let fence = match unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None) }
        {
            Ok(f) => f,
            Err(e) => {
                unsafe { self.device.free_command_buffers(pool, &[cb]) };
                return Err(e);
            }
        };

        let res = (|| -> Result<(), vk::Result> {
            unsafe {
                self.device.begin_command_buffer(cb, &begin)?;
                record(&self.device, cb);
                self.device.end_command_buffer(cb)?;
                let cbs = [cb];
                let wait_stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait_semaphores.len()];
                let mut submit = vk::SubmitInfo::default().command_buffers(&cbs);
                if !wait_semaphores.is_empty() {
                    submit = submit
                        .wait_semaphores(wait_semaphores)
                        .wait_dst_stage_mask(&wait_stages);
                }
                self.device.queue_submit(queue, &[submit], fence)?;
                self.device
                    .wait_for_fences(&[fence], true, 10_000_000_000)?;
            }
            Ok(())
        })();

        unsafe {
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(pool, &[cb]);
        }
        res
    }

    fn create_buffer(
        &mut self,
        flags: u32,
        size: u64,
        usage: u32,
        sharing_mode: i32,
        queue_family_indices: &[u32],
    ) -> VkRpcResp {
        let mut info = vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::from_raw(flags))
            .size(size)
            .usage(vk::BufferUsageFlags::from_raw(usage))
            .sharing_mode(vk::SharingMode::from_raw(sharing_mode));
        if !queue_family_indices.is_empty() {
            info = info.queue_family_indices(queue_family_indices);
        }
        match unsafe { self.device.create_buffer(&info, None) } {
            Ok(buffer) => {
                let buffer_id = self.alloc_id();
                self.buffers.insert(buffer_id, buffer);
                VkRpcResp::BufferCreated { buffer_id }
            }
            Err(e) => vk_err(e, format!("create_buffer failed: {e:?}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn create_image(
        &mut self,
        flags: u32,
        image_type: i32,
        format: i32,
        extent: rpc::VkExtent3D,
        mip_levels: u32,
        array_layers: u32,
        samples: u32,
        tiling: i32,
        usage: u32,
        sharing_mode: i32,
        queue_family_indices: &[u32],
        initial_layout: i32,
    ) -> VkRpcResp {
        let mut info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::from_raw(flags))
            .image_type(vk::ImageType::from_raw(image_type))
            .format(vk::Format::from_raw(format))
            .extent(to_vk_extent3d(extent))
            .mip_levels(mip_levels)
            .array_layers(array_layers)
            .samples(vk::SampleCountFlags::from_raw(samples))
            .tiling(vk::ImageTiling::from_raw(tiling))
            .usage(vk::ImageUsageFlags::from_raw(usage))
            .sharing_mode(vk::SharingMode::from_raw(sharing_mode))
            .initial_layout(vk::ImageLayout::from_raw(initial_layout));
        if !queue_family_indices.is_empty() {
            info = info.queue_family_indices(queue_family_indices);
        }
        match unsafe { self.device.create_image(&info, None) } {
            Ok(image) => {
                let image_id = self.alloc_id();
                self.images.insert(
                    image_id,
                    ImageEntry {
                        image,
                        owned_by_swapchain: false,
                    },
                );
                VkRpcResp::ImageCreated { image_id }
            }
            Err(e) => {
                debug!(
                    "create_image failed: {e:?} (format={format}, type={image_type}, tiling={tiling}, usage=0x{usage:x}, flags=0x{flags:x}, extent={}x{}x{})",
                    extent.width, extent.height, extent.depth
                );
                vk_err(e, format!("create_image failed: {e:?}"))
            }
        }
    }

    // -----------------------------------------------------------------------
    // Shaders, Descriptors & Pipelines
    // -----------------------------------------------------------------------

    fn create_shader_module(&mut self, code: &[u8]) -> VkRpcResp {
        if code.len() < 4 || !code.len().is_multiple_of(4) {
            return vk_err(
                vk::Result::ERROR_INVALID_SHADER_NV,
                format!("invalid SPIR-V length: {}", code.len()),
            );
        }
        let magic = u32::from_le_bytes([code[0], code[1], code[2], code[3]]);
        if magic != SPIRV_MAGIC {
            return vk_err(
                vk::Result::ERROR_INVALID_SHADER_NV,
                format!("invalid SPIR-V magic: 0x{magic:08x} (expected 0x{SPIRV_MAGIC:08x})"),
            );
        }
        let words: Vec<u32> = code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        match unsafe { self.device.create_shader_module(&info, None) } {
            Ok(module) => {
                let module_id = self.alloc_id();
                self.shader_modules.insert(module_id, module);
                VkRpcResp::ShaderModuleCreated { module_id }
            }
            Err(e) => vk_err(e, format!("create_shader_module failed: {e:?}")),
        }
    }

    fn create_descriptor_set_layout(
        &mut self,
        flags: u32,
        bindings: &[rpc::VkDescriptorSetLayoutBinding],
    ) -> VkRpcResp {
        let mut sampler_vecs: Vec<Vec<vk::Sampler>> = Vec::with_capacity(bindings.len());
        for b in bindings {
            let mut v = Vec::with_capacity(b.immutable_samplers.len());
            for &sid in &b.immutable_samplers {
                let Some(&s) = self.samplers.get(&sid) else {
                    return missing_handle("sampler", sid);
                };
                v.push(s);
            }
            sampler_vecs.push(v);
        }

        let vk_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = bindings
            .iter()
            .zip(sampler_vecs.iter())
            .map(|(b, samplers)| {
                let mut vb = vk::DescriptorSetLayoutBinding::default()
                    .binding(b.binding)
                    .descriptor_type(vk::DescriptorType::from_raw(b.descriptor_type))
                    .descriptor_count(b.descriptor_count)
                    .stage_flags(vk::ShaderStageFlags::from_raw(b.stage_flags));
                if !samplers.is_empty() {
                    vb = vb.immutable_samplers(samplers);
                }
                vb
            })
            .collect();

        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::from_raw(flags))
            .bindings(&vk_bindings);
        match unsafe { self.device.create_descriptor_set_layout(&info, None) } {
            Ok(layout) => {
                let layout_id = self.alloc_id();
                self.descriptor_set_layouts.insert(layout_id, layout);
                VkRpcResp::DescriptorSetLayoutCreated { layout_id }
            }
            Err(e) => vk_err(e, format!("create_descriptor_set_layout failed: {e:?}")),
        }
    }

    fn update_descriptor_sets(
        &self,
        writes: &[rpc::VkWriteDescriptorSet],
        copies: &[rpc::VkCopyDescriptorSet],
    ) -> VkRpcResp {
        struct WriteStorage {
            dst_set: vk::DescriptorSet,
            images: Vec<vk::DescriptorImageInfo>,
            buffers: Vec<vk::DescriptorBufferInfo>,
        }

        let mut storage = Vec::with_capacity(writes.len());
        for w in writes {
            let Some(dst) = self.descriptor_sets.get(&w.dst_set) else {
                return missing_handle("descriptor_set", w.dst_set);
            };
            let mut images = Vec::with_capacity(w.image_info.len());
            for ii in &w.image_info {
                let sampler = if ii.sampler_id == 0 {
                    vk::Sampler::null()
                } else {
                    let Some(&s) = self.samplers.get(&ii.sampler_id) else {
                        return missing_handle("sampler", ii.sampler_id);
                    };
                    s
                };
                let image_view = if ii.image_view_id == 0 {
                    vk::ImageView::null()
                } else {
                    let Some(&v) = self.image_views.get(&ii.image_view_id) else {
                        return missing_handle("image_view", ii.image_view_id);
                    };
                    v
                };
                images.push(vk::DescriptorImageInfo {
                    sampler,
                    image_view,
                    image_layout: vk::ImageLayout::from_raw(ii.image_layout),
                });
            }
            let mut buffers = Vec::with_capacity(w.buffer_info.len());
            for bi in &w.buffer_info {
                let buffer = if bi.buffer_id == 0 {
                    vk::Buffer::null()
                } else {
                    let Some(&b) = self.buffers.get(&bi.buffer_id) else {
                        return missing_handle("buffer", bi.buffer_id);
                    };
                    b
                };
                buffers.push(vk::DescriptorBufferInfo {
                    buffer,
                    offset: bi.offset,
                    range: bi.range,
                });
            }
            storage.push(WriteStorage {
                dst_set: dst.set,
                images,
                buffers,
            });
        }

        let vk_writes: Vec<vk::WriteDescriptorSet<'_>> = writes
            .iter()
            .zip(storage.iter())
            .map(|(w, st)| {
                let mut vw = vk::WriteDescriptorSet::default()
                    .dst_set(st.dst_set)
                    .dst_binding(w.dst_binding)
                    .dst_array_element(w.dst_array_element)
                    .descriptor_type(vk::DescriptorType::from_raw(w.descriptor_type));
                if !st.images.is_empty() {
                    vw = vw.image_info(&st.images);
                }
                if !st.buffers.is_empty() {
                    vw = vw.buffer_info(&st.buffers);
                }
                vw
            })
            .collect();

        let mut vk_copies = Vec::with_capacity(copies.len());
        for c in copies {
            let Some(src) = self.descriptor_sets.get(&c.src_set) else {
                return missing_handle("descriptor_set", c.src_set);
            };
            let Some(dst) = self.descriptor_sets.get(&c.dst_set) else {
                return missing_handle("descriptor_set", c.dst_set);
            };
            vk_copies.push(
                vk::CopyDescriptorSet::default()
                    .src_set(src.set)
                    .src_binding(c.src_binding)
                    .src_array_element(c.src_array_element)
                    .dst_set(dst.set)
                    .dst_binding(c.dst_binding)
                    .dst_array_element(c.dst_array_element)
                    .descriptor_count(c.descriptor_count),
            );
        }

        unsafe {
            self.device.update_descriptor_sets(&vk_writes, &vk_copies);
        }
        VkRpcResp::Ok
    }

    fn prepare_shader_stage(
        &self,
        s: &rpc::VkPipelineShaderStageCreateInfo,
    ) -> Result<PreparedStage, VkRpcResp> {
        let &module = self
            .shader_modules
            .get(&s.module_id)
            .ok_or_else(|| missing_handle("shader_module", s.module_id))?;
        let name = CString::new(s.entry_point.as_str()).map_err(|_| {
            vk_err(
                vk::Result::ERROR_VALIDATION_FAILED_EXT,
                "shader entry_point contains interior NUL byte",
            )
        })?;
        let spec = s.specialization_info.as_ref().map(|si| {
            let entries: Vec<vk::SpecializationMapEntry> = si
                .map_entries
                .iter()
                .map(|e| vk::SpecializationMapEntry {
                    constant_id: e.constant_id,
                    offset: e.offset,
                    size: e.size as usize,
                })
                .collect();
            PreparedSpec {
                entries,
                data: si.data.clone(),
                info: vk::SpecializationInfo::default(),
            }
        });
        Ok(PreparedStage {
            flags: vk::PipelineShaderStageCreateFlags::from_raw(s.flags),
            stage: vk::ShaderStageFlags::from_raw(s.stage),
            module,
            name,
            spec,
        })
    }

    fn create_compute_pipelines(
        &mut self,
        create_infos: &[rpc::VkComputePipelineCreateInfo],
    ) -> VkRpcResp {
        if create_infos.is_empty() {
            return VkRpcResp::PipelinesCreated {
                pipeline_ids: Vec::new(),
            };
        }
        let mut stages: Vec<PreparedStage> = Vec::with_capacity(create_infos.len());
        let mut layouts: Vec<vk::PipelineLayout> = Vec::with_capacity(create_infos.len());
        let mut bases: Vec<vk::Pipeline> = Vec::with_capacity(create_infos.len());

        for ci in create_infos {
            match self.prepare_shader_stage(&ci.stage) {
                Ok(ps) => stages.push(ps),
                Err(resp) => return resp,
            }
            let Some(&layout) = self.pipeline_layouts.get(&ci.layout_id) else {
                return missing_handle("pipeline_layout", ci.layout_id);
            };
            layouts.push(layout);
            let base = if ci.base_pipeline_id == 0 {
                vk::Pipeline::null()
            } else {
                let Some(&bp) = self.pipelines.get(&ci.base_pipeline_id) else {
                    return missing_handle("pipeline", ci.base_pipeline_id);
                };
                bp
            };
            bases.push(base);
        }

        // Pin internal SpecializationInfo pointers before reading them.
        for st in &mut stages {
            st.finalize_spec();
        }

        let vk_infos: Vec<vk::ComputePipelineCreateInfo<'_>> = create_infos
            .iter()
            .enumerate()
            .map(|(i, ci)| {
                vk::ComputePipelineCreateInfo::default()
                    .flags(vk::PipelineCreateFlags::from_raw(ci.flags))
                    .stage(stages[i].as_vk())
                    .layout(layouts[i])
                    .base_pipeline_handle(bases[i])
                    .base_pipeline_index(ci.base_pipeline_index)
            })
            .collect();

        match unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &vk_infos, None)
        } {
            Ok(pipes) => {
                let mut pipeline_ids = Vec::with_capacity(pipes.len());
                for p in pipes {
                    let id = self.alloc_id();
                    self.pipelines.insert(id, p);
                    pipeline_ids.push(id);
                }
                VkRpcResp::PipelinesCreated { pipeline_ids }
            }
            Err((partial, e)) => {
                for p in partial {
                    if p != vk::Pipeline::null() {
                        unsafe { self.device.destroy_pipeline(p, None) };
                    }
                }
                vk_err(e, format!("create_compute_pipelines failed: {e:?}"))
            }
        }
    }

    fn create_graphics_pipelines(
        &mut self,
        create_infos: &[rpc::VkGraphicsPipelineCreateInfo],
    ) -> VkRpcResp {
        if create_infos.is_empty() {
            return VkRpcResp::PipelinesCreated {
                pipeline_ids: Vec::new(),
            };
        }

        // Build one pipeline at a time or in batch? One storage per pipeline keeps pointers simple
        // and clean, and avoids borrowing issues across multiple pNext chains.
        let mut created: Vec<vk::Pipeline> = Vec::with_capacity(create_infos.len());
        for ci in create_infos {
            match self.create_single_graphics_pipeline(ci) {
                Ok(p) => created.push(p),
                Err(resp) => {
                    for p in created {
                        unsafe { self.device.destroy_pipeline(p, None) };
                    }
                    return resp;
                }
            }
        }

        let mut pipeline_ids = Vec::with_capacity(created.len());
        for p in created {
            let id = self.alloc_id();
            self.pipelines.insert(id, p);
            pipeline_ids.push(id);
        }
        VkRpcResp::PipelinesCreated { pipeline_ids }
    }

    fn create_single_graphics_pipeline(
        &self,
        ci: &rpc::VkGraphicsPipelineCreateInfo,
    ) -> Result<vk::Pipeline, VkRpcResp> {
        let mut prepared_stages = Vec::with_capacity(ci.stages.len());
        for s in &ci.stages {
            prepared_stages.push(self.prepare_shader_stage(s)?);
        }
        for st in &mut prepared_stages {
            st.finalize_spec();
        }
        let vk_stages: Vec<vk::PipelineShaderStageCreateInfo<'_>> =
            prepared_stages.iter().map(|s| s.as_vk()).collect();

        let vi_bindings: Vec<vk::VertexInputBindingDescription> = ci
            .vertex_input
            .bindings
            .iter()
            .map(|b| vk::VertexInputBindingDescription {
                binding: b.binding,
                stride: b.stride,
                input_rate: vk::VertexInputRate::from_raw(b.input_rate),
            })
            .collect();
        let vi_attrs: Vec<vk::VertexInputAttributeDescription> = ci
            .vertex_input
            .attributes
            .iter()
            .map(|a| vk::VertexInputAttributeDescription {
                location: a.location,
                binding: a.binding,
                format: vk::Format::from_raw(a.format),
                offset: a.offset,
            })
            .collect();
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&vi_bindings)
            .vertex_attribute_descriptions(&vi_attrs);

        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::from_raw(ci.input_assembly.topology))
            .primitive_restart_enable(ci.input_assembly.primitive_restart_enable);

        let tess_state = ci.tessellation_patch_control_points.map(|pts| {
            vk::PipelineTessellationStateCreateInfo::default().patch_control_points(pts)
        });

        let viewports: Vec<vk::Viewport> = ci
            .viewport_state
            .as_ref()
            .map(|vs| vs.viewports.iter().copied().map(to_vk_viewport).collect())
            .unwrap_or_default();
        let scissors: Vec<vk::Rect2D> = ci
            .viewport_state
            .as_ref()
            .map(|vs| vs.scissors.iter().copied().map(to_vk_rect2d).collect())
            .unwrap_or_default();
        let viewport_state = ci.viewport_state.as_ref().map(|vs| {
            let mut info = vk::PipelineViewportStateCreateInfo::default();
            if !viewports.is_empty() {
                info = info.viewports(&viewports);
            } else {
                info = info.viewport_count(vs.viewport_count);
            }
            if !scissors.is_empty() {
                info = info.scissors(&scissors);
            } else {
                info = info.scissor_count(vs.scissor_count);
            }
            info
        });

        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(ci.rasterization.depth_clamp_enable)
            .rasterizer_discard_enable(ci.rasterization.rasterizer_discard_enable)
            .polygon_mode(vk::PolygonMode::from_raw(ci.rasterization.polygon_mode))
            .cull_mode(vk::CullModeFlags::from_raw(ci.rasterization.cull_mode))
            .front_face(vk::FrontFace::from_raw(ci.rasterization.front_face))
            .depth_bias_enable(ci.rasterization.depth_bias_enable)
            .depth_bias_constant_factor(ci.rasterization.depth_bias_constant_factor)
            .depth_bias_clamp(ci.rasterization.depth_bias_clamp)
            .depth_bias_slope_factor(ci.rasterization.depth_bias_slope_factor)
            .line_width(ci.rasterization.line_width);

        let multisample = ci.multisample.as_ref().map(|ms| {
            let mut info = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::from_raw(ms.rasterization_samples))
                .sample_shading_enable(ms.sample_shading_enable)
                .min_sample_shading(ms.min_sample_shading)
                .alpha_to_coverage_enable(ms.alpha_to_coverage_enable)
                .alpha_to_one_enable(ms.alpha_to_one_enable);
            if !ms.sample_mask.is_empty() {
                info = info.sample_mask(&ms.sample_mask);
            }
            info
        });

        let depth_stencil = ci.depth_stencil.as_ref().map(|ds| {
            vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(ds.depth_test_enable)
                .depth_write_enable(ds.depth_write_enable)
                .depth_compare_op(vk::CompareOp::from_raw(ds.depth_compare_op))
                .depth_bounds_test_enable(ds.depth_bounds_test_enable)
                .stencil_test_enable(ds.stencil_test_enable)
                .front(to_vk_stencil_op(ds.front))
                .back(to_vk_stencil_op(ds.back))
                .min_depth_bounds(ds.min_depth_bounds)
                .max_depth_bounds(ds.max_depth_bounds)
        });

        let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = ci
            .color_blend
            .as_ref()
            .map(|cb| {
                cb.attachments
                    .iter()
                    .map(|a| vk::PipelineColorBlendAttachmentState {
                        blend_enable: vk::Bool32::from(a.blend_enable),
                        src_color_blend_factor: vk::BlendFactor::from_raw(a.src_color_blend_factor),
                        dst_color_blend_factor: vk::BlendFactor::from_raw(a.dst_color_blend_factor),
                        color_blend_op: vk::BlendOp::from_raw(a.color_blend_op),
                        src_alpha_blend_factor: vk::BlendFactor::from_raw(a.src_alpha_blend_factor),
                        dst_alpha_blend_factor: vk::BlendFactor::from_raw(a.dst_alpha_blend_factor),
                        alpha_blend_op: vk::BlendOp::from_raw(a.alpha_blend_op),
                        color_write_mask: vk::ColorComponentFlags::from_raw(a.color_write_mask),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let color_blend = ci.color_blend.as_ref().map(|cb| {
            vk::PipelineColorBlendStateCreateInfo::default()
                .logic_op_enable(cb.logic_op_enable)
                .logic_op(vk::LogicOp::from_raw(cb.logic_op))
                .attachments(&blend_attachments)
                .blend_constants(cb.blend_constants)
        });

        let dyn_states: Vec<vk::DynamicState> = ci
            .dynamic_states
            .iter()
            .map(|&s| vk::DynamicState::from_raw(s))
            .collect();
        let dynamic_state = if !dyn_states.is_empty() {
            Some(vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states))
        } else {
            None
        };

        let &layout = self
            .pipeline_layouts
            .get(&ci.layout_id)
            .ok_or_else(|| missing_handle("pipeline_layout", ci.layout_id))?;
        let render_pass = if ci.render_pass_id == 0 {
            vk::RenderPass::null()
        } else {
            *self
                .render_passes
                .get(&ci.render_pass_id)
                .ok_or_else(|| missing_handle("render_pass", ci.render_pass_id))?
        };
        let base_pipeline = if ci.base_pipeline_id == 0 {
            vk::Pipeline::null()
        } else {
            *self
                .pipelines
                .get(&ci.base_pipeline_id)
                .ok_or_else(|| missing_handle("pipeline", ci.base_pipeline_id))?
        };

        let rendering_color_formats: Vec<vk::Format> = ci
            .rendering_info
            .as_ref()
            .map(|ri| {
                ri.color_attachment_formats
                    .iter()
                    .map(|&f| vk::Format::from_raw(f))
                    .collect()
            })
            .unwrap_or_default();
        let mut rendering_info = ci.rendering_info.as_ref().map(|ri| {
            vk::PipelineRenderingCreateInfo::default()
                .view_mask(ri.view_mask)
                .color_attachment_formats(&rendering_color_formats)
                .depth_attachment_format(vk::Format::from_raw(ri.depth_attachment_format))
                .stencil_attachment_format(vk::Format::from_raw(ri.stencil_attachment_format))
        });

        let mut gp_info = vk::GraphicsPipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::from_raw(ci.flags))
            .stages(&vk_stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .rasterization_state(&rasterization)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(ci.subpass)
            .base_pipeline_handle(base_pipeline)
            .base_pipeline_index(ci.base_pipeline_index);
        if let Some(ref ts) = tess_state {
            gp_info = gp_info.tessellation_state(ts);
        }
        if let Some(ref vs) = viewport_state {
            gp_info = gp_info.viewport_state(vs);
        }
        if let Some(ref ms) = multisample {
            gp_info = gp_info.multisample_state(ms);
        }
        if let Some(ref ds) = depth_stencil {
            gp_info = gp_info.depth_stencil_state(ds);
        }
        if let Some(ref cb) = color_blend {
            gp_info = gp_info.color_blend_state(cb);
        }
        if let Some(ref dyn_s) = dynamic_state {
            gp_info = gp_info.dynamic_state(dyn_s);
        }
        if let Some(ref mut ri) = rendering_info {
            gp_info = gp_info.push_next(ri);
        }

        match unsafe {
            self.device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
        } {
            Ok(mut pipes) => Ok(pipes.remove(0)),
            Err((partial, e)) => {
                for p in partial {
                    if p != vk::Pipeline::null() {
                        unsafe { self.device.destroy_pipeline(p, None) };
                    }
                }
                Err(vk_err(e, format!("create_graphics_pipelines failed: {e:?}")))
            }
        }
    }

    fn create_render_pass(
        &mut self,
        flags: u32,
        attachments: &[rpc::VkAttachmentDescription],
        subpasses: &[rpc::VkSubpassDescription],
        dependencies: &[rpc::VkSubpassDependency],
    ) -> VkRpcResp {
        let vk_attachments: Vec<vk::AttachmentDescription> = attachments
            .iter()
            .map(|a| vk::AttachmentDescription {
                flags: vk::AttachmentDescriptionFlags::from_raw(a.flags),
                format: vk::Format::from_raw(a.format),
                samples: vk::SampleCountFlags::from_raw(a.samples),
                load_op: vk::AttachmentLoadOp::from_raw(a.load_op),
                store_op: vk::AttachmentStoreOp::from_raw(a.store_op),
                stencil_load_op: vk::AttachmentLoadOp::from_raw(a.stencil_load_op),
                stencil_store_op: vk::AttachmentStoreOp::from_raw(a.stencil_store_op),
                initial_layout: vk::ImageLayout::from_raw(a.initial_layout),
                final_layout: vk::ImageLayout::from_raw(a.final_layout),
            })
            .collect();

        struct SubpassStorage {
            input: Vec<vk::AttachmentReference>,
            color: Vec<vk::AttachmentReference>,
            resolve: Vec<vk::AttachmentReference>,
            depth: Option<vk::AttachmentReference>,
            preserve: Vec<u32>,
        }
        let storage: Vec<SubpassStorage> = subpasses
            .iter()
            .map(|s| SubpassStorage {
                input: s
                    .input_attachments
                    .iter()
                    .copied()
                    .map(to_vk_attachment_ref)
                    .collect(),
                color: s
                    .color_attachments
                    .iter()
                    .copied()
                    .map(to_vk_attachment_ref)
                    .collect(),
                resolve: s
                    .resolve_attachments
                    .iter()
                    .copied()
                    .map(to_vk_attachment_ref)
                    .collect(),
                depth: s.depth_stencil_attachment.map(to_vk_attachment_ref),
                preserve: s.preserve_attachments.clone(),
            })
            .collect();

        let vk_subpasses: Vec<vk::SubpassDescription<'_>> = subpasses
            .iter()
            .zip(storage.iter())
            .map(|(s, st)| {
                let mut vs = vk::SubpassDescription::default()
                    .flags(vk::SubpassDescriptionFlags::from_raw(s.flags))
                    .pipeline_bind_point(vk::PipelineBindPoint::from_raw(s.pipeline_bind_point))
                    .input_attachments(&st.input)
                    .color_attachments(&st.color)
                    .preserve_attachments(&st.preserve);
                if !st.resolve.is_empty() {
                    vs = vs.resolve_attachments(&st.resolve);
                }
                if let Some(ref d) = st.depth {
                    vs = vs.depth_stencil_attachment(d);
                }
                vs
            })
            .collect();

        let vk_deps: Vec<vk::SubpassDependency> = dependencies
            .iter()
            .map(|d| vk::SubpassDependency {
                src_subpass: d.src_subpass,
                dst_subpass: d.dst_subpass,
                src_stage_mask: vk::PipelineStageFlags::from_raw(d.src_stage_mask),
                dst_stage_mask: vk::PipelineStageFlags::from_raw(d.dst_stage_mask),
                src_access_mask: vk::AccessFlags::from_raw(d.src_access_mask),
                dst_access_mask: vk::AccessFlags::from_raw(d.dst_access_mask),
                dependency_flags: vk::DependencyFlags::from_raw(d.dependency_flags),
            })
            .collect();

        let info = vk::RenderPassCreateInfo::default()
            .flags(vk::RenderPassCreateFlags::from_raw(flags))
            .attachments(&vk_attachments)
            .subpasses(&vk_subpasses)
            .dependencies(&vk_deps);
        match unsafe { self.device.create_render_pass(&info, None) } {
            Ok(rp) => {
                let render_pass_id = self.alloc_id();
                self.render_passes.insert(render_pass_id, rp);
                VkRpcResp::RenderPassCreated { render_pass_id }
            }
            Err(e) => vk_err(e, format!("create_render_pass failed: {e:?}")),
        }
    }

    // -----------------------------------------------------------------------
    // Batched Command Submission
    // -----------------------------------------------------------------------

    fn queue_submit(
        &mut self,
        queue_family: u32,
        queue_index: u32,
        wait_semaphores: &[rpc::VkSemaphoreSubmit],
        signal_semaphores: &[rpc::VkSemaphoreSubmit],
        fence_id: u64,
        commands: &[VkCmd],
    ) -> VkRpcResp {
        let (qfi, queue) = self.resolve_queue(queue_family, queue_index);
        let pool = self.queue_families[&qfi].1;

        let mut wait_sems = Vec::with_capacity(wait_semaphores.len());
        let mut wait_vals = Vec::with_capacity(wait_semaphores.len());
        let mut wait_stages = Vec::with_capacity(wait_semaphores.len());
        let mut has_timeline = false;
        let mut defer_wait = false;

        for ws in wait_semaphores {
            let Some(sem) = self.semaphores.get(&ws.semaphore_id) else {
                return missing_handle("semaphore", ws.semaphore_id);
            };
            if sem.is_timeline {
                has_timeline = true;
                if let Ok(cur) = unsafe { self.device.get_semaphore_counter_value(sem.semaphore) } {
                    if cur < ws.value {
                        defer_wait = true;
                    }
                }
            }
            wait_sems.push(sem.semaphore);
            wait_vals.push(ws.value);
            let st = vk::PipelineStageFlags::from_raw(ws.stage_mask as u32);
            wait_stages.push(if st.is_empty() {
                vk::PipelineStageFlags::ALL_COMMANDS
            } else {
                st
            });
        }

        let mut sig_sems = Vec::with_capacity(signal_semaphores.len());
        let mut sig_vals = Vec::with_capacity(signal_semaphores.len());
        for ss in signal_semaphores {
            let Some(sem) = self.semaphores.get(&ss.semaphore_id) else {
                return missing_handle("semaphore", ss.semaphore_id);
            };
            if sem.is_timeline {
                has_timeline = true;
            }
            sig_sems.push(sem.semaphore);
            sig_vals.push(ss.value);
        }

        let (fence, owns_fence) = if fence_id != 0 {
            let Some(&f) = self.fences.get(&fence_id) else {
                return missing_handle("fence", fence_id);
            };
            (f, false)
        } else {
            match unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None) } {
                Ok(f) => (f, true),
                Err(e) => return vk_err(e, format!("create internal fence failed: {e:?}")),
            }
        };

        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cb = match unsafe { self.device.allocate_command_buffers(&alloc) } {
            Ok(mut v) => v.remove(0),
            Err(e) => {
                if owns_fence {
                    unsafe { self.device.destroy_fence(fence, None) };
                }
                return vk_err(e, format!("allocate_command_buffers failed: {e:?}"));
            }
        };

        let cleanup_on_err = |dev: &ash::Device| unsafe {
            dev.free_command_buffers(pool, &[cb]);
            if owns_fence {
                dev.destroy_fence(fence, None);
            }
        };

        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        if let Err(e) = unsafe { self.device.begin_command_buffer(cb, &begin) } {
            cleanup_on_err(&self.device);
            return vk_err(e, format!("begin_command_buffer failed: {e:?}"));
        }

        for cmd in commands {
            if let Err(resp) = self.record_cmd(cb, cmd) {
                let _ = unsafe { self.device.end_command_buffer(cb) };
                cleanup_on_err(&self.device);
                return resp;
            }
        }

        if let Err(e) = unsafe { self.device.end_command_buffer(cb) } {
            cleanup_on_err(&self.device);
            return vk_err(e, format!("end_command_buffer failed: {e:?}"));
        }

        let cbs = [cb];
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_vals)
            .signal_semaphore_values(&sig_vals);
        let mut submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&cbs)
            .signal_semaphores(&sig_sems);
        if has_timeline {
            submit = submit.push_next(&mut timeline_info);
        }

        if let Err(e) = unsafe { self.device.queue_submit(queue, &[submit], fence) } {
            cleanup_on_err(&self.device);
            return vk_err(e, format!("queue_submit failed: {e:?}"));
        }

        if defer_wait {
            self.pending_submits.push(PendingSubmit {
                queue_family: qfi,
                cmd_buf: cb,
                fence,
                owns_fence,
                fence_id,
            });
            return VkRpcResp::Ok;
        }

        let wait_res = unsafe { self.device.wait_for_fences(&[fence], true, 10_000_000_000) };
        unsafe {
            self.device.free_command_buffers(pool, &[cb]);
            if owns_fence {
                self.device.destroy_fence(fence, None);
            }
        }
        match wait_res {
            Ok(()) => VkRpcResp::Ok,
            Err(e) => vk_err(e, format!("wait_for_fences after queue_submit failed: {e:?}")),
        }
    }

    fn record_cmd(&self, cb: vk::CommandBuffer, cmd: &VkCmd) -> Result<(), VkRpcResp> {
        let dev = &self.device;
        match cmd {
            VkCmd::BindPipeline {
                pipeline_bind_point,
                pipeline_id,
            } => {
                let &p = self
                    .pipelines
                    .get(pipeline_id)
                    .ok_or_else(|| missing_handle("pipeline", *pipeline_id))?;
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::from_raw(*pipeline_bind_point), p);
                }
            }
            VkCmd::BindDescriptorSets {
                pipeline_bind_point,
                layout_id,
                first_set,
                descriptor_set_ids,
                dynamic_offsets,
            } => {
                let &layout = self
                    .pipeline_layouts
                    .get(layout_id)
                    .ok_or_else(|| missing_handle("pipeline_layout", *layout_id))?;
                let mut sets = Vec::with_capacity(descriptor_set_ids.len());
                for &sid in descriptor_set_ids {
                    let entry = self
                        .descriptor_sets
                        .get(&sid)
                        .ok_or_else(|| missing_handle("descriptor_set", sid))?;
                    sets.push(entry.set);
                }
                unsafe {
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::from_raw(*pipeline_bind_point),
                        layout,
                        *first_set,
                        &sets,
                        dynamic_offsets,
                    );
                }
            }
            VkCmd::PushConstants {
                layout_id,
                stage_flags,
                offset,
                data,
            } => {
                let &layout = self
                    .pipeline_layouts
                    .get(layout_id)
                    .ok_or_else(|| missing_handle("pipeline_layout", *layout_id))?;
                unsafe {
                    dev.cmd_push_constants(
                        cb,
                        layout,
                        vk::ShaderStageFlags::from_raw(*stage_flags),
                        *offset,
                        data,
                    );
                }
            }
            VkCmd::Dispatch {
                group_count_x,
                group_count_y,
                group_count_z,
            } => unsafe {
                dev.cmd_dispatch(cb, *group_count_x, *group_count_y, *group_count_z);
            },
            VkCmd::DispatchIndirect { buffer_id, offset } => {
                let &buf = self
                    .buffers
                    .get(buffer_id)
                    .ok_or_else(|| missing_handle("buffer", *buffer_id))?;
                unsafe {
                    dev.cmd_dispatch_indirect(cb, buf, *offset);
                }
            }
            VkCmd::CopyBuffer {
                src_buffer_id,
                dst_buffer_id,
                regions,
            } => {
                let &src = self
                    .buffers
                    .get(src_buffer_id)
                    .ok_or_else(|| missing_handle("buffer", *src_buffer_id))?;
                let &dst = self
                    .buffers
                    .get(dst_buffer_id)
                    .ok_or_else(|| missing_handle("buffer", *dst_buffer_id))?;
                let vk_regions: Vec<vk::BufferCopy> = regions
                    .iter()
                    .map(|r| vk::BufferCopy {
                        src_offset: r.src_offset,
                        dst_offset: r.dst_offset,
                        size: r.size,
                    })
                    .collect();
                unsafe {
                    dev.cmd_copy_buffer(cb, src, dst, &vk_regions);
                }
            }
            VkCmd::FillBuffer {
                dst_buffer_id,
                dst_offset,
                size,
                data,
            } => {
                let &dst = self
                    .buffers
                    .get(dst_buffer_id)
                    .ok_or_else(|| missing_handle("buffer", *dst_buffer_id))?;
                unsafe {
                    dev.cmd_fill_buffer(cb, dst, *dst_offset, *size, *data);
                }
            }
            VkCmd::UpdateBuffer {
                dst_buffer_id,
                dst_offset,
                data,
            } => {
                let &dst = self
                    .buffers
                    .get(dst_buffer_id)
                    .ok_or_else(|| missing_handle("buffer", *dst_buffer_id))?;
                unsafe {
                    dev.cmd_update_buffer(cb, dst, *dst_offset, data);
                }
            }
            VkCmd::CopyBufferToImage {
                src_buffer_id,
                dst_image_id,
                dst_image_layout,
                regions,
            } => {
                let &src = self
                    .buffers
                    .get(src_buffer_id)
                    .ok_or_else(|| missing_handle("buffer", *src_buffer_id))?;
                let dst = self
                    .images
                    .get(dst_image_id)
                    .ok_or_else(|| missing_handle("image", *dst_image_id))?
                    .image;
                let vk_regions: Vec<vk::BufferImageCopy> =
                    regions.iter().copied().map(to_vk_buffer_image_copy).collect();
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        src,
                        dst,
                        vk::ImageLayout::from_raw(*dst_image_layout),
                        &vk_regions,
                    );
                }
            }
            VkCmd::CopyImageToBuffer {
                src_image_id,
                src_image_layout,
                dst_buffer_id,
                regions,
            } => {
                let src = self
                    .images
                    .get(src_image_id)
                    .ok_or_else(|| missing_handle("image", *src_image_id))?
                    .image;
                let &dst = self
                    .buffers
                    .get(dst_buffer_id)
                    .ok_or_else(|| missing_handle("buffer", *dst_buffer_id))?;
                let vk_regions: Vec<vk::BufferImageCopy> =
                    regions.iter().copied().map(to_vk_buffer_image_copy).collect();
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        src,
                        vk::ImageLayout::from_raw(*src_image_layout),
                        dst,
                        &vk_regions,
                    );
                }
            }
            VkCmd::CopyImage {
                src_image_id,
                src_image_layout,
                dst_image_id,
                dst_image_layout,
                regions,
            } => {
                let src = self
                    .images
                    .get(src_image_id)
                    .ok_or_else(|| missing_handle("image", *src_image_id))?
                    .image;
                let dst = self
                    .images
                    .get(dst_image_id)
                    .ok_or_else(|| missing_handle("image", *dst_image_id))?
                    .image;
                let vk_regions: Vec<vk::ImageCopy> = regions
                    .iter()
                    .map(|r| vk::ImageCopy {
                        src_subresource: to_vk_subresource_layers(r.src_subresource),
                        src_offset: to_vk_offset3d(r.src_offset),
                        dst_subresource: to_vk_subresource_layers(r.dst_subresource),
                        dst_offset: to_vk_offset3d(r.dst_offset),
                        extent: to_vk_extent3d(r.extent),
                    })
                    .collect();
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        src,
                        vk::ImageLayout::from_raw(*src_image_layout),
                        dst,
                        vk::ImageLayout::from_raw(*dst_image_layout),
                        &vk_regions,
                    );
                }
            }
            VkCmd::BlitImage {
                src_image_id,
                src_image_layout,
                dst_image_id,
                dst_image_layout,
                regions,
                filter,
            } => {
                let src = self
                    .images
                    .get(src_image_id)
                    .ok_or_else(|| missing_handle("image", *src_image_id))?
                    .image;
                let dst = self
                    .images
                    .get(dst_image_id)
                    .ok_or_else(|| missing_handle("image", *dst_image_id))?
                    .image;
                let vk_regions: Vec<vk::ImageBlit> = regions
                    .iter()
                    .map(|r| vk::ImageBlit {
                        src_subresource: to_vk_subresource_layers(r.src_subresource),
                        src_offsets: [
                            to_vk_offset3d(r.src_offsets[0]),
                            to_vk_offset3d(r.src_offsets[1]),
                        ],
                        dst_subresource: to_vk_subresource_layers(r.dst_subresource),
                        dst_offsets: [
                            to_vk_offset3d(r.dst_offsets[0]),
                            to_vk_offset3d(r.dst_offsets[1]),
                        ],
                    })
                    .collect();
                unsafe {
                    dev.cmd_blit_image(
                        cb,
                        src,
                        vk::ImageLayout::from_raw(*src_image_layout),
                        dst,
                        vk::ImageLayout::from_raw(*dst_image_layout),
                        &vk_regions,
                        vk::Filter::from_raw(*filter),
                    );
                }
            }
            VkCmd::ClearColorImage {
                image_id,
                image_layout,
                color,
                ranges,
            } => {
                let img = self
                    .images
                    .get(image_id)
                    .ok_or_else(|| missing_handle("image", *image_id))?
                    .image;
                let vk_color = vk::ClearColorValue { uint32: color.raw };
                let vk_ranges: Vec<vk::ImageSubresourceRange> =
                    ranges.iter().copied().map(to_vk_subresource_range).collect();
                unsafe {
                    dev.cmd_clear_color_image(
                        cb,
                        img,
                        vk::ImageLayout::from_raw(*image_layout),
                        &vk_color,
                        &vk_ranges,
                    );
                }
            }
            VkCmd::ClearDepthStencilImage {
                image_id,
                image_layout,
                depth_stencil,
                ranges,
            } => {
                let img = self
                    .images
                    .get(image_id)
                    .ok_or_else(|| missing_handle("image", *image_id))?
                    .image;
                let vk_ds = vk::ClearDepthStencilValue {
                    depth: depth_stencil.depth,
                    stencil: depth_stencil.stencil,
                };
                let vk_ranges: Vec<vk::ImageSubresourceRange> =
                    ranges.iter().copied().map(to_vk_subresource_range).collect();
                unsafe {
                    dev.cmd_clear_depth_stencil_image(
                        cb,
                        img,
                        vk::ImageLayout::from_raw(*image_layout),
                        &vk_ds,
                        &vk_ranges,
                    );
                }
            }
            VkCmd::PipelineBarrier {
                src_stage_mask,
                dst_stage_mask,
                dependency_flags,
                memory_barriers,
                buffer_memory_barriers,
                image_memory_barriers,
            } => {
                if self.supports_sync2 {
                    let mb2: Vec<vk::MemoryBarrier2<'_>> = memory_barriers
                        .iter()
                        .map(|m| {
                            vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                    non_zero_or(m.src_stage_mask, *src_stage_mask),
                                ))
                                .src_access_mask(vk::AccessFlags2::from_raw(m.src_access_mask))
                                .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                    non_zero_or(m.dst_stage_mask, *dst_stage_mask),
                                ))
                                .dst_access_mask(vk::AccessFlags2::from_raw(m.dst_access_mask))
                        })
                        .collect();
                    let mut bmb2 = Vec::with_capacity(buffer_memory_barriers.len());
                    for b in buffer_memory_barriers {
                        let &buf = self
                            .buffers
                            .get(&b.buffer_id)
                            .ok_or_else(|| missing_handle("buffer", b.buffer_id))?;
                        bmb2.push(
                            vk::BufferMemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                    non_zero_or(b.src_stage_mask, *src_stage_mask),
                                ))
                                .src_access_mask(vk::AccessFlags2::from_raw(b.src_access_mask))
                                .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                    non_zero_or(b.dst_stage_mask, *dst_stage_mask),
                                ))
                                .dst_access_mask(vk::AccessFlags2::from_raw(b.dst_access_mask))
                                .src_queue_family_index(b.src_queue_family_index)
                                .dst_queue_family_index(b.dst_queue_family_index)
                                .buffer(buf)
                                .offset(b.offset)
                                .size(b.size),
                        );
                    }
                    let mut imb2 = Vec::with_capacity(image_memory_barriers.len());
                    for im in image_memory_barriers {
                        let img = self
                            .images
                            .get(&im.image_id)
                            .ok_or_else(|| missing_handle("image", im.image_id))?
                            .image;
                        imb2.push(
                            vk::ImageMemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                    non_zero_or(im.src_stage_mask, *src_stage_mask),
                                ))
                                .src_access_mask(vk::AccessFlags2::from_raw(im.src_access_mask))
                                .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                    non_zero_or(im.dst_stage_mask, *dst_stage_mask),
                                ))
                                .dst_access_mask(vk::AccessFlags2::from_raw(im.dst_access_mask))
                                .old_layout(vk::ImageLayout::from_raw(im.old_layout))
                                .new_layout(vk::ImageLayout::from_raw(im.new_layout))
                                .src_queue_family_index(im.src_queue_family_index)
                                .dst_queue_family_index(im.dst_queue_family_index)
                                .image(img)
                                .subresource_range(to_vk_subresource_range(im.subresource_range)),
                        );
                    }
                    let dep = vk::DependencyInfo::default()
                        .dependency_flags(vk::DependencyFlags::from_raw(*dependency_flags))
                        .memory_barriers(&mb2)
                        .buffer_memory_barriers(&bmb2)
                        .image_memory_barriers(&imb2);
                    unsafe { dev.cmd_pipeline_barrier2(cb, &dep) };
                } else {
                    let mb: Vec<vk::MemoryBarrier<'_>> = memory_barriers
                        .iter()
                        .map(|m| {
                            vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::from_raw(m.src_access_mask as u32))
                                .dst_access_mask(vk::AccessFlags::from_raw(m.dst_access_mask as u32))
                        })
                        .collect();
                    let mut bmb = Vec::with_capacity(buffer_memory_barriers.len());
                    for b in buffer_memory_barriers {
                        let &buf = self
                            .buffers
                            .get(&b.buffer_id)
                            .ok_or_else(|| missing_handle("buffer", b.buffer_id))?;
                        bmb.push(
                            vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::from_raw(b.src_access_mask as u32))
                                .dst_access_mask(vk::AccessFlags::from_raw(b.dst_access_mask as u32))
                                .src_queue_family_index(b.src_queue_family_index)
                                .dst_queue_family_index(b.dst_queue_family_index)
                                .buffer(buf)
                                .offset(b.offset)
                                .size(b.size),
                        );
                    }
                    let mut imb = Vec::with_capacity(image_memory_barriers.len());
                    for im in image_memory_barriers {
                        let img = self
                            .images
                            .get(&im.image_id)
                            .ok_or_else(|| missing_handle("image", im.image_id))?
                            .image;
                        imb.push(
                            vk::ImageMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::from_raw(
                                    im.src_access_mask as u32,
                                ))
                                .dst_access_mask(vk::AccessFlags::from_raw(
                                    im.dst_access_mask as u32,
                                ))
                                .old_layout(vk::ImageLayout::from_raw(im.old_layout))
                                .new_layout(vk::ImageLayout::from_raw(im.new_layout))
                                .src_queue_family_index(im.src_queue_family_index)
                                .dst_queue_family_index(im.dst_queue_family_index)
                                .image(img)
                                .subresource_range(to_vk_subresource_range(im.subresource_range)),
                        );
                    }
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::from_raw(*src_stage_mask as u32),
                            vk::PipelineStageFlags::from_raw(*dst_stage_mask as u32),
                            vk::DependencyFlags::from_raw(*dependency_flags),
                            &mb,
                            &bmb,
                            &imb,
                        );
                    }
                }
            }
            VkCmd::BeginRenderPass {
                render_pass_id,
                framebuffer_id,
                render_area,
                clear_values,
                contents,
            } => {
                let &rp = self
                    .render_passes
                    .get(render_pass_id)
                    .ok_or_else(|| missing_handle("render_pass", *render_pass_id))?;
                let &fb = self
                    .framebuffers
                    .get(framebuffer_id)
                    .ok_or_else(|| missing_handle("framebuffer", *framebuffer_id))?;
                let vk_clears: Vec<vk::ClearValue> =
                    clear_values.iter().copied().map(to_vk_clear_value).collect();
                let info = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(to_vk_rect2d(*render_area))
                    .clear_values(&vk_clears);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &info, vk::SubpassContents::from_raw(*contents));
                }
            }
            VkCmd::NextSubpass { contents } => unsafe {
                dev.cmd_next_subpass(cb, vk::SubpassContents::from_raw(*contents));
            },
            VkCmd::EndRenderPass => unsafe {
                dev.cmd_end_render_pass(cb);
            },
            VkCmd::BeginRendering {
                flags,
                render_area,
                layer_count,
                view_mask,
                color_attachments,
                depth_attachment,
                stencil_attachment,
            } => {
                if !self.supports_dynamic_rendering {
                    return Err(vk_err(
                        vk::Result::ERROR_FEATURE_NOT_PRESENT,
                        "dynamic_rendering is not supported on this GPU",
                    ));
                }
                let mut vk_colors = Vec::with_capacity(color_attachments.len());
                for ca in color_attachments {
                    vk_colors.push(self.to_vk_rendering_attachment(ca)?);
                }
                let vk_depth = match depth_attachment {
                    Some(da) => Some(self.to_vk_rendering_attachment(da)?),
                    None => None,
                };
                let vk_stencil = match stencil_attachment {
                    Some(sa) => Some(self.to_vk_rendering_attachment(sa)?),
                    None => None,
                };
                let mut info = vk::RenderingInfo::default()
                    .flags(vk::RenderingFlags::from_raw(*flags))
                    .render_area(to_vk_rect2d(*render_area))
                    .layer_count(*layer_count)
                    .view_mask(*view_mask)
                    .color_attachments(&vk_colors);
                if let Some(ref d) = vk_depth {
                    info = info.depth_attachment(d);
                }
                if let Some(ref s) = vk_stencil {
                    info = info.stencil_attachment(s);
                }
                unsafe { dev.cmd_begin_rendering(cb, &info) };
            }
            VkCmd::EndRendering => {
                if !self.supports_dynamic_rendering {
                    return Err(vk_err(
                        vk::Result::ERROR_FEATURE_NOT_PRESENT,
                        "dynamic_rendering is not supported on this GPU",
                    ));
                }
                unsafe { dev.cmd_end_rendering(cb) };
            }
            VkCmd::BindVertexBuffers {
                first_binding,
                buffer_ids,
                offsets,
            } => {
                if buffer_ids.len() != offsets.len() {
                    return Err(vk_err(
                        vk::Result::ERROR_VALIDATION_FAILED_EXT,
                        "BindVertexBuffers: buffer_ids and offsets length mismatch",
                    ));
                }
                let mut bufs = Vec::with_capacity(buffer_ids.len());
                for &bid in buffer_ids {
                    if bid == 0 {
                        bufs.push(vk::Buffer::null());
                    } else {
                        let &b = self
                            .buffers
                            .get(&bid)
                            .ok_or_else(|| missing_handle("buffer", bid))?;
                        bufs.push(b);
                    }
                }
                unsafe { dev.cmd_bind_vertex_buffers(cb, *first_binding, &bufs, offsets) };
            }
            VkCmd::BindIndexBuffer {
                buffer_id,
                offset,
                index_type,
            } => {
                let &buf = self
                    .buffers
                    .get(buffer_id)
                    .ok_or_else(|| missing_handle("buffer", *buffer_id))?;
                unsafe {
                    dev.cmd_bind_index_buffer(cb, buf, *offset, vk::IndexType::from_raw(*index_type));
                }
            }
            VkCmd::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => unsafe {
                dev.cmd_draw(
                    cb,
                    *vertex_count,
                    *instance_count,
                    *first_vertex,
                    *first_instance,
                );
            },
            VkCmd::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => unsafe {
                dev.cmd_draw_indexed(
                    cb,
                    *index_count,
                    *instance_count,
                    *first_index,
                    *vertex_offset,
                    *first_instance,
                );
            },
            VkCmd::DrawIndirect {
                buffer_id,
                offset,
                draw_count,
                stride,
            } => {
                let &buf = self
                    .buffers
                    .get(buffer_id)
                    .ok_or_else(|| missing_handle("buffer", *buffer_id))?;
                unsafe { dev.cmd_draw_indirect(cb, buf, *offset, *draw_count, *stride) };
            }
            VkCmd::DrawIndexedIndirect {
                buffer_id,
                offset,
                draw_count,
                stride,
            } => {
                let &buf = self
                    .buffers
                    .get(buffer_id)
                    .ok_or_else(|| missing_handle("buffer", *buffer_id))?;
                unsafe { dev.cmd_draw_indexed_indirect(cb, buf, *offset, *draw_count, *stride) };
            }
            VkCmd::SetViewport {
                first_viewport,
                viewports,
            } => {
                let vps: Vec<vk::Viewport> =
                    viewports.iter().copied().map(to_vk_viewport).collect();
                unsafe { dev.cmd_set_viewport(cb, *first_viewport, &vps) };
            }
            VkCmd::SetScissor {
                first_scissor,
                scissors,
            } => {
                let scs: Vec<vk::Rect2D> = scissors.iter().copied().map(to_vk_rect2d).collect();
                unsafe { dev.cmd_set_scissor(cb, *first_scissor, &scs) };
            }
            VkCmd::SetBlendConstants { constants } => unsafe {
                dev.cmd_set_blend_constants(cb, constants);
            },
            VkCmd::SetLineWidth { line_width } => unsafe {
                dev.cmd_set_line_width(cb, *line_width);
            },
            VkCmd::SetCullMode { cull_mode } => {
                if self.api_version < vk::API_VERSION_1_3 {
                    return Err(vk_err(
                        vk::Result::ERROR_FEATURE_NOT_PRESENT,
                        "SetCullMode requires Vulkan 1.3",
                    ));
                }
                unsafe { dev.cmd_set_cull_mode(cb, vk::CullModeFlags::from_raw(*cull_mode)) };
            }
            VkCmd::SetFrontFace { front_face } => {
                if self.api_version < vk::API_VERSION_1_3 {
                    return Err(vk_err(
                        vk::Result::ERROR_FEATURE_NOT_PRESENT,
                        "SetFrontFace requires Vulkan 1.3",
                    ));
                }
                unsafe { dev.cmd_set_front_face(cb, vk::FrontFace::from_raw(*front_face)) };
            }
            VkCmd::SetPrimitiveTopology { primitive_topology } => {
                if self.api_version < vk::API_VERSION_1_3 {
                    return Err(vk_err(
                        vk::Result::ERROR_FEATURE_NOT_PRESENT,
                        "SetPrimitiveTopology requires Vulkan 1.3",
                    ));
                }
                unsafe {
                    dev.cmd_set_primitive_topology(
                        cb,
                        vk::PrimitiveTopology::from_raw(*primitive_topology),
                    );
                }
            }
            VkCmd::SetDepthTestEnable { enable } => {
                if self.api_version < vk::API_VERSION_1_3 {
                    return Err(vk_err(
                        vk::Result::ERROR_FEATURE_NOT_PRESENT,
                        "SetDepthTestEnable requires Vulkan 1.3",
                    ));
                }
                unsafe { dev.cmd_set_depth_test_enable(cb, *enable) };
            }
            VkCmd::SetDepthWriteEnable { enable } => {
                if self.api_version < vk::API_VERSION_1_3 {
                    return Err(vk_err(
                        vk::Result::ERROR_FEATURE_NOT_PRESENT,
                        "SetDepthWriteEnable requires Vulkan 1.3",
                    ));
                }
                unsafe { dev.cmd_set_depth_write_enable(cb, *enable) };
            }
            VkCmd::SetDepthCompareOp { compare_op } => {
                if self.api_version < vk::API_VERSION_1_3 {
                    return Err(vk_err(
                        vk::Result::ERROR_FEATURE_NOT_PRESENT,
                        "SetDepthCompareOp requires Vulkan 1.3",
                    ));
                }
                unsafe { dev.cmd_set_depth_compare_op(cb, vk::CompareOp::from_raw(*compare_op)) };
            }
            VkCmd::ResetQueryPool {
                query_pool_id,
                first_query,
                query_count,
            } => {
                let &qp = self
                    .query_pools
                    .get(query_pool_id)
                    .ok_or_else(|| missing_handle("query_pool", *query_pool_id))?;
                unsafe { dev.cmd_reset_query_pool(cb, qp, *first_query, *query_count) };
            }
            VkCmd::BeginQuery {
                query_pool_id,
                query,
                flags,
            } => {
                let &qp = self
                    .query_pools
                    .get(query_pool_id)
                    .ok_or_else(|| missing_handle("query_pool", *query_pool_id))?;
                unsafe {
                    dev.cmd_begin_query(cb, qp, *query, vk::QueryControlFlags::from_raw(*flags));
                }
            }
            VkCmd::EndQuery {
                query_pool_id,
                query,
            } => {
                let &qp = self
                    .query_pools
                    .get(query_pool_id)
                    .ok_or_else(|| missing_handle("query_pool", *query_pool_id))?;
                unsafe { dev.cmd_end_query(cb, qp, *query) };
            }
            VkCmd::WriteTimestamp {
                pipeline_stage,
                query_pool_id,
                query,
            } => {
                let &qp = self
                    .query_pools
                    .get(query_pool_id)
                    .ok_or_else(|| missing_handle("query_pool", *query_pool_id))?;
                unsafe {
                    dev.cmd_write_timestamp(
                        cb,
                        vk::PipelineStageFlags::from_raw(*pipeline_stage as u32),
                        qp,
                        *query,
                    );
                }
            }
        }
        Ok(())
    }

    fn to_vk_rendering_attachment(
        &self,
        a: &rpc::VkRenderingAttachmentInfo,
    ) -> Result<vk::RenderingAttachmentInfo<'static>, VkRpcResp> {
        let image_view = if a.image_view_id == 0 {
            vk::ImageView::null()
        } else {
            *self
                .image_views
                .get(&a.image_view_id)
                .ok_or_else(|| missing_handle("image_view", a.image_view_id))?
        };
        let resolve_image_view = if a.resolve_image_view_id == 0 {
            vk::ImageView::null()
        } else {
            *self
                .image_views
                .get(&a.resolve_image_view_id)
                .ok_or_else(|| missing_handle("image_view", a.resolve_image_view_id))?
        };
        Ok(vk::RenderingAttachmentInfo::default()
            .image_view(image_view)
            .image_layout(vk::ImageLayout::from_raw(a.image_layout))
            .resolve_mode(vk::ResolveModeFlags::from_raw(a.resolve_mode))
            .resolve_image_view(resolve_image_view)
            .resolve_image_layout(vk::ImageLayout::from_raw(a.resolve_image_layout))
            .load_op(vk::AttachmentLoadOp::from_raw(a.load_op))
            .store_op(vk::AttachmentStoreOp::from_raw(a.store_op))
            .clear_value(to_vk_clear_value(a.clear_value)))
    }

    // -----------------------------------------------------------------------
    // WSI / Swapchain (tight-stride linear readback bypassing NVIDIA EGL bug)
    // -----------------------------------------------------------------------

    fn create_swapchain(
        &mut self,
        width: u32,
        height: u32,
        format: i32,
        image_count: u32,
        allocated_bytes: &mut u64,
        vram_quota_bytes: u64,
    ) -> VkRpcResp {
        if width == 0 || height == 0 || width > MAX_SWAPCHAIN_DIM || height > MAX_SWAPCHAIN_DIM {
            return vk_err(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                format!("invalid swapchain dimensions: {width}x{height}"),
            );
        }
        let count = image_count.clamp(1, MAX_SWAPCHAIN_IMAGES) as usize;
        let pixel_bytes = (width as u64)
            .saturating_mul(height as u64)
            .saturating_mul(4);
        let est_total = pixel_bytes.saturating_mul(count as u64 + 1);
        if allocated_bytes.saturating_add(est_total) > vram_quota_bytes {
            return vk_err(
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                format!(
                    "VRAM quota exceeded creating swapchain ({width}x{height}x{count}, est {est_total} bytes)"
                ),
            );
        }

        let (staging_buffer, staging_memory, staging_size) =
            match self.alloc_staging_buffer(pixel_bytes, vk::BufferUsageFlags::TRANSFER_DST) {
                Ok(v) => v,
                Err(e) => return vk_err(e, format!("swapchain staging buffer failed: {e:?}")),
            };

        let mut sc_images: Vec<SwapchainImage> = Vec::with_capacity(count);
        let mut image_ids: Vec<u64> = Vec::with_capacity(count);
        let mut total_added = staging_size;

        for _ in 0..count {
            let img_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::from_raw(format))
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::SAMPLED,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);

            let image = match unsafe { self.device.create_image(&img_info, None) } {
                Ok(i) => i,
                Err(e) => {
                    self.cleanup_partial_swapchain(staging_buffer, staging_memory, sc_images);
                    return vk_err(e, format!("swapchain create_image failed: {e:?}"));
                }
            };
            let reqs = unsafe { self.device.get_image_memory_requirements(image) };
            let mem_type = find_memory_type(
                &self.memory_properties,
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|| {
                find_memory_type(
                    &self.memory_properties,
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::empty(),
                )
            });
            let Some(mem_type) = mem_type else {
                unsafe { self.device.destroy_image(image, None) };
                self.cleanup_partial_swapchain(staging_buffer, staging_memory, sc_images);
                return vk_err(
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                    "no suitable memory type for swapchain image",
                );
            };
            if allocated_bytes
                .saturating_add(total_added)
                .saturating_add(reqs.size)
                > vram_quota_bytes
            {
                unsafe { self.device.destroy_image(image, None) };
                self.cleanup_partial_swapchain(staging_buffer, staging_memory, sc_images);
                return vk_err(
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                    "VRAM quota exceeded allocating swapchain image",
                );
            }
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mem_type);
            let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
                Ok(m) => m,
                Err(e) => {
                    unsafe { self.device.destroy_image(image, None) };
                    self.cleanup_partial_swapchain(staging_buffer, staging_memory, sc_images);
                    return vk_err(e, format!("swapchain allocate_memory failed: {e:?}"));
                }
            };
            if let Err(e) = unsafe { self.device.bind_image_memory(image, memory, 0) } {
                unsafe {
                    self.device.destroy_image(image, None);
                    self.device.free_memory(memory, None);
                }
                self.cleanup_partial_swapchain(staging_buffer, staging_memory, sc_images);
                return vk_err(e, format!("swapchain bind_image_memory failed: {e:?}"));
            }

            let image_id = self.alloc_id();
            total_added = total_added.saturating_add(reqs.size);
            sc_images.push(SwapchainImage {
                image_id,
                image,
                memory,
                memory_size: reqs.size,
            });
            image_ids.push(image_id);
        }

        for img in &sc_images {
            self.images.insert(
                img.image_id,
                ImageEntry {
                    image: img.image,
                    owned_by_swapchain: true,
                },
            );
        }
        *allocated_bytes = allocated_bytes.saturating_add(total_added);

        let swapchain_id = self.alloc_id();
        self.swapchains.insert(
            swapchain_id,
            SwapchainEntry {
                width,
                height,
                format,
                images: sc_images,
                staging_buffer,
                staging_memory,
                staging_size,
                next_image_index: 0,
                frame_counter: 0,
            },
        );
        VkRpcResp::SwapchainCreated {
            swapchain_id,
            image_ids,
        }
    }

    fn cleanup_partial_swapchain(
        &self,
        staging_buffer: vk::Buffer,
        staging_memory: vk::DeviceMemory,
        images: Vec<SwapchainImage>,
    ) {
        unsafe {
            self.device.destroy_buffer(staging_buffer, None);
            self.device.free_memory(staging_memory, None);
            for img in images {
                self.device.destroy_image(img.image, None);
                self.device.free_memory(img.memory, None);
            }
        }
    }

    fn destroy_swapchain(&mut self, swapchain_id: u64, allocated_bytes: &mut u64) -> VkRpcResp {
        if swapchain_id == 0 {
            return VkRpcResp::Ok;
        }
        let Some(sc) = self.swapchains.remove(&swapchain_id) else {
            return missing_handle("swapchain", swapchain_id);
        };
        let mut freed = sc.staging_size;
        unsafe {
            self.device.destroy_buffer(sc.staging_buffer, None);
            self.device.free_memory(sc.staging_memory, None);
            for img in sc.images {
                self.images.remove(&img.image_id);
                self.device.destroy_image(img.image, None);
                self.device.free_memory(img.memory, None);
                freed = freed.saturating_add(img.memory_size);
            }
        }
        *allocated_bytes = allocated_bytes.saturating_sub(freed);
        VkRpcResp::Ok
    }

    fn acquire_next_image(
        &mut self,
        swapchain_id: u64,
        semaphore_id: u64,
        fence_id: u64,
    ) -> VkRpcResp {
        let sem = if semaphore_id != 0 {
            match self.semaphores.get(&semaphore_id) {
                Some(s) => Some(s.semaphore),
                None => return missing_handle("semaphore", semaphore_id),
            }
        } else {
            None
        };
        let fence = if fence_id != 0 {
            match self.fences.get(&fence_id) {
                Some(&f) => f,
                None => return missing_handle("fence", fence_id),
            }
        } else {
            vk::Fence::null()
        };

        let Some(sc) = self.swapchains.get_mut(&swapchain_id) else {
            return missing_handle("swapchain", swapchain_id);
        };
        let image_index = sc.next_image_index;
        sc.next_image_index = (sc.next_image_index + 1) % (sc.images.len() as u32);

        if sem.is_some() || fence != vk::Fence::null() {
            let sig_sems: Vec<vk::Semaphore> = sem.into_iter().collect();
            let submit = vk::SubmitInfo::default().signal_semaphores(&sig_sems);
            if let Err(e) = unsafe { self.device.queue_submit(self.primary_queue, &[submit], fence) }
            {
                return vk_err(e, format!("AcquireNextImage signal failed: {e:?}"));
            }
        }

        VkRpcResp::ImageAcquired {
            image_index,
            result: vk::Result::SUCCESS.as_raw(),
        }
    }

    fn present_swapchain(
        &mut self,
        swapchain_id: u64,
        image_index: u32,
        wait_semaphores: &[u64],
        mode: PresentMode,
        on_direct_present: Option<DirectPresentCallback<'_>>,
    ) -> VkRpcResp {
        let mut vk_wait_sems = Vec::with_capacity(wait_semaphores.len());
        for &sid in wait_semaphores {
            let Some(sem) = self.semaphores.get(&sid) else {
                return missing_handle("semaphore", sid);
            };
            vk_wait_sems.push(sem.semaphore);
        }

        let Some(sc) = self.swapchains.get(&swapchain_id) else {
            return missing_handle("swapchain", swapchain_id);
        };
        let Some(sc_img) = sc.images.get(image_index as usize) else {
            return vk_err(
                vk::Result::ERROR_OUT_OF_DATE_KHR,
                format!(
                    "PresentSwapchain image_index {image_index} out of range (len={})",
                    sc.images.len()
                ),
            );
        };

        let width = sc.width;
        let height = sc.height;
        let format = sc.format;
        let stride = width * 4;
        let byte_len = (stride as u64) * (height as u64);
        if mode == PresentMode::ReadbackLinear && byte_len > MAX_READBACK_BYTES as u64 {
            return vk_err(
                vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                format!("PresentSwapchain readback size {byte_len} exceeds max payload"),
            );
        }
        let src_image = sc_img.image;
        let staging_buffer = sc.staging_buffer;
        let staging_memory = sc.staging_memory;

        let subresource_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let copy_region = vk::BufferImageCopy {
            buffer_offset: 0,
            // buffer_row_length = 0 guarantees exact tight stride = width * 4 bytes,
            // completely avoiding NVIDIA's EGL_DMA_BUF_PLANE0_PITCH_EXT row-pitch skew.
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
        };

        let copy_res = self.run_one_time_cmd(
            self.primary_queue_family,
            self.primary_queue,
            &vk_wait_sems,
            |dev, cb| unsafe {
                let to_src = vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(src_image)
                    .subresource_range(subresource_range);
                dev.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_src],
                );
                dev.cmd_copy_image_to_buffer(
                    cb,
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging_buffer,
                    &[copy_region],
                );
                let to_present = vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(src_image)
                    .subresource_range(subresource_range);
                let host_barrier = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(staging_buffer)
                    .offset(0)
                    .size(byte_len);
                dev.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[host_barrier],
                    &[to_present],
                );
            },
        );
        if let Err(e) = copy_res {
            return vk_err(e, format!("PresentSwapchain copy failed: {e:?}"));
        }

        let mut pixels = vec![0u8; byte_len as usize];
        let map_res: Result<(), vk::Result> = (|| unsafe {
            let ptr = self.device.map_memory(
                staging_memory,
                0,
                byte_len,
                vk::MemoryMapFlags::empty(),
            )? as *const u8;
            std::ptr::copy_nonoverlapping(ptr, pixels.as_mut_ptr(), byte_len as usize);
            self.device.unmap_memory(staging_memory);
            Ok(())
        })();
        if let Err(e) = map_res {
            return vk_err(e, format!("PresentSwapchain readback map failed: {e:?}"));
        }

        match mode {
            PresentMode::ReadbackLinear => VkRpcResp::PresentedReadback {
                width,
                height,
                stride,
                format,
                pixels,
            },
            PresentMode::DirectStream => {
                let frame_id = if let Some(sc_mut) = self.swapchains.get_mut(&swapchain_id) {
                    sc_mut.frame_counter = sc_mut.frame_counter.wrapping_add(1);
                    sc_mut.frame_counter
                } else {
                    0
                };
                if let Some(cb) = on_direct_present {
                    cb(width, height, format, pixels, frame_id);
                }
                VkRpcResp::PresentedDirect { frame_id }
            }
        }
    }
}

impl Drop for VkContextState {
    fn drop(&mut self) {
        self.destroy();
    }
}

// ---------------------------------------------------------------------------
// Conversion & helper types
// ---------------------------------------------------------------------------

struct PreparedSpec {
    entries: Vec<vk::SpecializationMapEntry>,
    data: Vec<u8>,
    info: vk::SpecializationInfo<'static>,
}

struct PreparedStage {
    flags: vk::PipelineShaderStageCreateFlags,
    stage: vk::ShaderStageFlags,
    module: vk::ShaderModule,
    name: CString,
    spec: Option<PreparedSpec>,
}

impl PreparedStage {
    fn finalize_spec(&mut self) {
        if let Some(ref mut spec) = self.spec {
            spec.info.map_entry_count = spec.entries.len() as u32;
            spec.info.p_map_entries = spec.entries.as_ptr();
            spec.info.data_size = spec.data.len();
            spec.info.p_data = spec.data.as_ptr() as *const c_void;
        }
    }

    fn as_vk(&self) -> vk::PipelineShaderStageCreateInfo<'_> {
        let mut info = vk::PipelineShaderStageCreateInfo::default()
            .flags(self.flags)
            .stage(self.stage)
            .module(self.module)
            .name(&self.name);
        if let Some(ref spec) = self.spec {
            info.p_specialization_info = &spec.info as *const vk::SpecializationInfo<'_>;
        }
        info
    }
}

#[inline]
fn non_zero_or(v: u64, fallback: u64) -> u64 {
    if v != 0 {
        v
    } else {
        fallback
    }
}

#[inline]
fn align_non_coherent_range(offset: u64, size: u64, mem_size: u64, atom: u64) -> (u64, u64) {
    let a = atom.max(1);
    let aligned_off = (offset / a) * a;
    let end = offset.saturating_add(size).min(mem_size);
    let aligned_end = end.div_ceil(a).saturating_mul(a).min(mem_size);
    if aligned_end == mem_size {
        (aligned_off, vk::WHOLE_SIZE)
    } else {
        (aligned_off, aligned_end.saturating_sub(aligned_off))
    }
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_filter: u32,
    properties: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for i in 0..mem_props.memory_type_count {
        let supported = (type_filter & (1 << i)) != 0;
        let has_props = mem_props.memory_types[i as usize]
            .property_flags
            .contains(properties);
        if supported && has_props {
            return Some(i);
        }
    }
    None
}

#[inline]
fn to_vk_offset3d(o: rpc::VkOffset3D) -> vk::Offset3D {
    vk::Offset3D {
        x: o.x,
        y: o.y,
        z: o.z,
    }
}

#[inline]
fn to_vk_extent3d(e: rpc::VkExtent3D) -> vk::Extent3D {
    vk::Extent3D {
        width: e.width,
        height: e.height,
        depth: e.depth,
    }
}

#[inline]
fn to_vk_rect2d(r: rpc::VkRect2D) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D {
            x: r.offset.x,
            y: r.offset.y,
        },
        extent: vk::Extent2D {
            width: r.extent.width,
            height: r.extent.height,
        },
    }
}

#[inline]
fn to_vk_viewport(v: rpc::VkViewport) -> vk::Viewport {
    vk::Viewport {
        x: v.x,
        y: v.y,
        width: v.width,
        height: v.height,
        min_depth: v.min_depth,
        max_depth: v.max_depth,
    }
}

#[inline]
fn to_vk_components(c: rpc::VkComponentMapping) -> vk::ComponentMapping {
    vk::ComponentMapping {
        r: vk::ComponentSwizzle::from_raw(c.r),
        g: vk::ComponentSwizzle::from_raw(c.g),
        b: vk::ComponentSwizzle::from_raw(c.b),
        a: vk::ComponentSwizzle::from_raw(c.a),
    }
}

#[inline]
fn to_vk_subresource_range(r: rpc::VkImageSubresourceRange) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::from_raw(r.aspect_mask),
        base_mip_level: r.base_mip_level,
        level_count: r.level_count,
        base_array_layer: r.base_array_layer,
        layer_count: r.layer_count,
    }
}

#[inline]
fn to_vk_subresource_layers(l: rpc::VkImageSubresourceLayers) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::from_raw(l.aspect_mask),
        mip_level: l.mip_level,
        base_array_layer: l.base_array_layer,
        layer_count: l.layer_count,
    }
}

#[inline]
fn to_vk_buffer_image_copy(r: rpc::VkBufferImageCopy) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        buffer_offset: r.buffer_offset,
        buffer_row_length: r.buffer_row_length,
        buffer_image_height: r.buffer_image_height,
        image_subresource: to_vk_subresource_layers(r.image_subresource),
        image_offset: to_vk_offset3d(r.image_offset),
        image_extent: to_vk_extent3d(r.image_extent),
    }
}

#[inline]
fn to_vk_clear_value(c: rpc::VkClearValue) -> vk::ClearValue {
    match c {
        rpc::VkClearValue::Color(col) => vk::ClearValue {
            color: vk::ClearColorValue { uint32: col.raw },
        },
        rpc::VkClearValue::DepthStencil(ds) => vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: ds.depth,
                stencil: ds.stencil,
            },
        },
    }
}

#[inline]
fn to_vk_stencil_op(s: rpc::VkStencilOpState) -> vk::StencilOpState {
    vk::StencilOpState {
        fail_op: vk::StencilOp::from_raw(s.fail_op),
        pass_op: vk::StencilOp::from_raw(s.pass_op),
        depth_fail_op: vk::StencilOp::from_raw(s.depth_fail_op),
        compare_op: vk::CompareOp::from_raw(s.compare_op),
        compare_mask: s.compare_mask,
        write_mask: s.write_mask,
        reference: s.reference,
    }
}

#[inline]
fn to_vk_attachment_ref(r: rpc::VkAttachmentReference) -> vk::AttachmentReference {
    vk::AttachmentReference {
        attachment: r.attachment,
        layout: vk::ImageLayout::from_raw(r.layout),
    }
}

// ---------------------------------------------------------------------------
// Unit & hardware integration tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan_engine::{VulkanEngine, COMPUTE_VERIFY_SPV, DEFAULT_HOST_VRAM_RESERVE_MB};
    use infinigpu_proto::vk_rpc as rpc;

    /// Fullscreen-centered triangle vertex shader (`glslc --target-env=vulkan1.0 -O`).
    const TRI_VERT_SPV: &[u32] = &[
        0x07230203, 0x00010000, 0x000d000b, 0x00000028, 0x00000000, 0x00020011, 0x00000001,
        0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
        0x00000000, 0x00000001, 0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000,
        0x0000000d, 0x0000001b, 0x00030047, 0x0000000b, 0x00000002, 0x00050048, 0x0000000b,
        0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000000b, 0x00000001, 0x0000000b,
        0x00000001, 0x00050048, 0x0000000b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048,
        0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x0000001b, 0x0000000b,
        0x0000002a, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
        0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040015,
        0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000001,
        0x0004001c, 0x0000000a, 0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007,
        0x00000006, 0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003, 0x0000000b,
        0x0004003b, 0x0000000c, 0x0000000d, 0x00000003, 0x00040015, 0x0000000e, 0x00000020,
        0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000, 0x00040017, 0x00000010,
        0x00000006, 0x00000002, 0x0004002b, 0x00000008, 0x00000011, 0x00000003, 0x0004001c,
        0x00000012, 0x00000010, 0x00000011, 0x0004002b, 0x00000006, 0x00000013, 0x00000000,
        0x0004002b, 0x00000006, 0x00000014, 0xbf000000, 0x0005002c, 0x00000010, 0x00000015,
        0x00000013, 0x00000014, 0x0004002b, 0x00000006, 0x00000016, 0x3f000000, 0x0005002c,
        0x00000010, 0x00000017, 0x00000016, 0x00000016, 0x0005002c, 0x00000010, 0x00000018,
        0x00000014, 0x00000016, 0x0006002c, 0x00000012, 0x00000019, 0x00000015, 0x00000017,
        0x00000018, 0x00040020, 0x0000001a, 0x00000001, 0x0000000e, 0x0004003b, 0x0000001a,
        0x0000001b, 0x00000001, 0x00040020, 0x0000001d, 0x00000007, 0x00000012, 0x00040020,
        0x0000001f, 0x00000007, 0x00000010, 0x0004002b, 0x00000006, 0x00000022, 0x3f800000,
        0x00040020, 0x00000026, 0x00000003, 0x00000007, 0x00050036, 0x00000002, 0x00000004,
        0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x0000001d, 0x0000001e,
        0x00000007, 0x0004003d, 0x0000000e, 0x0000001c, 0x0000001b, 0x0003003e, 0x0000001e,
        0x00000019, 0x00050041, 0x0000001f, 0x00000020, 0x0000001e, 0x0000001c, 0x0004003d,
        0x00000010, 0x00000021, 0x00000020, 0x00050051, 0x00000006, 0x00000023, 0x00000021,
        0x00000000, 0x00050051, 0x00000006, 0x00000024, 0x00000021, 0x00000001, 0x00070050,
        0x00000007, 0x00000025, 0x00000023, 0x00000024, 0x00000013, 0x00000022, 0x00050041,
        0x00000026, 0x00000027, 0x0000000d, 0x0000000f, 0x0003003e, 0x00000027, 0x00000025,
        0x000100fd, 0x00010038,
    ];

    /// Solid green fragment shader (`glslc --target-env=vulkan1.0 -O`).
    const TRI_FRAG_SPV: &[u32] = &[
        0x07230203, 0x00010000, 0x000d000b, 0x0000000d, 0x00000000, 0x00020011, 0x00000001,
        0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
        0x00000000, 0x00000001, 0x0006000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000,
        0x00000009, 0x00030010, 0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e,
        0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
        0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020,
        0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003,
        0x0004002b, 0x00000006, 0x0000000a, 0x00000000, 0x0004002b, 0x00000006, 0x0000000b,
        0x3f800000, 0x0007002c, 0x00000007, 0x0000000c, 0x0000000a, 0x0000000b, 0x0000000a,
        0x0000000b, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
        0x00000005, 0x0003003e, 0x00000009, 0x0000000c, 0x000100fd, 0x00010038,
    ];

    fn spv_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn try_engine() -> Option<VulkanEngine> {
        VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).ok()
    }

    fn find_host_visible_type(info: &rpc::VkPhysicalDeviceInfo, type_bits: u32) -> u32 {
        let want = (vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
            .as_raw();
        info.memory_properties
            .memory_types
            .iter()
            .enumerate()
            .find(|(i, mt)| (type_bits & (1 << i)) != 0 && (mt.property_flags & want) == want)
            .map(|(i, _)| i as u32)
            .expect("host visible memory type")
    }

    #[test]
    fn dispatcher_physical_device_query_and_no_bda() {
        let Some(engine) = try_engine() else {
            eprintln!("skipping: no Vulkan GPU available");
            return;
        };
        let resp = engine.handle_vk_bin(VkRpcReq::GetPhysicalDeviceInfo { gpu_index: 0 }, None);
        let VkRpcResp::PhysicalDeviceInfo(info) = resp else {
            panic!("expected PhysicalDeviceInfo, got {resp:?}");
        };
        assert!(!info.properties.device_name.is_empty());
        assert!(!info.queue_families.is_empty());
        assert!(!info.memory_properties.memory_types.is_empty());
        assert!(!info.memory_properties.memory_heaps.is_empty());
        assert!(!info.format_properties.is_empty());
        assert!(!info.features12.buffer_device_address);
        assert!(!info.features12.buffer_device_address_capture_replay);
        assert!(!info.features12.buffer_device_address_multi_device);
        assert!(
            !info
                .supported_extensions
                .iter()
                .any(|e| e.extension_name == "VK_KHR_buffer_device_address"),
            "VK_KHR_buffer_device_address must not be advertised"
        );
        assert!(info
            .supported_extensions
            .iter()
            .any(|e| e.extension_name == "VK_KHR_swapchain"));
    }

    #[test]
    fn dispatcher_memory_roundtrip_quota_and_spirv_validation() {
        let Some(engine) = try_engine() else {
            return;
        };
        let (ctx_id, _, _) = engine.create_context(0, Some(64), None, None).unwrap();
        let VkRpcResp::PhysicalDeviceInfo(info) =
            engine.handle_vk_bin(VkRpcReq::GetPhysicalDeviceInfo { gpu_index: 0 }, None)
        else {
            panic!("expected PhysicalDeviceInfo");
        };
        let hv_type = find_host_visible_type(&info, u32::MAX);

        // Allocate, flush, invalidate roundtrip.
        let VkRpcResp::MemoryAllocated { mem_id } = engine.handle_vk_bin(
            VkRpcReq::AllocateMemory {
                context_id: ctx_id,
                size: 4096,
                memory_type_index: hv_type,
            },
            None,
        ) else {
            panic!("AllocateMemory failed");
        };
        let payload = b"InfiniGPU binary vk_rpc memory roundtrip!";
        assert!(matches!(
            engine.handle_vk_bin(
                VkRpcReq::FlushMemory {
                    context_id: ctx_id,
                    mem_id,
                    offset: 64,
                    data: payload.to_vec(),
                },
                None,
            ),
            VkRpcResp::Ok
        ));
        let VkRpcResp::MemoryData { data } = engine.handle_vk_bin(
            VkRpcReq::InvalidateMemory {
                context_id: ctx_id,
                mem_id,
                offset: 64,
                size: payload.len() as u64,
            },
            None,
        ) else {
            panic!("InvalidateMemory failed");
        };
        assert_eq!(data, payload);

        // Quota exceeded (context quota is 64 MiB).
        let quota_resp = engine.handle_vk_bin(
            VkRpcReq::AllocateMemory {
                context_id: ctx_id,
                size: 128 * 1024 * 1024,
                memory_type_index: hv_type,
            },
            None,
        );
        assert!(matches!(
            quota_resp,
            VkRpcResp::Error { vk_result, .. }
                if vk_result == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw()
        ));

        // Invalid SPIR-V magic rejected.
        let bad_spv = engine.handle_vk_bin(
            VkRpcReq::CreateShaderModule {
                context_id: ctx_id,
                code: vec![0xDE, 0xAD, 0xBE, 0xEF],
            },
            None,
        );
        assert!(matches!(bad_spv, VkRpcResp::Error { .. }));

        // Free and destroy context (cleanup).
        assert!(matches!(
            engine.handle_vk_bin(
                VkRpcReq::FreeMemory {
                    context_id: ctx_id,
                    mem_id,
                },
                None,
            ),
            VkRpcResp::Ok
        ));
        engine.destroy_context(ctx_id).unwrap();
    }

    #[test]
    fn dispatcher_compute_shader_dispatch_real_gpu() {
        let Some(engine) = try_engine() else {
            return;
        };
        let (ctx_id, _, _) = engine.create_context(0, Some(128), None, None).unwrap();
        let VkRpcResp::PhysicalDeviceInfo(info) =
            engine.handle_vk_bin(VkRpcReq::GetPhysicalDeviceInfo { gpu_index: 0 }, None)
        else {
            panic!("expected PhysicalDeviceInfo");
        };

        let count: u32 = 256;
        let multiplier: f32 = 3.0;
        let byte_len = (count as u64) * 4;

        let VkRpcResp::BufferCreated { buffer_id } = engine.handle_vk_bin(
            VkRpcReq::CreateBuffer {
                context_id: ctx_id,
                flags: 0,
                size: byte_len,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER.as_raw(),
                sharing_mode: vk::SharingMode::EXCLUSIVE.as_raw(),
                queue_family_indices: vec![],
            },
            None,
        ) else {
            panic!("CreateBuffer failed");
        };
        let VkRpcResp::MemoryRequirements(reqs) = engine.handle_vk_bin(
            VkRpcReq::GetBufferMemoryRequirements {
                context_id: ctx_id,
                buffer_id,
            },
            None,
        ) else {
            panic!("GetBufferMemoryRequirements failed");
        };
        let mem_type = find_host_visible_type(&info, reqs.memory_type_bits);
        let VkRpcResp::MemoryAllocated { mem_id } = engine.handle_vk_bin(
            VkRpcReq::AllocateMemory {
                context_id: ctx_id,
                size: reqs.size,
                memory_type_index: mem_type,
            },
            None,
        ) else {
            panic!("AllocateMemory failed");
        };
        assert!(matches!(
            engine.handle_vk_bin(
                VkRpcReq::BindBufferMemory {
                    context_id: ctx_id,
                    buffer_id,
                    mem_id,
                    memory_offset: 0,
                },
                None,
            ),
            VkRpcResp::Ok
        ));

        let input: Vec<u8> = (0..count).flat_map(|i| (i as f32).to_le_bytes()).collect();
        assert!(matches!(
            engine.handle_vk_bin(
                VkRpcReq::FlushMemory {
                    context_id: ctx_id,
                    mem_id,
                    offset: 0,
                    data: input,
                },
                None,
            ),
            VkRpcResp::Ok
        ));

        let VkRpcResp::ShaderModuleCreated { module_id } = engine.handle_vk_bin(
            VkRpcReq::CreateShaderModule {
                context_id: ctx_id,
                code: spv_bytes(COMPUTE_VERIFY_SPV),
            },
            None,
        ) else {
            panic!("CreateShaderModule failed");
        };
        let VkRpcResp::DescriptorSetLayoutCreated {
            layout_id: dsl_id,
        } = engine.handle_vk_bin(
            VkRpcReq::CreateDescriptorSetLayout {
                context_id: ctx_id,
                flags: 0,
                bindings: vec![rpc::VkDescriptorSetLayoutBinding {
                    binding: 0,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER.as_raw(),
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE.as_raw(),
                    immutable_samplers: vec![],
                }],
            },
            None,
        )
        else {
            panic!("CreateDescriptorSetLayout failed");
        };
        let VkRpcResp::PipelineLayoutCreated { layout_id: pl_id } = engine.handle_vk_bin(
            VkRpcReq::CreatePipelineLayout {
                context_id: ctx_id,
                flags: 0,
                set_layout_ids: vec![dsl_id],
                push_constant_ranges: vec![rpc::VkPushConstantRange {
                    stage_flags: vk::ShaderStageFlags::COMPUTE.as_raw(),
                    offset: 0,
                    size: 8,
                }],
            },
            None,
        ) else {
            panic!("CreatePipelineLayout failed");
        };
        let VkRpcResp::PipelinesCreated { pipeline_ids } = engine.handle_vk_bin(
            VkRpcReq::CreateComputePipelines {
                context_id: ctx_id,
                create_infos: vec![rpc::VkComputePipelineCreateInfo {
                    flags: 0,
                    stage: rpc::VkPipelineShaderStageCreateInfo {
                        flags: 0,
                        stage: vk::ShaderStageFlags::COMPUTE.as_raw(),
                        module_id,
                        entry_point: "main".into(),
                        specialization_info: None,
                    },
                    layout_id: pl_id,
                    base_pipeline_id: 0,
                    base_pipeline_index: -1,
                }],
            },
            None,
        ) else {
            panic!("CreateComputePipelines failed");
        };
        let pipe_id = pipeline_ids[0];

        let VkRpcResp::DescriptorPoolCreated { pool_id } = engine.handle_vk_bin(
            VkRpcReq::CreateDescriptorPool {
                context_id: ctx_id,
                flags: 0,
                max_sets: 1,
                pool_sizes: vec![rpc::VkDescriptorPoolSize {
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER.as_raw(),
                    descriptor_count: 1,
                }],
            },
            None,
        ) else {
            panic!("CreateDescriptorPool failed");
        };
        let VkRpcResp::DescriptorSetsAllocated { set_ids } = engine.handle_vk_bin(
            VkRpcReq::AllocateDescriptorSets {
                context_id: ctx_id,
                pool_id,
                set_layout_ids: vec![dsl_id],
            },
            None,
        ) else {
            panic!("AllocateDescriptorSets failed");
        };
        let set_id = set_ids[0];
        assert!(matches!(
            engine.handle_vk_bin(
                VkRpcReq::UpdateDescriptorSets {
                    context_id: ctx_id,
                    writes: vec![rpc::VkWriteDescriptorSet {
                        dst_set: set_id,
                        dst_binding: 0,
                        dst_array_element: 0,
                        descriptor_type: vk::DescriptorType::STORAGE_BUFFER.as_raw(),
                        image_info: vec![],
                        buffer_info: vec![rpc::VkDescriptorBufferInfo {
                            buffer_id,
                            offset: 0,
                            range: byte_len,
                        }],
                        texel_buffer_views: vec![],
                    }],
                    copies: vec![],
                },
                None,
            ),
            VkRpcResp::Ok
        ));

        let mut push = Vec::with_capacity(8);
        push.extend_from_slice(&count.to_le_bytes());
        push.extend_from_slice(&multiplier.to_le_bytes());

        assert!(matches!(
            engine.handle_vk_bin(
                VkRpcReq::QueueSubmit {
                    context_id: ctx_id,
                    queue_family: 0,
                    queue_index: 0,
                    wait_semaphores: vec![],
                    signal_semaphores: vec![],
                    fence_id: 0,
                    commands: vec![
                        VkCmd::BindPipeline {
                            pipeline_bind_point: vk::PipelineBindPoint::COMPUTE.as_raw(),
                            pipeline_id: pipe_id,
                        },
                        VkCmd::BindDescriptorSets {
                            pipeline_bind_point: vk::PipelineBindPoint::COMPUTE.as_raw(),
                            layout_id: pl_id,
                            first_set: 0,
                            descriptor_set_ids: vec![set_id],
                            dynamic_offsets: vec![],
                        },
                        VkCmd::PushConstants {
                            layout_id: pl_id,
                            stage_flags: vk::ShaderStageFlags::COMPUTE.as_raw(),
                            offset: 0,
                            data: push,
                        },
                        VkCmd::Dispatch {
                            group_count_x: count.div_ceil(64),
                            group_count_y: 1,
                            group_count_z: 1,
                        },
                    ],
                },
                None,
            ),
            VkRpcResp::Ok
        ));

        let VkRpcResp::MemoryData { data } = engine.handle_vk_bin(
            VkRpcReq::InvalidateMemory {
                context_id: ctx_id,
                mem_id,
                offset: 0,
                size: byte_len,
            },
            None,
        ) else {
            panic!("InvalidateMemory failed");
        };
        for i in 0..count {
            let off = (i as usize) * 4;
            let got = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            let expected = (i as f32) * multiplier + 1.0;
            assert!((got - expected).abs() < 1e-4, "idx={i}: got={got} expected={expected}");
        }

        // Destroy context without manually freeing individual handles to test reverse-order cleanup.
        engine.destroy_context(ctx_id).unwrap();
    }

    #[test]
    fn dispatcher_offscreen_graphics_triangle_and_500x500_swapchain_readback() {
        let Some(engine) = try_engine() else {
            return;
        };
        let (ctx_id, _, _) = engine.create_context(0, Some(256), None, None).unwrap();

        let width = 500u32;
        let height = 500u32;
        let format = vk::Format::R8G8B8A8_UNORM.as_raw();

        let VkRpcResp::SwapchainCreated {
            swapchain_id,
            image_ids,
        } = engine.handle_vk_bin(
            VkRpcReq::CreateSwapchain {
                context_id: ctx_id,
                width,
                height,
                format,
                image_count: 2,
                present_mode: vk::PresentModeKHR::FIFO.as_raw(),
            },
            None,
        ) else {
            panic!("CreateSwapchain failed");
        };
        assert_eq!(image_ids.len(), 2);

        let VkRpcResp::ImageAcquired {
            image_index,
            result,
        } = engine.handle_vk_bin(
            VkRpcReq::AcquireNextImage {
                context_id: ctx_id,
                swapchain_id,
                timeout_ns: u64::MAX,
                semaphore_id: 0,
                fence_id: 0,
            },
            None,
        ) else {
            panic!("AcquireNextImage failed");
        };
        assert_eq!(result, 0);
        let target_img = image_ids[image_index as usize];

        let VkRpcResp::ImageViewCreated { view_id } = engine.handle_vk_bin(
            VkRpcReq::CreateImageView {
                context_id: ctx_id,
                flags: 0,
                image_id: target_img,
                view_type: vk::ImageViewType::TYPE_2D.as_raw(),
                format,
                components: rpc::VkComponentMapping::default(),
                subresource_range: rpc::VkImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            },
            None,
        ) else {
            panic!("CreateImageView failed");
        };

        let VkRpcResp::RenderPassCreated { render_pass_id } = engine.handle_vk_bin(
            VkRpcReq::CreateRenderPass {
                context_id: ctx_id,
                flags: 0,
                attachments: vec![rpc::VkAttachmentDescription {
                    flags: 0,
                    format,
                    samples: vk::SampleCountFlags::TYPE_1.as_raw(),
                    load_op: vk::AttachmentLoadOp::CLEAR.as_raw(),
                    store_op: vk::AttachmentStoreOp::STORE.as_raw(),
                    stencil_load_op: vk::AttachmentLoadOp::DONT_CARE.as_raw(),
                    stencil_store_op: vk::AttachmentStoreOp::DONT_CARE.as_raw(),
                    initial_layout: vk::ImageLayout::UNDEFINED.as_raw(),
                    final_layout: vk::ImageLayout::PRESENT_SRC_KHR.as_raw(),
                }],
                subpasses: vec![rpc::VkSubpassDescription {
                    flags: 0,
                    pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS.as_raw(),
                    input_attachments: vec![],
                    color_attachments: vec![rpc::VkAttachmentReference {
                        attachment: 0,
                        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw(),
                    }],
                    resolve_attachments: vec![],
                    depth_stencil_attachment: None,
                    preserve_attachments: vec![],
                }],
                dependencies: vec![],
            },
            None,
        ) else {
            panic!("CreateRenderPass failed");
        };

        let VkRpcResp::FramebufferCreated { framebuffer_id } = engine.handle_vk_bin(
            VkRpcReq::CreateFramebuffer {
                context_id: ctx_id,
                flags: 0,
                render_pass_id,
                attachment_view_ids: vec![view_id],
                width,
                height,
                layers: 1,
            },
            None,
        ) else {
            panic!("CreateFramebuffer failed");
        };

        let VkRpcResp::ShaderModuleCreated { module_id: vert_id } = engine.handle_vk_bin(
            VkRpcReq::CreateShaderModule {
                context_id: ctx_id,
                code: spv_bytes(TRI_VERT_SPV),
            },
            None,
        ) else {
            panic!("CreateShaderModule vert failed");
        };
        let VkRpcResp::ShaderModuleCreated { module_id: frag_id } = engine.handle_vk_bin(
            VkRpcReq::CreateShaderModule {
                context_id: ctx_id,
                code: spv_bytes(TRI_FRAG_SPV),
            },
            None,
        ) else {
            panic!("CreateShaderModule frag failed");
        };
        let VkRpcResp::PipelineLayoutCreated { layout_id } = engine.handle_vk_bin(
            VkRpcReq::CreatePipelineLayout {
                context_id: ctx_id,
                flags: 0,
                set_layout_ids: vec![],
                push_constant_ranges: vec![],
            },
            None,
        ) else {
            panic!("CreatePipelineLayout failed");
        };

        let VkRpcResp::PipelinesCreated { pipeline_ids } = engine.handle_vk_bin(
            VkRpcReq::CreateGraphicsPipelines {
                context_id: ctx_id,
                create_infos: vec![rpc::VkGraphicsPipelineCreateInfo {
                    flags: 0,
                    stages: vec![
                        rpc::VkPipelineShaderStageCreateInfo {
                            flags: 0,
                            stage: vk::ShaderStageFlags::VERTEX.as_raw(),
                            module_id: vert_id,
                            entry_point: "main".into(),
                            specialization_info: None,
                        },
                        rpc::VkPipelineShaderStageCreateInfo {
                            flags: 0,
                            stage: vk::ShaderStageFlags::FRAGMENT.as_raw(),
                            module_id: frag_id,
                            entry_point: "main".into(),
                            specialization_info: None,
                        },
                    ],
                    vertex_input: rpc::VkPipelineVertexInputState::default(),
                    input_assembly: rpc::VkPipelineInputAssemblyState {
                        topology: vk::PrimitiveTopology::TRIANGLE_LIST.as_raw(),
                        primitive_restart_enable: false,
                    },
                    tessellation_patch_control_points: None,
                    viewport_state: Some(rpc::VkPipelineViewportState {
                        viewports: vec![rpc::VkViewport {
                            x: 0.0,
                            y: 0.0,
                            width: width as f32,
                            height: height as f32,
                            min_depth: 0.0,
                            max_depth: 1.0,
                        }],
                        viewport_count: 1,
                        scissors: vec![rpc::VkRect2D {
                            offset: rpc::VkOffset2D { x: 0, y: 0 },
                            extent: rpc::VkExtent2D { width, height },
                        }],
                        scissor_count: 1,
                    }),
                    rasterization: rpc::VkPipelineRasterizationState {
                        polygon_mode: vk::PolygonMode::FILL.as_raw(),
                        cull_mode: vk::CullModeFlags::NONE.as_raw(),
                        front_face: vk::FrontFace::CLOCKWISE.as_raw(),
                        line_width: 1.0,
                        ..Default::default()
                    },
                    multisample: Some(rpc::VkPipelineMultisampleState {
                        rasterization_samples: vk::SampleCountFlags::TYPE_1.as_raw(),
                        ..Default::default()
                    }),
                    depth_stencil: None,
                    color_blend: Some(rpc::VkPipelineColorBlendState {
                        attachments: vec![rpc::VkPipelineColorBlendAttachmentState {
                            color_write_mask: vk::ColorComponentFlags::RGBA.as_raw(),
                            ..Default::default()
                        }],
                        ..Default::default()
                    }),
                    dynamic_states: vec![],
                    layout_id,
                    render_pass_id,
                    subpass: 0,
                    base_pipeline_id: 0,
                    base_pipeline_index: -1,
                    rendering_info: None,
                }],
            },
            None,
        ) else {
            panic!("CreateGraphicsPipelines failed");
        };
        let pipe_id = pipeline_ids[0];

        // Clear to solid red (1, 0, 0, 1) and draw green triangle in center.
        let submit_resp = engine.handle_vk_bin(
            VkRpcReq::QueueSubmit {
                context_id: ctx_id,
                queue_family: 0,
                queue_index: 0,
                wait_semaphores: vec![],
                signal_semaphores: vec![],
                fence_id: 0,
                commands: vec![
                    VkCmd::BeginRenderPass {
                        render_pass_id,
                        framebuffer_id,
                        render_area: rpc::VkRect2D {
                            offset: rpc::VkOffset2D { x: 0, y: 0 },
                            extent: rpc::VkExtent2D { width, height },
                        },
                        clear_values: vec![rpc::VkClearValue::Color(
                            rpc::VkClearColorValue::from_f32([1.0, 0.0, 0.0, 1.0]),
                        )],
                        contents: vk::SubpassContents::INLINE.as_raw(),
                    },
                    VkCmd::BindPipeline {
                        pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS.as_raw(),
                        pipeline_id: pipe_id,
                    },
                    VkCmd::Draw {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    VkCmd::EndRenderPass,
                ],
            },
            None,
        );
        assert!(matches!(submit_resp, VkRpcResp::Ok), "submit failed: {submit_resp:?}");

        let present_resp = engine.handle_vk_bin(
            VkRpcReq::PresentSwapchain {
                context_id: ctx_id,
                swapchain_id,
                image_index,
                wait_semaphores: vec![],
                mode: PresentMode::ReadbackLinear,
            },
            None,
        );
        let VkRpcResp::PresentedReadback {
            width: rw,
            height: rh,
            stride,
            format: rf,
            pixels,
        } = present_resp
        else {
            panic!("PresentSwapchain failed: {present_resp:?}");
        };
        assert_eq!((rw, rh), (500, 500));
        assert_eq!(stride, 500 * 4);
        assert_eq!(rf, format);
        assert_eq!(pixels.len(), (500 * 500 * 4) as usize);

        // Top-left corner (0, 0) must be red (clear color).
        let corner = &pixels[0..4];
        assert!(corner[0] > 250 && corner[1] < 5 && corner[2] < 5 && corner[3] > 250, "corner={corner:?}");

        // Center pixel (250, 250) must be green (inside triangle).
        let center_off = ((250 * stride) + (250 * 4)) as usize;
        let center = &pixels[center_off..center_off + 4];
        assert!(center[0] < 5 && center[1] > 250 && center[2] < 5 && center[3] > 250, "center={center:?}");

        // Also check DirectStream callback path with a second present.
        let mut saw_direct = None;
        let VkRpcResp::ImageAcquired {
            image_index: idx2, ..
        } = engine.handle_vk_bin(
            VkRpcReq::AcquireNextImage {
                context_id: ctx_id,
                swapchain_id,
                timeout_ns: u64::MAX,
                semaphore_id: 0,
                fence_id: 0,
            },
            None,
        )
        else {
            panic!("AcquireNextImage 2 failed");
        };
        // Transition image idx2 from UNDEFINED -> PRESENT_SRC_KHR before presenting.
        assert!(matches!(
            engine.handle_vk_bin(
                VkRpcReq::QueueSubmit {
                    context_id: ctx_id,
                    queue_family: 0,
                    queue_index: 0,
                    wait_semaphores: vec![],
                    signal_semaphores: vec![],
                    fence_id: 0,
                    commands: vec![VkCmd::PipelineBarrier {
                        src_stage_mask: vk::PipelineStageFlags::TOP_OF_PIPE.as_raw() as u64,
                        dst_stage_mask: vk::PipelineStageFlags::BOTTOM_OF_PIPE.as_raw() as u64,
                        dependency_flags: 0,
                        memory_barriers: vec![],
                        buffer_memory_barriers: vec![],
                        image_memory_barriers: vec![rpc::VkImageMemoryBarrier {
                            src_stage_mask: 0,
                            src_access_mask: 0,
                            dst_stage_mask: 0,
                            dst_access_mask: 0,
                            old_layout: vk::ImageLayout::UNDEFINED.as_raw(),
                            new_layout: vk::ImageLayout::PRESENT_SRC_KHR.as_raw(),
                            src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                            dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                            image_id: image_ids[idx2 as usize],
                            subresource_range: rpc::VkImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                        }],
                    }],
                },
                None,
            ),
            VkRpcResp::Ok
        ));
        let direct_resp = engine.handle_vk_bin(
            VkRpcReq::PresentSwapchain {
                context_id: ctx_id,
                swapchain_id,
                image_index: idx2,
                wait_semaphores: vec![],
                mode: PresentMode::DirectStream,
            },
            Some(&mut |w, h, _fmt, px, fid| {
                saw_direct = Some((w, h, px.len(), fid));
            }),
        );
        assert!(matches!(direct_resp, VkRpcResp::PresentedDirect { frame_id: 1 }));
        assert_eq!(saw_direct, Some((500, 500, 500 * 500 * 4, 1)));

        engine.destroy_context(ctx_id).unwrap();
    }
}
