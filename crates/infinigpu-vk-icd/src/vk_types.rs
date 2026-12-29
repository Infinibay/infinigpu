//! Khronos Vulkan 1.3 C ABI re-exports (via `ash::vk`, zero `libvulkan` linking)
//! and conversions between `ash::vk` and `infinigpu_proto::vk_rpc`.

pub use ash::vk;

use infinigpu_proto::vk_rpc;
use std::ffi::{c_char, c_void};

/// Magic value required at offset 0 of every Vulkan dispatchable handle
/// (`VkInstance`, `VkPhysicalDevice`, `VkDevice`, `VkQueue`, `VkCommandBuffer`)
/// so the Khronos Vulkan Loader recognizes the handle as ICD-allocated.
pub const ICD_LOADER_MAGIC: usize = 0x01CDC0DE;

/// Highest Loader-ICD interface version supported by this driver.
pub const SUPPORTED_ICD_INTERFACE_VERSION: u32 = 5;

pub type PfnVkVoidFunction = *mut c_void;

/// Writes a Rust string into a fixed-size C char buffer with guaranteed null termination.
pub fn write_c_string<const N: usize>(dst: &mut [c_char; N], src: &str) {
    dst.fill(0);
    let bytes = src.as_bytes();
    let len = bytes.len().min(N.saturating_sub(1));
    for (i, &b) in bytes.iter().take(len).enumerate() {
        dst[i] = b as c_char;
    }
}

#[inline]
pub fn bool32(v: bool) -> vk::Bool32 {
    if v {
        vk::TRUE
    } else {
        vk::FALSE
    }
}

// ---------------------------------------------------------------------------
// vk_rpc -> ash::vk conversions (physical device queries)
// ---------------------------------------------------------------------------

pub fn to_vk_extent3d(e: vk_rpc::VkExtent3D) -> vk::Extent3D {
    vk::Extent3D {
        width: e.width,
        height: e.height,
        depth: e.depth,
    }
}

pub fn from_vk_extent3d(e: vk::Extent3D) -> vk_rpc::VkExtent3D {
    vk_rpc::VkExtent3D {
        width: e.width,
        height: e.height,
        depth: e.depth,
    }
}

pub fn from_vk_extent2d(e: vk::Extent2D) -> vk_rpc::VkExtent2D {
    vk_rpc::VkExtent2D {
        width: e.width,
        height: e.height,
    }
}

pub fn from_vk_offset2d(o: vk::Offset2D) -> vk_rpc::VkOffset2D {
    vk_rpc::VkOffset2D { x: o.x, y: o.y }
}

pub fn from_vk_offset3d(o: vk::Offset3D) -> vk_rpc::VkOffset3D {
    vk_rpc::VkOffset3D {
        x: o.x,
        y: o.y,
        z: o.z,
    }
}

pub fn from_vk_rect2d(r: vk::Rect2D) -> vk_rpc::VkRect2D {
    vk_rpc::VkRect2D {
        offset: from_vk_offset2d(r.offset),
        extent: from_vk_extent2d(r.extent),
    }
}

pub fn from_vk_viewport(v: vk::Viewport) -> vk_rpc::VkViewport {
    vk_rpc::VkViewport {
        x: v.x,
        y: v.y,
        width: v.width,
        height: v.height,
        min_depth: v.min_depth,
        max_depth: v.max_depth,
    }
}

pub fn from_vk_component_mapping(c: vk::ComponentMapping) -> vk_rpc::VkComponentMapping {
    vk_rpc::VkComponentMapping {
        r: c.r.as_raw(),
        g: c.g.as_raw(),
        b: c.b.as_raw(),
        a: c.a.as_raw(),
    }
}

pub fn from_vk_subresource_range(r: vk::ImageSubresourceRange) -> vk_rpc::VkImageSubresourceRange {
    vk_rpc::VkImageSubresourceRange {
        aspect_mask: r.aspect_mask.as_raw(),
        base_mip_level: r.base_mip_level,
        level_count: r.level_count,
        base_array_layer: r.base_array_layer,
        layer_count: r.layer_count,
    }
}

pub fn from_vk_subresource_layers(
    l: vk::ImageSubresourceLayers,
) -> vk_rpc::VkImageSubresourceLayers {
    vk_rpc::VkImageSubresourceLayers {
        aspect_mask: l.aspect_mask.as_raw(),
        mip_level: l.mip_level,
        base_array_layer: l.base_array_layer,
        layer_count: l.layer_count,
    }
}

pub fn from_vk_clear_color(c: vk::ClearColorValue) -> vk_rpc::VkClearColorValue {
    // SAFETY: `VkClearColorValue` is a 16-byte C union of `[f32; 4]`, `[i32; 4]`, `[u32; 4]`.
    vk_rpc::VkClearColorValue {
        raw: unsafe { c.uint32 },
    }
}

pub fn from_vk_clear_depth_stencil(
    ds: vk::ClearDepthStencilValue,
) -> vk_rpc::VkClearDepthStencilValue {
    vk_rpc::VkClearDepthStencilValue {
        depth: ds.depth,
        stencil: ds.stencil,
    }
}

pub fn from_vk_clear_value_color(v: vk::ClearValue) -> vk_rpc::VkClearValue {
    // SAFETY: `VkClearValue` is a 16-byte C union; reading as raw `uint32` preserves exact bits.
    vk_rpc::VkClearValue::Color(from_vk_clear_color(unsafe { v.color }))
}

pub fn from_vk_clear_value_depth_stencil(v: vk::ClearValue) -> vk_rpc::VkClearValue {
    // SAFETY: Caller knows this attachment is depth/stencil.
    vk_rpc::VkClearValue::DepthStencil(from_vk_clear_depth_stencil(unsafe { v.depth_stencil }))
}

pub fn to_vk_memory_requirements(r: vk_rpc::VkMemoryRequirements) -> vk::MemoryRequirements {
    vk::MemoryRequirements {
        size: r.size,
        alignment: r.alignment,
        memory_type_bits: r.memory_type_bits,
    }
}

pub fn to_vk_format_properties(p: vk_rpc::VkFormatProperties) -> vk::FormatProperties {
    vk::FormatProperties {
        linear_tiling_features: vk::FormatFeatureFlags::from_raw(p.linear_tiling_features),
        optimal_tiling_features: vk::FormatFeatureFlags::from_raw(p.optimal_tiling_features),
        buffer_features: vk::FormatFeatureFlags::from_raw(p.buffer_features),
    }
}

pub fn to_vk_queue_family_properties(
    q: vk_rpc::VkQueueFamilyProperties,
) -> vk::QueueFamilyProperties {
    vk::QueueFamilyProperties {
        queue_flags: vk::QueueFlags::from_raw(q.queue_flags),
        queue_count: q.queue_count,
        timestamp_valid_bits: q.timestamp_valid_bits,
        min_image_transfer_granularity: to_vk_extent3d(q.min_image_transfer_granularity),
    }
}

pub fn to_vk_memory_properties(
    m: &vk_rpc::VkPhysicalDeviceMemoryProperties,
) -> vk::PhysicalDeviceMemoryProperties {
    let mut out = vk::PhysicalDeviceMemoryProperties::default();
    let t_count = m.memory_types.len().min(vk::MAX_MEMORY_TYPES);
    out.memory_type_count = t_count as u32;
    for (i, t) in m.memory_types.iter().take(t_count).enumerate() {
        out.memory_types[i] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::from_raw(t.property_flags),
            heap_index: t.heap_index,
        };
    }
    let h_count = m.memory_heaps.len().min(vk::MAX_MEMORY_HEAPS);
    out.memory_heap_count = h_count as u32;
    for (i, h) in m.memory_heaps.iter().take(h_count).enumerate() {
        out.memory_heaps[i] = vk::MemoryHeap {
            size: h.size,
            flags: vk::MemoryHeapFlags::from_raw(h.flags),
        };
    }
    out
}

pub fn to_vk_limits(l: &vk_rpc::VkPhysicalDeviceLimits) -> vk::PhysicalDeviceLimits {
    vk::PhysicalDeviceLimits {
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
        min_memory_map_alignment: l.min_memory_map_alignment as usize,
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
        framebuffer_color_sample_counts: vk::SampleCountFlags::from_raw(
            l.framebuffer_color_sample_counts,
        ),
        framebuffer_depth_sample_counts: vk::SampleCountFlags::from_raw(
            l.framebuffer_depth_sample_counts,
        ),
        framebuffer_stencil_sample_counts: vk::SampleCountFlags::from_raw(
            l.framebuffer_stencil_sample_counts,
        ),
        framebuffer_no_attachments_sample_counts: vk::SampleCountFlags::from_raw(
            l.framebuffer_no_attachments_sample_counts,
        ),
        max_color_attachments: l.max_color_attachments,
        sampled_image_color_sample_counts: vk::SampleCountFlags::from_raw(
            l.sampled_image_color_sample_counts,
        ),
        sampled_image_integer_sample_counts: vk::SampleCountFlags::from_raw(
            l.sampled_image_integer_sample_counts,
        ),
        sampled_image_depth_sample_counts: vk::SampleCountFlags::from_raw(
            l.sampled_image_depth_sample_counts,
        ),
        sampled_image_stencil_sample_counts: vk::SampleCountFlags::from_raw(
            l.sampled_image_stencil_sample_counts,
        ),
        storage_image_sample_counts: vk::SampleCountFlags::from_raw(l.storage_image_sample_counts),
        max_sample_mask_words: l.max_sample_mask_words,
        timestamp_compute_and_graphics: bool32(l.timestamp_compute_and_graphics),
        timestamp_period: l.timestamp_period,
        max_clip_distances: l.max_clip_distances,
        max_cull_distances: l.max_cull_distances,
        max_combined_clip_and_cull_distances: l.max_combined_clip_and_cull_distances,
        discrete_queue_priorities: l.discrete_queue_priorities,
        point_size_range: l.point_size_range,
        line_width_range: l.line_width_range,
        point_size_granularity: l.point_size_granularity,
        line_width_granularity: l.line_width_granularity,
        strict_lines: bool32(l.strict_lines),
        standard_sample_locations: bool32(l.standard_sample_locations),
        optimal_buffer_copy_offset_alignment: l.optimal_buffer_copy_offset_alignment,
        optimal_buffer_copy_row_pitch_alignment: l.optimal_buffer_copy_row_pitch_alignment,
        non_coherent_atom_size: l.non_coherent_atom_size,
    }
}

pub fn to_vk_sparse_properties(
    s: vk_rpc::VkPhysicalDeviceSparseProperties,
) -> vk::PhysicalDeviceSparseProperties {
    vk::PhysicalDeviceSparseProperties {
        residency_standard2_d_block_shape: bool32(s.residency_standard2_d_block_shape),
        residency_standard2_d_multisample_block_shape: bool32(
            s.residency_standard2_d_multisample_block_shape,
        ),
        residency_standard3_d_block_shape: bool32(s.residency_standard3_d_block_shape),
        residency_aligned_mip_size: bool32(s.residency_aligned_mip_size),
        residency_non_resident_strict: bool32(s.residency_non_resident_strict),
    }
}

pub fn to_vk_properties(p: &vk_rpc::VkPhysicalDeviceProperties) -> vk::PhysicalDeviceProperties {
    let mut device_name = [0 as c_char; vk::MAX_PHYSICAL_DEVICE_NAME_SIZE];
    write_c_string(&mut device_name, &p.device_name);
    vk::PhysicalDeviceProperties {
        api_version: p.api_version,
        driver_version: p.driver_version,
        vendor_id: p.vendor_id,
        device_id: p.device_id,
        device_type: vk::PhysicalDeviceType::from_raw(p.device_type),
        device_name,
        pipeline_cache_uuid: p.pipeline_cache_uuid,
        limits: to_vk_limits(&p.limits),
        sparse_properties: to_vk_sparse_properties(p.sparse_properties),
    }
}

pub fn to_vk_features(f: &vk_rpc::VkPhysicalDeviceFeatures) -> vk::PhysicalDeviceFeatures {
    vk::PhysicalDeviceFeatures {
        robust_buffer_access: bool32(f.robust_buffer_access),
        full_draw_index_uint32: bool32(f.full_draw_index_uint32),
        image_cube_array: bool32(f.image_cube_array),
        independent_blend: bool32(f.independent_blend),
        geometry_shader: bool32(f.geometry_shader),
        tessellation_shader: bool32(f.tessellation_shader),
        sample_rate_shading: bool32(f.sample_rate_shading),
        dual_src_blend: bool32(f.dual_src_blend),
        logic_op: bool32(f.logic_op),
        multi_draw_indirect: bool32(f.multi_draw_indirect),
        draw_indirect_first_instance: bool32(f.draw_indirect_first_instance),
        depth_clamp: bool32(f.depth_clamp),
        depth_bias_clamp: bool32(f.depth_bias_clamp),
        fill_mode_non_solid: bool32(f.fill_mode_non_solid),
        depth_bounds: bool32(f.depth_bounds),
        wide_lines: bool32(f.wide_lines),
        large_points: bool32(f.large_points),
        alpha_to_one: bool32(f.alpha_to_one),
        multi_viewport: bool32(f.multi_viewport),
        sampler_anisotropy: bool32(f.sampler_anisotropy),
        texture_compression_etc2: bool32(f.texture_compression_etc2),
        texture_compression_astc_ldr: bool32(f.texture_compression_astc_ldr),
        texture_compression_bc: bool32(f.texture_compression_bc),
        occlusion_query_precise: bool32(f.occlusion_query_precise),
        pipeline_statistics_query: bool32(f.pipeline_statistics_query),
        vertex_pipeline_stores_and_atomics: bool32(f.vertex_pipeline_stores_and_atomics),
        fragment_stores_and_atomics: bool32(f.fragment_stores_and_atomics),
        shader_tessellation_and_geometry_point_size: bool32(
            f.shader_tessellation_and_geometry_point_size,
        ),
        shader_image_gather_extended: bool32(f.shader_image_gather_extended),
        shader_storage_image_extended_formats: bool32(f.shader_storage_image_extended_formats),
        shader_storage_image_multisample: bool32(f.shader_storage_image_multisample),
        shader_storage_image_read_without_format: bool32(
            f.shader_storage_image_read_without_format,
        ),
        shader_storage_image_write_without_format: bool32(
            f.shader_storage_image_write_without_format,
        ),
        shader_uniform_buffer_array_dynamic_indexing: bool32(
            f.shader_uniform_buffer_array_dynamic_indexing,
        ),
        shader_sampled_image_array_dynamic_indexing: bool32(
            f.shader_sampled_image_array_dynamic_indexing,
        ),
        shader_storage_buffer_array_dynamic_indexing: bool32(
            f.shader_storage_buffer_array_dynamic_indexing,
        ),
        shader_storage_image_array_dynamic_indexing: bool32(
            f.shader_storage_image_array_dynamic_indexing,
        ),
        shader_clip_distance: bool32(f.shader_clip_distance),
        shader_cull_distance: bool32(f.shader_cull_distance),
        shader_float64: bool32(f.shader_float64),
        shader_int64: bool32(f.shader_int64),
        shader_int16: bool32(f.shader_int16),
        shader_resource_residency: bool32(f.shader_resource_residency),
        shader_resource_min_lod: bool32(f.shader_resource_min_lod),
        sparse_binding: bool32(f.sparse_binding),
        sparse_residency_buffer: bool32(f.sparse_residency_buffer),
        sparse_residency_image2_d: bool32(f.sparse_residency_image2_d),
        sparse_residency_image3_d: bool32(f.sparse_residency_image3_d),
        sparse_residency2_samples: bool32(f.sparse_residency2_samples),
        sparse_residency4_samples: bool32(f.sparse_residency4_samples),
        sparse_residency8_samples: bool32(f.sparse_residency8_samples),
        sparse_residency16_samples: bool32(f.sparse_residency16_samples),
        sparse_residency_aliased: bool32(f.sparse_residency_aliased),
        variable_multisample_rate: bool32(f.variable_multisample_rate),
        inherited_queries: bool32(f.inherited_queries),
    }
}

pub fn write_features11(
    dst: &mut vk::PhysicalDeviceVulkan11Features<'_>,
    f: &vk_rpc::VkPhysicalDeviceVulkan11Features,
) {
    dst.storage_buffer16_bit_access = bool32(f.storage_buffer16_bit_access);
    dst.uniform_and_storage_buffer16_bit_access = bool32(f.uniform_and_storage_buffer16_bit_access);
    dst.storage_push_constant16 = bool32(f.storage_push_constant16);
    dst.storage_input_output16 = bool32(f.storage_input_output16);
    dst.multiview = bool32(f.multiview);
    dst.multiview_geometry_shader = bool32(f.multiview_geometry_shader);
    dst.multiview_tessellation_shader = bool32(f.multiview_tessellation_shader);
    dst.variable_pointers_storage_buffer = bool32(f.variable_pointers_storage_buffer);
    dst.variable_pointers = bool32(f.variable_pointers);
    dst.protected_memory = bool32(f.protected_memory);
    dst.sampler_ycbcr_conversion = bool32(f.sampler_ycbcr_conversion);
    dst.shader_draw_parameters = bool32(f.shader_draw_parameters);
}

pub fn write_features12(
    dst: &mut vk::PhysicalDeviceVulkan12Features<'_>,
    f: &vk_rpc::VkPhysicalDeviceVulkan12Features,
) {
    dst.sampler_mirror_clamp_to_edge = bool32(f.sampler_mirror_clamp_to_edge);
    dst.draw_indirect_count = bool32(f.draw_indirect_count);
    dst.storage_buffer8_bit_access = bool32(f.storage_buffer8_bit_access);
    dst.uniform_and_storage_buffer8_bit_access = bool32(f.uniform_and_storage_buffer8_bit_access);
    dst.storage_push_constant8 = bool32(f.storage_push_constant8);
    dst.shader_buffer_int64_atomics = bool32(f.shader_buffer_int64_atomics);
    dst.shader_shared_int64_atomics = bool32(f.shader_shared_int64_atomics);
    dst.shader_float16 = bool32(f.shader_float16);
    dst.shader_int8 = bool32(f.shader_int8);
    dst.descriptor_indexing = bool32(f.descriptor_indexing);
    dst.shader_input_attachment_array_dynamic_indexing =
        bool32(f.shader_input_attachment_array_dynamic_indexing);
    dst.shader_uniform_texel_buffer_array_dynamic_indexing =
        bool32(f.shader_uniform_texel_buffer_array_dynamic_indexing);
    dst.shader_storage_texel_buffer_array_dynamic_indexing =
        bool32(f.shader_storage_texel_buffer_array_dynamic_indexing);
    dst.shader_uniform_buffer_array_non_uniform_indexing =
        bool32(f.shader_uniform_buffer_array_non_uniform_indexing);
    dst.shader_sampled_image_array_non_uniform_indexing =
        bool32(f.shader_sampled_image_array_non_uniform_indexing);
    dst.shader_storage_buffer_array_non_uniform_indexing =
        bool32(f.shader_storage_buffer_array_non_uniform_indexing);
    dst.shader_storage_image_array_non_uniform_indexing =
        bool32(f.shader_storage_image_array_non_uniform_indexing);
    dst.shader_input_attachment_array_non_uniform_indexing =
        bool32(f.shader_input_attachment_array_non_uniform_indexing);
    dst.shader_uniform_texel_buffer_array_non_uniform_indexing =
        bool32(f.shader_uniform_texel_buffer_array_non_uniform_indexing);
    dst.shader_storage_texel_buffer_array_non_uniform_indexing =
        bool32(f.shader_storage_texel_buffer_array_non_uniform_indexing);
    dst.descriptor_binding_uniform_buffer_update_after_bind =
        bool32(f.descriptor_binding_uniform_buffer_update_after_bind);
    dst.descriptor_binding_sampled_image_update_after_bind =
        bool32(f.descriptor_binding_sampled_image_update_after_bind);
    dst.descriptor_binding_storage_image_update_after_bind =
        bool32(f.descriptor_binding_storage_image_update_after_bind);
    dst.descriptor_binding_storage_buffer_update_after_bind =
        bool32(f.descriptor_binding_storage_buffer_update_after_bind);
    dst.descriptor_binding_uniform_texel_buffer_update_after_bind =
        bool32(f.descriptor_binding_uniform_texel_buffer_update_after_bind);
    dst.descriptor_binding_storage_texel_buffer_update_after_bind =
        bool32(f.descriptor_binding_storage_texel_buffer_update_after_bind);
    dst.descriptor_binding_update_unused_while_pending =
        bool32(f.descriptor_binding_update_unused_while_pending);
    dst.descriptor_binding_partially_bound = bool32(f.descriptor_binding_partially_bound);
    dst.descriptor_binding_variable_descriptor_count =
        bool32(f.descriptor_binding_variable_descriptor_count);
    dst.runtime_descriptor_array = bool32(f.runtime_descriptor_array);
    dst.sampler_filter_minmax = bool32(f.sampler_filter_minmax);
    dst.scalar_block_layout = bool32(f.scalar_block_layout);
    dst.imageless_framebuffer = bool32(f.imageless_framebuffer);
    dst.uniform_buffer_standard_layout = bool32(f.uniform_buffer_standard_layout);
    dst.shader_subgroup_extended_types = bool32(f.shader_subgroup_extended_types);
    dst.separate_depth_stencil_layouts = bool32(f.separate_depth_stencil_layouts);
    dst.host_query_reset = bool32(f.host_query_reset);
    dst.timeline_semaphore = bool32(f.timeline_semaphore);
    // Keep buffer device address disabled unless genuinely mapped between guest and host.
    dst.buffer_device_address = vk::FALSE;
    dst.buffer_device_address_capture_replay = vk::FALSE;
    dst.buffer_device_address_multi_device = vk::FALSE;
    dst.vulkan_memory_model = bool32(f.vulkan_memory_model);
    dst.vulkan_memory_model_device_scope = bool32(f.vulkan_memory_model_device_scope);
    dst.vulkan_memory_model_availability_visibility_chains =
        bool32(f.vulkan_memory_model_availability_visibility_chains);
    dst.shader_output_viewport_index = bool32(f.shader_output_viewport_index);
    dst.shader_output_layer = bool32(f.shader_output_layer);
    dst.subgroup_broadcast_dynamic_id = bool32(f.subgroup_broadcast_dynamic_id);
}

pub fn write_features13(
    dst: &mut vk::PhysicalDeviceVulkan13Features<'_>,
    f: &vk_rpc::VkPhysicalDeviceVulkan13Features,
) {
    dst.robust_image_access = bool32(f.robust_image_access);
    dst.inline_uniform_block = bool32(f.inline_uniform_block);
    dst.descriptor_binding_inline_uniform_block_update_after_bind =
        bool32(f.descriptor_binding_inline_uniform_block_update_after_bind);
    dst.pipeline_creation_cache_control = bool32(f.pipeline_creation_cache_control);
    dst.private_data = bool32(f.private_data);
    dst.shader_demote_to_helper_invocation = bool32(f.shader_demote_to_helper_invocation);
    dst.shader_terminate_invocation = bool32(f.shader_terminate_invocation);
    dst.subgroup_size_control = bool32(f.subgroup_size_control);
    dst.compute_full_subgroups = bool32(f.compute_full_subgroups);
    dst.synchronization2 = bool32(f.synchronization2);
    dst.texture_compression_astc_hdr = bool32(f.texture_compression_astc_hdr);
    dst.shader_zero_initialize_workgroup_memory = bool32(f.shader_zero_initialize_workgroup_memory);
    dst.dynamic_rendering = bool32(f.dynamic_rendering);
    dst.shader_integer_dot_product = bool32(f.shader_integer_dot_product);
    dst.maintenance4 = bool32(f.maintenance4);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn write_c_string_truncates_and_null_terminates() {
        let mut buf = [0x55 as c_char; 8];
        write_c_string(&mut buf, "hello");
        let s = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
        assert_eq!(s, "hello");
        assert_eq!(buf[5], 0);
        assert_eq!(buf[7], 0);

        // Longer than N-1 truncates safely and guarantees trailing NUL.
        write_c_string(&mut buf, "0123456789abcdef");
        let s2 = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
        assert_eq!(s2, "0123456");
        assert_eq!(buf[7], 0);

        // Empty string leaves all zeros.
        write_c_string(&mut buf, "");
        assert!(buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn geometry_and_clear_value_conversions() {
        assert_eq!(bool32(true), vk::TRUE);
        assert_eq!(bool32(false), vk::FALSE);

        let e3 = vk::Extent3D {
            width: 1920,
            height: 1080,
            depth: 4,
        };
        let rpc_e3 = from_vk_extent3d(e3);
        assert_eq!(to_vk_extent3d(rpc_e3), e3);

        let rect = vk::Rect2D {
            offset: vk::Offset2D { x: -4, y: 8 },
            extent: vk::Extent2D {
                width: 640,
                height: 480,
            },
        };
        let rpc_rect = from_vk_rect2d(rect);
        assert_eq!(rpc_rect.offset.x, -4);
        assert_eq!(rpc_rect.offset.y, 8);
        assert_eq!(rpc_rect.extent.width, 640);
        assert_eq!(rpc_rect.extent.height, 480);

        let o3 = from_vk_offset3d(vk::Offset3D { x: 1, y: -2, z: 3 });
        assert_eq!((o3.x, o3.y, o3.z), (1, -2, 3));

        let vp = from_vk_viewport(vk::Viewport {
            x: 1.0,
            y: 2.0,
            width: 100.0,
            height: 200.0,
            min_depth: 0.0,
            max_depth: 1.0,
        });
        assert_eq!(vp.width, 100.0);
        assert_eq!(vp.max_depth, 1.0);

        let comp = from_vk_component_mapping(vk::ComponentMapping {
            r: vk::ComponentSwizzle::B,
            g: vk::ComponentSwizzle::G,
            b: vk::ComponentSwizzle::R,
            a: vk::ComponentSwizzle::ONE,
        });
        assert_eq!(comp.r, vk::ComponentSwizzle::B.as_raw());
        assert_eq!(comp.a, vk::ComponentSwizzle::ONE.as_raw());

        let range = from_vk_subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 1,
            level_count: 3,
            base_array_layer: 0,
            layer_count: 6,
        });
        assert_eq!(range.base_mip_level, 1);
        assert_eq!(range.layer_count, 6);

        let layers = from_vk_subresource_layers(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            mip_level: 2,
            base_array_layer: 1,
            layer_count: 4,
        });
        assert_eq!(layers.mip_level, 2);
        assert_eq!(layers.layer_count, 4);

        let cv_color = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.5, 0.25, 0.75, 1.0],
            },
        };
        match from_vk_clear_value_color(cv_color) {
            vk_rpc::VkClearValue::Color(c) => assert_eq!(c.as_f32(), [0.5, 0.25, 0.75, 1.0]),
            _ => panic!("expected color clear value"),
        }

        let cv_ds = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 0.9,
                stencil: 7,
            },
        };
        match from_vk_clear_value_depth_stencil(cv_ds) {
            vk_rpc::VkClearValue::DepthStencil(ds) => {
                assert_eq!(ds.depth, 0.9);
                assert_eq!(ds.stencil, 7);
            }
            _ => panic!("expected depth_stencil clear value"),
        }
    }

    #[test]
    fn device_properties_memory_and_features_conversions() {
        let mem_req = to_vk_memory_requirements(vk_rpc::VkMemoryRequirements {
            size: 65536,
            alignment: 256,
            memory_type_bits: 0b11,
        });
        assert_eq!(mem_req.size, 65536);
        assert_eq!(mem_req.alignment, 256);

        let fmt = to_vk_format_properties(vk_rpc::VkFormatProperties {
            linear_tiling_features: 1,
            optimal_tiling_features: 2,
            buffer_features: 4,
        });
        assert_eq!(fmt.linear_tiling_features.as_raw(), 1);
        assert_eq!(fmt.optimal_tiling_features.as_raw(), 2);
        assert_eq!(fmt.buffer_features.as_raw(), 4);

        let qf = to_vk_queue_family_properties(vk_rpc::VkQueueFamilyProperties {
            queue_flags: vk::QueueFlags::GRAPHICS.as_raw(),
            queue_count: 4,
            timestamp_valid_bits: 64,
            min_image_transfer_granularity: vk_rpc::VkExtent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
        });
        assert_eq!(qf.queue_count, 4);
        assert!(qf.queue_flags.contains(vk::QueueFlags::GRAPHICS));

        // Clamp excess memory types/heaps to Vulkan ABI limits.
        let mem_props = vk_rpc::VkPhysicalDeviceMemoryProperties {
            memory_types: vec![
                vk_rpc::VkMemoryType {
                    property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw(),
                    heap_index: 0,
                };
                vk::MAX_MEMORY_TYPES + 5
            ],
            memory_heaps: vec![
                vk_rpc::VkMemoryHeap {
                    size: 1024 * 1024,
                    flags: vk::MemoryHeapFlags::DEVICE_LOCAL.as_raw(),
                };
                vk::MAX_MEMORY_HEAPS + 3
            ],
        };
        let vk_mem = to_vk_memory_properties(&mem_props);
        assert_eq!(vk_mem.memory_type_count as usize, vk::MAX_MEMORY_TYPES);
        assert_eq!(vk_mem.memory_heap_count as usize, vk::MAX_MEMORY_HEAPS);

        let mut rpc_props = vk_rpc::VkPhysicalDeviceProperties::default();
        rpc_props.device_name = "InfiniGPU RTX A5000".into();
        rpc_props.vendor_id = 0x10de;
        rpc_props.limits.timestamp_compute_and_graphics = true;
        rpc_props.sparse_properties.residency_aligned_mip_size = true;
        let vk_props = to_vk_properties(&rpc_props);
        assert_eq!(vk_props.vendor_id, 0x10de);
        assert_eq!(vk_props.limits.timestamp_compute_and_graphics, vk::TRUE);
        assert_eq!(vk_props.sparse_properties.residency_aligned_mip_size, vk::TRUE);
        let name = unsafe { CStr::from_ptr(vk_props.device_name.as_ptr()) }
            .to_str()
            .unwrap();
        assert_eq!(name, "InfiniGPU RTX A5000");

        let mut f10 = vk_rpc::VkPhysicalDeviceFeatures::default();
        f10.sampler_anisotropy = true;
        f10.shader_int64 = true;
        let vk_f10 = to_vk_features(&f10);
        assert_eq!(vk_f10.sampler_anisotropy, vk::TRUE);
        assert_eq!(vk_f10.shader_int64, vk::TRUE);
        assert_eq!(vk_f10.geometry_shader, vk::FALSE);

        let mut dst11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut src11 = vk_rpc::VkPhysicalDeviceVulkan11Features::default();
        src11.multiview = true;
        write_features11(&mut dst11, &src11);
        assert_eq!(dst11.multiview, vk::TRUE);

        // Buffer device address MUST always stay disabled in write_features12.
        let mut dst12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut src12 = vk_rpc::VkPhysicalDeviceVulkan12Features::default();
        src12.timeline_semaphore = true;
        src12.buffer_device_address = true;
        write_features12(&mut dst12, &src12);
        assert_eq!(dst12.timeline_semaphore, vk::TRUE);
        assert_eq!(dst12.buffer_device_address, vk::FALSE);
        assert_eq!(dst12.buffer_device_address_capture_replay, vk::FALSE);

        let mut dst13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut src13 = vk_rpc::VkPhysicalDeviceVulkan13Features::default();
        src13.dynamic_rendering = true;
        src13.synchronization2 = true;
        write_features13(&mut dst13, &src13);
        assert_eq!(dst13.dynamic_rendering, vk::TRUE);
        assert_eq!(dst13.synchronization2, vk::TRUE);
    }
}
