/* Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 */
#include "infinigpu_copy_bounds.h"
#include "infinigpu_forwarded.h"
#include "infinigpu_query_model.h"

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

int
main(void)
{
   /* Generic mapped-buffer checks accept exact boundaries and fail closed on wrapping sums. */
   assert(infinigpu_buffer_range_fits(64, 0, 64));
   assert(infinigpu_buffer_range_fits(64, 60, 4));
   assert(infinigpu_buffer_range_fits(64, 64, 0));
   assert(!infinigpu_buffer_range_fits(64, 65, 0));
   assert(!infinigpu_buffer_range_fits(64, 60, 5));
   assert(!infinigpu_buffer_range_fits(UINT64_MAX, UINT64_MAX - 3, 8));
   assert(!infinigpu_buffer_range_fits(64, UINT64_MAX - 3, 8));

   /* Eager fill/update writes obey Vulkan alignment, whole-size, and 64 KiB update constraints. */
   uint64_t fill_size = UINT64_MAX;
   assert(infinigpu_fill_buffer_range_fits(64, 0, 64, false, &fill_size));
   assert(fill_size == 64);
   assert(infinigpu_fill_buffer_range_fits(66, 4, UINT64_MAX, true, &fill_size));
   assert(fill_size == 60);
   assert(infinigpu_fill_buffer_range_fits(67, 4, UINT64_MAX, true, &fill_size));
   assert(fill_size == 60);
   assert(!infinigpu_fill_buffer_range_fits(64, 2, 4, false, &fill_size));
   assert(!infinigpu_fill_buffer_range_fits(64, 0, 2, false, &fill_size));
   assert(!infinigpu_fill_buffer_range_fits(64, 0, 0, false, &fill_size));
   assert(!infinigpu_fill_buffer_range_fits(64, 64, UINT64_MAX, true, &fill_size));
   assert(!infinigpu_fill_buffer_range_fits(64, 0, 4, false, NULL));

   assert(infinigpu_update_buffer_range_fits(65536, 0, 65536, true));
   assert(infinigpu_update_buffer_range_fits(65540, 4, 65536, true));
   assert(!infinigpu_update_buffer_range_fits(65540, 2, 65536, true));
   assert(!infinigpu_update_buffer_range_fits(65540, 4, 65537, true));
   assert(!infinigpu_update_buffer_range_fits(65540, 4, 65532, false));
   assert(!infinigpu_update_buffer_range_fits(64, 0, 0, true));
   assert(!infinigpu_update_buffer_range_fits(64, 60, 8, true));
   assert(!infinigpu_update_buffer_range_fits(UINT64_MAX, UINT64_MAX - 3, 4, true));

   /* Eager buffer copies preflight every nonempty span and reject all aliased source/destination
    * overlap, including cross-region hazards, before the first memcpy. */
   assert(infinigpu_buffer_copy_region_fits(64, 64, 0, 32, 32));
   assert(infinigpu_buffer_copy_region_fits(64, 64, 64, 64, 0) == false);
   assert(!infinigpu_buffer_copy_region_fits(64, 64, 60, 0, 8));
   assert(!infinigpu_buffer_copy_region_fits(64, 64, 0, 60, 8));
   assert(!infinigpu_buffer_copy_region_fits(UINT64_MAX, UINT64_MAX,
                                              UINT64_MAX - 3, 0, 8));
#if SIZE_MAX < UINT64_MAX
   assert(!infinigpu_buffer_copy_region_fits(UINT64_MAX, UINT64_MAX, 0, 0,
                                              (uint64_t)SIZE_MAX + 1u));
#endif
   assert(infinigpu_buffer_copy_ranges_disjoint(0, 0, 16, 0, 16, 16));
   assert(infinigpu_buffer_copy_ranges_disjoint(8, 0, 8, 0, 0, 8));
   assert(!infinigpu_buffer_copy_ranges_disjoint(0, 0, 16, 0, 8, 16));
   assert(!infinigpu_buffer_copy_ranges_disjoint(0, 16, 16, 0, 0, 24));
   assert(!infinigpu_buffer_copy_ranges_disjoint(UINT64_MAX, 1, 1, 0, 0, 1));
   assert(!infinigpu_buffer_copy_ranges_disjoint(UINT64_MAX - 3, 0, 8, 0, 0, 1));

   /* Deferred image copies can represent only complete aspects of one level-0 layer and bounded 2D
    * rectangles. These predicates are run across the complete region list before any op is recorded. */
   assert(infinigpu_image_copy_subresource_supported(1, 1, 0, 0, 1));
   assert(infinigpu_image_copy_subresource_supported(6, 6, 0, 0, 1));
   assert(!infinigpu_image_copy_subresource_supported(0, 1, 0, 0, 1));
   assert(!infinigpu_image_copy_subresource_supported(1, 1, 1, 0, 1));
   assert(!infinigpu_image_copy_subresource_supported(1, 1, 0, 1, 1));
   assert(!infinigpu_image_copy_subresource_supported(1, 1, 0, 0, 0));
   assert(!infinigpu_image_copy_subresource_supported(1, 1, 0, 0, 2));
   assert(!infinigpu_image_copy_subresource_supported(2, 6, 0, 0, 1));
   assert(infinigpu_image_copy_rectangle_fits(64, 32, 0, 0, 0, 64, 32, 1));
   assert(infinigpu_image_copy_rectangle_fits(64, 32, 63, 31, 0, 1, 1, 1));
   assert(!infinigpu_image_copy_rectangle_fits(64, 32, -1, 0, 0, 1, 1, 1));
   assert(!infinigpu_image_copy_rectangle_fits(64, 32, 0, -1, 0, 1, 1, 1));
   assert(!infinigpu_image_copy_rectangle_fits(64, 32, 0, 0, 1, 1, 1, 1));
   assert(!infinigpu_image_copy_rectangle_fits(64, 32, 0, 0, 0, 0, 1, 1));
   assert(!infinigpu_image_copy_rectangle_fits(64, 32, 0, 0, 0, 1, 0, 1));
   assert(!infinigpu_image_copy_rectangle_fits(64, 32, 0, 0, 0, 1, 1, 0));
   assert(!infinigpu_image_copy_rectangle_fits(64, 32, 0, 0, 0, 1, 1, 2));
   assert(!infinigpu_image_copy_rectangle_fits(64, 32, 63, 0, 0, 2, 1, 1));
   assert(!infinigpu_image_copy_rectangle_fits(64, 32, 0, 31, 0, 1, 2, 1));
   assert(!infinigpu_image_copy_rectangle_fits(UINT32_MAX, UINT32_MAX,
                                                INT32_MAX, INT32_MAX, 0,
                                                UINT32_MAX, UINT32_MAX, 1));

   /* Blit corners must describe one forward, nonempty, bounded 2D rectangle. This prevents signed
    * subtraction from wrapping when recording source and destination extents. */
   assert(infinigpu_image_blit_rectangle_fits(64, 32, 0, 0, 0, 64, 32, 1));
   assert(infinigpu_image_blit_rectangle_fits(64, 32, 63, 31, 0, 64, 32, 1));
   assert(!infinigpu_image_blit_rectangle_fits(64, 32, 8, 0, 0, 7, 1, 1));
   assert(!infinigpu_image_blit_rectangle_fits(64, 32, 0, 8, 0, 1, 7, 1));
   assert(!infinigpu_image_blit_rectangle_fits(64, 32, 4, 4, 0, 4, 5, 1));
   assert(!infinigpu_image_blit_rectangle_fits(64, 32, 4, 4, 0, 5, 4, 1));
   assert(!infinigpu_image_blit_rectangle_fits(64, 32, -1, 0, 0, 1, 1, 1));
   assert(!infinigpu_image_blit_rectangle_fits(64, 32, 0, 0, 0, 65, 1, 1));
   assert(!infinigpu_image_blit_rectangle_fits(64, 32, 0, 0, -1, 1, 1, 1));
   assert(!infinigpu_image_blit_rectangle_fits(64, 32, 0, 0, 0, 1, 1, 2));

   /* Resolve recording accepts only the advertised multisample source roles into a 1x destination. */
   assert(infinigpu_image_resolve_sample_roles_supported(2, 1));
   assert(infinigpu_image_resolve_sample_roles_supported(4, 1));
   assert(!infinigpu_image_resolve_sample_roles_supported(1, 1));
   assert(!infinigpu_image_resolve_sample_roles_supported(2, 2));
   assert(!infinigpu_image_resolve_sample_roles_supported(4, 4));
   assert(!infinigpu_image_resolve_sample_roles_supported(8, 1));
   assert(!infinigpu_image_resolve_sample_roles_supported(0, 1));

   /* Indirect batches obey the advertised one-draw limit and are validated as one complete span. */
   assert(infinigpu_indirect_draw_span_fits(16, 0, 1, 0, 16, 1));
   assert(infinigpu_indirect_draw_span_fits(20, 4, 1, 4, 16, 1));
   assert(infinigpu_indirect_draw_span_fits(0, 0, 0, 0, 16, 1));
   assert(!infinigpu_indirect_draw_span_fits(15, 0, 1, 0, 16, 1));
   assert(!infinigpu_indirect_draw_span_fits(20, 2, 1, 0, 16, 1));
   assert(!infinigpu_indirect_draw_span_fits(20, 0, 1, 2, 16, 1));
   assert(!infinigpu_indirect_draw_span_fits(64, 0, 2, 16, 16, 1));
   assert(!infinigpu_indirect_draw_span_fits(64, 0, 2, 12, 16, 2));
   assert(infinigpu_indirect_draw_span_fits(48, 0, 2, 32, 16, 2));
   assert(!infinigpu_indirect_draw_span_fits(47, 0, 2, 32, 16, 2));
   assert(!infinigpu_indirect_draw_span_fits(UINT64_MAX, UINT64_MAX - 3, 1, 0, 16, 1));
   assert(!infinigpu_indirect_draw_span_fits(64, 0, 1, 0, 0, 1));

   /* Template payload walks accept exact size_t boundaries and reject multiply/add wrap. */
   assert(infinigpu_descriptor_template_entry_fits(0, sizeof(uint64_t), 2, sizeof(uint64_t)));
   assert(infinigpu_descriptor_template_entry_fits(SIZE_MAX - sizeof(uint64_t), 0, 1,
                                                    sizeof(uint64_t)));
   assert(infinigpu_descriptor_template_entry_fits(SIZE_MAX - 15, 8, 2, 8));
   assert(infinigpu_descriptor_template_entry_fits(SIZE_MAX, 1, 0, 0));
   assert(!infinigpu_descriptor_template_entry_fits(SIZE_MAX - 6, 0, 1, 8));
   assert(!infinigpu_descriptor_template_entry_fits(SIZE_MAX - 15, 9, 2, 8));
   assert(!infinigpu_descriptor_template_entry_fits(0, SIZE_MAX, 3, 1));
   assert(!infinigpu_descriptor_template_entry_fits(0, 1, 1, 0));

   /* Descriptor-set binds validate the whole counted input before state mutation. */
   uint32_t required_dynamic_count = 0;
   assert(infinigpu_descriptor_bind_dynamic_count_add(&required_dynamic_count, 2));
   assert(infinigpu_descriptor_bind_dynamic_count_add(&required_dynamic_count, 3));
   assert(required_dynamic_count == 5);
   assert(infinigpu_descriptor_bind_arrays_valid(2, true, 5, 5, true));
   assert(!infinigpu_descriptor_bind_arrays_valid(2, false, 5, 5, true));
   assert(!infinigpu_descriptor_bind_arrays_valid(2, true, 5, 4, true));
   assert(!infinigpu_descriptor_bind_arrays_valid(2, true, 5, 6, true));
   assert(!infinigpu_descriptor_bind_arrays_valid(2, true, 5, 5, false));
   assert(infinigpu_descriptor_bind_arrays_valid(0, false, 0, 0, false));
   required_dynamic_count = UINT32_MAX - 1u;
   assert(infinigpu_descriptor_bind_dynamic_count_add(&required_dynamic_count, 1));
   assert(required_dynamic_count == UINT32_MAX);
   assert(!infinigpu_descriptor_bind_dynamic_count_add(&required_dynamic_count, 1));
   assert(!infinigpu_descriptor_bind_dynamic_count_add(NULL, 1));

   /* Push-constant updates validate the full payload before captured bytes or length can change. */
   uint32_t push_constant_end = UINT32_MAX;
   assert(infinigpu_push_constant_update_fits(256, 0, 256, true, &push_constant_end));
   assert(push_constant_end == 256);
   assert(infinigpu_push_constant_update_fits(256, 256, 0, false, &push_constant_end));
   assert(push_constant_end == 256);
   assert(!infinigpu_push_constant_update_fits(256, 0, 1, false, &push_constant_end));
   assert(!infinigpu_push_constant_update_fits(256, 255, 2, true, &push_constant_end));
   assert(!infinigpu_push_constant_update_fits(256, UINT32_MAX, 1, true,
                                               &push_constant_end));
   assert(!infinigpu_push_constant_update_fits(256, 0, 1, true, NULL));

   /* Command payload arrays are optional only when their corresponding count is zero. */
   assert(infinigpu_counted_payload_valid(0, false));
   assert(infinigpu_counted_payload_valid(0, true));
   assert(infinigpu_counted_payload_valid(1, true));
   assert(infinigpu_counted_payload_valid(UINT32_MAX, true));
   assert(!infinigpu_counted_payload_valid(1, false));
   assert(!infinigpu_counted_payload_valid(UINT32_MAX, false));

   /* ClearAttachments preflights every attachment/rectangle pair before segment mutation. Only the
    * single color attachment and the one backed array layer are representable; clipping is separate. */
   const uint32_t color_aspect_bit = 1u;
   assert(infinigpu_clear_attachment_pair_supported(1, 0, 0, 1, color_aspect_bit));
   assert(!infinigpu_clear_attachment_pair_supported(0, 0, 0, 1, color_aspect_bit));
   assert(!infinigpu_clear_attachment_pair_supported(1 | 2, 0, 0, 1,
                                                      color_aspect_bit));
   assert(!infinigpu_clear_attachment_pair_supported(1, 1, 0, 1, color_aspect_bit));
   assert(!infinigpu_clear_attachment_pair_supported(1, 0, 1, 1, color_aspect_bit));
   assert(!infinigpu_clear_attachment_pair_supported(1, 0, 0, 0, color_aspect_bit));
   assert(!infinigpu_clear_attachment_pair_supported(1, 0, 0, 2, color_aspect_bit));

   /* Dynamic-rendering lifecycle permits exactly inactive→Begin and active→End. Rejected nested Begin
    * and unmatched End transitions are checked before attachment/pass/segment state can change. */
   assert(infinigpu_rendering_lifecycle_transition_allowed(false, true));
   assert(infinigpu_rendering_lifecycle_transition_allowed(true, false));
   assert(!infinigpu_rendering_lifecycle_transition_allowed(true, true));
   assert(!infinigpu_rendering_lifecycle_transition_allowed(false, false));

   /* EndRendering additionally requires transform feedback to be closed; all rejected combinations are
    * checked before rendering or segment state changes. */
   assert(infinigpu_rendering_end_allowed(true, false));
   assert(!infinigpu_rendering_end_allowed(true, true));
   assert(!infinigpu_rendering_end_allowed(false, false));
   assert(!infinigpu_rendering_end_allowed(false, true));

   /* BeginTransformFeedback additionally requires an active rendering pass and inactive capture; all
    * rejected combinations are checked before counter-slot staging. */
   assert(infinigpu_xfb_begin_allowed(true, false));
   assert(!infinigpu_xfb_begin_allowed(true, true));
   assert(!infinigpu_xfb_begin_allowed(false, false));
   assert(!infinigpu_xfb_begin_allowed(false, true));

   /* Transform-feedback lifecycle permits exactly inactive→Begin and active→End. Rejected nested
    * Begin/unmatched End transitions are checked before any counter-slot staging in the command path. */
   assert(infinigpu_xfb_lifecycle_transition_allowed(false, true));
   assert(infinigpu_xfb_lifecycle_transition_allowed(true, false));
   assert(!infinigpu_xfb_lifecycle_transition_allowed(true, true));
   assert(!infinigpu_xfb_lifecycle_transition_allowed(false, false));

   /* Finalization requires rendering, transform-feedback, and query brackets to be closed. */
   assert(infinigpu_command_buffer_finalization_allowed(false, false, false));
   assert(!infinigpu_command_buffer_finalization_allowed(true, false, false));
   assert(!infinigpu_command_buffer_finalization_allowed(false, true, false));
   assert(!infinigpu_command_buffer_finalization_allowed(false, false, true));
   assert(!infinigpu_command_buffer_finalization_allowed(true, true, false));
   assert(!infinigpu_command_buffer_finalization_allowed(true, false, true));
   assert(!infinigpu_command_buffer_finalization_allowed(false, true, true));
   assert(!infinigpu_command_buffer_finalization_allowed(true, true, true));

   /* Fixed capture ranges accept exact boundaries and reject capacity excess or integer wrap. */
   assert(infinigpu_counted_range_fits(16, 0, 16));
   assert(infinigpu_counted_range_fits(16, 15, 1));
   assert(infinigpu_counted_range_fits(16, 16, 0));
   assert(!infinigpu_counted_range_fits(16, 16, 1));
   assert(!infinigpu_counted_range_fits(16, 17, 0));
   assert(!infinigpu_counted_range_fits(16, UINT32_MAX, 2));
   assert(!infinigpu_counted_range_fits(UINT32_MAX, UINT32_MAX - 1, 3));

   /* Query-pool allocation preflight rejects zero dimensions and wrapped count×word byte sizes. */
   size_t query_values_size = 0;
   size_t query_availability_size = 0;
   assert(infinigpu_query_pool_allocation_sizes(8, 2, &query_values_size,
                                                &query_availability_size));
   assert(query_values_size == 16 * sizeof(uint64_t));
   assert(query_availability_size == 8 * sizeof(bool));
   assert(!infinigpu_query_pool_allocation_sizes(0, 1, &query_values_size,
                                                 &query_availability_size));
   assert(!infinigpu_query_pool_allocation_sizes(1, 0, &query_values_size,
                                                 &query_availability_size));
   assert(!infinigpu_query_pool_allocation_sizes(UINT32_MAX, UINT32_MAX,
                                                 &query_values_size,
                                                 &query_availability_size));
   assert(!infinigpu_query_pool_allocation_sizes(1, 1, NULL,
                                                 &query_availability_size));

   /* Query commands validate the entire pool range and strided output span before any write. */
   assert(infinigpu_query_result_span_fits(8, 0, 8, 128, 0, 16, 16));
   assert(infinigpu_query_result_span_fits(8, 8, 0, 128, 128, 0, 16));
   assert(!infinigpu_query_result_span_fits(8, 7, 2, 128, 0, 16, 16));
   assert(!infinigpu_query_result_span_fits(8, UINT32_MAX, 2, 128, 0, 16, 16));
   assert(!infinigpu_query_result_span_fits(8, 0, 2, 31, 0, 16, 16));
   assert(!infinigpu_query_result_span_fits(8, 0, 2, 128, 0, 8, 16));
   assert(!infinigpu_query_result_span_fits(8, 0, 2, UINT64_MAX, 0,
                                            UINT64_MAX, 16));
   assert(!infinigpu_query_result_span_fits(8, 0, 1, 128, 120, 16, 16));

   /* The one-slot query accumulator rejects overlapping begins and publishes only on an exact
    * pool/query/entrypoint/stream match. A malformed end cannot consume another query's tally. */
   assert(infinigpu_query_begin_allowed(false));
   assert(!infinigpu_query_begin_allowed(true));
   assert(infinigpu_query_end_matches(true, true, 3, 3, false, false, 0, 0));
   assert(infinigpu_query_end_matches(true, true, 3, 3, true, true, 2, 2));
   assert(!infinigpu_query_end_matches(false, true, 3, 3, false, false, 0, 0));
   assert(!infinigpu_query_end_matches(true, false, 3, 3, false, false, 0, 0));
   assert(!infinigpu_query_end_matches(true, true, 3, 4, false, false, 0, 0));
   assert(!infinigpu_query_end_matches(true, true, 3, 3, true, false, 0, 0));
   assert(!infinigpu_query_end_matches(true, true, 3, 3, true, true, 2, 1));

   /* Beginning or resetting a command-buffer recording abandons the complete active accumulator. */
   struct {
      uintptr_t query_pool;
      uint32_t query_index;
      bool query_indexed;
      uint32_t query_stream;
      uint64_t query_prims;
   } query_accumulator = {(uintptr_t)1, 7, true, 2, UINT64_MAX};
   INFINIGPU_QUERY_ACCUMULATOR_RESET(&query_accumulator);
   assert(query_accumulator.query_pool == 0);
   assert(query_accumulator.query_index == 0);
   assert(!query_accumulator.query_indexed);
   assert(query_accumulator.query_stream == 0);
   assert(query_accumulator.query_prims == 0);
   assert(infinigpu_query_begin_allowed(query_accumulator.query_pool != 0));

   /* Resets may touch inactive or other-pool slots and non-overlapping ranges, but may not clear the
    * active slot. Boundary cases use subtraction rather than an overflowing first+count endpoint. */
   assert(infinigpu_query_reset_allowed(false, true, 3, 3, 1));
   assert(infinigpu_query_reset_allowed(true, false, 3, 3, 1));
   assert(infinigpu_query_reset_allowed(true, true, 3, 0, 3));
   assert(infinigpu_query_reset_allowed(true, true, 3, 4, 1));
   assert(infinigpu_query_reset_allowed(true, true, UINT32_MAX, UINT32_MAX, 0));
   assert(!infinigpu_query_reset_allowed(true, true, 3, 3, 1));
   assert(!infinigpu_query_reset_allowed(true, true, 3, 2, 2));
   assert(!infinigpu_query_reset_allowed(true, true, UINT32_MAX, UINT32_MAX, 1));

   /* Query primitive totals multiply by the exact instance count, including zero instances. */
   assert(infinigpu_query_instanced_primitives(7, 0) == 0);
   assert(infinigpu_query_instanced_primitives(7, 1) == 7);
   assert(infinigpu_query_instanced_primitives(7, 3) == 21);
   assert(infinigpu_query_instanced_primitives(0, UINT32_MAX) == 0);

   /* Only record-time-exact pipeline statistics are accepted. Clipping invocations equal the
    * assembled primitive tally, but clipping output requires host clip-stage instrumentation. */
   assert(infinigpu_query_pipeline_stats_supported(INFINIGPU_QUERY_STAT_IA_PRIMITIVES));
   assert(infinigpu_query_pipeline_stats_supported(INFINIGPU_QUERY_STAT_CLIPPING_INVOCATIONS));
   assert(infinigpu_query_pipeline_stats_supported(
      INFINIGPU_QUERY_STAT_GEOMETRY_PRIMITIVES | INFINIGPU_QUERY_STAT_TESS_CONTROL_PATCHES));
   assert(!infinigpu_query_pipeline_stats_supported(0));
   assert(!infinigpu_query_pipeline_stats_supported(INFINIGPU_QUERY_STAT_CLIPPING_PRIMITIVES));
   assert(!infinigpu_query_pipeline_stats_supported(
      INFINIGPU_QUERY_STAT_IA_PRIMITIVES | INFINIGPU_QUERY_STAT_CLIPPING_PRIMITIVES));
   assert(!infinigpu_query_pipeline_stats_supported(INFINIGPU_QUERY_STAT_VERTEX_INVOCATIONS));
   /* The Vulkan feature is all-or-nothing and must stay off for this restricted internal mask. */
   assert(!INFINIGPU_QUERY_PIPELINE_STATISTICS_FEATURE);
   assert((INFINIGPU_QUERY_PIPELINE_STATS_SUPPORTED & INFINIGPU_QUERY_STAT_VERTEX_INVOCATIONS) == 0);
   assert((INFINIGPU_QUERY_PIPELINE_STATS_SUPPORTED & INFINIGPU_QUERY_STAT_CLIPPING_PRIMITIVES) == 0);

   /* Unavailable counters stay stale unless PARTIAL explicitly permits a value write. */
   assert(infinigpu_query_result_values_writable(true, false));
   assert(infinigpu_query_result_values_writable(true, true));
   assert(infinigpu_query_result_values_writable(false, true));
   assert(!infinigpu_query_result_values_writable(false, false));

   /* Transform-feedback capture has four fixed slots; preflight the whole command batch. */
   assert(infinigpu_counted_range_fits(4, 0, 4));
   assert(infinigpu_counted_range_fits(4, 4, 0));
   assert(!infinigpu_counted_range_fits(4, 3, 2));
   assert(!infinigpu_counted_range_fits(4, UINT32_MAX, 2));

   /* Memory maps resolve whole-size against the allocation and must fit the real mapping too. */
   uint64_t mapped_size = UINT64_MAX;
   assert(infinigpu_memory_map_range_fits(64, 64, 0, 64, false, &mapped_size));
   assert(mapped_size == 64);
   assert(infinigpu_memory_map_range_fits(64, 80, 60, 4, false, &mapped_size));
   assert(mapped_size == 4);
   assert(infinigpu_memory_map_range_fits(64, 80, 16, 0, true, &mapped_size));
   assert(mapped_size == 48);
   assert(!infinigpu_memory_map_range_fits(64, 80, 64, 0, true, &mapped_size));
   assert(!infinigpu_memory_map_range_fits(64, 80, 0, 0, false, &mapped_size));
   assert(!infinigpu_memory_map_range_fits(64, 80, 60, 5, false, &mapped_size));
   assert(!infinigpu_memory_map_range_fits(64, 63, 60, 4, false, &mapped_size));
   assert(!infinigpu_memory_map_range_fits(64, 63, 0, 0, true, &mapped_size));
   assert(!infinigpu_memory_map_range_fits(UINT64_MAX, UINT64_MAX, UINT64_MAX - 1,
                                           4, false, &mapped_size));
   assert(!infinigpu_memory_map_range_fits(64, 64, 0, 64, false, NULL));

   /* Descriptor ranges must fit the logical buffer and its bound allocation/mapping together. */
   uint64_t descriptor_avail = 0;
   uint64_t descriptor_range = 0;
   assert(infinigpu_descriptor_buffer_range_fits(64, 96, 96, 16, 8, 24, false,
                                                 &descriptor_avail, &descriptor_range));
   assert(descriptor_avail == 56 && descriptor_range == 24);
   assert(infinigpu_descriptor_buffer_range_fits(64, 80, 96, 16, 8, 0, true,
                                                 &descriptor_avail, &descriptor_range));
   assert(descriptor_avail == 56 && descriptor_range == 56);
   assert(!infinigpu_descriptor_buffer_range_fits(64, 79, 96, 16, 8, 56, false,
                                                  &descriptor_avail, &descriptor_range));
   assert(!infinigpu_descriptor_buffer_range_fits(64, 96, 79, 16, 8, 56, false,
                                                  &descriptor_avail, &descriptor_range));
   assert(!infinigpu_descriptor_buffer_range_fits(64, 96, 96, 16, 64, 1, false,
                                                  &descriptor_avail, &descriptor_range));
   assert(!infinigpu_descriptor_buffer_range_fits(64, 96, 96, 16, 60, 5, false,
                                                  &descriptor_avail, &descriptor_range));
   assert(!infinigpu_descriptor_buffer_range_fits(64, 96, 96, 16, 0, 0, false,
                                                  &descriptor_avail, &descriptor_range));
   assert(!infinigpu_descriptor_buffer_range_fits(64, 96, 96, UINT64_MAX, 0, 1, false,
                                                  &descriptor_avail, &descriptor_range));
   assert(!infinigpu_descriptor_buffer_range_fits(64, 96, 96, 16, 0, 1, false,
                                                  NULL, &descriptor_range));

   /* A failed replacement clears every captured field instead of leaving stale bytes active. */
   const uint8_t *descriptor_base = (const uint8_t *)(uintptr_t)1;
   uint32_t captured_avail = 64;
   uint32_t captured_range = 24;
   bool captured_dynamic = true;
   infinigpu_descriptor_capture_clear(&descriptor_base, &captured_avail, &captured_range,
                                      &captured_dynamic);
   assert(descriptor_base == NULL && captured_avail == 0 && captured_range == 0 &&
          !captured_dynamic);

   /* Descriptor copies preserve a validated capture by value, clear null sources, and are self-safe. */
   const uint8_t *copied_base = (const uint8_t *)(uintptr_t)2;
   uint32_t copied_avail = 7;
   uint32_t copied_range = 3;
   bool copied_dynamic = false;
   infinigpu_descriptor_capture_copy(&copied_base, &copied_avail, &copied_range,
                                     &copied_dynamic, descriptor_base, captured_avail,
                                     captured_range, captured_dynamic);
   assert(copied_base == NULL && copied_avail == 0 && copied_range == 0 && !copied_dynamic);
   descriptor_base = (const uint8_t *)(uintptr_t)3;
   captured_avail = 64;
   captured_range = 24;
   captured_dynamic = true;
   infinigpu_descriptor_capture_copy(&copied_base, &copied_avail, &copied_range,
                                     &copied_dynamic, descriptor_base, captured_avail,
                                     captured_range, captured_dynamic);
   assert(copied_base == descriptor_base && copied_avail == 64 && copied_range == 24 &&
          copied_dynamic);
   infinigpu_descriptor_capture_copy(&copied_base, &copied_avail, &copied_range,
                                     &copied_dynamic, copied_base, copied_avail,
                                     copied_range, copied_dynamic);
   assert(copied_base == descriptor_base && copied_avail == 64 && copied_range == 24 &&
          copied_dynamic);

   /* Image/sampler rewrites clear selected null halves and preserve separately bound partners. */
   void *captured_image = (void *)(uintptr_t)4;
   void *captured_sampler = (void *)(uintptr_t)5;
   captured_image = infinigpu_descriptor_image_capture_rewrite(captured_image, NULL, true);
   captured_sampler = infinigpu_descriptor_image_capture_rewrite(
      captured_sampler, (void *)(uintptr_t)6, true);
   assert(captured_image == NULL && captured_sampler == (void *)(uintptr_t)6);
   captured_image = (void *)(uintptr_t)7;
   captured_sampler = infinigpu_descriptor_image_capture_rewrite(
      captured_sampler, NULL, true);
   captured_image = infinigpu_descriptor_image_capture_rewrite(captured_image, NULL, false);
   assert(captured_image == (void *)(uintptr_t)7 && captured_sampler == NULL);
   captured_sampler = (void *)(uintptr_t)8;
   captured_image = infinigpu_descriptor_image_capture_rewrite(captured_image, NULL, true);
   captured_sampler = infinigpu_descriptor_image_capture_rewrite(
      captured_sampler, NULL, false);
   assert(captured_image == NULL && captured_sampler == (void *)(uintptr_t)8);

   /* Immutable layout state overrides every payload sampler, including NULL; mutable NULL stays NULL. */
   void *payload_sampler = (void *)(uintptr_t)9;
   void *immutable_sampler = (void *)(uintptr_t)10;
   assert(infinigpu_descriptor_sampler_capture_rewrite(payload_sampler, immutable_sampler) ==
          immutable_sampler);
   assert(infinigpu_descriptor_sampler_capture_rewrite(NULL, immutable_sampler) == immutable_sampler);
   assert(infinigpu_descriptor_sampler_capture_rewrite(payload_sampler, NULL) == payload_sampler);
   assert(infinigpu_descriptor_sampler_capture_rewrite(NULL, NULL) == NULL);

   /* Dynamic descriptor offsets preserve complete explicit ranges and resolve whole-size in place. */
   uint32_t descriptor_slice = 0;
   assert(infinigpu_descriptor_slice_fits(64, 24, 8, 32, &descriptor_slice));
   assert(descriptor_slice == 24);
   assert(infinigpu_descriptor_slice_fits(64, 0, 8, 56, &descriptor_slice));
   assert(descriptor_slice == 56);
   assert(!infinigpu_descriptor_slice_fits(64, 24, 48, 32, &descriptor_slice));
   assert(!infinigpu_descriptor_slice_fits(64, 24, 8, 16, &descriptor_slice));
   assert(!infinigpu_descriptor_slice_fits(64, 0, 64, 64, &descriptor_slice));
   assert(!infinigpu_descriptor_slice_fits(64, 24, 8, 32, NULL));

   /* Buffer bindings honor requirements-size rounding, exact boundaries, alignment, and ownership. */
   assert(infinigpu_buffer_memory_bind_fits(64, 64, 16, 0, true));
   assert(infinigpu_buffer_memory_bind_fits(80, 63, 16, 16, true));
   assert(!infinigpu_buffer_memory_bind_fits(79, 63, 16, 16, true));
   assert(!infinigpu_buffer_memory_bind_fits(80, 64, 16, 1, true));
   assert(!infinigpu_buffer_memory_bind_fits(80, 64, 0, 0, true));
   assert(!infinigpu_buffer_memory_bind_fits(80, 64, 16, 0, false));
   assert(!infinigpu_buffer_memory_bind_fits(UINT64_MAX, UINT64_MAX, 16, 0, true));

   /* Dedicated image bindings accept only the matching offset-zero allocation with enough space. */
   assert(infinigpu_image_memory_bind_fits(64, 64, 16, 0, true));
   assert(infinigpu_image_memory_bind_fits(80, 64, 16, 0, true));
   assert(!infinigpu_image_memory_bind_fits(63, 64, 16, 0, true));
   assert(!infinigpu_image_memory_bind_fits(80, 64, 16, 16, true));
   assert(!infinigpu_image_memory_bind_fits(80, 64, 0, 0, true));
   assert(!infinigpu_image_memory_bind_fits(80, 64, 16, 0, false));

   /* Relative counter ranges include the skipped prefix, accept exact ends, and fail on wrap. */
   uint64_t forwarded_size = UINT64_MAX;
   assert(infinigpu_buffer_relative_range_fits(64, 48, 12, 4, &forwarded_size));
   assert(forwarded_size == 16);
   assert(!infinigpu_buffer_relative_range_fits(63, 48, 12, 4, &forwarded_size));
   assert(!infinigpu_buffer_relative_range_fits(UINT64_MAX, UINT64_MAX - 1, 2, 4,
                                                &forwarded_size));
   assert(!infinigpu_buffer_relative_range_fits(UINT64_MAX, 0, UINT64_MAX, 4,
                                                &forwarded_size));
   assert(!infinigpu_buffer_relative_range_fits(64, 0, 0, 4, NULL));

   /* XFB wire fields accept their exact u32 boundary but reject truncation and offset addition wrap. */
   assert(infinigpu_buffer_u32_wire_range_fits(UINT32_MAX, 0, UINT32_MAX));
   assert(infinigpu_buffer_u32_wire_range_fits(0, UINT32_MAX, UINT32_MAX));
   assert(!infinigpu_buffer_u32_wire_range_fits((uint64_t)UINT32_MAX + 1, 0, 4));
   assert(!infinigpu_buffer_u32_wire_range_fits(0, (uint64_t)UINT32_MAX + 1, 4));
   assert(!infinigpu_buffer_u32_wire_range_fits(0, 0, (uint64_t)UINT32_MAX + 1));
   assert(!infinigpu_buffer_u32_wire_range_fits(UINT32_MAX, 1, 4));

   /* Packed strides preserve aligned u32 offsets and reject alignment or accumulation wrap. */
   uint32_t packed_offset = UINT32_MAX;
   uint32_t packed_stride = UINT32_MAX;
   assert(infinigpu_u32_aligned_stride_append(12, 5, &packed_offset, &packed_stride));
   assert(packed_offset == 12 && packed_stride == 20);
   assert(infinigpu_u32_aligned_stride_append(UINT32_MAX - 7, 1, &packed_offset,
                                              &packed_stride));
   assert(packed_offset == UINT32_MAX - 7 && packed_stride == UINT32_MAX - 3);
   assert(!infinigpu_u32_aligned_stride_append(0, UINT32_MAX, &packed_offset,
                                               &packed_stride));
   assert(!infinigpu_u32_aligned_stride_append(UINT32_MAX - 2, 1, &packed_offset,
                                               &packed_stride));
   assert(!infinigpu_u32_aligned_stride_append(0, 4, NULL, &packed_stride));

   /* Packed byte counts must fit both allocation size_t and their u32 wire length. */
   size_t packed_bytes = 0;
   assert(infinigpu_u32_wire_product_fits(UINT32_MAX, 1, &packed_bytes));
   assert(packed_bytes == UINT32_MAX);
   assert(infinigpu_u32_wire_product_fits(UINT32_MAX / 2, 2, &packed_bytes));
   assert(packed_bytes == UINT32_MAX - 1);
   assert(infinigpu_u32_wire_product_fits(UINT32_MAX / 4, 4, &packed_bytes));
   assert(packed_bytes == UINT32_MAX - 3);
   assert(!infinigpu_u32_wire_product_fits((uint64_t)UINT32_MAX + 1, 1, &packed_bytes));
   assert(!infinigpu_u32_wire_product_fits((uint64_t)UINT32_MAX / 2 + 1, 2,
                                           &packed_bytes));
   assert(!infinigpu_u32_wire_product_fits((uint64_t)UINT32_MAX / 4 + 1, 4,
                                           &packed_bytes));
   assert(!infinigpu_u32_wire_product_fits(UINT32_MAX, 2, &packed_bytes));
   assert(!infinigpu_u32_wire_product_fits(UINT64_MAX, UINT64_MAX, &packed_bytes));
   assert(!infinigpu_u32_wire_product_fits(1, 1, NULL));

   /* Payload component sums fit both size_t allocations and their u32 wire-length field. */
   const uint64_t payload_exact[] = { UINT32_MAX - 7u, 4u, 3u };
   const uint64_t payload_over[] = { UINT32_MAX, 1u };
   size_t payload_size = 0;
   assert(infinigpu_u32_wire_sum_fits(payload_exact, 3, &payload_size));
   assert(payload_size == UINT32_MAX);
   assert(!infinigpu_u32_wire_sum_fits(payload_over, 2, &payload_size));
   assert(!infinigpu_u32_wire_sum_fits(NULL, 0, &payload_size));
   assert(!infinigpu_u32_wire_sum_fits(payload_exact, 3, NULL));

   /* Batch append alignment and geometric growth fail closed instead of wrapping near SIZE_MAX. */
   size_t batch_end = 0;
   size_t batch_capacity = 0;
   assert(infinigpu_size_aligned_append(12, 5, &batch_end));
   assert(batch_end == 20);
   assert(infinigpu_size_aligned_append(SIZE_MAX - 7, 4, &batch_end));
   assert(batch_end == SIZE_MAX - 3);
   assert(!infinigpu_size_aligned_append(SIZE_MAX - 3, 1, &batch_end));
   assert(!infinigpu_size_aligned_append(SIZE_MAX, 1, &batch_end));
   assert(!infinigpu_size_aligned_append(0, 1, NULL));
   assert(infinigpu_size_growth_capacity(0, 16, 33, &batch_capacity));
   assert(batch_capacity == 64);
   assert(infinigpu_size_growth_capacity(SIZE_MAX / 2 + 1, 16, SIZE_MAX,
                                         &batch_capacity));
   assert(batch_capacity == SIZE_MAX);
   assert(!infinigpu_size_growth_capacity(0, 0, 1, &batch_capacity));
   assert(!infinigpu_size_growth_capacity(0, 16, 1, NULL));

   /* Packed framebuffer sizing accepts exact row/frame limits and rejects either multiplication. */
   size_t framebuffer_row_bytes = SIZE_MAX;
   uint64_t framebuffer_bytes = UINT64_MAX;
   assert(infinigpu_framebuffer_size_fits(16, 8, 4, &framebuffer_row_bytes,
                                         &framebuffer_bytes));
   assert(framebuffer_row_bytes == 64 && framebuffer_bytes == 512);
   assert(infinigpu_framebuffer_size_fits(SIZE_MAX, 1, 1, &framebuffer_row_bytes,
                                         &framebuffer_bytes));
   assert(framebuffer_row_bytes == SIZE_MAX && framebuffer_bytes == SIZE_MAX);
   assert(!infinigpu_framebuffer_size_fits((uint64_t)SIZE_MAX / 2u + 1u, 1, 2,
                                          &framebuffer_row_bytes, &framebuffer_bytes));
   assert(!infinigpu_framebuffer_size_fits(UINT32_MAX, UINT32_MAX, 2,
                                          &framebuffer_row_bytes, &framebuffer_bytes));
   assert(infinigpu_framebuffer_size_fits(0, UINT64_MAX, 4, &framebuffer_row_bytes,
                                         &framebuffer_bytes));
   assert(framebuffer_row_bytes == 0 && framebuffer_bytes == 0);
   assert(!infinigpu_framebuffer_size_fits(1, 1, 0, &framebuffer_row_bytes,
                                          &framebuffer_bytes));
   assert(!infinigpu_framebuffer_size_fits(1, 1, 1, NULL, &framebuffer_bytes));
   assert(!infinigpu_framebuffer_size_fits(1, 1, 1, &framebuffer_row_bytes, NULL));

   /* Ordinary metadata is allowed; sparse, cube, alias, and protected modes fail closed. */
   const uint64_t unsupported_image_flags =
      (1u << 0) | (1u << 1) | (1u << 2) | (1u << 4) | (1u << 10) | (1u << 11);
   assert(infinigpu_image_create_flags_supported(0, unsupported_image_flags));
   assert(infinigpu_image_create_flags_supported(1u << 3, unsupported_image_flags));
   const uint64_t individually_unsupported[] = {
      1u << 0, 1u << 1, 1u << 2, 1u << 4, 1u << 10, 1u << 11,
   };
   for (size_t i = 0; i < sizeof(individually_unsupported) /
                                 sizeof(individually_unsupported[0]); i++)
      assert(!infinigpu_image_create_flags_supported(individually_unsupported[i],
                                                     unsupported_image_flags));
   assert(!infinigpu_image_create_flags_supported((1u << 3) | (1u << 4),
                                                  unsupported_image_flags));

   /* DRM modifier queries and creates accept one coherent single-plane LINEAR description only. */
   const uint64_t linear_modifier = 0;
   const uint64_t linear_list[] = { linear_modifier };
   const uint64_t nonlinear_list[] = { 7 };
   const uint64_t mixed_list[] = { linear_modifier, 7 };
   assert(infinigpu_drm_modifier_query_supported(true, linear_modifier, linear_modifier));
   assert(!infinigpu_drm_modifier_query_supported(false, linear_modifier, linear_modifier));
   assert(!infinigpu_drm_modifier_query_supported(true, 7, linear_modifier));
   assert(infinigpu_drm_modifier_create_info_supported(
      true, 1, linear_list, false, 0, 0, false, 0, linear_modifier));
   assert(!infinigpu_drm_modifier_create_info_supported(
      false, 0, NULL, false, 0, 0, false, 0, linear_modifier));
   assert(!infinigpu_drm_modifier_create_info_supported(
      true, 1, linear_list, true, linear_modifier, 1, true, 0, linear_modifier));
   assert(!infinigpu_drm_modifier_create_info_supported(
      true, 0, linear_list, false, 0, 0, false, 0, linear_modifier));
   assert(!infinigpu_drm_modifier_create_info_supported(
      true, 1, NULL, false, 0, 0, false, 0, linear_modifier));
   assert(!infinigpu_drm_modifier_create_info_supported(
      true, 1, nonlinear_list, false, 0, 0, false, 0, linear_modifier));
   assert(!infinigpu_drm_modifier_create_info_supported(
      true, 2, mixed_list, false, 0, 0, false, 0, linear_modifier));
   assert(infinigpu_drm_modifier_create_info_supported(
      false, 0, NULL, true, linear_modifier, 1, true, 0, linear_modifier));
   assert(!infinigpu_drm_modifier_create_info_supported(
      false, 0, NULL, true, 7, 1, true, 0, linear_modifier));
   assert(!infinigpu_drm_modifier_create_info_supported(
      false, 0, NULL, true, linear_modifier, 2, true, 0, linear_modifier));
   assert(!infinigpu_drm_modifier_create_info_supported(
      false, 0, NULL, true, linear_modifier, 1, false, 0, linear_modifier));
   assert(!infinigpu_drm_modifier_create_info_supported(
      false, 0, NULL, true, linear_modifier, 1, true, 256, linear_modifier));

   /* Image views can name only the one 2D level-0/layer-0 plane represented on the wire. */
   assert(infinigpu_image_view_shape_supported(true, 0, 1, 0, 1));
   assert(!infinigpu_image_view_shape_supported(false, 0, 1, 0, 1));
   assert(!infinigpu_image_view_shape_supported(true, 1, 1, 0, 1));
   assert(!infinigpu_image_view_shape_supported(true, 0, 2, 0, 1));
   assert(!infinigpu_image_view_shape_supported(true, 0, UINT32_MAX, 0, 1));
   assert(!infinigpu_image_view_shape_supported(true, 0, 1, 1, 1));
   assert(!infinigpu_image_view_shape_supported(true, 0, 1, 0, 2));
   assert(!infinigpu_image_view_shape_supported(true, 0, 1, 0, UINT32_MAX));

   /* Layout queries expose only the complete level-0/layer-0 plane; no other request aliases it. */
   assert(infinigpu_image_subresource_supported(1, 1, 0, 0));
   assert(infinigpu_image_subresource_supported(6, 6, 0, 0));
   assert(!infinigpu_image_subresource_supported(1, 0, 0, 0));
   assert(!infinigpu_image_subresource_supported(1, 2, 0, 0));
   assert(!infinigpu_image_subresource_supported(6, 2, 0, 0));
   assert(!infinigpu_image_subresource_supported(6, 4, 0, 0));
   assert(!infinigpu_image_subresource_supported(1, 1, 1, 0));
   assert(!infinigpu_image_subresource_supported(1, 1, 0, 1));
   assert(!infinigpu_image_subresource_supported(0, 0, 0, 0));

   /* The wire preserves only an exact view format and the complete underlying aspect selection. */
   assert(infinigpu_image_view_semantics_supported(37, 37, 1, 1));
   assert(infinigpu_image_view_semantics_supported(126, 126, 2, 2));
   assert(!infinigpu_image_view_semantics_supported(37, 44, 1, 1));
   assert(!infinigpu_image_view_semantics_supported(129, 129, 6, 2));
   assert(!infinigpu_image_view_semantics_supported(129, 129, 6, 4));
   assert(!infinigpu_image_view_semantics_supported(37, 37, 1, 0));
   assert(!infinigpu_image_view_semantics_supported(37, 37, 0, 0));

   /* Every requested mapped image usage needs its corresponding advertised format feature. */
   const uint64_t usage_feature_pairs[][2] = {
      { 1u << 0, 1u << 8 },
      { 1u << 1, 1u << 9 },
      { 1u << 2, 1u << 10 },
   };
   assert(infinigpu_image_usage_feature_pairs_supported(
      0, 0, usage_feature_pairs, 3));
   assert(infinigpu_image_usage_feature_pairs_supported(
      (1u << 0) | (1u << 2), (1u << 8) | (1u << 10), usage_feature_pairs, 3));
   assert(!infinigpu_image_usage_feature_pairs_supported(
      (1u << 0) | (1u << 1), 1u << 8, usage_feature_pairs, 3));
   assert(infinigpu_image_usage_feature_pairs_supported(
      1u << 7, 0, usage_feature_pairs, 3));
   assert(infinigpu_image_usage_feature_pairs_supported(0, 0, NULL, 0));
   assert(!infinigpu_image_usage_feature_pairs_supported(0, 0, NULL, 1));

   /* Exactly the explicitly implemented usage set is accepted; extension/future bits fail closed. */
   const uint64_t core_image_usages = UINT8_MAX;
   assert(infinigpu_image_usage_mask_supported(0, core_image_usages));
   assert(infinigpu_image_usage_mask_supported(core_image_usages, core_image_usages));
   assert(!infinigpu_image_usage_mask_supported(1u << 8, core_image_usages));
   assert(!infinigpu_image_usage_mask_supported(UINT64_MAX, core_image_usages));

   /* Separate stencil usage contributes every semantic bit and is legal only on a stencil format. */
   uint64_t combined_image_usage = UINT64_MAX;
   assert(infinigpu_image_usage_with_stencil(
      1u << 1, false, 1u << 8, false, &combined_image_usage));
   assert(combined_image_usage == (1u << 1));
   assert(infinigpu_image_usage_with_stencil(
      1u << 1, true, 1u << 5, true, &combined_image_usage));
   assert(combined_image_usage == ((1u << 1) | (1u << 5)));
   assert(!infinigpu_image_usage_with_stencil(
      1u << 1, true, 1u << 5, false, &combined_image_usage));
   assert(!infinigpu_image_usage_with_stencil(
      1u << 1, true, 1u << 5, true, NULL));

   /* Mutable images are representable only when an explicit non-empty list contains no format other
    * than the backing format; ordinary immutable images must not carry format-list semantics. */
   assert(infinigpu_mutable_image_formats_supported(true, true, 1, true, true));
   assert(infinigpu_mutable_image_formats_supported(true, true, 2, true, true));
   assert(!infinigpu_mutable_image_formats_supported(true, false, 0, false, false));
   assert(!infinigpu_mutable_image_formats_supported(true, true, 0, true, true));
   assert(!infinigpu_mutable_image_formats_supported(true, true, 1, false, true));
   assert(!infinigpu_mutable_image_formats_supported(true, true, 1, true, false));
   assert(infinigpu_mutable_image_formats_supported(false, false, 0, false, false));
   assert(!infinigpu_mutable_image_formats_supported(false, true, 1, true, true));

   /* Buffer shape validation protects aligned requirements sizing and the one-family ownership model. */
   assert(infinigpu_buffer_create_shape_supported(1, 1, 64, 0, 0));
   assert(infinigpu_buffer_create_shape_supported(UINT64_MAX - 63, 1, 64, 0, 0));
   assert(!infinigpu_buffer_create_shape_supported(0, 1, 64, 0, 0));
   assert(!infinigpu_buffer_create_shape_supported(1, 0, 64, 0, 0));
   assert(!infinigpu_buffer_create_shape_supported(UINT64_MAX - 62, 1, 64, 0, 0));
   assert(!infinigpu_buffer_create_shape_supported(1, 1, 0, 0, 0));
   assert(!infinigpu_buffer_create_shape_supported(1, 1, 48, 0, 0));
   assert(!infinigpu_buffer_create_shape_supported(1, 1, 64, 1, 0));

   /* Buffer creation and external-property queries share one fail-closed usage contract. The
    * header-free bit values mirror core transfer/UBO/SSBO/index/vertex/indirect plus EXT XFB. */
   const uint64_t unsupported_buffer_flags =
      (1u << 0) | (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5);
   const uint64_t supported_buffer_usage =
      (1u << 0) | (1u << 1) | (1u << 4) | (1u << 5) | (1u << 6) |
      (1u << 7) | (1u << 8) | (1u << 11) | (1u << 12);
   const uint64_t unsupported_buffer_usage = ~supported_buffer_usage;
   assert(infinigpu_buffer_create_mode_supported(
      0, supported_buffer_usage, unsupported_buffer_flags, unsupported_buffer_usage));
   for (uint32_t bit = 0; bit <= 5; bit++) {
      if (unsupported_buffer_flags & (1u << bit))
         assert(!infinigpu_buffer_create_mode_supported(
            1u << bit, 1u, unsupported_buffer_flags, unsupported_buffer_usage));
   }
   for (uint32_t bit = 0; bit < 64; bit++) {
      const uint64_t usage = 1ull << bit;
      assert(infinigpu_buffer_create_mode_supported(
                0, usage, unsupported_buffer_flags, unsupported_buffer_usage) ==
             ((supported_buffer_usage & usage) != 0));
   }
   assert(!infinigpu_buffer_create_mode_supported(
      0, (1u << 2) | (1u << 4), unsupported_buffer_flags, unsupported_buffer_usage));
   assert(!infinigpu_buffer_create_mode_supported(
      unsupported_buffer_flags, 1u << 2,
      unsupported_buffer_flags, unsupported_buffer_usage));
   assert(infinigpu_buffer_create_mode_supported(
      1u << 7, (1u << 0) | (1u << 8), unsupported_buffer_flags, unsupported_buffer_usage));

   /* External image declarations name exactly one supported fd representation, matching allocation. */
   const uint64_t dma_buf_type = 1u << 9;
   const uint64_t opaque_fd_type = 1u;
   assert(infinigpu_external_memory_handle_types_supported(
      dma_buf_type, dma_buf_type, opaque_fd_type));
   assert(infinigpu_external_memory_handle_types_supported(
      opaque_fd_type, dma_buf_type, opaque_fd_type));
   assert(!infinigpu_external_memory_handle_types_supported(
      0, dma_buf_type, opaque_fd_type));
   assert(!infinigpu_external_memory_handle_types_supported(
      dma_buf_type | opaque_fd_type, dma_buf_type, opaque_fd_type));
   assert(!infinigpu_external_memory_handle_types_supported(
      1u << 7, dma_buf_type, opaque_fd_type));

   /* Binding preserves the declaration end-to-end: ordinary-to-ordinary and same-type imported,
    * exportable, or imported+exportable allocations work; every crossed contract fails closed. */
   assert(infinigpu_resource_memory_external_types_compatible(0, 0, 0));
   assert(infinigpu_resource_memory_external_types_compatible(dma_buf_type, dma_buf_type, 0));
   assert(infinigpu_resource_memory_external_types_compatible(dma_buf_type, 0, dma_buf_type));
   assert(infinigpu_resource_memory_external_types_compatible(
      dma_buf_type, dma_buf_type, dma_buf_type));
   assert(!infinigpu_resource_memory_external_types_compatible(dma_buf_type, 0, 0));
   assert(!infinigpu_resource_memory_external_types_compatible(0, dma_buf_type, 0));
   assert(!infinigpu_resource_memory_external_types_compatible(
      dma_buf_type, opaque_fd_type, 0));
   assert(!infinigpu_resource_memory_external_types_compatible(
      opaque_fd_type, 0, dma_buf_type));

   /* Input/transient usage accepts either colour or depth attachment features, but no sampled-only
    * feature set. Unrelated image usages do not acquire an attachment requirement. */
   const uint64_t input_usage = 1u << 4;
   const uint64_t transient_usage = 1u << 5;
   const uint64_t color_attachment_feature = 1u << 12;
   const uint64_t depth_attachment_feature = 1u << 13;
   const uint64_t attachment_features = color_attachment_feature | depth_attachment_feature;
   assert(infinigpu_image_attachment_usage_supported(
      input_usage, color_attachment_feature, input_usage, transient_usage,
      attachment_features));
   assert(infinigpu_image_attachment_usage_supported(
      transient_usage, depth_attachment_feature, input_usage, transient_usage,
      attachment_features));
   assert(!infinigpu_image_attachment_usage_supported(
      input_usage | transient_usage, 1u << 8, input_usage, transient_usage,
      attachment_features));
   assert(infinigpu_image_attachment_usage_supported(
      1u << 7, 0, input_usage, transient_usage, attachment_features));

   /* Indexed draw rebasing intersects in u32 space without wrapping first + count. */
   uint32_t rebased_first = UINT32_MAX;
   uint32_t rebased_count = UINT32_MAX;
   assert(infinigpu_u32_index_span_rebase(100, 20, 100, 20,
                                          &rebased_first, &rebased_count));
   assert(rebased_first == 0 && rebased_count == 20);
   assert(infinigpu_u32_index_span_rebase(UINT32_MAX - 3, 8, UINT32_MAX - 3, 4,
                                          &rebased_first, &rebased_count));
   assert(rebased_first == 0 && rebased_count == 4);
   assert(infinigpu_u32_index_span_rebase(4, 8, 8, 8,
                                          &rebased_first, &rebased_count));
   assert(rebased_first == 0 && rebased_count == 4);
   assert(infinigpu_u32_index_span_rebase(20, UINT32_MAX, 8, 8,
                                          &rebased_first, &rebased_count));
   assert(rebased_first == 0 && rebased_count == 0);
   assert(infinigpu_u32_index_span_rebase(UINT32_MAX, UINT32_MAX, UINT32_MAX, 1,
                                          &rebased_first, &rebased_count));
   assert(rebased_first == 0 && rebased_count == 1);
   assert(!infinigpu_u32_index_span_rebase(0, 1, 0, 1, NULL, &rebased_count));
   assert(!infinigpu_u32_index_span_rebase(0, 1, 0, 1, &rebased_first, NULL));

   /* Strided indirect elements accept an exact end and reject multiply/add overflow. */
   uint64_t indirect_offset = UINT64_MAX;
   assert(infinigpu_buffer_strided_offset(64, 16, 2, 16, 16, &indirect_offset));
   assert(indirect_offset == 48);
   assert(!infinigpu_buffer_strided_offset(63, 16, 2, 16, 16, &indirect_offset));
   assert(!infinigpu_buffer_strided_offset(UINT64_MAX, 8, UINT64_MAX, 2, 16,
                                            &indirect_offset));
   assert(!infinigpu_buffer_strided_offset(UINT64_MAX, UINT64_MAX - 7, 1, 8, 8,
                                            &indirect_offset));
   assert(!infinigpu_buffer_strided_offset(64, 0, 0, 16, 16, NULL));

   /* Vertex attributes combine binding + attribute + index*stride before their final span. */
   uint64_t attribute_offset = UINT64_MAX;
   assert(infinigpu_buffer_strided_relative_offset(64, 16, 4, 2, 16, 12,
                                                   &attribute_offset));
   assert(attribute_offset == 52);
   assert(!infinigpu_buffer_strided_relative_offset(63, 16, 4, 2, 16, 12,
                                                    &attribute_offset));
   assert(!infinigpu_buffer_strided_relative_offset(UINT64_MAX, UINT64_MAX - 1, 2,
                                                    0, 0, 1, &attribute_offset));
   assert(!infinigpu_buffer_strided_relative_offset(UINT64_MAX, 8, 4, UINT64_MAX,
                                                    2, 8, &attribute_offset));
   assert(!infinigpu_buffer_strided_relative_offset(64, 0, 0, 0, 0, 4, NULL));

   /* Deferred image rows combine allocation base, x bytes, image y, row index, and pitch. */
   uint64_t row_offset = UINT64_MAX;
   assert(infinigpu_buffer_2d_row_offset(128, 16, 2, 4, 1, 2, 32, 8,
                                        &row_offset));
   assert(row_offset == 120); /* exact final row: [120, 128) */
   assert(!infinigpu_buffer_2d_row_offset(127, 16, 2, 4, 1, 2, 32, 8,
                                         &row_offset));
   assert(!infinigpu_buffer_2d_row_offset(UINT64_MAX, UINT64_MAX - 3, 2, 4,
                                         0, 0, 0, 1, &row_offset));
   assert(!infinigpu_buffer_2d_row_offset(UINT64_MAX, 0, 0, 0,
                                         UINT64_MAX, 1, 1, 1, &row_offset));
   assert(!infinigpu_buffer_2d_row_offset(UINT64_MAX, 0, 0, 0,
                                         0, UINT64_MAX, 2, 1, &row_offset));
   assert(!infinigpu_buffer_2d_row_offset(128, 16, 2, 4, 1, 2, 32, 8, NULL));

   /* Scratch seed/writeback preflight the final pitched row before either loop starts. */
   assert(infinigpu_buffer_2d_span_fits(128, 16, 0, 0, 0, 4, 32, 16));
   assert(!infinigpu_buffer_2d_span_fits(127, 16, 0, 0, 0, 4, 32, 16));
   assert(infinigpu_buffer_2d_span_fits(64, 0, 0, 0, 0, 4, 16, 16));
   assert(!infinigpu_buffer_2d_span_fits(63, 0, 0, 0, 0, 4, 16, 16));
   assert(!infinigpu_buffer_2d_span_fits(64, 0, 0, 0, 0, 4, 15, 16));
   assert(!infinigpu_buffer_2d_span_fits(UINT64_MAX, 0, 0, 0, UINT64_MAX,
                                        2, 1, 1));

   /* Point-scaled image blits preserve texel-centre mapping without overflowing at u32 limits. */
   uint32_t scaled_coordinate = UINT32_MAX;
   assert(infinigpu_scaled_coordinate(0, 3, 2, &scaled_coordinate));
   assert(scaled_coordinate == 0);
   assert(infinigpu_scaled_coordinate(1, 3, 2, &scaled_coordinate));
   assert(scaled_coordinate == 2);
   assert(infinigpu_scaled_coordinate(UINT32_MAX - 1u, UINT32_MAX, UINT32_MAX,
                                      &scaled_coordinate));
   assert(scaled_coordinate == UINT32_MAX - 1u);
   assert(!infinigpu_scaled_coordinate(2, 3, 2, &scaled_coordinate));
   assert(!infinigpu_scaled_coordinate(0, 0, 2, &scaled_coordinate));
   assert(!infinigpu_scaled_coordinate(0, 3, 0, &scaled_coordinate));
   assert(!infinigpu_scaled_coordinate(0, 3, 2, NULL));

   /* The command-level preflight composes exact plane, bounded rectangle, and buffer-span checks.
    * These cases model a valid first upload followed by a malformed late region: the caller rejects
    * the complete list before recording either one. */
   assert(infinigpu_buffer_image_copy_region_fits(
      1, 1, 0, 0, 1, 16, 16, 0, 0, 0, 4, 2, 1, 32, 0, 4, 1, 1, 0, 0));
   assert(!infinigpu_buffer_image_copy_region_fits(
      1, 2, 0, 0, 1, 16, 16, 0, 0, 0, 4, 2, 1, 32, 0, 4, 1, 1, 0, 0));
   assert(!infinigpu_buffer_image_copy_region_fits(
      1, 1, 1, 0, 1, 16, 16, 0, 0, 0, 4, 2, 1, 32, 0, 4, 1, 1, 0, 0));
   assert(!infinigpu_buffer_image_copy_region_fits(
      1, 1, 0, 0, 1, 16, 16, 14, 0, 0, 4, 2, 1, 32, 0, 4, 1, 1, 0, 0));
   assert(!infinigpu_buffer_image_copy_region_fits(
      1, 1, 0, 0, 1, 16, 16, 0, 0, 0, 4, 2, 1, 31, 0, 4, 1, 1, 0, 0));

   /* 4x2 RGBA8 tightly packed: the final byte is exactly the mapping boundary. */
   assert(infinigpu_buffer_image_range_fits(32, 0, 4, 1, 1, 0, 0, 4, 2, 1));
   assert(infinigpu_buffer_image_range_fits(40, 8, 4, 1, 1, 0, 0, 4, 2, 1));
   assert(!infinigpu_buffer_image_range_fits(39, 8, 4, 1, 1, 0, 0, 4, 2, 1));

   /* Padding between rows and slices counts, but no trailing padding follows the final row. */
   assert(infinigpu_buffer_image_range_fits(48, 0, 4, 1, 1, 8, 0, 4, 2, 1));
   assert(!infinigpu_buffer_image_range_fits(47, 0, 4, 1, 1, 8, 0, 4, 2, 1));
   assert(infinigpu_buffer_image_range_fits(144, 0, 4, 1, 1, 8, 3, 4, 2, 2));
   assert(!infinigpu_buffer_image_range_fits(143, 0, 4, 1, 1, 8, 3, 4, 2, 2));

   /* Invalid Vulkan layouts, unmapped offsets, and hostile overflow values fail closed. */
   assert(!infinigpu_buffer_image_range_fits(64, 0, 4, 1, 1, 3, 0, 4, 1, 1));
   assert(!infinigpu_buffer_image_range_fits(64, 0, 4, 1, 1, 0, 1, 4, 2, 1));
   assert(!infinigpu_buffer_image_range_fits(64, 65, 4, 1, 1, 0, 0, 1, 1, 1));
   assert(!infinigpu_buffer_image_range_fits(UINT64_MAX, UINT64_MAX - 3, UINT64_MAX,
                                             1, 1, UINT32_MAX, UINT32_MAX,
                                             UINT32_MAX, UINT32_MAX, UINT32_MAX));

   /* BC4-style 4x4 blocks, 8 bytes each: 8x8 is four blocks (32 bytes), not 64 pixels. */
   assert(infinigpu_buffer_image_range_fits(32, 0, 8, 4, 4, 0, 0, 8, 8, 1));
   assert(!infinigpu_buffer_image_range_fits(31, 0, 8, 4, 4, 0, 0, 8, 8, 1));

   /* Sampled and colour-target capabilities are distinct despite sharing one format namespace. */
   for (uint32_t tag = INFINIGPU_TEX_FORMAT_RGBA8_UNORM;
        tag <= INFINIGPU_TEX_FORMAT_R32G32B32A32_SINT; tag++) {
      const bool sampled_only = tag == INFINIGPU_TEX_FORMAT_E5B9G9R9_UFLOAT ||
                                tag == INFINIGPU_TEX_FORMAT_R8G8B8A8_SNORM;
      assert(infinigpu_tex_format_is_color_target(tag) == !sampled_only);
   }
   assert(!infinigpu_tex_format_is_color_target(INFINIGPU_TEX_FORMAT_BC4_UNORM));
   assert(!infinigpu_tex_format_is_color_target(INFINIGPU_TEX_FORMAT_BC5_SNORM));
   assert(!infinigpu_tex_format_is_color_target(INFINIGPU_TEX_FORMAT_UNSUPPORTED));

   /* Sampled-texture gather validates block rows, padded storage, mappings, and u32 wire sizes. */
   uint32_t packed_row_bytes = 0;
   size_t texture_bytes = 0;
   assert(infinigpu_texture_layout_fits(48, 0, 4, 1, 1, 4, 3, 16,
                                        &packed_row_bytes, &texture_bytes));
   assert(packed_row_bytes == 16 && texture_bytes == 48);
   assert(infinigpu_texture_layout_fits(64, 16, 8, 4, 4, 8, 8, 24,
                                        &packed_row_bytes, &texture_bytes));
   assert(packed_row_bytes == 16 && texture_bytes == 48);
   assert(!infinigpu_texture_layout_fits(63, 16, 8, 4, 4, 8, 8, 24,
                                         &packed_row_bytes, &texture_bytes));
   assert(!infinigpu_texture_layout_fits(64, 0, 8, 4, 4, 8, 8, 15,
                                         &packed_row_bytes, &texture_bytes));
   assert(!infinigpu_texture_layout_fits(UINT64_MAX, 0, 16, 1, 1, UINT32_MAX,
                                         1, UINT32_MAX, &packed_row_bytes, &texture_bytes));
   assert(!infinigpu_texture_layout_fits(UINT64_MAX, 0, 1, 1, 1, 1, UINT32_MAX,
                                         UINT32_MAX, &packed_row_bytes, &texture_bytes));
   assert(!infinigpu_texture_layout_fits(64, 0, 4, 1, 1, 4, 4, 16,
                                         NULL, &texture_bytes));

   /* Query and creation accept only core linear/optimal tilings and the explicit DRM-modifier path. */
   assert(infinigpu_image_tiling_supported(0, 0, 1, 1000158000));
   assert(infinigpu_image_tiling_supported(1, 0, 1, 1000158000));
   assert(infinigpu_image_tiling_supported(1000158000, 0, 1, 1000158000));
   assert(!infinigpu_image_tiling_supported(2, 0, 1, 1000158000));
   assert(!infinigpu_image_tiling_supported(UINT64_MAX, 0, 1, 1000158000));

   /* Image creation sizing preserves packed/compressed and explicit pitches, then aligns once. */
   uint32_t image_row_pitch = 0;
   uint64_t image_allocation = 0;
   assert(infinigpu_image_layout_fits(4, 3, 1, 1, 4, 1, 1, 0, 256,
                                      UINT64_MAX, &image_row_pitch, &image_allocation));
   assert(image_row_pitch == 16 && image_allocation == 256);
   assert(infinigpu_image_layout_fits(8, 8, 1, 1, 8, 4, 4, 24, 256,
                                      UINT64_MAX, &image_row_pitch, &image_allocation));
   assert(image_row_pitch == 24 && image_allocation == 256);

   /* Reject a narrow/misaligned explicit pitch, u32 pitch truncation, multiplication/alignment overflow,
    * and a valid arithmetic result above the capability query's resource-size ceiling. */
   assert(!infinigpu_image_layout_fits(8, 8, 1, 1, 8, 4, 4, 8, 256,
                                       UINT64_MAX, &image_row_pitch, &image_allocation));
   assert(!infinigpu_image_layout_fits(8, 8, 1, 1, 8, 4, 4, 17, 256,
                                       UINT64_MAX, &image_row_pitch, &image_allocation));
   assert(!infinigpu_image_layout_fits(1, 1, 1, 1, 1, 1, 1,
                                       (uint64_t)UINT32_MAX + 1u, 256, UINT64_MAX,
                                       &image_row_pitch, &image_allocation));
   assert(!infinigpu_image_layout_fits(UINT32_MAX, UINT32_MAX, UINT32_MAX,
                                       UINT32_MAX, UINT32_MAX, 1, 1, 0, 256,
                                       UINT64_MAX, &image_row_pitch, &image_allocation));
   assert(!infinigpu_image_layout_fits(16384, 16384, 1, 1, 16, 1, 1, 0, 256,
                                       (1ull << 31), &image_row_pitch, &image_allocation));
   assert(!infinigpu_image_layout_fits(1, 1, 1, 1, 1, 1, 1, 0, 0,
                                       UINT64_MAX, &image_row_pitch, &image_allocation));
   assert(!infinigpu_image_layout_fits(1, 1, 1, 1, 1, 1, 1, 0, 256,
                                       UINT64_MAX, NULL, &image_allocation));
   return 0;
}
