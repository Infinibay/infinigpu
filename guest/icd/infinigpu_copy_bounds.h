/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * Overflow-safe byte-range validation shared by the Vulkan ICD and its focused unit test.
 */
#ifndef INFINIGPU_COPY_BOUNDS_H
#define INFINIGPU_COPY_BOUNDS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Subtraction form avoids allowing a wrapped offset + size past the mapping boundary. */
static inline bool
infinigpu_buffer_range_fits(uint64_t total_size, uint64_t offset, uint64_t size)
{
   return offset <= total_size && size <= total_size - offset;
}

/* Resolve vkCmdFillBuffer's write before touching the persistent map. Explicit sizes must be nonzero
 * multiples of four; VK_WHOLE_SIZE fills every complete word remaining at an aligned offset. */
static inline bool
infinigpu_fill_buffer_range_fits(uint64_t total_size, uint64_t offset, uint64_t size,
                                 bool whole_size, uint64_t *resolved_size)
{
   if (!resolved_size || (offset & 3u) != 0 || offset >= total_size)
      return false;

   uint64_t write_size = size;
   if (whole_size)
      write_size = (total_size - offset) & ~UINT64_C(3);
   else if (size == 0 || (size & 3u) != 0)
      return false;

   if (!infinigpu_buffer_range_fits(total_size, offset, write_size))
      return false;

   *resolved_size = write_size;
   return true;
}

/* vkCmdUpdateBuffer permits only nonempty, four-byte-aligned updates of at most 65536 bytes. Prove
 * the complete destination span and payload before constructing either pointer. */
static inline bool
infinigpu_update_buffer_range_fits(uint64_t total_size, uint64_t offset, uint64_t size,
                                   bool payload_present)
{
   return payload_present && size > 0 && size <= UINT64_C(65536) &&
          (offset & 3u) == 0 && (size & 3u) == 0 &&
          infinigpu_buffer_range_fits(total_size, offset, size);
}

/* Preflight one vkCmdCopyBuffer2 region before any eager copy. Vulkan requires a nonempty region;
 * both logical-buffer spans and memcpy's size_t byte count must be representable. */
static inline bool
infinigpu_buffer_copy_region_fits(uint64_t src_size, uint64_t dst_size,
                                  uint64_t src_offset, uint64_t dst_offset,
                                  uint64_t size)
{
   return size > 0 && size <= SIZE_MAX &&
          infinigpu_buffer_range_fits(src_size, src_offset, size) &&
          infinigpu_buffer_range_fits(dst_size, dst_offset, size);
}

/* Determine whether allocation-relative source and destination spans are disjoint without forming a
 * wrapping endpoint. This is used across every source/destination region pair when buffers share an
 * allocation, so eager copies cannot overwrite bytes that a later region still needs to read. */
static inline bool
infinigpu_buffer_copy_ranges_disjoint(uint64_t src_base, uint64_t src_offset,
                                      uint64_t src_size, uint64_t dst_base,
                                      uint64_t dst_offset, uint64_t dst_size)
{
   if (src_offset > UINT64_MAX - src_base || dst_offset > UINT64_MAX - dst_base)
      return false;

   const uint64_t src_start = src_base + src_offset;
   const uint64_t dst_start = dst_base + dst_offset;
   if (src_size > UINT64_MAX - src_start || dst_size > UINT64_MAX - dst_start)
      return false;

   return src_start + src_size <= dst_start || dst_start + dst_size <= src_start;
}

/* The image transport stores exactly one complete level-0 layer. A copy subresource must therefore
 * select that layer and the image's complete aspect set; partial depth/stencil aspects cannot be
 * represented by the raw whole-texel row copy. */
static inline bool
infinigpu_image_copy_subresource_supported(uint32_t aspect_mask, uint32_t image_aspects,
                                           uint32_t mip_level, uint32_t base_array_layer,
                                           uint32_t layer_count)
{
   return image_aspects != 0 && aspect_mask == image_aspects && mip_level == 0 &&
          base_array_layer == 0 && layer_count == 1;
}

/* Prove a level-0 2D copy rectangle against the image extent without forming wrapping endpoints.
 * The row runner has no z/layer addressing, so only z=0 and depth=1 are representable. */
static inline bool
infinigpu_image_copy_rectangle_fits(uint32_t image_width, uint32_t image_height,
                                    int32_t offset_x, int32_t offset_y, int32_t offset_z,
                                    uint32_t width, uint32_t height, uint32_t depth)
{
   if (offset_x < 0 || offset_y < 0 || offset_z != 0 || width == 0 || height == 0 || depth != 1)
      return false;

   const uint32_t x = (uint32_t)offset_x;
   const uint32_t y = (uint32_t)offset_y;
   return x <= image_width && width <= image_width - x &&
          y <= image_height && height <= image_height - y;
}

/* A blit names each rectangle with two signed corners. The row-copy runner represents only a
 * forward, nonempty 2D box in level 0, so reject mirroring and the unrepresentable z span before
 * deriving unsigned extents. Once the first corner is known nonnegative and the second is ordered,
 * the signed subtraction cannot overflow. */
static inline bool
infinigpu_image_blit_rectangle_fits(uint32_t image_width, uint32_t image_height,
                                    int32_t x0, int32_t y0, int32_t z0,
                                    int32_t x1, int32_t y1, int32_t z1)
{
   if (x0 < 0 || y0 < 0 || x1 <= x0 || y1 <= y0 || z0 != 0 || z1 != 1)
      return false;

   return infinigpu_image_copy_rectangle_fits(
      image_width, image_height, x0, y0, 0,
      (uint32_t)(x1 - x0), (uint32_t)(y1 - y0), 1);
}

/* The guest backing stores resolved pixels for a multisampled render target. A resolve is therefore
 * representable only from one of the advertised multisample counts into an ordinary 1x image. Keep
 * this Vulkan-header-free: VkSampleCountFlagBits use their numeric sample counts as bit values. */
static inline bool
infinigpu_image_resolve_sample_roles_supported(uint32_t src_samples, uint32_t dst_samples)
{
   return (src_samples == 2u || src_samples == 4u) && dst_samples == 1u;
}

/* Validate an indirect-draw batch as one atomic buffer read before recording any draw. Vulkan requires
 * four-byte-aligned offsets/strides and a stride at least as large as the command when there is more
 * than one draw. The explicit max_count also enforces the driver's advertised maxDrawIndirectCount. */
static inline bool
infinigpu_indirect_draw_span_fits(uint64_t total_size, uint64_t offset,
                                  uint32_t draw_count, uint32_t stride,
                                  uint64_t command_size, uint32_t max_count)
{
   if (command_size == 0 || draw_count > max_count || (offset & 3u) != 0 ||
       (stride & 3u) != 0 || (draw_count > 1 && (uint64_t)stride < command_size))
      return false;

   uint64_t span = 0;
   if (draw_count > 0) {
      const uint64_t gaps = draw_count - 1u;
      if (gaps != 0 && stride > (UINT64_MAX - command_size) / gaps)
         return false;
      span = gaps * stride + command_size;
   }

   return infinigpu_buffer_range_fits(total_size, offset, span);
}

/* Resolve a Vulkan memory-map range against both the logical allocation and the actual persistent
 * mapping. Vulkan requires a non-empty range and an offset strictly inside the allocation;
 * whole_size resolves to the allocation end, not any allocator padding in the mapped BO. */
static inline bool
infinigpu_memory_map_range_fits(uint64_t allocation_size, uint64_t mapping_size,
                                uint64_t offset, uint64_t size, bool whole_size,
                                uint64_t *resolved_size)
{
   if (!resolved_size || offset >= allocation_size)
      return false;

   const uint64_t requested_size = whole_size ? allocation_size - offset : size;
   if (requested_size == 0 ||
       !infinigpu_buffer_range_fits(allocation_size, offset, requested_size) ||
       !infinigpu_buffer_range_fits(mapping_size, offset, requested_size))
      return false;

   *resolved_size = requested_size;
   return true;
}

/* Buffers may be suballocated, but a bind must cover the aligned memory-requirements size. Validate
 * alignment, rounding, dedicated-allocation ownership, and allocation bounds before pointer math. */
static inline bool
infinigpu_buffer_memory_bind_fits(uint64_t allocation_size, uint64_t buffer_size,
                                  uint64_t alignment, uint64_t offset,
                                  bool dedicated_compatible)
{
   if (!dedicated_compatible || alignment == 0 || offset % alignment != 0 ||
       buffer_size > UINT64_MAX - (alignment - 1u))
      return false;

   const uint64_t required_size =
      (buffer_size + alignment - 1u) / alignment * alignment;
   return infinigpu_buffer_range_fits(allocation_size, offset, required_size);
}

/* Images currently require a dedicated BO because host writeback addresses the BO base. Validate the
 * offset-zero invariant and allocation bounds before changing an image's backing pointer. */
static inline bool
infinigpu_image_memory_bind_fits(uint64_t allocation_size, uint64_t image_size,
                                 uint64_t alignment, uint64_t offset,
                                 bool dedicated_to_image)
{
   return dedicated_to_image && alignment != 0 && offset == 0 &&
          offset % alignment == 0 &&
          infinigpu_buffer_range_fits(allocation_size, offset, image_size);
}

/* Validate the byte span touched by one descriptor update-template entry before deriving any
 * pData pointer. The payload length is not part of Vulkan's API, but every byte offset used by the
 * entry must still be representable in size_t: offset + (count - 1) * stride + element_size. */
static inline bool
infinigpu_descriptor_template_entry_fits(size_t offset, size_t stride,
                                          uint32_t count, size_t element_size)
{
   if (count == 0)
      return true;
   if (element_size == 0 || offset > SIZE_MAX - (element_size - 1u))
      return false;

   const size_t remaining = SIZE_MAX - offset - (element_size - 1u);
   return stride == 0 || (size_t)(count - 1u) <= remaining / stride;
}

/* Build and validate vkCmdBindDescriptorSets' counted-array contract before changing command-buffer
 * state. Each layout's dynamic descriptor count is accumulated with overflow protection; the final
 * count must match exactly, and every non-empty counted array must be present. */
static inline bool
infinigpu_descriptor_bind_dynamic_count_add(uint32_t *required_count, uint32_t layout_count)
{
   if (!required_count || layout_count > UINT32_MAX - *required_count)
      return false;

   *required_count += layout_count;
   return true;
}

static inline bool
infinigpu_descriptor_bind_arrays_valid(uint32_t descriptor_set_count,
                                       bool descriptor_sets_present,
                                       uint32_t required_dynamic_count,
                                       uint32_t dynamic_offset_count,
                                       bool dynamic_offsets_present)
{
   return (descriptor_set_count == 0 || descriptor_sets_present) &&
          dynamic_offset_count == required_dynamic_count &&
          (required_dynamic_count == 0 || dynamic_offsets_present);
}

/* Validate vkCmdPushConstants' byte payload before touching the captured block. The subtraction form
 * avoids offset + size overflow, and an empty update does not require a payload pointer. */
static inline bool
infinigpu_push_constant_update_fits(uint32_t capacity, uint32_t offset, uint32_t size,
                                    bool values_present, uint32_t *end)
{
   if (!end || offset > capacity || size > capacity - offset || (size > 0 && !values_present))
      return false;

   *end = offset + size;
   return true;
}

/* Validate a Vulkan counted payload before any element dereference or command-buffer mutation. Empty
 * arrays do not require storage; every non-empty array must have a payload pointer. */
static inline bool
infinigpu_counted_payload_valid(uint32_t count, bool payload_present)
{
   return count == 0 || payload_present;
}

/* ClearAttachments can encode only color attachment zero and the one backed array layer. Validate
 * each attachment/rectangle pair before command-segment mutation; rectangle clipping is deliberately
 * separate because a fully scissored supported clear is a valid no-op. */
static inline bool
infinigpu_clear_attachment_pair_supported(uint32_t aspect_mask, uint32_t color_attachment,
                                          uint32_t base_array_layer, uint32_t layer_count,
                                          uint32_t color_aspect_bit)
{
   return aspect_mask == color_aspect_bit && color_attachment == 0 &&
          base_array_layer == 0 && layer_count == 1;
}

/* Dynamic rendering has one active pass bracket per command buffer. Segment state cannot represent an
 * empty active pass, so callers track the bracket explicitly and validate it before pass mutation. */
static inline bool
infinigpu_rendering_lifecycle_transition_allowed(bool active, bool begin)
{
   return begin != active;
}

/* Ending dynamic rendering must not split an active transform-feedback capture across passes. Callers
 * check this before clearing rendering_active or closing/stamping any segment. */
static inline bool
infinigpu_rendering_end_allowed(bool rendering_active, bool xfb_active)
{
   return rendering_active && !xfb_active;
}

/* Transform-feedback capture consumes draws from the active dynamic-rendering pass. Begin therefore
 * requires rendering to be open and capture to be closed, before callers stage any counter slots. */
static inline bool
infinigpu_xfb_begin_allowed(bool rendering_active, bool xfb_active)
{
   return rendering_active && !xfb_active;
}

/* Transform feedback has one capture bracket per command buffer. Begin is valid only while inactive,
 * and End only while active; callers check this before staging counter slots so malformed lifecycle
 * transitions cannot alter the already captured state. */
static inline bool
infinigpu_xfb_lifecycle_transition_allowed(bool active, bool begin)
{
   return begin != active;
}

/* A command buffer is complete only after every recording-scoped lifecycle bracket has closed. */
static inline bool
infinigpu_command_buffer_finalization_allowed(bool rendering_active, bool xfb_active,
                                               bool query_active)
{
   return !rendering_active && !xfb_active && !query_active;
}

/* Validate a counted range against a fixed-capacity capture array without evaluating a wrapping
 * first + count sum. An empty range may begin exactly at the end of the array. */
static inline bool
infinigpu_counted_range_fits(uint32_t capacity, uint32_t first, uint32_t count)
{
   return first <= capacity && count <= capacity - first;
}

/* Resolve both query-pool allocations before creating the object. Vulkan forbids zero queryCount;
 * proving each multiplication in size_t keeps malformed declarations from wrapping into undersized
 * result or availability arrays. */
static inline bool
infinigpu_query_pool_allocation_sizes(uint32_t query_count, uint32_t words,
                                      size_t *values_size, size_t *availability_size)
{
   if (!values_size || !availability_size || query_count == 0 || words == 0 ||
       (size_t)words > SIZE_MAX / sizeof(uint64_t) ||
       (size_t)query_count > SIZE_MAX / ((size_t)words * sizeof(uint64_t)) ||
       (size_t)query_count > SIZE_MAX / sizeof(bool))
      return false;

   *values_size = (size_t)query_count * words * sizeof(uint64_t);
   *availability_size = (size_t)query_count * sizeof(bool);
   return true;
}

/* Validate an entire query-result copy before touching either the pool or destination. The final result
 * ends at offset + (count - 1) * stride + result_size; subtraction and division avoid wrapped products
 * and sums. Multiple results must not overlap, while an empty copy may point at the buffer end. */
static inline bool
infinigpu_query_result_span_fits(uint32_t pool_count, uint32_t first_query,
                                 uint32_t query_count, uint64_t total_size,
                                 uint64_t offset, uint64_t stride, uint64_t result_size)
{
   if (!infinigpu_counted_range_fits(pool_count, first_query, query_count) ||
       result_size == 0 || (query_count > 1 && stride < result_size))
      return false;

   uint64_t span = 0;
   if (query_count > 0) {
      const uint64_t gaps = query_count - 1u;
      if (gaps != 0 && stride > (UINT64_MAX - result_size) / gaps)
         return false;
      span = gaps * stride + result_size;
   }

   return infinigpu_buffer_range_fits(total_size, offset, span);
}

/* A draw contributes its assembled primitive count once per instance. In particular, Vulkan draws
 * with instanceCount == 0 execute no instances and therefore contribute zero, not one. */
static inline uint64_t
infinigpu_query_instanced_primitives(uint64_t primitives, uint32_t instances)
{
   return primitives * instances;
}

/* Vulkan leaves an unavailable query's counter bytes untouched unless PARTIAL was requested. The
 * availability word, when present, is independent and is always written by the caller. */
static inline bool
infinigpu_query_result_values_writable(bool available, bool partial)
{
   return available || partial;
}

/* Resolve one buffer descriptor against the logical VkBuffer and the allocation/mapping it was bound
 * into. VK_WHOLE_SIZE reaches the logical buffer end; explicit zero/overflowing ranges fail closed.
 * Keeping the memory offset separate avoids constructing any pointer until both backing bounds pass. */
static inline bool
infinigpu_descriptor_buffer_range_fits(uint64_t buffer_size, uint64_t allocation_size,
                                       uint64_t mapping_size, uint64_t memory_offset,
                                       uint64_t descriptor_offset, uint64_t descriptor_range,
                                       bool whole_size, uint64_t *available,
                                       uint64_t *resolved_range)
{
   if (!available || !resolved_range || descriptor_offset >= buffer_size ||
       memory_offset > allocation_size || memory_offset > mapping_size)
      return false;

   const uint64_t remaining = buffer_size - descriptor_offset;
   const uint64_t requested = whole_size ? remaining : descriptor_range;
   if (requested == 0 || requested > remaining ||
       !infinigpu_buffer_range_fits(allocation_size - memory_offset,
                                    descriptor_offset, requested) ||
       !infinigpu_buffer_range_fits(mapping_size - memory_offset,
                                    descriptor_offset, requested))
      return false;

   *available = remaining;
   *resolved_range = requested;
   return true;
}

/* Deactivate one captured buffer descriptor before resolving a replacement. This is deliberately
 * shared with the focused native test: an invalid rewrite must not leave stale UBO/SSBO bytes live. */
static inline void
infinigpu_descriptor_capture_clear(const uint8_t **base, uint32_t *available,
                                    uint32_t *range, bool *dynamic)
{
   if (base)
      *base = NULL;
   if (available)
      *available = 0;
   if (range)
      *range = 0;
   if (dynamic)
      *dynamic = false;
}

/* Copy an already-resolved buffer capture by value. Taking every source field before writing any
 * destination field makes exact self-copies safe and preserves the original range validation. */
static inline void
infinigpu_descriptor_capture_copy(const uint8_t **dst_base, uint32_t *dst_available,
                                  uint32_t *dst_range, bool *dst_dynamic,
                                  const uint8_t *src_base, uint32_t src_available,
                                  uint32_t src_range, bool src_dynamic)
{
   if (dst_base)
      *dst_base = src_base;
   if (dst_available)
      *dst_available = src_base ? src_available : 0;
   if (dst_range)
      *dst_range = src_base ? src_range : 0;
   if (dst_dynamic)
      *dst_dynamic = src_base && src_dynamic;
}

/* Rewrite one selected half of the wire's paired image/sampler capture. A selected NULL replacement
 * deliberately clears stale state; an unselected half belongs to a separate descriptor binding and
 * must survive unchanged. Returning the value avoids unsafe pointer-to-pointer type punning. */
static inline void *
infinigpu_descriptor_image_capture_rewrite(void *current, void *replacement, bool replace)
{
   return replace ? replacement : current;
}

/* Immutable sampler state is supplied by the descriptor-set layout and overrides the sampler handle in
 * every write/copy payload. A mutable binding retains the payload value, including NULL to clear stale
 * state. Kept header-free so focused tests can pin the precedence rule without constructing Vulkan
 * runtime objects. */
static inline void *
infinigpu_descriptor_sampler_capture_rewrite(void *payload_sampler, void *immutable_sampler)
{
   return immutable_sampler ? immutable_sampler : payload_sampler;
}

/* Apply a dynamic offset and wire cap to an already validated descriptor. Explicit ranges must still
 * fit in full after rebasing; truncating one would silently expose a different descriptor to the host.
 * A zero range is the internal VK_WHOLE_SIZE sentinel and resolves from the effective offset. */
static inline bool
infinigpu_descriptor_slice_fits(uint32_t available, uint32_t range,
                                uint32_t dynamic_offset, uint32_t max_size,
                                uint32_t *resolved_size)
{
   if (!resolved_size || dynamic_offset >= available)
      return false;

   const uint32_t remaining = available - dynamic_offset;
   const uint32_t requested = range == 0 ? remaining : range;
   if (requested == 0 || requested > remaining || requested > max_size)
      return false;

   *resolved_size = requested;
   return true;
}

/* Prove that base + relative + size fits and return the span that must be forwarded from base. */
static inline bool
infinigpu_buffer_relative_range_fits(uint64_t total_size, uint64_t base,
                                     uint64_t relative, uint64_t size,
                                     uint64_t *forwarded_size)
{
   if (!forwarded_size || !infinigpu_buffer_range_fits(total_size, base, relative))
      return false;

   const uint64_t relative_offset = base + relative;
   if (!infinigpu_buffer_range_fits(total_size, relative_offset, size))
      return false;

   *forwarded_size = relative + size;
   return true;
}

/* The XFB registration ioctl carries a u32 BO offset and size. Prove that both source offsets,
 * their combined registration offset, and the forwarded size survive that representation. */
static inline bool
infinigpu_buffer_u32_wire_range_fits(uint64_t memory_offset, uint64_t buffer_offset,
                                     uint64_t size)
{
   return memory_offset <= UINT32_MAX && buffer_offset <= UINT32_MAX &&
          size <= UINT32_MAX && buffer_offset <= UINT32_MAX - memory_offset;
}

/* Append one 4-byte-aligned attribute to a u32 wire stride without wrapping either the alignment
 * or the accumulated stride. Return the attribute's pre-append offset for the wire layout. */
static inline bool
infinigpu_u32_aligned_stride_append(uint32_t stride, uint32_t attribute_size,
                                    uint32_t *attribute_offset, uint32_t *next_stride)
{
   if (!attribute_offset || !next_stride || attribute_size > UINT32_MAX - 3u)
      return false;

   const uint32_t aligned_size = (attribute_size + 3u) & ~3u;
   if (aligned_size > UINT32_MAX - stride)
      return false;

   *attribute_offset = stride;
   *next_stride = stride + aligned_size;
   return true;
}

/* Packed stream lengths are encoded as u32. Check multiplication against both the local allocator's
 * size_t and the wire representation before forming the product or casting it. */
static inline bool
infinigpu_u32_wire_product_fits(uint64_t count, uint64_t stride, size_t *product)
{
   if (!product || (stride != 0 && (count > SIZE_MAX / stride || count > UINT32_MAX / stride)))
      return false;

   *product = (size_t)(count * stride);
   return true;
}

/* Validate one sampled texture's physical row layout, mapped source span, allocation size, and u32
 * wire length together. The protocol forwards every physical row in full, including final-row
 * padding, so `storage_bytes` is `row_pitch * ceil(height / block_height)`. */
static inline bool
infinigpu_texture_layout_fits(uint64_t total_size, uint64_t memory_offset,
                              uint64_t bytes_per_block, uint32_t block_width,
                              uint32_t block_height, uint32_t width, uint32_t height,
                              uint32_t row_pitch, uint32_t *packed_row_bytes,
                              size_t *storage_bytes)
{
   if (!packed_row_bytes || !storage_bytes || bytes_per_block == 0 ||
       block_width == 0 || block_height == 0 || width == 0 || height == 0)
      return false;

   const uint64_t blocks_per_row = ((uint64_t)width + block_width - 1u) / block_width;
   const uint64_t block_rows = ((uint64_t)height + block_height - 1u) / block_height;
   if (blocks_per_row > UINT32_MAX / bytes_per_block)
      return false;

   const uint32_t packed = (uint32_t)(blocks_per_row * bytes_per_block);
   if (row_pitch < packed || row_pitch % bytes_per_block != 0 ||
       !infinigpu_u32_wire_product_fits(block_rows, row_pitch, storage_bytes) ||
       !infinigpu_buffer_range_fits(total_size, memory_offset, *storage_bytes))
      return false;

   *packed_row_bytes = packed;
   return true;
}

/* Size one packed single-plane image without truncating its u32 row-pitch representation or wrapping
 * its u64 allocation. An explicit modifier pitch may add row padding, but may not be narrower than the
 * packed format row. The returned allocation includes the required power-of-two alignment. */
static inline bool
infinigpu_image_layout_fits(uint32_t width, uint32_t height, uint32_t depth,
                            uint32_t array_layers, uint64_t bytes_per_block,
                            uint32_t block_width, uint32_t block_height,
                            uint64_t explicit_row_pitch, uint64_t alignment,
                            uint64_t max_resource_size, uint32_t *row_pitch,
                            uint64_t *allocation_size)
{
   if (!row_pitch || !allocation_size || width == 0 || height == 0 || depth == 0 ||
       array_layers == 0 || bytes_per_block == 0 || block_width == 0 || block_height == 0 ||
       alignment == 0 || (alignment & (alignment - 1u)) != 0)
      return false;

   const uint64_t blocks_per_row = ((uint64_t)width + block_width - 1u) / block_width;
   const uint64_t block_rows = ((uint64_t)height + block_height - 1u) / block_height;
   if (blocks_per_row > UINT32_MAX / bytes_per_block)
      return false;

   const uint64_t packed_row_pitch = blocks_per_row * bytes_per_block;
   const uint64_t selected_row_pitch = explicit_row_pitch ? explicit_row_pitch : packed_row_pitch;
   if (selected_row_pitch < packed_row_pitch || selected_row_pitch > UINT32_MAX ||
       selected_row_pitch % bytes_per_block != 0 ||
       block_rows > UINT64_MAX / selected_row_pitch)
      return false;

   uint64_t size = selected_row_pitch * block_rows;
   if (depth > UINT64_MAX / size)
      return false;
   size *= depth;
   if (array_layers > UINT64_MAX / size)
      return false;
   size *= array_layers;
   if (size > UINT64_MAX - (alignment - 1u))
      return false;
   size = (size + alignment - 1u) & ~(alignment - 1u);
   if (size > max_resource_size)
      return false;

   *row_pitch = (uint32_t)selected_row_pitch;
   *allocation_size = size;
   return true;
}

/* Only the two core tilings and the explicitly described DRM-modifier path are representable. Keep
 * this Vulkan-header-free predicate shared by capability queries and direct creation so an unknown or
 * extension tiling cannot accidentally inherit optimal-format features and bypass the query contract. */
static inline bool
infinigpu_image_tiling_supported(uint64_t tiling, uint64_t optimal_tiling,
                                 uint64_t linear_tiling, uint64_t modifier_tiling)
{
   return tiling == optimal_tiling || tiling == linear_tiling || tiling == modifier_tiling;
}

/* A DRM-modifier capability query must name the modifier being queried. This driver advertises one
 * modifier only, so accepting an absent metadata struct would make a generic query look supported. */
static inline bool
infinigpu_drm_modifier_query_supported(bool has_info, uint64_t modifier,
                                       uint64_t linear_modifier)
{
   return has_info && modifier == linear_modifier;
}

/* VkImageCreateInfo with DRM modifier tiling must choose exactly one coherent metadata form. The list
 * form has one candidate because the driver can choose only LINEAR; the explicit form describes one
 * LINEAR plane at allocation offset zero. Row-pitch/size validity is checked separately by the image
 * layout helper. Pointer presence is passed as a bool to keep this predicate Vulkan-header-free. */
static inline bool
infinigpu_drm_modifier_create_info_supported(
   bool has_list, uint32_t list_count, const uint64_t *modifiers,
   bool has_explicit, uint64_t explicit_modifier, uint32_t plane_count,
   bool has_plane_layouts, uint64_t plane_offset, uint64_t linear_modifier)
{
   if (has_list == has_explicit)
      return false;

   if (has_list)
      return list_count == 1 && modifiers && modifiers[0] == linear_modifier;

   return explicit_modifier == linear_modifier && plane_count == 1 &&
          has_plane_layouts && plane_offset == 0;
}

/* Sparse images require page-granular binding/residency and ALIAS promises storage sharing that the
 * driver's dedicated, single-BO image model cannot represent. Keep this mask check Vulkan-header-free
 * so the focused native test can pin the fail-closed rule used by query and creation paths. */
static inline bool
infinigpu_image_create_flags_supported(uint64_t flags, uint64_t unsupported_flags)
{
   return (flags & unsupported_flags) == 0;
}

/* Mutable-format images are safely representable only when an explicit format list constrains every
 * permitted view to the backing image's exact format. An absent/empty list leaves the compatible-format
 * set unconstrained, while any different entry promises reinterpretation the image-view wire cannot carry.
 * A format list on an ordinary non-mutable image has no useful transport semantics, so reject it too. */
static inline bool
infinigpu_mutable_image_formats_supported(bool mutable_format, bool has_format_list,
                                          uint32_t view_format_count, bool has_view_formats,
                                          bool all_view_formats_exact)
{
   if (!mutable_format)
      return !has_format_list;

   return has_format_list && view_format_count != 0 && has_view_formats &&
          all_view_formats_exact;
}

/* Buffer memory requirements round size up to the driver's fixed power-of-two alignment. Reject an
 * empty or unroundable range before align64 can wrap, and accept only exclusive sharing: this device
 * exposes one queue family, while Vulkan concurrent sharing requires at least two distinct families. */
static inline bool
infinigpu_buffer_create_shape_supported(uint64_t size, uint64_t usage, uint64_t alignment,
                                        uint64_t sharing_mode, uint64_t exclusive_mode)
{
   return size != 0 && usage != 0 && alignment != 0 &&
          (alignment & (alignment - 1u)) == 0 &&
          size <= UINT64_MAX - (alignment - 1u) &&
          sharing_mode == exclusive_mode;
}

/* External buffer property queries must describe only shapes direct creation can represent. Keep the
 * rejection masks shared so adding a create-time refusal cannot leave stale import/export capability. */
static inline bool
infinigpu_buffer_create_mode_supported(uint64_t flags, uint64_t usage,
                                       uint64_t unsupported_flags,
                                       uint64_t unsupported_usage)
{
   return (flags & unsupported_flags) == 0 && (usage & unsupported_usage) == 0;
}

/* External image memory uses the same PRIME-backed allocation path as buffers. The allocation contract
 * accepts exactly one declared fd representation at a time; a combined or unknown mask cannot be
 * satisfied by VkExportMemoryAllocateInfo and must not survive an image query or direct creation. */
static inline bool
infinigpu_external_memory_handle_types_supported(uint64_t handle_types,
                                                 uint64_t dma_buf_type,
                                                 uint64_t opaque_fd_type)
{
   return handle_types == dma_buf_type || handle_types == opaque_fd_type;
}

/* An image and its allocation must describe the same external-memory contract. Ordinary images bind
 * ordinary allocations (all zero); an external image binds memory imported and/or made exportable with
 * its one declared handle type. Exact equality also rejects silently attaching external memory to an
 * ordinary image or satisfying an external image with an unrelated ordinary/differently typed BO. */
static inline bool
infinigpu_resource_memory_external_types_compatible(uint64_t image_handle_types,
                                                 uint64_t allocation_export_types,
                                                 uint64_t allocation_import_type)
{
   return image_handle_types == (allocation_export_types | allocation_import_type);
}

/* The image-view wire names one 2D level-0 plane and has no dimension or subresource fields. Keep the
 * shape predicate independent of Vulkan headers so the focused bounds test can pin fail-closed ranges. */
static inline bool
infinigpu_image_view_shape_supported(bool is_2d, uint32_t base_mip_level,
                                     uint32_t level_count, uint32_t base_array_layer,
                                     uint32_t layer_count)
{
   return is_2d && base_mip_level == 0 && level_count == 1 &&
          base_array_layer == 0 && layer_count == 1;
}

/* The backing stores one complete level-0/layer-0 plane. A layout for any other subresource would
 * falsely alias the base plane, so void Vulkan query entrypoints must leave a zero layout instead. */
static inline bool
infinigpu_image_subresource_supported(uint32_t format_aspects, uint32_t requested_aspect,
                                      uint32_t mip_level, uint32_t array_layer)
{
   return format_aspects != 0 && requested_aspect == format_aspects &&
          mip_level == 0 && array_layer == 0;
}

/* Check a table of (image usage bit, required format feature bit) pairs. Keeping the mechanism free of
 * Vulkan headers lets the focused native test pin the all-requested-bits rule used by both image-format
 * queries and direct image creation. Unmapped usage bits impose no format-feature requirement here. */
static inline bool
infinigpu_image_usage_feature_pairs_supported(uint64_t usage, uint64_t features,
                                              const uint64_t (*pairs)[2], size_t pair_count)
{
   if (pair_count != 0 && !pairs)
      return false;

   for (size_t i = 0; i < pair_count; i++) {
      if ((usage & pairs[i][0]) && !(features & pairs[i][1]))
         return false;
   }
   return true;
}

/* Reject usage semantics outside the driver's explicit implementation set. This catches extension and
 * future bits before they can bypass the per-format checks merely because they have no table entry. */
static inline bool
infinigpu_image_usage_mask_supported(uint64_t usage, uint64_t supported_usage)
{
   return (usage & ~supported_usage) == 0;
}

/* Input and transient attachments may be either colour or depth/stencil attachments, so their Vulkan
 * rule cannot be represented by the one-usage-to-one-feature table above. If either usage is requested,
 * require at least one attachment format feature; ordinary non-attachment usage remains unaffected. */
static inline bool
infinigpu_image_attachment_usage_supported(uint64_t usage, uint64_t features,
                                            uint64_t input_attachment_usage,
                                            uint64_t transient_attachment_usage,
                                            uint64_t attachment_features)
{
   const uint64_t attachment_usages = input_attachment_usage | transient_attachment_usage;
   return !(usage & attachment_usages) || (features & attachment_features) != 0;
}

/* The texture/render-target wire carries only the underlying image format and no aspect selection.
 * A successful view must therefore describe that exact format and all of its aspects; otherwise the
 * host would silently interpret the bytes differently from the view promised to the application. */
static inline bool
infinigpu_image_view_semantics_supported(uint32_t image_format, uint32_t view_format,
                                         uint32_t format_aspects, uint32_t view_aspects)
{
   return image_format == view_format && format_aspects != 0 &&
          view_aspects == format_aspects;
}

/* Resolve VkImageStencilUsageCreateInfo into the usage semantics the backing must support. A separate
 * stencil declaration is meaningful only for a stencil-bearing format; combining both aspect usages
 * ensures unknown bits and feature requirements cannot hide in pNext and bypass the ordinary checks. */
static inline bool
infinigpu_image_usage_with_stencil(uint64_t usage, bool has_stencil_usage,
                                   uint64_t stencil_usage, bool format_has_stencil,
                                   uint64_t *combined_usage)
{
   if (!combined_usage || (has_stencil_usage && !format_has_stencil))
      return false;

   *combined_usage = usage | (has_stencil_usage ? stencil_usage : 0);
   return true;
}

/* Sum payload components only when the result fits both the local allocator and the u32 wire size. */
static inline bool
infinigpu_u32_wire_sum_fits(const uint64_t *parts, size_t part_count, size_t *sum)
{
   if (!parts || !sum)
      return false;

   uint64_t total = 0;
   for (size_t i = 0; i < part_count; i++) {
      if (parts[i] > UINT32_MAX - total)
         return false;
      total += parts[i];
   }
   if (total > SIZE_MAX)
      return false;

   *sum = (size_t)total;
   return true;
}

/* Return the 4-byte-aligned end of an append without wrapping either addition or alignment. */
static inline bool
infinigpu_size_aligned_append(size_t offset, size_t size, size_t *end)
{
   if (!end || size > SIZE_MAX - offset)
      return false;

   const size_t unaligned = offset + size;
   if (unaligned > SIZE_MAX - 3u)
      return false;

   *end = (unaligned + 3u) & ~(size_t)3u;
   return true;
}

/* Size a tightly packed framebuffer without wrapping either row-sized CPU operations or the u64
 * scratch-allocation/KMD byte count. Zero geometry has a well-defined zero-byte result. */
static inline bool
infinigpu_framebuffer_size_fits(uint64_t width, uint64_t height, uint64_t bytes_per_pixel,
                                size_t *row_bytes, uint64_t *framebuffer_bytes)
{
   if (!row_bytes || !framebuffer_bytes || bytes_per_pixel == 0 ||
       width > SIZE_MAX / bytes_per_pixel || width > UINT64_MAX / bytes_per_pixel)
      return false;

   const uint64_t row = width * bytes_per_pixel;
   if (row != 0 && height > UINT64_MAX / row)
      return false;

   *row_bytes = (size_t)row;
   *framebuffer_bytes = height * row;
   return true;
}

/* Geometrically grow a reusable allocation, using the exact need once doubling would overflow. */
static inline bool
infinigpu_size_growth_capacity(size_t current, size_t initial, size_t need, size_t *capacity)
{
   if (!capacity || initial == 0)
      return false;

   size_t wanted = current ? current : initial;
   while (wanted < need) {
      if (wanted > SIZE_MAX / 2u) {
         wanted = need;
         break;
      }
      wanted *= 2u;
   }

   *capacity = wanted;
   return true;
}

/* Intersect an indexed draw with a forwarded element span and express the result relative to that
 * span. Every operation uses ordered subtraction, so hostile first/count values cannot wrap. */
static inline bool
infinigpu_u32_index_span_rebase(uint32_t first, uint32_t count,
                                uint32_t span_first, uint32_t span_count,
                                uint32_t *rebased_first, uint32_t *rebased_count)
{
   if (!rebased_first || !rebased_count)
      return false;

   uint32_t skipped = 0;
   if (first < span_first) {
      const uint32_t prefix = span_first - first;
      skipped = prefix < count ? prefix : count;
   }

   const uint32_t remaining = count - skipped;
   const uint64_t adjusted_first = (uint64_t)first + skipped;
   if (adjusted_first < span_first || adjusted_first - span_first >= span_count) {
      *rebased_first = 0;
      *rebased_count = 0;
      return true;
   }

   const uint32_t relative = (uint32_t)(adjusted_first - span_first);
   const uint32_t available = span_count - relative;
   *rebased_first = relative;
   *rebased_count = remaining < available ? remaining : available;
   return true;
}

/* Resolve base + index * stride only when the complete element remains inside the buffer. */
static inline bool
infinigpu_buffer_strided_offset(uint64_t total_size, uint64_t base, uint64_t index,
                                uint64_t stride, uint64_t element_size,
                                uint64_t *element_offset)
{
   if (!element_offset || !infinigpu_buffer_range_fits(total_size, base, element_size))
      return false;

   const uint64_t available = total_size - base - element_size;
   if (stride != 0 && index > available / stride)
      return false;

   *element_offset = base + index * stride;
   return infinigpu_buffer_range_fits(total_size, *element_offset, element_size);
}

/* Resolve base + relative + index * stride for vertex-style attributes without ever forming an
 * unchecked intermediate sum. The returned offset is safe for pointer arithmetic within the mapping. */
static inline bool
infinigpu_buffer_strided_relative_offset(uint64_t total_size, uint64_t base,
                                         uint64_t relative, uint64_t index,
                                         uint64_t stride, uint64_t element_size,
                                         uint64_t *element_offset)
{
   if (!element_offset || !infinigpu_buffer_range_fits(total_size, base, relative))
      return false;

   return infinigpu_buffer_strided_offset(total_size, base + relative, index, stride,
                                          element_size, element_offset);
}

/* Resolve one row of a 2D mapped-memory walk. Horizontal and vertical products are checked before
 * addition, and the complete row must fit before its offset can be used for pointer arithmetic. */
static inline bool
infinigpu_buffer_2d_row_offset(uint64_t total_size, uint64_t base,
                               uint64_t x, uint64_t bytes_per_x,
                               uint64_t y, uint64_t row, uint64_t row_pitch,
                               uint64_t row_bytes, uint64_t *row_offset)
{
   if (!row_offset || base > total_size ||
       (bytes_per_x != 0 && x > (total_size - base) / bytes_per_x) ||
       row > UINT64_MAX - y)
      return false;

   const uint64_t horizontal = x * bytes_per_x;
   return infinigpu_buffer_strided_relative_offset(total_size, base, horizontal,
                                                    y + row, row_pitch, row_bytes,
                                                    row_offset);
}

/* Prove a complete 2D row walk fits before its first copy. Since row offsets are monotonic for an
 * unsigned pitch, validating the final row also covers every preceding row; callers can then use the
 * row resolver above to construct each pointer without unchecked arithmetic. */
static inline bool
infinigpu_buffer_2d_span_fits(uint64_t total_size, uint64_t base,
                              uint64_t x, uint64_t bytes_per_x,
                              uint64_t y, uint64_t row_count, uint64_t row_pitch,
                              uint64_t row_bytes)
{
   if (row_count == 0)
      return infinigpu_buffer_2d_row_offset(total_size, base, x, bytes_per_x,
                                            y, 0, row_pitch, 0, &base);
   if (row_pitch < row_bytes)
      return false;

   uint64_t final_row_offset = 0;
   return infinigpu_buffer_2d_row_offset(total_size, base, x, bytes_per_x,
                                         y, row_count - 1u, row_pitch, row_bytes,
                                         &final_row_offset);
}

/* Map a destination texel centre into a source extent using point sampling. This algebraic form is
 * equivalent to ((2 * dst_coord + 1) * src_extent) / (2 * dst_extent), but its one u32-by-u32
 * multiplication cannot overflow u64 at the largest legal coordinates. */
static inline bool
infinigpu_scaled_coordinate(uint32_t dst_coord, uint32_t src_extent,
                            uint32_t dst_extent, uint32_t *src_coord)
{
   if (!src_coord || src_extent == 0 || dst_extent == 0 || dst_coord >= dst_extent)
      return false;

   const uint64_t numerator = (uint64_t)dst_coord * src_extent + src_extent / 2u;
   const uint64_t coordinate = numerator / dst_extent;
   *src_coord = (uint32_t)(coordinate < src_extent ? coordinate : src_extent - 1u);
   return true;
}

static inline bool
infinigpu_buffer_image_range_fits(uint64_t total_size, uint64_t buffer_offset,
                                  uint64_t bytes_per_block, uint32_t block_width,
                                  uint32_t block_height, uint32_t buffer_row_length,
                                  uint32_t buffer_image_height, uint32_t width,
                                  uint32_t height, uint32_t depth)
{
   if (bytes_per_block == 0 || block_width == 0 || block_height == 0 ||
       width == 0 || height == 0 || depth == 0 || buffer_offset > total_size)
      return false;

   const uint64_t row_texels = buffer_row_length ? buffer_row_length : width;
   const uint64_t image_texel_rows = buffer_image_height ? buffer_image_height : height;
   if (row_texels < width || image_texel_rows < height)
      return false;

   const uint64_t row_blocks = (row_texels + block_width - 1) / block_width;
   const uint64_t final_row_blocks = ((uint64_t)width + block_width - 1) / block_width;
   const uint64_t image_block_rows = (image_texel_rows + block_height - 1) / block_height;
   const uint64_t copied_block_rows = ((uint64_t)height + block_height - 1) / block_height;
   const uint64_t depth_minus_one = (uint64_t)depth - 1;
   const uint64_t height_minus_one = copied_block_rows - 1;
   if (row_blocks > UINT64_MAX / bytes_per_block ||
       final_row_blocks > UINT64_MAX / bytes_per_block ||
       depth_minus_one > (UINT64_MAX - height_minus_one) / image_block_rows)
      return false;

   const uint64_t preceding_rows = depth_minus_one * image_block_rows + height_minus_one;
   const uint64_t row_bytes = row_blocks * bytes_per_block;
   const uint64_t final_row_bytes = final_row_blocks * bytes_per_block;
   if (preceding_rows > (UINT64_MAX - final_row_bytes) / row_bytes)
      return false;

   const uint64_t required = preceding_rows * row_bytes + final_row_bytes;
   return infinigpu_buffer_range_fits(total_size, buffer_offset, required);
}

/* One buffer-image region is representable only when both its image plane/rectangle and its complete
 * buffer row walk are valid. Keeping this composite predicate header-free gives the focused test one
 * seam for the exact all-or-nothing preflight contract used before command recording. */
static inline bool
infinigpu_buffer_image_copy_region_fits(
   uint32_t image_aspects, uint32_t aspect_mask, uint32_t mip_level,
   uint32_t base_array_layer, uint32_t layer_count,
   uint32_t image_width, uint32_t image_height,
   int32_t offset_x, int32_t offset_y, int32_t offset_z,
   uint32_t width, uint32_t height, uint32_t depth,
   uint64_t total_size, uint64_t buffer_offset, uint64_t bytes_per_block,
   uint32_t block_width, uint32_t block_height, uint32_t buffer_row_length,
   uint32_t buffer_image_height)
{
   return infinigpu_image_copy_subresource_supported(
             aspect_mask, image_aspects, mip_level, base_array_layer, layer_count) &&
          infinigpu_image_copy_rectangle_fits(
             image_width, image_height, offset_x, offset_y, offset_z, width, height, depth) &&
          infinigpu_buffer_image_range_fits(
             total_size, buffer_offset, bytes_per_block, block_width, block_height,
             buffer_row_length, buffer_image_height, width, height, depth);
}

#endif /* INFINIGPU_COPY_BOUNDS_H */
