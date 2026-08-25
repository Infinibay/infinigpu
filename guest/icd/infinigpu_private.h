/*
 * Copyright 2024 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * Phase-1 own-remoting Vulkan ICD for the "infinigpu" remote GPU.
 * Based in part on Mesa's lavapipe and venus drivers.
 *
 * The driver never compiles shaders. It captures the app's SPIR-V + draw state
 * and forwards it, over the DRM render node (DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED),
 * to the host, which replays it on a real GPU and DMA-writes the result into a
 * DRM dumb buffer that backs the color image's VkDeviceMemory.
 */

#ifndef INFINIGPU_PRIVATE_H
#define INFINIGPU_PRIVATE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Set INFINIGPU_DEBUG=1 to trace ICD bring-up (host smoke + real guest VM boot).
 * Off by default; never fires in production. Shared by every TU.
 *
 * The env lookup is cached PER CALL SITE, because "off by default" was not the same as free. These
 * traces sit in the hot path — one per draw, one per vertex attribute, several per segment — and
 * getenv() is a linear scan of environ on every one of them, paid by every frame of every app even
 * with tracing off. The cache is a function-local static: two threads racing to fill it write the
 * same value, so no synchronisation is needed. -1 means "not looked up yet".
 *
 * When it IS on, the cost is the fprintf, and under a compositor that is not small: a 1080p GNOME
 * frame is ~20 passes of several draws each, and every line goes to the session journal. Leaving
 * INFINIGPU_DEBUG set in a desktop session is a measurable frame-rate tax, not just noise. */
#define IGPU_TRACE(...) do { \
   static int _igpu_trace_on = -1; \
   if (_igpu_trace_on < 0) \
      _igpu_trace_on = getenv("INFINIGPU_DEBUG") != NULL; \
   if (_igpu_trace_on) { \
      fprintf(stderr, "[infinigpu] " __VA_ARGS__); fputc('\n', stderr); \
   } } while (0)

/* The same one-shot env read IGPU_TRACE performs, exposed as a predicate for the rare trace whose
 * ARGUMENTS are themselves costly to produce — walking a texture's bytes, for instance. IGPU_TRACE
 * already skips evaluating its arguments when tracing is off, so this is only needed to guard work
 * done in preceding statements. */
static inline bool igpu_trace_enabled(void)
{
   static int on = -1;
   if (on < 0)
      on = getenv("INFINIGPU_DEBUG") != NULL;
   return on != 0;
}

/* A STAGED GAP: an entrypoint that exists — so its dispatch slot is never NULL and calling
 * it can never be a jump to address 0 — but has no backing yet, and therefore refuses
 * instead of inventing a result. Reports once per process, and unconditionally rather than
 * behind INFINIGPU_DEBUG: the app is about to silently lose a feature, and the one person
 * who can act on that is whoever is looking at the screen when it happens. `what` names the
 * feature, `consequence` says what the app will observe — not what we failed to build. */
#define IGPU_UNIMPLEMENTED_ONCE(what, consequence) do { \
   static bool _igpu_reported = false; \
   if (!_igpu_reported) { \
      _igpu_reported = true; \
      fprintf(stderr, "[infinigpu] %s: not implemented yet — %s\n", (what), (consequence)); \
   } } while (0)

/* A FAILED vkQueueSubmit, reported once per process and unconditionally.
 *
 * Every error out of the submit path is terminal in practice: zink hands it straight to the Vulkan
 * runtime, which marks the device LOST, and a lost device never recovers — so one refused submit
 * turns every later frame in that process black. The reason is normally invisible, because the
 * vk_errorf() messages that carry it go through vk_log at WARNING severity, and vk_log compiles to
 * an early return in a non-MESA_DEBUG build unless the app installed a VK_EXT_debug_utils messenger.
 * Nothing does. So the user's whole experience of this failure is "the window is black" and the
 * driver's own explanation is discarded on the way out. Twice now that has cost an afternoon of
 * bisection to recover information the driver already had. `where` names the submit stage; the
 * VkResult is printed raw because the message needs no lookup table to be actionable. */
#define IGPU_SUBMIT_FAILED(where, res) ({ \
   static bool _igpu_submit_reported = false; \
   if (!_igpu_submit_reported) { \
      _igpu_submit_reported = true; \
      fprintf(stderr, "[infinigpu] vkQueueSubmit FAILED in %s (VkResult %d) — the device is now " \
                      "LOST and every later frame in this process will be blank\n", \
              (where), (int)(res)); \
   } \
   (res); })

/* The wire header, for the bounds this driver's own arrays must agree with (ABI 0.34's
 * INFINIGPU_MAX_XFB_BUFFERS is the advertised maxTransformFeedbackBuffers, and a second copy here
 * could drift from the encoder's). The dependency is one-way: infinigpu_forwarded.h includes nothing
 * from this header. */
#include "infinigpu_forwarded.h"

#include "c11/threads.h"
#include "util/list.h"

#include "vk_buffer.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_descriptor_set_layout.h"
#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_image.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_pipeline_layout.h"
#include "vk_queue.h"
#include "vk_sampler.h"
#include "vk_shader_module.h"
#include "vk_sync.h"
#include "vk_sync_timeline.h"

/* Mesa's common WSI layer (VK_KHR_surface/swapchain + headless/display present).
 * Provides `struct wsi_device` and the three wsi_*_entrypoints tables we merge
 * into our dispatch tables. Header comes in via idep_vulkan_wsi (meson). */
#include "wsi_common.h"

/* Generated (vk_entrypoints_gen.py --prefix infinigpu --proto --weak):
 * declares infinigpu_{instance,physical_device,device}_entrypoints tables and
 * VKAPI_ATTR prototypes for every infinigpu_* entrypoint. */
#include "infinigpu_entrypoints.h"

/* A refusal this driver cannot recover from — use instead of vk_errorf() on any path that ends a
 * frame.
 *
 * Identical VkResult and identical Vulkan-side logging; it additionally echoes the message under
 * INFINIGPU_DEBUG, where every other trace here goes. That matters because vk_errorf's own message
 * is normally thrown away: it logs at WARNING severity through vk_log, whose first act in a
 * non-MESA_DEBUG build is to return early unless the app installed a VK_EXT_debug_utils messenger,
 * and neither zink nor any GL app does. Meanwhile zink turns any error out of the submit path into a
 * lost device, and a lost device never recovers — so the user's entire view of these failures is a
 * permanently black window, while the driver's precise explanation of it was written and discarded.
 *
 * This deliberately does NOT shadow vk_errorf: vk_log.h has no include guard, so it is re-processed
 * on every include and re-defines vk_errorf each time, silently overwriting any local redefinition
 * no matter where it is placed. A distinct name is the only version that stays applied. */
#define IGPU_REFUSE(obj, err, ...) ({ \
   IGPU_TRACE("refused: " __VA_ARGS__); \
   vk_errorf((obj), (err), __VA_ARGS__); })

/* How long an imported foreign fence is polled before this driver gives up on it and signals anyway
 * (infinigpu_sync_import_sync_file). A whole second is a long time to hold the caller's thread — this
 * is a compositor's acquire path — but the alternative to a bound is a wedge, and the producer here is
 * another process's GPU work, not ours. */
#define INFINIGPU_IMPORT_FENCE_TIMEOUT_MS 1000

/* An imported fence this driver could not resolve, reported once per process and unconditionally.
 *
 * We signal regardless, because a CPU binary sync cannot defer a foreign fence and leaving it
 * unsignalled would hang every later wait rather than degrade one frame. But "signal anyway" without
 * a word is the shape this codebase treats as the expensive kind of bug: the app samples a dma-buf its
 * producer has not finished writing and gets torn or stale pixels, with the driver's own knowledge of
 * why thrown away. `what` says how the poll ended; `revents` is printed raw, since POLLERR/POLLHUP are
 * the two that matter and both are legible as bits. */
#define IGPU_IMPORTED_FENCE_UNRESOLVED(what, revents) do { \
   static bool _igpu_fence_reported = false; \
   if (!_igpu_fence_reported) { \
      _igpu_fence_reported = true; \
      fprintf(stderr, "[infinigpu] an imported fence %s after %d ms (revents 0x%x) — signalling it " \
                      "anyway, so a buffer its producer has not finished writing may be sampled " \
                      "this frame\n", \
              (what), INFINIGPU_IMPORT_FENCE_TIMEOUT_MS, (unsigned)(revents)); \
   } } while (0)

/* THE WIRE VERSION THIS ICD ENCODES, and the oldest host it can be encoded for.
 *
 * Mirrors infinigpu_abi::ids::ABI_MINOR and ABI_MIN_COMPAT_MINOR, which carry the reasoning; the
 * short version is that nothing on this wire is self-describing. `ForwardedCmdListTail` has gone
 * 100 → 140 bytes and `DrawCmdWire` 48 → 64, all under major 0, so a host one minor behind reads
 * the tail at the wrong size and every trailing section after it — the SPIR-V included — moves.
 * That is not an error the host can detect; it is a plausible wrong picture, or a refused submit
 * that zink turns into a lost device and the user sees as a permanently black window.
 *
 * So the window is exact, and the gate lives at ENUMERATION: a host outside it is not offered as a
 * VkPhysicalDevice at all, which sends the app to llvmpipe instead of to a black window. Raise both
 * in lockstep with the Rust constants at every bump. */
#define INFINIGPU_ABI_MAJOR            0u
#define INFINIGPU_ABI_MINOR            36u
#define INFINIGPU_ABI_MIN_COMPAT_MINOR 32u

#ifdef __cplusplus
extern "C" {
#endif

/* Advertised device apiVersion (physical device). */
#define INFINIGPU_API_VERSION VK_API_VERSION_1_3

/* A graphics pipeline forwards at most a vertex + fragment stage for now. */
#define INFINIGPU_MAX_STAGES 2

/* Phase-2b recording limits. The wire is single-binding (interleaved binding 0), but real apps —
 * and zink, which maps each GL attribute to its OWN Vulkan binding — bind attributes across many
 * bindings/buffers, so we capture the layout of up to this many bindings and gather them into one
 * packed vertex buffer at submit (infinigpu_sync.c). We capture at most this many vertex-input
 * attributes and draws per command buffer, and cap push constants at the Vulkan maximum (256 B). */
#define INFINIGPU_MAX_ATTRS 16
#define INFINIGPU_MAX_VBINDINGS 16

/* ABI 0.32 MULTIPLE RENDER TARGETS — how many colour attachments one pass can carry.
 *
 * 8 is not a round number: it is `maxColorAttachments`/`maxFragmentOutputAttachments` as this driver
 * advertises them, which is the OpenGL 3.1 minimum for `GL_MAX_DRAW_BUFFERS`. Attachment 0 is the
 * submit's writeback target (the ioctl's single `bo_handle`); attachments 1..7 ride the wire as
 * `REGISTER_BLOB` res_ids, which is what keeps MRT out of the DRM uAPI. */
#define INFINIGPU_MAX_COLOR_ATT 8

/* INITIAL sizes for the per-command-buffer recording arrays — NOT ceilings.
 *
 * A real compositor (mutter) records FAR more draws/copies per command buffer than a triangle test: a
 * damage-heavy frame issues one copy per damage box (zink logs "> 100 copy boxes") plus many draws.
 * These were once fixed ceilings, and the frame that crossed one made `vkEndCommandBuffer` return
 * VK_ERROR_OUT_OF_HOST_MEMORY, which zink answers by discarding the whole frame — a black screen
 * caused by nothing the app did wrong. There is no size that is right for every workload, so the
 * arrays GROW instead (`infinigpu_recording_reserve`, doubling, freed with the command buffer and
 * KEPT across resets so a per-frame buffer stops reallocating after its first few frames).
 *
 * What remains here is the FIRST allocation, and it is deliberately small: doubling is amortized O(1),
 * so a compositor frame reaches its real size in a handful of reallocs that never repeat, whereas a
 * first allocation sized for the worst case would be paid in full by every command buffer that
 * records three draws. That is what the inline arrays did — `struct infinigpu_cmd_buffer` was
 * 1 508 696 bytes, per command buffer, whether it recorded one draw or four thousand; it is 9 624
 * now. */
#define INFINIGPU_INIT_DRAWS 256
#define INFINIGPU_MAX_PUSH_CONST 256

/* How many descriptor sets a command buffer tracks — MUST match the maxBoundDescriptorSets we advertise
 * (infinigpu_physical_device.c), or an app binding a set we told it was legal would be silently dropped.
 * A set is recorded in ITS OWN slot, keyed by the `firstSet` index it was bound at: zink splits its
 * resources across sets (the push set 0 carries the MVP uniform block, set 2 the combined image
 * samplers) and binds them in SEPARATE vkCmdBindDescriptorSets calls, so collapsing them into one
 * pointer discarded whichever was bound first — the textured composite then forwarded either no UBO or
 * no texture (item-6 black desktop). At submit every occupied slot is gathered. */
#define INFINIGPU_MAX_BOUND_SETS 8

struct infinigpu_instance {
   struct vk_instance vk;
};

struct infinigpu_physical_device {
   struct vk_physical_device vk;

   /* Open fd of /dev/dri/renderD128 whose drm name == "infinigpu". */
   int drm_fd;

   /* THE HOST'S WIRE MINOR, read once at enumeration (DRM_IOCTL_INFINIGPU_GET_PARAM). This is the
    * `negotiated_minor` every ABI note in infinigpu_abi::ids refers to. Enumeration already refuses
    * a device outside the compatibility window, so anything that reaches this field is inside it —
    * the value is here for the per-FIELD gates a wider window will eventually need, and so a trace
    * can name the host's version rather than the version this ICD was built against. */
   uint32_t negotiated_minor;

   /* Whether the KERNEL driver honours SUBMIT_FORWARDED's `bo_offset` — read once at enumeration
    * (INFINIGPU_PARAM_SUBMIT_BO_OFFSET). This is a separate contract from `negotiated_minor`: that
    * one is the HOST's wire version, this one is the guest kernel module's uAPI, and a VM can easily
    * have a fresh host and a stale module (the module is DKMS-built inside the guest and survives an
    * ICD reinstall). When false, a sub-allocated colour image takes the packed-scratch detour in
    * infinigpu_sync.c instead of being rendered into directly. */
   bool kmd_bo_offset;

   /* Mesa common-WSI state. Embedded (not a pointer): wsi_device_init fills it,
    * pdev->vk.wsi_device points at it, wsi_device_finish tears it down. Software
    * present path (sw + wants_linear) — see infinigpu_wsi.c. */
   struct wsi_device wsi_device;

   /* CPU binary sync (+ an emulated timeline built on it) registered as the
    * device's supported sync types — see infinigpu_sync.c. */
   const struct vk_sync_type *sync_types[3];
   struct vk_sync_timeline_type sync_timeline_type;

   /* HOW MANY VkDeviceMemory OBJECTS NAME EACH GEM HANDLE, indexed by handle.
    *
    * A GEM handle is not owned by one allocation. It is a per-drm_file name for a buffer object,
    * and drmPrimeFDToHandle hands back the EXISTING name when this fd already knows the object —
    * which is the normal case here, because both sides of a compositor import are the same device.
    * So an app that allocates a buffer, exports it and imports it back (zink and Xwayland's glamor
    * both do, once per window buffer) ends up with TWO VkDeviceMemory objects carrying the SAME
    * gem_handle, and closing the handle when either one is freed destroys it for the other.
    *
    * That is not a leak-shaped bug, it is a use-after-free: the kernel recycles handle NUMBERS
    * immediately, so the close lands on whatever was allocated next. Observed verbatim in the
    * guest journal — a 300x300 window's imported handle (gem=4, 360448 B) was freed, and the very
    * next allocation got gem=4 back as a 4 KiB buffer. A submit naming it then gets -ENOENT from
    * drm_gem_object_lookup, the ICD turns that into VK_ERROR_DEVICE_LOST, and the process renders
    * nothing from then on. That is what killed Xwayland every time an X11 GL client started,
    * taking every X11 application with it — with no crash, no core and nothing in any log.
    *
    * Handles are small, dense and reused, so a flat array indexed by handle is both the simplest
    * and the fastest structure. Guarded by its own lock because AllocateMemory/FreeMemory carry no
    * external synchronisation requirement in Vulkan. */
   mtx_t gem_ref_lock;
   uint32_t *gem_ref;      /* gem_ref[h] = live VkDeviceMemory objects naming handle h */
   uint32_t gem_ref_cap;   /* allocated entries */
};

/* Take/drop a reference on a GEM handle. `ref` after any call that produced a handle (a fresh dumb
 * allocation or a PRIME import, which may return one already held); `unref` instead of closing it
 * directly — the close happens when the last owner drops it. Both are no-ops for handle 0. */
void infinigpu_gem_ref(struct infinigpu_physical_device *pdev, uint32_t handle);
void infinigpu_gem_unref(struct infinigpu_physical_device *pdev, uint32_t handle);

/* WSI bring-up/teardown (infinigpu_wsi.c). Called from physical-device
 * init/destroy. init_wsi advertises nothing itself — the surface/swapchain
 * extension entries live in the instance/device extension tables. */
VkResult infinigpu_init_wsi(struct infinigpu_physical_device *pdev);
void infinigpu_finish_wsi(struct infinigpu_physical_device *pdev);

/* Image limits are shared by capability queries and vkCreateImage so direct creation cannot exceed
 * what this ICD advertises. */
#define INFINIGPU_MAX_IMAGE_DIMENSION_2D 16384u
#define INFINIGPU_MAX_IMAGE_MIP_LEVELS 1u
#define INFINIGPU_MAX_IMAGE_RESOURCE_SIZE (1ull << 31)

/* Image modes whose semantics cannot survive the single-BO, unprotected, exact-format, one-layer 2D
 * transport. Keep one mask for capability queries and creation so skipping the query cannot bypass it. */
#define INFINIGPU_UNSUPPORTED_IMAGE_CREATE_FLAGS \
   (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT | \
    VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT | \
    VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_PROTECTED_BIT)

/* Buffer modes refused by vkCreateBuffer and therefore ineligible for external-memory capability.
 * Keep these masks shared with GetPhysicalDeviceExternalBufferProperties to prevent query drift. */
#define INFINIGPU_UNSUPPORTED_BUFFER_CREATE_FLAGS \
   (VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT | \
    VK_BUFFER_CREATE_SPARSE_ALIASED_BIT | VK_BUFFER_CREATE_PROTECTED_BIT | \
    VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT | \
    VK_BUFFER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT)
/* Every accepted usage has a concrete consumer: CPU transfer commands, forwarded UBO/SSBO,
 * vertex/index and indirect draws, or transform-feedback capture/counters. Texel buffers are
 * deliberately absent because CreateBufferView refuses them; extension/future usages fail closed. */
#define INFINIGPU_SUPPORTED_BUFFER_USAGE \
   ((VkBufferUsageFlags2)(VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | \
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | \
                          VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | \
                          VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | \
                          VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT | \
                          VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT))
#define INFINIGPU_UNSUPPORTED_BUFFER_USAGE \
   ((VkBufferUsageFlags2)~INFINIGPU_SUPPORTED_BUFFER_USAGE)

/* Shared by image capability queries and vkCreateImage so applications cannot bypass format,
 * usage, sample-count, or size restrictions by skipping vkGetPhysicalDeviceImageFormatProperties2. */
bool infinigpu_format_supports_image_usage(struct infinigpu_physical_device *pdev,
                                            VkFormat format, VkImageTiling tiling,
                                            VkImageUsageFlags usage);
VkSampleCountFlags infinigpu_image_sample_counts(VkFormat format, VkImageTiling tiling,
                                                  VkImageUsageFlags usage);

struct infinigpu_queue {
   struct vk_queue vk;
   struct infinigpu_device *device;
};

struct infinigpu_device {
   struct vk_device vk;
   struct infinigpu_physical_device *physical_device;
   struct infinigpu_queue queue;

   /* Source of an ALREADY-SIGNALLED sync file for VK_KHR_external_semaphore_fd's SYNC_FD export:
    * a 4 KiB dumb BO exported as a dma-buf, kept fence-less for the device's lifetime, so
    * DMA_BUF_IOCTL_EXPORT_SYNC_FILE on it yields the kernel's permanently-signalled stub fence.
    * Lazily created on the first export (many devices never export one). See
    * infinigpu_sync_export_sync_file for why -1 is not an acceptable answer. */
   mtx_t signalled_fence_mtx;
   uint32_t signalled_fence_bo;     /* GEM handle; 0 = not created */
   int signalled_fence_dmabuf_fd;   /* dma-buf fd; -1 = not created */

   /* CACHED SCRATCH for the forward path that cannot render directly (infinigpu_sync.c).
    *
    * That path renders into a packed scratch BO and blits both ways. It used to be taken by every
    * SUB-ALLOCATED colour image, because the uAPI carried a bo_handle with no offset — and it used to
    * allocate, mmap, munmap and gem_close a fresh dumb BO on EVERY segment, ~8.7 kernel round trips
    * per compositor frame spent creating and destroying the same object.
    *
    * `bo_offset` (A089) removed the reason: a sub-allocated image is now rendered into directly, and
    * the detour is left for the two cases that genuinely need a repack — a target whose rows are not
    * packed, and a kernel module too old to honour the field. Both are off the compositor's path, so
    * the cache below should never grow on a matched pair; it stays because "should never" is not
    * "cannot", and a stride mismatch must be slow rather than wrong.
    *
    * One BO per device, grown on demand and never shrunk. Guarded by its own mutex rather than
    * assuming submits are serialized: zink submits from a gallium driver thread, and nothing in this
    * ICD promises there is only one. */
   mtx_t fwd_scratch_mtx;
   uint32_t fwd_scratch_bo;         /* GEM handle; 0 = none cached */
   void *fwd_scratch_map;           /* mmap of it, kept for the device's lifetime */
   uint64_t fwd_scratch_size;       /* actual mapped bytes (page/stride-rounded) */
};

/* ---- VkDeviceMemory: a DRM dumb buffer + its persistent host mmap ---- */
struct infinigpu_device_memory {
   struct vk_device_memory vk;   /* runtime base; auto-parses the alloc pNext */
   uint32_t gem_handle;          /* DRM_IOCTL_MODE_CREATE_DUMB result */
   void *map;                    /* mmap of the dumb buffer, kept for its lifetime */
   uint64_t map_size;            /* actual (page/stride-rounded) mapped bytes */
   VkImage dedicated_image;      /* VkMemoryDedicatedAllocateInfo::image, or NULL */
   VkBuffer dedicated_buffer;    /* VkMemoryDedicatedAllocateInfo::buffer, or NULL */
};

/* ---- VkImage: a single-plane LINEAR R8G8B8A8-style image ---- */
struct infinigpu_image {
   struct vk_image vk;           /* base, filled by vk_image_init */
   uint64_t size;                /* total linear allocation in bytes */
   uint32_t row_pitch;           /* linear row stride = width * blocksize (packed) */
   uint32_t alignment;           /* memory-requirements alignment */
   struct infinigpu_device_memory *mem;  /* bound backing (NULL until BindImageMemory2) */
   uint64_t mem_offset;          /* VkBindImageMemoryInfo::memoryOffset */
   VkSwapchainKHR swapchain;     /* deferred-allocation owner, or NULL for ordinary images */
   uint32_t res_id;              /* host blob res_id for texture-by-reference (0 = not registered);
                                  * lazily set on first sampled use, released in vkDestroyImage */
};

struct infinigpu_image_view {
   struct vk_image_view vk;      /* base, filled by vk_image_view_init */
   struct infinigpu_image *image;/* the image this view targets (path to bound memory) */
   /* ABI 0.20: VkImageViewCreateInfo::components, pre-packed into the wire's tex_swizzle word (one
    * VkComponentSwizzle byte per channel; 0 = identity on all four). A view is the ONLY place a GL
    * swizzle exists — zink advertises texture_swizzle unconditionally and funnels every one of them
    * through `components`, including its emulation of GL_ALPHA / GL_LUMINANCE / GL_LUMINANCE_ALPHA as
    * an R8/RG8 image plus a swizzle, and zink_clamp_void_swizzle's A = ONE for an alpha-less texture
    * (mutter's RGB background image). Storing only `image` threw all of that away, so every such
    * texture sampled the wrong channels. */
   uint32_t swizzle;
};

struct infinigpu_buffer {
   struct vk_buffer vk;          /* base, filled by vk_buffer_init */
   struct infinigpu_device_memory *mem;
   uint64_t offset;
   void *map;                    /* mem->map + offset, set in BindBufferMemory2 */
   uint64_t total_size;
   VkExternalMemoryHandleTypeFlags external_handle_types;
};

/* ---- VkPipeline: captured forwarding state (never compiled) ---- */
/* How many SPECIALIZATION CONSTANTS one stage may carry. Matches the wire's MAX_SPEC_CONSTS: 64 is
 * far above any real shader (GSK uses three, zink a handful) and the cap exists because the count is
 * guest-controlled, not to be thrifty. */
#define INFINIGPU_MAX_SPEC_CONSTS 64
/* Byte ceiling on one stage's specialization data, matching the wire's MAX_SPEC_DATA. */
#define INFINIGPU_MAX_SPEC_DATA 4096

struct infinigpu_pipeline_stage {
   VkShaderStageFlagBits stage;
   char *entrypoint;             /* strdup of VkPipelineShaderStageCreateInfo::pName */
   uint32_t *spirv;              /* memdup of the SPIR-V words */
   uint32_t spirv_size;          /* bytes */
   /* The stage's VkSpecializationInfo, COPIED (ABI 0.36) — map entries and data both, because the
    * app's structs live only for the duration of vkCreateGraphicsPipelines and this is read at
    * submit. The same rule the descriptor writes follow, for the same reason: a pointer captured
    * where the object is alive and dereferenced later is a use-after-free waiting for the allocator.
    *
    * WHY IT IS CAPTURED AT ALL. Without it every module compiles with its DEFAULT constants, which
    * this driver did silently until 0.36. GSK ships ONE module per drawing op and specializes it per
    * pipeline (GSK_FLAGS carries the clip mode), so every GTK4 pipeline ran the wrong variant and
    * every window's titlebar drew with no background. */
   VkSpecializationMapEntry *spec_entries;
   uint32_t spec_count;
   uint8_t *spec_data;
   uint32_t spec_data_size;
};

/* One captured vertex-input attribute, pre-mapped to a wire `vk_vformat`. `offset` is the attribute's
 * offset WITHIN its source binding's stride (VkVertexInputAttributeDescription.offset); `binding` is the
 * source binding index. The submit-time gather (infinigpu_sync.c) reads this attribute from binding
 * `binding`'s bound buffer and repacks all attributes into one interleaved single-binding wire buffer. */
struct infinigpu_vertex_attr {
   uint32_t location;
   uint32_t format;   /* infinigpu_abi vk_vformat (INFINIGPU_VFORMAT_*) */
   uint32_t offset;
   uint32_t binding;
   /* Bytes this attribute occupies, taken from the VkFormat the app declared — NOT derived from the
    * wire tag above. The two are different questions: the tag says how the HOST should interpret the
    * bytes, and it is best-effort (an unmapped format still has to forward as something); the size
    * says how many bytes the guest-side gather must copy and how many elements a bound buffer can
    * supply, and it is never allowed to be a guess. Deriving size from the tag meant that any format
    * missing from the tag table was silently sized as RGBA32F's 16 bytes: a 4-byte R32_SINT instance
    * attribute then made a buffer holding 4 instances look like it held 3, the fail-closed stream
    * check refused the draw, and the device was lost — Firefox's WebGL rendered black on a driver
    * that draws it correctly. Size is a local fact and Mesa can answer it for every VkFormat, so it
    * is recorded here rather than inferred later. */
   uint32_t size;
};

/* One `(set, binding)` a pipeline's SPIR-V actually DECLARES a descriptor at. */
struct infinigpu_decl_desc {
   uint32_t set;
   uint32_t binding;
};

/* How many declared descriptor slots a pipeline may carry. Comfortably above anything zink emits
 * (a handful per stage); overflowing only costs the filter, never correctness — see
 * `infinigpu_pipeline::decl_complete`. */
#define INFINIGPU_MAX_DECL_DESCS 96

/* ONE TRANSFORM-FEEDBACK BUFFER the app bound (ABI 0.34) — an output buffer or a counter.
 *
 * The BUFFER POINTER is deliberately not kept: A114 proved that a guest object referenced from a
 * command buffer can be destroyed before submit, so what is recorded is the memory identity the
 * capture actually needs — the GEM handle and offset that `REGISTER_BLOB` turns into a res_id — plus
 * the res_id itself once obtained. Those stay valid because the MEMORY outlives the VkBuffer. */
struct infinigpu_xfb_buffer {
   uint32_t gem_handle;   /* 0 ⇒ this slot is empty */
   uint32_t mem_offset;   /* byte offset of the buffer's region inside that GEM object */
   uint32_t offset;       /* the app's pOffsets[i], relative to the buffer */
   uint32_t size;         /* the app's pSizes[i], or the remaining bytes for VK_WHOLE_SIZE */
   uint32_t res_id;       /* REGISTER_BLOB id, cached across submits (0 ⇒ not registered yet) */
};

/* ONE COUNTER-DRIVEN DRAW recorded in this command buffer (ABI 0.34) — vkCmdDrawIndirectByteCountEXT.
 * `draw_index` names which entry of `cmd->draws` it belongs to, so the pairing on the wire is
 * explicit rather than positional. */
struct infinigpu_xfb_indirect {
   uint32_t draw_index;
   uint32_t counter_index;
   uint32_t counter_offset;
   uint32_t vertex_stride;
};

/* ONE FACE'S STENCIL STATE (ABI 0.33) — the ICD-internal form of VkStencilOpState, held by both the
 * pipeline (its static state) and the command buffer (what vkCmdSetStencil* set).
 *
 * The four ops are kept UNPACKED here and packed into the wire's `StencilFaceWire::ops` only at
 * submit, because the dynamic setters update them independently: vkCmdSetStencilOp writes all four,
 * while CompareMask/WriteMask/Reference each write one field of one or both faces. Packing early
 * would mean a read-modify-write of a bitfield on every one of those calls for nothing.
 *
 * The values stored are the Vulkan enums verbatim: VkStencilOp 0..7 is exactly INFINIGPU_STENCIL_OP_*
 * and VkCompareOp 0..7 is exactly INFINIGPU_DEPTH_CMP_*, which is the same coincidence `depth_flags`
 * already relies on. The masks are full u32 because Vulkan's are — truncating them to the 8 bits every
 * real stencil format has would be a guest-visible narrowing this driver has no business inventing. */
struct infinigpu_stencil_face {
   uint32_t fail_op;       /* VkStencilOp */
   uint32_t pass_op;       /* VkStencilOp */
   uint32_t depth_fail_op; /* VkStencilOp */
   uint32_t compare_op;    /* VkCompareOp */
   uint32_t compare_mask;
   uint32_t write_mask;
   uint32_t reference;
};

struct infinigpu_pipeline {
   struct vk_object_base base;
   VkPipelineBindPoint bind_point;
   VkPrimitiveTopology topology;
   /* pInputAssemblyState->primitiveRestartEnable (ABI 0.30). Static capture; the dynamic override
    * lives in the command buffer and wins only under the EDS1 rule. */
   bool primitive_restart;
   uint32_t stage_count;
   struct infinigpu_pipeline_stage stages[INFINIGPU_MAX_STAGES];
   /* Every `(set, binding)` this pipeline's stages DECLARE a descriptor at, reflected out of the
    * SPIR-V at creation. The record-time gather forwards ONLY these.
    *
    * WHY THIS EXISTS — it is a crash fix, not an optimisation. The gather used to walk every
    * descriptor of every bound set, because it had no way to know which ones the shader reads. Vulkan
    * guarantees validity for the descriptors a draw STATICALLY USES and for nothing else: destroying a
    * buffer while a bound set still names it at a binding no pipeline reads is legal, and zink does it
    * constantly (it writes sets from a pool and leaves earlier pipelines' slots behind). Reading those
    * slots meant dereferencing freed memory. It killed a live GNOME session twice, both times as
    * `memcpy` in the encoder's UBO block reading a source address that the core shows UNMAPPED.
    *
    * DECLARED is a SUPERSET of statically-used: SPIR-V before 1.4 does not list descriptors in
    * OpEntryPoint, so proving "used" needs a reachability walk of the function bodies. The gap does not
    * matter here, because what made the old gather unsafe was reading slots this shader knows NOTHING
    * about — a declared-but-unread slot is still one zink populated for this very pipeline. */
   struct infinigpu_decl_desc decl_descs[INFINIGPU_MAX_DECL_DESCS];
   uint32_t decl_desc_count;
   /* False ⇒ the reflection did not complete (malformed SPIR-V, or more slots than the array holds),
    * so the filter cannot be trusted and the gather falls back to taking everything. Said out loud
    * once when it happens: that fallback is the pre-fix behaviour, crash risk included. */
   bool decl_complete;

   /* Phase-2b vertex-input capture. `vertex_stride` is binding 0's stride and gates the vertex path
    * (0 ⇒ the pipeline reads no vertex buffer, so submit uses the bufferless FORWARDED path). Attributes
    * are captured across ALL bindings (each carries its `.binding`); `binding_stride[b]` is binding b's
    * stride (0 ⇒ that binding is unused, or its stride is dynamic and comes from CmdBindVertexBuffers2).
    * At submit the gather reads each attribute from its binding's buffer and repacks them interleaved. */
   uint32_t vertex_stride;
   uint32_t attr_count;
   struct infinigpu_vertex_attr attrs[INFINIGPU_MAX_ATTRS];
   uint32_t binding_stride[INFINIGPU_MAX_VBINDINGS];
   /* VK_EXT_vertex_attribute_divisor's per-binding attribute divisor (default 1): with divisor D, an
    * instance-rate binding advances one element every D instances, so instance `i` reads element
    * `i / D`. The driver ADVERTISED the extension, .vertexAttributeInstanceRateDivisor, and
    * maxVertexAttribDivisor = 0xFFFFFFFF while reading the divisor nowhere, so every instanced binding
    * was replayed at divisor 1 — an app drawing 100 instances that share one per-4-instance colour got
    * 100 different colours read from 4 elements' worth of buffer. Zero is legal too
    * (vertexAttributeInstanceRateZeroDivisor): every instance reads element 0. */
   uint32_t binding_divisor[INFINIGPU_MAX_VBINDINGS];
   /* VK_VERTEX_INPUT_RATE_INSTANCE per binding. Until GTK4 arrived nothing here ever set it: zink emits
    * per-vertex bindings only, so the gather's "one element per vertex" assumption held for every client
    * this driver had. GSK's whole draw model is the opposite — see the two-stream note in
    * infinigpu_sync.c — and reading a per-instance binding as per-vertex is silent garbage geometry.
    * Since ABI 0.23 the gather partitions attributes by this flag into a per-vertex and a per-instance
    * stream and the host issues a genuinely instanced vkCmdDraw. */
   bool binding_instance_rate[INFINIGPU_MAX_VBINDINGS];
   /* Phase-2d depth-test state, pre-packed as a ForwardedCmdListTail.depth_flags bitfield (0 ⇒ none). */
   uint32_t depth_flags;
   /* Phase-2d-A5 static rasterization+blend state, pre-packed as a ForwardedCmdListTail.raster_flags
    * bitfield (cull mode | front-face-CW? | blend?); 0 ⇒ cull NONE / CCW / blend off (the default). */
   uint32_t raster_flags;
   /* ABI 0.17: attachment 0's colorWriteMask, pre-packed as a ForwardedCmdListTail.color_write_mask
    * bitfield (INFINIGPU_COLOR_WRITE_SET | R|G|B|A). 0 ⇒ RGBA — the value the host hardcoded before,
    * so a pipeline that never set it is unchanged. It could not live in raster_flags: that word has no
    * free bit left, and the mask matters with blending off too. */
   uint32_t color_write_mask;
   /* ABI 0.32 MULTIPLE RENDER TARGETS: the same two words for colour attachments 1..N, indexed
    * [i] == pColorBlendState->pAttachments[i + 1]. They ride the wire per attachment because this
    * driver advertises `independentBlend` (the cap that lifts zink off GL 1.5) and GL 3.0's
    * glColorMaski — one shared equation for N targets would be an advertise-without-implement gap.
    * `att_blend_count` is how many entries beyond attachment 0 the pipeline actually carried; an
    * attachment past it takes attachment 0's state, which is exactly what a single-entry
    * pColorBlendState means (and what `independentBlend` disabled would force anyway).
    *
    * Only the BLEND sub-fields of raster_flags are meaningful here — cull mode, front face and depth
    * clamp are pass-level state, not per attachment — and that is all the host reads out of an
    * extra's `blend_flags`. */
   uint32_t att_blend_flags[INFINIGPU_MAX_COLOR_ATT - 1];
   uint32_t att_write_mask[INFINIGPU_MAX_COLOR_ATT - 1];
   uint32_t att_blend_count;
   /* ABI 0.21: pColorBlendState->blendConstants — the app's glBlendColor. `has_blend_constants` is
    * false only when the pipeline carries no colour-blend state at all, in which case the submit leaves
    * the wire field ABSENT and the host uses (0,0,0,0). Captured even when blending is off: a later
    * pipeline in the same segment could enable it, and the value is four bytes either way. */
   float blend_constants[4];
   bool has_blend_constants;
   /* Extended-dynamic-state (EDS1, core Vulkan 1.3) mask: which of the states this driver forwards the
    * pipeline declared DYNAMIC via pDynamicState (INFINIGPU_DYN_*). For each set bit the static field
    * above is IGNORED per spec and the app supplies the value with a vkCmdSet* — resolved at submit from
    * the command buffer's dynamic values (infinigpu_sync.c). 0 ⇒ everything is static (the common path). */
   uint32_t dynamic_mask;
   /* ABI 0.25: pMultisampleState->rasterizationSamples, as a plain count (1/2/4). 1 for every pipeline
    * that predates or omits multisampling, which is the single-sample wire value, so nothing changes
    * for the compositor's pipelines. Forwarded as ForwardedCmdListTail::raster_samples, off which the
    * host builds a multisample colour attachment whose RESOLVE attachment is the ordinary
    * single-sample target — the mechanism behind GL_MAX_SAMPLES = 4, and hence behind desktop GL
    * leaving 2.1 (Mesa gates ver_3_0 on MaxSamples >= 4, src/mesa/main/version.c:272). */
   uint32_t raster_samples;
   /* VkPolygonMode for this pipeline (ABI 0.28), forwarded as ForwardedCmdListTail::polygon_mode.
    * FILL(0) unless the app asked for wireframe/points, which `fillModeNonSolid` now permits. */
   uint32_t polygon_mode;
   /* ABI 0.33 STENCIL. `stencil_flags` is the wire's ForwardedCmdListTail.stencil_flags with its TEST
    * bit set from pDepthStencilState->stencilTestEnable; the two faces are VkStencilOpState verbatim.
    *
    * Captured whenever a depth-stencil state exists, NOT gated on stencilTestEnable — the same reason
    * `depth_flags` is: with EDS1 an app declares the enable DYNAMIC (its create-info boolean is then a
    * spec-ignored placeholder) while leaving the ops and masks STATIC, so a dynamically-enabled stencil
    * test would otherwise forward all-KEEP ops and a zero compare mask, i.e. a test that can never pass.
    *
    * Stencil is how Cogl, Skia and Firefox express a NON-rectangular clip: the shape is drawn into the
    * stencil buffer and every later draw is tested against it. With this state dropped those draws
    * painted over the whole render target — the scissor only covers the rectangular subset. */
   uint32_t stencil_flags;
   struct infinigpu_stencil_face stencil_front;
   struct infinigpu_stencil_face stencil_back;
   /* ABI 0.33 — the wire's ForwardedCmdListTail.raster_flags2. `raster_flags` has been full since ABI
    * 0.21 (bits 4-29 are the blend equation, 30 BLEND_CUSTOM, 31 DEPTH_CLAMP), so rasterizerDiscard,
    * the primitive-restart PIPELINE bit and the 2-bit line mode needed a word of their own rather than
    * a re-encoding that would have moved every field already on it. */
   uint32_t raster_flags2;
};

/* A dummy pipeline cache (we never cache — SPIR-V is forwarded, not compiled). */
struct infinigpu_pipeline_cache {
   struct vk_object_base base;
};

/* ---- Descriptors (Phase-2c textures/UBO) — the guest half of forwarded textures ----
 * The ICD doesn't run shaders, so a descriptor set is just a capture of the resources bound to it
 * (a sampled image + sampler for now). At submit, the bound set's image RGBA8 pixels are read from
 * its host-mapped memory and forwarded in the command list; the host binds them through its own
 * descriptor set. Descriptor-set LAYOUTs (runtime `vk_descriptor_set_layout`) and samplers carry no
 * driver state beyond the sampler's filter/address mode. */
struct infinigpu_sampler {
   struct vk_sampler vk;   /* MUST be first (runtime base) */
   bool linear;            /* magFilter == VK_FILTER_LINEAR */
   /* PER-FILTER SPLIT (ABI 0.29). minFilter used to be read nowhere: `linear` alone drove both
    * filters host-side, so the ordinary GL pairing (MIN=LINEAR, MAG=NEAREST) and its inverse were
    * replayed with the wrong filter on the axis that matters — aliasing on every minified texture.
    * mipmapMode is still deliberately not captured: every image this driver creates has
    * mipLevels == 1, so no sampler here ever selects between levels. */
   bool linear_min;        /* minFilter == VK_FILTER_LINEAR */
   /* PER-AXIS WRAP (ABI 0.21). This used to capture addressModeU ALONE and the wire carried one repeat
    * bit for the whole sampler, so a (REPEAT_s, CLAMP_TO_EDGE_t) sampler repeated T as well — Cogl's
    * wrap-modes conformance case. addressModeW is deliberately not captured: every infinigpu image is
    * VK_IMAGE_TYPE_2D and every sampled view VK_IMAGE_VIEW_TYPE_2D, so no sampler here ever evaluates
    * an R coordinate and the host mirrors U onto W to keep the VkSampler well-defined. */
   bool repeat;            /* addressModeU == VK_SAMPLER_ADDRESS_MODE_REPEAT */
   bool clamp_to_border;   /* addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER (ABI 0.15) */
   bool repeat_v;          /* addressModeV == VK_SAMPLER_ADDRESS_MODE_REPEAT (ABI 0.21) */
   bool clamp_to_border_v; /* addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER (ABI 0.21) */
   uint32_t border;        /* INFINIGPU_SAMPLER_BORDER_* preset (ABI 0.15); one per sampler, not per axis */
   /* CUSTOM BORDER COLOUR (ABI 0.33). Meaningful only when `border` is
    * INFINIGPU_SAMPLER_BORDER_CUSTOM, which vkCreateSampler sets when the app chains a
    * VkSamplerCustomBorderColorCreateInfoEXT whose colour is not one of the three standard presets.
    *
    * It had to be captured because the ICD ADVERTISES VK_EXT_custom_border_color with
    * .customBorderColors and .customBorderColorWithoutFormat true, while every custom colour used to
    * degrade to opaque black — an app that asked for a white or coloured border got black at every
    * clamped edge with no diagnostic. GL reaches this through glTexParameterfv(GL_TEXTURE_BORDER_COLOR),
    * which zink forwards verbatim for any value outside the presets. */
   float border_color[4];
};

/* Dynamic bindings consume one metadata record each and are also bounded by the per-type limits the
 * physical device advertises. Keep all three values shared so support queries cannot promise a layout
 * that creation would truncate. */
#define INFINIGPU_MAX_SET_DYNAMIC_UBOS 8
#define INFINIGPU_MAX_SET_DYNAMIC_SSBOS 1
#define INFINIGPU_MAX_SET_DYNAMIC \
   (INFINIGPU_MAX_SET_DYNAMIC_UBOS + INFINIGPU_MAX_SET_DYNAMIC_SSBOS)

/* One DYNAMIC binding a layout declares. `vkCmdBindDescriptorSets` consumes `pDynamicOffsets` in a
 * fixed order — set order, then ASCENDING BINDING NUMBER, then array element — and that order is a
 * property of the LAYOUT, not of what happens to have been written into a set. A set that never had
 * its dynamic binding written still consumes its offsets, so resolving the order from the written
 * slots alone would shift every later offset onto the wrong buffer. Hence the layout records it. */
struct infinigpu_layout_dynamic {
   uint32_t binding;
   uint32_t count;   /* descriptorCount — each array element consumes one offset */
   bool ssbo;        /* STORAGE_BUFFER_DYNAMIC; else UNIFORM_BUFFER_DYNAMIC */
};

/* How many sampled textures ONE forwarded draw carries, across every bound set.
 *
 * 32 is not a round number: OpenGL 3.1 requires GL_MAX_TEXTURE_IMAGE_UNITS >= 16 in the fragment
 * stage and 16 more in the vertex stage, so 32 is the combined minimum a GL 3.1 driver must honour —
 * and the advertised `maxDescriptorSetSampledImages` says exactly this number
 * (infinigpu_physical_device.c). It was 8, which is what the gather silently truncated a material
 * shader to; the limits block meanwhile advertised 1024. Raising the implementation is the only way
 * to close that gap: under-advertising forfeits GL 3.1, which is this stack's target. */
#define INFINIGPU_MAX_SET_TEXTURES 32

/* How many uniform buffers one forwarded draw carries, across every bound set. Defined here because
 * descriptor-layout storage also needs the cap; the detailed rationale accompanies the UBO records. */
#define INFINIGPU_MAX_SET_UBOS 32

/* Every wire-representable binding's declared type and array size. Writes and descriptor copies may
 * spill across consecutive bindings; copies additionally omit descriptorType entirely, so the source
 * layout is the only authoritative place to recover it. */
struct infinigpu_layout_binding {
   uint32_t binding;
   uint32_t count;   /* descriptorCount the layout declared for it; never 0 (0 is not recorded) */
   VkDescriptorType type;
   /* Index into descriptor_set_layout::immutable_samplers, or UINT32_MAX for a mutable sampler. */
   uint32_t immutable_sampler_offset;
};

/* Images + UBOs + the one SSBO are the maximum distinct bindings one set can forward. */
#define INFINIGPU_MAX_SET_BINDINGS \
   (2 * INFINIGPU_MAX_SET_TEXTURES + INFINIGPU_MAX_SET_UBOS + 1)

#define INFINIGPU_DESCRIPTOR_POOL_TYPE_COUNT 7

struct infinigpu_descriptor_set_layout {
   struct vk_descriptor_set_layout vk;  /* MUST be first (runtime base, ref-counted) */
   /* Number of descriptors of each wire-supported type consumed when one set is allocated. This is
    * independent of the compact binding metadata below, which may hit its representational cap. */
   uint64_t pool_descriptors[INFINIGPU_DESCRIPTOR_POOL_TYPE_COUNT];
   /* The layout's dynamic bindings, SORTED ASCENDING by binding number — the exact order
    * `pDynamicOffsets` is consumed in. Empty for the overwhelmingly common all-static layout. */
   struct infinigpu_layout_dynamic dynamic[INFINIGPU_MAX_SET_DYNAMIC];
   uint32_t dynamic_count;
   /* Every supported binding, SORTED ASCENDING. Besides spill boundaries, this records the descriptor
    * type that VkCopyDescriptorSet deliberately does not repeat. */
   struct infinigpu_layout_binding bindings[INFINIGPU_MAX_SET_BINDINGS];
   uint32_t binding_count;
   /* At most one immutable sampler per wire texture slot can affect a forwarded draw. Vulkan requires
    * these sampler objects to remain valid for the layout's lifetime. */
   struct infinigpu_sampler *immutable_samplers[INFINIGPU_MAX_SET_TEXTURES];
   uint32_t immutable_sampler_count;
};

struct infinigpu_descriptor_pool {
   struct vk_object_base base;
   struct list_head sets;   /* infinigpu_descriptor_set::link — freed on reset/destroy */
   /* Descriptor sets are children of the pool's allocation domain. Keep a value copy because the
    * VkAllocationCallbacks structure passed to creation need not itself outlive the call. */
   VkAllocationCallbacks allocator;
   bool has_allocator;
   VkDescriptorPoolCreateFlags flags;
   uint32_t max_sets;
   uint32_t allocated_sets;
   uint64_t descriptor_capacity[INFINIGPU_DESCRIPTOR_POOL_TYPE_COUNT];
   uint64_t descriptor_used[INFINIGPU_DESCRIPTOR_POOL_TYPE_COUNT];
};

/* One uniform buffer bound in a descriptor set: the buffer + write offset/range + the dstBinding. A set
 * carries SEVERAL (e.g. zink's fixed-function VS reads an MVP matrix at binding 0 and the FS a colour
 * block at binding 4) — keeping only one collapses gl_Position, so they are stored per-binding. */
/* How many uniform buffers ONE forwarded draw carries, across every bound set.
 *
 * Same rule as INFINIGPU_MAX_SET_TEXTURES, from GL 3.1's GL_MAX_*_UNIFORM_BLOCKS >= 12 per stage:
 * the advertised per-stage limit must exceed 12 (st/mesa spends one binding on the default uniform
 * block), so 16 per stage and 32 combined clear it with the headroom that makes the gate safe rather
 * than exact. */
/* One uniform buffer as a DESCRIPTOR SET holds it: the bytes, already resolved.
 *
 * WHY THIS HOLDS NO `struct infinigpu_buffer *`. A descriptor set does not OWN what it names.
 * vkDestroyBuffer is legal while a set still holds a descriptor pointing at that buffer, provided no
 * submitted command uses that binding — and zink relies on it, leaving stale descriptors in bindings
 * the bound pipeline never reads. The record-time gather walks EVERY ubo of EVERY bound set, so it
 * dereferenced exactly those. That crashed a live GNOME session a second time, with the same shape as
 * the submit-time crash below one level up: `memcpy(dst, src=0x3e800000933, 16)` inside the encoder,
 * the buffer object long freed and its heap chunk reused, so `map` read back as two unrelated u32s.
 * The core is unambiguous about which object died — `set`, `binding` and `len` all came out clean, so
 * the descriptor set was intact and only the buffer under it was gone.
 *
 * The resolve therefore happens at vkUpdateDescriptorSets, the one moment Vulkan REQUIRES the buffer
 * to exist and be bound to memory (VUID-VkDescriptorBufferInfo-buffer-02998). What it yields stays
 * valid too: `map` is a persistent mapping of the VkDeviceMemory taken at BindBufferMemory, not a
 * transient vkMapMemory, so the pointer lives exactly as long as the descriptor may legally be used.
 * Everything downstream is then pure arithmetic — no path dereferences a foreign object again. */
struct infinigpu_desc_ubo {
   const uint8_t *base;   /* map + the write's offset; NULL ⇒ this slot yields no bytes */
   uint32_t avail;        /* bytes from `base` to the end of the buffer (saturated at UINT32_MAX) */
   /* What the write asked for. 0 spells VK_WHOLE_SIZE — "to the end of `avail`" — which is
    * unambiguous because a real VkDescriptorBufferInfo::range may never be 0. */
   uint32_t range;
   uint32_t binding;
   /* UNIFORM_BUFFER_DYNAMIC: `base` is the write's base and the per-bind offset from
    * CmdBindDescriptorSets is added on top at capture time. False for the plain UNIFORM_BUFFER. */
   bool dynamic;
};

/* One uniform buffer as a SEGMENT SNAPSHOT holds it: the bytes, already resolved.
 *
 * WHY THIS IS NOT `struct infinigpu_desc_ubo`. That type is a REFERENCE — a `struct infinigpu_buffer *`
 * plus an offset/range to be interpreted later. A snapshot that stored one dereferenced that pointer at
 * SUBMIT time, milliseconds after capture, to read `->map` and `->total_size`. It crashed a live GNOME
 * session: `memcpy(dst, src=0xd901, 16)` in the gather, because the buffer object had been recycled in
 * between and its `map` field now held whatever the allocator left there. `map` was non-NULL and
 * `total_size` compared greater than the offset, so every validity check the gather performs passed on
 * garbage — the checks can only test the CONTENTS of a struct they have already been handed, never
 * whether it is still a buffer.
 *
 * The fix is the invariant the snapshot was introduced for and already applies to textures (which hold
 * a resolved VkImage + swizzle, not a `struct infinigpu_image_view *`): a snapshot holds VALUES. The
 * validity/clamp logic moves to capture, where the set and the buffer are both live by construction,
 * and submit consumes a plain pointer+length it does not have to trust. What remains is the mapping
 * itself staying valid from record to submit — the same, far narrower requirement the vertex and index
 * data have always had. */
struct infinigpu_snap_ubo {
   const uint8_t *data;   /* buffer->map + write offset, already range-checked */
   uint32_t len;          /* clamped to the bytes actually mapped past that offset; never 0 */
   uint32_t binding;
   uint32_t set;
};

/* One sampled texture bound in a descriptor set: its image + sampler + the dstBinding the sampled image
 * was written at (image@binding, sampler@binding+1). A real material shader binds several. */
struct infinigpu_desc_texture {
   struct infinigpu_image_view *image;
   struct infinigpu_sampler *sampler;
   uint32_t binding;
   /* Array index inside `binding` — the `i` in `sampler2D tex[N]` (ABI 0.35). A set's slots are keyed
    * by the PAIR, because a descriptor array puts several textures at ONE binding and keying by
    * binding alone made every element but the first overwrite the same slot. Zero for the ordinary
    * non-array descriptor, which is what makes it the same value the wire carried before 0.35. */
   uint32_t element;
};

struct infinigpu_descriptor_set {
   struct vk_object_base base;
   struct list_head link;                 /* in its pool's `sets` list */
   struct infinigpu_descriptor_pool *pool;
   /* Phase-2c multi-texture: the sampled images bound here (empty ⇒ untextured). Each carries its own
    * dstBinding, and since ABI 0.19 that (set, binding) is forwarded WITH the texture — the host binds
    * it there instead of deriving tex_binding + 2i from its position in the submit. */
   struct infinigpu_desc_texture textures[INFINIGPU_MAX_SET_TEXTURES];
   uint32_t texture_count;
   /* Phase-2c uniform buffers bound here (ubo_count == 0 ⇒ none). Each is keyed by its dstBinding so a
    * VS-UBO (MVP@0) and an FS-UBO (colour@4) both survive. All are forwarded (ABI 0.14 multi-UBO).
    * Held as resolved bytes, never as a buffer reference — see `struct infinigpu_desc_ubo`. */
   struct infinigpu_desc_ubo ubos[INFINIGPU_MAX_SET_UBOS];
   uint32_t ubo_count;
   /* Phase-2c read-only storage buffer bound here (ssbo_base == NULL ⇒ none). Composes with the UBO +
    * textures in the same set at a distinct binding. Resolved at write time and clamped at capture on
    * the same rules as the UBOs above; forwarded as bytes (no writeback). */
   const uint8_t *ssbo_base;
   uint32_t ssbo_avail;
   uint32_t ssbo_range;                   /* 0 ⇒ VK_WHOLE_SIZE, as for a UBO */
   uint32_t ssbo_binding;                 /* dstBinding the SSBO was written at */
   bool ssbo_dynamic;                     /* STORAGE_BUFFER_DYNAMIC — see infinigpu_desc_ubo::dynamic */
   /* The layout this set was allocated with, referenced for the set's lifetime. Read at bind time for
    * its dynamic-binding order (see infinigpu_layout_dynamic); NULL only if allocation was handed no
    * layout, which the spec does not allow but which costs nothing to tolerate. */
   struct infinigpu_descriptor_set_layout *layout;
};

/* ---- What a draw segment's bound sets RESOLVED to (item-6 gate 6, texture aliasing) ----
 * A segment captures its state when it OPENS (record time), but the texture/UBO/SSBO gather ran at
 * SUBMIT time by walking `bound_desc_sets` and reading each set's CURRENT contents. A set POINTER is a
 * MUTABLE reference: zink rewrites and recycles set objects aggressively (measured live: 1852 binds
 * over 304 distinct set pointers, one pointer reused 40 times), so by submit a set may already have
 * been rebuilt for a LATER draw — the segment then gathered someone else's resources. That is how the
 * wallpaper's full-screen quad came to sample the 512x512 icon atlas (a magnified Firefox icon over the
 * whole screen). A segment therefore snapshots VALUES here: the images/buffers the sets pointed at when
 * the segment opened, in the exact order submit forwards them. */
/* WHY THESE TWO ARE POINTERS WHEN `struct infinigpu_snap_ubo` IS VALUES. Do not "fix" this by copying
 * that type's approach onto it — the two rest on different things and only one of them can hold values.
 *
 * An image CANNOT be resolved to bytes, because the gather deliberately MUTATES it at submit: the host
 * blob `res_id` is cached on the image, and that cache is what lets an 8 MiB window texture ride by
 * reference instead of blowing the 1 MiB contiguous-DMA cap. The object itself is load-bearing, not
 * just its contents.
 *
 * What makes holding it safe is a real Vulkan guarantee rather than a hope about allocator behaviour:
 * an app must not destroy an image or sampler a recorded command buffer references, and since A116 the
 * gather only ever records descriptors the bound pipeline's SPIR-V DECLARES — which is exactly the set
 * the spec makes that promise about. Before A116 this rested on the promise applying to descriptors
 * nothing declared, which it does not, and that is precisely how the UBO pointer next door came to
 * reference a freed mapping twice.
 *
 * If a crash ever does implicate these, the answer is a keep-alive reference taken at capture and
 * released after submit — NOT a value copy. */
struct infinigpu_bound_texture {
   struct infinigpu_image *image;      /* the view's image, resolved at capture; NULL ⇒ image-less slot */
   struct infinigpu_sampler *sampler;  /* NULL ⇒ the host's default sampler state */
   uint32_t set;                       /* the (set, binding, element) this array index reflects onto */
   uint32_t binding;
   /* ABI 0.35: the array index inside `binding`. Part of the identity, not a detail of it — a
    * descriptor array puts several textures at ONE binding, so (set, binding) alone stopped being a
    * key the moment arrays were carried. It is also memcmp'd by infinigpu_state_differs, so swapping
    * which element a shader samples splits the segment like any other state change. */
   uint32_t element;
   /* ABI 0.20: the VIEW's packed tex_swizzle word, resolved at capture alongside its image (0 ⇒
    * identity). The snapshot deliberately keeps values rather than the view pointer, and the swizzle is
    * a value the view owns — capturing only `image` is exactly how the swizzle used to be lost between
    * the descriptor write and the submit-time gather. It is also part of what
    * infinigpu_state_differs memcmp's, so rebinding the SAME image through a differently-swizzled view
    * splits the segment instead of drawing with the previous view's channels. */
   uint32_t swizzle;
};

struct infinigpu_desc_snapshot {
   /* The sampled images across every bound set, ALREADY sorted by (set, binding). Since ABI 0.19 that
    * pair is forwarded WITH each texture and the host binds by it, so the order is only for a stable,
    * diffable journal + a predictable drop at the cap — it is no longer the routing contract it was
    * (forwarded texture i → the i-th shader-declared sampler, which mis-bound everything after the
    * first texture the pipeline didn't sample). An image-less slot is KEPT: it forwards a 1x1 white
    * placeholder at its own (set, binding) instead of leaving that sampler to stale host state. */
   struct infinigpu_bound_texture textures[INFINIGPU_MAX_SET_TEXTURES];
   uint32_t texture_count;
   /* The uniform buffers across every bound set, flattened in (set index, slot) order — the order the
    * gather walked them in. RESOLVED TO BYTES here, not to a buffer reference: see
    * `struct infinigpu_snap_ubo`. An unusable slot is dropped at capture rather than carried and
    * skipped at submit, because after the resolve "unusable" is decidable exactly where the buffer is
    * still known to be alive. The forwarded count is unchanged — submit skipped those slots anyway. */
   struct infinigpu_snap_ubo ubos[INFINIGPU_MAX_SET_UBOS];
   uint32_t ubo_count;
   /* The wire carries exactly ONE storage buffer, so the first bound set holding one wins. Resolved to
    * bytes for the same reason as the UBOs above; `ssbo_len == 0` ⇒ none usable. */
   const uint8_t *ssbo_data;
   uint32_t ssbo_len;
   uint32_t ssbo_binding;
};

/* A deferred image->buffer copy, executed at submit AFTER the draw so the host
 * writeback is already in the image's memory. Supports the common readback case. */
#define INFINIGPU_INIT_COPIES 64   /* a compositor damages hundreds of boxes per frame; it grows */
struct infinigpu_pending_copy {
   struct infinigpu_image *src;
   struct infinigpu_buffer *dst;
   uint64_t buffer_offset;
   uint32_t buffer_row_length;  /* in texels; 0 => tightly packed (== image width) */
   VkOffset3D image_offset;
   VkExtent3D image_extent;
};

/* A deferred buffer->image copy (texture UPLOAD), executed at submit BEFORE the draw so a sampled
 * texture staged in a buffer is present in the image's (LINEAR-packed) memory when the forwarded
 * draw reads it. The mirror of infinigpu_pending_copy. */
#define INFINIGPU_INIT_UPLOADS 32   /* compositor texture/glyph uploads per frame; it grows */
struct infinigpu_pending_upload {
   struct infinigpu_buffer *src;
   struct infinigpu_image *dst;
   uint64_t buffer_offset;
   uint32_t buffer_row_length;  /* in texels; 0 => tightly packed (== image width) */
   VkOffset3D image_offset;
   VkExtent3D image_extent;
};

/* A deferred image->image copy (vkCmdCopyImage2), executed at submit AFTER the draw. The common
 * compositor pattern is "render X → copy X→Y → sample Y later", so X's guest memory must already
 * hold the host DMA-writeback before the copy reads it. A CPU blit between two LINEAR images'
 * host-mapped rows. Without this the destination texture stays ZERO and the composite samples black
 * (item-6 gate 6). */
#define INFINIGPU_INIT_IMAGE_COPIES 16
struct infinigpu_pending_image_copy {
   struct infinigpu_image *src;
   struct infinigpu_image *dst;
   VkOffset3D src_offset;
   VkOffset3D dst_offset;
   VkExtent3D extent;       /* DESTINATION extent */
   /* SOURCE extent. Equal to `extent` for vkCmdCopyImage2 (a copy never scales); it differs only for
    * vkCmdBlitImage2, which is the same operation plus a resample. One struct serves both so the
    * submit-time runner and the record-order op list stay single-path. */
   VkExtent3D src_extent;
   bool filter_linear;      /* vkCmdBlitImage2's VK_FILTER_LINEAR — see infinigpu_run_image_copy */
};

/* One recorded draw (CmdDraw / CmdDrawIndexed) with the dynamic viewport + scissor in effect. Both are
 * PER-DRAW state (a clip rect changes between draws of one pass), so they are captured here rather than
 * in the segment snapshot — they must never split a segment. */
/* ---- VkQueryPool ----
 * Results are derived from the recorded command stream rather than measured on the host; see
 * infinigpu_query.c for exactly which query types that is EXACT for and which are approximated.
 * `words` is the number of uint64 counters one query occupies, which for pipeline statistics is
 * the popcount of the requested statistic mask (Vulkan writes them in ascending bit order). */
struct infinigpu_query_pool {
   struct vk_object_base base;
   VkQueryType type;
   VkQueryPipelineStatisticFlags stats;
   uint32_t words;
   uint32_t count;
   uint64_t *values;          /* count * words, allocated with the pool */
   bool *available;           /* count entries: has this query been ended since its reset? */
};

struct infinigpu_cmd_buffer;
void infinigpu_query_count_draw(struct infinigpu_cmd_buffer *cmd, VkPrimitiveTopology topo,
                                uint32_t vertices, uint32_t instances);

struct infinigpu_draw {
   uint32_t count;            /* vertexCount (non-indexed) or indexCount (indexed) */
   uint32_t instance_count;
   uint32_t first;           /* firstVertex or firstIndex */
   /* vkCmdDraw's firstInstance. Only meaningful when some binding is per-instance, which is why it was
    * never recorded before; GSK uses it as the INDEX OF THE OP being drawn, so dropping it collapses
    * every operation in a frame onto the first one. */
   uint32_t first_instance;
   int32_t vertex_offset;    /* CmdDrawIndexed vertexOffset (0 for non-indexed) */
   bool indexed;
   float viewport[4];        /* (x,y,w,h); w == 0 ⇒ host uses the full render target */
   /* ABI 0.22: VkViewport::minDepth/maxDepth (glDepthRange) in effect for this draw. `has_depth_range`
    * is false only when no vkCmdSetViewport has been recorded, in which case the wire field is ABSENT
    * and the host uses (0.0, 1.0). PER-DRAW like the viewport rect and the scissor — a
    * vkCmdSetViewport between two draws does not split a segment, so two draws in ONE submit may
    * carry different ranges, which is exactly what Cogl's depth-test does. */
   float depth_range[2];
   bool has_depth_range;
   /* (x,y,w,h) clip rect; w == 0 ⇒ NO scissor, host clips to the full render target — the same
    * "zero means full frame" convention viewport[2] uses, so an unset rect is today's behaviour.
    * Cogl enables GL_SCISSOR_TEST for every non-empty clip stack and its bounding box is correct even
    * when the region also needs stencil, so dropping it let clipped content bleed (item-6). */
   int32_t scissor[4];
   /* ABI 0.34: this draw's VERTEX COUNT comes from a transform-feedback counter, not from `count` —
    * vkCmdDrawIndirectByteCountEXT. Its parameters are in the command buffer's `xfb_indirect` array,
    * which names this draw by index. `count` is 0 for such a draw and must not be used. */
   bool indirect_byte_count;
};

/* A snapshot of ONE render pass's forward-relevant state, captured at CmdEndRendering. A command
 * buffer can contain many render passes (a compositor renders each offscreen FBO — the dock, the top
 * bar, a window — then the final scanout composite, all in ONE cmdbuf). The old model kept only the
 * LAST color attachment + all draws mashed together, so every offscreen render was silently dropped
 * and the composite sampled empty textures (item-6 black desktop). Each pass now snapshots its own
 * target + bound state; draws stay in the shared cmd->draws[] and are referenced by [draw_start,
 * +draw_count). At submit, each pass is forwarded to its OWN attachment in record order, so an
 * offscreen FBO is rendered + DMA'd back to guest RAM BEFORE the composite that samples it. */
/* One colour attachment beyond attachment 0, as the recorder captures it. The res_id is resolved at
 * SUBMIT time (the image's memory may not be registered yet when the pass opens), so this holds the
 * view and its load-op and nothing else — the per-attachment blend equation and write mask come from
 * the BOUND PIPELINE (`infinigpu_pipeline::att_blend_flags`), which is where attachment 0's come from
 * too, and a pass may well be opened before any pipeline is bound. */
struct infinigpu_extra_color_att {
   struct infinigpu_image_view *view;
   VkClearColorValue clear_value;
   bool has_clear;
};

#define INFINIGPU_INIT_RENDER_PASSES 16
struct infinigpu_render_pass {
   struct infinigpu_image_view *color_att;
   /* ABI 0.32: colour attachments 1..N-1 of this segment, and how many there are. `0` ⇒ a
    * single-target segment, which is every pass a compositing desktop records. */
   struct infinigpu_extra_color_att extra_color[INFINIGPU_MAX_COLOR_ATT - 1];
   uint32_t extra_color_count;
   VkRect2D render_area;
   VkClearColorValue clear_value;
   bool has_clear;
   /* ABI 0.20: the rect the pending clear covers. A zero extent means the WHOLE render area — the
    * loadOp=CLEAR shape, and what every clear meant before rects existed. A smaller rect rides the wire
    * as ForwardedCmdListTail.clear_* and the host replays it as a real vkCmdClearAttachments inside the
    * render pass, because the load-op is all-or-nothing and cannot express it. */
   VkRect2D clear_rect;
   /* PASS RESIDENCY (ABI 0.18) — where this SEGMENT sits inside the guest render pass it was cut out
    * of. A pass is split on every state change, so the segment count tracks STATE CHANGES, not damage
    * (the top bar is 11 draws in one pass ⇒ 11 submits). Telling the host the boundaries lets it keep
    * ONE resident target for the whole pass: read the target out of guest RAM only at `first_in_pass`,
    * DMA it back only at `last_in_pass`. A pass forwarded as a single segment sets BOTH, which is the
    * pre-0.18 shape (read + write back every submit) — the fail-safe default everywhere.
    * They are deliberately NOT part of infinigpu_state_differs: position is not bound state, and a
    * segment must never split because of it. */
   bool first_in_pass;
   bool last_in_pass;
   struct infinigpu_pipeline *bound_pipeline;
   uint32_t draw_start;                          /* first draw's index into cmd->draws[] */
   uint32_t draw_count;                          /* draws belonging to this pass */
   uint32_t draw_vertex_count;
   struct infinigpu_buffer *vbuf;
   uint64_t vbuf_offset;
   struct infinigpu_buffer *vbufs[INFINIGPU_MAX_VBINDINGS];
   uint64_t vbuf_offsets[INFINIGPU_MAX_VBINDINGS];
   uint32_t vbuf_strides[INFINIGPU_MAX_VBINDINGS];
   struct infinigpu_buffer *ibuf;
   uint64_t ibuf_offset;
   uint32_t index_type;
   bool has_dyn_viewport;
   float dyn_viewport[4];
   uint32_t dyn_set_mask;
   uint32_t dyn_cull_mode;
   VkFrontFace dyn_front_face;
   VkBool32 dyn_depth_test;
   VkBool32 dyn_depth_write;
   VkCompareOp dyn_depth_compare;
   VkPrimitiveTopology dyn_topology;
   VkBool32 dyn_primitive_restart;
   float dyn_blend_constants[4];                 /* ABI 0.21 */
   /* ABI 0.33 stencil + rasterizer discard. Snapshotted like every other dynamic state: the wire
    * carries ONE stencil block per submit, so a glStencilFunc/glStencilOp change between two draws
    * must split the segment or the later draws would test against the earlier value. */
   VkBool32 dyn_stencil_test;
   struct infinigpu_stencil_face dyn_stencil_front;
   struct infinigpu_stencil_face dyn_stencil_back;
   VkBool32 dyn_raster_discard;
   /* DEPTH RESIDENCY (ABI 0.21): this segment must LOAD the host's depth attachment rather than clear
    * it. True when the guest pass opened with pDepthAttachment->loadOp != CLEAR, and ALWAYS for a
    * pass's second and later segments — a pass's depth clear belongs to its first segment exactly like
    * its colour clear, so a later segment that cleared would wipe what the earlier ones depth-wrote.
    * Rides the wire as depth_flags::LOAD; the host honours it only while it still holds that target's
    * depth image, else it clears. */
   bool depth_load;
   /* STENCIL RESIDENCY (ABI 0.33) — the stencil half of `depth_load`, and a SEPARATE field for the
    * same reason its wire bit is separate from depth_flags::LOAD: a Cogl clip writes stencil in one
    * batch and tests it in a later one without caring about depth, so the two aspects genuinely carry
    * independent load-ops in the guest render pass. Folding them would make a depth-clearing pass
    * silently discard a clip that is still live. */
   bool stencil_load;
   uint32_t push_const_len;
   uint8_t push_const[INFINIGPU_MAX_PUSH_CONST];
   struct infinigpu_descriptor_set *bound_desc_sets[INFINIGPU_MAX_BOUND_SETS];
   /* What those sets resolved to WHEN THIS SEGMENT WAS CAPTURED — the resources submit actually
    * forwards. The set pointers above are kept for the load-pass/trace paths, but they are a reference
    * to state that moves; this is the value. */
   struct infinigpu_desc_snapshot desc_snap;
};

/* ---- ONE ordered list of the deferred work a command buffer recorded ----
 *
 * Uploads, render-pass segments, image->buffer copies and image->image copies each live in their own
 * array above, and submit used to replay them in THREE PHASES: ALL uploads, then ALL passes, then ALL
 * copies. That INVERTS any intra-frame copy->sample dependency, and real content has them. mutter's
 * shell-blur-effect paint_background() builds a clutter_blit_node whose SOURCE is the partially-
 * composited stage framebuffer, blits it into `background_fb`, and the blur/brightness passes that
 * SAMPLE background_fb are recorded immediately after in the SAME command buffer (BACKGROUND mode
 * cannot cache its result, so the lock screen re-blits every frame). Phase-ordered replay ran that
 * blur BEFORE the blit that feeds it, so it sampled a background_fb nobody had written yet. And
 * CmdPipelineBarrier2 is a no-op here (a synchronous single-submit driver has nothing to order), so
 * the barrier the app dutifully records cannot rescue the order either — the ORDER ITSELF is the
 * thing that has to be recorded.
 *
 * An entry is just (kind, index of the entry the recorder appended to that kind's array): every
 * operation keeps its existing implementation, the list only says WHEN each one runs. Capacity is the
 * SUM of the four caps and exactly one op is appended per array append, so the list can never overflow
 * before the array it points into does — the guard in infinigpu_record_op is belt-and-braces. */
enum infinigpu_op_kind {
   INFINIGPU_OP_UPLOAD = 0,   /* uploads[]      — buffer->image (texture upload)   */
   INFINIGPU_OP_PASS,         /* passes[]       — one forwarded render-pass segment */
   INFINIGPU_OP_COPY,         /* copies[]       — image->buffer (readback)          */
   INFINIGPU_OP_IMAGE_COPY,   /* image_copies[] — image->image                      */
};

struct infinigpu_op {
   uint32_t index;   /* index into the array named by `kind` */
   uint8_t kind;     /* enum infinigpu_op_kind */
};

/* First allocation for the record-order list: one entry per operation the four arrays above can hold
 * without growing, so a frame that fits their initial sizes fits this too. It grows with them. */
#define INFINIGPU_INIT_OPS (INFINIGPU_INIT_UPLOADS + INFINIGPU_INIT_RENDER_PASSES + \
                           INFINIGPU_INIT_COPIES + INFINIGPU_INIT_IMAGE_COPIES)

/* ---- VkCommandBuffer: direct-record model (no enqueue/replay) ---- */
struct infinigpu_cmd_buffer {
   struct vk_command_buffer vk;  /* MUST be first */
   struct infinigpu_device *device;

   /* accumulated recording state */
   struct infinigpu_pipeline *bound_pipeline;   /* CmdBindPipeline */
   struct infinigpu_image_view *color_att;      /* CmdBeginRendering color attachment 0 */
   /* Explicit dynamic-rendering bracket state. Segment/pass fields alone cannot distinguish an empty
    * active pass from no pass, so lifecycle validation must not infer this from `seg_open`. */
   bool rendering_active;
   /* ABI 0.32: pColorAttachments[1..N-1] of the OPEN pass, captured at CmdBeginRendering and copied
    * into each segment it produces. Zero count ⇒ single-target, the pre-0.32 shape. */
   struct infinigpu_extra_color_att extra_color[INFINIGPU_MAX_COLOR_ATT - 1];
   uint32_t extra_color_count;
   VkRect2D render_area;
   VkClearColorValue clear_value;               /* pColorAttachments[0].clearValue (LOAD_OP_CLEAR) */
   bool has_clear;
   /* The rect that clear covers (ABI 0.20); zero extent ⇒ the whole render area. Set to the full area
    * by a loadOp=CLEAR and to the scissor box by vkCmdClearAttachments. */
   VkRect2D clear_rect;
   /* DEPTH RESIDENCY (ABI 0.21): does the CURRENT pass want its depth attachment preserved? Set at
    * CmdBeginRendering from pDepthAttachment->loadOp, then latched TRUE once this pass's first segment
    * has consumed the clear — mirroring how `has_clear` is consumed by the first segment. Also the slot
    * infinigpu_load_pass copies the segment's value into for the submit encoder. */
   bool depth_load;
   /* STENCIL RESIDENCY (ABI 0.33) — the stencil half of `depth_load`, and a SEPARATE field for the
    * same reason its wire bit is separate from depth_flags::LOAD: a Cogl clip writes stencil in one
    * batch and tests it in a later one without caring about depth, so the two aspects genuinely carry
    * independent load-ops in the guest render pass. Folding them would make a depth-clearing pass
    * silently discard a clip that is still live. */
   bool stencil_load;
   /* The pass-position of the segment currently LOADED for submit (infinigpu_load_pass copies them out
    * of the recorded segment; infinigpu_forward_current_pass stamps them onto the wire). Both start
    * true so the no-recorded-pass fallback path — which never loads a segment — forwards its single
    * submit as a whole pass, i.e. exactly today's read-and-write-back-every-submit behaviour. */
   bool first_in_pass;
   bool last_in_pass;
   uint32_t draw_vertex_count;                  /* last CmdDraw vertexCount (bufferless fallback path) */
   uint32_t draw_count;                         /* number of draws recorded (entries in draws[]) */

   /* Phase-2b bound geometry + the multi-draw list. Vertex buffers are captured per binding (zink binds
    * each GL attribute to its own binding), then gathered at submit. `vbuf`/`vbuf_offset` alias binding 0
    * so the trace + the has-vertex-buffer decision keep reading it. `vbuf_strides[b]` is the dynamic
    * per-binding stride from CmdBindVertexBuffers2's pStrides (0 ⇒ use the pipeline's binding_stride[b]). */
   struct infinigpu_buffer *vbuf;               /* CmdBindVertexBuffers2 binding 0 (alias of vbufs[0]) */
   uint64_t vbuf_offset;
   struct infinigpu_buffer *vbufs[INFINIGPU_MAX_VBINDINGS];
   uint64_t vbuf_offsets[INFINIGPU_MAX_VBINDINGS];
   uint32_t vbuf_strides[INFINIGPU_MAX_VBINDINGS];
   struct infinigpu_buffer *ibuf;               /* CmdBindIndexBuffer2 */
   uint64_t ibuf_offset;
   uint32_t index_type;                         /* INFINIGPU_INDEX_TYPE_U16 / _U32 */
   bool has_dyn_viewport;
   float dyn_viewport[4];                       /* last CmdSetViewport viewport 0 (x,y,w,h) */
   /* Last CmdSetViewport viewport 0's minDepth/maxDepth (ABI 0.22). Gated by has_dyn_viewport rather
    * than its own flag: a VkViewport ALWAYS carries both, so the two facts are never independent. */
   float dyn_depth_range[2];
   /* Last CmdSetScissor scissor 0 (x,y,w,h). Sampled into each recorded draw (like the viewport), NOT
    * into the segment snapshot: it is per-draw state and must not force a segment split. */
   bool has_dyn_scissor;
   int32_t dyn_scissor[4];

   /* Extended-dynamic-state values the app set via vkCmdSet* (EDS1, core 1.3). `dyn_set_mask` is which
    * (INFINIGPU_DYN_*) have been set on this recording; the values are consulted at submit ONLY for the
    * states the bound pipeline declared dynamic (pipeline->dynamic_mask). Reset in CmdBufferBegin. */
   uint32_t dyn_set_mask;
   uint32_t dyn_cull_mode;                      /* VkCullModeFlags from vkCmdSetCullMode */
   VkFrontFace dyn_front_face;                  /* vkCmdSetFrontFace */
   VkBool32 dyn_depth_test;                     /* vkCmdSetDepthTestEnable */
   VkBool32 dyn_depth_write;                    /* vkCmdSetDepthWriteEnable */
   VkCompareOp dyn_depth_compare;               /* vkCmdSetDepthCompareOp */
   VkPrimitiveTopology dyn_topology;            /* vkCmdSetPrimitiveTopology */
   VkBool32 dyn_primitive_restart;              /* vkCmdSetPrimitiveRestartEnable (ABI 0.30) */
   float dyn_blend_constants[4];                /* vkCmdSetBlendConstants (ABI 0.21) */
   /* ABI 0.33 stencil. The five setters are independent — TestEnable, Op (all four ops at once),
    * CompareMask, WriteMask and Reference each carry their own VK_DYNAMIC_STATE_*, and zink declares
    * the ones GL can change per draw — so each gets its own INFINIGPU_DYN_STENCIL_* bit rather than
    * one lumped "stencil is dynamic" flag. Every setter but TestEnable also takes a VkStencilFaceFlags
    * naming which face(s) it touches, which is why the two faces are stored separately here even
    * though GL only ever drives both together. */
   VkBool32 dyn_stencil_test;                   /* vkCmdSetStencilTestEnable */
   struct infinigpu_stencil_face dyn_stencil_front;
   struct infinigpu_stencil_face dyn_stencil_back;
   /* ABI 0.33: vkCmdSetRasterizerDiscardEnable. VK_TRUE means "produce no fragments at all" — the
    * state a transform-feedback-only pass is expressed with, and the one state in this group whose
    * omission ADDED geometry rather than losing it. */
   VkBool32 dyn_raster_discard;
   /* TRANSFORM FEEDBACK (ABI 0.34). `xfb_active` is the vkCmdBegin/EndTransformFeedbackEXT bracket:
    * only draws recorded inside it capture, which is exactly the guest semantics and what decides
    * whether this submit carries a capture at all. The buffers survive the bracket (Vulkan lets a
    * bind outlive one Begin/End pair), so they are cleared per command buffer, not per bracket. */
   bool xfb_active;
   /* True once any draw in this recording was inside a bracket — the submit-level answer, because a
    * segment is what the wire carries and a bracket may open and close inside one. */
   bool xfb_captured;
   struct infinigpu_xfb_buffer xfb_buffers[INFINIGPU_MAX_XFB_BUFFERS];
   struct infinigpu_xfb_buffer xfb_counters[INFINIGPU_MAX_XFB_BUFFERS];
   uint32_t xfb_indirect_count;
   struct infinigpu_xfb_indirect xfb_indirect[INFINIGPU_MAX_XFB_BUFFERS];
   /* Active query (vkCmdBeginQuery..vkCmdEndQuery). NULL when none is open. The primitive tally
    * accumulates in infinigpu_record_draw, so it counts exactly the draws inside the pair. */
   struct infinigpu_query_pool *query_pool;
   uint32_t query_index;
   /* Whether the active bracket came from the indexed EXT pair. This is distinct from stream 0:
    * indexed begin/end at stream 0 must not be closed accidentally by the plain end entrypoint. */
   bool query_indexed;
   /* The xfb vertex stream an INDEXED query named at begin (VK_EXT_transform_feedback); 0 for the
    * plain CmdBeginQuery, and the only stream this driver can answer for. */
   uint32_t query_stream;
   uint64_t query_prims;

   /* GROWN ON DEMAND (see infinigpu_recording_reserve). `draws_cap` is how many the current
    * allocation holds; INFINIGPU_INIT_DRAWS is the FIRST size, not a ceiling. */
   struct infinigpu_draw *draws;
   uint32_t draws_cap;
   uint32_t push_const_len;                      /* highest push-constant byte written */
   uint8_t push_const[INFINIGPU_MAX_PUSH_CONST]; /* CmdPushConstants payload (offset-placed) */

   /* Phase-2c: the descriptor sets bound on this recording, indexed BY SET NUMBER (the `firstSet` the
    * app bound them at). NULL ⇒ that slot is unbound. Submit gathers textures/UBOs/SSBO across every
    * occupied slot — see INFINIGPU_MAX_BOUND_SETS. */
   struct infinigpu_descriptor_set *bound_desc_sets[INFINIGPU_MAX_BOUND_SETS];

   /* The DYNAMIC offsets those binds carried, resolved onto the sets' own slots. Indexed
    * [set number][the set's ubos[] slot] and [set number] for the single SSBO, so the capture in
    * infinigpu_snapshot_descriptors can add them without re-deriving the consumption order. Zeroed for
    * every static binding, which is what an all-static layout leaves them as. They belong to the BIND,
    * not to the set: the same set bound twice with different offsets is two different reads, which is
    * the whole point of a dynamic descriptor. */
   uint32_t bound_dyn_ubo_off[INFINIGPU_MAX_BOUND_SETS][INFINIGPU_MAX_SET_UBOS];
   uint32_t bound_dyn_ssbo_off[INFINIGPU_MAX_BOUND_SETS];

   /* The resolved bindings the submit-time gather reads (infinigpu_sync.c). Loaded from the pass being
    * forwarded by infinigpu_load_pass; the no-render-pass fallback resolves the live sets into it. */
   struct infinigpu_desc_snapshot desc_snap;

   /* Texture uploads (buffer->image), run BEFORE the forwarded draw. */
   struct infinigpu_pending_upload *uploads;
   uint32_t upload_count;
   uint32_t uploads_cap;

   struct infinigpu_pending_copy *copies;
   uint32_t copy_count;
   uint32_t copies_cap;

   /* Image->image copies (vkCmdCopyImage2). */
   struct infinigpu_pending_image_copy *image_copies;
   uint32_t image_copy_count;
   uint32_t image_copies_cap;

   /* The RECORD-ORDER index over the four arrays above + passes[] — what submit actually replays.
    * See `struct infinigpu_op`: the arrays hold WHAT each operation does, this holds WHEN. */
   struct infinigpu_op *ops;
   uint32_t op_count;
   uint32_t ops_cap;

   /* The render passes recorded in THIS command buffer (one per CmdBeginRendering/EndRendering pair),
    * each forwarded to its own attachment at submit. `cur_pass_draw_start` marks where the in-progress
    * pass's draws begin in the shared draws[] list. Reset in BeginCommandBuffer. */
   struct infinigpu_render_pass *passes;
   uint32_t pass_count;
   uint32_t passes_cap;
   uint32_t cur_pass_draw_start;

   /* PASS RESIDENCY bookkeeping (ABI 0.18), both reset at every CmdBeginRendering:
    *   `pass_seg_first` — the passes[] index where THIS guest pass's segments begin, so
    *      CmdEndRendering can find the segment it just closed and stamp it `last_in_pass`;
    *   `pass_first_pending` — no segment of this pass has been emitted yet, so the next one opened
    *      is its FIRST (the one that reads the target out of guest RAM). */
   uint32_t pass_seg_first;
   bool pass_first_pending;

   /* Per-DRAW state segmentation (item-6 gate 6). Real content rebinds state between draws — GNOME's
    * top bar is 11 draws in ONE pass, each with its own vertex buffer + glyph atlas. Snapshotting once
    * per pass (at CmdEndRendering = the LAST state) forwarded 10 of those 11 draws with the wrong
    * bindings, so their attributes gathered as zeros/garbage and the FBO came out a flat colour (the
    * black desktop). Instead, a pass's draws are split into SEGMENTS of consecutive draws that share
    * byte-identical bound state: `seg_state` is captured at the segment's FIRST draw — the state those
    * draws actually used — and is what the segment forwards. `seg_state.draw_start` marks the segment's
    * first draw; its draw_count is filled in when the segment closes. */
   bool seg_open;
   struct infinigpu_render_pass seg_state;
};

/* ---- The driver's CPU binary sync (infinigpu_sync.c) ---- */
struct infinigpu_sync {
   struct vk_sync base;
   mtx_t lock;
   cnd_t changed;
   bool signaled;
};

/* struct vk_*::base is the vk_object_base used by the casts. */
VK_DEFINE_HANDLE_CASTS(infinigpu_instance, vk.base, VkInstance,
                       VK_OBJECT_TYPE_INSTANCE)
VK_DEFINE_HANDLE_CASTS(infinigpu_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)
VK_DEFINE_HANDLE_CASTS(infinigpu_device, vk.base, VkDevice,
                       VK_OBJECT_TYPE_DEVICE)
VK_DEFINE_HANDLE_CASTS(infinigpu_queue, vk.base, VkQueue,
                       VK_OBJECT_TYPE_QUEUE)
VK_DEFINE_HANDLE_CASTS(infinigpu_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_device_memory, vk.base, VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_image, vk.base, VkImage,
                               VK_OBJECT_TYPE_IMAGE)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_image_view, vk.base, VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_buffer, vk.base, VkBuffer,
                               VK_OBJECT_TYPE_BUFFER)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_pipeline, base, VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_pipeline_cache, base, VkPipelineCache,
                               VK_OBJECT_TYPE_PIPELINE_CACHE)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_sampler, vk.base, VkSampler,
                               VK_OBJECT_TYPE_SAMPLER)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_query_pool, base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_descriptor_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_descriptor_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)
VK_DEFINE_NONDISP_HANDLE_CASTS(infinigpu_descriptor_set_layout, vk.base, VkDescriptorSetLayout,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)

static inline struct infinigpu_sync *
infinigpu_sync_as(struct vk_sync *sync)
{
   return (struct infinigpu_sync *)sync;
}

/* Minimal supported-extension tables. */
extern const struct vk_instance_extension_table infinigpu_instance_extensions;
extern const struct vk_device_extension_table infinigpu_device_extensions;

/* The device's command-buffer vtable (infinigpu_cmd_buffer.c). */
extern const struct vk_command_buffer_ops infinigpu_cmd_buffer_ops;

/* infinigpu_cmd_buffer.c — resolve the currently bound descriptor sets into a VALUE snapshot (see
 * struct infinigpu_desc_snapshot). Used when a draw segment opens and by the submit path's
 * no-render-pass fallback, which has no captured segment to load. */
void infinigpu_capture_bindings(const struct infinigpu_cmd_buffer *cmd,
                                struct infinigpu_desc_snapshot *snap);

/* infinigpu_pipeline.c — does this pipeline's SPIR-V declare a descriptor at `(set, binding)`?
 * The gather forwards only slots that answer yes; see `infinigpu_pipeline::decl_descs` for why
 * reading the others is a use-after-free. A pipeline whose reflection failed answers yes to
 * everything, restoring the unfiltered gather. */
bool infinigpu_pipeline_declares_descriptor(const struct infinigpu_pipeline *p, uint32_t set,
                                            uint32_t binding);

/* The driver's CPU binary sync type (infinigpu_sync.c). */
extern const struct vk_sync_type infinigpu_sync_type;

/* infinigpu_physical_device.c */
VkResult infinigpu_enumerate_physical_devices(struct vk_instance *vk_instance);
void infinigpu_physical_device_destroy(struct vk_physical_device *vk_pdev);

/* infinigpu_sync.c — the vk_queue.driver_submit hook. */
VkResult infinigpu_queue_submit(struct vk_queue *vk_queue,
                                struct vk_queue_submit *submit);

#ifdef __cplusplus
}
#endif

#endif /* INFINIGPU_PRIVATE_H */
