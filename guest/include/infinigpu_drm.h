/* SPDX-License-Identifier: (GPL-2.0-only OR MIT) */
/*
 * infinigpu render-node uAPI — the 3D command-submission ioctl.
 *
 * Shared by the guest kernel driver (guest/linux/infinigpu.c) and userspace (the thin
 * ICD / test submitter). A submit names a hand-rolled Vulkan workload (`op`) and a GEM
 * buffer to receive the R8G8B8A8 result; the driver wraps it as a SUBMIT_CMD
 * {VULKAN_VENUSLIKE} on the command ring and the host replays it on the physical GPU
 * (see crates/infinigpu-device submit_vulkan + wire::VulkanWorkload).
 */
#ifndef _UAPI_INFINIGPU_DRM_H
#define _UAPI_INFINIGPU_DRM_H

#if defined(__KERNEL__)
#include <uapi/drm/drm.h>
#else
#include <drm/drm.h>
#endif

/* `op` values — mirror infinigpu-abi wire::vk_op. */
#define INFINIGPU_VK_OP_CLEAR    0
#define INFINIGPU_VK_OP_TRIANGLE 1
#define INFINIGPU_VK_OP_FORWARDED 2   /* draw with the guest app's own forwarded SPIR-V */

/*
 * DRM_IOCTL_INFINIGPU_SUBMIT3D argument. `bg` is 4×f32 clear/background bits (kept as
 * __u32 so the kernel passes them through without touching the FPU). The rendered
 * `width`×`height` R8G8B8A8 image is written into `bo_handle` (a GEM/dumb buffer whose
 * size must be ≥ width*height*4). Blocks until the host has replayed the workload.
 */
struct drm_infinigpu_submit3d {
	__u32 bo_handle;
	__u32 op;
	__u32 width;
	__u32 height;
	__u32 bg[4];
};

#define DRM_INFINIGPU_SUBMIT3D 0x00
#define DRM_IOCTL_INFINIGPU_SUBMIT3D \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_INFINIGPU_SUBMIT3D, struct drm_infinigpu_submit3d)

/*
 * DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED argument — the thin Mesa ICD's submit path.
 *
 * Unlike SUBMIT3D (which names a built-in `op`), the caller supplies a pre-serialized
 * forwarded-draw body at `payload_ptr` (`payload_len` bytes): a wire::VulkanWorkload (40B)
 * followed by a ForwardedDrawTail (24B) and the guest app's own vertex+fragment SPIR-V and
 * entry-point names — exactly what guest/icd/infinigpu_forwarded.c emits. The driver wraps it
 * as a SUBMIT_CMD{VULKAN_VENUSLIKE} on the command ring, patching the workload's scanout_addr to
 * `bo_handle`'s DMA address PLUS `bo_offset` (the host DMA-writes the rendered pixels there — so the
 * buffer must hold width*height*bytes_per_pixel from that offset on). The body is too large for the
 * ring's inline payload slot, so it travels out-of-line (PAYLOAD_ABS). Blocks until the host has
 * replayed the draw. Write-only: the result lands in `bo_handle`, not the args.
 *
 * `bo_offset` is what makes a SUB-ALLOCATED colour image renderable directly. zink binds its colour
 * images at an offset inside a shared VkDeviceMemory, and without an offset field the ICD had to
 * render into a private packed scratch BO and CPU-blit the frame both ways — two full-frame memcpys
 * per segment, on the common path, purely to compensate for a missing 8 bytes here. The kernel
 * validates `bo_offset + width*height*bpp <= buffer size` before it patches, so an offset cannot
 * make the host write past the buffer any more than a bad geometry could.
 *
 * Userspace must NOT assume the field is honoured: an older driver ignores trailing bytes it does
 * not know about, and would then write at the buffer's base — the pixels in the wrong place AND the
 * neighbouring sub-allocation clobbered. Gate on INFINIGPU_PARAM_SUBMIT_BO_OFFSET, which answers
 * -EINVAL on exactly those drivers.
 */
struct drm_infinigpu_submit_forwarded {
	__u32 bo_handle;    /* target color image (GEM/dumb); host DMA-writes the render here */
	__u32 width;
	__u32 height;
	__u32 payload_len;  /* bytes at payload_ptr (VulkanWorkload + ForwardedDrawTail + SPIR-V blobs) */
	__u64 payload_ptr;  /* userspace pointer to the forwarded body (guest/icd/infinigpu_forwarded.c) */
	__u64 bo_offset;    /* byte offset into bo_handle where the rendered pixels land (0 = base) */
};

#define DRM_INFINIGPU_SUBMIT_FORWARDED 0x01
#define DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED \
	DRM_IOW(DRM_COMMAND_BASE + DRM_INFINIGPU_SUBMIT_FORWARDED, struct drm_infinigpu_submit_forwarded)

/*
 * DRM_IOCTL_INFINIGPU_REGISTER_BLOB — register a GEM buffer's backing as a host blob resource, for
 * texture-by-reference forwarded submits (ABI 0.14). Returns a `res_id` the ICD then places in a
 * TextureDescWire (sampler_flags PIXELS_BY_RESID) so the host samples the texture from the buffer's
 * guest pages instead of the ICD inlining megabytes of pixels in the SUBMIT_FORWARDED payload — a
 * compositor's window textures (8+ MiB) can't fit the 1 MiB contiguous-DMA payload cap. The blob covers
 * [dma_addr(bo)+offset, +size); `offset` is a sub-allocated (zink) image's VkDeviceMemory bind offset.
 * Emits CREATE_BLOB + ATTACH_BACKING on the command ring (no scanout bind). Needs the real ring
 * (infinigpu.ring_drainer=1) → -ENODEV otherwise. `res_id` out (unchanged on error). Pass it to
 * DRM_IOCTL_INFINIGPU_UNREGISTER_BLOB when the buffer is freed so the host resource table doesn't leak.
 */
struct drm_infinigpu_register_blob {
	__u32 bo_handle;   /* GEM/dumb buffer whose backing becomes the blob */
	__u32 offset;      /* byte offset into the buffer (sub-alloc bind offset); blob starts here */
	__u32 size;        /* blob byte length (width*height*bpp); offset+size must fit the buffer */
	__u32 res_id;      /* OUT: assigned resource id */
};

#define DRM_INFINIGPU_REGISTER_BLOB 0x02
#define DRM_IOCTL_INFINIGPU_REGISTER_BLOB \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_INFINIGPU_REGISTER_BLOB, struct drm_infinigpu_register_blob)

/*
 * DRM_IOCTL_INFINIGPU_UNREGISTER_BLOB — release a res_id from DRM_IOCTL_INFINIGPU_REGISTER_BLOB
 * (emits RESOURCE_DESTROY on the ring). Call when the underlying buffer is freed.
 */
struct drm_infinigpu_unregister_blob {
	__u32 res_id;
	__u32 pad;         /* must be 0 */
};

#define DRM_INFINIGPU_UNREGISTER_BLOB 0x03
#define DRM_IOCTL_INFINIGPU_UNREGISTER_BLOB \
	DRM_IOW(DRM_COMMAND_BASE + DRM_INFINIGPU_UNREGISTER_BLOB, struct drm_infinigpu_unregister_blob)

/*
 * DRM_IOCTL_INFINIGPU_GET_PARAM — read one device/driver parameter.
 *
 * THIS IS THE CHANNEL THAT MAKES `negotiated_minor` REAL. The wire docs mandate "gate on
 * negotiated_minor >= N" at every size-changing field, and until this existed the number was not
 * reachable from userspace at all: the host's version lives in a BAR0 register only the kernel
 * driver can read, so the ICD — which is what actually encodes the payloads those gates are about —
 * had nothing to gate on and encoded whatever it was built against.
 *
 * Deliberately a get-PARAM rather than a get-abi-version: this is the extension point for every
 * later "what does the other side support" question (capability bits, ring geometry, limits), and
 * adding a param is additive in a way that a fixed struct is not. An unknown `param` returns
 * -EINVAL, so a newer userspace asking an older kernel gets a clean answer instead of a zero it
 * would read as a real value.
 */
#define INFINIGPU_PARAM_ABI_VERSION      0x01  /* host wire version: major << 16 | minor */
#define INFINIGPU_PARAM_ABI_MIN_VERSION  0x02  /* oldest version this driver will bind to */
/*
 * 1 iff DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED honours `bo_offset`. This param exists because the
 * ioctl grew a field and a grown ioctl is SILENTLY compatible in the dangerous direction: DRM copies
 * whatever userspace sends and an older driver simply never reads the tail, so a newer ICD would get
 * its render placed at the buffer's base with no error to notice. The -EINVAL an older driver
 * returns for an unknown param is the version answer.
 */
#define INFINIGPU_PARAM_SUBMIT_BO_OFFSET 0x03  /* 1 = SUBMIT_FORWARDED honours bo_offset */

struct drm_infinigpu_get_param {
	__u32 param;       /* INFINIGPU_PARAM_* */
	__u32 pad;         /* must be 0 */
	__u64 value;       /* OUT (unchanged on error) */
};

#define DRM_INFINIGPU_GET_PARAM 0x04
#define DRM_IOCTL_INFINIGPU_GET_PARAM \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_INFINIGPU_GET_PARAM, struct drm_infinigpu_get_param)

#endif /* _UAPI_INFINIGPU_DRM_H */
