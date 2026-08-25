// SPDX-License-Identifier: (GPL-2.0-only OR MIT)
//
// Copyright (c) 2026 Infinibay LLC <andres@infinibay.net>
//
// infinigpu — Linux guest DRM/KMS display driver (Phase-0, ADR-0005 Linux).
//
// Dual-licensed MIT/GPL: MIT is Infinibay's chosen license, and the Linux kernel
// requires a GPL-compatible MODULE_LICENSE to use the DRM/KMS EXPORT_SYMBOL_GPL
// stack — "Dual MIT/GPL" satisfies both (a pure "MIT" module would be denied those
// symbols and fail to load).
//
// Binds the infinigpu vfio-user device (1b36:0110) and exposes it as a real
// DRM/KMS display: a /dev/dri/card0 with one CRTC/plane/encoder/connector, dumb
// (contiguous DMA) framebuffers via the GEM-DMA helpers, and fbdev emulation so
// the kernel's fbcon renders the console onto our framebuffer. On every page-flip
// the driver hands the host the framebuffer's guest-physical address; the host
// scans it out (reads the pixels, presents them). This replaces the earlier
// plain-PCI self-test with the actual modeset path.
//
// Contiguous framebuffers (drm_gem_dma) are the deliberate choice: each buffer has
// a single dma_addr_t the host reads as one blob — no scatter-gather. That costs
// one extra module (drm_dma_helper.ko) in the guest; everything else in the DRM
// stack is built into the Ubuntu 6.14 kernel (CONFIG_DRM/KMS_HELPER/FBDEV/GEM_SHMEM=y).
//
// The register + wire layout mirrors crates/infinigpu-abi (kept in sync manually;
// guest/include/infinigpu_abi.h + abi_conformance.c pin the struct layout to Rust).

#include <linux/module.h>
#include <linux/pci.h>
#include <linux/dma-mapping.h>
#include <linux/delay.h>
#include <linux/io.h>
#include <linux/mutex.h>
#include <linux/uaccess.h>   /* copy_from_user, u64_to_user_ptr (forwarded-submit ioctl) */
#include <linux/ktime.h>     /* the retire wait's deadline (igpu_wait_retire) */
#include <linux/list.h>      /* the staging quarantine (igpu_device::fwd_quarantine) */
#include <linux/overflow.h>  /* check_mul_overflow — forwarded target byte sizing */
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/sched/signal.h>   /* fatal_signal_pending — a killed task must leave the retire wait */

#include <drm/drm_drv.h>
#include <drm/drm_device.h>
#include <drm/drm_managed.h>
#include <drm/drm_ioctl.h>
#include <drm/drm_file.h>
#include <drm/drm_gem.h>

#include "infinigpu_drm.h"   /* render-node uAPI (guest/include, -I via the Makefile) */
#include <linux/version.h>

#include <drm/drm_atomic.h>
#include <drm/drm_atomic_helper.h>
#include <drm/drm_atomic_state_helper.h>
#include <drm/drm_damage_helper.h>
#include <drm/drm_gem_atomic_helper.h>
#include <drm/drm_rect.h>
#include <drm/drm_probe_helper.h>
#include <drm/drm_gem_dma_helper.h>
#include <drm/drm_gem_framebuffer_helper.h>
#include <drm/drm_fb_dma_helper.h>
#include <drm/drm_fbdev_dma.h>
#include <drm/drm_simple_kms_helper.h>
#include <drm/drm_connector.h>
#include <drm/drm_crtc.h>
#include <drm/drm_plane.h>
#include <drm/drm_framebuffer.h>
#include <drm/drm_vblank.h>
#include <linux/hrtimer.h>
#include <drm/drm_modeset_helper_vtables.h>
#include <drm/drm_fourcc.h>
#include <drm/drm_edid.h>
#include <drm/drm_modes.h>
#include <drm/drm_print.h>
#include <drm/clients/drm_client_setup.h>

#define IGPU_VENDOR 0x1b36
#define IGPU_DEVICE 0x0110

/* BAR0 registers (infinigpu-abi regs::ctrl) */
#define REG_DEV_MAGIC        0x0000
#define REG_ABI_VERSION      0x0004
#define REG_DEV_CAPS         0x0008
#define REG_GLOBAL_CTRL      0x0020
#define REG_RETIRED_LO       0x0050
#define REG_RETIRED_HI       0x0054
#define REG_CMD_RING_BASE_LO 0x0100
#define REG_CMD_RING_BASE_HI 0x0104
#define REG_CMD_RING_SIZE    0x0108  /* per-ctx capacity (entries, pow2) — PR4 real ring */
#define REG_CMD_RING_INDEX_LO 0x011C /* per-ctx RingIndices-page IOVA; non-zero => real drainer */
#define REG_CMD_RING_INDEX_HI 0x0120
#define REG_DOORBELL_CMD0    0x3004

#define DEV_MAGIC            0x49475055u  /* "IGPU" */

/* REG_ABI_VERSION is `major << 16 | minor` (infinigpu_abi::ids::abi_version).
 *
 * This driver hand-mirrors the host's wire structs — the descriptor, the submit_cmd header, the
 * VulkanWorkload, the blob messages, and the tex_format tag table in igpu_fwd_target_bpp — so those
 * mirrors are only correct against a host that speaks a version it was written for. The probe used to
 * read this register, PRINT it, and compare nothing: only DEV_MAGIC was validated before the driver
 * started exchanging those structs. A host older than the fields we write (`VulkanWorkload::
 * color_format` arrived in 0.16, and every forwarded submit stamps it) would parse our messages at
 * the wrong offsets, which is a wrong render at best and a DMA to a misread address at worst.
 *
 * MAJOR must match exactly: it is what changes when the ring or descriptor layout itself changes.
 * MINOR must be at least what our mirrors assume; a NEWER minor is fine by construction, because
 * every step of this ABI is additive and a field we do not know is one we do not read. */
#define IGPU_ABI_MAJOR       0u
/* The floor is set by the ICD that ships with this module, not by the module's own mirrors.
 *
 * The mirrors here would be satisfied by 0.16 (`VulkanWorkload::color_format`, which every forwarded
 * submit stamps). But this driver's job is to carry the ICD's payloads to the host, and the ICD emits
 * the CURRENT wire unconditionally — every ABI note says "gate on negotiated_minor >= N" and no such
 * gate exists anywhere in the guest (audit A002). Against an older host the tail is parsed at the
 * wrong size, the submit is refused, the ICD turns that into VK_ERROR_DEVICE_LOST, and the user sees
 * a permanently black window with no explanation. Refusing to BIND says the same thing once, in
 * dmesg, with both version numbers in it.
 *
 * Raise this in lockstep with infinigpu_abi::ids::ABI_MIN_COMPAT_MINOR, which is the Rust side of
 * this same number and carries the reasoning for why the window is currently exact. */
#define IGPU_ABI_MINOR_MIN   36u   /* specialization constants on the wire (ABI 0.36) */
#define GLOBAL_CTRL_ENABLE   0x1u

/* wire enums (infinigpu-abi wire) */
#define MSG_SUBMIT_CMD       0x0030u
#define MSG_CURSOR_UPDATE    0x0042u
/* PR4 blob-resource messages (real ring-drainer path) */
#define MSG_RESOURCE_CREATE_BLOB   0x0020u
#define MSG_RESOURCE_ATTACH_BACKING 0x0021u
#define MSG_RESOURCE_DESTROY       0x0024u
#define MSG_SET_SCANOUT_BLOB       0x0040u
#define MSG_RESOURCE_FLUSH         0x0041u
#define ENC_DISPLAY_SCANOUT  0x0101u
#define ENC_DISPLAY_SCANOUT_DAMAGE 0x0102u
#define ENC_VULKAN_VENUSLIKE 1u   /* 3D own-remoting submit (host replays on the GPU) */
/* vk_op (infinigpu-abi wire::vk_op) — the hand-rolled Vulkan workload the host replays. */
#define VK_OP_CLEAR    0u
#define VK_OP_TRIANGLE 1u
#define WIRE_FMT_XRGB8888    3u  /* = wire::format::B8G8R8X8; XRGB8888 LE = [B,G,R,X] */
#define WIRE_FMT_B8G8R8A8    1u  /* = wire::format::B8G8R8A8; the DRM ARGB8888 cursor byte order */
#define DESC_FLAG_FENCED     0x1u

/* cursor_flags (infinigpu-abi wire::cursor_flags) */
#define CUR_VISIBLE          (1u << 0)
#define CUR_MOVE_ONLY        (1u << 1)
#define CUR_PREMULTIPLIED    (1u << 3)
#define CUR_WARP             (1u << 4)

/* DEV_CAPS bits (infinigpu-abi regs::caps) */
#define CAP_POLL_SUBMIT      (1u << 4)  /* host polls the shared index page: the real ring drainer */
#define CAP_DISPLAY_ACCEL    (1u << 5)  /* device accepts DISPLAY_SCANOUT_DAMAGE */
#define CAP_CURSOR_PLANE     (1u << 6)  /* cursor is off the primary: emit CURSOR_UPDATE */

struct igpu_descriptor {
	u32 msg_type, flags, len, data_offset;
	u64 seqno, payload_addr;   /* payload_addr valid iff flags & IGPU_DESC_F_PAYLOAD_ABS */
};
/* descriptor flags (mirror infinigpu-abi wire::desc_flags) */
#define IGPU_DESC_F_PAYLOAD_ABS (1u << 2)   /* payload is at the absolute GPA `payload_addr`, not
					     * ring_base+data_offset — for bodies too large for the
					     * fixed per-slot ring payload (e.g. forwarded SPIR-V) */
struct igpu_submit_cmd {
	u32 ctx_id, encoding, payload_len, flags;
	u64 seqno, in_fence, out_fence;
};
/* Mirrors wire::VulkanWorkload (40B) — the VULKAN_VENUSLIKE SUBMIT_CMD body. `bg` is 4×f32 bits
 * (u32 here so the kernel never touches the FPU; the host reinterprets them as f32). */
struct igpu_vulkan_workload {
	u32 op, width, height;
	/* Render-target colour format, a wire tex_format tag (ABI 0.16 took over the old _pad slot).
	 * 0 = RGBA8_UNORM, which is what every pre-0.16 guest left here. The host DMA-writes
	 * width*height*bytes_per_pixel(color_format) back to scanout_addr, so this field — not a fixed
	 * 4 — is what the target-size check has to be computed from. See igpu_fwd_target_bpp(). */
	u32 color_format;
	u32 bg[4];
	u64 scanout_addr;
};
struct igpu_scanout_present {
	u32 width, height, pitch, format;
	u64 scanout_addr;
};
/* Superset of igpu_scanout_present + a trailing damage rect (dx,dy,dw,dh). The prefix is
 * byte-identical (scanout_addr@16), so the host reads the common fields from either.
 * Mirrors wire::ScanoutPresentDamaged; pinned by BUILD_BUG_ON in igpu_probe. */
struct igpu_scanout_present_damaged {
	u32 width, height, pitch, format;
	u64 scanout_addr;
	u32 dx, dy, dw, dh;
};
/* Mirrors wire::CursorUpdate (48 bytes). The cursor plane emits this instead of baking the
 * cursor into the primary framebuffer, so the host forwards it to a client-side overlay. */
struct igpu_cursor_update {
	u32 scanout_id;
	u32 flags;
	s32 pos_x, pos_y;
	u16 hot_x, hot_y, width, height;
	u32 pitch, format;
	u64 shape_ref;
	u64 reserved;
};

/* ---- PR4 real ring-drainer wire structs (mirror infinigpu-abi wire; cross-language interop is
 * verified by crates/infinigpu-guest-conformance). Only used on the ring_drainer path. ---- */

/* Mirrors wire::RingIndices — one 64-byte cacheline shared with the host consumer. The guest owns
 * tail/seqno_submit; the host owns head/seqno_retired/status.
 *
 * ORDERING USES THE virt_* FAMILY, NOT smp_*, and that is not a style choice. The peer across this
 * cacheline is a host USER-SPACE PROCESS, not another CPU in this guest's coherency domain. On a
 * CONFIG_SMP=n build — a single-vCPU VDI guest is an ordinary deployment — smp_store_release()
 * degrades to a bare compiler barrier, so the tail publish would no longer be ordered against the
 * descriptor and payload writes it is publishing and the host could drain a half-written slot. This is
 * the hazard virtio solved with virt_mb()/virt_store_release() (asm/barrier.h), and it is why virtio
 * never uses smp_* for device-shared rings.
 *
 * Every plain access to a field the host also touches goes through READ_ONCE/WRITE_ONCE for the
 * matching reason: the compiler is free to tear or re-load ordinary memory, and this memory is not
 * ordinary. */
struct igpu_ring_indices {
	u32 tail;
	u32 head;
	u64 seqno_submit;
	u64 seqno_retired;
	u32 status;
	u32 reserved[9];
};
struct igpu_resource_create_blob {
	u32 res_id, ctx_id, blob_mem, blob_flags;
	u64 size;
};
struct igpu_attach_backing {
	u32 res_id, num_entries;
};
struct igpu_mem_entry {
	u64 addr, length;
};
struct igpu_set_scanout_blob {
	u32 scanout_id, res_id, width, height, format, stride;
};
struct igpu_resource_flush {
	u32 res_id, x, y, w, h, reserved;
};

/* Real-ring geometry: a power-of-two descriptor ring with a per-slot payload region, all in one
 * coherent buffer laid out [descriptors: CAP*32][payloads: CAP*IGPU_RING2_PSTRIDE]. */
#define IGPU_RING2_CAP     16u   /* descriptor slots (pow2) */
/* per-slot payload bytes. Largest body is a SUBMIT_CMD (40B header + a 40B VulkanWorkload = 80B for
 * the 3D render-node path); the RESOURCE_* bodies are ≤48B. 128 covers it with headroom. */
#define IGPU_RING2_PSTRIDE 128u
#define IGPU_FBCACHE       4     /* framebuffer->res_id registrations kept live */

/* The real ring drainer follows the DEVICE'S OWN CAPABILITY BIT, not a hand-typed modprobe argument.
 *
 * It used to default off as a bring-up gate, and the cost of leaving it that way is total: the four
 * render-node ioctls all return -ENODEV without the drainer, so a guest that booted without
 * `infinigpu.ring_drainer=1` had no 3D at all — no Vulkan, no zink, no accelerated desktop — with
 * nothing in dmesg saying why. Capability negotiation is how the rest of this probe decides the same
 * kind of question (accel_2d from CAP_DISPLAY_ACCEL, accel_cursor from CAP_CURSOR_PLANE), and
 * CAP_POLL_SUBMIT means exactly "the host polls the shared index page for submissions".
 *
 * The parameter survives as an OVERRIDE for debugging, and it is a tristate: -1 (the default) follows
 * the capability bit, 0 forces the legacy single-descriptor present path, 1 forces the drainer on
 * against a host that does not advertise it. */
static int ring_drainer_param = -1;
module_param_named(ring_drainer, ring_drainer_param, int, 0444);
MODULE_PARM_DESC(ring_drainer,
		 "Real ring drainer + RESOURCE_* blob present: -1 = follow DEV_CAPS (default), 0 = off, 1 = force on");

/* The KMS bring-up self-test is OFF unless asked for. It presents a user-visible 128x128 gradient
 * through the legacy single-descriptor path, which means it (a) paints something at every boot of a
 * production VM, and (b) cannot run at all on the negotiated ring-drainer path, because the legacy
 * submit reprograms CMD_RING_BASE away from the real ring. It also could not GATE anything while it
 * lived on the probe path: the FAIL branch logged and probe returned 0. Requested explicitly it is a
 * real gate — a failed present now fails the probe. */
static bool selftest_param;
module_param_named(selftest, selftest_param, bool, 0444);
MODULE_PARM_DESC(selftest,
		 "Present a bring-up gradient through the legacy KMS ring and FAIL the probe if the host does not retire it (default: off)");

struct igpu_device {
	struct drm_device drm;
	struct drm_simple_display_pipe pipe;    /* used when !accel_cursor (single primary plane) */
	struct drm_connector connector;

	/* Explicit atomic pipeline, used when accel_cursor (primary + cursor plane). */
	struct drm_plane primary;
	struct drm_plane cursor;
	struct drm_crtc crtc;
	struct drm_encoder encoder;

	void __iomem *bar0;
	/* The host's wire version as read from REG_ABI_VERSION at probe (major << 16 | minor), kept so
	 * DRM_IOCTL_INFINIGPU_GET_PARAM can hand it to the ICD. Userspace cannot read BAR0, and the ICD
	 * is the component the "gate on negotiated_minor >= N" notes are actually addressed to. */
	u32 abi_version;
	void *ring;            /* coherent: descriptor + submit_cmd + payload */
	dma_addr_t ring_dma;
	struct mutex ring_lock; /* serialises submissions (selftest vs fbcon) */
	u64 seqno;
	bool accel_2d;         /* device advertised CAP_DISPLAY_ACCEL → send damage rects */
	bool accel_cursor;     /* device advertised CAP_CURSOR_PLANE → cursor plane + CURSOR_UPDATE */

	/* VBLANK SOURCE. This device has no vblank interrupt — a present completes when the host takes
	 * it — but DRM needs a vblank that ARRIVES AFTER a commit, not one raised during it, and a
	 * compositor needs a sequence that advances at the display's real cadence. So the cadence is
	 * generated here, the way every virtual display driver does it (vkms included): one hrtimer at
	 * the mode's refresh rate, running only while DRM has vblanks enabled. */
	struct hrtimer vblank_timer;
	ktime_t vblank_period;

	/* Cursor-plane tracking (accel_cursor path), to distinguish MOVE_ONLY from a shape
	 * DEFINE and to flag a guest-initiated WARP (a jump with no matching pointer motion). */
	bool cursor_had_fb;
	int cursor_last_x, cursor_last_y;

	/* PR4 real ring-drainer state (only when `ring_drainer`). The index page + the
	 * descriptor/payload ring are DMA-coherent, shared with the host consumer. */
	bool ring_drainer;                     /* module param gate: use the real ring + RESOURCE_* */
	struct igpu_ring_indices *ring2_idx;   /* shared index page (CMD_RING_INDEX) */
	dma_addr_t ring2_idx_dma;
	void *ring2;                           /* [descriptors][payloads] (CMD_RING_BASE) */
	dma_addr_t ring2_dma;
	u32 next_res_id;
	/* STAGING BUFFERS THE HOST MAY STILL READ. A forwarded submit publishes its coherent staging
	 * buffer's guest-physical address in a ring descriptor and waits for the host to retire it. When
	 * that wait FAILS — a timeout, or the task being killed — the descriptor is still live in the
	 * ring with `payload_addr` pointing at those pages, so freeing them hands the host a window in
	 * which it DMA-reads recycled memory, parses whatever is there as a workload, and DMA-WRITES
	 * width*height*bpp bytes of rendered pixels to whatever scanout address it finds. A render-node
	 * client can force the timeout just by flooding the 16-slot ring, which makes it an arbitrary
	 * guest-physical write reachable from an unprivileged process.
	 *
	 * So a buffer whose submit did not retire is not freed: it moves here and is released only once
	 * seqno_retired has passed the descriptor's seqno, i.e. once the host is provably done with it.
	 * Drained opportunistically on later submits and at device teardown. */
	struct list_head fwd_quarantine;
	/* Staging buffers ready for reuse. Every forwarded submit used to dma_alloc_coherent() up to
	 * 4 MiB of PHYSICALLY CONTIGUOUS memory and free it again — an order-10 allocation on the
	 * per-frame hot path, which is both slow and the kind of request that fails first when memory
	 * fragments, turning a transient allocator state into a lost device. They are pooled instead:
	 * a submit takes one that is big enough, and returns it when the host is done. */
	struct list_head fwd_free;
	u32 fwd_free_count;
	spinlock_t fwd_quarantine_lock;   /* guards both lists and fwd_free_count */
	/* res_id currently bound to scanout head 0. The compositor triple-buffers (a distinct
	 * blob res per FB), so the head must follow the flipped buffer: SET_SCANOUT_BLOB is
	 * re-issued whenever the flushed res differs from this, else the host head keeps pointing
	 * at the last-registered buffer and every OTHER buffer's RESOURCE_FLUSH is dropped
	 * ("res N not bound to a scanout") — ~2/3 of frames lost => stale/torn glitches. */
	u32 scanout_res_id;
	/* Framebuffer -> res_id registrations, so a re-flip of the same FB skips re-registration. */
	struct {
		dma_addr_t addr;
		u32 res_id, w, h, pitch;
		bool valid;
	} fbcache[IGPU_FBCACHE];
	u32 fbcache_next;                      /* round-robin eviction cursor */
};

#define to_igpu(d) container_of(d, struct igpu_device, drm)

/* THE one CRTC, whichever pipeline built it. The simple-display-pipe path owns its CRTC inside
 * `pipe`; the explicit primary+cursor path has its own. Everything that needs the CRTC without
 * already holding one — the vblank timer, above all — goes through here rather than repeating the
 * `accel_cursor` test, because getting it wrong picks a CRTC that was never registered. */
static inline struct drm_crtc *igpu_crtc(struct igpu_device *idev)
{
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 6, 0)
	if (idev->accel_cursor)
		return &idev->crtc;
#endif
	return &idev->pipe.crtc;
}

static const u32 igpu_formats[] = { DRM_FORMAT_XRGB8888 };

/* ---- device submission: hand the host one framebuffer to scan out ---- */

/* Build a SUBMIT_CMD descriptor around an opaque `encoding` payload, ring the doorbell,
 * and return the retired seqno. Shared by the full-frame (DISPLAY_SCANOUT) and damage
 * (DISPLAY_SCANOUT_DAMAGE) paths, which differ only in the payload struct + encoding. */
static u32 igpu_ring_submit(struct igpu_device *idev, u32 encoding,
			    const void *payload, u32 payload_len)
{
	struct igpu_descriptor *d = idev->ring;
	struct igpu_submit_cmd *s = idev->ring + sizeof(*d);
	void *p = idev->ring + sizeof(*d) + sizeof(*s);
	u32 retired;
	u64 seq;

	mutex_lock(&idev->ring_lock);
	seq = ++idev->seqno;

	d->msg_type = MSG_SUBMIT_CMD;
	d->flags = DESC_FLAG_FENCED;
	d->len = payload_len;
	d->data_offset = sizeof(*d) + sizeof(*s);
	d->seqno = seq;
	d->payload_addr = 0;

	s->ctx_id = 0;
	s->encoding = encoding;
	s->payload_len = payload_len;
	s->flags = 0;
	s->seqno = seq;
	s->in_fence = 0;
	s->out_fence = seq;

	memcpy(p, payload, payload_len);

	wmb(); /* ring visible before the doorbell */

	iowrite32(lower_32_bits(idev->ring_dma), idev->bar0 + REG_CMD_RING_BASE_LO);
	iowrite32(upper_32_bits(idev->ring_dma), idev->bar0 + REG_CMD_RING_BASE_HI);
	/* The host processes the ring inside the (non-posted) doorbell write, so
	 * when this iowrite32 returns the present is already retired. */
	iowrite32(1, idev->bar0 + REG_DOORBELL_CMD0);

	retired = ioread32(idev->bar0 + REG_RETIRED_LO);
	mutex_unlock(&idev->ring_lock);
	return retired;
}

static u32 igpu_submit_scanout(struct igpu_device *idev, dma_addr_t fb, u32 w,
			       u32 h, u32 pitch, u32 fmt)
{
	struct igpu_scanout_present p = {
		.width = w, .height = h, .pitch = pitch, .format = fmt,
		.scanout_addr = fb,
	};
	return igpu_ring_submit(idev, ENC_DISPLAY_SCANOUT, &p, sizeof(p));
}

/* Like igpu_submit_scanout but tells the host only (dx,dy,dw,dh) changed, so it
 * DMA-reads/repacks just that sub-rectangle into its persistent scanout surface. */
static u32 igpu_submit_scanout_damaged(struct igpu_device *idev, dma_addr_t fb,
				       u32 w, u32 h, u32 pitch, u32 fmt,
				       u32 dx, u32 dy, u32 dw, u32 dh)
{
	struct igpu_scanout_present_damaged p = {
		.width = w, .height = h, .pitch = pitch, .format = fmt,
		.scanout_addr = fb, .dx = dx, .dy = dy, .dw = dw, .dh = dh,
	};
	return igpu_ring_submit(idev, ENC_DISPLAY_SCANOUT_DAMAGE, &p, sizeof(p));
}

/* Forward decl: the ring-drainer producer is defined below, but the cursor submit (Phase-0 by
 * default) delegates to it in ring_drainer mode. */
static bool igpu_ring2_push(struct igpu_device *idev, u32 msg_type,
			    const void *payload, u32 payload_len);

/* Emit a CURSOR_UPDATE (msg_type 0x0042, no SUBMIT_CMD wrapper): the body sits directly after
 * the descriptor at data_offset = sizeof(descriptor). The host forwards it to a client-side
 * cursor overlay, so the cursor leaves the primary framebuffer entirely. In ring_drainer mode
 * it rides the real ring instead (see below). */
static u32 igpu_submit_cursor(struct igpu_device *idev, const struct igpu_cursor_update *cu)
{
	struct igpu_descriptor *d = idev->ring;
	void *p = idev->ring + sizeof(*d);
	u64 seq;

	mutex_lock(&idev->ring_lock);

	/* In ring_drainer mode the cursor rides the real ring like every other submission
	 * (igpu_flush does the same for display). The legacy path below reprograms
	 * CMD_RING_BASE, which the display path is careful never to do here because it would
	 * corrupt the real ring's base — and the host routes every DOORBELL_CMD0 to the ring
	 * drainer, so a cursor published outside ring2 is never drained (drain_ctx sees the
	 * unadvanced ring2 tail and pops nothing). The 48-byte body fits a ring2 payload slot
	 * (IGPU_RING2_PSTRIDE). */
	if (idev->ring_drainer) {
		const bool pushed = igpu_ring2_push(idev, MSG_CURSOR_UPDATE, cu, sizeof(*cu));
		const u32 retired = (u32)virt_load_acquire(&idev->ring2_idx->seqno_retired);

		mutex_unlock(&idev->ring_lock);
		/* Both callers discard this; a dropped cursor update is a stale sprite for one frame,
		 * which the next motion event corrects. Traced rather than silent so a cursor that
		 * sticks under load has an explanation in the log. */
		if (!pushed)
			drm_dbg(&idev->drm, "cursor update dropped: command ring full\n");
		return retired;
	}

	seq = ++idev->seqno;

	d->msg_type = MSG_CURSOR_UPDATE;
	d->flags = DESC_FLAG_FENCED;
	d->len = sizeof(*cu);
	d->data_offset = sizeof(*d);
	d->seqno = seq;
	d->payload_addr = 0;

	memcpy(p, cu, sizeof(*cu));

	wmb(); /* ring visible before the doorbell */
	iowrite32(lower_32_bits(idev->ring_dma), idev->bar0 + REG_CMD_RING_BASE_LO);
	iowrite32(upper_32_bits(idev->ring_dma), idev->bar0 + REG_CMD_RING_BASE_HI);
	iowrite32(1, idev->bar0 + REG_DOORBELL_CMD0);

	{
		const u32 retired = ioread32(idev->bar0 + REG_RETIRED_LO);

		mutex_unlock(&idev->ring_lock);
		return retired;
	}
}

/* ---- PR4 real ring-drainer producer (mirrors the interop-verified C reference in
 * crates/infinigpu-guest-conformance; here the tail publish is virt_store_release). Only used on
 * the `ring_drainer` path; the descriptor array + a per-slot payload region are DMA-coherent. ---- */

/* SPSC push one message onto the real ring: stage the payload in this slot's payload region, fill
 * the descriptor, publish seqno_submit + tail (release), ring the doorbell (the host drains
 * synchronously in the non-posted write), and return the host-retired seqno. Caller holds
 * ring_lock.
 *
 * Returns WHETHER THE MESSAGE WAS PUSHED. It used to return the host's retired seqno, which callers
 * then tested as a success flag — and that cannot work in either direction: a successful push
 * legitimately returns 0 while the host is still early (so a real registration was thrown away as a
 * failure), and a full ring returns 0 too (so a dropped message was indistinguishable from a
 * retired one). igpu_submit_3d already had to work around it by watching the seqno_submit delta
 * instead. A caller that wants the retired seqno can read seqno_retired; nobody currently does. */
static bool igpu_ring2_push(struct igpu_device *idev, u32 msg_type,
			    const void *payload, u32 payload_len)
{
	struct igpu_ring_indices *idx = idev->ring2_idx;
	u8 *descs = idev->ring2;
	u8 *payloads = descs + IGPU_RING2_CAP * sizeof(struct igpu_descriptor);
	u32 tail = READ_ONCE(idx->tail);            /* producer owns tail */
	u32 head = virt_load_acquire(&idx->head);    /* observe host-freed slots */
	struct igpu_descriptor *d;
	u32 slot;
	u64 seq;

	if ((u32)(tail - head) >= IGPU_RING2_CAP)
		return false;
	if (payload_len > IGPU_RING2_PSTRIDE)
		return false;

	slot = tail & (IGPU_RING2_CAP - 1);
	d = (struct igpu_descriptor *)(descs + slot * sizeof(*d));
	/* MONOTONIC, not derived from the 32-bit ring index. `(u64)tail + 1` restarts at 1 every 2^32
	 * pushes while seqno_submit/seqno_retired are u64 and every wait compares them as u64 — so after
	 * the wrap `retired >= want` is false forever and every submit times out. Advancing seqno_submit
	 * itself is the same fix the Rust producer took (infinigpu-ring: "the submit seqno does not
	 * restart when the ring index wraps"), and it keeps the two producers describing one numbering. */
	seq = READ_ONCE(idx->seqno_submit) + 1;

	memcpy(payloads + slot * IGPU_RING2_PSTRIDE, payload, payload_len);
	d->msg_type = msg_type;
	d->flags = 0;
	d->len = payload_len;
	d->data_offset = IGPU_RING2_CAP * sizeof(*d) + slot * IGPU_RING2_PSTRIDE;
	d->seqno = seq;
	d->payload_addr = 0;

	WRITE_ONCE(idx->seqno_submit, seq);
	virt_store_release(&idx->tail, tail + 1);    /* slot visible before tail */

	iowrite32(1, idev->bar0 + REG_DOORBELL_CMD0);
	return true;
}

/* Has the host retired `want`? Wrap-safe: the seqnos are u64 and monotonic now, but a plain `>=`
 * would still be the wrong shape to copy forward, and the signed-delta form costs nothing. */
static bool igpu_seqno_passed(u64 retired, u64 want)
{
	return (s64)(retired - want) >= 0;
}

/* How long a submit waits for the host to retire it. The FIRST submit host-wide pays a one-time
 * Vulkan init, which is why this is seconds rather than milliseconds; steady state is microseconds. */
#define IGPU_RETIRE_TIMEOUT_MS 2000
/* Spin this many times (at ~10 us) before sleeping. Steady-state retire lands inside this window, so
 * the common case never pays a scheduler round trip; anything slower is a stall worth sleeping through
 * rather than burning a CPU on. */
#define IGPU_RETIRE_SPINS 64

/* Wait for the host to retire `want`, or fail.
 *
 * This used to be `for (i = 0; i < 20000; i++) { ...; udelay(100); }` — up to two seconds of HARD CPU
 * spin inside an ioctl, with no signal check. On a guest with as many vCPUs as GPU clients that is a
 * core pinned per stalled submit, and a process blocked here could not be killed: udelay() does not
 * schedule, so SIGKILL sat unhandled for the full two seconds. Sleeping also lets the host's own
 * worker actually run on a single-vCPU guest, which a spin can starve.
 *
 * Returns 0 retired, -ERESTARTSYS if the task is being killed, -ETIMEDOUT if the deadline passed.
 */
static int igpu_wait_retire(struct igpu_device *idev, u64 want)
{
	const ktime_t deadline = ktime_add_ms(ktime_get(), IGPU_RETIRE_TIMEOUT_MS);
	int spins = IGPU_RETIRE_SPINS;

	for (;;) {
		if (igpu_seqno_passed(virt_load_acquire(&idev->ring2_idx->seqno_retired), want))
			return 0;
		if (spins > 0) {
			spins--;
			udelay(10);
			continue;
		}
		if (fatal_signal_pending(current))
			return -ERESTARTSYS;
		if (ktime_after(ktime_get(), deadline))
			return -ETIMEDOUT;
		usleep_range(50, 200);
	}
}

/* Like igpu_ring2_push, but the payload lives OUT-OF-LINE at the absolute guest-physical address
 * `payload_dma` (a coherent DMA buffer the caller owns) instead of the ring's fixed per-slot region.
 * The host DMA-reads `payload_len` bytes from that address (flags & IGPU_DESC_F_PAYLOAD_ABS). This is
 * how a body too large for IGPU_RING2_PSTRIDE — a forwarded draw carrying the app's SPIR-V — reaches
 * the host. Caller holds ring_lock and must keep `payload_dma` alive until the submit retires.
 * Returns the host-retired seqno, or leaves the ring unchanged (returns retired) if full. */
static u32 igpu_ring2_push_abs(struct igpu_device *idev, u32 msg_type,
			       dma_addr_t payload_dma, u32 payload_len)
{
	struct igpu_ring_indices *idx = idev->ring2_idx;
	u8 *descs = idev->ring2;
	u32 tail = READ_ONCE(idx->tail);
	u32 head = virt_load_acquire(&idx->head);
	struct igpu_descriptor *d;
	u32 slot;
	u64 seq;

	if ((u32)(tail - head) >= IGPU_RING2_CAP)
		return (u32)virt_load_acquire(&idx->seqno_retired);

	slot = tail & (IGPU_RING2_CAP - 1);
	d = (struct igpu_descriptor *)(descs + slot * sizeof(*d));
	seq = READ_ONCE(idx->seqno_submit) + 1;   /* monotonic — see igpu_ring2_push */

	d->msg_type = msg_type;
	d->flags = IGPU_DESC_F_PAYLOAD_ABS;
	d->len = payload_len;
	d->data_offset = 0;                 /* ignored under PAYLOAD_ABS */
	d->seqno = seq;
	d->payload_addr = (u64)payload_dma;

	WRITE_ONCE(idx->seqno_submit, seq);
	virt_store_release(&idx->tail, tail + 1);    /* descriptor visible before tail */

	iowrite32(1, idev->bar0 + REG_DOORBELL_CMD0);
	return (u32)virt_load_acquire(&idx->seqno_retired);
}

/* 3D render-node submit: wrap a VulkanWorkload as a SUBMIT_CMD{VULKAN_VENUSLIKE} on the command
 * ring so the host replays it on the physical GPU. The vfio-user doorbell write is synchronous
 * (the host has drained the ring by the time igpu_ring2_push returns), so the retire poll below
 * almost always sees completion immediately; it's a bounded belt-and-suspenders wait. Returns 0 on
 * completion, -EBUSY if the ring is full, -ETIMEDOUT if the host never retired. */
static int igpu_submit_3d(struct igpu_device *idev, const struct igpu_vulkan_workload *wl)
{
	u8 buf[sizeof(struct igpu_submit_cmd) + sizeof(struct igpu_vulkan_workload)];
	struct igpu_submit_cmd sc = {
		.ctx_id = 0,
		.encoding = ENC_VULKAN_VENUSLIKE,
		.payload_len = sizeof(*wl),
	};
	u64 want = 0;
	int i;

	memcpy(buf, &sc, sizeof(sc));
	memcpy(buf + sizeof(sc), wl, sizeof(*wl));

	/* The command ring is shared with the display path and the host drains it asynchronously, so
	 * a burst of fbcon flips can transiently fill the 16-slot ring. Detect a real push via the
	 * seqno_submit delta (igpu_ring2_push returns the *retired* seqno, which can legitimately be 0
	 * right after a valid push — so its return can't distinguish "pushed" from "full"). When full,
	 * kick the doorbell to prompt the host to drain, wait, and retry. */
	for (i = 0; i < 64; i++) {
		u64 before, after;

		mutex_lock(&idev->ring_lock);
		before = READ_ONCE(idev->ring2_idx->seqno_submit);
		igpu_ring2_push(idev, MSG_SUBMIT_CMD, buf, sizeof(buf));
		after = READ_ONCE(idev->ring2_idx->seqno_submit);
		mutex_unlock(&idev->ring_lock);

		if (after != before) {
			want = after;   /* the descriptor seqno this submit will retire at */
			break;
		}
		iowrite32(1, idev->bar0 + REG_DOORBELL_CMD0);   /* nudge the drain, then wait for a slot */
		udelay(50);
	}
	if (!want)
		return -EBUSY;   /* ring stayed full — a real ICD would back-pressure further */

	return igpu_wait_retire(idev, want);
}

/* DRM_IOCTL_INFINIGPU_SUBMIT3D: the render-node entrypoint. Replay one hand-rolled Vulkan workload
 * on the host GPU and receive the R8G8B8A8 result into the caller's GEM buffer. This is the guest
 * side of the own-remoting 3D datapath — a thin ICD (or the test submitter) drives it; the host's
 * submit_vulkan executes it on the physical GPU and DMA-writes the pixels back to bo's dma_addr. */
static int igpu_ioctl_submit3d(struct drm_device *dev, void *data, struct drm_file *file)
{
	struct igpu_device *idev = to_igpu(dev);
	struct drm_infinigpu_submit3d *args = data;
	struct drm_gem_object *obj;
	struct drm_gem_dma_object *dma_obj;
	struct igpu_vulkan_workload wl;
	u64 need;
	int ret;

	if (!idev->ring_drainer)
		return -ENODEV;   /* 3D rides the real command ring; this host does not advertise it */
	if (args->op > VK_OP_TRIANGLE)
		return -EINVAL;
	if (args->width == 0 || args->height == 0 ||
	    args->width > 16384 || args->height > 16384)
		return -EINVAL;

	/* Fixed 4 here, unlike the forwarded path: this ioctl only carries the built-in CLEAR/TRIANGLE
	 * workloads, which the host always renders as RGBA8 — there is no format field for the guest to
	 * choose with. Don't copy this line into a path that has one. */
	need = (u64)args->width * args->height * 4;

	obj = drm_gem_object_lookup(file, args->bo_handle);
	if (!obj)
		return -ENOENT;
	if (obj->size < need) {
		drm_gem_object_put(obj);
		return -EINVAL;   /* result buffer too small for the requested geometry */
	}
	dma_obj = to_drm_gem_dma_obj(obj);

	memset(&wl, 0, sizeof(wl));
	wl.op = args->op;
	wl.width = args->width;
	wl.height = args->height;
	memcpy(wl.bg, args->bg, sizeof(wl.bg));   /* opaque f32 bits — passed straight through */
	wl.scanout_addr = dma_obj->dma_addr;      /* host DMA-writes the render here */

	ret = igpu_submit_3d(idev, &wl);
	drm_gem_object_put(obj);
	return ret;
}

/* Out-of-line SUBMIT_CMD{VULKAN_VENUSLIKE}: publish `staging_dma` (a coherent DMA buffer holding a
 * submit_cmd header + forwarded body) on the command ring via PAYLOAD_ABS and wait for the host to
 * retire it. Same push-detect-retire dance as igpu_submit_3d; the caller must keep the DMA buffer
 * alive until this returns (the host DMA-reads it during the synchronous doorbell). */
static int igpu_submit_forwarded(struct igpu_device *idev, dma_addr_t staging_dma, u32 total_len,
				 u64 *out_seqno)
{
	u64 want = 0;
	int i;

	*out_seqno = 0;
	for (i = 0; i < 64; i++) {
		u64 before, after;

		mutex_lock(&idev->ring_lock);
		before = READ_ONCE(idev->ring2_idx->seqno_submit);
		igpu_ring2_push_abs(idev, MSG_SUBMIT_CMD, staging_dma, total_len);
		after = READ_ONCE(idev->ring2_idx->seqno_submit);
		mutex_unlock(&idev->ring_lock);

		if (after != before) {
			want = after;
			break;
		}
		iowrite32(1, idev->bar0 + REG_DOORBELL_CMD0);   /* nudge the drain, then retry */
		udelay(50);
	}
	if (!want)
		return -EBUSY;   /* nothing was published, so the caller's buffer is not referenced */

	/* Reported even on failure: the descriptor IS live at this seqno, and the caller needs it to
	 * decide whether its staging buffer can be freed or has to be quarantined. */
	*out_seqno = want;
	return igpu_wait_retire(idev, want);
}

/* Largest forwarded body we stage in one physically-contiguous coherent buffer. With sampled textures
 * now forwarded BY REFERENCE (ABI 0.14 res_id blobs, not inlined), a real compositor frame's payload is
 * SPIR-V (a few KB) + its batched vertex/index/SSBO geometry — measured at ~1.006 MiB for a full-screen
 * 1920x1080 GNOME-shell composite, which JUST overflowed the old 1 MiB cap (→ -EINVAL → the guest ICD
 * manufactured VK_ERROR_DEVICE_LOST → black screen). 4 MiB covers that with headroom while staying
 * within the buddy allocator's MAX_ORDER (the ~1 MiB payload rounds to an order-9 2 MiB alloc; 4 MiB is
 * order-10, still reliably contiguous — the old 8 MiB inline-texture payloads that DIDN'T fit are gone).
 * A frame that outgrows this needs the vertex/SSBO data moved by-reference too (a follow-up), not a
 * bigger contiguous alloc. Still bounds a hostile allocation. */
#define IGPU_FWD_MAX_PAYLOAD (4u << 20)

/* One staging buffer the host may still be reading — see igpu_device::fwd_quarantine. */
struct igpu_fwd_staging {
	struct list_head link;
	void *cpu;
	dma_addr_t dma;
	size_t len;
	u64 seqno;      /* free once seqno_retired has passed this */
};

/* How many spare staging buffers to keep. A compositor frame is one submit at a time, so one buffer
 * covers steady state; the rest absorb a burst of concurrent GL clients without the pool thrashing.
 * Anything beyond this is freed on return rather than held — the buffers are large. */
#define IGPU_FWD_POOL_MAX 4

/* Return a staging buffer to the pool, or free it if the pool is full. May sleep. */
static void igpu_fwd_staging_put(struct igpu_device *idev, struct igpu_fwd_staging *st)
{
	bool keep;

	spin_lock(&idev->fwd_quarantine_lock);
	keep = idev->fwd_free_count < IGPU_FWD_POOL_MAX;
	if (keep) {
		list_add(&st->link, &idev->fwd_free);
		idev->fwd_free_count++;
	}
	spin_unlock(&idev->fwd_quarantine_lock);

	if (!keep) {
		dma_free_coherent(idev->drm.dev, st->len, st->cpu, st->dma);
		kfree(st);
	}
}

/* Move every quarantined buffer the host is provably done with back into the pool. Cheap and
 * amortised: called at the top of each forwarded submit, so a transient stall self-heals on the next
 * frame without needing a worker. */
static void igpu_fwd_quarantine_drain(struct igpu_device *idev)
{
	u64 retired;
	LIST_HEAD(reclaimed);
	struct igpu_fwd_staging *st, *tmp;

	if (list_empty(&idev->fwd_quarantine))
		return;

	retired = virt_load_acquire(&idev->ring2_idx->seqno_retired);
	spin_lock(&idev->fwd_quarantine_lock);
	list_for_each_entry_safe(st, tmp, &idev->fwd_quarantine, link)
		if (igpu_seqno_passed(retired, st->seqno))
			list_move(&st->link, &reclaimed);
	spin_unlock(&idev->fwd_quarantine_lock);

	/* Outside the lock: the put may free, and dma_free_coherent() can sleep. */
	list_for_each_entry_safe(st, tmp, &reclaimed, link) {
		list_del(&st->link);
		igpu_fwd_staging_put(idev, st);
	}
}

/* A staging buffer of at least `need` bytes: reused from the pool when one fits, else allocated.
 *
 * Allocations are rounded to a power of two so a stream of slightly-different payload sizes settles on
 * a handful of reusable sizes instead of missing the pool every frame. Returns NULL on failure. */
static struct igpu_fwd_staging *igpu_fwd_staging_get(struct igpu_device *idev, size_t need)
{
	struct igpu_fwd_staging *st, *tmp, *found = NULL;
	size_t len;

	spin_lock(&idev->fwd_quarantine_lock);
	list_for_each_entry_safe(st, tmp, &idev->fwd_free, link) {
		if (st->len < need)
			continue;
		list_del(&st->link);
		idev->fwd_free_count--;
		found = st;
		break;
	}
	spin_unlock(&idev->fwd_quarantine_lock);
	if (found)
		return found;

	len = roundup_pow_of_two(need);
	found = kzalloc(sizeof(*found), GFP_KERNEL);
	if (!found)
		return NULL;
	found->cpu = dma_alloc_coherent(idev->drm.dev, len, &found->dma, GFP_KERNEL);
	if (!found->cpu) {
		kfree(found);
		return NULL;
	}
	found->len = len;
	return found;
}

/* Park a staging buffer whose submit did not retire, so it goes back into circulation only once the
 * host is provably done reading it. */
static void igpu_fwd_quarantine_add(struct igpu_device *idev, struct igpu_fwd_staging *st, u64 seqno)
{
	st->seqno = seqno;
	spin_lock(&idev->fwd_quarantine_lock);
	list_add_tail(&st->link, &idev->fwd_quarantine);
	spin_unlock(&idev->fwd_quarantine_lock);
}

/* Bytes the host writes back per pixel for a forwarded render target in wire tag `tag`
 * (infinigpu_abi::wire::tex_format — guest/icd/infinigpu_forwarded.h has the authoritative list;
 * this is the hand-kept kernel mirror, like the workload structs above). 0 means "reject": either a
 * tag this kernel does not know, or one that can never be a colour target.
 *
 * The size check below used to assume 4. That was wrong in both directions. Too STRICT below 4 bpp:
 * Firefox's WebRender renders its glyph atlas into a 2048x2048 R8 target, whose BO is correctly 4 MiB,
 * and the check demanded 16 MiB — so a perfectly valid submit came back -EINVAL, the ICD turned that
 * into VK_ERROR_DEVICE_LOST, and since a lost device stays lost the browser rendered black from then
 * on. Too LAX above 4 bpp: an fp16 (8 B) or fp32 (16 B) target passed a check for a quarter of the
 * bytes the host then DMA-wrote into the BO, which is the overflow the surrounding code believes it
 * has already excluded. Both disappear once the check uses the format the host will actually use.
 *
 * Block-compressed tags (BC4/BC5, 21-24) are deliberately absent: they are legal TEXTURES but never
 * legal colour targets — nothing rasterizes into compressed blocks — so they reject here rather than
 * being given a plausible-looking byte count. */
static u32 igpu_fwd_target_bpp(u32 tag)
{
	switch (tag) {
	case 1:                       return 1;  /* R8_UNORM */
	case 2: case 3: case 16:      return 2;  /* R8G8_UNORM, R16_SFLOAT, R16_UNORM */
	case 0: case 4: case 6:                  /* RGBA8_UNORM, R16G16_SFLOAT, R32_SFLOAT */
	case 9: case 10: case 11:                /* R8G8B8A8_SRGB, B10G11R11, A2B10G10R10 */
	case 14:                                /* B8G8R8A8_UNORM; 12/13 are sampled-only */
	case 15: case 17:             return 4;  /* B8G8R8A8_SRGB, R16G16_UNORM */
	case 5: case 7: case 18:      return 8;  /* R16G16B16A16_SFLOAT, R32G32_SFLOAT, R16G16B16A16_UNORM */
	case 8: case 19: case 20:     return 16; /* R32G32B32A32 SFLOAT/UINT/SINT */
	default:                      return 0;  /* unknown or non-renderable — fail closed */
	}
}

/* DRM_IOCTL_INFINIGPU_SUBMIT_FORWARDED: the thin Mesa ICD's submit entrypoint. The caller hands us a
 * pre-serialized forwarded-draw body (VulkanWorkload + ForwardedDrawTail + the app's SPIR-V); we wrap
 * it as a SUBMIT_CMD{VULKAN_VENUSLIKE}, patch the workload's geometry + scanout target to the named
 * GEM buffer (so the host DMA-writes the render into a buffer we validated the size of), and replay
 * it on the host GPU. The body is too large for the ring's inline slot, so it rides out-of-line. */
static int igpu_ioctl_submit_forwarded(struct drm_device *dev, void *data, struct drm_file *file)
{
	struct igpu_device *idev = to_igpu(dev);
	struct drm_infinigpu_submit_forwarded *args = data;
	struct drm_gem_object *obj;
	struct drm_gem_dma_object *dma_obj;
	struct igpu_submit_cmd *sc;
	struct igpu_vulkan_workload *wl;
	struct igpu_fwd_staging *stage;
	dma_addr_t staging_dma;
	void *staging;
	u32 total_len, bpp;
	u64 pixels, need;
	u64 submitted_seqno = 0;
	int ret;

	if (!idev->ring_drainer)
		return -ENODEV;   /* 3D rides the real command ring; this host does not advertise it */
	if (args->width == 0 || args->height == 0 ||
	    args->width > 16384 || args->height > 16384)
		return -EINVAL;

	/* Release anything an earlier stalled submit parked, now that the host has moved on. Doing it
	 * here rather than from a worker keeps the recovery on the path that caused the stall. */
	igpu_fwd_quarantine_drain(idev);
	/* The body must at least contain the VulkanWorkload we patch; cap it to bound the DMA alloc. */
	if (args->payload_len < sizeof(struct igpu_vulkan_workload) ||
	    args->payload_len > IGPU_FWD_MAX_PAYLOAD)
		return -EINVAL;

	obj = drm_gem_object_lookup(file, args->bo_handle);
	if (!obj)
		return -ENOENT;
	dma_obj = to_drm_gem_dma_obj(obj);
	/* The target-size check needs the render-target FORMAT, which lives in the payload — so it can
	 * only run once the payload is in kernel memory, below. Checking it here against the userspace
	 * copy would validate bytes the guest is still free to change before we copy them. */

	total_len = sizeof(struct igpu_submit_cmd) + args->payload_len;
	stage = igpu_fwd_staging_get(idev, total_len);
	if (!stage) {
		drm_gem_object_put(obj);
		return -ENOMEM;
	}
	staging = stage->cpu;
	staging_dma = stage->dma;

	/* [submit_cmd header][forwarded body]. Copy the body from userspace first, then stamp the
	 * header and the fields the host trusts for its DMA writeback (width/height/scanout_addr) — we
	 * OVERWRITE whatever the ICD encoded so the host's write size can't exceed the buffer we
	 * size-check below. A hostile/buggy userspace can't make the host DMA past the target BO. */
	if (copy_from_user(staging + sizeof(struct igpu_submit_cmd),
			   u64_to_user_ptr(args->payload_ptr), args->payload_len)) {
		ret = -EFAULT;
		goto out;
	}

	sc = staging;
	memset(sc, 0, sizeof(*sc));
	sc->ctx_id = 0;
	sc->encoding = ENC_VULKAN_VENUSLIKE;
	sc->payload_len = args->payload_len;

	wl = staging + sizeof(struct igpu_submit_cmd);
	wl->width = args->width;
	wl->height = args->height;

	/* How many bytes the host will write back = width * height * bytes_per_pixel(color_format).
	 * Read the format from the KERNEL copy, so the value validated here is byte-for-byte the value
	 * the host will act on; the guest cannot change it after the fact. width/height were just
	 * stamped from the ioctl args, so all three inputs to `need` are ones we control or have read
	 * exactly once. An unknown or non-renderable tag has no defensible size, so it is refused. */
	bpp = igpu_fwd_target_bpp(wl->color_format);
	if (bpp == 0) {
		ret = -EINVAL;
		goto out;
	}
	if (check_mul_overflow((u64)args->width, (u64)args->height, &pixels) ||
	    check_mul_overflow(pixels, (u64)bpp, &need)) {
		ret = -EOVERFLOW;
		goto out;
	}
	/* THE SUB-BUFFER BOUND. `bo_offset` lets a sub-allocated colour image be rendered into
	 * DIRECTLY, which is the whole point of the field — but it also lets userspace name where in the
	 * buffer the host's DMA lands, so it is checked with the same care as the geometry: the render
	 * must fit ENTIRELY inside the object from that offset on. Written as a subtraction against
	 * `obj->size` rather than as `bo_offset + need <= obj->size` because both operands are u64 under
	 * userspace control and the sum is what would wrap. An offset equal to the size leaves zero bytes
	 * and is refused by the same comparison, since `need` is non-zero (width, height and bpp all are).
	 *
	 * `dma_addr + bo_offset` cannot wrap for an offset this check passed: the buffer occupies
	 * [dma_addr, dma_addr + obj->size) in the device's address space by construction. */
	if (args->bo_offset > obj->size || need > obj->size - args->bo_offset) {
		ret = -EINVAL;   /* result buffer too small for the requested geometry at this offset */
		goto out;
	}

	/* Host DMA-writes the render here — a validated size at a validated offset. */
	wl->scanout_addr = dma_obj->dma_addr + args->bo_offset;

	ret = igpu_submit_forwarded(idev, staging_dma, total_len, &submitted_seqno);

out:
	/* RECYCLE ONLY WHAT THE HOST IS DONE WITH. `submitted_seqno` is non-zero exactly when a
	 * descriptor carrying this buffer's address was published, and `ret` says whether the host
	 * retired it. An unretired descriptor still points here, so the buffer is quarantined instead —
	 * see igpu_device::fwd_quarantine for what handing it back would give a hostile caller. Errors
	 * BEFORE the push (copy_from_user, a bad format, a too-small target) never published anything, so
	 * those return to the pool immediately, which is the common failure. */
	if (submitted_seqno && ret)
		igpu_fwd_quarantine_add(idev, stage, submitted_seqno);
	else
		igpu_fwd_staging_put(idev, stage);
	drm_gem_object_put(obj);
	return ret;
}

/* Emit CREATE_BLOB + ATTACH_BACKING for [addr, addr+size) and return a fresh res_id — WITHOUT a scanout
 * bind or the display fbcache. This is the bind-less sibling of igpu_resource_register, for registering
 * an arbitrary buffer (a sampled texture) as a host-readable blob so a forwarded submit can reference it
 * by res_id instead of inlining its pixels. Single contiguous segment (drm_gem_dma / CMA). Caller holds
 * ring_lock. Returns 0 on a full ring. */
static u32 igpu_blob_register(struct igpu_device *idev, dma_addr_t addr, u64 size)
{
	struct igpu_resource_create_blob cb;
	struct { struct igpu_attach_backing h; struct igpu_mem_entry e; } __packed ab;
	u32 res_id = ++idev->next_res_id;

	cb.res_id = res_id; cb.ctx_id = 0; cb.blob_mem = 1; cb.blob_flags = 0; cb.size = size;
	if (!igpu_ring2_push(idev, MSG_RESOURCE_CREATE_BLOB, &cb, sizeof(cb)))
		return 0;
	ab.h.res_id = res_id; ab.h.num_entries = 1;
	ab.e.addr = addr; ab.e.length = size;
	if (!igpu_ring2_push(idev, MSG_RESOURCE_ATTACH_BACKING, &ab, sizeof(ab))) {
		/* THE CREATE LANDED AND THE BACKING DID NOT, so the host now holds a blob with no pages
		 * that nothing will ever reference again. Returning 0 without this leaves it there for
		 * the lifetime of the VM — and a ring full enough to drop the second message is exactly
		 * the state a caller retries in, so the leak compounds under the load that caused it.
		 * The DESTROY can itself be dropped (the ring is full, after all), which is why it is
		 * attempted rather than assumed. */
		if (!igpu_ring2_push(idev, MSG_RESOURCE_DESTROY, &res_id, sizeof(res_id)))
			drm_dbg(&idev->drm,
				"blob res %u created without backing and could not be destroyed: "
				"the command ring is full\n", res_id);
		return 0;
	}
	return res_id;
}

/* DRM_IOCTL_INFINIGPU_REGISTER_BLOB: register a GEM buffer's backing (at a byte offset, for a chosen
 * length) as a host blob and hand the res_id back to userspace. The ICD uses it so a compositor's window
 * textures ride the host's guest-page mapping (zero contiguous-DMA payload) instead of being inlined in
 * the forwarded submit — an 8 MiB texture can't fit the 1 MiB IGPU_FWD_MAX_PAYLOAD cap. */
/* ---- Per-client blob ownership ----
 *
 * A res_id is a host-wide name, and DRM_IOCTL_INFINIGPU_UNREGISTER_BLOB used to accept ANY of them
 * from ANY DRM_RENDER_ALLOW client: an unprivileged process could destroy another VM client's
 * textures — or the DISPLAY path's scanout blob, which the KMS code registers and the host then
 * flushes into, by walking the small dense res_id space. There was also no .postclose, so every blob
 * a client held when it crashed stayed alive host-side for the lifetime of the VM; a compositor
 * restart loop leaks them steadily.
 *
 * So a blob now belongs to the drm_file that registered it. Only its owner can destroy it, and
 * whatever an owner still holds at close is destroyed for it. Resources the DISPLAY path registers
 * belong to no file and are therefore unreachable from this ioctl, which is exactly right. */
struct igpu_file_blob {
	struct list_head link;
	u32 res_id;
};

struct igpu_file {
	struct list_head blobs;
	struct mutex lock;   /* one client may register from several threads */
};

static int igpu_drm_open(struct drm_device *dev, struct drm_file *file)
{
	struct igpu_file *ifile = kzalloc(sizeof(*ifile), GFP_KERNEL);

	if (!ifile)
		return -ENOMEM;
	INIT_LIST_HEAD(&ifile->blobs);
	mutex_init(&ifile->lock);
	file->driver_priv = ifile;
	return 0;
}

/* Record a blob this client now owns. On allocation failure the blob is destroyed rather than left
 * untracked: an untracked blob is one nobody can free and nobody can name, which is the leak this
 * bookkeeping exists to prevent. Caller does NOT hold ring_lock. */
static int igpu_file_blob_add(struct igpu_device *idev, struct drm_file *file, u32 res_id)
{
	struct igpu_file *ifile = file->driver_priv;
	struct igpu_file_blob *fb;

	if (!ifile)
		return -EINVAL;
	fb = kzalloc(sizeof(*fb), GFP_KERNEL);
	if (!fb) {
		mutex_lock(&idev->ring_lock);
		igpu_ring2_push(idev, MSG_RESOURCE_DESTROY, &res_id, sizeof(res_id));
		mutex_unlock(&idev->ring_lock);
		return -ENOMEM;
	}
	fb->res_id = res_id;
	mutex_lock(&ifile->lock);
	list_add_tail(&fb->link, &ifile->blobs);
	mutex_unlock(&ifile->lock);
	return 0;
}

/* Claim `res_id` for destruction iff this client registered it. Returns true when the caller may go
 * on to push RESOURCE_DESTROY; the entry is removed either way, so a double-unregister is a clean
 * -ENOENT rather than a second destroy of a res_id the host may already have reassigned. */
static bool igpu_file_blob_take(struct drm_file *file, u32 res_id)
{
	struct igpu_file *ifile = file->driver_priv;
	struct igpu_file_blob *fb, *tmp;
	bool found = false;

	if (!ifile)
		return false;
	mutex_lock(&ifile->lock);
	list_for_each_entry_safe(fb, tmp, &ifile->blobs, link) {
		if (fb->res_id != res_id)
			continue;
		list_del(&fb->link);
		kfree(fb);
		found = true;
		break;
	}
	mutex_unlock(&ifile->lock);
	return found;
}

static void igpu_drm_postclose(struct drm_device *dev, struct drm_file *file)
{
	struct igpu_device *idev = to_igpu(dev);
	struct igpu_file *ifile = file->driver_priv;
	struct igpu_file_blob *fb, *tmp;

	if (!ifile)
		return;
	/* Whatever this client still holds — including everything a CRASHED one left. */
	mutex_lock(&idev->ring_lock);
	list_for_each_entry_safe(fb, tmp, &ifile->blobs, link) {
		igpu_ring2_push(idev, MSG_RESOURCE_DESTROY, &fb->res_id, sizeof(fb->res_id));
		list_del(&fb->link);
		kfree(fb);
	}
	mutex_unlock(&idev->ring_lock);
	mutex_destroy(&ifile->lock);
	kfree(ifile);
	file->driver_priv = NULL;
}

static int igpu_ioctl_register_blob(struct drm_device *dev, void *data, struct drm_file *file)
{
	struct igpu_device *idev = to_igpu(dev);
	struct drm_infinigpu_register_blob *args = data;
	struct drm_gem_object *obj;
	struct drm_gem_dma_object *dma_obj;
	u64 end;
	u32 res_id;
	int ret;

	if (!idev->ring_drainer)
		return -ENODEV;   /* blob messages only exist on the real command ring */
	obj = drm_gem_object_lookup(file, args->bo_handle);
	if (!obj)
		return -ENOENT;
	end = (u64)args->offset + args->size;
	if (args->size == 0 || end > obj->size) {   /* the blob must lie fully inside the buffer */
		drm_gem_object_put(obj);
		return -EINVAL;
	}
	dma_obj = to_drm_gem_dma_obj(obj);

	mutex_lock(&idev->ring_lock);
	res_id = igpu_blob_register(idev, dma_obj->dma_addr + args->offset, args->size);
	mutex_unlock(&idev->ring_lock);
	drm_gem_object_put(obj);

	if (!res_id)
		return -EBUSY;   /* ring full — the ICD falls back to inlining this texture's pixels */

	/* Record the ownership BEFORE handing the id back, so there is no window in which the client
	 * knows a res_id the kernel does not attribute to it. */
	ret = igpu_file_blob_add(idev, file, res_id);
	if (ret)
		return ret;   /* the blob was destroyed on the way out — see igpu_file_blob_add */
	args->res_id = res_id;
	return 0;
}

/* DRM_IOCTL_INFINIGPU_UNREGISTER_BLOB: release a res_id from register_blob (emit RESOURCE_DESTROY), so
 * the host's per-VM ResourceTable doesn't leak as textures churn (windows open/close). */
static int igpu_ioctl_unregister_blob(struct drm_device *dev, void *data, struct drm_file *file)
{
	struct igpu_device *idev = to_igpu(dev);
	struct drm_infinigpu_unregister_blob *args = data;

	if (!idev->ring_drainer)
		return -ENODEV;
	if (!args->res_id)
		return -EINVAL;
	/* ONLY THE OWNER. Without this any DRM_RENDER_ALLOW client could destroy any res_id — another
	 * client's textures, or the display path's scanout blob, which the host flushes frames into —
	 * by walking the small dense id space. The claim also removes the entry, so a double
	 * unregister is a clean -ENOENT instead of a second destroy of an id the host may have
	 * reassigned by then. */
	if (!igpu_file_blob_take(file, args->res_id))
		return -ENOENT;
	mutex_lock(&idev->ring_lock);
	igpu_ring2_push(idev, MSG_RESOURCE_DESTROY, &args->res_id, sizeof(args->res_id));
	mutex_unlock(&idev->ring_lock);
	return 0;
}

/* DRM_IOCTL_INFINIGPU_GET_PARAM — hand userspace one number it cannot read itself.
 *
 * The only consumer today is the ICD's ABI gate: the host's wire version lives in a BAR0 register,
 * BAR0 is the kernel's, and the ICD is the component that decides which fields to encode. Without
 * this the "gate on negotiated_minor >= N" written next to every size-changing field on this wire
 * had nowhere to read the number from.
 *
 * An unknown `param` is -EINVAL rather than a zero, so a newer userspace asking an older kernel gets
 * an answer it can distinguish from a real value of zero. */
static int igpu_ioctl_get_param(struct drm_device *dev, void *data, struct drm_file *file)
{
	struct igpu_device *idev = to_igpu(dev);
	struct drm_infinigpu_get_param *args = data;

	if (args->pad)
		return -EINVAL;

	switch (args->param) {
	case INFINIGPU_PARAM_ABI_VERSION:
		args->value = idev->abi_version;
		return 0;
	case INFINIGPU_PARAM_ABI_MIN_VERSION:
		args->value = ((u64)IGPU_ABI_MAJOR << 16) | IGPU_ABI_MINOR_MIN;
		return 0;
	case INFINIGPU_PARAM_SUBMIT_BO_OFFSET:
		args->value = 1;
		return 0;
	default:
		return -EINVAL;
	}
}

/* Register `fb`'s backing as a host blob (CREATE_BLOB + ATTACH_BACKING + SET_SCANOUT_BLOB) once,
 * caching addr->res_id so a re-flip of the same FB skips it. The initial scanout bind is done HERE
 * (it must be — the per-flip rebind alone never establishes the FIRST binding, which black-screens
 * the single-buffer case); igpu_flush_resource additionally re-binds per-flip so a compositor that
 * cycles several buffers keeps the head on whichever one it flips. Round-robin evicts (with DESTROY)
 * when the cache is full. Returns the res_id, or 0 on a full ring. Caller holds ring_lock. */
static u32 igpu_resource_register(struct igpu_device *idev, dma_addr_t addr,
				  u32 w, u32 h, u32 pitch)
{
	struct igpu_resource_create_blob cb;
	struct { struct igpu_attach_backing h; struct igpu_mem_entry e; } __packed ab;
	struct igpu_set_scanout_blob sb;
	u64 size = (u64)pitch * h;
	u32 res_id, i;

	for (i = 0; i < IGPU_FBCACHE; i++)
		if (idev->fbcache[i].valid && idev->fbcache[i].addr == addr &&
		    idev->fbcache[i].pitch == pitch && idev->fbcache[i].h == h &&
		    idev->fbcache[i].w == w)
			return idev->fbcache[i].res_id;

	res_id = ++idev->next_res_id;

	cb.res_id = res_id; cb.ctx_id = 0; cb.blob_mem = 1; cb.blob_flags = 0; cb.size = size;
	if (!igpu_ring2_push(idev, MSG_RESOURCE_CREATE_BLOB, &cb, sizeof(cb)))
		return 0;
	ab.h.res_id = res_id; ab.h.num_entries = 1;
	ab.e.addr = addr; ab.e.length = size;
	/* Same unwind as igpu_blob_register: a create that lands without its backing is a host-side
	 * resource nothing will ever name again. */
	if (!igpu_ring2_push(idev, MSG_RESOURCE_ATTACH_BACKING, &ab, sizeof(ab))) {
		igpu_ring2_push(idev, MSG_RESOURCE_DESTROY, &res_id, sizeof(res_id));
		return 0;
	}
	/* Bind the freshly-created blob to scanout head 0 right here, the moment the host knows
	 * the res exists (CREATE_BLOB + ATTACH_BACKING). This is the PROVEN-working initial bind
	 * (removing it black-screened the single-buffer/greeter case — the per-flip rebind alone
	 * did not establish the first binding). Track it in scanout_res_id so igpu_flush_resource's
	 * per-flip rebind fires only when the compositor actually flips to a DIFFERENT buffer. */
	sb.scanout_id = 0; sb.res_id = res_id; sb.width = w; sb.height = h;
	sb.format = WIRE_FMT_XRGB8888; sb.stride = pitch;
	/* The bind is the last of the three, and a blob created and backed but never bound is still a
	 * resource the host holds and the guest has forgotten — unwind it too. */
	if (!igpu_ring2_push(idev, MSG_SET_SCANOUT_BLOB, &sb, sizeof(sb))) {
		igpu_ring2_push(idev, MSG_RESOURCE_DESTROY, &res_id, sizeof(res_id));
		return 0;
	}
	idev->scanout_res_id = res_id;

	i = idev->fbcache_next;
	if (idev->fbcache[i].valid) {
		u32 old = idev->fbcache[i].res_id;

		/* `old` is never the currently-bound res: the bind above is UNCONDITIONAL and just set
		 * scanout_res_id to the freshly-minted res_id, which no cache slot can hold. There used to
		 * be an `if (old == idev->scanout_res_id) scanout_res_id = 0;` here — dead code that read
		 * like a live safety check, so a later reordering would have lost the protection its comment
		 * promised without anything failing.
		 *
		 * The eviction cannot simply move above the bind to make such a check reachable, either: the
		 * three pushes above unwind and return on failure, so evicting first would destroy a live
		 * resource and leave its cache slot naming it. If the bind is ever made conditional, the
		 * binding must be forgotten HERE, and then this needs the check back. */
		igpu_ring2_push(idev, MSG_RESOURCE_DESTROY, &old, sizeof(old));
	}
	idev->fbcache[i].addr = addr;
	idev->fbcache[i].res_id = res_id;
	idev->fbcache[i].w = w;
	idev->fbcache[i].h = h;
	idev->fbcache[i].pitch = pitch;
	idev->fbcache[i].valid = true;
	idev->fbcache_next = (i + 1) % IGPU_FBCACHE;
	return res_id;
}

/* PR4 present: register the FB as a blob (once) and flush only the damage rect via RESOURCE_FLUSH.
 * Returns false (caller falls back to the legacy full-frame path) if the ring couldn't take it. */
static bool igpu_flush_resource(struct igpu_device *idev, dma_addr_t addr,
				struct drm_framebuffer *fb, u32 dx, u32 dy, u32 dw, u32 dh)
{
	struct igpu_resource_flush rf;
	struct igpu_set_scanout_blob sb;
	u32 res_id;
	bool ok = false;

	mutex_lock(&idev->ring_lock);
	res_id = igpu_resource_register(idev, addr, fb->width, fb->height, fb->pitches[0]);
	if (res_id) {
		/* Point scanout head 0 at the buffer actually being flipped, so its RESOURCE_FLUSH
		 * resolves to a bound scanout host-side. Only when it changed (the compositor cycles
		 * a few buffers), so a static screen re-flushing one buffer costs no extra descriptor. */
		if (res_id != idev->scanout_res_id) {
			sb.scanout_id = 0; sb.res_id = res_id;
			sb.width = fb->width; sb.height = fb->height;
			sb.format = WIRE_FMT_XRGB8888; sb.stride = fb->pitches[0];
			igpu_ring2_push(idev, MSG_SET_SCANOUT_BLOB, &sb, sizeof(sb));
			idev->scanout_res_id = res_id;
		}
		rf.res_id = res_id; rf.x = dx; rf.y = dy; rf.w = dw; rf.h = dh; rf.reserved = 0;
		igpu_ring2_push(idev, MSG_RESOURCE_FLUSH, &rf, sizeof(rf));
		ok = true;
	}
	mutex_unlock(&idev->ring_lock);
	return ok;
}

static void igpu_flush(struct igpu_device *idev, struct drm_plane_state *state)
{
	struct drm_framebuffer *fb = state->fb;
	dma_addr_t addr;

	if (!fb)
		return;
	addr = drm_fb_dma_get_gem_addr(fb, state, 0);
	if (idev->ring_drainer) {
		/* Best-effort; a full ring drops this frame (the next flip retries). Never fall back
		 * to the legacy path here — it reprograms CMD_RING_BASE away from the real ring. */
		igpu_flush_resource(idev, addr, fb, 0, 0, fb->width, fb->height);
		return;
	}
	igpu_submit_scanout(idev, addr, fb->width, fb->height, fb->pitches[0],
			    WIRE_FMT_XRGB8888);
}

/* Accelerated present: submit only the merged damage rect the compositor/fbcon attached.
 * Falls back to a full-frame present when there is no usable damage — a framebuffer swap,
 * a scaled plane, or the first flip after modeset (drm_atomic_helper_damage_merged returns
 * false), which is exactly when the host's persistent surface must be fully refreshed. */
static void igpu_flush_damaged(struct igpu_device *idev,
			       struct drm_plane_state *old_state,
			       struct drm_plane_state *state)
{
	struct drm_framebuffer *fb = state->fb;
	struct drm_rect damage;
	dma_addr_t addr;

	u32 dx, dy, dw, dh;

	if (!fb)
		return;
	addr = drm_fb_dma_get_gem_addr(fb, state, 0);

	if (!drm_atomic_helper_damage_merged(old_state, state, &damage)) {
		/* Full-frame: framebuffer swap / scaled plane / first flip after modeset. */
		if (idev->ring_drainer) {
			igpu_flush_resource(idev, addr, fb, 0, 0, fb->width, fb->height);
			return;
		}
		igpu_submit_scanout(idev, addr, fb->width, fb->height,
				    fb->pitches[0], WIRE_FMT_XRGB8888);
		return;
	}

	/* Clamp the merged box to the framebuffer (defensive; the host clamps too). */
	if (damage.x1 < 0)
		damage.x1 = 0;
	if (damage.y1 < 0)
		damage.y1 = 0;
	if (damage.x2 > (int)fb->width)
		damage.x2 = fb->width;
	if (damage.y2 > (int)fb->height)
		damage.y2 = fb->height;
	if (damage.x2 <= damage.x1 || damage.y2 <= damage.y1)
		return; /* zero-area after clamp: nothing changed */

	dx = damage.x1;
	dy = damage.y1;
	dw = damage.x2 - damage.x1;
	dh = damage.y2 - damage.y1;

	if (idev->ring_drainer) {
		igpu_flush_resource(idev, addr, fb, dx, dy, dw, dh);
		return;
	}

	igpu_submit_scanout_damaged(idev, addr, fb->width, fb->height,
				    fb->pitches[0], WIRE_FMT_XRGB8888,
				    dx, dy, dw, dh);
}

/* ---- vblank ----
 *
 * Without `drm_vblank_init()` this driver reported sequence 0 on every flip forever, which mutter
 * rejects ("Invalid sequence for VSYNC frame info") before falling back to a guessed composition
 * cadence — judder with a clean log. Initialising vblank is therefore not optional, but it is also
 * not free: it flips `drm_crtc_state.no_vblank` off, and from that moment
 * `drm_atomic_helper_wait_for_vblanks()` waits for a vblank that arrives AFTER the commit. Raising
 * one during the commit does not satisfy it — the helper samples the count after committing and
 * then waits for it to change again — so a driver that ticks from its flush path warns "vblank wait
 * timed out" on every commit. (Measured, both directions: no init → sequence 0; init with a
 * flush-driven tick → 57 timeouts in one boot.)
 *
 * So the cadence is generated, not derived from the flip: one hrtimer at the mode's refresh rate,
 * the model every virtual display driver uses. Flip events keep being sent the instant the host has
 * the frame — the lowest latency this device can offer, and unchanged from before — but they now
 * carry the count this timer maintains instead of a constant 0.
 *
 * The timer runs only between `.enable_vblank` and `.disable_vblank`, which DRM calls around actual
 * demand, so an idle CRTC costs nothing.
 */
static enum hrtimer_restart igpu_vblank_tick(struct hrtimer *t)
{
	struct igpu_device *idev = container_of(t, struct igpu_device, vblank_timer);

	drm_crtc_handle_vblank(igpu_crtc(idev));
	hrtimer_forward_now(t, idev->vblank_period);
	return HRTIMER_RESTART;
}

/* Start the cadence, taking the period from the mode actually programmed rather than a constant:
 * the connector advertises one fixed mode today, and hard-coding 60 Hz here would be a second place
 * to forget when that stops being true. `drm_mode_vrefresh()` returning 0 means no mode is set,
 * which cannot happen on an enabled CRTC — the 60 Hz fallback is there so a bad mode degrades to a
 * plausible cadence instead of dividing by zero. */
static int igpu_vblank_start(struct igpu_device *idev)
{
	struct drm_crtc *crtc = igpu_crtc(idev);
	int hz = crtc->state ? drm_mode_vrefresh(&crtc->state->adjusted_mode) : 0;

	if (hz <= 0)
		hz = 60;
	idev->vblank_period = ns_to_ktime(NSEC_PER_SEC / hz);
	hrtimer_start(&idev->vblank_timer, idev->vblank_period, HRTIMER_MODE_REL);
	return 0;
}

static void igpu_vblank_stop(struct igpu_device *idev)
{
	hrtimer_cancel(&idev->vblank_timer);
}

/* In the shape `drm_simple_display_pipe_funcs` asks for; the explicit-CRTC pipeline has its own pair
 * (it is compiled only on 6.6+, so they live with it rather than here). */
static int igpu_pipe_enable_vblank(struct drm_simple_display_pipe *pipe)
{
	return igpu_vblank_start(to_igpu(pipe->crtc.dev));
}

static void igpu_pipe_disable_vblank(struct drm_simple_display_pipe *pipe)
{
	igpu_vblank_stop(to_igpu(pipe->crtc.dev));
}

/* Complete one present: deliver its flip event stamped with a REAL, advancing vblank sequence, and
 * advance that sequence whether or not anyone asked for an event.
 *
 * The event is sent IMMEDIATELY rather than armed against the next vblank edge. On this device the
 * frame is already at the host by the time we are called, so waiting up to a refresh period to say
 * so would add latency and buy nothing. What changed is only the sequence it carries:
 * `drm_crtc_send_vblank_event()` reads the live count now that vblank is initialised, where it used
 * to take its `seq = 0` branch because `drm_dev_has_vblank()` was false.
 *
 * Two flips inside one refresh period therefore report the same sequence. That is not a defect — it
 * is what a 60 Hz display does — and it is the property mutter actually needs, a count that advances
 * with real time rather than one that never moves.
 */
static void igpu_finish_flip(struct drm_crtc *crtc)
{
	if (crtc->state->event) {
		spin_lock_irq(&crtc->dev->event_lock);
		drm_crtc_send_vblank_event(crtc, crtc->state->event);
		crtc->state->event = NULL;
		spin_unlock_irq(&crtc->dev->event_lock);
	}
}

/* ---- simple display pipe ---- */

static void igpu_pipe_enable(struct drm_simple_display_pipe *pipe,
			     struct drm_crtc_state *crtc_state,
			     struct drm_plane_state *plane_state)
{
	igpu_flush(to_igpu(pipe->crtc.dev), plane_state);
	drm_crtc_vblank_on(&pipe->crtc);
}

static void igpu_pipe_disable(struct drm_simple_display_pipe *pipe)
{
	/* nothing to tear down on the host for a stateless scan-out — but the CRTC's vblank must go
	 * off, which also flushes any event still armed against it. Skipping this leaves a client
	 * blocked on a flip that can no longer complete. */
	drm_crtc_vblank_off(&pipe->crtc);
}

static void igpu_pipe_update(struct drm_simple_display_pipe *pipe,
			     struct drm_plane_state *old_state)
{
	struct drm_crtc *crtc = &pipe->crtc;
	struct igpu_device *idev = to_igpu(crtc->dev);

	if (idev->accel_2d)
		igpu_flush_damaged(idev, old_state, pipe->plane.state);
	else
		igpu_flush(idev, pipe->plane.state);

	/* The flush above IS this device's vblank — the host has the frame. */
	igpu_finish_flip(crtc);
}

static const struct drm_simple_display_pipe_funcs igpu_pipe_funcs = {
	.enable = igpu_pipe_enable,
	.disable = igpu_pipe_disable,
	.update = igpu_pipe_update,
	.enable_vblank = igpu_pipe_enable_vblank,
	.disable_vblank = igpu_pipe_disable_vblank,
	/* prepare_fb left NULL: DRM calls drm_gem_plane_helper_prepare_fb() for us */
};

/* ---- explicit atomic pipeline (accel_cursor: primary + cursor plane + CRTC + encoder) ----
 *
 * When the device advertises CAP_CURSOR_PLANE we abandon the single-plane simple pipe for an
 * explicit primary + DRM_PLANE_TYPE_CURSOR plane, so compositors offload the cursor to the plane
 * (a cursor-only commit touches only the cursor plane and does NOT reflush the primary). The
 * cursor plane emits CURSOR_UPDATE instead of baking the sprite into the primary framebuffer.
 * Gated on kernel >= 6.6 (drm_plane_state.hotspot_x/y). Ships behind CAP_CURSOR_PLANE; the
 * simple-pipe path stays the default and the fallback. See docs/adr/CLIENT-PLANE-COMPOSITOR.md. */
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 6, 0)

static const u32 igpu_cursor_formats[] = { DRM_FORMAT_ARGB8888 };

static int igpu_check_plane(struct drm_plane *plane, struct drm_atomic_state *state,
			    bool can_position)
{
	struct drm_plane_state *new = drm_atomic_get_new_plane_state(state, plane);
	struct drm_crtc_state *crtc_state;

	if (!new->crtc || !new->fb)
		return 0;
	crtc_state = drm_atomic_get_new_crtc_state(state, new->crtc);
	return drm_atomic_helper_check_plane_state(new, crtc_state,
						   DRM_PLANE_NO_SCALING,
						   DRM_PLANE_NO_SCALING,
						   can_position, true);
}

static int igpu_primary_check(struct drm_plane *plane, struct drm_atomic_state *state)
{
	return igpu_check_plane(plane, state, false);
}

static void igpu_primary_update(struct drm_plane *plane, struct drm_atomic_state *state)
{
	struct igpu_device *idev = container_of(plane, struct igpu_device, primary);
	struct drm_plane_state *new = drm_atomic_get_new_plane_state(state, plane);
	struct drm_plane_state *old = drm_atomic_get_old_plane_state(state, plane);

	if (!new->fb)
		return;
	if (idev->accel_2d)
		igpu_flush_damaged(idev, old, new);
	else
		igpu_flush(idev, new);
}

static const struct drm_plane_helper_funcs igpu_primary_helper_funcs = {
	.prepare_fb = drm_gem_plane_helper_prepare_fb,
	.atomic_check = igpu_primary_check,
	.atomic_update = igpu_primary_update,
};

static int igpu_cursor_check(struct drm_plane *plane, struct drm_atomic_state *state)
{
	return igpu_check_plane(plane, state, true);
}

static void igpu_cursor_hide(struct igpu_device *idev)
{
	struct igpu_cursor_update cu = { 0 };

	cu.pos_x = idev->cursor_last_x;
	cu.pos_y = idev->cursor_last_y; /* flags=0 → VISIBLE clear */
	idev->cursor_had_fb = false;
	igpu_submit_cursor(idev, &cu);
}

static void igpu_cursor_update_plane(struct drm_plane *plane, struct drm_atomic_state *state)
{
	struct igpu_device *idev = container_of(plane, struct igpu_device, cursor);
	struct drm_plane_state *new = drm_atomic_get_new_plane_state(state, plane);
	struct drm_plane_state *old = drm_atomic_get_old_plane_state(state, plane);
	struct drm_framebuffer *fb = new->fb;
	struct igpu_cursor_update cu = { 0 };
	int dx, dy;

	if (!fb) {
		igpu_cursor_hide(idev);
		return;
	}

	cu.scanout_id = 0;
	cu.flags = CUR_VISIBLE | CUR_PREMULTIPLIED;
	cu.pos_x = new->crtc_x;
	cu.pos_y = new->crtc_y;
	cu.hot_x = new->hotspot_x;
	cu.hot_y = new->hotspot_y;
	cu.width = fb->width;
	cu.height = fb->height;
	cu.pitch = fb->pitches[0];
	cu.format = WIRE_FMT_B8G8R8A8;
	cu.shape_ref = drm_fb_dma_get_gem_addr(fb, new, 0);

	/* Pure move (same fb pointer) vs a new shape DEFINE (fb changed). */
	if (old && old->fb == fb)
		cu.flags |= CUR_MOVE_ONLY;

	/* Best-effort WARP: a jump with no incremental pointer motion (menu recenter, XWarpPointer).
	 * At the KMS layer there is no input provenance, so we approximate with a jump threshold. */
	dx = new->crtc_x - idev->cursor_last_x;
	dy = new->crtc_y - idev->cursor_last_y;
	if (idev->cursor_had_fb && (abs(dx) > 64 || abs(dy) > 64))
		cu.flags |= CUR_WARP;
	idev->cursor_last_x = new->crtc_x;
	idev->cursor_last_y = new->crtc_y;
	idev->cursor_had_fb = true;

	igpu_submit_cursor(idev, &cu);
}

static void igpu_cursor_disable(struct drm_plane *plane, struct drm_atomic_state *state)
{
	igpu_cursor_hide(container_of(plane, struct igpu_device, cursor));
}

static const struct drm_plane_helper_funcs igpu_cursor_helper_funcs = {
	.prepare_fb = drm_gem_plane_helper_prepare_fb,
	.atomic_check = igpu_cursor_check,
	.atomic_update = igpu_cursor_update_plane,
	.atomic_disable = igpu_cursor_disable,
};

static const struct drm_plane_funcs igpu_plane_funcs = {
	.update_plane = drm_atomic_helper_update_plane,
	.disable_plane = drm_atomic_helper_disable_plane,
	.destroy = drm_plane_cleanup,
	.reset = drm_atomic_helper_plane_reset,
	.atomic_duplicate_state = drm_atomic_helper_plane_duplicate_state,
	.atomic_destroy_state = drm_atomic_helper_plane_destroy_state,
};

static void igpu_crtc_atomic_flush(struct drm_crtc *crtc, struct drm_atomic_state *state)
{
	/* The plane updates of this commit have already gone to the host, so the flip is complete —
	 * mirrors the simple-pipe path. */
	igpu_finish_flip(crtc);
}

/* The pipe pair's counterpart, in `drm_crtc_funcs` shape — same timer, see the vblank note above. */
static int igpu_crtc_enable_vblank(struct drm_crtc *crtc)
{
	return igpu_vblank_start(to_igpu(crtc->dev));
}

static void igpu_crtc_disable_vblank(struct drm_crtc *crtc)
{
	igpu_vblank_stop(to_igpu(crtc->dev));
}

/* Vblank on/off must bracket the CRTC being driven at all: armed events are flushed by
 * `drm_crtc_vblank_off()`, and the counter cannot go live without the `on`. These are the only two
 * things this CRTC has to do at enable/disable — a stateless scan-out has nothing to program. */
static void igpu_crtc_atomic_enable(struct drm_crtc *crtc, struct drm_atomic_state *state)
{
	drm_crtc_vblank_on(crtc);
}

static void igpu_crtc_atomic_disable(struct drm_crtc *crtc, struct drm_atomic_state *state)
{
	drm_crtc_vblank_off(crtc);
}

static const struct drm_crtc_helper_funcs igpu_crtc_helper_funcs = {
	.atomic_flush = igpu_crtc_atomic_flush,
	.atomic_enable = igpu_crtc_atomic_enable,
	.atomic_disable = igpu_crtc_atomic_disable,
};

static const struct drm_crtc_funcs igpu_crtc_funcs = {
	.set_config = drm_atomic_helper_set_config,
	.page_flip = drm_atomic_helper_page_flip,
	.destroy = drm_crtc_cleanup,
	.reset = drm_atomic_helper_crtc_reset,
	.atomic_duplicate_state = drm_atomic_helper_crtc_duplicate_state,
	.atomic_destroy_state = drm_atomic_helper_crtc_destroy_state,
	.enable_vblank = igpu_crtc_enable_vblank,
	.disable_vblank = igpu_crtc_disable_vblank,
};

/* Build the explicit primary + cursor + CRTC + encoder pipeline. Returns 0 or a negative errno. */
static int igpu_init_cursor_pipeline(struct igpu_device *idev)
{
	struct drm_device *drm = &idev->drm;
	int ret;

	ret = drm_universal_plane_init(drm, &idev->primary, 0, &igpu_plane_funcs,
				       igpu_formats, ARRAY_SIZE(igpu_formats), NULL,
				       DRM_PLANE_TYPE_PRIMARY, NULL);
	if (ret)
		return ret;
	drm_plane_helper_add(&idev->primary, &igpu_primary_helper_funcs);
	if (idev->accel_2d)
		drm_plane_enable_fb_damage_clips(&idev->primary);

	ret = drm_universal_plane_init(drm, &idev->cursor, 0, &igpu_plane_funcs,
				       igpu_cursor_formats, ARRAY_SIZE(igpu_cursor_formats),
				       NULL, DRM_PLANE_TYPE_CURSOR, NULL);
	if (ret)
		return ret;
	drm_plane_helper_add(&idev->cursor, &igpu_cursor_helper_funcs);

	ret = drm_crtc_init_with_planes(drm, &idev->crtc, &idev->primary, &idev->cursor,
					&igpu_crtc_funcs, NULL);
	if (ret)
		return ret;
	drm_crtc_helper_add(&idev->crtc, &igpu_crtc_helper_funcs);

	ret = drm_simple_encoder_init(drm, &idev->encoder, DRM_MODE_ENCODER_VIRTUAL);
	if (ret)
		return ret;
	idev->encoder.possible_crtcs = drm_crtc_mask(&idev->crtc);

	return drm_connector_attach_encoder(&idev->connector, &idev->encoder);
}

#endif /* LINUX_VERSION_CODE >= 6.6 */

/* ---- connector: one virtual output with a fixed preferred mode ---- */

static int igpu_conn_get_modes(struct drm_connector *connector)
{
	/* Advertise the full standard (VESA-DMT/CVT) mode list up to 4K so the desktop's
	 * display settings expose a real resolution picker, and prefer 1920x1080 as a usable
	 * default instead of 1024x768. The whole datapath downstream (host present, encoder
	 * respawn, viewer) already re-adapts to any runtime resolution, so switching just
	 * works once the modes are offered. NOTE: a compositor that still pins to the preferred
	 * mode needs a synthesized EDID (physical size/DPI) here — do the 5-min in-guest
	 * `modetest -c` / GNOME-Displays diagnostic first to confirm before adding one. */
	int count = drm_add_modes_noedid(connector, 3840, 2160);

	drm_set_preferred_mode(connector, 1920, 1080);
	return count;
}

static const struct drm_connector_helper_funcs igpu_conn_helper_funcs = {
	.get_modes = igpu_conn_get_modes,
};

static const struct drm_connector_funcs igpu_connector_funcs = {
	.fill_modes = drm_helper_probe_single_connector_modes,
	.destroy = drm_connector_cleanup,
	.reset = drm_atomic_helper_connector_reset,
	.atomic_duplicate_state = drm_atomic_helper_connector_duplicate_state,
	.atomic_destroy_state = drm_atomic_helper_connector_destroy_state,
};

static const struct drm_mode_config_funcs igpu_mode_config_funcs = {
	/* _with_dirty wires drm_atomic_helper_dirtyfb, so fbcon/compositor damage
	 * (post-modeset console writes) triggers an atomic commit → a present. Without
	 * it, a directly-scanned-out DMA framebuffer only presents on the boot modeset,
	 * and a live desktop would freeze after boot. */
	.fb_create = drm_gem_fb_create_with_dirty,
	.atomic_check = drm_atomic_helper_check,
	.atomic_commit = drm_atomic_helper_commit,
};

/* ---- driver ---- */

DEFINE_DRM_GEM_DMA_FOPS(igpu_fops);

/* Driver ioctls. SUBMIT3D replays a Vulkan workload on the host GPU — the guest half of the
 * own-remoting 3D datapath.
 *
 * DRM_RENDER_ALLOW is kept on every one of them even though no render node is exposed today (see
 * the DRIVER_RENDER note on igpu_drm_driver). On the primary node it restricts nothing — it is the
 * permission a render-node client WOULD need — so leaving it in place means the day the render node
 * comes back, the ioctls are already callable without a second, easily-forgotten edit. */
static const struct drm_ioctl_desc igpu_ioctls[] = {
	DRM_IOCTL_DEF_DRV(INFINIGPU_SUBMIT3D, igpu_ioctl_submit3d, DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(INFINIGPU_SUBMIT_FORWARDED, igpu_ioctl_submit_forwarded, DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(INFINIGPU_REGISTER_BLOB, igpu_ioctl_register_blob, DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(INFINIGPU_UNREGISTER_BLOB, igpu_ioctl_unregister_blob, DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(INFINIGPU_GET_PARAM, igpu_ioctl_get_param, DRM_RENDER_ALLOW),
};

/* DRIVER_RENDER IS LOAD-BEARING FOR THE COMPOSITOR. Do not remove it — that was tried, measured, and
 * reverted on 2026-07-30; this note exists so the next person does not spend the afternoon again.
 *
 * The temptation is real. The render node this flag creates (/dev/dri/renderD128) cannot serve an
 * allocation, and that breaks Wayland clients (tracker A112). Measured in the guest:
 *
 *     /dev/dri/renderD128 -> gbm_create_device OK | gbm_bo_create NULL
 *     /dev/dri/card0      -> gbm_create_device OK | gbm_bo_create OK
 *     KMS: DRM_IOCTL_MODE_CREATE_DUMB failed: Permission denied
 *     pci id for fd 4: 1b36:0110, driver (null)
 *
 * Two things compose into that NULL: Mesa cannot map our PCI ID to a DRI driver, so GBM falls back
 * to the generic dumb-buffer path; and the DRM core forbids DRM_IOCTL_MODE_CREATE_DUMB to render
 * clients (drm_ioctl.c defines it without DRM_RENDER_ALLOW — kernel policy, which a driver cannot
 * override). The ioctl table above has no allocation entry, so a client that follows the standard
 * zwp_linux_dmabuf path — which is what the compositor points it at — gets a device it cannot
 * allocate on, and `gbm_create_device` SUCCEEDING means it finds out only when the allocation
 * silently returns NULL. Firefox rendered an empty window that way, showing whatever was behind it.
 *
 * DROPPING THE FLAG IS NOT THE FIX. With it removed, gnome-shell cannot scan out at all:
 *
 *     Failed to ensure KMS FB ID on /dev/dri/card0: drmModeAddFB failed: No such file or directory
 *
 * repeated for every frame, and the display froze on the last pre-session framebuffer while the
 * session itself stayed healthy (autologin fine, gnome-shell holding card0, no other errors). So
 * mutter's own scanout buffers depend on this node existing, even though a client's dmabuf
 * allocation on it fails — the two are not the same path, and only one of them works. Understanding
 * that difference is the open work in A112; it is the thing to establish BEFORE touching this line
 * again.
 *
 * The real end state stays what A112 says: make the render node allocable — an allocation ioctl here
 * (drm_gem_dma_create behind a DRM_INFINIGPU_CREATE_BO) AND the userspace that calls it, a Mesa
 * driver registered for 1b36:0110, which is also what makes `driver (null)` above go away. Both
 * halves, or neither.
 */
static const struct drm_driver igpu_drm_driver = {
	.driver_features = DRIVER_MODESET | DRIVER_ATOMIC | DRIVER_GEM | DRIVER_RENDER,
	.fops = &igpu_fops,
	.open = igpu_drm_open,
	.postclose = igpu_drm_postclose,
	.ioctls = igpu_ioctls,
	.num_ioctls = ARRAY_SIZE(igpu_ioctls),
	DRM_GEM_DMA_DRIVER_OPS,
	DRM_FBDEV_DMA_DRIVER_OPS,
	.name = "infinigpu",
	.desc = "infinigpu paravirtual display (Phase-0)",
	.major = 1,
	.minor = 2,   /* +INFINIGPU_{,UN}REGISTER_BLOB (texture-by-reference blob registration) */
};

/* Deterministic bring-up check, run only when `infinigpu.selftest=1`: present a recognizable gradient
 * through the legacy KMS ring path and confirm the host retired it. Runs before fbdev is up so it
 * cannot race a concurrent console flush. The host also dumps it as frame-0001.ppm.
 *
 * Returns 0 on a retired present and a negative errno otherwise, and the caller FAILS THE PROBE on
 * that — because a self-test whose failure branch only logs is not a check, it is a message. */
static int igpu_kms_selftest(struct igpu_device *idev)
{
	const u32 w = 128, h = 128;
	dma_addr_t dma;
	u32 *px, i, retired;
	void *buf;
	int ret;

	buf = dma_alloc_coherent(idev->drm.dev, w * h * 4, &dma, GFP_KERNEL);
	if (!buf) {
		dev_err(idev->drm.dev, "INFINIGPU-KMS: selftest buffer alloc failed\n");
		return -ENOMEM;
	}
	px = buf;
	for (i = 0; i < w * h; i++) {
		u32 x = i % w, y = i / w;
		/* XRGB8888: X=0xff, R=x*2, G=y*2, B=0x40 (non-blank everywhere) */
		px[i] = (0xffu << 24) | ((x * 2) << 16) | ((y * 2) << 8) | 0x40u;
	}
	wmb();
	retired = igpu_submit_scanout(idev, dma, w, h, w * 4, WIRE_FMT_XRGB8888);

	if (retired >= idev->seqno)
		dev_info(idev->drm.dev,
			 "INFINIGPU-KMS: PASS pipe present retired=%u seqno=%llu\n",
			 retired, idev->seqno);
	else
		dev_err(idev->drm.dev,
			"INFINIGPU-KMS: FAIL retired=%u seqno=%llu\n",
			retired, idev->seqno);

	ret = (retired >= idev->seqno) ? 0 : -EIO;
	dma_free_coherent(idev->drm.dev, w * h * 4, buf, dma);
	return ret;
}

static int igpu_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
	struct igpu_device *idev;
	struct drm_device *drm;
	void __iomem *bar0;
	u32 magic, abi, caps;
	int ret;

	BUILD_BUG_ON(sizeof(struct igpu_descriptor) != 32);
	BUILD_BUG_ON(sizeof(struct igpu_submit_cmd) != 40);
	BUILD_BUG_ON(sizeof(struct igpu_scanout_present) != 24);
	BUILD_BUG_ON(sizeof(struct igpu_scanout_present_damaged) != 40);
	BUILD_BUG_ON(offsetof(struct igpu_scanout_present_damaged, scanout_addr) != 16);
	BUILD_BUG_ON(offsetof(struct igpu_scanout_present_damaged, dx) != 24);
	BUILD_BUG_ON(sizeof(struct igpu_cursor_update) != 48);
	BUILD_BUG_ON(offsetof(struct igpu_cursor_update, pos_x) != 8);
	BUILD_BUG_ON(offsetof(struct igpu_cursor_update, shape_ref) != 32);
	/* PR4 real-ring wire structs (mirror infinigpu-abi; interop-verified by the guest-conformance
	 * crate). Pin the shared layouts here too. */
	BUILD_BUG_ON(sizeof(struct igpu_ring_indices) != 64);
	BUILD_BUG_ON(offsetof(struct igpu_ring_indices, seqno_retired) != 16);
	BUILD_BUG_ON(sizeof(struct igpu_resource_create_blob) != 24);
	BUILD_BUG_ON(sizeof(struct igpu_attach_backing) != 8);
	BUILD_BUG_ON(sizeof(struct igpu_mem_entry) != 16);
	BUILD_BUG_ON(sizeof(struct igpu_set_scanout_blob) != 24);
	BUILD_BUG_ON(sizeof(struct igpu_resource_flush) != 24);
	BUILD_BUG_ON(sizeof(struct igpu_vulkan_workload) != 40);
	BUILD_BUG_ON(offsetof(struct igpu_vulkan_workload, scanout_addr) != 32);
	/* Forwarded-submit uAPI: the naturally-packed args (4×u32 + u64) the ICD passes. */
	BUILD_BUG_ON(sizeof(struct drm_infinigpu_submit_forwarded) != 32);
	BUILD_BUG_ON(offsetof(struct drm_infinigpu_submit_forwarded, payload_ptr) != 16);
	BUILD_BUG_ON(offsetof(struct drm_infinigpu_submit_forwarded, bo_offset) != 24);
	/* The 3D SUBMIT_CMD body (header + workload) must fit one ring payload slot. */
	BUILD_BUG_ON(sizeof(struct igpu_submit_cmd) + sizeof(struct igpu_vulkan_workload) > IGPU_RING2_PSTRIDE);
	BUILD_BUG_ON((IGPU_RING2_CAP & (IGPU_RING2_CAP - 1)) != 0); /* power of two */

	ret = pcim_enable_device(pdev);
	if (ret)
		return ret;
	pci_set_master(pdev);

	ret = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(64));
	if (ret)
		return ret;

	ret = pcim_iomap_regions(pdev, BIT(0), KBUILD_MODNAME);
	if (ret)
		return ret;
	bar0 = pcim_iomap_table(pdev)[0];

	magic = ioread32(bar0 + REG_DEV_MAGIC);
	abi = ioread32(bar0 + REG_ABI_VERSION);
	caps = ioread32(bar0 + REG_DEV_CAPS);
	if (magic != DEV_MAGIC) {
		dev_err(&pdev->dev, "bad magic %#x (not an infinigpu device)\n", magic);
		return -ENODEV;
	}
	if ((abi >> 16) != IGPU_ABI_MAJOR) {
		dev_err(&pdev->dev,
			"host wire ABI %u.%u has a different MAJOR than this driver's %u.x — the ring "
			"and descriptor layout may differ, so refusing to bind\n",
			abi >> 16, abi & 0xffff, IGPU_ABI_MAJOR);
		return -ENODEV;
	}
	if ((abi & 0xffff) < IGPU_ABI_MINOR_MIN) {
		dev_err(&pdev->dev,
			"host wire ABI %u.%u is older than the %u.%u this driver stack speaks — refusing "
			"to bind rather than let every submit fail as a lost device\n",
			abi >> 16, abi & 0xffff, IGPU_ABI_MAJOR, IGPU_ABI_MINOR_MIN);
		return -ENODEV;
	}
	dev_info(&pdev->dev, "infinigpu magic=%#x abi=%u.%u caps=%#x\n",
		 magic, abi >> 16, abi & 0xffff, caps);

	idev = devm_drm_dev_alloc(&pdev->dev, &igpu_drm_driver, struct igpu_device, drm);
	if (IS_ERR(idev))
		return PTR_ERR(idev);
	drm = &idev->drm;
	idev->bar0 = bar0;
	idev->abi_version = abi;
	idev->accel_2d = !!(caps & CAP_DISPLAY_ACCEL);
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 6, 0)
	/* The explicit cursor-plane pipeline needs drm_plane_state.hotspot_x/y (6.6+). On older
	 * kernels we always fall back to the simple pipe (software cursor). */
	idev->accel_cursor = !!(caps & CAP_CURSOR_PLANE);
#endif
	mutex_init(&idev->ring_lock);
	INIT_LIST_HEAD(&idev->fwd_quarantine);
	INIT_LIST_HEAD(&idev->fwd_free);
	spin_lock_init(&idev->fwd_quarantine_lock);
	pci_set_drvdata(pdev, idev);

	idev->ring = dmam_alloc_coherent(&pdev->dev, PAGE_SIZE, &idev->ring_dma, GFP_KERNEL);
	if (!idev->ring)
		return -ENOMEM;

	/* PR4 real ring drainer: a shared RingIndices page + a descriptor/payload ring. Programming a
	 * non-zero CMD_RING_INDEX switches the host to the bounded two-phase drainer; the scanout path
	 * then registers each FB as a blob and flips via RESOURCE_FLUSH.
	 *
	 * Negotiated, not configured — see ring_drainer_param. A host that advertises CAP_POLL_SUBMIT
	 * gets the drainer (and therefore 3D) with no module argument at all. */
	idev->ring_drainer = ring_drainer_param >= 0 ? !!ring_drainer_param
						     : !!(caps & CAP_POLL_SUBMIT);
	if (ring_drainer_param >= 0)
		drm_info(drm, "ring drainer %s by module parameter (DEV_CAPS says %s)\n",
			 idev->ring_drainer ? "FORCED ON" : "FORCED OFF",
			 (caps & CAP_POLL_SUBMIT) ? "supported" : "unsupported");
	if (idev->ring_drainer) {
		size_t ring2_bytes = IGPU_RING2_CAP * sizeof(struct igpu_descriptor) +
				     IGPU_RING2_CAP * IGPU_RING2_PSTRIDE;

		idev->ring2_idx = dmam_alloc_coherent(&pdev->dev, PAGE_SIZE,
						      &idev->ring2_idx_dma, GFP_KERNEL);
		idev->ring2 = dmam_alloc_coherent(&pdev->dev, ring2_bytes,
						  &idev->ring2_dma, GFP_KERNEL);
		if (!idev->ring2_idx || !idev->ring2)
			return -ENOMEM;
		memset(idev->ring2_idx, 0, sizeof(*idev->ring2_idx));
		idev->next_res_id = 0;
		idev->scanout_res_id = 0;
		idev->fbcache_next = 0;

		iowrite32(lower_32_bits(idev->ring2_dma), bar0 + REG_CMD_RING_BASE_LO);
		iowrite32(upper_32_bits(idev->ring2_dma), bar0 + REG_CMD_RING_BASE_HI);
		iowrite32(IGPU_RING2_CAP, bar0 + REG_CMD_RING_SIZE);
		iowrite32(lower_32_bits(idev->ring2_idx_dma), bar0 + REG_CMD_RING_INDEX_LO);
		iowrite32(upper_32_bits(idev->ring2_idx_dma), bar0 + REG_CMD_RING_INDEX_HI);
		dev_info(&pdev->dev, "infinigpu: PR4 ring drainer enabled (cap=%u)\n",
			 IGPU_RING2_CAP);
	}

	iowrite32(GLOBAL_CTRL_ENABLE, bar0 + REG_GLOBAL_CTRL);

	ret = drmm_mode_config_init(drm);
	if (ret)
		return ret;
	drm->mode_config.funcs = &igpu_mode_config_funcs;
	drm->mode_config.min_width = 0;
	drm->mode_config.min_height = 0;
	/* 4K ceiling. Bounded by the host's 64 MiB per-present cap (3840x2160x4 = 33 MiB,
	 * well under); raise both together if going beyond ~4K. */
	drm->mode_config.max_width = 3840;
	drm->mode_config.max_height = 2160;
	drm->mode_config.preferred_depth = 24;

	ret = drm_connector_init(drm, &idev->connector, &igpu_connector_funcs,
				 DRM_MODE_CONNECTOR_VIRTUAL);
	if (ret)
		return ret;
	drm_connector_helper_add(&idev->connector, &igpu_conn_helper_funcs);

	if (idev->accel_cursor) {
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 6, 0)
		/* Explicit primary + cursor plane so the compositor offloads the cursor to a plane
		 * (advertised size) and the cursor leaves the primary framebuffer. */
		drm->mode_config.cursor_width = 256;
		drm->mode_config.cursor_height = 256;
		ret = igpu_init_cursor_pipeline(idev);
		if (ret)
			return ret;
#endif
	} else {
		ret = drm_simple_display_pipe_init(drm, &idev->pipe, &igpu_pipe_funcs,
						   igpu_formats, ARRAY_SIZE(igpu_formats),
						   NULL, &idev->connector);
		if (ret)
			return ret;

		/* Expose FB_DAMAGE_CLIPS so an atomic compositor (weston/mutter) can attach damage
		 * rects; the fbcon dirtyfb path sets damage directly on the plane state regardless.
		 * Without this, compositors commit full-frame and the accel path degrades to full
		 * presents — correct, just not accelerated. */
		if (idev->accel_2d)
			drm_plane_enable_fb_damage_clips(&idev->pipe.plane);
	}

	/* REPORT A REAL VBLANK SEQUENCE. Without `drm_vblank_init()` the kernel's
	 * `drm_crtc_send_vblank_event()` takes its `else` branch — `drm_dev_has_vblank()` is false, so
	 * `seq = 0` and the timestamp is a bare `ktime_get()` — and EVERY flip event we ever delivered
	 * carried sequence 0. mutter paces composition on that sequence and rejects one that does not
	 * advance ("Invalid sequence for VSYNC frame info" in the session journal), falling back to a
	 * guessed cadence: judder with a clean log and healthy submit statistics, which is the exact
	 * failure shape this driver's audit exists to remove.
	 *
	 * One CRTC, and one timer to give it a cadence — see the vblank note above `igpu_finish_flip`
	 * for why the flip cannot be that cadence itself. Set up BEFORE `drm_vblank_init()`, because
	 * from that call onwards DRM may enable vblanks and reach the timer. */
	hrtimer_setup(&idev->vblank_timer, igpu_vblank_tick, CLOCK_MONOTONIC, HRTIMER_MODE_REL);

	ret = drm_vblank_init(drm, 1);
	if (ret)
		return ret;

	drm_mode_config_reset(drm);

	ret = drm_dev_register(drm, 0);
	if (ret)
		return ret;

	/* Opt-in only (`infinigpu.selftest=1`), and never on the ring-drainer path: the self-test uses
	 * the legacy single-descriptor submit, which reprograms CMD_RING_BASE away from the real ring.
	 * The ring2 wire path is covered off-hardware by the infinigpu-guest-conformance interop test,
	 * and on-hardware by the display coming up at all. Asked for, it gates: a present the host does
	 * not retire fails the probe rather than logging into an otherwise-clean boot. */
	if (selftest_param) {
		if (idev->ring_drainer) {
			drm_warn(drm, "selftest=1 ignored: it needs the legacy submit path (ring_drainer=0)\n");
		} else {
			ret = igpu_kms_selftest(idev);
			if (ret)
				return ret;
		}
	}

	/* Bring up fbdev emulation → fbcon renders the console on our framebuffer. */
	drm_client_setup(drm, NULL);

	dev_info(&pdev->dev,
		 "INFINIGPU-KMS: registered /dev/dri/card%d (2D accel %s, cursor plane %s)\n",
		 drm->primary->index, idev->accel_2d ? "on" : "off",
		 idev->accel_cursor ? "on" : "off");
	return 0;
}

/* Stop the device before its memory goes away.
 *
 * remove/shutdown used to unregister the DRM device and return: GLOBAL_CTRL still enabled,
 * CMD_RING_BASE/CMD_RING_INDEX still pointing at the ring and the index page, bus mastering still on.
 * Those pages are devres-managed, so they are freed moments later — and anything the host had queued
 * would then DMA into memory the kernel had handed to someone else. On `rmmod` that is a rare race; on
 * a kexec or a reboot, where the next kernel is loading into exactly those pages, it is not.
 *
 * Order matters: point the device away from the ring FIRST, then disable it, then drop bus mastering,
 * so no step leaves a window where the device is live and its pointers are stale. */
static void igpu_quiesce(struct igpu_device *idev)
{
	if (idev->bar0) {
		iowrite32(0, idev->bar0 + REG_CMD_RING_INDEX_LO);
		iowrite32(0, idev->bar0 + REG_CMD_RING_INDEX_HI);
		iowrite32(0, idev->bar0 + REG_CMD_RING_BASE_LO);
		iowrite32(0, idev->bar0 + REG_CMD_RING_BASE_HI);
		iowrite32(0, idev->bar0 + REG_GLOBAL_CTRL);
		/* Post the writes before the device can be torn down under us. */
		(void)ioread32(idev->bar0 + REG_GLOBAL_CTRL);
	}
	pci_clear_master(to_pci_dev(idev->drm.dev));

	/* The device is stopped and can no longer read any of it, so everything parked is releasable —
	 * including entries whose seqno never retired, which is the whole reason they were parked. */
	{
		struct igpu_fwd_staging *st, *tmp;

		list_for_each_entry_safe(st, tmp, &idev->fwd_quarantine, link) {
			list_del(&st->link);
			dma_free_coherent(idev->drm.dev, st->len, st->cpu, st->dma);
			kfree(st);
		}
		list_for_each_entry_safe(st, tmp, &idev->fwd_free, link) {
			list_del(&st->link);
			dma_free_coherent(idev->drm.dev, st->len, st->cpu, st->dma);
			kfree(st);
		}
		idev->fwd_free_count = 0;
	}
}

static void igpu_remove(struct pci_dev *pdev)
{
	struct igpu_device *idev = pci_get_drvdata(pdev);

	drm_dev_unregister(&idev->drm);
	drm_atomic_helper_shutdown(&idev->drm);
	/* Belt and braces on the vblank timer. The shutdown above disables the CRTC, which stops it via
	 * `.disable_vblank` — but a timer that outlives the device it dereferences is a use-after-free
	 * with no second chance, and cancelling one that is already stopped costs nothing. */
	hrtimer_cancel(&idev->vblank_timer);
	igpu_quiesce(idev);
}

static void igpu_shutdown(struct pci_dev *pdev)
{
	struct igpu_device *idev = pci_get_drvdata(pdev);

	drm_atomic_helper_shutdown(&idev->drm);
	/* The reason this matters most: on kexec the NEXT kernel loads into these very pages. */
	igpu_quiesce(idev);
}

static const struct pci_device_id igpu_ids[] = {
	{ PCI_DEVICE(IGPU_VENDOR, IGPU_DEVICE) },
	{ 0 }
};
MODULE_DEVICE_TABLE(pci, igpu_ids);

static struct pci_driver igpu_driver = {
	.name = KBUILD_MODNAME,
	.id_table = igpu_ids,
	.probe = igpu_probe,
	.remove = igpu_remove,
	.shutdown = igpu_shutdown,
};
module_pci_driver(igpu_driver);

MODULE_LICENSE("Dual MIT/GPL");
MODULE_DESCRIPTION("infinigpu guest DRM/KMS display driver (Phase-0)");
MODULE_AUTHOR("Infinibay LLC <andres@infinibay.net>");
