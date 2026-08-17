/* guest-kms-commit -- guest-initramfs helper that drives a real DRM/KMS commit
 * loop against /dev/dri/card0 so the host device's ring-drainer (PR4) sees
 * actual igpu_flush_resource calls instead of relying on the fbcon printk
 * path. The TRACK-A kernel-hook audit at cddba3f found that path was silently
 * broken (KMD rejected the fbdev shim with ret=-12 and no userspace DRM
 * client existed), which is why the gate observed a 16-second silence
 * between admit and reap.
 *
 * Replaces lines 73-81 of scripts/guest-kms-pixel-test.sh. Dynamically
 * linked against libdrm (libdrm.so.2 must be present in the guest); the
 * script builds it via pkg-config and the initramfs must carry libdrm.so.2
 * next to the binary. Stays ~70 lines because the original init needed
 * the kmsg mirror to keep fbcon's deferred-io happy even on commit failure.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <xf86drm.h>
#include <xf86drmMode.h>

static int die(const char *what) {
    /* Loud to stderr (which the gate's kmsg mirror also captures) so the
     * next run can localise which call graph step is the silent one. */
    fprintf(stderr, "guest-kms-commit: %s: %s\n", what, strerror(errno));
    return 1;
}

int main(void) {
    int fd = open("/dev/dri/card0", O_RDWR | O_CLOEXEC);
    if (fd < 0) return die("open /dev/dri/card0");

    drmModeRes *res = drmModeGetResources(fd);
    if (!res) { close(fd); return die("drmModeGetResources"); }
    if (res->count_connectors == 0 || res->count_crtcs == 0) {
        drmModeFreeResources(res); close(fd);
        fprintf(stderr, "guest-kms-commit: no connectors/crtcs\n");
        return 2;
    }

    drmModeConnector *conn = drmModeGetConnector(fd, res->connectors[0]);
    if (!conn) { drmModeFreeResources(res); close(fd); return die("drmModeGetConnector"); }
    if (conn->connection != DRM_MODE_CONNECTED || conn->count_modes == 0) {
        drmModeFreeConnector(conn); drmModeFreeResources(res); close(fd);
        fprintf(stderr, "guest-kms-commit: connector not connected or no modes\n");
        return 3;
    }
    uint32_t crtc_id = res->crtcs[0];
    if (conn->encoder_id) {
        drmModeEncoder *enc = drmModeGetEncoder(fd, conn->encoder_id);
        if (enc) { if (enc->crtc_id) crtc_id = enc->crtc_id; drmModeFreeEncoder(enc); }
    }
    drmModeModeInfo *mode = &conn->modes[0];

    struct drm_mode_create_dumb creq = {
        .width  = mode->hdisplay ? mode->hdisplay : 640,
        .height = mode->vdisplay  ? mode->vdisplay  : 480,
        .bpp    = 32,
    };
    if (drmIoctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &creq) < 0) {
        drmModeFreeConnector(conn); drmModeFreeResources(res); close(fd);
        return die("DRM_IOCTL_MODE_CREATE_DUMB");
    }
    struct drm_mode_map_dumb mreq = { .handle = creq.handle };
    if (drmIoctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &mreq) < 0) {
        drmModeFreeConnector(conn); drmModeFreeResources(res); close(fd);
        return die("DRM_IOCTL_MODE_MAP_DUMB");
    }
    uint32_t *map = mmap(0, creq.size, PROT_READ | PROT_WRITE, MAP_SHARED,
                         fd, mreq.offset);
    if (map == MAP_FAILED) {
        drmModeFreeConnector(conn); drmModeFreeResources(res); close(fd);
        return die("mmap dumb");
    }
    uint32_t fb_id = 0;
    if (drmModeAddFB(fd, creq.width, creq.height, 24, creq.bpp, creq.pitch,
                     creq.handle, &fb_id) < 0) {
        munmap(map, creq.size);
        drmModeFreeConnector(conn); drmModeFreeResources(res); close(fd);
        return die("drmModeAddFB");
    }

    /* 16 frames @ 1 Hz matches the original gate's pacing so the host's
     * ring-drainer has time to enter igpu_flush_resource and the gate's
     * capture client can pull many content-rich presents. */
    for (int i = 1; i <= 16; i++) {
        uint32_t r = (i * 16) & 0xff, g = (i * 8) & 0xff, b = (i * 4) & 0xff;
        uint32_t color = 0xff000000u | (r << 16) | (g << 8) | b;
        for (uint64_t j = 0, n = creq.size / 4; j < n; j++) map[j] = color;
        int rc = drmModeSetCrtc(fd, crtc_id, fb_id, 0, 0,
                                &conn->connector_id, 1, mode);
        fprintf(stderr,
                "infiniPixel DRM commit %d/16 (rc=%d %s)\n",
                i, rc, rc ? strerror(errno) : "ok");
        sleep(1);
    }

    munmap(map, creq.size);
    drmModeFreeConnector(conn);
    drmModeFreeResources(res);
    close(fd);
    return 0;
}