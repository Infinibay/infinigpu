/*
 * Copyright 2026 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * egl_device_probe — reproduce Mesa's EGL `dri2_setup_device()` device-match decision using ONLY
 * libdrm, to diagnose the windowed-present delivery wall (roadmap item 2). When a windowed GL app on
 * the infinigpu GPU falls back to software wl_shm present, EGL logs "DRI2: failed to setup EGLDevice":
 * `dri2_setup_device()` returned false, which happens iff `_eglFindDevice()` can't match the render fd
 * against `_eglGlobal.DeviceList`. That whole path is just three libdrm calls, replayed here verbatim:
 *
 *   loader_is_device_render_capable(fd)  ==  drmGetDevice2(fd).available_nodes & (1<<DRM_NODE_RENDER)
 *   _eglDeviceRefreshList()              ==  drmGetDevices2() + keep those with a render node
 *   _eglFindDevice(render_fd)            ==  drmGetDevice2(render_fd) then drmDevicesEqual() vs the list
 *
 * So if `drmDevicesEqual()` returns 0 for our device (bustype/businfo mismatch between the per-fd query
 * and the enumerated list), EGL can't find the EGLDevice and forces the swrast fallback — and this
 * probe prints exactly that, with every bustype/businfo/available_nodes value, no Mesa rebuild needed.
 *
 * Build (host, against the extracted libdrm prefix — runs in the guest, libdrm ABI is stable):
 *   cc -O2 -o egl_device_probe egl_device_probe.c \
 *      -I$HOME/.cache/infinigpu/deps/drm-prefix/usr/include/libdrm \
 *      -I$HOME/.cache/infinigpu/deps/drm-prefix/usr/include \
 *      -L$HOME/.cache/infinigpu/deps/drm-prefix/usr/lib/x86_64-linux-gnu -ldrm
 * Run (in the guest): ./egl_device_probe [/dev/dri/card0]
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <xf86drm.h>

static const char *bus_name(int bustype)
{
   switch (bustype) {
   case DRM_BUS_PCI: return "PCI";
   case DRM_BUS_USB: return "USB";
   case DRM_BUS_PLATFORM: return "PLATFORM";
   case DRM_BUS_HOST1X: return "HOST1X";
   default: return "UNKNOWN";
   }
}

static void print_dev(const char *tag, drmDevicePtr d)
{
   printf("  [%s] bustype=%d(%s) available_nodes=0x%x", tag, d->bustype,
          bus_name(d->bustype), d->available_nodes);
   if (d->available_nodes & (1 << DRM_NODE_PRIMARY))
      printf(" primary=%s", d->nodes[DRM_NODE_PRIMARY]);
   if (d->available_nodes & (1 << DRM_NODE_RENDER))
      printf(" render=%s", d->nodes[DRM_NODE_RENDER]);
   if (d->bustype == DRM_BUS_PCI)
      printf(" pci=%04x:%02x:%02x.%u vendor=0x%04x device=0x%04x",
             d->businfo.pci->domain, d->businfo.pci->bus, d->businfo.pci->dev,
             d->businfo.pci->func, d->deviceinfo.pci->vendor_id,
             d->deviceinfo.pci->device_id);
   printf("\n");
}

int main(int argc, char **argv)
{
   const char *path = argc > 1 ? argv[1] : "/dev/dri/card0";

   int fd = open(path, O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      fprintf(stderr, "!! open(%s) failed: %m\n", path);
      return 2;
   }
   printf(">> probing %s (fd=%d)\n", path, fd);

   /* Step 1 — loader_is_device_render_capable(fd): drmGetDevice2 + render-node bit. */
   drmDevicePtr me = NULL;
   if (drmGetDevice2(fd, 0, &me) != 0) {
      fprintf(stderr, "!! drmGetDevice2(%s) FAILED — dri2_setup_device would return FALSE here\n", path);
      close(fd);
      return 3;
   }
   printf(">> drmGetDevice2(%s):\n", path);
   print_dev("this-fd", me);
   int render_capable = !!(me->available_nodes & (1 << DRM_NODE_RENDER));
   printf(">> loader_is_device_render_capable = %s\n", render_capable ? "TRUE" : "FALSE");
   if (!render_capable)
      printf("!! not render-capable via this node → EGL calls dri_query_compatible_render_only_device_fd;\n"
             "!! if THAT returns <0, dri2_setup_device returns FALSE. (Open the render node directly to test.)\n");

   /* Step 2 — _eglDeviceRefreshList(): enumerate, keep only render-capable devices. */
   drmDevicePtr list[64];
   int n = drmGetDevices2(0, list, 64);
   if (n < 0) {
      fprintf(stderr, "!! drmGetDevices2 FAILED: %d\n", n);
      drmFreeDevice(&me);
      close(fd);
      return 4;
   }
   printf(">> drmGetDevices2 → %d device(s); EGL DeviceList keeps the render-capable ones:\n", n);

   /* Step 3 — _eglFindDevice(fd): drmDevicesEqual(me, each list entry with a render node). */
   int match = 0;
   for (int i = 0; i < n; i++) {
      int has_render = !!(list[i]->available_nodes & (1 << DRM_NODE_RENDER));
      char tag[48];
      snprintf(tag, sizeof(tag), "list[%d]%s", i, has_render ? "" : " (SKIPPED: no render node)");
      print_dev(tag, list[i]);
      if (!has_render)
         continue;
      int eq = drmDevicesEqual(me, list[i]);
      printf("        drmDevicesEqual(this-fd, list[%d]) = %d %s\n", i, eq,
             eq ? "← MATCH" : "← no match");
      if (eq)
         match = 1;
   }

   printf("\n==== VERDICT ====\n");
   if (match)
      printf("_eglFindDevice WOULD match → dri2_setup_device returns TRUE.\n"
             "The swrast fallback is NOT caused by the device-list match — look upstream\n"
             "(WSI fd_render_gpu selection, kopper native-vs-swrast, or dri_query_compatible_render_only_device_fd).\n");
   else
      printf("_eglFindDevice would find NO match → dri2_setup_device returns FALSE → swrast/wl_shm fallback.\n"
             "ROOT CAUSE is here: drmGetDevice2(this fd) does not drmDevicesEqual any enumerated render device.\n"
             "Compare the bustype/businfo lines above to see the mismatch.\n");

   for (int i = 0; i < n; i++)
      drmFreeDevice(&list[i]);
   drmFreeDevice(&me);
   close(fd);
   return match ? 0 : 1;
}
