/*
 * Copyright 2026 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * egl_device_probe — diagnose Mesa's DRM-device match, then exercise an EGL/GLES
 * pbuffer from initialization through render, readback, and presentation.  EGL
 * and GLES are loaded at runtime deliberately: this binary can be built on the
 * no-sudo development host, where the runtime libraries exist but development
 * headers and unversioned linker symlinks do not.
 *
 * Build (against the extracted libdrm headers; no EGL/GLES headers required):
 *   cc -std=c11 -O2 -Wall -Wextra -o egl_device_probe egl_device_probe.c \
 *      -I$HOME/.cache/infinigpu/deps/drm-prefix/usr/include/libdrm \
 *      -I$HOME/.cache/infinigpu/deps/drm-prefix/usr/include \
 *      -L$HOME/.cache/infinigpu/deps/drm-prefix/usr/lib/x86_64-linux-gnu \
 *      -Wl,-rpath,$HOME/.cache/infinigpu/deps/drm-prefix/usr/lib/x86_64-linux-gnu \
 *      -ldrm -ldl
 *
 * Run in the guest with Zink selected:
 *   MESA_LOADER_DRIVER_OVERRIDE=zink ./egl_device_probe [/dev/dri/card0]
 *
 * A zero exit means BOTH the libdrm device match and the EGL/Zink render path
 * passed.  A renderer containing llvmpipe/softpipe/lavapipe/swrast/software is
 * always rejected; a non-Zink renderer is also rejected because it does not test
 * the path this diagnostic exists to validate.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <xf86drm.h>

/* Minimal EGL 1.4 and GLES2 declarations.  Keep these local rather than silently
 * depending on headers that are absent on the deployment/debug machines. */
typedef void *EGLDisplay;
typedef void *EGLConfig;
typedef void *EGLContext;
typedef void *EGLSurface;
typedef void *EGLNativeDisplayType;
typedef unsigned int EGLBoolean;
typedef unsigned int EGLenum;
typedef int EGLint;
typedef unsigned int GLenum;
typedef unsigned int GLbitfield;
typedef unsigned char GLubyte;
typedef int GLsizei;
typedef unsigned char GLubytePixel;

#define EGL_FALSE                 0
#define EGL_TRUE                  1
#define EGL_DEFAULT_DISPLAY       ((EGLNativeDisplayType)0)
#define EGL_NO_DISPLAY            ((EGLDisplay)0)
#define EGL_NO_CONTEXT            ((EGLContext)0)
#define EGL_NO_SURFACE            ((EGLSurface)0)
#define EGL_NONE                  0x3038
#define EGL_RED_SIZE              0x3024
#define EGL_GREEN_SIZE            0x3023
#define EGL_BLUE_SIZE             0x3022
#define EGL_ALPHA_SIZE            0x3021
#define EGL_SURFACE_TYPE          0x3033
#define EGL_PBUFFER_BIT           0x0001
#define EGL_RENDERABLE_TYPE       0x3040
#define EGL_OPENGL_ES2_BIT        0x0004
#define EGL_OPENGL_ES3_BIT_KHR    0x0040
#define EGL_WIDTH                 0x3057
#define EGL_HEIGHT                0x3056
#define EGL_CONTEXT_CLIENT_VERSION 0x3098
#define EGL_CONTEXT_MAJOR_VERSION_KHR 0x3098
#define EGL_CONTEXT_MINOR_VERSION_KHR 0x30fb
#define EGL_CONTEXT_FLAGS_KHR     0x30fc
#define EGL_CONTEXT_OPENGL_ROBUST_ACCESS_EXT 0x30bf
#define EGL_OPENGL_ES_API         0x30a0
#define EGL_VENDOR                0x3053
#define EGL_VERSION               0x3054
#define EGL_EXTENSIONS            0x3055
#define EGL_CONFIG_ID             0x3028
#define EGL_SUCCESS               0x3000
#define EGL_BAD_CONFIG            0x3005
#define EGL_BAD_MATCH             0x3009

#define GL_VENDOR                 0x1f00
#define GL_RENDERER               0x1f01
#define GL_VERSION                0x1f02
#define GL_COLOR_BUFFER_BIT       0x00004000
#define GL_RGBA                   0x1908
#define GL_UNSIGNED_BYTE          0x1401
#define GL_NO_ERROR               0

struct egl_api {
   void *handle;
   EGLDisplay (*GetDisplay)(EGLNativeDisplayType);
   EGLBoolean (*Initialize)(EGLDisplay, EGLint *, EGLint *);
   EGLBoolean (*Terminate)(EGLDisplay);
   EGLBoolean (*BindAPI)(EGLenum);
   EGLBoolean (*ChooseConfig)(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
   EGLBoolean (*GetConfigAttrib)(EGLDisplay, EGLConfig, EGLint, EGLint *);
   EGLSurface (*CreatePbufferSurface)(EGLDisplay, EGLConfig, const EGLint *);
   EGLContext (*CreateContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
   EGLBoolean (*MakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
   EGLBoolean (*SwapBuffers)(EGLDisplay, EGLSurface);
   EGLBoolean (*DestroySurface)(EGLDisplay, EGLSurface);
   EGLBoolean (*DestroyContext)(EGLDisplay, EGLContext);
   const char *(*QueryString)(EGLDisplay, EGLint);
   EGLint (*GetError)(void);
};

struct gles_api {
   void *handle;
   const GLubyte *(*GetString)(GLenum);
   void (*ClearColor)(float, float, float, float);
   void (*Clear)(GLbitfield);
   void (*Finish)(void);
   void (*ReadPixels)(int, int, GLsizei, GLsizei, GLenum, GLenum, void *);
   GLenum (*GetError)(void);
};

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

static int probe_drm(const char *path)
{
   int fd = open(path, O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      fprintf(stderr, "FAIL [DRM open] open(%s): %m\n", path);
      return 0;
   }
   printf("\n==== STAGE 1: DRM DEVICE DISCOVERY ====\n");
   printf(">> probing %s (fd=%d)\n", path, fd);

   drmDevicePtr me = NULL;
   if (drmGetDevice2(fd, 0, &me) != 0) {
      fprintf(stderr, "FAIL [DRM per-fd] drmGetDevice2(%s); dri2_setup_device would fail\n", path);
      close(fd);
      return 0;
   }
   print_dev("this-fd", me);
   const int render_capable = !!(me->available_nodes & (1 << DRM_NODE_RENDER));
   printf("%s loader_is_device_render_capable = %s\n",
          render_capable ? "PASS" : "FAIL", render_capable ? "TRUE" : "FALSE");

   drmDevicePtr list[64] = {0};
   int n = drmGetDevices2(0, list, 64);
   if (n < 0) {
      fprintf(stderr, "FAIL [DRM enumeration] drmGetDevices2 = %d\n", n);
      drmFreeDevice(&me);
      close(fd);
      return 0;
   }
   printf(">> drmGetDevices2: %d device(s)\n", n);

   int match = 0;
   for (int i = 0; i < n; i++) {
      const int has_render = !!(list[i]->available_nodes & (1 << DRM_NODE_RENDER));
      char tag[48];
      snprintf(tag, sizeof(tag), "list[%d]%s", i, has_render ? "" : " (no render node)");
      print_dev(tag, list[i]);
      if (has_render) {
         const int eq = drmDevicesEqual(me, list[i]);
         printf("        drmDevicesEqual(this-fd, list[%d]) = %d%s\n",
                i, eq, eq ? "  MATCH" : "");
         match |= eq;
      }
   }

   for (int i = 0; i < n; i++)
      drmFreeDevice(&list[i]);
   drmFreeDevice(&me);
   close(fd);

   printf("%s _eglFindDevice reproduction: %s\n", match ? "PASS" : "FAIL",
          match ? "enumerated render device matches this fd"
                : "no enumerated render device matches this fd");
   return render_capable && match;
}

static int contains_ci(const char *haystack, const char *needle)
{
   if (!haystack || !needle)
      return 0;
   const size_t n = strlen(needle);
   for (; *haystack; haystack++) {
      size_t i = 0;
      while (i < n && haystack[i] &&
             tolower((unsigned char)haystack[i]) == tolower((unsigned char)needle[i]))
         i++;
      if (i == n)
         return 1;
   }
   return 0;
}

static int software_renderer(const char *renderer)
{
   static const char *const bad[] = {
      "llvmpipe", "softpipe", "lavapipe", "swrast", "software rasterizer"
   };
   for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
      if (contains_ci(renderer, bad[i]))
         return 1;
   return 0;
}

#define LOAD_API(api, symbol) do {                                               \
   *(void **)(&(api)->symbol) = dlsym((api)->handle, "egl" #symbol);             \
   if (!(api)->symbol) {                                                         \
      fprintf(stderr, "FAIL [EGL load] missing egl%s: %s\n", #symbol, dlerror()); \
      return 0;                                                                  \
   }                                                                             \
} while (0)

#define LOAD_GL(api, member, symbol) do {                                        \
   *(void **)(&(api)->member) = dlsym((api)->handle, symbol);                    \
   if (!(api)->member) {                                                         \
      fprintf(stderr, "FAIL [GLES load] missing %s: %s\n", symbol, dlerror());   \
      return 0;                                                                  \
   }                                                                             \
} while (0)

static int load_egl(struct egl_api *egl)
{
   egl->handle = dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
   if (!egl->handle) {
      fprintf(stderr, "FAIL [EGL load] dlopen(libEGL.so.1): %s\n", dlerror());
      return 0;
   }
   LOAD_API(egl, GetDisplay);
   LOAD_API(egl, Initialize);
   LOAD_API(egl, Terminate);
   LOAD_API(egl, BindAPI);
   LOAD_API(egl, ChooseConfig);
   LOAD_API(egl, GetConfigAttrib);
   LOAD_API(egl, CreatePbufferSurface);
   LOAD_API(egl, CreateContext);
   LOAD_API(egl, MakeCurrent);
   LOAD_API(egl, SwapBuffers);
   LOAD_API(egl, DestroySurface);
   LOAD_API(egl, DestroyContext);
   LOAD_API(egl, QueryString);
   LOAD_API(egl, GetError);
   return 1;
}

static int load_gles(struct gles_api *gl)
{
   gl->handle = dlopen("libGLESv2.so.2", RTLD_NOW | RTLD_LOCAL);
   if (!gl->handle) {
      fprintf(stderr, "FAIL [GLES load] dlopen(libGLESv2.so.2): %s\n", dlerror());
      return 0;
   }
   LOAD_GL(gl, GetString, "glGetString");
   LOAD_GL(gl, ClearColor, "glClearColor");
   LOAD_GL(gl, Clear, "glClear");
   LOAD_GL(gl, Finish, "glFinish");
   LOAD_GL(gl, ReadPixels, "glReadPixels");
   LOAD_GL(gl, GetError, "glGetError");
   return 1;
}

static void egl_error(const struct egl_api *egl, const char *stage)
{
   fprintf(stderr, "FAIL [%s] EGL error 0x%04x\n", stage, egl->GetError());
}

enum probe_outcome {
   PROBE_PASS,
   PROBE_BAD_MATCH,
   PROBE_INFRA,
   PROBE_FAIL,
};

static enum probe_outcome gles2_control_outcome = PROBE_INFRA;
static enum probe_outcome gles3_control_outcome = PROBE_INFRA;
static enum probe_outcome context_outcome = PROBE_INFRA;
static int context_sweep_completed;
static int render_readback_pass;
static const char *renderer_class = "unobserved";
static int diagnostic_json;

static const char *outcome_name(enum probe_outcome outcome)
{
   switch (outcome) {
   case PROBE_PASS: return "PASS";
   case PROBE_BAD_MATCH: return "EGL_BAD_MATCH";
   case PROBE_INFRA: return "INFRA";
   case PROBE_FAIL: return "FAIL";
   }
   return "FAIL";
}

static int has_extension(const char *extensions, const char *name)
{
   if (!extensions || !name || strchr(name, ' '))
      return 0;
   const size_t length = strlen(name);
   const char *at = extensions;
   while ((at = strstr(at, name)) != NULL) {
      if ((at == extensions || at[-1] == ' ') &&
          (at[length] == '\0' || at[length] == ' '))
         return 1;
      at += length;
   }
   return 0;
}

struct context_case {
   const char *name;
   const EGLint *attrs;
};

static enum probe_outcome run_context_case(const struct egl_api *egl,
                                            EGLDisplay dpy,
                                            EGLConfig config,
                                            const struct context_case *test)
{
   enum probe_outcome observed = PROBE_INFRA;
   printf(">> context case %s attrs=[", test->name);
   for (size_t i = 0; test->attrs[i] != EGL_NONE; i += 2)
      printf("%s0x%04x=%d", i ? ", " : "", test->attrs[i], test->attrs[i + 1]);
   printf(", EGL_NONE]\n");

   for (unsigned int attempt = 1; attempt <= 3; attempt++) {
      EGLContext context = egl->CreateContext(dpy, config, EGL_NO_CONTEXT, test->attrs);
      EGLint error = context == EGL_NO_CONTEXT ? egl->GetError() : EGL_SUCCESS;
      enum probe_outcome current = context != EGL_NO_CONTEXT ? PROBE_PASS :
                                   error == EGL_BAD_MATCH ? PROBE_BAD_MATCH : PROBE_FAIL;
      printf("   attempt %u: context=%s egl_error=0x%04x result=%s\n",
             attempt, context == EGL_NO_CONTEXT ? "EGL_NO_CONTEXT" : "created",
             error, outcome_name(current));
      if (context != EGL_NO_CONTEXT)
         (void)egl->DestroyContext(dpy, context);
      if (attempt == 1)
         observed = current;
      else if (current != observed) {
         fprintf(stderr, "INFRA [eglCreateContext] non-deterministic result for %s\n",
                 test->name);
         return PROBE_INFRA;
      }
   }
   return observed;
}

static int probe_egl(void)
{
   struct egl_api egl = {0};
   struct gles_api gl = {0};
   EGLDisplay dpy = EGL_NO_DISPLAY;
   EGLSurface surface = EGL_NO_SURFACE;
   EGLContext context = EGL_NO_CONTEXT;
   int ok = 0;

   printf("\n==== STAGE 2: EGL/GLES RUNTIME LOAD ====\n");
   if (!load_egl(&egl) || !load_gles(&gl))
      goto out;
   printf("PASS runtime load: libEGL.so.1 + libGLESv2.so.2\n");

   printf("\n==== STAGE 3: EGL DISPLAY SELECTION ====\n");
   dpy = egl.GetDisplay(EGL_DEFAULT_DISPLAY);
   if (dpy == EGL_NO_DISPLAY) {
      egl_error(&egl, "eglGetDisplay");
      goto out;
   }
   printf("PASS eglGetDisplay(EGL_DEFAULT_DISPLAY)\n");

   printf("\n==== STAGE 4: EGL DISPLAY INITIALIZATION ====\n");
   EGLint major = 0, minor = 0;
   if (!egl.Initialize(dpy, &major, &minor)) {
      egl_error(&egl, "eglInitialize");
      goto out;
   }
   printf("PASS eglInitialize: EGL %d.%d vendor=%s version=%s\n", major, minor,
          egl.QueryString(dpy, EGL_VENDOR) ?: "(null)",
          egl.QueryString(dpy, EGL_VERSION) ?: "(null)");
   const char *exts = egl.QueryString(dpy, EGL_EXTENSIONS);
   printf(">> EGL extensions: %s\n", exts ?: "(null)");

   printf("\n==== STAGE 5: FIREFOX-STYLE EGL CONFIG + CONTEXT SWEEP ====\n");
   if (!egl.BindAPI(EGL_OPENGL_ES_API)) {
      egl_error(&egl, "eglBindAPI(OpenGL ES)");
      goto out;
   }
   const EGLint config_attrs[] = {
      EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
      EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
      EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
      EGL_NONE
   };
   printf(">> config attrs=[SURFACE_TYPE=PBUFFER, RENDERABLE_TYPE=OPENGL_ES3, "
          "RGBA=8/8/8/8, EGL_NONE]\n");
   EGLConfig config = NULL;
   EGLint nconfig = 0;
   if (!egl.ChooseConfig(dpy, config_attrs, &config, 1, &nconfig) || nconfig < 1) {
      egl_error(&egl, "eglChooseConfig(GLES3 RGBA8 pbuffer)");
      context_outcome = PROBE_BAD_MATCH;
      goto out;
   }
   EGLint config_id = 0, renderable_type = 0, surface_type = 0;
   if (!egl.GetConfigAttrib(dpy, config, EGL_CONFIG_ID, &config_id) ||
       !egl.GetConfigAttrib(dpy, config, EGL_RENDERABLE_TYPE, &renderable_type) ||
       !egl.GetConfigAttrib(dpy, config, EGL_SURFACE_TYPE, &surface_type)) {
      egl_error(&egl, "eglGetConfigAttrib");
      goto out;
   }
   printf(">> selected EGLConfig id=%d renderable_type=0x%x surface_type=0x%x\n",
          config_id, renderable_type, surface_type);

   if (!has_extension(exts, "EGL_KHR_create_context") ||
       !has_extension(exts, "EGL_EXT_create_context_robustness")) {
      fprintf(stderr, "INFRA [EGL extensions] Firefox robust-context path unavailable: "
                      "KHR_create_context=%s EXT_create_context_robustness=%s\n",
              has_extension(exts, "EGL_KHR_create_context") ? "yes" : "no",
              has_extension(exts, "EGL_EXT_create_context_robustness") ? "yes" : "no");
      goto out;
   }

   static const EGLint gles2_attrs[] = {
      EGL_CONTEXT_CLIENT_VERSION, 2,
      EGL_NONE
   };
   static const EGLint gles3_attrs[] = {
      EGL_CONTEXT_MAJOR_VERSION_KHR, 3,
      EGL_CONTEXT_MINOR_VERSION_KHR, 0,
      EGL_NONE
   };
   static const EGLint firefox_attrs[] = {
      EGL_CONTEXT_MAJOR_VERSION_KHR, 3,
      EGL_CONTEXT_MINOR_VERSION_KHR, 0,
      EGL_CONTEXT_OPENGL_ROBUST_ACCESS_EXT, EGL_TRUE,
      EGL_NONE
   };
   static const struct context_case cases[] = {
      { "GLES2-control", gles2_attrs },
      { "GLES3-control", gles3_attrs },
      { "GLES3-Firefox-robust-EXT", firefox_attrs },
   };
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
      enum probe_outcome result = run_context_case(&egl, dpy, config, &cases[i]);
      if (i == 0)
         gles2_control_outcome = result;
      else if (i == 1)
         gles3_control_outcome = result;
      else
         context_outcome = result;
      if (result != PROBE_PASS) {
         context_outcome = result;
         fprintf(stderr, "%s [context sweep] first failing case: %s\n",
                 outcome_name(result), cases[i].name);
         goto out;
      }
   }
   context_sweep_completed = 1;

   const EGLint pbuffer_attrs[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
   surface = egl.CreatePbufferSurface(dpy, config, pbuffer_attrs);
   if (surface == EGL_NO_SURFACE) {
      egl_error(&egl, "eglCreatePbufferSurface");
      goto out;
   }
   context = egl.CreateContext(dpy, config, EGL_NO_CONTEXT, firefox_attrs);
   if (context == EGL_NO_CONTEXT) {
      EGLint error = egl.GetError();
      context_outcome = error == EGL_BAD_MATCH ? PROBE_BAD_MATCH : PROBE_FAIL;
      fprintf(stderr, "%s [eglCreateContext final] EGL error 0x%04x\n",
              outcome_name(context_outcome), error);
      goto out;
   }
   if (!egl.MakeCurrent(dpy, surface, surface, context)) {
      egl_error(&egl, "eglMakeCurrent");
      context_outcome = PROBE_FAIL;
      goto out;
   }
   context_outcome = PROBE_PASS;
   printf("PASS Firefox-style GLES3 robust context + 16x16 pbuffer + eglMakeCurrent\n");

   printf("\n==== STAGE 6: ZINK RENDERER IDENTITY ====\n");
   const char *vendor = (const char *)gl.GetString(GL_VENDOR);
   const char *renderer = (const char *)gl.GetString(GL_RENDERER);
   const char *version = (const char *)gl.GetString(GL_VERSION);
   printf(">> GL_VENDOR   = %s\n", vendor ?: "(null)");
   printf(">> GL_RENDERER = %s\n", renderer ?: "(null)");
   printf(">> GL_VERSION  = %s\n", version ?: "(null)");
   if (!renderer) {
      fprintf(stderr, "FAIL [renderer] GL_RENDERER is NULL\n");
      goto out;
   }
   if (software_renderer(renderer)) {
      renderer_class = "software";
      fprintf(stderr, "INFRA [renderer] software renderer is forbidden: %s\n", renderer);
      goto out;
   }
   if (!contains_ci(renderer, "zink")) {
      renderer_class = "non-zink";
      fprintf(stderr, "INFRA [renderer] expected Zink, got: %s\n", renderer);
      goto out;
   }
   renderer_class = "hardware-zink";
   printf("PASS renderer is Zink and is not a known software rasterizer\n");

   printf("\n==== STAGE 7: DRAW + READBACK ====\n");
   /* A distinctive clear is a real GLES command submitted through Zink.  Read a
    * pixel back before presenting so success cannot be inferred from API return
    * values alone.  Tolerance allows implementation-dependent UNORM rounding. */
   gl.ClearColor(0.125f, 0.5f, 0.875f, 1.0f);
   gl.Clear(GL_COLOR_BUFFER_BIT);
   gl.Finish();
   GLubytePixel pixel[4] = {0, 0, 0, 0};
   gl.ReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
   GLenum glerr = gl.GetError();
   if (glerr != GL_NO_ERROR) {
      fprintf(stderr, "FAIL [glReadPixels] GL error 0x%04x\n", glerr);
      goto out;
   }
   printf(">> center pixel RGBA = %u,%u,%u,%u\n",
          pixel[0], pixel[1], pixel[2], pixel[3]);
   if (pixel[0] < 30 || pixel[0] > 34 ||
       pixel[1] < 126 || pixel[1] > 129 ||
       pixel[2] < 222 || pixel[2] > 225 || pixel[3] < 254) {
      fprintf(stderr, "FAIL [readback] pixel does not match clear color\n");
      goto out;
   }
   render_readback_pass = 1;
   printf("PASS GLES clear + finish + readback\n");
   printf("\n==== STAGE 8: PBUFFER SWAP ====\n");
   if (!egl.SwapBuffers(dpy, surface)) {
      egl_error(&egl, "eglSwapBuffers(pbuffer)");
      goto out;
   }
   printf("PASS eglSwapBuffers(pbuffer); this does not prove window-system/KMS presentation\n");
   ok = 1;

out:
   if (dpy != EGL_NO_DISPLAY) {
      (void)egl.MakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
      if (context != EGL_NO_CONTEXT)
         (void)egl.DestroyContext(dpy, context);
      if (surface != EGL_NO_SURFACE)
         (void)egl.DestroySurface(dpy, surface);
      (void)egl.Terminate(dpy);
   }
   if (gl.handle)
      dlclose(gl.handle);
   if (egl.handle)
      dlclose(egl.handle);
   return ok;
}

static void print_json_verdict(int drm_ok, int egl_ok)
{
   printf("{\"type\":\"egl\",\"schema\":1,"
          "\"drm_device_match\":\"%s\","
          "\"gles2_control\":\"%s\","
          "\"gles3_control\":\"%s\","
          "\"robust_context\":\"%s\","
          "\"context_sweep_completed\":%s,"
          "\"renderer_class\":\"%s\","
          "\"render_readback\":%s,"
          "\"completed\":%s}\n",
          drm_ok ? "PASS" : "INFRA",
          outcome_name(gles2_control_outcome),
          outcome_name(gles3_control_outcome),
          outcome_name(context_outcome),
          context_sweep_completed ? "true" : "false",
          renderer_class,
          render_readback_pass ? "true" : "false",
          drm_ok && egl_ok ? "true" : "false");
}

int main(int argc, char **argv)
{
   const char *path = "/dev/dri/card0";
   for (int i = 1; i < argc; i++) {
      if (strcmp(argv[i], "--json") == 0 && !diagnostic_json) {
         diagnostic_json = 1;
      } else if (path == NULL || strcmp(path, "/dev/dri/card0") == 0) {
         path = argv[i];
      } else {
         fprintf(stderr, "usage: %s [--json] [/dev/dri/cardN-or-renderDN]\n", argv[0]);
         return 2;
      }
   }

   int saved_stdout = -1;
   if (diagnostic_json) {
      saved_stdout = dup(STDOUT_FILENO);
      if (saved_stdout < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
         fprintf(stderr, "FAIL [json output] could not redirect diagnostic log: %m\n");
         if (saved_stdout >= 0)
            close(saved_stdout);
         return 2;
      }
   }

   const int drm_ok = probe_drm(path);
   const int egl_ok = probe_egl();
   printf("\n==== FINAL VERDICT ====\n");
   printf("DRM device match: %s\n", drm_ok ? "PASS" : "INFRA");
   printf("Firefox EGL context: %s\n", outcome_name(context_outcome));
   printf("EGL/Zink render: %s\n", egl_ok ? "PASS" :
          context_outcome == PROBE_BAD_MATCH ? "EGL_BAD_MATCH" :
          context_outcome == PROBE_INFRA ? "INFRA" : "FAIL");
   printf("%s end-to-end EGL/Zink probe\n", drm_ok && egl_ok ? "PASS" : "FAIL");

   if (diagnostic_json) {
      fflush(stdout);
      if (dup2(saved_stdout, STDOUT_FILENO) < 0) {
         fprintf(stderr, "FAIL [json output] could not restore stdout: %m\n");
         close(saved_stdout);
         return 2;
      }
      close(saved_stdout);
      print_json_verdict(drm_ok, egl_ok);
   }
   /* In JSON mode, exit zero means that a complete evidence document was
    * produced, not that the capability passed.  The fail-closed gate assigns
    * PASS/FAIL/INFRA from the fields above. */
   return diagnostic_json ? 0 : (drm_ok && egl_ok ? 0 : 1);
}
