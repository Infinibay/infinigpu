//! Zero-dependency PTX 7.0 (`sm_50+`) GPU bilinear scale + BT.709/HDR→NV12 kernel.
//!
//! Loaded once per [`CudaGpuContext`] via `cuModuleLoadData` (no `nvcc` required at build or
//! runtime). Reads directly from an imported Vulkan `CUtexObject` (`BGRA8`, `RGBA8`, `RGBA16F`
//! HDR, or `A2B10G10R10`) and writes directly into a VRAM NV12 `CUdeviceptr` (`~0.15 ms` on RTX
//! A5000, **0 bytes PCIe**), allowing the game's swapchain slot to be released immediately after
//! conversion before NVENC even finishes encoding.

use super::cuda_ext::{
    CuDevicePtr, CuFunction, CuModule, CuStream, CuTexObject, CudaGpuContext, CudaImageFormat,
    CUDA_SUCCESS,
};
use std::ffi::c_void;

/// PTX 7.0 kernel converting a 2D `CUtexObject` into BT.709 limited-range NV12 (`Y` + `UV`)
/// with hardware bilinear filtering for arbitrary source -> destination resolutions.
///
/// Modes (`p_mode`):
/// - `0`: `BGRA8` (`CU_AD_FORMAT_UNSIGNED_INT8` x4, normalized coords, channels B,G,R,A)
/// - `1`: `RGBA8` (`CU_AD_FORMAT_UNSIGNED_INT8` x4, normalized coords, channels R,G,B,A)
/// - `2`: `RGBA16F` (`CU_AD_FORMAT_HALF` x4, normalized coords, linear HDR -> Reinhard + gamma 2.2)
/// - `3`: `RGB10A2` (`CU_AD_FORMAT_UNSIGNED_INT32` x1, integer point coords, 10:10:10:2 unpack)
const PTX_RGBX_TO_NV12_SCALE: &[u8] = concat!(
    ".version 7.0\n",
    ".target sm_50\n",
    ".address_size 64\n",
    "\n",
    ".visible .entry helios_rgbx_to_nv12_scale(\n",
    "    .param .u64 p_tex,\n",
    "    .param .u64 p_dst_y,\n",
    "    .param .u64 p_dst_uv,\n",
    "    .param .u32 p_src_w,\n",
    "    .param .u32 p_src_h,\n",
    "    .param .u32 p_dst_w,\n",
    "    .param .u32 p_dst_h,\n",
    "    .param .u32 p_dst_pitch,\n",
    "    .param .u32 p_mode\n",
    ")\n",
    "{\n",
    "    .reg .pred %p<8>;\n",
    "    .reg .b32  %r<32>;\n",
    "    .reg .b64  %rd<16>;\n",
    "    .reg .f32  %f<48>;\n",
    "\n",
    "    // Each thread processes one 2x2 output block (bx, by) -> (x0, y0) = (2*bx, 2*by).\n",
    "    mov.u32 %r0, %ctaid.x;\n",
    "    mov.u32 %r1, %ntid.x;\n",
    "    mov.u32 %r2, %tid.x;\n",
    "    mad.lo.u32 %r3, %r0, %r1, %r2;      // bx\n",
    "    mov.u32 %r4, %ctaid.y;\n",
    "    mov.u32 %r5, %ntid.y;\n",
    "    mov.u32 %r6, %tid.y;\n",
    "    mad.lo.u32 %r7, %r4, %r5, %r6;      // by\n",
    "\n",
    "    ld.param.u32 %r8, [p_dst_w];\n",
    "    ld.param.u32 %r9, [p_dst_h];\n",
    "    shl.b32 %r10, %r3, 1;               // x0 = bx * 2\n",
    "    shl.b32 %r11, %r7, 1;               // y0 = by * 2\n",
    "    add.u32 %r12, %r10, 1;              // x1 = x0 + 1\n",
    "    add.u32 %r13, %r11, 1;              // y1 = y0 + 1\n",
    "    setp.ge.u32 %p0, %r12, %r8;\n",
    "    setp.ge.u32 %p1, %r13, %r9;\n",
    "    or.pred %p2, %p0, %p1;\n",
    "    @%p2 bra DONE;\n",
    "\n",
    "    ld.param.u64 %rd0, [p_tex];\n",
    "    ld.param.u64 %rd1, [p_dst_y];\n",
    "    ld.param.u64 %rd2, [p_dst_uv];\n",
    "    ld.param.u32 %r14, [p_dst_pitch];\n",
    "    ld.param.u32 %r15, [p_mode];\n",
    "    ld.param.u32 %r16, [p_src_w];\n",
    "    ld.param.u32 %r17, [p_src_h];\n",
    "\n",
    "    // Compute normalized coords u0, u1, v0, v1 in [0, 1].\n",
    "    cvt.rn.f32.u32 %f0, %r8;\n",
    "    rcp.approx.f32 %f0, %f0;            // inv_dst_w\n",
    "    cvt.rn.f32.u32 %f1, %r9;\n",
    "    rcp.approx.f32 %f1, %f1;            // inv_dst_h\n",
    "    cvt.rn.f32.u32 %f2, %r10;\n",
    "    add.f32 %f2, %f2, 0f3F000000;       // x0 + 0.5\n",
    "    mul.f32 %f2, %f2, %f0;              // u0\n",
    "    cvt.rn.f32.u32 %f3, %r12;\n",
    "    add.f32 %f3, %f3, 0f3F000000;       // x1 + 0.5\n",
    "    mul.f32 %f3, %f3, %f0;              // u1\n",
    "    cvt.rn.f32.u32 %f4, %r11;\n",
    "    add.f32 %f4, %f4, 0f3F000000;       // y0 + 0.5\n",
    "    mul.f32 %f4, %f4, %f1;              // v0\n",
    "    cvt.rn.f32.u32 %f5, %r13;\n",
    "    add.f32 %f5, %f5, 0f3F000000;       // y1 + 0.5\n",
    "    mul.f32 %f5, %f5, %f1;              // v1\n",
    "\n",
    "    setp.eq.u32 %p3, %r15, 3;\n",
    "    @%p3 bra SAMPLE_RGB10A2;\n",
    "\n",
    "    // Sample 4 pixels via hardware bilinear texture unit.\n",
    "    tex.2d.v4.f32.f32 {%f10, %f11, %f12, %f13}, [%rd0, {%f2, %f4}]; // p00\n",
    "    tex.2d.v4.f32.f32 {%f14, %f15, %f16, %f17}, [%rd0, {%f3, %f4}]; // p01\n",
    "    tex.2d.v4.f32.f32 {%f18, %f19, %f20, %f21}, [%rd0, {%f2, %f5}]; // p10\n",
    "    tex.2d.v4.f32.f32 {%f22, %f23, %f24, %f25}, [%rd0, {%f3, %f5}]; // p11\n",
    "\n",
    "    // Mode 0 (BGRA8): swap ch0(B) and ch2(R) so (f10,f11,f12) = (R,G,B).\n",
    "    setp.eq.u32 %p4, %r15, 0;\n",
    "    @!%p4 bra CHECK_HDR;\n",
    "    mov.f32 %f30, %f10; mov.f32 %f10, %f12; mov.f32 %f12, %f30;\n",
    "    mov.f32 %f30, %f14; mov.f32 %f14, %f16; mov.f32 %f16, %f30;\n",
    "    mov.f32 %f30, %f18; mov.f32 %f18, %f20; mov.f32 %f20, %f30;\n",
    "    mov.f32 %f30, %f22; mov.f32 %f22, %f24; mov.f32 %f24, %f30;\n",
    "    bra COMPUTE_YUV;\n",
    "\n",
    "CHECK_HDR:\n",
    "    setp.eq.u32 %p5, %r15, 2;\n",
    "    @!%p5 bra COMPUTE_YUV;\n",
    "    // Mode 2 (RGBA16F linear HDR): clamp >= 0, simple Reinhard c/(1+c), gamma 1/2.2.\n",
    "    // Inline for all 12 RGB components.\n",
    "    max.f32 %f10, %f10, 0f00000000; add.f32 %f30, %f10, 0f3F800000; div.approx.f32 %f10, %f10, %f30; max.f32 %f10, %f10, 0f34000000; lg2.approx.f32 %f10, %f10; mul.f32 %f10, %f10, 0f3EE8BA2E; ex2.approx.f32 %f10, %f10;\n",
    "    max.f32 %f11, %f11, 0f00000000; add.f32 %f30, %f11, 0f3F800000; div.approx.f32 %f11, %f11, %f30; max.f32 %f11, %f11, 0f34000000; lg2.approx.f32 %f11, %f11; mul.f32 %f11, %f11, 0f3EE8BA2E; ex2.approx.f32 %f11, %f11;\n",
    "    max.f32 %f12, %f12, 0f00000000; add.f32 %f30, %f12, 0f3F800000; div.approx.f32 %f12, %f12, %f30; max.f32 %f12, %f12, 0f34000000; lg2.approx.f32 %f12, %f12; mul.f32 %f12, %f12, 0f3EE8BA2E; ex2.approx.f32 %f12, %f12;\n",
    "    max.f32 %f14, %f14, 0f00000000; add.f32 %f30, %f14, 0f3F800000; div.approx.f32 %f14, %f14, %f30; max.f32 %f14, %f14, 0f34000000; lg2.approx.f32 %f14, %f14; mul.f32 %f14, %f14, 0f3EE8BA2E; ex2.approx.f32 %f14, %f14;\n",
    "    max.f32 %f15, %f15, 0f00000000; add.f32 %f30, %f15, 0f3F800000; div.approx.f32 %f15, %f15, %f30; max.f32 %f15, %f15, 0f34000000; lg2.approx.f32 %f15, %f15; mul.f32 %f15, %f15, 0f3EE8BA2E; ex2.approx.f32 %f15, %f15;\n",
    "    max.f32 %f16, %f16, 0f00000000; add.f32 %f30, %f16, 0f3F800000; div.approx.f32 %f16, %f16, %f30; max.f32 %f16, %f16, 0f34000000; lg2.approx.f32 %f16, %f16; mul.f32 %f16, %f16, 0f3EE8BA2E; ex2.approx.f32 %f16, %f16;\n",
    "    max.f32 %f18, %f18, 0f00000000; add.f32 %f30, %f18, 0f3F800000; div.approx.f32 %f18, %f18, %f30; max.f32 %f18, %f18, 0f34000000; lg2.approx.f32 %f18, %f18; mul.f32 %f18, %f18, 0f3EE8BA2E; ex2.approx.f32 %f18, %f18;\n",
    "    max.f32 %f19, %f19, 0f00000000; add.f32 %f30, %f19, 0f3F800000; div.approx.f32 %f19, %f19, %f30; max.f32 %f19, %f19, 0f34000000; lg2.approx.f32 %f19, %f19; mul.f32 %f19, %f19, 0f3EE8BA2E; ex2.approx.f32 %f19, %f19;\n",
    "    max.f32 %f20, %f20, 0f00000000; add.f32 %f30, %f20, 0f3F800000; div.approx.f32 %f20, %f20, %f30; max.f32 %f20, %f20, 0f34000000; lg2.approx.f32 %f20, %f20; mul.f32 %f20, %f20, 0f3EE8BA2E; ex2.approx.f32 %f20, %f20;\n",
    "    max.f32 %f22, %f22, 0f00000000; add.f32 %f30, %f22, 0f3F800000; div.approx.f32 %f22, %f22, %f30; max.f32 %f22, %f22, 0f34000000; lg2.approx.f32 %f22, %f22; mul.f32 %f22, %f22, 0f3EE8BA2E; ex2.approx.f32 %f22, %f22;\n",
    "    max.f32 %f23, %f23, 0f00000000; add.f32 %f30, %f23, 0f3F800000; div.approx.f32 %f23, %f23, %f30; max.f32 %f23, %f23, 0f34000000; lg2.approx.f32 %f23, %f23; mul.f32 %f23, %f23, 0f3EE8BA2E; ex2.approx.f32 %f23, %f23;\n",
    "    max.f32 %f24, %f24, 0f00000000; add.f32 %f30, %f24, 0f3F800000; div.approx.f32 %f24, %f24, %f30; max.f32 %f24, %f24, 0f34000000; lg2.approx.f32 %f24, %f24; mul.f32 %f24, %f24, 0f3EE8BA2E; ex2.approx.f32 %f24, %f24;\n",
    "    bra COMPUTE_YUV;\n",
    "\n",
    "SAMPLE_RGB10A2:\n",
    "    // Mode 3: integer point fetch from A2B10G10R10_UNORM_PACK32 (bits [0:9]=R, [10:19]=G, [20:29]=B).\n",
    "    cvt.rn.f32.u32 %f6, %r16;\n",
    "    cvt.rn.f32.u32 %f7, %r17;\n",
    "    mul.f32 %f8, %f2, %f6; cvt.rzi.s32.f32 %r18, %f8;  // sx0\n",
    "    mul.f32 %f8, %f3, %f6; cvt.rzi.s32.f32 %r19, %f8;  // sx1\n",
    "    mul.f32 %f8, %f4, %f7; cvt.rzi.s32.f32 %r20, %f8;  // sy0\n",
    "    mul.f32 %f8, %f5, %f7; cvt.rzi.s32.f32 %r21, %f8;  // sy1\n",
    "    mov.f32 %f9, 0f3A802008;                           // 1.0 / 1023.0\n",
    "\n",
    "    tex.2d.v4.u32.s32 {%r22, %r23, %r24, %r25}, [%rd0, {%r18, %r20}];\n",
    "    and.b32 %r26, %r22, 1023; cvt.rn.f32.u32 %f10, %r26; mul.f32 %f10, %f10, %f9;\n",
    "    shr.u32 %r26, %r22, 10; and.b32 %r26, %r26, 1023; cvt.rn.f32.u32 %f11, %r26; mul.f32 %f11, %f11, %f9;\n",
    "    shr.u32 %r26, %r22, 20; and.b32 %r26, %r26, 1023; cvt.rn.f32.u32 %f12, %r26; mul.f32 %f12, %f12, %f9;\n",
    "\n",
    "    tex.2d.v4.u32.s32 {%r22, %r23, %r24, %r25}, [%rd0, {%r19, %r20}];\n",
    "    and.b32 %r26, %r22, 1023; cvt.rn.f32.u32 %f14, %r26; mul.f32 %f14, %f14, %f9;\n",
    "    shr.u32 %r26, %r22, 10; and.b32 %r26, %r26, 1023; cvt.rn.f32.u32 %f15, %r26; mul.f32 %f15, %f15, %f9;\n",
    "    shr.u32 %r26, %r22, 20; and.b32 %r26, %r26, 1023; cvt.rn.f32.u32 %f16, %r26; mul.f32 %f16, %f16, %f9;\n",
    "\n",
    "    tex.2d.v4.u32.s32 {%r22, %r23, %r24, %r25}, [%rd0, {%r18, %r21}];\n",
    "    and.b32 %r26, %r22, 1023; cvt.rn.f32.u32 %f18, %r26; mul.f32 %f18, %f18, %f9;\n",
    "    shr.u32 %r26, %r22, 10; and.b32 %r26, %r26, 1023; cvt.rn.f32.u32 %f19, %r26; mul.f32 %f19, %f19, %f9;\n",
    "    shr.u32 %r26, %r22, 20; and.b32 %r26, %r26, 1023; cvt.rn.f32.u32 %f20, %r26; mul.f32 %f20, %f20, %f9;\n",
    "\n",
    "    tex.2d.v4.u32.s32 {%r22, %r23, %r24, %r25}, [%rd0, {%r19, %r21}];\n",
    "    and.b32 %r26, %r22, 1023; cvt.rn.f32.u32 %f22, %r26; mul.f32 %f22, %f22, %f9;\n",
    "    shr.u32 %r26, %r22, 10; and.b32 %r26, %r26, 1023; cvt.rn.f32.u32 %f23, %r26; mul.f32 %f23, %f23, %f9;\n",
    "    shr.u32 %r26, %r22, 20; and.b32 %r26, %r26, 1023; cvt.rn.f32.u32 %f24, %r26; mul.f32 %f24, %f24, %f9;\n",
    "\n",
    "COMPUTE_YUV:\n",
    "    // BT.709 limited range: Y = 16 + 46.559*R + 156.517*G + 15.924*B\n",
    "    mul.f32 %f31, %f10, 0f423A3C6A;\n",
    "    fma.rn.f32 %f31, %f11, 0f431C845A, %f31;\n",
    "    fma.rn.f32 %f31, %f12, 0f417EC8B4, %f31;\n",
    "    add.f32 %f31, %f31, 0f41800000;\n",
    "    max.f32 %f31, %f31, 0f41800000; min.f32 %f31, %f31, 0f436B0000;\n",
    "    cvt.rni.u32.f32 %r27, %f31;\n",
    "\n",
    "    mul.f32 %f32, %f14, 0f423A3C6A;\n",
    "    fma.rn.f32 %f32, %f15, 0f431C845A, %f32;\n",
    "    fma.rn.f32 %f32, %f16, 0f417EC8B4, %f32;\n",
    "    add.f32 %f32, %f32, 0f41800000;\n",
    "    max.f32 %f32, %f32, 0f41800000; min.f32 %f32, %f32, 0f436B0000;\n",
    "    cvt.rni.u32.f32 %r28, %f32;\n",
    "\n",
    "    mul.f32 %f33, %f18, 0f423A3C6A;\n",
    "    fma.rn.f32 %f33, %f19, 0f431C845A, %f33;\n",
    "    fma.rn.f32 %f33, %f20, 0f417EC8B4, %f33;\n",
    "    add.f32 %f33, %f33, 0f41800000;\n",
    "    max.f32 %f33, %f33, 0f41800000; min.f32 %f33, %f33, 0f436B0000;\n",
    "    cvt.rni.u32.f32 %r29, %f33;\n",
    "\n",
    "    mul.f32 %f34, %f22, 0f423A3C6A;\n",
    "    fma.rn.f32 %f34, %f23, 0f431C845A, %f34;\n",
    "    fma.rn.f32 %f34, %f24, 0f417EC8B4, %f34;\n",
    "    add.f32 %f34, %f34, 0f41800000;\n",
    "    max.f32 %f34, %f34, 0f41800000; min.f32 %f34, %f34, 0f436B0000;\n",
    "    cvt.rni.u32.f32 %r30, %f34;\n",
    "\n",
    "    // 2x2 average RGB for chroma (U, V)\n",
    "    add.f32 %f35, %f10, %f14; add.f32 %f35, %f35, %f18; add.f32 %f35, %f35, %f22; mul.f32 %f35, %f35, 0f3E800000;\n",
    "    add.f32 %f36, %f11, %f15; add.f32 %f36, %f36, %f19; add.f32 %f36, %f36, %f23; mul.f32 %f36, %f36, 0f3E800000;\n",
    "    add.f32 %f37, %f12, %f16; add.f32 %f37, %f37, %f20; add.f32 %f37, %f37, %f24; mul.f32 %f37, %f37, 0f3E800000;\n",
    "\n",
    "    // U = 128 - 25.664*R - 86.336*G + 112.0*B\n",
    "    mul.f32 %f38, %f35, 0fC1CD4FDF;\n",
    "    fma.rn.f32 %f38, %f36, 0fC2ACAC08, %f38;\n",
    "    fma.rn.f32 %f38, %f37, 0f42E00000, %f38;\n",
    "    add.f32 %f38, %f38, 0f43000000;\n",
    "    max.f32 %f38, %f38, 0f41800000; min.f32 %f38, %f38, 0f43700000;\n",
    "    cvt.rni.u32.f32 %r22, %f38;\n",
    "\n",
    "    // V = 128 + 112.0*R - 101.730*G - 10.270*B\n",
    "    mul.f32 %f39, %f35, 0f42E00000;\n",
    "    fma.rn.f32 %f39, %f36, 0fC2CB75C3, %f39;\n",
    "    fma.rn.f32 %f39, %f37, 0fC12451EC, %f39;\n",
    "    add.f32 %f39, %f39, 0f43000000;\n",
    "    max.f32 %f39, %f39, 0f41800000; min.f32 %f39, %f39, 0f43700000;\n",
    "    cvt.rni.u32.f32 %r23, %f39;\n",
    "\n",
    "    // Write Y row 0, Y row 1, and interleaved UV pair.\n",
    "    mul.wide.u32 %rd3, %r11, %r14;      // y0 * pitch\n",
    "    cvt.u64.u32  %rd4, %r10;            // x0\n",
    "    add.u64      %rd5, %rd1, %rd3;\n",
    "    add.u64      %rd5, %rd5, %rd4;\n",
    "    st.global.u8 [%rd5], %r27;\n",
    "    st.global.u8 [%rd5+1], %r28;\n",
    "\n",
    "    cvt.u64.u32  %rd6, %r14;            // pitch\n",
    "    add.u64      %rd7, %rd5, %rd6;      // row y0 + 1\n",
    "    st.global.u8 [%rd7], %r29;\n",
    "    st.global.u8 [%rd7+1], %r30;\n",
    "\n",
    "    mul.wide.u32 %rd8, %r7, %r14;       // by * pitch\n",
    "    add.u64      %rd9, %rd2, %rd8;\n",
    "    add.u64      %rd9, %rd9, %rd4;      // + x0\n",
    "    st.global.u8 [%rd9], %r22;\n",
    "    st.global.u8 [%rd9+1], %r23;\n",
    "\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\0"
)
.as_bytes();

/// Compiled PTX module + kernel function cached per [`CudaGpuContext`].
pub struct PtxNv12Converter {
    module: CuModule,
    kernel: CuFunction,
}

unsafe impl Send for PtxNv12Converter {}
unsafe impl Sync for PtxNv12Converter {}

impl PtxNv12Converter {
    pub fn load(gpu: &CudaGpuContext) -> Result<Self, String> {
        gpu.with_ctx(|lib| unsafe {
            let mut module: CuModule = std::ptr::null_mut();
            let rc = (lib.cu_module_load_data)(
                &mut module,
                PTX_RGBX_TO_NV12_SCALE.as_ptr().cast::<c_void>(),
            );
            if rc != CUDA_SUCCESS || module.is_null() {
                return Err(format!(
                    "cuModuleLoadData(helios_rgbx_to_nv12_scale) failed: rc={rc}"
                ));
            }
            let mut kernel: CuFunction = std::ptr::null_mut();
            let rc = (lib.cu_module_get_function)(
                &mut kernel,
                module,
                c"helios_rgbx_to_nv12_scale".as_ptr(),
            );
            if rc != CUDA_SUCCESS || kernel.is_null() {
                let _ = (lib.cu_module_unload)(module);
                return Err(format!("cuModuleGetFunction failed: rc={rc}"));
            }
            Ok(Self { module, kernel })
        })
    }

    pub fn unload(&mut self, gpu: &CudaGpuContext) {
        if !self.module.is_null() {
            let module = std::mem::replace(&mut self.module, std::ptr::null_mut());
            self.kernel = std::ptr::null_mut();
            gpu.with_ctx(|lib| unsafe {
                let _ = (lib.cu_module_unload)(module);
            });
        }
    }

    /// Launches the GPU bilinear scale + RGBx/HDR->NV12 kernel on `stream`.
    /// Writes Y at `dst_ptr` and interleaved UV at `dst_ptr + dst_pitch * dst_h`.
    ///
    /// # Safety
    /// Caller must hold `gpu.ctx` current on the calling thread and supply a valid `stream`,
    /// `tex_obj`, and device allocation `dst_ptr` sized for at least `dst_pitch * (dst_h * 3 / 2)`
    /// bytes on the same CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_on_stream(
        &self,
        gpu: &CudaGpuContext,
        stream: CuStream,
        tex_obj: CuTexObject,
        src_w: u32,
        src_h: u32,
        dst_ptr: CuDevicePtr,
        dst_w: u32,
        dst_h: u32,
        dst_pitch: u32,
        format: CudaImageFormat,
    ) -> Result<(), String> {
        if tex_obj == 0 || dst_ptr == 0 || dst_w < 2 || dst_h < 2 {
            return Err("invalid PTX NV12 launch arguments".into());
        }
        let mut p_tex = tex_obj;
        let mut p_dst_y = dst_ptr;
        let mut p_dst_uv = dst_ptr.saturating_add((dst_pitch as u64).saturating_mul(dst_h as u64));
        let mut p_src_w = src_w;
        let mut p_src_h = src_h;
        let mut p_dst_w = dst_w;
        let mut p_dst_h = dst_h;
        let mut p_dst_pitch = dst_pitch;
        let mut p_mode = format.ptx_mode();

        let mut params: [*mut c_void; 9] = [
            (&mut p_tex as *mut u64).cast(),
            (&mut p_dst_y as *mut u64).cast(),
            (&mut p_dst_uv as *mut u64).cast(),
            (&mut p_src_w as *mut u32).cast(),
            (&mut p_src_h as *mut u32).cast(),
            (&mut p_dst_w as *mut u32).cast(),
            (&mut p_dst_h as *mut u32).cast(),
            (&mut p_dst_pitch as *mut u32).cast(),
            (&mut p_mode as *mut u32).cast(),
        ];

        let blocks_x = (dst_w / 2).div_ceil(16).max(1);
        let blocks_y = (dst_h / 2).div_ceil(16).max(1);
        let rc = (gpu.lib.cu_launch_kernel)(
            self.kernel,
            blocks_x,
            blocks_y,
            1,
            16,
            16,
            1,
            0,
            stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        if rc != CUDA_SUCCESS {
            gpu.check_fatal_rc(rc, "cuLaunchKernel(helios_rgbx_to_nv12_scale)");
            Err(format!(
                "cuLaunchKernel(helios_rgbx_to_nv12_scale) failed: rc={rc}"
            ))
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_source_is_nul_terminated_and_has_expected_entry_and_modes() {
        assert_eq!(PTX_RGBX_TO_NV12_SCALE.last(), Some(&0u8));
        let src = std::str::from_utf8(&PTX_RGBX_TO_NV12_SCALE[..PTX_RGBX_TO_NV12_SCALE.len() - 1])
            .expect("PTX must be valid UTF-8");
        assert!(src.contains(".version 7.0"));
        assert!(src.contains(".target sm_50"));
        assert!(src.contains(".visible .entry helios_rgbx_to_nv12_scale("));
        for param in [
            "p_tex",
            "p_dst_y",
            "p_dst_uv",
            "p_src_w",
            "p_src_h",
            "p_dst_w",
            "p_dst_h",
            "p_dst_pitch",
            "p_mode",
        ] {
            assert!(src.contains(param), "missing PTX param {param}");
        }
        assert!(src.contains("SAMPLE_RGB10A2:"));
        assert!(src.contains("CHECK_HDR:"));
        assert!(src.contains("COMPUTE_YUV:"));
    }

    #[test]
    fn ptx_converter_rejects_invalid_launch_args_when_cuda_present() {
        let Ok(gpu) = CudaGpuContext::retain(0, None, None) else {
            return;
        };
        let mut conv = PtxNv12Converter::load(&gpu).expect("PTX module should compile on GPU");
        unsafe {
            assert!(conv
                .launch_on_stream(
                    &gpu,
                    *gpu.stream,
                    0,
                    64,
                    64,
                    0x1000,
                    64,
                    64,
                    64,
                    CudaImageFormat::Bgra8
                )
                .is_err());
            assert!(conv
                .launch_on_stream(
                    &gpu,
                    *gpu.stream,
                    1,
                    64,
                    64,
                    0,
                    64,
                    64,
                    64,
                    CudaImageFormat::Rgba8
                )
                .is_err());
            assert!(conv
                .launch_on_stream(
                    &gpu,
                    *gpu.stream,
                    1,
                    64,
                    64,
                    0x1000,
                    1,
                    64,
                    64,
                    CudaImageFormat::Rgba16F
                )
                .is_err());
        }
        conv.unload(&gpu);
        conv.unload(&gpu); // idempotent unload
    }
}
