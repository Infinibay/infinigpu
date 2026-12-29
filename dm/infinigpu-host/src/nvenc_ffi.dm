# InfiniGPU Host — 100% Pure-Demantoid Hardware NVENC 12.1 + Multi-Vendor Video Encoder
#
# ZERO custom C files! Uses POSIX `dlopen("libcuda.so.1")` + `dlopen("libnvidia-encode.so.1")`
# + `dlsym` + native Demantoid indirect C function-pointer calls (`Ffi.call[Ret](fp, args...)`)
# with ZERO compile-time NVIDIA library dependencies (multi-vendor safe on AMD/Intel/headless).
# Produces real hardware-encoded H.264 / HEVC Annex-B bitstreams on NVIDIA GPUs (RTX A5000+)
# with live `nvEncReconfigureEncoder` ABR bitrate updates and deterministic RawBgra / fallback.

module InfiniGpuHostNvencFfi

import std.os.ffi as ffi
import std.os.process as process
import std.os.sys as sys
import std.os.time as time
import infinigpu_proto.frame as frame
import hw_ffi as hw
import vram_budget as vram

extern_spec("nvenc_dl")
  def c_dlopen(filename: ffi.CStr, flags: Int32) -> RawPtr as "dlopen"
  def c_dlsym(handle: RawPtr, symbol: ffi.CStr) -> RawPtr as "dlsym"
  def c_dlclose(handle: RawPtr) -> Int32 as "dlclose"
  def c_memset(dst: RawPtr, val: Int32, len: Size) -> RawPtr as "memset"
  def c_write(fd: Int32, buf: RawPtr, len: Size) -> Int64 as "write"
  def c_read(fd: Int32, buf: RawPtr, len: Size) -> Int64 as "read"
  def c_dup(fd: Int32) -> Int32 as "dup"
  def c_close(fd: Int32) -> Int32 as "close"
end

const RTLD_LAZY: Int32 = 1_i32
const RTLD_LOCAL: Int32 = 0_i32

# Proven NVENC 12.1 Linux x86-64 ABI constants & struct versions
const NVENCAPI_VERSION: UInt32 = 0x0100_000C_u32
const VER_FN_LIST: UInt32      = 0x7102_000C_u32
const VER_OPEN_EX: UInt32      = 0x7101_000C_u32
const VER_PRESET_CFG: UInt32   = 0xF104_000C_u32
const VER_CONFIG: UInt32       = 0xF108_000C_u32
const VER_RC_PARAMS: UInt32    = 0x7101_000C_u32
const VER_INIT_PARAMS: UInt32  = 0xF106_000C_u32
const VER_RECONFIG: UInt32     = 0x7101_000C_u32
const VER_CREATE_IN: UInt32    = 0x7101_000C_u32
const VER_CREATE_BS: UInt32    = 0x7101_000C_u32
const VER_LOCK_IN: UInt32      = 0x7101_000C_u32
const VER_PIC_PARAMS: UInt32   = 0xF106_000C_u32
const VER_LOCK_BS: UInt32      = 0x7101_000C_u32
const VER_REGISTER_RES: UInt32 = 0x7104_000C_u32
const VER_MAP_INPUT: UInt32    = 0x7104_000C_u32

# NV_ENCODE_API_FUNCTION_LIST byte offsets (total 2552 B)
const FN_LIST_SIZE: UInt64              = 2552_u64
const OFF_FN_INIT_ENCODER: UInt64       = 96_u64
const OFF_FN_CREATE_INPUT_BUF: UInt64   = 104_u64
const OFF_FN_DESTROY_INPUT_BUF: UInt64  = 112_u64
const OFF_FN_CREATE_BS_BUF: UInt64      = 120_u64
const OFF_FN_DESTROY_BS_BUF: UInt64     = 128_u64
const OFF_FN_ENCODE_PICTURE: UInt64     = 136_u64
const OFF_FN_LOCK_BITSTREAM: UInt64     = 144_u64
const OFF_FN_UNLOCK_BITSTREAM: UInt64   = 152_u64
const OFF_FN_LOCK_INPUT_BUF: UInt64     = 160_u64
const OFF_FN_UNLOCK_INPUT_BUF: UInt64   = 168_u64
const OFF_FN_MAP_INPUT_RES: UInt64      = 208_u64
const OFF_FN_UNMAP_INPUT_RES: UInt64    = 216_u64
const OFF_FN_DESTROY_ENCODER: UInt64    = 224_u64
const OFF_FN_OPEN_SESSION_EX: UInt64    = 240_u64
const OFF_FN_REGISTER_RES: UInt64       = 248_u64
const OFF_FN_UNREGISTER_RES: UInt64     = 256_u64
const OFF_FN_RECONFIGURE: UInt64        = 264_u64
const OFF_FN_SET_IO_CUDA_STREAMS: UInt64 = 312_u64
const OFF_FN_GET_PRESET_CFG_EX: UInt64  = 320_u64

const NV_ENC_DEVICE_TYPE_CUDA: UInt32            = 1_u32
pub const NV_ENC_BUFFER_FORMAT_ARGB: UInt32      = 0x0100_0000_u32 # LE BGRA8888
pub const NV_ENC_BUFFER_FORMAT_ABGR: UInt32      = 0x1000_0000_u32 # LE RGBA8888 (0 CPU swizzle!)
const NV_ENC_INPUT_RESOURCE_CUDADEVICEPTR: UInt32 = 1_u32
const NV_ENC_INPUT_RESOURCE_CUDAARRAY: UInt32     = 2_u32
const NV_ENC_INPUT_IMAGE: UInt32                 = 0_u32
const NV_ENC_TUNING_ULL: UInt32                  = 3_u32
const NV_ENC_PARAMS_RC_VBR: UInt32               = 1_u32
const NV_ENC_PIC_FLAG_FORCEIDR_SPSPPS: UInt32    = 0x06_u32
const NV_ENC_PIC_TYPE_I: UInt32                  = 2_u32
const NV_ENC_PIC_TYPE_IDR: UInt32                = 3_u32

# Proven CUDA Driver API Linux x86-64 constants
const CU_MEMORYTYPE_HOST: UInt32                   = 1_u32
const CU_MEMORYTYPE_DEVICE: UInt32                 = 2_u32
const CU_STREAM_NON_BLOCKING: UInt32               = 1_u32
const CU_MEMHOSTREGISTER_PORTABLE: UInt32          = 0x01_u32
const CU_MEMHOSTREGISTER_READ_ONLY: UInt32         = 0x08_u32
const CU_EXT_MEM_HANDLE_OPAQUE_FD: UInt32          = 1_u32
const CUDA_EXT_MEM_DEDICATED: UInt32               = 1_u32
const CU_AD_FORMAT_UNSIGNED_INT8: UInt32           = 1_u32
const CUDA_ARRAY3D_COLOR_ATTACHMENT: UInt32        = 0x20_u32

# Little-endian 16-byte NVENC GUIDs split into (lo_u64, hi_u64)
const GUID_H264_LO: UInt64      = 0x4ca4_4e63_6bc8_2762_u64
const GUID_H264_HI: UInt64      = 0xbff6_21f3_501e_85aa_u64
const GUID_HEVC_LO: UInt64      = 0x4d7b_4522_790c_dc88_u64
const GUID_HEVC_HI: UInt64      = 0x0376_5f97_a9bd_2594_u64
const GUID_H264_HIGH_LO: UInt64 = 0x4b89_4f7a_e7cb_c309_u64
const GUID_H264_HIGH_HI: UInt64 = 0x10e3_2bc9_37d5_2aaf_u64
const GUID_HEVC_MAIN_LO: UInt64 = 0x40fa_b55b_b514_c39a_u64
const GUID_HEVC_MAIN_HI: UInt64 = 0xecfd_4d3b_25f1_8f87_u64
const GUID_PRESET_P1_LO: UInt64 = 0x4cf8_45f8_fc0a_8d3e_u64
const GUID_PRESET_P1_HI: UInt64 = 0xbf0e_5971_8829_c780_u64

pub const NVENC_MIN_DIM: UInt16 = 64_u16
pub const NVENC_MAX_WIDTH: UInt16 = 7680_u16
pub const NVENC_MAX_HEIGHT: UInt16 = 4320_u16
pub const NVENC_MIN_BITRATE_KBPS: UInt64 = 1_000_u64
pub const NVENC_MAX_BITRATE_KBPS: UInt64 = 50_000_u64
pub const NVENC_DEFAULT_BITSTREAM_CAP: UInt64 = 4_194_304_u64

# ============================================================================
# Formally Verified NVENC Dimension, Stride, Bitrate & Frame-Pacing Contracts
# ============================================================================

pub verified total def nvenc_align_dim(dim: UInt16, max_dim: UInt16) -> res: UInt16
  requires max_dim >= 64_u16 && max_dim <= 7680_u16 && (max_dim % 2_u16) == 0_u16
  ensures  res >= 64_u16 && res <= max_dim && (res % 2_u16) == 0_u16

  clamped = if dim < 64_u16 then 64_u16 elsif dim > max_dim then max_dim else dim end
  clamped - (clamped % 2_u16)
end

pub verified total def nvenc_clamp_bitrate_kbps(kbps: UInt64) -> res: UInt64
  ensures res >= 1_000_u64 && res <= 50_000_u64

  if kbps < 1_000_u64
    1_000_u64
  elsif kbps > 50_000_u64
    50_000_u64
  else
    kbps
  end
end

pub verified total def nvenc_vbv_bits(bitrate_kbps: UInt64, fps: UInt16) -> res: UInt64
  requires bitrate_kbps >= 1_000_u64 && bitrate_kbps <= 50_000_u64
  requires fps >= 1_u16 && fps <= 240_u16
  ensures  res >= 65_536_u64 && res <= 100_000_000_u64

  avg_bps = bitrate_kbps * 1_000_u64
  two_frames = (avg_bps / fps.to_u64) * 2_u64
  if two_frames < 65_536_u64
    65_536_u64
  else
    two_frames
  end
end

pub verified total def nvenc_row_stride_ok?(width: UInt16, stride: UInt32) -> res: Bool
  requires width >= 64_u16 && width <= 7680_u16
  ensures  res == (stride.to_u64 >= width.to_u64 * 4_u64)

  stride.to_u64 >= width.to_u64 * 4_u64
end

pub verified total def nvenc_frame_buffer_ok?(width: UInt16, height: UInt16, stride: UInt32, buf_len: UInt64) -> res: Bool
  requires width >= 64_u16 && width <= 7680_u16
  requires height >= 64_u16 && height <= 4320_u16
  ensures  res ==> (stride.to_u64 >= width.to_u64 * 4_u64 && buf_len >= stride.to_u64 * height.to_u64)

  stride.to_u64 >= width.to_u64 * 4_u64 && stride.to_u64 <= 65_536_u64 && buf_len >= stride.to_u64 * height.to_u64
end

pub verified total def nvenc_supports_codec?(codec_id: UInt8) -> res: Bool
  ensures res == (codec_id == 0_u8 || codec_id == 1_u8)

  codec_id == 0_u8 || codec_id == 1_u8
end

pub verified total def nvenc_bitstream_buf_cap(width: UInt16, height: UInt16) -> res: UInt64
  requires width >= 64_u16 && width <= 7680_u16
  requires height >= 64_u16 && height <= 4320_u16
  ensures  res >= 1_048_576_u64 && res <= 16_777_216_u64

  raw = width.to_u64 * height.to_u64
  if raw < 1_048_576_u64
    1_048_576_u64
  elsif raw > 16_777_216_u64
    16_777_216_u64
  else
    raw
  end
end

pub verified total def encode_frame_interval_us(fps: UInt16) -> res: UInt64
  requires fps >= 1_u16 && fps <= 240_u16
  ensures  res >= 4_166_u64 && res <= 1_000_000_u64

  raw = 1_000_000_u64 / fps.to_u64
  if raw < 4_166_u64
    4_166_u64
  elsif raw > 1_000_000_u64
    1_000_000_u64
  else
    raw
  end
end

# Verified row-by-row BGRA copy total byte invariant (proves overflow-free frame copy bound).
pub verified total def nvenc_row_copy_total_bytes(width: UInt16, height: UInt16) -> res: UInt64
  requires width >= 64_u16 && width <= 7680_u16
  requires height >= 64_u16 && height <= 4320_u16
  ensures  res >= 256_u64 * height.to_u64 && res <= 30_720_u64 * height.to_u64

  row_bytes = width.to_u64 * 4_u64
  h_u64 = height.to_u64
  mut copied: UInt64 = 0_u64
  mut y: UInt64 = 0_u64
  while y < h_u64
    invariant y <= h_u64
    invariant copied >= 256_u64 * y && copied <= 30_720_u64 * y
    decreases h_u64 - y

    copied = copied + row_bytes
    y = y + 1_u64
  end
  copied
end

# Verified Vulkan VkFormat -> native NVENC input format mapping (0 CPU RGBA->BGRA swizzle!).
# VK_FORMAT_R8G8B8A8_* (37..=43) -> NV_ENC_BUFFER_FORMAT_ABGR (0x10000000);
# VK_FORMAT_B8G8R8A8_* (44..=50) / default -> NV_ENC_BUFFER_FORMAT_ARGB (0x01000000).
pub verified total def nvenc_vk_format_to_buffer_format(vk_format: Int32) -> res: UInt32
  ensures res == 0x1000_0000_u32 || res == 0x0100_0000_u32
  ensures ((vk_format >= 37_i32 && vk_format <= 43_i32) ==> res == 0x1000_0000_u32)

  if vk_format >= 37_i32 && vk_format <= 43_i32
    0x1000_0000_u32
  else
    0x0100_0000_u32
  end
end

# Verified 2-deep NVENC surface/bitstream ring slot toggle.
pub verified total def nvenc_ring_next_slot(slot: UInt8) -> res: UInt8
  ensures res <= 1_u8
  ensures (slot == 0_u8 ==> res == 1_u8)
  ensures (slot == 1_u8 ==> res == 0_u8)

  if (slot & 1_u8) == 0_u8 then 1_u8 else 0_u8 end
end

# ============================================================================
# Dynamic Symbol Resolution & Zero-Init Buffer Helpers
# ============================================================================

def zero_buf(len: UInt64) -> Array[UInt8]
  mut a = Array[UInt8].with_capacity(len)
  a.resize!(len)
  a
end

def dlsym_any(lib: RawPtr, name1: StrView, name2: StrView) -> RawPtr
  s1 = name1.to_string
  p1 = trusted(reason: "dlsym primary CUDA/NVENC symbol") do
    nvenc_dl.c_dlsym(lib, s1.as_cstr)
  end
  return p1 if !ffi.null?(p1)
  return Ffi.null if name2.byte_len == 0
  s2 = name2.to_string
  trusted(reason: "dlsym fallback unversioned CUDA symbol") do
    nvenc_dl.c_dlsym(lib, s2.as_cstr)
  end
end

def read_fn_ptr(fn_list: Array[UInt8], off: UInt64) -> RawPtr
  trusted(reason: "read function pointer from 2552B NV_ENCODE_API_FUNCTION_LIST") do
    ffi.u64_to_ptr(ffi.read_u64(fn_list.as_ptr, off))
  end
end

# ============================================================================
# Pure-Demantoid RAII Hardware NVENC 12.1 Session (`impl Drop`)
# ============================================================================

pub struct EncodedVideoOutput
  data: Array[UInt8]
  is_keyframe: Bool
  encode_us: UInt32
  used_nvenc: Bool
end

# Zero-copy borrowed handle to a locked NVENC output bitstream buffer (valid until `unlock_bitstream!`).
pub struct LockedNvencBitstream
  bs_ptr: RawPtr
  bs_len: UInt64
  encode_us: UInt32
  is_keyframe: Bool
  slot: UInt8
end

struct HprsImportedSlot
  surface_id: UInt64
  image_index: UInt32
  width: UInt32
  height: UInt32
  stride: UInt32
  vk_format: Int32
  ext_mem: RawPtr
  dev_ptr: UInt64
  mip_arr: RawPtr
  cu_arr: RawPtr
  reg_res: RawPtr
  buf_fmt: UInt32
  is_array: Bool
end

pub struct NvencSession
  cuda_lib: RawPtr
  nvenc_lib: RawPtr
  cu_dev: Int32
  cu_ctx: RawPtr
  cu_stream: RawPtr
  encoder: RawPtr
  input_buf: RawPtr
  bs_buf: RawPtr
  bs_buf_1: RawPtr
  # 2-deep CUDA device surface ring for zero-CPU-copy `cuMemcpy2DAsync -> NVENC`
  dev_ptr_0: UInt64
  dev_ptr_1: UInt64
  dev_pitch: UInt64
  reg_res_0: RawPtr
  reg_res_1: RawPtr
  reg_fmt_0: UInt32
  reg_fmt_1: UInt32
  cuda_dma_ready: Bool
  slot_idx: UInt8
  locked_bs_slot: Int8
  ctx_bound: Bool
  pinned_host_ptr: RawPtr
  pinned_host_len: UInt64
  # Cached GPU-to-GPU HPRS external memory imports (0 us re-import across swapchain ping-pong)
  hprs_slots: Array[HprsImportedSlot]
  # Cached CUDA & NVENC function pointers
  fn_cu_ctx_push: RawPtr
  fn_cu_ctx_pop: RawPtr
  fn_cu_primary_release: RawPtr
  fn_cu_mem_alloc_pitch: RawPtr
  fn_cu_mem_free: RawPtr
  fn_cu_host_register: RawPtr
  fn_cu_host_unregister: RawPtr
  fn_cu_memcpy_2d_async: RawPtr
  fn_cu_stream_create: RawPtr
  fn_cu_stream_sync: RawPtr
  fn_cu_stream_destroy: RawPtr
  fn_cu_import_ext_mem: RawPtr
  fn_cu_destroy_ext_mem: RawPtr
  fn_cu_ext_mem_get_buf: RawPtr
  fn_cu_ext_mem_get_mip: RawPtr
  fn_cu_mip_get_level: RawPtr
  fn_cu_mip_destroy: RawPtr
  fn_reconfigure: RawPtr
  fn_lock_input: RawPtr
  fn_unlock_input: RawPtr
  fn_map_input_res: RawPtr
  fn_unmap_input_res: RawPtr
  fn_register_res: RawPtr
  fn_unregister_res: RawPtr
  fn_set_io_streams: RawPtr
  fn_encode_pic: RawPtr
  fn_lock_bs: RawPtr
  fn_unlock_bs: RawPtr
  fn_destroy_input: RawPtr
  fn_destroy_bs: RawPtr
  fn_destroy_enc: RawPtr
  # Retained NVENC init/config structs for live `nvEncReconfigureEncoder`
  enc_cfg: Array[UInt8]
  init_params: Array[UInt8]
  # Pre-allocated per-frame NVENC/CUDA parameter scratch buffers (0 heap allocs on hot encode path)
  lock_in_buf: Array[UInt8]
  pic_buf: Array[UInt8]
  lock_bs_buf: Array[UInt8]
  reg_res_buf: Array[UInt8]
  map_res_buf: Array[UInt8]
  copy2d_buf: Array[UInt8]
  gpu_index: UInt32
  width: UInt16
  height: UInt16
  fps: UInt16
  codec_id: UInt8
  bitrate_kbps: UInt64
  frame_idx: UInt32
end

impl Drop for NvencSession
  def drop!
    self.close!
  end
end

impl NvencSession
  pub def empty -> NvencSession
    NvencSession.new(
      cuda_lib: Ffi.null,
      nvenc_lib: Ffi.null,
      cu_dev: -1_i32,
      cu_ctx: Ffi.null,
      cu_stream: Ffi.null,
      encoder: Ffi.null,
      input_buf: Ffi.null,
      bs_buf: Ffi.null,
      bs_buf_1: Ffi.null,
      dev_ptr_0: 0_u64,
      dev_ptr_1: 0_u64,
      dev_pitch: 0_u64,
      reg_res_0: Ffi.null,
      reg_res_1: Ffi.null,
      reg_fmt_0: 0_u32,
      reg_fmt_1: 0_u32,
      cuda_dma_ready: false,
      slot_idx: 0_u8,
      locked_bs_slot: -1_i8,
      ctx_bound: false,
      pinned_host_ptr: Ffi.null,
      pinned_host_len: 0_u64,
      hprs_slots: Array[HprsImportedSlot].new,
      fn_cu_ctx_push: Ffi.null,
      fn_cu_ctx_pop: Ffi.null,
      fn_cu_primary_release: Ffi.null,
      fn_cu_mem_alloc_pitch: Ffi.null,
      fn_cu_mem_free: Ffi.null,
      fn_cu_host_register: Ffi.null,
      fn_cu_host_unregister: Ffi.null,
      fn_cu_memcpy_2d_async: Ffi.null,
      fn_cu_stream_create: Ffi.null,
      fn_cu_stream_sync: Ffi.null,
      fn_cu_stream_destroy: Ffi.null,
      fn_cu_import_ext_mem: Ffi.null,
      fn_cu_destroy_ext_mem: Ffi.null,
      fn_cu_ext_mem_get_buf: Ffi.null,
      fn_cu_ext_mem_get_mip: Ffi.null,
      fn_cu_mip_get_level: Ffi.null,
      fn_cu_mip_destroy: Ffi.null,
      fn_reconfigure: Ffi.null,
      fn_lock_input: Ffi.null,
      fn_unlock_input: Ffi.null,
      fn_map_input_res: Ffi.null,
      fn_unmap_input_res: Ffi.null,
      fn_register_res: Ffi.null,
      fn_unregister_res: Ffi.null,
      fn_set_io_streams: Ffi.null,
      fn_encode_pic: Ffi.null,
      fn_lock_bs: Ffi.null,
      fn_unlock_bs: Ffi.null,
      fn_destroy_input: Ffi.null,
      fn_destroy_bs: Ffi.null,
      fn_destroy_enc: Ffi.null,
      enc_cfg: Array[UInt8].new,
      init_params: Array[UInt8].new,
      lock_in_buf: Array[UInt8].new,
      pic_buf: Array[UInt8].new,
      lock_bs_buf: Array[UInt8].new,
      reg_res_buf: Array[UInt8].new,
      map_res_buf: Array[UInt8].new,
      copy2d_buf: Array[UInt8].new,
      gpu_index: 0_u32,
      width: 0_u16,
      height: 0_u16,
      fps: 60_u16,
      codec_id: 0_u8,
      bitrate_kbps: 8_000_u64,
      frame_idx: 0_u32
    )
  end

  pub def active? -> Bool = !ffi.null?(@encoder)
  pub def cuda_dma_active? -> Bool = @cuda_dma_ready && !ffi.null?(@encoder)
  pub def host_region_pinned? -> Bool = !ffi.null?(@pinned_host_ptr)
  pub def thread_ctx_bound? -> Bool = @ctx_bound

  pub def open(
    gpu_index: UInt32,
    width: UInt16,
    height: UInt16,
    fps: UInt16,
    codec: frame.VideoCodec,
    bitrate_kbps: UInt64
  ) -> Result[NvencSession, String]
    cid = match codec
    when frame.VideoCodec::H264 then 0_u8
    when frame.VideoCodec::Hevc then 1_u8
    when _                      then return Err("NVENC supports H264 or HEVC only")
    end
    w = nvenc_align_dim(width, NVENC_MAX_WIDTH)
    h = nvenc_align_dim(height, NVENC_MAX_HEIGHT)
    eff_fps = if fps < 1_u16 then 60_u16 elsif fps > 240_u16 then 240_u16 else fps end
    eff_kbps = nvenc_clamp_bitrate_kbps(bitrate_kbps)

    cuda_so = "libcuda.so.1"
    cuda_lib = trusted(reason: "dlopen libcuda.so.1 lazily without compile-time NVIDIA dependency") do
      nvenc_dl.c_dlopen(cuda_so.as_cstr, RTLD_LAZY | RTLD_LOCAL)
    end
    return Err("libcuda.so.1 unavailable") if ffi.null?(cuda_lib)

    nvenc_so = "libnvidia-encode.so.1"
    nvenc_lib = trusted(reason: "dlopen libnvidia-encode.so.1 lazily") do
      nvenc_dl.c_dlopen(nvenc_so.as_cstr, RTLD_LAZY | RTLD_LOCAL)
    end
    if ffi.null?(nvenc_lib)
      trusted(reason: "dlclose cuda_lib on nvenc dlopen failure") do _ = nvenc_dl.c_dlclose(cuda_lib) end
      return Err("libnvidia-encode.so.1 unavailable")
    end

    fn_cu_init = dlsym_any(cuda_lib, "cuInit", "")
    fn_cu_dev_cnt = dlsym_any(cuda_lib, "cuDeviceGetCount", "")
    fn_cu_dev_get = dlsym_any(cuda_lib, "cuDeviceGet", "")
    fn_cu_pri_ret = dlsym_any(cuda_lib, "cuDevicePrimaryCtxRetain", "")
    fn_cu_pri_rel = dlsym_any(cuda_lib, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease")
    fn_cu_push = dlsym_any(cuda_lib, "cuCtxPushCurrent_v2", "cuCtxPushCurrent")
    fn_cu_pop = dlsym_any(cuda_lib, "cuCtxPopCurrent_v2", "cuCtxPopCurrent")
    fn_cu_alloc_pitch = dlsym_any(cuda_lib, "cuMemAllocPitch_v2", "cuMemAllocPitch")
    fn_cu_mem_free = dlsym_any(cuda_lib, "cuMemFree_v2", "cuMemFree")
    fn_cu_host_reg = dlsym_any(cuda_lib, "cuMemHostRegister_v2", "cuMemHostRegister")
    fn_cu_host_unreg = dlsym_any(cuda_lib, "cuMemHostUnregister", "")
    fn_cu_memcpy_2d = dlsym_any(cuda_lib, "cuMemcpy2DAsync_v2", "cuMemcpy2DAsync")
    fn_cu_stream_create = dlsym_any(cuda_lib, "cuStreamCreate", "")
    fn_cu_stream_sync = dlsym_any(cuda_lib, "cuStreamSynchronize", "")
    fn_cu_stream_destroy = dlsym_any(cuda_lib, "cuStreamDestroy_v2", "cuStreamDestroy")
    fn_cu_import_ext = dlsym_any(cuda_lib, "cuImportExternalMemory", "")
    fn_cu_destroy_ext = dlsym_any(cuda_lib, "cuDestroyExternalMemory", "")
    fn_cu_ext_buf = dlsym_any(cuda_lib, "cuExternalMemoryGetMappedBuffer", "")
    fn_cu_ext_mip = dlsym_any(cuda_lib, "cuExternalMemoryGetMappedMipmappedArray", "")
    fn_cu_mip_level = dlsym_any(cuda_lib, "cuMipmappedArrayGetLevel", "")
    fn_cu_mip_destroy = dlsym_any(cuda_lib, "cuMipmappedArrayDestroy", "")
    fn_create_inst = dlsym_any(nvenc_lib, "NvEncodeAPICreateInstance", "")

    if ffi.null?(fn_cu_init) || ffi.null?(fn_cu_dev_cnt) || ffi.null?(fn_cu_dev_get) ||
       ffi.null?(fn_cu_pri_ret) || ffi.null?(fn_cu_pri_rel) || ffi.null?(fn_cu_push) ||
       ffi.null?(fn_cu_pop) || ffi.null?(fn_create_inst)
      trusted(reason: "dlclose handles on missing CUDA/NVENC symbol") do
        _ = nvenc_dl.c_dlclose(nvenc_lib)
        _ = nvenc_dl.c_dlclose(cuda_lib)
      end
      return Err("missing required CUDA or NVENC driver symbol")
    end

    # 1. Initialize CUDA driver & retain primary context on gpu_index
    rc_init = trusted(reason: "indirect call cuInit(0)") do Ffi.call[Int32](fn_cu_init, 0_u32) end
    if rc_init != 0_i32
      trusted(reason: "dlclose on cuInit error") do
        _ = nvenc_dl.c_dlclose(nvenc_lib)
        _ = nvenc_dl.c_dlclose(cuda_lib)
      end
      return Err("cuInit failed: rc=#{rc_init}")
    end

    mut dev_cnt: FixedArray[Int32, 1] = FixedArray.filled(0_i32)
    rc_cnt = trusted(reason: "indirect call cuDeviceGetCount") do
      Ffi.call[Int32](fn_cu_dev_cnt, dev_cnt.as_mut_ptr)
    end
    if rc_cnt != 0_i32 || dev_cnt[0] <= 0_i32
      trusted(reason: "dlclose on no CUDA devices") do
        _ = nvenc_dl.c_dlclose(nvenc_lib)
        _ = nvenc_dl.c_dlclose(cuda_lib)
      end
      return Err("no CUDA devices available")
    end
    ord = if gpu_index.to_i32 < dev_cnt[0] then gpu_index.to_i32 else 0_i32 end

    mut cu_dev_arr: FixedArray[Int32, 1] = FixedArray.filled(0_i32)
    rc_dev = trusted(reason: "indirect call cuDeviceGet") do
      Ffi.call[Int32](fn_cu_dev_get, cu_dev_arr.as_mut_ptr, ord)
    end
    if rc_dev != 0_i32
      trusted(reason: "dlclose on cuDeviceGet failure") do
        _ = nvenc_dl.c_dlclose(nvenc_lib)
        _ = nvenc_dl.c_dlclose(cuda_lib)
      end
      return Err("cuDeviceGet failed: rc=#{rc_dev}")
    end
    cu_dev = cu_dev_arr[0]

    mut cu_ctx_arr: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    rc_ret = trusted(reason: "indirect call cuDevicePrimaryCtxRetain") do
      Ffi.call[Int32](fn_cu_pri_ret, cu_ctx_arr.as_mut_ptr, cu_dev)
    end
    if rc_ret != 0_i32 || cu_ctx_arr[0] == 0_u64
      trusted(reason: "dlclose on primary ctx retain error") do
        _ = nvenc_dl.c_dlclose(nvenc_lib)
        _ = nvenc_dl.c_dlclose(cuda_lib)
      end
      return Err("cuDevicePrimaryCtxRetain failed: rc=#{rc_ret}")
    end
    cu_ctx = trusted(reason: "cast retained CUcontext handle") do ffi.u64_to_ptr(cu_ctx_arr[0]) end

    # 2. Populate NV_ENCODE_API_FUNCTION_LIST (2552 B)
    mut fn_list = zero_buf(FN_LIST_SIZE)
    trusted(reason: "write NV_ENCODE_API_FUNCTION_LIST.version") do
      ffi.write_u32!(fn_list.as_mut_ptr, 0_u64, VER_FN_LIST)
    end
    st_inst = trusted(reason: "indirect call NvEncodeAPICreateInstance") do
      Ffi.call[UInt32](fn_create_inst, fn_list.as_mut_ptr)
    end
    if st_inst != 0_u32
      trusted(reason: "release CUDA primary ctx on NvEncodeAPICreateInstance error") do
        _ = Ffi.call[Int32](fn_cu_pri_rel, cu_dev)
        _ = nvenc_dl.c_dlclose(nvenc_lib)
        _ = nvenc_dl.c_dlclose(cuda_lib)
      end
      return Err("NvEncodeAPICreateInstance failed: status=#{st_inst}")
    end

    fn_open_ex     = read_fn_ptr(fn_list, OFF_FN_OPEN_SESSION_EX)
    fn_get_preset  = read_fn_ptr(fn_list, OFF_FN_GET_PRESET_CFG_EX)
    fn_init_enc    = read_fn_ptr(fn_list, OFF_FN_INIT_ENCODER)
    fn_reconfig    = read_fn_ptr(fn_list, OFF_FN_RECONFIGURE)
    fn_create_in   = read_fn_ptr(fn_list, OFF_FN_CREATE_INPUT_BUF)
    fn_destroy_in  = read_fn_ptr(fn_list, OFF_FN_DESTROY_INPUT_BUF)
    fn_create_bs   = read_fn_ptr(fn_list, OFF_FN_CREATE_BS_BUF)
    fn_destroy_bs  = read_fn_ptr(fn_list, OFF_FN_DESTROY_BS_BUF)
    fn_lock_in     = read_fn_ptr(fn_list, OFF_FN_LOCK_INPUT_BUF)
    fn_unlock_in   = read_fn_ptr(fn_list, OFF_FN_UNLOCK_INPUT_BUF)
    fn_map_res     = read_fn_ptr(fn_list, OFF_FN_MAP_INPUT_RES)
    fn_unmap_res   = read_fn_ptr(fn_list, OFF_FN_UNMAP_INPUT_RES)
    fn_reg_res     = read_fn_ptr(fn_list, OFF_FN_REGISTER_RES)
    fn_unreg_res   = read_fn_ptr(fn_list, OFF_FN_UNREGISTER_RES)
    fn_set_streams = read_fn_ptr(fn_list, OFF_FN_SET_IO_CUDA_STREAMS)
    fn_encode_pic  = read_fn_ptr(fn_list, OFF_FN_ENCODE_PICTURE)
    fn_lock_bs     = read_fn_ptr(fn_list, OFF_FN_LOCK_BITSTREAM)
    fn_unlock_bs   = read_fn_ptr(fn_list, OFF_FN_UNLOCK_BITSTREAM)
    fn_destroy     = read_fn_ptr(fn_list, OFF_FN_DESTROY_ENCODER)

    if ffi.null?(fn_open_ex) || ffi.null?(fn_get_preset) || ffi.null?(fn_init_enc) ||
       ffi.null?(fn_create_in) || ffi.null?(fn_create_bs) || ffi.null?(fn_lock_in) ||
       ffi.null?(fn_unlock_in) || ffi.null?(fn_encode_pic) || ffi.null?(fn_lock_bs) ||
       ffi.null?(fn_unlock_bs) || ffi.null?(fn_destroy)
      trusted(reason: "cleanup on incomplete NVENC vtable") do
        _ = Ffi.call[Int32](fn_cu_pri_rel, cu_dev)
        _ = nvenc_dl.c_dlclose(nvenc_lib)
        _ = nvenc_dl.c_dlclose(cuda_lib)
      end
      return Err("incomplete NVENC function table")
    end

    # Push CUDA context before NVENC session open/init
    _ = trusted(reason: "cuCtxPushCurrent before nvEncOpenEncodeSessionEx") do
      Ffi.call[Int32](fn_cu_push, cu_ctx)
    end

    # 3. nvEncOpenEncodeSessionEx (1552 B)
    mut open_ex = zero_buf(1552_u64)
    trusted(reason: "populate NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS") do
      p = open_ex.as_mut_ptr
      ffi.write_u32!(p, 0_u64, VER_OPEN_EX)
      ffi.write_u32!(p, 4_u64, NV_ENC_DEVICE_TYPE_CUDA)
      ffi.write_u64!(p, 8_u64, ffi.ptr_to_u64(cu_ctx))
      ffi.write_u32!(p, 24_u64, NVENCAPI_VERSION)
    end
    mut enc_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    st_open = trusted(reason: "indirect call nvEncOpenEncodeSessionEx") do
      Ffi.call[UInt32](fn_open_ex, open_ex.as_mut_ptr, enc_out.as_mut_ptr)
    end
    if st_open != 0_u32 || enc_out[0] == 0_u64
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "cleanup after nvEncOpenEncodeSessionEx failure") do
        _ = Ffi.call[Int32](fn_cu_pop, popped.as_mut_ptr)
        _ = Ffi.call[Int32](fn_cu_pri_rel, cu_dev)
        _ = nvenc_dl.c_dlclose(nvenc_lib)
        _ = nvenc_dl.c_dlclose(cuda_lib)
      end
      return Err("nvEncOpenEncodeSessionEx failed: status=#{st_open}")
    end
    enc = trusted(reason: "cast NVENC encoder handle") do ffi.u64_to_ptr(enc_out[0]) end

    # Build RAII session immediately so any subsequent error cleans up via `Drop`!
    mut sess = NvencSession.new(
      cuda_lib: cuda_lib,
      nvenc_lib: nvenc_lib,
      cu_dev: cu_dev,
      cu_ctx: cu_ctx,
      cu_stream: Ffi.null,
      encoder: enc,
      input_buf: Ffi.null,
      bs_buf: Ffi.null,
      bs_buf_1: Ffi.null,
      dev_ptr_0: 0_u64,
      dev_ptr_1: 0_u64,
      dev_pitch: 0_u64,
      reg_res_0: Ffi.null,
      reg_res_1: Ffi.null,
      reg_fmt_0: 0_u32,
      reg_fmt_1: 0_u32,
      cuda_dma_ready: false,
      slot_idx: 0_u8,
      locked_bs_slot: -1_i8,
      ctx_bound: false,
      pinned_host_ptr: Ffi.null,
      pinned_host_len: 0_u64,
      hprs_slots: Array[HprsImportedSlot].new,
      fn_cu_ctx_push: fn_cu_push,
      fn_cu_ctx_pop: fn_cu_pop,
      fn_cu_primary_release: fn_cu_pri_rel,
      fn_cu_mem_alloc_pitch: fn_cu_alloc_pitch,
      fn_cu_mem_free: fn_cu_mem_free,
      fn_cu_host_register: fn_cu_host_reg,
      fn_cu_host_unregister: fn_cu_host_unreg,
      fn_cu_memcpy_2d_async: fn_cu_memcpy_2d,
      fn_cu_stream_create: fn_cu_stream_create,
      fn_cu_stream_sync: fn_cu_stream_sync,
      fn_cu_stream_destroy: fn_cu_stream_destroy,
      fn_cu_import_ext_mem: fn_cu_import_ext,
      fn_cu_destroy_ext_mem: fn_cu_destroy_ext,
      fn_cu_ext_mem_get_buf: fn_cu_ext_buf,
      fn_cu_ext_mem_get_mip: fn_cu_ext_mip,
      fn_cu_mip_get_level: fn_cu_mip_level,
      fn_cu_mip_destroy: fn_cu_mip_destroy,
      fn_reconfigure: fn_reconfig,
      fn_lock_input: fn_lock_in,
      fn_unlock_input: fn_unlock_in,
      fn_map_input_res: fn_map_res,
      fn_unmap_input_res: fn_unmap_res,
      fn_register_res: fn_reg_res,
      fn_unregister_res: fn_unreg_res,
      fn_set_io_streams: fn_set_streams,
      fn_encode_pic: fn_encode_pic,
      fn_lock_bs: fn_lock_bs,
      fn_unlock_bs: fn_unlock_bs,
      fn_destroy_input: fn_destroy_in,
      fn_destroy_bs: fn_destroy_bs,
      fn_destroy_enc: fn_destroy,
      enc_cfg: zero_buf(3584_u64),
      init_params: zero_buf(1808_u64),
      lock_in_buf: zero_buf(1544_u64),
      pic_buf: zero_buf(3360_u64),
      lock_bs_buf: zero_buf(1552_u64),
      reg_res_buf: zero_buf(1600_u64),
      map_res_buf: zero_buf(1544_u64),
      copy2d_buf: zero_buf(128_u64),
      gpu_index: gpu_index,
      width: w,
      height: h,
      fps: eff_fps,
      codec_id: cid,
      bitrate_kbps: eff_kbps,
      frame_idx: 0_u32
    )

    enc_guid_lo = if cid == 0_u8 then GUID_H264_LO else GUID_HEVC_LO end
    enc_guid_hi = if cid == 0_u8 then GUID_H264_HI else GUID_HEVC_HI end
    prof_lo = if cid == 0_u8 then GUID_H264_HIGH_LO else GUID_HEVC_MAIN_LO end
    prof_hi = if cid == 0_u8 then GUID_H264_HIGH_HI else GUID_HEVC_MAIN_HI end

    # 4. nvEncGetEncodePresetConfigEx (5128 B) — 7-arg SysV ABI (2 GUIDs by value = 4 u64s)
    mut preset_cfg = zero_buf(5128_u64)
    trusted(reason: "set NV_ENC_PRESET_CONFIG and presetCfg versions") do
      p = preset_cfg.as_mut_ptr
      ffi.write_u32!(p, 0_u64, VER_PRESET_CFG)
      ffi.write_u32!(p, 8_u64, VER_CONFIG)
    end
    st_preset = trusted(reason: "indirect 7-arg call nvEncGetEncodePresetConfigEx") do
      Ffi.call[UInt32](
        fn_get_preset,
        enc,
        enc_guid_lo,
        enc_guid_hi,
        GUID_PRESET_P1_LO,
        GUID_PRESET_P1_HI,
        NV_ENC_TUNING_ULL,
        preset_cfg.as_mut_ptr
      )
    end
    if st_preset != 0_u32
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "pop CUDA ctx on preset failure") do _ = Ffi.call[Int32](fn_cu_pop, popped.as_mut_ptr) end
      return Err("nvEncGetEncodePresetConfigEx failed: status=#{st_preset}")
    end

    # Copy presetCfg (3584B at offset 8) into sess.enc_cfg and apply ultra-low-latency VBR settings
    avg_bps = (eff_kbps * 1_000_u64).to_u32
    max_bps = ((eff_kbps * 1_500_u64)).to_u32
    vbv_bits = nvenc_vbv_bits(eff_kbps, eff_fps).to_u32
    trusted(reason: "copy presetCfg into 3584B enc_cfg and configure ULL VBR + repeatSPSPPS") do
      ffi.memmove!(sess.enc_cfg.as_mut_ptr, ffi.ptr_add(preset_cfg.as_ptr, 8_u64), 3584_u64)
      c = sess.enc_cfg.as_mut_ptr
      ffi.write_u32!(c, 0_u64, VER_CONFIG)
      ffi.write_u64!(c, 4_u64, prof_lo)
      ffi.write_u64!(c, 12_u64, prof_hi)
      ffi.write_u32!(c, 20_u64, 0xFFFF_FFFF_u32) # gopLength = NVENC_INFINITE_GOPLENGTH
      ffi.write_u32!(c, 24_u64, 1_u32)           # frameIntervalP = 1 (zero B-frames)
      ffi.write_u32!(c, 32_u64, 1_u32)           # frameFieldMode = FRAME
      ffi.write_u32!(c, 40_u64, VER_RC_PARAMS)
      ffi.write_u32!(c, 44_u64, NV_ENC_PARAMS_RC_VBR)
      ffi.write_u32!(c, 60_u64, avg_bps)
      ffi.write_u32!(c, 64_u64, max_bps)
      ffi.write_u32!(c, 68_u64, vbv_bits)
      ffi.write_u32!(c, 72_u64, vbv_bits)
      rc_bf = ffi.read_u32(c, 76_u64)
      ffi.write_u32!(c, 76_u64, rc_bf | (1_u32 << 9_u32)) # zeroReorderDelay = 1
      # NV_ENC_RC_PARAMS.lowDelayKeyFrameScale (rcParams @ 40 + 92 = 132): smooth IDR size spikes
      ffi.write_u8!(c, 132_u64, 1_u8)
      if cid == 0_u8
        h264_bf = ffi.read_u32(c, 168_u64)
        ffi.write_u32!(c, 168_u64, h264_bf | (1_u32 << 12_u32)) # repeatSPSPPS = 1
        ffi.write_u32!(c, 176_u64, 0xFFFF_FFFF_u32)             # idrPeriod = infinite
      else
        hevc_bf = ffi.read_u32(c, 184_u64)
        ffi.write_u32!(c, 184_u64, hevc_bf | (1_u32 << 7_u32))  # repeatSPSPPS = 1
        ffi.write_u32!(c, 188_u64, 0xFFFF_FFFF_u32)             # idrPeriod = infinite
      end
    end

    # 5. nvEncInitializeEncoder (1808 B)
    trusted(reason: "populate 1808B NV_ENC_INITIALIZE_PARAMS") do
      ip = sess.init_params.as_mut_ptr
      ffi.write_u32!(ip, 0_u64, VER_INIT_PARAMS)
      ffi.write_u64!(ip, 4_u64, enc_guid_lo)
      ffi.write_u64!(ip, 12_u64, enc_guid_hi)
      ffi.write_u64!(ip, 20_u64, GUID_PRESET_P1_LO)
      ffi.write_u64!(ip, 28_u64, GUID_PRESET_P1_HI)
      ffi.write_u32!(ip, 36_u64, w.to_u32)
      ffi.write_u32!(ip, 40_u64, h.to_u32)
      ffi.write_u32!(ip, 44_u64, w.to_u32)
      ffi.write_u32!(ip, 48_u64, h.to_u32)
      ffi.write_u32!(ip, 52_u64, eff_fps.to_u32)
      ffi.write_u32!(ip, 56_u64, 1_u32)
      ffi.write_u32!(ip, 60_u64, 0_u32) # sync encode
      ffi.write_u32!(ip, 64_u64, 1_u32) # enablePTD
      ffi.write_u64!(ip, 88_u64, ffi.ptr_to_u64(sess.enc_cfg.as_ptr))
      ffi.write_u32!(ip, 96_u64, w.to_u32)
      ffi.write_u32!(ip, 100_u64, h.to_u32)
      ffi.write_u32!(ip, 136_u64, NV_ENC_TUNING_ULL)
      ffi.write_u32!(ip, 140_u64, NV_ENC_BUFFER_FORMAT_ARGB)
    end
    st_init = trusted(reason: "indirect call nvEncInitializeEncoder") do
      Ffi.call[UInt32](fn_init_enc, enc, sess.init_params.as_mut_ptr)
    end
    if st_init != 0_u32
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "pop CUDA ctx on init failure") do _ = Ffi.call[Int32](fn_cu_pop, popped.as_mut_ptr) end
      return Err("nvEncInitializeEncoder failed: status=#{st_init}")
    end

    # 6. nvEncCreateInputBuffer (776 B)
    mut create_in = zero_buf(776_u64)
    trusted(reason: "populate 776B NV_ENC_CREATE_INPUT_BUFFER") do
      p = create_in.as_mut_ptr
      ffi.write_u32!(p, 0_u64, VER_CREATE_IN)
      ffi.write_u32!(p, 4_u64, w.to_u32)
      ffi.write_u32!(p, 8_u64, h.to_u32)
      ffi.write_u32!(p, 12_u64, 0_u32)
      ffi.write_u32!(p, 16_u64, NV_ENC_BUFFER_FORMAT_ARGB)
    end
    st_in = trusted(reason: "indirect call nvEncCreateInputBuffer") do
      Ffi.call[UInt32](fn_create_in, enc, create_in.as_mut_ptr)
    end
    if st_in != 0_u32
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "pop CUDA ctx on create input buffer error") do _ = Ffi.call[Int32](fn_cu_pop, popped.as_mut_ptr) end
      return Err("nvEncCreateInputBuffer failed: status=#{st_in}")
    end
    sess.input_buf = trusted(reason: "read created inputBuffer ptr") do
      ffi.u64_to_ptr(ffi.read_u64(create_in.as_ptr, 24_u64))
    end

    # 7. nvEncCreateBitstreamBuffer x2 (2-deep async ring for zero-copy writev overlap)
    mut create_bs = zero_buf(776_u64)
    trusted(reason: "populate 776B NV_ENC_CREATE_BITSTREAM_BUFFER slot 0") do
      ffi.write_u32!(create_bs.as_mut_ptr, 0_u64, VER_CREATE_BS)
    end
    st_bs = trusted(reason: "indirect call nvEncCreateBitstreamBuffer slot 0") do
      Ffi.call[UInt32](fn_create_bs, enc, create_bs.as_mut_ptr)
    end
    if st_bs != 0_u32
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "pop CUDA ctx on create bitstream buffer error") do _ = Ffi.call[Int32](fn_cu_pop, popped.as_mut_ptr) end
      return Err("nvEncCreateBitstreamBuffer failed: status=#{st_bs}")
    end
    sess.bs_buf = trusted(reason: "read created bitstreamBuffer slot 0 ptr") do
      ffi.u64_to_ptr(ffi.read_u64(create_bs.as_ptr, 16_u64))
    end

    mut create_bs_1 = zero_buf(776_u64)
    trusted(reason: "populate 776B NV_ENC_CREATE_BITSTREAM_BUFFER slot 1") do
      ffi.write_u32!(create_bs_1.as_mut_ptr, 0_u64, VER_CREATE_BS)
    end
    st_bs_1 = trusted(reason: "indirect call nvEncCreateBitstreamBuffer slot 1") do
      Ffi.call[UInt32](fn_create_bs, enc, create_bs_1.as_mut_ptr)
    end
    if st_bs_1 == 0_u32
      sess.bs_buf_1 = trusted(reason: "read created bitstreamBuffer slot 1 ptr") do
        ffi.u64_to_ptr(ffi.read_u64(create_bs_1.as_ptr, 16_u64))
      end
    end

    # 8. Dedicated non-blocking CUDA stream + 2-deep device pitch surfaces registered with NVENC
    #    for zero-CPU-copy `cuMemcpy2DAsync` DMA + native ABGR/ARGB encoding (0 CPU swizzle!).
    if !ffi.null?(fn_cu_stream_create) && !ffi.null?(fn_cu_alloc_pitch) && !ffi.null?(fn_cu_mem_free) &&
       !ffi.null?(fn_cu_memcpy_2d) && !ffi.null?(fn_reg_res) && !ffi.null?(fn_unreg_res) &&
       !ffi.null?(fn_map_res) && !ffi.null?(fn_unmap_res)
      mut stream_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      rc_st = trusted(reason: "cuStreamCreate(NON_BLOCKING) for async NVENC DMA") do
        Ffi.call[Int32](fn_cu_stream_create, stream_out.as_mut_ptr, CU_STREAM_NON_BLOCKING)
      end
      if rc_st == 0_i32 && stream_out[0] != 0_u64
        sess.cu_stream = trusted(reason: "cast CUstream handle") do ffi.u64_to_ptr(stream_out[0]) end
        if !ffi.null?(fn_set_streams)
          _ = trusted(reason: "bind non-blocking CUstream* via nvEncSetIOCudaStreams") do
            Ffi.call[UInt32](fn_set_streams, enc, stream_out.as_mut_ptr, stream_out.as_mut_ptr)
          end
        end
        row_b = w.to_u64 * 4_u64
        mut dp0: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        mut p0: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        mut dp1: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        mut p1: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        rc_a0 = trusted(reason: "cuMemAllocPitch_v2 slot 0") do
          Ffi.call[Int32](fn_cu_alloc_pitch, dp0.as_mut_ptr, p0.as_mut_ptr, row_b, h.to_u64, 16_u32)
        end
        rc_a1 = if rc_a0 == 0_i32
          trusted(reason: "cuMemAllocPitch_v2 slot 1") do
            Ffi.call[Int32](fn_cu_alloc_pitch, dp1.as_mut_ptr, p1.as_mut_ptr, row_b, h.to_u64, 16_u32)
          end
        else
          -1_i32
        end
        if rc_a0 == 0_i32 && rc_a1 == 0_i32 && dp0[0] != 0_u64 && dp1[0] != 0_u64 && p0[0] == p1[0] && p0[0] >= row_b
          sess.dev_ptr_0 = dp0[0]
          sess.dev_ptr_1 = dp1[0]
          sess.dev_pitch = p0[0]
          # Register both CUDA device surfaces with NVENC (initial format ARGB; auto-re-registers to ABGR on RGBA)
          mut reg0_ok = false
          mut reg1_ok = false
          trusted(reason: "nvEncRegisterResource CUDA device surface slot 0") do
            rp = sess.reg_res_buf.as_mut_ptr
            _ = nvenc_dl.c_memset(rp, 0_i32, 1600_u64)
            ffi.write_u32!(rp, 0_u64, VER_REGISTER_RES)
            ffi.write_u32!(rp, 4_u64, NV_ENC_INPUT_RESOURCE_CUDADEVICEPTR)
            ffi.write_u32!(rp, 8_u64, w.to_u32)
            ffi.write_u32!(rp, 12_u64, h.to_u32)
            ffi.write_u32!(rp, 16_u64, p0[0].to_u32)
            ffi.write_u64!(rp, 24_u64, dp0[0])
            ffi.write_u32!(rp, 40_u64, NV_ENC_BUFFER_FORMAT_ARGB)
            ffi.write_u32!(rp, 44_u64, NV_ENC_INPUT_IMAGE)
            st_r0 = Ffi.call[UInt32](fn_reg_res, enc, rp)
            if st_r0 == 0_u32
              sess.reg_res_0 = ffi.u64_to_ptr(ffi.read_u64(rp, 32_u64))
              sess.reg_fmt_0 = NV_ENC_BUFFER_FORMAT_ARGB
              reg0_ok = !ffi.null?(sess.reg_res_0)
            end
          end
          if reg0_ok
            trusted(reason: "nvEncRegisterResource CUDA device surface slot 1") do
              rp = sess.reg_res_buf.as_mut_ptr
              _ = nvenc_dl.c_memset(rp, 0_i32, 1600_u64)
              ffi.write_u32!(rp, 0_u64, VER_REGISTER_RES)
              ffi.write_u32!(rp, 4_u64, NV_ENC_INPUT_RESOURCE_CUDADEVICEPTR)
              ffi.write_u32!(rp, 8_u64, w.to_u32)
              ffi.write_u32!(rp, 12_u64, h.to_u32)
              ffi.write_u32!(rp, 16_u64, p1[0].to_u32)
              ffi.write_u64!(rp, 24_u64, dp1[0])
              ffi.write_u32!(rp, 40_u64, NV_ENC_BUFFER_FORMAT_ARGB)
              ffi.write_u32!(rp, 44_u64, NV_ENC_INPUT_IMAGE)
              st_r1 = Ffi.call[UInt32](fn_reg_res, enc, rp)
              if st_r1 == 0_u32
                sess.reg_res_1 = ffi.u64_to_ptr(ffi.read_u64(rp, 32_u64))
                sess.reg_fmt_1 = NV_ENC_BUFFER_FORMAT_ARGB
                reg1_ok = !ffi.null?(sess.reg_res_1)
              end
            end
          end
          if reg0_ok && reg1_ok
            sess.cuda_dma_ready = true
          end
        else
          trusted(reason: "free partially allocated CUDA pitch surfaces") do
            if dp0[0] != 0_u64 then _ = Ffi.call[Int32](fn_cu_mem_free, dp0[0]) end
            if dp1[0] != 0_u64 then _ = Ffi.call[Int32](fn_cu_mem_free, dp1[0]) end
          end
        end
      end
    end

    mut popped_ok: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    trusted(reason: "pop CUDA ctx after successful NVENC open") do
      _ = Ffi.call[Int32](fn_cu_pop, popped_ok.as_mut_ptr)
    end

    Ok(take sess)
  end

  # Keeps CUDA primary context pushed on the calling (TX) thread for 0 per-frame push/pop overhead.
  pub def bind_thread_ctx! -> Bool
    return true if @ctx_bound
    return false if ffi.null?(@cu_ctx) || ffi.null?(@fn_cu_ctx_push)
    rc = trusted(reason: "bind CUDA primary ctx once for TX thread lifetime") do
      Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
    end
    if rc == 0_i32
      @ctx_bound = true
      true
    else
      false
    end
  end

  pub def unbind_thread_ctx!
    if @ctx_bound
      @ctx_bound = false
      if !ffi.null?(@fn_cu_ctx_pop)
        mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        trusted(reason: "unbind CUDA primary ctx on TX thread exit") do
          _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
        end
      end
    end
  end

  # Registers a read-only HFB0 `MAP_SHARED` region for pinned GPU DMA via `cuMemHostRegister`.
  # Safe fallback: returns `false` without error if driver/kernel declines pinning (unpinned DMA still works).
  pub def register_host_region!(ptr: RawPtr, byte_len: UInt64) -> Bool
    return false if ffi.null?(ptr) || byte_len < 4096_u64 || ffi.null?(@cu_ctx) || ffi.null?(@fn_cu_host_register)
    if @pinned_host_ptr == ptr && @pinned_host_len == byte_len
      return true
    end
    self.unregister_host_region!
    need_push = !@ctx_bound
    if need_push
      _ = trusted(reason: "push CUDA ctx for cuMemHostRegister") do
        Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
      end
    end
    mut rc = trusted(reason: "cuMemHostRegister_v2(READ_ONLY|PORTABLE) on HFB0 MAP_SHARED") do
      Ffi.call[Int32](@fn_cu_host_register, ptr, byte_len, CU_MEMHOSTREGISTER_READ_ONLY | CU_MEMHOSTREGISTER_PORTABLE)
    end
    if rc != 0_i32
      rc = trusted(reason: "cuMemHostRegister_v2(READ_ONLY) fallback") do
        Ffi.call[Int32](@fn_cu_host_register, ptr, byte_len, CU_MEMHOSTREGISTER_READ_ONLY)
      end
    end
    if rc != 0_i32
      rc = trusted(reason: "cuMemHostRegister_v2(0) fallback") do
        Ffi.call[Int32](@fn_cu_host_register, ptr, byte_len, 0_u32)
      end
    end
    if need_push
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "pop CUDA ctx after cuMemHostRegister") do
        _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
      end
    end
    if rc == 0_i32
      @pinned_host_ptr = ptr
      @pinned_host_len = byte_len
      true
    else
      false
    end
  end

  pub def unregister_host_region!
    return if ffi.null?(@pinned_host_ptr)
    p = @pinned_host_ptr
    @pinned_host_ptr = Ffi.null
    @pinned_host_len = 0_u64
    return if ffi.null?(@fn_cu_host_unregister) || ffi.null?(@cu_ctx)
    need_push = !@ctx_bound
    trusted(reason: "cuMemHostUnregister pinned HFB0 region before munmap/close") do
      if need_push && !ffi.null?(@fn_cu_ctx_push)
        _ = Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
      end
      _ = Ffi.call[Int32](@fn_cu_host_unregister, p)
      if need_push && !ffi.null?(@fn_cu_ctx_pop)
        mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
      end
    end
  end

  pub def reconfigure_bitrate!(bitrate_kbps: UInt64, force_idr: Bool) -> Result[Unit, String]
    return Err("NVENC session closed") if ffi.null?(@encoder) || ffi.null?(@fn_reconfigure)
    eff = nvenc_clamp_bitrate_kbps(bitrate_kbps)
    return Ok(Unit) if eff == @bitrate_kbps && !force_idr

    avg_bps = (eff * 1_000_u64).to_u32
    max_bps = (eff * 1_500_u64).to_u32
    vbv_bits = nvenc_vbv_bits(eff, @fps).to_u32

    mut reconfig = zero_buf(1824_u64)
    trusted(reason: "update enc_cfg VBR rates and build 1824B NV_ENC_RECONFIGURE_PARAMS") do
      c = @enc_cfg.as_mut_ptr
      ffi.write_u32!(c, 60_u64, avg_bps)
      ffi.write_u32!(c, 64_u64, max_bps)
      ffi.write_u32!(c, 68_u64, vbv_bits)
      ffi.write_u32!(c, 72_u64, vbv_bits)
      # Refresh encodeConfig pointer in init_params before copying into reconfig
      ffi.write_u64!(@init_params.as_mut_ptr, 88_u64, ffi.ptr_to_u64(@enc_cfg.as_ptr))
      r = reconfig.as_mut_ptr
      ffi.write_u32!(r, 0_u64, VER_RECONFIG)
      ffi.memmove!(ffi.ptr_add(r, 8_u64), @init_params.as_ptr, 1808_u64)
      if force_idr
        ffi.write_u32!(r, 1816_u64, 1_u32 << 1_u32) # forceIDR
      end
    end

    need_push = !@ctx_bound
    mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    st = trusted(reason: "call nvEncReconfigureEncoder under CUDA ctx") do
      if need_push
        _ = Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
      end
      res = Ffi.call[UInt32](@fn_reconfigure, @encoder, reconfig.as_mut_ptr)
      if need_push
        _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
      end
      res
    end
    if st == 0_u32
      @bitrate_kbps = eff
      Ok(Unit)
    else
      Err("nvEncReconfigureEncoder failed: status=#{st}")
    end
  end

  # Ensures CUDA device ring slot `slot` (`0` or `1`) is registered with NVENC using `want_fmt`
  # (`NV_ENC_BUFFER_FORMAT_ARGB` for BGRA or `NV_ENC_BUFFER_FORMAT_ABGR` for RGBA — 0 CPU swizzle!).
  # Caller MUST already have CUDA ctx active.
  def ensure_cuda_slot_format!(slot: UInt8, want_fmt: UInt32) -> RawPtr
    cur_reg = if slot == 0_u8 then @reg_res_0 else @reg_res_1 end
    cur_fmt = if slot == 0_u8 then @reg_fmt_0 else @reg_fmt_1 end
    return cur_reg if cur_fmt == want_fmt && !ffi.null?(cur_reg)

    dev_ptr = if slot == 0_u8 then @dev_ptr_0 else @dev_ptr_1 end
    return Ffi.null if dev_ptr == 0_u64 || ffi.null?(@fn_register_res)

    if !ffi.null?(cur_reg) && !ffi.null?(@fn_unregister_res)
      _ = trusted(reason: "unregister CUDA ring slot before format switch") do
        Ffi.call[UInt32](@fn_unregister_res, @encoder, cur_reg)
      end
      if slot == 0_u8 then @reg_res_0 = Ffi.null; @reg_fmt_0 = 0_u32 else @reg_res_1 = Ffi.null; @reg_fmt_1 = 0_u32 end
    end

    if @reg_res_buf.size < 1600_u64
      @reg_res_buf = zero_buf(1600_u64)
    end
    mut new_reg: RawPtr = Ffi.null
    trusted(reason: "nvEncRegisterResource CUDA ring slot with native ARGB/ABGR format") do
      rp = @reg_res_buf.as_mut_ptr
      _ = nvenc_dl.c_memset(rp, 0_i32, 1600_u64)
      ffi.write_u32!(rp, 0_u64, VER_REGISTER_RES)
      ffi.write_u32!(rp, 4_u64, NV_ENC_INPUT_RESOURCE_CUDADEVICEPTR)
      ffi.write_u32!(rp, 8_u64, @width.to_u32)
      ffi.write_u32!(rp, 12_u64, @height.to_u32)
      ffi.write_u32!(rp, 16_u64, @dev_pitch.to_u32)
      ffi.write_u64!(rp, 24_u64, dev_ptr)
      ffi.write_u32!(rp, 40_u64, want_fmt)
      ffi.write_u32!(rp, 44_u64, NV_ENC_INPUT_IMAGE)
      st = Ffi.call[UInt32](@fn_register_res, @encoder, rp)
      if st == 0_u32
        new_reg = ffi.u64_to_ptr(ffi.read_u64(rp, 32_u64))
      end
    end
    if !ffi.null?(new_reg)
      if slot == 0_u8
        @reg_res_0 = new_reg
        @reg_fmt_0 = want_fmt
      else
        @reg_res_1 = new_reg
        @reg_fmt_1 = want_fmt
      end
    end
    new_reg
  end

  # Shared zero-copy registered-resource encode: `nvEncMapInputResource` -> `nvEncEncodePicture`
  # -> `nvEncUnmapInputResource` -> `nvEncLockBitstream` (caller unlocks via `unlock_bitstream!`).
  # Caller MUST already have CUDA ctx active; on `Err`, this helper does NOT pop CUDA ctx.
  def encode_registered_res_locked!(
    reg_res: RawPtr,
    in_pitch: UInt32,
    fallback_fmt: UInt32,
    bs_buf: RawPtr,
    slot: UInt8,
    force_idr: Bool,
    timestamp_us: UInt64,
    t0: Int64
  ) -> Result[LockedNvencBitstream, String]
    if @map_res_buf.size < 1544_u64
      @map_res_buf = zero_buf(1544_u64)
    end
    trusted(reason: "zero and populate NV_ENC_MAP_INPUT_RESOURCE") do
      mp = @map_res_buf.as_mut_ptr
      _ = nvenc_dl.c_memset(mp, 0_i32, 1544_u64)
      ffi.write_u32!(mp, 0_u64, VER_MAP_INPUT)
      ffi.write_u64!(mp, 16_u64, ffi.ptr_to_u64(reg_res))
    end
    st_map = trusted(reason: "indirect call nvEncMapInputResource") do
      Ffi.call[UInt32](@fn_map_input_res, @encoder, @map_res_buf.as_mut_ptr)
    end
    return Err("nvEncMapInputResource failed: status=#{st_map}") if st_map != 0_u32

    mapped_res = trusted(reason: "read mappedResource") do
      ffi.u64_to_ptr(ffi.read_u64(@map_res_buf.as_ptr, 24_u64))
    end
    mapped_fmt_raw = trusted(reason: "read mappedBufferFmt") do
      ffi.read_u32(@map_res_buf.as_ptr, 32_u64)
    end
    mapped_fmt = if mapped_fmt_raw != 0_u32 then mapped_fmt_raw else fallback_fmt end

    fidx = @frame_idx
    @frame_idx = @frame_idx + 1_u32
    pic_flags = if force_idr then NV_ENC_PIC_FLAG_FORCEIDR_SPSPPS else 0_u32 end
    if @pic_buf.size < 3360_u64
      @pic_buf = zero_buf(3360_u64)
    end
    trusted(reason: "populate NV_ENC_PIC_PARAMS for mapped GPU resource") do
      p = @pic_buf.as_mut_ptr
      _ = nvenc_dl.c_memset(p, 0_i32, 3360_u64)
      ffi.write_u32!(p, 0_u64, VER_PIC_PARAMS)
      ffi.write_u32!(p, 4_u64, @width.to_u32)
      ffi.write_u32!(p, 8_u64, @height.to_u32)
      ffi.write_u32!(p, 12_u64, in_pitch)
      ffi.write_u32!(p, 16_u64, pic_flags)
      ffi.write_u32!(p, 20_u64, fidx)
      ffi.write_u64!(p, 24_u64, timestamp_us)
      ffi.write_u64!(p, 40_u64, ffi.ptr_to_u64(mapped_res))
      ffi.write_u64!(p, 48_u64, ffi.ptr_to_u64(bs_buf))
      ffi.write_u32!(p, 64_u64, mapped_fmt)
      ffi.write_u32!(p, 68_u64, 1_u32) # NV_ENC_PIC_STRUCT_FRAME
    end
    st_enc = trusted(reason: "indirect call nvEncEncodePicture on mapped GPU surface") do
      Ffi.call[UInt32](@fn_encode_pic, @encoder, @pic_buf.as_mut_ptr)
    end
    _ = trusted(reason: "always unmap NVENC input resource after encode") do
      Ffi.call[UInt32](@fn_unmap_input_res, @encoder, mapped_res)
    end
    return Err("nvEncEncodePicture failed: status=#{st_enc}") if st_enc != 0_u32

    if @lock_bs_buf.size < 1552_u64
      @lock_bs_buf = zero_buf(1552_u64)
    end
    trusted(reason: "zero and populate NV_ENC_LOCK_BITSTREAM for zero-copy writev") do
      p = @lock_bs_buf.as_mut_ptr
      _ = nvenc_dl.c_memset(p, 0_i32, 1552_u64)
      ffi.write_u32!(p, 0_u64, VER_LOCK_BS)
      ffi.write_u64!(p, 8_u64, ffi.ptr_to_u64(bs_buf))
    end
    st_lbs = trusted(reason: "indirect call nvEncLockBitstream") do
      Ffi.call[UInt32](@fn_lock_bs, @encoder, @lock_bs_buf.as_mut_ptr)
    end
    return Err("nvEncLockBitstream failed: status=#{st_lbs}") if st_lbs != 0_u32

    bs_len = trusted(reason: "read bitstreamSizeInBytes") do ffi.read_u32(@lock_bs_buf.as_ptr, 36_u64).to_u64 end
    bs_ptr = trusted(reason: "read bitstreamBufferPtr") do ffi.u64_to_ptr(ffi.read_u64(@lock_bs_buf.as_ptr, 56_u64)) end
    pic_type = trusted(reason: "read encoded pictureType") do ffi.read_u32(@lock_bs_buf.as_ptr, 64_u64) end

    max_cap = nvenc_bitstream_buf_cap(@width, @height)
    if bs_len == 0_u64 || bs_len > max_cap || ffi.null?(bs_ptr)
      _ = trusted(reason: "unlock invalid/empty bitstream buffer") do
        Ffi.call[UInt32](@fn_unlock_bs, @encoder, bs_buf)
      end
      return Err("NVENC returned empty or oversized bitstream")
    end

    @locked_bs_slot = slot.to_i8
    @slot_idx = nvenc_ring_next_slot(slot)
    t1 = time.monotonic_ns
    elapsed_us = if t1 > t0 then ((t1 - t0) / 1000).to_u32 else 1_u32 end
    is_kf = force_idr || pic_type == NV_ENC_PIC_TYPE_I || pic_type == NV_ENC_PIC_TYPE_IDR
    Ok(LockedNvencBitstream.new(
      bs_ptr: bs_ptr,
      bs_len: bs_len,
      encode_us: elapsed_us,
      is_keyframe: is_kf,
      slot: slot
    ))
  end

  # Zero-CPU-copy + Zero-Bitstream-Copy NVENC encode:
  #   - Fast path (`cuda_dma_ready`): `cuMemcpy2DAsync` from pinned `HFB0` -> CUDA device surface
  #     with native `ARGB` (BGRA) or `ABGR` (RGBA, 0 CPU swizzle!) -> `nvEncMapInputResource`
  #     -> `nvEncEncodePicture` -> `nvEncLockBitstream` returning `bs_ptr` directly for `writev`!
  #   - Fallback path: `nvEncLockInputBuffer` + bulk memmove/SIMD PSHUFB -> `nvEncEncodePicture`
  #     -> `nvEncLockBitstream` returning `bs_ptr` directly for `writev`.
  # Caller MUST call `unlock_bitstream!(locked.slot)` right after `writev` completes.
  pub def encode_raw_ptr_lock_bs!(
    src_ptr: RawPtr,
    src_stride: UInt32,
    src_byte_len: UInt64,
    is_rgba: Bool,
    force_idr: Bool,
    timestamp_us: UInt64
  ) -> Result[LockedNvencBitstream, String]
    return Err("NVENC session closed") if ffi.null?(@encoder) || ffi.null?(@bs_buf)
    return Err("null source pixel pointer") if ffi.null?(src_ptr)
    if !nvenc_frame_buffer_ok?(@width, @height, src_stride, src_byte_len)
      return Err("source pixel buffer smaller than stride*height")
    end
    if @locked_bs_slot >= 0_i8
      self.unlock_bitstream!(@locked_bs_slot.to_u8)
    end

    t0 = time.monotonic_ns
    need_push = !@ctx_bound
    if need_push
      _ = trusted(reason: "push CUDA ctx for NVENC frame encode") do
        Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
      end
    end

    slot = if !ffi.null?(@bs_buf_1) then (@slot_idx & 1_u8) else 0_u8 end
    bs_buf = if slot == 1_u8 && !ffi.null?(@bs_buf_1) then @bs_buf_1 else @bs_buf end

    # Fast Path: Zero-CPU-copy CUDA 2D async DMA (`HFB0` -> `CUdeviceptr`) + native ARGB/ABGR
    if @cuda_dma_ready && !ffi.null?(@cu_stream)
      want_fmt = if is_rgba then NV_ENC_BUFFER_FORMAT_ABGR else NV_ENC_BUFFER_FORMAT_ARGB end
      reg_res = self.ensure_cuda_slot_format!(slot, want_fmt)
      if !ffi.null?(reg_res)
        dev_ptr = if slot == 0_u8 then @dev_ptr_0 else @dev_ptr_1 end
        row_bytes = @width.to_u64 * 4_u64
        if @copy2d_buf.size < 128_u64
          @copy2d_buf = zero_buf(128_u64)
        end
        rc_dma = trusted(reason: "cuMemcpy2DAsync_v2 host HFB0 -> CUDA device pitch surface") do
          cp = @copy2d_buf.as_mut_ptr
          _ = nvenc_dl.c_memset(cp, 0_i32, 128_u64)
          ffi.write_u32!(cp, 16_u64, CU_MEMORYTYPE_HOST)
          ffi.write_u64!(cp, 24_u64, ffi.ptr_to_u64(src_ptr))
          ffi.write_u64!(cp, 48_u64, src_stride.to_u64)
          ffi.write_u32!(cp, 72_u64, CU_MEMORYTYPE_DEVICE)
          ffi.write_u64!(cp, 88_u64, dev_ptr)
          ffi.write_u64!(cp, 104_u64, @dev_pitch)
          ffi.write_u64!(cp, 112_u64, row_bytes)
          ffi.write_u64!(cp, 120_u64, @height.to_u64)
          Ffi.call[Int32](@fn_cu_memcpy_2d_async, cp, @cu_stream)
        end
        if rc_dma == 0_i32
          match self.encode_registered_res_locked!(
            reg_res, @dev_pitch.to_u32, want_fmt, bs_buf, slot, force_idr, timestamp_us, t0
          )
          when Ok(locked)
            # Keep CUDA ctx pushed until `unlock_bitstream!` when `!@ctx_bound`
            return Ok(locked)
          when Err(e)
            if need_push
              mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
              trusted(reason: "pop CUDA ctx after DMA encode error") do _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr) end
            end
            return Err(e)
          end
        end
      end
    end

    # Fallback Path: NVENC locked input buffer (only used if CUDA DMA or ABGR registration unavailable)
    if ffi.null?(@input_buf)
      if need_push
        mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        trusted(reason: "pop CUDA ctx on missing fallback input_buf") do _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr) end
      end
      return Err("NVENC fallback input buffer unavailable")
    end

    if @lock_in_buf.size < 1544_u64
      @lock_in_buf = zero_buf(1544_u64)
    end
    trusted(reason: "zero and populate pre-allocated NV_ENC_LOCK_INPUT_BUFFER") do
      p = @lock_in_buf.as_mut_ptr
      _ = nvenc_dl.c_memset(p, 0_i32, 1544_u64)
      ffi.write_u32!(p, 0_u64, VER_LOCK_IN)
      ffi.write_u64!(p, 8_u64, ffi.ptr_to_u64(@input_buf))
    end
    st_li = trusted(reason: "indirect call nvEncLockInputBuffer") do
      Ffi.call[UInt32](@fn_lock_input, @encoder, @lock_in_buf.as_mut_ptr)
    end
    if st_li != 0_u32
      if need_push
        mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        trusted(reason: "pop CUDA ctx after lock_input error") do _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr) end
      end
      return Err("nvEncLockInputBuffer failed: status=#{st_li}")
    end

    dst_ptr = trusted(reason: "read locked NVENC bufferDataPtr") do
      ffi.u64_to_ptr(ffi.read_u64(@lock_in_buf.as_ptr, 16_u64))
    end
    dst_pitch = trusted(reason: "read locked NVENC pitch") do
      ffi.read_u32(@lock_in_buf.as_ptr, 24_u64)
    end

    row_bytes = @width.to_u64 * 4_u64
    if ffi.null?(dst_ptr) || dst_pitch.to_u64 < row_bytes
      trusted(reason: "unlock input buffer on invalid pitch") do
        _ = Ffi.call[UInt32](@fn_unlock_input, @encoder, @input_buf)
        if need_push
          mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
          _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
        end
      end
      return Err("NVENC locked input pitch smaller than width*4")
    end

    h_u64 = @height.to_u64
    s_stride = src_stride.to_u64
    d_pitch = dst_pitch.to_u64
    if !is_rgba
      if s_stride == d_pitch
        trusted(reason: "single bulk BGRA copy verified by nvenc_frame_buffer_ok? and s_stride == d_pitch") do
          ffi.memmove!(dst_ptr, src_ptr, d_pitch * h_u64)
        end
      else
        for y in 0_u64...h_u64
          trusted(reason: "copy verified BGRA row into NVENC locked pitch buffer") do
            ffi.memmove!(
              ffi.ptr_add(dst_ptr, y * d_pitch),
              ffi.ptr_add(src_ptr, y * s_stride),
              row_bytes
            )
          end
        end
      end
    else
      rb_mask = u8x16.from_array([
        2_u8, 1_u8, 0_u8, 3_u8,
        6_u8, 5_u8, 4_u8, 7_u8,
        10_u8, 9_u8, 8_u8, 11_u8,
        14_u8, 13_u8, 12_u8, 15_u8
      ])
      for y in 0_u64...h_u64
        trusted(reason: "SIMD u8x16 PSHUFB RGBA->BGRA swizzle directly into NVENC surface") do
          src_row = ffi.ptr_add(src_ptr, y * s_stride)
          dst_row = ffi.ptr_add(dst_ptr, y * d_pitch)
          mut bx: UInt64 = 0_u64
          while bx + 16_u64 <= row_bytes
            v = u8x16.load(src_row, bx.to_i64)
            v.shuffle(rb_mask).store!(dst_row, bx.to_i64)
            bx += 16_u64
          end
          while bx + 4_u64 <= row_bytes
            px = ffi.read_u32(src_row, bx)
            bgra = (px & 0xFF00_FF00_u32) | ((px & 0x00FF_0000_u32) >> 16_u32) | ((px & 0x0000_00FF_u32) << 16_u32)
            ffi.write_u32!(dst_row, bx, bgra)
            bx += 4_u64
          end
        end
      end
    end

    st_ui = trusted(reason: "indirect call nvEncUnlockInputBuffer") do
      Ffi.call[UInt32](@fn_unlock_input, @encoder, @input_buf)
    end
    if st_ui != 0_u32
      if need_push
        mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        trusted(reason: "pop CUDA ctx after unlock_input error") do _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr) end
      end
      return Err("nvEncUnlockInputBuffer failed: status=#{st_ui}")
    end

    fidx = @frame_idx
    @frame_idx = @frame_idx + 1_u32
    pic_flags = if force_idr then NV_ENC_PIC_FLAG_FORCEIDR_SPSPPS else 0_u32 end
    if @pic_buf.size < 3360_u64
      @pic_buf = zero_buf(3360_u64)
    end
    trusted(reason: "zero and populate pre-allocated 3360B NV_ENC_PIC_PARAMS") do
      p = @pic_buf.as_mut_ptr
      _ = nvenc_dl.c_memset(p, 0_i32, 3360_u64)
      ffi.write_u32!(p, 0_u64, VER_PIC_PARAMS)
      ffi.write_u32!(p, 4_u64, @width.to_u32)
      ffi.write_u32!(p, 8_u64, @height.to_u32)
      ffi.write_u32!(p, 12_u64, dst_pitch)
      ffi.write_u32!(p, 16_u64, pic_flags)
      ffi.write_u32!(p, 20_u64, fidx)
      ffi.write_u64!(p, 24_u64, timestamp_us)
      ffi.write_u64!(p, 40_u64, ffi.ptr_to_u64(@input_buf))
      ffi.write_u64!(p, 48_u64, ffi.ptr_to_u64(bs_buf))
      ffi.write_u32!(p, 64_u64, NV_ENC_BUFFER_FORMAT_ARGB)
      ffi.write_u32!(p, 68_u64, 1_u32) # NV_ENC_PIC_STRUCT_FRAME
    end
    st_enc = trusted(reason: "indirect call nvEncEncodePicture") do
      Ffi.call[UInt32](@fn_encode_pic, @encoder, @pic_buf.as_mut_ptr)
    end
    if st_enc != 0_u32
      if need_push
        mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        trusted(reason: "pop CUDA ctx after nvEncEncodePicture error") do _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr) end
      end
      return Err("nvEncEncodePicture failed: status=#{st_enc}")
    end

    if @lock_bs_buf.size < 1552_u64
      @lock_bs_buf = zero_buf(1552_u64)
    end
    trusted(reason: "zero and populate pre-allocated 1552B NV_ENC_LOCK_BITSTREAM") do
      p = @lock_bs_buf.as_mut_ptr
      _ = nvenc_dl.c_memset(p, 0_i32, 1552_u64)
      ffi.write_u32!(p, 0_u64, VER_LOCK_BS)
      ffi.write_u64!(p, 8_u64, ffi.ptr_to_u64(bs_buf))
    end
    st_lbs = trusted(reason: "indirect call nvEncLockBitstream") do
      Ffi.call[UInt32](@fn_lock_bs, @encoder, @lock_bs_buf.as_mut_ptr)
    end
    if st_lbs != 0_u32
      if need_push
        mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        trusted(reason: "pop CUDA ctx after nvEncLockBitstream error") do _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr) end
      end
      return Err("nvEncLockBitstream failed: status=#{st_lbs}")
    end

    bs_len = trusted(reason: "read bitstreamSizeInBytes") do ffi.read_u32(@lock_bs_buf.as_ptr, 36_u64).to_u64 end
    bs_ptr = trusted(reason: "read bitstreamBufferPtr") do ffi.u64_to_ptr(ffi.read_u64(@lock_bs_buf.as_ptr, 56_u64)) end
    pic_type = trusted(reason: "read encoded pictureType") do ffi.read_u32(@lock_bs_buf.as_ptr, 64_u64) end

    max_cap = nvenc_bitstream_buf_cap(@width, @height)
    if bs_len == 0_u64 || bs_len > max_cap || ffi.null?(bs_ptr)
      trusted(reason: "unlock invalid bitstream buffer") do
        _ = Ffi.call[UInt32](@fn_unlock_bs, @encoder, bs_buf)
        if need_push
          mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
          _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
        end
      end
      return Err("NVENC returned empty or oversized bitstream")
    end

    @locked_bs_slot = slot.to_i8
    @slot_idx = nvenc_ring_next_slot(slot)
    t1 = time.monotonic_ns
    elapsed_us = if t1 > t0 then ((t1 - t0) / 1000).to_u32 else 1_u32 end
    is_kf = force_idr || pic_type == NV_ENC_PIC_TYPE_I || pic_type == NV_ENC_PIC_TYPE_IDR
    Ok(LockedNvencBitstream.new(
      bs_ptr: bs_ptr,
      bs_len: bs_len,
      encode_us: elapsed_us,
      is_keyframe: is_kf,
      slot: slot
    ))
  end

  # Unlocks a previously locked NVENC bitstream slot after zero-copy `writev` completes.
  pub def unlock_bitstream!(slot: UInt8)
    return if ffi.null?(@encoder) || ffi.null?(@fn_unlock_bs) || @locked_bs_slot < 0_i8
    bs_buf = if slot == 1_u8 && !ffi.null?(@bs_buf_1) then @bs_buf_1 else @bs_buf end
    @locked_bs_slot = -1_i8
    need_pop = !@ctx_bound
    trusted(reason: "unlock NVENC bitstream buffer after writev") do
      _ = Ffi.call[UInt32](@fn_unlock_bs, @encoder, bs_buf)
      if need_pop && !ffi.null?(@fn_cu_ctx_pop)
        mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
      end
    end
  end

  # Zero-copy raw-pointer NVENC encode returning an owned Annex-B byte array.
  pub def encode_raw_ptr!(
    src_ptr: RawPtr,
    src_stride: UInt32,
    src_byte_len: UInt64,
    is_rgba: Bool,
    force_idr: Bool,
    timestamp_us: UInt64
  ) -> Result[EncodedVideoOutput, String]
    locked = try self.encode_raw_ptr_lock_bs!(src_ptr, src_stride, src_byte_len, is_rgba, force_idr, timestamp_us)
    mut encoded = Array[UInt8].with_capacity(locked.bs_len)
    encoded.resize!(locked.bs_len)
    trusted(reason: "copy Annex-B bitstream from locked NVENC buffer") do
      ffi.memmove!(encoded.as_mut_ptr, locked.bs_ptr, locked.bs_len)
    end
    self.unlock_bitstream!(locked.slot)
    Ok(EncodedVideoOutput.new(
      data: encoded,
      is_keyframe: locked.is_keyframe,
      encode_us: locked.encode_us,
      used_nvenc: true
    ))
  end

  # Imports a Helios HPRS `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` swapchain image into
  # CUDA + registers it with NVENC for TRUE GPU-to-GPU zero-copy VRAM -> NVENC encoding.
  # Duplicates `dmabuf_fd` before calling `cuImportExternalMemory` so the caller retains FD ownership.
  pub def import_hprs_surface!(
    surface_id: UInt64,
    image_index: UInt32,
    dmabuf_fd: Int32,
    width: UInt32,
    height: UInt32,
    stride: UInt32,
    vk_format: Int32,
    offset: UInt64,
    allocation_size: UInt64
  ) -> Result[UInt32, String]
    return Err("NVENC session closed") if ffi.null?(@encoder) || ffi.null?(@cu_ctx)
    return Err("CUDA external memory APIs unavailable") if ffi.null?(@fn_cu_import_ext_mem) || ffi.null?(@fn_cu_destroy_ext_mem) || ffi.null?(@fn_register_res) || ffi.null?(@fn_map_input_res)
    return Err("invalid HPRS external memory fd or size") if dmabuf_fd < 0_i32 || allocation_size == 0_u64 || width < 64_u32 || height < 64_u32

    # Fast cache hit (swapchain ping-pong reuses registered NVENC resource at 0 us overhead)
    for i in 0...@hprs_slots.size.to_i64
      s = @hprs_slots[i]
      if s.surface_id == surface_id && s.image_index == image_index && s.width == width && s.height == height && !ffi.null?(s.reg_res)
        return Ok(i.to_u32)
      end
    end

    # Evict cached slots if full (>= 4 swapchain images)
    if @hprs_slots.size >= 4_u64
      self.release_hprs_surfaces!
    end

    dup_fd = trusted(reason: "dup HPRS opaque memory fd for cuImportExternalMemory ownership") do
      nvenc_dl.c_dup(dmabuf_fd)
    end
    return Err("dup(dmabuf_fd) failed") if dup_fd < 0_i32

    need_push = !@ctx_bound
    if need_push
      _ = trusted(reason: "push CUDA ctx for HPRS external memory import") do
        Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
      end
    end

    mut ext_mem_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    mut hdesc = zero_buf(104_u64)
    mut rc_imp = trusted(reason: "cuImportExternalMemory(OPAQUE_FD)") do
      p = hdesc.as_mut_ptr
      ffi.write_u32!(p, 0_u64, CU_EXT_MEM_HANDLE_OPAQUE_FD)
      ffi.write_u32!(p, 8_u64, dup_fd.to_u32)
      ffi.write_u64!(p, 24_u64, allocation_size)
      ffi.write_u32!(p, 32_u64, 0_u32)
      Ffi.call[Int32](@fn_cu_import_ext_mem, ext_mem_out.as_mut_ptr, p)
    end
    if rc_imp != 0_i32
      rc_imp = trusted(reason: "cuImportExternalMemory(OPAQUE_FD, DEDICATED) fallback") do
        p = hdesc.as_mut_ptr
        ffi.write_u32!(p, 32_u64, CUDA_EXT_MEM_DEDICATED)
        Ffi.call[Int32](@fn_cu_import_ext_mem, ext_mem_out.as_mut_ptr, p)
      end
    end
    if rc_imp != 0_i32 || ext_mem_out[0] == 0_u64
      trusted(reason: "close dup_fd on cuImportExternalMemory failure") do
        _ = nvenc_dl.c_close(dup_fd)
        if need_push
          mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
          _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
        end
      end
      return Err("cuImportExternalMemory failed: rc=#{rc_imp}")
    end
    ext_mem = trusted(reason: "cast CUexternalMemory") do ffi.u64_to_ptr(ext_mem_out[0]) end

    buf_fmt = nvenc_vk_format_to_buffer_format(vk_format)
    mut dev_ptr: UInt64 = 0_u64
    mut mip_arr: RawPtr = Ffi.null
    mut cu_arr: RawPtr = Ffi.null
    mut reg_res: RawPtr = Ffi.null
    mut is_array = false

    # Path A: Linear Vulkan image -> `cuExternalMemoryGetMappedBuffer` -> `NV_ENC_INPUT_RESOURCE_CUDADEVICEPTR`
    if stride >= width * 4_u32 && !ffi.null?(@fn_cu_ext_mem_get_buf) && offset < allocation_size
      map_sz = allocation_size - offset
      mut bdesc = zero_buf(96_u64)
      mut dp_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      rc_buf = trusted(reason: "cuExternalMemoryGetMappedBuffer for linear HPRS swapchain image") do
        bp = bdesc.as_mut_ptr
        ffi.write_u64!(bp, 0_u64, offset)
        ffi.write_u64!(bp, 8_u64, map_sz)
        ffi.write_u32!(bp, 16_u64, 0_u32)
        Ffi.call[Int32](@fn_cu_ext_mem_get_buf, dp_out.as_mut_ptr, ext_mem, bp)
      end
      if rc_buf == 0_i32 && dp_out[0] != 0_u64
        dev_ptr = dp_out[0]
        if @reg_res_buf.size < 1600_u64
          @reg_res_buf = zero_buf(1600_u64)
        end
        trusted(reason: "nvEncRegisterResource HPRS linear CUDADEVICEPTR") do
          rp = @reg_res_buf.as_mut_ptr
          _ = nvenc_dl.c_memset(rp, 0_i32, 1600_u64)
          ffi.write_u32!(rp, 0_u64, VER_REGISTER_RES)
          ffi.write_u32!(rp, 4_u64, NV_ENC_INPUT_RESOURCE_CUDADEVICEPTR)
          ffi.write_u32!(rp, 8_u64, width)
          ffi.write_u32!(rp, 12_u64, height)
          ffi.write_u32!(rp, 16_u64, stride)
          ffi.write_u64!(rp, 24_u64, dev_ptr)
          ffi.write_u32!(rp, 40_u64, buf_fmt)
          ffi.write_u32!(rp, 44_u64, NV_ENC_INPUT_IMAGE)
          st_r = Ffi.call[UInt32](@fn_register_res, @encoder, rp)
          if st_r == 0_u32
            reg_res = ffi.u64_to_ptr(ffi.read_u64(rp, 32_u64))
          end
        end
        if ffi.null?(reg_res) && !ffi.null?(@fn_cu_mem_free)
          _ = trusted(reason: "free mapped dev_ptr on register failure") do Ffi.call[Int32](@fn_cu_mem_free, dev_ptr) end
          dev_ptr = 0_u64
        end
      end
    end

    # Path B: Optimal-tiling Vulkan image -> `cuExternalMemoryGetMappedMipmappedArray` -> `CUDAARRAY`
    if ffi.null?(reg_res) && !ffi.null?(@fn_cu_ext_mem_get_mip) && !ffi.null?(@fn_cu_mip_get_level)
      mut mdesc = zero_buf(120_u64)
      mut mip_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      rc_mip = trusted(reason: "cuExternalMemoryGetMappedMipmappedArray for optimal-tiling HPRS image") do
        mp = mdesc.as_mut_ptr
        ffi.write_u64!(mp, 0_u64, offset)
        ffi.write_u64!(mp, 8_u64, width.to_u64)
        ffi.write_u64!(mp, 16_u64, height.to_u64)
        ffi.write_u64!(mp, 24_u64, 0_u64)
        ffi.write_u32!(mp, 32_u64, CU_AD_FORMAT_UNSIGNED_INT8)
        ffi.write_u32!(mp, 36_u64, 4_u32)
        ffi.write_u32!(mp, 40_u64, CUDA_ARRAY3D_COLOR_ATTACHMENT)
        ffi.write_u32!(mp, 48_u64, 1_u32)
        Ffi.call[Int32](@fn_cu_ext_mem_get_mip, mip_out.as_mut_ptr, ext_mem, mp)
      end
      if rc_mip == 0_i32 && mip_out[0] != 0_u64
        mip_arr = trusted(reason: "cast CUmipmappedArray") do ffi.u64_to_ptr(mip_out[0]) end
        mut arr_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        rc_lvl = trusted(reason: "cuMipmappedArrayGetLevel(0)") do
          Ffi.call[Int32](@fn_cu_mip_get_level, arr_out.as_mut_ptr, mip_arr, 0_u32)
        end
        if rc_lvl == 0_i32 && arr_out[0] != 0_u64
          cu_arr = trusted(reason: "cast CUarray") do ffi.u64_to_ptr(arr_out[0]) end
          if @reg_res_buf.size < 1600_u64
            @reg_res_buf = zero_buf(1600_u64)
          end
          trusted(reason: "nvEncRegisterResource HPRS CUDAARRAY") do
            rp = @reg_res_buf.as_mut_ptr
            _ = nvenc_dl.c_memset(rp, 0_i32, 1600_u64)
            ffi.write_u32!(rp, 0_u64, VER_REGISTER_RES)
            ffi.write_u32!(rp, 4_u64, NV_ENC_INPUT_RESOURCE_CUDAARRAY)
            ffi.write_u32!(rp, 8_u64, width)
            ffi.write_u32!(rp, 12_u64, height)
            ffi.write_u32!(rp, 16_u64, 0_u32)
            ffi.write_u64!(rp, 24_u64, arr_out[0])
            ffi.write_u32!(rp, 40_u64, buf_fmt)
            ffi.write_u32!(rp, 44_u64, NV_ENC_INPUT_IMAGE)
            st_r = Ffi.call[UInt32](@fn_register_res, @encoder, rp)
            if st_r == 0_u32
              reg_res = ffi.u64_to_ptr(ffi.read_u64(rp, 32_u64))
              is_array = true
            end
          end
        end
        if ffi.null?(reg_res) && !ffi.null?(@fn_cu_mip_destroy)
          _ = trusted(reason: "destroy unused mipmapped array on register failure") do
            Ffi.call[Int32](@fn_cu_mip_destroy, mip_arr)
          end
          mip_arr = Ffi.null
          cu_arr = Ffi.null
        end
      end
    end

    if need_push
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "pop CUDA ctx after HPRS external memory import") do
        _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
      end
    end

    if ffi.null?(reg_res)
      trusted(reason: "destroy CUDA external memory on mapping/register failure") do
        if need_push && !ffi.null?(@fn_cu_ctx_push)
          _ = Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
        end
        _ = Ffi.call[Int32](@fn_cu_destroy_ext_mem, ext_mem)
        if need_push && !ffi.null?(@fn_cu_ctx_pop)
          mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
          _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
        end
      end
      return Err("failed to map or register HPRS external memory surface")
    end

    idx = @hprs_slots.size.to_u32
    @hprs_slots.push!(HprsImportedSlot.new(
      surface_id: surface_id,
      image_index: image_index,
      width: width,
      height: height,
      stride: stride,
      vk_format: vk_format,
      ext_mem: ext_mem,
      dev_ptr: dev_ptr,
      mip_arr: mip_arr,
      cu_arr: cu_arr,
      reg_res: reg_res,
      buf_fmt: buf_fmt,
      is_array: is_array
    ))
    Ok(idx)
  end

  # True GPU-to-GPU zero-copy VRAM -> NVENC encode for a Helios HPRS swapchain image.
  pub def encode_hprs_surface_lock_bs!(
    surface_id: UInt64,
    image_index: UInt32,
    dmabuf_fd: Int32,
    width: UInt32,
    height: UInt32,
    stride: UInt32,
    vk_format: Int32,
    offset: UInt64,
    allocation_size: UInt64,
    force_idr: Bool,
    timestamp_us: UInt64
  ) -> Result[LockedNvencBitstream, String]
    return Err("NVENC session closed") if ffi.null?(@encoder) || ffi.null?(@bs_buf)
    if @locked_bs_slot >= 0_i8
      self.unlock_bitstream!(@locked_bs_slot.to_u8)
    end
    t0 = time.monotonic_ns
    slot_idx = try self.import_hprs_surface!(
      surface_id, image_index, dmabuf_fd, width, height, stride, vk_format, offset, allocation_size
    )
    entry = @hprs_slots[slot_idx.to_i64]

    need_push = !@ctx_bound
    if need_push
      _ = trusted(reason: "push CUDA ctx for zero-copy HPRS VRAM encode") do
        Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
      end
    end

    bs_slot = if !ffi.null?(@bs_buf_1) then (@slot_idx & 1_u8) else 0_u8 end
    bs_buf = if bs_slot == 1_u8 && !ffi.null?(@bs_buf_1) then @bs_buf_1 else @bs_buf end
    pitch = if entry.is_array then 0_u32 else entry.stride end

    match self.encode_registered_res_locked!(
      entry.reg_res, pitch, entry.buf_fmt, bs_buf, bs_slot, force_idr, timestamp_us, t0
    )
    when Ok(locked)
      Ok(locked)
    when Err(e)
      if need_push
        mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        trusted(reason: "pop CUDA ctx after HPRS encode failure") do _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr) end
      end
      Err(e)
    end
  end

  pub def release_hprs_surfaces!
    return if @hprs_slots.size == 0_u64
    need_push = !@ctx_bound && !ffi.null?(@cu_ctx) && !ffi.null?(@fn_cu_ctx_push)
    trusted(reason: "unregister and free all cached HPRS external memory surfaces") do
      if need_push
        _ = Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
      end
      for i in 0...@hprs_slots.size.to_i64
        s = @hprs_slots[i]
        if !ffi.null?(s.reg_res) && !ffi.null?(@encoder) && !ffi.null?(@fn_unregister_res)
          _ = Ffi.call[UInt32](@fn_unregister_res, @encoder, s.reg_res)
        end
        if s.dev_ptr != 0_u64 && !ffi.null?(@fn_cu_mem_free)
          _ = Ffi.call[Int32](@fn_cu_mem_free, s.dev_ptr)
        end
        if !ffi.null?(s.mip_arr) && !ffi.null?(@fn_cu_mip_destroy)
          _ = Ffi.call[Int32](@fn_cu_mip_destroy, s.mip_arr)
        end
        if !ffi.null?(s.ext_mem) && !ffi.null?(@fn_cu_destroy_ext_mem)
          _ = Ffi.call[Int32](@fn_cu_destroy_ext_mem, s.ext_mem)
        end
      end
      if need_push && !ffi.null?(@fn_cu_ctx_pop)
        mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
        _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
      end
    end
    @hprs_slots.clear!
  end

  pub def encode_frame!(
    src_pixels: Bytes,
    src_stride: UInt32,
    is_rgba: Bool,
    force_idr: Bool,
    timestamp_us: UInt64
  ) -> Result[EncodedVideoOutput, String]
    self.encode_raw_ptr!(src_pixels.as_ptr, src_stride, src_pixels.size, is_rgba, force_idr, timestamp_us)
  end

  pub def close!
    if @locked_bs_slot >= 0_i8
      self.unlock_bitstream!(@locked_bs_slot.to_u8)
    end
    self.release_hprs_surfaces!
    self.unregister_host_region!
    if !ffi.null?(@encoder)
      enc = @encoder
      ib = @input_buf
      bb0 = @bs_buf
      bb1 = @bs_buf_1
      rr0 = @reg_res_0
      rr1 = @reg_res_1
      dp0 = @dev_ptr_0
      dp1 = @dev_ptr_1
      st_h = @cu_stream
      was_bound = @ctx_bound
      @encoder = Ffi.null
      @input_buf = Ffi.null
      @bs_buf = Ffi.null
      @bs_buf_1 = Ffi.null
      @reg_res_0 = Ffi.null
      @reg_res_1 = Ffi.null
      @reg_fmt_0 = 0_u32
      @reg_fmt_1 = 0_u32
      @dev_ptr_0 = 0_u64
      @dev_ptr_1 = 0_u64
      @dev_pitch = 0_u64
      @cu_stream = Ffi.null
      @cuda_dma_ready = false
      @ctx_bound = false
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "destroy NVENC buffers, CUDA ring surfaces, stream, and encoder under primary CUDA ctx") do
        if !was_bound && !ffi.null?(@fn_cu_ctx_push) && !ffi.null?(@cu_ctx)
          _ = Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
        end
        if !ffi.null?(st_h) && !ffi.null?(@fn_cu_stream_sync)
          _ = Ffi.call[Int32](@fn_cu_stream_sync, st_h)
        end
        if !ffi.null?(rr0) && !ffi.null?(@fn_unregister_res)
          _ = Ffi.call[UInt32](@fn_unregister_res, enc, rr0)
        end
        if !ffi.null?(rr1) && !ffi.null?(@fn_unregister_res)
          _ = Ffi.call[UInt32](@fn_unregister_res, enc, rr1)
        end
        if !ffi.null?(ib) && !ffi.null?(@fn_destroy_input)
          _ = Ffi.call[UInt32](@fn_destroy_input, enc, ib)
        end
        if !ffi.null?(bb0) && !ffi.null?(@fn_destroy_bs)
          _ = Ffi.call[UInt32](@fn_destroy_bs, enc, bb0)
        end
        if !ffi.null?(bb1) && !ffi.null?(@fn_destroy_bs)
          _ = Ffi.call[UInt32](@fn_destroy_bs, enc, bb1)
        end
        if !ffi.null?(@fn_destroy_enc)
          _ = Ffi.call[UInt32](@fn_destroy_enc, enc)
        end
        if dp0 != 0_u64 && !ffi.null?(@fn_cu_mem_free)
          _ = Ffi.call[Int32](@fn_cu_mem_free, dp0)
        end
        if dp1 != 0_u64 && !ffi.null?(@fn_cu_mem_free)
          _ = Ffi.call[Int32](@fn_cu_mem_free, dp1)
        end
        if !ffi.null?(st_h) && !ffi.null?(@fn_cu_stream_destroy)
          _ = Ffi.call[Int32](@fn_cu_stream_destroy, st_h)
        end
        if !ffi.null?(@fn_cu_ctx_pop) && !ffi.null?(@cu_ctx)
          _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
        end
      end
    elsif @ctx_bound
      self.unbind_thread_ctx!
    end
    if !ffi.null?(@cu_ctx)
      dev = @cu_dev
      @cu_ctx = Ffi.null
      @cu_dev = -1_i32
      if !ffi.null?(@fn_cu_primary_release) && dev >= 0_i32
        trusted(reason: "release CUDA primary context once") do
          _ = Ffi.call[Int32](@fn_cu_primary_release, dev)
        end
      end
    end
    if !ffi.null?(@nvenc_lib)
      nl = @nvenc_lib
      @nvenc_lib = Ffi.null
      trusted(reason: "dlclose libnvidia-encode.so.1 once") do _ = nvenc_dl.c_dlclose(nl) end
    end
    if !ffi.null?(@cuda_lib)
      cl = @cuda_lib
      @cuda_lib = Ffi.null
      trusted(reason: "dlclose libcuda.so.1 once") do _ = nvenc_dl.c_dlclose(cl) end
    end
  end
end

# ============================================================================
# Real Multi-Vendor VA-API / libx264 Subprocess Fallback (AMD VCN / Intel QSV / SW)
# ============================================================================

def write_all_pipe_fd(fd: Int32, ptr: RawPtr, len: UInt64) -> Bool
  return false if fd < 0_i32 || ffi.null?(ptr)
  mut sent: UInt64 = 0_u64
  while sent < len
    rem = len - sent
    n = trusted(reason: "write verified raw frame bytes into ffmpeg stdin pipe") do
      nvenc_dl.c_write(fd, ffi.ptr_add(ptr, sent), rem)
    end
    return false if n <= 0
    sent = sent + n.to_u64
  end
  true
end

def read_annexb_au_pipe(fd: Int32, max_cap: UInt64) -> Array[UInt8]
  mut out = Array[UInt8].new
  return out if fd < 0_i32
  mut chunk = Array[UInt8].with_capacity(65_536_u64)
  chunk.resize!(65_536_u64)
  mut first_wait: Int32 = 250_i32
  for _iter in 0...128
    match sys.poll_fd(fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, first_wait)
    when Ok(revents)
      break if (revents & sys.POLLERR) != 0_i32
      if (revents & sys.POLLIN) != 0_i32
        n = trusted(reason: "read Annex-B chunk from ffmpeg stdout pipe into pre-sized 64KiB buffer") do
          nvenc_dl.c_read(fd, chunk.as_mut_ptr, 65_536_u64)
        end
        break if n <= 0
        got = n.to_u64
        old_sz = out.size
        break if old_sz + got > max_cap
        out.resize!(old_sz + got)
        trusted(reason: "append ffmpeg Annex-B chunk via bulk memmove") do
          ffi.memmove!(ffi.ptr_add(out.as_mut_ptr, old_sz), chunk.as_ptr, got)
        end
        first_wait = 2_i32
      else
        break
      end
    when Err(_)
      break
    end
  end
  out
end

def probe_vaapi_render_node(gpu_index: UInt32) -> Option[String]
  gpus = hw.discover_host_gpus
  for i in 0_u64...gpus.size
    g = gpus[i.to_i64]
    if g.gpu_index == gpu_index && vram.vendor_supports_vaapi?(g.vendor_id)
      return Some(g.render_node.clone)
    end
  end
  None
end

struct FfmpegFallbackEncoder
  child: Option[process.Child]
  use_vaapi: Bool
  render_node: String
  width: UInt16
  height: UInt16
  fps: UInt16
  codec: frame.VideoCodec
  bitrate_kbps: UInt64
  frames_sent: UInt64
  pack_buf: Array[UInt8]
end

impl FfmpegFallbackEncoder
  def empty -> FfmpegFallbackEncoder
    FfmpegFallbackEncoder.new(
      child: None,
      use_vaapi: false,
      render_node: "",
      width: 0_u16,
      height: 0_u16,
      fps: 60_u16,
      codec: frame.VideoCodec::H264,
      bitrate_kbps: 8_000_u64,
      frames_sent: 0_u64,
      pack_buf: Array[UInt8].new
    )
  end

  def active? -> Bool = @child.some?

  def spawn_proc(
    use_vaapi: Bool,
    render_node: StrView,
    w: UInt16,
    h: UInt16,
    fps: UInt16,
    codec: frame.VideoCodec,
    kbps: UInt64
  ) -> Option[process.Child]
    return None if process.which("ffmpeg").none?
    max_k = (kbps * 3_u64) / 2_u64
    buf_k = kbps
    is_hevc = match codec
    when frame.VideoCodec::Hevc then true
    when _                      then false
    end
    mux = if is_hevc then "hevc" else "h264" end
    mut cmd = process.Command.new("ffmpeg")
    cmd.arg!("-hide_banner")
    cmd.arg!("-loglevel")
    cmd.arg!("error")
    if use_vaapi && render_node.byte_len > 0
      cmd.arg!("-vaapi_device")
      cmd.arg!(render_node)
    end
    cmd.arg!("-f")
    cmd.arg!("rawvideo")
    cmd.arg!("-pix_fmt")
    cmd.arg!("bgra")
    cmd.arg!("-s")
    cmd.arg!("#{w}x#{h}")
    cmd.arg!("-r")
    cmd.arg!("#{fps}")
    cmd.arg!("-i")
    cmd.arg!("pipe:0")
    if use_vaapi && render_node.byte_len > 0
      cmd.arg!("-vf")
      cmd.arg!("format=nv12,hwupload")
      cmd.arg!("-c:v")
      cmd.arg!(if is_hevc then "hevc_vaapi" else "h264_vaapi" end)
      cmd.arg!("-bf")
      cmd.arg!("0")
    else
      cmd.arg!("-vf")
      cmd.arg!("format=yuv420p")
      cmd.arg!("-c:v")
      cmd.arg!(if is_hevc then "libx265" else "libx264" end)
      cmd.arg!("-preset")
      cmd.arg!("ultrafast")
      cmd.arg!("-tune")
      cmd.arg!("zerolatency")
      cmd.arg!("-bf")
      cmd.arg!("0")
      if !is_hevc
        cmd.arg!("-x264-params")
        cmd.arg!("repeat-headers=1:annexb=1")
      end
    end
    cmd.arg!("-g")
    cmd.arg!("#{fps * 2_u16}")
    cmd.arg!("-b:v")
    cmd.arg!("#{kbps}k")
    cmd.arg!("-maxrate")
    cmd.arg!("#{max_k}k")
    cmd.arg!("-bufsize")
    cmd.arg!("#{buf_k}k")
    cmd.arg!("-flush_packets")
    cmd.arg!("1")
    cmd.arg!("-f")
    cmd.arg!(mux)
    cmd.arg!("pipe:1")
    cmd.pipe_stdio!(true, true, false)
    match cmd.spawn!
    when Ok(ch) then Some(take ch)
    when Err(_) then None
    end
  end

  def open(
    gpu_index: UInt32,
    w: UInt16,
    h: UInt16,
    fps: UInt16,
    codec: frame.VideoCodec,
    kbps: UInt64
  ) -> FfmpegFallbackEncoder
    # Only spawn live ffmpeg pipeline for real display resolutions (>= 256x256)
    if w < 256_u16 || h < 256_u16
      return FfmpegFallbackEncoder.empty
    end
    match codec
    when frame.VideoCodec::H264, frame.VideoCodec::Hevc
      ()
    when _
      return FfmpegFallbackEncoder.empty
    end
    match probe_vaapi_render_node(gpu_index)
    when Some(rnode)
      match FfmpegFallbackEncoder.spawn_proc(true, rnode, w, h, fps, codec, kbps)
      when Some(ch)
        return FfmpegFallbackEncoder.new(
          child: Some(take ch),
          use_vaapi: true,
          render_node: rnode,
          width: w,
          height: h,
          fps: fps,
          codec: codec,
          bitrate_kbps: kbps,
          frames_sent: 0_u64,
          pack_buf: Array[UInt8].new
        )
      when None
        ()
      end
    when None
      ()
    end
    match FfmpegFallbackEncoder.spawn_proc(false, "", w, h, fps, codec, kbps)
    when Some(ch)
      FfmpegFallbackEncoder.new(
        child: Some(take ch),
        use_vaapi: false,
        render_node: "",
        width: w,
        height: h,
        fps: fps,
        codec: codec,
        bitrate_kbps: kbps,
        frames_sent: 0_u64,
        pack_buf: Array[UInt8].new
      )
    when None
      FfmpegFallbackEncoder.empty
    end
  end

  def encode_raw_ptr!(
    src_ptr: RawPtr,
    stride: UInt32,
    src_byte_len: UInt64,
    is_rgba: Bool,
    force_idr: Bool
  ) -> Option[EncodedVideoOutput]
    return None if @child.none? || ffi.null?(src_ptr)
    return None if !nvenc_frame_buffer_ok?(@width, @height, stride, src_byte_len)
    if force_idr && @frames_sent > 0_u64
      self.close!
      @child = FfmpegFallbackEncoder.spawn_proc(@use_vaapi, @render_node, @width, @height, @fps, @codec, @bitrate_kbps)
      @frames_sent = 0_u64
      return None if @child.none?
    end

    t0 = time.monotonic_ns
    row_bytes = @width.to_u64 * 4_u64
    h_u64 = @height.to_u64
    total = row_bytes * h_u64
    s_stride = stride.to_u64

    mut send_ptr = src_ptr
    if is_rgba || s_stride != row_bytes
      if @pack_buf.size < total
        @pack_buf = Array[UInt8].with_capacity(total)
        @pack_buf.resize!(total)
      end
      rb_mask = u8x16.from_array([
        2_u8, 1_u8, 0_u8, 3_u8,
        6_u8, 5_u8, 4_u8, 7_u8,
        10_u8, 9_u8, 8_u8, 11_u8,
        14_u8, 13_u8, 12_u8, 15_u8
      ])
      for y in 0_u64...h_u64
        trusted(reason: "pack/swizzle verified frame row for ffmpeg VAAPI/x264 pipe") do
          sr = ffi.ptr_add(src_ptr, y * s_stride)
          dr = ffi.ptr_add(@pack_buf.as_mut_ptr, y * row_bytes)
          if !is_rgba
            ffi.memmove!(dr, sr, row_bytes)
          else
            mut bx: UInt64 = 0_u64
            while bx + 16_u64 <= row_bytes
              u8x16.load(sr, bx.to_i64).shuffle(rb_mask).store!(dr, bx.to_i64)
              bx += 16_u64
            end
            while bx + 4_u64 <= row_bytes
              px = ffi.read_u32(sr, bx)
              bgra = (px & 0xFF00_FF00_u32) | ((px & 0x00FF_0000_u32) >> 16_u32) | ((px & 0x0000_00FF_u32) << 16_u32)
              ffi.write_u32!(dr, bx, bgra)
              bx += 4_u64
            end
          end
        end
      end
      send_ptr = @pack_buf.as_ptr
    end

    mut in_fd: Int32 = -1_i32
    mut out_fd: Int32 = -1_i32
    match @child
    when Some(ch)
      in_fd = ch.stdin_fd
      out_fd = ch.stdout_fd
    when None
      return None
    end

    if !write_all_pipe_fd(in_fd, send_ptr, total)
      self.close!
      return None
    end
    @frames_sent += 1_u64

    max_cap = nvenc_bitstream_buf_cap(@width, @height)
    au = read_annexb_au_pipe(out_fd, max_cap)
    if au.size == 0_u64
      self.close!
      return None
    end

    t1 = time.monotonic_ns
    us = if t1 > t0 then ((t1 - t0) / 1000).to_u32 else 1_u32 end
    Some(EncodedVideoOutput.new(
      data: au,
      is_keyframe: force_idr || @frames_sent == 1_u64,
      encode_us: us,
      used_nvenc: false
    ))
  end

  def close!
    @child = None
    @frames_sent = 0_u64
  end
end

# ============================================================================
# Unified Multi-Vendor Live Video Encoder (Hardware NVENC -> VA-API/x264 -> Fallback)
# ============================================================================

pub struct LiveVideoEncoder
  nvenc: NvencSession
  ffmpeg: FfmpegFallbackEncoder
  gpu_index: UInt32
  codec: frame.VideoCodec
  width: UInt16
  height: UInt16
  fps: UInt16
  bitrate_kbps: UInt64
  using_nvenc: Bool
end

impl LiveVideoEncoder
  pub def create(
    gpu_index: UInt32,
    width: UInt16,
    height: UInt16,
    fps: UInt16,
    codec: frame.VideoCodec,
    bitrate_kbps: UInt64
  ) -> LiveVideoEncoder
    w = nvenc_align_dim(width, NVENC_MAX_WIDTH)
    h = nvenc_align_dim(height, NVENC_MAX_HEIGHT)
    eff_fps = if fps < 1_u16 then 60_u16 elsif fps > 240_u16 then 240_u16 else fps end
    eff_kbps = nvenc_clamp_bitrate_kbps(bitrate_kbps)
    match codec
    when frame.VideoCodec::H264, frame.VideoCodec::Hevc
      match NvencSession.open(gpu_index, w, h, eff_fps, codec, eff_kbps)
      when Ok(sess)
        LiveVideoEncoder.new(
          nvenc: take sess,
          ffmpeg: FfmpegFallbackEncoder.empty,
          gpu_index: gpu_index,
          codec: codec,
          width: w,
          height: h,
          fps: eff_fps,
          bitrate_kbps: eff_kbps,
          using_nvenc: true
        )
      when Err(_)
        ff = FfmpegFallbackEncoder.open(gpu_index, w, h, eff_fps, codec, eff_kbps)
        LiveVideoEncoder.new(
          nvenc: NvencSession.empty,
          ffmpeg: take ff,
          gpu_index: gpu_index,
          codec: codec,
          width: w,
          height: h,
          fps: eff_fps,
          bitrate_kbps: eff_kbps,
          using_nvenc: false
        )
      end
    when _
      LiveVideoEncoder.new(
        nvenc: NvencSession.empty,
        ffmpeg: FfmpegFallbackEncoder.empty,
        gpu_index: gpu_index,
        codec: codec,
        width: w,
        height: h,
        fps: eff_fps,
        bitrate_kbps: eff_kbps,
        using_nvenc: false
      )
    end
  end

  pub def using_nvenc? -> Bool = @using_nvenc
  pub def using_cuda_dma? -> Bool = @using_nvenc && @nvenc.cuda_dma_active?

  pub def bind_thread_ctx! -> Bool
    if @using_nvenc then @nvenc.bind_thread_ctx! else false end
  end

  pub def unbind_thread_ctx!
    if @using_nvenc then @nvenc.unbind_thread_ctx! end
  end

  pub def register_host_region!(ptr: RawPtr, byte_len: UInt64) -> Bool
    if @using_nvenc then @nvenc.register_host_region!(ptr, byte_len) else false end
  end

  pub def unregister_host_region!
    if @using_nvenc then @nvenc.unregister_host_region! end
  end

  pub def encode_raw_ptr_lock_bs!(
    src_ptr: RawPtr,
    stride: UInt32,
    src_byte_len: UInt64,
    is_rgba: Bool,
    force_idr: Bool,
    timestamp_us: UInt64
  ) -> Result[LockedNvencBitstream, String]
    return Err("NVENC not active") if !@using_nvenc
    @nvenc.encode_raw_ptr_lock_bs!(src_ptr, stride, src_byte_len, is_rgba, force_idr, timestamp_us)
  end

  pub def encode_hprs_lock_bs!(
    surface_id: UInt64,
    image_index: UInt32,
    dmabuf_fd: Int32,
    width: UInt32,
    height: UInt32,
    stride: UInt32,
    vk_format: Int32,
    offset: UInt64,
    allocation_size: UInt64,
    force_idr: Bool,
    timestamp_us: UInt64
  ) -> Result[LockedNvencBitstream, String]
    return Err("NVENC not active") if !@using_nvenc
    @nvenc.encode_hprs_surface_lock_bs!(
      surface_id, image_index, dmabuf_fd, width, height, stride, vk_format, offset, allocation_size, force_idr, timestamp_us
    )
  end

  pub def unlock_bitstream!(slot: UInt8)
    if @using_nvenc then @nvenc.unlock_bitstream!(slot) end
  end

  pub def set_bitrate!(bitrate_kbps: UInt64, force_idr: Bool) -> Bool
    eff = nvenc_clamp_bitrate_kbps(bitrate_kbps)
    @bitrate_kbps = eff
    if @using_nvenc
      @nvenc.reconfigure_bitrate!(eff, force_idr).ok?
    else
      @ffmpeg.bitrate_kbps = eff
      false
    end
  end

  pub def resize!(new_w: UInt16, new_h: UInt16)
    w = nvenc_align_dim(new_w, NVENC_MAX_WIDTH)
    h = nvenc_align_dim(new_h, NVENC_MAX_HEIGHT)
    return if w == @width && h == @height
    was_bound = @using_nvenc && @nvenc.thread_ctx_bound?
    prev_pin_ptr = @nvenc.pinned_host_ptr
    prev_pin_len = @nvenc.pinned_host_len
    @width = w
    @height = h
    @nvenc.close!
    @ffmpeg.close!
    @using_nvenc = false
    match @codec
    when frame.VideoCodec::H264, frame.VideoCodec::Hevc
      match NvencSession.open(@gpu_index, w, h, @fps, @codec, @bitrate_kbps)
      when Ok(sess)
        @nvenc = take sess
        @using_nvenc = true
        if was_bound
          _ = @nvenc.bind_thread_ctx!
        end
        if !ffi.null?(prev_pin_ptr) && prev_pin_len >= 4096_u64
          _ = @nvenc.register_host_region!(prev_pin_ptr, prev_pin_len)
        end
      when Err(_)
        @ffmpeg = FfmpegFallbackEncoder.open(@gpu_index, w, h, @fps, @codec, @bitrate_kbps)
      end
    when _
      ()
    end
  end

  # Zero-copy raw-pointer encode (direct HFB0 MAP_SHARED -> NVENC surface without 8.3MB heap alloc/copy).
  pub def encode_raw_ptr!(
    src_ptr: RawPtr,
    stride: UInt32,
    src_byte_len: UInt64,
    is_rgba: Bool,
    force_idr: Bool,
    timestamp_us: UInt64
  ) -> EncodedVideoOutput
    if @using_nvenc
      match @nvenc.encode_raw_ptr!(src_ptr, stride, src_byte_len, is_rgba, force_idr, timestamp_us)
      when Ok(out) then return out
      when Err(_)  then ()
      end
    end
    if @ffmpeg.active?
      match @ffmpeg.encode_raw_ptr!(src_ptr, stride, src_byte_len, is_rgba, force_idr)
      when Some(out) then return out
      when None      then ()
      end
    end
    t0 = time.monotonic_ns
    mut fallback_pixels = Array[UInt8].new
    row_bytes = @width.to_u64 * 4_u64
    h_u64 = @height.to_u64
    if !ffi.null?(src_ptr) && nvenc_frame_buffer_ok?(@width, @height, stride, src_byte_len)
      total = row_bytes * h_u64
      fallback_pixels = Array[UInt8].with_capacity(total)
      fallback_pixels.resize!(total)
      s_stride = stride.to_u64
      if s_stride == row_bytes
        trusted(reason: "fallback single-copy from verified raw frame pointer") do
          ffi.memmove!(fallback_pixels.as_mut_ptr, src_ptr, total)
        end
      else
        for y in 0_u64...h_u64
          trusted(reason: "fallback row copy from verified raw frame pointer") do
            ffi.memmove!(
              ffi.ptr_add(fallback_pixels.as_mut_ptr, y * row_bytes),
              ffi.ptr_add(src_ptr, y * s_stride),
              row_bytes
            )
          end
        end
      end
    end
    payload = hw.encode_frame_payload(@codec, @width, @height, force_idr, fallback_pixels.as_bytes)
    t1 = time.monotonic_ns
    us = if t1 > t0 then ((t1 - t0) / 1000).to_u32 else 1_u32 end
    EncodedVideoOutput.new(
      data: payload,
      is_keyframe: force_idr,
      encode_us: us,
      used_nvenc: false
    )
  end

  pub def encode_frame!(
    pixels: Bytes,
    stride: UInt32,
    is_rgba: Bool,
    force_idr: Bool,
    timestamp_us: UInt64
  ) -> EncodedVideoOutput
    if @using_nvenc
      match @nvenc.encode_frame!(pixels, stride, is_rgba, force_idr, timestamp_us)
      when Ok(out) then return out
      when Err(_)  then ()
      end
    end
    if @ffmpeg.active?
      match @ffmpeg.encode_raw_ptr!(pixels.as_ptr, stride, pixels.size, is_rgba, force_idr)
      when Some(out) then return out
      when None      then ()
      end
    end
    t0 = time.monotonic_ns
    payload = hw.encode_frame_payload(@codec, @width, @height, force_idr, pixels)
    t1 = time.monotonic_ns
    us = if t1 > t0 then ((t1 - t0) / 1000).to_u32 else 1_u32 end
    EncodedVideoOutput.new(
      data: payload,
      is_keyframe: force_idr,
      encode_us: us,
      used_nvenc: false
    )
  end

  pub def close!
    @nvenc.close!
    @ffmpeg.close!
    @using_nvenc = false
  end
end
