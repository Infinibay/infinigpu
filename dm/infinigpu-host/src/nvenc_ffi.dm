# InfiniGPU Host — 100% Pure-Demantoid Hardware NVENC 12.1 + Multi-Vendor Video Encoder
#
# ZERO custom C files! Uses POSIX `dlopen("libcuda.so.1")` + `dlopen("libnvidia-encode.so.1")`
# + `dlsym` + native Demantoid indirect C function-pointer calls (`Ffi.call[Ret](fp, args...)`)
# with ZERO compile-time NVIDIA library dependencies (multi-vendor safe on AMD/Intel/headless).
# Produces real hardware-encoded H.264 / HEVC Annex-B bitstreams on NVIDIA GPUs (RTX A5000+)
# with live `nvEncReconfigureEncoder` ABR bitrate updates and deterministic RawBgra / fallback.

module InfiniGpuHostNvencFfi

import std.os.ffi as ffi
import std.os.time as time
import infinigpu_proto.frame as frame
import hw_ffi as hw

extern_spec("nvenc_dl")
  def c_dlopen(filename: ffi.CStr, flags: Int32) -> RawPtr as "dlopen"
  def c_dlsym(handle: RawPtr, symbol: ffi.CStr) -> RawPtr as "dlsym"
  def c_dlclose(handle: RawPtr) -> Int32 as "dlclose"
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
const OFF_FN_DESTROY_ENCODER: UInt64    = 224_u64
const OFF_FN_OPEN_SESSION_EX: UInt64    = 240_u64
const OFF_FN_RECONFIGURE: UInt64        = 264_u64
const OFF_FN_GET_PRESET_CFG_EX: UInt64  = 320_u64

const NV_ENC_DEVICE_TYPE_CUDA: UInt32        = 1_u32
const NV_ENC_BUFFER_FORMAT_ARGB: UInt32      = 0x0100_0000_u32 # LE BGRA8888
const NV_ENC_TUNING_ULL: UInt32              = 3_u32
const NV_ENC_PARAMS_RC_VBR: UInt32           = 1_u32
const NV_ENC_PIC_FLAG_FORCEIDR_SPSPPS: UInt32 = 0x06_u32
const NV_ENC_PIC_TYPE_I: UInt32              = 2_u32
const NV_ENC_PIC_TYPE_IDR: UInt32            = 3_u32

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

pub struct NvencSession
  cuda_lib: RawPtr
  nvenc_lib: RawPtr
  cu_dev: Int32
  cu_ctx: RawPtr
  encoder: RawPtr
  input_buf: RawPtr
  bs_buf: RawPtr
  # Cached CUDA & NVENC function pointers
  fn_cu_ctx_push: RawPtr
  fn_cu_ctx_pop: RawPtr
  fn_cu_primary_release: RawPtr
  fn_reconfigure: RawPtr
  fn_lock_input: RawPtr
  fn_unlock_input: RawPtr
  fn_encode_pic: RawPtr
  fn_lock_bs: RawPtr
  fn_unlock_bs: RawPtr
  fn_destroy_input: RawPtr
  fn_destroy_bs: RawPtr
  fn_destroy_enc: RawPtr
  # Retained NVENC init/config structs for live `nvEncReconfigureEncoder`
  enc_cfg: Array[UInt8]
  init_params: Array[UInt8]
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
      encoder: Ffi.null,
      input_buf: Ffi.null,
      bs_buf: Ffi.null,
      fn_cu_ctx_push: Ffi.null,
      fn_cu_ctx_pop: Ffi.null,
      fn_cu_primary_release: Ffi.null,
      fn_reconfigure: Ffi.null,
      fn_lock_input: Ffi.null,
      fn_unlock_input: Ffi.null,
      fn_encode_pic: Ffi.null,
      fn_lock_bs: Ffi.null,
      fn_unlock_bs: Ffi.null,
      fn_destroy_input: Ffi.null,
      fn_destroy_bs: Ffi.null,
      fn_destroy_enc: Ffi.null,
      enc_cfg: Array[UInt8].new,
      init_params: Array[UInt8].new,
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

    fn_open_ex    = read_fn_ptr(fn_list, OFF_FN_OPEN_SESSION_EX)
    fn_get_preset = read_fn_ptr(fn_list, OFF_FN_GET_PRESET_CFG_EX)
    fn_init_enc   = read_fn_ptr(fn_list, OFF_FN_INIT_ENCODER)
    fn_reconfig   = read_fn_ptr(fn_list, OFF_FN_RECONFIGURE)
    fn_create_in  = read_fn_ptr(fn_list, OFF_FN_CREATE_INPUT_BUF)
    fn_destroy_in = read_fn_ptr(fn_list, OFF_FN_DESTROY_INPUT_BUF)
    fn_create_bs  = read_fn_ptr(fn_list, OFF_FN_CREATE_BS_BUF)
    fn_destroy_bs = read_fn_ptr(fn_list, OFF_FN_DESTROY_BS_BUF)
    fn_lock_in    = read_fn_ptr(fn_list, OFF_FN_LOCK_INPUT_BUF)
    fn_unlock_in  = read_fn_ptr(fn_list, OFF_FN_UNLOCK_INPUT_BUF)
    fn_encode_pic = read_fn_ptr(fn_list, OFF_FN_ENCODE_PICTURE)
    fn_lock_bs    = read_fn_ptr(fn_list, OFF_FN_LOCK_BITSTREAM)
    fn_unlock_bs  = read_fn_ptr(fn_list, OFF_FN_UNLOCK_BITSTREAM)
    fn_destroy    = read_fn_ptr(fn_list, OFF_FN_DESTROY_ENCODER)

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
      encoder: enc,
      input_buf: Ffi.null,
      bs_buf: Ffi.null,
      fn_cu_ctx_push: fn_cu_push,
      fn_cu_ctx_pop: fn_cu_pop,
      fn_cu_primary_release: fn_cu_pri_rel,
      fn_reconfigure: fn_reconfig,
      fn_lock_input: fn_lock_in,
      fn_unlock_input: fn_unlock_in,
      fn_encode_pic: fn_encode_pic,
      fn_lock_bs: fn_lock_bs,
      fn_unlock_bs: fn_unlock_bs,
      fn_destroy_input: fn_destroy_in,
      fn_destroy_bs: fn_destroy_bs,
      fn_destroy_enc: fn_destroy,
      enc_cfg: zero_buf(3584_u64),
      init_params: zero_buf(1808_u64),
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

    # 7. nvEncCreateBitstreamBuffer (776 B)
    mut create_bs = zero_buf(776_u64)
    trusted(reason: "populate 776B NV_ENC_CREATE_BITSTREAM_BUFFER") do
      ffi.write_u32!(create_bs.as_mut_ptr, 0_u64, VER_CREATE_BS)
    end
    st_bs = trusted(reason: "indirect call nvEncCreateBitstreamBuffer") do
      Ffi.call[UInt32](fn_create_bs, enc, create_bs.as_mut_ptr)
    end
    if st_bs != 0_u32
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "pop CUDA ctx on create bitstream buffer error") do _ = Ffi.call[Int32](fn_cu_pop, popped.as_mut_ptr) end
      return Err("nvEncCreateBitstreamBuffer failed: status=#{st_bs}")
    end
    sess.bs_buf = trusted(reason: "read created bitstreamBuffer ptr") do
      ffi.u64_to_ptr(ffi.read_u64(create_bs.as_ptr, 16_u64))
    end

    mut popped_ok: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    trusted(reason: "pop CUDA ctx after successful NVENC open") do
      _ = Ffi.call[Int32](fn_cu_pop, popped_ok.as_mut_ptr)
    end

    Ok(take sess)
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

    mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    st = trusted(reason: "push CUDA ctx, call nvEncReconfigureEncoder, pop CUDA ctx") do
      _ = Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
      res = Ffi.call[UInt32](@fn_reconfigure, @encoder, reconfig.as_mut_ptr)
      _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
      res
    end
    if st == 0_u32
      @bitrate_kbps = eff
      Ok(Unit)
    else
      Err("nvEncReconfigureEncoder failed: status=#{st}")
    end
  end

  pub def encode_frame!(
    src_pixels: Bytes,
    src_stride: UInt32,
    is_rgba: Bool,
    force_idr: Bool,
    timestamp_us: UInt64
  ) -> Result[EncodedVideoOutput, String]
    return Err("NVENC session closed") if ffi.null?(@encoder) || ffi.null?(@input_buf) || ffi.null?(@bs_buf)
    if !nvenc_frame_buffer_ok?(@width, @height, src_stride, src_pixels.size)
      return Err("source pixel buffer smaller than stride*height")
    end

    t0 = time.monotonic_ns
    _ = trusted(reason: "push CUDA ctx for NVENC frame encode") do
      Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
    end

    # 1. Lock input buffer
    mut lock_in = zero_buf(1544_u64)
    trusted(reason: "populate NV_ENC_LOCK_INPUT_BUFFER") do
      p = lock_in.as_mut_ptr
      ffi.write_u32!(p, 0_u64, VER_LOCK_IN)
      ffi.write_u64!(p, 8_u64, ffi.ptr_to_u64(@input_buf))
    end
    st_li = trusted(reason: "indirect call nvEncLockInputBuffer") do
      Ffi.call[UInt32](@fn_lock_input, @encoder, lock_in.as_mut_ptr)
    end
    if st_li != 0_u32
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "pop CUDA ctx after lock_input error") do _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr) end
      return Err("nvEncLockInputBuffer failed: status=#{st_li}")
    end

    dst_ptr = trusted(reason: "read locked NVENC bufferDataPtr") do
      ffi.u64_to_ptr(ffi.read_u64(lock_in.as_ptr, 16_u64))
    end
    dst_pitch = trusted(reason: "read locked NVENC pitch") do
      ffi.read_u32(lock_in.as_ptr, 24_u64)
    end

    row_bytes = @width.to_u64 * 4_u64
    if ffi.null?(dst_ptr) || dst_pitch.to_u64 < row_bytes
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "unlock input buffer & pop CUDA ctx on invalid pitch") do
        _ = Ffi.call[UInt32](@fn_unlock_input, @encoder, @input_buf)
        _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
      end
      return Err("NVENC locked input pitch smaller than width*4")
    end

    # 2. Copy BGRA (direct row memmove) or RGBA -> BGRA (swizzle R/B) into locked NVENC surface
    h_u64 = @height.to_u64
    w_u64 = @width.to_u64
    s_stride = src_stride.to_u64
    d_pitch = dst_pitch.to_u64
    if !is_rgba
      for y in 0_u64...h_u64
        trusted(reason: "copy verified BGRA row into NVENC locked pitch buffer") do
          ffi.memmove!(
            ffi.ptr_add(dst_ptr, y * d_pitch),
            ffi.ptr_add(src_pixels.as_ptr, y * s_stride),
            row_bytes
          )
        end
      end
    else
      for y in 0_u64...h_u64
        mut row_bgra = Array[UInt8].with_capacity(row_bytes)
        src_row_off = y * s_stride
        for x in 0_u64...w_u64
          off = src_row_off + x * 4_u64
          r = src_pixels.byte_at(off)
          g = src_pixels.byte_at(off + 1_u64)
          b = src_pixels.byte_at(off + 2_u64)
          a = src_pixels.byte_at(off + 3_u64)
          row_bgra.push!(b); row_bgra.push!(g); row_bgra.push!(r); row_bgra.push!(a)
        end
        trusted(reason: "copy swizzled BGRA row into NVENC locked pitch buffer") do
          ffi.memmove!(ffi.ptr_add(dst_ptr, y * d_pitch), row_bgra.as_ptr, row_bytes)
        end
      end
    end

    st_ui = trusted(reason: "indirect call nvEncUnlockInputBuffer") do
      Ffi.call[UInt32](@fn_unlock_input, @encoder, @input_buf)
    end
    if st_ui != 0_u32
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "pop CUDA ctx after unlock_input error") do _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr) end
      return Err("nvEncUnlockInputBuffer failed: status=#{st_ui}")
    end

    # 3. nvEncEncodePicture (3360 B)
    fidx = @frame_idx
    @frame_idx = @frame_idx + 1_u32
    pic_flags = if force_idr then NV_ENC_PIC_FLAG_FORCEIDR_SPSPPS else 0_u32 end
    mut pic = zero_buf(3360_u64)
    trusted(reason: "populate 3360B NV_ENC_PIC_PARAMS") do
      p = pic.as_mut_ptr
      ffi.write_u32!(p, 0_u64, VER_PIC_PARAMS)
      ffi.write_u32!(p, 4_u64, @width.to_u32)
      ffi.write_u32!(p, 8_u64, @height.to_u32)
      ffi.write_u32!(p, 12_u64, dst_pitch)
      ffi.write_u32!(p, 16_u64, pic_flags)
      ffi.write_u32!(p, 20_u64, fidx)
      ffi.write_u64!(p, 24_u64, timestamp_us)
      ffi.write_u64!(p, 40_u64, ffi.ptr_to_u64(@input_buf))
      ffi.write_u64!(p, 48_u64, ffi.ptr_to_u64(@bs_buf))
      ffi.write_u32!(p, 64_u64, NV_ENC_BUFFER_FORMAT_ARGB)
      ffi.write_u32!(p, 68_u64, 1_u32) # NV_ENC_PIC_STRUCT_FRAME
    end
    st_enc = trusted(reason: "indirect call nvEncEncodePicture") do
      Ffi.call[UInt32](@fn_encode_pic, @encoder, pic.as_mut_ptr)
    end
    if st_enc != 0_u32
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "pop CUDA ctx after nvEncEncodePicture error") do _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr) end
      return Err("nvEncEncodePicture failed: status=#{st_enc}")
    end

    # 4. nvEncLockBitstream (1552 B) -> copy Annex-B NAL units -> nvEncUnlockBitstream
    mut lock_bs = zero_buf(1552_u64)
    trusted(reason: "populate 1552B NV_ENC_LOCK_BITSTREAM") do
      p = lock_bs.as_mut_ptr
      ffi.write_u32!(p, 0_u64, VER_LOCK_BS)
      ffi.write_u64!(p, 8_u64, ffi.ptr_to_u64(@bs_buf))
    end
    st_lbs = trusted(reason: "indirect call nvEncLockBitstream") do
      Ffi.call[UInt32](@fn_lock_bs, @encoder, lock_bs.as_mut_ptr)
    end
    if st_lbs != 0_u32
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "pop CUDA ctx after nvEncLockBitstream error") do _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr) end
      return Err("nvEncLockBitstream failed: status=#{st_lbs}")
    end

    bs_len = trusted(reason: "read bitstreamSizeInBytes") do ffi.read_u32(lock_bs.as_ptr, 36_u64).to_u64 end
    bs_ptr = trusted(reason: "read bitstreamBufferPtr") do ffi.u64_to_ptr(ffi.read_u64(lock_bs.as_ptr, 56_u64)) end
    pic_type = trusted(reason: "read encoded pictureType") do ffi.read_u32(lock_bs.as_ptr, 64_u64) end

    max_cap = nvenc_bitstream_buf_cap(@width, @height)
    mut encoded = Array[UInt8].new
    if bs_len > 0_u64 && bs_len <= max_cap && !ffi.null?(bs_ptr)
      encoded = Array[UInt8].with_capacity(bs_len)
      encoded.resize!(bs_len)
      trusted(reason: "copy Annex-B bitstream from locked NVENC buffer") do
        ffi.memmove!(encoded.as_mut_ptr, bs_ptr, bs_len)
      end
    end

    mut popped_done: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    trusted(reason: "unlock bitstream and pop CUDA ctx") do
      _ = Ffi.call[UInt32](@fn_unlock_bs, @encoder, @bs_buf)
      _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped_done.as_mut_ptr)
    end

    return Err("NVENC returned empty or oversized bitstream") if encoded.size == 0_u64

    t1 = time.monotonic_ns
    elapsed_us = if t1 > t0 then ((t1 - t0) / 1000).to_u32 else 1_u32 end
    is_kf = force_idr || pic_type == NV_ENC_PIC_TYPE_I || pic_type == NV_ENC_PIC_TYPE_IDR
    Ok(EncodedVideoOutput.new(
      data: encoded,
      is_keyframe: is_kf,
      encode_us: elapsed_us,
      used_nvenc: true
    ))
  end

  pub def close!
    if !ffi.null?(@encoder)
      enc = @encoder
      ib = @input_buf
      bb = @bs_buf
      @encoder = Ffi.null
      @input_buf = Ffi.null
      @bs_buf = Ffi.null
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "destroy NVENC buffers and encoder under primary CUDA ctx") do
        if !ffi.null?(@fn_cu_ctx_push) && !ffi.null?(@cu_ctx)
          _ = Ffi.call[Int32](@fn_cu_ctx_push, @cu_ctx)
        end
        if !ffi.null?(ib) && !ffi.null?(@fn_destroy_input)
          _ = Ffi.call[UInt32](@fn_destroy_input, enc, ib)
        end
        if !ffi.null?(bb) && !ffi.null?(@fn_destroy_bs)
          _ = Ffi.call[UInt32](@fn_destroy_bs, enc, bb)
        end
        if !ffi.null?(@fn_destroy_enc)
          _ = Ffi.call[UInt32](@fn_destroy_enc, enc)
        end
        if !ffi.null?(@fn_cu_ctx_pop) && !ffi.null?(@cu_ctx)
          _ = Ffi.call[Int32](@fn_cu_ctx_pop, popped.as_mut_ptr)
        end
      end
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
# Unified Multi-Vendor Live Video Encoder (Hardware NVENC -> Fallback)
# ============================================================================

pub struct LiveVideoEncoder
  nvenc: NvencSession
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
          gpu_index: gpu_index,
          codec: codec,
          width: w,
          height: h,
          fps: eff_fps,
          bitrate_kbps: eff_kbps,
          using_nvenc: true
        )
      when Err(_)
        LiveVideoEncoder.new(
          nvenc: NvencSession.empty,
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

  pub def set_bitrate!(bitrate_kbps: UInt64, force_idr: Bool) -> Bool
    eff = nvenc_clamp_bitrate_kbps(bitrate_kbps)
    @bitrate_kbps = eff
    if @using_nvenc
      @nvenc.reconfigure_bitrate!(eff, force_idr).ok?
    else
      false
    end
  end

  pub def resize!(new_w: UInt16, new_h: UInt16)
    w = nvenc_align_dim(new_w, NVENC_MAX_WIDTH)
    h = nvenc_align_dim(new_h, NVENC_MAX_HEIGHT)
    return if w == @width && h == @height
    @width = w
    @height = h
    @nvenc.close!
    @using_nvenc = false
    match @codec
    when frame.VideoCodec::H264, frame.VideoCodec::Hevc
      match NvencSession.open(@gpu_index, w, h, @fps, @codec, @bitrate_kbps)
      when Ok(sess)
        @nvenc = take sess
        @using_nvenc = true
      when Err(_)
        ()
      end
    when _
      ()
    end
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
    @using_nvenc = false
  end
end
