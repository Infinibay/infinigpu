# InfiniGPU Host — NVENC 12.1 & CUDA Driver API x86-64 ABI Offsets, Verified Contracts & Struct Builders
# Owns:    Every NVENC/CUDA struct size, named field offset `const`, GUID, verified math contract, and typed struct writer.
# Flow:    nvenc_ffi/nvenc_cuda_interop -> nvenc_abi.{write_*, nvenc_*} -> zero-overhead inlined FFI struct fills
# Failure: Pure verified math & bounded struct writers (caller provides pre-sized buffers >= `SZ_*`).
# Debug:   Every magic byte offset is named here; error codes decode via `infinigpu_proto.debug_trace`.

module InfiniGpuHostNvencAbi

import std.os.ffi as ffi

extern_spec("nvenc_abi_libc")
  def c_memset(dst: RawPtr, val: Int32, len: Size) -> RawPtr as "memset"
end

# ============================================================================
# Proven NVENC 12.1 Linux x86-64 ABI Versions, VTable Offsets & Struct Sizes
# ============================================================================

pub const NVENCAPI_VERSION: UInt32 = 0x0100_000C_u32
pub const VER_FN_LIST: UInt32      = 0x7102_000C_u32
pub const VER_OPEN_EX: UInt32      = 0x7101_000C_u32
pub const VER_PRESET_CFG: UInt32   = 0xF104_000C_u32
pub const VER_CONFIG: UInt32       = 0xF108_000C_u32
pub const VER_RC_PARAMS: UInt32    = 0x7101_000C_u32
pub const VER_INIT_PARAMS: UInt32  = 0xF106_000C_u32
pub const VER_RECONFIG: UInt32     = 0x7101_000C_u32
pub const VER_CREATE_IN: UInt32    = 0x7101_000C_u32
pub const VER_CREATE_BS: UInt32    = 0x7101_000C_u32
pub const VER_LOCK_IN: UInt32      = 0x7101_000C_u32
pub const VER_PIC_PARAMS: UInt32   = 0xF106_000C_u32
pub const VER_LOCK_BS: UInt32      = 0x7101_000C_u32
pub const VER_REGISTER_RES: UInt32 = 0x7104_000C_u32
pub const VER_MAP_INPUT: UInt32    = 0x7104_000C_u32

# Struct allocation sizes (bytes)
pub const SZ_FN_LIST: UInt64      = 2552_u64
pub const SZ_OPEN_EX: UInt64      = 1552_u64
pub const SZ_PRESET_CFG: UInt64   = 5128_u64
pub const SZ_ENC_CFG: UInt64      = 3584_u64
pub const SZ_INIT_PARAMS: UInt64  = 1808_u64
pub const SZ_RECONFIG: UInt64     = 1824_u64
pub const SZ_CREATE_IN: UInt64    = 776_u64
pub const SZ_CREATE_BS: UInt64    = 776_u64
pub const SZ_LOCK_IN: UInt64      = 1544_u64
pub const SZ_PIC_PARAMS: UInt64   = 3360_u64
pub const SZ_LOCK_BS: UInt64      = 1552_u64
pub const SZ_REGISTER_RES: UInt64 = 1600_u64
pub const SZ_MAP_INPUT: UInt64    = 1544_u64
pub const SZ_CU_COPY2D: UInt64    = 128_u64
pub const SZ_CU_EXT_HANDLE: UInt64 = 104_u64
pub const SZ_CU_EXT_BUF: UInt64   = 96_u64
pub const SZ_CU_EXT_MIP: UInt64   = 120_u64

# NV_ENCODE_API_FUNCTION_LIST vtable byte offsets
pub const OFF_FN_INIT_ENCODER: UInt64       = 96_u64
pub const OFF_FN_CREATE_INPUT_BUF: UInt64   = 104_u64
pub const OFF_FN_DESTROY_INPUT_BUF: UInt64  = 112_u64
pub const OFF_FN_CREATE_BS_BUF: UInt64      = 120_u64
pub const OFF_FN_DESTROY_BS_BUF: UInt64     = 128_u64
pub const OFF_FN_ENCODE_PICTURE: UInt64     = 136_u64
pub const OFF_FN_LOCK_BITSTREAM: UInt64     = 144_u64
pub const OFF_FN_UNLOCK_BITSTREAM: UInt64   = 152_u64
pub const OFF_FN_LOCK_INPUT_BUF: UInt64     = 160_u64
pub const OFF_FN_UNLOCK_INPUT_BUF: UInt64   = 168_u64
pub const OFF_FN_MAP_INPUT_RES: UInt64      = 208_u64
pub const OFF_FN_UNMAP_INPUT_RES: UInt64    = 216_u64
pub const OFF_FN_DESTROY_ENCODER: UInt64    = 224_u64
pub const OFF_FN_OPEN_SESSION_EX: UInt64    = 240_u64
pub const OFF_FN_REGISTER_RES: UInt64       = 248_u64
pub const OFF_FN_UNREGISTER_RES: UInt64     = 256_u64
pub const OFF_FN_RECONFIGURE: UInt64        = 264_u64
pub const OFF_FN_SET_IO_CUDA_STREAMS: UInt64 = 312_u64
pub const OFF_FN_GET_PRESET_CFG_EX: UInt64  = 320_u64

# Named field offsets for NVENC structs (0 raw numeric pokes in session code!)
const OFF_OPEN_EX_VERSION: UInt64    = 0_u64
const OFF_OPEN_EX_DEV_TYPE: UInt64   = 4_u64
const OFF_OPEN_EX_DEVICE: UInt64     = 8_u64
const OFF_OPEN_EX_API_VER: UInt64    = 24_u64

const OFF_PRESET_CFG_VERSION: UInt64 = 0_u64
const OFF_PRESET_CFG_INNER: UInt64   = 8_u64

const OFF_CFG_VERSION: UInt64        = 0_u64
const OFF_CFG_PROFILE_LO: UInt64     = 4_u64
const OFF_CFG_PROFILE_HI: UInt64     = 12_u64
const OFF_CFG_GOP_LEN: UInt64        = 20_u64
const OFF_CFG_FRAME_INT_P: UInt64    = 24_u64
const OFF_CFG_FIELD_MODE: UInt64     = 32_u64
const OFF_CFG_RC_VERSION: UInt64     = 40_u64
const OFF_CFG_RC_MODE: UInt64        = 44_u64
const OFF_CFG_RC_AVG_BPS: UInt64     = 60_u64
const OFF_CFG_RC_MAX_BPS: UInt64     = 64_u64
const OFF_CFG_RC_VBV_SZ: UInt64      = 68_u64
const OFF_CFG_RC_VBV_INIT: UInt64    = 72_u64
const OFF_CFG_RC_BITFLAGS: UInt64    = 76_u64
const OFF_CFG_RC_TARGET_QUAL: UInt64 = 128_u64
const OFF_CFG_RC_TARGET_QLSB: UInt64 = 129_u64
const OFF_CFG_RC_LOW_DELAY_KF: UInt64 = 132_u64
const OFF_CFG_H264_BITFLAGS: UInt64      = 168_u64
const OFF_CFG_H264_IDR_PERIOD: UInt64    = 176_u64
const OFF_CFG_H264_MAX_REF: UInt64       = 228_u64
const OFF_CFG_H264_VUI_SIGNAL_TYPE: UInt64 = 248_u64
const OFF_CFG_H264_VUI_VIDEO_FMT: UInt64   = 252_u64
const OFF_CFG_H264_VUI_FULL_RANGE: UInt64  = 256_u64
const OFF_CFG_H264_VUI_COLOUR_DESC: UInt64 = 260_u64
const OFF_CFG_H264_VUI_PRIMARIES: UInt64   = 264_u64
const OFF_CFG_H264_VUI_TRANSFER: UInt64    = 268_u64
const OFF_CFG_H264_VUI_MATRIX: UInt64      = 272_u64
const OFF_CFG_H264_VUI_BS_RESTR: UInt64    = 288_u64
const OFF_CFG_HEVC_BITFLAGS: UInt64      = 184_u64
const OFF_CFG_HEVC_IDR_PERIOD: UInt64    = 188_u64
const OFF_CFG_HEVC_MAX_REF: UInt64       = 200_u64
const OFF_CFG_HEVC_VUI_SIGNAL_TYPE: UInt64 = 240_u64
const OFF_CFG_HEVC_VUI_VIDEO_FMT: UInt64   = 244_u64
const OFF_CFG_HEVC_VUI_FULL_RANGE: UInt64  = 248_u64
const OFF_CFG_HEVC_VUI_COLOUR_DESC: UInt64 = 252_u64
const OFF_CFG_HEVC_VUI_PRIMARIES: UInt64   = 256_u64
const OFF_CFG_HEVC_VUI_TRANSFER: UInt64    = 260_u64
const OFF_CFG_HEVC_VUI_MATRIX: UInt64      = 264_u64
const OFF_CFG_HEVC_VUI_BS_RESTR: UInt64    = 280_u64

const OFF_INIT_VERSION: UInt64       = 0_u64
const OFF_INIT_CODEC_LO: UInt64      = 4_u64
const OFF_INIT_CODEC_HI: UInt64      = 12_u64
const OFF_INIT_PRESET_LO: UInt64     = 20_u64
const OFF_INIT_PRESET_HI: UInt64     = 28_u64
const OFF_INIT_WIDTH: UInt64         = 36_u64
const OFF_INIT_HEIGHT: UInt64        = 40_u64
const OFF_INIT_DAR_W: UInt64         = 44_u64
const OFF_INIT_DAR_H: UInt64         = 48_u64
const OFF_INIT_FPS_NUM: UInt64       = 52_u64
const OFF_INIT_FPS_DEN: UInt64       = 56_u64
const OFF_INIT_ASYNC_MODE: UInt64    = 60_u64
const OFF_INIT_ENABLE_PTD: UInt64    = 64_u64
const OFF_INIT_ENC_CFG_PTR: UInt64   = 88_u64
const OFF_INIT_MAX_W: UInt64         = 96_u64
const OFF_INIT_MAX_H: UInt64         = 100_u64
const OFF_INIT_TUNING: UInt64        = 136_u64
const OFF_INIT_BUF_FMT: UInt64       = 140_u64

const OFF_RECONFIG_VERSION: UInt64   = 0_u64
const OFF_RECONFIG_INIT: UInt64      = 8_u64
const OFF_RECONFIG_FLAGS: UInt64     = 1816_u64

const OFF_CREATE_IN_VER: UInt64      = 0_u64
const OFF_CREATE_IN_W: UInt64        = 4_u64
const OFF_CREATE_IN_H: UInt64        = 8_u64
const OFF_CREATE_IN_MEM_HEAP: UInt64 = 12_u64
pub const OFF_CREATE_IN_FMT: UInt64  = 16_u64
pub const OFF_CREATE_IN_OUT: UInt64  = 24_u64

pub const OFF_CREATE_BS_OUT: UInt64  = 16_u64

const OFF_LOCK_IN_VER: UInt64        = 0_u64
const OFF_LOCK_IN_BUF: UInt64        = 8_u64
pub const OFF_LOCK_IN_DATA_PTR: UInt64 = 16_u64
pub const OFF_LOCK_IN_PITCH: UInt64  = 24_u64

const OFF_REG_RES_VER: UInt64        = 0_u64
const OFF_REG_RES_TYPE: UInt64       = 4_u64
const OFF_REG_RES_W: UInt64          = 8_u64
const OFF_REG_RES_H: UInt64          = 12_u64
const OFF_REG_RES_PITCH: UInt64      = 16_u64
const OFF_REG_RES_SRC: UInt64        = 24_u64
pub const OFF_REG_RES_OUT: UInt64    = 32_u64
const OFF_REG_RES_FMT: UInt64        = 40_u64
const OFF_REG_RES_USAGE: UInt64      = 44_u64

const OFF_MAP_IN_VER: UInt64         = 0_u64
const OFF_MAP_IN_REG_RES: UInt64     = 16_u64
pub const OFF_MAP_IN_MAPPED_RES: UInt64 = 24_u64
pub const OFF_MAP_IN_MAPPED_FMT: UInt64 = 32_u64

const OFF_PIC_VER: UInt64            = 0_u64
const OFF_PIC_W: UInt64              = 4_u64
const OFF_PIC_H: UInt64              = 8_u64
const OFF_PIC_PITCH: UInt64          = 12_u64
const OFF_PIC_FLAGS: UInt64          = 16_u64
const OFF_PIC_FRAME_IDX: UInt64      = 20_u64
const OFF_PIC_TIMESTAMP: UInt64      = 24_u64
const OFF_PIC_INPUT_BUF: UInt64      = 40_u64
const OFF_PIC_OUTPUT_BS: UInt64      = 48_u64
const OFF_PIC_BUF_FMT: UInt64        = 64_u64
const OFF_PIC_STRUCT: UInt64         = 68_u64

const OFF_LOCK_BS_VER: UInt64        = 0_u64
const OFF_LOCK_BS_BUF: UInt64        = 8_u64
pub const OFF_LOCK_BS_SIZE: UInt64   = 36_u64
pub const OFF_LOCK_BS_PTR: UInt64    = 56_u64
pub const OFF_LOCK_BS_PIC_TYPE: UInt64 = 64_u64

# Named field offsets for CUDA Driver API structs
const OFF_C2D_SRC_MEM_TYPE: UInt64   = 16_u64
const OFF_C2D_SRC_HOST: UInt64       = 24_u64
const OFF_C2D_SRC_PITCH: UInt64      = 48_u64
const OFF_C2D_DST_MEM_TYPE: UInt64   = 72_u64
const OFF_C2D_DST_DEV: UInt64        = 88_u64
const OFF_C2D_DST_PITCH: UInt64      = 104_u64
const OFF_C2D_WIDTH_BYTES: UInt64    = 112_u64
const OFF_C2D_HEIGHT: UInt64         = 120_u64

const OFF_EXT_H_TYPE: UInt64         = 0_u64
const OFF_EXT_H_FD: UInt64           = 8_u64
const OFF_EXT_H_SIZE: UInt64         = 24_u64
const OFF_EXT_H_FLAGS: UInt64        = 32_u64

const OFF_EXT_B_OFFSET: UInt64       = 0_u64
const OFF_EXT_B_SIZE: UInt64         = 8_u64
const OFF_EXT_B_FLAGS: UInt64        = 16_u64

const OFF_EXT_M_OFFSET: UInt64       = 0_u64
const OFF_EXT_M_WIDTH: UInt64        = 8_u64
const OFF_EXT_M_HEIGHT: UInt64       = 16_u64
const OFF_EXT_M_DEPTH: UInt64        = 24_u64
const OFF_EXT_M_FORMAT: UInt64       = 32_u64
const OFF_EXT_M_CHANNELS: UInt64     = 36_u64
const OFF_EXT_M_FLAGS: UInt64        = 40_u64
const OFF_EXT_M_LEVELS: UInt64       = 48_u64

# NVENC & CUDA protocol flags and GUIDs
pub const NV_ENC_DEVICE_TYPE_CUDA: UInt32            = 1_u32
pub const NV_ENC_BUFFER_FORMAT_ARGB: UInt32          = 0x0100_0000_u32 # LE BGRA8888
pub const NV_ENC_BUFFER_FORMAT_ABGR: UInt32          = 0x1000_0000_u32 # LE RGBA8888 (0 CPU swizzle!)
pub const NV_ENC_INPUT_RESOURCE_CUDADEVICEPTR: UInt32 = 1_u32
pub const NV_ENC_INPUT_RESOURCE_CUDAARRAY: UInt32     = 2_u32
pub const NV_ENC_INPUT_IMAGE: UInt32                 = 0_u32
pub const NV_ENC_TUNING_LOW_LATENCY: UInt32          = 2_u32
pub const NV_ENC_TUNING_ULL: UInt32                  = 3_u32
pub const NV_ENC_PARAMS_RC_VBR: UInt32               = 1_u32
pub const RC_BITFLAG_ENABLE_AQ: UInt32               = 1_u32 << 3_u32
pub const RC_BITFLAG_ZERO_REORDER_DELAY: UInt32      = 1_u32 << 9_u32
pub const NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED: UInt32 = 5_u32
pub const NV_ENC_VUI_BT709: UInt32                   = 1_u32
pub const NV_ENC_PIC_FLAG_FORCEIDR_SPSPPS: UInt32    = 0x06_u32
pub const NV_ENC_PIC_TYPE_I: UInt32                  = 2_u32
pub const NV_ENC_PIC_TYPE_IDR: UInt32                = 3_u32

pub const CU_MEMORYTYPE_HOST: UInt32                 = 1_u32
pub const CU_MEMORYTYPE_DEVICE: UInt32               = 2_u32
pub const CU_STREAM_NON_BLOCKING: UInt32             = 1_u32
pub const CU_MEMHOSTREGISTER_PORTABLE: UInt32        = 0x01_u32
pub const CU_MEMHOSTREGISTER_READ_ONLY: UInt32       = 0x08_u32
pub const CU_EXT_MEM_HANDLE_OPAQUE_FD: UInt32        = 1_u32
pub const CUDA_EXT_MEM_DEDICATED: UInt32             = 1_u32
pub const CU_AD_FORMAT_UNSIGNED_INT8: UInt32         = 1_u32
pub const CUDA_ARRAY3D_COLOR_ATTACHMENT: UInt32      = 0x20_u32

pub const GUID_H264_LO: UInt64      = 0x4ca4_4e63_6bc8_2762_u64
pub const GUID_H264_HI: UInt64      = 0xbff6_21f3_501e_85aa_u64
pub const GUID_HEVC_LO: UInt64      = 0x4d7b_4522_790c_dc88_u64
pub const GUID_HEVC_HI: UInt64      = 0x0376_5f97_a9bd_2594_u64
pub const GUID_H264_HIGH_LO: UInt64 = 0x4b89_4f7a_e7cb_c309_u64
pub const GUID_H264_HIGH_HI: UInt64 = 0x10e3_2bc9_37d5_2aaf_u64
pub const GUID_HEVC_MAIN_LO: UInt64 = 0x40fa_b55b_b514_c39a_u64
pub const GUID_HEVC_MAIN_HI: UInt64 = 0xecfd_4d3b_25f1_8f87_u64
pub const GUID_PRESET_P1_LO: UInt64 = 0x4cf8_45f8_fc0a_8d3e_u64
pub const GUID_PRESET_P1_HI: UInt64 = 0xbf0e_5971_8829_c780_u64
pub const GUID_PRESET_P4_LO: UInt64 = 0x4862_df06_90a7_b826_u64
pub const GUID_PRESET_P4_HI: UInt64 = 0x8186_a073_6dcd_d2b9_u64

pub const NVENC_MIN_DIM: UInt16 = 64_u16
pub const NVENC_MAX_WIDTH: UInt16 = 7680_u16
pub const NVENC_MAX_HEIGHT: UInt16 = 4320_u16
pub const NVENC_MIN_BITRATE_KBPS: UInt64 = 1_000_u64
pub const NVENC_MAX_BITRATE_KBPS: UInt64 = 50_000_u64
pub const NVENC_DEFAULT_BITSTREAM_CAP: UInt64 = 4_194_304_u64

# ============================================================================
# Formally Verified NVENC Dimension, Stride, Bitrate, Format & Ring Contracts
# ============================================================================

pub verified total def nvenc_align_dim(dim: UInt16, max_dim: UInt16) -> res: UInt16
  requires max_dim >= 64_u16 && max_dim <= 7680_u16 && (max_dim % 2_u16) == 0_u16
  ensures  res >= 64_u16 && res <= max_dim && (res % 2_u16) == 0_u16

  clamped = if dim < 64_u16 then 64_u16 elsif dim > max_dim then max_dim else dim end
  clamped - (clamped % 2_u16)
end

pub verified total def nvenc_clamp_bitrate_kbps(kbps: UInt64) -> res: UInt64
  ensures res >= 1_000_u64 && res <= 50_000_u64

  if kbps < 1_000_u64 then 1_000_u64 elsif kbps > 50_000_u64 then 50_000_u64 else kbps end
end

pub verified total def nvenc_avg_bitrate_bps(bitrate_kbps: UInt64) -> res: UInt64
  requires bitrate_kbps >= 1_000_u64 && bitrate_kbps <= 50_000_u64
  ensures  res >= 1_000_000_u64 && res <= 50_000_000_u64
  ensures  res == bitrate_kbps * 1_000_u64

  bitrate_kbps * 1_000_u64
end

# Tight 1.1x VBR peak ceiling strictly capped at 50_000 kbps (eliminates 1.5x -> 75 Mbps overshoot).
pub verified total def nvenc_max_bitrate_kbps(bitrate_kbps: UInt64) -> res: UInt64
  requires bitrate_kbps >= 1_000_u64 && bitrate_kbps <= 50_000_u64
  ensures  res >= bitrate_kbps && res <= 50_000_u64

  cand = (bitrate_kbps * 11_u64) / 10_u64
  if cand > 50_000_u64
    50_000_u64
  else
    cand
  end
end

pub verified total def nvenc_max_bitrate_bps(bitrate_kbps: UInt64) -> res: UInt64
  requires bitrate_kbps >= 1_000_u64 && bitrate_kbps <= 50_000_u64
  ensures  res >= bitrate_kbps * 1_000_u64 && res <= 50_000_000_u64

  nvenc_max_bitrate_kbps(bitrate_kbps) * 1_000_u64
end

pub verified total def nvenc_vbv_bits(bitrate_kbps: UInt64, fps: UInt16) -> res: UInt64
  requires bitrate_kbps >= 1_000_u64 && bitrate_kbps <= 50_000_u64
  requires fps >= 1_u16 && fps <= 240_u16
  ensures  res >= 65_536_u64 && res <= 12_500_000_u64
  ensures  res == bitrate_kbps * 250_u64

  # 0.25-second VBV buffer gives 1080p IDR keyframes >375 KB headroom while capping short-term burstiness.
  bitrate_kbps * 250_u64
end

pub verified total def nvenc_gop_length(fps: UInt16) -> res: UInt32
  requires fps >= 1_u16 && fps <= 240_u16
  ensures  res >= 3_u32 && res <= 720_u32

  fps.to_u32 * 3_u32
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
  if raw < 1_048_576_u64 then 1_048_576_u64 elsif raw > 16_777_216_u64 then 16_777_216_u64 else raw end
end

pub verified total def encode_frame_interval_us(fps: UInt16) -> res: UInt64
  requires fps >= 1_u16 && fps <= 240_u16
  ensures  res >= 4_166_u64 && res <= 1_000_000_u64

  raw = 1_000_000_u64 / fps.to_u64
  if raw < 4_166_u64 then 4_166_u64 elsif raw > 1_000_000_u64 then 1_000_000_u64 else raw end
end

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

pub verified total def nvenc_vk_format_to_buffer_format(vk_format: Int32) -> res: UInt32
  ensures res == 0x1000_0000_u32 || res == 0x0100_0000_u32
  ensures ((vk_format >= 37_i32 && vk_format <= 43_i32) ==> res == 0x1000_0000_u32)

  if vk_format >= 37_i32 && vk_format <= 43_i32 then 0x1000_0000_u32 else 0x0100_0000_u32 end
end

pub verified total def nvenc_ring_next_slot(slot: UInt8) -> res: UInt8
  ensures res <= 1_u8
  ensures (slot == 0_u8 ==> res == 1_u8)
  ensures (slot == 1_u8 ==> res == 0_u8)

  if (slot & 1_u8) == 0_u8 then 1_u8 else 0_u8 end
end

# ============================================================================
# Zero-Overhead Typed NVENC & CUDA C-ABI Struct Writers
# ============================================================================

pub def alloc_zero_buf(len: UInt64) -> Array[UInt8]
  mut a = Array[UInt8].with_capacity(len)
  a.resize!(len)
  a
end

pub def write_open_session_ex!(mut buf: Array[UInt8], cu_ctx: RawPtr)
  trusted(reason: "populate 1552B NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS using named ABI offsets") do
    p = buf.as_mut_ptr
    ffi.write_u32!(p, OFF_OPEN_EX_VERSION, VER_OPEN_EX)
    ffi.write_u32!(p, OFF_OPEN_EX_DEV_TYPE, NV_ENC_DEVICE_TYPE_CUDA)
    ffi.write_u64!(p, OFF_OPEN_EX_DEVICE, ffi.ptr_to_u64(cu_ctx))
    ffi.write_u32!(p, OFF_OPEN_EX_API_VER, NVENCAPI_VERSION)
  end
end

pub def write_preset_config_versions!(mut preset_cfg: Array[UInt8])
  trusted(reason: "set NV_ENC_PRESET_CONFIG and nested presetCfg versions") do
    p = preset_cfg.as_mut_ptr
    ffi.write_u32!(p, OFF_PRESET_CFG_VERSION, VER_PRESET_CFG)
    ffi.write_u32!(p, OFF_PRESET_CFG_INNER, VER_CONFIG)
  end
end

pub def configure_ull_vbr_enc_cfg!(
  mut enc_cfg: Array[UInt8],
  preset_cfg: Array[UInt8],
  cid: UInt8,
  prof_lo: UInt64,
  prof_hi: UInt64,
  avg_bps: UInt32,
  max_bps: UInt32,
  vbv_bits: UInt32,
  gop_len: UInt32
)
  trusted(reason: "copy presetCfg into 3584B enc_cfg and apply ultra-low-latency VBR + periodic IDR + repeatSPSPPS") do
    ffi.memmove!(enc_cfg.as_mut_ptr, ffi.ptr_add(preset_cfg.as_ptr, OFF_PRESET_CFG_INNER), SZ_ENC_CFG)
    c = enc_cfg.as_mut_ptr
    ffi.write_u32!(c, OFF_CFG_VERSION, VER_CONFIG)
    ffi.write_u64!(c, OFF_CFG_PROFILE_LO, prof_lo)
    ffi.write_u64!(c, OFF_CFG_PROFILE_HI, prof_hi)
    ffi.write_u32!(c, OFF_CFG_GOP_LEN, gop_len)
    ffi.write_u32!(c, OFF_CFG_FRAME_INT_P, 1_u32)
    ffi.write_u32!(c, OFF_CFG_FIELD_MODE, 1_u32)
    ffi.write_u32!(c, OFF_CFG_RC_VERSION, VER_RC_PARAMS)
    ffi.write_u32!(c, OFF_CFG_RC_MODE, NV_ENC_PARAMS_RC_VBR)
    ffi.write_u32!(c, OFF_CFG_RC_AVG_BPS, avg_bps)
    ffi.write_u32!(c, OFF_CFG_RC_MAX_BPS, max_bps)
    ffi.write_u32!(c, OFF_CFG_RC_VBV_SZ, vbv_bits)
    ffi.write_u32!(c, OFF_CFG_RC_VBV_INIT, vbv_bits)
    rc_bf = ffi.read_u32(c, OFF_CFG_RC_BITFLAGS)
    ffi.write_u32!(c, OFF_CFG_RC_BITFLAGS, rc_bf | RC_BITFLAG_ZERO_REORDER_DELAY | RC_BITFLAG_ENABLE_AQ) # zeroReorderDelay = 1, enableAQ = 1 (Spatial AQ)
    ffi.write_u8!(c, OFF_CFG_RC_TARGET_QUAL, 0_u8)                                                       # targetQuality = 0 (strict VBR bitrate control)
    ffi.write_u8!(c, OFF_CFG_RC_TARGET_QLSB, 0_u8)                                                       # targetQualityLSB = 0
    ffi.write_u8!(c, OFF_CFG_RC_LOW_DELAY_KF, 0_u8)                                                      # lowDelayKeyFrameScale = 0 (allow full-quality IDR)
    if cid == 0_u8
      h264_bf = ffi.read_u32(c, OFF_CFG_H264_BITFLAGS)
      ffi.write_u32!(c, OFF_CFG_H264_BITFLAGS, h264_bf | (1_u32 << 12_u32)) # repeatSPSPPS = 1
      ffi.write_u32!(c, OFF_CFG_H264_IDR_PERIOD, gop_len)
      ffi.write_u32!(c, OFF_CFG_H264_MAX_REF, 1_u32)                        # maxNumRefFrames = 1
      ffi.write_u32!(c, OFF_CFG_H264_VUI_SIGNAL_TYPE, 1_u32)                # videoSignalTypePresentFlag = 1
      ffi.write_u32!(c, OFF_CFG_H264_VUI_VIDEO_FMT, NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED)
      ffi.write_u32!(c, OFF_CFG_H264_VUI_FULL_RANGE, 0_u32)                 # limited/TV range (matches ARGB->NV12 & decoder)
      ffi.write_u32!(c, OFF_CFG_H264_VUI_COLOUR_DESC, 1_u32)                # colourDescriptionPresentFlag = 1
      ffi.write_u32!(c, OFF_CFG_H264_VUI_PRIMARIES, NV_ENC_VUI_BT709)       # BT.709 primaries
      ffi.write_u32!(c, OFF_CFG_H264_VUI_TRANSFER, NV_ENC_VUI_BT709)        # BT.709 transfer
      ffi.write_u32!(c, OFF_CFG_H264_VUI_MATRIX, NV_ENC_VUI_BT709)          # BT.709 matrix
      ffi.write_u32!(c, OFF_CFG_H264_VUI_BS_RESTR, 1_u32)                   # bitstreamRestrictionFlag = 1 -> max_num_reorder_frames = 0
    else
      hevc_bf = ffi.read_u32(c, OFF_CFG_HEVC_BITFLAGS)
      ffi.write_u32!(c, OFF_CFG_HEVC_BITFLAGS, hevc_bf | (1_u32 << 7_u32))  # repeatSPSPPS = 1
      ffi.write_u32!(c, OFF_CFG_HEVC_IDR_PERIOD, gop_len)
      ffi.write_u32!(c, OFF_CFG_HEVC_MAX_REF, 1_u32)                        # maxNumRefFramesInDPB = 1
      ffi.write_u32!(c, OFF_CFG_HEVC_VUI_SIGNAL_TYPE, 1_u32)                # videoSignalTypePresentFlag = 1
      ffi.write_u32!(c, OFF_CFG_HEVC_VUI_VIDEO_FMT, NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED)
      ffi.write_u32!(c, OFF_CFG_HEVC_VUI_FULL_RANGE, 0_u32)                 # limited/TV range
      ffi.write_u32!(c, OFF_CFG_HEVC_VUI_COLOUR_DESC, 1_u32)                # colourDescriptionPresentFlag = 1
      ffi.write_u32!(c, OFF_CFG_HEVC_VUI_PRIMARIES, NV_ENC_VUI_BT709)       # BT.709 primaries
      ffi.write_u32!(c, OFF_CFG_HEVC_VUI_TRANSFER, NV_ENC_VUI_BT709)        # BT.709 transfer
      ffi.write_u32!(c, OFF_CFG_HEVC_VUI_MATRIX, NV_ENC_VUI_BT709)          # BT.709 matrix
      ffi.write_u32!(c, OFF_CFG_HEVC_VUI_BS_RESTR, 1_u32)                   # bitstreamRestrictionFlag = 1
    end
  end
end

pub def write_init_params!(
  mut init_params: Array[UInt8],
  enc_cfg_ptr: RawPtr,
  enc_guid_lo: UInt64,
  enc_guid_hi: UInt64,
  w: UInt16,
  h: UInt16,
  fps: UInt16
)
  trusted(reason: "populate 1808B NV_ENC_INITIALIZE_PARAMS using named ABI offsets") do
    ip = init_params.as_mut_ptr
    ffi.write_u32!(ip, OFF_INIT_VERSION, VER_INIT_PARAMS)
    ffi.write_u64!(ip, OFF_INIT_CODEC_LO, enc_guid_lo)
    ffi.write_u64!(ip, OFF_INIT_CODEC_HI, enc_guid_hi)
    ffi.write_u64!(ip, OFF_INIT_PRESET_LO, GUID_PRESET_P4_LO)
    ffi.write_u64!(ip, OFF_INIT_PRESET_HI, GUID_PRESET_P4_HI)
    ffi.write_u32!(ip, OFF_INIT_WIDTH, w.to_u32)
    ffi.write_u32!(ip, OFF_INIT_HEIGHT, h.to_u32)
    ffi.write_u32!(ip, OFF_INIT_DAR_W, w.to_u32)
    ffi.write_u32!(ip, OFF_INIT_DAR_H, h.to_u32)
    ffi.write_u32!(ip, OFF_INIT_FPS_NUM, fps.to_u32)
    ffi.write_u32!(ip, OFF_INIT_FPS_DEN, 1_u32)
    ffi.write_u32!(ip, OFF_INIT_ASYNC_MODE, 0_u32)
    ffi.write_u32!(ip, OFF_INIT_ENABLE_PTD, 1_u32)
    ffi.write_u64!(ip, OFF_INIT_ENC_CFG_PTR, ffi.ptr_to_u64(enc_cfg_ptr))
    ffi.write_u32!(ip, OFF_INIT_MAX_W, w.to_u32)
    ffi.write_u32!(ip, OFF_INIT_MAX_H, h.to_u32)
    ffi.write_u32!(ip, OFF_INIT_TUNING, NV_ENC_TUNING_LOW_LATENCY)
    ffi.write_u32!(ip, OFF_INIT_BUF_FMT, NV_ENC_BUFFER_FORMAT_ARGB)
  end
end

pub def write_reconfig_params!(
  mut reconfig: Array[UInt8],
  mut enc_cfg: Array[UInt8],
  mut init_params: Array[UInt8],
  avg_bps: UInt32,
  max_bps: UInt32,
  vbv_bits: UInt32,
  force_idr: Bool
)
  trusted(reason: "update VBR rates in enc_cfg and populate 1824B NV_ENC_RECONFIGURE_PARAMS") do
    c = enc_cfg.as_mut_ptr
    ffi.write_u32!(c, OFF_CFG_RC_AVG_BPS, avg_bps)
    ffi.write_u32!(c, OFF_CFG_RC_MAX_BPS, max_bps)
    ffi.write_u32!(c, OFF_CFG_RC_VBV_SZ, vbv_bits)
    ffi.write_u32!(c, OFF_CFG_RC_VBV_INIT, vbv_bits)
    ffi.write_u64!(init_params.as_mut_ptr, OFF_INIT_ENC_CFG_PTR, ffi.ptr_to_u64(enc_cfg.as_ptr))
    r = reconfig.as_mut_ptr
    ffi.write_u32!(r, OFF_RECONFIG_VERSION, VER_RECONFIG)
    ffi.memmove!(ffi.ptr_add(r, OFF_RECONFIG_INIT), init_params.as_ptr, SZ_INIT_PARAMS)
    if force_idr
      ffi.write_u32!(r, OFF_RECONFIG_FLAGS, 1_u32 << 1_u32)
    end
  end
end

pub def write_create_input_buf!(mut buf: Array[UInt8], w: UInt16, h: UInt16)
  trusted(reason: "populate 776B NV_ENC_CREATE_INPUT_BUFFER") do
    p = buf.as_mut_ptr
    ffi.write_u32!(p, OFF_CREATE_IN_VER, VER_CREATE_IN)
    ffi.write_u32!(p, OFF_CREATE_IN_W, w.to_u32)
    ffi.write_u32!(p, OFF_CREATE_IN_H, h.to_u32)
    ffi.write_u32!(p, OFF_CREATE_IN_MEM_HEAP, 0_u32)
    ffi.write_u32!(p, OFF_CREATE_IN_FMT, NV_ENC_BUFFER_FORMAT_ARGB)
  end
end

pub def write_register_resource!(
  mut buf: Array[UInt8],
  res_type: UInt32,
  w: UInt32,
  h: UInt32,
  pitch: UInt32,
  res_handle: UInt64,
  buf_fmt: UInt32
)
  trusted(reason: "zero and populate 1600B NV_ENC_REGISTER_RESOURCE") do
    rp = buf.as_mut_ptr
    _ = nvenc_abi_libc.c_memset(rp, 0_i32, SZ_REGISTER_RES)
    ffi.write_u32!(rp, OFF_REG_RES_VER, VER_REGISTER_RES)
    ffi.write_u32!(rp, OFF_REG_RES_TYPE, res_type)
    ffi.write_u32!(rp, OFF_REG_RES_W, w)
    ffi.write_u32!(rp, OFF_REG_RES_H, h)
    ffi.write_u32!(rp, OFF_REG_RES_PITCH, pitch)
    ffi.write_u64!(rp, OFF_REG_RES_SRC, res_handle)
    ffi.write_u32!(rp, OFF_REG_RES_FMT, buf_fmt)
    ffi.write_u32!(rp, OFF_REG_RES_USAGE, NV_ENC_INPUT_IMAGE)
  end
end

pub def write_map_input_resource!(mut buf: Array[UInt8], reg_res: RawPtr)
  trusted(reason: "zero and populate 1544B NV_ENC_MAP_INPUT_RESOURCE") do
    mp = buf.as_mut_ptr
    _ = nvenc_abi_libc.c_memset(mp, 0_i32, SZ_MAP_INPUT)
    ffi.write_u32!(mp, OFF_MAP_IN_VER, VER_MAP_INPUT)
    ffi.write_u64!(mp, OFF_MAP_IN_REG_RES, ffi.ptr_to_u64(reg_res))
  end
end

pub def write_lock_input_buf!(mut buf: Array[UInt8], input_buf: RawPtr)
  trusted(reason: "zero and populate 1544B NV_ENC_LOCK_INPUT_BUFFER") do
    p = buf.as_mut_ptr
    _ = nvenc_abi_libc.c_memset(p, 0_i32, SZ_LOCK_IN)
    ffi.write_u32!(p, OFF_LOCK_IN_VER, VER_LOCK_IN)
    ffi.write_u64!(p, OFF_LOCK_IN_BUF, ffi.ptr_to_u64(input_buf))
  end
end

pub def write_pic_params!(
  mut buf: Array[UInt8],
  w: UInt16,
  h: UInt16,
  pitch: UInt32,
  pic_flags: UInt32,
  frame_idx: UInt32,
  timestamp_us: UInt64,
  input_buf: RawPtr,
  bs_buf: RawPtr,
  buf_fmt: UInt32
)
  trusted(reason: "zero and populate 3360B NV_ENC_PIC_PARAMS") do
    p = buf.as_mut_ptr
    _ = nvenc_abi_libc.c_memset(p, 0_i32, SZ_PIC_PARAMS)
    ffi.write_u32!(p, OFF_PIC_VER, VER_PIC_PARAMS)
    ffi.write_u32!(p, OFF_PIC_W, w.to_u32)
    ffi.write_u32!(p, OFF_PIC_H, h.to_u32)
    ffi.write_u32!(p, OFF_PIC_PITCH, pitch)
    ffi.write_u32!(p, OFF_PIC_FLAGS, pic_flags)
    ffi.write_u32!(p, OFF_PIC_FRAME_IDX, frame_idx)
    ffi.write_u64!(p, OFF_PIC_TIMESTAMP, timestamp_us)
    ffi.write_u64!(p, OFF_PIC_INPUT_BUF, ffi.ptr_to_u64(input_buf))
    ffi.write_u64!(p, OFF_PIC_OUTPUT_BS, ffi.ptr_to_u64(bs_buf))
    ffi.write_u32!(p, OFF_PIC_BUF_FMT, buf_fmt)
    ffi.write_u32!(p, OFF_PIC_STRUCT, 1_u32)
  end
end

pub def write_lock_bitstream!(mut buf: Array[UInt8], bs_buf: RawPtr)
  trusted(reason: "zero and populate 1552B NV_ENC_LOCK_BITSTREAM") do
    p = buf.as_mut_ptr
    _ = nvenc_abi_libc.c_memset(p, 0_i32, SZ_LOCK_BS)
    ffi.write_u32!(p, OFF_LOCK_BS_VER, VER_LOCK_BS)
    ffi.write_u64!(p, OFF_LOCK_BS_BUF, ffi.ptr_to_u64(bs_buf))
  end
end

pub def write_cuda_memcpy2d!(
  mut buf: Array[UInt8],
  src_host: RawPtr,
  src_stride: UInt64,
  dst_dev: UInt64,
  dst_pitch: UInt64,
  row_bytes: UInt64,
  height: UInt64
)
  trusted(reason: "zero and populate 128B CUDA_MEMCPY2D host->device descriptor") do
    cp = buf.as_mut_ptr
    _ = nvenc_abi_libc.c_memset(cp, 0_i32, SZ_CU_COPY2D)
    ffi.write_u32!(cp, OFF_C2D_SRC_MEM_TYPE, CU_MEMORYTYPE_HOST)
    ffi.write_u64!(cp, OFF_C2D_SRC_HOST, ffi.ptr_to_u64(src_host))
    ffi.write_u64!(cp, OFF_C2D_SRC_PITCH, src_stride)
    ffi.write_u32!(cp, OFF_C2D_DST_MEM_TYPE, CU_MEMORYTYPE_DEVICE)
    ffi.write_u64!(cp, OFF_C2D_DST_DEV, dst_dev)
    ffi.write_u64!(cp, OFF_C2D_DST_PITCH, dst_pitch)
    ffi.write_u64!(cp, OFF_C2D_WIDTH_BYTES, row_bytes)
    ffi.write_u64!(cp, OFF_C2D_HEIGHT, height)
  end
end

pub def write_cuda_ext_mem_handle!(mut buf: Array[UInt8], dup_fd: Int32, alloc_size: UInt64, flags: UInt32)
  trusted(reason: "populate 104B CUDA_EXTERNAL_MEMORY_HANDLE_DESC(OPAQUE_FD)") do
    p = buf.as_mut_ptr
    ffi.write_u32!(p, OFF_EXT_H_TYPE, CU_EXT_MEM_HANDLE_OPAQUE_FD)
    ffi.write_u32!(p, OFF_EXT_H_FD, dup_fd.to_u32)
    ffi.write_u64!(p, OFF_EXT_H_SIZE, alloc_size)
    ffi.write_u32!(p, OFF_EXT_H_FLAGS, flags)
  end
end

pub def write_cuda_ext_mem_buf!(mut buf: Array[UInt8], offset: UInt64, size: UInt64)
  trusted(reason: "populate 96B CUDA_EXTERNAL_MEMORY_BUFFER_DESC") do
    bp = buf.as_mut_ptr
    ffi.write_u64!(bp, OFF_EXT_B_OFFSET, offset)
    ffi.write_u64!(bp, OFF_EXT_B_SIZE, size)
    ffi.write_u32!(bp, OFF_EXT_B_FLAGS, 0_u32)
  end
end

pub def write_cuda_ext_mem_mip!(mut buf: Array[UInt8], offset: UInt64, width: UInt32, height: UInt32)
  trusted(reason: "populate 120B CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC") do
    mp = buf.as_mut_ptr
    ffi.write_u64!(mp, OFF_EXT_M_OFFSET, offset)
    ffi.write_u64!(mp, OFF_EXT_M_WIDTH, width.to_u64)
    ffi.write_u64!(mp, OFF_EXT_M_HEIGHT, height.to_u64)
    ffi.write_u64!(mp, OFF_EXT_M_DEPTH, 0_u64)
    ffi.write_u32!(mp, OFF_EXT_M_FORMAT, CU_AD_FORMAT_UNSIGNED_INT8)
    ffi.write_u32!(mp, OFF_EXT_M_CHANNELS, 4_u32)
    ffi.write_u32!(mp, OFF_EXT_M_FLAGS, CUDA_ARRAY3D_COLOR_ATTACHMENT)
    ffi.write_u32!(mp, OFF_EXT_M_LEVELS, 1_u32)
  end
end
