# InfiniGPU Wire Protocol — Zero-Overhead Debug Tracing & Human-Readable Error Decoders
# Owns:    INFINIGPU_DEBUG bitmask parsing, zero-alloc name decoders, structured error formatters
# Flow:    infinigpu-host / infinigpu-proto callers -> debug_trace -> stderr diagnostics (when enabled/on error)
# Failure: total/infallible; unknown numeric codes degrade cleanly to "UNKNOWN" without panicking
# Debug:   Set INFINIGPU_DEBUG=1|all|auth,video,input,hprs,net once at startup (cached UInt32 bitmask)

module InfiniGpuDebugTrace

import std.os as os
import frame as frame

# ============================================================================
# Startup-Cached Debug Category Bitmask (1 predicted branch = ~0 ns when 0)
# ============================================================================

pub const TRACE_NONE: UInt32  = 0_u32
pub const TRACE_AUTH: UInt32  = 1_u32
pub const TRACE_VIDEO: UInt32 = 2_u32
pub const TRACE_INPUT: UInt32 = 4_u32
pub const TRACE_HPRS: UInt32  = 8_u32
pub const TRACE_NET: UInt32   = 16_u32
pub const TRACE_ALL: UInt32   = 31_u32

pub verified total def sanitize_debug_flags(raw_flags: UInt32) -> res: UInt32
  ensures res == (raw_flags & 31_u32)
  ensures res <= 31_u32

  raw_flags & 31_u32
end

pub verified total def trace_enabled?(flags: UInt32, cat: UInt32) -> res: Bool
  ensures res == (((flags & 31_u32) & cat) != 0_u32)
  ensures (flags == 0_u32 ==> !res)

  ((flags & 31_u32) & cat) != 0_u32
end

def match_debug_token(tok: StrView) -> UInt32
  t = tok.trim.downcase
  if t == "1" || t == "all" || t == "true" || t == "*"
    TRACE_ALL
  elsif t == "auth"
    TRACE_AUTH
  elsif t == "video" || t == "nvenc" || t == "encode"
    TRACE_VIDEO
  elsif t == "input"
    TRACE_INPUT
  elsif t == "hprs" || t == "present"
    TRACE_HPRS
  elsif t == "net" || t == "tcp" || t == "tls"
    TRACE_NET
  else
    TRACE_NONE
  end
end

# Parses an INFINIGPU_DEBUG env string once at startup into a cached UInt32 bitmask.
pub def parse_debug_flags(raw: StrView) -> UInt32
  trimmed = raw.trim
  return TRACE_NONE if trimmed.byte_len == 0
  mut mask: UInt32 = TRACE_NONE
  mut start: Int64 = 0
  n = trimmed.byte_len
  while start < n
    mut end_i = start
    while end_i < n && trimmed[end_i] != 44_u8 # ','
      end_i += 1
    end
    seg = trimmed.slice_bytes(start, end_i)
    mask = mask | match_debug_token(seg)
    start = end_i + 1
  end
  sanitize_debug_flags(mask)
end

# Loads and parses INFINIGPU_DEBUG once at process startup.
pub def load_debug_flags_from_env -> UInt32
  match os.env("INFINIGPU_DEBUG")
  when Some(v) then parse_debug_flags(v)
  when None    then TRACE_NONE
  end
end

# ============================================================================
# Human-Readable Protocol, Codec, NVENC & CUDA Status Decoders (Zero Heap)
# ============================================================================

pub def msg_type_name(m: frame.MsgType) -> StrView
  match m
  when frame.MsgType::AuthHello          then "AuthHello"
  when frame.MsgType::AuthAck            then "AuthAck"
  when frame.MsgType::VideoFrame         then "VideoFrame"
  when frame.MsgType::AudioPacket        then "AudioPacket"
  when frame.MsgType::CursorShape        then "CursorShape"
  when frame.MsgType::ClipboardUpdate    then "ClipboardUpdate"
  when frame.MsgType::ClipboardData      then "ClipboardData"
  when frame.MsgType::MonitorLayout      then "MonitorLayout"
  when frame.MsgType::InputEvent         then "InputEvent"
  when frame.MsgType::AudioInPacket      then "AudioInPacket"
  when frame.MsgType::BitrateFeedback    then "BitrateFeedback"
  when frame.MsgType::GpuRpcRequest      then "GpuRpcRequest"
  when frame.MsgType::GpuRpcResponse     then "GpuRpcResponse"
  when frame.MsgType::VramReclaimRequest then "VramReclaimRequest"
  when frame.MsgType::VramReclaimAck     then "VramReclaimAck"
  when frame.MsgType::GpuVkBinReq        then "GpuVkBinReq"
  when frame.MsgType::GpuVkBinResp       then "GpuVkBinResp"
  when frame.MsgType::CudaRpcReq         then "CudaRpcReq"
  when frame.MsgType::CudaRpcResp        then "CudaRpcResp"
  when frame.MsgType::Ping               then "Ping"
  when frame.MsgType::Pong               then "Pong"
  when frame.MsgType::FileTransferStart  then "FileTransferStart"
  when frame.MsgType::FileTransferChunk  then "FileTransferChunk"
  when frame.MsgType::FileTransferEnd    then "FileTransferEnd"
  when frame.MsgType::FileTransferAck    then "FileTransferAck"
  when frame.MsgType::FileTransferCancel then "FileTransferCancel"
  when frame.MsgType::UsbRedirControl    then "UsbRedirControl"
  when frame.MsgType::UsbRedirData       then "UsbRedirData"
  end
end

pub def msg_type_byte_name(tag: UInt8) -> StrView
  match tag
  when 0x01_u8 then "AuthHello"
  when 0x02_u8 then "AuthAck"
  when 0x10_u8 then "VideoFrame"
  when 0x11_u8 then "AudioPacket"
  when 0x12_u8 then "CursorShape"
  when 0x13_u8 then "ClipboardUpdate"
  when 0x14_u8 then "ClipboardData"
  when 0x15_u8 then "MonitorLayout"
  when 0x20_u8 then "InputEvent"
  when 0x21_u8 then "AudioInPacket"
  when 0x22_u8 then "BitrateFeedback"
  when 0x30_u8 then "GpuRpcRequest"
  when 0x31_u8 then "GpuRpcResponse"
  when 0x32_u8 then "VramReclaimRequest"
  when 0x33_u8 then "VramReclaimAck"
  when 0x34_u8 then "GpuVkBinReq"
  when 0x35_u8 then "GpuVkBinResp"
  when 0x36_u8 then "CudaRpcReq"
  when 0x37_u8 then "CudaRpcResp"
  when 0x40_u8 then "Ping"
  when 0x41_u8 then "Pong"
  when 0x50_u8 then "FileTransferStart"
  when 0x51_u8 then "FileTransferChunk"
  when 0x52_u8 then "FileTransferEnd"
  when 0x53_u8 then "FileTransferAck"
  when 0x54_u8 then "FileTransferCancel"
  when 0x60_u8 then "UsbRedirControl"
  when 0x61_u8 then "UsbRedirData"
  when _       then "UnknownMsgType"
  end
end

pub def codec_name(c: frame.VideoCodec) -> StrView
  match c
  when frame.VideoCodec::H264    then "H264"
  when frame.VideoCodec::Hevc    then "HEVC"
  when frame.VideoCodec::RawBgra then "RawBGRA"
  when frame.VideoCodec::Av1     then "AV1"
  end
end

pub def audio_codec_name(c: frame.AudioCodec) -> StrView
  match c
  when frame.AudioCodec::PcmS16Le then "PCM_S16LE"
  when frame.AudioCodec::Opus     then "Opus"
  end
end

pub def client_kind_name(k: frame.ClientKind) -> StrView
  match k
  when frame.ClientKind::Viewer     then "viewer"
  when frame.ClientKind::GuestIcd   then "guest_icd"
  when frame.ClientKind::GuestAgent then "guest_agent"
  end
end

pub def nvenc_status_name(st: UInt32) -> StrView
  match st
  when 0_u32  then "NV_ENC_SUCCESS"
  when 1_u32  then "NV_ENC_ERR_NO_ENCODE_DEVICE"
  when 2_u32  then "NV_ENC_ERR_UNSUPPORTED_DEVICE"
  when 3_u32  then "NV_ENC_ERR_INVALID_ENCODERDEVICE"
  when 4_u32  then "NV_ENC_ERR_INVALID_DEVICE"
  when 5_u32  then "NV_ENC_ERR_DEVICE_NOT_EXIST"
  when 6_u32  then "NV_ENC_ERR_INVALID_PTR"
  when 7_u32  then "NV_ENC_ERR_INVALID_EVENT"
  when 8_u32  then "NV_ENC_ERR_INVALID_PARAM"
  when 9_u32  then "NV_ENC_ERR_INVALID_CALL"
  when 10_u32 then "NV_ENC_ERR_OUT_OF_MEMORY"
  when 11_u32 then "NV_ENC_ERR_ENCODER_NOT_INITIALIZED"
  when 12_u32 then "NV_ENC_ERR_UNSUPPORTED_PARAM"
  when 13_u32 then "NV_ENC_ERR_LOCK_BUSY"
  when 14_u32 then "NV_ENC_ERR_NOT_ENOUGH_BUFFER"
  when 15_u32 then "NV_ENC_ERR_INVALID_VERSION"
  when 16_u32 then "NV_ENC_ERR_MAP_FAILED"
  when 17_u32 then "NV_ENC_ERR_NEED_MORE_INPUT"
  when 18_u32 then "NV_ENC_ERR_ENCODER_BUSY"
  when 19_u32 then "NV_ENC_ERR_EVENT_NOT_REGISTERD"
  when 20_u32 then "NV_ENC_ERR_GENERIC"
  when 21_u32 then "NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY"
  when 22_u32 then "NV_ENC_ERR_UNIMPLEMENTED"
  when 23_u32 then "NV_ENC_ERR_RESOURCE_REGISTER_FAILED"
  when 24_u32 then "NV_ENC_ERR_RESOURCE_NOT_REGISTERED"
  when 25_u32 then "NV_ENC_ERR_RESOURCE_NOT_MAPPED"
  when 26_u32 then "NV_ENC_ERR_NEED_MORE_OUTPUT"
  when _      then "NV_ENC_ERR_UNKNOWN"
  end
end

pub def cu_result_name(rc: UInt32) -> StrView
  match rc
  when 0_u32   then "CUDA_SUCCESS"
  when 1_u32   then "CUDA_ERROR_INVALID_VALUE"
  when 2_u32   then "CUDA_ERROR_OUT_OF_MEMORY"
  when 3_u32   then "CUDA_ERROR_NOT_INITIALIZED"
  when 4_u32   then "CUDA_ERROR_DEINITIALIZED"
  when 100_u32 then "CUDA_ERROR_NO_DEVICE"
  when 101_u32 then "CUDA_ERROR_INVALID_DEVICE"
  when 200_u32 then "CUDA_ERROR_INVALID_IMAGE"
  when 201_u32 then "CUDA_ERROR_INVALID_CONTEXT"
  when 205_u32 then "CUDA_ERROR_MAP_FAILED"
  when 206_u32 then "CUDA_ERROR_UNMAP_FAILED"
  when 209_u32 then "CUDA_ERROR_NO_BINARY_FOR_GPU"
  when 300_u32 then "CUDA_ERROR_INVALID_SOURCE"
  when 301_u32 then "CUDA_ERROR_FILE_NOT_FOUND"
  when 400_u32 then "CUDA_ERROR_INVALID_HANDLE"
  when 500_u32 then "CUDA_ERROR_NOT_FOUND"
  when 600_u32 then "CUDA_ERROR_NOT_READY"
  when 700_u32 then "CUDA_ERROR_ILLEGAL_ADDRESS"
  when 701_u32 then "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES"
  when 719_u32 then "CUDA_ERROR_LAUNCH_FAILED"
  when 801_u32 then "CUDA_ERROR_NOT_SUPPORTED"
  when 999_u32 then "CUDA_ERROR_UNKNOWN"
  when _       then "CUDA_ERROR_OTHER"
  end
end

# ============================================================================
# Structured Error & Conditional Trace Formatting
# ============================================================================

pub def format_error_ctx(stage: StrView, detail: StrView) -> String
  "[ERROR] infinigpu [stage=#{stage}]: #{detail}"
end

pub def format_host_error(
  vm_id: StrView,
  sess_id: StrView,
  stage: StrView,
  detail: StrView
) -> String
  "[ERROR] infinigpu-host [vm=#{vm_id} sess=#{sess_id} stage=#{stage}]: #{detail}"
end

pub def log_error_ctx(stage: StrView, detail: StrView)
  eputs format_error_ctx(stage, detail)
end

pub def log_host_error(
  vm_id: StrView,
  sess_id: StrView,
  stage: StrView,
  detail: StrView
)
  eputs format_host_error(vm_id, sess_id, stage, detail)
end

# Zero-allocation fast path when `trace_enabled?(flags, cat)` is false.
pub def trace_log(flags: UInt32, cat: UInt32, stage: StrView, detail: StrView)
  return if !trace_enabled?(flags, cat)
  eputs "[TRACE] infinigpu [stage=#{stage}]: #{detail}"
end
