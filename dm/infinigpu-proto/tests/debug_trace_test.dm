# Tests for `infinigpu_proto.debug_trace` — INFINIGPU_DEBUG parsing, decoders, and formatters.

module DebugTraceTest

import frame as frame
import debug_trace as dbg

def test_parse_debug_flags_and_bitmask
  assert dbg.parse_debug_flags("") == dbg.TRACE_NONE
  assert dbg.parse_debug_flags("0") == dbg.TRACE_NONE
  assert dbg.parse_debug_flags("1") == dbg.TRACE_ALL
  assert dbg.parse_debug_flags("all") == dbg.TRACE_ALL
  assert dbg.parse_debug_flags("TRUE") == dbg.TRACE_ALL
  assert dbg.parse_debug_flags("auth,video") == (dbg.TRACE_AUTH | dbg.TRACE_VIDEO)
  assert dbg.parse_debug_flags(" input , hprs , net ") == (dbg.TRACE_INPUT | dbg.TRACE_HPRS | dbg.TRACE_NET)
  assert dbg.parse_debug_flags("nvenc,tls") == (dbg.TRACE_VIDEO | dbg.TRACE_NET)
  assert dbg.parse_debug_flags("unknown_flag") == dbg.TRACE_NONE
  assert dbg.sanitize_debug_flags(0xFFFF_u32) == dbg.TRACE_ALL
  assert !dbg.trace_enabled?(dbg.TRACE_NONE, dbg.TRACE_VIDEO)
  assert dbg.trace_enabled?(dbg.TRACE_VIDEO | dbg.TRACE_HPRS, dbg.TRACE_HPRS)
  assert !dbg.trace_enabled?(dbg.TRACE_VIDEO, dbg.TRACE_AUTH)
  _ = dbg.load_debug_flags_from_env
end

def test_human_readable_protocol_nvenc_and_cuda_decoders
  assert dbg.msg_type_name(frame.MsgType::AuthHello) == "AuthHello"
  assert dbg.msg_type_name(frame.MsgType::VideoFrame) == "VideoFrame"
  assert dbg.msg_type_name(frame.MsgType::BitrateFeedback) == "BitrateFeedback"
  assert dbg.msg_type_name(frame.MsgType::CudaRpcReq) == "CudaRpcReq"
  assert dbg.msg_type_name(frame.MsgType::UsbRedirData) == "UsbRedirData"
  assert dbg.msg_type_byte_name(frame.MSG_PING) == "Ping"
  assert dbg.msg_type_byte_name(0xFF_u8) == "UnknownMsgType"

  assert dbg.codec_name(frame.VideoCodec::H264) == "H264"
  assert dbg.codec_name(frame.VideoCodec::Hevc) == "HEVC"
  assert dbg.codec_name(frame.VideoCodec::RawBgra) == "RawBGRA"
  assert dbg.codec_name(frame.VideoCodec::Av1) == "AV1"
  assert dbg.audio_codec_name(frame.AudioCodec::PcmS16Le) == "PCM_S16LE"
  assert dbg.audio_codec_name(frame.AudioCodec::Opus) == "Opus"
  assert dbg.client_kind_name(frame.ClientKind::Viewer) == "viewer"
  assert dbg.client_kind_name(frame.ClientKind::GuestIcd) == "guest_icd"
  assert dbg.client_kind_name(frame.ClientKind::GuestAgent) == "guest_agent"

  assert dbg.nvenc_status_name(0_u32) == "NV_ENC_SUCCESS"
  assert dbg.nvenc_status_name(8_u32) == "NV_ENC_ERR_INVALID_PARAM"
  assert dbg.nvenc_status_name(10_u32) == "NV_ENC_ERR_OUT_OF_MEMORY"
  assert dbg.nvenc_status_name(17_u32) == "NV_ENC_ERR_NEED_MORE_INPUT"
  assert dbg.nvenc_status_name(999_u32) == "NV_ENC_ERR_UNKNOWN"

  assert dbg.cu_result_name(0_u32) == "CUDA_SUCCESS"
  assert dbg.cu_result_name(2_u32) == "CUDA_ERROR_OUT_OF_MEMORY"
  assert dbg.cu_result_name(100_u32) == "CUDA_ERROR_NO_DEVICE"
  assert dbg.cu_result_name(700_u32) == "CUDA_ERROR_ILLEGAL_ADDRESS"
  assert dbg.cu_result_name(801_u32) == "CUDA_ERROR_NOT_SUPPORTED"
  assert dbg.cu_result_name(12345_u32) == "CUDA_ERROR_OTHER"
end

def test_structured_error_formatters_and_gated_trace_logging
  e1 = dbg.format_error_ctx("nvenc_encode", "st=8 (NV_ENC_ERR_INVALID_PARAM)")
  assert e1 == "[ERROR] infinigpu [stage=nvenc_encode]: st=8 (NV_ENC_ERR_INVALID_PARAM)"
  e2 = dbg.format_host_error("vm-1", "sess-000001", "hprs_import", "rc=2 (CUDA_ERROR_OUT_OF_MEMORY)")
  assert e2 == "[ERROR] infinigpu-host [vm=vm-1 sess=sess-000001 stage=hprs_import]: rc=2 (CUDA_ERROR_OUT_OF_MEMORY)"
  dbg.trace_log(dbg.TRACE_NONE, dbg.TRACE_VIDEO, "test", "suppressed")
  dbg.log_error_ctx("self_test", "ok")
  dbg.log_host_error("vm-test", "sess-0", "self_test", "ok")
end

def main -> Int64
  test_parse_debug_flags_and_bitmask
  test_human_readable_protocol_nvenc_and_cuda_decoders
  test_structured_error_formatters_and_gated_trace_logging
  0
end
