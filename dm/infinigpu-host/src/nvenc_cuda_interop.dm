# InfiniGPU Host — Dynamic CUDA/NVENC API Tables & Multi-Vendor VA-API/x264 Fallback Encoder
# Owns:    `EncodedVideoOutput`, `LockedNvencBitstream`, `HprsImportedSlot`, `CudaApiTable`, `NvencApiTable`, `FfmpegFallbackEncoder`.
# Flow:    nvenc_ffi -> nvenc_cuda_interop.{load_cuda_api_table, load_nvenc_api_table, FfmpegFallbackEncoder}
# Failure: Missing NVIDIA libs cleanly fail `load_cuda_api_table`, letting `LiveVideoEncoder` fall back to VA-API/x264.
# Debug:   INFINIGPU_DEBUG=video; CUDA/NVENC symbol & driver errors include `cu_result_name`/`nvenc_status_name`.

module InfiniGpuHostNvencCudaInterop

import std.os.ffi as ffi
import std.os.process as process
import std.os.sys as sys
import std.os.time as time
import infinigpu_proto.frame as frame
import infinigpu_proto.debug_trace as dtrace
import vram_budget as vram
import gpu_discovery as gpudisc
import nvenc_abi as abi

extern_spec("nvenc_dl")
  def c_dlopen(filename: ffi.CStr, flags: Int32) -> RawPtr as "dlopen"
  def c_dlsym(handle: RawPtr, symbol: ffi.CStr) -> RawPtr as "dlsym"
  def c_dlclose(handle: RawPtr) -> Int32 as "dlclose"
  def c_write(fd: Int32, buf: RawPtr, len: Size) -> Int64 as "write"
  def c_read(fd: Int32, buf: RawPtr, len: Size) -> Int64 as "read"
  def c_signal(sig: Int32, handler: UInt64) -> UInt64 as "signal"
end

const RTLD_LAZY_LOCAL: Int32 = 1_i32 # RTLD_LAZY (1) | RTLD_LOCAL (0)
const POSIX_SIGPIPE: Int32 = 13_i32
const POSIX_SIG_IGN: UInt64 = 1_u64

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

pub struct HprsImportedSlot
  surface_id: UInt64
  image_index: UInt32
  dmabuf_fd: Int32
  reg_generation: UInt64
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

pub verified total def hprs_slot_cache_hit?(
  cached_surf: UInt64,
  cached_img: UInt32,
  cached_fd: Int32,
  cached_gen: UInt64,
  cached_w: UInt32,
  cached_h: UInt32,
  req_surf: UInt64,
  req_img: UInt32,
  req_fd: Int32,
  req_gen: UInt64,
  req_w: UInt32,
  req_h: UInt32
) -> res: Bool
  ensures (cached_gen != req_gen ==> res == false)
  ensures (cached_fd != req_fd ==> res == false)
  ensures (cached_surf != req_surf ==> res == false)

  cached_surf == req_surf && cached_img == req_img && cached_fd == req_fd && cached_gen == req_gen && cached_w == req_w && cached_h == req_h
end

pub struct CudaApiTable
  fn_init: RawPtr
  fn_dev_cnt: RawPtr
  fn_dev_get: RawPtr
  fn_pri_ret: RawPtr
  fn_pri_rel: RawPtr
  fn_ctx_push: RawPtr
  fn_ctx_pop: RawPtr
  fn_mem_alloc_pitch: RawPtr
  fn_mem_free: RawPtr
  fn_host_register: RawPtr
  fn_host_unregister: RawPtr
  fn_memcpy_2d_async: RawPtr
  fn_memcpy_dtoh: RawPtr
  fn_stream_create: RawPtr
  fn_stream_sync: RawPtr
  fn_stream_destroy: RawPtr
  fn_import_ext_mem: RawPtr
  fn_destroy_ext_mem: RawPtr
  fn_ext_mem_get_buf: RawPtr
  fn_ext_mem_get_mip: RawPtr
  fn_mip_get_level: RawPtr
  fn_mip_destroy: RawPtr
end

pub struct NvencApiTable
  fn_open_ex: RawPtr
  fn_get_preset: RawPtr
  fn_init_enc: RawPtr
  fn_reconfigure: RawPtr
  fn_create_in: RawPtr
  fn_destroy_in: RawPtr
  fn_create_bs: RawPtr
  fn_destroy_bs: RawPtr
  fn_lock_in: RawPtr
  fn_unlock_in: RawPtr
  fn_map_res: RawPtr
  fn_unmap_res: RawPtr
  fn_reg_res: RawPtr
  fn_unreg_res: RawPtr
  fn_set_streams: RawPtr
  fn_encode_pic: RawPtr
  fn_lock_bs: RawPtr
  fn_unlock_bs: RawPtr
  fn_destroy_enc: RawPtr
end

pub def empty_cuda_api -> CudaApiTable
  CudaApiTable.new(
    fn_init: Ffi.null, fn_dev_cnt: Ffi.null, fn_dev_get: Ffi.null,
    fn_pri_ret: Ffi.null, fn_pri_rel: Ffi.null, fn_ctx_push: Ffi.null, fn_ctx_pop: Ffi.null,
    fn_mem_alloc_pitch: Ffi.null, fn_mem_free: Ffi.null, fn_host_register: Ffi.null, fn_host_unregister: Ffi.null,
    fn_memcpy_2d_async: Ffi.null, fn_memcpy_dtoh: Ffi.null, fn_stream_create: Ffi.null, fn_stream_sync: Ffi.null, fn_stream_destroy: Ffi.null,
    fn_import_ext_mem: Ffi.null, fn_destroy_ext_mem: Ffi.null, fn_ext_mem_get_buf: Ffi.null,
    fn_ext_mem_get_mip: Ffi.null, fn_mip_get_level: Ffi.null, fn_mip_destroy: Ffi.null
  )
end

pub def empty_nvenc_api -> NvencApiTable
  NvencApiTable.new(
    fn_open_ex: Ffi.null, fn_get_preset: Ffi.null, fn_init_enc: Ffi.null, fn_reconfigure: Ffi.null,
    fn_create_in: Ffi.null, fn_destroy_in: Ffi.null, fn_create_bs: Ffi.null, fn_destroy_bs: Ffi.null,
    fn_lock_in: Ffi.null, fn_unlock_in: Ffi.null, fn_map_res: Ffi.null, fn_unmap_res: Ffi.null,
    fn_reg_res: Ffi.null, fn_unreg_res: Ffi.null, fn_set_streams: Ffi.null, fn_encode_pic: Ffi.null,
    fn_lock_bs: Ffi.null, fn_unlock_bs: Ffi.null, fn_destroy_enc: Ffi.null
  )
end

def dlsym_any(lib: RawPtr, name1: StrView, name2: StrView) -> RawPtr
  s1 = name1.to_string
  p1 = trusted(reason: "dlsym primary CUDA/NVENC symbol") do nvenc_dl.c_dlsym(lib, s1.as_cstr) end
  return p1 if !ffi.null?(p1) || name2.byte_len == 0
  s2 = name2.to_string
  trusted(reason: "dlsym fallback unversioned CUDA symbol") do nvenc_dl.c_dlsym(lib, s2.as_cstr) end
end

def read_vtable_ptr(fn_list: Array[UInt8], off: UInt64) -> RawPtr
  trusted(reason: "read function pointer from 2552B NV_ENCODE_API_FUNCTION_LIST") do
    ffi.u64_to_ptr(ffi.read_u64(fn_list.as_ptr, off))
  end
end

pub def dlopen_cuda_only -> Result[RawPtr, String]
  cuda_so = "libcuda.so.1"
  cuda_lib = trusted(reason: "dlopen libcuda.so.1 lazily for HPRS surface readback") do
    nvenc_dl.c_dlopen(cuda_so.as_cstr, RTLD_LAZY_LOCAL)
  end
  return Err("libcuda.so.1 unavailable") if ffi.null?(cuda_lib)
  Ok(cuda_lib)
end

pub def dlopen_cuda_and_nvenc -> Result[(RawPtr, RawPtr), String]
  cuda_so = "libcuda.so.1"
  cuda_lib = trusted(reason: "dlopen libcuda.so.1 lazily without compile-time NVIDIA dependency") do
    nvenc_dl.c_dlopen(cuda_so.as_cstr, RTLD_LAZY_LOCAL)
  end
  return Err("libcuda.so.1 unavailable") if ffi.null?(cuda_lib)
  nvenc_so = "libnvidia-encode.so.1"
  nvenc_lib = trusted(reason: "dlopen libnvidia-encode.so.1 lazily") do
    nvenc_dl.c_dlopen(nvenc_so.as_cstr, RTLD_LAZY_LOCAL)
  end
  if ffi.null?(nvenc_lib)
    trusted(reason: "dlclose cuda_lib on nvenc dlopen failure") do _ = nvenc_dl.c_dlclose(cuda_lib) end
    return Err("libnvidia-encode.so.1 unavailable")
  end
  Ok((cuda_lib, nvenc_lib))
end

pub def dlclose_handle!(h: RawPtr)
  if !ffi.null?(h)
    trusted(reason: "dlclose dynamic library handle once") do _ = nvenc_dl.c_dlclose(h) end
  end
end

pub def resolve_cuda_api(cuda_lib: RawPtr) -> Result[CudaApiTable, String]
  t = CudaApiTable.new(
    fn_init: dlsym_any(cuda_lib, "cuInit", ""),
    fn_dev_cnt: dlsym_any(cuda_lib, "cuDeviceGetCount", ""),
    fn_dev_get: dlsym_any(cuda_lib, "cuDeviceGet", ""),
    fn_pri_ret: dlsym_any(cuda_lib, "cuDevicePrimaryCtxRetain", ""),
    fn_pri_rel: dlsym_any(cuda_lib, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease"),
    fn_ctx_push: dlsym_any(cuda_lib, "cuCtxPushCurrent_v2", "cuCtxPushCurrent"),
    fn_ctx_pop: dlsym_any(cuda_lib, "cuCtxPopCurrent_v2", "cuCtxPopCurrent"),
    fn_mem_alloc_pitch: dlsym_any(cuda_lib, "cuMemAllocPitch_v2", "cuMemAllocPitch"),
    fn_mem_free: dlsym_any(cuda_lib, "cuMemFree_v2", "cuMemFree"),
    fn_host_register: dlsym_any(cuda_lib, "cuMemHostRegister_v2", "cuMemHostRegister"),
    fn_host_unregister: dlsym_any(cuda_lib, "cuMemHostUnregister", ""),
    fn_memcpy_2d_async: dlsym_any(cuda_lib, "cuMemcpy2DAsync_v2", "cuMemcpy2DAsync"),
    fn_memcpy_dtoh: dlsym_any(cuda_lib, "cuMemcpyDtoH_v2", "cuMemcpyDtoH"),
    fn_stream_create: dlsym_any(cuda_lib, "cuStreamCreate", ""),
    fn_stream_sync: dlsym_any(cuda_lib, "cuStreamSynchronize", ""),
    fn_stream_destroy: dlsym_any(cuda_lib, "cuStreamDestroy_v2", "cuStreamDestroy"),
    fn_import_ext_mem: dlsym_any(cuda_lib, "cuImportExternalMemory", ""),
    fn_destroy_ext_mem: dlsym_any(cuda_lib, "cuDestroyExternalMemory", ""),
    fn_ext_mem_get_buf: dlsym_any(cuda_lib, "cuExternalMemoryGetMappedBuffer", ""),
    fn_ext_mem_get_mip: dlsym_any(cuda_lib, "cuExternalMemoryGetMappedMipmappedArray", ""),
    fn_mip_get_level: dlsym_any(cuda_lib, "cuMipmappedArrayGetLevel", ""),
    fn_mip_destroy: dlsym_any(cuda_lib, "cuMipmappedArrayDestroy", "")
  )
  if ffi.null?(t.fn_init) || ffi.null?(t.fn_dev_cnt) || ffi.null?(t.fn_dev_get) ||
     ffi.null?(t.fn_pri_ret) || ffi.null?(t.fn_pri_rel) || ffi.null?(t.fn_ctx_push) || ffi.null?(t.fn_ctx_pop)
    return Err("missing required libcuda.so.1 symbol")
  end
  Ok(t)
end

pub def retain_cuda_primary_ctx(cu: CudaApiTable, gpu_index: UInt32) -> Result[(Int32, RawPtr), String]
  rc_init = trusted(reason: "indirect call cuInit(0)") do Ffi.call[Int32](cu.fn_init, 0_u32) end
  if rc_init != 0_i32
    return Err("cuInit failed: rc=#{rc_init} (#{dtrace.cu_result_name(rc_init.to_u32)})")
  end
  mut dev_cnt: FixedArray[Int32, 1] = FixedArray.filled(0_i32)
  rc_cnt = trusted(reason: "indirect call cuDeviceGetCount") do Ffi.call[Int32](cu.fn_dev_cnt, dev_cnt.as_mut_ptr) end
  return Err("no CUDA devices available (rc=#{rc_cnt} #{dtrace.cu_result_name(rc_cnt.to_u32)})") if rc_cnt != 0_i32 || dev_cnt[0] <= 0_i32
  ord = if gpu_index.to_i32 < dev_cnt[0] then gpu_index.to_i32 else 0_i32 end

  mut cu_dev_arr: FixedArray[Int32, 1] = FixedArray.filled(0_i32)
  rc_dev = trusted(reason: "indirect call cuDeviceGet") do Ffi.call[Int32](cu.fn_dev_get, cu_dev_arr.as_mut_ptr, ord) end
  if rc_dev != 0_i32
    return Err("cuDeviceGet(#{ord}) failed: rc=#{rc_dev} (#{dtrace.cu_result_name(rc_dev.to_u32)})")
  end
  cu_dev = cu_dev_arr[0]
  mut cu_ctx_arr: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
  rc_ret = trusted(reason: "indirect call cuDevicePrimaryCtxRetain") do Ffi.call[Int32](cu.fn_pri_ret, cu_ctx_arr.as_mut_ptr, cu_dev) end
  if rc_ret != 0_i32 || cu_ctx_arr[0] == 0_u64
    return Err("cuDevicePrimaryCtxRetain failed: rc=#{rc_ret} (#{dtrace.cu_result_name(rc_ret.to_u32)})")
  end
  cu_ctx = trusted(reason: "cast retained CUcontext handle") do ffi.u64_to_ptr(cu_ctx_arr[0]) end
  Ok((cu_dev, cu_ctx))
end

pub def resolve_nvenc_api(nvenc_lib: RawPtr) -> Result[NvencApiTable, String]
  fn_create_inst = dlsym_any(nvenc_lib, "NvEncodeAPICreateInstance", "")
  return Err("missing NvEncodeAPICreateInstance symbol") if ffi.null?(fn_create_inst)
  mut fn_list = abi.alloc_zero_buf(abi.SZ_FN_LIST)
  trusted(reason: "write NV_ENCODE_API_FUNCTION_LIST.version") do
    ffi.write_u32!(fn_list.as_mut_ptr, 0_u64, abi.VER_FN_LIST)
  end
  st = trusted(reason: "indirect call NvEncodeAPICreateInstance") do Ffi.call[UInt32](fn_create_inst, fn_list.as_mut_ptr) end
  if st != 0_u32
    return Err("NvEncodeAPICreateInstance failed: st=#{st} (#{dtrace.nvenc_status_name(st)})")
  end
  t = NvencApiTable.new(
    fn_open_ex: read_vtable_ptr(fn_list, abi.OFF_FN_OPEN_SESSION_EX),
    fn_get_preset: read_vtable_ptr(fn_list, abi.OFF_FN_GET_PRESET_CFG_EX),
    fn_init_enc: read_vtable_ptr(fn_list, abi.OFF_FN_INIT_ENCODER),
    fn_reconfigure: read_vtable_ptr(fn_list, abi.OFF_FN_RECONFIGURE),
    fn_create_in: read_vtable_ptr(fn_list, abi.OFF_FN_CREATE_INPUT_BUF),
    fn_destroy_in: read_vtable_ptr(fn_list, abi.OFF_FN_DESTROY_INPUT_BUF),
    fn_create_bs: read_vtable_ptr(fn_list, abi.OFF_FN_CREATE_BS_BUF),
    fn_destroy_bs: read_vtable_ptr(fn_list, abi.OFF_FN_DESTROY_BS_BUF),
    fn_lock_in: read_vtable_ptr(fn_list, abi.OFF_FN_LOCK_INPUT_BUF),
    fn_unlock_in: read_vtable_ptr(fn_list, abi.OFF_FN_UNLOCK_INPUT_BUF),
    fn_map_res: read_vtable_ptr(fn_list, abi.OFF_FN_MAP_INPUT_RES),
    fn_unmap_res: read_vtable_ptr(fn_list, abi.OFF_FN_UNMAP_INPUT_RES),
    fn_reg_res: read_vtable_ptr(fn_list, abi.OFF_FN_REGISTER_RES),
    fn_unreg_res: read_vtable_ptr(fn_list, abi.OFF_FN_UNREGISTER_RES),
    fn_set_streams: read_vtable_ptr(fn_list, abi.OFF_FN_SET_IO_CUDA_STREAMS),
    fn_encode_pic: read_vtable_ptr(fn_list, abi.OFF_FN_ENCODE_PICTURE),
    fn_lock_bs: read_vtable_ptr(fn_list, abi.OFF_FN_LOCK_BITSTREAM),
    fn_unlock_bs: read_vtable_ptr(fn_list, abi.OFF_FN_UNLOCK_BITSTREAM),
    fn_destroy_enc: read_vtable_ptr(fn_list, abi.OFF_FN_DESTROY_ENCODER)
  )
  if ffi.null?(t.fn_open_ex) || ffi.null?(t.fn_get_preset) || ffi.null?(t.fn_init_enc) ||
     ffi.null?(t.fn_create_in) || ffi.null?(t.fn_create_bs) || ffi.null?(t.fn_lock_in) ||
     ffi.null?(t.fn_unlock_in) || ffi.null?(t.fn_encode_pic) || ffi.null?(t.fn_lock_bs) ||
     ffi.null?(t.fn_unlock_bs) || ffi.null?(t.fn_destroy_enc)
    return Err("incomplete NVENC 12.1 function table")
  end
  Ok(t)
end

# ============================================================================
# Real Multi-Vendor VA-API / libx264 Subprocess Fallback (AMD VCN / Intel QSV / SW)
# ============================================================================

def write_all_pipe_fd(fd: Int32, ptr: RawPtr, len: UInt64) -> Bool
  return false if fd < 0_i32 || ffi.null?(ptr)
  _ = trusted(reason: "ignore SIGPIPE so a broken ffmpeg VA-API pipe returns EPIPE instead of killing host daemon") do
    nvenc_dl.c_signal(POSIX_SIGPIPE, POSIX_SIG_IGN)
  end
  mut sent: UInt64 = 0_u64
  while sent < len
    match sys.poll_fd(fd, sys.POLLOUT | sys.POLLERR | sys.POLLHUP, 250_i32)
    when Ok(rev)
      return false if (rev & (sys.POLLERR | sys.POLLHUP)) != 0_i32 || (rev & sys.POLLOUT) == 0_i32
    when Err(_)
      return false
    end
    rem = len - sent
    chunk = if rem > 32_768_u64 then 32_768_u64 else rem end
    n = trusted(reason: "write verified raw frame chunk into ffmpeg stdin pipe with SIGPIPE ignored") do
      nvenc_dl.c_write(fd, ffi.ptr_add(ptr, sent), chunk)
    end
    return false if n <= 0
    sent = sent + n.to_u64
  end
  true
end

def read_annexb_au_pipe(fd: Int32, max_cap: UInt64) -> Array[UInt8]
  mut out = Array[UInt8].new
  return out if fd < 0_i32
  mut chunk = abi.alloc_zero_buf(65_536_u64)
  mut first_wait: Int32 = 500_i32
  for _iter in 0...128
    match sys.poll_fd(fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, first_wait)
    when Ok(revents)
      break if (revents & sys.POLLERR) != 0_i32
      if (revents & sys.POLLIN) != 0_i32
        n = trusted(reason: "read Annex-B chunk from ffmpeg stdout pipe into 64KiB buffer") do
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

def probe_gpu_vendor_and_node(gpu_index: UInt32) -> (UInt32, String)
  gpus = gpudisc.discover_host_gpus
  for i in 0_u64...gpus.size
    g = gpus[i.to_i64]
    if g.gpu_index == gpu_index
      return (g.vendor_id, g.render_node.clone)
    end
  end
  (0_u32, "")
end

pub def build_ffmpeg_encoder_args(
  use_vaapi: Bool,
  vendor_id: UInt32,
  render_node: StrView,
  w: UInt16,
  h: UInt16,
  fps: UInt16,
  codec: frame.VideoCodec,
  kbps: UInt64
) -> Array[String]
  is_hevc = match codec
  when frame.VideoCodec::Hevc then true
  when _                      then false
  end
  mut args = Array[String].new
  args.push!("-hide_banner"); args.push!("-loglevel"); args.push!("error")
  if use_vaapi && render_node.byte_len > 0
    args.push!("-vaapi_device"); args.push!(render_node.to_string)
  end
  args.push!("-f"); args.push!("rawvideo"); args.push!("-pix_fmt"); args.push!("bgra")
  args.push!("-s"); args.push!("#{w}x#{h}"); args.push!("-r"); args.push!("#{fps}")
  args.push!("-i"); args.push!("pipe:0")
  if use_vaapi && render_node.byte_len > 0
    args.push!("-vf"); args.push!("format=nv12,hwupload")
    args.push!("-c:v"); args.push!(if is_hevc then "hevc_vaapi" else "h264_vaapi" end)
    args.push!("-rc_mode"); args.push!("CBR")
    args.push!("-bf"); args.push!("0")
    args.push!("-refs"); args.push!("1")
    args.push!("-async_depth"); args.push!("1")
    args.push!("-idr_interval"); args.push!("0")
    if vendor_id == vram.PCI_VENDOR_INTEL
      args.push!("-low_power"); args.push!("1")
    end
  else
    args.push!("-vf"); args.push!("format=yuv420p")
    args.push!("-c:v"); args.push!(if is_hevc then "libx265" else "libx264" end)
    args.push!("-preset"); args.push!("ultrafast"); args.push!("-tune"); args.push!("zerolatency")
    args.push!("-bf"); args.push!("0")
    args.push!("-refs"); args.push!("1")
    if is_hevc
      args.push!("-x265-params"); args.push!("repeat-headers=1")
    else
      args.push!("-x264-params"); args.push!("repeat-headers=1:annexb=1")
    end
  end
  args.push!("-colorspace"); args.push!("bt709")
  args.push!("-color_primaries"); args.push!("bt709")
  args.push!("-color_trc"); args.push!("bt709")
  args.push!("-color_range"); args.push!("tv")
  args.push!("-g"); args.push!("#{fps * 2_u16}")
  clamped_kbps = abi.nvenc_clamp_bitrate_kbps(kbps)
  max_kbps = abi.nvenc_max_bitrate_kbps(clamped_kbps)
  eff_fps = if fps < 1_u16 then 60_u16 elsif fps > 240_u16 then 240_u16 else fps end
  buf_kbps = abi.nvenc_vbv_bits(clamped_kbps, eff_fps) / 1_000_u64
  args.push!("-b:v"); args.push!("#{clamped_kbps}k")
  args.push!("-maxrate"); args.push!("#{max_kbps}k")
  args.push!("-bufsize"); args.push!("#{buf_kbps}k")
  args.push!("-flush_packets"); args.push!("1")
  args.push!("-f"); args.push!(if is_hevc then "hevc" else "h264" end); args.push!("pipe:1")
  args
end

pub struct FfmpegFallbackEncoder
  child: Option[process.Child]
  use_vaapi: Bool
  vendor_id: UInt32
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
  pub def empty -> FfmpegFallbackEncoder
    FfmpegFallbackEncoder.new(
      child: None, use_vaapi: false, vendor_id: 0_u32, render_node: "", width: 0_u16, height: 0_u16,
      fps: 60_u16, codec: frame.VideoCodec::H264, bitrate_kbps: 12_000_u64,
      frames_sent: 0_u64, pack_buf: Array[UInt8].new
    )
  end

  pub def active? -> Bool = @child.some?

  def spawn_proc(use_vaapi: Bool, vendor_id: UInt32, render_node: StrView, w: UInt16, h: UInt16, fps: UInt16, codec: frame.VideoCodec, kbps: UInt64) -> Option[process.Child]
    return None if process.which("ffmpeg").none?
    args = build_ffmpeg_encoder_args(use_vaapi, vendor_id, render_node, w, h, fps, codec, kbps)
    mut cmd = process.Command.new("ffmpeg")
    for i in 0_u64...args.size
      cmd.arg!(args[i.to_i64])
    end
    cmd.pipe_stdio!(true, true, false)
    match cmd.spawn!
    when Ok(ch) then Some(take ch)
    when Err(_) then None
    end
  end

  pub def open_for_gpu(vendor_id: UInt32, render_node: StrView, w: UInt16, h: UInt16, fps: UInt16, codec: frame.VideoCodec, kbps: UInt64) -> FfmpegFallbackEncoder
    return FfmpegFallbackEncoder.empty if w < 256_u16 || h < 256_u16
    match codec
    when frame.VideoCodec::H264, frame.VideoCodec::Hevc then ()
    when _                                              then return FfmpegFallbackEncoder.empty
    end
    if vram.vendor_supports_vaapi?(vendor_id) && render_node.byte_len > 0
      match FfmpegFallbackEncoder.spawn_proc(true, vendor_id, render_node, w, h, fps, codec, kbps)
      when Some(ch)
        return FfmpegFallbackEncoder.new(
          child: Some(take ch), use_vaapi: true, vendor_id: vendor_id, render_node: render_node.to_string,
          width: w, height: h, fps: fps, codec: codec, bitrate_kbps: kbps,
          frames_sent: 0_u64, pack_buf: Array[UInt8].new
        )
      when None then ()
      end
    end
    match FfmpegFallbackEncoder.spawn_proc(false, vendor_id, "", w, h, fps, codec, kbps)
    when Some(ch)
      FfmpegFallbackEncoder.new(
        child: Some(take ch), use_vaapi: false, vendor_id: vendor_id, render_node: "",
        width: w, height: h, fps: fps, codec: codec, bitrate_kbps: kbps,
        frames_sent: 0_u64, pack_buf: Array[UInt8].new
      )
    when None
      FfmpegFallbackEncoder.empty
    end
  end

  pub def open(gpu_index: UInt32, w: UInt16, h: UInt16, fps: UInt16, codec: frame.VideoCodec, kbps: UInt64) -> FfmpegFallbackEncoder
    (vid, rnode) = probe_gpu_vendor_and_node(gpu_index)
    FfmpegFallbackEncoder.open_for_gpu(vid, rnode, w, h, fps, codec, kbps)
  end

  def prepare_bgra_ptr!(src_ptr: RawPtr, stride: UInt32, is_rgba: Bool) -> RawPtr
    row_bytes = @width.to_u64 * 4_u64
    h_u64 = @height.to_u64
    s_stride = stride.to_u64
    return src_ptr if !is_rgba && s_stride == row_bytes
    total = row_bytes * h_u64
    if @pack_buf.size < total then @pack_buf = abi.alloc_zero_buf(total) end
    rb_mask = u8x16.from_array([2_u8, 1_u8, 0_u8, 3_u8, 6_u8, 5_u8, 4_u8, 7_u8, 10_u8, 9_u8, 8_u8, 11_u8, 14_u8, 13_u8, 12_u8, 15_u8])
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
            ffi.write_u32!(dr, bx, (px & 0xFF00_FF00_u32) | ((px & 0x00FF_0000_u32) >> 16_u32) | ((px & 0x0000_00FF_u32) << 16_u32))
            bx += 4_u64
          end
        end
      end
    end
    @pack_buf.as_ptr
  end

  def encode_via_active_pipe!(send_ptr: RawPtr, total: UInt64) -> Array[UInt8]
    mut in_fd: Int32 = -1_i32
    mut out_fd: Int32 = -1_i32
    match @child
    when Some(ch) then in_fd = ch.stdin_fd; out_fd = ch.stdout_fd
    when None     then return Array[UInt8].new
    end
    if !write_all_pipe_fd(in_fd, send_ptr, total)
      return Array[UInt8].new
    end
    @frames_sent += 1_u64
    read_annexb_au_pipe(out_fd, abi.nvenc_bitstream_buf_cap(@width, @height))
  end

  pub def encode_raw_ptr!(src_ptr: RawPtr, stride: UInt32, src_byte_len: UInt64, is_rgba: Bool, force_idr: Bool) -> Option[EncodedVideoOutput]
    return None if @child.none? || ffi.null?(src_ptr)
    return None if !abi.nvenc_frame_buffer_ok?(@width, @height, stride, src_byte_len)
    if force_idr && @frames_sent > 0_u64
      self.close!
      @child = FfmpegFallbackEncoder.spawn_proc(@use_vaapi, @vendor_id, @render_node, @width, @height, @fps, @codec, @bitrate_kbps)
      return None if @child.none?
    end
    t0 = time.monotonic_ns
    total = @width.to_u64 * @height.to_u64 * 4_u64
    send_ptr = self.prepare_bgra_ptr!(src_ptr, stride, is_rgba)
    mut au = self.encode_via_active_pipe!(send_ptr, total)
    if au.size == 0_u64 && @use_vaapi
      # Post-spawn VA-API init failure (missing driver/renderD perms): auto-downgrade to SW libx264/libx265!
      dtrace.log_error_ctx("vaapi", "VA-API pipe failed on #{@render_node}; downgrading to software encoder")
      self.close!
      @use_vaapi = false
      @render_node = ""
      @child = FfmpegFallbackEncoder.spawn_proc(false, @vendor_id, "", @width, @height, @fps, @codec, @bitrate_kbps)
      if @child.some?
        au = self.encode_via_active_pipe!(send_ptr, total)
      end
    end
    if au.size == 0_u64
      self.close!
      return None
    end
    t1 = time.monotonic_ns
    us = if t1 > t0 then ((t1 - t0) / 1000).to_u32 else 1_u32 end
    Some(EncodedVideoOutput.new(data: au, is_keyframe: force_idr || @frames_sent == 1_u64, encode_us: us, used_nvenc: false))
  end

  pub def close!
    @child = None
    @frames_sent = 0_u64
  end
end
