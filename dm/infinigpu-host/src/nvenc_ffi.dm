# InfiniGPU Host — Hardware NVENC 12.1 Session & Multi-Vendor Live Video Encoder
# Owns:    `NvencSession` (2-deep CUDA DMA + native ARGB/ABGR + HPRS VRAM import + zero-copy bitstream lock) & `LiveVideoEncoder`.
# Flow:    stream_server TX -> LiveVideoEncoder -> NvencSession (CUDA DMA / HPRS) or FfmpegFallbackEncoder -> Annex-B
# Failure: Decodes all NVENC/CUDA errors with human-readable names; RAII `Drop` cleans all GPU/FFI handles cleanly.
# Debug:   INFINIGPU_DEBUG=video|hprs; zero raw numeric offsets (all in `nvenc_abi.dm`), 0 ns overhead when debug=0.

module InfiniGpuHostNvencFfi

import std.os.ffi as ffi
import std.os.time as time
import infinigpu_proto.frame as frame
import infinigpu_proto.debug_trace as dtrace
import hw_ffi as hw
import gpu_discovery as gpudisc
import nvenc_abi as abi
import nvenc_cuda_interop as interop

extern_spec("nvenc_fd_libc")
  def c_dup(fd: Int32) -> Int32 as "dup"
  def c_close(fd: Int32) -> Int32 as "close"
end

pub struct NvencSession
  cuda_lib: RawPtr
  nvenc_lib: RawPtr
  cu: interop.CudaApiTable
  nv: interop.NvencApiTable
  cu_dev: Int32
  cu_ctx: RawPtr
  cu_stream: RawPtr
  encoder: RawPtr
  input_buf: RawPtr
  bs_buf: RawPtr
  bs_buf_1: RawPtr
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
  debug_flags: UInt32
  hprs_slots: Array[interop.HprsImportedSlot]
  enc_cfg: Array[UInt8]
  init_params: Array[UInt8]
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
      cuda_lib: Ffi.null, nvenc_lib: Ffi.null, cu: interop.empty_cuda_api, nv: interop.empty_nvenc_api,
      cu_dev: -1_i32, cu_ctx: Ffi.null, cu_stream: Ffi.null, encoder: Ffi.null,
      input_buf: Ffi.null, bs_buf: Ffi.null, bs_buf_1: Ffi.null,
      dev_ptr_0: 0_u64, dev_ptr_1: 0_u64, dev_pitch: 0_u64,
      reg_res_0: Ffi.null, reg_res_1: Ffi.null, reg_fmt_0: 0_u32, reg_fmt_1: 0_u32,
      cuda_dma_ready: false, slot_idx: 0_u8, locked_bs_slot: -1_i8, ctx_bound: false,
      pinned_host_ptr: Ffi.null, pinned_host_len: 0_u64, debug_flags: 0_u32,
      hprs_slots: Array[interop.HprsImportedSlot].new,
      enc_cfg: Array[UInt8].new, init_params: Array[UInt8].new,
      lock_in_buf: Array[UInt8].new, pic_buf: Array[UInt8].new, lock_bs_buf: Array[UInt8].new,
      reg_res_buf: Array[UInt8].new, map_res_buf: Array[UInt8].new, copy2d_buf: Array[UInt8].new,
      gpu_index: 0_u32, width: 0_u16, height: 0_u16, fps: 60_u16,
      codec_id: 0_u8, bitrate_kbps: 8_000_u64, frame_idx: 0_u32
    )
  end

  pub def active? -> Bool = !ffi.null?(@encoder)
  pub def cuda_dma_active? -> Bool = @cuda_dma_ready && !ffi.null?(@encoder)
  pub def host_region_pinned? -> Bool = !ffi.null?(@pinned_host_ptr)
  pub def thread_ctx_bound? -> Bool = @ctx_bound

  def push_ctx_now!
    _ = trusted(reason: "cuCtxPushCurrent_v2") do Ffi.call[Int32](@cu.fn_ctx_push, @cu_ctx) end
  end

  def pop_ctx_now!
    mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    _ = trusted(reason: "cuCtxPopCurrent_v2") do Ffi.call[Int32](@cu.fn_ctx_pop, popped.as_mut_ptr) end
  end

  # Configures preset P1 ULL VBR + initializes encoder + creates input & 2x bitstream buffers (under active CUDA ctx).
  def init_encoder_and_buffers! -> Result[Unit, String]
    enc_lo = if @codec_id == 0_u8 then abi.GUID_H264_LO else abi.GUID_HEVC_LO end
    enc_hi = if @codec_id == 0_u8 then abi.GUID_H264_HI else abi.GUID_HEVC_HI end
    prof_lo = if @codec_id == 0_u8 then abi.GUID_H264_HIGH_LO else abi.GUID_HEVC_MAIN_LO end
    prof_hi = if @codec_id == 0_u8 then abi.GUID_H264_HIGH_HI else abi.GUID_HEVC_MAIN_HI end

    mut preset_cfg = abi.alloc_zero_buf(abi.SZ_PRESET_CFG)
    abi.write_preset_config_versions!(mut preset_cfg)
    st_p = trusted(reason: "nvEncGetEncodePresetConfigEx(P1, ULL)") do
      Ffi.call[UInt32](@nv.fn_get_preset, @encoder, enc_lo, enc_hi, abi.GUID_PRESET_P1_LO, abi.GUID_PRESET_P1_HI, abi.NV_ENC_TUNING_ULL, preset_cfg.as_mut_ptr)
    end
    return Err("nvEncGetEncodePresetConfigEx failed: st=#{st_p} (#{dtrace.nvenc_status_name(st_p)})") if st_p != 0_u32

    avg_bps = (@bitrate_kbps * 1_000_u64).to_u32
    max_bps = (@bitrate_kbps * 1_500_u64).to_u32
    vbv_bits = abi.nvenc_vbv_bits(@bitrate_kbps, @fps).to_u32
    abi.configure_ull_vbr_enc_cfg!(mut @enc_cfg, preset_cfg, @codec_id, prof_lo, prof_hi, avg_bps, max_bps, vbv_bits)
    abi.write_init_params!(mut @init_params, @enc_cfg.as_ptr, enc_lo, enc_hi, @width, @height, @fps)

    st_i = trusted(reason: "nvEncInitializeEncoder") do Ffi.call[UInt32](@nv.fn_init_enc, @encoder, @init_params.as_mut_ptr) end
    return Err("nvEncInitializeEncoder failed: st=#{st_i} (#{dtrace.nvenc_status_name(st_i)})") if st_i != 0_u32

    mut create_in = abi.alloc_zero_buf(abi.SZ_CREATE_IN)
    abi.write_create_input_buf!(mut create_in, @width, @height)
    st_in = trusted(reason: "nvEncCreateInputBuffer") do Ffi.call[UInt32](@nv.fn_create_in, @encoder, create_in.as_mut_ptr) end
    return Err("nvEncCreateInputBuffer failed: st=#{st_in} (#{dtrace.nvenc_status_name(st_in)})") if st_in != 0_u32
    @input_buf = trusted(reason: "read created inputBuffer ptr") do ffi.u64_to_ptr(ffi.read_u64(create_in.as_ptr, abi.OFF_CREATE_IN_OUT)) end

    mut bs0 = abi.alloc_zero_buf(abi.SZ_CREATE_BS)
    trusted(reason: "set NV_ENC_CREATE_BITSTREAM_BUFFER slot 0 version") do ffi.write_u32!(bs0.as_mut_ptr, 0_u64, abi.VER_CREATE_BS) end
    st_b0 = trusted(reason: "nvEncCreateBitstreamBuffer slot 0") do Ffi.call[UInt32](@nv.fn_create_bs, @encoder, bs0.as_mut_ptr) end
    return Err("nvEncCreateBitstreamBuffer failed: st=#{st_b0} (#{dtrace.nvenc_status_name(st_b0)})") if st_b0 != 0_u32
    @bs_buf = trusted(reason: "read bitstreamBuffer slot 0 ptr") do ffi.u64_to_ptr(ffi.read_u64(bs0.as_ptr, abi.OFF_CREATE_BS_OUT)) end

    mut bs1 = abi.alloc_zero_buf(abi.SZ_CREATE_BS)
    trusted(reason: "set NV_ENC_CREATE_BITSTREAM_BUFFER slot 1 version") do ffi.write_u32!(bs1.as_mut_ptr, 0_u64, abi.VER_CREATE_BS) end
    st_b1 = trusted(reason: "nvEncCreateBitstreamBuffer slot 1") do Ffi.call[UInt32](@nv.fn_create_bs, @encoder, bs1.as_mut_ptr) end
    if st_b1 == 0_u32
      @bs_buf_1 = trusted(reason: "read bitstreamBuffer slot 1 ptr") do ffi.u64_to_ptr(ffi.read_u64(bs1.as_ptr, abi.OFF_CREATE_BS_OUT)) end
    end
    Ok(Unit)
  end

  def register_device_ptr!(dev_ptr: UInt64, pitch: UInt32, buf_fmt: UInt32) -> RawPtr
    if @reg_res_buf.size < abi.SZ_REGISTER_RES then @reg_res_buf = abi.alloc_zero_buf(abi.SZ_REGISTER_RES) end
    abi.write_register_resource!(mut @reg_res_buf, abi.NV_ENC_INPUT_RESOURCE_CUDADEVICEPTR, @width.to_u32, @height.to_u32, pitch, dev_ptr, buf_fmt)
    st = trusted(reason: "nvEncRegisterResource CUDA device pointer") do
      Ffi.call[UInt32](@nv.fn_reg_res, @encoder, @reg_res_buf.as_mut_ptr)
    end
    return Ffi.null if st != 0_u32
    trusted(reason: "read registeredResource handle") do ffi.u64_to_ptr(ffi.read_u64(@reg_res_buf.as_ptr, abi.OFF_REG_RES_OUT)) end
  end

  # Allocates non-blocking CUstream + 2-deep pitch surfaces for zero-CPU-copy DMA (under active CUDA ctx).
  def init_cuda_dma_ring!
    return if ffi.null?(@cu.fn_stream_create) || ffi.null?(@cu.fn_mem_alloc_pitch) || ffi.null?(@cu.fn_mem_free) ||
              ffi.null?(@cu.fn_memcpy_2d_async) || ffi.null?(@nv.fn_reg_res) || ffi.null?(@nv.fn_unreg_res) ||
              ffi.null?(@nv.fn_map_res) || ffi.null?(@nv.fn_unmap_res)
    mut stream_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    rc_st = trusted(reason: "cuStreamCreate(NON_BLOCKING)") do Ffi.call[Int32](@cu.fn_stream_create, stream_out.as_mut_ptr, abi.CU_STREAM_NON_BLOCKING) end
    return if rc_st != 0_i32 || stream_out[0] == 0_u64
    @cu_stream = trusted(reason: "cast CUstream handle") do ffi.u64_to_ptr(stream_out[0]) end
    if !ffi.null?(@nv.fn_set_streams)
      _ = trusted(reason: "nvEncSetIOCudaStreams(&cu_stream, &cu_stream)") do
        Ffi.call[UInt32](@nv.fn_set_streams, @encoder, stream_out.as_mut_ptr, stream_out.as_mut_ptr)
      end
    end
    row_b = @width.to_u64 * 4_u64
    mut dp0: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    mut p0: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    mut dp1: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    mut p1: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    rc0 = trusted(reason: "cuMemAllocPitch_v2 slot 0") do Ffi.call[Int32](@cu.fn_mem_alloc_pitch, dp0.as_mut_ptr, p0.as_mut_ptr, row_b, @height.to_u64, 16_u32) end
    rc1 = if rc0 == 0_i32
      trusted(reason: "cuMemAllocPitch_v2 slot 1") do Ffi.call[Int32](@cu.fn_mem_alloc_pitch, dp1.as_mut_ptr, p1.as_mut_ptr, row_b, @height.to_u64, 16_u32) end
    else
      -1_i32
    end
    if rc0 != 0_i32 || rc1 != 0_i32 || dp0[0] == 0_u64 || dp1[0] == 0_u64 || p0[0] != p1[0] || p0[0] < row_b
      trusted(reason: "free partially allocated CUDA pitch surfaces") do
        if dp0[0] != 0_u64 then _ = Ffi.call[Int32](@cu.fn_mem_free, dp0[0]) end
        if dp1[0] != 0_u64 then _ = Ffi.call[Int32](@cu.fn_mem_free, dp1[0]) end
      end
      return
    end
    @dev_ptr_0 = dp0[0]; @dev_ptr_1 = dp1[0]; @dev_pitch = p0[0]
    r0 = self.register_device_ptr!(dp0[0], p0[0].to_u32, abi.NV_ENC_BUFFER_FORMAT_ARGB)
    r1 = if !ffi.null?(r0) then self.register_device_ptr!(dp1[0], p1[0].to_u32, abi.NV_ENC_BUFFER_FORMAT_ARGB) else Ffi.null end
    if !ffi.null?(r0) && !ffi.null?(r1)
      @reg_res_0 = r0; @reg_fmt_0 = abi.NV_ENC_BUFFER_FORMAT_ARGB
      @reg_res_1 = r1; @reg_fmt_1 = abi.NV_ENC_BUFFER_FORMAT_ARGB
      @cuda_dma_ready = true
    end
  end

  pub def open(
    gpu_index: UInt32, width: UInt16, height: UInt16, fps: UInt16,
    codec: frame.VideoCodec, bitrate_kbps: UInt64
  ) -> Result[NvencSession, String]
    cid = match codec
    when frame.VideoCodec::H264 then 0_u8
    when frame.VideoCodec::Hevc then 1_u8
    when _                      then return Err("NVENC supports H264 or HEVC only (got #{dtrace.codec_name(codec)})")
    end
    w = abi.nvenc_align_dim(width, abi.NVENC_MAX_WIDTH)
    h = abi.nvenc_align_dim(height, abi.NVENC_MAX_HEIGHT)
    eff_fps = if fps < 1_u16 then 60_u16 elsif fps > 240_u16 then 240_u16 else fps end
    eff_kbps = abi.nvenc_clamp_bitrate_kbps(bitrate_kbps)

    (cuda_lib, nvenc_lib) = try interop.dlopen_cuda_and_nvenc
    cu = match interop.resolve_cuda_api(cuda_lib)
    when Ok(t)  then t
    when Err(e) then interop.dlclose_handle!(nvenc_lib); interop.dlclose_handle!(cuda_lib); return Err(e)
    end
    (cu_dev, cu_ctx) = match interop.retain_cuda_primary_ctx(cu, gpu_index)
    when Ok(p)  then p
    when Err(e) then interop.dlclose_handle!(nvenc_lib); interop.dlclose_handle!(cuda_lib); return Err(e)
    end
    nv = match interop.resolve_nvenc_api(nvenc_lib)
    when Ok(t) then t
    when Err(e)
      trusted(reason: "release CUDA primary ctx on NVENC API error") do _ = Ffi.call[Int32](cu.fn_pri_rel, cu_dev) end
      interop.dlclose_handle!(nvenc_lib); interop.dlclose_handle!(cuda_lib)
      return Err(e)
    end

    _ = trusted(reason: "cuCtxPushCurrent before nvEncOpenEncodeSessionEx") do Ffi.call[Int32](cu.fn_ctx_push, cu_ctx) end
    mut open_ex = abi.alloc_zero_buf(abi.SZ_OPEN_EX)
    abi.write_open_session_ex!(mut open_ex, cu_ctx)
    mut enc_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    st_open = trusted(reason: "nvEncOpenEncodeSessionEx") do Ffi.call[UInt32](nv.fn_open_ex, open_ex.as_mut_ptr, enc_out.as_mut_ptr) end
    if st_open != 0_u32 || enc_out[0] == 0_u64
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "cleanup after nvEncOpenEncodeSessionEx failure") do
        _ = Ffi.call[Int32](cu.fn_ctx_pop, popped.as_mut_ptr)
        _ = Ffi.call[Int32](cu.fn_pri_rel, cu_dev)
      end
      interop.dlclose_handle!(nvenc_lib); interop.dlclose_handle!(cuda_lib)
      return Err("nvEncOpenEncodeSessionEx failed: st=#{st_open} (#{dtrace.nvenc_status_name(st_open)})")
    end
    enc = trusted(reason: "cast NVENC encoder handle") do ffi.u64_to_ptr(enc_out[0]) end

    mut sess = NvencSession.new(
      cuda_lib: cuda_lib, nvenc_lib: nvenc_lib, cu: cu, nv: nv,
      cu_dev: cu_dev, cu_ctx: cu_ctx, cu_stream: Ffi.null, encoder: enc,
      input_buf: Ffi.null, bs_buf: Ffi.null, bs_buf_1: Ffi.null,
      dev_ptr_0: 0_u64, dev_ptr_1: 0_u64, dev_pitch: 0_u64,
      reg_res_0: Ffi.null, reg_res_1: Ffi.null, reg_fmt_0: 0_u32, reg_fmt_1: 0_u32,
      cuda_dma_ready: false, slot_idx: 0_u8, locked_bs_slot: -1_i8, ctx_bound: false,
      pinned_host_ptr: Ffi.null, pinned_host_len: 0_u64,
      debug_flags: dtrace.load_debug_flags_from_env,
      hprs_slots: Array[interop.HprsImportedSlot].new,
      enc_cfg: abi.alloc_zero_buf(abi.SZ_ENC_CFG), init_params: abi.alloc_zero_buf(abi.SZ_INIT_PARAMS),
      lock_in_buf: abi.alloc_zero_buf(abi.SZ_LOCK_IN), pic_buf: abi.alloc_zero_buf(abi.SZ_PIC_PARAMS),
      lock_bs_buf: abi.alloc_zero_buf(abi.SZ_LOCK_BS), reg_res_buf: abi.alloc_zero_buf(abi.SZ_REGISTER_RES),
      map_res_buf: abi.alloc_zero_buf(abi.SZ_MAP_INPUT), copy2d_buf: abi.alloc_zero_buf(abi.SZ_CU_COPY2D),
      gpu_index: gpu_index, width: w, height: h, fps: eff_fps,
      codec_id: cid, bitrate_kbps: eff_kbps, frame_idx: 0_u32
    )
    match sess.init_encoder_and_buffers!
    when Ok(_)  then ()
    when Err(e) then sess.pop_ctx_now!; return Err(e)
    end
    sess.init_cuda_dma_ring!
    sess.pop_ctx_now!
    if dtrace.trace_enabled?(sess.debug_flags, dtrace.TRACE_VIDEO)
      dtrace.trace_log(sess.debug_flags, dtrace.TRACE_VIDEO, "nvenc_open", "#{dtrace.codec_name(codec)} #{w}x#{h}@#{eff_fps} #{eff_kbps}kbps cuda_dma=#{sess.cuda_dma_ready}")
    end
    Ok(take sess)
  end

  pub def bind_thread_ctx! -> Bool
    return true if @ctx_bound
    return false if ffi.null?(@cu_ctx) || ffi.null?(@cu.fn_ctx_push)
    rc = trusted(reason: "bind CUDA primary ctx once for TX thread lifetime") do Ffi.call[Int32](@cu.fn_ctx_push, @cu_ctx) end
    if rc == 0_i32 then @ctx_bound = true; true else false end
  end

  pub def unbind_thread_ctx!
    if @ctx_bound
      @ctx_bound = false
      if !ffi.null?(@cu.fn_ctx_pop) then self.pop_ctx_now! end
    end
  end

  pub def register_host_region!(ptr: RawPtr, byte_len: UInt64) -> Bool
    return false if ffi.null?(ptr) || byte_len < 4096_u64 || ffi.null?(@cu_ctx) || ffi.null?(@cu.fn_host_register)
    return true if @pinned_host_ptr == ptr && @pinned_host_len == byte_len
    self.unregister_host_region!
    need_push = !@ctx_bound
    if need_push then self.push_ctx_now! end
    mut rc = trusted(reason: "cuMemHostRegister_v2(READ_ONLY|PORTABLE)") do
      Ffi.call[Int32](@cu.fn_host_register, ptr, byte_len, abi.CU_MEMHOSTREGISTER_READ_ONLY | abi.CU_MEMHOSTREGISTER_PORTABLE)
    end
    if rc != 0_i32
      rc = trusted(reason: "cuMemHostRegister_v2(READ_ONLY) fallback") do
        Ffi.call[Int32](@cu.fn_host_register, ptr, byte_len, abi.CU_MEMHOSTREGISTER_READ_ONLY)
      end
    end
    if rc != 0_i32
      rc = trusted(reason: "cuMemHostRegister_v2(0) fallback") do
        Ffi.call[Int32](@cu.fn_host_register, ptr, byte_len, 0_u32)
      end
    end
    if need_push then self.pop_ctx_now! end
    if rc == 0_i32
      @pinned_host_ptr = ptr; @pinned_host_len = byte_len; true
    else
      false
    end
  end

  pub def unregister_host_region!
    return if ffi.null?(@pinned_host_ptr)
    p = @pinned_host_ptr
    @pinned_host_ptr = Ffi.null; @pinned_host_len = 0_u64
    return if ffi.null?(@cu.fn_host_unregister) || ffi.null?(@cu_ctx)
    need_push = !@ctx_bound
    if need_push && !ffi.null?(@cu.fn_ctx_push) then self.push_ctx_now! end
    _ = trusted(reason: "cuMemHostUnregister pinned HFB0 region") do Ffi.call[Int32](@cu.fn_host_unregister, p) end
    if need_push && !ffi.null?(@cu.fn_ctx_pop) then self.pop_ctx_now! end
  end

  pub def reconfigure_bitrate!(bitrate_kbps: UInt64, force_idr: Bool) -> Result[Unit, String]
    return Err("NVENC session closed") if ffi.null?(@encoder) || ffi.null?(@nv.fn_reconfigure)
    eff = abi.nvenc_clamp_bitrate_kbps(bitrate_kbps)
    return Ok(Unit) if eff == @bitrate_kbps && !force_idr
    mut reconfig = abi.alloc_zero_buf(abi.SZ_RECONFIG)
    abi.write_reconfig_params!(
      mut reconfig, mut @enc_cfg, mut @init_params,
      (eff * 1_000_u64).to_u32, (eff * 1_500_u64).to_u32,
      abi.nvenc_vbv_bits(eff, @fps).to_u32, force_idr
    )
    need_push = !@ctx_bound
    if need_push then self.push_ctx_now! end
    st = trusted(reason: "nvEncReconfigureEncoder") do Ffi.call[UInt32](@nv.fn_reconfigure, @encoder, reconfig.as_mut_ptr) end
    if need_push then self.pop_ctx_now! end
    if st == 0_u32
      @bitrate_kbps = eff; Ok(Unit)
    else
      Err("nvEncReconfigureEncoder failed: st=#{st} (#{dtrace.nvenc_status_name(st)})")
    end
  end

  def ensure_cuda_slot_format!(slot: UInt8, want_fmt: UInt32) -> RawPtr
    cur_reg = if slot == 0_u8 then @reg_res_0 else @reg_res_1 end
    cur_fmt = if slot == 0_u8 then @reg_fmt_0 else @reg_fmt_1 end
    return cur_reg if cur_fmt == want_fmt && !ffi.null?(cur_reg)
    dev_ptr = if slot == 0_u8 then @dev_ptr_0 else @dev_ptr_1 end
    return Ffi.null if dev_ptr == 0_u64 || ffi.null?(@nv.fn_reg_res)
    if !ffi.null?(cur_reg) && !ffi.null?(@nv.fn_unreg_res)
      _ = trusted(reason: "unregister CUDA ring slot before ARGB/ABGR switch") do Ffi.call[UInt32](@nv.fn_unreg_res, @encoder, cur_reg) end
      if slot == 0_u8 then @reg_res_0 = Ffi.null; @reg_fmt_0 = 0_u32 else @reg_res_1 = Ffi.null; @reg_fmt_1 = 0_u32 end
    end
    new_reg = self.register_device_ptr!(dev_ptr, @dev_pitch.to_u32, want_fmt)
    if !ffi.null?(new_reg)
      if slot == 0_u8 then @reg_res_0 = new_reg; @reg_fmt_0 = want_fmt else @reg_res_1 = new_reg; @reg_fmt_1 = want_fmt end
    end
    new_reg
  end

  def lock_output_bitstream!(bs_buf: RawPtr, slot: UInt8, force_idr: Bool, t0: Int64) -> Result[interop.LockedNvencBitstream, String]
    if @lock_bs_buf.size < abi.SZ_LOCK_BS then @lock_bs_buf = abi.alloc_zero_buf(abi.SZ_LOCK_BS) end
    abi.write_lock_bitstream!(mut @lock_bs_buf, bs_buf)
    st_lbs = trusted(reason: "nvEncLockBitstream") do Ffi.call[UInt32](@nv.fn_lock_bs, @encoder, @lock_bs_buf.as_mut_ptr) end
    return Err("nvEncLockBitstream failed: st=#{st_lbs} (#{dtrace.nvenc_status_name(st_lbs)})") if st_lbs != 0_u32
    bs_len = trusted(reason: "read bitstreamSizeInBytes") do ffi.read_u32(@lock_bs_buf.as_ptr, abi.OFF_LOCK_BS_SIZE).to_u64 end
    bs_ptr = trusted(reason: "read bitstreamBufferPtr") do ffi.u64_to_ptr(ffi.read_u64(@lock_bs_buf.as_ptr, abi.OFF_LOCK_BS_PTR)) end
    pic_type = trusted(reason: "read encoded pictureType") do ffi.read_u32(@lock_bs_buf.as_ptr, abi.OFF_LOCK_BS_PIC_TYPE) end
    if bs_len == 0_u64 || bs_len > abi.nvenc_bitstream_buf_cap(@width, @height) || ffi.null?(bs_ptr)
      _ = trusted(reason: "unlock invalid/empty bitstream buffer") do Ffi.call[UInt32](@nv.fn_unlock_bs, @encoder, bs_buf) end
      return Err("NVENC returned empty or oversized bitstream (len=#{bs_len})")
    end
    @locked_bs_slot = slot.to_i8
    @slot_idx = abi.nvenc_ring_next_slot(slot)
    t1 = time.monotonic_ns
    elapsed_us = if t1 > t0 then ((t1 - t0) / 1000).to_u32 else 1_u32 end
    is_kf = force_idr || pic_type == abi.NV_ENC_PIC_TYPE_I || pic_type == abi.NV_ENC_PIC_TYPE_IDR
    Ok(interop.LockedNvencBitstream.new(bs_ptr: bs_ptr, bs_len: bs_len, encode_us: elapsed_us, is_keyframe: is_kf, slot: slot))
  end

  def encode_registered_res_locked!(
    reg_res: RawPtr, in_pitch: UInt32, fallback_fmt: UInt32, bs_buf: RawPtr,
    slot: UInt8, force_idr: Bool, timestamp_us: UInt64, t0: Int64
  ) -> Result[interop.LockedNvencBitstream, String]
    if @map_res_buf.size < abi.SZ_MAP_INPUT then @map_res_buf = abi.alloc_zero_buf(abi.SZ_MAP_INPUT) end
    abi.write_map_input_resource!(mut @map_res_buf, reg_res)
    st_map = trusted(reason: "nvEncMapInputResource") do Ffi.call[UInt32](@nv.fn_map_res, @encoder, @map_res_buf.as_mut_ptr) end
    return Err("nvEncMapInputResource failed: st=#{st_map} (#{dtrace.nvenc_status_name(st_map)})") if st_map != 0_u32
    mapped_res = trusted(reason: "read mappedResource") do ffi.u64_to_ptr(ffi.read_u64(@map_res_buf.as_ptr, abi.OFF_MAP_IN_MAPPED_RES)) end
    raw_fmt = trusted(reason: "read mappedBufferFmt") do ffi.read_u32(@map_res_buf.as_ptr, abi.OFF_MAP_IN_MAPPED_FMT) end
    mapped_fmt = if raw_fmt != 0_u32 then raw_fmt else fallback_fmt end

    fidx = @frame_idx; @frame_idx = @frame_idx + 1_u32
    pic_flags = if force_idr then abi.NV_ENC_PIC_FLAG_FORCEIDR_SPSPPS else 0_u32 end
    if @pic_buf.size < abi.SZ_PIC_PARAMS then @pic_buf = abi.alloc_zero_buf(abi.SZ_PIC_PARAMS) end
    abi.write_pic_params!(mut @pic_buf, @width, @height, in_pitch, pic_flags, fidx, timestamp_us, mapped_res, bs_buf, mapped_fmt)
    st_enc = trusted(reason: "nvEncEncodePicture on mapped GPU surface") do Ffi.call[UInt32](@nv.fn_encode_pic, @encoder, @pic_buf.as_mut_ptr) end
    _ = trusted(reason: "always unmap NVENC input resource after encode") do Ffi.call[UInt32](@nv.fn_unmap_res, @encoder, mapped_res) end
    return Err("nvEncEncodePicture failed: st=#{st_enc} (#{dtrace.nvenc_status_name(st_enc)})") if st_enc != 0_u32
    self.lock_output_bitstream!(bs_buf, slot, force_idr, t0)
  end

  def encode_via_cpu_fallback_locked!(
    src_ptr: RawPtr, src_stride: UInt32, is_rgba: Bool, bs_buf: RawPtr,
    slot: UInt8, force_idr: Bool, timestamp_us: UInt64, t0: Int64
  ) -> Result[interop.LockedNvencBitstream, String]
    return Err("NVENC fallback input buffer unavailable") if ffi.null?(@input_buf)
    if @lock_in_buf.size < abi.SZ_LOCK_IN then @lock_in_buf = abi.alloc_zero_buf(abi.SZ_LOCK_IN) end
    abi.write_lock_input_buf!(mut @lock_in_buf, @input_buf)
    st_li = trusted(reason: "nvEncLockInputBuffer") do Ffi.call[UInt32](@nv.fn_lock_in, @encoder, @lock_in_buf.as_mut_ptr) end
    return Err("nvEncLockInputBuffer failed: st=#{st_li} (#{dtrace.nvenc_status_name(st_li)})") if st_li != 0_u32
    dst_ptr = trusted(reason: "read bufferDataPtr") do ffi.u64_to_ptr(ffi.read_u64(@lock_in_buf.as_ptr, abi.OFF_LOCK_IN_DATA_PTR)) end
    dst_pitch = trusted(reason: "read locked input pitch") do ffi.read_u32(@lock_in_buf.as_ptr, abi.OFF_LOCK_IN_PITCH) end
    row_bytes = @width.to_u64 * 4_u64
    if ffi.null?(dst_ptr) || dst_pitch.to_u64 < row_bytes
      _ = trusted(reason: "unlock input buffer on invalid pitch") do Ffi.call[UInt32](@nv.fn_unlock_in, @encoder, @input_buf) end
      return Err("NVENC locked input pitch smaller than width*4")
    end
    h_u64 = @height.to_u64; s_stride = src_stride.to_u64; d_pitch = dst_pitch.to_u64
    if !is_rgba
      if s_stride == d_pitch
        trusted(reason: "single bulk BGRA copy into locked NVENC surface") do ffi.memmove!(dst_ptr, src_ptr, d_pitch * h_u64) end
      else
        for y in 0_u64...h_u64
          trusted(reason: "row BGRA copy into locked NVENC pitch buffer") do
            ffi.memmove!(ffi.ptr_add(dst_ptr, y * d_pitch), ffi.ptr_add(src_ptr, y * s_stride), row_bytes)
          end
        end
      end
    else
      rb_mask = u8x16.from_array([2_u8, 1_u8, 0_u8, 3_u8, 6_u8, 5_u8, 4_u8, 7_u8, 10_u8, 9_u8, 8_u8, 11_u8, 14_u8, 13_u8, 12_u8, 15_u8])
      for y in 0_u64...h_u64
        trusted(reason: "SIMD u8x16 PSHUFB RGBA->BGRA swizzle into locked NVENC surface") do
          sr = ffi.ptr_add(src_ptr, y * s_stride); dr = ffi.ptr_add(dst_ptr, y * d_pitch)
          mut bx: UInt64 = 0_u64
          while bx + 16_u64 <= row_bytes
            u8x16.load(sr, bx.to_i64).shuffle(rb_mask).store!(dr, bx.to_i64); bx += 16_u64
          end
          while bx + 4_u64 <= row_bytes
            px = ffi.read_u32(sr, bx)
            ffi.write_u32!(dr, bx, (px & 0xFF00_FF00_u32) | ((px & 0x00FF_0000_u32) >> 16_u32) | ((px & 0x0000_00FF_u32) << 16_u32))
            bx += 4_u64
          end
        end
      end
    end
    st_ui = trusted(reason: "nvEncUnlockInputBuffer") do Ffi.call[UInt32](@nv.fn_unlock_in, @encoder, @input_buf) end
    return Err("nvEncUnlockInputBuffer failed: st=#{st_ui} (#{dtrace.nvenc_status_name(st_ui)})") if st_ui != 0_u32

    fidx = @frame_idx; @frame_idx = @frame_idx + 1_u32
    pic_flags = if force_idr then abi.NV_ENC_PIC_FLAG_FORCEIDR_SPSPPS else 0_u32 end
    if @pic_buf.size < abi.SZ_PIC_PARAMS then @pic_buf = abi.alloc_zero_buf(abi.SZ_PIC_PARAMS) end
    abi.write_pic_params!(mut @pic_buf, @width, @height, dst_pitch, pic_flags, fidx, timestamp_us, @input_buf, bs_buf, abi.NV_ENC_BUFFER_FORMAT_ARGB)
    st_enc = trusted(reason: "nvEncEncodePicture fallback") do Ffi.call[UInt32](@nv.fn_encode_pic, @encoder, @pic_buf.as_mut_ptr) end
    return Err("nvEncEncodePicture failed: st=#{st_enc} (#{dtrace.nvenc_status_name(st_enc)})") if st_enc != 0_u32
    self.lock_output_bitstream!(bs_buf, slot, force_idr, t0)
  end

  pub def encode_raw_ptr_lock_bs!(
    src_ptr: RawPtr, src_stride: UInt32, src_byte_len: UInt64,
    is_rgba: Bool, force_idr: Bool, timestamp_us: UInt64
  ) -> Result[interop.LockedNvencBitstream, String]
    return Err("NVENC session closed") if ffi.null?(@encoder) || ffi.null?(@bs_buf)
    return Err("null source pixel pointer") if ffi.null?(src_ptr)
    return Err("source pixel buffer smaller than stride*height") if !abi.nvenc_frame_buffer_ok?(@width, @height, src_stride, src_byte_len)
    if @locked_bs_slot >= 0_i8 then self.unlock_bitstream!(@locked_bs_slot.to_u8) end

    t0 = time.monotonic_ns
    need_push = !@ctx_bound
    if need_push then self.push_ctx_now! end
    slot = if !ffi.null?(@bs_buf_1) then (@slot_idx & 1_u8) else 0_u8 end
    bs_buf = if slot == 1_u8 && !ffi.null?(@bs_buf_1) then @bs_buf_1 else @bs_buf end

    if @cuda_dma_ready && !ffi.null?(@cu_stream)
      want_fmt = if is_rgba then abi.NV_ENC_BUFFER_FORMAT_ABGR else abi.NV_ENC_BUFFER_FORMAT_ARGB end
      reg_res = self.ensure_cuda_slot_format!(slot, want_fmt)
      if !ffi.null?(reg_res)
        dev_ptr = if slot == 0_u8 then @dev_ptr_0 else @dev_ptr_1 end
        if @copy2d_buf.size < abi.SZ_CU_COPY2D then @copy2d_buf = abi.alloc_zero_buf(abi.SZ_CU_COPY2D) end
        abi.write_cuda_memcpy2d!(mut @copy2d_buf, src_ptr, src_stride.to_u64, dev_ptr, @dev_pitch, @width.to_u64 * 4_u64, @height.to_u64)
        rc_dma = trusted(reason: "cuMemcpy2DAsync_v2 host HFB0 -> CUDA device pitch surface") do
          Ffi.call[Int32](@cu.fn_memcpy_2d_async, @copy2d_buf.as_ptr, @cu_stream)
        end
        if rc_dma == 0_i32
          match self.encode_registered_res_locked!(reg_res, @dev_pitch.to_u32, want_fmt, bs_buf, slot, force_idr, timestamp_us, t0)
          when Ok(locked) then return Ok(locked)
          when Err(e)     then if need_push then self.pop_ctx_now! end; return Err(e)
          end
        end
      end
    end

    match self.encode_via_cpu_fallback_locked!(src_ptr, src_stride, is_rgba, bs_buf, slot, force_idr, timestamp_us, t0)
    when Ok(locked) then Ok(locked)
    when Err(e)     then if need_push then self.pop_ctx_now! end; Err(e)
    end
  end

  pub def unlock_bitstream!(slot: UInt8)
    return if ffi.null?(@encoder) || ffi.null?(@nv.fn_unlock_bs) || @locked_bs_slot < 0_i8
    bs_buf = if slot == 1_u8 && !ffi.null?(@bs_buf_1) then @bs_buf_1 else @bs_buf end
    @locked_bs_slot = -1_i8
    _ = trusted(reason: "unlock NVENC bitstream buffer after sendmsg") do Ffi.call[UInt32](@nv.fn_unlock_bs, @encoder, bs_buf) end
    if !@ctx_bound && !ffi.null?(@cu.fn_ctx_pop) then self.pop_ctx_now! end
  end

  pub def encode_raw_ptr!(
    src_ptr: RawPtr, src_stride: UInt32, src_byte_len: UInt64,
    is_rgba: Bool, force_idr: Bool, timestamp_us: UInt64
  ) -> Result[interop.EncodedVideoOutput, String]
    locked = try self.encode_raw_ptr_lock_bs!(src_ptr, src_stride, src_byte_len, is_rgba, force_idr, timestamp_us)
    mut encoded = abi.alloc_zero_buf(locked.bs_len)
    trusted(reason: "copy Annex-B bitstream from locked NVENC buffer") do
      ffi.memmove!(encoded.as_mut_ptr, locked.bs_ptr, locked.bs_len)
    end
    self.unlock_bitstream!(locked.slot)
    Ok(interop.EncodedVideoOutput.new(data: encoded, is_keyframe: locked.is_keyframe, encode_us: locked.encode_us, used_nvenc: true))
  end

  pub def encode_frame!(src_pixels: Bytes, src_stride: UInt32, is_rgba: Bool, force_idr: Bool, timestamp_us: UInt64) -> Result[interop.EncodedVideoOutput, String]
    self.encode_raw_ptr!(src_pixels.as_ptr, src_stride, src_pixels.size, is_rgba, force_idr, timestamp_us)
  end

  def map_hprs_linear_buffer!(ext_mem: RawPtr, width: UInt32, height: UInt32, stride: UInt32, offset: UInt64, alloc_size: UInt64, buf_fmt: UInt32) -> (UInt64, RawPtr)
    return (0_u64, Ffi.null) if stride < width * 4_u32 || ffi.null?(@cu.fn_ext_mem_get_buf) || offset >= alloc_size
    mut bdesc = abi.alloc_zero_buf(abi.SZ_CU_EXT_BUF)
    abi.write_cuda_ext_mem_buf!(mut bdesc, offset, alloc_size - offset)
    mut dp_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    rc = trusted(reason: "cuExternalMemoryGetMappedBuffer for linear HPRS swapchain image") do
      Ffi.call[Int32](@cu.fn_ext_mem_get_buf, dp_out.as_mut_ptr, ext_mem, bdesc.as_ptr)
    end
    return (0_u64, Ffi.null) if rc != 0_i32 || dp_out[0] == 0_u64
    if @reg_res_buf.size < abi.SZ_REGISTER_RES then @reg_res_buf = abi.alloc_zero_buf(abi.SZ_REGISTER_RES) end
    abi.write_register_resource!(mut @reg_res_buf, abi.NV_ENC_INPUT_RESOURCE_CUDADEVICEPTR, width, height, stride, dp_out[0], buf_fmt)
    st_r = trusted(reason: "nvEncRegisterResource HPRS linear CUDADEVICEPTR") do Ffi.call[UInt32](@nv.fn_reg_res, @encoder, @reg_res_buf.as_mut_ptr) end
    if st_r == 0_u32
      rr = trusted(reason: "read HPRS registeredResource") do ffi.u64_to_ptr(ffi.read_u64(@reg_res_buf.as_ptr, abi.OFF_REG_RES_OUT)) end
      if !ffi.null?(rr) then return (dp_out[0], rr) end
    end
    if !ffi.null?(@cu.fn_mem_free) then _ = trusted(reason: "free mapped dev_ptr on register failure") do Ffi.call[Int32](@cu.fn_mem_free, dp_out[0]) end end
    (0_u64, Ffi.null)
  end

  def map_hprs_cuda_array!(ext_mem: RawPtr, width: UInt32, height: UInt32, offset: UInt64, buf_fmt: UInt32) -> (RawPtr, RawPtr, RawPtr)
    return (Ffi.null, Ffi.null, Ffi.null) if ffi.null?(@cu.fn_ext_mem_get_mip) || ffi.null?(@cu.fn_mip_get_level)
    mut mdesc = abi.alloc_zero_buf(abi.SZ_CU_EXT_MIP)
    abi.write_cuda_ext_mem_mip!(mut mdesc, offset, width, height)
    mut mip_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    rc_m = trusted(reason: "cuExternalMemoryGetMappedMipmappedArray") do Ffi.call[Int32](@cu.fn_ext_mem_get_mip, mip_out.as_mut_ptr, ext_mem, mdesc.as_ptr) end
    return (Ffi.null, Ffi.null, Ffi.null) if rc_m != 0_i32 || mip_out[0] == 0_u64
    mip_arr = trusted(reason: "cast CUmipmappedArray") do ffi.u64_to_ptr(mip_out[0]) end
    mut arr_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    rc_l = trusted(reason: "cuMipmappedArrayGetLevel(0)") do Ffi.call[Int32](@cu.fn_mip_get_level, arr_out.as_mut_ptr, mip_arr, 0_u32) end
    if rc_l == 0_i32 && arr_out[0] != 0_u64
      cu_arr = trusted(reason: "cast CUarray") do ffi.u64_to_ptr(arr_out[0]) end
      if @reg_res_buf.size < abi.SZ_REGISTER_RES then @reg_res_buf = abi.alloc_zero_buf(abi.SZ_REGISTER_RES) end
      abi.write_register_resource!(mut @reg_res_buf, abi.NV_ENC_INPUT_RESOURCE_CUDAARRAY, width, height, 0_u32, arr_out[0], buf_fmt)
      st_r = trusted(reason: "nvEncRegisterResource HPRS CUDAARRAY") do Ffi.call[UInt32](@nv.fn_reg_res, @encoder, @reg_res_buf.as_mut_ptr) end
      if st_r == 0_u32
        rr = trusted(reason: "read HPRS CUDAARRAY registeredResource") do ffi.u64_to_ptr(ffi.read_u64(@reg_res_buf.as_ptr, abi.OFF_REG_RES_OUT)) end
        if !ffi.null?(rr) then return (mip_arr, cu_arr, rr) end
      end
    end
    if !ffi.null?(@cu.fn_mip_destroy) then _ = trusted(reason: "destroy unused mipmapped array") do Ffi.call[Int32](@cu.fn_mip_destroy, mip_arr) end end
    (Ffi.null, Ffi.null, Ffi.null)
  end

  pub def import_hprs_surface!(
    surface_id: UInt64, image_index: UInt32, dmabuf_fd: Int32, width: UInt32, height: UInt32,
    stride: UInt32, vk_format: Int32, offset: UInt64, allocation_size: UInt64
  ) -> Result[UInt32, String]
    return Err("NVENC session closed") if ffi.null?(@encoder) || ffi.null?(@cu_ctx)
    return Err("CUDA external memory APIs unavailable") if ffi.null?(@cu.fn_import_ext_mem) || ffi.null?(@cu.fn_destroy_ext_mem) || ffi.null?(@nv.fn_reg_res) || ffi.null?(@nv.fn_map_res)
    return Err("invalid HPRS external memory fd or size") if dmabuf_fd < 0_i32 || allocation_size == 0_u64 || width < 64_u32 || height < 64_u32
    for i in 0...@hprs_slots.size.to_i64
      s = @hprs_slots[i]
      return Ok(i.to_u32) if s.surface_id == surface_id && s.image_index == image_index && s.width == width && s.height == height && !ffi.null?(s.reg_res)
    end
    if @hprs_slots.size >= 4_u64 then self.release_hprs_surfaces! end
    dup_fd = trusted(reason: "dup HPRS opaque memory fd for cuImportExternalMemory ownership") do nvenc_fd_libc.c_dup(dmabuf_fd) end
    return Err("dup(dmabuf_fd) failed") if dup_fd < 0_i32

    need_push = !@ctx_bound
    if need_push then self.push_ctx_now! end
    mut ext_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    mut hdesc = abi.alloc_zero_buf(abi.SZ_CU_EXT_HANDLE)
    abi.write_cuda_ext_mem_handle!(mut hdesc, dup_fd, allocation_size, 0_u32)
    mut rc_imp = trusted(reason: "cuImportExternalMemory(OPAQUE_FD)") do Ffi.call[Int32](@cu.fn_import_ext_mem, ext_out.as_mut_ptr, hdesc.as_ptr) end
    if rc_imp != 0_i32
      abi.write_cuda_ext_mem_handle!(mut hdesc, dup_fd, allocation_size, abi.CUDA_EXT_MEM_DEDICATED)
      rc_imp = trusted(reason: "cuImportExternalMemory(DEDICATED) fallback") do Ffi.call[Int32](@cu.fn_import_ext_mem, ext_out.as_mut_ptr, hdesc.as_ptr) end
    end
    if rc_imp != 0_i32 || ext_out[0] == 0_u64
      _ = trusted(reason: "close dup_fd after cuImportExternalMemory failure") do nvenc_fd_libc.c_close(dup_fd) end
      if need_push then self.pop_ctx_now! end
      return Err("cuImportExternalMemory failed: rc=#{rc_imp} (#{dtrace.cu_result_name(rc_imp.to_u32)})")
    end
    ext_mem = trusted(reason: "cast CUexternalMemory") do ffi.u64_to_ptr(ext_out[0]) end
    buf_fmt = abi.nvenc_vk_format_to_buffer_format(vk_format)

    (dev_ptr, reg_res_0) = self.map_hprs_linear_buffer!(ext_mem, width, height, stride, offset, allocation_size, buf_fmt)
    mut reg_res: RawPtr = reg_res_0
    mut mip_arr: RawPtr = Ffi.null
    mut cu_arr: RawPtr = Ffi.null
    mut is_array = false
    if ffi.null?(reg_res)
      (m_a, c_a, r_a) = self.map_hprs_cuda_array!(ext_mem, width, height, offset, buf_fmt)
      mip_arr = m_a; cu_arr = c_a; reg_res = r_a
      is_array = !ffi.null?(reg_res)
    end
    if ffi.null?(reg_res)
      _ = trusted(reason: "destroy CUDA external memory on mapping failure") do Ffi.call[Int32](@cu.fn_destroy_ext_mem, ext_mem) end
      if need_push then self.pop_ctx_now! end
      return Err("failed to map or register HPRS external memory surface")
    end
    if need_push then self.pop_ctx_now! end

    idx = @hprs_slots.size.to_u32
    @hprs_slots.push!(interop.HprsImportedSlot.new(
      surface_id: surface_id, image_index: image_index, width: width, height: height,
      stride: stride, vk_format: vk_format, ext_mem: ext_mem, dev_ptr: dev_ptr,
      mip_arr: mip_arr, cu_arr: cu_arr, reg_res: reg_res, buf_fmt: buf_fmt, is_array: is_array
    ))
    Ok(idx)
  end

  pub def encode_hprs_surface_lock_bs!(
    surface_id: UInt64, image_index: UInt32, dmabuf_fd: Int32, width: UInt32, height: UInt32,
    stride: UInt32, vk_format: Int32, offset: UInt64, allocation_size: UInt64,
    force_idr: Bool, timestamp_us: UInt64
  ) -> Result[interop.LockedNvencBitstream, String]
    return Err("NVENC session closed") if ffi.null?(@encoder) || ffi.null?(@bs_buf)
    if @locked_bs_slot >= 0_i8 then self.unlock_bitstream!(@locked_bs_slot.to_u8) end
    t0 = time.monotonic_ns
    slot_idx = try self.import_hprs_surface!(surface_id, image_index, dmabuf_fd, width, height, stride, vk_format, offset, allocation_size)
    entry = @hprs_slots[slot_idx.to_i64]
    need_push = !@ctx_bound
    if need_push then self.push_ctx_now! end
    bs_slot = if !ffi.null?(@bs_buf_1) then (@slot_idx & 1_u8) else 0_u8 end
    bs_buf = if bs_slot == 1_u8 && !ffi.null?(@bs_buf_1) then @bs_buf_1 else @bs_buf end
    pitch = if entry.is_array then 0_u32 else entry.stride end
    match self.encode_registered_res_locked!(entry.reg_res, pitch, entry.buf_fmt, bs_buf, bs_slot, force_idr, timestamp_us, t0)
    when Ok(locked) then Ok(locked)
    when Err(e)     then if need_push then self.pop_ctx_now! end; Err(e)
    end
  end

  pub def release_hprs_surfaces!
    return if @hprs_slots.size == 0_u64
    need_push = !@ctx_bound && !ffi.null?(@cu_ctx) && !ffi.null?(@cu.fn_ctx_push)
    if need_push then self.push_ctx_now! end
    trusted(reason: "unregister and free all cached HPRS external memory surfaces") do
      for i in 0...@hprs_slots.size.to_i64
        s = @hprs_slots[i]
        if !ffi.null?(s.reg_res) && !ffi.null?(@encoder) && !ffi.null?(@nv.fn_unreg_res)
          _ = Ffi.call[UInt32](@nv.fn_unreg_res, @encoder, s.reg_res)
        end
        if s.dev_ptr != 0_u64 && !ffi.null?(@cu.fn_mem_free) then _ = Ffi.call[Int32](@cu.fn_mem_free, s.dev_ptr) end
        if !ffi.null?(s.mip_arr) && !ffi.null?(@cu.fn_mip_destroy) then _ = Ffi.call[Int32](@cu.fn_mip_destroy, s.mip_arr) end
        if !ffi.null?(s.ext_mem) && !ffi.null?(@cu.fn_destroy_ext_mem) then _ = Ffi.call[Int32](@cu.fn_destroy_ext_mem, s.ext_mem) end
      end
    end
    if need_push && !ffi.null?(@cu.fn_ctx_pop) then self.pop_ctx_now! end
    @hprs_slots.clear!
  end

  pub def close!
    if @locked_bs_slot >= 0_i8 then self.unlock_bitstream!(@locked_bs_slot.to_u8) end
    self.release_hprs_surfaces!
    self.unregister_host_region!
    if !ffi.null?(@encoder)
      enc = @encoder; ib = @input_buf; bb0 = @bs_buf; bb1 = @bs_buf_1
      rr0 = @reg_res_0; rr1 = @reg_res_1; dp0 = @dev_ptr_0; dp1 = @dev_ptr_1; st_h = @cu_stream
      was_bound = @ctx_bound
      @encoder = Ffi.null; @input_buf = Ffi.null; @bs_buf = Ffi.null; @bs_buf_1 = Ffi.null
      @reg_res_0 = Ffi.null; @reg_res_1 = Ffi.null; @reg_fmt_0 = 0_u32; @reg_fmt_1 = 0_u32
      @dev_ptr_0 = 0_u64; @dev_ptr_1 = 0_u64; @dev_pitch = 0_u64; @cu_stream = Ffi.null
      @cuda_dma_ready = false; @ctx_bound = false
      if !was_bound && !ffi.null?(@cu.fn_ctx_push) && !ffi.null?(@cu_ctx) then self.push_ctx_now! end
      trusted(reason: "destroy NVENC buffers, CUDA ring surfaces, stream, and encoder under primary CUDA ctx") do
        if !ffi.null?(st_h) && !ffi.null?(@cu.fn_stream_sync) then _ = Ffi.call[Int32](@cu.fn_stream_sync, st_h) end
        if !ffi.null?(rr0) && !ffi.null?(@nv.fn_unreg_res) then _ = Ffi.call[UInt32](@nv.fn_unreg_res, enc, rr0) end
        if !ffi.null?(rr1) && !ffi.null?(@nv.fn_unreg_res) then _ = Ffi.call[UInt32](@nv.fn_unreg_res, enc, rr1) end
        if !ffi.null?(ib) && !ffi.null?(@nv.fn_destroy_in) then _ = Ffi.call[UInt32](@nv.fn_destroy_in, enc, ib) end
        if !ffi.null?(bb0) && !ffi.null?(@nv.fn_destroy_bs) then _ = Ffi.call[UInt32](@nv.fn_destroy_bs, enc, bb0) end
        if !ffi.null?(bb1) && !ffi.null?(@nv.fn_destroy_bs) then _ = Ffi.call[UInt32](@nv.fn_destroy_bs, enc, bb1) end
        if !ffi.null?(@nv.fn_destroy_enc) then _ = Ffi.call[UInt32](@nv.fn_destroy_enc, enc) end
        if dp0 != 0_u64 && !ffi.null?(@cu.fn_mem_free) then _ = Ffi.call[Int32](@cu.fn_mem_free, dp0) end
        if dp1 != 0_u64 && !ffi.null?(@cu.fn_mem_free) then _ = Ffi.call[Int32](@cu.fn_mem_free, dp1) end
        if !ffi.null?(st_h) && !ffi.null?(@cu.fn_stream_destroy) then _ = Ffi.call[Int32](@cu.fn_stream_destroy, st_h) end
      end
      if !ffi.null?(@cu.fn_ctx_pop) && !ffi.null?(@cu_ctx) then self.pop_ctx_now! end
    elsif @ctx_bound
      self.unbind_thread_ctx!
    end
    if !ffi.null?(@cu_ctx)
      dev = @cu_dev; @cu_ctx = Ffi.null; @cu_dev = -1_i32
      if !ffi.null?(@cu.fn_pri_rel) && dev >= 0_i32
        _ = trusted(reason: "release CUDA primary context once") do Ffi.call[Int32](@cu.fn_pri_rel, dev) end
      end
    end
    interop.dlclose_handle!(@nvenc_lib); @nvenc_lib = Ffi.null
    interop.dlclose_handle!(@cuda_lib); @cuda_lib = Ffi.null
  end
end

# ============================================================================
# Unified Multi-Vendor Live Video Encoder (Hardware NVENC -> VA-API/x264 -> Fallback)
# ============================================================================

# Verified hybrid multi-GPU vendor gate: never invoke CUDA/NVENC on AMD (0x1002) or Intel (0x8086) GPUs.
pub verified total def should_try_nvenc_for_vendor?(vendor_id: UInt32) -> res: Bool
  ensures res == (vendor_id == 0x10DE_u32 || vendor_id == 0_u32)
  ensures (vendor_id == 0x1002_u32 ==> !res)
  ensures (vendor_id == 0x8086_u32 ==> !res)

  vendor_id == 0x10DE_u32 || vendor_id == 0_u32
end

pub struct LiveVideoEncoder
  nvenc: NvencSession
  ffmpeg: interop.FfmpegFallbackEncoder
  gpu_index: UInt32
  vendor_id: UInt32
  render_node: String
  codec: frame.VideoCodec
  width: UInt16
  height: UInt16
  fps: UInt16
  bitrate_kbps: UInt64
  using_nvenc: Bool
end

impl LiveVideoEncoder
  pub def create_for_gpu(
    gpu_index: UInt32,
    vendor_id: UInt32,
    render_node: StrView,
    width: UInt16,
    height: UInt16,
    fps: UInt16,
    codec: frame.VideoCodec,
    bitrate_kbps: UInt64
  ) -> LiveVideoEncoder
    w = abi.nvenc_align_dim(width, abi.NVENC_MAX_WIDTH)
    h = abi.nvenc_align_dim(height, abi.NVENC_MAX_HEIGHT)
    eff_fps = if fps < 1_u16 then 60_u16 elsif fps > 240_u16 then 240_u16 else fps end
    eff_kbps = abi.nvenc_clamp_bitrate_kbps(bitrate_kbps)
    match codec
    when frame.VideoCodec::H264, frame.VideoCodec::Hevc
      if should_try_nvenc_for_vendor?(vendor_id)
        match NvencSession.open(gpu_index, w, h, eff_fps, codec, eff_kbps)
        when Ok(sess)
          return LiveVideoEncoder.new(
            nvenc: take sess, ffmpeg: interop.FfmpegFallbackEncoder.empty,
            gpu_index: gpu_index, vendor_id: vendor_id, render_node: render_node.to_string,
            codec: codec, width: w, height: h, fps: eff_fps,
            bitrate_kbps: eff_kbps, using_nvenc: true
          )
        when Err(_) then ()
        end
      end
      ff = interop.FfmpegFallbackEncoder.open_for_gpu(vendor_id, render_node, w, h, eff_fps, codec, eff_kbps)
      LiveVideoEncoder.new(
        nvenc: NvencSession.empty, ffmpeg: take ff,
        gpu_index: gpu_index, vendor_id: vendor_id, render_node: render_node.to_string,
        codec: codec, width: w, height: h, fps: eff_fps,
        bitrate_kbps: eff_kbps, using_nvenc: false
      )
    when _
      LiveVideoEncoder.new(
        nvenc: NvencSession.empty, ffmpeg: interop.FfmpegFallbackEncoder.empty,
        gpu_index: gpu_index, vendor_id: vendor_id, render_node: render_node.to_string,
        codec: codec, width: w, height: h, fps: eff_fps,
        bitrate_kbps: eff_kbps, using_nvenc: false
      )
    end
  end

  pub def create(gpu_index: UInt32, width: UInt16, height: UInt16, fps: UInt16, codec: frame.VideoCodec, bitrate_kbps: UInt64) -> LiveVideoEncoder
    mut vid: UInt32 = 0_u32
    mut rnode = String.new
    gpus = gpudisc.discover_host_gpus
    for i in 0_u64...gpus.size
      if gpus[i.to_i64].gpu_index == gpu_index
        vid = gpus[i.to_i64].vendor_id
        rnode = gpus[i.to_i64].render_node.clone
        break
      end
    end
    LiveVideoEncoder.create_for_gpu(gpu_index, vid, rnode, width, height, fps, codec, bitrate_kbps)
  end

  pub def using_nvenc? -> Bool = @using_nvenc
  pub def using_cuda_dma? -> Bool = @using_nvenc && @nvenc.cuda_dma_active?
  pub def bind_thread_ctx! -> Bool = if @using_nvenc then @nvenc.bind_thread_ctx! else false end
  pub def unbind_thread_ctx! = if @using_nvenc then @nvenc.unbind_thread_ctx! end
  pub def register_host_region!(ptr: RawPtr, byte_len: UInt64) -> Bool = if @using_nvenc then @nvenc.register_host_region!(ptr, byte_len) else false end
  pub def unregister_host_region! = if @using_nvenc then @nvenc.unregister_host_region! end
  pub def unlock_bitstream!(slot: UInt8) = if @using_nvenc then @nvenc.unlock_bitstream!(slot) end

  pub def encode_raw_ptr_lock_bs!(
    src_ptr: RawPtr, stride: UInt32, src_byte_len: UInt64,
    is_rgba: Bool, force_idr: Bool, timestamp_us: UInt64
  ) -> Result[interop.LockedNvencBitstream, String]
    return Err("NVENC not active") if !@using_nvenc
    @nvenc.encode_raw_ptr_lock_bs!(src_ptr, stride, src_byte_len, is_rgba, force_idr, timestamp_us)
  end

  pub def encode_hprs_lock_bs!(
    surface_id: UInt64, image_index: UInt32, dmabuf_fd: Int32, width: UInt32, height: UInt32,
    stride: UInt32, vk_format: Int32, offset: UInt64, allocation_size: UInt64,
    force_idr: Bool, timestamp_us: UInt64
  ) -> Result[interop.LockedNvencBitstream, String]
    return Err("NVENC not active") if !@using_nvenc
    @nvenc.encode_hprs_surface_lock_bs!(surface_id, image_index, dmabuf_fd, width, height, stride, vk_format, offset, allocation_size, force_idr, timestamp_us)
  end

  pub def set_bitrate!(bitrate_kbps: UInt64, force_idr: Bool) -> Bool
    eff = abi.nvenc_clamp_bitrate_kbps(bitrate_kbps)
    @bitrate_kbps = eff
    if @using_nvenc then @nvenc.reconfigure_bitrate!(eff, force_idr).ok? else @ffmpeg.bitrate_kbps = eff; false end
  end

  pub def resize!(new_w: UInt16, new_h: UInt16)
    w = abi.nvenc_align_dim(new_w, abi.NVENC_MAX_WIDTH)
    h = abi.nvenc_align_dim(new_h, abi.NVENC_MAX_HEIGHT)
    return if w == @width && h == @height
    was_bound = @using_nvenc && @nvenc.thread_ctx_bound?
    prev_pin_ptr = @nvenc.pinned_host_ptr
    prev_pin_len = @nvenc.pinned_host_len
    @width = w; @height = h
    @nvenc.close!; @ffmpeg.close!; @using_nvenc = false
    match @codec
    when frame.VideoCodec::H264, frame.VideoCodec::Hevc
      if should_try_nvenc_for_vendor?(@vendor_id)
        match NvencSession.open(@gpu_index, w, h, @fps, @codec, @bitrate_kbps)
        when Ok(sess)
          @nvenc = take sess; @using_nvenc = true
          if was_bound then _ = @nvenc.bind_thread_ctx! end
          if !ffi.null?(prev_pin_ptr) && prev_pin_len >= 4096_u64 then _ = @nvenc.register_host_region!(prev_pin_ptr, prev_pin_len) end
          return
        when Err(_) then ()
        end
      end
      @ffmpeg = interop.FfmpegFallbackEncoder.open_for_gpu(@vendor_id, @render_node, w, h, @fps, @codec, @bitrate_kbps)
    when _ then ()
    end
  end

  pub def encode_raw_ptr!(
    src_ptr: RawPtr, stride: UInt32, src_byte_len: UInt64,
    is_rgba: Bool, force_idr: Bool, timestamp_us: UInt64
  ) -> interop.EncodedVideoOutput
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
    if !ffi.null?(src_ptr) && abi.nvenc_frame_buffer_ok?(@width, @height, stride, src_byte_len)
      total = row_bytes * h_u64
      fallback_pixels = abi.alloc_zero_buf(total)
      s_stride = stride.to_u64
      if s_stride == row_bytes
        trusted(reason: "fallback single-copy from verified raw frame pointer") do ffi.memmove!(fallback_pixels.as_mut_ptr, src_ptr, total) end
      else
        for y in 0_u64...h_u64
          trusted(reason: "fallback row copy from verified raw frame pointer") do
            ffi.memmove!(ffi.ptr_add(fallback_pixels.as_mut_ptr, y * row_bytes), ffi.ptr_add(src_ptr, y * s_stride), row_bytes)
          end
        end
      end
    end
    payload = hw.encode_frame_payload(@codec, @width, @height, force_idr, fallback_pixels.as_bytes)
    t1 = time.monotonic_ns
    us = if t1 > t0 then ((t1 - t0) / 1000).to_u32 else 1_u32 end
    interop.EncodedVideoOutput.new(data: payload, is_keyframe: force_idr, encode_us: us, used_nvenc: false)
  end

  pub def encode_frame!(pixels: Bytes, stride: UInt32, is_rgba: Bool, force_idr: Bool, timestamp_us: UInt64) -> interop.EncodedVideoOutput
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
    interop.EncodedVideoOutput.new(data: payload, is_keyframe: force_idr, encode_us: us, used_nvenc: false)
  end

  pub def close!
    @nvenc.close!
    @ffmpeg.close!
    @using_nvenc = false
  end
end
