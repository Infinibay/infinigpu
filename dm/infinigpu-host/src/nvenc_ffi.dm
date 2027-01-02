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
import nvenc_hprs as nvhprs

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
      cu_dev: -1_i32, cu_ctx: Ffi.null, cu_stream: Ffi.null, encoder: Ffi.null, input_buf: Ffi.null,
      bs_buf: Ffi.null, bs_buf_1: Ffi.null, dev_ptr_0: 0_u64, dev_ptr_1: 0_u64, dev_pitch: 0_u64,
      reg_res_0: Ffi.null, reg_res_1: Ffi.null, reg_fmt_0: 0_u32, reg_fmt_1: 0_u32, cuda_dma_ready: false,
      slot_idx: 0_u8, locked_bs_slot: -1_i8, ctx_bound: false, pinned_host_ptr: Ffi.null, pinned_host_len: 0_u64,
      debug_flags: 0_u32, hprs_slots: Array[interop.HprsImportedSlot].new, enc_cfg: Array[UInt8].new,
      init_params: Array[UInt8].new, lock_in_buf: Array[UInt8].new, pic_buf: Array[UInt8].new,
      lock_bs_buf: Array[UInt8].new, reg_res_buf: Array[UInt8].new, map_res_buf: Array[UInt8].new,
      copy2d_buf: Array[UInt8].new, gpu_index: 0_u32, width: 0_u16, height: 0_u16, fps: 60_u16,
      codec_id: 0_u8, bitrate_kbps: 12_000_u64, frame_idx: 0_u32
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

  def init_encoder_and_buffers! -> Result[Unit, String]
    (ib, b0, b1) = try nvhprs.init_nvenc_session_buffers!(
      @nv, @encoder, @codec_id, @width, @height, @fps, @bitrate_kbps, mut @enc_cfg, mut @init_params
    )
    @input_buf = ib; @bs_buf = b0; @bs_buf_1 = b1
    Ok(Unit)
  end

  def register_device_ptr!(dev_ptr: UInt64, pitch: UInt32, buf_fmt: UInt32) -> RawPtr
    nvhprs.register_cuda_device_ptr!(@nv, @encoder, mut @reg_res_buf, @width, @height, dev_ptr, pitch, buf_fmt)
  end

  def init_cuda_dma_ring!
    ring = nvhprs.init_cuda_dma_ring_buffers!(@cu, @nv, @encoder, mut @reg_res_buf, @width, @height)
    @cu_stream = ring.cu_stream
    @dev_ptr_0 = ring.dev_ptr_0; @dev_ptr_1 = ring.dev_ptr_1; @dev_pitch = ring.dev_pitch
    @reg_res_0 = ring.reg_res_0; @reg_res_1 = ring.reg_res_1
    @reg_fmt_0 = ring.reg_fmt_0; @reg_fmt_1 = ring.reg_fmt_1
    @cuda_dma_ready = ring.ready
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
    enc = match nvhprs.open_nvenc_encode_session_ex(nv, cu_ctx)
    when Ok(h) then h
    when Err(e)
      mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      trusted(reason: "cleanup after nvEncOpenEncodeSessionEx failure") do
        _ = Ffi.call[Int32](cu.fn_ctx_pop, popped.as_mut_ptr)
        _ = Ffi.call[Int32](cu.fn_pri_rel, cu_dev)
      end
      interop.dlclose_handle!(nvenc_lib); interop.dlclose_handle!(cuda_lib)
      return Err(e)
    end

    mut sess = NvencSession.new(
      cuda_lib: cuda_lib, nvenc_lib: nvenc_lib, cu: cu, nv: nv, cu_dev: cu_dev, cu_ctx: cu_ctx,
      cu_stream: Ffi.null, encoder: enc, input_buf: Ffi.null, bs_buf: Ffi.null, bs_buf_1: Ffi.null,
      dev_ptr_0: 0_u64, dev_ptr_1: 0_u64, dev_pitch: 0_u64, reg_res_0: Ffi.null, reg_res_1: Ffi.null,
      reg_fmt_0: 0_u32, reg_fmt_1: 0_u32, cuda_dma_ready: false, slot_idx: 0_u8, locked_bs_slot: -1_i8,
      ctx_bound: false, pinned_host_ptr: Ffi.null, pinned_host_len: 0_u64,
      debug_flags: dtrace.load_debug_flags_from_env, hprs_slots: Array[interop.HprsImportedSlot].new,
      enc_cfg: abi.alloc_zero_buf(abi.SZ_ENC_CFG), init_params: abi.alloc_zero_buf(abi.SZ_INIT_PARAMS),
      lock_in_buf: abi.alloc_zero_buf(abi.SZ_LOCK_IN), pic_buf: abi.alloc_zero_buf(abi.SZ_PIC_PARAMS),
      lock_bs_buf: abi.alloc_zero_buf(abi.SZ_LOCK_BS), reg_res_buf: abi.alloc_zero_buf(abi.SZ_REGISTER_RES),
      map_res_buf: abi.alloc_zero_buf(abi.SZ_MAP_INPUT), copy2d_buf: abi.alloc_zero_buf(abi.SZ_CU_COPY2D),
      gpu_index: gpu_index, width: w, height: h, fps: eff_fps, codec_id: cid, bitrate_kbps: eff_kbps, frame_idx: 0_u32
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
    ok = nvhprs.pin_cuda_host_region!(@cu, ptr, byte_len)
    if need_push then self.pop_ctx_now! end
    if dtrace.trace_enabled?(@debug_flags, dtrace.TRACE_VIDEO) then dtrace.trace_log(@debug_flags, dtrace.TRACE_VIDEO, "nvenc_pin", "bytes=#{byte_len} ok=#{ok}") end
    if ok then @pinned_host_ptr = ptr; @pinned_host_len = byte_len; true else false end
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
      abi.nvenc_avg_bitrate_bps(eff).to_u32, abi.nvenc_max_bitrate_bps(eff).to_u32,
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
    nvhprs.copy_bgra_or_swizzle_rgba_to_surface!(dst_ptr, dst_pitch.to_u64, src_ptr, src_stride.to_u64, @width, @height, is_rgba)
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

  pub def import_hprs_surface!(
    surface_id: UInt64, image_index: UInt32, dmabuf_fd: Int32, reg_generation: UInt64, width: UInt32, height: UInt32,
    stride: UInt32, vk_format: Int32, offset: UInt64, allocation_size: UInt64
  ) -> Result[UInt32, String]
    return Err("NVENC session closed") if ffi.null?(@encoder) || ffi.null?(@cu_ctx)
    return Err("CUDA external memory APIs unavailable") if ffi.null?(@cu.fn_import_ext_mem) || ffi.null?(@cu.fn_destroy_ext_mem) || ffi.null?(@nv.fn_reg_res) || ffi.null?(@nv.fn_map_res)
    return Err("invalid HPRS external memory fd or size") if dmabuf_fd < 0_i32 || allocation_size == 0_u64 || width < 64_u32 || height < 64_u32
    mut stale_same_key = false
    for i in 0...@hprs_slots.size.to_i64
      s = @hprs_slots[i]
      if !ffi.null?(s.reg_res) && interop.hprs_slot_cache_hit?(
        s.surface_id, s.image_index, s.dmabuf_fd, s.reg_generation, s.width, s.height,
        surface_id, image_index, dmabuf_fd, reg_generation, width, height
      )
        return Ok(i.to_u32)
      elsif s.surface_id == surface_id && s.image_index == image_index
        stale_same_key = true
      end
    end
    if stale_same_key || @hprs_slots.size >= 4_u64 then self.release_hprs_surfaces! end
    need_push = !@ctx_bound
    if need_push then self.push_ctx_now! end
    slot = match nvhprs.import_hprs_ext_mem_slot!(
      @cu, @nv, @encoder, mut @reg_res_buf,
      surface_id, image_index, dmabuf_fd, reg_generation, width, height, stride, vk_format, offset, allocation_size
    )
    when Ok(s)  then s
    when Err(e) then if need_push then self.pop_ctx_now! end; return Err(e)
    end
    if need_push then self.pop_ctx_now! end
    idx = @hprs_slots.size.to_u32
    @hprs_slots.push!(slot)
    Ok(idx)
  end

  pub def encode_hprs_surface_lock_bs!(
    surface_id: UInt64, image_index: UInt32, dmabuf_fd: Int32, reg_generation: UInt64, width: UInt32, height: UInt32,
    stride: UInt32, vk_format: Int32, offset: UInt64, allocation_size: UInt64,
    force_idr: Bool, timestamp_us: UInt64
  ) -> Result[interop.LockedNvencBitstream, String]
    return Err("NVENC session closed") if ffi.null?(@encoder) || ffi.null?(@bs_buf)
    if @locked_bs_slot >= 0_i8 then self.unlock_bitstream!(@locked_bs_slot.to_u8) end
    t0 = time.monotonic_ns
    slot_idx = try self.import_hprs_surface!(surface_id, image_index, dmabuf_fd, reg_generation, width, height, stride, vk_format, offset, allocation_size)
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
    nvhprs.release_hprs_slots!(@cu, @nv, @encoder, mut @hprs_slots)
    if need_push && !ffi.null?(@cu.fn_ctx_pop) then self.pop_ctx_now! end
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
      nvhprs.destroy_nvenc_session_handles!(@cu, @nv, enc, ib, bb0, bb1, rr0, rr1, dp0, dp1, st_h)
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
    gpu_index: UInt32, vendor_id: UInt32, render_node: StrView,
    width: UInt16, height: UInt16, fps: UInt16, codec: frame.VideoCodec, bitrate_kbps: UInt64
  ) -> LiveVideoEncoder
    w = abi.nvenc_align_dim(width, abi.NVENC_MAX_WIDTH)
    h = abi.nvenc_align_dim(height, abi.NVENC_MAX_HEIGHT)
    eff_fps = if fps < 1_u16 then 60_u16 elsif fps > 240_u16 then 240_u16 else fps end
    eff_kbps = abi.nvenc_clamp_bitrate_kbps(bitrate_kbps)
    mut nv = NvencSession.empty
    mut ff = interop.FfmpegFallbackEncoder.empty
    mut use_nv = false
    match codec
    when frame.VideoCodec::H264, frame.VideoCodec::Hevc
      if should_try_nvenc_for_vendor?(vendor_id)
        match NvencSession.open(gpu_index, w, h, eff_fps, codec, eff_kbps)
        when Ok(sess) then nv = take sess; use_nv = true
        when Err(_)   then ()
        end
      end
      if !use_nv
        ff = interop.FfmpegFallbackEncoder.open_for_gpu(vendor_id, render_node, w, h, eff_fps, codec, eff_kbps)
      end
    when _ then ()
    end
    LiveVideoEncoder.new(
      nvenc: take nv, ffmpeg: take ff, gpu_index: gpu_index, vendor_id: vendor_id,
      render_node: render_node.to_string, codec: codec, width: w, height: h,
      fps: eff_fps, bitrate_kbps: eff_kbps, using_nvenc: use_nv
    )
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
  pub def current_bitrate_kbps -> UInt64 = @bitrate_kbps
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
    surface_id: UInt64, image_index: UInt32, dmabuf_fd: Int32, reg_generation: UInt64, width: UInt32, height: UInt32,
    stride: UInt32, vk_format: Int32, offset: UInt64, allocation_size: UInt64,
    force_idr: Bool, timestamp_us: UInt64
  ) -> Result[interop.LockedNvencBitstream, String]
    return Err("NVENC not active") if !@using_nvenc
    @nvenc.encode_hprs_surface_lock_bs!(surface_id, image_index, dmabuf_fd, reg_generation, width, height, stride, vk_format, offset, allocation_size, force_idr, timestamp_us)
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
    if !ffi.null?(src_ptr) && abi.nvenc_frame_buffer_ok?(@width, @height, stride, src_byte_len)
      fallback_pixels = abi.alloc_zero_buf(row_bytes * @height.to_u64)
      nvhprs.copy_bgra_or_swizzle_rgba_to_surface!(fallback_pixels.as_mut_ptr, row_bytes, src_ptr, stride.to_u64, @width, @height, false)
    end
    payload = hw.encode_frame_payload(@codec, @width, @height, force_idr, fallback_pixels.as_bytes)
    t1 = time.monotonic_ns
    us = if t1 > t0 then ((t1 - t0) / 1000).to_u32 else 1_u32 end
    interop.EncodedVideoOutput.new(data: payload, is_keyframe: force_idr, encode_us: us, used_nvenc: false)
  end

  pub def encode_frame!(pixels: Bytes, stride: UInt32, is_rgba: Bool, force_idr: Bool, timestamp_us: UInt64) -> interop.EncodedVideoOutput = self.encode_raw_ptr!(pixels.as_ptr, stride, pixels.size, is_rgba, force_idr, timestamp_us)
  pub def close!
    @nvenc.close!; @ffmpeg.close!; @using_nvenc = false
  end
end
