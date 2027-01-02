# InfiniGPU Host — NVENC CUDA DMA Ring Initialization & HPRS Vulkan External Memory Import
# Owns:    `CudaDmaRingInit`, `init_cuda_dma_ring_buffers!`, `import_hprs_ext_mem_slot!`, `release_hprs_slots!`.
# Flow:    nvenc_ffi (NvencSession) -> nvenc_hprs -> CUDA Driver API (pitch alloc / cuImportExternalMemory) & NVENC register
# Failure: Cleans up partial allocations/FDs on every error path and returns human-readable `dtrace.cu_result_name` strings.
# Debug:   INFINIGPU_DEBUG=video|hprs; all NVENC/CUDA struct layouts come from named `nvenc_abi` constants.

module InfiniGpuHostNvencHprs

import std.os.ffi as ffi
import infinigpu_proto.debug_trace as dtrace
import nvenc_abi as abi
import nvenc_cuda_interop as interop

extern_spec("nvenc_hprs_libc")
  def c_dup(fd: Int32) -> Int32 as "dup"
  def c_close(fd: Int32) -> Int32 as "close"
end

pub struct CudaDmaRingInit
  cu_stream: RawPtr
  dev_ptr_0: UInt64
  dev_ptr_1: UInt64
  dev_pitch: UInt64
  reg_res_0: RawPtr
  reg_res_1: RawPtr
  reg_fmt_0: UInt32
  reg_fmt_1: UInt32
  ready: Bool
end

pub def register_cuda_device_ptr!(
  nv: interop.NvencApiTable,
  encoder: RawPtr,
  mut reg_res_buf: Array[UInt8],
  width: UInt16,
  height: UInt16,
  dev_ptr: UInt64,
  pitch: UInt32,
  buf_fmt: UInt32
) -> RawPtr
  return Ffi.null if ffi.null?(encoder) || ffi.null?(nv.fn_reg_res)
  if reg_res_buf.size < abi.SZ_REGISTER_RES then reg_res_buf = abi.alloc_zero_buf(abi.SZ_REGISTER_RES) end
  abi.write_register_resource!(mut reg_res_buf, abi.NV_ENC_INPUT_RESOURCE_CUDADEVICEPTR, width.to_u32, height.to_u32, pitch, dev_ptr, buf_fmt)
  st = trusted(reason: "nvEncRegisterResource CUDA device pointer") do
    Ffi.call[UInt32](nv.fn_reg_res, encoder, reg_res_buf.as_mut_ptr)
  end
  return Ffi.null if st != 0_u32
  trusted(reason: "read registeredResource handle") do ffi.u64_to_ptr(ffi.read_u64(reg_res_buf.as_ptr, abi.OFF_REG_RES_OUT)) end
end

pub def init_cuda_dma_ring_buffers!(
  cu: interop.CudaApiTable,
  nv: interop.NvencApiTable,
  encoder: RawPtr,
  mut reg_res_buf: Array[UInt8],
  width: UInt16,
  height: UInt16
) -> CudaDmaRingInit
  mut res = CudaDmaRingInit.new(
    cu_stream: Ffi.null, dev_ptr_0: 0_u64, dev_ptr_1: 0_u64, dev_pitch: 0_u64,
    reg_res_0: Ffi.null, reg_res_1: Ffi.null, reg_fmt_0: 0_u32, reg_fmt_1: 0_u32, ready: false
  )
  return res if ffi.null?(cu.fn_stream_create) || ffi.null?(cu.fn_mem_alloc_pitch) || ffi.null?(cu.fn_mem_free) ||
                ffi.null?(cu.fn_memcpy_2d_async) || ffi.null?(nv.fn_reg_res) || ffi.null?(nv.fn_unreg_res) ||
                ffi.null?(nv.fn_map_res) || ffi.null?(nv.fn_unmap_res)
  mut stream_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
  rc_st = trusted(reason: "cuStreamCreate(NON_BLOCKING)") do Ffi.call[Int32](cu.fn_stream_create, stream_out.as_mut_ptr, abi.CU_STREAM_NON_BLOCKING) end
  return res if rc_st != 0_i32 || stream_out[0] == 0_u64
  res.cu_stream = trusted(reason: "cast CUstream handle") do ffi.u64_to_ptr(stream_out[0]) end
  if !ffi.null?(nv.fn_set_streams)
    _ = trusted(reason: "nvEncSetIOCudaStreams(&cu_stream, &cu_stream)") do
      Ffi.call[UInt32](nv.fn_set_streams, encoder, stream_out.as_mut_ptr, stream_out.as_mut_ptr)
    end
  end
  row_b = width.to_u64 * 4_u64
  mut dp0: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
  mut p0: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
  mut dp1: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
  mut p1: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
  rc0 = trusted(reason: "cuMemAllocPitch_v2 slot 0") do Ffi.call[Int32](cu.fn_mem_alloc_pitch, dp0.as_mut_ptr, p0.as_mut_ptr, row_b, height.to_u64, 16_u32) end
  rc1 = if rc0 == 0_i32
    trusted(reason: "cuMemAllocPitch_v2 slot 1") do Ffi.call[Int32](cu.fn_mem_alloc_pitch, dp1.as_mut_ptr, p1.as_mut_ptr, row_b, height.to_u64, 16_u32) end
  else
    -1_i32
  end
  if rc0 != 0_i32 || rc1 != 0_i32 || dp0[0] == 0_u64 || dp1[0] == 0_u64 || p0[0] != p1[0] || p0[0] < row_b
    trusted(reason: "free partially allocated CUDA pitch surfaces") do
      if dp0[0] != 0_u64 then _ = Ffi.call[Int32](cu.fn_mem_free, dp0[0]) end
      if dp1[0] != 0_u64 then _ = Ffi.call[Int32](cu.fn_mem_free, dp1[0]) end
    end
    return res
  end
  res.dev_ptr_0 = dp0[0]; res.dev_ptr_1 = dp1[0]; res.dev_pitch = p0[0]
  r0 = register_cuda_device_ptr!(nv, encoder, mut reg_res_buf, width, height, dp0[0], p0[0].to_u32, abi.NV_ENC_BUFFER_FORMAT_ARGB)
  r1 = if !ffi.null?(r0) then register_cuda_device_ptr!(nv, encoder, mut reg_res_buf, width, height, dp1[0], p1[0].to_u32, abi.NV_ENC_BUFFER_FORMAT_ARGB) else Ffi.null end
  if !ffi.null?(r0) && !ffi.null?(r1)
    res.reg_res_0 = r0; res.reg_fmt_0 = abi.NV_ENC_BUFFER_FORMAT_ARGB
    res.reg_res_1 = r1; res.reg_fmt_1 = abi.NV_ENC_BUFFER_FORMAT_ARGB
    res.ready = true
  end
  res
end

def map_hprs_linear_buffer!(
  cu: interop.CudaApiTable,
  nv: interop.NvencApiTable,
  encoder: RawPtr,
  mut reg_res_buf: Array[UInt8],
  ext_mem: RawPtr,
  width: UInt32,
  height: UInt32,
  stride: UInt32,
  offset: UInt64,
  alloc_size: UInt64,
  buf_fmt: UInt32
) -> (UInt64, RawPtr)
  return (0_u64, Ffi.null) if stride < width * 4_u32 || ffi.null?(cu.fn_ext_mem_get_buf) || offset >= alloc_size
  mut bdesc = abi.alloc_zero_buf(abi.SZ_CU_EXT_BUF)
  abi.write_cuda_ext_mem_buf!(mut bdesc, offset, alloc_size - offset)
  mut dp_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
  rc = trusted(reason: "cuExternalMemoryGetMappedBuffer for linear HPRS swapchain image") do
    Ffi.call[Int32](cu.fn_ext_mem_get_buf, dp_out.as_mut_ptr, ext_mem, bdesc.as_ptr)
  end
  return (0_u64, Ffi.null) if rc != 0_i32 || dp_out[0] == 0_u64
  if reg_res_buf.size < abi.SZ_REGISTER_RES then reg_res_buf = abi.alloc_zero_buf(abi.SZ_REGISTER_RES) end
  abi.write_register_resource!(mut reg_res_buf, abi.NV_ENC_INPUT_RESOURCE_CUDADEVICEPTR, width, height, stride, dp_out[0], buf_fmt)
  st_r = trusted(reason: "nvEncRegisterResource HPRS linear CUDADEVICEPTR") do Ffi.call[UInt32](nv.fn_reg_res, encoder, reg_res_buf.as_mut_ptr) end
  if st_r == 0_u32
    rr = trusted(reason: "read HPRS registeredResource") do ffi.u64_to_ptr(ffi.read_u64(reg_res_buf.as_ptr, abi.OFF_REG_RES_OUT)) end
    if !ffi.null?(rr) then return (dp_out[0], rr) end
  end
  if !ffi.null?(cu.fn_mem_free) then _ = trusted(reason: "free mapped dev_ptr on register failure") do Ffi.call[Int32](cu.fn_mem_free, dp_out[0]) end end
  (0_u64, Ffi.null)
end

def map_hprs_cuda_array!(
  cu: interop.CudaApiTable,
  nv: interop.NvencApiTable,
  encoder: RawPtr,
  mut reg_res_buf: Array[UInt8],
  ext_mem: RawPtr,
  width: UInt32,
  height: UInt32,
  offset: UInt64,
  buf_fmt: UInt32
) -> (RawPtr, RawPtr, RawPtr)
  return (Ffi.null, Ffi.null, Ffi.null) if ffi.null?(cu.fn_ext_mem_get_mip) || ffi.null?(cu.fn_mip_get_level)
  mut mdesc = abi.alloc_zero_buf(abi.SZ_CU_EXT_MIP)
  abi.write_cuda_ext_mem_mip!(mut mdesc, offset, width, height)
  mut mip_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
  rc_m = trusted(reason: "cuExternalMemoryGetMappedMipmappedArray") do Ffi.call[Int32](cu.fn_ext_mem_get_mip, mip_out.as_mut_ptr, ext_mem, mdesc.as_ptr) end
  return (Ffi.null, Ffi.null, Ffi.null) if rc_m != 0_i32 || mip_out[0] == 0_u64
  mip_arr = trusted(reason: "cast CUmipmappedArray") do ffi.u64_to_ptr(mip_out[0]) end
  mut arr_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
  rc_l = trusted(reason: "cuMipmappedArrayGetLevel(0)") do Ffi.call[Int32](cu.fn_mip_get_level, arr_out.as_mut_ptr, mip_arr, 0_u32) end
  if rc_l == 0_i32 && arr_out[0] != 0_u64
    cu_arr = trusted(reason: "cast CUarray") do ffi.u64_to_ptr(arr_out[0]) end
    if reg_res_buf.size < abi.SZ_REGISTER_RES then reg_res_buf = abi.alloc_zero_buf(abi.SZ_REGISTER_RES) end
    abi.write_register_resource!(mut reg_res_buf, abi.NV_ENC_INPUT_RESOURCE_CUDAARRAY, width, height, 0_u32, arr_out[0], buf_fmt)
    st_r = trusted(reason: "nvEncRegisterResource HPRS CUDAARRAY") do Ffi.call[UInt32](nv.fn_reg_res, encoder, reg_res_buf.as_mut_ptr) end
    if st_r == 0_u32
      rr = trusted(reason: "read HPRS CUDAARRAY registeredResource") do ffi.u64_to_ptr(ffi.read_u64(reg_res_buf.as_ptr, abi.OFF_REG_RES_OUT)) end
      if !ffi.null?(rr) then return (mip_arr, cu_arr, rr) end
    end
  end
  if !ffi.null?(cu.fn_mip_destroy) then _ = trusted(reason: "destroy unused mipmapped array") do Ffi.call[Int32](cu.fn_mip_destroy, mip_arr) end end
  (Ffi.null, Ffi.null, Ffi.null)
end

pub def import_hprs_ext_mem_slot!(
  cu: interop.CudaApiTable,
  nv: interop.NvencApiTable,
  encoder: RawPtr,
  mut reg_res_buf: Array[UInt8],
  surface_id: UInt64,
  image_index: UInt32,
  dmabuf_fd: Int32,
  reg_generation: UInt64,
  width: UInt32,
  height: UInt32,
  stride: UInt32,
  vk_format: Int32,
  offset: UInt64,
  allocation_size: UInt64
) -> Result[interop.HprsImportedSlot, String]
  dup_fd = trusted(reason: "dup HPRS opaque memory fd for cuImportExternalMemory ownership") do nvenc_hprs_libc.c_dup(dmabuf_fd) end
  return Err("dup(dmabuf_fd) failed") if dup_fd < 0_i32

  mut ext_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
  mut hdesc = abi.alloc_zero_buf(abi.SZ_CU_EXT_HANDLE)
  abi.write_cuda_ext_mem_handle!(mut hdesc, dup_fd, allocation_size, 0_u32)
  mut rc_imp = trusted(reason: "cuImportExternalMemory(OPAQUE_FD)") do Ffi.call[Int32](cu.fn_import_ext_mem, ext_out.as_mut_ptr, hdesc.as_ptr) end
  if rc_imp != 0_i32
    abi.write_cuda_ext_mem_handle!(mut hdesc, dup_fd, allocation_size, abi.CUDA_EXT_MEM_DEDICATED)
    rc_imp = trusted(reason: "cuImportExternalMemory(DEDICATED) fallback") do Ffi.call[Int32](cu.fn_import_ext_mem, ext_out.as_mut_ptr, hdesc.as_ptr) end
  end
  if rc_imp != 0_i32 || ext_out[0] == 0_u64
    _ = trusted(reason: "close dup_fd after cuImportExternalMemory failure") do nvenc_hprs_libc.c_close(dup_fd) end
    return Err("cuImportExternalMemory failed: rc=#{rc_imp} (#{dtrace.cu_result_name(rc_imp.to_u32)})")
  end
  ext_mem = trusted(reason: "cast CUexternalMemory") do ffi.u64_to_ptr(ext_out[0]) end
  buf_fmt = abi.nvenc_vk_format_to_buffer_format(vk_format)

  (dev_ptr, reg_res_0) = map_hprs_linear_buffer!(cu, nv, encoder, mut reg_res_buf, ext_mem, width, height, stride, offset, allocation_size, buf_fmt)
  mut reg_res: RawPtr = reg_res_0
  mut mip_arr: RawPtr = Ffi.null
  mut cu_arr: RawPtr = Ffi.null
  mut is_array = false
  if ffi.null?(reg_res)
    (m_a, c_a, r_a) = map_hprs_cuda_array!(cu, nv, encoder, mut reg_res_buf, ext_mem, width, height, offset, buf_fmt)
    mip_arr = m_a; cu_arr = c_a; reg_res = r_a
    is_array = !ffi.null?(reg_res)
  end
  if ffi.null?(reg_res)
    _ = trusted(reason: "destroy CUDA external memory on mapping failure") do Ffi.call[Int32](cu.fn_destroy_ext_mem, ext_mem) end
    return Err("failed to map or register HPRS external memory surface")
  end
  Ok(interop.HprsImportedSlot.new(
    surface_id: surface_id, image_index: image_index, dmabuf_fd: dmabuf_fd, reg_generation: reg_generation,
    width: width, height: height, stride: stride, vk_format: vk_format, ext_mem: ext_mem, dev_ptr: dev_ptr,
    mip_arr: mip_arr, cu_arr: cu_arr, reg_res: reg_res, buf_fmt: buf_fmt, is_array: is_array
  ))
end

pub def release_hprs_slots!(cu: interop.CudaApiTable, nv: interop.NvencApiTable, encoder: RawPtr, mut slots: Array[interop.HprsImportedSlot])
  trusted(reason: "unregister and free all cached HPRS external memory surfaces") do
    for i in 0...slots.size.to_i64
      s = slots[i]
      if !ffi.null?(s.reg_res) && !ffi.null?(encoder) && !ffi.null?(nv.fn_unreg_res)
        _ = Ffi.call[UInt32](nv.fn_unreg_res, encoder, s.reg_res)
      end
      if s.dev_ptr != 0_u64 && !ffi.null?(cu.fn_mem_free) then _ = Ffi.call[Int32](cu.fn_mem_free, s.dev_ptr) end
      if !ffi.null?(s.mip_arr) && !ffi.null?(cu.fn_mip_destroy) then _ = Ffi.call[Int32](cu.fn_mip_destroy, s.mip_arr) end
      if !ffi.null?(s.ext_mem) && !ffi.null?(cu.fn_destroy_ext_mem) then _ = Ffi.call[Int32](cu.fn_destroy_ext_mem, s.ext_mem) end
    end
  end
  slots.clear!
end

# Reads back an active HPRS linear Vulkan OPAQUE_FD surface into tightly-packed 4-bpp pixels
# via CUDA External Memory + cuMemcpyDtoH_v2 so `/vm/:id/thumbnail` captures live WDDM/Helios frames
# instead of stale UEFI GOP HFB0 boot pixels. Cleans up every CUDA handle and dup'd FD on all paths.
pub def readback_hprs_linear_pixels(
  dmabuf_fd: Int32,
  width: UInt32,
  height: UInt32,
  stride: UInt32,
  offset: UInt64,
  allocation_size: UInt64
) -> Result[Array[UInt8], String]
  return Err("invalid HPRS fd or dimensions") if dmabuf_fd < 0_i32 || width == 0_u32 || height == 0_u32 || width > 7680_u32 || height > 4320_u32
  row_bytes = width.to_u64 * 4_u64
  eff_stride = if stride.to_u64 >= row_bytes then stride.to_u64 else row_bytes end
  need_bytes = eff_stride * height.to_u64
  return Err("HPRS surface bounds invalid") if offset >= allocation_size || allocation_size - offset < need_bytes

  cuda_lib = try interop.dlopen_cuda_only
  cu = match interop.resolve_cuda_api(cuda_lib)
  when Ok(t)  then t
  when Err(e) then interop.dlclose_handle!(cuda_lib); return Err(e)
  end
  if ffi.null?(cu.fn_import_ext_mem) || ffi.null?(cu.fn_destroy_ext_mem) ||
     ffi.null?(cu.fn_ext_mem_get_buf) || ffi.null?(cu.fn_memcpy_dtoh) || ffi.null?(cu.fn_mem_free)
    interop.dlclose_handle!(cuda_lib)
    return Err("CUDA external memory DtoH symbols unavailable")
  end

  rc_init = trusted(reason: "cuInit(0) for HPRS thumbnail readback") do Ffi.call[Int32](cu.fn_init, 0_u32) end
  if rc_init != 0_i32
    interop.dlclose_handle!(cuda_lib)
    return Err("cuInit failed")
  end
  mut dev_cnt: FixedArray[Int32, 1] = FixedArray.filled(0_i32)
  rc_cnt = trusted(reason: "cuDeviceGetCount for multi-GPU HPRS readback") do Ffi.call[Int32](cu.fn_dev_cnt, dev_cnt.as_mut_ptr) end
  if rc_cnt != 0_i32 || dev_cnt[0] <= 0_i32
    interop.dlclose_handle!(cuda_lib)
    return Err("no CUDA devices available")
  end

  # Probe each CUDA device (handles multi-GPU hosts where Vulkan ordinal != CUDA ordinal)
  max_devs = if dev_cnt[0] > 8_i32 then 8_i32 else dev_cnt[0] end
  for ord in 0...max_devs.to_i64
    mut cu_dev_arr: FixedArray[Int32, 1] = FixedArray.filled(0_i32)
    if trusted(reason: "cuDeviceGet") do Ffi.call[Int32](cu.fn_dev_get, cu_dev_arr.as_mut_ptr, ord.to_i32) end != 0_i32
      next
    end
    cu_dev = cu_dev_arr[0]
    mut cu_ctx_arr: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    if trusted(reason: "cuDevicePrimaryCtxRetain") do Ffi.call[Int32](cu.fn_pri_ret, cu_ctx_arr.as_mut_ptr, cu_dev) end != 0_i32 || cu_ctx_arr[0] == 0_u64
      next
    end
    cu_ctx = trusted(reason: "cast CUcontext") do ffi.u64_to_ptr(cu_ctx_arr[0]) end
    if trusted(reason: "cuCtxPushCurrent_v2") do Ffi.call[Int32](cu.fn_ctx_push, cu_ctx) end != 0_i32
      _ = trusted(reason: "release primary ctx on push failure") do Ffi.call[Int32](cu.fn_pri_rel, cu_dev) end
      next
    end

    dup_fd = trusted(reason: "dup HPRS dmabuf fd for thumbnail cuImportExternalMemory") do nvenc_hprs_libc.c_dup(dmabuf_fd) end
    mut ext_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    mut rc_imp: Int32 = -1_i32
    if dup_fd >= 0_i32
      mut hdesc = abi.alloc_zero_buf(abi.SZ_CU_EXT_HANDLE)
      abi.write_cuda_ext_mem_handle!(mut hdesc, dup_fd, allocation_size, 0_u32)
      rc_imp = trusted(reason: "cuImportExternalMemory(OPAQUE_FD)") do Ffi.call[Int32](cu.fn_import_ext_mem, ext_out.as_mut_ptr, hdesc.as_ptr) end
      if rc_imp != 0_i32
        abi.write_cuda_ext_mem_handle!(mut hdesc, dup_fd, allocation_size, abi.CUDA_EXT_MEM_DEDICATED)
        rc_imp = trusted(reason: "cuImportExternalMemory(DEDICATED)") do Ffi.call[Int32](cu.fn_import_ext_mem, ext_out.as_mut_ptr, hdesc.as_ptr) end
      end
      if rc_imp != 0_i32 || ext_out[0] == 0_u64
        _ = trusted(reason: "close unused dup_fd after failed cuImportExternalMemory") do nvenc_hprs_libc.c_close(dup_fd) end
      end
    end

    mut ok_read = false
    mut pixels = Array[UInt8].new
    if rc_imp == 0_i32 && ext_out[0] != 0_u64
      ext_mem = trusted(reason: "cast CUexternalMemory") do ffi.u64_to_ptr(ext_out[0]) end
      mut bdesc = abi.alloc_zero_buf(abi.SZ_CU_EXT_BUF)
      abi.write_cuda_ext_mem_buf!(mut bdesc, offset, allocation_size - offset)
      mut dp_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
      rc_map = trusted(reason: "cuExternalMemoryGetMappedBuffer for thumbnail") do
        Ffi.call[Int32](cu.fn_ext_mem_get_buf, dp_out.as_mut_ptr, ext_mem, bdesc.as_ptr)
      end
      if rc_map == 0_i32 && dp_out[0] != 0_u64
        out_len = row_bytes * height.to_u64
        pixels = Array[UInt8].filled(out_len, 0_u8)
        if eff_stride == row_bytes
          rc_cp = trusted(reason: "cuMemcpyDtoH_v2 full linear HPRS frame for thumbnail") do
            Ffi.call[Int32](cu.fn_memcpy_dtoh, pixels.as_mut_ptr, dp_out[0], out_len)
          end
          ok_read = rc_cp == 0_i32
        else
          ok_read = true
          for ry in 0...height.to_i64
            dst_p = trusted(reason: "row dst pointer") do ffi.ptr_add(pixels.as_mut_ptr, ry.to_u64 * row_bytes) end
            src_dp = dp_out[0] + ry.to_u64 * eff_stride
            rc_r = trusted(reason: "cuMemcpyDtoH_v2 strided HPRS row for thumbnail") do
              Ffi.call[Int32](cu.fn_memcpy_dtoh, dst_p, src_dp, row_bytes)
            end
            if rc_r != 0_i32 then ok_read = false; break end
          end
        end
        _ = trusted(reason: "cuMemFree_v2 mapped HPRS thumbnail buffer") do Ffi.call[Int32](cu.fn_mem_free, dp_out[0]) end
      end
      _ = trusted(reason: "cuDestroyExternalMemory thumbnail handle") do Ffi.call[Int32](cu.fn_destroy_ext_mem, ext_mem) end
    end

    mut popped: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
    _ = trusted(reason: "cuCtxPopCurrent_v2") do Ffi.call[Int32](cu.fn_ctx_pop, popped.as_mut_ptr) end
    _ = trusted(reason: "cuDevicePrimaryCtxRelease_v2") do Ffi.call[Int32](cu.fn_pri_rel, cu_dev) end
    if ok_read
      interop.dlclose_handle!(cuda_lib)
      return Ok(pixels)
    end
  end

  interop.dlclose_handle!(cuda_lib)
  Err("failed to read back HPRS surface on any CUDA device")
end

pub def init_nvenc_session_buffers!(
  nv: interop.NvencApiTable,
  encoder: RawPtr,
  codec_id: UInt8,
  width: UInt16,
  height: UInt16,
  fps: UInt16,
  bitrate_kbps: UInt64,
  mut enc_cfg: Array[UInt8],
  mut init_params: Array[UInt8]
) -> Result[(RawPtr, RawPtr, RawPtr), String]
  return Err("NVENC API table uninitialized") if ffi.null?(encoder) || ffi.null?(nv.fn_get_preset)
  enc_lo = if codec_id == 0_u8 then abi.GUID_H264_LO else abi.GUID_HEVC_LO end
  enc_hi = if codec_id == 0_u8 then abi.GUID_H264_HI else abi.GUID_HEVC_HI end
  prof_lo = if codec_id == 0_u8 then abi.GUID_H264_HIGH_LO else abi.GUID_HEVC_MAIN_LO end
  prof_hi = if codec_id == 0_u8 then abi.GUID_H264_HIGH_HI else abi.GUID_HEVC_MAIN_HI end

  mut preset_cfg = abi.alloc_zero_buf(abi.SZ_PRESET_CFG)
  abi.write_preset_config_versions!(mut preset_cfg)
  st_p = trusted(reason: "nvEncGetEncodePresetConfigEx(P4, LOW_LATENCY)") do
    Ffi.call[UInt32](nv.fn_get_preset, encoder, enc_lo, enc_hi, abi.GUID_PRESET_P4_LO, abi.GUID_PRESET_P4_HI, abi.NV_ENC_TUNING_LOW_LATENCY, preset_cfg.as_mut_ptr)
  end
  return Err("nvEncGetEncodePresetConfigEx failed: st=#{st_p} (#{dtrace.nvenc_status_name(st_p)})") if st_p != 0_u32

  avg_bps = abi.nvenc_avg_bitrate_bps(bitrate_kbps).to_u32
  max_bps = abi.nvenc_max_bitrate_bps(bitrate_kbps).to_u32
  vbv_bits = abi.nvenc_vbv_bits(bitrate_kbps, fps).to_u32
  gop_len = abi.nvenc_gop_length(fps)
  abi.configure_ull_vbr_enc_cfg!(mut enc_cfg, preset_cfg, codec_id, prof_lo, prof_hi, avg_bps, max_bps, vbv_bits, gop_len)
  abi.write_init_params!(mut init_params, enc_cfg.as_ptr, enc_lo, enc_hi, width, height, fps)

  st_i = trusted(reason: "nvEncInitializeEncoder") do Ffi.call[UInt32](nv.fn_init_enc, encoder, init_params.as_mut_ptr) end
  return Err("nvEncInitializeEncoder failed: st=#{st_i} (#{dtrace.nvenc_status_name(st_i)})") if st_i != 0_u32

  mut create_in = abi.alloc_zero_buf(abi.SZ_CREATE_IN)
  abi.write_create_input_buf!(mut create_in, width, height)
  st_in = trusted(reason: "nvEncCreateInputBuffer") do Ffi.call[UInt32](nv.fn_create_in, encoder, create_in.as_mut_ptr) end
  return Err("nvEncCreateInputBuffer failed: st=#{st_in} (#{dtrace.nvenc_status_name(st_in)})") if st_in != 0_u32
  input_buf = trusted(reason: "read created inputBuffer ptr") do ffi.u64_to_ptr(ffi.read_u64(create_in.as_ptr, abi.OFF_CREATE_IN_OUT)) end

  mut bs0 = abi.alloc_zero_buf(abi.SZ_CREATE_BS)
  trusted(reason: "set NV_ENC_CREATE_BITSTREAM_BUFFER slot 0 version") do ffi.write_u32!(bs0.as_mut_ptr, 0_u64, abi.VER_CREATE_BS) end
  st_b0 = trusted(reason: "nvEncCreateBitstreamBuffer slot 0") do Ffi.call[UInt32](nv.fn_create_bs, encoder, bs0.as_mut_ptr) end
  return Err("nvEncCreateBitstreamBuffer failed: st=#{st_b0} (#{dtrace.nvenc_status_name(st_b0)})") if st_b0 != 0_u32
  bs_buf_0 = trusted(reason: "read bitstreamBuffer slot 0 ptr") do ffi.u64_to_ptr(ffi.read_u64(bs0.as_ptr, abi.OFF_CREATE_BS_OUT)) end

  mut bs_buf_1: RawPtr = Ffi.null
  mut bs1 = abi.alloc_zero_buf(abi.SZ_CREATE_BS)
  trusted(reason: "set NV_ENC_CREATE_BITSTREAM_BUFFER slot 1 version") do ffi.write_u32!(bs1.as_mut_ptr, 0_u64, abi.VER_CREATE_BS) end
  st_b1 = trusted(reason: "nvEncCreateBitstreamBuffer slot 1") do Ffi.call[UInt32](nv.fn_create_bs, encoder, bs1.as_mut_ptr) end
  if st_b1 == 0_u32
    bs_buf_1 = trusted(reason: "read bitstreamBuffer slot 1 ptr") do ffi.u64_to_ptr(ffi.read_u64(bs1.as_ptr, abi.OFF_CREATE_BS_OUT)) end
  end
  Ok((input_buf, bs_buf_0, bs_buf_1))
end

pub def copy_bgra_or_swizzle_rgba_to_surface!(
  dst_ptr: RawPtr,
  dst_pitch: UInt64,
  src_ptr: RawPtr,
  src_stride: UInt64,
  width: UInt16,
  height: UInt16,
  is_rgba: Bool
)
  return if ffi.null?(dst_ptr) || ffi.null?(src_ptr)
  row_bytes = width.to_u64 * 4_u64
  h_u64 = height.to_u64
  if !is_rgba
    if src_stride == dst_pitch
      trusted(reason: "single bulk BGRA copy into locked NVENC surface") do ffi.memmove!(dst_ptr, src_ptr, dst_pitch * h_u64) end
    else
      for y in 0_u64...h_u64
        trusted(reason: "row BGRA copy into locked NVENC pitch buffer") do
          ffi.memmove!(ffi.ptr_add(dst_ptr, y * dst_pitch), ffi.ptr_add(src_ptr, y * src_stride), row_bytes)
        end
      end
    end
  else
    rb_mask = u8x16.from_array([2_u8, 1_u8, 0_u8, 3_u8, 6_u8, 5_u8, 4_u8, 7_u8, 10_u8, 9_u8, 8_u8, 11_u8, 14_u8, 13_u8, 12_u8, 15_u8])
    for y in 0_u64...h_u64
      trusted(reason: "SIMD u8x16 PSHUFB RGBA->BGRA swizzle into locked NVENC surface") do
        sr = ffi.ptr_add(src_ptr, y * src_stride); dr = ffi.ptr_add(dst_ptr, y * dst_pitch)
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
end

pub def destroy_nvenc_session_handles!(
  cu: interop.CudaApiTable,
  nv: interop.NvencApiTable,
  enc: RawPtr,
  ib: RawPtr,
  bb0: RawPtr,
  bb1: RawPtr,
  rr0: RawPtr,
  rr1: RawPtr,
  dp0: UInt64,
  dp1: UInt64,
  st_h: RawPtr
)
  trusted(reason: "destroy NVENC buffers, CUDA ring surfaces, stream, and encoder under primary CUDA ctx") do
    if !ffi.null?(st_h) && !ffi.null?(cu.fn_stream_sync) then _ = Ffi.call[Int32](cu.fn_stream_sync, st_h) end
    if !ffi.null?(rr0) && !ffi.null?(nv.fn_unreg_res) then _ = Ffi.call[UInt32](nv.fn_unreg_res, enc, rr0) end
    if !ffi.null?(rr1) && !ffi.null?(nv.fn_unreg_res) then _ = Ffi.call[UInt32](nv.fn_unreg_res, enc, rr1) end
    if !ffi.null?(ib) && !ffi.null?(nv.fn_destroy_in) then _ = Ffi.call[UInt32](nv.fn_destroy_in, enc, ib) end
    if !ffi.null?(bb0) && !ffi.null?(nv.fn_destroy_bs) then _ = Ffi.call[UInt32](nv.fn_destroy_bs, enc, bb0) end
    if !ffi.null?(bb1) && !ffi.null?(nv.fn_destroy_bs) then _ = Ffi.call[UInt32](nv.fn_destroy_bs, enc, bb1) end
    if !ffi.null?(nv.fn_destroy_enc) then _ = Ffi.call[UInt32](nv.fn_destroy_enc, enc) end
    if dp0 != 0_u64 && !ffi.null?(cu.fn_mem_free) then _ = Ffi.call[Int32](cu.fn_mem_free, dp0) end
    if dp1 != 0_u64 && !ffi.null?(cu.fn_mem_free) then _ = Ffi.call[Int32](cu.fn_mem_free, dp1) end
    if !ffi.null?(st_h) && !ffi.null?(cu.fn_stream_destroy) then _ = Ffi.call[Int32](cu.fn_stream_destroy, st_h) end
  end
end

pub def open_nvenc_encode_session_ex(nv: interop.NvencApiTable, cu_ctx: RawPtr) -> Result[RawPtr, String]
  return Err("NVENC open_ex unavailable") if ffi.null?(cu_ctx) || ffi.null?(nv.fn_open_ex)
  mut open_ex = abi.alloc_zero_buf(abi.SZ_OPEN_EX)
  abi.write_open_session_ex!(mut open_ex, cu_ctx)
  mut enc_out: FixedArray[UInt64, 1] = FixedArray.filled(0_u64)
  st = trusted(reason: "nvEncOpenEncodeSessionEx") do Ffi.call[UInt32](nv.fn_open_ex, open_ex.as_mut_ptr, enc_out.as_mut_ptr) end
  if st != 0_u32 || enc_out[0] == 0_u64
    return Err("nvEncOpenEncodeSessionEx failed: st=#{st} (#{dtrace.nvenc_status_name(st)})")
  end
  Ok(trusted(reason: "cast NVENC encoder handle") do ffi.u64_to_ptr(enc_out[0]) end)
end

pub def pin_cuda_host_region!(cu: interop.CudaApiTable, ptr: RawPtr, byte_len: UInt64) -> Bool
  return false if ffi.null?(ptr) || byte_len < 4096_u64 || ffi.null?(cu.fn_host_register)
  mut rc = trusted(reason: "cuMemHostRegister_v2(READ_ONLY|PORTABLE)") do
    Ffi.call[Int32](cu.fn_host_register, ptr, byte_len, abi.CU_MEMHOSTREGISTER_READ_ONLY | abi.CU_MEMHOSTREGISTER_PORTABLE)
  end
  if rc != 0_i32
    rc = trusted(reason: "cuMemHostRegister_v2(READ_ONLY) fallback") do
      Ffi.call[Int32](cu.fn_host_register, ptr, byte_len, abi.CU_MEMHOSTREGISTER_READ_ONLY)
    end
  end
  if rc != 0_i32
    rc = trusted(reason: "cuMemHostRegister_v2(0) fallback") do
      Ffi.call[Int32](cu.fn_host_register, ptr, byte_len, 0_u32)
    end
  end
  rc == 0_i32
end
