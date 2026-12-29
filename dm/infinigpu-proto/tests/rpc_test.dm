# InfiniGPU Wire Protocol — Binary Vulkan & CUDA RPC Codec Test Suite

module InfiniGpuRpcTest

import std.test as test
import src.rpc as rpc
import src.packets as packets
import src.validation as validation
import src.auth_uri as auth_uri
import src.main as pmain

def assert_bytes_eq!(actual: Array[UInt8], expected: Array[UInt8])
  test.eq!(actual.size, expected.size)
  mut i: Size = 0_u64
  while i < actual.size
    test.eq!(actual[i.to_i64], expected[i.to_i64])
    i += 1_u64
  end
end

def test_rpc_verified_bounds_and_bin_codec!
  assert(rpc.bin_can_grow?(0_u64, 100_u64))
  assert(!rpc.bin_can_grow?(67_108_864_u64, 1_u64))
  assert(rpc.bin_can_read?(4_u64, 10_u64, 6_u64))
  assert(!rpc.bin_can_read?(4_u64, 10_u64, 7_u64))
  test.eq!(rpc.vk_prealloc_cap(100_u64), 100_u64)
  test.eq!(rpc.vk_prealloc_cap(100_000_u64), 4096_u64)
  assert(rpc.valid_spirv_byte_len?(16_u64))
  assert(!rpc.valid_spirv_byte_len?(0_u64))
  assert(!rpc.valid_spirv_byte_len?(15_u64))
  test.eq!(rpc.cuda_params_min_bytes(8_u64), 32_u64)
  assert(rpc.valid_cuda_req_opcode?(0x0001_u16))
  assert(rpc.valid_cuda_req_opcode?(0x0033_u16))
  assert(!rpc.valid_cuda_req_opcode?(0x0000_u16))
  assert(!rpc.valid_cuda_req_opcode?(0x9999_u16))
  assert(rpc.valid_cuda_resp_opcode?(0x0000_u16))
  assert(rpc.valid_cuda_resp_opcode?(0xFFFF_u16))
  assert(rpc.valid_cuda_resp_opcode?(0x0051_u16))
  assert(!rpc.valid_cuda_resp_opcode?(0x0099_u16))

  # BinWriter & BinReader full primitive round-trip
  mut w = rpc.BinWriter.create
  assert(w.empty?)
  assert(w.write_u8!(0xAB_u8).ok?)
  assert(w.write_u16!(0x1234_u16).ok?)
  assert(w.write_u32!(0x89AB_CDEF_u32).ok?)
  assert(w.write_u64!(0x0102_0304_0506_0708_u64).ok?)
  assert(w.write_i32!(-42_i32).ok?)
  assert(w.write_i64!(-1_000_000_000_000).ok?)
  assert(w.write_bool!(true).ok?)
  assert(w.write_bool!(false).ok?)
  assert(w.write_bytes!([10_u8, 20_u8, 30_u8].as_bytes).ok?)
  assert(w.write_str!("hello-vk").ok?)
  assert(!w.empty?)
  assert(w.len > 0_u64)

  # Direct BinWriter.with_capacity & write_raw! coverage
  mut w_cap = rpc.BinWriter.with_capacity(32_u64)
  assert(w_cap.empty?)
  assert(w_cap.write_raw!([0xCA_u8, 0xFE_u8, 0xBA_u8, 0xBE_u8].as_bytes).ok?)
  test.eq!(w_cap.len, 4_u64)
  assert_bytes_eq!(w_cap.to_array, [0xCA_u8, 0xFE_u8, 0xBA_u8, 0xBE_u8])

  mut r = match rpc.BinReader.from_bytes(w.as_bytes)
  when Ok(rd) then rd
  when Err(_) then assert(false); return
  end
  test.eq!(match r.read_u8! when Ok(v) then v when Err(_) then assert(false); 0_u8 end, 0xAB_u8)
  test.eq!(match r.read_u16! when Ok(v) then v when Err(_) then assert(false); 0_u16 end, 0x1234_u16)
  test.eq!(match r.read_u32! when Ok(v) then v when Err(_) then assert(false); 0_u32 end, 0x89AB_CDEF_u32)
  test.eq!(match r.read_u64! when Ok(v) then v when Err(_) then assert(false); 0_u64 end, 0x0102_0304_0506_0708_u64)
  test.eq!(match r.read_i32! when Ok(v) then v when Err(_) then assert(false); 0_i32 end, -42_i32)
  test.eq!(match r.read_i64! when Ok(v) then v when Err(_) then assert(false); 0 end, -1_000_000_000_000)
  assert(match r.read_bool! when Ok(v) then v when Err(_) then assert(false); false end)
  assert(!(match r.read_bool! when Ok(v) then v when Err(_) then assert(false); true end))
  rb = match r.read_bytes! when Ok(v) then v when Err(_) then assert(false); return end
  assert_bytes_eq!(rb, [10_u8, 20_u8, 30_u8])
  rs = match r.read_str! when Ok(v) then v when Err(_) then assert(false); return end
  test.eq!(rs, "hello-vk")
  assert(r.finish.ok?)

  # Malformed BinReader cases: invalid bool, trailing bytes, invalid UTF-8, truncated
  mut r_bad_bool = match rpc.BinReader.from_bytes([2_u8].as_bytes) when Ok(x) then x when Err(_) then assert(false); return end
  assert(r_bad_bool.read_bool!.err?)
  mut r_trail = match rpc.BinReader.from_bytes([1_u8, 2_u8].as_bytes) when Ok(x) then x when Err(_) then assert(false); return end
  assert(r_trail.read_u8!.ok?)
  assert(r_trail.finish.err?)
  mut r_bad_utf8 = match rpc.BinReader.from_bytes([2_u8, 0_u8, 0_u8, 0_u8, 0xFF_u8, 0xFE_u8].as_bytes) when Ok(x) then x when Err(_) then assert(false); return end
  assert(r_bad_utf8.read_str!.err?)
  mut r_trunc = match rpc.BinReader.from_bytes([1_u8, 2_u8].as_bytes) when Ok(x) then x when Err(_) then assert(false); return end
  assert(r_trunc.read_u32!.err?)

  # VkRpcHeader & SPIR-V validation
  vh = rpc.encode_vk_rpc_header(0x0015_u16)
  v_arr = [vh[0], vh[1], vh[2]]
  v_dec = match rpc.decode_vk_rpc_header(v_arr.as_bytes) when Ok(h) then h when Err(_) then assert(false); return end
  test.eq!(v_dec.version, 1_u8)
  test.eq!(v_dec.opcode, 0x0015_u16)
  assert(rpc.decode_vk_rpc_header([1_u8, 0_u8].as_bytes).err?)
  assert(rpc.decode_vk_rpc_header([9_u8, 0_u8, 0_u8].as_bytes).err?)

  # Valid SPIR-V magic 0x07230203 in LE = [0x03, 0x02, 0x23, 0x07]
  assert(rpc.validate_spirv_bytecode([0x03_u8, 0x02_u8, 0x23_u8, 0x07_u8, 0_u8, 0_u8, 1_u8, 0_u8].as_bytes).ok?)
  assert(rpc.validate_spirv_bytecode([0x03_u8, 0x02_u8, 0x23_u8].as_bytes).err?)
  assert(rpc.validate_spirv_bytecode([0x00_u8, 0x00_u8, 0x00_u8, 0x00_u8].as_bytes).err?)
  puts("  [ok] BinWriter/BinReader, VkRpcHeader & SPIR-V validation")
end

def test_cuda_rpc_golden_and_all_opcodes!
  # Golden vector 1: LaunchKernel with DiscreteParams([[1,2,3,4], [5,6,7,8]])
  grid: FixedArray[UInt32, 3] = FixedArray.filled(1_u32)
  grid[0] = 4_u32
  grid[1] = 2_u32
  grid[2] = 1_u32
  block: FixedArray[UInt32, 3] = FixedArray.filled(1_u32)
  block[0] = 128_u32
  block[1] = 1_u32
  block[2] = 1_u32
  mut plist = Array[Array[UInt8]].new
  plist.push!([1_u8, 2_u8, 3_u8, 4_u8])
  plist.push!([5_u8, 6_u8, 7_u8, 8_u8])
  lk = rpc.CudaRpcReq::LaunchKernel(10_u64, 20_u64, grid, block, 1024_u32, 0_u64, rpc.CudaKernelParams::DiscreteParams(plist))
  lk_raw = match rpc.encode_cuda_req(lk) when Ok(b) then b when Err(_) then assert(false); return end
  expected_lk = [
    1_u8, 51_u8, 0_u8, 10_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    20_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    4_u8, 0_u8, 0_u8, 0_u8, 2_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0_u8, 0_u8, 0_u8,
    128_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0_u8, 0_u8, 0_u8,
    0_u8, 4_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    2_u8, 2_u8, 0_u8, 0_u8, 0_u8,
    4_u8, 0_u8, 0_u8, 0_u8, 1_u8, 2_u8, 3_u8, 4_u8,
    4_u8, 0_u8, 0_u8, 0_u8, 5_u8, 6_u8, 7_u8, 8_u8
  ]
  assert_bytes_eq!(lk_raw, expected_lk)
  assert(rpc.decode_cuda_req(lk_raw.as_bytes).ok?)

  # Golden vector 2: CudaRpcResp::CudaError(201, "CUDA_ERROR_INVALID_CONTEXT")
  cerr = rpc.CudaRpcResp::CudaError(201_i32, "CUDA_ERROR_INVALID_CONTEXT")
  cerr_raw = match rpc.encode_cuda_resp(cerr) when Ok(b) then b when Err(_) then assert(false); return end
  expected_err = [
    1_u8, 255_u8, 255_u8, 201_u8, 0_u8, 0_u8, 0_u8, 26_u8, 0_u8, 0_u8, 0_u8,
    67_u8, 85_u8, 68_u8, 65_u8, 95_u8, 69_u8, 82_u8, 82_u8, 79_u8, 82_u8, 95_u8,
    73_u8, 78_u8, 86_u8, 65_u8, 76_u8, 73_u8, 68_u8, 95_u8,
    67_u8, 79_u8, 78_u8, 84_u8, 69_u8, 88_u8, 84_u8
  ]
  assert_bytes_eq!(cerr_raw, expected_err)
  assert(rpc.decode_cuda_resp(cerr_raw.as_bytes).ok?)

  # Round-trip EVERY remaining CudaRpcReq opcode (all 27 variants + ExtraBuffer & ParamsNone)
  reqs = [
    rpc.CudaRpcReq::CudaInit(0_u32),
    rpc.CudaRpcReq::DriverGetVersion,
    rpc.CudaRpcReq::DeviceGetCount,
    rpc.CudaRpcReq::DeviceGetName(0_i32),
    rpc.CudaRpcReq::DeviceTotalMem(0_i32),
    rpc.CudaRpcReq::DeviceGetAttribute(0_i32, 75_i32),
    rpc.CudaRpcReq::CtxCreate(0_u32, 0_i32),
    rpc.CudaRpcReq::CtxDestroy(1_u64),
    rpc.CudaRpcReq::CtxSynchronize(1_u64),
    rpc.CudaRpcReq::MemAlloc(1_u64, 4096_u64),
    rpc.CudaRpcReq::MemFree(1_u64, 0x1000_u64),
    rpc.CudaRpcReq::MemcpyHtoD(1_u64, 0x1000_u64, [1_u8, 2_u8, 3_u8]),
    rpc.CudaRpcReq::MemcpyDtoH(1_u64, 0x1000_u64, 64_u64),
    rpc.CudaRpcReq::MemcpyDtoD(1_u64, 0x2000_u64, 0x1000_u64, 64_u64),
    rpc.CudaRpcReq::MemsetD8(1_u64, 0x1000_u64, 0xAA_u8, 128_u64),
    rpc.CudaRpcReq::ModuleLoadData(1_u64, [0x7F_u8, 69_u8, 76_u8, 70_u8]),
    rpc.CudaRpcReq::ModuleUnload(1_u64, 9_u64),
    rpc.CudaRpcReq::ModuleGetFunction(1_u64, 9_u64, "vec_add"),
    rpc.CudaRpcReq::LaunchKernel(1_u64, 2_u64, grid, block, 0_u32, 0_u64, rpc.CudaKernelParams::ParamsNone),
    rpc.CudaRpcReq::LaunchKernel(1_u64, 2_u64, grid, block, 0_u32, 3_u64, rpc.CudaKernelParams::ExtraBuffer([9_u8, 8_u8])),
    rpc.CudaRpcReq::StreamCreate(1_u64, 0_u32),
    rpc.CudaRpcReq::StreamDestroy(1_u64, 3_u64),
    rpc.CudaRpcReq::StreamSynchronize(1_u64, 3_u64),
    rpc.CudaRpcReq::EventCreate(1_u64, 0_u32),
    rpc.CudaRpcReq::EventDestroy(1_u64, 4_u64),
    rpc.CudaRpcReq::EventRecord(1_u64, 4_u64, 3_u64),
    rpc.CudaRpcReq::EventSynchronize(1_u64, 4_u64),
    rpc.CudaRpcReq::EventElapsedTime(1_u64, 4_u64, 5_u64)
  ]
  mut i: Size = 0_u64
  while i < reqs.size
    enc = match rpc.encode_cuda_req(reqs[i.to_i64]) when Ok(b) then b when Err(_) then assert(false); return end
    dec = match rpc.decode_cuda_req(enc.as_bytes) when Ok(v) then v when Err(_) then assert(false); return end
    re_enc = match rpc.encode_cuda_req(dec) when Ok(b) then b when Err(_) then assert(false); return end
    assert_bytes_eq!(re_enc, enc)
    i += 1_u64
  end

  # Round-trip EVERY CudaRpcResp opcode (all 15 variants)
  resps = [
    rpc.CudaRpcResp::CudaOk,
    rpc.CudaRpcResp::CudaError(1_i32, "err"),
    rpc.CudaRpcResp::DriverVersion(12040_i32),
    rpc.CudaRpcResp::DeviceCount(2_i32),
    rpc.CudaRpcResp::DeviceName("NVIDIA RTX A5000"),
    rpc.CudaRpcResp::DeviceTotalMemResp(25_769_803_776_u64),
    rpc.CudaRpcResp::DeviceAttribute(86_i32),
    rpc.CudaRpcResp::CtxCreated(1_u64),
    rpc.CudaRpcResp::MemAllocated(0x7F00_0000_u64),
    rpc.CudaRpcResp::MemData([0xCA_u8, 0xFE_u8]),
    rpc.CudaRpcResp::ModuleLoaded(11_u64),
    rpc.CudaRpcResp::FunctionLoaded(22_u64),
    rpc.CudaRpcResp::StreamCreated(33_u64),
    rpc.CudaRpcResp::EventCreated(44_u64),
    rpc.CudaRpcResp::EventElapsedBits(0x3FC0_0000_u32) # 1.5f
  ]
  mut j: Size = 0_u64
  while j < resps.size
    enc = match rpc.encode_cuda_resp(resps[j.to_i64]) when Ok(b) then b when Err(_) then assert(false); return end
    dec = match rpc.decode_cuda_resp(enc.as_bytes) when Ok(v) then v when Err(_) then assert(false); return end
    re_enc = match rpc.encode_cuda_resp(dec) when Ok(b) then b when Err(_) then assert(false); return end
    assert_bytes_eq!(re_enc, enc)
    j += 1_u64
  end

  # Direct encode_cuda_kernel_params! coverage (all 3 variants + > MAX_KERNEL_PARAMS rejection)
  mut pw = rpc.BinWriter.with_capacity(64_u64)
  assert(rpc.encode_cuda_kernel_params!(rpc.CudaKernelParams::ParamsNone, mut pw).ok?)
  assert(rpc.encode_cuda_kernel_params!(rpc.CudaKernelParams::ExtraBuffer([1_u8, 2_u8]), mut pw).ok?)
  mut p_one = Array[Array[UInt8]].new
  p_one.push!([9_u8, 8_u8])
  assert(rpc.encode_cuda_kernel_params!(rpc.CudaKernelParams::DiscreteParams(p_one), mut pw).ok?)
  mut pr = match rpc.BinReader.from_bytes(pw.as_bytes) when Ok(x) then x when Err(_) then assert(false); return end
  assert(rpc.decode_cuda_kernel_params!(mut pr).ok?)
  assert(rpc.decode_cuda_kernel_params!(mut pr).ok?)
  assert(rpc.decode_cuda_kernel_params!(mut pr).ok?)
  assert(pr.finish.ok?)
  mut too_many_params = Array[Array[UInt8]].new
  mut pi = 0
  while pi < 257
    too_many_params.push!([0_u8])
    pi += 1
  end
  mut pw_err = rpc.BinWriter.create
  assert(rpc.encode_cuda_kernel_params!(rpc.CudaKernelParams::DiscreteParams(too_many_params), mut pw_err).err?)

  # Malformed CUDA RPC rejection paths
  assert(rpc.decode_cuda_req([2_u8, 2_u8, 0_u8].as_bytes).err?)       # wrong version
  assert(rpc.decode_cuda_req([1_u8, 0x99_u8, 0x99_u8].as_bytes).err?) # unknown opcode
  assert(rpc.decode_cuda_req([1_u8, 2_u8, 0_u8, 0xFF_u8].as_bytes).err?) # trailing bytes
  assert(rpc.decode_cuda_resp([2_u8, 0_u8, 0_u8].as_bytes).err?)      # wrong version
  assert(rpc.decode_cuda_resp([1_u8, 0x99_u8, 0x99_u8].as_bytes).err?) # unknown opcode
  assert(rpc.decode_cuda_resp([1_u8, 0_u8, 0_u8, 0xAA_u8].as_bytes).err?) # trailing bytes
  # Invalid CudaKernelParams discriminant (99) & oversized param count (257 > MAX_KERNEL_PARAMS)
  mut r_bad_tag = match rpc.BinReader.from_bytes([99_u8].as_bytes) when Ok(x) then x when Err(_) then assert(false); return end
  assert(rpc.decode_cuda_kernel_params!(mut r_bad_tag).err?)
  mut r_too_many = match rpc.BinReader.from_bytes([2_u8, 1_u8, 1_u8, 0_u8, 0_u8].as_bytes) when Ok(x) then x when Err(_) then assert(false); return end
  assert(rpc.decode_cuda_kernel_params!(mut r_too_many).err?)
  # Truncated DiscreteParams (claims 10 params but only 4 bytes left)
  mut r_trunc_params = match rpc.BinReader.from_bytes([2_u8, 10_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8].as_bytes) when Ok(x) then x when Err(_) then assert(false); return end
  assert(rpc.decode_cuda_kernel_params!(mut r_trunc_params).err?)
  puts("  [ok] CUDA RPC golden vectors, all 27 req + 15 resp opcodes & malformed rejections")
end

def test_verified_loop_invariants_and_forall!
  # 1. packets.fixed16_all_printable_ascii?
  mut good_blk: FixedArray[UInt8, 16] = FixedArray.filled(65_u8) # 'A'
  assert(packets.fixed16_all_printable_ascii?(good_blk))
  mut bad_blk: FixedArray[UInt8, 16] = FixedArray.filled(65_u8)
  bad_blk[7] = 0x20_u8
  assert(!packets.fixed16_all_printable_ascii?(bad_blk))
  bad_blk[7] = 0x7F_u8
  assert(!packets.fixed16_all_printable_ascii?(bad_blk))

  # 2. validation.coalesce_deltas_array, adapt_bitrate_steps, all_monitors_valid_dims?
  mut ds: FixedArray[Int32, 16] = FixedArray.filled(100_i32)
  test.eq!(validation.coalesce_deltas_array(ds, 10), 1000_i32)
  test.eq!(validation.coalesce_deltas_array(ds, 0), 0_i32)

  b_loss = validation.adapt_bitrate_steps(20_000_u32, 3_u32, 10_000_u64, 4_u32)
  assert(b_loss >= 500_u32 && b_loss <= 20_000_u32)
  b_ok = validation.adapt_bitrate_steps(10_000_u32, 0_u32, 5_000_u64, 4_u32)
  assert(b_ok >= 10_000_u32 && b_ok <= 250_000_u32)

  mut ws: FixedArray[UInt16, 8] = FixedArray.filled(1920_u16)
  mut hs: FixedArray[UInt16, 8] = FixedArray.filled(1080_u16)
  assert(validation.all_monitors_valid_dims?(ws, hs, 4))
  ws[2] = 0_u16
  assert(!validation.all_monitors_valid_dims?(ws, hs, 4))

  # 3. rpc.sum_cuda_param_wire_bytes
  mut lens: FixedArray[UInt64, 16] = FixedArray.filled(8_u64)
  test.eq!(rpc.sum_cuda_param_wire_bytes(lens, 4), 48_u64)
  test.eq!(rpc.sum_cuda_param_wire_bytes(lens, 0), 0_u64)

  # 4. auth_uri.fixed32_mac_eq_verified?
  mut mac_a: FixedArray[UInt8, 32] = FixedArray.filled(0x5A_u8)
  mut mac_b: FixedArray[UInt8, 32] = FixedArray.filled(0x5A_u8)
  assert(auth_uri.fixed32_mac_eq_verified?(mac_a, mac_b))
  mac_b[31] = 0x5B_u8
  assert(!auth_uri.fixed32_mac_eq_verified?(mac_a, mac_b))

  # 5. main.dm `forall` + `invariant` + `decreases` composition theorems
  ws[2] = 2560_u16
  hs[2] = 1440_u16
  assert(pmain.proto_monitor_batch_valid?(ws, hs, 4))
  ws[1] = 10_u16
  assert(!pmain.proto_monitor_batch_valid?(ws, hs, 4))
  test.eq!(pmain.proto_cuda_param_frame_safe(lens, 4), 64_u64)
  assert(pmain.proto_bitrate_trajectory_safe(15_000_u32, 1_u32, 20_000_u64, 5_u32) >= 500_u32)
  mac_b[31] = 0x5A_u8
  assert(pmain.proto_fixed32_mac_and_ascii_verified?(mac_a, mac_b, good_blk))
  assert(!pmain.proto_fixed32_mac_and_ascii_verified?(mac_a, mac_b, bad_blk))
  puts("  [ok] Verified loop invariants (invariant + decreases + forall) & main composition theorems")
end

def main
  puts("=== InfiniGPU Binary RPC Test Suite ===")
  test_rpc_verified_bounds_and_bin_codec!
  test_cuda_rpc_golden_and_all_opcodes!
  test_verified_loop_invariants_and_forall!
  puts("PASS: rpc_test")
end
