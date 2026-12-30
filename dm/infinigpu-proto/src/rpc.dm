# InfiniGPU Wire Protocol — Binary Vulkan & CUDA RPC Codec (`vk_rpc.rs` + `cuda_rpc.rs`)
# Owns:    Little-endian BinWriter/BinReader, VkRpcHeader + SPIR-V checks, CudaRpcReq/CudaRpcResp codecs
# Flow:    RPC structs -> encode_cuda_{req,resp} / BinWriter -> Bytes; Bytes -> BinReader / decode_cuda_{req,resp}
# Failure: Returns typed frame.WireError (UnsupportedVersion, PayloadTooLarge, Truncated, TrailingBytes, InvalidData)
# Debug:   Set INFINIGPU_DEBUG=net; decode CUDA error codes via infinigpu_proto.debug_trace.cu_result_name
#
# Exact little-endian wire parity with Rust `infinigpu-proto`:
#   - `BinWriter` & zero-copy `view struct BinReader` guarded by `MAX_PAYLOAD_LEN` (64 MiB),
#     `MAX_VEC_LEN` (1,048,576), `MAX_STR_LEN` (64 KiB), and `MAX_KERNEL_PARAMS` (256).
#   - `VkRpcHeader` (`[0]=version=1`, `[1..3]=u16 LE opcode`) + SPIR-V validation (`0x07230203`).
#   - Complete `CudaKernelParams`, `CudaRpcReq` (27 opcodes), and `CudaRpcResp` (15 opcodes).

module InfiniGpuRpc

import std.core.endian as endian
import std.text.unicode as unicode
import frame as frame

# ============================================================================
# Binary RPC Constants
# ============================================================================

pub const VK_RPC_VERSION: UInt8 = 1_u8
pub const CUDA_RPC_VERSION: UInt8 = 1_u8
pub const MAX_VEC_LEN: UInt64 = 1_048_576_u64 # 1 << 20
pub const MAX_STR_LEN: UInt64 = 65_536_u64    # 64 KiB
pub const MAX_PREALLOC_ELEMS: UInt64 = 4096_u64
pub const MAX_KERNEL_PARAMS: UInt64 = 256_u64
pub const SPIRV_MAGIC: UInt32 = 0x0723_0203_u32

# Named Vulkan RPC header wire offsets
const VK_RPC_HDR_LEN: UInt64 = 3_u64
const VK_RPC_OFF_VERSION: UInt64 = 0_u64
const VK_RPC_OFF_OPCODE: UInt64 = 1_u64

# Named CUDA kernel parameter wire tags
const CUDA_PARAM_TAG_NONE: UInt8 = 0_u8
const CUDA_PARAM_TAG_EXTRA_BUFFER: UInt8 = 1_u8
const CUDA_PARAM_TAG_DISCRETE: UInt8 = 2_u8

# Named CUDA RPC request opcodes (27 wire opcodes)
const CUDA_OP_INIT: UInt16 = 0x0001_u16
const CUDA_OP_DRIVER_GET_VERSION: UInt16 = 0x0002_u16
const CUDA_OP_DEVICE_GET_COUNT: UInt16 = 0x0003_u16
const CUDA_OP_DEVICE_GET_NAME: UInt16 = 0x0004_u16
const CUDA_OP_DEVICE_TOTAL_MEM: UInt16 = 0x0005_u16
const CUDA_OP_DEVICE_GET_ATTRIBUTE: UInt16 = 0x0006_u16
const CUDA_OP_CTX_CREATE: UInt16 = 0x0010_u16
const CUDA_OP_CTX_DESTROY: UInt16 = 0x0011_u16
const CUDA_OP_CTX_SYNCHRONIZE: UInt16 = 0x0012_u16
const CUDA_OP_MEM_ALLOC: UInt16 = 0x0020_u16
const CUDA_OP_MEM_FREE: UInt16 = 0x0021_u16
const CUDA_OP_MEMCPY_HTOD: UInt16 = 0x0022_u16
const CUDA_OP_MEMCPY_DTOH: UInt16 = 0x0023_u16
const CUDA_OP_MEMCPY_DTOD: UInt16 = 0x0024_u16
const CUDA_OP_MEMSET_D8: UInt16 = 0x0025_u16
const CUDA_OP_MODULE_LOAD_DATA: UInt16 = 0x0030_u16
const CUDA_OP_MODULE_UNLOAD: UInt16 = 0x0031_u16
const CUDA_OP_MODULE_GET_FUNCTION: UInt16 = 0x0032_u16
const CUDA_OP_LAUNCH_KERNEL: UInt16 = 0x0033_u16
const CUDA_OP_STREAM_CREATE: UInt16 = 0x0040_u16
const CUDA_OP_STREAM_DESTROY: UInt16 = 0x0041_u16
const CUDA_OP_STREAM_SYNCHRONIZE: UInt16 = 0x0042_u16
const CUDA_OP_EVENT_CREATE: UInt16 = 0x0050_u16
const CUDA_OP_EVENT_DESTROY: UInt16 = 0x0051_u16
const CUDA_OP_EVENT_RECORD: UInt16 = 0x0052_u16
const CUDA_OP_EVENT_SYNCHRONIZE: UInt16 = 0x0053_u16
const CUDA_OP_EVENT_ELAPSED_TIME: UInt16 = 0x0054_u16

# Named CUDA RPC response opcodes (15 wire opcodes)
const CUDA_RESP_OK: UInt16 = 0x0000_u16
const CUDA_RESP_ERROR: UInt16 = 0xFFFF_u16
const CUDA_RESP_DRIVER_VERSION: UInt16 = 0x0001_u16
const CUDA_RESP_DEVICE_COUNT: UInt16 = 0x0002_u16
const CUDA_RESP_DEVICE_NAME: UInt16 = 0x0003_u16
const CUDA_RESP_DEVICE_TOTAL_MEM: UInt16 = 0x0004_u16
const CUDA_RESP_DEVICE_ATTRIBUTE: UInt16 = 0x0005_u16
const CUDA_RESP_CTX_CREATED: UInt16 = 0x0010_u16
const CUDA_RESP_MEM_ALLOCATED: UInt16 = 0x0020_u16
const CUDA_RESP_MEM_DATA: UInt16 = 0x0021_u16
const CUDA_RESP_MODULE_LOADED: UInt16 = 0x0030_u16
const CUDA_RESP_FUNCTION_LOADED: UInt16 = 0x0031_u16
const CUDA_RESP_STREAM_CREATED: UInt16 = 0x0040_u16
const CUDA_RESP_EVENT_CREATED: UInt16 = 0x0050_u16
const CUDA_RESP_EVENT_ELAPSED_BITS: UInt16 = 0x0051_u16

# ============================================================================
# Formally Verified RPC Bounds & Opcode Contracts
# ============================================================================

pub verified total def bin_can_grow?(cur_len: UInt64, extra: UInt64) -> res: Bool
  requires cur_len <= 67_108_864_u64
  ensures  res == (extra <= 67_108_864_u64 - cur_len)

  extra <= 67_108_864_u64 - cur_len
end

pub verified total def bin_can_read?(pos: UInt64, total: UInt64, needed: UInt64) -> res: Bool
  requires pos <= total
  ensures  res == (needed <= total - pos)

  needed <= total - pos
end

pub verified total def vk_prealloc_cap(count: UInt64) -> res: UInt64
  requires count <= 1_048_576_u64
  ensures  res <= 4096_u64 && res <= count

  if count < 4096_u64 then count else 4096_u64 end
end

pub verified total def valid_spirv_byte_len?(n: UInt64) -> res: Bool
  ensures res == (n > 0_u64 && n <= 67_108_864_u64 && (n % 4_u64) == 0_u64)

  n > 0_u64 && n <= 67_108_864_u64 && (n % 4_u64) == 0_u64
end

pub verified total def cuda_params_min_bytes(param_count: UInt64) -> res: UInt64
  requires param_count <= 256_u64
  ensures  res == param_count * 4_u64 && res <= 1024_u64

  param_count * 4_u64
end

# Verified zero-overflow discrete CUDA kernel parameter total wire-size accumulator (`invariant` + `decreases` + `forall`)
pub verified total def sum_cuda_param_wire_bytes(lens: FixedArray[UInt64, 16], count: Int64) -> res: UInt64
  requires count >= 0 && count <= 16
  requires forall k in 0...count: lens[k] <= 65_536_u64
  ensures  res <= 1_048_640_u64

  mut total: UInt64 = 0_u64
  mut bound: UInt64 = 0_u64
  mut i: Int64 = 0
  while i < count
    invariant i >= 0 && i <= count
    invariant total <= bound && bound <= 1_048_640_u64
    invariant (count - i) >= 0 && bound + (count - i).to_u64 * 0_u64 <= 1_048_640_u64
    decreases count - i

    if bound <= 1_048_640_u64 - 65_540_u64
      total += 4_u64 + lens[i]
      bound += 65_540_u64
    end
    i += 1
  end
  total
end

pub verified total def valid_cuda_req_opcode?(op: UInt16) -> res: Bool
  ensures res == ((op >= 0x0001_u16 && op <= 0x0006_u16) || (op >= 0x0010_u16 && op <= 0x0012_u16) || (op >= 0x0020_u16 && op <= 0x0025_u16) || (op >= 0x0030_u16 && op <= 0x0033_u16) || (op >= 0x0040_u16 && op <= 0x0042_u16) || (op >= 0x0050_u16 && op <= 0x0054_u16))

  case op
  when 0x0001_u16..0x0006_u16 then true
  when 0x0010_u16..0x0012_u16 then true
  when 0x0020_u16..0x0025_u16 then true
  when 0x0030_u16..0x0033_u16 then true
  when 0x0040_u16..0x0042_u16 then true
  when 0x0050_u16..0x0054_u16 then true
  when _ then false
  end
end

pub verified total def valid_cuda_resp_opcode?(op: UInt16) -> res: Bool
  ensures res == (op == 0x0000_u16 || op == 0xFFFF_u16 || (op >= 0x0001_u16 && op <= 0x0005_u16) || op == 0x0010_u16 || op == 0x0020_u16 || op == 0x0021_u16 || op == 0x0030_u16 || op == 0x0031_u16 || op == 0x0040_u16 || op == 0x0050_u16 || op == 0x0051_u16)

  case op
  when 0x0000_u16, 0xFFFF_u16 then true
  when 0x0001_u16..0x0005_u16 then true
  when 0x0010_u16, 0x0020_u16, 0x0021_u16 then true
  when 0x0030_u16, 0x0031_u16, 0x0040_u16 then true
  when 0x0050_u16, 0x0051_u16 then true
  when _ then false
  end
end

# ============================================================================
# Bounds-Checked Little-Endian BinWriter
# ============================================================================

pub struct BinWriter
  buf: Array[UInt8]
end

impl BinWriter
  pub def create -> BinWriter
    BinWriter.new(buf: Array[UInt8].new)
  end

  pub def with_capacity(cap: UInt64) -> BinWriter
    capped = if cap > frame.MAX_PAYLOAD_LEN then frame.MAX_PAYLOAD_LEN else cap end
    BinWriter.new(buf: Array[UInt8].with_capacity(capped))
  end

  pub def len -> UInt64 = @buf.size
  pub def empty? -> Bool = @buf.size == 0_u64
  pub def as_bytes -> Bytes = @buf.as_bytes

  pub def to_array -> Array[UInt8]
    @buf.as_bytes.to_array
  end

  def check_grow(extra: UInt64) -> Result[Unit, frame.WireError]
    cur = @buf.size
    if cur > frame.MAX_PAYLOAD_LEN || !bin_can_grow?(cur, extra)
      over = if extra > frame.MAX_PAYLOAD_LEN then extra else cur + extra end
      return Err(frame.WireError::PayloadTooLarge(over))
    end
    Ok(Unit)
  end

  pub def write_raw!(bytes: Bytes) -> Result[Unit, frame.WireError]
    try check_grow(bytes.size)
    if bytes.size > 0_u64
      @buf.extend_bytes!(bytes)
    end
    Ok(Unit)
  end

  pub def write_u8!(v: UInt8) -> Result[Unit, frame.WireError]
    try check_grow(1_u64)
    @buf.push!(v)
    Ok(Unit)
  end

  pub def write_u16!(v: UInt16) -> Result[Unit, frame.WireError]
    try check_grow(2_u64)
    b = endian.write_le_u16(v)
    @buf.push!(b[0])
    @buf.push!(b[1])
    Ok(Unit)
  end

  pub def write_u32!(v: UInt32) -> Result[Unit, frame.WireError]
    try check_grow(4_u64)
    b = endian.write_le_u32(v)
    @buf.push!(b[0])
    @buf.push!(b[1])
    @buf.push!(b[2])
    @buf.push!(b[3])
    Ok(Unit)
  end

  pub def write_u64!(v: UInt64) -> Result[Unit, frame.WireError]
    try check_grow(8_u64)
    b = endian.write_le_u64(v)
    @buf.push!(b[0])
    @buf.push!(b[1])
    @buf.push!(b[2])
    @buf.push!(b[3])
    @buf.push!(b[4])
    @buf.push!(b[5])
    @buf.push!(b[6])
    @buf.push!(b[7])
    Ok(Unit)
  end

  pub def write_i32!(v: Int32) -> Result[Unit, frame.WireError]
    write_u32!(v.to_u32)
  end

  pub def write_i64!(v: Int64) -> Result[Unit, frame.WireError]
    write_u64!(v.to_u64)
  end

  pub def write_bool!(v: Bool) -> Result[Unit, frame.WireError]
    write_u8!(if v then 1_u8 else 0_u8 end)
  end

  pub def write_bytes!(bytes: Bytes) -> Result[Unit, frame.WireError]
    if bytes.size > frame.MAX_PAYLOAD_LEN
      return Err(frame.WireError::PayloadTooLarge(bytes.size))
    end
    try check_grow(4_u64 + bytes.size)
    try write_u32!(bytes.size.to_u32)
    write_raw!(bytes)
  end

  pub def write_str!(s: StrView) -> Result[Unit, frame.WireError]
    if s.byte_len.to_u64 > MAX_STR_LEN
      return Err(frame.WireError::InvalidData(frame.ERR_CODE_STR_TOO_LONG))
    end
    write_bytes!(s.as_bytes)
  end
end

# ============================================================================
# Zero-Copy Bounds-Checked Little-Endian BinReader (`view struct`)
# ============================================================================

pub view struct BinReader
  data: Bytes
  pos: UInt64
end

impl BinReader
  pub def from_bytes(data: Bytes) -> Result[BinReader, frame.WireError]
    if data.size > frame.MAX_PAYLOAD_LEN
      return Err(frame.WireError::PayloadTooLarge(data.size))
    end
    Ok(BinReader.new(data: data, pos: 0_u64))
  end

  pub def remaining -> UInt64
    if @pos >= @data.size then 0_u64 else @data.size - @pos end
  end

  pub def finish -> Result[Unit, frame.WireError]
    rem = remaining
    if rem != 0_u64
      return Err(frame.WireError::TrailingBytes(rem))
    end
    Ok(Unit)
  end

  pub def read_u8! -> Result[UInt8, frame.WireError]
    rem = remaining
    if rem < 1_u64
      return Err(frame.WireError::Truncated(1_u64, rem))
    end
    v = @data.byte_at(@pos)
    @pos += 1_u64
    Ok(v)
  end

  pub def read_u16! -> Result[UInt16, frame.WireError]
    rem = remaining
    if rem < 2_u64
      return Err(frame.WireError::Truncated(2_u64, rem))
    end
    v = endian.read_le_u16(@data, @pos)
    @pos += 2_u64
    Ok(v)
  end

  pub def read_u32! -> Result[UInt32, frame.WireError]
    rem = remaining
    if rem < 4_u64
      return Err(frame.WireError::Truncated(4_u64, rem))
    end
    v = endian.read_le_u32(@data, @pos)
    @pos += 4_u64
    Ok(v)
  end

  pub def read_u64! -> Result[UInt64, frame.WireError]
    rem = remaining
    if rem < 8_u64
      return Err(frame.WireError::Truncated(8_u64, rem))
    end
    v = endian.read_le_u64(@data, @pos)
    @pos += 8_u64
    Ok(v)
  end

  pub def read_i32! -> Result[Int32, frame.WireError]
    u = try read_u32!
    Ok(u.to_i32)
  end

  pub def read_i64! -> Result[Int64, frame.WireError]
    u = try read_u64!
    Ok(u.to_i64)
  end

  pub def read_bool! -> Result[Bool, frame.WireError]
    b = try read_u8!
    case b
    when 0_u8 then Ok(false)
    when 1_u8 then Ok(true)
    when _    then Err(frame.WireError::InvalidBool(b))
    end
  end

  pub def read_bytes! -> Result[Array[UInt8], frame.WireError]
    n = (try read_u32!).to_u64
    if n > frame.MAX_PAYLOAD_LEN
      return Err(frame.WireError::PayloadTooLarge(n))
    end
    rem = remaining
    if n > rem
      return Err(frame.WireError::Truncated(n, rem))
    end
    slice = @data.slice(@pos, @pos + n)
    @pos += n
    Ok(slice.to_array)
  end

  pub def read_str! -> Result[String, frame.WireError]
    n = (try read_u32!).to_u64
    if n > MAX_STR_LEN
      return Err(frame.WireError::InvalidData(frame.ERR_CODE_STR_TOO_LONG))
    end
    rem = remaining
    if n > rem
      return Err(frame.WireError::Truncated(n, rem))
    end
    mut s = String.with_capacity(n.to_i64)
    for i in 0...n.to_i64
      s.push_byte!(@data.byte_at(@pos + i.to_u64))
    end
    @pos += n
    if !unicode.valid?(s)
      return Err(frame.WireError::InvalidData(frame.ERR_CODE_INVALID_UTF8))
    end
    Ok(s)
  end
end

# ============================================================================
# Vulkan Binary RPC Header & SPIR-V Validation (`vk_rpc.rs`)
# ============================================================================

#[repr(C)]
pub struct VkRpcHeader
  version: UInt8
  pad: UInt8
  opcode: UInt16
end

pub def encode_vk_rpc_header(opcode: UInt16) -> FixedArray[UInt8, 3]
  out: FixedArray[UInt8, 3] = FixedArray.filled(0_u8)
  op_b = endian.write_le_u16(opcode)
  out[VK_RPC_OFF_VERSION.to_i64] = VK_RPC_VERSION
  out[VK_RPC_OFF_OPCODE.to_i64] = op_b[0]
  out[VK_RPC_OFF_OPCODE.to_i64 + 1] = op_b[1]
  out
end

pub def decode_vk_rpc_header(buf: Bytes) -> Result[VkRpcHeader, frame.WireError]
  if buf.size < VK_RPC_HDR_LEN
    return Err(frame.WireError::Truncated(VK_RPC_HDR_LEN, buf.size))
  end
  ver = buf.byte_at(VK_RPC_OFF_VERSION)
  if ver != VK_RPC_VERSION
    return Err(frame.WireError::UnsupportedVersion(ver))
  end
  op = endian.read_le_u16(buf, VK_RPC_OFF_OPCODE)
  Ok(VkRpcHeader.new(version: ver, pad: 0_u8, opcode: op))
end

pub def validate_spirv_bytecode(data: Bytes) -> Result[Unit, frame.WireError]
  if !valid_spirv_byte_len?(data.size)
    return Err(frame.WireError::InvalidData(frame.ERR_CODE_INVALID_SPIRV))
  end
  magic = endian.read_le_u32(data, 0_u64)
  if magic != SPIRV_MAGIC
    return Err(frame.WireError::InvalidData(frame.ERR_CODE_INVALID_SPIRV))
  end
  Ok(Unit)
end

# ============================================================================
# Complete CUDA Binary RPC Codec (`cuda_rpc.rs` exact wire parity)
# ============================================================================

pub enum CudaKernelParams =
  | ParamsNone
  | ExtraBuffer(Array[UInt8])
  | DiscreteParams(Array[Array[UInt8]])

pub def encode_cuda_kernel_params!(params: CudaKernelParams, mut w: BinWriter) -> Result[Unit, frame.WireError]
  match params
  when CudaKernelParams::ParamsNone
    w.write_u8!(CUDA_PARAM_TAG_NONE)
  when CudaKernelParams::ExtraBuffer(buf)
    try w.write_u8!(CUDA_PARAM_TAG_EXTRA_BUFFER)
    w.write_bytes!(buf.as_bytes)
  when CudaKernelParams::DiscreteParams(items)
    if items.size > MAX_KERNEL_PARAMS
      return Err(frame.WireError::InvalidData(frame.ERR_CODE_VEC_TOO_LONG))
    end
    try w.write_u8!(CUDA_PARAM_TAG_DISCRETE)
    try w.write_u32!(items.size.to_u32)
    for i in 0...items.size.to_i64
      try w.write_bytes!(items[i].as_bytes)
    end
    Ok(Unit)
  end
end

pub def decode_cuda_kernel_params!(mut r: BinReader) -> Result[CudaKernelParams, frame.WireError]
  tag = try r.read_u8!
  case tag
  when CUDA_PARAM_TAG_NONE
    Ok(CudaKernelParams::ParamsNone)
  when CUDA_PARAM_TAG_EXTRA_BUFFER
    buf = try r.read_bytes!
    Ok(CudaKernelParams::ExtraBuffer(buf))
  when CUDA_PARAM_TAG_DISCRETE
    count = (try r.read_u32!).to_u64
    if count > MAX_KERNEL_PARAMS
      return Err(frame.WireError::InvalidData(frame.ERR_CODE_VEC_TOO_LONG))
    end
    min_needed = cuda_params_min_bytes(count)
    rem = r.remaining
    if min_needed > rem
      return Err(frame.WireError::Truncated(min_needed, rem))
    end
    mut out = Array[Array[UInt8]].with_capacity(count)
    for _i in 0...count.to_i64
      p = try r.read_bytes!
      out.push!(p)
    end
    Ok(CudaKernelParams::DiscreteParams(out))
  when _
    Err(frame.WireError::InvalidData(frame.ERR_CODE_INVALID_DISCRIMINANT))
  end
end

pub enum CudaRpcReq =
  | CudaInit(UInt32)
  | DriverGetVersion
  | DeviceGetCount
  | DeviceGetName(Int32)
  | DeviceTotalMem(Int32)
  | DeviceGetAttribute(Int32, Int32)
  | CtxCreate(UInt32, Int32)
  | CtxDestroy(UInt64)
  | CtxSynchronize(UInt64)
  | MemAlloc(UInt64, UInt64)
  | MemFree(UInt64, UInt64)
  | MemcpyHtoD(UInt64, UInt64, Array[UInt8])
  | MemcpyDtoH(UInt64, UInt64, UInt64)
  | MemcpyDtoD(UInt64, UInt64, UInt64, UInt64)
  | MemsetD8(UInt64, UInt64, UInt8, UInt64)
  | ModuleLoadData(UInt64, Array[UInt8])
  | ModuleUnload(UInt64, UInt64)
  | ModuleGetFunction(UInt64, UInt64, String)
  | LaunchKernel(UInt64, UInt64, FixedArray[UInt32, 3], FixedArray[UInt32, 3], UInt32, UInt64, CudaKernelParams)
  | StreamCreate(UInt64, UInt32)
  | StreamDestroy(UInt64, UInt64)
  | StreamSynchronize(UInt64, UInt64)
  | EventCreate(UInt64, UInt32)
  | EventDestroy(UInt64, UInt64)
  | EventRecord(UInt64, UInt64, UInt64)
  | EventSynchronize(UInt64, UInt64)
  | EventElapsedTime(UInt64, UInt64, UInt64)

def write_op_u64_u64!(mut w: BinWriter, op: UInt16, a: UInt64, b: UInt64) -> Result[Unit, frame.WireError]
  try w.write_u16!(op)
  try w.write_u64!(a)
  w.write_u64!(b)
end

def write_op_u64_u32!(mut w: BinWriter, op: UInt16, a: UInt64, b: UInt32) -> Result[Unit, frame.WireError]
  try w.write_u16!(op)
  try w.write_u64!(a)
  w.write_u32!(b)
end

def write_op_u64_3!(mut w: BinWriter, op: UInt16, a: UInt64, b: UInt64, c: UInt64) -> Result[Unit, frame.WireError]
  try w.write_u16!(op)
  try w.write_u64!(a)
  try w.write_u64!(b)
  w.write_u64!(c)
end

def encode_cuda_launch_kernel!(
  mut w: BinWriter,
  ctx_id: UInt64,
  func_id: UInt64,
  grid: FixedArray[UInt32, 3],
  block: FixedArray[UInt32, 3],
  smem: UInt32,
  stream_id: UInt64,
  params: CudaKernelParams
) -> Result[Unit, frame.WireError]
  try w.write_u16!(CUDA_OP_LAUNCH_KERNEL)
  try w.write_u64!(ctx_id)
  try w.write_u64!(func_id)
  try w.write_u32!(grid[0])
  try w.write_u32!(grid[1])
  try w.write_u32!(grid[2])
  try w.write_u32!(block[0])
  try w.write_u32!(block[1])
  try w.write_u32!(block[2])
  try w.write_u32!(smem)
  try w.write_u64!(stream_id)
  encode_cuda_kernel_params!(params, mut w)
end

def encode_cuda_req_body!(mut w: BinWriter, req: CudaRpcReq) -> Result[Unit, frame.WireError]
  match req
  when CudaRpcReq::CudaInit(flags)
    try w.write_u16!(CUDA_OP_INIT)
    w.write_u32!(flags)
  when CudaRpcReq::DriverGetVersion
    w.write_u16!(CUDA_OP_DRIVER_GET_VERSION)
  when CudaRpcReq::DeviceGetCount
    w.write_u16!(CUDA_OP_DEVICE_GET_COUNT)
  when CudaRpcReq::DeviceGetName(ordinal)
    try w.write_u16!(CUDA_OP_DEVICE_GET_NAME)
    w.write_i32!(ordinal)
  when CudaRpcReq::DeviceTotalMem(ordinal)
    try w.write_u16!(CUDA_OP_DEVICE_TOTAL_MEM)
    w.write_i32!(ordinal)
  when CudaRpcReq::DeviceGetAttribute(ordinal, attrib)
    try w.write_u16!(CUDA_OP_DEVICE_GET_ATTRIBUTE)
    try w.write_i32!(ordinal)
    w.write_i32!(attrib)
  when CudaRpcReq::CtxCreate(flags, ordinal)
    try w.write_u16!(CUDA_OP_CTX_CREATE)
    try w.write_u32!(flags)
    w.write_i32!(ordinal)
  when CudaRpcReq::CtxDestroy(ctx_id)
    try w.write_u16!(CUDA_OP_CTX_DESTROY)
    w.write_u64!(ctx_id)
  when CudaRpcReq::CtxSynchronize(ctx_id)
    try w.write_u16!(CUDA_OP_CTX_SYNCHRONIZE)
    w.write_u64!(ctx_id)
  when CudaRpcReq::MemAlloc(ctx_id, byte_size)
    write_op_u64_u64!(mut w, CUDA_OP_MEM_ALLOC, ctx_id, byte_size)
  when CudaRpcReq::MemFree(ctx_id, device_ptr)
    write_op_u64_u64!(mut w, CUDA_OP_MEM_FREE, ctx_id, device_ptr)
  when CudaRpcReq::MemcpyHtoD(ctx_id, dst_device, data)
    try write_op_u64_u64!(mut w, CUDA_OP_MEMCPY_HTOD, ctx_id, dst_device)
    w.write_bytes!(data.as_bytes)
  when CudaRpcReq::MemcpyDtoH(ctx_id, src_device, byte_count)
    write_op_u64_3!(mut w, CUDA_OP_MEMCPY_DTOH, ctx_id, src_device, byte_count)
  when CudaRpcReq::MemcpyDtoD(ctx_id, dst_device, src_device, byte_count)
    try write_op_u64_3!(mut w, CUDA_OP_MEMCPY_DTOD, ctx_id, dst_device, src_device)
    w.write_u64!(byte_count)
  when CudaRpcReq::MemsetD8(ctx_id, dst_device, value, count)
    try write_op_u64_u64!(mut w, CUDA_OP_MEMSET_D8, ctx_id, dst_device)
    try w.write_u8!(value)
    w.write_u64!(count)
  when CudaRpcReq::ModuleLoadData(ctx_id, image)
    try w.write_u16!(CUDA_OP_MODULE_LOAD_DATA)
    try w.write_u64!(ctx_id)
    w.write_bytes!(image.as_bytes)
  when CudaRpcReq::ModuleUnload(ctx_id, module_id)
    write_op_u64_u64!(mut w, CUDA_OP_MODULE_UNLOAD, ctx_id, module_id)
  when CudaRpcReq::ModuleGetFunction(ctx_id, module_id, name)
    try write_op_u64_u64!(mut w, CUDA_OP_MODULE_GET_FUNCTION, ctx_id, module_id)
    w.write_str!(name)
  when CudaRpcReq::LaunchKernel(ctx_id, func_id, grid, block, smem, stream_id, params)
    encode_cuda_launch_kernel!(mut w, ctx_id, func_id, grid, block, smem, stream_id, params)
  when CudaRpcReq::StreamCreate(ctx_id, flags)
    write_op_u64_u32!(mut w, CUDA_OP_STREAM_CREATE, ctx_id, flags)
  when CudaRpcReq::StreamDestroy(ctx_id, stream_id)
    write_op_u64_u64!(mut w, CUDA_OP_STREAM_DESTROY, ctx_id, stream_id)
  when CudaRpcReq::StreamSynchronize(ctx_id, stream_id)
    write_op_u64_u64!(mut w, CUDA_OP_STREAM_SYNCHRONIZE, ctx_id, stream_id)
  when CudaRpcReq::EventCreate(ctx_id, flags)
    write_op_u64_u32!(mut w, CUDA_OP_EVENT_CREATE, ctx_id, flags)
  when CudaRpcReq::EventDestroy(ctx_id, event_id)
    write_op_u64_u64!(mut w, CUDA_OP_EVENT_DESTROY, ctx_id, event_id)
  when CudaRpcReq::EventRecord(ctx_id, event_id, stream_id)
    write_op_u64_3!(mut w, CUDA_OP_EVENT_RECORD, ctx_id, event_id, stream_id)
  when CudaRpcReq::EventSynchronize(ctx_id, event_id)
    write_op_u64_u64!(mut w, CUDA_OP_EVENT_SYNCHRONIZE, ctx_id, event_id)
  when CudaRpcReq::EventElapsedTime(ctx_id, start_ev, end_ev)
    write_op_u64_3!(mut w, CUDA_OP_EVENT_ELAPSED_TIME, ctx_id, start_ev, end_ev)
  end
end

pub def encode_cuda_req(req: CudaRpcReq) -> Result[Array[UInt8], frame.WireError]
  mut w = BinWriter.with_capacity(64_u64)
  try w.write_u8!(CUDA_RPC_VERSION)
  try encode_cuda_req_body!(mut w, req)
  Ok(w.to_array)
end

def decode_cuda_device_ctx_op!(op: UInt16, mut r: BinReader) -> Result[CudaRpcReq, frame.WireError]
  case op
  when CUDA_OP_INIT
    Ok(CudaRpcReq::CudaInit(try r.read_u32!))
  when CUDA_OP_DRIVER_GET_VERSION
    Ok(CudaRpcReq::DriverGetVersion)
  when CUDA_OP_DEVICE_GET_COUNT
    Ok(CudaRpcReq::DeviceGetCount)
  when CUDA_OP_DEVICE_GET_NAME
    Ok(CudaRpcReq::DeviceGetName(try r.read_i32!))
  when CUDA_OP_DEVICE_TOTAL_MEM
    Ok(CudaRpcReq::DeviceTotalMem(try r.read_i32!))
  when CUDA_OP_DEVICE_GET_ATTRIBUTE
    ord = try r.read_i32!
    attr = try r.read_i32!
    Ok(CudaRpcReq::DeviceGetAttribute(ord, attr))
  when CUDA_OP_CTX_CREATE
    fl = try r.read_u32!
    ord = try r.read_i32!
    Ok(CudaRpcReq::CtxCreate(fl, ord))
  when CUDA_OP_CTX_DESTROY
    Ok(CudaRpcReq::CtxDestroy(try r.read_u64!))
  when CUDA_OP_CTX_SYNCHRONIZE
    Ok(CudaRpcReq::CtxSynchronize(try r.read_u64!))
  when _
    Err(frame.WireError::InvalidData(frame.ERR_CODE_UNKNOWN_OPCODE))
  end
end

def decode_cuda_mem_op!(op: UInt16, mut r: BinReader) -> Result[CudaRpcReq, frame.WireError]
  c = try r.read_u64!
  case op
  when CUDA_OP_MEM_ALLOC
    Ok(CudaRpcReq::MemAlloc(c, try r.read_u64!))
  when CUDA_OP_MEM_FREE
    Ok(CudaRpcReq::MemFree(c, try r.read_u64!))
  when CUDA_OP_MEMCPY_HTOD
    dst = try r.read_u64!
    Ok(CudaRpcReq::MemcpyHtoD(c, dst, try r.read_bytes!))
  when CUDA_OP_MEMCPY_DTOH
    src = try r.read_u64!
    Ok(CudaRpcReq::MemcpyDtoH(c, src, try r.read_u64!))
  when CUDA_OP_MEMCPY_DTOD
    dst = try r.read_u64!
    src = try r.read_u64!
    Ok(CudaRpcReq::MemcpyDtoD(c, dst, src, try r.read_u64!))
  when CUDA_OP_MEMSET_D8
    dst = try r.read_u64!
    val = try r.read_u8!
    Ok(CudaRpcReq::MemsetD8(c, dst, val, try r.read_u64!))
  when _
    Err(frame.WireError::InvalidData(frame.ERR_CODE_UNKNOWN_OPCODE))
  end
end

def decode_cuda_module_kernel_op!(op: UInt16, mut r: BinReader) -> Result[CudaRpcReq, frame.WireError]
  c = try r.read_u64!
  case op
  when CUDA_OP_MODULE_LOAD_DATA
    Ok(CudaRpcReq::ModuleLoadData(c, try r.read_bytes!))
  when CUDA_OP_MODULE_UNLOAD
    Ok(CudaRpcReq::ModuleUnload(c, try r.read_u64!))
  when CUDA_OP_MODULE_GET_FUNCTION
    m = try r.read_u64!
    Ok(CudaRpcReq::ModuleGetFunction(c, m, try r.read_str!))
  when CUDA_OP_LAUNCH_KERNEL
    f = try r.read_u64!
    grid: FixedArray[UInt32, 3] = FixedArray.filled(0_u32)
    grid[0] = try r.read_u32!
    grid[1] = try r.read_u32!
    grid[2] = try r.read_u32!
    block: FixedArray[UInt32, 3] = FixedArray.filled(0_u32)
    block[0] = try r.read_u32!
    block[1] = try r.read_u32!
    block[2] = try r.read_u32!
    smem = try r.read_u32!
    sid = try r.read_u64!
    params = try decode_cuda_kernel_params!(mut r)
    Ok(CudaRpcReq::LaunchKernel(c, f, grid, block, smem, sid, params))
  when _
    Err(frame.WireError::InvalidData(frame.ERR_CODE_UNKNOWN_OPCODE))
  end
end

def decode_cuda_stream_event_op!(op: UInt16, mut r: BinReader) -> Result[CudaRpcReq, frame.WireError]
  c = try r.read_u64!
  case op
  when CUDA_OP_STREAM_CREATE
    Ok(CudaRpcReq::StreamCreate(c, try r.read_u32!))
  when CUDA_OP_STREAM_DESTROY
    Ok(CudaRpcReq::StreamDestroy(c, try r.read_u64!))
  when CUDA_OP_STREAM_SYNCHRONIZE
    Ok(CudaRpcReq::StreamSynchronize(c, try r.read_u64!))
  when CUDA_OP_EVENT_CREATE
    Ok(CudaRpcReq::EventCreate(c, try r.read_u32!))
  when CUDA_OP_EVENT_DESTROY
    Ok(CudaRpcReq::EventDestroy(c, try r.read_u64!))
  when CUDA_OP_EVENT_RECORD
    eid = try r.read_u64!
    Ok(CudaRpcReq::EventRecord(c, eid, try r.read_u64!))
  when CUDA_OP_EVENT_SYNCHRONIZE
    Ok(CudaRpcReq::EventSynchronize(c, try r.read_u64!))
  when CUDA_OP_EVENT_ELAPSED_TIME
    s_ev = try r.read_u64!
    Ok(CudaRpcReq::EventElapsedTime(c, s_ev, try r.read_u64!))
  when _
    Err(frame.WireError::InvalidData(frame.ERR_CODE_UNKNOWN_OPCODE))
  end
end

pub def decode_cuda_req(bytes: Bytes) -> Result[CudaRpcReq, frame.WireError]
  mut r = try BinReader.from_bytes(bytes)
  ver = try r.read_u8!
  if ver != CUDA_RPC_VERSION
    return Err(frame.WireError::UnsupportedVersion(ver))
  end
  op = try r.read_u16!
  req = if op <= CUDA_OP_CTX_SYNCHRONIZE
    try decode_cuda_device_ctx_op!(op, mut r)
  elsif op <= CUDA_OP_MEMSET_D8
    try decode_cuda_mem_op!(op, mut r)
  elsif op <= CUDA_OP_LAUNCH_KERNEL
    try decode_cuda_module_kernel_op!(op, mut r)
  else
    try decode_cuda_stream_event_op!(op, mut r)
  end
  try r.finish
  Ok(req)
end

pub enum CudaRpcResp =
  | CudaOk
  | CudaError(Int32, String)
  | DriverVersion(Int32)
  | DeviceCount(Int32)
  | DeviceName(String)
  | DeviceTotalMemResp(UInt64)
  | DeviceAttribute(Int32)
  | CtxCreated(UInt64)
  | MemAllocated(UInt64)
  | MemData(Array[UInt8])
  | ModuleLoaded(UInt64)
  | FunctionLoaded(UInt64)
  | StreamCreated(UInt64)
  | EventCreated(UInt64)
  | EventElapsedBits(UInt32)

pub def encode_cuda_resp(resp: CudaRpcResp) -> Result[Array[UInt8], frame.WireError]
  mut w = BinWriter.with_capacity(48_u64)
  try w.write_u8!(CUDA_RPC_VERSION)
  match resp
  when CudaRpcResp::CudaOk
    try w.write_u16!(CUDA_RESP_OK)
  when CudaRpcResp::CudaError(cu_result, msg)
    try w.write_u16!(CUDA_RESP_ERROR)
    try w.write_i32!(cu_result)
    try w.write_str!(msg)
  when CudaRpcResp::DriverVersion(v)
    try w.write_u16!(CUDA_RESP_DRIVER_VERSION)
    try w.write_i32!(v)
  when CudaRpcResp::DeviceCount(cnt)
    try w.write_u16!(CUDA_RESP_DEVICE_COUNT)
    try w.write_i32!(cnt)
  when CudaRpcResp::DeviceName(nm)
    try w.write_u16!(CUDA_RESP_DEVICE_NAME)
    try w.write_str!(nm)
  when CudaRpcResp::DeviceTotalMemResp(bytes)
    try w.write_u16!(CUDA_RESP_DEVICE_TOTAL_MEM)
    try w.write_u64!(bytes)
  when CudaRpcResp::DeviceAttribute(val)
    try w.write_u16!(CUDA_RESP_DEVICE_ATTRIBUTE)
    try w.write_i32!(val)
  when CudaRpcResp::CtxCreated(id)
    try w.write_u16!(CUDA_RESP_CTX_CREATED)
    try w.write_u64!(id)
  when CudaRpcResp::MemAllocated(ptr)
    try w.write_u16!(CUDA_RESP_MEM_ALLOCATED)
    try w.write_u64!(ptr)
  when CudaRpcResp::MemData(data)
    try w.write_u16!(CUDA_RESP_MEM_DATA)
    try w.write_bytes!(data.as_bytes)
  when CudaRpcResp::ModuleLoaded(id)
    try w.write_u16!(CUDA_RESP_MODULE_LOADED)
    try w.write_u64!(id)
  when CudaRpcResp::FunctionLoaded(id)
    try w.write_u16!(CUDA_RESP_FUNCTION_LOADED)
    try w.write_u64!(id)
  when CudaRpcResp::StreamCreated(id)
    try w.write_u16!(CUDA_RESP_STREAM_CREATED)
    try w.write_u64!(id)
  when CudaRpcResp::EventCreated(id)
    try w.write_u16!(CUDA_RESP_EVENT_CREATED)
    try w.write_u64!(id)
  when CudaRpcResp::EventElapsedBits(bits)
    try w.write_u16!(CUDA_RESP_EVENT_ELAPSED_BITS)
    try w.write_u32!(bits)
  end
  Ok(w.to_array)
end

pub def decode_cuda_resp(bytes: Bytes) -> Result[CudaRpcResp, frame.WireError]
  mut r = try BinReader.from_bytes(bytes)
  ver = try r.read_u8!
  if ver != CUDA_RPC_VERSION
    return Err(frame.WireError::UnsupportedVersion(ver))
  end
  op = try r.read_u16!
  resp = case op
  when CUDA_RESP_OK then CudaRpcResp::CudaOk
  when CUDA_RESP_ERROR
    code = try r.read_i32!
    msg = try r.read_str!
    CudaRpcResp::CudaError(code, msg)
  when CUDA_RESP_DRIVER_VERSION   then CudaRpcResp::DriverVersion(try r.read_i32!)
  when CUDA_RESP_DEVICE_COUNT     then CudaRpcResp::DeviceCount(try r.read_i32!)
  when CUDA_RESP_DEVICE_NAME      then CudaRpcResp::DeviceName(try r.read_str!)
  when CUDA_RESP_DEVICE_TOTAL_MEM then CudaRpcResp::DeviceTotalMemResp(try r.read_u64!)
  when CUDA_RESP_DEVICE_ATTRIBUTE then CudaRpcResp::DeviceAttribute(try r.read_i32!)
  when CUDA_RESP_CTX_CREATED      then CudaRpcResp::CtxCreated(try r.read_u64!)
  when CUDA_RESP_MEM_ALLOCATED    then CudaRpcResp::MemAllocated(try r.read_u64!)
  when CUDA_RESP_MEM_DATA         then CudaRpcResp::MemData(try r.read_bytes!)
  when CUDA_RESP_MODULE_LOADED    then CudaRpcResp::ModuleLoaded(try r.read_u64!)
  when CUDA_RESP_FUNCTION_LOADED  then CudaRpcResp::FunctionLoaded(try r.read_u64!)
  when CUDA_RESP_STREAM_CREATED   then CudaRpcResp::StreamCreated(try r.read_u64!)
  when CUDA_RESP_EVENT_CREATED    then CudaRpcResp::EventCreated(try r.read_u64!)
  when CUDA_RESP_EVENT_ELAPSED_BITS then CudaRpcResp::EventElapsedBits(try r.read_u32!)
  when _          then return Err(frame.WireError::InvalidData(frame.ERR_CODE_UNKNOWN_OPCODE))
  end
  try r.finish
  Ok(resp)
end
