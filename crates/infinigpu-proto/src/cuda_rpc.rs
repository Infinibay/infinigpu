//! Compact, bounds-checked, little-endian binary RPC protocol for the guest CUDA Driver API
//! proxy (`infinigpu-cuda-proxy` <-> `infinigpu-host`).
//!
//! Wire framing uses [`Frame`] with [`MsgType::CudaRpcReq`] (`0x36`) and
//! [`MsgType::CudaRpcResp`] (`0x37`).
//!
//! Reuses [`BinWriter`], [`BinReader`], [`BinCodec`], and [`VkCodecError`] from [`crate::vk_rpc`].

use crate::vk_rpc::{BinCodec, BinReader, BinWriter, VkCodecError};
use crate::{Frame, MsgType};

/// Binary CUDA RPC sub-protocol version byte.
pub const CUDA_RPC_VERSION: u8 = 1;
/// Maximum number of discrete kernel parameters in a single `LaunchKernel` call.
pub const MAX_KERNEL_PARAMS: usize = 256;

pub type CudaCodecResult<T> = Result<T, VkCodecError>;

/// Serialized kernel argument payload for [`CudaRpcReq::LaunchKernel`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CudaKernelParams {
    /// No kernel arguments.
    #[default]
    None,
    /// Raw packed parameter buffer from `CU_LAUNCH_PARAM_BUFFER_POINTER` / `SIZE`.
    ExtraBuffer(Vec<u8>),
    /// Discrete per-parameter byte buffers (e.g. 8-byte scalars / device pointers from `kernelParams`).
    Params(Vec<Vec<u8>>),
}

impl BinCodec for CudaKernelParams {
    fn encode_to(&self, w: &mut BinWriter) -> CudaCodecResult<()> {
        match self {
            Self::None => w.write_u8(0),
            Self::ExtraBuffer(buf) => {
                w.write_u8(1)?;
                w.write_bytes(buf)
            }
            Self::Params(params) => {
                if params.len() > MAX_KERNEL_PARAMS {
                    return Err(VkCodecError::VecTooLong(params.len()));
                }
                w.write_u8(2)?;
                w.write_u32(params.len() as u32)?;
                for p in params {
                    w.write_bytes(p)?;
                }
                Ok(())
            }
        }
    }

    fn decode_from(r: &mut BinReader<'_>) -> CudaCodecResult<Self> {
        match r.read_u8()? {
            0 => Ok(Self::None),
            1 => Ok(Self::ExtraBuffer(r.read_bytes()?)),
            2 => {
                let count = r.read_u32()? as usize;
                if count > MAX_KERNEL_PARAMS {
                    return Err(VkCodecError::VecTooLong(count));
                }
                let rem = r.remaining();
                if count.saturating_mul(4) > rem {
                    return Err(VkCodecError::UnexpectedEof {
                        needed: count.saturating_mul(4),
                        remaining: rem,
                    });
                }
                let mut out = Vec::with_capacity(count);
                for _ in 0..count {
                    out.push(r.read_bytes()?);
                }
                Ok(Self::Params(out))
            }
            other => Err(VkCodecError::InvalidDiscriminant {
                kind: "CudaKernelParams",
                value: u32::from(other),
            }),
        }
    }
}

/// Guest -> Host binary CUDA Driver API RPC request ([`MsgType::CudaRpcReq`] = `0x36`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaRpcReq {
    Init {
        flags: u32,
    },
    DriverGetVersion,
    DeviceGetCount,
    DeviceGetName {
        ordinal: i32,
    },
    DeviceTotalMem {
        ordinal: i32,
    },
    DeviceGetAttribute {
        ordinal: i32,
        attrib: i32,
    },
    CtxCreate {
        flags: u32,
        ordinal: i32,
    },
    CtxDestroy {
        ctx_id: u64,
    },
    CtxSynchronize {
        ctx_id: u64,
    },
    MemAlloc {
        ctx_id: u64,
        byte_size: u64,
    },
    MemFree {
        ctx_id: u64,
        device_ptr: u64,
    },
    MemcpyHtoD {
        ctx_id: u64,
        dst_device: u64,
        data: Vec<u8>,
    },
    MemcpyDtoH {
        ctx_id: u64,
        src_device: u64,
        byte_count: u64,
    },
    MemcpyDtoD {
        ctx_id: u64,
        dst_device: u64,
        src_device: u64,
        byte_count: u64,
    },
    MemsetD8 {
        ctx_id: u64,
        dst_device: u64,
        value: u8,
        count: u64,
    },
    ModuleLoadData {
        ctx_id: u64,
        image: Vec<u8>,
    },
    ModuleUnload {
        ctx_id: u64,
        module_id: u64,
    },
    ModuleGetFunction {
        ctx_id: u64,
        module_id: u64,
        name: String,
    },
    LaunchKernel {
        ctx_id: u64,
        func_id: u64,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        shared_mem_bytes: u32,
        /// `0` selects the default stream.
        stream_id: u64,
        params: CudaKernelParams,
    },
    StreamCreate {
        ctx_id: u64,
        flags: u32,
    },
    StreamDestroy {
        ctx_id: u64,
        stream_id: u64,
    },
    StreamSynchronize {
        ctx_id: u64,
        stream_id: u64,
    },
    EventCreate {
        ctx_id: u64,
        flags: u32,
    },
    EventDestroy {
        ctx_id: u64,
        event_id: u64,
    },
    EventRecord {
        ctx_id: u64,
        event_id: u64,
        /// `0` selects the default stream.
        stream_id: u64,
    },
    EventSynchronize {
        ctx_id: u64,
        event_id: u64,
    },
    EventElapsedTime {
        ctx_id: u64,
        start_event_id: u64,
        end_event_id: u64,
    },
}

impl CudaRpcReq {
    pub fn encode(&self) -> CudaCodecResult<Vec<u8>> {
        let hint = match self {
            Self::MemcpyHtoD { data, .. } => 24 + data.len(),
            Self::ModuleLoadData { image, .. } => 16 + image.len(),
            _ => 48,
        };
        let mut w = BinWriter::with_capacity(hint);
        w.write_u8(CUDA_RPC_VERSION)?;
        self.encode_body(&mut w)?;
        Ok(w.into_inner())
    }

    pub fn decode(bytes: &[u8]) -> CudaCodecResult<Self> {
        let mut r = BinReader::new(bytes)?;
        let version = r.read_u8()?;
        if version != CUDA_RPC_VERSION {
            return Err(VkCodecError::UnsupportedVersion(version));
        }
        let req = Self::decode_body(&mut r)?;
        r.finish()?;
        Ok(req)
    }

    pub fn encode_frame(&self, seq: u32) -> CudaCodecResult<Frame> {
        Ok(Frame::new(MsgType::CudaRpcReq, seq, self.encode()?))
    }

    pub fn decode_frame(frame: &Frame) -> CudaCodecResult<Self> {
        if frame.msg_type != MsgType::CudaRpcReq {
            return Err(VkCodecError::UnexpectedMsgType(frame.msg_type));
        }
        Self::decode(&frame.payload)
    }

    fn encode_body(&self, w: &mut BinWriter) -> CudaCodecResult<()> {
        match self {
            Self::Init { flags } => {
                w.write_u16(0x0001)?;
                w.write_u32(*flags)
            }
            Self::DriverGetVersion => w.write_u16(0x0002),
            Self::DeviceGetCount => w.write_u16(0x0003),
            Self::DeviceGetName { ordinal } => {
                w.write_u16(0x0004)?;
                w.write_i32(*ordinal)
            }
            Self::DeviceTotalMem { ordinal } => {
                w.write_u16(0x0005)?;
                w.write_i32(*ordinal)
            }
            Self::DeviceGetAttribute { ordinal, attrib } => {
                w.write_u16(0x0006)?;
                w.write_i32(*ordinal)?;
                w.write_i32(*attrib)
            }
            Self::CtxCreate { flags, ordinal } => {
                w.write_u16(0x0010)?;
                w.write_u32(*flags)?;
                w.write_i32(*ordinal)
            }
            Self::CtxDestroy { ctx_id } => {
                w.write_u16(0x0011)?;
                w.write_u64(*ctx_id)
            }
            Self::CtxSynchronize { ctx_id } => {
                w.write_u16(0x0012)?;
                w.write_u64(*ctx_id)
            }
            Self::MemAlloc { ctx_id, byte_size } => {
                w.write_u16(0x0020)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*byte_size)
            }
            Self::MemFree { ctx_id, device_ptr } => {
                w.write_u16(0x0021)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*device_ptr)
            }
            Self::MemcpyHtoD {
                ctx_id,
                dst_device,
                data,
            } => {
                w.write_u16(0x0022)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*dst_device)?;
                w.write_bytes(data)
            }
            Self::MemcpyDtoH {
                ctx_id,
                src_device,
                byte_count,
            } => {
                w.write_u16(0x0023)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*src_device)?;
                w.write_u64(*byte_count)
            }
            Self::MemcpyDtoD {
                ctx_id,
                dst_device,
                src_device,
                byte_count,
            } => {
                w.write_u16(0x0024)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*dst_device)?;
                w.write_u64(*src_device)?;
                w.write_u64(*byte_count)
            }
            Self::MemsetD8 {
                ctx_id,
                dst_device,
                value,
                count,
            } => {
                w.write_u16(0x0025)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*dst_device)?;
                w.write_u8(*value)?;
                w.write_u64(*count)
            }
            Self::ModuleLoadData { ctx_id, image } => {
                w.write_u16(0x0030)?;
                w.write_u64(*ctx_id)?;
                w.write_bytes(image)
            }
            Self::ModuleUnload { ctx_id, module_id } => {
                w.write_u16(0x0031)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*module_id)
            }
            Self::ModuleGetFunction {
                ctx_id,
                module_id,
                name,
            } => {
                w.write_u16(0x0032)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*module_id)?;
                w.write_str(name)
            }
            Self::LaunchKernel {
                ctx_id,
                func_id,
                grid_dim,
                block_dim,
                shared_mem_bytes,
                stream_id,
                params,
            } => {
                w.write_u16(0x0033)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*func_id)?;
                grid_dim.encode_to(w)?;
                block_dim.encode_to(w)?;
                w.write_u32(*shared_mem_bytes)?;
                w.write_u64(*stream_id)?;
                params.encode_to(w)
            }
            Self::StreamCreate { ctx_id, flags } => {
                w.write_u16(0x0040)?;
                w.write_u64(*ctx_id)?;
                w.write_u32(*flags)
            }
            Self::StreamDestroy { ctx_id, stream_id } => {
                w.write_u16(0x0041)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*stream_id)
            }
            Self::StreamSynchronize { ctx_id, stream_id } => {
                w.write_u16(0x0042)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*stream_id)
            }
            Self::EventCreate { ctx_id, flags } => {
                w.write_u16(0x0050)?;
                w.write_u64(*ctx_id)?;
                w.write_u32(*flags)
            }
            Self::EventDestroy { ctx_id, event_id } => {
                w.write_u16(0x0051)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*event_id)
            }
            Self::EventRecord {
                ctx_id,
                event_id,
                stream_id,
            } => {
                w.write_u16(0x0052)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*event_id)?;
                w.write_u64(*stream_id)
            }
            Self::EventSynchronize { ctx_id, event_id } => {
                w.write_u16(0x0053)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*event_id)
            }
            Self::EventElapsedTime {
                ctx_id,
                start_event_id,
                end_event_id,
            } => {
                w.write_u16(0x0054)?;
                w.write_u64(*ctx_id)?;
                w.write_u64(*start_event_id)?;
                w.write_u64(*end_event_id)
            }
        }
    }

    fn decode_body(r: &mut BinReader<'_>) -> CudaCodecResult<Self> {
        let op = r.read_u16()?;
        match op {
            0x0001 => Ok(Self::Init {
                flags: r.read_u32()?,
            }),
            0x0002 => Ok(Self::DriverGetVersion),
            0x0003 => Ok(Self::DeviceGetCount),
            0x0004 => Ok(Self::DeviceGetName {
                ordinal: r.read_i32()?,
            }),
            0x0005 => Ok(Self::DeviceTotalMem {
                ordinal: r.read_i32()?,
            }),
            0x0006 => Ok(Self::DeviceGetAttribute {
                ordinal: r.read_i32()?,
                attrib: r.read_i32()?,
            }),
            0x0010 => Ok(Self::CtxCreate {
                flags: r.read_u32()?,
                ordinal: r.read_i32()?,
            }),
            0x0011 => Ok(Self::CtxDestroy {
                ctx_id: r.read_u64()?,
            }),
            0x0012 => Ok(Self::CtxSynchronize {
                ctx_id: r.read_u64()?,
            }),
            0x0020 => Ok(Self::MemAlloc {
                ctx_id: r.read_u64()?,
                byte_size: r.read_u64()?,
            }),
            0x0021 => Ok(Self::MemFree {
                ctx_id: r.read_u64()?,
                device_ptr: r.read_u64()?,
            }),
            0x0022 => Ok(Self::MemcpyHtoD {
                ctx_id: r.read_u64()?,
                dst_device: r.read_u64()?,
                data: r.read_bytes()?,
            }),
            0x0023 => Ok(Self::MemcpyDtoH {
                ctx_id: r.read_u64()?,
                src_device: r.read_u64()?,
                byte_count: r.read_u64()?,
            }),
            0x0024 => Ok(Self::MemcpyDtoD {
                ctx_id: r.read_u64()?,
                dst_device: r.read_u64()?,
                src_device: r.read_u64()?,
                byte_count: r.read_u64()?,
            }),
            0x0025 => Ok(Self::MemsetD8 {
                ctx_id: r.read_u64()?,
                dst_device: r.read_u64()?,
                value: r.read_u8()?,
                count: r.read_u64()?,
            }),
            0x0030 => Ok(Self::ModuleLoadData {
                ctx_id: r.read_u64()?,
                image: r.read_bytes()?,
            }),
            0x0031 => Ok(Self::ModuleUnload {
                ctx_id: r.read_u64()?,
                module_id: r.read_u64()?,
            }),
            0x0032 => Ok(Self::ModuleGetFunction {
                ctx_id: r.read_u64()?,
                module_id: r.read_u64()?,
                name: r.read_str()?,
            }),
            0x0033 => Ok(Self::LaunchKernel {
                ctx_id: r.read_u64()?,
                func_id: r.read_u64()?,
                grid_dim: <[u32; 3]>::decode_from(r)?,
                block_dim: <[u32; 3]>::decode_from(r)?,
                shared_mem_bytes: r.read_u32()?,
                stream_id: r.read_u64()?,
                params: CudaKernelParams::decode_from(r)?,
            }),
            0x0040 => Ok(Self::StreamCreate {
                ctx_id: r.read_u64()?,
                flags: r.read_u32()?,
            }),
            0x0041 => Ok(Self::StreamDestroy {
                ctx_id: r.read_u64()?,
                stream_id: r.read_u64()?,
            }),
            0x0042 => Ok(Self::StreamSynchronize {
                ctx_id: r.read_u64()?,
                stream_id: r.read_u64()?,
            }),
            0x0050 => Ok(Self::EventCreate {
                ctx_id: r.read_u64()?,
                flags: r.read_u32()?,
            }),
            0x0051 => Ok(Self::EventDestroy {
                ctx_id: r.read_u64()?,
                event_id: r.read_u64()?,
            }),
            0x0052 => Ok(Self::EventRecord {
                ctx_id: r.read_u64()?,
                event_id: r.read_u64()?,
                stream_id: r.read_u64()?,
            }),
            0x0053 => Ok(Self::EventSynchronize {
                ctx_id: r.read_u64()?,
                event_id: r.read_u64()?,
            }),
            0x0054 => Ok(Self::EventElapsedTime {
                ctx_id: r.read_u64()?,
                start_event_id: r.read_u64()?,
                end_event_id: r.read_u64()?,
            }),
            other => Err(VkCodecError::UnknownOpcode(other)),
        }
    }
}

/// Host -> Guest binary CUDA Driver API RPC response ([`MsgType::CudaRpcResp`] = `0x37`).
#[derive(Debug, Clone, PartialEq)]
pub enum CudaRpcResp {
    Ok,
    Error { cu_result: i32, message: String },
    DriverVersion { version: i32 },
    DeviceCount { count: i32 },
    DeviceName { name: String },
    DeviceTotalMem { bytes: u64 },
    DeviceAttribute { value: i32 },
    CtxCreated { ctx_id: u64 },
    MemAllocated { device_ptr: u64 },
    MemData { data: Vec<u8> },
    ModuleLoaded { module_id: u64 },
    FunctionLoaded { func_id: u64 },
    StreamCreated { stream_id: u64 },
    EventCreated { event_id: u64 },
    EventElapsed { milliseconds: f32 },
}

impl CudaRpcResp {
    pub fn encode(&self) -> CudaCodecResult<Vec<u8>> {
        let hint = match self {
            Self::MemData { data } => 12 + data.len(),
            _ => 32,
        };
        let mut w = BinWriter::with_capacity(hint);
        w.write_u8(CUDA_RPC_VERSION)?;
        self.encode_body(&mut w)?;
        Ok(w.into_inner())
    }

    pub fn decode(bytes: &[u8]) -> CudaCodecResult<Self> {
        let mut r = BinReader::new(bytes)?;
        let version = r.read_u8()?;
        if version != CUDA_RPC_VERSION {
            return Err(VkCodecError::UnsupportedVersion(version));
        }
        let resp = Self::decode_body(&mut r)?;
        r.finish()?;
        Ok(resp)
    }

    pub fn encode_frame(&self, seq: u32) -> CudaCodecResult<Frame> {
        Ok(Frame::new(MsgType::CudaRpcResp, seq, self.encode()?))
    }

    pub fn decode_frame(frame: &Frame) -> CudaCodecResult<Self> {
        if frame.msg_type != MsgType::CudaRpcResp {
            return Err(VkCodecError::UnexpectedMsgType(frame.msg_type));
        }
        Self::decode(&frame.payload)
    }

    fn encode_body(&self, w: &mut BinWriter) -> CudaCodecResult<()> {
        match self {
            Self::Ok => w.write_u16(0x0000),
            Self::Error { cu_result, message } => {
                w.write_u16(0xFFFF)?;
                w.write_i32(*cu_result)?;
                w.write_str(message)
            }
            Self::DriverVersion { version } => {
                w.write_u16(0x0001)?;
                w.write_i32(*version)
            }
            Self::DeviceCount { count } => {
                w.write_u16(0x0002)?;
                w.write_i32(*count)
            }
            Self::DeviceName { name } => {
                w.write_u16(0x0003)?;
                w.write_str(name)
            }
            Self::DeviceTotalMem { bytes } => {
                w.write_u16(0x0004)?;
                w.write_u64(*bytes)
            }
            Self::DeviceAttribute { value } => {
                w.write_u16(0x0005)?;
                w.write_i32(*value)
            }
            Self::CtxCreated { ctx_id } => {
                w.write_u16(0x0010)?;
                w.write_u64(*ctx_id)
            }
            Self::MemAllocated { device_ptr } => {
                w.write_u16(0x0020)?;
                w.write_u64(*device_ptr)
            }
            Self::MemData { data } => {
                w.write_u16(0x0021)?;
                w.write_bytes(data)
            }
            Self::ModuleLoaded { module_id } => {
                w.write_u16(0x0030)?;
                w.write_u64(*module_id)
            }
            Self::FunctionLoaded { func_id } => {
                w.write_u16(0x0031)?;
                w.write_u64(*func_id)
            }
            Self::StreamCreated { stream_id } => {
                w.write_u16(0x0040)?;
                w.write_u64(*stream_id)
            }
            Self::EventCreated { event_id } => {
                w.write_u16(0x0050)?;
                w.write_u64(*event_id)
            }
            Self::EventElapsed { milliseconds } => {
                w.write_u16(0x0051)?;
                w.write_f32(*milliseconds)
            }
        }
    }

    fn decode_body(r: &mut BinReader<'_>) -> CudaCodecResult<Self> {
        let op = r.read_u16()?;
        match op {
            0x0000 => Ok(Self::Ok),
            0xFFFF => Ok(Self::Error {
                cu_result: r.read_i32()?,
                message: r.read_str()?,
            }),
            0x0001 => Ok(Self::DriverVersion {
                version: r.read_i32()?,
            }),
            0x0002 => Ok(Self::DeviceCount {
                count: r.read_i32()?,
            }),
            0x0003 => Ok(Self::DeviceName {
                name: r.read_str()?,
            }),
            0x0004 => Ok(Self::DeviceTotalMem {
                bytes: r.read_u64()?,
            }),
            0x0005 => Ok(Self::DeviceAttribute {
                value: r.read_i32()?,
            }),
            0x0010 => Ok(Self::CtxCreated {
                ctx_id: r.read_u64()?,
            }),
            0x0020 => Ok(Self::MemAllocated {
                device_ptr: r.read_u64()?,
            }),
            0x0021 => Ok(Self::MemData {
                data: r.read_bytes()?,
            }),
            0x0030 => Ok(Self::ModuleLoaded {
                module_id: r.read_u64()?,
            }),
            0x0031 => Ok(Self::FunctionLoaded {
                func_id: r.read_u64()?,
            }),
            0x0040 => Ok(Self::StreamCreated {
                stream_id: r.read_u64()?,
            }),
            0x0050 => Ok(Self::EventCreated {
                event_id: r.read_u64()?,
            }),
            0x0051 => Ok(Self::EventElapsed {
                milliseconds: r.read_f32()?,
            }),
            other => Err(VkCodecError::UnknownOpcode(other)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn rt_req(req: &CudaRpcReq) {
        let bytes = req.encode().expect("encode cuda req");
        assert_eq!(&CudaRpcReq::decode(&bytes).expect("decode cuda req"), req);
    }

    fn rt_resp(resp: &CudaRpcResp) {
        let bytes = resp.encode().expect("encode cuda resp");
        assert_eq!(
            &CudaRpcResp::decode(&bytes).expect("decode cuda resp"),
            resp
        );
    }

    #[test]
    fn roundtrip_all_cuda_requests_and_responses() {
        let reqs = vec![
            CudaRpcReq::Init { flags: 0 },
            CudaRpcReq::DriverGetVersion,
            CudaRpcReq::DeviceGetCount,
            CudaRpcReq::DeviceGetName { ordinal: 0 },
            CudaRpcReq::DeviceTotalMem { ordinal: 0 },
            CudaRpcReq::DeviceGetAttribute {
                ordinal: 0,
                attrib: 75,
            },
            CudaRpcReq::CtxCreate {
                flags: 0,
                ordinal: 0,
            },
            CudaRpcReq::CtxDestroy { ctx_id: 1 },
            CudaRpcReq::CtxSynchronize { ctx_id: 1 },
            CudaRpcReq::MemAlloc {
                ctx_id: 1,
                byte_size: 4096,
            },
            CudaRpcReq::MemFree {
                ctx_id: 1,
                device_ptr: 0x7F00_0000_0000,
            },
            CudaRpcReq::MemcpyHtoD {
                ctx_id: 1,
                dst_device: 0x1000,
                data: vec![1, 2, 3, 4, 5],
            },
            CudaRpcReq::MemcpyDtoH {
                ctx_id: 1,
                src_device: 0x1000,
                byte_count: 5,
            },
            CudaRpcReq::MemcpyDtoD {
                ctx_id: 1,
                dst_device: 0x2000,
                src_device: 0x1000,
                byte_count: 5,
            },
            CudaRpcReq::MemsetD8 {
                ctx_id: 1,
                dst_device: 0x2000,
                value: 0xFF,
                count: 64,
            },
            CudaRpcReq::ModuleLoadData {
                ctx_id: 1,
                image: b".version 7.0\0".to_vec(),
            },
            CudaRpcReq::ModuleUnload {
                ctx_id: 1,
                module_id: 10,
            },
            CudaRpcReq::ModuleGetFunction {
                ctx_id: 1,
                module_id: 10,
                name: "vec_add".into(),
            },
            CudaRpcReq::LaunchKernel {
                ctx_id: 1,
                func_id: 20,
                grid_dim: [16, 1, 1],
                block_dim: [256, 1, 1],
                shared_mem_bytes: 0,
                stream_id: 0,
                params: CudaKernelParams::None,
            },
            CudaRpcReq::LaunchKernel {
                ctx_id: 1,
                func_id: 20,
                grid_dim: [1, 1, 1],
                block_dim: [32, 1, 1],
                shared_mem_bytes: 128,
                stream_id: 30,
                params: CudaKernelParams::ExtraBuffer(vec![10, 20, 30, 40]),
            },
            CudaRpcReq::LaunchKernel {
                ctx_id: 1,
                func_id: 20,
                grid_dim: [2, 2, 1],
                block_dim: [8, 8, 1],
                shared_mem_bytes: 0,
                stream_id: 0,
                params: CudaKernelParams::Params(vec![
                    0x1000u64.to_le_bytes().to_vec(),
                    42u32.to_le_bytes().to_vec(),
                ]),
            },
            CudaRpcReq::StreamCreate {
                ctx_id: 1,
                flags: 1,
            },
            CudaRpcReq::StreamDestroy {
                ctx_id: 1,
                stream_id: 30,
            },
            CudaRpcReq::StreamSynchronize {
                ctx_id: 1,
                stream_id: 30,
            },
            CudaRpcReq::EventCreate {
                ctx_id: 1,
                flags: 0,
            },
            CudaRpcReq::EventDestroy {
                ctx_id: 1,
                event_id: 40,
            },
            CudaRpcReq::EventRecord {
                ctx_id: 1,
                event_id: 40,
                stream_id: 30,
            },
            CudaRpcReq::EventSynchronize {
                ctx_id: 1,
                event_id: 40,
            },
            CudaRpcReq::EventElapsedTime {
                ctx_id: 1,
                start_event_id: 40,
                end_event_id: 41,
            },
        ];
        for r in &reqs {
            rt_req(r);
        }

        let resps = vec![
            CudaRpcResp::Ok,
            CudaRpcResp::Error {
                cu_result: 100,
                message: "no device".into(),
            },
            CudaRpcResp::DriverVersion { version: 12040 },
            CudaRpcResp::DeviceCount { count: 1 },
            CudaRpcResp::DeviceName {
                name: "NVIDIA RTX A5000".into(),
            },
            CudaRpcResp::DeviceTotalMem {
                bytes: 24 * 1024 * 1024 * 1024,
            },
            CudaRpcResp::DeviceAttribute { value: 8 },
            CudaRpcResp::CtxCreated { ctx_id: 1 },
            CudaRpcResp::MemAllocated {
                device_ptr: 0x7F00_1234_0000,
            },
            CudaRpcResp::MemData {
                data: vec![0xDE, 0xAD, 0xBE, 0xEF],
            },
            CudaRpcResp::ModuleLoaded { module_id: 10 },
            CudaRpcResp::FunctionLoaded { func_id: 20 },
            CudaRpcResp::StreamCreated { stream_id: 30 },
            CudaRpcResp::EventCreated { event_id: 40 },
            CudaRpcResp::EventElapsed {
                milliseconds: 1.25,
            },
        ];
        for r in &resps {
            rt_resp(r);
        }
    }

    #[test]
    fn frame_roundtrip_and_malformed_rejection() {
        let req = CudaRpcReq::DeviceGetCount;
        let frame = req.encode_frame(7).unwrap();
        let mut wire = Vec::new();
        frame.write_to(&mut wire).unwrap();
        let dec_frame = Frame::read_from(&mut Cursor::new(&wire)).unwrap();
        assert_eq!(CudaRpcReq::decode_frame(&dec_frame).unwrap(), req);
        assert!(matches!(
            CudaRpcResp::decode_frame(&dec_frame),
            Err(VkCodecError::UnexpectedMsgType(MsgType::CudaRpcReq))
        ));

        let resp = CudaRpcResp::DeviceCount { count: 2 };
        let rframe = resp.encode_frame(7).unwrap();
        assert_eq!(CudaRpcResp::decode_frame(&rframe).unwrap(), resp);

        assert_eq!(
            CudaRpcReq::decode(&[99, 0x01, 0x00]),
            Err(VkCodecError::UnsupportedVersion(99))
        );
        assert_eq!(
            CudaRpcReq::decode(&[CUDA_RPC_VERSION, 0xEE, 0xEE]),
            Err(VkCodecError::UnknownOpcode(0xEEEE))
        );
        assert_eq!(
            CudaRpcResp::decode(&[CUDA_RPC_VERSION, 0xEE, 0xEE]),
            Err(VkCodecError::UnknownOpcode(0xEEEE))
        );

        let valid = CudaRpcReq::MemAlloc {
            ctx_id: 1,
            byte_size: 16,
        }
        .encode()
        .unwrap();
        for cut in 0..valid.len() {
            assert!(CudaRpcReq::decode(&valid[..cut]).is_err());
        }
        let mut trailing = valid;
        trailing.push(0);
        assert_eq!(
            CudaRpcReq::decode(&trailing),
            Err(VkCodecError::TrailingBytes(1))
        );

        // Oversized kernel param count rejected
        let too_many = CudaRpcReq::LaunchKernel {
            ctx_id: 1,
            func_id: 1,
            grid_dim: [1, 1, 1],
            block_dim: [1, 1, 1],
            shared_mem_bytes: 0,
            stream_id: 0,
            params: CudaKernelParams::Params(vec![vec![]; MAX_KERNEL_PARAMS + 1]),
        };
        assert_eq!(
            too_many.encode(),
            Err(VkCodecError::VecTooLong(MAX_KERNEL_PARAMS + 1))
        );
    }

    #[test]
    fn cuda_kernel_params_and_resp_malformed_rejection() {
        assert_eq!(CudaKernelParams::default(), CudaKernelParams::None);

        // Invalid discriminant in CudaKernelParams
        let mut r = BinReader::new(&[99u8]).unwrap();
        assert_eq!(
            CudaKernelParams::decode_from(&mut r),
            Err(VkCodecError::InvalidDiscriminant {
                kind: "CudaKernelParams",
                value: 99,
            })
        );

        // Decode count > MAX_KERNEL_PARAMS rejected
        let mut buf = vec![2u8];
        buf.extend_from_slice(&((MAX_KERNEL_PARAMS + 1) as u32).to_le_bytes());
        let mut r = BinReader::new(&buf).unwrap();
        assert_eq!(
            CudaKernelParams::decode_from(&mut r),
            Err(VkCodecError::VecTooLong(MAX_KERNEL_PARAMS + 1))
        );

        // Decode count <= MAX_KERNEL_PARAMS but larger than remaining bytes rejected without OOM
        let mut short_params = vec![2u8];
        short_params.extend_from_slice(&100u32.to_le_bytes());
        let mut r = BinReader::new(&short_params).unwrap();
        assert!(matches!(
            CudaKernelParams::decode_from(&mut r),
            Err(VkCodecError::UnexpectedEof { .. })
        ));

        // CudaRpcResp error paths: unsupported version, wrong frame type, truncation, trailing bytes
        assert_eq!(
            CudaRpcResp::decode(&[CUDA_RPC_VERSION + 1, 0x00, 0x00]),
            Err(VkCodecError::UnsupportedVersion(CUDA_RPC_VERSION + 1))
        );
        let req_frame = CudaRpcReq::Init { flags: 0 }.encode_frame(1).unwrap();
        assert_eq!(
            CudaRpcResp::decode_frame(&req_frame),
            Err(VkCodecError::UnexpectedMsgType(MsgType::CudaRpcReq))
        );
        let resp_frame = CudaRpcResp::Ok.encode_frame(1).unwrap();
        assert_eq!(
            CudaRpcReq::decode_frame(&resp_frame),
            Err(VkCodecError::UnexpectedMsgType(MsgType::CudaRpcResp))
        );

        let encoded_resp = CudaRpcResp::Error {
            cu_result: 700,
            message: "illegal memory access".into(),
        }
        .encode()
        .unwrap();
        for cut in 0..encoded_resp.len() {
            assert!(CudaRpcResp::decode(&encoded_resp[..cut]).is_err());
        }
        let mut with_trail = encoded_resp;
        with_trail.push(0xAA);
        assert_eq!(
            CudaRpcResp::decode(&with_trail),
            Err(VkCodecError::TrailingBytes(1))
        );
    }
}
