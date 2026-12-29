//! Compact, bounds-checked, little-endian binary RPC protocol and batched command stream
//! for remote Vulkan (`infinigpu-vk-icd` <-> `infinigpu-host`).
//!
//! Wire framing uses [`Frame`] with [`MsgType::GpuVkBinReq`] (`0x34`) and
//! [`MsgType::GpuVkBinResp`] (`0x35`).
//!
//! Payload layout:
//! - `[0]`      protocol version ([`VK_RPC_VERSION`] = `1`)
//! - `[1..3]`   opcode (`u16` LE)
//! - `[3..]`    opcode-specific little-endian fields
//!
//! All Vulkan enum fields use `i32` (matching `ash::vk::*::as_raw()` / `from_raw()`),
//! 32-bit bitmasks use `u32`, 64-bit bitmasks and `VkDeviceSize` use `u64`,
//! and all non-dispatchable handles (`VkBuffer`, `VkImage`, `VkDeviceMemory`, `VkFence`,
//! `VkSemaphore`, etc.) are host-assigned `u64` IDs (`0` = `VK_NULL_HANDLE`).
//!
//! Every length-prefixed read validates against [`MAX_PAYLOAD_LEN`], [`MAX_VEC_LEN`],
//! [`MAX_STR_LEN`], and the remaining slice length before allocating, so malformed or
//! truncated payloads cannot trigger out-of-memory allocations.

use std::io;
use thiserror::Error;

use crate::{Frame, MsgType, ProtoError, MAX_PAYLOAD_LEN};

/// Binary Vulkan RPC sub-protocol version byte.
pub const VK_RPC_VERSION: u8 = 1;
/// Maximum number of elements allowed in any decoded `Vec<T>`.
pub const MAX_VEC_LEN: usize = 1 << 20; // 1,048,576
/// Maximum byte length allowed for any decoded UTF-8 string.
pub const MAX_STR_LEN: usize = 64 * 1024; // 64 KiB
/// Cap on upfront `Vec::with_capacity` during decode to prevent allocation spikes on bad inputs.
const MAX_PREALLOC_ELEMS: usize = 4096;
/// Standard SPIR-V magic number (little-endian word `0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Errors returned while encoding or decoding binary Vulkan RPC payloads.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum VkCodecError {
    #[error("unexpected end of buffer (needed {needed} bytes, {remaining} remaining)")]
    UnexpectedEof { needed: usize, remaining: usize },
    #[error("payload exceeds maximum size: {0} bytes (max {MAX_PAYLOAD_LEN})")]
    PayloadTooLarge(usize),
    #[error("unsupported vk_rpc version: {0} (expected {VK_RPC_VERSION})")]
    UnsupportedVersion(u8),
    #[error("unknown vk_rpc opcode: 0x{0:04x}")]
    UnknownOpcode(u16),
    #[error("unknown discriminant {value} for {kind}")]
    InvalidDiscriminant { kind: &'static str, value: u32 },
    #[error("invalid bool byte: {0}")]
    InvalidBool(u8),
    #[error("invalid UTF-8 string")]
    InvalidUtf8,
    #[error("string too long: {0} bytes (max {MAX_STR_LEN})")]
    StringTooLong(usize),
    #[error("vector length exceeds limit: {0} (max {MAX_VEC_LEN})")]
    VecTooLong(usize),
    #[error("invalid SPIR-V bytecode length: {0} (must be non-empty and a multiple of 4)")]
    InvalidSpirvLength(usize),
    #[error("trailing bytes in payload: {0} unread bytes")]
    TrailingBytes(usize),
    #[error("unexpected frame message type: {0:?}")]
    UnexpectedMsgType(MsgType),
}

impl From<VkCodecError> for ProtoError {
    fn from(err: VkCodecError) -> Self {
        match err {
            VkCodecError::PayloadTooLarge(n) => ProtoError::PayloadTooLarge(n),
            VkCodecError::UnexpectedEof { .. } => {
                ProtoError::Io(io::Error::new(io::ErrorKind::UnexpectedEof, err))
            }
            other => ProtoError::Io(io::Error::new(io::ErrorKind::InvalidData, other)),
        }
    }
}

pub type VkResult<T> = Result<T, VkCodecError>;

// ---------------------------------------------------------------------------
// Compact bounds-checked LE reader / writer
// ---------------------------------------------------------------------------

/// Little-endian binary writer guarded by [`MAX_PAYLOAD_LEN`].
#[derive(Debug, Default)]
pub struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap.min(MAX_PAYLOAD_LEN)),
        }
    }

    pub fn into_inner(self) -> Vec<u8> {
        self.buf
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    fn check_grow(&self, extra: usize) -> VkResult<()> {
        let new_len = self
            .buf
            .len()
            .checked_add(extra)
            .ok_or(VkCodecError::PayloadTooLarge(usize::MAX))?;
        if new_len > MAX_PAYLOAD_LEN {
            return Err(VkCodecError::PayloadTooLarge(new_len));
        }
        Ok(())
    }

    #[inline]
    pub fn write_raw(&mut self, bytes: &[u8]) -> VkResult<()> {
        self.check_grow(bytes.len())?;
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) -> VkResult<()> {
        self.check_grow(1)?;
        self.buf.push(v);
        Ok(())
    }

    #[inline]
    pub fn write_u16(&mut self, v: u16) -> VkResult<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) -> VkResult<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) -> VkResult<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_i32(&mut self, v: i32) -> VkResult<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_i64(&mut self, v: i64) -> VkResult<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_f32(&mut self, v: f32) -> VkResult<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_bool(&mut self, v: bool) -> VkResult<()> {
        self.write_u8(u8::from(v))
    }

    /// Writes a `u32` length prefix followed by the raw byte slice (`memcpy`, zero JSON inflation).
    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) -> VkResult<()> {
        if bytes.len() > MAX_PAYLOAD_LEN {
            return Err(VkCodecError::PayloadTooLarge(bytes.len()));
        }
        self.check_grow(4 + bytes.len())?;
        self.buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    #[inline]
    pub fn write_str(&mut self, s: &str) -> VkResult<()> {
        if s.len() > MAX_STR_LEN {
            return Err(VkCodecError::StringTooLong(s.len()));
        }
        self.write_bytes(s.as_bytes())
    }

    #[inline]
    pub fn write_vec<T: BinCodec>(&mut self, items: &[T]) -> VkResult<()> {
        if items.len() > MAX_VEC_LEN {
            return Err(VkCodecError::VecTooLong(items.len()));
        }
        self.write_u32(items.len() as u32)?;
        for item in items {
            item.encode_to(self)?;
        }
        Ok(())
    }

    #[inline]
    pub fn write_opt<T: BinCodec>(&mut self, item: &Option<T>) -> VkResult<()> {
        match item {
            None => self.write_u8(0),
            Some(v) => {
                self.write_u8(1)?;
                v.encode_to(self)
            }
        }
    }
}

/// Little-endian binary reader with strict bounds and allocation checks.
#[derive(Debug)]
pub struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    pub fn new(data: &'a [u8]) -> VkResult<Self> {
        if data.len() > MAX_PAYLOAD_LEN {
            return Err(VkCodecError::PayloadTooLarge(data.len()));
        }
        Ok(Self { data, pos: 0 })
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    #[inline]
    pub fn finish(&self) -> VkResult<()> {
        let rem = self.remaining();
        if rem != 0 {
            return Err(VkCodecError::TrailingBytes(rem));
        }
        Ok(())
    }

    #[inline]
    pub fn read_raw(&mut self, len: usize) -> VkResult<&'a [u8]> {
        let rem = self.remaining();
        if len > rem {
            return Err(VkCodecError::UnexpectedEof {
                needed: len,
                remaining: rem,
            });
        }
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    #[inline]
    pub fn read_array<const N: usize>(&mut self) -> VkResult<[u8; N]> {
        let slice = self.read_raw(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    #[inline]
    pub fn read_u8(&mut self) -> VkResult<u8> {
        Ok(self.read_raw(1)?[0])
    }

    #[inline]
    pub fn read_u16(&mut self) -> VkResult<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    #[inline]
    pub fn read_u32(&mut self) -> VkResult<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    pub fn read_u64(&mut self) -> VkResult<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    #[inline]
    pub fn read_i32(&mut self) -> VkResult<i32> {
        Ok(i32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    pub fn read_i64(&mut self) -> VkResult<i64> {
        Ok(i64::from_le_bytes(self.read_array::<8>()?))
    }

    #[inline]
    pub fn read_f32(&mut self) -> VkResult<f32> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    pub fn read_bool(&mut self) -> VkResult<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(VkCodecError::InvalidBool(other)),
        }
    }

    /// Reads a `u32` length-prefixed raw byte slice into a `Vec<u8>`.
    #[inline]
    pub fn read_bytes(&mut self) -> VkResult<Vec<u8>> {
        let len = self.read_u32()? as usize;
        if len > MAX_PAYLOAD_LEN {
            return Err(VkCodecError::PayloadTooLarge(len));
        }
        Ok(self.read_raw(len)?.to_vec())
    }

    #[inline]
    pub fn read_str(&mut self) -> VkResult<String> {
        let len = self.read_u32()? as usize;
        if len > MAX_STR_LEN {
            return Err(VkCodecError::StringTooLong(len));
        }
        let slice = self.read_raw(len)?;
        let s = std::str::from_utf8(slice).map_err(|_| VkCodecError::InvalidUtf8)?;
        Ok(s.to_owned())
    }

    #[inline]
    pub fn read_vec<T: BinCodec>(&mut self) -> VkResult<Vec<T>> {
        let count = self.read_u32()? as usize;
        if count > MAX_VEC_LEN {
            return Err(VkCodecError::VecTooLong(count));
        }
        // Every encoded BinCodec value consumes at least 1 byte on the wire.
        let rem = self.remaining();
        if count > rem {
            return Err(VkCodecError::UnexpectedEof {
                needed: count,
                remaining: rem,
            });
        }
        let mut out = Vec::with_capacity(count.min(MAX_PREALLOC_ELEMS));
        for _ in 0..count {
            out.push(T::decode_from(self)?);
        }
        Ok(out)
    }

    #[inline]
    pub fn read_opt<T: BinCodec>(&mut self) -> VkResult<Option<T>> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(T::decode_from(self)?)),
            other => Err(VkCodecError::InvalidBool(other)),
        }
    }
}

/// Trait implemented by all compact binary Vulkan RPC types.
pub trait BinCodec: Sized {
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()>;
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self>;
}

impl BinCodec for u8 {
    #[inline]
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_u8(*self)
    }
    #[inline]
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        r.read_u8()
    }
}

impl BinCodec for u16 {
    #[inline]
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_u16(*self)
    }
    #[inline]
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        r.read_u16()
    }
}

impl BinCodec for u32 {
    #[inline]
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_u32(*self)
    }
    #[inline]
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        r.read_u32()
    }
}

impl BinCodec for u64 {
    #[inline]
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_u64(*self)
    }
    #[inline]
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        r.read_u64()
    }
}

impl BinCodec for i32 {
    #[inline]
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_i32(*self)
    }
    #[inline]
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        r.read_i32()
    }
}

impl BinCodec for i64 {
    #[inline]
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_i64(*self)
    }
    #[inline]
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        r.read_i64()
    }
}

impl BinCodec for f32 {
    #[inline]
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_f32(*self)
    }
    #[inline]
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        r.read_f32()
    }
}

impl BinCodec for bool {
    #[inline]
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_bool(*self)
    }
    #[inline]
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        r.read_bool()
    }
}

impl BinCodec for String {
    #[inline]
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_str(self)
    }
    #[inline]
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        r.read_str()
    }
}

impl<T: BinCodec> BinCodec for Vec<T> {
    #[inline]
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_vec(self)
    }
    #[inline]
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        r.read_vec()
    }
}

impl<T: BinCodec> BinCodec for Option<T> {
    #[inline]
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_opt(self)
    }
    #[inline]
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        r.read_opt()
    }
}

impl<T: BinCodec + Copy + Default, const N: usize> BinCodec for [T; N] {
    #[inline]
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        for item in self {
            item.encode_to(w)?;
        }
        Ok(())
    }
    #[inline]
    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        let mut out = [T::default(); N];
        for slot in &mut out {
            *slot = T::decode_from(r)?;
        }
        Ok(out)
    }
}

/// Declares a public struct and implements [`BinCodec`] for its fields in declaration order.
macro_rules! bin_struct {
    (
        $(#[$meta:meta])*
        pub struct $name:ident {
            $(
                $(#[$fmeta:meta])*
                pub $field:ident : $ty:ty
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub struct $name {
            $(
                $(#[$fmeta])*
                pub $field: $ty,
            )*
        }

        impl BinCodec for $name {
            fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
                $(self.$field.encode_to(w)?;)*
                Ok(())
            }

            fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
                Ok(Self {
                    $($field: <$ty as BinCodec>::decode_from(r)?,)*
                })
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Common Vulkan POD types
// ---------------------------------------------------------------------------

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkOffset2D {
        pub x: i32,
        pub y: i32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkOffset3D {
        pub x: i32,
        pub y: i32,
        pub z: i32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkExtent2D {
        pub width: u32,
        pub height: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkExtent3D {
        pub width: u32,
        pub height: u32,
        pub depth: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkRect2D {
        pub offset: VkOffset2D,
        pub extent: VkExtent2D,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct VkViewport {
        pub x: f32,
        pub y: f32,
        pub width: f32,
        pub height: f32,
        pub min_depth: f32,
        pub max_depth: f32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkComponentMapping {
        pub r: i32,
        pub g: i32,
        pub b: i32,
        pub a: i32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkImageSubresourceRange {
        pub aspect_mask: u32,
        pub base_mip_level: u32,
        pub level_count: u32,
        pub base_array_layer: u32,
        pub layer_count: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkImageSubresourceLayers {
        pub aspect_mask: u32,
        pub mip_level: u32,
        pub base_array_layer: u32,
        pub layer_count: u32,
    }
}

bin_struct! {
    /// Bit-exact 16-byte representation of `VkClearColorValue` (`float32` / `int32` / `uint32`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkClearColorValue {
        pub raw: [u32; 4],
    }
}

impl VkClearColorValue {
    pub fn from_f32(rgba: [f32; 4]) -> Self {
        Self {
            raw: [
                rgba[0].to_bits(),
                rgba[1].to_bits(),
                rgba[2].to_bits(),
                rgba[3].to_bits(),
            ],
        }
    }

    pub fn as_f32(self) -> [f32; 4] {
        [
            f32::from_bits(self.raw[0]),
            f32::from_bits(self.raw[1]),
            f32::from_bits(self.raw[2]),
            f32::from_bits(self.raw[3]),
        ]
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct VkClearDepthStencilValue {
        pub depth: f32,
        pub stencil: u32,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VkClearValue {
    Color(VkClearColorValue),
    DepthStencil(VkClearDepthStencilValue),
}

impl BinCodec for VkClearValue {
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        match self {
            Self::Color(c) => {
                w.write_u8(0)?;
                c.encode_to(w)
            }
            Self::DepthStencil(ds) => {
                w.write_u8(1)?;
                ds.encode_to(w)
            }
        }
    }

    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        match r.read_u8()? {
            0 => Ok(Self::Color(VkClearColorValue::decode_from(r)?)),
            1 => Ok(Self::DepthStencil(VkClearDepthStencilValue::decode_from(r)?)),
            other => Err(VkCodecError::InvalidDiscriminant {
                kind: "VkClearValue",
                value: u32::from(other),
            }),
        }
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkMemoryRequirements {
        pub size: u64,
        pub alignment: u64,
        pub memory_type_bits: u32,
    }
}

// ---------------------------------------------------------------------------
// Physical device queries (field names match `ash::vk` 0.38)
// ---------------------------------------------------------------------------

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct VkPhysicalDeviceLimits {
        pub max_image_dimension1_d: u32,
        pub max_image_dimension2_d: u32,
        pub max_image_dimension3_d: u32,
        pub max_image_dimension_cube: u32,
        pub max_image_array_layers: u32,
        pub max_texel_buffer_elements: u32,
        pub max_uniform_buffer_range: u32,
        pub max_storage_buffer_range: u32,
        pub max_push_constants_size: u32,
        pub max_memory_allocation_count: u32,
        pub max_sampler_allocation_count: u32,
        pub buffer_image_granularity: u64,
        pub sparse_address_space_size: u64,
        pub max_bound_descriptor_sets: u32,
        pub max_per_stage_descriptor_samplers: u32,
        pub max_per_stage_descriptor_uniform_buffers: u32,
        pub max_per_stage_descriptor_storage_buffers: u32,
        pub max_per_stage_descriptor_sampled_images: u32,
        pub max_per_stage_descriptor_storage_images: u32,
        pub max_per_stage_descriptor_input_attachments: u32,
        pub max_per_stage_resources: u32,
        pub max_descriptor_set_samplers: u32,
        pub max_descriptor_set_uniform_buffers: u32,
        pub max_descriptor_set_uniform_buffers_dynamic: u32,
        pub max_descriptor_set_storage_buffers: u32,
        pub max_descriptor_set_storage_buffers_dynamic: u32,
        pub max_descriptor_set_sampled_images: u32,
        pub max_descriptor_set_storage_images: u32,
        pub max_descriptor_set_input_attachments: u32,
        pub max_vertex_input_attributes: u32,
        pub max_vertex_input_bindings: u32,
        pub max_vertex_input_attribute_offset: u32,
        pub max_vertex_input_binding_stride: u32,
        pub max_vertex_output_components: u32,
        pub max_tessellation_generation_level: u32,
        pub max_tessellation_patch_size: u32,
        pub max_tessellation_control_per_vertex_input_components: u32,
        pub max_tessellation_control_per_vertex_output_components: u32,
        pub max_tessellation_control_per_patch_output_components: u32,
        pub max_tessellation_control_total_output_components: u32,
        pub max_tessellation_evaluation_input_components: u32,
        pub max_tessellation_evaluation_output_components: u32,
        pub max_geometry_shader_invocations: u32,
        pub max_geometry_input_components: u32,
        pub max_geometry_output_components: u32,
        pub max_geometry_output_vertices: u32,
        pub max_geometry_total_output_components: u32,
        pub max_fragment_input_components: u32,
        pub max_fragment_output_attachments: u32,
        pub max_fragment_dual_src_attachments: u32,
        pub max_fragment_combined_output_resources: u32,
        pub max_compute_shared_memory_size: u32,
        pub max_compute_work_group_count: [u32; 3],
        pub max_compute_work_group_invocations: u32,
        pub max_compute_work_group_size: [u32; 3],
        pub sub_pixel_precision_bits: u32,
        pub sub_texel_precision_bits: u32,
        pub mipmap_precision_bits: u32,
        pub max_draw_indexed_index_value: u32,
        pub max_draw_indirect_count: u32,
        pub max_sampler_lod_bias: f32,
        pub max_sampler_anisotropy: f32,
        pub max_viewports: u32,
        pub max_viewport_dimensions: [u32; 2],
        pub viewport_bounds_range: [f32; 2],
        pub viewport_sub_pixel_bits: u32,
        pub min_memory_map_alignment: u64,
        pub min_texel_buffer_offset_alignment: u64,
        pub min_uniform_buffer_offset_alignment: u64,
        pub min_storage_buffer_offset_alignment: u64,
        pub min_texel_offset: i32,
        pub max_texel_offset: u32,
        pub min_texel_gather_offset: i32,
        pub max_texel_gather_offset: u32,
        pub min_interpolation_offset: f32,
        pub max_interpolation_offset: f32,
        pub sub_pixel_interpolation_offset_bits: u32,
        pub max_framebuffer_width: u32,
        pub max_framebuffer_height: u32,
        pub max_framebuffer_layers: u32,
        pub framebuffer_color_sample_counts: u32,
        pub framebuffer_depth_sample_counts: u32,
        pub framebuffer_stencil_sample_counts: u32,
        pub framebuffer_no_attachments_sample_counts: u32,
        pub max_color_attachments: u32,
        pub sampled_image_color_sample_counts: u32,
        pub sampled_image_integer_sample_counts: u32,
        pub sampled_image_depth_sample_counts: u32,
        pub sampled_image_stencil_sample_counts: u32,
        pub storage_image_sample_counts: u32,
        pub max_sample_mask_words: u32,
        pub timestamp_compute_and_graphics: bool,
        pub timestamp_period: f32,
        pub max_clip_distances: u32,
        pub max_cull_distances: u32,
        pub max_combined_clip_and_cull_distances: u32,
        pub discrete_queue_priorities: u32,
        pub point_size_range: [f32; 2],
        pub line_width_range: [f32; 2],
        pub point_size_granularity: f32,
        pub line_width_granularity: f32,
        pub strict_lines: bool,
        pub standard_sample_locations: bool,
        pub optimal_buffer_copy_offset_alignment: u64,
        pub optimal_buffer_copy_row_pitch_alignment: u64,
        pub non_coherent_atom_size: u64,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkPhysicalDeviceSparseProperties {
        pub residency_standard2_d_block_shape: bool,
        pub residency_standard2_d_multisample_block_shape: bool,
        pub residency_standard3_d_block_shape: bool,
        pub residency_aligned_mip_size: bool,
        pub residency_non_resident_strict: bool,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct VkPhysicalDeviceProperties {
        pub api_version: u32,
        pub driver_version: u32,
        pub vendor_id: u32,
        pub device_id: u32,
        pub device_type: i32,
        pub device_name: String,
        pub pipeline_cache_uuid: [u8; 16],
        pub limits: VkPhysicalDeviceLimits,
        pub sparse_properties: VkPhysicalDeviceSparseProperties,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkPhysicalDeviceFeatures {
        pub robust_buffer_access: bool,
        pub full_draw_index_uint32: bool,
        pub image_cube_array: bool,
        pub independent_blend: bool,
        pub geometry_shader: bool,
        pub tessellation_shader: bool,
        pub sample_rate_shading: bool,
        pub dual_src_blend: bool,
        pub logic_op: bool,
        pub multi_draw_indirect: bool,
        pub draw_indirect_first_instance: bool,
        pub depth_clamp: bool,
        pub depth_bias_clamp: bool,
        pub fill_mode_non_solid: bool,
        pub depth_bounds: bool,
        pub wide_lines: bool,
        pub large_points: bool,
        pub alpha_to_one: bool,
        pub multi_viewport: bool,
        pub sampler_anisotropy: bool,
        pub texture_compression_etc2: bool,
        pub texture_compression_astc_ldr: bool,
        pub texture_compression_bc: bool,
        pub occlusion_query_precise: bool,
        pub pipeline_statistics_query: bool,
        pub vertex_pipeline_stores_and_atomics: bool,
        pub fragment_stores_and_atomics: bool,
        pub shader_tessellation_and_geometry_point_size: bool,
        pub shader_image_gather_extended: bool,
        pub shader_storage_image_extended_formats: bool,
        pub shader_storage_image_multisample: bool,
        pub shader_storage_image_read_without_format: bool,
        pub shader_storage_image_write_without_format: bool,
        pub shader_uniform_buffer_array_dynamic_indexing: bool,
        pub shader_sampled_image_array_dynamic_indexing: bool,
        pub shader_storage_buffer_array_dynamic_indexing: bool,
        pub shader_storage_image_array_dynamic_indexing: bool,
        pub shader_clip_distance: bool,
        pub shader_cull_distance: bool,
        pub shader_float64: bool,
        pub shader_int64: bool,
        pub shader_int16: bool,
        pub shader_resource_residency: bool,
        pub shader_resource_min_lod: bool,
        pub sparse_binding: bool,
        pub sparse_residency_buffer: bool,
        pub sparse_residency_image2_d: bool,
        pub sparse_residency_image3_d: bool,
        pub sparse_residency2_samples: bool,
        pub sparse_residency4_samples: bool,
        pub sparse_residency8_samples: bool,
        pub sparse_residency16_samples: bool,
        pub sparse_residency_aliased: bool,
        pub variable_multisample_rate: bool,
        pub inherited_queries: bool,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkPhysicalDeviceVulkan11Features {
        pub storage_buffer16_bit_access: bool,
        pub uniform_and_storage_buffer16_bit_access: bool,
        pub storage_push_constant16: bool,
        pub storage_input_output16: bool,
        pub multiview: bool,
        pub multiview_geometry_shader: bool,
        pub multiview_tessellation_shader: bool,
        pub variable_pointers_storage_buffer: bool,
        pub variable_pointers: bool,
        pub protected_memory: bool,
        pub sampler_ycbcr_conversion: bool,
        pub shader_draw_parameters: bool,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkPhysicalDeviceVulkan12Features {
        pub sampler_mirror_clamp_to_edge: bool,
        pub draw_indirect_count: bool,
        pub storage_buffer8_bit_access: bool,
        pub uniform_and_storage_buffer8_bit_access: bool,
        pub storage_push_constant8: bool,
        pub shader_buffer_int64_atomics: bool,
        pub shader_shared_int64_atomics: bool,
        pub shader_float16: bool,
        pub shader_int8: bool,
        pub descriptor_indexing: bool,
        pub shader_input_attachment_array_dynamic_indexing: bool,
        pub shader_uniform_texel_buffer_array_dynamic_indexing: bool,
        pub shader_storage_texel_buffer_array_dynamic_indexing: bool,
        pub shader_uniform_buffer_array_non_uniform_indexing: bool,
        pub shader_sampled_image_array_non_uniform_indexing: bool,
        pub shader_storage_buffer_array_non_uniform_indexing: bool,
        pub shader_storage_image_array_non_uniform_indexing: bool,
        pub shader_input_attachment_array_non_uniform_indexing: bool,
        pub shader_uniform_texel_buffer_array_non_uniform_indexing: bool,
        pub shader_storage_texel_buffer_array_non_uniform_indexing: bool,
        pub descriptor_binding_uniform_buffer_update_after_bind: bool,
        pub descriptor_binding_sampled_image_update_after_bind: bool,
        pub descriptor_binding_storage_image_update_after_bind: bool,
        pub descriptor_binding_storage_buffer_update_after_bind: bool,
        pub descriptor_binding_uniform_texel_buffer_update_after_bind: bool,
        pub descriptor_binding_storage_texel_buffer_update_after_bind: bool,
        pub descriptor_binding_update_unused_while_pending: bool,
        pub descriptor_binding_partially_bound: bool,
        pub descriptor_binding_variable_descriptor_count: bool,
        pub runtime_descriptor_array: bool,
        pub sampler_filter_minmax: bool,
        pub scalar_block_layout: bool,
        pub imageless_framebuffer: bool,
        pub uniform_buffer_standard_layout: bool,
        pub shader_subgroup_extended_types: bool,
        pub separate_depth_stencil_layouts: bool,
        pub host_query_reset: bool,
        pub timeline_semaphore: bool,
        pub buffer_device_address: bool,
        pub buffer_device_address_capture_replay: bool,
        pub buffer_device_address_multi_device: bool,
        pub vulkan_memory_model: bool,
        pub vulkan_memory_model_device_scope: bool,
        pub vulkan_memory_model_availability_visibility_chains: bool,
        pub shader_output_viewport_index: bool,
        pub shader_output_layer: bool,
        pub subgroup_broadcast_dynamic_id: bool,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkPhysicalDeviceVulkan13Features {
        pub robust_image_access: bool,
        pub inline_uniform_block: bool,
        pub descriptor_binding_inline_uniform_block_update_after_bind: bool,
        pub pipeline_creation_cache_control: bool,
        pub private_data: bool,
        pub shader_demote_to_helper_invocation: bool,
        pub shader_terminate_invocation: bool,
        pub subgroup_size_control: bool,
        pub compute_full_subgroups: bool,
        pub synchronization2: bool,
        pub texture_compression_astc_hdr: bool,
        pub shader_zero_initialize_workgroup_memory: bool,
        pub dynamic_rendering: bool,
        pub shader_integer_dot_product: bool,
        pub maintenance4: bool,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkQueueFamilyProperties {
        pub queue_flags: u32,
        pub queue_count: u32,
        pub timestamp_valid_bits: u32,
        pub min_image_transfer_granularity: VkExtent3D,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkMemoryType {
        pub property_flags: u32,
        pub heap_index: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkMemoryHeap {
        pub size: u64,
        pub flags: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    pub struct VkPhysicalDeviceMemoryProperties {
        pub memory_types: Vec<VkMemoryType>,
        pub memory_heaps: Vec<VkMemoryHeap>,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkFormatProperties {
        pub linear_tiling_features: u32,
        pub optimal_tiling_features: u32,
        pub buffer_features: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkFormatPropertiesEntry {
        pub format: i32,
        pub properties: VkFormatProperties,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    pub struct VkExtensionProperties {
        pub extension_name: String,
        pub spec_version: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct VkPhysicalDeviceDriverProperties {
        pub driver_id: i32,
        pub driver_name: String,
        pub driver_info: String,
        pub conformance_version: [u8; 4],
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkPhysicalDeviceSubgroupProperties {
        pub subgroup_size: u32,
        pub supported_stages: u32,
        pub supported_operations: u32,
        pub quad_operations_in_all_stages: bool,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct VkPhysicalDeviceInfo {
        pub properties: VkPhysicalDeviceProperties,
        pub features: VkPhysicalDeviceFeatures,
        pub features11: VkPhysicalDeviceVulkan11Features,
        pub features12: VkPhysicalDeviceVulkan12Features,
        pub features13: VkPhysicalDeviceVulkan13Features,
        pub queue_families: Vec<VkQueueFamilyProperties>,
        pub memory_properties: VkPhysicalDeviceMemoryProperties,
        pub format_properties: Vec<VkFormatPropertiesEntry>,
        pub supported_extensions: Vec<VkExtensionProperties>,
        pub driver_properties: VkPhysicalDeviceDriverProperties,
        pub subgroup_properties: VkPhysicalDeviceSubgroupProperties,
    }
}

// ---------------------------------------------------------------------------
// Descriptors, shaders & pipelines
// ---------------------------------------------------------------------------

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    pub struct VkDescriptorSetLayoutBinding {
        pub binding: u32,
        pub descriptor_type: i32,
        pub descriptor_count: u32,
        pub stage_flags: u32,
        pub immutable_samplers: Vec<u64>,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkDescriptorPoolSize {
        pub descriptor_type: i32,
        pub descriptor_count: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkDescriptorImageInfo {
        pub sampler_id: u64,
        pub image_view_id: u64,
        pub image_layout: i32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkDescriptorBufferInfo {
        pub buffer_id: u64,
        pub offset: u64,
        pub range: u64,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    pub struct VkWriteDescriptorSet {
        pub dst_set: u64,
        pub dst_binding: u32,
        pub dst_array_element: u32,
        pub descriptor_type: i32,
        pub image_info: Vec<VkDescriptorImageInfo>,
        pub buffer_info: Vec<VkDescriptorBufferInfo>,
        pub texel_buffer_views: Vec<u64>,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkCopyDescriptorSet {
        pub src_set: u64,
        pub src_binding: u32,
        pub src_array_element: u32,
        pub dst_set: u64,
        pub dst_binding: u32,
        pub dst_array_element: u32,
        pub descriptor_count: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkPushConstantRange {
        pub stage_flags: u32,
        pub offset: u32,
        pub size: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkSpecializationMapEntry {
        pub constant_id: u32,
        pub offset: u32,
        pub size: u64,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VkSpecializationInfo {
    pub map_entries: Vec<VkSpecializationMapEntry>,
    pub data: Vec<u8>,
}

impl BinCodec for VkSpecializationInfo {
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_vec(&self.map_entries)?;
        w.write_bytes(&self.data)
    }

    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        Ok(Self {
            map_entries: r.read_vec()?,
            data: r.read_bytes()?,
        })
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    pub struct VkPipelineShaderStageCreateInfo {
        pub flags: u32,
        pub stage: u32,
        pub module_id: u64,
        pub entry_point: String,
        pub specialization_info: Option<VkSpecializationInfo>,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    pub struct VkComputePipelineCreateInfo {
        pub flags: u32,
        pub stage: VkPipelineShaderStageCreateInfo,
        pub layout_id: u64,
        pub base_pipeline_id: u64,
        pub base_pipeline_index: i32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkVertexInputBindingDescription {
        pub binding: u32,
        pub stride: u32,
        pub input_rate: i32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkVertexInputAttributeDescription {
        pub location: u32,
        pub binding: u32,
        pub format: i32,
        pub offset: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    pub struct VkPipelineVertexInputState {
        pub bindings: Vec<VkVertexInputBindingDescription>,
        pub attributes: Vec<VkVertexInputAttributeDescription>,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkPipelineInputAssemblyState {
        pub topology: i32,
        pub primitive_restart_enable: bool,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct VkPipelineViewportState {
        pub viewports: Vec<VkViewport>,
        pub viewport_count: u32,
        pub scissors: Vec<VkRect2D>,
        pub scissor_count: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct VkPipelineRasterizationState {
        pub depth_clamp_enable: bool,
        pub rasterizer_discard_enable: bool,
        pub polygon_mode: i32,
        pub cull_mode: u32,
        pub front_face: i32,
        pub depth_bias_enable: bool,
        pub depth_bias_constant_factor: f32,
        pub depth_bias_clamp: f32,
        pub depth_bias_slope_factor: f32,
        pub line_width: f32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct VkPipelineMultisampleState {
        pub rasterization_samples: u32,
        pub sample_shading_enable: bool,
        pub min_sample_shading: f32,
        pub sample_mask: Vec<u32>,
        pub alpha_to_coverage_enable: bool,
        pub alpha_to_one_enable: bool,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkStencilOpState {
        pub fail_op: i32,
        pub pass_op: i32,
        pub depth_fail_op: i32,
        pub compare_op: i32,
        pub compare_mask: u32,
        pub write_mask: u32,
        pub reference: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct VkPipelineDepthStencilState {
        pub depth_test_enable: bool,
        pub depth_write_enable: bool,
        pub depth_compare_op: i32,
        pub depth_bounds_test_enable: bool,
        pub stencil_test_enable: bool,
        pub front: VkStencilOpState,
        pub back: VkStencilOpState,
        pub min_depth_bounds: f32,
        pub max_depth_bounds: f32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkPipelineColorBlendAttachmentState {
        pub blend_enable: bool,
        pub src_color_blend_factor: i32,
        pub dst_color_blend_factor: i32,
        pub color_blend_op: i32,
        pub src_alpha_blend_factor: i32,
        pub dst_alpha_blend_factor: i32,
        pub alpha_blend_op: i32,
        pub color_write_mask: u32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct VkPipelineColorBlendState {
        pub logic_op_enable: bool,
        pub logic_op: i32,
        pub attachments: Vec<VkPipelineColorBlendAttachmentState>,
        pub blend_constants: [f32; 4],
    }
}

bin_struct! {
    /// Optional `VkPipelineRenderingCreateInfo` for `VK_KHR_dynamic_rendering` / Vulkan 1.3.
    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    pub struct VkPipelineRenderingCreateInfo {
        pub view_mask: u32,
        pub color_attachment_formats: Vec<i32>,
        pub depth_attachment_format: i32,
        pub stencil_attachment_format: i32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct VkGraphicsPipelineCreateInfo {
        pub flags: u32,
        pub stages: Vec<VkPipelineShaderStageCreateInfo>,
        pub vertex_input: VkPipelineVertexInputState,
        pub input_assembly: VkPipelineInputAssemblyState,
        pub tessellation_patch_control_points: Option<u32>,
        pub viewport_state: Option<VkPipelineViewportState>,
        pub rasterization: VkPipelineRasterizationState,
        pub multisample: Option<VkPipelineMultisampleState>,
        pub depth_stencil: Option<VkPipelineDepthStencilState>,
        pub color_blend: Option<VkPipelineColorBlendState>,
        pub dynamic_states: Vec<i32>,
        pub layout_id: u64,
        pub render_pass_id: u64,
        pub subpass: u32,
        pub base_pipeline_id: u64,
        pub base_pipeline_index: i32,
        pub rendering_info: Option<VkPipelineRenderingCreateInfo>,
    }
}

// ---------------------------------------------------------------------------
// RenderPass
// ---------------------------------------------------------------------------

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkAttachmentDescription {
        pub flags: u32,
        pub format: i32,
        pub samples: u32,
        pub load_op: i32,
        pub store_op: i32,
        pub stencil_load_op: i32,
        pub stencil_store_op: i32,
        pub initial_layout: i32,
        pub final_layout: i32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkAttachmentReference {
        pub attachment: u32,
        pub layout: i32,
    }
}

bin_struct! {
    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    pub struct VkSubpassDescription {
        pub flags: u32,
        pub pipeline_bind_point: i32,
        pub input_attachments: Vec<VkAttachmentReference>,
        pub color_attachments: Vec<VkAttachmentReference>,
        pub resolve_attachments: Vec<VkAttachmentReference>,
        pub depth_stencil_attachment: Option<VkAttachmentReference>,
        pub preserve_attachments: Vec<u32>,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkSubpassDependency {
        pub src_subpass: u32,
        pub dst_subpass: u32,
        pub src_stage_mask: u32,
        pub dst_stage_mask: u32,
        pub src_access_mask: u32,
        pub dst_access_mask: u32,
        pub dependency_flags: u32,
    }
}

// ---------------------------------------------------------------------------
// Command stream helper structs & `VkCmd`
// ---------------------------------------------------------------------------

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkSemaphoreSubmit {
        pub semaphore_id: u64,
        /// Timeline counter value (`0` for binary semaphores).
        pub value: u64,
        /// `VkPipelineStageFlags2` (or widened `VkPipelineStageFlags`).
        pub stage_mask: u64,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkBufferCopy {
        pub src_offset: u64,
        pub dst_offset: u64,
        pub size: u64,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkBufferImageCopy {
        pub buffer_offset: u64,
        pub buffer_row_length: u32,
        pub buffer_image_height: u32,
        pub image_subresource: VkImageSubresourceLayers,
        pub image_offset: VkOffset3D,
        pub image_extent: VkExtent3D,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkImageCopy {
        pub src_subresource: VkImageSubresourceLayers,
        pub src_offset: VkOffset3D,
        pub dst_subresource: VkImageSubresourceLayers,
        pub dst_offset: VkOffset3D,
        pub extent: VkExtent3D,
    }
}

bin_struct! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkImageBlit {
        pub src_subresource: VkImageSubresourceLayers,
        pub src_offsets: [VkOffset3D; 2],
        pub dst_subresource: VkImageSubresourceLayers,
        pub dst_offsets: [VkOffset3D; 2],
    }
}

bin_struct! {
    /// Covers both `VkMemoryBarrier` and `VkMemoryBarrier2` (via 64-bit masks).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkMemoryBarrier {
        pub src_stage_mask: u64,
        pub src_access_mask: u64,
        pub dst_stage_mask: u64,
        pub dst_access_mask: u64,
    }
}

bin_struct! {
    /// Covers both `VkBufferMemoryBarrier` and `VkBufferMemoryBarrier2`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkBufferMemoryBarrier {
        pub src_stage_mask: u64,
        pub src_access_mask: u64,
        pub dst_stage_mask: u64,
        pub dst_access_mask: u64,
        pub src_queue_family_index: u32,
        pub dst_queue_family_index: u32,
        pub buffer_id: u64,
        pub offset: u64,
        pub size: u64,
    }
}

bin_struct! {
    /// Covers both `VkImageMemoryBarrier` and `VkImageMemoryBarrier2`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VkImageMemoryBarrier {
        pub src_stage_mask: u64,
        pub src_access_mask: u64,
        pub dst_stage_mask: u64,
        pub dst_access_mask: u64,
        pub old_layout: i32,
        pub new_layout: i32,
        pub src_queue_family_index: u32,
        pub dst_queue_family_index: u32,
        pub image_id: u64,
        pub subresource_range: VkImageSubresourceRange,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VkRenderingAttachmentInfo {
    pub image_view_id: u64,
    pub image_layout: i32,
    pub resolve_mode: u32,
    pub resolve_image_view_id: u64,
    pub resolve_image_layout: i32,
    pub load_op: i32,
    pub store_op: i32,
    pub clear_value: VkClearValue,
}

impl BinCodec for VkRenderingAttachmentInfo {
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        self.image_view_id.encode_to(w)?;
        self.image_layout.encode_to(w)?;
        self.resolve_mode.encode_to(w)?;
        self.resolve_image_view_id.encode_to(w)?;
        self.resolve_image_layout.encode_to(w)?;
        self.load_op.encode_to(w)?;
        self.store_op.encode_to(w)?;
        self.clear_value.encode_to(w)
    }

    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        Ok(Self {
            image_view_id: r.read_u64()?,
            image_layout: r.read_i32()?,
            resolve_mode: r.read_u32()?,
            resolve_image_view_id: r.read_u64()?,
            resolve_image_layout: r.read_i32()?,
            load_op: r.read_i32()?,
            store_op: r.read_i32()?,
            clear_value: VkClearValue::decode_from(r)?,
        })
    }
}

/// Recorded command inside a batched [`VkRpcReq::QueueSubmit`].
#[derive(Debug, Clone, PartialEq)]
pub enum VkCmd {
    BindPipeline {
        pipeline_bind_point: i32,
        pipeline_id: u64,
    },
    BindDescriptorSets {
        pipeline_bind_point: i32,
        layout_id: u64,
        first_set: u32,
        descriptor_set_ids: Vec<u64>,
        dynamic_offsets: Vec<u32>,
    },
    PushConstants {
        layout_id: u64,
        stage_flags: u32,
        offset: u32,
        data: Vec<u8>,
    },
    Dispatch {
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    },
    DispatchIndirect {
        buffer_id: u64,
        offset: u64,
    },
    CopyBuffer {
        src_buffer_id: u64,
        dst_buffer_id: u64,
        regions: Vec<VkBufferCopy>,
    },
    FillBuffer {
        dst_buffer_id: u64,
        dst_offset: u64,
        size: u64,
        data: u32,
    },
    UpdateBuffer {
        dst_buffer_id: u64,
        dst_offset: u64,
        data: Vec<u8>,
    },
    CopyBufferToImage {
        src_buffer_id: u64,
        dst_image_id: u64,
        dst_image_layout: i32,
        regions: Vec<VkBufferImageCopy>,
    },
    CopyImageToBuffer {
        src_image_id: u64,
        src_image_layout: i32,
        dst_buffer_id: u64,
        regions: Vec<VkBufferImageCopy>,
    },
    CopyImage {
        src_image_id: u64,
        src_image_layout: i32,
        dst_image_id: u64,
        dst_image_layout: i32,
        regions: Vec<VkImageCopy>,
    },
    BlitImage {
        src_image_id: u64,
        src_image_layout: i32,
        dst_image_id: u64,
        dst_image_layout: i32,
        regions: Vec<VkImageBlit>,
        filter: i32,
    },
    ClearColorImage {
        image_id: u64,
        image_layout: i32,
        color: VkClearColorValue,
        ranges: Vec<VkImageSubresourceRange>,
    },
    ClearDepthStencilImage {
        image_id: u64,
        image_layout: i32,
        depth_stencil: VkClearDepthStencilValue,
        ranges: Vec<VkImageSubresourceRange>,
    },
    PipelineBarrier {
        src_stage_mask: u64,
        dst_stage_mask: u64,
        dependency_flags: u32,
        memory_barriers: Vec<VkMemoryBarrier>,
        buffer_memory_barriers: Vec<VkBufferMemoryBarrier>,
        image_memory_barriers: Vec<VkImageMemoryBarrier>,
    },
    BeginRenderPass {
        render_pass_id: u64,
        framebuffer_id: u64,
        render_area: VkRect2D,
        clear_values: Vec<VkClearValue>,
        contents: i32,
    },
    NextSubpass {
        contents: i32,
    },
    EndRenderPass,
    BeginRendering {
        flags: u32,
        render_area: VkRect2D,
        layer_count: u32,
        view_mask: u32,
        color_attachments: Vec<VkRenderingAttachmentInfo>,
        depth_attachment: Option<VkRenderingAttachmentInfo>,
        stencil_attachment: Option<VkRenderingAttachmentInfo>,
    },
    EndRendering,
    BindVertexBuffers {
        first_binding: u32,
        buffer_ids: Vec<u64>,
        offsets: Vec<u64>,
    },
    BindIndexBuffer {
        buffer_id: u64,
        offset: u64,
        index_type: i32,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    DrawIndirect {
        buffer_id: u64,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    DrawIndexedIndirect {
        buffer_id: u64,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    SetViewport {
        first_viewport: u32,
        viewports: Vec<VkViewport>,
    },
    SetScissor {
        first_scissor: u32,
        scissors: Vec<VkRect2D>,
    },
    SetBlendConstants {
        constants: [f32; 4],
    },
    SetLineWidth {
        line_width: f32,
    },
    SetCullMode {
        cull_mode: u32,
    },
    SetFrontFace {
        front_face: i32,
    },
    SetPrimitiveTopology {
        primitive_topology: i32,
    },
    SetDepthTestEnable {
        enable: bool,
    },
    SetDepthWriteEnable {
        enable: bool,
    },
    SetDepthCompareOp {
        compare_op: i32,
    },
    ResetQueryPool {
        query_pool_id: u64,
        first_query: u32,
        query_count: u32,
    },
    BeginQuery {
        query_pool_id: u64,
        query: u32,
        flags: u32,
    },
    EndQuery {
        query_pool_id: u64,
        query: u32,
    },
    WriteTimestamp {
        pipeline_stage: u64,
        query_pool_id: u64,
        query: u32,
    },
}

impl BinCodec for VkCmd {
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        match self {
            Self::BindPipeline {
                pipeline_bind_point,
                pipeline_id,
            } => {
                w.write_u8(1)?;
                w.write_i32(*pipeline_bind_point)?;
                w.write_u64(*pipeline_id)
            }
            Self::BindDescriptorSets {
                pipeline_bind_point,
                layout_id,
                first_set,
                descriptor_set_ids,
                dynamic_offsets,
            } => {
                w.write_u8(2)?;
                w.write_i32(*pipeline_bind_point)?;
                w.write_u64(*layout_id)?;
                w.write_u32(*first_set)?;
                w.write_vec(descriptor_set_ids)?;
                w.write_vec(dynamic_offsets)
            }
            Self::PushConstants {
                layout_id,
                stage_flags,
                offset,
                data,
            } => {
                w.write_u8(3)?;
                w.write_u64(*layout_id)?;
                w.write_u32(*stage_flags)?;
                w.write_u32(*offset)?;
                w.write_bytes(data)
            }
            Self::Dispatch {
                group_count_x,
                group_count_y,
                group_count_z,
            } => {
                w.write_u8(4)?;
                w.write_u32(*group_count_x)?;
                w.write_u32(*group_count_y)?;
                w.write_u32(*group_count_z)
            }
            Self::DispatchIndirect { buffer_id, offset } => {
                w.write_u8(5)?;
                w.write_u64(*buffer_id)?;
                w.write_u64(*offset)
            }
            Self::CopyBuffer {
                src_buffer_id,
                dst_buffer_id,
                regions,
            } => {
                w.write_u8(6)?;
                w.write_u64(*src_buffer_id)?;
                w.write_u64(*dst_buffer_id)?;
                w.write_vec(regions)
            }
            Self::FillBuffer {
                dst_buffer_id,
                dst_offset,
                size,
                data,
            } => {
                w.write_u8(7)?;
                w.write_u64(*dst_buffer_id)?;
                w.write_u64(*dst_offset)?;
                w.write_u64(*size)?;
                w.write_u32(*data)
            }
            Self::UpdateBuffer {
                dst_buffer_id,
                dst_offset,
                data,
            } => {
                w.write_u8(8)?;
                w.write_u64(*dst_buffer_id)?;
                w.write_u64(*dst_offset)?;
                w.write_bytes(data)
            }
            Self::CopyBufferToImage {
                src_buffer_id,
                dst_image_id,
                dst_image_layout,
                regions,
            } => {
                w.write_u8(9)?;
                w.write_u64(*src_buffer_id)?;
                w.write_u64(*dst_image_id)?;
                w.write_i32(*dst_image_layout)?;
                w.write_vec(regions)
            }
            Self::CopyImageToBuffer {
                src_image_id,
                src_image_layout,
                dst_buffer_id,
                regions,
            } => {
                w.write_u8(10)?;
                w.write_u64(*src_image_id)?;
                w.write_i32(*src_image_layout)?;
                w.write_u64(*dst_buffer_id)?;
                w.write_vec(regions)
            }
            Self::CopyImage {
                src_image_id,
                src_image_layout,
                dst_image_id,
                dst_image_layout,
                regions,
            } => {
                w.write_u8(11)?;
                w.write_u64(*src_image_id)?;
                w.write_i32(*src_image_layout)?;
                w.write_u64(*dst_image_id)?;
                w.write_i32(*dst_image_layout)?;
                w.write_vec(regions)
            }
            Self::BlitImage {
                src_image_id,
                src_image_layout,
                dst_image_id,
                dst_image_layout,
                regions,
                filter,
            } => {
                w.write_u8(12)?;
                w.write_u64(*src_image_id)?;
                w.write_i32(*src_image_layout)?;
                w.write_u64(*dst_image_id)?;
                w.write_i32(*dst_image_layout)?;
                w.write_vec(regions)?;
                w.write_i32(*filter)
            }
            Self::ClearColorImage {
                image_id,
                image_layout,
                color,
                ranges,
            } => {
                w.write_u8(13)?;
                w.write_u64(*image_id)?;
                w.write_i32(*image_layout)?;
                color.encode_to(w)?;
                w.write_vec(ranges)
            }
            Self::ClearDepthStencilImage {
                image_id,
                image_layout,
                depth_stencil,
                ranges,
            } => {
                w.write_u8(14)?;
                w.write_u64(*image_id)?;
                w.write_i32(*image_layout)?;
                depth_stencil.encode_to(w)?;
                w.write_vec(ranges)
            }
            Self::PipelineBarrier {
                src_stage_mask,
                dst_stage_mask,
                dependency_flags,
                memory_barriers,
                buffer_memory_barriers,
                image_memory_barriers,
            } => {
                w.write_u8(15)?;
                w.write_u64(*src_stage_mask)?;
                w.write_u64(*dst_stage_mask)?;
                w.write_u32(*dependency_flags)?;
                w.write_vec(memory_barriers)?;
                w.write_vec(buffer_memory_barriers)?;
                w.write_vec(image_memory_barriers)
            }
            Self::BeginRenderPass {
                render_pass_id,
                framebuffer_id,
                render_area,
                clear_values,
                contents,
            } => {
                w.write_u8(16)?;
                w.write_u64(*render_pass_id)?;
                w.write_u64(*framebuffer_id)?;
                render_area.encode_to(w)?;
                w.write_vec(clear_values)?;
                w.write_i32(*contents)
            }
            Self::NextSubpass { contents } => {
                w.write_u8(17)?;
                w.write_i32(*contents)
            }
            Self::EndRenderPass => w.write_u8(18),
            Self::BeginRendering {
                flags,
                render_area,
                layer_count,
                view_mask,
                color_attachments,
                depth_attachment,
                stencil_attachment,
            } => {
                w.write_u8(19)?;
                w.write_u32(*flags)?;
                render_area.encode_to(w)?;
                w.write_u32(*layer_count)?;
                w.write_u32(*view_mask)?;
                w.write_vec(color_attachments)?;
                w.write_opt(depth_attachment)?;
                w.write_opt(stencil_attachment)
            }
            Self::EndRendering => w.write_u8(20),
            Self::BindVertexBuffers {
                first_binding,
                buffer_ids,
                offsets,
            } => {
                w.write_u8(21)?;
                w.write_u32(*first_binding)?;
                w.write_vec(buffer_ids)?;
                w.write_vec(offsets)
            }
            Self::BindIndexBuffer {
                buffer_id,
                offset,
                index_type,
            } => {
                w.write_u8(22)?;
                w.write_u64(*buffer_id)?;
                w.write_u64(*offset)?;
                w.write_i32(*index_type)
            }
            Self::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                w.write_u8(23)?;
                w.write_u32(*vertex_count)?;
                w.write_u32(*instance_count)?;
                w.write_u32(*first_vertex)?;
                w.write_u32(*first_instance)
            }
            Self::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                w.write_u8(24)?;
                w.write_u32(*index_count)?;
                w.write_u32(*instance_count)?;
                w.write_u32(*first_index)?;
                w.write_i32(*vertex_offset)?;
                w.write_u32(*first_instance)
            }
            Self::DrawIndirect {
                buffer_id,
                offset,
                draw_count,
                stride,
            } => {
                w.write_u8(25)?;
                w.write_u64(*buffer_id)?;
                w.write_u64(*offset)?;
                w.write_u32(*draw_count)?;
                w.write_u32(*stride)
            }
            Self::DrawIndexedIndirect {
                buffer_id,
                offset,
                draw_count,
                stride,
            } => {
                w.write_u8(26)?;
                w.write_u64(*buffer_id)?;
                w.write_u64(*offset)?;
                w.write_u32(*draw_count)?;
                w.write_u32(*stride)
            }
            Self::SetViewport {
                first_viewport,
                viewports,
            } => {
                w.write_u8(27)?;
                w.write_u32(*first_viewport)?;
                w.write_vec(viewports)
            }
            Self::SetScissor {
                first_scissor,
                scissors,
            } => {
                w.write_u8(28)?;
                w.write_u32(*first_scissor)?;
                w.write_vec(scissors)
            }
            Self::SetBlendConstants { constants } => {
                w.write_u8(29)?;
                constants.encode_to(w)
            }
            Self::SetLineWidth { line_width } => {
                w.write_u8(30)?;
                w.write_f32(*line_width)
            }
            Self::SetCullMode { cull_mode } => {
                w.write_u8(31)?;
                w.write_u32(*cull_mode)
            }
            Self::SetFrontFace { front_face } => {
                w.write_u8(32)?;
                w.write_i32(*front_face)
            }
            Self::SetPrimitiveTopology { primitive_topology } => {
                w.write_u8(33)?;
                w.write_i32(*primitive_topology)
            }
            Self::SetDepthTestEnable { enable } => {
                w.write_u8(34)?;
                w.write_bool(*enable)
            }
            Self::SetDepthWriteEnable { enable } => {
                w.write_u8(35)?;
                w.write_bool(*enable)
            }
            Self::SetDepthCompareOp { compare_op } => {
                w.write_u8(36)?;
                w.write_i32(*compare_op)
            }
            Self::ResetQueryPool {
                query_pool_id,
                first_query,
                query_count,
            } => {
                w.write_u8(37)?;
                w.write_u64(*query_pool_id)?;
                w.write_u32(*first_query)?;
                w.write_u32(*query_count)
            }
            Self::BeginQuery {
                query_pool_id,
                query,
                flags,
            } => {
                w.write_u8(38)?;
                w.write_u64(*query_pool_id)?;
                w.write_u32(*query)?;
                w.write_u32(*flags)
            }
            Self::EndQuery {
                query_pool_id,
                query,
            } => {
                w.write_u8(39)?;
                w.write_u64(*query_pool_id)?;
                w.write_u32(*query)
            }
            Self::WriteTimestamp {
                pipeline_stage,
                query_pool_id,
                query,
            } => {
                w.write_u8(40)?;
                w.write_u64(*pipeline_stage)?;
                w.write_u64(*query_pool_id)?;
                w.write_u32(*query)
            }
        }
    }

    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        let tag = r.read_u8()?;
        match tag {
            1 => Ok(Self::BindPipeline {
                pipeline_bind_point: r.read_i32()?,
                pipeline_id: r.read_u64()?,
            }),
            2 => Ok(Self::BindDescriptorSets {
                pipeline_bind_point: r.read_i32()?,
                layout_id: r.read_u64()?,
                first_set: r.read_u32()?,
                descriptor_set_ids: r.read_vec()?,
                dynamic_offsets: r.read_vec()?,
            }),
            3 => Ok(Self::PushConstants {
                layout_id: r.read_u64()?,
                stage_flags: r.read_u32()?,
                offset: r.read_u32()?,
                data: r.read_bytes()?,
            }),
            4 => Ok(Self::Dispatch {
                group_count_x: r.read_u32()?,
                group_count_y: r.read_u32()?,
                group_count_z: r.read_u32()?,
            }),
            5 => Ok(Self::DispatchIndirect {
                buffer_id: r.read_u64()?,
                offset: r.read_u64()?,
            }),
            6 => Ok(Self::CopyBuffer {
                src_buffer_id: r.read_u64()?,
                dst_buffer_id: r.read_u64()?,
                regions: r.read_vec()?,
            }),
            7 => Ok(Self::FillBuffer {
                dst_buffer_id: r.read_u64()?,
                dst_offset: r.read_u64()?,
                size: r.read_u64()?,
                data: r.read_u32()?,
            }),
            8 => Ok(Self::UpdateBuffer {
                dst_buffer_id: r.read_u64()?,
                dst_offset: r.read_u64()?,
                data: r.read_bytes()?,
            }),
            9 => Ok(Self::CopyBufferToImage {
                src_buffer_id: r.read_u64()?,
                dst_image_id: r.read_u64()?,
                dst_image_layout: r.read_i32()?,
                regions: r.read_vec()?,
            }),
            10 => Ok(Self::CopyImageToBuffer {
                src_image_id: r.read_u64()?,
                src_image_layout: r.read_i32()?,
                dst_buffer_id: r.read_u64()?,
                regions: r.read_vec()?,
            }),
            11 => Ok(Self::CopyImage {
                src_image_id: r.read_u64()?,
                src_image_layout: r.read_i32()?,
                dst_image_id: r.read_u64()?,
                dst_image_layout: r.read_i32()?,
                regions: r.read_vec()?,
            }),
            12 => Ok(Self::BlitImage {
                src_image_id: r.read_u64()?,
                src_image_layout: r.read_i32()?,
                dst_image_id: r.read_u64()?,
                dst_image_layout: r.read_i32()?,
                regions: r.read_vec()?,
                filter: r.read_i32()?,
            }),
            13 => Ok(Self::ClearColorImage {
                image_id: r.read_u64()?,
                image_layout: r.read_i32()?,
                color: VkClearColorValue::decode_from(r)?,
                ranges: r.read_vec()?,
            }),
            14 => Ok(Self::ClearDepthStencilImage {
                image_id: r.read_u64()?,
                image_layout: r.read_i32()?,
                depth_stencil: VkClearDepthStencilValue::decode_from(r)?,
                ranges: r.read_vec()?,
            }),
            15 => Ok(Self::PipelineBarrier {
                src_stage_mask: r.read_u64()?,
                dst_stage_mask: r.read_u64()?,
                dependency_flags: r.read_u32()?,
                memory_barriers: r.read_vec()?,
                buffer_memory_barriers: r.read_vec()?,
                image_memory_barriers: r.read_vec()?,
            }),
            16 => Ok(Self::BeginRenderPass {
                render_pass_id: r.read_u64()?,
                framebuffer_id: r.read_u64()?,
                render_area: VkRect2D::decode_from(r)?,
                clear_values: r.read_vec()?,
                contents: r.read_i32()?,
            }),
            17 => Ok(Self::NextSubpass {
                contents: r.read_i32()?,
            }),
            18 => Ok(Self::EndRenderPass),
            19 => Ok(Self::BeginRendering {
                flags: r.read_u32()?,
                render_area: VkRect2D::decode_from(r)?,
                layer_count: r.read_u32()?,
                view_mask: r.read_u32()?,
                color_attachments: r.read_vec()?,
                depth_attachment: r.read_opt()?,
                stencil_attachment: r.read_opt()?,
            }),
            20 => Ok(Self::EndRendering),
            21 => Ok(Self::BindVertexBuffers {
                first_binding: r.read_u32()?,
                buffer_ids: r.read_vec()?,
                offsets: r.read_vec()?,
            }),
            22 => Ok(Self::BindIndexBuffer {
                buffer_id: r.read_u64()?,
                offset: r.read_u64()?,
                index_type: r.read_i32()?,
            }),
            23 => Ok(Self::Draw {
                vertex_count: r.read_u32()?,
                instance_count: r.read_u32()?,
                first_vertex: r.read_u32()?,
                first_instance: r.read_u32()?,
            }),
            24 => Ok(Self::DrawIndexed {
                index_count: r.read_u32()?,
                instance_count: r.read_u32()?,
                first_index: r.read_u32()?,
                vertex_offset: r.read_i32()?,
                first_instance: r.read_u32()?,
            }),
            25 => Ok(Self::DrawIndirect {
                buffer_id: r.read_u64()?,
                offset: r.read_u64()?,
                draw_count: r.read_u32()?,
                stride: r.read_u32()?,
            }),
            26 => Ok(Self::DrawIndexedIndirect {
                buffer_id: r.read_u64()?,
                offset: r.read_u64()?,
                draw_count: r.read_u32()?,
                stride: r.read_u32()?,
            }),
            27 => Ok(Self::SetViewport {
                first_viewport: r.read_u32()?,
                viewports: r.read_vec()?,
            }),
            28 => Ok(Self::SetScissor {
                first_scissor: r.read_u32()?,
                scissors: r.read_vec()?,
            }),
            29 => Ok(Self::SetBlendConstants {
                constants: <[f32; 4]>::decode_from(r)?,
            }),
            30 => Ok(Self::SetLineWidth {
                line_width: r.read_f32()?,
            }),
            31 => Ok(Self::SetCullMode {
                cull_mode: r.read_u32()?,
            }),
            32 => Ok(Self::SetFrontFace {
                front_face: r.read_i32()?,
            }),
            33 => Ok(Self::SetPrimitiveTopology {
                primitive_topology: r.read_i32()?,
            }),
            34 => Ok(Self::SetDepthTestEnable {
                enable: r.read_bool()?,
            }),
            35 => Ok(Self::SetDepthWriteEnable {
                enable: r.read_bool()?,
            }),
            36 => Ok(Self::SetDepthCompareOp {
                compare_op: r.read_i32()?,
            }),
            37 => Ok(Self::ResetQueryPool {
                query_pool_id: r.read_u64()?,
                first_query: r.read_u32()?,
                query_count: r.read_u32()?,
            }),
            38 => Ok(Self::BeginQuery {
                query_pool_id: r.read_u64()?,
                query: r.read_u32()?,
                flags: r.read_u32()?,
            }),
            39 => Ok(Self::EndQuery {
                query_pool_id: r.read_u64()?,
                query: r.read_u32()?,
            }),
            40 => Ok(Self::WriteTimestamp {
                pipeline_stage: r.read_u64()?,
                query_pool_id: r.read_u64()?,
                query: r.read_u32()?,
            }),
            other => Err(VkCodecError::InvalidDiscriminant {
                kind: "VkCmd",
                value: u32::from(other),
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// WSI / Swapchain
// ---------------------------------------------------------------------------

/// How [`VkRpcReq::PresentSwapchain`] delivers the presented image.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresentMode {
    /// Host copies the swapchain image to a host-visible linear staging buffer with exact
    /// tight stride (`width * 4` bytes) and returns [`VkRpcResp::PresentedReadback`],
    /// bypassing NVIDIA EGL's `EGL_DMA_BUF_PLANE0_PITCH_EXT` bug.
    ReadbackLinear = 0,
    /// Host forwards the presented image directly to its NVENC encoder / session stream
    /// and returns [`VkRpcResp::PresentedDirect`].
    DirectStream = 1,
}

impl BinCodec for PresentMode {
    fn encode_to(&self, w: &mut BinWriter) -> VkResult<()> {
        w.write_u8(*self as u8)
    }

    fn decode_from(r: &mut BinReader<'_>) -> VkResult<Self> {
        match r.read_u8()? {
            0 => Ok(Self::ReadbackLinear),
            1 => Ok(Self::DirectStream),
            other => Err(VkCodecError::InvalidDiscriminant {
                kind: "PresentMode",
                value: u32::from(other),
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// Top-level Request & Response enums
// ---------------------------------------------------------------------------

fn validate_spirv_len(len: usize) -> VkResult<()> {
    if len == 0 || !len.is_multiple_of(4) {
        return Err(VkCodecError::InvalidSpirvLength(len));
    }
    Ok(())
}

/// Guest -> Host binary Vulkan RPC request ([`MsgType::GpuVkBinReq`] = `0x34`).
#[derive(Debug, Clone, PartialEq)]
pub enum VkRpcReq {
    // -- Device queries (0x0001..0x000F) --
    GetPhysicalDeviceInfo {
        gpu_index: u32,
    },
    GetPhysicalDeviceFormatProperties {
        gpu_index: u32,
        format: i32,
    },

    // -- Memory & Buffers (0x0010..0x001F) --
    AllocateMemory {
        context_id: u64,
        size: u64,
        memory_type_index: u32,
    },
    FreeMemory {
        context_id: u64,
        mem_id: u64,
    },
    FlushMemory {
        context_id: u64,
        mem_id: u64,
        offset: u64,
        data: Vec<u8>,
    },
    InvalidateMemory {
        context_id: u64,
        mem_id: u64,
        offset: u64,
        size: u64,
    },
    CreateBuffer {
        context_id: u64,
        flags: u32,
        size: u64,
        usage: u32,
        sharing_mode: i32,
        queue_family_indices: Vec<u32>,
    },
    DestroyBuffer {
        context_id: u64,
        buffer_id: u64,
    },
    GetBufferMemoryRequirements {
        context_id: u64,
        buffer_id: u64,
    },
    BindBufferMemory {
        context_id: u64,
        buffer_id: u64,
        mem_id: u64,
        memory_offset: u64,
    },

    // -- Images & Samplers (0x0020..0x002F) --
    CreateImage {
        context_id: u64,
        flags: u32,
        image_type: i32,
        format: i32,
        extent: VkExtent3D,
        mip_levels: u32,
        array_layers: u32,
        samples: u32,
        tiling: i32,
        usage: u32,
        sharing_mode: i32,
        queue_family_indices: Vec<u32>,
        initial_layout: i32,
    },
    DestroyImage {
        context_id: u64,
        image_id: u64,
    },
    GetImageMemoryRequirements {
        context_id: u64,
        image_id: u64,
    },
    BindImageMemory {
        context_id: u64,
        image_id: u64,
        mem_id: u64,
        memory_offset: u64,
    },
    CreateImageView {
        context_id: u64,
        flags: u32,
        image_id: u64,
        view_type: i32,
        format: i32,
        components: VkComponentMapping,
        subresource_range: VkImageSubresourceRange,
    },
    DestroyImageView {
        context_id: u64,
        view_id: u64,
    },
    CreateSampler {
        context_id: u64,
        flags: u32,
        mag_filter: i32,
        min_filter: i32,
        mipmap_mode: i32,
        address_mode_u: i32,
        address_mode_v: i32,
        address_mode_w: i32,
        mip_lod_bias: f32,
        anisotropy_enable: bool,
        max_anisotropy: f32,
        compare_enable: bool,
        compare_op: i32,
        min_lod: f32,
        max_lod: f32,
        border_color: i32,
        unnormalized_coordinates: bool,
    },
    DestroySampler {
        context_id: u64,
        sampler_id: u64,
    },

    // -- Shaders, Descriptors & Pipelines (0x0030..0x003F) --
    CreateShaderModule {
        context_id: u64,
        /// Raw SPIR-V bytecode; validated to be non-empty and a multiple of 4 bytes.
        code: Vec<u8>,
    },
    DestroyShaderModule {
        context_id: u64,
        module_id: u64,
    },
    CreateDescriptorSetLayout {
        context_id: u64,
        flags: u32,
        bindings: Vec<VkDescriptorSetLayoutBinding>,
    },
    DestroyDescriptorSetLayout {
        context_id: u64,
        layout_id: u64,
    },
    CreateDescriptorPool {
        context_id: u64,
        flags: u32,
        max_sets: u32,
        pool_sizes: Vec<VkDescriptorPoolSize>,
    },
    DestroyDescriptorPool {
        context_id: u64,
        pool_id: u64,
    },
    ResetDescriptorPool {
        context_id: u64,
        pool_id: u64,
        flags: u32,
    },
    AllocateDescriptorSets {
        context_id: u64,
        pool_id: u64,
        set_layout_ids: Vec<u64>,
    },
    FreeDescriptorSets {
        context_id: u64,
        pool_id: u64,
        set_ids: Vec<u64>,
    },
    UpdateDescriptorSets {
        context_id: u64,
        writes: Vec<VkWriteDescriptorSet>,
        copies: Vec<VkCopyDescriptorSet>,
    },
    CreatePipelineLayout {
        context_id: u64,
        flags: u32,
        set_layout_ids: Vec<u64>,
        push_constant_ranges: Vec<VkPushConstantRange>,
    },
    DestroyPipelineLayout {
        context_id: u64,
        layout_id: u64,
    },
    CreateComputePipelines {
        context_id: u64,
        create_infos: Vec<VkComputePipelineCreateInfo>,
    },
    CreateGraphicsPipelines {
        context_id: u64,
        create_infos: Vec<VkGraphicsPipelineCreateInfo>,
    },
    DestroyPipeline {
        context_id: u64,
        pipeline_id: u64,
    },

    // -- RenderPass & Framebuffer (0x0040..0x004F) --
    CreateRenderPass {
        context_id: u64,
        flags: u32,
        attachments: Vec<VkAttachmentDescription>,
        subpasses: Vec<VkSubpassDescription>,
        dependencies: Vec<VkSubpassDependency>,
    },
    DestroyRenderPass {
        context_id: u64,
        render_pass_id: u64,
    },
    CreateFramebuffer {
        context_id: u64,
        flags: u32,
        render_pass_id: u64,
        attachment_view_ids: Vec<u64>,
        width: u32,
        height: u32,
        layers: u32,
    },
    DestroyFramebuffer {
        context_id: u64,
        framebuffer_id: u64,
    },

    // -- Sync & Queries (0x0050..0x005F) --
    CreateFence {
        context_id: u64,
        signaled: bool,
    },
    DestroyFence {
        context_id: u64,
        fence_id: u64,
    },
    WaitForFences {
        context_id: u64,
        fence_ids: Vec<u64>,
        wait_all: bool,
        timeout_ns: u64,
    },
    ResetFences {
        context_id: u64,
        fence_ids: Vec<u64>,
    },
    GetFenceStatus {
        context_id: u64,
        fence_id: u64,
    },
    CreateSemaphore {
        context_id: u64,
        initial_timeline: Option<u64>,
    },
    DestroySemaphore {
        context_id: u64,
        semaphore_id: u64,
    },
    GetSemaphoreCounterValue {
        context_id: u64,
        semaphore_id: u64,
    },
    WaitSemaphores {
        context_id: u64,
        flags: u32,
        semaphore_ids: Vec<u64>,
        values: Vec<u64>,
        timeout_ns: u64,
    },
    SignalSemaphore {
        context_id: u64,
        semaphore_id: u64,
        value: u64,
    },
    CreateQueryPool {
        context_id: u64,
        flags: u32,
        query_type: i32,
        query_count: u32,
        pipeline_statistics: u32,
    },
    DestroyQueryPool {
        context_id: u64,
        query_pool_id: u64,
    },
    GetQueryPoolResults {
        context_id: u64,
        query_pool_id: u64,
        first_query: u32,
        query_count: u32,
        data_size: u64,
        stride: u64,
        flags: u32,
    },
    QueueWaitIdle {
        context_id: u64,
        queue_family: u32,
        queue_index: u32,
    },
    DeviceWaitIdle {
        context_id: u64,
    },

    // -- Command Submission (0x0060..0x006F) --
    QueueSubmit {
        context_id: u64,
        queue_family: u32,
        queue_index: u32,
        wait_semaphores: Vec<VkSemaphoreSubmit>,
        signal_semaphores: Vec<VkSemaphoreSubmit>,
        fence_id: u64,
        commands: Vec<VkCmd>,
    },

    // -- WSI / Swapchain (0x0070..0x007F) --
    CreateSwapchain {
        context_id: u64,
        width: u32,
        height: u32,
        format: i32,
        image_count: u32,
        present_mode: i32,
    },
    DestroySwapchain {
        context_id: u64,
        swapchain_id: u64,
    },
    AcquireNextImage {
        context_id: u64,
        swapchain_id: u64,
        timeout_ns: u64,
        semaphore_id: u64,
        fence_id: u64,
    },
    PresentSwapchain {
        context_id: u64,
        swapchain_id: u64,
        image_index: u32,
        wait_semaphores: Vec<u64>,
        mode: PresentMode,
    },
}

impl VkRpcReq {
    pub fn encode(&self) -> VkResult<Vec<u8>> {
        let hint = match self {
            Self::FlushMemory { data, .. } => 32 + data.len(),
            Self::CreateShaderModule { code, .. } => 16 + code.len(),
            _ => 64,
        };
        let mut w = BinWriter::with_capacity(hint);
        w.write_u8(VK_RPC_VERSION)?;
        self.encode_body(&mut w)?;
        Ok(w.into_inner())
    }

    pub fn decode(bytes: &[u8]) -> VkResult<Self> {
        let mut r = BinReader::new(bytes)?;
        let version = r.read_u8()?;
        if version != VK_RPC_VERSION {
            return Err(VkCodecError::UnsupportedVersion(version));
        }
        let req = Self::decode_body(&mut r)?;
        r.finish()?;
        Ok(req)
    }

    pub fn encode_frame(&self, seq: u32) -> VkResult<Frame> {
        Ok(Frame::new(MsgType::GpuVkBinReq, seq, self.encode()?))
    }

    pub fn decode_frame(frame: &Frame) -> VkResult<Self> {
        if frame.msg_type != MsgType::GpuVkBinReq {
            return Err(VkCodecError::UnexpectedMsgType(frame.msg_type));
        }
        Self::decode(&frame.payload)
    }

    fn encode_body(&self, w: &mut BinWriter) -> VkResult<()> {
        match self {
            Self::GetPhysicalDeviceInfo { gpu_index } => {
                w.write_u16(0x0001)?;
                w.write_u32(*gpu_index)
            }
            Self::GetPhysicalDeviceFormatProperties { gpu_index, format } => {
                w.write_u16(0x0002)?;
                w.write_u32(*gpu_index)?;
                w.write_i32(*format)
            }
            Self::AllocateMemory {
                context_id,
                size,
                memory_type_index,
            } => {
                w.write_u16(0x0010)?;
                w.write_u64(*context_id)?;
                w.write_u64(*size)?;
                w.write_u32(*memory_type_index)
            }
            Self::FreeMemory { context_id, mem_id } => {
                w.write_u16(0x0011)?;
                w.write_u64(*context_id)?;
                w.write_u64(*mem_id)
            }
            Self::FlushMemory {
                context_id,
                mem_id,
                offset,
                data,
            } => {
                w.write_u16(0x0012)?;
                w.write_u64(*context_id)?;
                w.write_u64(*mem_id)?;
                w.write_u64(*offset)?;
                w.write_bytes(data)
            }
            Self::InvalidateMemory {
                context_id,
                mem_id,
                offset,
                size,
            } => {
                w.write_u16(0x0013)?;
                w.write_u64(*context_id)?;
                w.write_u64(*mem_id)?;
                w.write_u64(*offset)?;
                w.write_u64(*size)
            }
            Self::CreateBuffer {
                context_id,
                flags,
                size,
                usage,
                sharing_mode,
                queue_family_indices,
            } => {
                w.write_u16(0x0014)?;
                w.write_u64(*context_id)?;
                w.write_u32(*flags)?;
                w.write_u64(*size)?;
                w.write_u32(*usage)?;
                w.write_i32(*sharing_mode)?;
                w.write_vec(queue_family_indices)
            }
            Self::DestroyBuffer {
                context_id,
                buffer_id,
            } => {
                w.write_u16(0x0015)?;
                w.write_u64(*context_id)?;
                w.write_u64(*buffer_id)
            }
            Self::GetBufferMemoryRequirements {
                context_id,
                buffer_id,
            } => {
                w.write_u16(0x0016)?;
                w.write_u64(*context_id)?;
                w.write_u64(*buffer_id)
            }
            Self::BindBufferMemory {
                context_id,
                buffer_id,
                mem_id,
                memory_offset,
            } => {
                w.write_u16(0x0017)?;
                w.write_u64(*context_id)?;
                w.write_u64(*buffer_id)?;
                w.write_u64(*mem_id)?;
                w.write_u64(*memory_offset)
            }
            Self::CreateImage {
                context_id,
                flags,
                image_type,
                format,
                extent,
                mip_levels,
                array_layers,
                samples,
                tiling,
                usage,
                sharing_mode,
                queue_family_indices,
                initial_layout,
            } => {
                w.write_u16(0x0020)?;
                w.write_u64(*context_id)?;
                w.write_u32(*flags)?;
                w.write_i32(*image_type)?;
                w.write_i32(*format)?;
                extent.encode_to(w)?;
                w.write_u32(*mip_levels)?;
                w.write_u32(*array_layers)?;
                w.write_u32(*samples)?;
                w.write_i32(*tiling)?;
                w.write_u32(*usage)?;
                w.write_i32(*sharing_mode)?;
                w.write_vec(queue_family_indices)?;
                w.write_i32(*initial_layout)
            }
            Self::DestroyImage {
                context_id,
                image_id,
            } => {
                w.write_u16(0x0021)?;
                w.write_u64(*context_id)?;
                w.write_u64(*image_id)
            }
            Self::GetImageMemoryRequirements {
                context_id,
                image_id,
            } => {
                w.write_u16(0x0022)?;
                w.write_u64(*context_id)?;
                w.write_u64(*image_id)
            }
            Self::BindImageMemory {
                context_id,
                image_id,
                mem_id,
                memory_offset,
            } => {
                w.write_u16(0x0023)?;
                w.write_u64(*context_id)?;
                w.write_u64(*image_id)?;
                w.write_u64(*mem_id)?;
                w.write_u64(*memory_offset)
            }
            Self::CreateImageView {
                context_id,
                flags,
                image_id,
                view_type,
                format,
                components,
                subresource_range,
            } => {
                w.write_u16(0x0024)?;
                w.write_u64(*context_id)?;
                w.write_u32(*flags)?;
                w.write_u64(*image_id)?;
                w.write_i32(*view_type)?;
                w.write_i32(*format)?;
                components.encode_to(w)?;
                subresource_range.encode_to(w)
            }
            Self::DestroyImageView {
                context_id,
                view_id,
            } => {
                w.write_u16(0x0025)?;
                w.write_u64(*context_id)?;
                w.write_u64(*view_id)
            }
            Self::CreateSampler {
                context_id,
                flags,
                mag_filter,
                min_filter,
                mipmap_mode,
                address_mode_u,
                address_mode_v,
                address_mode_w,
                mip_lod_bias,
                anisotropy_enable,
                max_anisotropy,
                compare_enable,
                compare_op,
                min_lod,
                max_lod,
                border_color,
                unnormalized_coordinates,
            } => {
                w.write_u16(0x0026)?;
                w.write_u64(*context_id)?;
                w.write_u32(*flags)?;
                w.write_i32(*mag_filter)?;
                w.write_i32(*min_filter)?;
                w.write_i32(*mipmap_mode)?;
                w.write_i32(*address_mode_u)?;
                w.write_i32(*address_mode_v)?;
                w.write_i32(*address_mode_w)?;
                w.write_f32(*mip_lod_bias)?;
                w.write_bool(*anisotropy_enable)?;
                w.write_f32(*max_anisotropy)?;
                w.write_bool(*compare_enable)?;
                w.write_i32(*compare_op)?;
                w.write_f32(*min_lod)?;
                w.write_f32(*max_lod)?;
                w.write_i32(*border_color)?;
                w.write_bool(*unnormalized_coordinates)
            }
            Self::DestroySampler {
                context_id,
                sampler_id,
            } => {
                w.write_u16(0x0027)?;
                w.write_u64(*context_id)?;
                w.write_u64(*sampler_id)
            }
            Self::CreateShaderModule { context_id, code } => {
                validate_spirv_len(code.len())?;
                w.write_u16(0x0030)?;
                w.write_u64(*context_id)?;
                w.write_bytes(code)
            }
            Self::DestroyShaderModule {
                context_id,
                module_id,
            } => {
                w.write_u16(0x0031)?;
                w.write_u64(*context_id)?;
                w.write_u64(*module_id)
            }
            Self::CreateDescriptorSetLayout {
                context_id,
                flags,
                bindings,
            } => {
                w.write_u16(0x0032)?;
                w.write_u64(*context_id)?;
                w.write_u32(*flags)?;
                w.write_vec(bindings)
            }
            Self::DestroyDescriptorSetLayout {
                context_id,
                layout_id,
            } => {
                w.write_u16(0x0033)?;
                w.write_u64(*context_id)?;
                w.write_u64(*layout_id)
            }
            Self::CreateDescriptorPool {
                context_id,
                flags,
                max_sets,
                pool_sizes,
            } => {
                w.write_u16(0x0034)?;
                w.write_u64(*context_id)?;
                w.write_u32(*flags)?;
                w.write_u32(*max_sets)?;
                w.write_vec(pool_sizes)
            }
            Self::DestroyDescriptorPool {
                context_id,
                pool_id,
            } => {
                w.write_u16(0x0035)?;
                w.write_u64(*context_id)?;
                w.write_u64(*pool_id)
            }
            Self::ResetDescriptorPool {
                context_id,
                pool_id,
                flags,
            } => {
                w.write_u16(0x0036)?;
                w.write_u64(*context_id)?;
                w.write_u64(*pool_id)?;
                w.write_u32(*flags)
            }
            Self::AllocateDescriptorSets {
                context_id,
                pool_id,
                set_layout_ids,
            } => {
                w.write_u16(0x0037)?;
                w.write_u64(*context_id)?;
                w.write_u64(*pool_id)?;
                w.write_vec(set_layout_ids)
            }
            Self::FreeDescriptorSets {
                context_id,
                pool_id,
                set_ids,
            } => {
                w.write_u16(0x0038)?;
                w.write_u64(*context_id)?;
                w.write_u64(*pool_id)?;
                w.write_vec(set_ids)
            }
            Self::UpdateDescriptorSets {
                context_id,
                writes,
                copies,
            } => {
                w.write_u16(0x0039)?;
                w.write_u64(*context_id)?;
                w.write_vec(writes)?;
                w.write_vec(copies)
            }
            Self::CreatePipelineLayout {
                context_id,
                flags,
                set_layout_ids,
                push_constant_ranges,
            } => {
                w.write_u16(0x003A)?;
                w.write_u64(*context_id)?;
                w.write_u32(*flags)?;
                w.write_vec(set_layout_ids)?;
                w.write_vec(push_constant_ranges)
            }
            Self::DestroyPipelineLayout {
                context_id,
                layout_id,
            } => {
                w.write_u16(0x003B)?;
                w.write_u64(*context_id)?;
                w.write_u64(*layout_id)
            }
            Self::CreateComputePipelines {
                context_id,
                create_infos,
            } => {
                w.write_u16(0x003C)?;
                w.write_u64(*context_id)?;
                w.write_vec(create_infos)
            }
            Self::CreateGraphicsPipelines {
                context_id,
                create_infos,
            } => {
                w.write_u16(0x003D)?;
                w.write_u64(*context_id)?;
                w.write_vec(create_infos)
            }
            Self::DestroyPipeline {
                context_id,
                pipeline_id,
            } => {
                w.write_u16(0x003E)?;
                w.write_u64(*context_id)?;
                w.write_u64(*pipeline_id)
            }
            Self::CreateRenderPass {
                context_id,
                flags,
                attachments,
                subpasses,
                dependencies,
            } => {
                w.write_u16(0x0040)?;
                w.write_u64(*context_id)?;
                w.write_u32(*flags)?;
                w.write_vec(attachments)?;
                w.write_vec(subpasses)?;
                w.write_vec(dependencies)
            }
            Self::DestroyRenderPass {
                context_id,
                render_pass_id,
            } => {
                w.write_u16(0x0041)?;
                w.write_u64(*context_id)?;
                w.write_u64(*render_pass_id)
            }
            Self::CreateFramebuffer {
                context_id,
                flags,
                render_pass_id,
                attachment_view_ids,
                width,
                height,
                layers,
            } => {
                w.write_u16(0x0042)?;
                w.write_u64(*context_id)?;
                w.write_u32(*flags)?;
                w.write_u64(*render_pass_id)?;
                w.write_vec(attachment_view_ids)?;
                w.write_u32(*width)?;
                w.write_u32(*height)?;
                w.write_u32(*layers)
            }
            Self::DestroyFramebuffer {
                context_id,
                framebuffer_id,
            } => {
                w.write_u16(0x0043)?;
                w.write_u64(*context_id)?;
                w.write_u64(*framebuffer_id)
            }
            Self::CreateFence {
                context_id,
                signaled,
            } => {
                w.write_u16(0x0050)?;
                w.write_u64(*context_id)?;
                w.write_bool(*signaled)
            }
            Self::DestroyFence {
                context_id,
                fence_id,
            } => {
                w.write_u16(0x0051)?;
                w.write_u64(*context_id)?;
                w.write_u64(*fence_id)
            }
            Self::WaitForFences {
                context_id,
                fence_ids,
                wait_all,
                timeout_ns,
            } => {
                w.write_u16(0x0052)?;
                w.write_u64(*context_id)?;
                w.write_vec(fence_ids)?;
                w.write_bool(*wait_all)?;
                w.write_u64(*timeout_ns)
            }
            Self::ResetFences {
                context_id,
                fence_ids,
            } => {
                w.write_u16(0x0053)?;
                w.write_u64(*context_id)?;
                w.write_vec(fence_ids)
            }
            Self::GetFenceStatus {
                context_id,
                fence_id,
            } => {
                w.write_u16(0x0054)?;
                w.write_u64(*context_id)?;
                w.write_u64(*fence_id)
            }
            Self::CreateSemaphore {
                context_id,
                initial_timeline,
            } => {
                w.write_u16(0x0055)?;
                w.write_u64(*context_id)?;
                w.write_opt(initial_timeline)
            }
            Self::DestroySemaphore {
                context_id,
                semaphore_id,
            } => {
                w.write_u16(0x0056)?;
                w.write_u64(*context_id)?;
                w.write_u64(*semaphore_id)
            }
            Self::GetSemaphoreCounterValue {
                context_id,
                semaphore_id,
            } => {
                w.write_u16(0x0057)?;
                w.write_u64(*context_id)?;
                w.write_u64(*semaphore_id)
            }
            Self::WaitSemaphores {
                context_id,
                flags,
                semaphore_ids,
                values,
                timeout_ns,
            } => {
                w.write_u16(0x0058)?;
                w.write_u64(*context_id)?;
                w.write_u32(*flags)?;
                w.write_vec(semaphore_ids)?;
                w.write_vec(values)?;
                w.write_u64(*timeout_ns)
            }
            Self::SignalSemaphore {
                context_id,
                semaphore_id,
                value,
            } => {
                w.write_u16(0x0059)?;
                w.write_u64(*context_id)?;
                w.write_u64(*semaphore_id)?;
                w.write_u64(*value)
            }
            Self::CreateQueryPool {
                context_id,
                flags,
                query_type,
                query_count,
                pipeline_statistics,
            } => {
                w.write_u16(0x005A)?;
                w.write_u64(*context_id)?;
                w.write_u32(*flags)?;
                w.write_i32(*query_type)?;
                w.write_u32(*query_count)?;
                w.write_u32(*pipeline_statistics)
            }
            Self::DestroyQueryPool {
                context_id,
                query_pool_id,
            } => {
                w.write_u16(0x005B)?;
                w.write_u64(*context_id)?;
                w.write_u64(*query_pool_id)
            }
            Self::GetQueryPoolResults {
                context_id,
                query_pool_id,
                first_query,
                query_count,
                data_size,
                stride,
                flags,
            } => {
                w.write_u16(0x005C)?;
                w.write_u64(*context_id)?;
                w.write_u64(*query_pool_id)?;
                w.write_u32(*first_query)?;
                w.write_u32(*query_count)?;
                w.write_u64(*data_size)?;
                w.write_u64(*stride)?;
                w.write_u32(*flags)
            }
            Self::QueueWaitIdle {
                context_id,
                queue_family,
                queue_index,
            } => {
                w.write_u16(0x005D)?;
                w.write_u64(*context_id)?;
                w.write_u32(*queue_family)?;
                w.write_u32(*queue_index)
            }
            Self::DeviceWaitIdle { context_id } => {
                w.write_u16(0x005E)?;
                w.write_u64(*context_id)
            }
            Self::QueueSubmit {
                context_id,
                queue_family,
                queue_index,
                wait_semaphores,
                signal_semaphores,
                fence_id,
                commands,
            } => {
                w.write_u16(0x0060)?;
                w.write_u64(*context_id)?;
                w.write_u32(*queue_family)?;
                w.write_u32(*queue_index)?;
                w.write_vec(wait_semaphores)?;
                w.write_vec(signal_semaphores)?;
                w.write_u64(*fence_id)?;
                w.write_vec(commands)
            }
            Self::CreateSwapchain {
                context_id,
                width,
                height,
                format,
                image_count,
                present_mode,
            } => {
                w.write_u16(0x0070)?;
                w.write_u64(*context_id)?;
                w.write_u32(*width)?;
                w.write_u32(*height)?;
                w.write_i32(*format)?;
                w.write_u32(*image_count)?;
                w.write_i32(*present_mode)
            }
            Self::DestroySwapchain {
                context_id,
                swapchain_id,
            } => {
                w.write_u16(0x0071)?;
                w.write_u64(*context_id)?;
                w.write_u64(*swapchain_id)
            }
            Self::AcquireNextImage {
                context_id,
                swapchain_id,
                timeout_ns,
                semaphore_id,
                fence_id,
            } => {
                w.write_u16(0x0072)?;
                w.write_u64(*context_id)?;
                w.write_u64(*swapchain_id)?;
                w.write_u64(*timeout_ns)?;
                w.write_u64(*semaphore_id)?;
                w.write_u64(*fence_id)
            }
            Self::PresentSwapchain {
                context_id,
                swapchain_id,
                image_index,
                wait_semaphores,
                mode,
            } => {
                w.write_u16(0x0073)?;
                w.write_u64(*context_id)?;
                w.write_u64(*swapchain_id)?;
                w.write_u32(*image_index)?;
                w.write_vec(wait_semaphores)?;
                mode.encode_to(w)
            }
        }
    }

    fn decode_body(r: &mut BinReader<'_>) -> VkResult<Self> {
        let op = r.read_u16()?;
        match op {
            0x0001 => Ok(Self::GetPhysicalDeviceInfo {
                gpu_index: r.read_u32()?,
            }),
            0x0002 => Ok(Self::GetPhysicalDeviceFormatProperties {
                gpu_index: r.read_u32()?,
                format: r.read_i32()?,
            }),
            0x0010 => Ok(Self::AllocateMemory {
                context_id: r.read_u64()?,
                size: r.read_u64()?,
                memory_type_index: r.read_u32()?,
            }),
            0x0011 => Ok(Self::FreeMemory {
                context_id: r.read_u64()?,
                mem_id: r.read_u64()?,
            }),
            0x0012 => Ok(Self::FlushMemory {
                context_id: r.read_u64()?,
                mem_id: r.read_u64()?,
                offset: r.read_u64()?,
                data: r.read_bytes()?,
            }),
            0x0013 => Ok(Self::InvalidateMemory {
                context_id: r.read_u64()?,
                mem_id: r.read_u64()?,
                offset: r.read_u64()?,
                size: r.read_u64()?,
            }),
            0x0014 => Ok(Self::CreateBuffer {
                context_id: r.read_u64()?,
                flags: r.read_u32()?,
                size: r.read_u64()?,
                usage: r.read_u32()?,
                sharing_mode: r.read_i32()?,
                queue_family_indices: r.read_vec()?,
            }),
            0x0015 => Ok(Self::DestroyBuffer {
                context_id: r.read_u64()?,
                buffer_id: r.read_u64()?,
            }),
            0x0016 => Ok(Self::GetBufferMemoryRequirements {
                context_id: r.read_u64()?,
                buffer_id: r.read_u64()?,
            }),
            0x0017 => Ok(Self::BindBufferMemory {
                context_id: r.read_u64()?,
                buffer_id: r.read_u64()?,
                mem_id: r.read_u64()?,
                memory_offset: r.read_u64()?,
            }),
            0x0020 => Ok(Self::CreateImage {
                context_id: r.read_u64()?,
                flags: r.read_u32()?,
                image_type: r.read_i32()?,
                format: r.read_i32()?,
                extent: VkExtent3D::decode_from(r)?,
                mip_levels: r.read_u32()?,
                array_layers: r.read_u32()?,
                samples: r.read_u32()?,
                tiling: r.read_i32()?,
                usage: r.read_u32()?,
                sharing_mode: r.read_i32()?,
                queue_family_indices: r.read_vec()?,
                initial_layout: r.read_i32()?,
            }),
            0x0021 => Ok(Self::DestroyImage {
                context_id: r.read_u64()?,
                image_id: r.read_u64()?,
            }),
            0x0022 => Ok(Self::GetImageMemoryRequirements {
                context_id: r.read_u64()?,
                image_id: r.read_u64()?,
            }),
            0x0023 => Ok(Self::BindImageMemory {
                context_id: r.read_u64()?,
                image_id: r.read_u64()?,
                mem_id: r.read_u64()?,
                memory_offset: r.read_u64()?,
            }),
            0x0024 => Ok(Self::CreateImageView {
                context_id: r.read_u64()?,
                flags: r.read_u32()?,
                image_id: r.read_u64()?,
                view_type: r.read_i32()?,
                format: r.read_i32()?,
                components: VkComponentMapping::decode_from(r)?,
                subresource_range: VkImageSubresourceRange::decode_from(r)?,
            }),
            0x0025 => Ok(Self::DestroyImageView {
                context_id: r.read_u64()?,
                view_id: r.read_u64()?,
            }),
            0x0026 => Ok(Self::CreateSampler {
                context_id: r.read_u64()?,
                flags: r.read_u32()?,
                mag_filter: r.read_i32()?,
                min_filter: r.read_i32()?,
                mipmap_mode: r.read_i32()?,
                address_mode_u: r.read_i32()?,
                address_mode_v: r.read_i32()?,
                address_mode_w: r.read_i32()?,
                mip_lod_bias: r.read_f32()?,
                anisotropy_enable: r.read_bool()?,
                max_anisotropy: r.read_f32()?,
                compare_enable: r.read_bool()?,
                compare_op: r.read_i32()?,
                min_lod: r.read_f32()?,
                max_lod: r.read_f32()?,
                border_color: r.read_i32()?,
                unnormalized_coordinates: r.read_bool()?,
            }),
            0x0027 => Ok(Self::DestroySampler {
                context_id: r.read_u64()?,
                sampler_id: r.read_u64()?,
            }),
            0x0030 => {
                let context_id = r.read_u64()?;
                let code = r.read_bytes()?;
                validate_spirv_len(code.len())?;
                Ok(Self::CreateShaderModule { context_id, code })
            }
            0x0031 => Ok(Self::DestroyShaderModule {
                context_id: r.read_u64()?,
                module_id: r.read_u64()?,
            }),
            0x0032 => Ok(Self::CreateDescriptorSetLayout {
                context_id: r.read_u64()?,
                flags: r.read_u32()?,
                bindings: r.read_vec()?,
            }),
            0x0033 => Ok(Self::DestroyDescriptorSetLayout {
                context_id: r.read_u64()?,
                layout_id: r.read_u64()?,
            }),
            0x0034 => Ok(Self::CreateDescriptorPool {
                context_id: r.read_u64()?,
                flags: r.read_u32()?,
                max_sets: r.read_u32()?,
                pool_sizes: r.read_vec()?,
            }),
            0x0035 => Ok(Self::DestroyDescriptorPool {
                context_id: r.read_u64()?,
                pool_id: r.read_u64()?,
            }),
            0x0036 => Ok(Self::ResetDescriptorPool {
                context_id: r.read_u64()?,
                pool_id: r.read_u64()?,
                flags: r.read_u32()?,
            }),
            0x0037 => Ok(Self::AllocateDescriptorSets {
                context_id: r.read_u64()?,
                pool_id: r.read_u64()?,
                set_layout_ids: r.read_vec()?,
            }),
            0x0038 => Ok(Self::FreeDescriptorSets {
                context_id: r.read_u64()?,
                pool_id: r.read_u64()?,
                set_ids: r.read_vec()?,
            }),
            0x0039 => Ok(Self::UpdateDescriptorSets {
                context_id: r.read_u64()?,
                writes: r.read_vec()?,
                copies: r.read_vec()?,
            }),
            0x003A => Ok(Self::CreatePipelineLayout {
                context_id: r.read_u64()?,
                flags: r.read_u32()?,
                set_layout_ids: r.read_vec()?,
                push_constant_ranges: r.read_vec()?,
            }),
            0x003B => Ok(Self::DestroyPipelineLayout {
                context_id: r.read_u64()?,
                layout_id: r.read_u64()?,
            }),
            0x003C => Ok(Self::CreateComputePipelines {
                context_id: r.read_u64()?,
                create_infos: r.read_vec()?,
            }),
            0x003D => Ok(Self::CreateGraphicsPipelines {
                context_id: r.read_u64()?,
                create_infos: r.read_vec()?,
            }),
            0x003E => Ok(Self::DestroyPipeline {
                context_id: r.read_u64()?,
                pipeline_id: r.read_u64()?,
            }),
            0x0040 => Ok(Self::CreateRenderPass {
                context_id: r.read_u64()?,
                flags: r.read_u32()?,
                attachments: r.read_vec()?,
                subpasses: r.read_vec()?,
                dependencies: r.read_vec()?,
            }),
            0x0041 => Ok(Self::DestroyRenderPass {
                context_id: r.read_u64()?,
                render_pass_id: r.read_u64()?,
            }),
            0x0042 => Ok(Self::CreateFramebuffer {
                context_id: r.read_u64()?,
                flags: r.read_u32()?,
                render_pass_id: r.read_u64()?,
                attachment_view_ids: r.read_vec()?,
                width: r.read_u32()?,
                height: r.read_u32()?,
                layers: r.read_u32()?,
            }),
            0x0043 => Ok(Self::DestroyFramebuffer {
                context_id: r.read_u64()?,
                framebuffer_id: r.read_u64()?,
            }),
            0x0050 => Ok(Self::CreateFence {
                context_id: r.read_u64()?,
                signaled: r.read_bool()?,
            }),
            0x0051 => Ok(Self::DestroyFence {
                context_id: r.read_u64()?,
                fence_id: r.read_u64()?,
            }),
            0x0052 => Ok(Self::WaitForFences {
                context_id: r.read_u64()?,
                fence_ids: r.read_vec()?,
                wait_all: r.read_bool()?,
                timeout_ns: r.read_u64()?,
            }),
            0x0053 => Ok(Self::ResetFences {
                context_id: r.read_u64()?,
                fence_ids: r.read_vec()?,
            }),
            0x0054 => Ok(Self::GetFenceStatus {
                context_id: r.read_u64()?,
                fence_id: r.read_u64()?,
            }),
            0x0055 => Ok(Self::CreateSemaphore {
                context_id: r.read_u64()?,
                initial_timeline: r.read_opt()?,
            }),
            0x0056 => Ok(Self::DestroySemaphore {
                context_id: r.read_u64()?,
                semaphore_id: r.read_u64()?,
            }),
            0x0057 => Ok(Self::GetSemaphoreCounterValue {
                context_id: r.read_u64()?,
                semaphore_id: r.read_u64()?,
            }),
            0x0058 => Ok(Self::WaitSemaphores {
                context_id: r.read_u64()?,
                flags: r.read_u32()?,
                semaphore_ids: r.read_vec()?,
                values: r.read_vec()?,
                timeout_ns: r.read_u64()?,
            }),
            0x0059 => Ok(Self::SignalSemaphore {
                context_id: r.read_u64()?,
                semaphore_id: r.read_u64()?,
                value: r.read_u64()?,
            }),
            0x005A => Ok(Self::CreateQueryPool {
                context_id: r.read_u64()?,
                flags: r.read_u32()?,
                query_type: r.read_i32()?,
                query_count: r.read_u32()?,
                pipeline_statistics: r.read_u32()?,
            }),
            0x005B => Ok(Self::DestroyQueryPool {
                context_id: r.read_u64()?,
                query_pool_id: r.read_u64()?,
            }),
            0x005C => Ok(Self::GetQueryPoolResults {
                context_id: r.read_u64()?,
                query_pool_id: r.read_u64()?,
                first_query: r.read_u32()?,
                query_count: r.read_u32()?,
                data_size: r.read_u64()?,
                stride: r.read_u64()?,
                flags: r.read_u32()?,
            }),
            0x005D => Ok(Self::QueueWaitIdle {
                context_id: r.read_u64()?,
                queue_family: r.read_u32()?,
                queue_index: r.read_u32()?,
            }),
            0x005E => Ok(Self::DeviceWaitIdle {
                context_id: r.read_u64()?,
            }),
            0x0060 => Ok(Self::QueueSubmit {
                context_id: r.read_u64()?,
                queue_family: r.read_u32()?,
                queue_index: r.read_u32()?,
                wait_semaphores: r.read_vec()?,
                signal_semaphores: r.read_vec()?,
                fence_id: r.read_u64()?,
                commands: r.read_vec()?,
            }),
            0x0070 => Ok(Self::CreateSwapchain {
                context_id: r.read_u64()?,
                width: r.read_u32()?,
                height: r.read_u32()?,
                format: r.read_i32()?,
                image_count: r.read_u32()?,
                present_mode: r.read_i32()?,
            }),
            0x0071 => Ok(Self::DestroySwapchain {
                context_id: r.read_u64()?,
                swapchain_id: r.read_u64()?,
            }),
            0x0072 => Ok(Self::AcquireNextImage {
                context_id: r.read_u64()?,
                swapchain_id: r.read_u64()?,
                timeout_ns: r.read_u64()?,
                semaphore_id: r.read_u64()?,
                fence_id: r.read_u64()?,
            }),
            0x0073 => Ok(Self::PresentSwapchain {
                context_id: r.read_u64()?,
                swapchain_id: r.read_u64()?,
                image_index: r.read_u32()?,
                wait_semaphores: r.read_vec()?,
                mode: PresentMode::decode_from(r)?,
            }),
            other => Err(VkCodecError::UnknownOpcode(other)),
        }
    }
}

/// Host -> Guest binary Vulkan RPC response ([`MsgType::GpuVkBinResp`] = `0x35`).
#[derive(Debug, Clone, PartialEq)]
pub enum VkRpcResp {
    Ok,
    VkResult {
        result: i32,
    },
    Error {
        vk_result: i32,
        message: String,
    },
    PhysicalDeviceInfo(Box<VkPhysicalDeviceInfo>),
    FormatProperties(VkFormatProperties),
    MemoryAllocated {
        mem_id: u64,
    },
    MemoryData {
        data: Vec<u8>,
    },
    BufferCreated {
        buffer_id: u64,
    },
    MemoryRequirements(VkMemoryRequirements),
    ImageCreated {
        image_id: u64,
    },
    ImageViewCreated {
        view_id: u64,
    },
    SamplerCreated {
        sampler_id: u64,
    },
    ShaderModuleCreated {
        module_id: u64,
    },
    DescriptorSetLayoutCreated {
        layout_id: u64,
    },
    DescriptorPoolCreated {
        pool_id: u64,
    },
    DescriptorSetsAllocated {
        set_ids: Vec<u64>,
    },
    PipelineLayoutCreated {
        layout_id: u64,
    },
    PipelinesCreated {
        pipeline_ids: Vec<u64>,
    },
    RenderPassCreated {
        render_pass_id: u64,
    },
    FramebufferCreated {
        framebuffer_id: u64,
    },
    FenceCreated {
        fence_id: u64,
    },
    SemaphoreCreated {
        semaphore_id: u64,
    },
    SemaphoreCounterValue {
        value: u64,
    },
    QueryPoolCreated {
        query_pool_id: u64,
    },
    QueryPoolResults {
        result: i32,
        data: Vec<u8>,
    },
    SwapchainCreated {
        swapchain_id: u64,
        image_ids: Vec<u64>,
    },
    ImageAcquired {
        image_index: u32,
        result: i32,
    },
    PresentedReadback {
        width: u32,
        height: u32,
        stride: u32,
        format: i32,
        pixels: Vec<u8>,
    },
    PresentedDirect {
        frame_id: u64,
    },
}

impl VkRpcResp {
    pub fn encode(&self) -> VkResult<Vec<u8>> {
        let hint = match self {
            Self::MemoryData { data } => 16 + data.len(),
            Self::PresentedReadback { pixels, .. } => 32 + pixels.len(),
            Self::QueryPoolResults { data, .. } => 16 + data.len(),
            Self::PhysicalDeviceInfo(_) => 2048,
            _ => 32,
        };
        let mut w = BinWriter::with_capacity(hint);
        w.write_u8(VK_RPC_VERSION)?;
        self.encode_body(&mut w)?;
        Ok(w.into_inner())
    }

    pub fn decode(bytes: &[u8]) -> VkResult<Self> {
        let mut r = BinReader::new(bytes)?;
        let version = r.read_u8()?;
        if version != VK_RPC_VERSION {
            return Err(VkCodecError::UnsupportedVersion(version));
        }
        let resp = Self::decode_body(&mut r)?;
        r.finish()?;
        Ok(resp)
    }

    pub fn encode_frame(&self, seq: u32) -> VkResult<Frame> {
        Ok(Frame::new(MsgType::GpuVkBinResp, seq, self.encode()?))
    }

    pub fn decode_frame(frame: &Frame) -> VkResult<Self> {
        if frame.msg_type != MsgType::GpuVkBinResp {
            return Err(VkCodecError::UnexpectedMsgType(frame.msg_type));
        }
        Self::decode(&frame.payload)
    }

    fn encode_body(&self, w: &mut BinWriter) -> VkResult<()> {
        match self {
            Self::Ok => w.write_u16(0x0000),
            Self::VkResult { result } => {
                w.write_u16(0x0001)?;
                w.write_i32(*result)
            }
            Self::Error { vk_result, message } => {
                w.write_u16(0xFFFF)?;
                w.write_i32(*vk_result)?;
                w.write_str(message)
            }
            Self::PhysicalDeviceInfo(info) => {
                w.write_u16(0x0002)?;
                info.encode_to(w)
            }
            Self::FormatProperties(props) => {
                w.write_u16(0x0003)?;
                props.encode_to(w)
            }
            Self::MemoryAllocated { mem_id } => {
                w.write_u16(0x0010)?;
                w.write_u64(*mem_id)
            }
            Self::MemoryData { data } => {
                w.write_u16(0x0011)?;
                w.write_bytes(data)
            }
            Self::BufferCreated { buffer_id } => {
                w.write_u16(0x0012)?;
                w.write_u64(*buffer_id)
            }
            Self::MemoryRequirements(req) => {
                w.write_u16(0x0013)?;
                req.encode_to(w)
            }
            Self::ImageCreated { image_id } => {
                w.write_u16(0x0020)?;
                w.write_u64(*image_id)
            }
            Self::ImageViewCreated { view_id } => {
                w.write_u16(0x0021)?;
                w.write_u64(*view_id)
            }
            Self::SamplerCreated { sampler_id } => {
                w.write_u16(0x0022)?;
                w.write_u64(*sampler_id)
            }
            Self::ShaderModuleCreated { module_id } => {
                w.write_u16(0x0030)?;
                w.write_u64(*module_id)
            }
            Self::DescriptorSetLayoutCreated { layout_id } => {
                w.write_u16(0x0031)?;
                w.write_u64(*layout_id)
            }
            Self::DescriptorPoolCreated { pool_id } => {
                w.write_u16(0x0032)?;
                w.write_u64(*pool_id)
            }
            Self::DescriptorSetsAllocated { set_ids } => {
                w.write_u16(0x0033)?;
                w.write_vec(set_ids)
            }
            Self::PipelineLayoutCreated { layout_id } => {
                w.write_u16(0x0034)?;
                w.write_u64(*layout_id)
            }
            Self::PipelinesCreated { pipeline_ids } => {
                w.write_u16(0x0035)?;
                w.write_vec(pipeline_ids)
            }
            Self::RenderPassCreated { render_pass_id } => {
                w.write_u16(0x0040)?;
                w.write_u64(*render_pass_id)
            }
            Self::FramebufferCreated { framebuffer_id } => {
                w.write_u16(0x0041)?;
                w.write_u64(*framebuffer_id)
            }
            Self::FenceCreated { fence_id } => {
                w.write_u16(0x0050)?;
                w.write_u64(*fence_id)
            }
            Self::SemaphoreCreated { semaphore_id } => {
                w.write_u16(0x0051)?;
                w.write_u64(*semaphore_id)
            }
            Self::SemaphoreCounterValue { value } => {
                w.write_u16(0x0052)?;
                w.write_u64(*value)
            }
            Self::QueryPoolCreated { query_pool_id } => {
                w.write_u16(0x0053)?;
                w.write_u64(*query_pool_id)
            }
            Self::QueryPoolResults { result, data } => {
                w.write_u16(0x0054)?;
                w.write_i32(*result)?;
                w.write_bytes(data)
            }
            Self::SwapchainCreated {
                swapchain_id,
                image_ids,
            } => {
                w.write_u16(0x0070)?;
                w.write_u64(*swapchain_id)?;
                w.write_vec(image_ids)
            }
            Self::ImageAcquired {
                image_index,
                result,
            } => {
                w.write_u16(0x0071)?;
                w.write_u32(*image_index)?;
                w.write_i32(*result)
            }
            Self::PresentedReadback {
                width,
                height,
                stride,
                format,
                pixels,
            } => {
                w.write_u16(0x0072)?;
                w.write_u32(*width)?;
                w.write_u32(*height)?;
                w.write_u32(*stride)?;
                w.write_i32(*format)?;
                w.write_bytes(pixels)
            }
            Self::PresentedDirect { frame_id } => {
                w.write_u16(0x0073)?;
                w.write_u64(*frame_id)
            }
        }
    }

    fn decode_body(r: &mut BinReader<'_>) -> VkResult<Self> {
        let op = r.read_u16()?;
        match op {
            0x0000 => Ok(Self::Ok),
            0x0001 => Ok(Self::VkResult {
                result: r.read_i32()?,
            }),
            0xFFFF => Ok(Self::Error {
                vk_result: r.read_i32()?,
                message: r.read_str()?,
            }),
            0x0002 => Ok(Self::PhysicalDeviceInfo(Box::new(
                VkPhysicalDeviceInfo::decode_from(r)?,
            ))),
            0x0003 => Ok(Self::FormatProperties(VkFormatProperties::decode_from(r)?)),
            0x0010 => Ok(Self::MemoryAllocated {
                mem_id: r.read_u64()?,
            }),
            0x0011 => Ok(Self::MemoryData {
                data: r.read_bytes()?,
            }),
            0x0012 => Ok(Self::BufferCreated {
                buffer_id: r.read_u64()?,
            }),
            0x0013 => Ok(Self::MemoryRequirements(VkMemoryRequirements::decode_from(
                r,
            )?)),
            0x0020 => Ok(Self::ImageCreated {
                image_id: r.read_u64()?,
            }),
            0x0021 => Ok(Self::ImageViewCreated {
                view_id: r.read_u64()?,
            }),
            0x0022 => Ok(Self::SamplerCreated {
                sampler_id: r.read_u64()?,
            }),
            0x0030 => Ok(Self::ShaderModuleCreated {
                module_id: r.read_u64()?,
            }),
            0x0031 => Ok(Self::DescriptorSetLayoutCreated {
                layout_id: r.read_u64()?,
            }),
            0x0032 => Ok(Self::DescriptorPoolCreated {
                pool_id: r.read_u64()?,
            }),
            0x0033 => Ok(Self::DescriptorSetsAllocated {
                set_ids: r.read_vec()?,
            }),
            0x0034 => Ok(Self::PipelineLayoutCreated {
                layout_id: r.read_u64()?,
            }),
            0x0035 => Ok(Self::PipelinesCreated {
                pipeline_ids: r.read_vec()?,
            }),
            0x0040 => Ok(Self::RenderPassCreated {
                render_pass_id: r.read_u64()?,
            }),
            0x0041 => Ok(Self::FramebufferCreated {
                framebuffer_id: r.read_u64()?,
            }),
            0x0050 => Ok(Self::FenceCreated {
                fence_id: r.read_u64()?,
            }),
            0x0051 => Ok(Self::SemaphoreCreated {
                semaphore_id: r.read_u64()?,
            }),
            0x0052 => Ok(Self::SemaphoreCounterValue {
                value: r.read_u64()?,
            }),
            0x0053 => Ok(Self::QueryPoolCreated {
                query_pool_id: r.read_u64()?,
            }),
            0x0054 => Ok(Self::QueryPoolResults {
                result: r.read_i32()?,
                data: r.read_bytes()?,
            }),
            0x0070 => Ok(Self::SwapchainCreated {
                swapchain_id: r.read_u64()?,
                image_ids: r.read_vec()?,
            }),
            0x0071 => Ok(Self::ImageAcquired {
                image_index: r.read_u32()?,
                result: r.read_i32()?,
            }),
            0x0072 => Ok(Self::PresentedReadback {
                width: r.read_u32()?,
                height: r.read_u32()?,
                stride: r.read_u32()?,
                format: r.read_i32()?,
                pixels: r.read_bytes()?,
            }),
            0x0073 => Ok(Self::PresentedDirect {
                frame_id: r.read_u64()?,
            }),
            other => Err(VkCodecError::UnknownOpcode(other)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn roundtrip_req(req: &VkRpcReq) {
        let bytes = req.encode().expect("encode req");
        let decoded = VkRpcReq::decode(&bytes).expect("decode req");
        assert_eq!(&decoded, req);
    }

    fn roundtrip_resp(resp: &VkRpcResp) {
        let bytes = resp.encode().expect("encode resp");
        let decoded = VkRpcResp::decode(&bytes).expect("decode resp");
        assert_eq!(&decoded, resp);
    }

    #[test]
    fn msg_type_and_frame_roundtrip() {
        assert_eq!(MsgType::try_from(0x34).unwrap(), MsgType::GpuVkBinReq);
        assert_eq!(MsgType::try_from(0x35).unwrap(), MsgType::GpuVkBinResp);

        let req = VkRpcReq::GetPhysicalDeviceInfo { gpu_index: 2 };
        let frame = req.encode_frame(99).unwrap();
        let mut wire = Vec::new();
        frame.write_to(&mut wire).unwrap();
        let decoded_frame = Frame::read_from(&mut Cursor::new(&wire)).unwrap();
        assert_eq!(decoded_frame.msg_type, MsgType::GpuVkBinReq);
        assert_eq!(decoded_frame.seq, 99);
        assert_eq!(VkRpcReq::decode_frame(&decoded_frame).unwrap(), req);
        assert!(matches!(
            VkRpcResp::decode_frame(&decoded_frame),
            Err(VkCodecError::UnexpectedMsgType(MsgType::GpuVkBinReq))
        ));

        let resp = VkRpcResp::PresentedDirect { frame_id: 777 };
        let rframe = resp.encode_frame(99).unwrap();
        assert_eq!(VkRpcResp::decode_frame(&rframe).unwrap(), resp);
        assert!(matches!(
            VkRpcReq::decode_frame(&rframe),
            Err(VkCodecError::UnexpectedMsgType(MsgType::GpuVkBinResp))
        ));
    }

    #[test]
    fn roundtrip_device_queries() {
        roundtrip_req(&VkRpcReq::GetPhysicalDeviceInfo { gpu_index: 0 });
        roundtrip_req(&VkRpcReq::GetPhysicalDeviceFormatProperties {
            gpu_index: 0,
            format: 50,
        });

        let mut info = VkPhysicalDeviceInfo::default();
        info.properties.api_version = (1 << 22) | (3 << 12) | 275;
        info.properties.vendor_id = 0x10DE;
        info.properties.device_id = 0x2230;
        info.properties.device_type = 2;
        info.properties.device_name = "NVIDIA RTX A5000".into();
        info.properties.pipeline_cache_uuid = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        info.properties.limits.max_image_dimension2_d = 32768;
        info.properties.limits.max_compute_work_group_count = [2147483647, 65535, 65535];
        info.properties.limits.min_memory_map_alignment = 64;
        info.properties.limits.timestamp_compute_and_graphics = true;
        info.properties.limits.timestamp_period = 1.0;
        info.properties.limits.viewport_bounds_range = [-65536.0, 65535.0];
        info.properties.limits.non_coherent_atom_size = 64;
        info.features.sampler_anisotropy = true;
        info.features.shader_int64 = true;
        info.features11.storage_buffer16_bit_access = true;
        info.features12.timeline_semaphore = true;
        info.features12.buffer_device_address = false;
        info.features13.dynamic_rendering = true;
        info.features13.synchronization2 = true;
        info.queue_families.push(VkQueueFamilyProperties {
            queue_flags: 0xF,
            queue_count: 16,
            timestamp_valid_bits: 64,
            min_image_transfer_granularity: VkExtent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
        });
        info.memory_properties.memory_types.push(VkMemoryType {
            property_flags: 0x1,
            heap_index: 0,
        });
        info.memory_properties.memory_heaps.push(VkMemoryHeap {
            size: 24 * 1024 * 1024 * 1024,
            flags: 0x1,
        });
        info.format_properties.push(VkFormatPropertiesEntry {
            format: 50,
            properties: VkFormatProperties {
                linear_tiling_features: 0x1,
                optimal_tiling_features: 0xFFFF,
                buffer_features: 0,
            },
        });
        info.supported_extensions.push(VkExtensionProperties {
            extension_name: "VK_KHR_swapchain".into(),
            spec_version: 70,
        });
        info.driver_properties = VkPhysicalDeviceDriverProperties {
            driver_id: 4,
            driver_name: "NVIDIA".into(),
            driver_info: "550.54.14".into(),
            conformance_version: [1, 3, 7, 2],
        };
        info.subgroup_properties = VkPhysicalDeviceSubgroupProperties {
            subgroup_size: 32,
            supported_stages: 0x3F,
            supported_operations: 0x1FF,
            quad_operations_in_all_stages: true,
        };
        roundtrip_resp(&VkRpcResp::PhysicalDeviceInfo(Box::new(info)));
        roundtrip_resp(&VkRpcResp::FormatProperties(VkFormatProperties {
            linear_tiling_features: 1,
            optimal_tiling_features: 2,
            buffer_features: 3,
        }));
    }

    #[test]
    fn roundtrip_memory_buffers_images_samplers() {
        let raw_data: Vec<u8> = (0..1024).map(|i| (i * 31) as u8).collect();
        let reqs = vec![
            VkRpcReq::AllocateMemory {
                context_id: 1,
                size: 1 << 20,
                memory_type_index: 2,
            },
            VkRpcReq::FreeMemory {
                context_id: 1,
                mem_id: 42,
            },
            VkRpcReq::FlushMemory {
                context_id: 1,
                mem_id: 42,
                offset: 256,
                data: raw_data.clone(),
            },
            VkRpcReq::InvalidateMemory {
                context_id: 1,
                mem_id: 42,
                offset: 256,
                size: 1024,
            },
            VkRpcReq::CreateBuffer {
                context_id: 1,
                flags: 0,
                size: 4096,
                usage: 0x80,
                sharing_mode: 1,
                queue_family_indices: vec![0, 2],
            },
            VkRpcReq::DestroyBuffer {
                context_id: 1,
                buffer_id: 10,
            },
            VkRpcReq::GetBufferMemoryRequirements {
                context_id: 1,
                buffer_id: 10,
            },
            VkRpcReq::BindBufferMemory {
                context_id: 1,
                buffer_id: 10,
                mem_id: 42,
                memory_offset: 0,
            },
            VkRpcReq::CreateImage {
                context_id: 1,
                flags: 0,
                image_type: 1,
                format: 44,
                extent: VkExtent3D {
                    width: 500,
                    height: 500,
                    depth: 1,
                },
                mip_levels: 1,
                array_layers: 1,
                samples: 1,
                tiling: 0,
                usage: 0x11,
                sharing_mode: 0,
                queue_family_indices: vec![],
                initial_layout: 0,
            },
            VkRpcReq::DestroyImage {
                context_id: 1,
                image_id: 20,
            },
            VkRpcReq::GetImageMemoryRequirements {
                context_id: 1,
                image_id: 20,
            },
            VkRpcReq::BindImageMemory {
                context_id: 1,
                image_id: 20,
                mem_id: 42,
                memory_offset: 4096,
            },
            VkRpcReq::CreateImageView {
                context_id: 1,
                flags: 0,
                image_id: 20,
                view_type: 1,
                format: 44,
                components: VkComponentMapping::default(),
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: 1,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            },
            VkRpcReq::DestroyImageView {
                context_id: 1,
                view_id: 21,
            },
            VkRpcReq::CreateSampler {
                context_id: 1,
                flags: 0,
                mag_filter: 1,
                min_filter: 1,
                mipmap_mode: 1,
                address_mode_u: 0,
                address_mode_v: 0,
                address_mode_w: 0,
                mip_lod_bias: -0.5,
                anisotropy_enable: true,
                max_anisotropy: 16.0,
                compare_enable: false,
                compare_op: 0,
                min_lod: 0.0,
                max_lod: 1000.0,
                border_color: 3,
                unnormalized_coordinates: false,
            },
            VkRpcReq::DestroySampler {
                context_id: 1,
                sampler_id: 30,
            },
        ];
        for r in &reqs {
            roundtrip_req(r);
        }

        // Verify FlushMemory encodes raw bytes with tiny header overhead (no JSON inflation).
        let encoded_flush = reqs[2].encode().unwrap();
        assert_eq!(encoded_flush.len(), 1 + 2 + 8 + 8 + 8 + 4 + raw_data.len());

        roundtrip_resp(&VkRpcResp::MemoryAllocated { mem_id: 42 });
        roundtrip_resp(&VkRpcResp::MemoryData { data: raw_data });
        roundtrip_resp(&VkRpcResp::BufferCreated { buffer_id: 10 });
        roundtrip_resp(&VkRpcResp::MemoryRequirements(VkMemoryRequirements {
            size: 4096,
            alignment: 256,
            memory_type_bits: 0b101,
        }));
        roundtrip_resp(&VkRpcResp::ImageCreated { image_id: 20 });
        roundtrip_resp(&VkRpcResp::ImageViewCreated { view_id: 21 });
        roundtrip_resp(&VkRpcResp::SamplerCreated { sampler_id: 30 });
    }

    #[test]
    fn roundtrip_shaders_descriptors_pipelines_renderpass() {
        let mut spirv = Vec::new();
        spirv.extend_from_slice(&SPIRV_MAGIC.to_le_bytes());
        spirv.extend_from_slice(&0x0001_0300u32.to_le_bytes());

        let stage = VkPipelineShaderStageCreateInfo {
            flags: 0,
            stage: 0x20,
            module_id: 50,
            entry_point: "main".into(),
            specialization_info: Some(VkSpecializationInfo {
                map_entries: vec![VkSpecializationMapEntry {
                    constant_id: 0,
                    offset: 0,
                    size: 4,
                }],
                data: 64u32.to_le_bytes().to_vec(),
            }),
        };

        let gfx = VkGraphicsPipelineCreateInfo {
            flags: 0,
            stages: vec![stage.clone()],
            vertex_input: VkPipelineVertexInputState {
                bindings: vec![VkVertexInputBindingDescription {
                    binding: 0,
                    stride: 16,
                    input_rate: 0,
                }],
                attributes: vec![VkVertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: 106,
                    offset: 0,
                }],
            },
            input_assembly: VkPipelineInputAssemblyState {
                topology: 3,
                primitive_restart_enable: false,
            },
            tessellation_patch_control_points: Some(3),
            viewport_state: Some(VkPipelineViewportState {
                viewports: vec![VkViewport {
                    x: 0.0,
                    y: 0.0,
                    width: 800.0,
                    height: 600.0,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
                viewport_count: 1,
                scissors: vec![VkRect2D {
                    offset: VkOffset2D { x: 0, y: 0 },
                    extent: VkExtent2D {
                        width: 800,
                        height: 600,
                    },
                }],
                scissor_count: 1,
            }),
            rasterization: VkPipelineRasterizationState {
                line_width: 1.0,
                cull_mode: 2,
                ..Default::default()
            },
            multisample: Some(VkPipelineMultisampleState {
                rasterization_samples: 1,
                sample_mask: vec![u32::MAX],
                ..Default::default()
            }),
            depth_stencil: Some(VkPipelineDepthStencilState {
                depth_test_enable: true,
                depth_write_enable: true,
                depth_compare_op: 1,
                max_depth_bounds: 1.0,
                ..Default::default()
            }),
            color_blend: Some(VkPipelineColorBlendState {
                attachments: vec![VkPipelineColorBlendAttachmentState {
                    color_write_mask: 0xF,
                    ..Default::default()
                }],
                blend_constants: [0.0, 0.0, 0.0, 1.0],
                ..Default::default()
            }),
            dynamic_states: vec![0, 1],
            layout_id: 60,
            render_pass_id: 0,
            subpass: 0,
            base_pipeline_id: 0,
            base_pipeline_index: -1,
            rendering_info: Some(VkPipelineRenderingCreateInfo {
                view_mask: 0,
                color_attachment_formats: vec![50],
                depth_attachment_format: 126,
                stencil_attachment_format: 0,
            }),
        };

        let reqs = vec![
            VkRpcReq::CreateShaderModule {
                context_id: 1,
                code: spirv,
            },
            VkRpcReq::DestroyShaderModule {
                context_id: 1,
                module_id: 50,
            },
            VkRpcReq::CreateDescriptorSetLayout {
                context_id: 1,
                flags: 0,
                bindings: vec![VkDescriptorSetLayoutBinding {
                    binding: 0,
                    descriptor_type: 7,
                    descriptor_count: 1,
                    stage_flags: 0x20,
                    immutable_samplers: vec![],
                }],
            },
            VkRpcReq::DestroyDescriptorSetLayout {
                context_id: 1,
                layout_id: 51,
            },
            VkRpcReq::CreateDescriptorPool {
                context_id: 1,
                flags: 1,
                max_sets: 16,
                pool_sizes: vec![VkDescriptorPoolSize {
                    descriptor_type: 7,
                    descriptor_count: 32,
                }],
            },
            VkRpcReq::DestroyDescriptorPool {
                context_id: 1,
                pool_id: 52,
            },
            VkRpcReq::ResetDescriptorPool {
                context_id: 1,
                pool_id: 52,
                flags: 0,
            },
            VkRpcReq::AllocateDescriptorSets {
                context_id: 1,
                pool_id: 52,
                set_layout_ids: vec![51, 51],
            },
            VkRpcReq::FreeDescriptorSets {
                context_id: 1,
                pool_id: 52,
                set_ids: vec![53],
            },
            VkRpcReq::UpdateDescriptorSets {
                context_id: 1,
                writes: vec![VkWriteDescriptorSet {
                    dst_set: 53,
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_type: 7,
                    image_info: vec![VkDescriptorImageInfo {
                        sampler_id: 30,
                        image_view_id: 21,
                        image_layout: 5,
                    }],
                    buffer_info: vec![VkDescriptorBufferInfo {
                        buffer_id: 10,
                        offset: 0,
                        range: u64::MAX,
                    }],
                    texel_buffer_views: vec![],
                }],
                copies: vec![VkCopyDescriptorSet {
                    src_set: 53,
                    src_binding: 0,
                    src_array_element: 0,
                    dst_set: 54,
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_count: 1,
                }],
            },
            VkRpcReq::CreatePipelineLayout {
                context_id: 1,
                flags: 0,
                set_layout_ids: vec![51],
                push_constant_ranges: vec![VkPushConstantRange {
                    stage_flags: 0x20,
                    offset: 0,
                    size: 16,
                }],
            },
            VkRpcReq::DestroyPipelineLayout {
                context_id: 1,
                layout_id: 60,
            },
            VkRpcReq::CreateComputePipelines {
                context_id: 1,
                create_infos: vec![VkComputePipelineCreateInfo {
                    flags: 0,
                    stage,
                    layout_id: 60,
                    base_pipeline_id: 0,
                    base_pipeline_index: -1,
                }],
            },
            VkRpcReq::CreateGraphicsPipelines {
                context_id: 1,
                create_infos: vec![gfx],
            },
            VkRpcReq::DestroyPipeline {
                context_id: 1,
                pipeline_id: 70,
            },
            VkRpcReq::CreateRenderPass {
                context_id: 1,
                flags: 0,
                attachments: vec![VkAttachmentDescription {
                    flags: 0,
                    format: 50,
                    samples: 1,
                    load_op: 1,
                    store_op: 0,
                    stencil_load_op: 2,
                    stencil_store_op: 1,
                    initial_layout: 0,
                    final_layout: 1000001002,
                }],
                subpasses: vec![VkSubpassDescription {
                    flags: 0,
                    pipeline_bind_point: 0,
                    input_attachments: vec![],
                    color_attachments: vec![VkAttachmentReference {
                        attachment: 0,
                        layout: 2,
                    }],
                    resolve_attachments: vec![],
                    depth_stencil_attachment: None,
                    preserve_attachments: vec![],
                }],
                dependencies: vec![VkSubpassDependency {
                    src_subpass: u32::MAX,
                    dst_subpass: 0,
                    src_stage_mask: 0x400,
                    dst_stage_mask: 0x400,
                    src_access_mask: 0,
                    dst_access_mask: 0x100,
                    dependency_flags: 0,
                }],
            },
            VkRpcReq::DestroyRenderPass {
                context_id: 1,
                render_pass_id: 80,
            },
            VkRpcReq::CreateFramebuffer {
                context_id: 1,
                flags: 0,
                render_pass_id: 80,
                attachment_view_ids: vec![21],
                width: 500,
                height: 500,
                layers: 1,
            },
            VkRpcReq::DestroyFramebuffer {
                context_id: 1,
                framebuffer_id: 81,
            },
        ];
        for r in &reqs {
            roundtrip_req(r);
        }

        roundtrip_resp(&VkRpcResp::ShaderModuleCreated { module_id: 50 });
        roundtrip_resp(&VkRpcResp::DescriptorSetLayoutCreated { layout_id: 51 });
        roundtrip_resp(&VkRpcResp::DescriptorPoolCreated { pool_id: 52 });
        roundtrip_resp(&VkRpcResp::DescriptorSetsAllocated {
            set_ids: vec![53, 54],
        });
        roundtrip_resp(&VkRpcResp::PipelineLayoutCreated { layout_id: 60 });
        roundtrip_resp(&VkRpcResp::PipelinesCreated {
            pipeline_ids: vec![70],
        });
        roundtrip_resp(&VkRpcResp::RenderPassCreated { render_pass_id: 80 });
        roundtrip_resp(&VkRpcResp::FramebufferCreated { framebuffer_id: 81 });
    }

    #[test]
    fn roundtrip_sync_queries_and_wsi() {
        let reqs = vec![
            VkRpcReq::CreateFence {
                context_id: 1,
                signaled: true,
            },
            VkRpcReq::DestroyFence {
                context_id: 1,
                fence_id: 100,
            },
            VkRpcReq::WaitForFences {
                context_id: 1,
                fence_ids: vec![100, 101],
                wait_all: true,
                timeout_ns: u64::MAX,
            },
            VkRpcReq::ResetFences {
                context_id: 1,
                fence_ids: vec![100],
            },
            VkRpcReq::GetFenceStatus {
                context_id: 1,
                fence_id: 100,
            },
            VkRpcReq::CreateSemaphore {
                context_id: 1,
                initial_timeline: None,
            },
            VkRpcReq::CreateSemaphore {
                context_id: 1,
                initial_timeline: Some(7),
            },
            VkRpcReq::DestroySemaphore {
                context_id: 1,
                semaphore_id: 110,
            },
            VkRpcReq::GetSemaphoreCounterValue {
                context_id: 1,
                semaphore_id: 110,
            },
            VkRpcReq::WaitSemaphores {
                context_id: 1,
                flags: 0,
                semaphore_ids: vec![110],
                values: vec![8],
                timeout_ns: 1_000_000,
            },
            VkRpcReq::SignalSemaphore {
                context_id: 1,
                semaphore_id: 110,
                value: 9,
            },
            VkRpcReq::CreateQueryPool {
                context_id: 1,
                flags: 0,
                query_type: 2,
                query_count: 64,
                pipeline_statistics: 0,
            },
            VkRpcReq::DestroyQueryPool {
                context_id: 1,
                query_pool_id: 120,
            },
            VkRpcReq::GetQueryPoolResults {
                context_id: 1,
                query_pool_id: 120,
                first_query: 0,
                query_count: 2,
                data_size: 16,
                stride: 8,
                flags: 1,
            },
            VkRpcReq::QueueWaitIdle {
                context_id: 1,
                queue_family: 0,
                queue_index: 0,
            },
            VkRpcReq::DeviceWaitIdle { context_id: 1 },
            VkRpcReq::CreateSwapchain {
                context_id: 1,
                width: 500,
                height: 500,
                format: 50,
                image_count: 3,
                present_mode: 2,
            },
            VkRpcReq::DestroySwapchain {
                context_id: 1,
                swapchain_id: 200,
            },
            VkRpcReq::AcquireNextImage {
                context_id: 1,
                swapchain_id: 200,
                timeout_ns: u64::MAX,
                semaphore_id: 110,
                fence_id: 100,
            },
            VkRpcReq::PresentSwapchain {
                context_id: 1,
                swapchain_id: 200,
                image_index: 1,
                wait_semaphores: vec![110],
                mode: PresentMode::ReadbackLinear,
            },
            VkRpcReq::PresentSwapchain {
                context_id: 1,
                swapchain_id: 200,
                image_index: 2,
                wait_semaphores: vec![],
                mode: PresentMode::DirectStream,
            },
        ];
        for r in &reqs {
            roundtrip_req(r);
        }

        roundtrip_resp(&VkRpcResp::Ok);
        roundtrip_resp(&VkRpcResp::VkResult { result: 2 });
        roundtrip_resp(&VkRpcResp::Error {
            vk_result: -2,
            message: "VRAM quota exceeded".into(),
        });
        roundtrip_resp(&VkRpcResp::FenceCreated { fence_id: 100 });
        roundtrip_resp(&VkRpcResp::SemaphoreCreated { semaphore_id: 110 });
        roundtrip_resp(&VkRpcResp::SemaphoreCounterValue { value: 42 });
        roundtrip_resp(&VkRpcResp::QueryPoolCreated { query_pool_id: 120 });
        roundtrip_resp(&VkRpcResp::QueryPoolResults {
            result: 0,
            data: vec![1, 2, 3, 4, 5, 6, 7, 8],
        });
        roundtrip_resp(&VkRpcResp::SwapchainCreated {
            swapchain_id: 200,
            image_ids: vec![201, 202, 203],
        });
        roundtrip_resp(&VkRpcResp::ImageAcquired {
            image_index: 1,
            result: 0,
        });
        roundtrip_resp(&VkRpcResp::PresentedReadback {
            width: 500,
            height: 500,
            stride: 2000,
            format: 50,
            pixels: vec![0xAB; 500 * 500 * 4],
        });
    }

    #[test]
    fn roundtrip_all_40_vk_commands_in_queue_submit() {
        let sub_layers = VkImageSubresourceLayers {
            aspect_mask: 1,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let sub_range = VkImageSubresourceRange {
            aspect_mask: 1,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let rect = VkRect2D {
            offset: VkOffset2D { x: 0, y: 0 },
            extent: VkExtent2D {
                width: 64,
                height: 64,
            },
        };
        let commands = vec![
            VkCmd::BindPipeline {
                pipeline_bind_point: 1,
                pipeline_id: 70,
            },
            VkCmd::BindDescriptorSets {
                pipeline_bind_point: 1,
                layout_id: 60,
                first_set: 0,
                descriptor_set_ids: vec![53],
                dynamic_offsets: vec![256],
            },
            VkCmd::PushConstants {
                layout_id: 60,
                stage_flags: 0x20,
                offset: 0,
                data: vec![1, 2, 3, 4],
            },
            VkCmd::Dispatch {
                group_count_x: 16,
                group_count_y: 1,
                group_count_z: 1,
            },
            VkCmd::DispatchIndirect {
                buffer_id: 10,
                offset: 0,
            },
            VkCmd::CopyBuffer {
                src_buffer_id: 10,
                dst_buffer_id: 11,
                regions: vec![VkBufferCopy {
                    src_offset: 0,
                    dst_offset: 64,
                    size: 128,
                }],
            },
            VkCmd::FillBuffer {
                dst_buffer_id: 10,
                dst_offset: 0,
                size: 256,
                data: 0xDEAD_BEEF,
            },
            VkCmd::UpdateBuffer {
                dst_buffer_id: 10,
                dst_offset: 4,
                data: vec![9, 8, 7, 6],
            },
            VkCmd::CopyBufferToImage {
                src_buffer_id: 10,
                dst_image_id: 20,
                dst_image_layout: 7,
                regions: vec![VkBufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: sub_layers,
                    image_offset: VkOffset3D::default(),
                    image_extent: VkExtent3D {
                        width: 64,
                        height: 64,
                        depth: 1,
                    },
                }],
            },
            VkCmd::CopyImageToBuffer {
                src_image_id: 20,
                src_image_layout: 6,
                dst_buffer_id: 10,
                regions: vec![],
            },
            VkCmd::CopyImage {
                src_image_id: 20,
                src_image_layout: 6,
                dst_image_id: 22,
                dst_image_layout: 7,
                regions: vec![VkImageCopy {
                    src_subresource: sub_layers,
                    src_offset: VkOffset3D::default(),
                    dst_subresource: sub_layers,
                    dst_offset: VkOffset3D::default(),
                    extent: VkExtent3D {
                        width: 64,
                        height: 64,
                        depth: 1,
                    },
                }],
            },
            VkCmd::BlitImage {
                src_image_id: 20,
                src_image_layout: 6,
                dst_image_id: 22,
                dst_image_layout: 7,
                regions: vec![VkImageBlit {
                    src_subresource: sub_layers,
                    src_offsets: [
                        VkOffset3D::default(),
                        VkOffset3D {
                            x: 64,
                            y: 64,
                            z: 1,
                        },
                    ],
                    dst_subresource: sub_layers,
                    dst_offsets: [
                        VkOffset3D::default(),
                        VkOffset3D {
                            x: 32,
                            y: 32,
                            z: 1,
                        },
                    ],
                }],
                filter: 1,
            },
            VkCmd::ClearColorImage {
                image_id: 20,
                image_layout: 7,
                color: VkClearColorValue::from_f32([0.2, 0.4, 0.6, 1.0]),
                ranges: vec![sub_range],
            },
            VkCmd::ClearDepthStencilImage {
                image_id: 23,
                image_layout: 7,
                depth_stencil: VkClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
                ranges: vec![sub_range],
            },
            VkCmd::PipelineBarrier {
                src_stage_mask: 0x800,
                dst_stage_mask: 0x1000,
                dependency_flags: 0,
                memory_barriers: vec![VkMemoryBarrier {
                    src_stage_mask: 0x800,
                    src_access_mask: 0x40,
                    dst_stage_mask: 0x1000,
                    dst_access_mask: 0x20,
                }],
                buffer_memory_barriers: vec![VkBufferMemoryBarrier {
                    buffer_id: 10,
                    size: u64::MAX,
                    ..Default::default()
                }],
                image_memory_barriers: vec![VkImageMemoryBarrier {
                    image_id: 20,
                    old_layout: 0,
                    new_layout: 7,
                    subresource_range: sub_range,
                    ..Default::default()
                }],
            },
            VkCmd::BeginRenderPass {
                render_pass_id: 80,
                framebuffer_id: 81,
                render_area: rect,
                clear_values: vec![
                    VkClearValue::Color(VkClearColorValue::from_f32([0.0, 0.0, 0.0, 1.0])),
                    VkClearValue::DepthStencil(VkClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    }),
                ],
                contents: 0,
            },
            VkCmd::NextSubpass { contents: 0 },
            VkCmd::EndRenderPass,
            VkCmd::BeginRendering {
                flags: 0,
                render_area: rect,
                layer_count: 1,
                view_mask: 0,
                color_attachments: vec![VkRenderingAttachmentInfo {
                    image_view_id: 21,
                    image_layout: 2,
                    resolve_mode: 0,
                    resolve_image_view_id: 0,
                    resolve_image_layout: 0,
                    load_op: 1,
                    store_op: 0,
                    clear_value: VkClearValue::Color(VkClearColorValue::from_f32([
                        1.0, 0.0, 0.0, 1.0,
                    ])),
                }],
                depth_attachment: None,
                stencil_attachment: None,
            },
            VkCmd::EndRendering,
            VkCmd::BindVertexBuffers {
                first_binding: 0,
                buffer_ids: vec![10],
                offsets: vec![0],
            },
            VkCmd::BindIndexBuffer {
                buffer_id: 11,
                offset: 0,
                index_type: 1,
            },
            VkCmd::Draw {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            VkCmd::DrawIndexed {
                index_count: 6,
                instance_count: 1,
                first_index: 0,
                vertex_offset: -1,
                first_instance: 0,
            },
            VkCmd::DrawIndirect {
                buffer_id: 10,
                offset: 0,
                draw_count: 1,
                stride: 16,
            },
            VkCmd::DrawIndexedIndirect {
                buffer_id: 10,
                offset: 0,
                draw_count: 1,
                stride: 20,
            },
            VkCmd::SetViewport {
                first_viewport: 0,
                viewports: vec![VkViewport {
                    x: 0.0,
                    y: 0.0,
                    width: 64.0,
                    height: 64.0,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            },
            VkCmd::SetScissor {
                first_scissor: 0,
                scissors: vec![rect],
            },
            VkCmd::SetBlendConstants {
                constants: [0.1, 0.2, 0.3, 0.4],
            },
            VkCmd::SetLineWidth { line_width: 2.5 },
            VkCmd::SetCullMode { cull_mode: 2 },
            VkCmd::SetFrontFace { front_face: 1 },
            VkCmd::SetPrimitiveTopology {
                primitive_topology: 3,
            },
            VkCmd::SetDepthTestEnable { enable: true },
            VkCmd::SetDepthWriteEnable { enable: false },
            VkCmd::SetDepthCompareOp { compare_op: 3 },
            VkCmd::ResetQueryPool {
                query_pool_id: 120,
                first_query: 0,
                query_count: 2,
            },
            VkCmd::BeginQuery {
                query_pool_id: 120,
                query: 0,
                flags: 0,
            },
            VkCmd::EndQuery {
                query_pool_id: 120,
                query: 0,
            },
            VkCmd::WriteTimestamp {
                pipeline_stage: 0x2000,
                query_pool_id: 120,
                query: 1,
            },
        ];
        assert_eq!(commands.len(), 40);

        roundtrip_req(&VkRpcReq::QueueSubmit {
            context_id: 1,
            queue_family: 0,
            queue_index: 0,
            wait_semaphores: vec![VkSemaphoreSubmit {
                semaphore_id: 110,
                value: 1,
                stage_mask: 0x800,
            }],
            signal_semaphores: vec![VkSemaphoreSubmit {
                semaphore_id: 111,
                value: 2,
                stage_mask: 0x1000,
            }],
            fence_id: 100,
            commands,
        });
    }

    #[test]
    fn rejects_invalid_spirv_and_malformed_inputs() {
        // Empty and non-4-byte-aligned SPIR-V rejected on encode
        assert_eq!(
            VkRpcReq::CreateShaderModule {
                context_id: 1,
                code: vec![],
            }
            .encode(),
            Err(VkCodecError::InvalidSpirvLength(0))
        );
        assert_eq!(
            VkRpcReq::CreateShaderModule {
                context_id: 1,
                code: vec![1, 2, 3],
            }
            .encode(),
            Err(VkCodecError::InvalidSpirvLength(3))
        );

        // Non-4-byte-aligned SPIR-V rejected on decode
        let mut bad_spirv = vec![VK_RPC_VERSION, 0x30, 0x00];
        bad_spirv.extend_from_slice(&1u64.to_le_bytes());
        bad_spirv.extend_from_slice(&3u32.to_le_bytes());
        bad_spirv.extend_from_slice(&[1, 2, 3]);
        assert_eq!(
            VkRpcReq::decode(&bad_spirv),
            Err(VkCodecError::InvalidSpirvLength(3))
        );

        // Empty, bad version, unknown opcode
        assert!(matches!(
            VkRpcReq::decode(&[]),
            Err(VkCodecError::UnexpectedEof { .. })
        ));
        assert_eq!(
            VkRpcReq::decode(&[99, 0x01, 0x00]),
            Err(VkCodecError::UnsupportedVersion(99))
        );
        assert_eq!(
            VkRpcReq::decode(&[VK_RPC_VERSION, 0xEE, 0xEE]),
            Err(VkCodecError::UnknownOpcode(0xEEEE))
        );
        assert_eq!(
            VkRpcResp::decode(&[VK_RPC_VERSION, 0xEE, 0xEE]),
            Err(VkCodecError::UnknownOpcode(0xEEEE))
        );

        // Truncation of every prefix of a valid encoded message must fail cleanly
        let valid = VkRpcReq::AllocateMemory {
            context_id: 5,
            size: 1234,
            memory_type_index: 1,
        }
        .encode()
        .unwrap();
        for cut in 0..valid.len() {
            assert!(VkRpcReq::decode(&valid[..cut]).is_err());
        }

        // Trailing bytes rejected
        let mut trailing = valid.clone();
        trailing.push(0);
        assert_eq!(
            VkRpcReq::decode(&trailing),
            Err(VkCodecError::TrailingBytes(1))
        );

        // OOM bomb: u32::MAX vec count in a tiny payload must fail without allocating
        let mut oom_vec = vec![VK_RPC_VERSION, 0x53, 0x00]; // ResetFences
        oom_vec.extend_from_slice(&1u64.to_le_bytes());
        oom_vec.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            VkRpcReq::decode(&oom_vec),
            Err(VkCodecError::VecTooLong(u32::MAX as usize))
        );

        // OOM bomb: vec count within MAX_VEC_LEN but larger than remaining bytes
        let mut eof_vec = vec![VK_RPC_VERSION, 0x53, 0x00];
        eof_vec.extend_from_slice(&1u64.to_le_bytes());
        eof_vec.extend_from_slice(&500_000u32.to_le_bytes());
        assert!(matches!(
            VkRpcReq::decode(&eof_vec),
            Err(VkCodecError::UnexpectedEof { .. })
        ));

        // OOM bomb: oversized raw byte length in FlushMemory
        let mut oom_bytes = vec![VK_RPC_VERSION, 0x12, 0x00];
        oom_bytes.extend_from_slice(&1u64.to_le_bytes());
        oom_bytes.extend_from_slice(&2u64.to_le_bytes());
        oom_bytes.extend_from_slice(&0u64.to_le_bytes());
        oom_bytes.extend_from_slice(&((MAX_PAYLOAD_LEN + 1) as u32).to_le_bytes());
        assert_eq!(
            VkRpcReq::decode(&oom_bytes),
            Err(VkCodecError::PayloadTooLarge(MAX_PAYLOAD_LEN + 1))
        );

        // Invalid bool byte
        let mut bad_bool = vec![VK_RPC_VERSION, 0x50, 0x00]; // CreateFence
        bad_bool.extend_from_slice(&1u64.to_le_bytes());
        bad_bool.push(2);
        assert_eq!(
            VkRpcReq::decode(&bad_bool),
            Err(VkCodecError::InvalidBool(2))
        );

        // Invalid UTF-8 in Error message
        let mut bad_utf8 = vec![VK_RPC_VERSION, 0xFF, 0xFF];
        bad_utf8.extend_from_slice(&(-1i32).to_le_bytes());
        bad_utf8.extend_from_slice(&2u32.to_le_bytes());
        bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
        assert_eq!(
            VkRpcResp::decode(&bad_utf8),
            Err(VkCodecError::InvalidUtf8)
        );

        // Oversized payload on encode
        let mut w = BinWriter::new();
        assert_eq!(
            w.write_bytes(&vec![0u8; MAX_PAYLOAD_LEN]),
            Err(VkCodecError::PayloadTooLarge(MAX_PAYLOAD_LEN + 4))
        );
    }

    #[test]
    fn clear_color_f32_roundtrip() {
        let c = VkClearColorValue::from_f32([0.25, 0.5, 0.75, 1.0]);
        assert_eq!(c.as_f32(), [0.25, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn vk_resp_errors_frame_mismatch_and_invalid_discriminants() {
        // Unsupported response version
        assert_eq!(
            VkRpcResp::decode(&[VK_RPC_VERSION + 5, 0x00, 0x00]),
            Err(VkCodecError::UnsupportedVersion(VK_RPC_VERSION + 5))
        );

        // Wrong frame MsgType rejected for both Req and Resp
        let ping = Frame::new(MsgType::Ping, 1, vec![]);
        assert_eq!(
            VkRpcReq::decode_frame(&ping),
            Err(VkCodecError::UnexpectedMsgType(MsgType::Ping))
        );
        assert_eq!(
            VkRpcResp::decode_frame(&ping),
            Err(VkCodecError::UnexpectedMsgType(MsgType::Ping))
        );

        // Every prefix truncation and trailing byte rejected for VkRpcResp
        let resp_bytes = VkRpcResp::MemoryRequirements(VkMemoryRequirements {
            size: 4096,
            alignment: 256,
            memory_type_bits: 0b101,
        })
        .encode()
        .unwrap();
        for cut in 0..resp_bytes.len() {
            assert!(VkRpcResp::decode(&resp_bytes[..cut]).is_err());
        }
        let mut trail = resp_bytes;
        trail.push(0x42);
        assert_eq!(
            VkRpcResp::decode(&trail),
            Err(VkCodecError::TrailingBytes(1))
        );

        // Invalid discriminants for PresentMode and VkClearValue
        let mut r = BinReader::new(&[7u8]).unwrap();
        assert_eq!(
            PresentMode::decode_from(&mut r),
            Err(VkCodecError::InvalidDiscriminant {
                kind: "PresentMode",
                value: 7,
            })
        );
        let mut r2 = BinReader::new(&[9u8]).unwrap();
        assert_eq!(
            VkClearValue::decode_from(&mut r2),
            Err(VkCodecError::InvalidDiscriminant {
                kind: "VkClearValue",
                value: 9,
            })
        );

        // Unknown VkCmd discriminant inside QueueSubmit
        let bad_cmd = [0xEFu8];
        let mut r3 = BinReader::new(&bad_cmd).unwrap();
        assert_eq!(
            VkCmd::decode_from(&mut r3),
            Err(VkCodecError::InvalidDiscriminant {
                kind: "VkCmd",
                value: 0xEF,
            })
        );
    }
}
