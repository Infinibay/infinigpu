//! Zero-PCIe GPU-resident hardware video encoding for HPRS swapchain frames.
//!
//! Architecture:
//! - [`GpuDirectEncoder`] is a multi-vendor frame-sink abstraction ready for NVIDIA CUDA+NVENC
//!   today and AMD/Intel VA-API PRIME2 / Vulkan Video direct sinks tomorrow.
//! - [`CudaDirectNvenc`] uses `rusty_nvenc::abi` (compile-time layout-verified NVENC API 12.1)
//!   bound to a dedicated CUDA stream via `nvEncSetIOCudaStreams`:
//!   - **1:1 `Bgra8` / `Rgba8` fast path**: registers the imported Vulkan `CUarray` directly via
//!     `NV_ENC_INPUT_RESOURCE_TYPE_CUDAARRAY` (`ARGB` / `ABGR`) with weak-pointer registration
//!     caching (zero ABA/UAF risk, zero PCIe traffic).
//!   - **Cross-resolution / HDR / 10-bit path** (e.g. `2560×1440 -> 1920×1080`, `Rgb10A2`,
//!     `Rgba16F`): launches the GPU-resident PTX 7.0 bilinear + BT.709/HDR->NV12 kernel into a
//!     persistent pitched VRAM `CUdeviceptr` (`NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR`, `NV12`)
//!     and signals the Vulkan timeline semaphore **immediately after the PTX pass** so the guest
//!     swapchain slot is released before NVENC finishes encoding.

use std::ffi::c_void;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use infinigpu_proto::VideoCodec;
use log::{debug, info, warn};
use rusty_nvenc::abi::{
    self, Zeroed, NVENCAPI_VERSION, NVENCSTATUS, NVENC_INFINITE_GOPLENGTH, NV_ENC_BUFFER_FORMAT,
    NV_ENC_BUFFER_FORMAT_ABGR, NV_ENC_BUFFER_FORMAT_ARGB, NV_ENC_BUFFER_FORMAT_NV12,
    NV_ENC_BUFFER_FORMAT_UNDEFINED, NV_ENC_CONFIG, NV_ENC_CONFIG_H264, NV_ENC_CONFIG_HEVC,
    NV_ENC_CONFIG_VER, NV_ENC_CREATE_BITSTREAM_BUFFER, NV_ENC_CREATE_BITSTREAM_BUFFER_VER,
    NV_ENC_DEVICE_TYPE_CUDA, NV_ENC_INITIALIZE_PARAMS, NV_ENC_INITIALIZE_PARAMS_VER,
    NV_ENC_INPUT_IMAGE, NV_ENC_INPUT_RESOURCE_TYPE_CUDAARRAY,
    NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR, NV_ENC_LOCK_BITSTREAM, NV_ENC_LOCK_BITSTREAM_VER,
    NV_ENC_MAP_INPUT_RESOURCE, NV_ENC_MAP_INPUT_RESOURCE_VER, NV_ENC_MEMORY_HEAP_AUTOSELECT,
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER,
    NV_ENC_OUTPUT_PTR, NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME, NV_ENC_PARAMS_RC_VBR,
    NV_ENC_PIC_FLAG_FORCEIDR, NV_ENC_PIC_FLAG_OUTPUT_SPSPPS, NV_ENC_PIC_PARAMS,
    NV_ENC_PIC_PARAMS_VER, NV_ENC_PIC_STRUCT_FRAME, NV_ENC_PIC_TYPE_I, NV_ENC_PIC_TYPE_IDR,
    NV_ENC_PRESET_CONFIG, NV_ENC_PRESET_CONFIG_VER, NV_ENC_PRESET_P1_GUID,
    NV_ENC_RECONFIGURE_PARAMS, NV_ENC_RECONFIGURE_PARAMS_VER, NV_ENC_REGISTERED_PTR,
    NV_ENC_REGISTER_RESOURCE, NV_ENC_REGISTER_RESOURCE_VER, NV_ENC_SUCCESS,
    NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY,
};

use crate::abr::{MAX_BITRATE_KBPS, MIN_BITRATE_KBPS};
use crate::nvenc_encoder::{EncodedFrameMeta, EncoderError, GlobalEncoderStats};

use super::cuda_ext::{
    CuDevice, CuDevicePtr, CuEvent, CuStream, CudaGpuContext, CudaImageFormat, CudaImportedImage,
    GpuFrameHandle, GpuFramePayload, RenderWaitOutcome, CUDA_SUCCESS, CU_EVENT_BLOCKING_SYNC,
    CU_EVENT_DISABLE_TIMING,
};
use super::direct_encoder::{
    check_nvenc, codec_guid, drain_cuda_event_bounded, load_nvenc_api, profile_guid,
    wait_render_timeline_bounded, NvencApiLib,
};

/// Cached NVENC registration for an imported swapchain `CUarray`, guarded by `Weak` so destroyed
/// swapchain images are unregistered promptly and stale pointers can never alias (no ABA/UAF).
struct CachedArrayRegistration {
    weak: Weak<CudaImportedImage>,
    array_ptr: usize,
    buffer_fmt: NV_ENC_BUFFER_FORMAT,
    registered: NV_ENC_REGISTERED_PTR,
}

/// Persistent GPU-resident NV12 buffer (`CUdeviceptr`) + pre-registered NVENC handle for the
/// cross-resolution / HDR PTX conversion path.
struct PersistentNv12Surface {
    dev_ptr: CuDevicePtr,
    pitch: usize,
    registered: NV_ENC_REGISTERED_PTR,
}

/// True 0-PCIe GPU-resident NVENC encoder consuming HPRS CUDA-imported swapchain images.
pub struct CudaDirectNvenc {
    api: &'static NvencApiLib,
    gpu: Arc<CudaGpuContext>,
    /// Dedicated non-blocking CUDA stream owned by this encoder session; boxed so its address
    /// remains pinned for `nvEncSetIOCudaStreams`.
    io_stream: Box<CuStream>,
    /// Blocking-sync event used to wait for `render_done_val` before starting the NVENC encode
    /// timer so game render/loading stalls are never misreported as NVENC `encode_us`.
    render_done_ev: CuEvent,
    encoder: *mut c_void,
    bitstream_buf: NV_ENC_OUTPUT_PTR,
    nv12_surface: Option<PersistentNv12Surface>,
    array_cache: Vec<CachedArrayRegistration>,
    /// Retained copy of the active `NV_ENC_CONFIG` + `NV_ENC_INITIALIZE_PARAMS` for in-place
    /// `nvEncReconfigureEncoder` bitrate updates.
    init_config: Box<NV_ENC_CONFIG>,
    init_params: Box<NV_ENC_INITIALIZE_PARAMS>,
    width: u16,
    height: u16,
    fps: u16,
    codec: VideoCodec,
    active_bitrate_kbps: u32,
    frame_id: u64,
    direct_array_enabled: bool,
    stream_poisoned: bool,
    stats: Option<Arc<GlobalEncoderStats>>,
}

unsafe impl Send for CudaDirectNvenc {}

impl CudaDirectNvenc {
    pub fn new(
        gpu: Arc<CudaGpuContext>,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
        bitrate_kbps: u32,
        stats: Option<Arc<GlobalEncoderStats>>,
    ) -> Result<Self, EncoderError> {
        let api = load_nvenc_api().ok_or_else(|| {
            EncoderError::Spawn("libnvidia-encode.so.1 unavailable for CUDA-direct NVENC".into())
        })?;
        let w = (width.max(16) & !1) as u32;
        let h = (height.max(16) & !1) as u32;
        let fps_u32 = fps.max(1) as u32;
        let avg_kbps = bitrate_kbps.clamp(MIN_BITRATE_KBPS, MAX_BITRATE_KBPS);
        let avg_bps = avg_kbps.saturating_mul(1_000);
        let max_bps = avg_bps.saturating_mul(3) / 2;
        let vbv_bits = (avg_bps / fps_u32.max(1)).saturating_mul(2).max(64 * 1024);

        // Create a dedicated non-blocking CUDA stream on this GPU context so NVENC encoding
        // does not contend with HPRS 0-viewer pass-through work on `gpu.stream`.
        let (raw_stream, render_done_ev) = gpu.with_ctx(|lib| unsafe {
            let mut s: CuStream = std::ptr::null_mut();
            let rc = (lib.cu_stream_create)(&mut s, 0x1);
            if rc != CUDA_SUCCESS || s.is_null() {
                return Err(EncoderError::Spawn(format!(
                    "cuStreamCreate for CudaDirectNvenc failed: rc={rc}"
                )));
            }
            let mut ev: CuEvent = std::ptr::null_mut();
            if let Some(ev_create) = lib.cu_event_create {
                let _ = ev_create(&mut ev, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING);
            }
            Ok((s, ev))
        })?;
        let mut io_stream = Box::new(raw_stream);

        let fns = &api.fns;
        let open_ex = fns
            .nvEncOpenEncodeSessionEx
            .ok_or_else(|| EncoderError::Spawn("missing nvEncOpenEncodeSessionEx".into()))?;
        let get_preset_ex = fns
            .nvEncGetEncodePresetConfigEx
            .ok_or_else(|| EncoderError::Spawn("missing nvEncGetEncodePresetConfigEx".into()))?;
        let init_enc = fns
            .nvEncInitializeEncoder
            .ok_or_else(|| EncoderError::Spawn("missing nvEncInitializeEncoder".into()))?;
        let create_bs = fns
            .nvEncCreateBitstreamBuffer
            .ok_or_else(|| EncoderError::Spawn("missing nvEncCreateBitstreamBuffer".into()))?;
        let destroy_enc = fns.nvEncDestroyEncoder;

        let mut encoder: *mut c_void = std::ptr::null_mut();
        let open_res = gpu.with_ctx(|_| unsafe {
            let mut open_params = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS::ZERO;
            open_params.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
            open_params.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
            open_params.device = gpu.ctx;
            open_params.apiVersion = NVENCAPI_VERSION;
            let st = open_ex(&mut open_params, &mut encoder);
            if st != NV_ENC_SUCCESS || encoder.is_null() {
                return Err(EncoderError::Spawn(format!(
                    "nvEncOpenEncodeSessionEx(CUDA) failed: NVENCSTATUS={}",
                    st.0
                )));
            }
            Ok(())
        });
        if let Err(e) = open_res {
            gpu.with_ctx(|lib| unsafe {
                if let (false, Some(ev_destroy)) = (render_done_ev.is_null(), lib.cu_event_destroy)
                {
                    let _ = ev_destroy(render_done_ev);
                }
                let _ = (lib.cu_stream_destroy)(*io_stream);
            });
            return Err(e);
        }

        let enc_guid = codec_guid(codec)?;
        let prof_guid = profile_guid(codec)?;
        let init_result = gpu.with_ctx(|_| unsafe {
            let mut preset_cfg = NV_ENC_PRESET_CONFIG::ZERO;
            preset_cfg.version = NV_ENC_PRESET_CONFIG_VER;
            preset_cfg.presetCfg.version = NV_ENC_CONFIG_VER;
            let st = get_preset_ex(
                encoder,
                enc_guid,
                NV_ENC_PRESET_P1_GUID,
                NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY,
                &mut preset_cfg,
            );
            if st != NV_ENC_SUCCESS {
                return Err(EncoderError::Spawn(format!(
                    "nvEncGetEncodePresetConfigEx({codec:?}) failed: NVENCSTATUS={}",
                    st.0
                )));
            }

            let mut cfg = Box::new(preset_cfg.presetCfg);
            cfg.version = NV_ENC_CONFIG_VER;
            cfg.profileGUID = prof_guid;
            cfg.gopLength = NVENC_INFINITE_GOPLENGTH;
            cfg.frameIntervalP = 1;
            cfg.frameFieldMode = NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME;
            cfg.rcParams.version = abi::NV_ENC_RC_PARAMS_VER;
            cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_VBR;
            cfg.rcParams.averageBitRate = avg_bps;
            cfg.rcParams.maxBitRate = max_bps;
            cfg.rcParams.vbvBufferSize = vbv_bits;
            cfg.rcParams.vbvInitialDelay = vbv_bits;
            cfg.rcParams.bitfields =
                abi::NV_ENC_RC_PARAMS::zeroReorderDelay.insert(cfg.rcParams.bitfields, 1);

            match codec {
                VideoCodec::H264 => {
                    cfg.encodeCodecConfig.h264Config.idrPeriod = NVENC_INFINITE_GOPLENGTH;
                    cfg.encodeCodecConfig.h264Config.bitfields =
                        NV_ENC_CONFIG_H264::repeatSPSPPS
                            .insert(cfg.encodeCodecConfig.h264Config.bitfields, 1);
                }
                VideoCodec::Hevc => {
                    cfg.encodeCodecConfig.hevcConfig.idrPeriod = NVENC_INFINITE_GOPLENGTH;
                    cfg.encodeCodecConfig.hevcConfig.bitfields =
                        NV_ENC_CONFIG_HEVC::repeatSPSPPS
                            .insert(cfg.encodeCodecConfig.hevcConfig.bitfields, 1);
                }
                VideoCodec::Av1 => {
                    cfg.encodeCodecConfig.av1Config.idrPeriod = NVENC_INFINITE_GOPLENGTH;
                    cfg.encodeCodecConfig.av1Config.bitfields =
                        abi::NV_ENC_CONFIG_AV1::repeatSeqHdr
                            .insert(cfg.encodeCodecConfig.av1Config.bitfields, 1);
                }
                VideoCodec::RawBgra => unreachable!("rejected by codec_guid above"),
            }

            let mut params = Box::new(NV_ENC_INITIALIZE_PARAMS::ZERO);
            params.version = NV_ENC_INITIALIZE_PARAMS_VER;
            params.encodeGUID = enc_guid;
            params.presetGUID = NV_ENC_PRESET_P1_GUID;
            params.tuningInfo = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
            params.encodeWidth = w;
            params.encodeHeight = h;
            params.darWidth = w;
            params.darHeight = h;
            params.maxEncodeWidth = w;
            params.maxEncodeHeight = h;
            params.frameRateNum = fps_u32;
            params.frameRateDen = 1;
            params.enablePTD = 1;
            params.enableEncodeAsync = 0;
            // Leave bufferFormat UNDEFINED so the session accepts NV12 (PTX), ARGB, and ABGR
            // registered resources without re-creating the encoder on format switches.
            params.bufferFormat = NV_ENC_BUFFER_FORMAT_UNDEFINED;
            params.encodeConfig = &mut *cfg as *mut NV_ENC_CONFIG;

            let st = init_enc(encoder, &mut *params);
            if st != NV_ENC_SUCCESS {
                return Err(EncoderError::Spawn(format!(
                    "nvEncInitializeEncoder({w}x{h} {codec:?}) failed: NVENCSTATUS={}",
                    st.0
                )));
            }

            // Bind dedicated CUDA I/O stream so NVENC synchronizes on GPU with our external
            // timeline semaphore waits and PTX conversion launches (zero host spin).
            if let Some(set_streams) = fns.nvEncSetIOCudaStreams {
                let stream_ptr = (&mut *io_stream as *mut CuStream).cast::<c_void>();
                let st = set_streams(encoder, stream_ptr, stream_ptr);
                if st != NV_ENC_SUCCESS {
                    warn!(
                        "nvEncSetIOCudaStreams returned NVENCSTATUS={}; continuing on default stream",
                        st.0
                    );
                }
            }

            let mut bs_params = NV_ENC_CREATE_BITSTREAM_BUFFER::ZERO;
            bs_params.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
            bs_params.memoryHeap = NV_ENC_MEMORY_HEAP_AUTOSELECT;
            let st = create_bs(encoder, &mut bs_params);
            if st != NV_ENC_SUCCESS || bs_params.bitstreamBuffer.is_null() {
                return Err(EncoderError::Spawn(format!(
                    "nvEncCreateBitstreamBuffer failed: NVENCSTATUS={}",
                    st.0
                )));
            }

            Ok((cfg, params, bs_params.bitstreamBuffer))
        });

        let (init_config, init_params, bitstream_buf) = match init_result {
            Ok(v) => v,
            Err(e) => {
                gpu.with_ctx(|lib| unsafe {
                    if let Some(d) = destroy_enc {
                        let _ = d(encoder);
                    }
                    if let (false, Some(ev_destroy)) =
                        (render_done_ev.is_null(), lib.cu_event_destroy)
                    {
                        let _ = ev_destroy(render_done_ev);
                    }
                    let _ = (lib.cu_stream_destroy)(*io_stream);
                });
                return Err(e);
            }
        };

        if let Some(ref s) = stats {
            s.register_encoder(true);
        }
        info!(
            "CudaDirectNvenc initialized (gpu={}, cuda_dev={}, {}x{} @ {}fps, {:?}, {} kbps, 0-PCIe GPU-resident)",
            gpu.gpu_index, gpu.device, w, h, fps_u32, codec, avg_kbps
        );
        let mut enc = Self {
            api,
            gpu,
            io_stream,
            render_done_ev,
            encoder,
            bitstream_buf,
            nv12_surface: None,
            array_cache: Vec::with_capacity(8),
            init_config,
            init_params,
            width: w as u16,
            height: h as u16,
            fps: fps_u32 as u16,
            codec,
            active_bitrate_kbps: avg_kbps,
            frame_id: 0,
            direct_array_enabled: true,
            stream_poisoned: false,
            stats,
        };
        // Pre-allocate the persistent NV12 PTX surface AND pre-load the PTX converter module
        // during init (when no unsignaled GpuFrameHandle timeline is held) so
        // `cuMemAllocPitch`/`cuModuleLoadData`/`nvEncRegisterResource` never trigger a CUDA
        // context sync while a superseded frame is waiting on `gpu.stream`.
        if let Err(e) = enc.ensure_nv12_surface() {
            warn!("CudaDirectNvenc NV12 pre-allocation failed (will retry lazily): {e}");
        }
        if let Err(e) = enc.gpu.ptx_converter() {
            warn!("CudaDirectNvenc PTX module pre-load failed (will retry lazily): {e}");
        }
        Ok(enc)
    }

    /// Returns `true` when `handle` will use the 1:1 `CUarray` fast path and its `CUarray` is not
    /// yet registered with NVENC (so callers can release `handle`'s timeline before calling
    /// `nvEncRegisterResource`, avoiding a CUDA context-sync deadlock with `gpu.stream`).
    pub fn needs_array_registration(&self, handle: &GpuFrameHandle) -> bool {
        if !self.direct_array_enabled {
            return false;
        }
        #[allow(irrefutable_let_patterns)]
        let GpuFramePayload::Cuda { image, .. } = &handle.payload else {
            return false;
        };
        if image.width != self.width as u32 || image.height != self.height as u32 {
            return false;
        }
        let buffer_fmt = match image.format {
            CudaImageFormat::Bgra8 => NV_ENC_BUFFER_FORMAT_ARGB,
            CudaImageFormat::Rgba8 => NV_ENC_BUFFER_FORMAT_ABGR,
            _ => return false,
        };
        let array_ptr = image.array as usize;
        !self.array_cache.iter().any(|e| {
            e.array_ptr == array_ptr
                && e.buffer_fmt == buffer_fmt
                && e.weak.ptr_eq(&Arc::downgrade(image))
        })
    }

    /// Pre-registers `handle`'s `CUarray` with NVENC while no unsignaled timeline is held.
    pub fn prewarm_array_for_handle(&mut self, handle: &GpuFrameHandle) {
        if !self.direct_array_enabled {
            return;
        }
        #[allow(irrefutable_let_patterns)]
        let GpuFramePayload::Cuda { image, .. } = &handle.payload else {
            return;
        };
        let buffer_fmt = match image.format {
            CudaImageFormat::Bgra8 => NV_ENC_BUFFER_FORMAT_ARGB,
            CudaImageFormat::Rgba8 => NV_ENC_BUFFER_FORMAT_ABGR,
            _ => return,
        };
        if let Err(st) = self.get_or_register_cuda_array(image, buffer_fmt) {
            warn!(
                "CudaDirectNvenc CUarray prewarm failed (NVENCSTATUS={}); disabling direct array path",
                st.0
            );
            self.direct_array_enabled = false;
        }
    }

    pub fn set_target_bitrate_kbps(&mut self, kbps: u32) {
        let clamped = kbps.clamp(MIN_BITRATE_KBPS, MAX_BITRATE_KBPS);
        if clamped == self.active_bitrate_kbps {
            return;
        }
        let Some(reconfig_fn) = self.api.fns.nvEncReconfigureEncoder else {
            return;
        };
        let avg_bps = clamped.saturating_mul(1_000);
        let max_bps = avg_bps.saturating_mul(3) / 2;
        let vbv_bits = (avg_bps / (self.fps.max(1) as u32))
            .saturating_mul(2)
            .max(64 * 1024);

        self.init_config.rcParams.averageBitRate = avg_bps;
        self.init_config.rcParams.maxBitRate = max_bps;
        self.init_config.rcParams.vbvBufferSize = vbv_bits;
        self.init_config.rcParams.vbvInitialDelay = vbv_bits;
        self.init_params.encodeConfig = &mut *self.init_config as *mut NV_ENC_CONFIG;

        let st = self.gpu.with_ctx(|_| unsafe {
            let mut rp = NV_ENC_RECONFIGURE_PARAMS::ZERO;
            rp.version = NV_ENC_RECONFIGURE_PARAMS_VER;
            rp.reInitEncodeParams = *self.init_params;
            reconfig_fn(self.encoder, &mut rp)
        });
        if st == NV_ENC_SUCCESS {
            self.active_bitrate_kbps = clamped;
        } else {
            debug!(
                "CudaDirectNvenc reconfigure ({clamped} kbps) returned NVENCSTATUS={}",
                st.0
            );
        }
    }

    fn ensure_nv12_surface(&mut self) -> Result<&PersistentNv12Surface, EncoderError> {
        if self.nv12_surface.is_none() {
            let w = self.width as usize;
            let h = self.height as usize;
            let nv12_rows = h + h / 2;
            let reg_fn = self
                .api
                .fns
                .nvEncRegisterResource
                .ok_or_else(|| EncoderError::Write("missing nvEncRegisterResource".into()))?;
            let (dev_ptr, pitch, registered) = self.gpu.with_ctx(|lib| unsafe {
                let mut dev_ptr: CuDevicePtr = 0;
                let mut pitch: usize = 0;
                let rc = (lib.cu_mem_alloc_pitch)(&mut dev_ptr, &mut pitch, w, nv12_rows, 16);
                if rc != CUDA_SUCCESS || dev_ptr == 0 {
                    return Err(EncoderError::Write(format!(
                        "cuMemAllocPitch_v2({w}x{nv12_rows}) failed: rc={rc}"
                    )));
                }
                let mut reg = NV_ENC_REGISTER_RESOURCE::ZERO;
                reg.version = NV_ENC_REGISTER_RESOURCE_VER;
                reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
                reg.width = self.width as u32;
                reg.height = self.height as u32;
                reg.pitch = pitch as u32;
                reg.resourceToRegister = dev_ptr as usize as *mut c_void;
                reg.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
                reg.bufferUsage = NV_ENC_INPUT_IMAGE;
                let st = reg_fn(self.encoder, &mut reg);
                if st != NV_ENC_SUCCESS || reg.registeredResource.is_null() {
                    let _ = (lib.cu_mem_free)(dev_ptr);
                    return Err(EncoderError::Write(format!(
                        "nvEncRegisterResource(NV12 CUDADEVICEPTR) failed: NVENCSTATUS={}",
                        st.0
                    )));
                }
                Ok((dev_ptr, pitch, reg.registeredResource))
            })?;
            self.nv12_surface = Some(PersistentNv12Surface {
                dev_ptr,
                pitch,
                registered,
            });
        }
        Ok(self.nv12_surface.as_ref().unwrap())
    }

    fn prune_dead_array_cache(&mut self) {
        let Some(unreg_fn) = self.api.fns.nvEncUnregisterResource else {
            return;
        };
        let mut i = 0;
        while i < self.array_cache.len() {
            if self.array_cache[i].weak.strong_count() == 0 {
                let entry = self.array_cache.swap_remove(i);
                self.gpu.with_ctx(|_| unsafe {
                    let _ = unreg_fn(self.encoder, entry.registered);
                });
            } else {
                i += 1;
            }
        }
    }

    fn get_or_register_cuda_array(
        &mut self,
        image: &Arc<CudaImportedImage>,
        buffer_fmt: NV_ENC_BUFFER_FORMAT,
    ) -> Result<NV_ENC_REGISTERED_PTR, NVENCSTATUS> {
        self.prune_dead_array_cache();
        let array_ptr = image.array as usize;
        if let Some(entry) = self.array_cache.iter().find(|e| {
            e.array_ptr == array_ptr
                && e.buffer_fmt == buffer_fmt
                && e.weak.ptr_eq(&Arc::downgrade(image))
        }) {
            return Ok(entry.registered);
        }

        // Bound cache size to avoid unbounded registrations across rapid swapchain recreations.
        if self.array_cache.len() >= 16 {
            let evicted = self.array_cache.remove(0);
            if let Some(unreg_fn) = self.api.fns.nvEncUnregisterResource {
                self.gpu.with_ctx(|_| unsafe {
                    let _ = unreg_fn(self.encoder, evicted.registered);
                });
            }
        }

        let reg_fn = self
            .api
            .fns
            .nvEncRegisterResource
            .ok_or(abi::NV_ENC_ERR_UNIMPLEMENTED)?;
        let registered = self.gpu.with_ctx(|_| unsafe {
            let mut reg = NV_ENC_REGISTER_RESOURCE::ZERO;
            reg.version = NV_ENC_REGISTER_RESOURCE_VER;
            reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDAARRAY;
            reg.width = image.width;
            reg.height = image.height;
            reg.pitch = 0;
            reg.resourceToRegister = image.array;
            reg.bufferFormat = buffer_fmt;
            reg.bufferUsage = NV_ENC_INPUT_IMAGE;
            let st = reg_fn(self.encoder, &mut reg);
            if st != NV_ENC_SUCCESS || reg.registeredResource.is_null() {
                Err(st)
            } else {
                Ok(reg.registeredResource)
            }
        })?;
        self.array_cache.push(CachedArrayRegistration {
            weak: Arc::downgrade(image),
            array_ptr,
            buffer_fmt,
            registered,
        });
        Ok(registered)
    }

    /// Maps `registered`, runs `nvEncEncodePicture` + `nvEncLockBitstream`, copies the encoded
    /// packet into `out`, unlocks, and unmaps. Returns `is_keyframe`.
    fn submit_and_lock(
        &self,
        registered: NV_ENC_REGISTERED_PTR,
        input_pitch: u32,
        force_keyframe: bool,
        out: &mut Vec<u8>,
    ) -> Result<bool, EncoderError> {
        let map_fn = self
            .api
            .fns
            .nvEncMapInputResource
            .ok_or_else(|| EncoderError::Write("missing nvEncMapInputResource".into()))?;
        let unmap_fn = self
            .api
            .fns
            .nvEncUnmapInputResource
            .ok_or_else(|| EncoderError::Write("missing nvEncUnmapInputResource".into()))?;
        let encode_fn = self
            .api
            .fns
            .nvEncEncodePicture
            .ok_or_else(|| EncoderError::Write("missing nvEncEncodePicture".into()))?;
        let lock_fn = self
            .api
            .fns
            .nvEncLockBitstream
            .ok_or_else(|| EncoderError::Write("missing nvEncLockBitstream".into()))?;
        let unlock_fn = self
            .api
            .fns
            .nvEncUnlockBitstream
            .ok_or_else(|| EncoderError::Write("missing nvEncUnlockBitstream".into()))?;

        self.gpu.with_ctx(|_| unsafe {
            let mut map_params = NV_ENC_MAP_INPUT_RESOURCE::ZERO;
            map_params.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
            map_params.registeredResource = registered;
            check_nvenc(
                "nvEncMapInputResource",
                map_fn(self.encoder, &mut map_params),
            )?;
            let mapped = map_params.mappedResource;
            let mapped_fmt = map_params.mappedBufferFmt;

            let mut pic = NV_ENC_PIC_PARAMS::ZERO;
            pic.version = NV_ENC_PIC_PARAMS_VER;
            pic.inputWidth = self.width as u32;
            pic.inputHeight = self.height as u32;
            pic.inputPitch = input_pitch;
            pic.inputBuffer = mapped;
            pic.outputBitstream = self.bitstream_buf;
            pic.bufferFmt = mapped_fmt;
            pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
            pic.frameIdx = self.frame_id as u32;
            pic.inputTimeStamp = self.frame_id;
            if force_keyframe || self.frame_id == 0 {
                pic.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR.0 | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS.0;
            }

            let enc_res = check_nvenc("nvEncEncodePicture", encode_fn(self.encoder, &mut pic));
            if let Err(e) = enc_res {
                let _ = unmap_fn(self.encoder, mapped);
                return Err(e);
            }

            let mut lock_bs = NV_ENC_LOCK_BITSTREAM::ZERO;
            lock_bs.version = NV_ENC_LOCK_BITSTREAM_VER;
            lock_bs.outputBitstream = self.bitstream_buf;
            let lock_res = check_nvenc("nvEncLockBitstream", lock_fn(self.encoder, &mut lock_bs));
            if let Err(e) = lock_res {
                let _ = unmap_fn(self.encoder, mapped);
                return Err(e);
            }

            let size = lock_bs.bitstreamSizeInBytes as usize;
            out.clear();
            if size > 0 && !lock_bs.bitstreamBufferPtr.is_null() {
                let slice =
                    std::slice::from_raw_parts(lock_bs.bitstreamBufferPtr as *const u8, size);
                out.extend_from_slice(slice);
            }
            let is_keyframe = lock_bs.pictureType == NV_ENC_PIC_TYPE_IDR
                || lock_bs.pictureType == NV_ENC_PIC_TYPE_I;

            let _ = unlock_fn(self.encoder, self.bitstream_buf);
            let _ = unmap_fn(self.encoder, mapped);
            Ok(is_keyframe)
        })
    }

    /// Encodes a GPU-resident [`GpuFrameHandle`] directly from VRAM with zero PCIe round-trips.
    ///
    /// When `is_keepalive` is `true` (re-encoding the last HPRS frame during a low-FPS loading
    /// screen pause), timeline wait/signal calls are skipped so the monotonic Vulkan/CUDA timeline
    /// semaphore is never re-signaled.
    pub fn encode_gpu_frame_into(
        &mut self,
        handle: &GpuFrameHandle,
        force_keyframe: bool,
        is_keepalive: bool,
        stop: &AtomicBool,
        out: &mut Vec<u8>,
    ) -> Result<EncodedFrameMeta, EncoderError> {
        if handle.is_aborted() || stop.load(std::sync::atomic::Ordering::Acquire) {
            return Err(EncoderError::Write(
                "HPRS surface aborted or viewer stopped".into(),
            ));
        }
        #[allow(irrefutable_let_patterns)]
        let GpuFramePayload::Cuda { image, sem } = &handle.payload
        else {
            return Err(EncoderError::Write(
                "CudaDirectNvenc received non-CUDA GpuFrameHandle".into(),
            ));
        };
        let stream = *self.io_stream;

        // Bounded non-wedging wait for the guest's render timeline BEFORE starting `t0`.
        if !is_keepalive {
            if let Some(s) = sem {
                if handle.wait_timeline_value > 0 {
                    wait_render_timeline_bounded(
                        &self.gpu,
                        stream,
                        self.render_done_ev,
                        s,
                        handle,
                        stop,
                        &mut self.stream_poisoned,
                    )?;
                }
            }
        }
        let t0 = Instant::now();

        // Decide between 1:1 direct CUDAARRAY vs PTX -> persistent NV12 CUDADEVICEPTR.
        let can_try_direct_array = self.direct_array_enabled
            && image.width == self.width as u32
            && image.height == self.height as u32
            && image.format.supports_direct_nvenc_cuda_array();

        let direct_reg = if can_try_direct_array {
            let nvenc_fmt = match image.format {
                CudaImageFormat::Bgra8 => NV_ENC_BUFFER_FORMAT_ARGB,
                CudaImageFormat::Rgba8 => NV_ENC_BUFFER_FORMAT_ABGR,
                _ => NV_ENC_BUFFER_FORMAT_UNDEFINED,
            };
            match self.get_or_register_cuda_array(image, nvenc_fmt) {
                Ok(reg) => Some(reg),
                Err(st) => {
                    debug!(
                        "nvEncRegisterResource(CUDAARRAY {:?}) returned NVENCSTATUS={}; switching to PTX->NV12 VRAM path",
                        image.format, st.0
                    );
                    self.direct_array_enabled = false;
                    None
                }
            }
        } else {
            None
        };

        let is_keyframe = if let Some(registered) = direct_reg {
            let kf = self.submit_and_lock(registered, 0, force_keyframe, out)?;
            if !is_keepalive {
                if let Some(s) = sem {
                    let _ = self.gpu.with_ctx(|lib| unsafe {
                        s.enqueue_signal_on_stream(lib, stream, handle.signal_timeline_value)
                    });
                    handle.mark_signaled();
                }
            }
            kf
        } else {
            // Keepalive re-encode on cached VRAM NV12 surface when already populated.
            if is_keepalive {
                if let Some(surf) = self.nv12_surface.as_ref() {
                    let kf = self.submit_and_lock(
                        surf.registered,
                        surf.pitch as u32,
                        force_keyframe,
                        out,
                    )?;
                    let encode_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
                    self.frame_id = self.frame_id.wrapping_add(1);
                    if let Some(ref s) = self.stats {
                        s.record_frame(encode_us, out.len());
                    }
                    return Ok(EncodedFrameMeta {
                        frame_id: self.frame_id,
                        codec: self.codec,
                        width: self.width,
                        height: self.height,
                        encode_us,
                        is_keyframe: kf,
                        using_nvenc: true,
                    });
                }
            }
            if image.tex_obj == 0 {
                return Err(EncoderError::Write(
                    "imported CUDA image lacks CUtexObject for PTX->NV12 conversion".into(),
                ));
            }
            let _ = self.ensure_nv12_surface()?;
            let (nv12_ptr, nv12_pitch, nv12_reg) = {
                let surf = self.nv12_surface.as_ref().unwrap();
                (surf.dev_ptr, surf.pitch, surf.registered)
            };
            let conv = self.gpu.ptx_converter().map_err(EncoderError::Write)?;

            self.gpu
                .with_ctx(|lib| unsafe {
                    conv.launch_on_stream(
                        &self.gpu,
                        stream,
                        image.tex_obj,
                        image.width,
                        image.height,
                        nv12_ptr,
                        self.width as u32,
                        self.height as u32,
                        nv12_pitch as u32,
                        image.format,
                    )?;
                    // Release guest swapchain immediately after PTX reads `image.tex_obj`.
                    if !is_keepalive {
                        if let Some(s) = sem {
                            let _ = s.enqueue_signal_on_stream(
                                lib,
                                stream,
                                handle.signal_timeline_value,
                            );
                            handle.mark_signaled();
                        }
                    }
                    Ok(())
                })
                .map_err(EncoderError::Write)?;

            self.submit_and_lock(nv12_reg, nv12_pitch as u32, force_keyframe, out)?
        };

        let encode_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
        self.frame_id = self.frame_id.wrapping_add(1);
        if let Some(ref s) = self.stats {
            s.record_frame(encode_us, out.len());
        }
        Ok(EncodedFrameMeta {
            frame_id: self.frame_id,
            codec: self.codec,
            width: self.width,
            height: self.height,
            encode_us,
            is_keyframe,
            using_nvenc: true,
        })
    }

    #[inline]
    pub fn matches_config(
        &self,
        cuda_device: CuDevice,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
    ) -> bool {
        self.gpu.device == cuda_device
            && self.width == (width.max(16) & !1)
            && self.height == (height.max(16) & !1)
            && self.fps == fps.max(1)
            && self.codec == codec
    }
}

impl Drop for CudaDirectNvenc {
    fn drop(&mut self) {
        let fns = &self.api.fns;
        if !self.stream_poisoned {
            let rec_ok = self.gpu.with_ctx(|lib| unsafe {
                if let (false, Some(rec)) = (self.render_done_ev.is_null(), lib.cu_event_record) {
                    rec(self.render_done_ev, *self.io_stream) == CUDA_SUCCESS
                } else {
                    false
                }
            });
            if rec_ok {
                let never = AtomicBool::new(false);
                if drain_cuda_event_bounded(
                    &self.gpu,
                    self.render_done_ev,
                    Duration::from_millis(50),
                    &never,
                    &never,
                ) != RenderWaitOutcome::Ready
                {
                    self.stream_poisoned = true;
                }
            } else {
                self.gpu.with_ctx(|lib| unsafe {
                    let _ = (lib.cu_stream_synchronize)(*self.io_stream);
                });
            }
        }
        self.gpu.with_ctx(|lib| unsafe {
            if let Some(unreg_fn) = fns.nvEncUnregisterResource {
                for entry in self.array_cache.drain(..) {
                    let _ = unreg_fn(self.encoder, entry.registered);
                }
                if let Some(surf) = self.nv12_surface.take() {
                    let _ = unreg_fn(self.encoder, surf.registered);
                    let _ = (lib.cu_mem_free)(surf.dev_ptr);
                }
            } else if let Some(surf) = self.nv12_surface.take() {
                let _ = (lib.cu_mem_free)(surf.dev_ptr);
            }
            if let Some(destroy_bs) = fns.nvEncDestroyBitstreamBuffer {
                if !self.bitstream_buf.is_null() {
                    let _ = destroy_bs(self.encoder, self.bitstream_buf);
                }
            }
            if let Some(destroy_enc) = fns.nvEncDestroyEncoder {
                if !self.encoder.is_null() {
                    let _ = destroy_enc(self.encoder);
                }
            }
            if let (false, Some(ev_destroy)) = (self.render_done_ev.is_null(), lib.cu_event_destroy)
            {
                let _ = ev_destroy(self.render_done_ev);
            }
            if !self.io_stream.is_null() {
                let _ = (lib.cu_stream_destroy)(*self.io_stream);
            }
        });
        if let Some(ref s) = self.stats {
            s.unregister_encoder(true);
        }
    }
}
