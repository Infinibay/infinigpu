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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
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
    enqueue_deferred_drop, CuDevice, CuDevicePtr, CuEvent, CuStream, CudaGpuContext,
    CudaImageFormat, CudaImportedImage, CudaImportedTimelineSemaphore, GpuFrameHandle,
    GpuFramePayload, RenderWaitOutcome, CUDA_ERROR_NOT_READY, CUDA_SUCCESS,
    CU_EVENT_BLOCKING_SYNC, CU_EVENT_DISABLE_TIMING,
};
use super::direct_encoder::{
    check_nvenc, codec_guid, drain_cuda_event_bounded, load_nvenc_api, profile_guid,
    wait_render_timeline_bounded, NvencApiLib,
};

/// Cached NVENC registration for an imported swapchain `CUarray`.
///
/// Holds a strong [`Arc<CudaImportedImage>`] so `cuMipmappedArrayDestroy` /
/// `cuDestroyExternalMemory` can **never** unmap the backing GPU VA while NVENC still holds a
/// registered resource handle (`NV_ENC_REGISTERED_PTR`) referencing it. Stale entries from
/// unregistered/aborted or superseded surfaces are drained on `io_stream`, unregistered via
/// `nvEncUnregisterResource`, and only then dropped.
struct CachedArrayRegistration {
    image: Arc<CudaImportedImage>,
    surface_aborted: Arc<AtomicBool>,
    surface_key: (u64, u64),
    array_ptr: usize,
    buffer_fmt: NV_ENC_BUFFER_FORMAT,
    registered: NV_ENC_REGISTERED_PTR,
}

/// Bounded timeout used when draining `io_stream` before unregistering/releasing GPU resources.
const IO_STREAM_DRAIN_TIMEOUT: Duration = Duration::from_millis(200);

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
    /// `true` iff `nvEncSetIOCudaStreams` succeeded (so NVENC implicitly waits on `io_stream`).
    io_streams_bound: bool,
    /// Blocking-sync event used to wait for `render_done_val` before starting the NVENC encode
    /// timer so game render/loading stalls are never misreported as NVENC `encode_us`.
    render_done_ev: CuEvent,
    /// Blocking-sync event recorded on `io_stream` right after PTX texture reads and timeline
    /// semaphore signals so neither `CudaImportedImage` nor `CudaImportedTimelineSemaphore` can
    /// ever be destroyed while `io_stream` still references them.
    image_read_done_ev: CuEvent,
    /// `true` once `image_read_done_ev` has been recorded at least once.
    image_read_ev_pending: bool,
    encoder: *mut c_void,
    bitstream_buf: NV_ENC_OUTPUT_PTR,
    nv12_surface: Option<PersistentNv12Surface>,
    /// `true` once `nv12_surface` holds a valid converted frame safe to re-encode on keepalive.
    nv12_surface_populated: bool,
    array_cache: Vec<CachedArrayRegistration>,
    /// Keeps the last timeline semaphore signaled on `io_stream` alive until `image_read_done_ev`
    /// confirms `cuSignalExternalSemaphoresAsync` completed on the GPU.
    last_signaled_sem: Option<(Arc<CudaImportedTimelineSemaphore>, Arc<AtomicBool>)>,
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

        let _lifecycle = crate::nvenc_encoder::nvenc_lifecycle_lock()
            .write()
            .unwrap_or_else(|p| p.into_inner());

        // Create a dedicated non-blocking CUDA stream on this GPU context so NVENC encoding
        // does not contend with HPRS 0-viewer pass-through work on `gpu.stream`.
        let (raw_stream, render_done_ev, image_read_done_ev) = gpu.with_ctx(|lib| unsafe {
            let mut s: CuStream = std::ptr::null_mut();
            let rc = (lib.cu_stream_create)(&mut s, 0x1);
            if rc != CUDA_SUCCESS || s.is_null() {
                gpu.check_fatal_rc(rc, "cuStreamCreate(CudaDirectNvenc)");
                return Err(EncoderError::Spawn(format!(
                    "cuStreamCreate for CudaDirectNvenc failed: rc={rc}"
                )));
            }
            let mut ev: CuEvent = std::ptr::null_mut();
            let mut read_ev: CuEvent = std::ptr::null_mut();
            if let Some(ev_create) = lib.cu_event_create {
                let _ = ev_create(&mut ev, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING);
                let _ = ev_create(
                    &mut read_ev,
                    CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING,
                );
            }
            Ok((s, ev, read_ev))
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
                if let (false, Some(ev_destroy)) =
                    (image_read_done_ev.is_null(), lib.cu_event_destroy)
                {
                    let _ = ev_destroy(image_read_done_ev);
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
            let mut io_streams_bound = false;
            if let Some(set_streams) = fns.nvEncSetIOCudaStreams {
                let stream_ptr = (&mut *io_stream as *mut CuStream).cast::<c_void>();
                let st = set_streams(encoder, stream_ptr, stream_ptr);
                if st == NV_ENC_SUCCESS {
                    io_streams_bound = true;
                } else {
                    warn!(
                        "nvEncSetIOCudaStreams returned NVENCSTATUS={}; will synchronize io_stream explicitly before NVENC",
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

            Ok((cfg, params, bs_params.bitstreamBuffer, io_streams_bound))
        });

        let (init_config, init_params, bitstream_buf, io_streams_bound) = match init_result {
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
                    if let (false, Some(ev_destroy)) =
                        (image_read_done_ev.is_null(), lib.cu_event_destroy)
                    {
                        let _ = ev_destroy(image_read_done_ev);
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
            io_streams_bound,
            render_done_ev,
            image_read_done_ev,
            image_read_ev_pending: false,
            encoder,
            bitstream_buf,
            nv12_surface: None,
            nv12_surface_populated: false,
            array_cache: Vec::with_capacity(8),
            last_signaled_sem: None,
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
        // Release the exclusive lifecycle lock before pre-allocating NV12 / PTX (which take the
        // shared read lock) so there is never a write->read self-deadlock.
        drop(_lifecycle);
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

    #[inline]
    pub fn is_context_poisoned(&self) -> bool {
        self.gpu.is_poisoned()
    }

    #[inline]
    fn has_stale_array_cache(&self, active_surface: Option<(u64, u64)>) -> bool {
        self.array_cache.iter().any(|e| {
            e.surface_aborted.load(Ordering::Acquire)
                || active_surface.is_some_and(|k| e.surface_key != k)
        }) || self
            .last_signaled_sem
            .as_ref()
            .is_some_and(|(_, aborted)| aborted.load(Ordering::Acquire))
    }

    /// Returns `true` when `handle` will use the 1:1 `CUarray` fast path and its `CUarray` is not
    /// yet registered with NVENC (so callers can release `handle`'s timeline before calling
    /// `nvEncRegisterResource`, avoiding a CUDA context-sync deadlock with `gpu.stream`).
    pub fn needs_array_registration(&self, handle: &GpuFrameHandle) -> bool {
        if !self.direct_array_enabled || handle.is_aborted() || self.gpu.is_poisoned() {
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
                && Arc::ptr_eq(&e.image, image)
        })
    }

    /// Returns `true` when `array_cache` either has stale/aborted swapchain registrations to
    /// unregister OR needs to register `handle`'s `CUarray` before encoding. Callers release
    /// `handle`'s timeline FIRST so NVENC's internal context sync can never deadlock `gpu.stream`.
    pub fn needs_array_cache_maintenance(&self, handle: &GpuFrameHandle) -> bool {
        self.has_stale_array_cache(Some(handle.surface_key))
            || self.needs_array_registration(handle)
    }

    /// Pre-registers `handle`'s `CUarray` with NVENC while no unsignaled timeline is held.
    pub fn prewarm_array_for_handle(&mut self, handle: &GpuFrameHandle) {
        if !self.direct_array_enabled || handle.is_aborted() || self.gpu.is_poisoned() {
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
        if let Err(st) = self.get_or_register_cuda_array(
            image,
            &handle.surface_aborted,
            handle.surface_key,
            buffer_fmt,
        ) {
            warn!(
                "CudaDirectNvenc CUarray prewarm failed (NVENCSTATUS={}); disabling direct array path",
                st.0
            );
            self.direct_array_enabled = false;
        }
    }

    /// Drains `io_stream`, unregisters any stale/aborted swapchain `CUarray` registrations BEFORE
    /// releasing their `Arc<CudaImportedImage>`, and prewarms `handle`'s `CUarray` if 1:1.
    pub fn maintain_array_cache_for_handle(&mut self, handle: &GpuFrameHandle) {
        self.prune_stale_array_cache(Some(handle.surface_key));
        if self.needs_array_registration(handle) {
            self.prewarm_array_for_handle(handle);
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

        let st = {
            let _lifecycle = crate::nvenc_encoder::nvenc_lifecycle_lock()
                .read()
                .unwrap_or_else(|p| p.into_inner());
            self.gpu.with_ctx(|_| unsafe {
                let mut rp = NV_ENC_RECONFIGURE_PARAMS::ZERO;
                rp.version = NV_ENC_RECONFIGURE_PARAMS_VER;
                rp.reInitEncodeParams = *self.init_params;
                reconfig_fn(self.encoder, &mut rp)
            })
        };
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
            let (dev_ptr, pitch, registered) = {
                let _lifecycle = crate::nvenc_encoder::nvenc_lifecycle_lock()
                    .read()
                    .unwrap_or_else(|p| p.into_inner());
                self.gpu.with_ctx(|lib| unsafe {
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
                })?
            };
            self.nv12_surface = Some(PersistentNv12Surface {
                dev_ptr,
                pitch,
                registered,
            });
        }
        Ok(self.nv12_surface.as_ref().unwrap())
    }

    /// Non-blocking poll checking whether the last recorded `image_read_done_ev` has completed.
    fn poll_image_read_done_ready(&mut self) -> bool {
        if !self.image_read_ev_pending {
            return true;
        }
        if self.image_read_done_ev.is_null() {
            self.image_read_ev_pending = false;
            return true;
        }
        let Some(query_fn) = self.gpu.lib.cu_event_query else {
            return false;
        };
        let rc = self.gpu.with_ctx(|_| unsafe { query_fn(self.image_read_done_ev) });
        if rc == CUDA_SUCCESS {
            self.image_read_ev_pending = false;
            true
        } else {
            if rc != CUDA_ERROR_NOT_READY {
                self.gpu.check_fatal_rc(rc, "cuEventQuery(image_read_done)");
                self.image_read_ev_pending = false;
            }
            false
        }
    }

    /// Records `ev` on `stream`. Caller must hold `gpu.ctx` current.
    unsafe fn record_ev_locked(
        gpu: &CudaGpuContext,
        lib: &super::cuda_ext::CudaExtLib,
        ev: CuEvent,
        stream: CuStream,
    ) -> bool {
        if let (false, Some(rec)) = (ev.is_null(), lib.cu_event_record) {
            let rc = rec(ev, stream);
            if rc == CUDA_SUCCESS {
                return true;
            }
            gpu.check_fatal_rc(rc, "cuEventRecord(image_read_done)");
        }
        false
    }

    /// Waits boundedly until the last recorded `image_read_done_ev` on `io_stream` completes.
    /// Fast-paths in `< 1 µs` when already completed (e.g. after `nvEncLockBitstream`).
    fn wait_image_read_done_ev(&mut self, timeout: Duration) -> bool {
        if self.gpu.is_poisoned() || self.stream_poisoned {
            return false;
        }
        if !self.image_read_ev_pending {
            return true;
        }
        if !self.image_read_done_ev.is_null() && self.gpu.lib.cu_event_query.is_some() {
            let never = AtomicBool::new(false);
            let ready = drain_cuda_event_bounded(
                &self.gpu,
                self.image_read_done_ev,
                timeout,
                &never,
                &never,
            ) == RenderWaitOutcome::Ready;
            if ready {
                self.image_read_ev_pending = false;
            }
            return ready;
        }
        let rc = self
            .gpu
            .with_ctx(|lib| unsafe { (lib.cu_stream_synchronize)(*self.io_stream) });
        self.gpu
            .check_fatal_rc(rc, "cuStreamSynchronize(io_stream)");
        if rc == CUDA_SUCCESS {
            self.image_read_ev_pending = false;
            true
        } else {
            false
        }
    }

    /// Records a fresh fence on `io_stream` and waits boundedly until all prior work completes.
    fn drain_io_stream_bounded(&mut self, timeout: Duration) -> bool {
        if self.gpu.is_poisoned() || self.stream_poisoned {
            return false;
        }
        if !self.image_read_done_ev.is_null() && self.gpu.lib.cu_event_record.is_some() {
            let rec_ok = self.gpu.with_ctx(|lib| unsafe {
                let rc = (lib.cu_event_record.unwrap())(self.image_read_done_ev, *self.io_stream);
                if rc != CUDA_SUCCESS {
                    self.gpu.check_fatal_rc(rc, "cuEventRecord(drain_io)");
                }
                rc == CUDA_SUCCESS
            });
            if rec_ok {
                self.image_read_ev_pending = true;
                return self.wait_image_read_done_ev(timeout);
            }
        }
        let rc = self
            .gpu
            .with_ctx(|lib| unsafe { (lib.cu_stream_synchronize)(*self.io_stream) });
        self.gpu
            .check_fatal_rc(rc, "cuStreamSynchronize(drain_io)");
        if rc == CUDA_SUCCESS {
            self.image_read_ev_pending = false;
            true
        } else {
            false
        }
    }

    fn release_completed_signaled_sem(&mut self) {
        if self.last_signaled_sem.is_some() && self.poll_image_read_done_ready() {
            if let Some((sem, _)) = self.last_signaled_sem.take() {
                enqueue_deferred_drop(sem);
            }
        }
    }

    /// Unregisters and releases any cached `CUarray` registrations whose surface has been
    /// unregistered/aborted (or superseded by `active_surface`).
    ///
    /// Strict safety order: (1) drain `io_stream` -> (2) `nvEncUnregisterResource` ->
    /// (3) offload `Arc<CudaImportedImage>` drop to `helios-hprs-reaper`.
    pub fn prune_stale_array_cache(&mut self, active_surface: Option<(u64, u64)>) {
        let need_sem_drain = self
            .last_signaled_sem
            .as_ref()
            .is_some_and(|(_, aborted)| aborted.load(Ordering::Acquire) || active_surface.is_none());
        let need_array_prune = self.array_cache.iter().any(|e| {
            e.surface_aborted.load(Ordering::Acquire)
                || active_surface.is_some_and(|k| e.surface_key != k)
        });
        if !need_sem_drain && !need_array_prune {
            self.release_completed_signaled_sem();
            return;
        }

        // 1. Drain `io_stream` BEFORE unregistering any NVENC resource or releasing any sem/image.
        let drained = self.drain_io_stream_bounded(IO_STREAM_DRAIN_TIMEOUT);
        if drained || self.gpu.is_poisoned() {
            if let Some((sem, _)) = self.last_signaled_sem.take() {
                enqueue_deferred_drop(sem);
            }
        }

        if !need_array_prune {
            if active_surface.is_none() {
                self.nv12_surface_populated = false;
            }
            return;
        }
        if active_surface.is_none() {
            self.nv12_surface_populated = false;
        }
        if !drained && !self.gpu.is_poisoned() {
            warn!(
                "CudaDirectNvenc io_stream did not drain within {:?} during array_cache prune; deferring unregister",
                IO_STREAM_DRAIN_TIMEOUT
            );
            return;
        }

        // 2. Unregister from NVENC BEFORE dropping the strong `Arc<CudaImportedImage>`.
        let unreg_fn = self.api.fns.nvEncUnregisterResource;
        let mut i = 0;
        while i < self.array_cache.len() {
            let stale = self.array_cache[i].surface_aborted.load(Ordering::Acquire)
                || active_surface.is_some_and(|k| self.array_cache[i].surface_key != k);
            if stale {
                let entry = self.array_cache.swap_remove(i);
                if let Some(unreg) = unreg_fn {
                    let _lifecycle = crate::nvenc_encoder::nvenc_lifecycle_lock()
                        .read()
                        .unwrap_or_else(|p| p.into_inner());
                    self.gpu.with_ctx(|_| unsafe {
                        let _ = unreg(self.encoder, entry.registered);
                    });
                }
                // 3. Drop `Arc<CudaImportedImage>` strictly AFTER `nvEncUnregisterResource`.
                enqueue_deferred_drop(entry.image);
            } else {
                i += 1;
            }
        }
    }

    fn get_or_register_cuda_array(
        &mut self,
        image: &Arc<CudaImportedImage>,
        surface_aborted: &Arc<AtomicBool>,
        surface_key: (u64, u64),
        buffer_fmt: NV_ENC_BUFFER_FORMAT,
    ) -> Result<NV_ENC_REGISTERED_PTR, NVENCSTATUS> {
        self.prune_stale_array_cache(Some(surface_key));
        let array_ptr = image.array as usize;
        if let Some(entry) = self.array_cache.iter().find(|e| {
            e.array_ptr == array_ptr
                && e.buffer_fmt == buffer_fmt
                && Arc::ptr_eq(&e.image, image)
        }) {
            return Ok(entry.registered);
        }

        // Bound cache size to avoid unbounded registrations across rapid swapchain recreations.
        if self.array_cache.len() >= 16 {
            let _ = self.drain_io_stream_bounded(IO_STREAM_DRAIN_TIMEOUT);
            let evicted = self.array_cache.remove(0);
            if let Some(unreg_fn) = self.api.fns.nvEncUnregisterResource {
                let _lifecycle = crate::nvenc_encoder::nvenc_lifecycle_lock()
                    .read()
                    .unwrap_or_else(|p| p.into_inner());
                self.gpu.with_ctx(|_| unsafe {
                    let _ = unreg_fn(self.encoder, evicted.registered);
                });
            }
            enqueue_deferred_drop(evicted.image);
        }

        let reg_fn = self
            .api
            .fns
            .nvEncRegisterResource
            .ok_or(abi::NV_ENC_ERR_UNIMPLEMENTED)?;
        let registered = {
            let _lifecycle = crate::nvenc_encoder::nvenc_lifecycle_lock()
                .read()
                .unwrap_or_else(|p| p.into_inner());
            self.gpu.with_ctx(|_| unsafe {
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
            })?
        };
        self.array_cache.push(CachedArrayRegistration {
            image: Arc::clone(image),
            surface_aborted: Arc::clone(surface_aborted),
            surface_key,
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

        let _lifecycle = crate::nvenc_encoder::nvenc_lifecycle_lock()
            .read()
            .unwrap_or_else(|p| p.into_inner());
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
        if self.gpu.is_poisoned() {
            return Err(EncoderError::Write(
                "HPRS CUDA context is poisoned; recreating encoder".into(),
            ));
        }
        if handle.is_aborted() || stop.load(std::sync::atomic::Ordering::Acquire) {
            return Err(EncoderError::Write(
                "HPRS surface aborted or viewer stopped".into(),
            ));
        }
        self.release_completed_signaled_sem();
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
        if handle.is_aborted() || stop.load(Ordering::Acquire) {
            return Err(EncoderError::Write(
                "HPRS surface aborted after render wait".into(),
            ));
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
            match self.get_or_register_cuda_array(
                image,
                &handle.surface_aborted,
                handle.surface_key,
                nvenc_fmt,
            ) {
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
            let encode_res = self.submit_and_lock(registered, 0, force_keyframe, out);
            match encode_res {
                Ok(kf) => {
                    if !is_keepalive {
                        if let Some(s) = sem {
                            let read_ev = self.image_read_done_ev;
                            let (signaled_ok, ev_recorded) = self.gpu.with_ctx(|lib| unsafe {
                                let res = s.enqueue_signal_on_stream(
                                    lib,
                                    stream,
                                    handle.signal_timeline_value,
                                );
                                let rec = Self::record_ev_locked(&self.gpu, lib, read_ev, stream);
                                (res.is_ok(), rec)
                            });
                            if ev_recorded {
                                self.image_read_ev_pending = true;
                            }
                            handle.mark_signaled();
                            if signaled_ok {
                                // Keep `sem` alive until `image_read_done_ev` confirms the async
                                // signal on `io_stream` completed.
                                if let Some((prev_sem, _)) = self.last_signaled_sem.replace((
                                    Arc::clone(s),
                                    Arc::clone(&handle.surface_aborted),
                                )) {
                                    enqueue_deferred_drop(prev_sem);
                                }
                            }
                        }
                    }
                    self.nv12_surface_populated = false;
                    kf
                }
                Err(e) => {
                    // Ensure `io_stream` is idle before returning so caller teardown cannot
                    // destroy resources still referenced by NVENC/CUDA.
                    if !self.drain_io_stream_bounded(IO_STREAM_DRAIN_TIMEOUT) {
                        self.stream_poisoned = true;
                    }
                    return Err(e);
                }
            }
        } else {
            // Keepalive re-encode on cached VRAM NV12 surface when already populated.
            if is_keepalive && self.nv12_surface_populated {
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

            let read_ev = self.image_read_done_ev;
            let mut signaled_sem_on_io = false;
            let mut ev_recorded = false;
            let launch_res: Result<(), String> = self.gpu.with_ctx(|lib| unsafe {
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
                        let sig_res = s.enqueue_signal_on_stream(
                            lib,
                            stream,
                            handle.signal_timeline_value,
                        );
                        handle.mark_signaled();
                        signaled_sem_on_io = sig_res.is_ok();
                    }
                }
                ev_recorded = Self::record_ev_locked(&self.gpu, lib, read_ev, stream);
                Ok(())
            });
            if ev_recorded {
                self.image_read_ev_pending = true;
            }
            launch_res.map_err(EncoderError::Write)?;
            if signaled_sem_on_io {
                if let Some(s) = sem {
                    if let Some((prev_sem, _)) = self
                        .last_signaled_sem
                        .replace((Arc::clone(s), Arc::clone(&handle.surface_aborted)))
                    {
                        enqueue_deferred_drop(prev_sem);
                    }
                }
            }

            // If `nvEncSetIOCudaStreams` failed/unavailable, `io_stream` (`CU_STREAM_NON_BLOCKING`)
            // does NOT implicitly synchronize with NVENC's default stream; wait explicitly now so
            // NVENC reads finished NV12 pixels and PTX finishes reading `image.tex_obj`.
            if !self.io_streams_bound && !self.wait_image_read_done_ev(IO_STREAM_DRAIN_TIMEOUT) {
                self.stream_poisoned = true;
                return Err(EncoderError::Write(
                    "PTX->NV12 io_stream did not complete before NVENC".into(),
                ));
            }

            let encode_res =
                self.submit_and_lock(nv12_reg, nv12_pitch as u32, force_keyframe, out);

            // Guarantee the PTX kernel reading `image.tex_obj` (and any queued semaphore signal)
            // has completed on `io_stream` BEFORE returning (on BOTH Ok and Err!) so dropping
            // `handle` can never unmap `CUtexObject`/`CUmipmappedArray`/`CUexternalMemory` out
            // from under `GPCCLIENT_T1_0` (Xid 31 `FAULT_PDE`). On the normal `Ok` path,
            // `nvEncLockBitstream` already waited for NVENC/PTX, so this returns in `< 1 µs`.
            if !self.wait_image_read_done_ev(IO_STREAM_DRAIN_TIMEOUT) {
                self.stream_poisoned = true;
            }

            let kf = encode_res?;
            self.nv12_surface_populated = true;
            kf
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
        !self.gpu.is_poisoned()
            && self.gpu.device == cuda_device
            && self.width == (width.max(16) & !1)
            && self.height == (height.max(16) & !1)
            && self.fps == fps.max(1)
            && self.codec == codec
    }
}

impl Drop for CudaDirectNvenc {
    fn drop(&mut self) {
        let fns = &self.api.fns;
        if !self.stream_poisoned
            && !self.gpu.is_poisoned()
            && !self.drain_io_stream_bounded(IO_STREAM_DRAIN_TIMEOUT)
        {
            self.stream_poisoned = true;
        }
        // Unregister ALL cached NVENC `CUarray` registrations BEFORE releasing their strong
        // `Arc<CudaImportedImage>` references so `cuMipmappedArrayDestroy` /
        // `cuDestroyExternalMemory` never runs while NVENC still holds a handle to the array.
        let mut deferred_images: Vec<Arc<CudaImportedImage>> =
            Vec::with_capacity(self.array_cache.len());
        {
            let _lifecycle = crate::nvenc_encoder::nvenc_lifecycle_lock()
                .write()
                .unwrap_or_else(|p| p.into_inner());
            self.gpu.with_ctx(|lib| unsafe {
                if let Some(unreg_fn) = fns.nvEncUnregisterResource {
                    for entry in self.array_cache.drain(..) {
                        let _ = unreg_fn(self.encoder, entry.registered);
                        deferred_images.push(entry.image);
                    }
                    if let Some(surf) = self.nv12_surface.take() {
                        let _ = unreg_fn(self.encoder, surf.registered);
                        let _ = (lib.cu_mem_free)(surf.dev_ptr);
                    }
                } else {
                    for entry in self.array_cache.drain(..) {
                        deferred_images.push(entry.image);
                    }
                    if let Some(surf) = self.nv12_surface.take() {
                        let _ = (lib.cu_mem_free)(surf.dev_ptr);
                    }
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
                if let (false, Some(ev_destroy)) =
                    (self.image_read_done_ev.is_null(), lib.cu_event_destroy)
                {
                    let _ = ev_destroy(self.image_read_done_ev);
                }
                if let (false, Some(ev_destroy)) =
                    (self.render_done_ev.is_null(), lib.cu_event_destroy)
                {
                    let _ = ev_destroy(self.render_done_ev);
                }
                if !self.io_stream.is_null() {
                    let _ = (lib.cu_stream_destroy)(*self.io_stream);
                }
            });
        }
        // Release images and last signaled semaphore strictly AFTER `io_stream` drained and
        // NVENC unregistered all resources.
        if !deferred_images.is_empty() {
            enqueue_deferred_drop(deferred_images);
        }
        if let Some((sem, _)) = self.last_signaled_sem.take() {
            enqueue_deferred_drop(sem);
        }
        if let Some(ref s) = self.stats {
            s.unregister_encoder(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_direct_nvenc_rejects_raw_bgra_and_matches_config_when_gpu_available() {
        let Ok(gpu) = CudaGpuContext::retain(0, None, None) else {
            return;
        };
        let gpu = Arc::new(gpu);
        // RawBgra is never accepted by NVENC
        assert!(CudaDirectNvenc::new(
            Arc::clone(&gpu),
            1280,
            720,
            60,
            VideoCodec::RawBgra,
            8000,
            None,
        )
        .is_err());

        // If hardware NVENC is available on this host, verify init, config matching, bitrate update & drop.
        if let Ok(mut enc) = CudaDirectNvenc::new(
            Arc::clone(&gpu),
            1281, // odd width rounded down to even 1280
            721,  // odd height rounded down to even 720
            60,
            VideoCodec::H264,
            8000,
            None,
        ) {
            assert!(!enc.is_context_poisoned());
            assert!(enc.matches_config(gpu.device, 1280, 720, 60, VideoCodec::H264));
            assert!(enc.matches_config(gpu.device, 1281, 721, 60, VideoCodec::H264));
            assert!(!enc.matches_config(gpu.device, 1920, 1080, 60, VideoCodec::H264));
            assert!(!enc.matches_config(gpu.device, 1280, 720, 30, VideoCodec::H264));
            assert!(!enc.matches_config(gpu.device, 1280, 720, 60, VideoCodec::Hevc));
            assert!(!enc.matches_config(gpu.device + 1, 1280, 720, 60, VideoCodec::H264));
            enc.set_target_bitrate_kbps(12_000);
            enc.prune_stale_array_cache(None);
        }
    }
}
