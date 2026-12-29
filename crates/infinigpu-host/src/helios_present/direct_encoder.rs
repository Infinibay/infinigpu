//! Multi-vendor GPU-resident direct encoder frame-sink abstraction.
//!
//! Currently backed by NVIDIA [`CudaDirectNvenc`]; structured as an enum so AMD/Intel
//! `VaapiPrime2` or `VulkanVideoDirect` sinks drop in cleanly without changing `server.rs`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use infinigpu_proto::VideoCodec;
use log::warn;
use rusty_nvenc::abi::{
    self, NvEncodeAPICreateInstanceFn, Zeroed, GUID, NVENCSTATUS, NV_ENCODE_API_FUNCTION_LIST,
    NV_ENCODE_API_FUNCTION_LIST_VER, NV_ENC_CODEC_AV1_GUID, NV_ENC_CODEC_H264_GUID,
    NV_ENC_CODEC_HEVC_GUID, NV_ENC_H264_PROFILE_HIGH_GUID, NV_ENC_HEVC_PROFILE_MAIN_GUID,
    NV_ENC_SUCCESS,
};

use crate::nvenc_encoder::{EncodedFrameMeta, EncoderError, GlobalEncoderStats};

use super::cuda_ext::{
    poll_render_ready, CuEvent, CuStream, CudaGpuContext, CudaImportedTimelineSemaphore,
    GpuFrameHandle, GpuFramePayload, RenderWaitOutcome, CUDA_ERROR_NOT_READY, CUDA_SUCCESS,
    MAX_CONSECUTIVE_RENDER_TIMEOUTS, RENDER_WAIT_TIMEOUT,
};
use super::cuda_nvenc::CudaDirectNvenc;

/// Polls `ev` via `cuEventQuery` for up to `timeout` without ever blocking unconditionally in the
/// CUDA driver.
pub(super) fn drain_cuda_event_bounded(
    gpu: &CudaGpuContext,
    ev: CuEvent,
    timeout: Duration,
    stop: &AtomicBool,
    aborted: &AtomicBool,
) -> RenderWaitOutcome {
    if ev.is_null() {
        return RenderWaitOutcome::Ready;
    }
    let Some(query_fn) = gpu.lib.cu_event_query else {
        return RenderWaitOutcome::Ready;
    };
    poll_render_ready(
        || {
            gpu.with_ctx(|_| unsafe {
                match query_fn(ev) {
                    CUDA_SUCCESS => Ok(true),
                    CUDA_ERROR_NOT_READY => Ok(false),
                    rc => {
                        gpu.check_fatal_rc(rc, "cuEventQuery");
                        Err(format!("cuEventQuery failed: rc={rc}"))
                    }
                }
            })
        },
        timeout,
        stop,
        aborted,
    )
}

/// Enqueues `cuWaitExternalSemaphoresAsync` + `cuEventRecord` on `stream` and polls boundedly
/// until the render semaphore signals, `stop`/`surface_aborted` triggers, or `RENDER_WAIT_TIMEOUT`
/// elapses.
///
/// - Viewer disconnect (`stop` set while surface is still alive): returns immediately without
///   poisoning `surface_aborted` or prematurely force-signaling Vulkan's monotonic timeline.
/// - `UnregisterSurface` / HPRS EOF (`surface_aborted` set): force-unblocks `stream` and returns.
/// - Catastrophic timeout (`RENDER_WAIT_TIMEOUT`): force-unblocks `stream`, increments the
///   surface's consecutive timeout counter, and only permanently aborts the surface once
///   `MAX_CONSECUTIVE_RENDER_TIMEOUTS` consecutive stalls occur.
pub(super) fn wait_render_timeline_bounded(
    gpu: &CudaGpuContext,
    stream: CuStream,
    ev: CuEvent,
    sem: &CudaImportedTimelineSemaphore,
    handle: &GpuFrameHandle,
    stop: &AtomicBool,
    stream_poisoned: &mut bool,
) -> Result<(), EncoderError> {
    let event_recorded = gpu
        .with_ctx(|lib| unsafe {
            sem.enqueue_wait_on_stream(lib, stream, handle.wait_timeline_value)?;
            let rec_ok = if let (false, Some(rec)) = (ev.is_null(), lib.cu_event_record) {
                rec(ev, stream) == CUDA_SUCCESS
            } else {
                false
            };
            Ok(rec_ok)
        })
        .map_err(EncoderError::Write)?;

    if !event_recorded {
        handle.surface_timeouts.store(0, Ordering::Release);
        return Ok(());
    }
    let outcome =
        drain_cuda_event_bounded(gpu, ev, RENDER_WAIT_TIMEOUT, stop, &handle.surface_aborted);
    if outcome == RenderWaitOutcome::Ready {
        handle.surface_timeouts.store(0, Ordering::Release);
        return Ok(());
    }

    // Viewer disconnected while the guest app is still alive: do NOT poison the surface or
    // prematurely force-signal Vulkan's timeline; let `GpuFrameHandle::drop` emit async
    // `passthrough_async(wait -> signal)` cleanly.
    if outcome == RenderWaitOutcome::Aborted && stop.load(Ordering::Acquire) && !handle.is_aborted()
    {
        *stream_poisoned = true;
        return Err(EncoderError::Write(
            "viewer stopped during HPRS render wait".into(),
        ));
    }

    if outcome == RenderWaitOutcome::TimedOut {
        let count = handle.surface_timeouts.fetch_add(1, Ordering::AcqRel) + 1;
        warn!(
            "CudaDirectNvenc render-wait TimedOut ({}/{}) after {:?} for surface {:?} (wait_val={}, signal_val={}); force-unblocking stream",
            count,
            MAX_CONSECUTIVE_RENDER_TIMEOUTS,
            RENDER_WAIT_TIMEOUT,
            handle.surface_key,
            handle.wait_timeline_value,
            handle.signal_timeline_value
        );
        if count >= MAX_CONSECUTIVE_RENDER_TIMEOUTS {
            handle.mark_aborted();
        }
    } else {
        warn!(
            "CudaDirectNvenc render-wait Aborted for surface {:?} (wait_val={}, signal_val={}); force-unblocking stream",
            handle.surface_key, handle.wait_timeline_value, handle.signal_timeline_value
        );
    }

    handle.mark_signaled();
    let target = handle.wait_timeline_value.max(handle.signal_timeline_value);
    let _ = sem.force_signal_on_recovery_stream(target);
    let never = AtomicBool::new(false);
    if drain_cuda_event_bounded(gpu, ev, Duration::from_millis(15), &never, &never)
        != RenderWaitOutcome::Ready
    {
        *stream_poisoned = true;
    }
    Err(if outcome == RenderWaitOutcome::TimedOut {
        EncoderError::Timeout
    } else {
        EncoderError::Write("HPRS render wait aborted".into())
    })
}

pub(super) struct NvencApiLib {
    _handle: *mut c_void,
    pub(super) fns: Box<NV_ENCODE_API_FUNCTION_LIST>,
}

unsafe impl Send for NvencApiLib {}
unsafe impl Sync for NvencApiLib {}

pub(super) fn load_nvenc_api() -> Option<&'static NvencApiLib> {
    static API: OnceLock<Option<NvencApiLib>> = OnceLock::new();
    API.get_or_init(|| unsafe {
        let handle = libc::dlopen(
            c"libnvidia-encode.so.1".as_ptr(),
            libc::RTLD_NOW | libc::RTLD_LOCAL,
        );
        if handle.is_null() {
            return None;
        }
        let sym = libc::dlsym(handle, c"NvEncodeAPICreateInstance".as_ptr());
        if sym.is_null() {
            libc::dlclose(handle);
            return None;
        }
        let create_instance: NvEncodeAPICreateInstanceFn = std::mem::transmute(sym);
        let mut fns = Box::new(NV_ENCODE_API_FUNCTION_LIST::ZERO);
        fns.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        let st = create_instance(&mut *fns);
        if st != NV_ENC_SUCCESS {
            libc::dlclose(handle);
            return None;
        }
        Some(NvencApiLib {
            _handle: handle,
            fns,
        })
    })
    .as_ref()
}

pub(super) fn check_nvenc(call: &str, status: NVENCSTATUS) -> Result<(), EncoderError> {
    if status == NV_ENC_SUCCESS {
        Ok(())
    } else {
        Err(EncoderError::Write(format!(
            "{call} failed (NVENCSTATUS={})",
            status.0
        )))
    }
}

pub(super) fn codec_guid(codec: VideoCodec) -> Result<GUID, EncoderError> {
    match codec {
        VideoCodec::H264 => Ok(NV_ENC_CODEC_H264_GUID),
        VideoCodec::Hevc => Ok(NV_ENC_CODEC_HEVC_GUID),
        VideoCodec::Av1 => Ok(NV_ENC_CODEC_AV1_GUID),
        VideoCodec::RawBgra => Err(EncoderError::Spawn(
            "CudaDirectNvenc does not encode RawBgra".into(),
        )),
    }
}

pub(super) fn profile_guid(codec: VideoCodec) -> Result<GUID, EncoderError> {
    match codec {
        VideoCodec::H264 => Ok(NV_ENC_H264_PROFILE_HIGH_GUID),
        VideoCodec::Hevc => Ok(NV_ENC_HEVC_PROFILE_MAIN_GUID),
        VideoCodec::Av1 => Ok(abi::NV_ENC_AV1_PROFILE_MAIN_GUID),
        VideoCodec::RawBgra => Err(EncoderError::Spawn(
            "CudaDirectNvenc does not encode RawBgra".into(),
        )),
    }
}

/// Multi-vendor GPU-resident direct hardware encoder.
pub enum GpuDirectEncoder {
    CudaNvenc(Box<CudaDirectNvenc>),
}

impl GpuDirectEncoder {
    pub fn new_for_handle(
        handle: &GpuFrameHandle,
        out_width: u16,
        out_height: u16,
        fps: u16,
        codec: VideoCodec,
        bitrate_kbps: u32,
        stats: Option<Arc<GlobalEncoderStats>>,
    ) -> Result<Self, EncoderError> {
        match &handle.payload {
            GpuFramePayload::Cuda { image, .. } => {
                let enc = CudaDirectNvenc::new(
                    Arc::clone(&image.gpu),
                    out_width,
                    out_height,
                    fps,
                    codec,
                    bitrate_kbps,
                    stats,
                )?;
                Ok(Self::CudaNvenc(Box::new(enc)))
            }
            #[cfg(test)]
            GpuFramePayload::TestHook { .. } => Err(EncoderError::Spawn(
                "TestHook GpuFrameHandle cannot initialize hardware encoder".into(),
            )),
        }
    }

    #[inline]
    pub fn matches_handle(
        &self,
        handle: &GpuFrameHandle,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
    ) -> bool {
        match (self, &handle.payload) {
            (Self::CudaNvenc(enc), GpuFramePayload::Cuda { image, .. }) => {
                enc.matches_config(image.gpu.device, width, height, fps, codec)
            }
            #[cfg(test)]
            (_, GpuFramePayload::TestHook { .. }) => false,
        }
    }

    pub fn set_target_bitrate_kbps(&mut self, kbps: u32) {
        match self {
            Self::CudaNvenc(enc) => enc.set_target_bitrate_kbps(kbps),
        }
    }

    pub fn needs_array_registration(&self, handle: &GpuFrameHandle) -> bool {
        match self {
            Self::CudaNvenc(enc) => enc.needs_array_registration(handle),
        }
    }

    pub fn needs_array_cache_maintenance(&self, handle: &GpuFrameHandle) -> bool {
        match self {
            Self::CudaNvenc(enc) => enc.needs_array_cache_maintenance(handle),
        }
    }

    pub fn prewarm_array_for_handle(&mut self, handle: &GpuFrameHandle) {
        match self {
            Self::CudaNvenc(enc) => enc.prewarm_array_for_handle(handle),
        }
    }

    pub fn maintain_array_cache_for_handle(&mut self, handle: &GpuFrameHandle) {
        match self {
            Self::CudaNvenc(enc) => enc.maintain_array_cache_for_handle(handle),
        }
    }

    pub fn prune_stale_array_cache(&mut self, active_surface: Option<(u64, u64)>) {
        match self {
            Self::CudaNvenc(enc) => enc.prune_stale_array_cache(active_surface),
        }
    }

    pub fn is_context_poisoned(&self) -> bool {
        match self {
            Self::CudaNvenc(enc) => enc.is_context_poisoned(),
        }
    }

    pub fn encode_gpu_frame_into(
        &mut self,
        handle: &GpuFrameHandle,
        force_keyframe: bool,
        is_keepalive: bool,
        stop: &AtomicBool,
        out: &mut Vec<u8>,
    ) -> Result<EncodedFrameMeta, EncoderError> {
        match self {
            Self::CudaNvenc(enc) => {
                enc.encode_gpu_frame_into(handle, force_keyframe, is_keepalive, stop, out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvenc_status_and_guid_mappings() {
        assert!(check_nvenc("ok_call", NV_ENC_SUCCESS).is_ok());
        let err = check_nvenc("fail_call", NVENCSTATUS(8)).unwrap_err();
        assert!(err.to_string().contains("fail_call"));
        assert!(err.to_string().contains("8"));

        assert_eq!(codec_guid(VideoCodec::H264).unwrap(), NV_ENC_CODEC_H264_GUID);
        assert_eq!(codec_guid(VideoCodec::Hevc).unwrap(), NV_ENC_CODEC_HEVC_GUID);
        assert_eq!(codec_guid(VideoCodec::Av1).unwrap(), NV_ENC_CODEC_AV1_GUID);
        assert!(codec_guid(VideoCodec::RawBgra).is_err());

        assert_eq!(
            profile_guid(VideoCodec::H264).unwrap(),
            NV_ENC_H264_PROFILE_HIGH_GUID
        );
        assert_eq!(
            profile_guid(VideoCodec::Hevc).unwrap(),
            NV_ENC_HEVC_PROFILE_MAIN_GUID
        );
        assert_eq!(
            profile_guid(VideoCodec::Av1).unwrap(),
            abi::NV_ENC_AV1_PROFILE_MAIN_GUID
        );
        assert!(profile_guid(VideoCodec::RawBgra).is_err());
    }

    #[test]
    fn direct_encoder_rejects_test_hook_handle() {
        let handle = GpuFrameHandle::new_test_hook(
            (1, 1),
            1280,
            720,
            1,
            2,
            Arc::new(|_, _| {}),
        );
        let res = GpuDirectEncoder::new_for_handle(
            &handle,
            1280,
            720,
            60,
            VideoCodec::H264,
            8000,
            None,
        );
        assert!(res.is_err());
    }
}
