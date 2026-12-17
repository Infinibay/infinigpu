use gpu_video::parameters::{
    ColorRange, EncoderOutputParameters, EncoderParametersH264, EncoderParametersH265,
    EncoderPreset, EncoderUsage, ProfileH264, ProfileH265, RateControl, VideoDeviceDescriptor,
    VideoInstanceDescriptor, VideoParameters,
};
use gpu_video::{BytesEncoderH264, BytesEncoderH265, InputFrame, RawFrameRef, VideoInstance};
use infinigpu_proto::VideoCodec;
use log::{info, warn};
use serde::Serialize;
use std::num::NonZeroU32;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EncoderError {
    #[error("failed to initialize hardware encoder: {0}")]
    Spawn(String),
    #[error("invalid frame size: expected {expected} bytes, got {actual}")]
    InvalidFrameSize { expected: usize, actual: usize },
    #[error("encoder write failed: {0}")]
    Write(String),
    #[error("encoder timed out waiting for output")]
    Timeout,
    #[error("encoder process exited unexpectedly")]
    ProcessExited,
}

#[derive(Debug, Clone)]
pub struct EncodedFrame {
    pub frame_id: u64,
    pub codec: VideoCodec,
    pub width: u16,
    pub height: u16,
    pub encode_us: u32,
    pub is_keyframe: bool,
    pub using_nvenc: bool,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct EncoderStatsSnapshot {
    pub frames_encoded: u64,
    pub total_encode_us: u64,
    pub avg_encode_us: u64,
    pub bytes_encoded: u64,
    pub active_encoders: u32,
    pub nvenc_encoders: u32,
}

#[derive(Default)]
pub struct GlobalEncoderStats {
    inner: Mutex<GlobalStatsInner>,
}

#[derive(Default)]
struct GlobalStatsInner {
    frames_encoded: u64,
    total_encode_us: u64,
    bytes_encoded: u64,
    active_encoders: u32,
    nvenc_encoders: u32,
}

impl GlobalEncoderStats {
    pub fn register_encoder(&self, using_nvenc: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.active_encoders += 1;
            if using_nvenc {
                g.nvenc_encoders += 1;
            }
        }
    }

    pub fn unregister_encoder(&self, using_nvenc: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.active_encoders = g.active_encoders.saturating_sub(1);
            if using_nvenc {
                g.nvenc_encoders = g.nvenc_encoders.saturating_sub(1);
            }
        }
    }

    pub fn record_frame(&self, encode_us: u32, bytes: usize) {
        if let Ok(mut g) = self.inner.lock() {
            g.frames_encoded += 1;
            g.total_encode_us += encode_us as u64;
            g.bytes_encoded += bytes as u64;
        }
    }

    pub fn snapshot(&self) -> EncoderStatsSnapshot {
        let g = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return EncoderStatsSnapshot::default(),
        };
        let avg = g.total_encode_us.checked_div(g.frames_encoded).unwrap_or(0);
        EncoderStatsSnapshot {
            frames_encoded: g.frames_encoded,
            total_encode_us: g.total_encode_us,
            avg_encode_us: avg,
            bytes_encoded: g.bytes_encoded,
            active_encoders: g.active_encoders,
            nvenc_encoders: g.nvenc_encoders,
        }
    }
}

#[derive(Default)]
struct ExternalFrameInner {
    generation: u64,
    frame: Option<(u16, u16, Arc<Vec<u8>>)>,
}

/// Shared slot for externally pushed frames (e.g., via `PresentFrame`, RFB bridge, or shared memory).
#[derive(Clone, Default)]
pub struct ExternalFrameSlot {
    inner: Arc<(Mutex<ExternalFrameInner>, Condvar)>,
}

impl ExternalFrameSlot {
    pub fn push(&self, width: u16, height: u16, bgra: Vec<u8>) {
        self.push_arc(width, height, Arc::new(bgra));
    }

    pub fn push_arc(&self, width: u16, height: u16, bgra: Arc<Vec<u8>>) {
        let (lock, cvar) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            guard.generation = guard.generation.wrapping_add(1);
            guard.frame = Some((width, height, bgra));
            cvar.notify_all();
        }
    }

    pub fn latest(&self) -> Option<(u16, u16, Arc<Vec<u8>>)> {
        let (lock, _) = &*self.inner;
        lock.lock().ok().and_then(|g| g.frame.clone())
    }

    /// Waits up to `timeout` for a frame newer than `last_gen` to arrive.
    /// Returns immediately if a newer frame is already present, or returns the
    /// latest cached frame (if any) on timeout so callers can send a heartbeat.
    pub fn wait_for_frame(
        &self,
        last_gen: u64,
        timeout: Duration,
    ) -> Option<(u64, u16, u16, Arc<Vec<u8>>)> {
        let (lock, cvar) = &*self.inner;
        let mut guard = lock.lock().ok()?;
        if guard.generation == last_gen || guard.frame.is_none() {
            let deadline = Instant::now() + timeout;
            while guard.generation == last_gen || guard.frame.is_none() {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let (g, res) = cvar.wait_timeout(guard, rem).ok()?;
                guard = g;
                if res.timed_out() {
                    break;
                }
            }
        }
        guard
            .frame
            .as_ref()
            .map(|(w, h, data)| (guard.generation, *w, *h, data.clone()))
    }

    pub fn take(&self) -> Option<(u16, u16, Vec<u8>)> {
        let (lock, _) = &*self.inner;
        lock.lock().ok().and_then(|mut g| {
            g.frame
                .take()
                .map(|(w, h, arc)| (w, h, Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone())))
        })
    }

    pub fn clear(&self) {
        let (lock, _) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            guard.frame = None;
        }
    }
}

enum VulkanEncoderInner {
    H264(BytesEncoderH264),
    Hevc(BytesEncoderH265),
}

/// Native multi-vendor hardware encoder powered by `gpu-video`
/// (Vulkan Video on Linux/Windows for AMD, Intel, NVIDIA; VideoToolbox on macOS).
/// Used as the hardware fallback when NVIDIA NVENC is unavailable or on non-NVIDIA GPUs.
struct VulkanVideoEncoderWorker {
    encoder: VulkanEncoderInner,
    rx: Receiver<Vec<u8>>,
    nv12_buf: Vec<u8>,
    width: u32,
    height: u32,
    pts: u64,
    adapter_name: String,
}

impl VulkanVideoEncoderWorker {
    fn new(
        gpu_index: u32,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
    ) -> Result<Self, EncoderError> {
        let w = width as u32;
        let h = height as u32;
        let w_nz = NonZeroU32::new(w).ok_or_else(|| EncoderError::Spawn("width is 0".into()))?;
        let h_nz = NonZeroU32::new(h).ok_or_else(|| EncoderError::Spawn("height is 0".into()))?;
        let fps_u32 = (fps.max(1)) as u32;
        let pixels = (w as u64) * (h as u64);
        let (avg_bps, max_bps) = if pixels <= 1280 * 800 {
            (8_000_000u64, 12_000_000u64)
        } else if pixels <= 1920 * 1200 {
            (14_000_000u64, 20_000_000u64)
        } else {
            (22_000_000u64, 30_000_000u64)
        };

        let instance = VideoInstance::new(&VideoInstanceDescriptor::default())
            .map_err(|e| EncoderError::Spawn(format!("Vulkan Video instance init failed: {e}")))?;

        let mut adapters: Vec<_> = instance
            .iter_adapters()
            .map_err(|e| EncoderError::Spawn(format!("Vulkan Video adapter enum failed: {e}")))?
            .filter(|a| {
                a.supports_encoding()
                    && match codec {
                        VideoCodec::H264 => a.info().encode_capabilities.h264.is_some(),
                        VideoCodec::Hevc => a.info().encode_capabilities.h265.is_some(),
                        VideoCodec::RawBgra => false,
                    }
            })
            .collect();

        if adapters.is_empty() {
            return Err(EncoderError::Spawn(format!(
                "no GPU adapter supports Vulkan Video {codec:?} encoding"
            )));
        }

        let idx = (gpu_index as usize).min(adapters.len() - 1);
        let adapter = adapters.swap_remove(idx);
        let info = adapter.info().clone();
        let adapter_name = format!("{} ({})", info.name, info.driver_name);

        let device = adapter.create_device(&VideoDeviceDescriptor::default()).map_err(|e| {
            EncoderError::Spawn(format!(
                "Vulkan Video device init failed on {adapter_name}: {e}"
            ))
        })?;

        let input_parameters = VideoParameters {
            width: w_nz,
            height: h_nz,
            target_framerate: fps_u32.into(),
        };
        let idr_period = NonZeroU32::new(fps_u32.saturating_mul(2).max(30));
        let max_references = NonZeroU32::new(1);
        let rate_controls = [
            RateControl::VariableBitrate {
                average_bitrate: avg_bps,
                max_bitrate: max_bps,
                virtual_buffer_size: Duration::from_millis(100),
            },
            RateControl::ConstantBitrate {
                bitrate: avg_bps,
                virtual_buffer_size: Duration::from_millis(100),
            },
            RateControl::Disabled,
        ];

        let mut last_err = String::new();
        for rc in rate_controls {
            let (tx, rx) = mpsc::channel();
            let created = match codec {
                VideoCodec::H264 => {
                    let output_parameters = EncoderOutputParameters {
                        profile: ProfileH264::Baseline,
                        idr_period,
                        max_references,
                        rate_control: rc,
                        preset: EncoderPreset::LowLatency,
                        usage_flags: Some(EncoderUsage::Streaming),
                        inline_stream_params: Some(true),
                        color_space: None,
                        color_range: Some(ColorRange::Limited),
                    };
                    device
                        .create_bytes_encoder_h264(
                            EncoderParametersH264 {
                                input_parameters,
                                output_parameters,
                                max_in_flight_submissions: Some(0),
                            },
                            move |chunk| {
                                let _ = tx.send(chunk.data);
                            },
                        )
                        .map(VulkanEncoderInner::H264)
                }
                VideoCodec::Hevc => {
                    let output_parameters = EncoderOutputParameters {
                        profile: ProfileH265::Main,
                        idr_period,
                        max_references,
                        rate_control: rc,
                        preset: EncoderPreset::LowLatency,
                        usage_flags: Some(EncoderUsage::Streaming),
                        inline_stream_params: Some(true),
                        color_space: None,
                        color_range: Some(ColorRange::Limited),
                    };
                    device
                        .create_bytes_encoder_h265(
                            EncoderParametersH265 {
                                input_parameters,
                                output_parameters,
                                max_in_flight_submissions: Some(0),
                            },
                            move |chunk| {
                                let _ = tx.send(chunk.data);
                            },
                        )
                        .map(VulkanEncoderInner::Hevc)
                }
                VideoCodec::RawBgra => {
                    return Err(EncoderError::Spawn(
                        "RawBgra does not use Vulkan Video".into(),
                    ));
                }
            };

            match created {
                Ok(encoder) => {
                    return Ok(Self {
                        encoder,
                        rx,
                        nv12_buf: vec![0u8; (w as usize) * (h as usize) * 3 / 2],
                        width: w,
                        height: h,
                        pts: 0,
                        adapter_name,
                    });
                }
                Err(e) => {
                    last_err = format!("{e}");
                }
            }
        }

        Err(EncoderError::Spawn(format!(
            "Vulkan Video {codec:?} encoder init failed on {adapter_name}: {last_err}"
        )))
    }

    fn encode(&mut self, bgra: &[u8], force_keyframe: bool) -> Result<Vec<u8>, EncoderError> {
        bgra_to_nv12(bgra, self.width as usize, self.height as usize, &mut self.nv12_buf);
        let frame = InputFrame {
            data: RawFrameRef {
                frame: &self.nv12_buf,
                width: self.width,
                height: self.height,
            },
            pts: Some(self.pts),
        };
        self.pts = self.pts.wrapping_add(1);

        let res = match &mut self.encoder {
            VulkanEncoderInner::H264(enc) => enc.encode(&frame, force_keyframe),
            VulkanEncoderInner::Hevc(enc) => enc.encode(&frame, force_keyframe),
        };
        res.map_err(|e| EncoderError::Write(e.to_string()))?;

        let mut data = match self.rx.recv_timeout(Duration::from_millis(500)) {
            Ok(chunk) => chunk,
            Err(mpsc::RecvTimeoutError::Timeout) => return Err(EncoderError::Timeout),
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(EncoderError::ProcessExited),
        };
        while let Ok(chunk) = self.rx.try_recv() {
            data.extend_from_slice(&chunk);
        }
        Ok(data)
    }
}

/// Fast parallel integer BT.601 BGRA8 -> NV12 conversion directly into `dst` (Y plane then interleaved UV).
/// Processes 2x2 pixel blocks in one pass so chroma subsampling and luma writes share cache lines.
fn bgra_to_nv12_rows(
    bgra_rows: &[u8],
    width: usize,
    y_rows: &mut [u8],
    uv_rows: &mut [u8],
) {
    let row_bytes = width * 4;
    let pair_rows = y_rows.len() / (width * 2);
    for pair in 0..pair_rows {
        let s_off = pair * 2 * row_bytes;
        let src0 = bgra_rows[s_off..s_off + row_bytes].as_chunks::<8>().0;
        let src1 = bgra_rows[s_off + row_bytes..s_off + 2 * row_bytes].as_chunks::<8>().0;
        let y_off = pair * 2 * width;
        let (y_r0, y_r1) = y_rows[y_off..y_off + 2 * width].split_at_mut(width);
        let y_row0 = y_r0.as_chunks_mut::<2>().0;
        let y_row1 = y_r1.as_chunks_mut::<2>().0;
        let uv_row = uv_rows[pair * width..(pair + 1) * width].as_chunks_mut::<2>().0;

        for ((((p0, p1), dy0), dy1), duv) in src0
            .iter()
            .zip(src1.iter())
            .zip(y_row0.iter_mut())
            .zip(y_row1.iter_mut())
            .zip(uv_row.iter_mut())
        {
            let b00 = p0[0] as i32;
            let g00 = p0[1] as i32;
            let r00 = p0[2] as i32;

            let b01 = p0[4] as i32;
            let g01 = p0[5] as i32;
            let r01 = p0[6] as i32;

            let b10 = p1[0] as i32;
            let g10 = p1[1] as i32;
            let r10 = p1[2] as i32;

            let b11 = p1[4] as i32;
            let g11 = p1[5] as i32;
            let r11 = p1[6] as i32;

            dy0[0] = (((66 * r00 + 129 * g00 + 25 * b00 + 128) >> 8) + 16) as u8;
            dy0[1] = (((66 * r01 + 129 * g01 + 25 * b01 + 128) >> 8) + 16) as u8;
            dy1[0] = (((66 * r10 + 129 * g10 + 25 * b10 + 128) >> 8) + 16) as u8;
            dy1[1] = (((66 * r11 + 129 * g11 + 25 * b11 + 128) >> 8) + 16) as u8;

            let r_avg = (r00 + r01 + r10 + r11 + 2) >> 2;
            let g_avg = (g00 + g01 + g10 + g11 + 2) >> 2;
            let b_avg = (b00 + b01 + b10 + b11 + 2) >> 2;

            duv[0] = (((-38 * r_avg - 74 * g_avg + 112 * b_avg + 128) >> 8) + 128) as u8;
            duv[1] = (((112 * r_avg - 94 * g_avg - 18 * b_avg + 128) >> 8) + 128) as u8;
        }
    }
}

fn bgra_to_nv12(bgra: &[u8], width: usize, height: usize, dst: &mut [u8]) {
    let y_plane_len = width * height;
    let (y_plane, uv_plane) = dst.split_at_mut(y_plane_len);
    let total_pairs = height / 2;
    let n_threads = if width * height >= 640 * 480 {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(1)
    } else {
        1
    };

    if n_threads <= 1 || total_pairs < 32 {
        bgra_to_nv12_rows(bgra, width, y_plane, uv_plane);
        return;
    }

    let pairs_per_chunk = total_pairs.div_ceil(n_threads);
    let src_chunk_bytes = pairs_per_chunk * 2 * width * 4;
    let y_chunk_bytes = pairs_per_chunk * 2 * width;
    let uv_chunk_bytes = pairs_per_chunk * width;

    std::thread::scope(|s| {
        for ((src_c, y_c), uv_c) in bgra
            .chunks(src_chunk_bytes)
            .zip(y_plane.chunks_mut(y_chunk_bytes))
            .zip(uv_plane.chunks_mut(uv_chunk_bytes))
        {
            s.spawn(move || bgra_to_nv12_rows(src_c, width, y_c, uv_c));
        }
    });
}

enum Nv12Staging {
    Pinned(rusty_nvenc::PinnedBuffer<u8>),
    Heap(Vec<u8>),
}

impl Nv12Staging {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Pinned(b) => b,
            Self::Heap(v) => v,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Pinned(b) => b,
            Self::Heap(v) => v,
        }
    }
}

/// Pure-Rust in-process NVIDIA NVENC hardware encoder (`libnvidia-encode.so.1` + CUDA via `dlopen`).
/// Eliminates the FFmpeg subprocess, OS pipes, and 32 KiB AVIO chunk splitting completely.
struct NativeNvencWorker {
    encoder: rusty_nvenc::Encoder,
    nv12_buf: Nv12Staging,
    width: u32,
    height: u32,
    pts: u64,
}

impl NativeNvencWorker {
    fn new(
        gpu_index: u32,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
    ) -> Result<Self, EncoderError> {
        let w = width as u32;
        let h = height as u32;
        let fps_u32 = (fps.max(1)) as u32;
        let pixels = (w as u64) * (h as u64);
        let (avg_bps, max_bps) = if pixels <= 1280 * 800 {
            (8_000_000u32, 12_000_000u32)
        } else if pixels <= 1920 * 1200 {
            (14_000_000u32, 20_000_000u32)
        } else {
            (22_000_000u32, 30_000_000u32)
        };

        let mut cfg = match codec {
            VideoCodec::H264 => rusty_nvenc::Config::h264(w, h),
            VideoCodec::Hevc => rusty_nvenc::Config::hevc(w, h),
            VideoCodec::RawBgra => {
                return Err(EncoderError::Spawn("RawBgra does not use NVENC".into()));
            }
        };
        cfg.device = gpu_index;
        cfg.frame_rate = (fps_u32, 1);
        cfg.preset = rusty_nvenc::Preset::P1;
        cfg.tuning = rusty_nvenc::Tuning::UltraLowLatency;
        cfg.profile = match codec {
            VideoCodec::H264 => rusty_nvenc::Profile::H264Baseline,
            VideoCodec::Hevc => rusty_nvenc::Profile::HevcMain,
            VideoCodec::RawBgra => rusty_nvenc::Profile::Auto,
        };
        cfg.b_frames = Some(0);
        cfg.zero_reorder_delay = Some(true);
        cfg.output_delay = Some(0);
        cfg.gop_length = Some(fps_u32.saturating_mul(2).max(30));

        let mut br = rusty_nvenc::Bitrate::new(avg_bps);
        br.max = Some(max_bps);
        br.vbv_buffer_size = br.one_frame_vbv((fps_u32, 1)).map(|v| v.saturating_mul(2));
        cfg.rate_control = rusty_nvenc::RateControl::Vbr(br);

        let encoder =
            rusty_nvenc::Encoder::new(&cfg).map_err(|e| EncoderError::Spawn(e.to_string()))?;
        let nv12_buf = match encoder.alloc_pinned_frame::<u8>() {
            Ok(pinned) => Nv12Staging::Pinned(pinned),
            Err(_) => Nv12Staging::Heap(vec![0u8; (w as usize) * (h as usize) * 3 / 2]),
        };

        Ok(Self {
            encoder,
            nv12_buf,
            width: w,
            height: h,
            pts: 0,
        })
    }

    fn encode(&mut self, bgra: &[u8], force_keyframe: bool) -> Result<Vec<u8>, EncoderError> {
        bgra_to_nv12(
            bgra,
            self.width as usize,
            self.height as usize,
            self.nv12_buf.as_mut_slice(),
        );
        let mut frame = rusty_nvenc::Frame::from_nv12(
            self.nv12_buf.as_slice(),
            self.width,
            self.height,
            self.pts,
        )
        .map_err(|e| EncoderError::Write(e.to_string()))?;
        if force_keyframe {
            frame.force_keyframe = true;
        }
        self.pts = self.pts.wrapping_add(1);

        let pkt = self
            .encoder
            .encode(&frame)
            .map_err(|e| EncoderError::Write(e.to_string()))?;
        match pkt {
            Some(p) => Ok(p.data),
            None => Err(EncoderError::Timeout),
        }
    }
}

/// Active native hardware encoder backend (zero subprocesses, zero FFmpeg).
/// - `NativeNvenc`: NVIDIA NVENC via `libnvidia-encode.so.1` + CUDA pinned memory.
/// - `VulkanVideo`: Multi-vendor Vulkan Video (AMD, Intel, NVIDIA) via `gpu-video`.
enum EncoderBackend {
    NativeNvenc(Box<NativeNvencWorker>),
    VulkanVideo(Box<VulkanVideoEncoderWorker>),
}

pub struct NvencEncoder {
    gpu_index: u32,
    width: u16,
    height: u16,
    fps: u16,
    codec: VideoCodec,
    frame_counter: u64,
    worker: Option<EncoderBackend>,
    using_nvenc: bool,
    stats: Option<Arc<GlobalEncoderStats>>,
}

impl NvencEncoder {
    pub fn new(
        gpu_index: u32,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
        stats: Option<Arc<GlobalEncoderStats>>,
    ) -> Result<Self, EncoderError> {
        // Ensure even dimensions for YUV 4:2:0 encoders.
        let w = (width.max(64)) & !1;
        let h = (height.max(64)) & !1;
        let fps = fps.clamp(1, 240);

        let (worker, using_nvenc) = match codec {
            VideoCodec::RawBgra => (None, false),
            VideoCodec::H264 | VideoCodec::Hevc => {
                // Prefer pure-Rust in-process NVENC (zero subprocess, ~1-2ms encode latency).
                match NativeNvencWorker::new(gpu_index, w, h, fps, codec) {
                    Ok(native) => {
                        info!(
                            "Spawned native Rust NVENC {:?} encoder on GPU {} ({}x{}@{}fps, zero-ffmpeg)",
                            codec, gpu_index, w, h, fps
                        );
                        (Some(EncoderBackend::NativeNvenc(Box::new(native))), true)
                    }
                    Err(native_err) => {
                        warn!(
                            "Native NVENC init failed on GPU {} ({}), falling back to Vulkan Video",
                            gpu_index, native_err
                        );
                        let vk = VulkanVideoEncoderWorker::new(gpu_index, w, h, fps, codec)?;
                        info!(
                            "Spawned Vulkan Video {:?} encoder on {} ({}x{}@{}fps)",
                            codec, vk.adapter_name, w, h, fps
                        );
                        (Some(EncoderBackend::VulkanVideo(Box::new(vk))), true)
                    }
                }
            }
        };

        if let Some(ref s) = stats {
            s.register_encoder(using_nvenc);
        }

        Ok(Self {
            gpu_index,
            width: w,
            height: h,
            fps,
            codec,
            frame_counter: 0,
            worker,
            using_nvenc,
            stats,
        })
    }

    pub fn width(&self) -> u16 {
        self.width
    }

    pub fn height(&self) -> u16 {
        self.height
    }

    pub fn fps(&self) -> u16 {
        self.fps
    }

    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    pub fn using_nvenc(&self) -> bool {
        self.using_nvenc
    }

    pub fn encode_frame(&mut self, bgra: &[u8]) -> Result<EncodedFrame, EncoderError> {
        let expected = (self.width as usize) * (self.height as usize) * 4;
        if bgra.len() != expected {
            return Err(EncoderError::InvalidFrameSize {
                expected,
                actual: bgra.len(),
            });
        }

        let t0 = Instant::now();
        let frame_id = self.frame_counter;
        self.frame_counter += 1;

        if self.codec == VideoCodec::RawBgra {
            let encode_us = t0.elapsed().as_micros() as u32;
            if let Some(ref s) = self.stats {
                s.record_frame(encode_us, bgra.len());
            }
            return Ok(EncodedFrame {
                frame_id,
                codec: VideoCodec::RawBgra,
                width: self.width,
                height: self.height,
                encode_us,
                is_keyframe: true,
                using_nvenc: false,
                data: bgra.to_vec(),
            });
        }

        match self.encode_via_worker(bgra, frame_id == 0) {
            Ok(data) => {
                let encode_us = t0.elapsed().as_micros() as u32;
                let is_keyframe = detect_keyframe(&data, self.codec);
                if let Some(ref s) = self.stats {
                    s.record_frame(encode_us, data.len());
                }
                Ok(EncodedFrame {
                    frame_id,
                    codec: self.codec,
                    width: self.width,
                    height: self.height,
                    encode_us,
                    is_keyframe,
                    using_nvenc: self.using_nvenc,
                    data,
                })
            }
            Err(err) if matches!(self.worker, Some(EncoderBackend::NativeNvenc(_))) => {
                warn!(
                    "Native NVENC encode failed on GPU {} ({}), falling back to Vulkan Video",
                    self.gpu_index, err
                );
                self.worker = None;
                let fallback = VulkanVideoEncoderWorker::new(
                    self.gpu_index,
                    self.width,
                    self.height,
                    self.fps,
                    self.codec,
                )?;
                info!(
                    "Switched to Vulkan Video {:?} encoder on {} ({}x{}@{}fps)",
                    self.codec, fallback.adapter_name, self.width, self.height, self.fps
                );
                self.worker = Some(EncoderBackend::VulkanVideo(Box::new(fallback)));

                let t1 = Instant::now();
                let data = self.encode_via_worker(bgra, true)?;
                let encode_us = t1.elapsed().as_micros() as u32;
                let is_keyframe = detect_keyframe(&data, self.codec);
                if let Some(ref s) = self.stats {
                    s.record_frame(encode_us, data.len());
                }
                Ok(EncodedFrame {
                    frame_id,
                    codec: self.codec,
                    width: self.width,
                    height: self.height,
                    encode_us,
                    is_keyframe,
                    using_nvenc: self.using_nvenc,
                    data,
                })
            }
            Err(err) => Err(err),
        }
    }

    fn encode_via_worker(&mut self, bgra: &[u8], first_frame: bool) -> Result<Vec<u8>, EncoderError> {
        let backend = self.worker.as_mut().ok_or(EncoderError::ProcessExited)?;
        match backend {
            EncoderBackend::NativeNvenc(native) => native.encode(bgra, first_frame),
            EncoderBackend::VulkanVideo(vk) => vk.encode(bgra, first_frame),
        }
    }
}

impl Drop for NvencEncoder {
    fn drop(&mut self) {
        if let Some(ref s) = self.stats {
            s.unregister_encoder(self.using_nvenc);
        }
    }
}

/// Generates an animated BGRA test frame with a smooth color gradient,
/// a moving horizontal progress bar, and a binary frame-counter indicator bar
/// so viewers can visually verify 60 FPS smoothness and frame continuity.
pub fn generate_test_frame_bgra(width: u16, height: u16, frame_index: u64, gpu_index: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut buf = vec![0u8; w * h * 4];
    let phase = (frame_index.wrapping_mul(3) % 256) as u8;
    let bar_x = ((frame_index.wrapping_mul(8)) as usize) % w.max(1);
    let bar_w = (w / 10).max(16);
    let gpu_tint = ((gpu_index * 60) % 180) as u8;

    for y in 0..h {
        let row_off = y * w * 4;
        let y_grad = ((y * 255) / h.max(1)) as u8;

        // Top 16px: binary frame counter bar (16 bits across width).
        if y < 16 {
            for x in 0..w {
                let bit = (x * 16) / w.max(1);
                let on = ((frame_index >> bit) & 1) != 0;
                let off = row_off + x * 4;
                if on {
                    buf[off] = 0x20;     // B
                    buf[off + 1] = 0xFF; // G
                    buf[off + 2] = 0x40; // R
                    buf[off + 3] = 0xFF; // A
                } else {
                    buf[off] = 0x28;
                    buf[off + 1] = 0x18;
                    buf[off + 2] = 0x18;
                    buf[off + 3] = 0xFF;
                }
            }
            continue;
        }

        // Moving 60 FPS motion bar near bottom.
        let in_motion_bar = y >= h.saturating_sub(48) && y < h.saturating_sub(16);
        for x in 0..w {
            let off = row_off + x * 4;
            if in_motion_bar && x >= bar_x && x < (bar_x + bar_w).min(w) {
                buf[off] = 0xFF;
                buf[off + 1] = 0xFF;
                buf[off + 2] = 0xFF;
                buf[off + 3] = 0xFF;
            } else {
                let x_grad = ((x * 255) / w.max(1)) as u8;
                buf[off] = x_grad.wrapping_add(phase);     // B
                buf[off + 1] = y_grad;                     // G
                buf[off + 2] = gpu_tint.wrapping_add(phase / 2); // R
                buf[off + 3] = 0xFF;                       // A
            }
        }
    }
    buf
}

/// Scans Annex-B NAL unit header bytes in-place without heap allocation.
/// Returns `true` as soon as `predicate` matches a NAL header byte.
fn any_annexb_nal_header(data: &[u8], mut predicate: impl FnMut(u8) -> bool) -> bool {
    let mut i = 0;
    let n = data.len();
    while i + 3 < n {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                if predicate(data[i + 3]) {
                    return true;
                }
                i += 4;
                continue;
            } else if data[i + 2] == 0 && i + 4 < n && data[i + 3] == 1 {
                if predicate(data[i + 4]) {
                    return true;
                }
                i += 5;
                continue;
            }
        }
        i += 1;
    }
    false
}

/// Detects H.264 (IDR=5, SPS=7) or HEVC (IDR_W_RADL=19, IDR_N_LP=20, VPS=32, SPS=33) keyframes.
pub fn detect_keyframe(data: &[u8], codec: VideoCodec) -> bool {
    match codec {
        VideoCodec::RawBgra => true,
        VideoCodec::H264 => any_annexb_nal_header(data, |h| {
            let nal_type = h & 0x1F;
            nal_type == 5 || nal_type == 7
        }),
        VideoCodec::Hevc => any_annexb_nal_header(data, |h| {
            let nal_type = (h >> 1) & 0x3F;
            matches!(nal_type, 19 | 20 | 32 | 33)
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvenc_h264_encodes_live_frames_with_keyframe() {
        let stats = Arc::new(GlobalEncoderStats::default());
        let mut enc = NvencEncoder::new(0, 640, 360, 60, VideoCodec::H264, Some(stats.clone()))
            .expect("NvencEncoder::new");

        let mut encoded_frames = Vec::new();
        for idx in 0..5u64 {
            let bgra = generate_test_frame_bgra(640, 360, idx, 0);
            let pkt = enc.encode_frame(&bgra).expect("encode_frame H264");
            assert!(!pkt.data.is_empty(), "frame {idx} must have encoded bytes");
            encoded_frames.push(pkt);
        }

        assert!(
            encoded_frames[0].is_keyframe,
            "first H.264 frame must contain SPS/IDR keyframe"
        );
        assert!(
            enc.using_nvenc(),
            "expected hardware h264_nvenc on RTX A5000 host"
        );
        let snap = stats.snapshot();
        assert_eq!(snap.frames_encoded, 5);
        assert!(snap.bytes_encoded > 0);
    }

    #[test]
    fn raw_bgra_passthrough_works() {
        let mut enc = NvencEncoder::new(0, 128, 128, 60, VideoCodec::RawBgra, None)
            .expect("RawBgra encoder");
        let bgra = generate_test_frame_bgra(128, 128, 1, 0);
        let pkt = enc.encode_frame(&bgra).expect("passthrough");
        assert_eq!(pkt.data.len(), 128 * 128 * 4);
        assert!(pkt.is_keyframe);
    }

    #[test]
    fn vulkan_video_h264_encodes_live_frames() {
        let mut vk = match VulkanVideoEncoderWorker::new(0, 640, 360, 60, VideoCodec::H264) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("Skipping Vulkan Video encode test (no adapter): {e}");
                return;
            }
        };
        for idx in 0..3u64 {
            let bgra = generate_test_frame_bgra(640, 360, idx, 0);
            let t0 = Instant::now();
            let data = vk.encode(&bgra, idx == 0).expect("vulkan video encode");
            assert!(!data.is_empty(), "frame {idx} must be non-empty");
            if idx == 0 {
                assert!(detect_keyframe(&data, VideoCodec::H264), "first frame must be keyframe");
            }
            eprintln!("vk encode frame {idx}: {} bytes in {:?}", data.len(), t0.elapsed());
        }
    }

    #[test]
    fn nvenc_to_vulkan_video_decode_zero_frame_delay() {
        let mut enc = NvencEncoder::new(0, 640, 360, 60, VideoCodec::H264, None)
            .expect("NvencEncoder::new");

        let instance = VideoInstance::new(&VideoInstanceDescriptor::default()).unwrap();
        let adapter = match instance
            .iter_adapters()
            .unwrap()
            .find(|a| a.supports_decoding() && a.info().decode_capabilities.h264.is_some())
        {
            Some(a) => a,
            None => return,
        };
        let device = adapter.create_device(&VideoDeviceDescriptor::default()).unwrap();
        let (tx, rx) = mpsc::channel::<(u32, u32, usize)>();
        let mut dec = device
            .create_bytes_decoder_h264(
                gpu_video::parameters::DecoderParameters {
                    usage_flags: gpu_video::parameters::DecoderUsage::Streaming,
                    max_in_flight_submissions: 0,
                    ..Default::default()
                },
                move |out| {
                    let _ = tx.send((out.data.width, out.data.height, out.data.frame.len()));
                },
            )
            .expect("create_bytes_decoder_h264");

        for idx in 0..5u64 {
            let bgra = generate_test_frame_bgra(640, 360, idx, 0);
            let pkt = enc.encode_frame(&bgra).expect("encode_frame");
            let t0 = Instant::now();
            dec.process_event(gpu_video::DecoderEvent::DecodeChunk(
                gpu_video::EncodedInputChunk {
                    data: &pkt.data,
                    pts: Some(idx),
                },
            ))
            .expect("decode chunk");
            dec.process_event(gpu_video::DecoderEvent::SignalFrameEnd)
                .expect("signal frame end");
            let (w, h, len) = rx
                .recv_timeout(Duration::from_millis(200))
                .unwrap_or_else(|e| panic!("frame {idx} did not decode immediately: {e}"));
            assert_eq!((w, h), (640, 360));
            assert_eq!(len, 640 * 360 * 3 / 2);
            eprintln!("nvenc->vk decode frame {idx}: encode={}us decode={:?}", pkt.encode_us, t0.elapsed());
        }
    }

    #[test]
    fn nal_keyframe_detection_works() {
        let idr = [0u8, 0, 0, 1, 0x65, 0x88, 0x84];
        let sps = [0u8, 0, 0, 1, 0x67, 0x42, 0x00];
        let pslice = [0u8, 0, 0, 1, 0x41, 0x9A, 0x01];
        assert!(detect_keyframe(&idr, VideoCodec::H264));
        assert!(detect_keyframe(&sps, VideoCodec::H264));
        assert!(!detect_keyframe(&pslice, VideoCodec::H264));
    }
}
