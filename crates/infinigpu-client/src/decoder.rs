use gpu_video::parameters::{
    ColorRange, CorruptedStateHandling, DecoderParameters, DecoderUsage, InputBytestreamFormatH264,
    VideoDeviceDescriptor, VideoInstanceDescriptor,
};
use gpu_video::{BytesDecoderH264, DecoderEvent, EncodedInputChunk, VideoInstance};
use infinigpu_proto::{VideoCodec, VideoFramePacket};
use openh264::formats::YUVSource;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
#[cfg(target_os = "macos")]
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct DecodedFrame {
    pub width: u32,
    pub height: u32,
    /// Packed opaque `BGRA8` pixels (`[B, G, R, 0xFF]`), matching GPUI's `RenderImage` directly.
    pub bgra: Vec<u8>,
}

pub type FrameCallback = Arc<dyn Fn(DecodedFrame) + Send + Sync>;

const MAX_FRAME_WIDTH: u16 = 7680;
const MAX_FRAME_HEIGHT: u16 = 4320;
const MAX_CSC_THREADS: usize = 8;

fn is_valid_dimensions(width: u16, height: u16) -> bool {
    width > 0 && height > 0 && width <= MAX_FRAME_WIDTH && height <= MAX_FRAME_HEIGHT
}

#[inline(always)]
fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline(always)]
fn write_bgra_full(dst: &mut [u8], y: i32, rv: i32, guv: i32, bu: i32) {
    dst[0] = clamp_u8(y + bu);
    dst[1] = clamp_u8(y + guv);
    dst[2] = clamp_u8(y + rv);
    dst[3] = 0xFF;
}

#[inline(always)]
fn write_bgra_limited(dst: &mut [u8], y: i32, rv: i32, guv: i32, bu: i32) {
    let c = (y - 16) * 298;
    dst[0] = clamp_u8((c + bu) >> 8);
    dst[1] = clamp_u8((c + guv) >> 8);
    dst[2] = clamp_u8((c + rv) >> 8);
    dst[3] = 0xFF;
}

/// Converts `num_pairs` pairs of NV12 rows (i.e. `num_pairs * 2` output rows) directly into
/// packed opaque BGRA8 (`[B, G, R, 0xFF]`). Processes 2x2 blocks so chroma is loaded and
/// multiplied once per 4 pixels and `chunks_exact` eliminates bounds checks for vectorization.
fn nv12_to_bgra_pairs(
    y_rows: &[u8],
    uv_rows: &[u8],
    width: usize,
    num_pairs: usize,
    full_range: bool,
    dst_rows: &mut [u8],
) {
    let row_bytes = width * 4;
    let uv_stride = width & !1;
    let has_odd_col = (width & 1) != 0;

    if full_range {
        for p in 0..num_pairs {
            let y0 = &y_rows[(p * 2) * width..(p * 2 + 1) * width];
            let y1 = &y_rows[(p * 2 + 1) * width..(p * 2 + 2) * width];
            let uv = &uv_rows[p * width..p * width + uv_stride];
            let (d0, d1) = dst_rows[p * 2 * row_bytes..(p * 2 + 2) * row_bytes].split_at_mut(row_bytes);

            for ((((yp0, yp1), uvp), dp0), dp1) in y0
                .chunks_exact(2)
                .zip(y1.chunks_exact(2))
                .zip(uv.chunks_exact(2))
                .zip(d0.chunks_exact_mut(8))
                .zip(d1.chunks_exact_mut(8))
            {
                let u = uvp[0] as i32 - 128;
                let v = uvp[1] as i32 - 128;
                let rv = (359 * v + 128) >> 8;
                let guv = (-88 * u - 183 * v + 128) >> 8;
                let bu = (454 * u + 128) >> 8;

                write_bgra_full(&mut dp0[0..4], yp0[0] as i32, rv, guv, bu);
                write_bgra_full(&mut dp0[4..8], yp0[1] as i32, rv, guv, bu);
                write_bgra_full(&mut dp1[0..4], yp1[0] as i32, rv, guv, bu);
                write_bgra_full(&mut dp1[4..8], yp1[1] as i32, rv, guv, bu);
            }

            if has_odd_col && uv_stride >= 2 {
                let u = uv[uv_stride - 2] as i32 - 128;
                let v = uv[uv_stride - 1] as i32 - 128;
                let rv = (359 * v + 128) >> 8;
                let guv = (-88 * u - 183 * v + 128) >> 8;
                let bu = (454 * u + 128) >> 8;
                let off = (width - 1) * 4;
                write_bgra_full(&mut d0[off..off + 4], y0[width - 1] as i32, rv, guv, bu);
                write_bgra_full(&mut d1[off..off + 4], y1[width - 1] as i32, rv, guv, bu);
            }
        }
    } else {
        for p in 0..num_pairs {
            let y0 = &y_rows[(p * 2) * width..(p * 2 + 1) * width];
            let y1 = &y_rows[(p * 2 + 1) * width..(p * 2 + 2) * width];
            let uv = &uv_rows[p * width..p * width + uv_stride];
            let (d0, d1) = dst_rows[p * 2 * row_bytes..(p * 2 + 2) * row_bytes].split_at_mut(row_bytes);

            for ((((yp0, yp1), uvp), dp0), dp1) in y0
                .chunks_exact(2)
                .zip(y1.chunks_exact(2))
                .zip(uv.chunks_exact(2))
                .zip(d0.chunks_exact_mut(8))
                .zip(d1.chunks_exact_mut(8))
            {
                let u = uvp[0] as i32 - 128;
                let v = uvp[1] as i32 - 128;
                let rv = 409 * v + 128;
                let guv = -100 * u - 208 * v + 128;
                let bu = 516 * u + 128;

                write_bgra_limited(&mut dp0[0..4], yp0[0] as i32, rv, guv, bu);
                write_bgra_limited(&mut dp0[4..8], yp0[1] as i32, rv, guv, bu);
                write_bgra_limited(&mut dp1[0..4], yp1[0] as i32, rv, guv, bu);
                write_bgra_limited(&mut dp1[4..8], yp1[1] as i32, rv, guv, bu);
            }

            if has_odd_col && uv_stride >= 2 {
                let u = uv[uv_stride - 2] as i32 - 128;
                let v = uv[uv_stride - 1] as i32 - 128;
                let rv = 409 * v + 128;
                let guv = -100 * u - 208 * v + 128;
                let bu = 516 * u + 128;
                let off = (width - 1) * 4;
                write_bgra_limited(&mut d0[off..off + 4], y0[width - 1] as i32, rv, guv, bu);
                write_bgra_limited(&mut d1[off..off + 4], y1[width - 1] as i32, rv, guv, bu);
            }
        }
    }
}

struct PoolState {
    generation: u64,
    y_ptr: usize,
    uv_ptr: usize,
    dst_ptr: usize,
    width: usize,
    total_pairs: usize,
    n_chunks: usize,
    full_range: bool,
    remaining: usize,
}

struct PoolShared {
    state: Mutex<PoolState>,
    work_cvar: Condvar,
    done_cvar: Condvar,
}

/// Persistent worker pool for NV12 -> BGRA conversion, avoiding per-frame OS thread
/// spawn/join overhead (`std::thread::scope`) at 60-120+ FPS.
struct ColorConvertPool {
    dispatch_lock: Mutex<()>,
    n_workers: usize,
    shared: Arc<PoolShared>,
}

/// # Safety
/// The caller must keep `y_ptr`, `uv_ptr`, and `dst_ptr` valid for the entire chunk and
/// ensure no two chunks overlap in `dst_ptr` (guaranteed by distinct `chunk_idx` in `0..n_chunks`).
unsafe fn process_nv12_chunk(
    y_ptr: usize,
    uv_ptr: usize,
    dst_ptr: usize,
    width: usize,
    total_pairs: usize,
    n_chunks: usize,
    chunk_idx: usize,
    full_range: bool,
) {
    let pairs_per_chunk = total_pairs.div_ceil(n_chunks);
    let start_pair = (chunk_idx * pairs_per_chunk).min(total_pairs);
    let end_pair = ((chunk_idx + 1) * pairs_per_chunk).min(total_pairs);
    let num_pairs = end_pair - start_pair;
    if num_pairs == 0 {
        return;
    }
    let y_off = start_pair * 2 * width;
    let uv_off = start_pair * width;
    let dst_off = start_pair * 2 * width * 4;
    let y_slice = unsafe { std::slice::from_raw_parts((y_ptr as *const u8).add(y_off), num_pairs * 2 * width) };
    let uv_slice = unsafe { std::slice::from_raw_parts((uv_ptr as *const u8).add(uv_off), num_pairs * width) };
    let dst_slice = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(dst_off), num_pairs * 2 * width * 4) };
    nv12_to_bgra_pairs(y_slice, uv_slice, width, num_pairs, full_range, dst_slice);
}

impl ColorConvertPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<ColorConvertPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let total_threads = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, MAX_CSC_THREADS))
                .unwrap_or(1);
            let n_workers = total_threads.saturating_sub(1);
            let shared = Arc::new(PoolShared {
                state: Mutex::new(PoolState {
                    generation: 0,
                    y_ptr: 0,
                    uv_ptr: 0,
                    dst_ptr: 0,
                    width: 0,
                    total_pairs: 0,
                    n_chunks: 1,
                    full_range: false,
                    remaining: 0,
                }),
                work_cvar: Condvar::new(),
                done_cvar: Condvar::new(),
            });

            let mut spawned = 0usize;
            for _ in 0..n_workers {
                let worker_idx = spawned;
                let s = Arc::clone(&shared);
                if std::thread::Builder::new()
                    .name(format!("infinigpu-csc-{worker_idx}"))
                    .spawn(move || {
                        let mut last_gen = 0u64;
                        loop {
                            let (y_ptr, uv_ptr, dst_ptr, width, total_pairs, n_chunks, full_range) = {
                                let mut guard = s.state.lock().unwrap_or_else(|p| p.into_inner());
                                while guard.generation == last_gen {
                                    guard = s.work_cvar.wait(guard).unwrap_or_else(|p| p.into_inner());
                                }
                                last_gen = guard.generation;
                                (
                                    guard.y_ptr,
                                    guard.uv_ptr,
                                    guard.dst_ptr,
                                    guard.width,
                                    guard.total_pairs,
                                    guard.n_chunks,
                                    guard.full_range,
                                )
                            };
                            unsafe {
                                process_nv12_chunk(
                                    y_ptr,
                                    uv_ptr,
                                    dst_ptr,
                                    width,
                                    total_pairs,
                                    n_chunks,
                                    worker_idx,
                                    full_range,
                                );
                            }
                            let mut guard = s.state.lock().unwrap_or_else(|p| p.into_inner());
                            guard.remaining -= 1;
                            if guard.remaining == 0 {
                                s.done_cvar.notify_one();
                            }
                        }
                    })
                    .is_ok()
                {
                    spawned += 1;
                }
            }

            Self {
                dispatch_lock: Mutex::new(()),
                n_workers: spawned,
                shared,
            }
        })
    }

    fn dispatch(
        &self,
        y_plane: &[u8],
        uv_plane: &[u8],
        dst: &mut [u8],
        width: usize,
        total_pairs: usize,
        full_range: bool,
    ) {
        if self.n_workers == 0 {
            nv12_to_bgra_pairs(y_plane, uv_plane, width, total_pairs, full_range, dst);
            return;
        }
        let _serial = self.dispatch_lock.lock().unwrap_or_else(|p| p.into_inner());
        let n_workers = self.n_workers;
        let n_chunks = n_workers + 1;
        let y_ptr = y_plane.as_ptr() as usize;
        let uv_ptr = uv_plane.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;
        {
            let mut guard = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
            guard.generation = guard.generation.wrapping_add(1);
            guard.y_ptr = y_ptr;
            guard.uv_ptr = uv_ptr;
            guard.dst_ptr = dst_ptr;
            guard.width = width;
            guard.total_pairs = total_pairs;
            guard.n_chunks = n_chunks;
            guard.full_range = full_range;
            guard.remaining = n_workers;
            self.shared.work_cvar.notify_all();
        }
        // Calling thread executes the final chunk while workers run in parallel.
        unsafe {
            process_nv12_chunk(
                y_ptr,
                uv_ptr,
                dst_ptr,
                width,
                total_pairs,
                n_chunks,
                n_workers,
                full_range,
            );
        }
        let mut guard = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
        while guard.remaining > 0 {
            guard = self.shared.done_cvar.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
    }
}

/// Fast parallel integer BT.601 NV12 -> opaque `BGRA8` conversion directly into GPUI's byte layout.
pub fn nv12_to_bgra(nv12: &[u8], width: u32, height: u32, full_range: bool) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let y_len = w * h;
    let total_pairs = h / 2;
    let uv_len = w * total_pairs;
    if w == 0 || total_pairs == 0 || nv12.len() < y_len + uv_len {
        return Vec::new();
    }
    let y_plane = &nv12[..y_len];
    let uv_plane = &nv12[y_len..y_len + uv_len];
    let mut bgra = vec![0u8; y_len * 4];

    if y_len < 640 * 480 || total_pairs < 32 {
        nv12_to_bgra_pairs(y_plane, uv_plane, w, total_pairs, full_range, &mut bgra);
    } else {
        ColorConvertPool::global().dispatch(y_plane, uv_plane, &mut bgra, w, total_pairs, full_range);
    }
    bgra
}

/// Native multi-vendor hardware H.264 decoder powered by `gpu-video`
/// (Vulkan Video on Linux/Windows for NVIDIA, AMD, Intel; VideoToolbox on macOS).
/// Zero subprocesses, zero OS pipes, synchronous `max_in_flight_submissions = 0`.
struct NativeHwDecoder {
    decoder: BytesDecoderH264,
    rx: Option<mpsc::Receiver<DecodedFrame>>,
    adapter_name: String,
    delivered_any: Arc<AtomicBool>,
    consecutive_errs: u32,
}

impl NativeHwDecoder {
    fn new(on_frame: Option<FrameCallback>) -> Result<Self, String> {
        let instance = VideoInstance::new(&VideoInstanceDescriptor {
            enable_validations: false,
            enable_api_dump: false,
        })
        .map_err(|e| format!("video instance init failed: {e}"))?;

        let pref_env = std::env::var("INFINIGPU_CLIENT_GPU")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());

        let mut adapters: Vec<_> = instance
            .iter_adapters()
            .map_err(|e| format!("video adapter enumeration failed: {e}"))?
            .filter(|a| a.supports_decoding() && a.info().decode_capabilities.h264.is_some())
            .collect();

        if adapters.is_empty() {
            return Err("no GPU adapter supports native H.264 decoding".into());
        }

        for (idx, a) in adapters.iter().enumerate() {
            let info = a.info();
            log::info!(
                "H.264 decode adapter [{idx}]: {} ({}, {:?}, vendor={})",
                info.name,
                info.driver_name,
                info.device_type,
                info.vendor
            );
        }

        let selected_idx = if let Some(ref pref) = pref_env {
            if let Ok(idx) = pref.parse::<usize>() {
                if idx < adapters.len() {
                    idx
                } else {
                    log::warn!(
                        "INFINIGPU_CLIENT_GPU={idx} out of range (0..{}); defaulting to auto-select",
                        adapters.len()
                    );
                    0
                }
            } else {
                let needle = pref.to_ascii_lowercase();
                adapters
                    .iter()
                    .position(|a| {
                        let info = a.info();
                        info.name.to_ascii_lowercase().contains(&needle)
                            || info.driver_name.to_ascii_lowercase().contains(&needle)
                            || info.vendor.to_ascii_lowercase().contains(&needle)
                    })
                    .unwrap_or_else(|| {
                        log::warn!(
                            "INFINIGPU_CLIENT_GPU='{pref}' matched no H.264 adapter; defaulting to auto-select"
                        );
                        0
                    })
            }
        } else {
            // Prefer discrete/integrated hardware GPUs over virtual/CPU adapters while keeping
            // enumeration order deterministic across identical GPUs.
            adapters
                .iter()
                .position(|a| {
                    matches!(
                        format!("{:?}", a.info().device_type).as_str(),
                        "DiscreteGpu" | "IntegratedGpu"
                    )
                })
                .unwrap_or(0)
        };
        if adapters.len() > 1 && pref_env.is_none() {
            log::info!(
                "Multiple H.264 decode adapters detected; selected [{selected_idx}]. Set INFINIGPU_CLIENT_GPU=<index|name> to match your display GPU."
            );
        }
        let adapter = adapters.swap_remove(selected_idx);
        let info = adapter.info().clone();
        let adapter_name = format!("{} ({})", info.name, info.driver_name);

        let device = adapter
            .create_device(&VideoDeviceDescriptor::default())
            .map_err(|e| format!("video device init failed on {adapter_name}: {e}"))?;

        let params = DecoderParameters {
            corrupted_state_handling: CorruptedStateHandling::Strict,
            bytestream_format: InputBytestreamFormatH264::AnnexB,
            usage_flags: DecoderUsage::Streaming,
            // 0 = wait synchronously for each submitted frame (lowest possible latency).
            max_in_flight_submissions: 0,
        };

        let (tx, rx) = if on_frame.is_none() {
            let (tx, rx) = mpsc::channel();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };

        let delivered_any = Arc::new(AtomicBool::new(false));
        let delivered_cb = Arc::clone(&delivered_any);

        let decoder = device
            .create_bytes_decoder_h264(params, move |out| {
                let full_range = out.metadata.color_range == ColorRange::Full;
                let bgra = nv12_to_bgra(&out.data.frame, out.data.width, out.data.height, full_range);
                if bgra.is_empty() {
                    return;
                }
                delivered_cb.store(true, Ordering::Relaxed);
                let frame = DecodedFrame {
                    width: out.data.width,
                    height: out.data.height,
                    bgra,
                };
                if let Some(cb) = &on_frame {
                    cb(frame);
                } else if let Some(tx) = &tx {
                    let _ = tx.send(frame);
                }
            })
            .map_err(|e| format!("H.264 hardware decoder creation failed on {adapter_name}: {e}"))?;

        Ok(Self {
            decoder,
            rx,
            adapter_name,
            delivered_any,
            consecutive_errs: 0,
        })
    }

    fn decode(&mut self, data: &[u8], pts: u64) -> Result<Option<DecodedFrame>, String> {
        self.decoder
            .process_event(DecoderEvent::DecodeChunk(EncodedInputChunk {
                data,
                pts: Some(pts),
            }))
            .map_err(|e| format!("{e}"))?;
        // Flush the Annex-B parser immediately so we don't wait for the next frame's start code.
        self.decoder
            .process_event(DecoderEvent::SignalFrameEnd)
            .map_err(|e| format!("{e}"))?;

        self.consecutive_errs = 0;

        if let Some(rx) = &self.rx {
            let mut latest = None;
            while let Ok(f) = rx.try_recv() {
                latest = Some(f);
            }
            // On Vulkan, max_in_flight_submissions=0 waits synchronously for the callback before
            // SignalFrameEnd returns, so an empty channel means no picture was emitted (e.g. SPS/PPS).
            #[cfg(target_os = "macos")]
            if latest.is_none() {
                if let Ok(f) = rx.recv_timeout(Duration::from_millis(2)) {
                    latest = Some(f);
                }
            }
            Ok(latest)
        } else {
            Ok(None)
        }
    }
}

/// Fast integer BT.601 YUV420 -> opaque `BGRA8` conversion directly into GPUI's byte layout.
fn yuv420_to_bgra(yuv: &impl YUVSource) -> (u32, u32, Vec<u8>) {
    let (w, h) = yuv.dimensions();
    let (y_stride, u_stride, v_stride) = yuv.strides();
    let y_plane = yuv.y();
    let u_plane = yuv.u();
    let v_plane = yuv.v();

    let mut bgra = vec![0u8; w * h * 4];
    let row_bytes = w * 4;
    let pairs = h / 2;
    let uv_w = w / 2;

    for p in 0..pairs {
        let y0 = &y_plane[(p * 2) * y_stride..(p * 2) * y_stride + w];
        let y1 = &y_plane[(p * 2 + 1) * y_stride..(p * 2 + 1) * y_stride + w];
        let u_row = &u_plane[p * u_stride..p * u_stride + uv_w];
        let v_row = &v_plane[p * v_stride..p * v_stride + uv_w];
        let (d0, d1) = bgra[p * 2 * row_bytes..(p * 2 + 2) * row_bytes].split_at_mut(row_bytes);

        for (((((yp0, yp1), &ub), &vb), dp0), dp1) in y0
            .chunks_exact(2)
            .zip(y1.chunks_exact(2))
            .zip(u_row.iter())
            .zip(v_row.iter())
            .zip(d0.chunks_exact_mut(8))
            .zip(d1.chunks_exact_mut(8))
        {
            let u = ub as i32 - 128;
            let v = vb as i32 - 128;
            let rv = 409 * v + 128;
            let guv = -100 * u - 208 * v + 128;
            let bu = 516 * u + 128;

            write_bgra_limited(&mut dp0[0..4], yp0[0] as i32, rv, guv, bu);
            write_bgra_limited(&mut dp0[4..8], yp0[1] as i32, rv, guv, bu);
            write_bgra_limited(&mut dp1[0..4], yp1[0] as i32, rv, guv, bu);
            write_bgra_limited(&mut dp1[4..8], yp1[1] as i32, rv, guv, bu);
        }
    }
    (w as u32, h as u32, bgra)
}

/// Splits an Annex-B byte stream into individual NAL units, properly handling both
/// 4-byte (`00 00 00 01`) and 3-byte (`00 00 01`) start codes so a 4-byte start code
/// never leaks a trailing `0x00` byte onto the previous SPS/PPS NAL unit.
fn split_annex_b_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts: Vec<usize> = Vec::with_capacity(8);
    let mut i = 0;
    while i + 2 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                starts.push(i);
                i += 3;
                continue;
            } else if i + 3 < data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                starts.push(i);
                i += 4;
                continue;
            }
        }
        i += 1;
    }
    let mut out = Vec::with_capacity(starts.len());
    for idx in 0..starts.len() {
        let s = starts[idx];
        let e = if idx + 1 < starts.len() {
            starts[idx + 1]
        } else {
            data.len()
        };
        if e > s {
            out.push(&data[s..e]);
        }
    }
    out
}

pub struct FrameDecoder {
    hw_h264: Option<NativeHwDecoder>,
    hw_h264_unavailable: bool,
    openh264: Option<openh264::decoder::Decoder>,
    openh264_dims: (u16, u16),
    openh264_consecutive_errs: u32,
    openh264_unavailable: bool,
    hevc_warned: bool,
    on_frame: Option<FrameCallback>,
}

impl FrameDecoder {
    pub fn new() -> Self {
        Self {
            hw_h264: None,
            hw_h264_unavailable: false,
            openh264: None,
            openh264_dims: (0, 0),
            openh264_consecutive_errs: 0,
            openh264_unavailable: false,
            hevc_warned: false,
            on_frame: None,
        }
    }

    /// Registers a zero-latency push callback invoked immediately when a frame is decoded.
    pub fn set_frame_callback(&mut self, cb: FrameCallback) {
        self.on_frame = Some(cb);
        // Reset any existing hardware decoder so the next frame initializes with the callback wired.
        self.hw_h264 = None;
    }

    fn emit_frame(&self, frame: DecodedFrame) -> Option<DecodedFrame> {
        if let Some(cb) = &self.on_frame {
            cb(frame);
            None
        } else {
            Some(frame)
        }
    }

    pub fn decode(&mut self, pkt: &VideoFramePacket) -> Option<DecodedFrame> {
        if !is_valid_dimensions(pkt.width, pkt.height) {
            log::warn!(
                "rejecting video frame with invalid dimensions {}x{}",
                pkt.width,
                pkt.height
            );
            return None;
        }
        match pkt.codec {
            VideoCodec::RawBgra => {
                let expected = (pkt.width as usize) * (pkt.height as usize) * 4;
                if pkt.data.len() != expected || expected == 0 {
                    return None;
                }
                let mut bgra = pkt.data.clone();
                for px in bgra.chunks_exact_mut(4) {
                    px[3] = 0xFF;
                }
                let frame = DecodedFrame {
                    width: pkt.width as u32,
                    height: pkt.height as u32,
                    bgra,
                };
                self.emit_frame(frame)
            }
            VideoCodec::H264 => {
                if let Some(res) = self.decode_via_hw_h264(pkt) {
                    return res;
                }
                self.decode_via_openh264(pkt)
            }
            VideoCodec::Hevc => {
                if !self.hevc_warned {
                    log::warn!(
                        "HEVC stream received, but native in-process HEVC decoding is not yet supported by gpu-video 0.5; request H.264 instead"
                    );
                    self.hevc_warned = true;
                }
                None
            }
        }
    }

    /// Returns `Some(result)` if the hardware decoder handled the packet (even if no frame was
    /// emitted yet, e.g. waiting for IDR or delivered via callback). Returns `None` if hardware
    /// decoding is unavailable and the caller should fall back to OpenH264.
    fn decode_via_hw_h264(&mut self, pkt: &VideoFramePacket) -> Option<Option<DecodedFrame>> {
        if self.hw_h264_unavailable {
            return None;
        }
        if self.hw_h264.is_none() {
            match NativeHwDecoder::new(self.on_frame.clone()) {
                Ok(dec) => {
                    log::info!(
                        "Initialized native hardware H.264 decoder on {} ({}x{}, zero-latency)",
                        dec.adapter_name,
                        pkt.width,
                        pkt.height
                    );
                    self.hw_h264 = Some(dec);
                }
                Err(e) => {
                    log::warn!(
                        "Native hardware H.264 decoder unavailable ({e}); falling back to OpenH264"
                    );
                    self.hw_h264_unavailable = true;
                    return None;
                }
            }
        }

        let dec = self.hw_h264.as_mut()?;
        match dec.decode(&pkt.data, pkt.timestamp_us) {
            Ok(frame) => Some(frame),
            Err(e) => {
                dec.consecutive_errs += 1;
                if !dec.delivered_any.load(Ordering::Relaxed) && dec.consecutive_errs >= 10 {
                    log::warn!(
                        "Native hardware H.264 decoder failed {} consecutive frames on {} ({e}); falling back to OpenH264",
                        dec.consecutive_errs,
                        dec.adapter_name
                    );
                    self.hw_h264 = None;
                    self.hw_h264_unavailable = true;
                    return None;
                }
                if dec.consecutive_errs == 1 || dec.consecutive_errs % 60 == 0 {
                    log::debug!("Native hardware H.264 decode error (waiting for IDR): {e}");
                }
                Some(None)
            }
        }
    }

    fn decode_via_openh264(&mut self, pkt: &VideoFramePacket) -> Option<DecodedFrame> {
        if self.openh264_unavailable {
            return None;
        }
        if self.openh264_dims != (pkt.width, pkt.height) {
            self.openh264 = None;
            self.openh264_dims = (pkt.width, pkt.height);
            self.openh264_consecutive_errs = 0;
        }
        if self.openh264.is_none() {
            let cfg = openh264::decoder::DecoderConfig::new()
                .flush_after_decode(openh264::decoder::Flush::NoFlush);
            match openh264::decoder::Decoder::with_api_config(
                openh264::OpenH264API::from_source(),
                cfg,
            ) {
                Ok(dec) => {
                    log::info!(
                        "Initialized in-process OpenH264 software decoder ({}x{})",
                        pkt.width,
                        pkt.height
                    );
                    self.openh264 = Some(dec);
                }
                Err(e) => {
                    log::warn!("OpenH264 init failed ({e}); no H.264 decoder available");
                    self.openh264_unavailable = true;
                    return None;
                }
            }
        }
        if let Some(dec) = self.openh264.as_mut() {
            let mut decoded_frame: Option<DecodedFrame> = None;
            let mut had_err = false;
            for nal in split_annex_b_nals(&pkt.data) {
                match dec.decode(nal) {
                    Ok(Some(yuv)) => {
                        let (w, h, bgra) = yuv420_to_bgra(&yuv);
                        decoded_frame = Some(DecodedFrame {
                            width: w,
                            height: h,
                            bgra,
                        });
                        self.openh264_consecutive_errs = 0;
                    }
                    Ok(None) => {}
                    Err(e) => {
                        had_err = true;
                        log::debug!("OpenH264 NAL decode warning: {e}");
                    }
                }
            }
            if let Some(frame) = decoded_frame {
                return self.emit_frame(frame);
            }
            if had_err {
                self.openh264_consecutive_errs += 1;
                if self.openh264_consecutive_errs >= 15 {
                    log::warn!(
                        "OpenH264 failed {} consecutive frames at {}x{}; disabling software decoder",
                        self.openh264_consecutive_errs,
                        pkt.width,
                        pkt.height
                    );
                    self.openh264 = None;
                    self.openh264_unavailable = true;
                }
            }
        }
        None
    }
}

impl Default for FrameDecoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn converts_nv12_to_bgra_correctly() {
        // 2x2 limited-range BT.601: Y=235, U=128, V=128 -> pure white [255, 255, 255, 255]
        let nv12 = vec![235, 235, 235, 235, 128, 128];
        let bgra = nv12_to_bgra(&nv12, 2, 2, false);
        assert_eq!(bgra, vec![0xFF; 16]);

        // 2x2 limited-range BT.601: Y=16, U=128, V=128 -> pure opaque black [0, 0, 0, 255]
        let nv12_black = vec![16, 16, 16, 16, 128, 128];
        let bgra_black = nv12_to_bgra(&nv12_black, 2, 2, false);
        assert_eq!(
            bgra_black,
            vec![0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF]
        );

        // 2x2 full-range BT.601: Y=255, U=128, V=128 -> pure white
        let nv12_full = vec![255, 255, 255, 255, 128, 128];
        assert_eq!(nv12_to_bgra(&nv12_full, 2, 2, true), vec![0xFF; 16]);
    }

    #[test]
    fn converts_nv12_to_bgra_parallel_pool() {
        let w = 640u32;
        let h = 480u32;
        let y_len = (w * h) as usize;
        let uv_len = y_len / 2;
        let mut nv12 = vec![0u8; y_len + uv_len];
        nv12[..y_len].fill(235);
        nv12[y_len..].fill(128);
        let bgra = nv12_to_bgra(&nv12, w, h, false);
        assert_eq!(bgra.len(), y_len * 4);
        assert!(bgra.iter().all(|&b| b == 0xFF));
    }

    #[test]
    fn raw_bgra_invokes_frame_callback_immediately() {
        let mut decoder = FrameDecoder::new();
        let captured = Arc::new(Mutex::new(None::<DecodedFrame>));
        let cap_clone = Arc::clone(&captured);
        decoder.set_frame_callback(Arc::new(move |frame| {
            *cap_clone.lock().unwrap() = Some(frame);
        }));

        let pkt = VideoFramePacket {
            frame_id: 1,
            timestamp_us: 0,
            encode_us: 0,
            width: 2,
            height: 1,
            codec: VideoCodec::RawBgra,
            is_keyframe: true,
            data: vec![0x11, 0x22, 0x33, 0x00, 0xAA, 0xBB, 0xCC, 0xFF],
        };
        assert!(decoder.decode(&pkt).is_none());
        let frame = captured.lock().unwrap().clone().expect("callback fired");
        assert_eq!(frame.width, 2);
        assert_eq!(frame.height, 1);
        assert_eq!(frame.bgra, vec![0x11, 0x22, 0x33, 0xFF, 0xAA, 0xBB, 0xCC, 0xFF]);
    }

    #[test]
    fn rejects_zero_and_oversized_dimensions() {
        let mut decoder = FrameDecoder::new();
        for (w, h) in [(0, 0), (0, 720), (1280, 0), (7681, 4320), (7680, 4321)] {
            let pkt = VideoFramePacket {
                frame_id: 1,
                timestamp_us: 0,
                encode_us: 0,
                width: w,
                height: h,
                codec: VideoCodec::H264,
                is_keyframe: true,
                data: vec![0, 0, 0, 1],
            };
            assert!(decoder.decode(&pkt).is_none());
        }
    }
}
