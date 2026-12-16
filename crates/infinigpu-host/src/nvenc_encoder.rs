use infinigpu_proto::VideoCodec;
use log::{info, warn};
use serde::Serialize;
use std::io::{Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EncoderError {
    #[error("failed to spawn ffmpeg encoder: {0}")]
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

struct FfmpegWorker {
    child: Child,
    stdin: ChildStdin,
    rx: Option<Receiver<Vec<u8>>>,
    reader_thread: Option<JoinHandle<()>>,
}

impl FfmpegWorker {
    fn spawn(
        gpu_index: u32,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
        use_nvenc: bool,
    ) -> Result<Self, EncoderError> {
        let size_arg = format!("{}x{}", width, height);
        let fps_val = fps.max(1);
        let fps_arg = fps_val.to_string();
        let gop_arg = (fps_val.saturating_mul(4)).to_string();
        let gpu_arg = gpu_index.to_string();
        let pixels = (width as u64) * (height as u64);
        let (maxrate_arg, bufsize_arg) = if pixels <= 1280 * 800 {
            ("8M", "2M")
        } else if pixels <= 1920 * 1200 {
            ("14M", "3500k")
        } else {
            ("22M", "5500k")
        };

        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "4",
            "-filter_threads",
            "4",
            "-probesize",
            "32",
            "-analyzeduration",
            "0",
            "-avioflags",
            "direct",
            "-fflags",
            "+nobuffer",
            "-flags",
            "low_delay",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgra",
            "-s",
            &size_arg,
            "-r",
            &fps_arg,
            "-i",
            "pipe:0",
        ]);

        match (codec, use_nvenc) {
            (VideoCodec::H264, true) => {
                cmd.args([
                    "-c:v",
                    "h264_nvenc",
                    "-pix_fmt",
                    "nv12",
                    "-profile:v",
                    "baseline",
                    "-gpu",
                    &gpu_arg,
                    "-preset",
                    "p1",
                    "-tune",
                    "ull",
                    "-zerolatency",
                    "1",
                    "-delay",
                    "0",
                    "-rc-lookahead",
                    "0",
                    "-no-scenecut",
                    "1",
                    "-spatial-aq",
                    "0",
                    "-temporal-aq",
                    "0",
                    "-surfaces",
                    "1",
                    "-rc",
                    "vbr",
                    "-cq",
                    "23",
                    "-b:v",
                    "0",
                    "-maxrate",
                    maxrate_arg,
                    "-bufsize",
                    bufsize_arg,
                    "-g",
                    &gop_arg,
                    "-bf",
                    "0",
                    "-flush_packets",
                    "1",
                    "-avioflags",
                    "direct",
                    "-f",
                    "h264",
                    "pipe:1",
                ]);
            }
            (VideoCodec::H264, false) => {
                cmd.args([
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-profile:v",
                    "baseline",
                    "-preset",
                    "ultrafast",
                    "-tune",
                    "zerolatency",
                    "-b:v",
                    "8M",
                    "-g",
                    &fps_arg,
                    "-bf",
                    "0",
                    "-flush_packets",
                    "1",
                    "-avioflags",
                    "direct",
                    "-f",
                    "h264",
                    "pipe:1",
                ]);
            }
            (VideoCodec::Hevc, true) => {
                cmd.args([
                    "-c:v",
                    "hevc_nvenc",
                    "-gpu",
                    &gpu_arg,
                    "-preset",
                    "p1",
                    "-tune",
                    "ull",
                    "-zerolatency",
                    "1",
                    "-delay",
                    "0",
                    "-rc-lookahead",
                    "0",
                    "-no-scenecut",
                    "1",
                    "-spatial-aq",
                    "0",
                    "-temporal-aq",
                    "0",
                    "-surfaces",
                    "1",
                    "-rc",
                    "vbr",
                    "-cq",
                    "23",
                    "-b:v",
                    "0",
                    "-maxrate",
                    maxrate_arg,
                    "-bufsize",
                    bufsize_arg,
                    "-g",
                    &gop_arg,
                    "-bf",
                    "0",
                    "-flush_packets",
                    "1",
                    "-f",
                    "hevc",
                    "pipe:1",
                ]);
            }
            (VideoCodec::Hevc, false) => {
                cmd.args([
                    "-c:v",
                    "libx265",
                    "-preset",
                    "ultrafast",
                    "-tune",
                    "zerolatency",
                    "-b:v",
                    "8M",
                    "-g",
                    &fps_arg,
                    "-bf",
                    "0",
                    "-flush_packets",
                    "1",
                    "-f",
                    "hevc",
                    "pipe:1",
                ]);
            }
            (VideoCodec::RawBgra, _) => {
                return Err(EncoderError::Spawn("RawBgra does not use ffmpeg".into()));
            }
        }

        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| EncoderError::Spawn(e.to_string()))?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| EncoderError::Spawn("missing ffmpeg stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| EncoderError::Spawn("missing ffmpeg stdout".into()))?;

        // Raise Linux pipe capacity to 1 MiB so 1080p/4K IDR keyframes (>64 KiB)
        // are written and read atomically instead of splitting mid-NAL across chunks.
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            let _ = unsafe { libc::fcntl(stdout.as_raw_fd(), libc::F_SETPIPE_SZ, 1024 * 1024) };
        }
        let mut stdout = stdout;

        // Prime FFmpeg's 1-frame rawvideo/NVENC pipeline so the very first `encode_frame`
        // call receives its encoded IDR keyframe immediately without blocking.
        if use_nvenc {
            let prime = vec![0u8; (width as usize) * (height as usize) * 4];
            let _ = stdin.write_all(&prime);
            let _ = stdin.flush();
        }

        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(16);
        let reader_thread = thread::spawn(move || {
            let mut buf = vec![0u8; 1024 * 1024];
            loop {
                match stdout.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if tx.send(buf[..n].to_vec()).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            child,
            stdin,
            rx: Some(rx),
            reader_thread: Some(reader_thread),
        })
    }

    fn shutdown(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        // Drop receiver first so a reader_thread blocked on bounded sync_channel::send exits cleanly.
        self.rx.take();
        if let Some(handle) = self.reader_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for FfmpegWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Fast integer BT.601 BGRA8 -> NV12 conversion directly into `dst` (Y plane then interleaved UV).
/// Processes 2x2 pixel blocks in one pass so chroma subsampling and luma writes share cache lines.
fn bgra_to_nv12(bgra: &[u8], width: usize, height: usize, dst: &mut [u8]) {
    let y_plane_len = width * height;
    let (y_plane, uv_plane) = dst.split_at_mut(y_plane_len);
    let row_bytes = width * 4;

    for y in (0..height).step_by(2) {
        let src0 = &bgra[y * row_bytes..(y + 1) * row_bytes];
        let src1 = &bgra[(y + 1) * row_bytes..(y + 2) * row_bytes];
        let (y_row0, y_row1) = y_plane[y * width..(y + 2) * width].split_at_mut(width);
        let uv_row = &mut uv_plane[(y >> 1) * width..((y >> 1) + 1) * width];

        for x in (0..width).step_by(2) {
            let p00 = x * 4;
            let p01 = p00 + 4;

            let b00 = src0[p00] as i32;
            let g00 = src0[p00 + 1] as i32;
            let r00 = src0[p00 + 2] as i32;

            let b01 = src0[p01] as i32;
            let g01 = src0[p01 + 1] as i32;
            let r01 = src0[p01 + 2] as i32;

            let b10 = src1[p00] as i32;
            let g10 = src1[p00 + 1] as i32;
            let r10 = src1[p00 + 2] as i32;

            let b11 = src1[p01] as i32;
            let g11 = src1[p01 + 1] as i32;
            let r11 = src1[p01 + 2] as i32;

            y_row0[x] = (((66 * r00 + 129 * g00 + 25 * b00 + 128) >> 8) + 16) as u8;
            y_row0[x + 1] = (((66 * r01 + 129 * g01 + 25 * b01 + 128) >> 8) + 16) as u8;
            y_row1[x] = (((66 * r10 + 129 * g10 + 25 * b10 + 128) >> 8) + 16) as u8;
            y_row1[x + 1] = (((66 * r11 + 129 * g11 + 25 * b11 + 128) >> 8) + 16) as u8;

            let r_avg = (r00 + r01 + r10 + r11 + 2) >> 2;
            let g_avg = (g00 + g01 + g10 + g11 + 2) >> 2;
            let b_avg = (b00 + b01 + b10 + b11 + 2) >> 2;

            uv_row[x] = (((-38 * r_avg - 74 * g_avg + 112 * b_avg + 128) >> 8) + 128) as u8;
            uv_row[x + 1] = (((112 * r_avg - 94 * g_avg - 18 * b_avg + 128) >> 8) + 128) as u8;
        }
    }
}

/// Pure-Rust in-process NVIDIA NVENC hardware encoder (`libnvidia-encode.so.1` + CUDA via `dlopen`).
/// Eliminates the FFmpeg subprocess, OS pipes, and 32 KiB AVIO chunk splitting completely.
struct NativeNvencWorker {
    encoder: rusty_nvenc::Encoder,
    nv12_buf: Vec<u8>,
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
        let nv12_buf = vec![0u8; (w as usize) * (h as usize) * 3 / 2];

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
            &mut self.nv12_buf,
        );
        let mut frame = rusty_nvenc::Frame::from_nv12(
            &self.nv12_buf,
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

/// Active hardware or software encoder backend.
/// Designed so AMD (AMF/VA-API) and Intel (QuickSync/VA-API) native Rust backends
/// can be added as additional variants alongside `NativeNvenc`.
enum EncoderBackend {
    NativeNvenc(Box<NativeNvencWorker>),
    Ffmpeg(FfmpegWorker),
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
                            "Native NVENC init failed on GPU {} ({}), falling back to FFmpeg",
                            gpu_index, native_err
                        );
                        match FfmpegWorker::spawn(gpu_index, w, h, fps, codec, true) {
                            Ok(wkr) => {
                                info!(
                                    "Spawned FFmpeg NVENC {:?} worker on GPU {} ({}x{}@{}fps)",
                                    codec, gpu_index, w, h, fps
                                );
                                (Some(EncoderBackend::Ffmpeg(wkr)), true)
                            }
                            Err(e) => {
                                warn!("NVENC spawn failed ({}), falling back to CPU encoder", e);
                                let wkr = FfmpegWorker::spawn(gpu_index, w, h, fps, codec, false)?;
                                (Some(EncoderBackend::Ffmpeg(wkr)), false)
                            }
                        }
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
            Err(err) if self.using_nvenc => {
                warn!(
                    "NVENC encode failed on GPU {} ({}), falling back to CPU software encoder",
                    self.gpu_index, err
                );
                if let Some(ref s) = self.stats {
                    s.unregister_encoder(true);
                }
                self.worker = None;
                self.using_nvenc = false;
                let fallback = FfmpegWorker::spawn(
                    self.gpu_index,
                    self.width,
                    self.height,
                    self.fps,
                    self.codec,
                    false,
                )?;
                self.worker = Some(EncoderBackend::Ffmpeg(fallback));
                if let Some(ref s) = self.stats {
                    s.register_encoder(false);
                }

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
                    using_nvenc: false,
                    data,
                })
            }
            Err(err) => Err(err),
        }
    }

    fn encode_via_worker(&mut self, bgra: &[u8], first_frame: bool) -> Result<Vec<u8>, EncoderError> {
        let backend = self.worker.as_mut().ok_or(EncoderError::ProcessExited)?;
        let wkr = match backend {
            EncoderBackend::NativeNvenc(native) => return native.encode(bgra, first_frame),
            EncoderBackend::Ffmpeg(wkr) => wkr,
        };
        wkr.stdin
            .write_all(bgra)
            .and_then(|_| wkr.stdin.flush())
            .map_err(|e| EncoderError::Write(e.to_string()))?;

        let first_timeout = if first_frame {
            Duration::from_millis(3000)
        } else {
            Duration::from_millis(500)
        };

        let rx = wkr.rx.as_ref().ok_or(EncoderError::ProcessExited)?;
        let first_chunk = match rx.recv_timeout(first_timeout) {
            Ok(chunk) => chunk,
            Err(mpsc::RecvTimeoutError::Timeout) => return Err(EncoderError::Timeout),
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(EncoderError::ProcessExited),
        };
        let mut last_chunk_len = first_chunk.len();
        let mut encoded = first_chunk;

        // Wait briefly for the VCL (slice) NAL unit if only SPS/PPS arrived in the first read.
        let deadline = Instant::now() + Duration::from_millis(200);
        while !has_vcl_nal(&encoded, self.codec) && Instant::now() < deadline {
            match rx.recv_timeout(Duration::from_millis(10)) {
                Ok(chunk) => {
                    last_chunk_len = chunk.len();
                    encoded.extend_from_slice(&chunk);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        // FFmpeg's output AVIOContext flushes large frames (e.g. 1080p IDR keyframes > 32 KiB)
        // in 32,768-byte writes. If the last read was an exact multiple of 32 KiB, wait briefly
        // for the remaining tail chunk(s) so we never emit a truncated half-IDR frame.
        const FFMPEG_AVIO_CHUNK: usize = 32_768;
        while last_chunk_len >= FFMPEG_AVIO_CHUNK && last_chunk_len % FFMPEG_AVIO_CHUNK == 0 {
            match rx.recv_timeout(Duration::from_millis(15)) {
                Ok(chunk) => {
                    last_chunk_len = chunk.len();
                    encoded.extend_from_slice(&chunk);
                }
                Err(_) => break,
            }
        }

        // Drain any immediately buffered continuation bytes for this frame.
        while let Ok(chunk) = rx.try_recv() {
            encoded.extend_from_slice(&chunk);
        }

        Ok(encoded)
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

/// Returns true if the bitstream contains at least one VCL (coded slice) NAL unit.
fn has_vcl_nal(data: &[u8], codec: VideoCodec) -> bool {
    match codec {
        VideoCodec::RawBgra => !data.is_empty(),
        VideoCodec::H264 => any_annexb_nal_header(data, |h| {
            let nal_type = h & 0x1F;
            (1..=5).contains(&nal_type)
        }),
        VideoCodec::Hevc => any_annexb_nal_header(data, |h| {
            let nal_type = (h >> 1) & 0x3F;
            nal_type <= 21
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
    fn nal_keyframe_detection_works() {
        let idr = [0u8, 0, 0, 1, 0x65, 0x88, 0x84];
        let sps = [0u8, 0, 0, 1, 0x67, 0x42, 0x00];
        let pslice = [0u8, 0, 0, 1, 0x41, 0x9A, 0x01];
        assert!(detect_keyframe(&idr, VideoCodec::H264));
        assert!(detect_keyframe(&sps, VideoCodec::H264));
        assert!(!detect_keyframe(&pslice, VideoCodec::H264));
    }
}
