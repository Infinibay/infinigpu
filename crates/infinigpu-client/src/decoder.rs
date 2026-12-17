use gpu_video::parameters::{
    ColorRange, CorruptedStateHandling, DecoderParameters, DecoderUsage, InputBytestreamFormatH264,
    VideoDeviceDescriptor, VideoInstanceDescriptor,
};
use gpu_video::{BytesDecoderH264, DecoderEvent, EncodedInputChunk, VideoInstance};
use infinigpu_proto::{VideoCodec, VideoFramePacket};
use openh264::formats::YUVSource;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct DecodedFrame {
    pub width: u32,
    pub height: u32,
    /// `0x00RRGGBB` pixels for `softbuffer`.
    pub pixels: Vec<u32>,
}

pub type FrameCallback = Arc<dyn Fn(DecodedFrame) + Send + Sync>;

const MAX_FRAME_WIDTH: u16 = 7680;
const MAX_FRAME_HEIGHT: u16 = 4320;

fn is_valid_dimensions(width: u16, height: u16) -> bool {
    width > 0 && height > 0 && width <= MAX_FRAME_WIDTH && height <= MAX_FRAME_HEIGHT
}

/// Converts a packed BGRA8 byte buffer into `0x00RRGGBB` `u32` pixels.
pub fn bgra_to_xrgb(bgra: &[u8]) -> Vec<u32> {
    let (chunks, _) = bgra.as_chunks::<4>();
    let mut pixels = Vec::with_capacity(chunks.len());
    for px in chunks {
        pixels.push(u32::from_le_bytes([px[0], px[1], px[2], 0]));
    }
    pixels
}

fn nv12_to_xrgb_rows(
    y_rows: &[u8],
    uv_rows: &[u8],
    width: usize,
    full_range: bool,
    dst_rows: &mut [u32],
) {
    let num_rows = dst_rows.len() / width;
    for row in 0..num_rows {
        let y_row = &y_rows[row * width..(row + 1) * width];
        let uv_row = &uv_rows[(row >> 1) * width..((row >> 1) + 1) * width];
        let dst = &mut dst_rows[row * width..(row + 1) * width];

        if full_range {
            for col in 0..width {
                let y = y_row[col] as i32;
                let uv_idx = col & !1;
                let u = (uv_row[uv_idx] as i32) - 128;
                let v = (uv_row[uv_idx + 1] as i32) - 128;

                let r = (y + ((359 * v + 128) >> 8)).clamp(0, 255) as u32;
                let g = (y - ((88 * u + 183 * v - 128) >> 8)).clamp(0, 255) as u32;
                let b = (y + ((454 * u + 128) >> 8)).clamp(0, 255) as u32;
                dst[col] = (r << 16) | (g << 8) | b;
            }
        } else {
            for col in 0..width {
                let y_val = (y_row[col] as i32) - 16;
                let uv_idx = col & !1;
                let u_val = (uv_row[uv_idx] as i32) - 128;
                let v_val = (uv_row[uv_idx + 1] as i32) - 128;

                let c = y_val * 298;
                let r = ((c + 409 * v_val + 128) >> 8).clamp(0, 255) as u32;
                let g = ((c - 100 * u_val - 208 * v_val + 128) >> 8).clamp(0, 255) as u32;
                let b = ((c + 516 * u_val + 128) >> 8).clamp(0, 255) as u32;
                dst[col] = (r << 16) | (g << 8) | b;
            }
        }
    }
}

/// Fast parallel integer BT.601 NV12 -> `0x00RRGGBB` conversion directly into `softbuffer` pixels.
pub fn nv12_to_xrgb(nv12: &[u8], width: u32, height: u32, full_range: bool) -> Vec<u32> {
    let w = width as usize;
    let h = height as usize;
    let y_len = w * h;
    let uv_len = w * (h / 2);
    if w == 0 || h == 0 || nv12.len() < y_len + uv_len {
        return Vec::new();
    }
    let y_plane = &nv12[..y_len];
    let uv_plane = &nv12[y_len..y_len + uv_len];
    let mut pixels = vec![0u32; y_len];

    let total_pairs = h / 2;
    let n_threads = if y_len >= 640 * 480 {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(1)
    } else {
        1
    };

    if n_threads <= 1 || total_pairs < 32 {
        nv12_to_xrgb_rows(y_plane, uv_plane, w, full_range, &mut pixels);
        return pixels;
    }

    let pairs_per_chunk = total_pairs.div_ceil(n_threads);
    let y_chunk = pairs_per_chunk * 2 * w;
    let uv_chunk = pairs_per_chunk * w;

    std::thread::scope(|s| {
        for ((y_c, uv_c), dst_c) in y_plane
            .chunks(y_chunk)
            .zip(uv_plane.chunks(uv_chunk))
            .zip(pixels.chunks_mut(y_chunk))
        {
            s.spawn(move || nv12_to_xrgb_rows(y_c, uv_c, w, full_range, dst_c));
        }
    });
    pixels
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

        let preferred_idx = std::env::var("INFINIGPU_CLIENT_GPU")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());

        let mut adapters: Vec<_> = instance
            .iter_adapters()
            .map_err(|e| format!("video adapter enumeration failed: {e}"))?
            .filter(|a| a.supports_decoding() && a.info().decode_capabilities.h264.is_some())
            .collect();

        if adapters.is_empty() {
            return Err("no GPU adapter supports native H.264 decoding".into());
        }

        let adapter = match preferred_idx {
            Some(idx) if idx < adapters.len() => adapters.swap_remove(idx),
            _ => adapters.swap_remove(0),
        };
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
                let pixels = nv12_to_xrgb(&out.data.frame, out.data.width, out.data.height, full_range);
                if pixels.is_empty() {
                    return;
                }
                delivered_cb.store(true, Ordering::Relaxed);
                let frame = DecodedFrame {
                    width: out.data.width,
                    height: out.data.height,
                    pixels,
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

/// Fast integer BT.601 YUV420 -> `0x00RRGGBB` conversion directly into a `softbuffer` pixel Vec.
fn yuv420_to_xrgb(yuv: &impl YUVSource) -> (u32, u32, Vec<u32>) {
    let (w, h) = yuv.dimensions();
    let (y_stride, u_stride, v_stride) = yuv.strides();
    let y_plane = yuv.y();
    let u_plane = yuv.u();
    let v_plane = yuv.v();

    let mut pixels = vec![0u32; w * h];
    for row in 0..h {
        let y_row = &y_plane[row * y_stride..row * y_stride + w];
        let uv_row = row >> 1;
        let u_row = &u_plane[uv_row * u_stride..];
        let v_row = &v_plane[uv_row * v_stride..];
        let dst_row = &mut pixels[row * w..(row + 1) * w];

        for col in 0..w {
            let y_val = (y_row[col] as i32) - 16;
            let u_val = (u_row[col >> 1] as i32) - 128;
            let v_val = (v_row[col >> 1] as i32) - 128;

            let c = y_val * 298;
            let r = ((c + 409 * v_val + 128) >> 8).clamp(0, 255) as u32;
            let g = ((c - 100 * u_val - 208 * v_val + 128) >> 8).clamp(0, 255) as u32;
            let b = ((c + 516 * u_val + 128) >> 8).clamp(0, 255) as u32;
            dst_row[col] = (r << 16) | (g << 8) | b;
        }
    }
    (w as u32, h as u32, pixels)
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
                let frame = DecodedFrame {
                    width: pkt.width as u32,
                    height: pkt.height as u32,
                    pixels: bgra_to_xrgb(&pkt.data),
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
                        let (w, h, pixels) = yuv420_to_xrgb(&yuv);
                        decoded_frame = Some(DecodedFrame {
                            width: w,
                            height: h,
                            pixels,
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
    fn converts_bgra_to_xrgb_correctly() {
        // Pixel 0: B=0x11, G=0x22, R=0x33, A=0xFF -> 0x00332211
        // Pixel 1: B=0xAA, G=0xBB, R=0xCC, A=0x00 -> 0x00CCBBAA
        let bgra = vec![0x11, 0x22, 0x33, 0xFF, 0xAA, 0xBB, 0xCC, 0x00];
        let xrgb = bgra_to_xrgb(&bgra);
        assert_eq!(xrgb, vec![0x00332211, 0x00CCBBAA]);
    }

    #[test]
    fn converts_nv12_to_xrgb_correctly() {
        // 2x2 limited-range BT.601: Y=235, U=128, V=128 -> pure white (255, 255, 255)
        let nv12 = vec![235, 235, 235, 235, 128, 128];
        let xrgb = nv12_to_xrgb(&nv12, 2, 2, false);
        assert_eq!(xrgb, vec![0x00FF_FFFF; 4]);

        // 2x2 limited-range BT.601: Y=16, U=128, V=128 -> pure black (0, 0, 0)
        let nv12_black = vec![16, 16, 16, 16, 128, 128];
        let xrgb_black = nv12_to_xrgb(&nv12_black, 2, 2, false);
        assert_eq!(xrgb_black, vec![0x0000_0000; 4]);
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
            data: vec![0x11, 0x22, 0x33, 0xFF, 0xAA, 0xBB, 0xCC, 0xFF],
        };
        assert!(decoder.decode(&pkt).is_none());
        let frame = captured.lock().unwrap().clone().expect("callback fired");
        assert_eq!(frame.width, 2);
        assert_eq!(frame.height, 1);
        assert_eq!(frame.pixels, vec![0x00332211, 0x00CCBBAA]);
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
