use infinigpu_proto::{VideoCodec, VideoFramePacket};
use openh264::formats::YUVSource;
use std::io::{Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;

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

struct FfmpegPipe {
    codec: VideoCodec,
    width: u16,
    height: u16,
    child: Child,
    stdin: ChildStdin,
    latest: Arc<Mutex<Option<DecodedFrame>>>,
    reader_thread: Option<thread::JoinHandle<()>>,
}

impl FfmpegPipe {
    fn spawn(
        codec: VideoCodec,
        width: u16,
        height: u16,
        on_frame: Option<FrameCallback>,
    ) -> Result<Self, String> {
        if !is_valid_dimensions(width, height) {
            return Err(format!("invalid frame dimensions: {width}x{height}"));
        }
        let input_fmt = match codec {
            VideoCodec::H264 => "h264",
            VideoCodec::Hevc => "hevc",
            VideoCodec::RawBgra => return Err("RawBgra does not need ffmpeg".into()),
        };

        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-probesize",
            "32",
            "-analyzeduration",
            "0",
            "-avioflags",
            "direct",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-flags2",
            "fast",
            "-f",
            input_fmt,
            "-i",
            "pipe:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgra",
            "-s",
            &format!("{width}x{height}"),
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to launch ffmpeg decoder ({input_fmt}): {e}"))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "ffmpeg stdin unavailable".to_string())?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| "ffmpeg stdout unavailable".to_string())?;

        let latest = Arc::new(Mutex::new(None));
        let latest_clone = Arc::clone(&latest);
        let frame_bytes = (width as usize) * (height as usize) * 4;
        let w = width as u32;
        let h = height as u32;

        let reader_thread = thread::Builder::new()
            .name("infinigpu-ffmpeg-reader".into())
            .spawn(move || {
                let mut buf = vec![0u8; frame_bytes];
                while stdout.read_exact(&mut buf).is_ok() {
                    let frame = DecodedFrame {
                        width: w,
                        height: h,
                        pixels: bgra_to_xrgb(&buf),
                    };
                    if let Some(cb) = &on_frame {
                        cb(frame);
                    } else if let Ok(mut slot) = latest_clone.lock() {
                        *slot = Some(frame);
                    }
                }
            })
            .map_err(|e| format!("failed to spawn ffmpeg reader thread: {e}"))?;

        Ok(Self {
            codec,
            width,
            height,
            child,
            stdin,
            latest,
            reader_thread: Some(reader_thread),
        })
    }

    fn feed(&mut self, data: &[u8]) -> Result<(), std::io::Error> {
        self.stdin.write_all(data)?;
        self.stdin.flush()
    }

    fn take_latest(&self) -> Option<DecodedFrame> {
        self.latest.lock().ok().and_then(|mut slot| slot.take())
    }
}

impl Drop for FfmpegPipe {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(handle) = self.reader_thread.take() {
            let _ = handle.join();
        }
    }
}

/// Fast integer BT.601 YUV420 -> `0x00RRGGBB` conversion directly into a `softbuffer` pixel Vec.
/// Avoids intermediate RGB/RGBA allocations and eliminates the FFmpeg subprocess pipe entirely.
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
    openh264: Option<openh264::decoder::Decoder>,
    openh264_dims: (u16, u16),
    openh264_consecutive_errs: u32,
    openh264_unavailable: bool,
    ffmpeg: Option<FfmpegPipe>,
    ffmpeg_unavailable: bool,
    on_frame: Option<FrameCallback>,
}

impl FrameDecoder {
    pub fn new() -> Self {
        Self {
            openh264: None,
            openh264_dims: (0, 0),
            openh264_consecutive_errs: 0,
            openh264_unavailable: false,
            ffmpeg: None,
            ffmpeg_unavailable: false,
            on_frame: None,
        }
    }

    /// Registers a zero-latency push callback invoked immediately when a frame is decoded.
    pub fn set_frame_callback(&mut self, cb: FrameCallback) {
        self.on_frame = Some(cb);
        // Reset any existing ffmpeg pipe so the next frame spawns with the callback wired.
        self.ffmpeg = None;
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
                // Zero-buffer in-process OpenH264 decode: feed each Annex-B NAL unit
                // individually (SPS, PPS, IDR/P-slice) so OpenH264 never drops PPS/IDR
                // when concatenated in a single VideoFramePacket.
                if !self.openh264_unavailable {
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
                                    "Initialized in-process OpenH264 zero-latency decoder ({}x{})",
                                    pkt.width,
                                    pkt.height
                                );
                                self.openh264 = Some(dec);
                            }
                            Err(e) => {
                                log::warn!("OpenH264 init failed ({e}); falling back to ffmpeg");
                                self.openh264_unavailable = true;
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
                                    "OpenH264 failed {} consecutive frames at {}x{}; falling back to ffmpeg",
                                    self.openh264_consecutive_errs,
                                    pkt.width,
                                    pkt.height
                                );
                                self.openh264 = None;
                                self.openh264_unavailable = true;
                                return self.decode_via_ffmpeg(pkt);
                            }
                        }
                        return None;
                    }
                }
                self.decode_via_ffmpeg(pkt)
            }
            VideoCodec::Hevc => self.decode_via_ffmpeg(pkt),
        }
    }

    fn decode_via_ffmpeg(&mut self, pkt: &VideoFramePacket) -> Option<DecodedFrame> {
        if self.ffmpeg_unavailable {
            return None;
        }
        let needs_respawn = match &self.ffmpeg {
            Some(pipe) => {
                pipe.codec != pkt.codec
                    || pipe.width != pkt.width
                    || pipe.height != pkt.height
            }
            None => true,
        };
        if needs_respawn {
            self.ffmpeg = None;
            match FfmpegPipe::spawn(pkt.codec, pkt.width, pkt.height, self.on_frame.clone()) {
                Ok(pipe) => self.ffmpeg = Some(pipe),
                Err(e) => {
                    log::warn!("{e}; GUI will stay open without H.264/HEVC video decoding");
                    self.ffmpeg_unavailable = true;
                    return None;
                }
            }
        }
        if let Some(pipe) = self.ffmpeg.as_mut() {
            if let Err(e) = pipe.feed(&pkt.data) {
                log::warn!("ffmpeg stdin write error: {e}; resetting decoder");
                self.ffmpeg = None;
                return None;
            }
            if self.on_frame.is_some() {
                return None;
            }
            return pipe.take_latest();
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

    #[test]
    fn converts_bgra_to_xrgb_correctly() {
        // Pixel 0: B=0x11, G=0x22, R=0x33, A=0xFF -> 0x00332211
        // Pixel 1: B=0xAA, G=0xBB, R=0xCC, A=0x00 -> 0x00CCBBAA
        let bgra = vec![0x11, 0x22, 0x33, 0xFF, 0xAA, 0xBB, 0xCC, 0x00];
        let xrgb = bgra_to_xrgb(&bgra);
        assert_eq!(xrgb, vec![0x00332211, 0x00CCBBAA]);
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
            assert!(FfmpegPipe::spawn(VideoCodec::H264, w, h, None).is_err());
        }
    }
}
