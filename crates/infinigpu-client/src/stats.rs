use infinigpu_proto::{AuthAck, VideoCodec, VideoFramePacket};
use serde::Serialize;
use std::collections::VecDeque;
use std::time::Instant;

/// Maximum sliding-window metric samples retained in memory (prevents unbounded growth in long sessions).
pub const MAX_METRIC_SAMPLES: usize = 600;

/// Validates codec-level integrity of a received `VideoFramePacket`.
///
/// - For `H264` and `Hevc`: verifies Annex-B start code (`00 00 00 01` or `00 00 01`)
///   followed by at least 1 NAL byte.
/// - For `RawBgra`: verifies exact byte length `width * height * 4`.
pub fn validate_video_packet(pkt: &VideoFramePacket) -> Result<(), String> {
    if pkt.width == 0 || pkt.height == 0 {
        return Err(format!(
            "frame {} has zero dimension ({}x{})",
            pkt.frame_id, pkt.width, pkt.height
        ));
    }

    match pkt.codec {
        VideoCodec::H264 | VideoCodec::Hevc => {
            if has_valid_annex_b(&pkt.data) {
                Ok(())
            } else {
                Err(format!(
                    "frame {} ({:?}) missing valid Annex-B start code (len={})",
                    pkt.frame_id,
                    pkt.codec,
                    pkt.data.len()
                ))
            }
        }
        VideoCodec::Av1 => {
            if !pkt.data.is_empty() {
                Ok(())
            } else {
                Err(format!("frame {} (Av1) payload is empty", pkt.frame_id))
            }
        }
        VideoCodec::RawBgra => {
            let expected = (pkt.width as usize) * (pkt.height as usize) * 4;
            if pkt.data.len() == expected {
                Ok(())
            } else {
                Err(format!(
                    "frame {} (RawBgra {}x{}) expected {} bytes, got {}",
                    pkt.frame_id,
                    pkt.width,
                    pkt.height,
                    expected,
                    pkt.data.len()
                ))
            }
        }
    }
}

pub fn has_valid_annex_b(data: &[u8]) -> bool {
    if data.len() >= 5 && data[0..4] == [0x00, 0x00, 0x00, 0x01] {
        return true;
    }
    if data.len() >= 4 && data[0..3] == [0x00, 0x00, 0x01] {
        return true;
    }
    // Also tolerate leading padding bytes if an Annex-B start code with payload exists.
    for i in 0..data.len().saturating_sub(4) {
        if data[i..i + 4] == [0x00, 0x00, 0x00, 0x01] && i + 4 < data.len() {
            return true;
        }
    }
    for i in 0..data.len().saturating_sub(3) {
        if data[i..i + 3] == [0x00, 0x00, 0x01] && i + 3 < data.len() {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone)]
pub struct SessionMetrics {
    pub frames_received: u64,
    pub keyframes: u64,
    pub invalid_frames: u64,
    pub total_bytes: u64,
    pub encode_us_samples: VecDeque<u32>,
    pub rtt_us_samples: VecDeque<u64>,
    pub pings_sent: u64,
    pub pongs_received: u64,
    pub input_events_sent: u64,
    pub reconnects: u32,
    pub started_at: Instant,
    pub first_frame_at: Option<Instant>,
    pub last_frame_at: Option<Instant>,
}

impl SessionMetrics {
    pub fn new() -> Self {
        Self {
            frames_received: 0,
            keyframes: 0,
            invalid_frames: 0,
            total_bytes: 0,
            encode_us_samples: VecDeque::with_capacity(MAX_METRIC_SAMPLES),
            rtt_us_samples: VecDeque::with_capacity(MAX_METRIC_SAMPLES),
            pings_sent: 0,
            pongs_received: 0,
            input_events_sent: 0,
            reconnects: 0,
            started_at: Instant::now(),
            first_frame_at: None,
            last_frame_at: None,
        }
    }

    pub fn record_frame(&mut self, pkt: &VideoFramePacket, valid: bool) {
        let now = Instant::now();
        if self.first_frame_at.is_none() {
            self.first_frame_at = Some(now);
        }
        self.last_frame_at = Some(now);
        self.frames_received += 1;
        if pkt.is_keyframe {
            self.keyframes += 1;
        }
        if !valid {
            self.invalid_frames += 1;
        }
        self.total_bytes += pkt.data.len() as u64;
        if self.encode_us_samples.len() >= MAX_METRIC_SAMPLES {
            self.encode_us_samples.pop_front();
        }
        self.encode_us_samples.push_back(pkt.encode_us);
    }

    pub fn record_rtt(&mut self, rtt_us: u64) {
        self.pongs_received += 1;
        if self.rtt_us_samples.len() >= MAX_METRIC_SAMPLES {
            self.rtt_us_samples.pop_front();
        }
        self.rtt_us_samples.push_back(rtt_us);
    }

    pub fn elapsed_secs(&self) -> f64 {
        let dur = match (self.first_frame_at, self.last_frame_at) {
            (Some(first), Some(last)) if last > first && self.frames_received > 1 => {
                last.duration_since(first)
            }
            _ => self.started_at.elapsed(),
        };
        dur.as_secs_f64().max(1e-6)
    }

    pub fn fps(&self) -> f64 {
        if self.frames_received == 0 {
            return 0.0;
        }
        self.frames_received as f64 / self.elapsed_secs()
    }

    pub fn bitrate_mbps(&self) -> f64 {
        if self.total_bytes == 0 {
            return 0.0;
        }
        (self.total_bytes as f64 * 8.0) / (self.elapsed_secs() * 1_000_000.0)
    }

    pub fn avg_encode_us(&self) -> f64 {
        if self.encode_us_samples.is_empty() {
            return 0.0;
        }
        let sum: u64 = self.encode_us_samples.iter().map(|&v| v as u64).sum();
        sum as f64 / self.encode_us_samples.len() as f64
    }

    pub fn p99_encode_us(&self) -> u32 {
        let slice_vec: Vec<u32> = self.encode_us_samples.iter().copied().collect();
        percentile_u32(&slice_vec, 0.99)
    }

    pub fn avg_rtt_us(&self) -> f64 {
        if self.rtt_us_samples.is_empty() {
            return 0.0;
        }
        let sum: u128 = self.rtt_us_samples.iter().map(|&v| v as u128).sum();
        sum as f64 / self.rtt_us_samples.len() as f64
    }
}

impl Default for SessionMetrics {
    fn default() -> Self {
        Self::new()
    }
}

pub fn percentile_u32(samples: &[u32], p: f64) -> u32 {
    if samples.is_empty() {
        return 0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let idx = ((sorted.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx]
}

#[derive(Debug, Clone, Serialize)]
pub struct ComputeVerifyReport {
    pub ok: bool,
    pub devices_found: usize,
    pub selected_gpu_index: u32,
    pub gpu_name: String,
    pub context_id: u64,
    pub elements: u32,
    pub checksum: f64,
    pub hardware_vulkan: bool,
    pub enumerate_exec_us: u32,
    pub create_ctx_exec_us: u32,
    pub compute_exec_us: u32,
    pub destroy_ctx_exec_us: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionReport {
    pub ok: bool,
    pub endpoint: String,
    pub mode: String,
    pub session_id: String,
    pub vm_id: String,
    pub gpu_index: u32,
    pub gpu_name: String,
    pub render_node: String,
    pub vram_quota_mb: u64,
    pub codec: String,
    pub width: u16,
    pub height: u16,
    pub negotiated_fps: u16,
    pub frames_received: u64,
    pub keyframes: u64,
    pub invalid_frames: u64,
    pub total_bytes: u64,
    pub elapsed_secs: f64,
    pub fps: f64,
    pub bitrate_mbps: f64,
    pub avg_encode_us: f64,
    pub p99_encode_us: u32,
    pub avg_rtt_us: f64,
    pub pings_sent: u64,
    pub pongs_received: u64,
    pub input_events_sent: u64,
    pub reconnects: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_verify: Option<ComputeVerifyReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl SessionReport {
    pub fn from_session(
        endpoint: String,
        mode: &str,
        vm_id: String,
        ack: Option<&AuthAck>,
        metrics: &SessionMetrics,
        compute_verify: Option<ComputeVerifyReport>,
        error: Option<String>,
    ) -> Self {
        let compute_ok = compute_verify.as_ref().map(|c| c.ok).unwrap_or(true);
        let ok = error.is_none() && ack.map(|a| a.ok).unwrap_or(false) && compute_ok;

        Self {
            ok,
            endpoint,
            mode: mode.to_string(),
            session_id: ack.map(|a| a.session_id.clone()).unwrap_or_default(),
            vm_id,
            gpu_index: ack.map(|a| a.gpu_index).unwrap_or(0),
            gpu_name: ack.map(|a| a.gpu_name.clone()).unwrap_or_default(),
            render_node: ack.map(|a| a.render_node.clone()).unwrap_or_default(),
            vram_quota_mb: ack.map(|a| a.vram_quota_mb).unwrap_or(0),
            codec: ack
                .map(|a| format!("{:?}", a.codec))
                .unwrap_or_else(|| "Unknown".to_string()),
            width: ack.map(|a| a.width).unwrap_or(0),
            height: ack.map(|a| a.height).unwrap_or(0),
            negotiated_fps: ack.map(|a| a.fps).unwrap_or(0),
            frames_received: metrics.frames_received,
            keyframes: metrics.keyframes,
            invalid_frames: metrics.invalid_frames,
            total_bytes: metrics.total_bytes,
            elapsed_secs: (metrics.elapsed_secs() * 1000.0).round() / 1000.0,
            fps: (metrics.fps() * 100.0).round() / 100.0,
            bitrate_mbps: (metrics.bitrate_mbps() * 1000.0).round() / 1000.0,
            avg_encode_us: (metrics.avg_encode_us() * 100.0).round() / 100.0,
            p99_encode_us: metrics.p99_encode_us(),
            avg_rtt_us: (metrics.avg_rtt_us() * 100.0).round() / 100.0,
            pings_sent: metrics.pings_sent,
            pongs_received: metrics.pongs_received,
            input_events_sent: metrics.input_events_sent,
            reconnects: metrics.reconnects,
            compute_verify,
            error,
        }
    }

    pub fn format_human(&self) -> String {
        let mut out = String::new();
        out.push_str("=== Infinibay Client Session Summary ===\n");
        out.push_str(&format!(
            "Status         : {}\n",
            if self.ok { "OK" } else { "FAILED" }
        ));
        out.push_str(&format!("Endpoint       : {} ({})\n", self.endpoint, self.mode));
        if !self.session_id.is_empty() {
            out.push_str(&format!(
                "Session        : {} (vm_id={})\n",
                self.session_id, self.vm_id
            ));
            out.push_str(&format!(
                "Remote GPU     : [{}] {} ({}, VRAM quota {} MiB)\n",
                self.gpu_index, self.gpu_name, self.render_node, self.vram_quota_mb
            ));
            out.push_str(&format!(
                "Stream         : {} {}x{} @ {} fps\n",
                self.codec, self.width, self.height, self.negotiated_fps
            ));
        }
        out.push_str(&format!(
            "Frames         : {} received ({} keyframes, {} invalid)\n",
            self.frames_received, self.keyframes, self.invalid_frames
        ));
        out.push_str(&format!(
            "Throughput     : {:.2} fps | {:.3} Mbps | {} bytes in {:.3}s\n",
            self.fps, self.bitrate_mbps, self.total_bytes, self.elapsed_secs
        ));
        out.push_str(&format!(
            "Encode Latency : avg {:.1} us | p99 {} us\n",
            self.avg_encode_us, self.p99_encode_us
        ));
        out.push_str(&format!(
            "Network RTT    : avg {:.1} us ({}/{} pongs)\n",
            self.avg_rtt_us, self.pongs_received, self.pings_sent
        ));
        out.push_str(&format!(
            "Input Events   : {} sent | reconnects: {}\n",
            self.input_events_sent, self.reconnects
        ));
        if let Some(cv) = &self.compute_verify {
            out.push_str(&format!(
                "Compute Verify : {} | gpu='{}' | hw_vulkan={} | elements={} | checksum={:.4} | exec={} us (devices={})\n",
                if cv.ok { "PASS" } else { "FAIL" },
                cv.gpu_name,
                cv.hardware_vulkan,
                cv.elements,
                cv.checksum,
                cv.compute_exec_us,
                cv.devices_found
            ));
            if let Some(err) = &cv.error {
                out.push_str(&format!("Compute Error  : {}\n", err));
            }
        }
        if let Some(err) = &self.error {
            out.push_str(&format!("Error          : {}\n", err));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_h264_and_hevc_annex_b() {
        let h264_ok = VideoFramePacket {
            frame_id: 1,
            timestamp_us: 100,
            encode_us: 500,
            width: 1280,
            height: 720,
            codec: VideoCodec::H264,
            is_keyframe: true,
            data: vec![0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1e],
        };
        assert!(validate_video_packet(&h264_ok).is_ok());

        let hevc_ok = VideoFramePacket {
            frame_id: 2,
            timestamp_us: 200,
            encode_us: 600,
            width: 1280,
            height: 720,
            codec: VideoCodec::Hevc,
            is_keyframe: false,
            data: vec![0, 0, 1, 0x02, 0x01],
        };
        assert!(validate_video_packet(&hevc_ok).is_ok());

        let bad = VideoFramePacket {
            frame_id: 3,
            timestamp_us: 300,
            encode_us: 600,
            width: 1280,
            height: 720,
            codec: VideoCodec::H264,
            is_keyframe: false,
            data: vec![0xde, 0xad, 0xbe, 0xef],
        };
        assert!(validate_video_packet(&bad).is_err());
    }

    #[test]
    fn validates_raw_bgra_exact_size() {
        let ok = VideoFramePacket {
            frame_id: 1,
            timestamp_us: 100,
            encode_us: 120,
            width: 4,
            height: 2,
            codec: VideoCodec::RawBgra,
            is_keyframe: true,
            data: vec![0u8; 4 * 2 * 4],
        };
        assert!(validate_video_packet(&ok).is_ok());

        let bad = VideoFramePacket {
            frame_id: 2,
            timestamp_us: 100,
            encode_us: 120,
            width: 4,
            height: 2,
            codec: VideoCodec::RawBgra,
            is_keyframe: true,
            data: vec![0u8; 10],
        };
        assert!(validate_video_packet(&bad).is_err());
    }

    #[test]
    fn computes_p99_and_averages() {
        let mut metrics = SessionMetrics::new();
        for i in 1..=100u32 {
            let pkt = VideoFramePacket {
                frame_id: i as u64,
                timestamp_us: i as u64 * 16_666,
                encode_us: i * 10,
                width: 4,
                height: 2,
                codec: VideoCodec::RawBgra,
                is_keyframe: i == 1,
                data: vec![0u8; 32],
            };
            metrics.record_frame(&pkt, true);
        }
        metrics.record_rtt(400);
        metrics.record_rtt(600);
        assert_eq!(metrics.frames_received, 100);
        assert_eq!(metrics.keyframes, 1);
        assert_eq!(metrics.invalid_frames, 0);
        assert_eq!(metrics.p99_encode_us(), 990);
        assert!((metrics.avg_encode_us() - 505.0).abs() < 1e-6);
        assert!((metrics.avg_rtt_us() - 500.0).abs() < 1e-6);
    }

    #[test]
    fn session_metrics_bounds_sample_rings() {
        let mut metrics = SessionMetrics::new();
        let pkt = VideoFramePacket {
            frame_id: 1,
            timestamp_us: 0,
            encode_us: 500,
            width: 4,
            height: 2,
            codec: VideoCodec::RawBgra,
            is_keyframe: true,
            data: vec![0u8; 32],
        };
        for _ in 0..(MAX_METRIC_SAMPLES + 250) {
            metrics.record_frame(&pkt, true);
            metrics.record_rtt(1200);
        }
        assert_eq!(metrics.encode_us_samples.len(), MAX_METRIC_SAMPLES);
        assert_eq!(metrics.rtt_us_samples.len(), MAX_METRIC_SAMPLES);
        assert_eq!(metrics.frames_received, (MAX_METRIC_SAMPLES + 250) as u64);
    }
}
