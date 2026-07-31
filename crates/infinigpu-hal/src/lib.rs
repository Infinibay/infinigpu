//! # infinigpu-hal — the vendor HAL (ADR-0008)
//!
//! Capability-flag traits that keep the NVIDIA-specific pieces (Vulkan render, NVENC
//! encode, GPU-time QoS) as **backends**, not the architecture. The rest of the stack
//! (scheduler, session negotiation, infiniPixel) queries *capabilities* — never a
//! vendor by name — so adding AMD (RADV Vulkan + VA-API/Vulkan-Video) or Intel is a new
//! backend, not a rewrite. Vulkan Video is the cross-vendor codec default.
//!
//! This crate is **pure**: no `ash`, no `ffmpeg`, no OS deps. The concrete backends
//! ([`infinigpu-replay`]'s `HostGpu`, [`infinigpu-pixel`]'s `Encoder`) implement these
//! traits and report their real capabilities; consumers program against the traits.

#![forbid(unsafe_code)]

use core::fmt;

/// GPU / media vendor. Selection is by *capability*, never by this tag — it exists for
/// logging, telemetry, and vendor-specific tuning knobs (e.g. NVIDIA's GPU-time QoS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vendor {
    Nvidia,
    Amd,
    Intel,
    /// A software implementation (llvmpipe render, libx264 encode).
    Software,
    Other,
}

impl fmt::Display for Vendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Vendor::Nvidia => "NVIDIA",
            Vendor::Amd => "AMD",
            Vendor::Intel => "Intel",
            Vendor::Software => "software",
            Vendor::Other => "other",
        })
    }
}

/// A video codec (for capability negotiation, ADR-0009).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    H264,
    Hevc,
    Av1,
}

impl fmt::Display for VideoCodec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            VideoCodec::H264 => "H.264",
            VideoCodec::Hevc => "HEVC",
            VideoCodec::Av1 => "AV1",
        })
    }
}

/// What a GPU render backend can do. Consumers gate behavior on these, not on [`Vendor`].
#[derive(Debug, Clone)]
pub struct GpuCaps {
    pub vendor: Vendor,
    pub device_name: String,
    pub driver_name: String,
    /// Can execute a Vulkan render (the ADR-0002 replay path).
    pub vulkan_render: bool,
    /// Exposes Vulkan timestamp queries — the authoritative GPU-time currency the
    /// ADR-0007 scheduler debits (vs. the wall-clock proxy used until this is wired).
    pub timestamp_queries: bool,
    /// Supports external memory (dma-buf import/export) for zero-readback hand-off of
    /// the rendered image straight to the encoder (ADR-0009).
    pub external_memory: bool,
    /// Supports a hardware submission-priority hint (`VK_EXT_global_priority`) — only a
    /// soft MEDIUM/LOW knob on NVIDIA (ADR-0007); the token bucket is the hard backstop.
    pub global_priority: bool,
}

impl GpuCaps {
    /// True if this backend can be the replay GPU for a session.
    pub fn can_render(&self) -> bool {
        self.vulkan_render
    }
}

/// A GPU render backend (the replay half — ADR-0002). `HostGpu` implements it.
///
/// **This trait carries capabilities and no operations, and that is the finished shape — not an
/// unfinished one.** A022 asked whether the render operations belong here, and the answer came from
/// counting: the whole replay path mentions a vendor exactly ONCE, in a device-SELECTION score that
/// prefers a discrete NVIDIA part when several GPUs are present. There is no second render
/// implementation to substitute, because AMD and Intel are Vulkan too — `HostGpu` already runs on
/// RADV and ANV, and the things that genuinely differ between them (which external-memory handle
/// type exports, which extensions exist, whether timestamps are usable) are RUNTIME PROBES inside
/// the one backend, which is where they belong.
///
/// So the vendor boundary for rendering is a probe, not a `dyn` call. Putting the 22 methods the
/// device calls behind a trait object would buy an indirection with no second implementer, and would
/// force this crate's whole vocabulary — `ForwardedDraw`, `PassLoad`, `BatchSegment`, `ash::vk`
/// types — down here, costing the "no `ash`" property in the header above for nothing.
///
/// [`MediaEncoder`] is the opposite case and does carry operations: NVENC-through-ffmpeg, VA-API and
/// `VK_KHR_video_encode_queue` are genuinely different implementations of the same job.
pub trait GpuBackend: Send + Sync {
    fn caps(&self) -> GpuCaps;
}

/// What a media encode backend can do (ADR-0009 negotiation / ADR-0007 NVENC as a
/// first-class admission resource).
#[derive(Debug, Clone)]
pub struct CodecCaps {
    pub vendor: Vendor,
    /// Hardware encode (NVENC / VA-API / Vulkan-Video) vs. software (libx264).
    pub hardware: bool,
    /// Codecs this backend can *encode*.
    pub encode: Vec<VideoCodec>,
    /// Configured for ultra-low latency (no B-frames, delay 0).
    pub low_latency: bool,
    /// Number of concurrent encode sessions this engine supports (GA102 = 1 NVENC
    /// block — a scarce, first-class admission resource per ADR-0007). `None` = unknown
    /// / software (bounded by CPU, not a fixed engine count).
    pub max_sessions: Option<u32>,
}

impl CodecCaps {
    pub fn can_encode(&self, codec: VideoCodec) -> bool {
        self.encode.contains(&codec)
    }
}

/// One encoded access unit handed back by a [`MediaEncoder`] — the codec's output for one frame.
///
/// Deliberately plain: bytes, whether it is a keyframe, and the sequence number the producer
/// assigned. No timestamp, because the timeline belongs to whoever FED the encoder and is stamped
/// there — an encoder that invented one would be reporting its own configuration back as a
/// measurement, which is the defect A108 removed.
#[derive(Debug, Clone)]
pub struct AccessUnit {
    pub data: Vec<u8>,
    pub keyframe: bool,
    pub seq: u64,
}

/// A media encode backend (the infiniPixel encode half — ADR-0009).
///
/// **This one carries the operations**, because unlike the render half it has real alternatives:
/// NVENC through an ffmpeg child today, VA-API on AMD/Intel, and `VK_KHR_video_encode_queue` as the
/// cross-vendor endgame are three different implementations of the same job, not one implementation
/// on three devices. A consumer holding a `Box<dyn MediaEncoder>` gets a second vendor as a backend,
/// which is what ADR-0008 promised.
pub trait MediaEncoder: Send {
    fn caps(&self) -> CodecCaps;

    /// Hand one BGRA frame to the encoder. The slice is `width * height * 4` bytes in the geometry
    /// the backend was opened with.
    fn submit_bgra(&mut self, bgra: &[u8]) -> std::io::Result<()>;

    /// Take the next finished access unit, or `None` if the encoder has produced nothing yet.
    /// Non-blocking by contract: this is called from the same loop that feeds frames.
    fn poll_access_unit(&mut self) -> Option<AccessUnit>;

    /// Ask for the NEXT frame to be an IDR, and report whether the backend can honour it.
    ///
    /// **`false` is a real answer, not a failure.** A backend that cannot produce an IDR on demand
    /// must say so here rather than pretend, because the caller's recovery strategy depends on which
    /// it is: with `true` a shed client resyncs on the next frame, with `false` it must wait for the
    /// periodic IDR and the wait is a visible freeze (A111 — the ffmpeg-child backend measured at
    /// 0.5 s). Making the capability a return value is what turns that from a comment nobody can act
    /// on into something the caller can branch on.
    fn request_keyframe(&mut self) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeGpu;
    impl GpuBackend for FakeGpu {
        fn caps(&self) -> GpuCaps {
            GpuCaps {
                vendor: Vendor::Amd,
                device_name: "Radeon".into(),
                driver_name: "radv".into(),
                vulkan_render: true,
                timestamp_queries: true,
                external_memory: true,
                global_priority: true,
            }
        }
    }

    /// A stand-in for the backend ADR-0008 promises is "a new backend, not a rewrite": VA-API on an
    /// AMD part, which encodes a codec GA102's NVENC block cannot and CAN produce an IDR on demand.
    #[derive(Default)]
    struct VaapiLike {
        seq: u64,
        pending: Option<AccessUnit>,
        idr_next: bool,
    }

    impl MediaEncoder for VaapiLike {
        fn caps(&self) -> CodecCaps {
            CodecCaps {
                vendor: Vendor::Amd,
                hardware: true,
                encode: vec![VideoCodec::H264, VideoCodec::Hevc, VideoCodec::Av1],
                low_latency: true,
                max_sessions: None,
            }
        }

        fn submit_bgra(&mut self, bgra: &[u8]) -> std::io::Result<()> {
            self.pending = Some(AccessUnit {
                data: bgra.to_vec(),
                keyframe: self.seq == 0 || self.idr_next,
                seq: self.seq,
            });
            self.seq += 1;
            self.idr_next = false;
            Ok(())
        }

        fn poll_access_unit(&mut self) -> Option<AccessUnit> {
            self.pending.take()
        }

        fn request_keyframe(&mut self) -> bool {
            self.idr_next = true;
            true
        }
    }

    #[test]
    fn a_second_encode_backend_is_a_drop_in() {
        // The whole point of the trait: the consumer holds a `dyn`, never a vendor's type.
        let mut enc: Box<dyn MediaEncoder> = Box::new(VaapiLike::default());

        // A codec this stack's shipping NVENC backend cannot encode — capability, not vendor.
        assert!(enc.caps().can_encode(VideoCodec::Av1));
        assert_eq!(enc.caps().vendor, Vendor::Amd);

        assert!(enc.poll_access_unit().is_none(), "nothing in, nothing out");
        enc.submit_bgra(&[0u8; 16]).expect("submit");
        let au = enc.poll_access_unit().expect("one frame in, one AU out");
        assert_eq!(au.seq, 0);
        assert!(au.keyframe, "the first AU of a session is an IDR");
        assert!(enc.poll_access_unit().is_none(), "the AU is taken, not repeated");

        enc.submit_bgra(&[1u8; 16]).expect("submit");
        assert!(!enc.poll_access_unit().expect("second AU").keyframe);

        // A backend that CAN honour an on-demand IDR says so, and then honours it — which is the
        // half A111's shipping backend has to answer `false` to.
        assert!(enc.request_keyframe());
        enc.submit_bgra(&[2u8; 16]).expect("submit");
        let au = enc.poll_access_unit().expect("third AU");
        assert!(au.keyframe, "request_keyframe() answered true, so the next AU is an IDR");
        assert_eq!(au.seq, 2, "the sequence belongs to the producer and never restarts");
    }

    #[test]
    fn caps_are_queried_by_capability_not_vendor() {
        let g = FakeGpu;
        // A consumer selects on capability, so a non-NVIDIA backend Just Works.
        assert!(g.caps().can_render());
        assert_eq!(g.caps().vendor, Vendor::Amd);

        let nvenc = CodecCaps {
            vendor: Vendor::Nvidia,
            hardware: true,
            encode: vec![VideoCodec::H264, VideoCodec::Hevc],
            low_latency: true,
            max_sessions: Some(1),
        };
        assert!(nvenc.can_encode(VideoCodec::H264));
        assert!(nvenc.can_encode(VideoCodec::Hevc));
        assert!(!nvenc.can_encode(VideoCodec::Av1)); // GA102 can't AV1-encode (ADR-0009)
        assert_eq!(nvenc.max_sessions, Some(1)); // the scarce NVENC block
    }
}
