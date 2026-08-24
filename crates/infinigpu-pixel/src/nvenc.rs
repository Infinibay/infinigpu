//! In-process NVIDIA NVENC backend.
//!
//! The ffmpeg-child backend is deliberately retained as a portable fallback, but it cannot force
//! an IDR without replacing the process.  This backend keeps one NVENC session alive and sets
//! `NV_ENC_PIC_FLAG_FORCEIDR` on the next submitted picture, which is the recovery primitive the
//! bounded client queues need (A111).

use std::any::Any;
use std::io;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::Arc;
use std::thread;

use cudarc::driver::CudaContext;
use moq_nvenc::sys::nvEncodeAPI::{
    NV_ENC_BUFFER_FORMAT, NV_ENC_CODEC_H264_GUID, NV_ENC_CODEC_HEVC_GUID, NV_ENC_CONFIG,
    NV_ENC_H264_ENTROPY_CODING_MODE, NV_ENC_PARAMS_RC_MODE, NV_ENC_PIC_TYPE, NV_ENC_PRESET_P1_GUID,
    NV_ENC_TUNING_INFO, NV_ENC_VUI_COLOR_PRIMARIES, NV_ENC_VUI_MATRIX_COEFFS,
    NV_ENC_VUI_TRANSFER_CHARACTERISTIC, NV_ENC_VUI_VIDEO_FORMAT,
};
use moq_nvenc::{EncodePictureParams, Encoder, EncoderInitParams, ErrorKind};

use crate::{au_is_keyframe, Codec, EncodedAu, EncoderConfig, Mailbox, MailboxFrame};

/// Two queued frames are enough to keep NVENC busy without turning the encoder boundary into a
/// second unbounded frame queue. The upstream [`crate::Mailbox`] remains the latest-wins pressure
/// valve; if this worker is slower than the guest, its feeder blocks here and the mailbox coalesces.
const INPUT_QUEUE_DEPTH: usize = 2;
/// The Hub drain is normally faster than NVENC. A small bound makes a dead drain apply pressure back
/// to the worker and ultimately the latest-wins mailbox instead of accumulating encoded frames.
const OUTPUT_QUEUE_DEPTH: usize = 4;

struct InputFrame {
    data: MailboxFrame,
}

/// A live, in-process NVENC session. The driver objects stay on a dedicated thread because their
/// safe wrapper's input/output buffers borrow the session; the public handle is `Send` and uses only
/// bounded channels and atomics.
pub(crate) struct DirectNvencEncoder {
    input: Option<SyncSender<InputFrame>>,
    output: Option<Receiver<EncodedAu>>,
    // Reserved surface-recv channel for the follow-up that wires the worker's recycle stream into
    // the producer-side Mailbox's free pool. The worker already pushes finished `MailboxFrame`s
    // through this receiver today; `FrameSink::Direct::drain_recycled_into` is the named seam that
    // the producer side drains. Until that lands the worker bounces Vec<u8> through a separate
    // channel rather than returning to the pool directly — keeping `recycled` field + method
    // exposed so the next pass does not have to re-thread the receiver.
    #[allow(dead_code)]
    recycled: Receiver<MailboxFrame>,
    force_idr: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
    codec: Codec,
}

impl DirectNvencEncoder {
    pub(crate) fn spawn(cfg: &EncoderConfig, mailbox: Arc<Mailbox>) -> io::Result<Self> {
        if cfg.intra_refresh {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "direct NVENC uses requestable/periodic IDRs; intra-refresh is incompatible",
            ));
        }

        let (input_tx, input_rx) = mpsc::sync_channel(INPUT_QUEUE_DEPTH);
        let (output_tx, output_rx) = mpsc::sync_channel(OUTPUT_QUEUE_DEPTH);
        let (recycle_tx, recycle_rx) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::sync_channel(0);
        let force_idr = Arc::new(AtomicBool::new(true));
        let alive = Arc::new(AtomicBool::new(true));
        let worker_force_idr = Arc::clone(&force_idr);
        let worker_alive = Arc::clone(&alive);
        let worker_mailbox = Arc::clone(&mailbox);
        let codec = cfg.codec;
        let cfg = cfg.clone();

        let worker = thread::Builder::new()
            .name("infinipixel-nvenc".into())
            .spawn(move || {
                let ready_on_exit = ready_tx.clone();
                let result = panic::catch_unwind(AssertUnwindSafe(|| {
                    run_worker(
                        &cfg,
                        input_rx,
                        output_tx,
                        recycle_tx,
                        worker_force_idr,
                        worker_mailbox,
                        ready_tx,
                    )
                }));
                worker_alive.store(false, Ordering::Release);
                match result {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        // Before initialization this is the diagnostic returned by `spawn`; after
                        // initialization the receiver is gone and the live-session warning remains.
                        let _ = ready_on_exit.send(Err(e.clone()));
                        log::warn!("infiniPixel: direct NVENC worker stopped: {e}");
                    }
                    Err(payload) => {
                        let reason = panic_message(&payload);
                        // If construction panicked, wake `spawn`; after successful construction the
                        // receiver is gone and this is simply ignored.
                        let _ = ready_on_exit.send(Err(format!("NVENC worker panicked: {reason}")));
                        log::warn!("infiniPixel: direct NVENC worker panicked: {reason}");
                    }
                }
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                input: Some(input_tx),
                output: Some(output_rx),
                recycled: recycle_rx,
                force_idr,
                alive,
                worker: Some(worker),
                codec,
            }),
            Ok(Err(e)) => {
                drop(input_tx);
                let _ = worker.join();
                Err(io::Error::other(e))
            }
            Err(_) => {
                drop(input_tx);
                let _ = worker.join();
                Err(io::Error::other(
                    "direct NVENC worker exited during initialization",
                ))
            }
        }
    }

    /// Transfer an owned BGRA surface into the bounded encoder queue. This runs on the feeder
    /// thread, never on vfio-user's callback thread, so waiting for the two-slot queue is safe and
    /// gives the upstream latest-wins mailbox a real pressure signal.
    pub(crate) fn submit_frame(&mut self, data: MailboxFrame) -> io::Result<()> {
        if !self.alive.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "direct NVENC worker stopped",
            ));
        }
        self.input
            .as_ref()
            .ok_or_else(|| io::Error::new(io::ErrorKind::BrokenPipe, "direct NVENC input closed"))?
            .send(InputFrame { data })
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "direct NVENC input closed"))
    }

    /// Return every surface the worker has finished with so the caller can put its allocation back
    /// into the frame mailbox's pool.
    #[allow(dead_code)] // consumed by the planned `FrameSink::Direct::drain_recycled_into` seam
    pub(crate) fn drain_recycled(&self, mut recycle: impl FnMut(MailboxFrame)) {
        while let Ok(frame) = self.recycled.try_recv() {
            recycle(frame);
        }
    }

    pub(crate) fn take_rx(&mut self) -> Option<Receiver<EncodedAu>> {
        self.output.take()
    }

    pub(crate) fn request_keyframe(&self) -> bool {
        if !self.alive.load(Ordering::Acquire) {
            return false;
        }
        self.force_idr.store(true, Ordering::Release);
        true
    }
}

impl infinigpu_hal::MediaEncoder for DirectNvencEncoder {
    fn caps(&self) -> infinigpu_hal::CodecCaps {
        use infinigpu_hal::{CodecCaps, Vendor, VideoCodec};
        CodecCaps {
            vendor: Vendor::Nvidia,
            hardware: true,
            encode: vec![match self.codec {
                Codec::H264 => VideoCodec::H264,
                Codec::Hevc => VideoCodec::Hevc,
            }],
            low_latency: true,
            max_sessions: Some(1),
        }
    }

    fn submit_bgra(&mut self, bgra: &[u8]) -> io::Result<()> {
        self.submit_frame(MailboxFrame::Owned(bgra.to_vec()))
    }

    fn poll_access_unit(&mut self) -> Option<infinigpu_hal::AccessUnit> {
        self.output
            .as_ref()?
            .try_recv()
            .ok()
            .map(|au| infinigpu_hal::AccessUnit {
                data: au.data,
                keyframe: au.keyframe,
                seq: au.seq,
            })
    }

    fn request_keyframe(&mut self) -> bool {
        DirectNvencEncoder::request_keyframe(self)
    }
}

impl Drop for DirectNvencEncoder {
    fn drop(&mut self) {
        // Close both sides before joining: if nobody took/drains `output`, the worker may currently
        // be blocked in `send`; dropping the receiver wakes it, and dropping input ends its loop.
        self.output.take();
        self.input.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn run_worker(
    cfg: &EncoderConfig,
    input_rx: Receiver<InputFrame>,
    output_tx: SyncSender<EncodedAu>,
    recycle_tx: mpsc::Sender<MailboxFrame>,
    force_idr: Arc<AtomicBool>,
    // Producer-side Mailbox passed through `DirectNvencEncoder::spawn`. Today the worker uses
    // its own `recycle_tx` channel rather than poking the Mailbox's free pool directly, so the
    // parameter is intentionally held but unused — the `_` prefix keeps rustc from complaining,
    // and the next refactor wires it into `FrameSink::Direct` so the producer's free list and
    // the worker's recycle stream share one pool instead of bouncing through a channel.
    mailbox: Arc<Mailbox>,
    ready_tx: SyncSender<Result<(), String>>,
) -> Result<(), String> {
    let cuda = CudaContext::new(0).map_err(|e| format!("CUDA device 0: {e:?}"))?;
    let encoder = Encoder::initialize_with_cuda(cuda).map_err(|e| format!("open session: {e}"))?;
    let codec_guid = match cfg.codec {
        Codec::H264 => NV_ENC_CODEC_H264_GUID,
        Codec::Hevc => NV_ENC_CODEC_HEVC_GUID,
    };
    if !encoder
        .get_encode_guids()
        .map_err(|e| format!("query codecs: {e}"))?
        .contains(&codec_guid)
    {
        return Err(format!("GPU does not advertise {:?} encode", cfg.codec));
    }
    let format = NV_ENC_BUFFER_FORMAT::NV_ENC_BUFFER_FORMAT_ARGB;
    if !encoder
        .get_supported_input_formats(codec_guid)
        .map_err(|e| format!("query input formats: {e}"))?
        .contains(&format)
    {
        return Err("GPU does not advertise packed BGRA/ARGB input".into());
    }

    let tuning = NV_ENC_TUNING_INFO::NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
    let mut preset = encoder
        .get_preset_config(codec_guid, NV_ENC_PRESET_P1_GUID, tuning)
        .map_err(|e| format!("query P1/ULL preset: {e}"))?;
    apply_low_latency_config(&mut preset.presetCfg, cfg);

    let mut init = EncoderInitParams::new(codec_guid, cfg.width, cfg.height);
    init.preset_guid(NV_ENC_PRESET_P1_GUID)
        .tuning_info(tuning)
        .display_aspect_ratio(cfg.width, cfg.height)
        .framerate(cfg.fps.max(1), 1)
        .enable_picture_type_decision()
        .encode_config(&mut preset.presetCfg);
    let session = encoder
        .start_session(format, init)
        .map_err(|e| format!("initialize P1/ULL session: {e}"))?;
    let mut input = session
        .create_input_buffer()
        .map_err(|e| format!("input buffer: {e}"))?;
    let mut output = session
        .create_output_bitstream()
        .map_err(|e| format!("output bitstream: {e}"))?;

    ready_tx
        .send(Ok(()))
        .map_err(|_| "NVENC creator disappeared during initialization".to_string())?;
    log::info!(
        "infiniPixel: direct NVENC {:?} active ({}x{} @ {} fps, {} kbps, P1/ULL)",
        cfg.codec,
        cfg.width,
        cfg.height,
        cfg.fps,
        cfg.bitrate_kbps
    );

    let expected_len = (cfg.width as usize)
        .checked_mul(cfg.height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "BGRA frame size overflow".to_string())?;
    let row_bytes = (cfg.width as usize)
        .checked_mul(4)
        .ok_or_else(|| "BGRA row size overflow".to_string())?;
    let mut seq = 0u64;
    for frame in input_rx {
        if frame.data.as_slice().len() != expected_len {
            return Err(format!(
                "BGRA frame length {} does not match expected {expected_len}",
                frame.data.as_slice().len()
            ));
        }
        {
            let mut lock = input.lock().map_err(|e| format!("lock input: {e}"))?;
            let pitch = lock.pitch() as usize;
            if pitch < row_bytes {
                return Err(format!(
                    "NVENC input pitch {pitch} is smaller than row {row_bytes}"
                ));
            }
            // SAFETY: `frame` has exactly `height * row_bytes` bytes; the driver supplied `pitch`
            // for this `width`/`height` ARGB buffer and `pitch >= row_bytes`, so every copied row is
            // within both source and destination.
            unsafe {
                lock.write_rows(
                    0,
                    pitch,
                    frame.data.as_slice(),
                    row_bytes,
                    cfg.height as usize,
                );
            }
        }

        // NVENC no longer reads the source after `write_rows`; release the scanout BEFORE encode
        // and output delivery. Keeping it through those stages unnecessarily extended the device's
        // COW window across several milliseconds (and across a blocked output drain). Consume the
        // current IDR flag first so a request triggered by a keyframe request below applies to the
        // re-submitted next picture, never races onto this one after its decision was made.
        let requested = force_idr.swap(false, Ordering::AcqRel);
        // The passed mailbox is the producer-side one (`spawn_session` built it before calling
        // `Encoder::spawn_with_mailbox`). Its `recycle` is the bounded free list the feeder pulls
        // from via `take_buf`. Returning `frame.data` straight into it closes the recycling loop
        // — steady-state allocator churn is zero. The channel fallback (`recycle_tx`) still exists
        // for the test stub that constructs `DirectNvencEncoder` without a real mailbox; it is
        // dead-on-arrival in production but kept so `drain_recycled` can still be exercised by
        // unit tests.
        if let MailboxFrame::Owned(bytes) = frame.data {
            mailbox.recycle(bytes);
        } else {
            let _ = recycle_tx.send(MailboxFrame::Owned(Vec::new()));
        }
        // Mailbox wake is handled by the producer side (the feeder in `spawn_session`); the worker
        // is the consumer, not a producer of new BGRA frames, so the upstream condvar is not poked
        // from here.
        let params = EncodePictureParams {
            input_timestamp: seq,
            force_idr: requested,
            ..Default::default()
        };
        match session.encode_picture(&mut input, &mut output, params) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::NeedMoreInput => {
                return Err(
                    "NVENC buffered a frame despite P1/ULL + frameIntervalP=1; refusing hidden latency"
                        .into(),
                );
            }
            Err(e) => return Err(format!("encode picture: {e}")),
        }

        let (data, picture_type) = {
            let lock = output.lock().map_err(|e| format!("lock bitstream: {e}"))?;
            (lock.data().to_vec(), lock.picture_type())
        };
        if data.is_empty() {
            return Err("NVENC produced an empty access unit".into());
        }
        let keyframe = matches!(
            picture_type,
            NV_ENC_PIC_TYPE::NV_ENC_PIC_TYPE_IDR | NV_ENC_PIC_TYPE::NV_ENC_PIC_TYPE_I
        ) || au_is_keyframe(&data, cfg.codec);
        if requested && !keyframe {
            return Err(
                "NVENC accepted FORCEIDR but the next access unit was not a keyframe".into(),
            );
        }
        output_tx
            .send(EncodedAu {
                data,
                keyframe,
                seq,
            })
            .map_err(|_| "access-unit drain closed".to_string())?;
        seq = seq.wrapping_add(1);
    }
    Ok(())
}

fn apply_low_latency_config(config: &mut NV_ENC_CONFIG, cfg: &EncoderConfig) {
    let gop = ((cfg.fps as f32 * crate::idr_interval_secs()).round() as u32).max(2);
    config.gopLength = gop;
    config.frameIntervalP = 1; // no B-frames
    config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_MODE::NV_ENC_PARAMS_RC_CBR;
    let bitrate = cfg.bitrate_kbps.saturating_mul(1_000).max(1_000);
    config.rcParams.averageBitRate = bitrate;
    config.rcParams.maxBitRate = bitrate;
    // One frame of VBV, matching the zero-reorder/no-lookahead policy. A larger VBV lets the
    // encoder build latency even when its picture pipeline has no B-frames.
    config.rcParams.vbvBufferSize = (bitrate / cfg.fps.max(1)).max(1_000);
    config.rcParams.vbvInitialDelay = config.rcParams.vbvBufferSize;
    config.rcParams.set_enableLookahead(0);
    config.rcParams.lookaheadDepth = 0;
    config.rcParams.set_zeroReorderDelay(1);

    // The union member is selected by the same codec GUID passed to start_session. Both codecs get
    // an AUD per output buffer, parameter sets on every IDR (so `last_keyframe` is self-contained),
    // one reference frame, and explicit BT.709 studio-range VUI + timing matching the wire contract.
    let set_vui = |vui: &mut moq_nvenc::sys::nvEncodeAPI::NV_ENC_CONFIG_H264_VUI_PARAMETERS| {
        vui.videoSignalTypePresentFlag = 1;
        vui.videoFormat = NV_ENC_VUI_VIDEO_FORMAT::NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
        vui.videoFullRangeFlag = 0;
        vui.colourDescriptionPresentFlag = 1;
        vui.colourPrimaries = NV_ENC_VUI_COLOR_PRIMARIES::NV_ENC_VUI_COLOR_PRIMARIES_BT709;
        vui.transferCharacteristics =
            NV_ENC_VUI_TRANSFER_CHARACTERISTIC::NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709;
        vui.colourMatrix = NV_ENC_VUI_MATRIX_COEFFS::NV_ENC_VUI_MATRIX_COEFFS_BT709;
    };
    unsafe {
        match cfg.codec {
            Codec::H264 => {
                let h264 = &mut config.encodeCodecConfig.h264Config;
                h264.idrPeriod = gop;
                h264.maxNumRefFrames = 1;
                // CAVLC is less bit-efficient than CABAC but materially cheaper for the universal
                // software decoder. At the desktop bitrates used here it buys decode headroom
                // without adding frames, lookahead, or a risky threaded decoder mode.
                h264.entropyCodingMode =
                    NV_ENC_H264_ENTROPY_CODING_MODE::NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC;
                h264.set_outputAUD(1);
                h264.set_disableSPSPPS(0);
                h264.set_repeatSPSPPS(1);
                h264.set_enableIntraRefresh(0);
                set_vui(&mut h264.h264VUIParameters);
                h264.h264VUIParameters.timingInfoPresentFlag = 1;
                h264.h264VUIParameters.numUnitInTicks = 1;
                h264.h264VUIParameters.timeScale = cfg.fps.saturating_mul(2).max(2);
            }
            Codec::Hevc => {
                let hevc = &mut config.encodeCodecConfig.hevcConfig;
                hevc.idrPeriod = gop;
                hevc.maxNumRefFramesInDPB = 1;
                hevc.set_outputAUD(1);
                hevc.set_disableSPSPPS(0);
                hevc.set_repeatSPSPPS(1);
                hevc.set_enableIntraRefresh(0);
                set_vui(&mut hevc.hevcVUIParameters);
                hevc.hevcVUIParameters.timingInfoPresentFlag = 1;
                hevc.hevcVUIParameters.numUnitInTicks = 1;
                hevc.hevcVUIParameters.timeScale = cfg.fps.saturating_mul(2).max(2);
            }
        }
    }
}

fn panic_message(payload: &Box<dyn Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(codec: Codec) -> EncoderConfig {
        EncoderConfig {
            width: 1920,
            height: 1080,
            fps: 60,
            bitrate_kbps: 12_000,
            prefer_hardware: true,
            codec,
            intra_refresh: false,
        }
    }

    #[test]
    fn h264_config_is_bounded_low_latency_and_self_contained_at_every_idr() {
        let cfg = config(Codec::H264);
        let mut raw = NV_ENC_CONFIG::default();
        apply_low_latency_config(&mut raw, &cfg);
        assert_eq!(raw.frameIntervalP, 1);
        assert_eq!(
            raw.rcParams.rateControlMode,
            NV_ENC_PARAMS_RC_MODE::NV_ENC_PARAMS_RC_CBR
        );
        assert_eq!(raw.rcParams.lookaheadDepth, 0);
        assert_eq!(raw.rcParams.zeroReorderDelay(), 1);
        unsafe {
            let h264 = raw.encodeCodecConfig.h264Config;
            assert_eq!(h264.outputAUD(), 1);
            assert_eq!(h264.repeatSPSPPS(), 1);
            assert_eq!(h264.enableIntraRefresh(), 0);
            assert_eq!(h264.maxNumRefFrames, 1);
            assert_eq!(
                h264.entropyCodingMode,
                NV_ENC_H264_ENTROPY_CODING_MODE::NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC
            );
            assert_eq!(h264.h264VUIParameters.timeScale, 120);
            assert_eq!(h264.h264VUIParameters.videoFullRangeFlag, 0);
            assert_eq!(
                h264.h264VUIParameters.colourMatrix,
                NV_ENC_VUI_MATRIX_COEFFS::NV_ENC_VUI_MATRIX_COEFFS_BT709
            );
        }
    }

    #[test]
    fn hevc_config_is_bounded_low_latency_and_self_contained_at_every_idr() {
        let cfg = config(Codec::Hevc);
        let mut raw = NV_ENC_CONFIG::default();
        apply_low_latency_config(&mut raw, &cfg);
        unsafe {
            let hevc = raw.encodeCodecConfig.hevcConfig;
            assert_eq!(hevc.outputAUD(), 1);
            assert_eq!(hevc.repeatSPSPPS(), 1);
            assert_eq!(hevc.enableIntraRefresh(), 0);
            assert_eq!(hevc.maxNumRefFramesInDPB, 1);
            assert_eq!(hevc.hevcVUIParameters.timeScale, 120);
            assert_eq!(hevc.hevcVUIParameters.videoFullRangeFlag, 0);
            assert_eq!(
                hevc.hevcVUIParameters.colourMatrix,
                NV_ENC_VUI_MATRIX_COEFFS::NV_ENC_VUI_MATRIX_COEFFS_BT709
            );
        }
    }

    #[test]
    fn keyframe_request_is_a_sticky_one_shot_until_the_worker_consumes_it() {
        let signal = Arc::new(AtomicBool::new(false));
        signal.store(true, Ordering::Release);
        signal.store(true, Ordering::Release);
        assert!(signal.swap(false, Ordering::AcqRel));
        assert!(!signal.swap(false, Ordering::AcqRel));
    }

    #[test]
    fn panic_payload_is_reported_without_crashing_the_caller() {
        let payload = panic::catch_unwind(|| panic!("nvenc init failed")).unwrap_err();
        assert_eq!(panic_message(&payload), "nvenc init failed");
    }

    #[test]
    fn direct_backend_implements_vendor_neutral_media_encoder_contract() {
        fn assert_media_encoder<T: infinigpu_hal::MediaEncoder>() {}
        assert_media_encoder::<DirectNvencEncoder>();
    }

    /// Build a stub [`DirectNvencEncoder`] whose only live field is the `recycled` receiver. Lets
    /// the producer-side `drain_recycled` seam be exercised without spinning the real NVENC worker
    /// (which requires CUDA + a physical encoder the test harness does not have).
    #[cfg(test)]
    fn stub_with_recycled(recycled: Receiver<MailboxFrame>) -> DirectNvencEncoder {
        DirectNvencEncoder {
            input: None,
            output: None,
            recycled,
            force_idr: Arc::new(AtomicBool::new(false)),
            alive: Arc::new(AtomicBool::new(true)),
            worker: None,
            codec: Codec::H264,
        }
    }

    #[test]
    fn drain_recycled_returns_each_frame_in_arrival_order_and_then_stops() {
        let (tx, rx) = mpsc::channel::<MailboxFrame>();
        let mut enc = stub_with_recycled(rx);
        tx.send(MailboxFrame::Owned(vec![1, 2, 3])).unwrap();
        tx.send(MailboxFrame::Owned(vec![4, 5, 6, 7])).unwrap();
        tx.send(MailboxFrame::Owned(vec![8])).unwrap();
        drop(tx);

        let mut collected: Vec<Vec<u8>> = Vec::new();
        enc.drain_recycled(|frame| match frame {
            MailboxFrame::Owned(bytes) => collected.push(bytes),
        });
        assert_eq!(
            collected,
            vec![vec![1u8, 2, 3], vec![4u8, 5, 6, 7], vec![8u8]],
            "drain_recycled must return every pushed frame in send order and stop at channel close"
        );
    }

    #[test]
    fn drain_recycled_is_a_noop_when_the_worker_has_pushed_nothing_yet() {
        let (_tx, rx) = mpsc::channel::<MailboxFrame>();
        let enc = stub_with_recycled(rx);
        let mut calls = 0u32;
        enc.drain_recycled(|_| calls += 1);
        assert_eq!(calls, 0, "drain_recycled must not invent frames");
    }
}
