//! Unit and live-GPU resilience tests for bounded CUDA render-wait timeouts, shutdown/surface
//! abort cancellation, dedicated CUDA context isolation, and non-wedging HPRS teardown.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use infinigpu_proto::VideoCodec;

use super::cuda_ext::{
    poll_render_ready, CudaGpuContext, CudaImageFormat, CudaImportedImage, GpuFrameHandle,
    RenderWaitOutcome, CUDA_SUCCESS, CU_EVENT_BLOCKING_SYNC, CU_EVENT_DISABLE_TIMING,
};
use super::cuda_nvenc::CudaDirectNvenc;
use super::direct_encoder::drain_cuda_event_bounded;

#[test]
fn poll_render_ready_returns_ready_immediately() {
    let stop = AtomicBool::new(false);
    let aborted = AtomicBool::new(false);
    let polls = AtomicUsize::new(0);
    let t0 = Instant::now();
    let out = poll_render_ready(
        || {
            polls.fetch_add(1, Ordering::Relaxed);
            Ok(true)
        },
        Duration::from_secs(5),
        &stop,
        &aborted,
    );
    assert_eq!(out, RenderWaitOutcome::Ready);
    assert_eq!(polls.load(Ordering::Relaxed), 1);
    assert!(
        t0.elapsed() < Duration::from_millis(50),
        "ready frame should not sleep"
    );
}

#[test]
fn poll_render_ready_times_out_bounded_on_unsignaled_semaphore() {
    let stop = AtomicBool::new(false);
    let aborted = AtomicBool::new(false);
    let t0 = Instant::now();
    let out = poll_render_ready(|| Ok(false), Duration::from_millis(25), &stop, &aborted);
    let elapsed = t0.elapsed();
    assert_eq!(out, RenderWaitOutcome::TimedOut);
    assert!(
        elapsed >= Duration::from_millis(20) && elapsed < Duration::from_millis(200),
        "expected bounded ~25ms timeout, got {elapsed:?}"
    );
}

#[test]
fn poll_render_ready_aborts_promptly_on_viewer_stop() {
    let stop = Arc::new(AtomicBool::new(false));
    let aborted = AtomicBool::new(false);
    let stop_bg = Arc::clone(&stop);
    let trigger = thread::spawn(move || {
        thread::sleep(Duration::from_millis(12));
        stop_bg.store(true, Ordering::Release);
    });
    let t0 = Instant::now();
    let out = poll_render_ready(|| Ok(false), Duration::from_secs(5), &stop, &aborted);
    let elapsed = t0.elapsed();
    let _ = trigger.join();
    assert_eq!(out, RenderWaitOutcome::Aborted);
    assert!(
        elapsed < Duration::from_millis(200),
        "viewer stop should abort render-wait immediately, got {elapsed:?}"
    );
}

#[test]
fn poll_render_ready_aborts_promptly_on_surface_unregister() {
    let stop = AtomicBool::new(false);
    let aborted = Arc::new(AtomicBool::new(false));
    let aborted_bg = Arc::clone(&aborted);
    let trigger = thread::spawn(move || {
        thread::sleep(Duration::from_millis(12));
        aborted_bg.store(true, Ordering::Release);
    });
    let t0 = Instant::now();
    let out = poll_render_ready(|| Ok(false), Duration::from_secs(5), &stop, &aborted);
    let elapsed = t0.elapsed();
    let _ = trigger.join();
    assert_eq!(out, RenderWaitOutcome::Aborted);
    assert!(
        elapsed < Duration::from_millis(200),
        "surface unregister should abort render-wait immediately, got {elapsed:?}"
    );
}

#[test]
fn poll_render_ready_aborts_on_driver_query_error() {
    let stop = AtomicBool::new(false);
    let aborted = AtomicBool::new(false);
    let out = poll_render_ready(
        || Err("CUDA_ERROR_INVALID_HANDLE".to_string()),
        Duration::from_secs(5),
        &stop,
        &aborted,
    );
    assert_eq!(out, RenderWaitOutcome::Aborted);
}

#[test]
fn live_gpu_dedicated_ctx_and_aborted_handle_fast_fail() {
    let Ok(gpu) = CudaGpuContext::retain(0, None, None).map(Arc::new) else {
        eprintln!("Skipping live_gpu_dedicated_ctx_and_aborted_handle_fast_fail: no CUDA GPU");
        return;
    };
    assert!(
        gpu.uses_dedicated_context(),
        "HPRS should isolate its CUDA context via cuCtxCreate_v2(CU_CTX_SCHED_BLOCKING_SYNC)"
    );
    assert!(!gpu.recovery_stream_raw().is_null());

    // Verify bounded event query drains a recorded event on the dedicated context cleanly.
    let ev = gpu.with_ctx(|lib| unsafe {
        let mut ev = std::ptr::null_mut();
        if let (Some(create), Some(record)) = (lib.cu_event_create, lib.cu_event_record) {
            if create(&mut ev, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING) == CUDA_SUCCESS {
                assert_eq!(record(ev, gpu.stream_raw()), CUDA_SUCCESS);
            }
        }
        ev
    });
    if !ev.is_null() {
        let never = AtomicBool::new(false);
        assert_eq!(
            drain_cuda_event_bounded(&gpu, ev, Duration::from_millis(50), &never, &never),
            RenderWaitOutcome::Ready
        );
        gpu.with_ctx(|lib| unsafe {
            if let Some(destroy) = lib.cu_event_destroy {
                let _ = destroy(ev);
            }
        });
    }

    // Verify an already-aborted handle fails immediately in CudaDirectNvenc without hanging.
    let bgra = vec![128u8; 640 * 360 * 4];
    let img = Arc::new(
        CudaImportedImage::from_host_pixels_for_test(
            Arc::clone(&gpu),
            640,
            360,
            CudaImageFormat::Bgra8,
            &bgra,
        )
        .expect("create 360p CUarray"),
    );
    let surface_aborted = Arc::new(AtomicBool::new(true));
    let handle = GpuFrameHandle::new_cuda(
        img,
        None,
        (99, 1),
        640,
        360,
        44,
        0,
        10,
        11,
        surface_aborted,
        Arc::new(AtomicU32::new(0)),
    );
    let Ok(mut enc) = CudaDirectNvenc::new(
        Arc::clone(&gpu),
        640,
        360,
        60,
        VideoCodec::H264,
        4_000,
        None,
    ) else {
        return;
    };
    let stop = AtomicBool::new(false);
    let mut out = Vec::new();
    let err = enc
        .encode_gpu_frame_into(&handle, true, false, &stop, &mut out)
        .expect_err("aborted handle must fail immediately");
    assert!(
        err.to_string().contains("aborted"),
        "unexpected error: {err}"
    );
}

#[test]
fn render_wait_timeout_config_exceeds_shader_compile_and_stays_below_lease() {
    use super::cuda_ext::{MAX_CONSECUTIVE_RENDER_TIMEOUTS, RENDER_WAIT_TIMEOUT};
    use crate::frame_arbiter::HPRS_OVERRIDE_LEASE;
    const {
        assert!(RENDER_WAIT_TIMEOUT.as_secs() >= 5);
        assert!(RENDER_WAIT_TIMEOUT.as_secs() < HPRS_OVERRIDE_LEASE.as_secs());
        assert!(MAX_CONSECUTIVE_RENDER_TIMEOUTS >= 2);
    }
}
