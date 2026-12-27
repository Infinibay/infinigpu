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

#[test]
fn cuda_fatal_error_classification_covers_xid31_poison_codes() {
    use super::cuda_ffi::{
        is_cuda_ctx_fatal_error, CUDA_ERROR_CONTEXT_IS_DESTROYED, CUDA_ERROR_ILLEGAL_ADDRESS,
        CUDA_ERROR_LAUNCH_FAILED, CUDA_ERROR_NOT_READY, CUDA_SUCCESS,
    };
    assert!(is_cuda_ctx_fatal_error(CUDA_ERROR_ILLEGAL_ADDRESS));
    assert!(is_cuda_ctx_fatal_error(CUDA_ERROR_LAUNCH_FAILED));
    assert!(is_cuda_ctx_fatal_error(CUDA_ERROR_CONTEXT_IS_DESTROYED));
    assert!(!is_cuda_ctx_fatal_error(CUDA_SUCCESS));
    assert!(!is_cuda_ctx_fatal_error(CUDA_ERROR_NOT_READY));
}

/// Live-GPU stress test simulating rapid fullscreen `1080p (CUDAARRAY)` <-> `720p (PTX->NV12)`
/// swapchain resize/destroy cycles (mirroring `vk_wsi_swapchain_present --stream-stress`).
///
/// Verifies:
/// 1. `CachedArrayRegistration` holds strong `Arc<CudaImportedImage>` ownership so `CUarray`s are
///    NEVER destroyed before `nvEncUnregisterResource`.
/// 2. `needs_array_cache_maintenance` + `maintain_array_cache_for_handle` drains `io_stream`,
///    unregisters aborted/superseded swapchains, and releases all `Arc<CudaImportedImage>`s
///    promptly with zero VRAM leaks.
/// 3. `CudaGpuContext::drain_stream_bounded` drains both `gpu.stream` and `recovery_stream`.
/// 4. Zero CUDA context poisoning across 16 rapid resize/destroy generations.
#[test]
fn live_gpu_swapchain_resize_destroy_zero_uaf_and_strong_array_ownership() {
    let Ok(gpu) = CudaGpuContext::retain(0, None, None).map(Arc::new) else {
        eprintln!(
            "Skipping live_gpu_swapchain_resize_destroy_zero_uaf_and_strong_array_ownership: no CUDA GPU"
        );
        return;
    };

    assert!(gpu.drain_gpu_stream_bounded(Duration::from_millis(100)));
    assert!(gpu.drain_recovery_stream_bounded(Duration::from_millis(100)));

    let mut enc = match CudaDirectNvenc::new(
        Arc::clone(&gpu),
        1920,
        1080,
        60,
        VideoCodec::H264,
        15_000,
        None,
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("Skipping live resize/destroy stress test: NVENC init unavailable ({e})");
            return;
        }
    };

    let bgra_1080 = vec![0x77u8; 1920 * 1080 * 4];
    let bgra_720 = vec![0x44u8; 1280 * 720 * 4];
    let stop = AtomicBool::new(false);
    let mut out = Vec::new();
    let mut retired_weaks = Vec::new();

    for gen in 1u64..=16 {
        let is_1080 = gen % 2 == 1;
        let (w, h, pixels) = if is_1080 {
            (1920u32, 1080u32, &bgra_1080[..])
        } else {
            (1280u32, 720u32, &bgra_720[..])
        };
        let aborted = Arc::new(AtomicBool::new(false));
        let timeouts = Arc::new(AtomicU32::new(0));
        let mut imgs = Vec::with_capacity(3);
        for _ in 0..3 {
            let img = Arc::new(
                CudaImportedImage::from_host_pixels_for_test(
                    Arc::clone(&gpu),
                    w,
                    h,
                    CudaImageFormat::Rgba8,
                    pixels,
                )
                .expect("create swapchain CUarray"),
            );
            imgs.push(img);
        }

        // Encode 6 frames (2 full swapchain rotations) per generation, exercising
        // `maintain_array_cache_for_handle` just like `server.rs`.
        for f in 0..6 {
            let img = Arc::clone(&imgs[f % 3]);
            let handle = GpuFrameHandle::new_cuda(
                img,
                None,
                (42, gen),
                w,
                h,
                37,
                0,
                0,
                0,
                Arc::clone(&aborted),
                Arc::clone(&timeouts),
            );
            if enc.needs_array_cache_maintenance(&handle) {
                handle.release_gpu_timeline();
                enc.maintain_array_cache_for_handle(&handle);
            }
            let meta = enc
                .encode_gpu_frame_into(&handle, f == 0, false, &stop, &mut out)
                .expect("encode swapchain frame");
            assert!(!out.is_empty());
            assert!(meta.using_nvenc);
        }

        // Keepalive encode on the last frame (safe for both 1:1 and PTX paths).
        {
            let handle = GpuFrameHandle::new_cuda(
                Arc::clone(&imgs[0]),
                None,
                (42, gen),
                w,
                h,
                37,
                0,
                0,
                0,
                Arc::clone(&aborted),
                Arc::clone(&timeouts),
            );
            enc.encode_gpu_frame_into(&handle, false, true, &stop, &mut out)
                .expect("keepalive encode");
        }

        // Simulate `UnregisterSurface`: flip `aborted` and drop all registry references.
        // For 1080p direct-array surfaces, `enc.array_cache` MUST still hold a strong ref until
        // `prune_stale_array_cache` drains `io_stream` and calls `nvEncUnregisterResource`.
        aborted.store(true, Ordering::Release);
        for img in imgs.drain(..) {
            retired_weaks.push(Arc::downgrade(&img));
            drop(img);
        }

        // Aborted handles must never be registered into `array_cache`.
        let dead_img = Arc::new(
            CudaImportedImage::from_host_pixels_for_test(
                Arc::clone(&gpu),
                1920,
                1080,
                CudaImageFormat::Rgba8,
                &bgra_1080,
            )
            .expect("create dead probe CUarray"),
        );
        let aborted_handle = GpuFrameHandle::new_cuda(
            dead_img,
            None,
            (42, gen),
            1920,
            1080,
            37,
            0,
            0,
            0,
            Arc::clone(&aborted),
            Arc::clone(&timeouts),
        );
        assert!(
            !enc.needs_array_registration(&aborted_handle),
            "aborted surface must not request CUarray registration"
        );
        assert!(
            !gpu.is_poisoned(),
            "CUDA context poisoned at swapchain gen {gen}"
        );
    }

    // Transition back to desktop: prune remaining cached arrays and wait briefly for reaper.
    enc.prune_stale_array_cache(None);
    let deadline = Instant::now() + Duration::from_secs(2);
    while retired_weaks.iter().any(|w| w.strong_count() > 0) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(
        retired_weaks.iter().all(|w| w.strong_count() == 0),
        "all retired swapchain CudaImportedImages must be unregistered and freed cleanly"
    );
    assert!(!gpu.is_poisoned());

    // Verify poisoned context guard invalidates `matches_config` and fast-fails encoding.
    gpu.mark_poisoned(700, "synthetic_test");
    assert!(enc.is_context_poisoned());
    assert!(!enc.matches_config(gpu.device, 1920, 1080, 60, VideoCodec::H264));
}
