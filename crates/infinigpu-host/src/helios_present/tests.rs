//! Unit and live-GPU integration tests for HPRS wire codecs, `SOCK_SEQPACKET` + `SCM_RIGHTS`,
//! `FrameSourceArbiter`, RAII `GpuFrameHandle` drop-signal semantics, PTX 7.0 conversion,
//! and 0-PCIe GPU-resident `CudaDirectNvenc` (both 1:1 `CUDAARRAY` and cross-res `NV12`).

use std::mem::size_of;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use infinigpu_proto::VideoCodec;

use crate::frame_arbiter::{FramePayload, FrameSourceArbiter, HPRS_OVERRIDE_LEASE};
use crate::nvenc_encoder::{ExternalFrameSlot, FramePixelFormat};

use super::cuda_ext::{
    CuDevicePtr, CudaGpuContext, CudaImageFormat, CudaImportedImage, CudaMemcpy2d, GpuFrameHandle,
    CUDA_SUCCESS, CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST,
};
use super::cuda_nvenc::CudaDirectNvenc;
use super::direct_encoder::GpuDirectEncoder;
use super::registry::HeliosPresentRegistry;
use super::server::HeliosPresentServer;
use super::wire::*;

fn fnv1a_64_test(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn connect_test_client(path: &Path) -> OwnedFd {
    let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    let bytes = path.as_os_str().as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        addr.sun_path[i] = b as libc::c_char;
    }
    let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC, 0) };
    assert!(fd >= 0);
    let rc = unsafe {
        libc::connect(
            fd,
            (&addr as *const libc::sockaddr_un).cast(),
            size_of::<libc::sockaddr_un>() as libc::socklen_t,
        )
    };
    assert_eq!(rc, 0, "connect failed: {}", std::io::Error::last_os_error());
    unsafe { OwnedFd::from_raw_fd(fd) }
}

fn send_with_fds(sock: RawFd, payload: &[u8], fds: &[RawFd]) {
    let mut iov = libc::iovec {
        iov_base: payload.as_ptr() as *mut libc::c_void,
        iov_len: payload.len(),
    };
    #[repr(C, align(8))]
    struct Cmsg([u8; 64]);
    let mut cmsg_buf = Cmsg([0u8; 64]);
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    if !fds.is_empty() {
        let data_bytes = std::mem::size_of_val(fds);
        msg.msg_control = cmsg_buf.0.as_mut_ptr().cast();
        msg.msg_controllen = unsafe { libc::CMSG_SPACE(data_bytes as u32) as _ };
        unsafe {
            let cmsg = libc::CMSG_FIRSTHDR(&msg);
            (*cmsg).cmsg_level = libc::SOL_SOCKET;
            (*cmsg).cmsg_type = libc::SCM_RIGHTS;
            (*cmsg).cmsg_len = libc::CMSG_LEN(data_bytes as u32) as _;
            std::ptr::copy_nonoverlapping(
                fds.as_ptr().cast::<u8>(),
                libc::CMSG_DATA(cmsg),
                data_bytes,
            );
        }
    }
    let n = unsafe { libc::sendmsg(sock, &msg, libc::MSG_NOSIGNAL) };
    assert_eq!(n as usize, payload.len());
}

fn recv_ack(sock: RawFd) -> PresentAck {
    let mut buf = [0u8; PresentAck::SIZE];
    let n = unsafe { libc::recv(sock, buf.as_mut_ptr().cast(), buf.len(), 0) };
    assert_eq!(n as usize, PresentAck::SIZE);
    PresentAck::from_le_bytes(&buf).expect("valid PresentAck")
}

#[test]
fn wire_structs_roundtrip_and_demote_flag() {
    let mut vm_id = [0u8; 64];
    let s = b"vm-test-123";
    vm_id[..s.len()].copy_from_slice(s);
    let uuid = [
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
        0x01,
    ];
    let reg = RegisterSwapchainImage {
        magic: HELIOS_PRESENT_MAGIC,
        msg_type: HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
        flags: REG_FLAG_OPAQUE_FD | REG_FLAG_HAS_TIMELINE_SEM | REG_FLAG_HAS_DEVICE_UUID,
        vm_id_hash: fnv1a_64_test("vm-test-123"),
        vm_id,
        surface_id: 7,
        image_index: 2,
        width: 2560,
        height: 1440,
        vk_format: 97, // R16G16B16A16_SFLOAT
        drm_fourcc: 0x3432_5241,
        _pad_fourcc: 0,
        drm_modifier: 0x0300_0000_0000_0014,
        stride: 10240,
        plane_count: 1,
        _pad_stride: [0; 3],
        offset: 0,
        allocation_size: 16 * 1024 * 1024,
        memory_type_index: 0,
        gpu_index: 1,
        device_uuid: uuid,
    };
    let bytes = reg.to_le_bytes();
    assert_eq!(bytes.len(), RegisterSwapchainImage::SIZE);
    assert_eq!(RegisterSwapchainImage::SIZE, 168);
    let dec = RegisterSwapchainImage::from_le_bytes(&bytes).unwrap();
    assert_eq!(dec.vm_id_str(), "vm-test-123");
    assert_eq!(dec.width, 2560);
    assert_eq!(dec.height, 1440);
    assert_eq!(dec.vk_format, 97);
    assert_eq!(dec.device_uuid_opt(), Some(uuid));
    assert_eq!(dec.extra_planes_offset(), 168);

    // Legacy 152-byte packet (without REG_FLAG_HAS_DEVICE_UUID) must still decode cleanly.
    let mut legacy = bytes[..RegisterSwapchainImage::LEGACY_SIZE].to_vec();
    let legacy_flags = (REG_FLAG_OPAQUE_FD | REG_FLAG_HAS_TIMELINE_SEM).to_le_bytes();
    legacy[6..8].copy_from_slice(&legacy_flags);
    let dec_legacy = RegisterSwapchainImage::from_le_bytes(&legacy).unwrap();
    assert_eq!(dec_legacy.device_uuid_opt(), None);
    assert_eq!(dec_legacy.extra_planes_offset(), 152);

    let ps = PresentSlot {
        magic: HELIOS_PRESENT_MAGIC,
        msg_type: HPRS_MSG_PRESENT_SLOT,
        flags: PRESENT_FLAG_FORCE_IDR | PRESENT_FLAG_DEMOTE_DESKTOP,
        vm_id_hash: reg.vm_id_hash,
        surface_id: 7,
        image_index: 2,
        reserved: 0,
        wait_timeline_value: 100,
        signal_timeline_value: 101,
        present_id: 42,
        guest_submit_ns: 9999,
    };
    let pdec = PresentSlot::from_le_bytes(&ps.to_le_bytes()).unwrap();
    assert_eq!(pdec.present_id, 42);
    assert_ne!(pdec.flags & PRESENT_FLAG_DEMOTE_DESKTOP, 0);
}

#[test]
fn hdr_and_sdr_vk_format_mapping() {
    assert_eq!(
        CudaImageFormat::from_vk_format(44),
        Some(CudaImageFormat::Bgra8)
    );
    assert_eq!(
        CudaImageFormat::from_vk_format(50),
        Some(CudaImageFormat::Bgra8)
    );
    assert_eq!(
        CudaImageFormat::from_vk_format(37),
        Some(CudaImageFormat::Rgba8)
    );
    assert_eq!(
        CudaImageFormat::from_vk_format(43),
        Some(CudaImageFormat::Rgba8)
    );
    assert_eq!(
        CudaImageFormat::from_vk_format(64),
        Some(CudaImageFormat::Rgb10A2)
    );
    assert_eq!(
        CudaImageFormat::from_vk_format(97),
        Some(CudaImageFormat::Rgba16F)
    );
    assert_eq!(CudaImageFormat::from_vk_format(0), None);

    assert!(CudaImageFormat::Bgra8.supports_direct_nvenc_cuda_array());
    assert!(CudaImageFormat::Rgba8.supports_direct_nvenc_cuda_array());
    assert!(!CudaImageFormat::Rgb10A2.supports_direct_nvenc_cuda_array());
    assert!(!CudaImageFormat::Rgba16F.supports_direct_nvenc_cuda_array());
}

#[test]
fn gpu_frame_handle_raii_signals_exactly_once_on_drop_and_coalesce() {
    let calls: Arc<Mutex<Vec<(u64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    let c1 = Arc::clone(&calls);
    let h1 = Arc::new(GpuFrameHandle::new_test_hook(
        (1, 10),
        1920,
        1080,
        10,
        11,
        Arc::new(move |w, s| c1.lock().unwrap().push((w, s))),
    ));
    let c2 = Arc::clone(&calls);
    let h2 = Arc::new(GpuFrameHandle::new_test_hook(
        (1, 10),
        1920,
        1080,
        20,
        21,
        Arc::new(move |w, s| c2.lock().unwrap().push((w, s))),
    ));

    let slot = ExternalFrameSlot::default();
    slot.push_hprs_gpu_frame(h1, false);
    assert!(calls.lock().unwrap().is_empty());

    // Coalescing h1 with h2 must drop h1 and signal (10, 11) immediately.
    slot.push_hprs_gpu_frame(h2, false);
    assert_eq!(*calls.lock().unwrap(), vec![(10, 11)]);

    // Marking h2 signaled via mark_signaled() prevents duplicate signal on release/drop.
    if let Some((_, FramePayload::GpuDirect(active))) =
        slot.wait_for_payload(0, Duration::from_millis(10))
    {
        active.mark_signaled();
    } else {
        panic!("expected GpuDirect payload");
    }
    slot.release_hprs_override(Some((1, 10)));
    assert_eq!(*calls.lock().unwrap(), vec![(10, 11)]);
}

#[test]
fn frame_source_arbiter_lease_skip_and_instant_desktop_restore() {
    let mut arbiter = FrameSourceArbiter::new();
    let t0 = Instant::now();
    let desktop = Arc::new(vec![0x55u8; 16]);

    // 1. Desktop published before HPRS.
    let out = arbiter.push_desktop(2, 2, FramePixelFormat::Bgra, Arc::clone(&desktop), t0);
    assert!(out.published_to_viewers);
    assert!(!arbiter.should_skip_desktop_capture(t0));

    // 2. HPRS frame activates 250ms lease -> desktop capture skipped + IDR requested.
    let dropped_count = Arc::new(AtomicUsize::new(0));
    let dc = Arc::clone(&dropped_count);
    let hprs_frame = Arc::new(GpuFrameHandle::new_test_hook(
        (42, 1),
        2560,
        1440,
        1,
        2,
        Arc::new(move |_, _| {
            dc.fetch_add(1, Ordering::SeqCst);
        }),
    ));
    let hout = arbiter.push_hprs_gpu(hprs_frame, t0);
    assert!(hout.request_idr);
    assert!(arbiter.is_hprs_override_active(t0 + Duration::from_millis(100)));
    assert!(arbiter.should_skip_desktop_capture(t0 + Duration::from_millis(100)));

    // Desktop pushes while HPRS active update cache silently without preempting viewers.
    let desktop2 = Arc::new(vec![0xAAu8; 16]);
    let dout = arbiter.push_desktop(
        2,
        2,
        FramePixelFormat::Bgra,
        Arc::clone(&desktop2),
        t0 + Duration::from_millis(50),
    );
    assert!(!dout.published_to_viewers);
    assert!(matches!(
        arbiter.active_payload(t0 + Duration::from_millis(50)),
        Some(FramePayload::GpuDirect(_))
    ));

    // 3. After 250ms lease expires, check_expiry restores desktop2 and drops HPRS handle.
    let t_exp = t0 + HPRS_OVERRIDE_LEASE + Duration::from_millis(1);
    let rel = arbiter.check_expiry(t_exp);
    assert!(rel.released);
    assert!(rel.restored_desktop);
    drop(rel.dropped_hprs);
    assert_eq!(dropped_count.load(Ordering::SeqCst), 1);
    assert!(!arbiter.is_hprs_override_active(t_exp));
    match arbiter.active_payload(t_exp) {
        Some(FramePayload::CpuRgbx { data, .. }) => assert_eq!(data[0], 0xAA),
        _ => panic!("expected restored CpuRgbx desktop frame"),
    }
}

#[test]
fn external_frame_slot_holds_hprs_across_loading_pause_and_restores_immediately_on_release() {
    let slot = ExternalFrameSlot::default();
    slot.push_with_format(2, 2, FramePixelFormat::Bgra, vec![0x33u8; 16]);
    let released = Arc::new(AtomicUsize::new(0));
    let r = Arc::clone(&released);
    let h = Arc::new(GpuFrameHandle::new_test_hook(
        (9, 1),
        1920,
        1080,
        5,
        6,
        Arc::new(move |_, _| {
            r.fetch_add(1, Ordering::SeqCst);
        }),
    ));
    slot.push_hprs_gpu_frame(h, false);
    assert!(slot.is_hprs_override_active());
    assert!(slot.should_skip_desktop_capture());
    let (gen_hprs, payload1) = slot
        .wait_for_payload(0, Duration::from_millis(20))
        .expect("HPRS payload");
    assert!(matches!(payload1, FramePayload::GpuDirect(_)));
    drop(payload1);

    // Waiting 300ms (simulating a <4 FPS loading screen) MUST keep HPRS active (no desktop strobe!)
    // and return the same `gen_hprs` so video_thread encodes a clean keepalive without re-signaling.
    let (gen_keepalive, payload_ka) = slot
        .wait_for_payload(gen_hprs, Duration::from_millis(300))
        .expect("keepalive HPRS payload");
    assert_eq!(gen_keepalive, gen_hprs);
    assert!(matches!(payload_ka, FramePayload::GpuDirect(_)));
    assert!(slot.is_hprs_override_active());
    assert_eq!(released.load(Ordering::SeqCst), 0);
    drop(payload_ka);

    // Explicit release (UnregisterSurface / DEMOTE_DESKTOP / EOF) restores desktop immediately!
    let idr_before = slot.force_idr_epoch();
    slot.release_hprs_override(Some((9, 1)));
    let (gen_restored, payload2) = slot
        .wait_for_payload(gen_hprs, Duration::from_millis(50))
        .expect("restored desktop payload");
    assert_ne!(gen_restored, gen_hprs);
    assert!(slot.force_idr_epoch() > idr_before);
    assert!(!slot.is_hprs_override_active());
    assert_eq!(released.load(Ordering::SeqCst), 1);
    match payload2 {
        FramePayload::CpuRgbx { data, .. } => assert_eq!(data[0], 0x33),
        _ => panic!("expected restored CpuRgbx desktop after release"),
    }
}

#[test]
fn seqpacket_register_demote_and_disconnect_cleanup() {
    let dir = std::env::temp_dir().join(format!(
        "infinigpu-hprs-test-{}-{}",
        std::process::id(),
        Instant::now().elapsed().as_nanos()
    ));
    let _ = std::fs::create_dir_all(&dir);
    let sock_path = dir.join("present.sock");

    let registry = Arc::new(HeliosPresentRegistry::new());
    let mut server =
        HeliosPresentServer::spawn(sock_path.clone(), Arc::clone(&registry), None).unwrap();

    let client = connect_test_client(&sock_path);
    let dummy_fd = unsafe { libc::memfd_create(c"hprs-test".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(dummy_fd >= 0);
    let dummy_owned = unsafe { OwnedFd::from_raw_fd(dummy_fd) };

    let mut vm_id = [0u8; 64];
    vm_id[..7].copy_from_slice(b"vm-unit");
    let reg = RegisterSwapchainImage {
        magic: HELIOS_PRESENT_MAGIC,
        msg_type: HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
        flags: 0, // Non-opaque so it registers without CUDA import
        vm_id_hash: fnv1a_64_test("vm-unit"),
        vm_id,
        surface_id: 99,
        image_index: 0,
        width: 1920,
        height: 1080,
        vk_format: 44,
        drm_fourcc: 0,
        _pad_fourcc: 0,
        drm_modifier: 0,
        stride: 1920 * 4,
        plane_count: 1,
        _pad_stride: [0; 3],
        offset: 0,
        allocation_size: 1920 * 1080 * 4,
        memory_type_index: 0,
        gpu_index: 0,
        device_uuid: [0u8; 16],
    };
    send_with_fds(
        client.as_raw_fd(),
        &reg.to_le_bytes(),
        &[dummy_owned.as_raw_fd()],
    );

    // Present should ACK quickly with FALLBACK_STAGING since non-CUDA.
    let ps = PresentSlot {
        magic: HELIOS_PRESENT_MAGIC,
        msg_type: HPRS_MSG_PRESENT_SLOT,
        flags: 0,
        vm_id_hash: reg.vm_id_hash,
        surface_id: 99,
        image_index: 0,
        reserved: 0,
        wait_timeline_value: 0,
        signal_timeline_value: 0,
        present_id: 1,
        guest_submit_ns: 0,
    };
    send_with_fds(client.as_raw_fd(), &ps.to_le_bytes(), &[]);
    let ack = recv_ack(client.as_raw_fd());
    assert_eq!(ack.present_id, 1);
    assert_eq!(ack.status, PRESENT_ACK_STATUS_FALLBACK_STAGING);
    assert_eq!(registry.telemetry().active_surfaces, 1);

    // Verify HPRS_MSG_SET_CURSOR visible -> hidden -> visible -> cleared on demote!
    let mut cursor_pkt = Vec::with_capacity(
        super::wire::SetCursorHeader::SIZE + 8 * 8 * 4,
    );
    let cursor_hdr = super::wire::SetCursorHeader {
        magic: HELIOS_PRESENT_MAGIC,
        msg_type: super::wire::HPRS_MSG_SET_CURSOR,
        flags: super::wire::CURSOR_FLAG_VISIBLE,
        vm_id_hash: reg.vm_id_hash,
        surface_id: 99,
        width: 8,
        height: 8,
        hotspot_x: 2,
        hotspot_y: 3,
    };
    cursor_pkt.extend_from_slice(&cursor_hdr.to_le_bytes());
    cursor_pkt.extend(std::iter::repeat_n(0xFFu8, 8 * 8 * 4));
    send_with_fds(client.as_raw_fd(), &cursor_pkt, &[]);
    let deadline_cur = Instant::now() + Duration::from_secs(2);
    while registry.telemetry().cursor_updates == 0 && Instant::now() < deadline_cur {
        std::thread::sleep(Duration::from_millis(5));
    }
    let t_cur = registry.telemetry();
    assert_eq!(t_cur.cursor_updates, 1);
    assert!(t_cur.cursor_visible);
    assert_eq!((t_cur.cursor_width, t_cur.cursor_height), (8, 8));

    // Demote desktop flag returns OK, increments demote counter, and clears HPRS cursor.
    let mut ps_demote = ps;
    ps_demote.present_id = 2;
    ps_demote.flags = PRESENT_FLAG_DEMOTE_DESKTOP;
    send_with_fds(client.as_raw_fd(), &ps_demote.to_le_bytes(), &[]);
    let ack2 = recv_ack(client.as_raw_fd());
    assert_eq!(ack2.present_id, 2);
    assert_eq!(ack2.status, PRESENT_ACK_STATUS_OK);
    let t_demote = registry.telemetry();
    assert_eq!(t_demote.demote_desktop_events, 1);
    assert!(!t_demote.cursor_visible);
    assert_eq!((t_demote.cursor_width, t_demote.cursor_height), (0, 0));

    // Closing client socket triggers deterministic cleanup of surface 99.
    drop(client);
    let deadline = Instant::now() + Duration::from_secs(2);
    while registry.telemetry().active_surfaces > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(registry.telemetry().active_surfaces, 0);

    server.stop();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn live_gpu_cuda_device_uuid_exact_match() {
    let Ok(gpu0) = CudaGpuContext::retain(0, None, None) else {
        eprintln!("Skipping live_gpu_cuda_device_uuid_exact_match: no CUDA GPU available");
        return;
    };
    let Some(uuid0) = gpu0.device_uuid() else {
        eprintln!("Skipping: cuDeviceGetUuid unavailable");
        return;
    };
    // Passing a mismatched gpu_index=999 with gpu0's exact UUID must still bind gpu0.device!
    let matched0 = CudaGpuContext::retain(999, None, Some(uuid0))
        .expect("UUID match must override mismatched gpu_index");
    assert_eq!(matched0.device, gpu0.device);

    // If a second GPU exists on this host (e.g. 2x RTX A5000), verify UUID binds GPU 1 even when
    // gpu_index=0 is passed!
    if let Ok(gpu1) = CudaGpuContext::retain(1, None, None) {
        if let Some(uuid1) = gpu1.device_uuid() {
            assert_ne!(uuid0, uuid1);
            let matched1 = CudaGpuContext::retain(0, None, Some(uuid1))
                .expect("UUID match must bind GPU 1 despite gpu_index=0");
            assert_eq!(matched1.device, gpu1.device);
        }
    }
}

/// Live NVIDIA GPU test verifying the PTX 7.0 converter compiles on the host driver and produces
/// valid BT.709 NV12 planes for BGRA8, RGB10A2, and RGBA16F with downscaling.
#[test]
fn live_gpu_ptx_converter_sdr_hdr_and_scale() {
    let Ok(gpu) = CudaGpuContext::retain(0, None, None).map(Arc::new) else {
        eprintln!("Skipping live_gpu_ptx_converter_sdr_hdr_and_scale: no CUDA GPU available");
        return;
    };
    let conv = gpu
        .ptx_converter()
        .expect("PTX 7.0 helios_rgbx_to_nv12_scale must load cleanly on CUDA driver");

    // 1) Solid pure red in BGRA8: [B=0, G=0, R=255, A=255] -> BT.709 limited Y~63, U~102, V~240
    let (src_w, src_h) = (256u32, 144u32);
    let (dst_w, dst_h) = (128u32, 72u32);
    let mut bgra = vec![0u8; (src_w * src_h * 4) as usize];
    for px in bgra.as_chunks_mut::<4>().0 {
        *px = [0, 0, 255, 255];
    }
    let img = CudaImportedImage::from_host_pixels_for_test(
        Arc::clone(&gpu),
        src_w,
        src_h,
        CudaImageFormat::Bgra8,
        &bgra,
    )
    .expect("create test BGRA8 CUarray");

    let (y_val, u_val, v_val) = run_ptx_sample(&gpu, conv, &img, dst_w, dst_h);
    assert!(
        (58..=68).contains(&y_val),
        "BT.709 red Y expected ~63, got {y_val}"
    );
    assert!(
        (96..=108).contains(&u_val),
        "BT.709 red U expected ~102, got {u_val}"
    );
    assert!(
        (234..=244).contains(&v_val),
        "BT.709 red V expected ~240, got {v_val}"
    );

    // 2) RGB10A2 pure green: R=0, G=1023<<10, B=0, A=3<<30 -> BT.709 limited Y~173, U~42, V~26
    let green_10b: u32 = (1023u32 << 10) | (3u32 << 30);
    let mut rgb10 = vec![0u8; (src_w * src_h * 4) as usize];
    for px in rgb10.as_chunks_mut::<4>().0 {
        *px = green_10b.to_le_bytes();
    }
    let img10 = CudaImportedImage::from_host_pixels_for_test(
        Arc::clone(&gpu),
        src_w,
        src_h,
        CudaImageFormat::Rgb10A2,
        &rgb10,
    )
    .expect("create test RGB10A2 CUarray");
    let (y10, u10, v10) = run_ptx_sample(&gpu, conv, &img10, dst_w, dst_h);
    assert!(
        (168..=178).contains(&y10),
        "BT.709 green RGB10A2 Y expected ~173, got {y10}"
    );
    assert!(
        (36..=48).contains(&u10),
        "BT.709 green RGB10A2 U expected ~42, got {u10}"
    );
    assert!(
        (20..=32).contains(&v10),
        "BT.709 green RGB10A2 V expected ~26, got {v10}"
    );

    // 3) RGBA16F linear HDR mid-white (1.0 -> Reinhard 0.5 -> gamma 2.2 ~0.73 -> Y~176)
    let one_f16: u16 = 0x3C00;
    let mut rgba16 = vec![0u8; (src_w * src_h * 8) as usize];
    for px in rgba16.as_chunks_mut::<8>().0 {
        px[0..2].copy_from_slice(&one_f16.to_le_bytes());
        px[2..4].copy_from_slice(&one_f16.to_le_bytes());
        px[4..6].copy_from_slice(&one_f16.to_le_bytes());
        px[6..8].copy_from_slice(&one_f16.to_le_bytes());
    }
    let img16 = CudaImportedImage::from_host_pixels_for_test(
        Arc::clone(&gpu),
        src_w,
        src_h,
        CudaImageFormat::Rgba16F,
        &rgba16,
    )
    .expect("create test RGBA16F CUarray");
    let (y16, u16_c, v16_c) = run_ptx_sample(&gpu, conv, &img16, dst_w, dst_h);
    assert!(
        (160..=192).contains(&y16),
        "HDR 1.0 Reinhard+gamma Y expected ~176, got {y16}"
    );
    assert!(
        (124..=132).contains(&u16_c) && (124..=132).contains(&v16_c),
        "HDR white chroma expected ~128, got U={u16_c} V={v16_c}"
    );
}

fn run_ptx_sample(
    gpu: &CudaGpuContext,
    conv: &super::ptx_convert::PtxNv12Converter,
    img: &CudaImportedImage,
    dst_w: u32,
    dst_h: u32,
) -> (u8, u8, u8) {
    let nv12_rows = (dst_h + dst_h / 2) as usize;
    let (dev_ptr, pitch) = gpu
        .with_ctx(|lib| unsafe {
            let mut ptr: CuDevicePtr = 0;
            let mut pitch: usize = 0;
            let rc = (lib.cu_mem_alloc_pitch)(&mut ptr, &mut pitch, dst_w as usize, nv12_rows, 16);
            assert_eq!(rc, CUDA_SUCCESS);
            Ok::<_, String>((ptr, pitch))
        })
        .unwrap();

    gpu.with_ctx(|_| unsafe {
        conv.launch_on_stream(
            gpu,
            gpu.stream_raw(),
            img.tex_obj,
            img.width,
            img.height,
            dev_ptr,
            dst_w,
            dst_h,
            pitch as u32,
            img.format,
        )
    })
    .expect("PTX launch succeeded");

    let mut host_nv12 = vec![0u8; (dst_w as usize) * nv12_rows];
    gpu.with_ctx(|lib| unsafe {
        let cp = CudaMemcpy2d {
            src_x_in_bytes: 0,
            src_y: 0,
            src_memory_type: CU_MEMORYTYPE_DEVICE,
            src_host: std::ptr::null(),
            src_device: dev_ptr,
            src_array: std::ptr::null_mut(),
            src_pitch: pitch,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_memory_type: CU_MEMORYTYPE_HOST,
            dst_host: host_nv12.as_mut_ptr().cast(),
            dst_device: 0,
            dst_array: std::ptr::null_mut(),
            dst_pitch: dst_w as usize,
            width_in_bytes: dst_w as usize,
            height: nv12_rows,
        };
        assert_eq!(
            (lib.cu_memcpy_2d_async)(&cp, gpu.stream_raw()),
            CUDA_SUCCESS
        );
        assert_eq!((lib.cu_stream_synchronize)(gpu.stream_raw()), CUDA_SUCCESS);
        let _ = (lib.cu_mem_free)(dev_ptr);
    });

    let mid_y = host_nv12[((dst_h / 2) * dst_w + dst_w / 2) as usize];
    let uv_base = (dst_h * dst_w) as usize;
    let uv_off = uv_base + ((dst_h / 4) * dst_w + ((dst_w / 2) & !1)) as usize;
    (mid_y, host_nv12[uv_off], host_nv12[uv_off + 1])
}

/// Live RTX A5000 test verifying true 0-PCIe GPU-resident NVENC encoding on BOTH:
/// 1) 1:1 1920x1080 BGRA8 (`NV_ENC_INPUT_RESOURCE_TYPE_CUDAARRAY` or PTX fallback)
/// 2) Cross-resolution 2560x1440 -> 1920x1080 (`PTX -> NV12 CUDADEVICEPTR`)
#[test]
fn live_gpu_cuda_direct_nvenc_1to1_and_1440p_to_1080p() {
    let Ok(gpu) = CudaGpuContext::retain(0, None, None).map(Arc::new) else {
        eprintln!("Skipping live_gpu_cuda_direct_nvenc: no CUDA GPU available");
        return;
    };

    // 1) 1:1 1920x1080 BGRA8 H.264 encode
    let mut bgra_1080 = vec![0u8; 1920 * 1080 * 4];
    for (i, px) in bgra_1080.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        px[0] = (i % 256) as u8;
        px[1] = ((i / 1920) % 256) as u8;
        px[2] = 180;
        px[3] = 255;
    }
    let img_1080 = Arc::new(
        CudaImportedImage::from_host_pixels_for_test(
            Arc::clone(&gpu),
            1920,
            1080,
            CudaImageFormat::Bgra8,
            &bgra_1080,
        )
        .expect("create 1080p BGRA8 CUarray"),
    );
    let aborted_1080 = Arc::new(AtomicBool::new(false));
    let stop = AtomicBool::new(false);
    let handle_1080 = GpuFrameHandle::new_cuda(
        img_1080,
        None,
        (1, 1),
        1920,
        1080,
        44,
        0,
        0,
        0,
        aborted_1080,
        Arc::new(AtomicU32::new(0)),
    );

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
            eprintln!("Skipping live_gpu_cuda_direct_nvenc: NVENC init unavailable ({e})");
            return;
        }
    };

    let mut out = Vec::new();
    let meta1 = enc
        .encode_gpu_frame_into(&handle_1080, true, false, &stop, &mut out)
        .expect("1:1 1080p CUDA-direct NVENC encode");
    assert!(meta1.is_keyframe, "first frame must be IDR");
    assert!(
        out.len() > 64,
        "expected H.264 Annex-B IDR payload, got {} B",
        out.len()
    );
    assert!(
        out.starts_with(&[0, 0, 0, 1]) || out.starts_with(&[0, 0, 1]),
        "expected H.264 Annex-B start code"
    );

    // Dynamic bitrate reconfigure in place + keepalive re-encode (skips timeline wait/signal).
    enc.set_target_bitrate_kbps(25_000);
    let meta2 = enc
        .encode_gpu_frame_into(&handle_1080, false, true, &stop, &mut out)
        .expect("second 1080p keepalive P-frame encode");
    assert!(!out.is_empty());
    assert_eq!(meta2.frame_id, 2);

    // 2) Cross-resolution 2560x1440 -> 1920x1080 via PTX + GpuDirectEncoder (HEVC)
    let mut rgba_1440 = vec![0u8; 2560 * 1440 * 4];
    for (i, px) in rgba_1440.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        px[0] = 220;
        px[1] = ((i / 2560) % 256) as u8;
        px[2] = (i % 256) as u8;
        px[3] = 255;
    }
    let img_1440 = Arc::new(
        CudaImportedImage::from_host_pixels_for_test(
            Arc::clone(&gpu),
            2560,
            1440,
            CudaImageFormat::Rgba8,
            &rgba_1440,
        )
        .expect("create 1440p RGBA8 CUarray"),
    );
    let handle_1440 = GpuFrameHandle::new_cuda(
        img_1440,
        None,
        (1, 2),
        2560,
        1440,
        37,
        0,
        0,
        0,
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicU32::new(0)),
    );
    let mut direct = GpuDirectEncoder::new_for_handle(
        &handle_1440,
        1920,
        1080,
        60,
        VideoCodec::Hevc,
        18_000,
        None,
    )
    .expect("init GpuDirectEncoder HEVC 1080p");
    assert!(direct.matches_handle(&handle_1440, 1920, 1080, 60, VideoCodec::Hevc));

    let meta_hevc = direct
        .encode_gpu_frame_into(&handle_1440, true, false, &stop, &mut out)
        .expect("2560x1440 -> 1920x1080 PTX+HEVC NVENC encode");
    assert!(meta_hevc.is_keyframe);
    assert_eq!(meta_hevc.width, 1920);
    assert_eq!(meta_hevc.height, 1080);
    assert!(
        out.len() > 64 && (out.starts_with(&[0, 0, 0, 1]) || out.starts_with(&[0, 0, 1])),
        "expected valid HEVC Annex-B bitstream, got {} B",
        out.len()
    );
    // Keepalive on cached NV12 VRAM surface must succeed cleanly without re-running PTX or semaphores.
    let meta_hevc_ka = direct
        .encode_gpu_frame_into(&handle_1440, false, true, &stop, &mut out)
        .expect("HEVC cached NV12 keepalive encode");
    assert!(!out.is_empty());
    assert_eq!(meta_hevc_ka.frame_id, 2);
    eprintln!(
        "LIVE RTX A5000 CudaDirectNvenc: 1:1 H264 IDR={}us ({} B, P={}us) | 1440p->1080p PTX+HEVC IDR={}us ({} B)",
        meta1.encode_us,
        out.len(),
        meta2.encode_us,
        meta_hevc.encode_us,
        out.len()
    );
}
