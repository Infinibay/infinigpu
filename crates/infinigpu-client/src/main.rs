mod api;
mod audio;
mod cli;
mod clipboard;
mod config;
mod decoder;
mod dialogs;
mod dm_core;
mod files;
mod gpui_launcher;
mod gpui_viewer;
mod grab;
mod gui;
mod launcher;
mod protocol;
mod session;
mod stats;
mod ui;
mod usb;

use clap::Parser;
use cli::{CliArgs, ClientConfig, DEFAULT_HEADLESS_FRAMES};
use protocol::{
    run_compute_verification, send_synthetic_input_sequence, ClientConnection, ServerEvent,
};
use stats::{validate_video_packet, ComputeVerifyReport, SessionMetrics, SessionReport};
use std::process::ExitCode;
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn display_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

pub fn run_headless(cfg: &ClientConfig) -> SessionReport {
    let mut metrics = SessionMetrics::new();
    let target_frames = cfg.target_frames.unwrap_or(DEFAULT_HEADLESS_FRAMES);
    let ping_interval = Duration::from_millis(cfg.ping_interval_ms);
    let deadline = if cfg.timeout_secs > 0 {
        Some(Instant::now() + Duration::from_secs(cfg.timeout_secs))
    } else {
        None
    };

    let mut conn = match ClientConnection::connect(cfg) {
        Ok(c) => c,
        Err(e) => {
            return SessionReport::from_session(
                cfg.endpoint(),
                "headless",
                cfg.vm_id.clone(),
                None,
                &metrics,
                None,
                Some(e.to_string()),
            );
        }
    };

    let ack = conn.ack.clone();
    log::info!(
        "Connected session={} gpu='{}' ({}) codec={:?} {}x{}@{}fps",
        ack.session_id,
        ack.gpu_name,
        ack.render_node,
        ack.codec,
        ack.width,
        ack.height,
        ack.fps
    );

    // Send initial Ping probe.
    if conn.writer.send_ping().is_ok() {
        metrics.pings_sent += 1;
    }
    let mut last_ping = Instant::now();

    // Send synthetic input validation sequence.
    if let Err(e) = send_synthetic_input_sequence(&conn.writer, &mut metrics, ack.width, ack.height)
    {
        log::warn!("synthetic input sequence error: {e}");
    }

    // Optional end-to-end remote Vulkan compute verification.
    let compute_report: Option<ComputeVerifyReport> = if cfg.verify_compute {
        Some(run_compute_verification(
            &conn,
            &mut metrics,
            cfg.preferred_gpu,
        ))
    } else {
        None
    };

    let mut error: Option<String> = None;

    while metrics.frames_received < target_frames {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                error = Some(format!(
                    "timed out after {}s waiting for {} frames (received {})",
                    cfg.timeout_secs, target_frames, metrics.frames_received
                ));
                break;
            }
        }

        if last_ping.elapsed() >= ping_interval {
            if conn.writer.send_ping().is_ok() {
                metrics.pings_sent += 1;
            }
            last_ping = Instant::now();
        }

        let wait = Duration::from_millis(100);
        match conn.recv_timeout(wait) {
            Ok(ServerEvent::VideoFrame(pkt)) => match validate_video_packet(&pkt) {
                Ok(()) => metrics.record_frame(&pkt, true),
                Err(msg) => {
                    log::warn!("codec integrity check failed: {msg}");
                    metrics.record_frame(&pkt, false);
                }
            },
            Ok(ServerEvent::Pong { pong, received_us }) => {
                let rtt = received_us.saturating_sub(pong.client_ts_us);
                metrics.record_rtt(rtt);
            }
            Ok(ServerEvent::GpuRpcResponse(_))
            | Ok(ServerEvent::CursorShape(_))
            | Ok(ServerEvent::ClipboardUpdate(_))
            | Ok(ServerEvent::ClipboardData(_))
            | Ok(ServerEvent::MonitorLayout(_))
            | Ok(ServerEvent::FileTransferAck(_))
            | Ok(ServerEvent::UsbRedirControl(_))
            | Ok(ServerEvent::UsbRedirData { .. }) => {}
            Ok(ServerEvent::Disconnected(reason)) => {
                if metrics.frames_received < target_frames {
                    error = Some(format!(
                        "server disconnected after {}/{} frames: {reason}",
                        metrics.frames_received, target_frames
                    ));
                }
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if metrics.frames_received < target_frames {
                    error = Some(format!(
                        "connection closed after {}/{} frames",
                        metrics.frames_received, target_frames
                    ));
                }
                break;
            }
        }
    }

    // Brief drain (up to 150ms) to catch any in-flight Pong if none received yet.
    if metrics.pongs_received == 0 && error.is_none() {
        let drain_until = Instant::now() + Duration::from_millis(150);
        while Instant::now() < drain_until && metrics.pongs_received == 0 {
            match conn.recv_timeout(Duration::from_millis(25)) {
                Ok(ServerEvent::Pong { pong, received_us }) => {
                    metrics.record_rtt(received_us.saturating_sub(pong.client_ts_us));
                }
                Ok(ServerEvent::VideoFrame(pkt)) => {
                    let valid = validate_video_packet(&pkt).is_ok();
                    metrics.record_frame(&pkt, valid);
                }
                _ => break,
            }
        }
    }

    conn.close();

    if error.is_none() && metrics.invalid_frames > 0 {
        error = Some(format!(
            "{} of {} received frames failed codec integrity validation",
            metrics.invalid_frames, metrics.frames_received
        ));
    }

    SessionReport::from_session(
        cfg.endpoint(),
        "headless",
        cfg.vm_id.clone(),
        Some(&ack),
        &metrics,
        compute_report,
        error,
    )
}

fn main() -> ExitCode {
    // macOS LaunchServices / Finder may inject a `-psn_0_...` Process Serial Number argument
    // when launching a `.app` bundle. Filter it out so `clap` never rejects Finder launches.
    let filtered_args: Vec<std::ffi::OsString> = std::env::args_os()
        .enumerate()
        .filter(|(idx, arg)| *idx == 0 || !arg.to_string_lossy().starts_with("-psn_"))
        .map(|(_, arg)| arg)
        .collect();
    let args = CliArgs::parse_from(filtered_args);
    let default_log = if args.json { "warn" } else { "info" };
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(default_log))
        .format_timestamp_millis()
        .init();

    if dm_core::is_active() {
        log::debug!(
            "Demantoid verified client core active (ABI=0x{:08x})",
            dm_core::abi_version()
        );
    }

    if args.list_usb {
        let devices = usb::list_usb_devices();
        if devices.is_empty() {
            println!("No non-hub USB devices found.");
        } else {
            println!(
                "{:<11} {:<9} {:<16} DEVICE",
                "VID:PID", "BUS:ADDR", "CLASS"
            );
            for dev in devices {
                println!(
                    "{:<11} {:03}:{:03}   {:<16} {}",
                    dev.vid_pid_string(),
                    dev.bus,
                    dev.address,
                    dev.class_name(),
                    dev.display_name()
                );
            }
        }
        return ExitCode::SUCCESS;
    }

    let cfg = match ClientConfig::from_args(args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    if cfg.launch_picker && display_available() {
        return match gpui_launcher::run_gpui_launcher(cfg.clone()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                log::warn!("GPUI launcher initialization failed ({e}); falling back to winit launcher");
                match launcher::run_launcher(cfg) {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(e2) => {
                        eprintln!("error: {e2}");
                        ExitCode::FAILURE
                    }
                }
            }
        };
    }

    let report = if cfg.headless {
        run_headless(&cfg)
    } else if !display_available() {
        log::warn!("No graphical display detected; falling back to headless mode");
        run_headless(&cfg)
    } else {
        match gpui_viewer::run_gpui_viewer_with_report(cfg.clone()) {
            Ok(r) => r,
            Err(e) => {
                log::warn!("GPUI viewer initialization failed ({e}); falling back to winit GUI");
                match gui::run_gui(cfg.clone()) {
                    Ok(r) => r,
                    Err(e2) => {
                        log::warn!("GUI initialization failed ({e2}); falling back to headless mode");
                        run_headless(&cfg)
                    }
                }
            }
        }
    };

    if cfg.json_output {
        match serde_json::to_string_pretty(&report) {
            Ok(json) => println!("{json}"),
            Err(e) => eprintln!("failed to serialize JSON report: {e}"),
        }
    } else {
        print!("{}", report.format_human());
    }

    if report.ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infinigpu_proto::{
        now_us, AuthAck, AuthHello, Frame, GpuRpcRequest, GpuRpcResponse, InputEvent, MsgType,
        PhysicalDeviceInfo, PingPong, VideoCodec, VideoFramePacket,
    };
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn end_to_end_headless_stream_input_ping_and_compute_verify() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock host");
        let port = listener.local_addr().unwrap().port();

        let server_thread = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept client");
            stream.set_nodelay(true).unwrap();

            // 1. Handshake
            let hello_frame = Frame::read_from(&mut stream).unwrap();
            assert_eq!(hello_frame.msg_type, MsgType::AuthHello);
            let hello: AuthHello = serde_json::from_slice(&hello_frame.payload).unwrap();
            assert_eq!(hello.vm_id, "vm-test-1");

            let ack = AuthAck {
                ok: true,
                session_id: "sess-test-42".into(),
                gpu_index: 0,
                gpu_name: "NVIDIA RTX A5000".into(),
                render_node: "/dev/dri/renderD128".into(),
                vram_quota_mb: 8192,
                vram_min_mb: 2048,
                vram_max_mb: 8192,
                vram_current_mb: 8192,
                codec: VideoCodec::H264,
                width: 1280,
                height: 720,
                fps: 60,
                error: None,
                session_token: None,
            };
            Frame::json(MsgType::AuthAck, 1, &ack)
                .unwrap()
                .write_to(&mut stream)
                .unwrap();

            // Spawn frame streamer on cloned socket while main loop answers Ping/Input/GpuRpc.
            let mut stream_tx = stream.try_clone().unwrap();
            let streamer = thread::spawn(move || {
                for i in 0..12u64 {
                    let pkt = VideoFramePacket {
                        frame_id: i + 1,
                        timestamp_us: now_us(),
                        encode_us: 1500 + (i as u32 * 50),
                        width: 1280,
                        height: 720,
                        codec: VideoCodec::H264,
                        is_keyframe: i == 0 || i == 10,
                        data: vec![0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1e, i as u8],
                    };
                    let frame = Frame::new(MsgType::VideoFrame, (i + 100) as u32, pkt.encode());
                    if frame.write_to(&mut stream_tx).is_err() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(5));
                }
            });

            let mut inputs_seen = 0usize;
            while let Ok(frame) = Frame::read_from(&mut stream) {
                match frame.msg_type {
                    MsgType::Ping => {
                        let mut pp: PingPong = serde_json::from_slice(&frame.payload).unwrap();
                        pp.server_ts_us = now_us();
                        let _ = Frame::json(MsgType::Pong, frame.seq, &pp)
                            .unwrap()
                            .write_to(&mut stream);
                    }
                    MsgType::InputEvent => {
                        let _ev: InputEvent = serde_json::from_slice(&frame.payload).unwrap();
                        inputs_seen += 1;
                    }
                    MsgType::GpuRpcRequest => {
                        let req: GpuRpcRequest = serde_json::from_slice(&frame.payload).unwrap();
                        let resp = match req {
                            GpuRpcRequest::EnumeratePhysicalDevices => GpuRpcResponse::Devices {
                                devices: vec![PhysicalDeviceInfo {
                                    gpu_index: 0,
                                    device_name: "NVIDIA RTX A5000".into(),
                                    vendor_id: 0x10DE,
                                    device_id: 0x2231,
                                    api_version: 0x0040_3000,
                                    driver_version: 1,
                                    device_type: 2,
                                    vram_total_mb: 24576,
                                    vram_quota_mb: 8192,
                                    pci_bus: "0000:01:00.0".into(),
                                    render_node: "/dev/dri/renderD128".into(),
                                    supports_vulkan: true,
                                    supports_opengl_zink: true,
                                    supports_directx_dxvk: true,
                                }],
                                exec_us: 120,
                            },
                            GpuRpcRequest::CreateContext { gpu_index, .. } => {
                                GpuRpcResponse::ContextCreated {
                                    context_id: 77,
                                    gpu_index,
                                    gpu_name: "NVIDIA RTX A5000".into(),
                                    vram_quota_mb: 8192,
                                    exec_us: 340,
                                }
                            }
                            GpuRpcRequest::RunComputeVerify {
                                elements,
                                multiplier,
                                ..
                            } => GpuRpcResponse::ComputeVerified {
                                gpu_name: "NVIDIA RTX A5000".into(),
                                elements,
                                checksum: (elements as f64) * (multiplier as f64),
                                hardware_vulkan: true,
                                exec_us: 890,
                            },
                            GpuRpcRequest::DestroyContext { .. } => {
                                GpuRpcResponse::Ok { exec_us: 45 }
                            }
                            _ => GpuRpcResponse::Ok { exec_us: 10 },
                        };
                        let _ = Frame::json(MsgType::GpuRpcResponse, frame.seq, &resp)
                            .unwrap()
                            .write_to(&mut stream);
                    }
                    _ => {}
                }
            }
            let _ = streamer.join();
            inputs_seen
        });

        let cfg = ClientConfig {
            host: "127.0.0.1".into(),
            port,
            ticket: "test-ticket".into(),
            vm_id: "vm-test-1".into(),
            vm_name: None,
            allow_plaintext: true,
            initial_server_url: None,
            api_auth_token: None,
            reconnect_token: None,
            preferred_gpu: Some(0),
            preferred_codec: Some(VideoCodec::H264),
            width: Some(1280),
            height: Some(720),
            fps: Some(60),
            vram_min_mb: Some(2048),
            vram_max_mb: Some(8192),
            headless: true,
            target_frames: Some(10),
            verify_compute: true,
            json_output: true,
            auto_reconnect: false,
            ping_interval_ms: 200,
            timeout_secs: 10,
            launch_picker: false,
            usb_devices: Vec::new(),
            upload_paths: Vec::new(),
            share_dir: None,
            mic_enabled: false,
        };

        let report = run_headless(&cfg);
        let inputs_seen = server_thread.join().unwrap();

        assert!(report.ok, "report failed: {:?}", report.error);
        assert_eq!(report.session_id, "sess-test-42");
        assert_eq!(report.gpu_name, "NVIDIA RTX A5000");
        assert!(report.frames_received >= 10);
        assert_eq!(report.invalid_frames, 0);
        assert!(report.keyframes >= 1);
        assert!(report.pongs_received >= 1);
        assert_eq!(report.input_events_sent, 7);
        assert!(inputs_seen >= 7);

        let cv = report.compute_verify.expect("compute_verify present");
        assert!(cv.ok);
        assert!(cv.hardware_vulkan);
        assert_eq!(cv.devices_found, 1);
        assert_eq!(cv.context_id, 77);
    }
}
