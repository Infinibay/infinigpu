//! What does the PRESENT half of a frame cost, and where?
//!
//! `bench_compositor` measures the render half — the frame going into the GPU and coming back.
//! It found that half is transport, not rendering. But at 42.7 delivered fps a frame has 23 ms of
//! wall clock and the render half accounts for ~2.4 ms of it, so most of the frame is somewhere
//! else, and "somewhere else" is this: the path from the guest's scanout to the encoder's stdin.
//!
//! That path is four full-frame passes over 8.3 MB (1080p), and NOT ONE of them is a GPU operation:
//!
//!   READ     `dma.read` copies the scanout out of guest RAM into a staging `Vec`. Guest RAM IS
//!            host RAM (a mapped memfd), so this is RAM→RAM, not PCIe — but it is still 8.3 MB.
//!   SWIZZLE  every row is repacked RGBA→BGRA into the persistent surface the encoder consumes,
//!            byte-by-byte in the general case (`swizzle_row_to_bgra`), or `copy_from_slice` plus
//!            an alpha fixup when the guest already hands over BGRA.
//!   PIPE     the whole surface is written to an ffmpeg SUBPROCESS's stdin. 8.3 MB through a kernel
//!            pipe, per frame — at 60 Hz that is 500 MB/s of pipe traffic.
//!   UPLOAD   ffmpeg then uploads those bytes back to the GPU for `h264_nvenc`. The frame started
//!            in VRAM; it crosses PCIe again to get back there.
//!
//! This measures the first three (the fourth happens inside ffmpeg and is charged to it here).
//!
//! **WHERE each stage runs matters as much as what it costs, and they do not all run in the same
//! place.** READ and SWIZZLE happen inline on the vfio-user doorbell callback — the guest's vCPU is
//! parked for both — plus one more full-frame `copy_from_slice` into the encoder mailbox
//! (`EncoderSession::submit`, infinigpu-pixel) that this bench does not separate out. PIPE runs on
//! the encoder's own feeder thread, so it does not freeze the guest; it caps throughput and adds
//! latency and jitter instead. Read the total as the cost of the path, and READ+SWIZZLE as the part
//! that is guest-visible stall.
//!
//! Env: BENCH_W/BENCH_H, BENCH_FRAMES, BENCH_WARMUP, BENCH_BGRA=1 (guest already hands over BGRA,
//! i.e. the cheap `is_copy` swizzle), BENCH_PIPE=0 (skip the ffmpeg stage — useful where ffmpeg is
//! absent, e.g. outside the backend container).

use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn env_flag(k: &str, d: bool) -> bool {
    std::env::var(k).map(|v| v != "0" && !v.eq_ignore_ascii_case("false")).unwrap_or(d)
}

fn pct(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let i = ((sorted.len() as f64 * p).ceil() as usize).saturating_sub(1).min(sorted.len() - 1);
    sorted[i]
}

fn stats(name: &str, mut s: Vec<u64>, mb: f64) -> u64 {
    s.sort_unstable();
    let mean = if s.is_empty() {
        0
    } else {
        (s.iter().map(|&x| x as u128).sum::<u128>() / s.len() as u128) as u64
    };
    let gbps = if mean > 0 { mb / 1024.0 / (mean as f64 / 1e6) } else { 0.0 };
    println!(
        "  {name:<9} n={:<5} mean={mean:>7}us  p50={:>7}us  p99={:>7}us   ({gbps:>5.1} GB/s)",
        s.len(),
        pct(&s, 0.50),
        pct(&s, 0.99),
    );
    mean
}

/// The device's `swizzle_row_to_bgra`, reproduced byte-for-byte. Copied rather than imported
/// because it lives in `infinigpu-device`, which depends on this crate — importing it back would
/// invert the dependency. A divergence here would make this bench measure something the device does
/// not do, so it is deliberately a literal transcription.
fn swizzle_row_to_bgra(dst: &mut [u8], src: &[u8], is_copy: bool) {
    if is_copy {
        dst.copy_from_slice(src);
        let mut a = 3;
        while a < dst.len() {
            dst[a] = 255;
            a += 4;
        }
    } else {
        for (o, p) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            o[0] = p[2];
            o[1] = p[1];
            o[2] = p[0];
            o[3] = 255;
        }
    }
}

fn main() {
    let (w, h) = (env_usize("BENCH_W", 1920), env_usize("BENCH_H", 1080));
    let frames = env_usize("BENCH_FRAMES", 300);
    let warmup = env_usize("BENCH_WARMUP", 20);
    let is_copy = env_flag("BENCH_BGRA", false);
    let want_pipe = env_flag("BENCH_PIPE", true);
    let bytes = w * h * 4;
    let mb = bytes as f64 / (1024.0 * 1024.0);

    println!(
        "\ncamino de present, {w}x{h} ({mb:.1} MiB/frame), swizzle={}:",
        if is_copy { "copia+alpha (guest ya BGRA)" } else { "RGBA→BGRA por byte" }
    );

    // Stands in for the guest's scanout. Non-uniform so nothing can be optimised into a memset and
    // so a swizzle that dropped channels would be visible in the checksum below.
    let mut guest = vec![0u8; bytes];
    for (i, b) in guest.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    let mut staging = vec![0u8; bytes];
    let mut surface = vec![0u8; bytes];

    // READ — `dma.read` out of the guest's mapped memfd into the staging buffer.
    let mut s_read = Vec::with_capacity(frames);
    for i in 0..(frames + warmup) {
        let t = Instant::now();
        staging.copy_from_slice(&guest);
        let us = t.elapsed().as_micros() as u64;
        if i >= warmup {
            s_read.push(us);
        }
    }
    std::hint::black_box(&staging);

    // SWIZZLE — row by row into the persistent surface, exactly as the device does it.
    let mut s_sw = Vec::with_capacity(frames);
    for i in 0..(frames + warmup) {
        let t = Instant::now();
        for y in 0..h {
            let src = &staging[y * w * 4..(y + 1) * w * 4];
            let dst = &mut surface[y * w * 4..(y + 1) * w * 4];
            swizzle_row_to_bgra(dst, src, is_copy);
        }
        let us = t.elapsed().as_micros() as u64;
        if i >= warmup {
            s_sw.push(us);
        }
    }
    // Proves the swizzle actually ran and moved channels — a bench of an elided loop is a lie.
    let sum: u64 = surface.iter().step_by(4099).map(|&b| b as u64).sum();
    std::hint::black_box(sum);

    let t_read = stats("READ", s_read, mb);
    let t_sw = stats("SWIZZLE", s_sw, mb);

    // PIPE — the surface into a real `ffmpeg h264_nvenc` on stdin, which is what the streamer does.
    // Timed around the WRITE only: what the present path pays is handing the bytes over, and the
    // encode itself proceeds in ffmpeg's own process.
    let mut t_pipe = 0u64;
    if want_pipe {
        let args: Vec<String> = [
            "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
        ]
        .iter()
        .map(|s| s.to_string())
        .chain([
            "-s".into(), format!("{w}x{h}"), "-r".into(), "60".into(), "-i".into(), "-".into(),
            "-c:v".into(), "h264_nvenc".into(), "-preset".into(), "p1".into(), "-tune".into(),
            "ull".into(), "-f".into(), "h264".into(), "-".into(),
        ])
        .collect();
        match Command::new("ffmpeg")
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(mut child) => {
                let mut sin = child.stdin.take().expect("stdin");
                let mut s_pipe = Vec::with_capacity(frames);
                let mut broke = false;
                for i in 0..(frames + warmup) {
                    let t = Instant::now();
                    if sin.write_all(&surface).is_err() {
                        broke = true;
                        break;
                    }
                    let us = t.elapsed().as_micros() as u64;
                    if i >= warmup {
                        s_pipe.push(us);
                    }
                }
                drop(sin);
                let _ = child.wait();
                if broke {
                    eprintln!("  (ffmpeg cerró stdin — h264_nvenc no disponible aquí)");
                } else {
                    t_pipe = stats("PIPE", s_pipe, mb);
                }
            }
            Err(e) => eprintln!("  (sin ffmpeg: {e} — BENCH_PIPE=0 para omitir)"),
        }
    }

    let total = t_read + t_sw + t_pipe;
    let inline = t_read + t_sw;
    println!("\n  present = {total}us/frame  ({:.1}% de un frame de 60 Hz)", total as f64 / 16667.0 * 100.0);
    println!(
        "  de los cuales {inline}us ({:.1}% del frame) bloquean el hilo del doorbell — la vCPU del \
         guest está parada; la tubería va en el hilo alimentador",
        inline as f64 / 16667.0 * 100.0
    );
    println!(
        "  a 60 Hz esto mueve {:.0} MB/s por CPU y tubería, para un frame que ya estaba en VRAM",
        mb * 60.0 * if t_pipe > 0 { 3.0 } else { 2.0 }
    );
    if total > 0 {
        println!("  techo de fps si SOLO existiera este camino: {:.0}", 1e6 / total as f64);
    }
}
