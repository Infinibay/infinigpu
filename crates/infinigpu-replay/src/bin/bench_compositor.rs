//! What does REMOTING cost, on identical work?
//!
//! `bench_forwarded` measures one pass in isolation, which answers "how fast is the render hop"
//! but not the question the project is actually judged on: **how much does a frame cost here
//! versus on bare metal?** Comparing a remoted GNOME against a native `glxgears` answers nothing —
//! different workloads, different frame pacing, no shared unit.
//!
//! So this measures ONE workload — a batch of N full-frame passes, the shape the live compositor
//! submits (~8.6 segments per batch, ~13.7 per displayed frame at 1080p) — under four datapaths that
//! differ ONLY in what the remoting adds:
//!
//!   NATIVO   the surface stays resident in VRAM: `PassLoad::Resident`, `write_back = false`, no
//!            present copy. This is what the GPU does for a compositor whose framebuffer it already
//!            owns — the floor any remoting scheme is trying to reach.
//!   REMOTO   the frame is CPU-copied out of guest RAM to seed the LOAD (`PassLoad::Preload`),
//!            rendered, read back, and copied into the guest's scanout. Four full-frame traversals.
//!   ZEROCOPY the same, with the seed IMPORTED instead of copied (`PassLoad::GuestPages`): the GPU
//!            DMAs the previous frame straight out of the guest's own pages.
//!   ZC-AMBOS both directions imported: the finished frame is written back into those same pages
//!            (`render_forwarded_batch_present_into`), so the CPU touches none of it. This is the
//!            shipping path.
//!
//! Each line is the cost the one before it did not have to pay, and ZC-AMBOS − NATIVO is what
//! remoting still costs once the transport has stopped copying — the number any further work has to
//! attack. Measured on this A5000 at 1080p×9: 141 / 3173 / 2358 / 1530 us per batch.
//!
//! Same GPU, same passes, same submit, same process. The difference between them IS the tax, and it
//! is a number rather than an argument.
//!
//! Env: BENCH_SEGS (segments per batch, default 9), BENCH_FRAMES, BENCH_W/BENCH_H, BENCH_WARMUP.
//! Pin the card with INFINIGPU_GPU (this host has two A5000s and only one of them is healthy).

use infinigpu_replay::{BatchSegment, ForwardedDraw, HostGpu, PassLoad};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::time::Instant;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn pct(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let i = ((sorted.len() as f64 * p).ceil() as usize).saturating_sub(1).min(sorted.len() - 1);
    sorted[i]
}

fn stats(name: &str, mut s: Vec<u64>, segs: usize) -> u64 {
    s.sort_unstable();
    let mean = if s.is_empty() { 0 } else { (s.iter().map(|&x| x as u128).sum::<u128>() / s.len() as u128) as u64 };
    println!(
        "  {name:<8} n={:<5} mean={mean:>7}us  p50={:>7}us  p99={:>7}us   ({:>6}us/segmento)",
        s.len(),
        pct(&s, 0.50),
        pct(&s, 0.99),
        if segs > 0 { mean / segs as u64 } else { 0 },
    );
    mean
}

fn main() {
    let segs_n = env_usize("BENCH_SEGS", 9);
    let frames = env_usize("BENCH_FRAMES", 400);
    let warmup = env_usize("BENCH_WARMUP", 30);
    let (w, h) = (env_usize("BENCH_W", 1920) as u32, env_usize("BENCH_H", 1080) as u32);

    let gpu = match HostGpu::open() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("bench_compositor: cannot open GPU: {e}");
            std::process::exit(1);
        }
    };
    eprintln!(
        "bench_compositor: device={} {w}x{h} segs/batch={segs_n} frames={frames}",
        gpu.device_name()
    );

    let bg = [0.02f32, 0.02, 0.03, 1.0];
    // One `ForwardedDraw` per segment rather than a clone of one: the type borrows its SPIR-V and
    // is deliberately not `Clone`, and `builtin_triangle` hands back the same static payload each
    // time, so N of them is the same work the compositor's N segments are.
    let batch: Vec<BatchSegment<'_>> = (0..segs_n)
        .map(|_| BatchSegment { bg, draw: ForwardedDraw::builtin_triangle() })
        .collect();

    // The guest's scanout and the bytes the LOAD is seeded from. Both full frames, as in production.
    let bytes = (w as usize) * (h as usize) * 4;
    // PAGE-ALIGNED, with a page of slack: the import rounds the base DOWN and the span UP to the
    // device's `minImportedHostPointerAlignment`, so a plain `Vec`'s pointer would have it mapping
    // pages that are not ours. Guest scanout RAM is page-aligned by construction; this stands in for
    // it honestly rather than measuring an import that would never happen in production.
    let layout = Layout::from_size_align(bytes + 4096, 4096).expect("layout");
    // SAFETY: nonzero layout; zeroed so every byte is initialised; freed with the same layout below.
    let prev_raw = unsafe { alloc_zeroed(layout) };
    assert!(!prev_raw.is_null(), "alloc");
    // SAFETY: `prev_raw` is valid and initialised for `bytes` and outlives every use below.
    let prev = unsafe { std::slice::from_raw_parts(prev_raw as *const u8, bytes) };
    let mut scanout = vec![0u8; bytes];
    // A stable, non-zero target so the scratch cache keeps ONE resident surface across iterations —
    // exactly the state the compositor leaves it in, and what makes `Resident` meaningful.
    const TARGET: u64 = 0x1_0000_0000;

    // NATIVE: nothing enters or leaves guest memory. The passes run over a surface the GPU already
    // holds and keeps holding — the bare-metal floor for this much rendering.
    let native = |_: &mut Vec<u8>| -> bool {
        gpu.render_forwarded_batch_present(
            w, h, PassLoad::Resident, 0, 1, TARGET, false, &batch, &mut |_: &[u8]| true,
        )
        .is_ok()
    };
    // REMOTED: seed from guest RAM, render, read back, copy into the guest scanout.
    let remoted = |dst: &mut Vec<u8>| -> bool {
        gpu.render_forwarded_batch_present(
            w,
            h,
            PassLoad::Preload(prev),
            0,
            1,
            TARGET,
            true,
            &batch,
            &mut |px: &[u8]| {
                dst[..px.len()].copy_from_slice(px);
                true
            },
        )
        .is_ok()
    };
    // ZEROCOPY: the identical frame, seeded by importing the guest's pages instead of copying them.
    let zerocopy = |dst: &mut Vec<u8>| -> bool {
        gpu.render_forwarded_batch_present(
            w,
            h,
            PassLoad::GuestPages { addr: prev_raw as usize, len: bytes },
            0,
            1,
            TARGET,
            true,
            &batch,
            &mut |px: &[u8]| {
                dst[..px.len()].copy_from_slice(px);
                true
            },
        )
        .is_ok()
    };

    // The scanout is passed in rather than captured: the priming loop below needs it too, and a
    // closure that captured it mutably would own it for the rest of the function.
    let run = |label: &str, f: &dyn Fn(&mut Vec<u8>) -> bool, buf: &mut Vec<u8>| -> u64 {
        for _ in 0..warmup {
            f(buf);
        }
        let mut s = Vec::with_capacity(frames);
        for _ in 0..frames {
            let t = Instant::now();
            let ok = f(buf);
            let us = t.elapsed().as_micros() as u64;
            if ok {
                s.push(us);
            } else {
                eprintln!("bench_compositor: {label} FAILED — number below is not meaningful");
            }
        }
        stats(label, s, segs_n)
    };

    println!("\nlote de {segs_n} pases de {w}x{h}, un submit, un fence:");
    // `Resident` is a CLAIM about a surface the host already holds, and on a cold cache it holds
    // none — so prime it with the path that creates one. Measuring NATIVE first without this
    // reported zero samples and a wall of failures, which is the honest outcome of asking the GPU
    // to load from an image that does not exist yet.
    for _ in 0..warmup.max(2) {
        remoted(&mut scanout);
    }
    // ZC-AMBOS: both directions imported. The seed is read out of the guest's pages and the finished
    // frame is written back into them, so not one byte of the frame is touched by the CPU. This is
    // the shipping datapath the two halves add up to, and the honest end-to-end number for what
    // remoting costs once the transport stops copying.
    let zc_both = |_: &mut Vec<u8>| -> bool {
        gpu.render_forwarded_batch_present_into(
            w,
            h,
            PassLoad::GuestPages { addr: prev_raw as usize, len: bytes },
            0,
            1,
            TARGET,
            true,
            Some((prev_raw as usize, bytes)),
            &batch,
            // Never called: the GPU delivered the frame itself. Left as a hard failure rather than a
            // no-op so a silent regression to the copy path shows up as a failed run, not as a
            // number that quietly went back up.
            &mut |_: &[u8]| panic!("bench_compositor: the present callback ran on the zero-copy path"),
        )
        .is_ok()
    };

    let t_native = run("NATIVO", &native, &mut scanout);
    let t_remoted = run("REMOTO", &remoted, &mut scanout);
    let t_zc = run("ZEROCOPY", &zerocopy, &mut scanout);
    let t_zc_np = run("ZC-AMBOS", &zc_both, &mut scanout);
    std::hint::black_box(&scanout);

    if t_native > 0 {
        let tax = |t: u64| (t as f64 - t_native as f64) / t_native as f64 * 100.0;
        println!(
            "\n  sobrecoste de remoting: copia {:+.0}%  ·  zero-copy {:+.0}%   (nativo = {t_native}us/lote)",
            tax(t_remoted),
            tax(t_zc),
        );
        if t_remoted > t_zc {
            println!(
                "  el import del seed ahorra {}us/lote ({:.0}% del coste de remoting)",
                t_remoted - t_zc,
                (t_remoted - t_zc) as f64 / (t_remoted - t_native).max(1) as f64 * 100.0,
            );
        }
        println!(
            "  el import del destino ahorra otros {}us/lote  ·  ambos sentidos = {}us ({:+.0}% sobre nativo)",
            t_zc.saturating_sub(t_zc_np),
            t_zc_np,
            tax(t_zc_np),
        );
        // What a 60 Hz frame allows, against what a frame costs here. The live desktop issues ~1.6
        // batches per displayed frame, so a batch has ~10.4 ms of a 16.67 ms frame to fit in.
        println!(
            "  presupuesto 60 Hz: 16667us/frame. Con {segs_n} seg/lote y ~1.6 lotes/frame → \
             nativo {:.1}ms/frame, copia {:.1}ms/frame, zero-copy {:.1}ms/frame",
            t_native as f64 * 1.6 / 1000.0,
            t_remoted as f64 * 1.6 / 1000.0,
            t_zc_np as f64 * 1.6 / 1000.0,
        );
    }
    unsafe { dealloc(prev_raw, layout) };
}
