//! Headless probe: connect, decode N frames, verify them, and optionally save the last
//! as a PPM — no window. This is the CI/dev path (works on a box with no display) and
//! proves the whole net → protocol → decode pipeline against a running server.

use crate::stream::{run_stream, CursorSlot, DecodedFrame, FrameSlot};
use std::sync::Arc;
use std::error::Error;
use std::fs::File;
use std::io::Write;

pub fn run(url: &str, frames: usize, out: Option<&str>) -> Result<(), Box<dyn Error>> {
    let mut got = 0usize;
    let mut keyframes = 0usize;
    let mut last: Option<DecodedFrame> = None;

    // No pool: this path takes a handful of frames and exits, so per-frame allocation is both correct
    // and simpler than keeping a recycler alive for it.
    run_stream(url, None::<std::sync::mpsc::Receiver<String>>, None::<Arc<CursorSlot>>,
               None::<Arc<FrameSlot>>, |f| {
        got += 1;
        if f.keyframe {
            keyframes += 1;
        }
        // Count non-black pixels so we can assert real content flowed, not a blank frame.
        let nonblank = f
            .bgra
            .chunks_exact(4)
            .filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
            .count();
        println!(
            "  frame seq={:<4} {}x{} {:>7} non-black px {}",
            f.seq,
            f.width,
            f.height,
            nonblank,
            if f.keyframe { "[KEY]" } else { "" }
        );
        last = Some(f);
        got < frames
    }, /*on_cursor*/ || {})?;

    let last = last.ok_or("no frames decoded")?;
    println!("\nDecoded {got} frame(s), {keyframes} keyframe(s); last = {}x{}", last.width, last.height);

    if let Some(path) = out {
        write_ppm(path, &last)?;
        println!("Saved last frame: {path}");
    }
    if got < frames {
        return Err(format!("stream ended after {got}/{frames} frames").into());
    }
    let nonblank = last
        .bgra
        .chunks_exact(4)
        .filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
        .count();
    if nonblank == 0 {
        return Err("last frame is entirely black — decode produced no content".into());
    }
    println!("OK — infiniPixel stream decoded to real BGRA frames.");
    Ok(())
}

fn write_ppm(path: &str, f: &DecodedFrame) -> Result<(), Box<dyn Error>> {
    let mut file = File::create(path)?;
    write!(file, "P6\n{} {}\n255\n", f.width, f.height)?;
    // BGRA → RGB. PPM is RGB-ordered, so the channels are reversed here rather than dropped:
    // writing the first three bytes verbatim would silently save every image with red and blue
    // swapped, which is exactly the kind of "it still produces a file" wrongness this tool exists
    // to catch.
    let mut rgb = Vec::with_capacity((f.width * f.height * 3) as usize);
    for px in f.bgra.chunks_exact(4) {
        rgb.extend_from_slice(&[px[2], px[1], px[0]]);
    }
    file.write_all(&rgb)?;
    Ok(())
}
