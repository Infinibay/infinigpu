use gpu_video::parameters::{
    ColorRange, CorruptedStateHandling, DecoderParameters, DecoderUsage, InputBytestreamFormatH264,
    VideoDeviceDescriptor, VideoInstanceDescriptor,
};
use gpu_video::{BytesDecoderH264, DecoderEvent, EncodedInputChunk, VideoInstance};
use infinigpu_proto::{VideoCodec, VideoFramePacket};
use openh264::formats::YUVSource;
use std::ffi::OsStr;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
#[cfg(target_os = "macos")]
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct DecodedFrame {
    pub width: u32,
    pub height: u32,
    /// Packed opaque `BGRA8` pixels (`[B, G, R, 0xFF]`), matching GPUI's `RenderImage` directly.
    pub bgra: Vec<u8>,
}

pub type FrameCallback = Arc<dyn Fn(DecodedFrame) + Send + Sync>;

const MAX_CSC_THREADS: usize = 8;
const MAX_POOLED_BGRA_BUFFERS: usize = 4;

fn bgra_pool() -> &'static Mutex<Vec<Vec<u8>>> {
    static POOL: OnceLock<Mutex<Vec<Vec<u8>>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(Vec::with_capacity(MAX_POOLED_BGRA_BUFFERS)))
}

/// Acquires a recycled `Vec<u8>` of exact length `len` (zero `mmap`/`munmap` TLB shootdowns
/// and zero redundant 8.3 MB `memset` when reusing a same-resolution frame buffer), or
/// allocates a fresh buffer if the pool is empty.
pub(crate) fn take_bgra_buffer(len: usize) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    if let Ok(mut pool) = bgra_pool().lock() {
        // Fast path: exact-length buffer already initialized — 0 memset, 0 page faults, 0 unsafe.
        if let Some(pos) = pool.iter().position(|v| v.len() == len) {
            return pool.swap_remove(pos);
        }
        if let Some(pos) = pool
            .iter()
            .position(|v| v.capacity() >= len && v.capacity() <= len.saturating_add(65536))
        {
            let mut buf = pool.swap_remove(pos);
            buf.resize(len, 0);
            return buf;
        }
    }
    // Intentionally use `Vec::with_capacity` + `resize` rather than `vec![0u8; len]` so glibc
    // reuses its warm heap arena (`malloc`) instead of `calloc` -> `mmap` + 2,025 minor page
    // faults + `munmap` TLB shootdowns per 1080p frame.
    #[allow(clippy::slow_vector_initialization)]
    let mut buf = Vec::with_capacity(len);
    buf.resize(len, 0);
    buf
}

/// Returns a displaced `DecodedFrame` BGRA buffer to the small recycle pool for reuse.
/// Retains `buf.len()` (already-initialized pixels) so same-resolution `take_bgra_buffer`
/// avoids a redundant 8.3 MB zero-fill `memset` before the decoder overwrites every pixel.
pub(crate) fn recycle_bgra_buffer(buf: Vec<u8>) {
    // Only pool video-sized buffers (avoid holding tiny or huge > 64 MiB allocations).
    if buf.capacity() < 64 * 1024 || buf.capacity() > 64 * 1024 * 1024 {
        return;
    }
    if let Ok(mut pool) = bgra_pool().lock() {
        if pool.len() < MAX_POOLED_BGRA_BUFFERS {
            pool.push(buf);
        }
    }
}

fn is_valid_dimensions(width: u16, height: u16) -> bool {
    crate::dm_core::is_valid_video_dims(width, height)
}

#[inline(always)]
fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline(always)]
fn write_bgra_full(dst: &mut [u8], y: i32, rv: i32, guv: i32, bu: i32) {
    dst[0] = clamp_u8(y + bu);
    dst[1] = clamp_u8(y + guv);
    dst[2] = clamp_u8(y + rv);
    dst[3] = 0xFF;
}

#[inline(always)]
fn write_bgra_limited(dst: &mut [u8], y: i32, rv: i32, guv: i32, bu: i32) {
    let c = (y - 16) * 298;
    dst[0] = clamp_u8((c + bu) >> 8);
    dst[1] = clamp_u8((c + guv) >> 8);
    dst[2] = clamp_u8((c + rv) >> 8);
    dst[3] = 0xFF;
}

#[inline(always)]
fn convert_nv12_single_row(
    y_row: &[u8],
    uv_row: &[u8],
    width: usize,
    full_range: bool,
    bt709: bool,
    dst_row: &mut [u8],
) {
    let uv_stride = width & !1;
    let has_odd_col = (width & 1) != 0;
    for ((yp, uvp), dp) in y_row
        .as_chunks::<2>()
        .0
        .iter()
        .zip(uv_row[..uv_stride].as_chunks::<2>().0.iter())
        .zip(dst_row.as_chunks_mut::<8>().0.iter_mut())
    {
        let u = uvp[0] as i32 - 128;
        let v = uvp[1] as i32 - 128;
        if full_range {
            let (rv, guv, bu) = if bt709 {
                ((403 * v + 128) >> 8, (-48 * u - 120 * v + 128) >> 8, (475 * u + 128) >> 8)
            } else {
                ((359 * v + 128) >> 8, (-88 * u - 183 * v + 128) >> 8, (454 * u + 128) >> 8)
            };
            write_bgra_full(&mut dp[0..4], yp[0] as i32, rv, guv, bu);
            write_bgra_full(&mut dp[4..8], yp[1] as i32, rv, guv, bu);
        } else {
            let (rv, guv, bu) = if bt709 {
                (459 * v + 128, -55 * u - 136 * v + 128, 541 * u + 128)
            } else {
                (409 * v + 128, -100 * u - 208 * v + 128, 516 * u + 128)
            };
            write_bgra_limited(&mut dp[0..4], yp[0] as i32, rv, guv, bu);
            write_bgra_limited(&mut dp[4..8], yp[1] as i32, rv, guv, bu);
        }
    }
    if has_odd_col && uv_stride >= 2 {
        let u = uv_row[uv_stride - 2] as i32 - 128;
        let v = uv_row[uv_stride - 1] as i32 - 128;
        let off = (width - 1) * 4;
        if full_range {
            let (rv, guv, bu) = if bt709 {
                ((403 * v + 128) >> 8, (-48 * u - 120 * v + 128) >> 8, (475 * u + 128) >> 8)
            } else {
                ((359 * v + 128) >> 8, (-88 * u - 183 * v + 128) >> 8, (454 * u + 128) >> 8)
            };
            write_bgra_full(&mut dst_row[off..off + 4], y_row[width - 1] as i32, rv, guv, bu);
        } else {
            let (rv, guv, bu) = if bt709 {
                (459 * v + 128, -55 * u - 136 * v + 128, 541 * u + 128)
            } else {
                (409 * v + 128, -100 * u - 208 * v + 128, 516 * u + 128)
            };
            write_bgra_limited(&mut dst_row[off..off + 4], y_row[width - 1] as i32, rv, guv, bu);
        }
    } else if has_odd_col {
        let off = (width - 1) * 4;
        if full_range {
            write_bgra_full(&mut dst_row[off..off + 4], y_row[width - 1] as i32, 0, 0, 0);
        } else {
            write_bgra_limited(&mut dst_row[off..off + 4], y_row[width - 1] as i32, 128, 128, 128);
        }
    }
}

/// Bit-exact AVX2 SIMD converter for 2x2 NV12 blocks -> packed opaque BGRA8 (`[B, G, R, 0xFF]`).
/// Processes 8 pixels (32 BGRA bytes) per row = 16 pixels per iteration across a row pair,
/// falling back to the scalar tail for the final `< 8` pixels.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn nv12_to_bgra_pairs_avx2(
    y_rows: &[u8],
    uv_rows: &[u8],
    width: usize,
    num_pairs: usize,
    full_range: bool,
    bt709: bool,
    dst_rows: &mut [u8],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let row_bytes = width * 4;
    let uv_stride = width & !1;
    let simd_cols = uv_stride & !7; // multiple of 8 pixels (= 4 UV pairs)
    let (cr_v, cg_u, cg_v, cb_u) = if full_range {
        if bt709 {
            (403, -48, -120, 475)
        } else {
            (359, -88, -183, 454)
        }
    } else if bt709 {
        (459, -55, -136, 541)
    } else {
        (409, -100, -208, 516)
    };

    let v_128 = _mm256_set1_epi32(128);
    let v_16 = _mm256_set1_epi32(16);
    let v_298 = _mm256_set1_epi32(298);
    let v_cr_v = _mm256_set1_epi32(cr_v);
    let v_cg_u = _mm256_set1_epi32(cg_u);
    let v_cg_v = _mm256_set1_epi32(cg_v);
    let v_cb_u = _mm256_set1_epi32(cb_u);
    let v_zero = _mm256_setzero_si256();
    let v_255 = _mm256_set1_epi32(255);
    let v_alpha = _mm256_set1_epi32(0xFF00_0000u32 as i32);

    // Shuffle 8 interleaved [u0,v0, u1,v1, u2,v2, u3,v3] bytes into 8 duplicated U / V lanes.
    let shuf_u = _mm256_setr_epi8(
        0, -1, -1, -1, 0, -1, -1, -1, 2, -1, -1, -1, 2, -1, -1, -1,
        4, -1, -1, -1, 4, -1, -1, -1, 6, -1, -1, -1, 6, -1, -1, -1,
    );
    let shuf_v = _mm256_setr_epi8(
        1, -1, -1, -1, 1, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
        5, -1, -1, -1, 5, -1, -1, -1, 7, -1, -1, -1, 7, -1, -1, -1,
    );

    #[inline(always)]
    unsafe fn pack_bgra8(b: __m256i, g: __m256i, r: __m256i, v_zero: __m256i, v_255: __m256i, v_alpha: __m256i) -> __m256i {
        let bc = _mm256_min_epi32(_mm256_max_epi32(b, v_zero), v_255);
        let gc = _mm256_min_epi32(_mm256_max_epi32(g, v_zero), v_255);
        let rc = _mm256_min_epi32(_mm256_max_epi32(r, v_zero), v_255);
        let bg = _mm256_or_si256(bc, _mm256_slli_epi32(gc, 8));
        let ra = _mm256_or_si256(_mm256_slli_epi32(rc, 16), v_alpha);
        _mm256_or_si256(bg, ra)
    }

    for p in 0..num_pairs {
        let y0 = &y_rows[(p * 2) * width..(p * 2 + 1) * width];
        let y1 = &y_rows[(p * 2 + 1) * width..(p * 2 + 2) * width];
        let uv = &uv_rows[p * width..p * width + uv_stride];
        let (d0, d1) = dst_rows[p * 2 * row_bytes..(p * 2 + 2) * row_bytes].split_at_mut(row_bytes);

        let mut x = 0usize;
        while x < simd_cols {
            // Load 8 UV bytes into low 64 bits of both 128-bit lanes so pshufb can index 0..7.
            let uv_q = (uv.as_ptr().add(x) as *const i64).read_unaligned();
            let uv_vec = _mm256_set1_epi64x(uv_q);
            let u = _mm256_sub_epi32(_mm256_shuffle_epi8(uv_vec, shuf_u), v_128);
            let v = _mm256_sub_epi32(_mm256_shuffle_epi8(uv_vec, shuf_v), v_128);

            let y0_raw = _mm_loadl_epi64(y0.as_ptr().add(x) as *const __m128i);
            let y1_raw = _mm_loadl_epi64(y1.as_ptr().add(x) as *const __m128i);
            let y0_i32 = _mm256_cvtepu8_epi32(y0_raw);
            let y1_i32 = _mm256_cvtepu8_epi32(y1_raw);

            let (px0, px1) = if full_range {
                let rv = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(v_cr_v, v), v_128), 8);
                let guv = _mm256_srai_epi32(
                    _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_mullo_epi32(v_cg_u, u), _mm256_mullo_epi32(v_cg_v, v)),
                        v_128,
                    ),
                    8,
                );
                let bu = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(v_cb_u, u), v_128), 8);

                let out0 = pack_bgra8(
                    _mm256_add_epi32(y0_i32, bu),
                    _mm256_add_epi32(y0_i32, guv),
                    _mm256_add_epi32(y0_i32, rv),
                    v_zero,
                    v_255,
                    v_alpha,
                );
                let out1 = pack_bgra8(
                    _mm256_add_epi32(y1_i32, bu),
                    _mm256_add_epi32(y1_i32, guv),
                    _mm256_add_epi32(y1_i32, rv),
                    v_zero,
                    v_255,
                    v_alpha,
                );
                (out0, out1)
            } else {
                let rv = _mm256_add_epi32(_mm256_mullo_epi32(v_cr_v, v), v_128);
                let guv = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_mullo_epi32(v_cg_u, u), _mm256_mullo_epi32(v_cg_v, v)),
                    v_128,
                );
                let bu = _mm256_add_epi32(_mm256_mullo_epi32(v_cb_u, u), v_128);

                let c0 = _mm256_mullo_epi32(_mm256_sub_epi32(y0_i32, v_16), v_298);
                let c1 = _mm256_mullo_epi32(_mm256_sub_epi32(y1_i32, v_16), v_298);
                let out0 = pack_bgra8(
                    _mm256_srai_epi32(_mm256_add_epi32(c0, bu), 8),
                    _mm256_srai_epi32(_mm256_add_epi32(c0, guv), 8),
                    _mm256_srai_epi32(_mm256_add_epi32(c0, rv), 8),
                    v_zero,
                    v_255,
                    v_alpha,
                );
                let out1 = pack_bgra8(
                    _mm256_srai_epi32(_mm256_add_epi32(c1, bu), 8),
                    _mm256_srai_epi32(_mm256_add_epi32(c1, guv), 8),
                    _mm256_srai_epi32(_mm256_add_epi32(c1, rv), 8),
                    v_zero,
                    v_255,
                    v_alpha,
                );
                (out0, out1)
            };

            _mm256_storeu_si256(d0.as_mut_ptr().add(x * 4) as *mut __m256i, px0);
            _mm256_storeu_si256(d1.as_mut_ptr().add(x * 4) as *mut __m256i, px1);
            x += 8;
        }

        // Scalar tail for remaining `< 8` pixels (exact match with `nv12_to_bgra_pairs_scalar`).
        if x < uv_stride {
            convert_nv12_single_row(
                &y0[x..uv_stride],
                &uv[x..uv_stride],
                uv_stride - x,
                full_range,
                bt709,
                &mut d0[x * 4..uv_stride * 4],
            );
            convert_nv12_single_row(
                &y1[x..uv_stride],
                &uv[x..uv_stride],
                uv_stride - x,
                full_range,
                bt709,
                &mut d1[x * 4..uv_stride * 4],
            );
        }
        if (width & 1) != 0 && uv_stride >= 2 {
            let u = uv[uv_stride - 2] as i32 - 128;
            let v = uv[uv_stride - 1] as i32 - 128;
            let off = (width - 1) * 4;
            if full_range {
                let rv = (cr_v * v + 128) >> 8;
                let guv = (cg_u * u + cg_v * v + 128) >> 8;
                let bu = (cb_u * u + 128) >> 8;
                write_bgra_full(&mut d0[off..off + 4], y0[width - 1] as i32, rv, guv, bu);
                write_bgra_full(&mut d1[off..off + 4], y1[width - 1] as i32, rv, guv, bu);
            } else {
                let rv = cr_v * v + 128;
                let guv = cg_u * u + cg_v * v + 128;
                let bu = cb_u * u + 128;
                write_bgra_limited(&mut d0[off..off + 4], y0[width - 1] as i32, rv, guv, bu);
                write_bgra_limited(&mut d1[off..off + 4], y1[width - 1] as i32, rv, guv, bu);
            }
        }
    }
}

/// Converts `num_pairs` pairs of NV12 rows (i.e. `num_pairs * 2` output rows) directly into
/// packed opaque BGRA8 (`[B, G, R, 0xFF]`). Uses runtime-dispatched AVX2 SIMD when available,
/// with a bit-exact scalar fallback.
fn nv12_to_bgra_pairs(
    y_rows: &[u8],
    uv_rows: &[u8],
    width: usize,
    num_pairs: usize,
    full_range: bool,
    bt709: bool,
    dst_rows: &mut [u8],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if width >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                nv12_to_bgra_pairs_avx2(y_rows, uv_rows, width, num_pairs, full_range, bt709, dst_rows);
            }
            return;
        }
    }
    nv12_to_bgra_pairs_scalar(y_rows, uv_rows, width, num_pairs, full_range, bt709, dst_rows);
}

fn nv12_to_bgra_pairs_scalar(
    y_rows: &[u8],
    uv_rows: &[u8],
    width: usize,
    num_pairs: usize,
    full_range: bool,
    bt709: bool,
    dst_rows: &mut [u8],
) {
    let row_bytes = width * 4;
    let uv_stride = width & !1;
    let has_odd_col = (width & 1) != 0;

    if full_range {
        let (cr_v, cg_u, cg_v, cb_u) = if bt709 {
            (403, -48, -120, 475)
        } else {
            (359, -88, -183, 454)
        };
        for p in 0..num_pairs {
            let y0 = &y_rows[(p * 2) * width..(p * 2 + 1) * width];
            let y1 = &y_rows[(p * 2 + 1) * width..(p * 2 + 2) * width];
            let uv = &uv_rows[p * width..p * width + uv_stride];
            let (d0, d1) = dst_rows[p * 2 * row_bytes..(p * 2 + 2) * row_bytes].split_at_mut(row_bytes);

            for ((((yp0, yp1), uvp), dp0), dp1) in y0
                .as_chunks::<2>()
                .0
                .iter()
                .zip(y1.as_chunks::<2>().0.iter())
                .zip(uv.as_chunks::<2>().0.iter())
                .zip(d0.as_chunks_mut::<8>().0.iter_mut())
                .zip(d1.as_chunks_mut::<8>().0.iter_mut())
            {
                let u = uvp[0] as i32 - 128;
                let v = uvp[1] as i32 - 128;
                let rv = (cr_v * v + 128) >> 8;
                let guv = (cg_u * u + cg_v * v + 128) >> 8;
                let bu = (cb_u * u + 128) >> 8;

                write_bgra_full(&mut dp0[0..4], yp0[0] as i32, rv, guv, bu);
                write_bgra_full(&mut dp0[4..8], yp0[1] as i32, rv, guv, bu);
                write_bgra_full(&mut dp1[0..4], yp1[0] as i32, rv, guv, bu);
                write_bgra_full(&mut dp1[4..8], yp1[1] as i32, rv, guv, bu);
            }

            if has_odd_col && uv_stride >= 2 {
                let u = uv[uv_stride - 2] as i32 - 128;
                let v = uv[uv_stride - 1] as i32 - 128;
                let rv = (cr_v * v + 128) >> 8;
                let guv = (cg_u * u + cg_v * v + 128) >> 8;
                let bu = (cb_u * u + 128) >> 8;
                let off = (width - 1) * 4;
                write_bgra_full(&mut d0[off..off + 4], y0[width - 1] as i32, rv, guv, bu);
                write_bgra_full(&mut d1[off..off + 4], y1[width - 1] as i32, rv, guv, bu);
            }
        }
    } else {
        let (cr_v, cg_u, cg_v, cb_u) = if bt709 {
            (459, -55, -136, 541)
        } else {
            (409, -100, -208, 516)
        };
        for p in 0..num_pairs {
            let y0 = &y_rows[(p * 2) * width..(p * 2 + 1) * width];
            let y1 = &y_rows[(p * 2 + 1) * width..(p * 2 + 2) * width];
            let uv = &uv_rows[p * width..p * width + uv_stride];
            let (d0, d1) = dst_rows[p * 2 * row_bytes..(p * 2 + 2) * row_bytes].split_at_mut(row_bytes);

            for ((((yp0, yp1), uvp), dp0), dp1) in y0
                .as_chunks::<2>()
                .0
                .iter()
                .zip(y1.as_chunks::<2>().0.iter())
                .zip(uv.as_chunks::<2>().0.iter())
                .zip(d0.as_chunks_mut::<8>().0.iter_mut())
                .zip(d1.as_chunks_mut::<8>().0.iter_mut())
            {
                let u = uvp[0] as i32 - 128;
                let v = uvp[1] as i32 - 128;
                let rv = cr_v * v + 128;
                let guv = cg_u * u + cg_v * v + 128;
                let bu = cb_u * u + 128;

                write_bgra_limited(&mut dp0[0..4], yp0[0] as i32, rv, guv, bu);
                write_bgra_limited(&mut dp0[4..8], yp0[1] as i32, rv, guv, bu);
                write_bgra_limited(&mut dp1[0..4], yp1[0] as i32, rv, guv, bu);
                write_bgra_limited(&mut dp1[4..8], yp1[1] as i32, rv, guv, bu);
            }

            if has_odd_col && uv_stride >= 2 {
                let u = uv[uv_stride - 2] as i32 - 128;
                let v = uv[uv_stride - 1] as i32 - 128;
                let rv = cr_v * v + 128;
                let guv = cg_u * u + cg_v * v + 128;
                let bu = cb_u * u + 128;
                let off = (width - 1) * 4;
                write_bgra_limited(&mut d0[off..off + 4], y0[width - 1] as i32, rv, guv, bu);
                write_bgra_limited(&mut d1[off..off + 4], y1[width - 1] as i32, rv, guv, bu);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CscJobKind {
    Nv12,
    Yuv420,
}

struct PoolState {
    generation: u64,
    kind: CscJobKind,
    y_ptr: usize,
    uv_ptr: usize,
    v_ptr: usize,
    dst_ptr: usize,
    width: usize,
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    total_pairs: usize,
    n_chunks: usize,
    full_range: bool,
    bt709: bool,
    remaining: usize,
}

struct PoolShared {
    state: Mutex<PoolState>,
    work_cvar: Condvar,
    done_cvar: Condvar,
}

/// RAII guard ensuring caller waits for all background workers before returning or unwinding,
/// preventing use-after-free of borrowed pixel buffers if chunk `n_workers` panics.
struct WaitGuard<'a>(&'a PoolShared);

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self.0.state.lock().unwrap_or_else(|p| p.into_inner());
        while guard.remaining > 0 {
            guard = self.0.done_cvar.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
    }
}

/// Persistent worker pool for NV12 -> BGRA conversion, avoiding per-frame OS thread
/// spawn/join overhead (`std::thread::scope`) at 60-120+ FPS.
struct ColorConvertPool {
    dispatch_lock: Mutex<()>,
    n_workers: usize,
    shared: Arc<PoolShared>,
}

/// # Safety
/// The caller must keep `y_ptr`, `uv_ptr`, and `dst_ptr` valid for the entire chunk and
/// ensure no two chunks overlap in `dst_ptr` (guaranteed by distinct `chunk_idx` in `0..n_chunks`).
#[allow(clippy::too_many_arguments)]
unsafe fn process_nv12_chunk(
    y_ptr: usize,
    uv_ptr: usize,
    dst_ptr: usize,
    width: usize,
    total_pairs: usize,
    n_chunks: usize,
    chunk_idx: usize,
    full_range: bool,
    bt709: bool,
) {
    let pairs_per_chunk = total_pairs.div_ceil(n_chunks);
    let start_pair = (chunk_idx * pairs_per_chunk).min(total_pairs);
    let end_pair = ((chunk_idx + 1) * pairs_per_chunk).min(total_pairs);
    let num_pairs = end_pair - start_pair;
    if num_pairs == 0 {
        return;
    }
    let y_off = start_pair * 2 * width;
    let uv_off = start_pair * width;
    let dst_off = start_pair * 2 * width * 4;
    let y_slice = unsafe { std::slice::from_raw_parts((y_ptr as *const u8).add(y_off), num_pairs * 2 * width) };
    let uv_slice = unsafe { std::slice::from_raw_parts((uv_ptr as *const u8).add(uv_off), num_pairs * width) };
    let dst_slice = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(dst_off), num_pairs * 2 * width * 4) };
    nv12_to_bgra_pairs(y_slice, uv_slice, width, num_pairs, full_range, bt709, dst_slice);
}

/// # Safety
/// The caller must keep `y_ptr`, `u_ptr`, `v_ptr`, and `dst_ptr` valid for the entire chunk and
/// ensure no two chunks overlap in `dst_ptr` (guaranteed by distinct `chunk_idx` in `0..n_chunks`).
#[allow(clippy::too_many_arguments)]
unsafe fn process_yuv420_chunk(
    y_ptr: usize,
    u_ptr: usize,
    v_ptr: usize,
    dst_ptr: usize,
    width: usize,
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    total_pairs: usize,
    n_chunks: usize,
    chunk_idx: usize,
    bt709: bool,
) {
    let pairs_per_chunk = total_pairs.div_ceil(n_chunks);
    let start_pair = (chunk_idx * pairs_per_chunk).min(total_pairs);
    let end_pair = ((chunk_idx + 1) * pairs_per_chunk).min(total_pairs);
    let num_pairs = end_pair - start_pair;
    if num_pairs == 0 {
        return;
    }
    let y_off = start_pair * 2 * y_stride;
    let u_off = start_pair * u_stride;
    let v_off = start_pair * v_stride;
    let dst_off = start_pair * 2 * width * 4;
    let y_slice = unsafe {
        std::slice::from_raw_parts((y_ptr as *const u8).add(y_off), num_pairs * 2 * y_stride)
    };
    let u_slice =
        unsafe { std::slice::from_raw_parts((u_ptr as *const u8).add(u_off), num_pairs * u_stride) };
    let v_slice =
        unsafe { std::slice::from_raw_parts((v_ptr as *const u8).add(v_off), num_pairs * v_stride) };
    let dst_slice = unsafe {
        std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(dst_off), num_pairs * 2 * width * 4)
    };
    yuv420_to_bgra_pairs(
        y_slice,
        u_slice,
        v_slice,
        width,
        y_stride,
        u_stride,
        v_stride,
        num_pairs,
        bt709,
        dst_slice,
    );
}

impl ColorConvertPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<ColorConvertPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let total_threads = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, MAX_CSC_THREADS))
                .unwrap_or(1);
            let n_workers = total_threads.saturating_sub(1);
            let shared = Arc::new(PoolShared {
                state: Mutex::new(PoolState {
                    generation: 0,
                    kind: CscJobKind::Nv12,
                    y_ptr: 0,
                    uv_ptr: 0,
                    v_ptr: 0,
                    dst_ptr: 0,
                    width: 0,
                    y_stride: 0,
                    u_stride: 0,
                    v_stride: 0,
                    total_pairs: 0,
                    n_chunks: 1,
                    full_range: false,
                    bt709: false,
                    remaining: 0,
                }),
                work_cvar: Condvar::new(),
                done_cvar: Condvar::new(),
            });

            let mut spawned = 0usize;
            for _ in 0..n_workers {
                let worker_idx = spawned;
                let s = Arc::clone(&shared);
                if std::thread::Builder::new()
                    .name(format!("infinigpu-csc-{worker_idx}"))
                    .spawn(move || {
                        let mut last_gen = 0u64;
                        loop {
                            let (
                                kind,
                                y_ptr,
                                uv_ptr,
                                v_ptr,
                                dst_ptr,
                                width,
                                y_stride,
                                u_stride,
                                v_stride,
                                total_pairs,
                                n_chunks,
                                full_range,
                                bt709,
                            ) = {
                                let mut guard = s.state.lock().unwrap_or_else(|p| p.into_inner());
                                while guard.generation == last_gen {
                                    guard = s.work_cvar.wait(guard).unwrap_or_else(|p| p.into_inner());
                                }
                                last_gen = guard.generation;
                                (
                                    guard.kind,
                                    guard.y_ptr,
                                    guard.uv_ptr,
                                    guard.v_ptr,
                                    guard.dst_ptr,
                                    guard.width,
                                    guard.y_stride,
                                    guard.u_stride,
                                    guard.v_stride,
                                    guard.total_pairs,
                                    guard.n_chunks,
                                    guard.full_range,
                                    guard.bt709,
                                )
                            };
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                                match kind {
                                    CscJobKind::Nv12 => process_nv12_chunk(
                                        y_ptr,
                                        uv_ptr,
                                        dst_ptr,
                                        width,
                                        total_pairs,
                                        n_chunks,
                                        worker_idx,
                                        full_range,
                                        bt709,
                                    ),
                                    CscJobKind::Yuv420 => process_yuv420_chunk(
                                        y_ptr,
                                        uv_ptr,
                                        v_ptr,
                                        dst_ptr,
                                        width,
                                        y_stride,
                                        u_stride,
                                        v_stride,
                                        total_pairs,
                                        n_chunks,
                                        worker_idx,
                                        bt709,
                                    ),
                                }
                            }));
                            let mut guard = s.state.lock().unwrap_or_else(|p| p.into_inner());
                            guard.remaining = guard.remaining.saturating_sub(1);
                            if guard.remaining == 0 {
                                s.done_cvar.notify_one();
                            }
                        }
                    })
                    .is_ok()
                {
                    spawned += 1;
                }
            }

            Self {
                dispatch_lock: Mutex::new(()),
                n_workers: spawned,
                shared,
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        y_plane: &[u8],
        uv_plane: &[u8],
        dst: &mut [u8],
        width: usize,
        total_pairs: usize,
        full_range: bool,
        bt709: bool,
    ) {
        if self.n_workers == 0 {
            nv12_to_bgra_pairs(y_plane, uv_plane, width, total_pairs, full_range, bt709, dst);
            return;
        }
        let _serial = self.dispatch_lock.lock().unwrap_or_else(|p| p.into_inner());
        let n_workers = self.n_workers;
        let n_chunks = n_workers + 1;
        let y_ptr = y_plane.as_ptr() as usize;
        let uv_ptr = uv_plane.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;
        {
            let mut guard = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
            guard.generation = guard.generation.wrapping_add(1);
            guard.kind = CscJobKind::Nv12;
            guard.y_ptr = y_ptr;
            guard.uv_ptr = uv_ptr;
            guard.v_ptr = 0;
            guard.dst_ptr = dst_ptr;
            guard.width = width;
            guard.y_stride = width;
            guard.u_stride = width;
            guard.v_stride = 0;
            guard.total_pairs = total_pairs;
            guard.n_chunks = n_chunks;
            guard.full_range = full_range;
            guard.bt709 = bt709;
            guard.remaining = n_workers;
            self.shared.work_cvar.notify_all();
        }
        let _wait = WaitGuard(&self.shared);
        // Calling thread executes the final chunk while workers run in parallel.
        unsafe {
            process_nv12_chunk(
                y_ptr,
                uv_ptr,
                dst_ptr,
                width,
                total_pairs,
                n_chunks,
                n_workers,
                full_range,
                bt709,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_yuv420(
        &self,
        y_plane: &[u8],
        u_plane: &[u8],
        v_plane: &[u8],
        dst: &mut [u8],
        width: usize,
        y_stride: usize,
        u_stride: usize,
        v_stride: usize,
        total_pairs: usize,
        bt709: bool,
    ) {
        if self.n_workers == 0 {
            yuv420_to_bgra_pairs(
                y_plane, u_plane, v_plane, width, y_stride, u_stride, v_stride, total_pairs, bt709,
                dst,
            );
            return;
        }
        let _serial = self.dispatch_lock.lock().unwrap_or_else(|p| p.into_inner());
        let n_workers = self.n_workers;
        let n_chunks = n_workers + 1;
        let y_ptr = y_plane.as_ptr() as usize;
        let u_ptr = u_plane.as_ptr() as usize;
        let v_ptr = v_plane.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;
        {
            let mut guard = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
            guard.generation = guard.generation.wrapping_add(1);
            guard.kind = CscJobKind::Yuv420;
            guard.y_ptr = y_ptr;
            guard.uv_ptr = u_ptr;
            guard.v_ptr = v_ptr;
            guard.dst_ptr = dst_ptr;
            guard.width = width;
            guard.y_stride = y_stride;
            guard.u_stride = u_stride;
            guard.v_stride = v_stride;
            guard.total_pairs = total_pairs;
            guard.n_chunks = n_chunks;
            guard.full_range = false;
            guard.bt709 = bt709;
            guard.remaining = n_workers;
            self.shared.work_cvar.notify_all();
        }
        let _wait = WaitGuard(&self.shared);
        unsafe {
            process_yuv420_chunk(
                y_ptr,
                u_ptr,
                v_ptr,
                dst_ptr,
                width,
                y_stride,
                u_stride,
                v_stride,
                total_pairs,
                n_chunks,
                n_workers,
                bt709,
            );
        }
    }
}

/// Fast parallel integer BT.601/BT.709 NV12 -> opaque `BGRA8` conversion directly into GPUI's byte layout.
/// Uses BT.709 for HD content (`height >= 720`) matching host NVENC/VAAPI encoding.
pub fn nv12_to_bgra(nv12: &[u8], width: u32, height: u32, full_range: bool) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let y_len = w * h;
    let total_pairs = h / 2;
    let uv_rows_needed = h.div_ceil(2);
    let uv_len_min = w * total_pairs;
    if w == 0 || h == 0 || nv12.len() < y_len + uv_len_min {
        return Vec::new();
    }
    let bt709 = h >= 720;
    let y_plane = &nv12[..y_len];
    let uv_plane = &nv12[y_len..];
    let mut bgra = take_bgra_buffer(y_len * 4);

    if total_pairs > 0 {
        // Dispatch 720p/1080p/4K frames across the persistent `ColorConvertPool` so 1080p
        // NV12 -> BGRA finishes in ~0.3-0.4 ms instead of stalling on a single thread.
        let fast_single_thread_limit = 640 * 480;

        if y_len <= fast_single_thread_limit || total_pairs < 32 {
            nv12_to_bgra_pairs(
                y_plane,
                &uv_plane[..uv_len_min],
                w,
                total_pairs,
                full_range,
                bt709,
                &mut bgra[..total_pairs * 2 * w * 4],
            );
        } else {
            ColorConvertPool::global().dispatch(
                y_plane,
                &uv_plane[..uv_len_min],
                &mut bgra[..total_pairs * 2 * w * 4],
                w,
                total_pairs,
                full_range,
                bt709,
            );
        }
    }
    // Convert trailing odd scanline if height is odd.
    if (h & 1) != 0 {
        let last_y = &y_plane[(h - 1) * w..h * w];
        let uv_row_idx = if uv_plane.len() >= uv_rows_needed * w {
            uv_rows_needed - 1
        } else {
            total_pairs.saturating_sub(1)
        };
        let last_uv = if uv_plane.len() >= (uv_row_idx + 1) * w {
            &uv_plane[uv_row_idx * w..(uv_row_idx + 1) * w]
        } else {
            &[]
        };
        let last_dst = &mut bgra[(h - 1) * w * 4..h * w * 4];
        convert_nv12_single_row(last_y, last_uv, w, full_range, bt709, last_dst);
    }
    bgra
}

/// Native multi-vendor hardware H.264 decoder powered by `gpu-video`
/// (Vulkan Video on Linux/Windows for NVIDIA, AMD, Intel; VideoToolbox on macOS).
/// Zero subprocesses, zero OS pipes, synchronous `max_in_flight_submissions = 0`.
struct NativeHwDecoder {
    decoder: BytesDecoderH264,
    rx: Option<mpsc::Receiver<DecodedFrame>>,
    adapter_name: String,
    delivered_any: Arc<AtomicBool>,
    consecutive_errs: u32,
}

impl NativeHwDecoder {
    fn new(on_frame: Option<FrameCallback>) -> Result<Self, String> {
        let instance = VideoInstance::new(&VideoInstanceDescriptor {
            enable_validations: false,
            enable_api_dump: false,
        })
        .map_err(|e| format!("video instance init failed: {e}"))?;

        let pref_env = std::env::var("INFINIGPU_CLIENT_GPU")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());

        let mut adapters: Vec<_> = instance
            .iter_adapters()
            .map_err(|e| format!("video adapter enumeration failed: {e}"))?
            .filter(|a| a.supports_decoding() && a.info().decode_capabilities.h264.is_some())
            .collect();

        if adapters.is_empty() {
            return Err("no GPU adapter supports native H.264 decoding".into());
        }

        for (idx, a) in adapters.iter().enumerate() {
            let info = a.info();
            log::info!(
                "H.264 decode adapter [{idx}]: {} ({}, {:?}, vendor={})",
                info.name,
                info.driver_name,
                info.device_type,
                info.vendor
            );
        }

        let selected_idx = if let Some(ref pref) = pref_env {
            if let Ok(idx) = pref.parse::<usize>() {
                if idx < adapters.len() {
                    idx
                } else {
                    log::warn!(
                        "INFINIGPU_CLIENT_GPU={idx} out of range (0..{}); defaulting to auto-select",
                        adapters.len()
                    );
                    0
                }
            } else {
                let needle = pref.to_ascii_lowercase();
                adapters
                    .iter()
                    .position(|a| {
                        let info = a.info();
                        info.name.to_ascii_lowercase().contains(&needle)
                            || info.driver_name.to_ascii_lowercase().contains(&needle)
                            || info.vendor.to_ascii_lowercase().contains(&needle)
                    })
                    .unwrap_or_else(|| {
                        log::warn!(
                            "INFINIGPU_CLIENT_GPU='{pref}' matched no H.264 adapter; defaulting to auto-select"
                        );
                        0
                    })
            }
        } else {
            // Prefer discrete/integrated hardware GPUs over virtual/CPU adapters while keeping
            // enumeration order deterministic across identical GPUs.
            adapters
                .iter()
                .position(|a| {
                    matches!(
                        format!("{:?}", a.info().device_type).as_str(),
                        "DiscreteGpu" | "IntegratedGpu"
                    )
                })
                .unwrap_or(0)
        };
        if adapters.len() > 1 && pref_env.is_none() {
            log::info!(
                "Multiple H.264 decode adapters detected; selected [{selected_idx}]. Set INFINIGPU_CLIENT_GPU=<index|name> to match your display GPU."
            );
        }
        let adapter = adapters.swap_remove(selected_idx);
        let info = adapter.info().clone();
        let adapter_name = format!("{} ({})", info.name, info.driver_name);

        let device = adapter
            .create_device(&VideoDeviceDescriptor::default())
            .map_err(|e| format!("video device init failed on {adapter_name}: {e}"))?;

        let params = DecoderParameters {
            corrupted_state_handling: CorruptedStateHandling::Strict,
            bytestream_format: InputBytestreamFormatH264::AnnexB,
            usage_flags: DecoderUsage::Streaming,
            // 0 = wait synchronously for each submitted frame (lowest possible latency).
            max_in_flight_submissions: 0,
        };

        let (tx, rx) = if on_frame.is_none() {
            let (tx, rx) = mpsc::channel();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };

        let delivered_any = Arc::new(AtomicBool::new(false));
        let delivered_cb = Arc::clone(&delivered_any);

        let decoder = device
            .create_bytes_decoder_h264(params, move |out| {
                let full_range = out.metadata.color_range == ColorRange::Full;
                let bgra = nv12_to_bgra(&out.data.frame, out.data.width, out.data.height, full_range);
                if bgra.is_empty() {
                    return;
                }
                delivered_cb.store(true, Ordering::Relaxed);
                let frame = DecodedFrame {
                    width: out.data.width,
                    height: out.data.height,
                    bgra,
                };
                if let Some(cb) = &on_frame {
                    cb(frame);
                } else if let Some(tx) = &tx {
                    let _ = tx.send(frame);
                }
            })
            .map_err(|e| format!("H.264 hardware decoder creation failed on {adapter_name}: {e}"))?;

        Ok(Self {
            decoder,
            rx,
            adapter_name,
            delivered_any,
            consecutive_errs: 0,
        })
    }

    fn decode(&mut self, data: &[u8], pts: u64) -> Result<Option<DecodedFrame>, String> {
        self.decoder
            .process_event(DecoderEvent::DecodeChunk(EncodedInputChunk {
                data,
                pts: Some(pts),
            }))
            .map_err(|e| format!("{e}"))?;
        // Flush the Annex-B parser immediately so we don't wait for the next frame's start code.
        self.decoder
            .process_event(DecoderEvent::SignalFrameEnd)
            .map_err(|e| format!("{e}"))?;

        self.consecutive_errs = 0;

        if let Some(rx) = &self.rx {
            let mut latest = None;
            while let Ok(f) = rx.try_recv() {
                latest = Some(f);
            }
            // On Vulkan, max_in_flight_submissions=0 waits synchronously for the callback before
            // SignalFrameEnd returns, so an empty channel means no picture was emitted (e.g. SPS/PPS).
            #[cfg(target_os = "macos")]
            if latest.is_none() {
                if let Ok(f) = rx.recv_timeout(Duration::from_millis(2)) {
                    latest = Some(f);
                }
            }
            Ok(latest)
        } else {
            Ok(None)
        }
    }
}

/// Bit-exact AVX2 SIMD converter for 2x2 planar YUV420 (OpenH264) -> packed opaque BGRA8.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn yuv420_to_bgra_pairs_avx2(
    y_rows: &[u8],
    u_rows: &[u8],
    v_rows: &[u8],
    width: usize,
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    num_pairs: usize,
    bt709: bool,
    dst_rows: &mut [u8],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let row_bytes = width * 4;
    let uv_w = width / 2;
    let simd_cols = (uv_w & !3) * 2; // multiple of 8 pixels (= 4 U/V samples)
    let has_odd_col = (width & 1) != 0;
    let (cr_v, cg_u, cg_v, cb_u) = if bt709 {
        (459, -55, -136, 541)
    } else {
        (409, -100, -208, 516)
    };

    let v_128 = _mm256_set1_epi32(128);
    let v_16 = _mm256_set1_epi32(16);
    let v_298 = _mm256_set1_epi32(298);
    let v_cr_v = _mm256_set1_epi32(cr_v);
    let v_cg_u = _mm256_set1_epi32(cg_u);
    let v_cg_v = _mm256_set1_epi32(cg_v);
    let v_cb_u = _mm256_set1_epi32(cb_u);
    let v_zero = _mm256_setzero_si256();
    let v_255 = _mm256_set1_epi32(255);
    let v_alpha = _mm256_set1_epi32(0xFF00_0000u32 as i32);

    // Duplicate 4 chroma bytes [c0, c1, c2, c3] -> 8 i32 lanes [c0, c0, c1, c1, c2, c2, c3, c3].
    let dup_chroma = _mm256_setr_epi8(
        0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
        2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
    );

    #[inline(always)]
    unsafe fn pack_bgra8(
        b: __m256i,
        g: __m256i,
        r: __m256i,
        v_zero: __m256i,
        v_255: __m256i,
        v_alpha: __m256i,
    ) -> __m256i {
        let bc = _mm256_min_epi32(_mm256_max_epi32(b, v_zero), v_255);
        let gc = _mm256_min_epi32(_mm256_max_epi32(g, v_zero), v_255);
        let rc = _mm256_min_epi32(_mm256_max_epi32(r, v_zero), v_255);
        let bg = _mm256_or_si256(bc, _mm256_slli_epi32(gc, 8));
        let ra = _mm256_or_si256(_mm256_slli_epi32(rc, 16), v_alpha);
        _mm256_or_si256(bg, ra)
    }

    for p in 0..num_pairs {
        let y0 = &y_rows[(p * 2) * y_stride..(p * 2) * y_stride + width];
        let y1 = &y_rows[(p * 2 + 1) * y_stride..(p * 2 + 1) * y_stride + width];
        let u_row = &u_rows[p * u_stride..p * u_stride + uv_w];
        let v_row = &v_rows[p * v_stride..p * v_stride + uv_w];
        let (d0, d1) = dst_rows[p * 2 * row_bytes..(p * 2 + 2) * row_bytes].split_at_mut(row_bytes);

        let mut x = 0usize;
        while x < simd_cols {
            let ux = x / 2;
            let u4 = (u_row.as_ptr().add(ux) as *const i32).read_unaligned();
            let v4 = (v_row.as_ptr().add(ux) as *const i32).read_unaligned();
            let u = _mm256_sub_epi32(_mm256_shuffle_epi8(_mm256_set1_epi32(u4), dup_chroma), v_128);
            let v = _mm256_sub_epi32(_mm256_shuffle_epi8(_mm256_set1_epi32(v4), dup_chroma), v_128);

            let y0_raw = _mm_loadl_epi64(y0.as_ptr().add(x) as *const __m128i);
            let y1_raw = _mm_loadl_epi64(y1.as_ptr().add(x) as *const __m128i);
            let y0_i32 = _mm256_cvtepu8_epi32(y0_raw);
            let y1_i32 = _mm256_cvtepu8_epi32(y1_raw);

            let rv = _mm256_add_epi32(_mm256_mullo_epi32(v_cr_v, v), v_128);
            let guv = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(v_cg_u, u), _mm256_mullo_epi32(v_cg_v, v)),
                v_128,
            );
            let bu = _mm256_add_epi32(_mm256_mullo_epi32(v_cb_u, u), v_128);

            let c0 = _mm256_mullo_epi32(_mm256_sub_epi32(y0_i32, v_16), v_298);
            let c1 = _mm256_mullo_epi32(_mm256_sub_epi32(y1_i32, v_16), v_298);
            let px0 = pack_bgra8(
                _mm256_srai_epi32(_mm256_add_epi32(c0, bu), 8),
                _mm256_srai_epi32(_mm256_add_epi32(c0, guv), 8),
                _mm256_srai_epi32(_mm256_add_epi32(c0, rv), 8),
                v_zero,
                v_255,
                v_alpha,
            );
            let px1 = pack_bgra8(
                _mm256_srai_epi32(_mm256_add_epi32(c1, bu), 8),
                _mm256_srai_epi32(_mm256_add_epi32(c1, guv), 8),
                _mm256_srai_epi32(_mm256_add_epi32(c1, rv), 8),
                v_zero,
                v_255,
                v_alpha,
            );
            _mm256_storeu_si256(d0.as_mut_ptr().add(x * 4) as *mut __m256i, px0);
            _mm256_storeu_si256(d1.as_mut_ptr().add(x * 4) as *mut __m256i, px1);
            x += 8;
        }

        // Scalar tail for remaining `< 8` even columns.
        let even_w = uv_w * 2;
        while x + 1 < even_w {
            let ux = x / 2;
            let u = u_row[ux] as i32 - 128;
            let v = v_row[ux] as i32 - 128;
            let rv = cr_v * v + 128;
            let guv = cg_u * u + cg_v * v + 128;
            let bu = cb_u * u + 128;
            let off = x * 4;
            write_bgra_limited(&mut d0[off..off + 4], y0[x] as i32, rv, guv, bu);
            write_bgra_limited(&mut d0[off + 4..off + 8], y0[x + 1] as i32, rv, guv, bu);
            write_bgra_limited(&mut d1[off..off + 4], y1[x] as i32, rv, guv, bu);
            write_bgra_limited(&mut d1[off + 4..off + 8], y1[x + 1] as i32, rv, guv, bu);
            x += 2;
        }

        if has_odd_col && uv_w > 0 {
            let u = u_row[uv_w - 1] as i32 - 128;
            let v = v_row[uv_w - 1] as i32 - 128;
            let rv = cr_v * v + 128;
            let guv = cg_u * u + cg_v * v + 128;
            let bu = cb_u * u + 128;
            let off = (width - 1) * 4;
            write_bgra_limited(&mut d0[off..off + 4], y0[width - 1] as i32, rv, guv, bu);
            write_bgra_limited(&mut d1[off..off + 4], y1[width - 1] as i32, rv, guv, bu);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn yuv420_to_bgra_pairs_scalar(
    y_rows: &[u8],
    u_rows: &[u8],
    v_rows: &[u8],
    width: usize,
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    num_pairs: usize,
    bt709: bool,
    dst_rows: &mut [u8],
) {
    let row_bytes = width * 4;
    let uv_w = width / 2;
    let has_odd_col = (width & 1) != 0;
    let (cr_v, cg_u, cg_v, cb_u) = if bt709 {
        (459, -55, -136, 541)
    } else {
        (409, -100, -208, 516)
    };
    for p in 0..num_pairs {
        let y0 = &y_rows[(p * 2) * y_stride..(p * 2) * y_stride + width];
        let y1 = &y_rows[(p * 2 + 1) * y_stride..(p * 2 + 1) * y_stride + width];
        let u_row = &u_rows[p * u_stride..p * u_stride + uv_w];
        let v_row = &v_rows[p * v_stride..p * v_stride + uv_w];
        let (d0, d1) = dst_rows[p * 2 * row_bytes..(p * 2 + 2) * row_bytes].split_at_mut(row_bytes);

        for (((((yp0, yp1), &ub), &vb), dp0), dp1) in y0
            .as_chunks::<2>()
            .0
            .iter()
            .zip(y1.as_chunks::<2>().0.iter())
            .zip(u_row.iter())
            .zip(v_row.iter())
            .zip(d0.as_chunks_mut::<8>().0.iter_mut())
            .zip(d1.as_chunks_mut::<8>().0.iter_mut())
        {
            let u = ub as i32 - 128;
            let v = vb as i32 - 128;
            let rv = cr_v * v + 128;
            let guv = cg_u * u + cg_v * v + 128;
            let bu = cb_u * u + 128;

            write_bgra_limited(&mut dp0[0..4], yp0[0] as i32, rv, guv, bu);
            write_bgra_limited(&mut dp0[4..8], yp0[1] as i32, rv, guv, bu);
            write_bgra_limited(&mut dp1[0..4], yp1[0] as i32, rv, guv, bu);
            write_bgra_limited(&mut dp1[4..8], yp1[1] as i32, rv, guv, bu);
        }

        if has_odd_col && uv_w > 0 {
            let u = u_row[uv_w - 1] as i32 - 128;
            let v = v_row[uv_w - 1] as i32 - 128;
            let rv = cr_v * v + 128;
            let guv = cg_u * u + cg_v * v + 128;
            let bu = cb_u * u + 128;
            let off = (width - 1) * 4;
            write_bgra_limited(&mut d0[off..off + 4], y0[width - 1] as i32, rv, guv, bu);
            write_bgra_limited(&mut d1[off..off + 4], y1[width - 1] as i32, rv, guv, bu);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn yuv420_to_bgra_pairs(
    y_rows: &[u8],
    u_rows: &[u8],
    v_rows: &[u8],
    width: usize,
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    num_pairs: usize,
    bt709: bool,
    dst_rows: &mut [u8],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if width >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                yuv420_to_bgra_pairs_avx2(
                    y_rows, u_rows, v_rows, width, y_stride, u_stride, v_stride, num_pairs, bt709,
                    dst_rows,
                );
            }
            return;
        }
    }
    yuv420_to_bgra_pairs_scalar(
        y_rows, u_rows, v_rows, width, y_stride, u_stride, v_stride, num_pairs, bt709, dst_rows,
    );
}

/// Fast parallel AVX2/scalar integer BT.601/BT.709 YUV420 -> opaque `BGRA8` conversion directly into GPUI's byte layout.
fn yuv420_to_bgra(yuv: &impl YUVSource) -> (u32, u32, Vec<u8>) {
    let (w, h) = yuv.dimensions();
    let (y_stride, u_stride, v_stride) = yuv.strides();
    let y_plane = yuv.y();
    let u_plane = yuv.u();
    let v_plane = yuv.v();

    let mut bgra = take_bgra_buffer(w * h * 4);
    let row_bytes = w * 4;
    let pairs = h / 2;
    let uv_w = w / 2;
    let has_odd_col = (w & 1) != 0;
    let bt709 = h >= 720;
    let (cr_v, cg_u, cg_v, cb_u) = if bt709 {
        (459, -55, -136, 541)
    } else {
        (409, -100, -208, 516)
    };

    if pairs > 0 {
        let pair_dst = &mut bgra[..pairs * 2 * row_bytes];
        if w * h <= 640 * 480 || pairs < 32 {
            yuv420_to_bgra_pairs(
                y_plane, u_plane, v_plane, w, y_stride, u_stride, v_stride, pairs, bt709, pair_dst,
            );
        } else {
            ColorConvertPool::global().dispatch_yuv420(
                y_plane, u_plane, v_plane, pair_dst, w, y_stride, u_stride, v_stride, pairs, bt709,
            );
        }
    }

    if (h & 1) != 0 && w > 0 {
        let last_y = &y_plane[(h - 1) * y_stride..(h - 1) * y_stride + w];
        let uv_idx = pairs.saturating_sub(1);
        let u_row = if u_plane.len() >= (uv_idx + 1) * u_stride {
            &u_plane[uv_idx * u_stride..uv_idx * u_stride + uv_w]
        } else {
            &[]
        };
        let v_row = if v_plane.len() >= (uv_idx + 1) * v_stride {
            &v_plane[uv_idx * v_stride..uv_idx * v_stride + uv_w]
        } else {
            &[]
        };
        let d_last = &mut bgra[(h - 1) * row_bytes..h * row_bytes];
        for (((yp, &ub), &vb), dp) in last_y
            .as_chunks::<2>()
            .0
            .iter()
            .zip(u_row.iter())
            .zip(v_row.iter())
            .zip(d_last.as_chunks_mut::<8>().0.iter_mut())
        {
            let u = ub as i32 - 128;
            let v = vb as i32 - 128;
            let rv = cr_v * v + 128;
            let guv = cg_u * u + cg_v * v + 128;
            let bu = cb_u * u + 128;
            write_bgra_limited(&mut dp[0..4], yp[0] as i32, rv, guv, bu);
            write_bgra_limited(&mut dp[4..8], yp[1] as i32, rv, guv, bu);
        }
        if has_odd_col {
            let (rv, guv, bu) = if uv_w > 0 && !u_row.is_empty() && !v_row.is_empty() {
                let u = u_row[uv_w - 1] as i32 - 128;
                let v = v_row[uv_w - 1] as i32 - 128;
                (cr_v * v + 128, cg_u * u + cg_v * v + 128, cb_u * u + 128)
            } else {
                (128, 128, 128)
            };
            let off = (w - 1) * 4;
            write_bgra_limited(&mut d_last[off..off + 4], last_y[w - 1] as i32, rv, guv, bu);
        }
    }
    (w as u32, h as u32, bgra)
}

/// Splits an Annex-B byte stream into individual NAL units, properly handling both
/// 4-byte (`00 00 00 01`) and 3-byte (`00 00 01`) start codes so a 4-byte start code
/// never leaks a trailing `0x00` byte onto the previous SPS/PPS NAL unit.
fn split_annex_b_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts: Vec<usize> = Vec::with_capacity(8);
    let mut i = 0;
    while i + 2 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                starts.push(i);
                i += 3;
                continue;
            } else if i + 3 < data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                starts.push(i);
                i += 4;
                continue;
            }
        }
        i += 1;
    }
    let mut out = Vec::with_capacity(starts.len());
    for idx in 0..starts.len() {
        let s = starts[idx];
        let e = if idx + 1 < starts.len() {
            starts[idx + 1]
        } else {
            data.len()
        };
        if e > s {
            out.push(&data[s..e]);
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HwDecMode {
    Auto,
    Force,
    Off,
}

fn parse_hwdec_mode(raw: Option<&str>) -> HwDecMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off" | "no") => HwDecMode::Off,
        Some("1" | "true" | "on" | "yes" | "force") => HwDecMode::Force,
        _ => HwDecMode::Auto,
    }
}

fn env_hwdec_mode() -> HwDecMode {
    let raw = std::env::var("INFINIGPU_HWDEC").ok();
    parse_hwdec_mode(raw.as_deref())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum FfmpegHwBackend {
    Vaapi,
    Cuvid,
    VideoToolbox,
    D3d11va,
    Software,
}

/// Windows process creation flag preventing a visible console window flash when spawning `ffmpeg`.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
const WINDOWS_CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn ffmpeg_candidate_paths(is_macos: bool) -> &'static [&'static str] {
    if is_macos {
        &["ffmpeg", "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"]
    } else {
        &["ffmpeg"]
    }
}

fn new_ffmpeg_command<S: AsRef<OsStr>>(program: S) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(WINDOWS_CREATE_NO_WINDOW);
    }
    cmd
}

fn resolve_ffmpeg_binary() -> Option<&'static Path> {
    static BIN: OnceLock<Option<PathBuf>> = OnceLock::new();
    BIN.get_or_init(|| {
        for &cand in ffmpeg_candidate_paths(cfg!(target_os = "macos")) {
            let p = Path::new(cand);
            if cand.starts_with('/') && !p.is_file() {
                continue;
            }
            if new_ffmpeg_command(cand)
                .args(["-hide_banner", "-loglevel", "error", "-version"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
            {
                return Some(p.to_path_buf());
            }
        }
        None
    })
    .as_deref()
}

fn ffmpeg_available() -> bool {
    resolve_ffmpeg_binary().is_some()
}

fn ffmpeg_hwaccels_output() -> &'static str {
    static OUT: OnceLock<String> = OnceLock::new();
    OUT.get_or_init(|| {
        let Some(bin) = resolve_ffmpeg_binary() else {
            return String::new();
        };
        new_ffmpeg_command(bin)
            .args(["-hide_banner", "-loglevel", "error", "-hwaccels"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .unwrap_or_default()
    })
}

fn is_linux_nvidia_present() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::path::Path::new("/dev/nvidiactl").exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

fn ffmpeg_has_hwaccel(name: &str) -> bool {
    ffmpeg_hwaccels_output()
        .lines()
        .any(|line| line.trim().eq_ignore_ascii_case(name))
}

fn select_ffmpeg_hw_backend(
    mode: HwDecMode,
    codec: VideoCodec,
    allow_software: bool,
) -> Option<FfmpegHwBackend> {
    if !ffmpeg_available() {
        return None;
    }
    if mode != HwDecMode::Off {
        #[cfg(target_os = "linux")]
        {
            let nvidia = is_linux_nvidia_present();
            if nvidia
                && ffmpeg_has_hwaccel("cuda")
                && (mode == HwDecMode::Force
                    || matches!(codec, VideoCodec::Hevc | VideoCodec::Av1))
            {
                return Some(FfmpegHwBackend::Cuvid);
            }
            if !nvidia && ffmpeg_has_hwaccel("vaapi") {
                return Some(FfmpegHwBackend::Vaapi);
            }
        }
        #[cfg(target_os = "macos")]
        {
            if ffmpeg_has_hwaccel("videotoolbox") {
                return Some(FfmpegHwBackend::VideoToolbox);
            }
        }
        #[cfg(target_os = "windows")]
        {
            if ffmpeg_has_hwaccel("d3d11va") {
                return Some(FfmpegHwBackend::D3d11va);
            }
        }
    }
    let _ = codec;
    if allow_software {
        Some(FfmpegHwBackend::Software)
    } else {
        None
    }
}

fn build_ffmpeg_decoder_args(codec: VideoCodec, backend: FfmpegHwBackend) -> Option<Vec<String>> {
    let (in_fmt, cuvid_dec, sw_dec) = match codec {
        VideoCodec::H264 => ("h264", "h264_cuvid", "h264"),
        VideoCodec::Hevc => ("hevc", "hevc_cuvid", "hevc"),
        VideoCodec::Av1 => ("obu", "av1_cuvid", "av1"),
        VideoCodec::RawBgra => return None,
    };

    let mut args: Vec<String> = vec![
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
        "-flags".into(),
        "low_delay".into(),
        "-fflags".into(),
        "nobuffer".into(),
        // Force slice-level threading (never frame-level threading, which buffers 2–6 frames /
        // 33–100 ms of reorder latency on HEVC/AV1/H.264 streams).
        "-thread_type".into(),
        "slice".into(),
    ];

    match backend {
        FfmpegHwBackend::Vaapi => {
            args.extend(["-threads".into(), "1".into(), "-hwaccel".into(), "vaapi".into()]);
        }
        FfmpegHwBackend::VideoToolbox => {
            args.extend(["-threads".into(), "1".into(), "-hwaccel".into(), "videotoolbox".into()]);
        }
        FfmpegHwBackend::D3d11va => {
            args.extend(["-threads".into(), "1".into(), "-hwaccel".into(), "d3d11va".into()]);
        }
        FfmpegHwBackend::Cuvid => {
            args.extend(["-threads".into(), "1".into(), "-hwaccel".into(), "cuda".into()]);
            args.extend(["-c:v".into(), cuvid_dec.into()]);
        }
        FfmpegHwBackend::Software => {
            args.extend(["-c:v".into(), sw_dec.into()]);
        }
    }

    args.extend([
        "-f".into(),
        in_fmt.into(),
        "-i".into(),
        "pipe:0".into(),
        "-f".into(),
        "rawvideo".into(),
        "-pix_fmt".into(),
        "bgra".into(),
        "pipe:1".into(),
    ]);
    Some(args)
}

/// Low-latency streaming `ffmpeg` subprocess decoder used for HEVC/AV1 (and as an
/// `INFINIGPU_HWDEC=auto|1` hardware decode probe when native `gpu-video` H.264 is absent).
struct FfmpegSubprocessDecoder {
    codec: VideoCodec,
    backend: FfmpegHwBackend,
    dims: (u16, u16),
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Option<mpsc::Receiver<DecodedFrame>>,
    reader: Option<JoinHandle<()>>,
    dead: Arc<AtomicBool>,
}

impl FfmpegSubprocessDecoder {
    fn spawn(
        codec: VideoCodec,
        backend: FfmpegHwBackend,
        width: u16,
        height: u16,
        on_frame: Option<FrameCallback>,
    ) -> Result<Self, String> {
        let args = build_ffmpeg_decoder_args(codec, backend)
            .ok_or_else(|| format!("unsupported ffmpeg codec {codec:?}"))?;
        let bin = resolve_ffmpeg_binary()
            .ok_or_else(|| "ffmpeg binary not found in PATH or standard locations".to_string())?;
        let mut child = new_ffmpeg_command(bin)
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to spawn ffmpeg ({backend:?}): {e}"))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "ffmpeg stdin unavailable".to_string())?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| "ffmpeg stdout unavailable".to_string())?;

        let frame_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| "frame dimensions overflow".to_string())?;
        if frame_bytes == 0 {
            let _ = child.kill();
            let _ = child.wait();
            return Err("zero-sized frame".to_string());
        }

        let (tx, rx) = if on_frame.is_none() {
            let (tx, rx) = mpsc::channel();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let dead = Arc::new(AtomicBool::new(false));
        let dead_c = Arc::clone(&dead);
        let w = width as u32;
        let h = height as u32;

        let reader = thread::Builder::new()
            .name(format!("infinigpu-ffdec-{codec:?}"))
            .spawn(move || {
                loop {
                    let mut bgra = take_bgra_buffer(frame_bytes);
                    if stdout.read_exact(&mut bgra).is_err() {
                        recycle_bgra_buffer(bgra);
                        break;
                    }
                    for px in bgra.as_chunks_mut::<4>().0.iter_mut() {
                        px[3] = 0xFF;
                    }
                    let frame = DecodedFrame {
                        width: w,
                        height: h,
                        bgra,
                    };
                    if let Some(cb) = &on_frame {
                        cb(frame);
                    } else if let Some(tx) = &tx {
                        if tx.send(frame).is_err() {
                            break;
                        }
                    }
                }
                dead_c.store(true, Ordering::Release);
            })
            .map_err(|e| format!("failed to spawn ffmpeg reader thread: {e}"))?;

        Ok(Self {
            codec,
            backend,
            dims: (width, height),
            child,
            stdin: Some(stdin),
            rx,
            reader: Some(reader),
            dead,
        })
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<DecodedFrame>, String> {
        if self.dead.load(Ordering::Acquire) {
            return Err("ffmpeg decoder exited".into());
        }
        let Some(stdin) = self.stdin.as_mut() else {
            return Err("ffmpeg stdin closed".into());
        };
        stdin
            .write_all(data)
            .and_then(|()| stdin.flush())
            .map_err(|e| format!("ffmpeg write failed: {e}"))?;

        if let Some(rx) = &self.rx {
            let mut latest = None;
            while let Ok(f) = rx.try_recv() {
                latest = Some(f);
            }
            Ok(latest)
        } else {
            Ok(None)
        }
    }
}

impl Drop for FfmpegSubprocessDecoder {
    fn drop(&mut self) {
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
    }
}

pub struct FrameDecoder {
    hwdec_mode: HwDecMode,
    hw_h264: Option<NativeHwDecoder>,
    hw_h264_unavailable: bool,
    ffmpeg_dec: Option<FfmpegSubprocessDecoder>,
    ffmpeg_h264_hw_unavailable: bool,
    ffmpeg_hevc_unavailable: bool,
    ffmpeg_av1_unavailable: bool,
    openh264: Option<openh264::decoder::Decoder>,
    openh264_dims: (u16, u16),
    openh264_consecutive_errs: u32,
    openh264_unavailable: bool,
    on_frame: Option<FrameCallback>,
}

impl FrameDecoder {
    pub fn new() -> Self {
        let hwdec_mode = env_hwdec_mode();
        if hwdec_mode == HwDecMode::Off {
            log::info!("INFINIGPU_HWDEC=0: hardware decoding disabled (using OpenH264 for H.264)");
        }
        Self {
            hwdec_mode,
            hw_h264: None,
            hw_h264_unavailable: hwdec_mode == HwDecMode::Off,
            ffmpeg_dec: None,
            ffmpeg_h264_hw_unavailable: hwdec_mode == HwDecMode::Off,
            ffmpeg_hevc_unavailable: false,
            ffmpeg_av1_unavailable: false,
            openh264: None,
            openh264_dims: (0, 0),
            openh264_consecutive_errs: 0,
            openh264_unavailable: false,
            on_frame: None,
        }
    }

    /// Registers a zero-latency push callback invoked immediately when a frame is decoded.
    pub fn set_frame_callback(&mut self, cb: FrameCallback) {
        self.on_frame = Some(cb);
        // Reset any existing decoder so the next frame initializes with the callback wired.
        self.hw_h264 = None;
        self.ffmpeg_dec = None;
    }

    /// Resets all active decoder state (e.g. on reconnect) so stale DPB/reference frames
    /// from a previous stream never corrupt the new session's initial IDR.
    pub fn reset(&mut self) {
        self.hw_h264 = None;
        self.ffmpeg_dec = None;
        self.openh264 = None;
        self.openh264_dims = (0, 0);
        self.openh264_consecutive_errs = 0;
        self.hw_h264_unavailable = self.hwdec_mode == HwDecMode::Off;
        self.ffmpeg_h264_hw_unavailable = self.hwdec_mode == HwDecMode::Off;
        self.ffmpeg_hevc_unavailable = false;
        self.ffmpeg_av1_unavailable = false;
        self.openh264_unavailable = false;
    }

    fn emit_frame(&self, frame: DecodedFrame) -> Option<DecodedFrame> {
        if let Some(cb) = &self.on_frame {
            cb(frame);
            None
        } else {
            Some(frame)
        }
    }

    fn dm_hwdec_mode(&self) -> crate::dm_core::DmHwDecMode {
        match self.hwdec_mode {
            HwDecMode::Off => crate::dm_core::DmHwDecMode::Off,
            HwDecMode::Auto => crate::dm_core::DmHwDecMode::Auto,
            HwDecMode::Force => crate::dm_core::DmHwDecMode::Force,
        }
    }

    #[allow(dead_code)]
    pub fn decode(&mut self, pkt: &VideoFramePacket) -> Option<DecodedFrame> {
        self.decode_with_status(pkt).0
    }

    /// Decodes a packet and returns `(decoded_frame_opt, had_decode_error)`.
    /// When `had_decode_error` is `true`, callers should request an immediate IDR keyframe
    /// from the host so corrupted DPB state recovers in 1 RTT instead of stalling.
    pub fn decode_with_status(&mut self, pkt: &VideoFramePacket) -> (Option<DecodedFrame>, bool) {
        let prev_hw_errs = self.hw_h264.as_ref().map_or(0, |d| d.consecutive_errs);
        let prev_sw_errs = self.openh264_consecutive_errs;
        let out = self.decode_inner(pkt);
        let cur_hw_errs = self.hw_h264.as_ref().map_or(0, |d| d.consecutive_errs);
        let cur_sw_errs = self.openh264_consecutive_errs;
        let had_err = cur_hw_errs > prev_hw_errs || cur_sw_errs > prev_sw_errs;
        (out, had_err)
    }

    fn decode_inner(&mut self, pkt: &VideoFramePacket) -> Option<DecodedFrame> {
        if !is_valid_dimensions(pkt.width, pkt.height) {
            log::warn!(
                "rejecting video frame with invalid dimensions {}x{}",
                pkt.width,
                pkt.height
            );
            return None;
        }
        let dm_mode = self.dm_hwdec_mode();
        match pkt.codec {
            VideoCodec::RawBgra => {
                let backend = crate::dm_core::select_decoder_backend(
                    pkt.codec, dm_mode, false, false, false, false,
                );
                if backend != crate::dm_core::DmDecoderBackend::RawBgra {
                    return None;
                }
                let expected = crate::dm_core::raw_bgra_bytes(pkt.width, pkt.height) as usize;
                if pkt.data.len() != expected || expected == 0 {
                    return None;
                }
                let mut bgra = take_bgra_buffer(expected);
                bgra.copy_from_slice(&pkt.data);
                for px in bgra.as_chunks_mut::<4>().0.iter_mut() {
                    px[3] = 0xFF;
                }
                let frame = DecodedFrame {
                    width: pkt.width as u32,
                    height: pkt.height as u32,
                    bgra,
                };
                self.emit_frame(frame)
            }
            VideoCodec::H264 => {
                for _ in 0..3 {
                    let backend = crate::dm_core::select_decoder_backend(
                        VideoCodec::H264,
                        dm_mode,
                        !self.hw_h264_unavailable,
                        !self.ffmpeg_h264_hw_unavailable,
                        false,
                        !self.openh264_unavailable,
                    );
                    match backend {
                        crate::dm_core::DmDecoderBackend::NativeHw => {
                            if let Some(res) = self.decode_via_hw_h264(pkt) {
                                return res;
                            }
                        }
                        crate::dm_core::DmDecoderBackend::FfmpegHw => {
                            if let Some(res) = self.decode_via_ffmpeg(pkt, false) {
                                return res;
                            }
                            self.ffmpeg_h264_hw_unavailable = true;
                        }
                        crate::dm_core::DmDecoderBackend::OpenH264 => {
                            return self.decode_via_openh264(pkt);
                        }
                        _ => return None,
                    }
                }
                None
            }
            VideoCodec::Hevc => {
                let backend = crate::dm_core::select_decoder_backend(
                    VideoCodec::Hevc,
                    dm_mode,
                    false,
                    !self.ffmpeg_hevc_unavailable,
                    !self.ffmpeg_hevc_unavailable,
                    false,
                );
                if matches!(
                    backend,
                    crate::dm_core::DmDecoderBackend::FfmpegHw
                        | crate::dm_core::DmDecoderBackend::FfmpegSw
                ) {
                    if let Some(res) = self.decode_via_ffmpeg(pkt, true) {
                        return res;
                    }
                    self.ffmpeg_hevc_unavailable = true;
                    log::warn!(
                        "HEVC stream received, but neither hardware nor ffmpeg HEVC decoding is available; request H.264 instead"
                    );
                }
                None
            }
            VideoCodec::Av1 => {
                let backend = crate::dm_core::select_decoder_backend(
                    VideoCodec::Av1,
                    dm_mode,
                    false,
                    !self.ffmpeg_av1_unavailable,
                    !self.ffmpeg_av1_unavailable,
                    false,
                );
                if matches!(
                    backend,
                    crate::dm_core::DmDecoderBackend::FfmpegHw
                        | crate::dm_core::DmDecoderBackend::FfmpegSw
                ) {
                    if let Some(res) = self.decode_via_ffmpeg(pkt, true) {
                        return res;
                    }
                    self.ffmpeg_av1_unavailable = true;
                    log::warn!(
                        "AV1 stream received, but neither hardware nor ffmpeg AV1 decoding is available; request H.264 instead"
                    );
                }
                None
            }
        }
    }

    /// Returns `Some(result)` if the hardware decoder handled the packet (even if no frame was
    /// emitted yet, e.g. waiting for IDR or delivered via callback). Returns `None` if hardware
    /// decoding is unavailable and the caller should fall back to OpenH264.
    fn decode_via_hw_h264(&mut self, pkt: &VideoFramePacket) -> Option<Option<DecodedFrame>> {
        if self.hw_h264_unavailable {
            return None;
        }
        if self.hw_h264.is_none() {
            match NativeHwDecoder::new(self.on_frame.clone()) {
                Ok(dec) => {
                    log::info!(
                        "Initialized native hardware H.264 decoder on {} ({}x{}, zero-latency)",
                        dec.adapter_name,
                        pkt.width,
                        pkt.height
                    );
                    self.hw_h264 = Some(dec);
                }
                Err(e) => {
                    log::warn!(
                        "Native hardware H.264 decoder unavailable ({e}); falling back to OpenH264"
                    );
                    self.hw_h264_unavailable = true;
                    return None;
                }
            }
        }

        let dec = self.hw_h264.as_mut()?;
        match dec.decode(&pkt.data, pkt.timestamp_us) {
            Ok(frame) => Some(frame),
            Err(e) => {
                dec.consecutive_errs += 1;
                if !dec.delivered_any.load(Ordering::Relaxed) && dec.consecutive_errs >= 10 {
                    log::warn!(
                        "Native hardware H.264 decoder failed {} consecutive frames on {} ({e}); falling back to OpenH264",
                        dec.consecutive_errs,
                        dec.adapter_name
                    );
                    self.hw_h264 = None;
                    self.hw_h264_unavailable = true;
                    return None;
                }
                if dec.consecutive_errs == 1 || dec.consecutive_errs % 60 == 0 {
                    log::debug!("Native hardware H.264 decode error (waiting for IDR): {e}");
                }
                Some(None)
            }
        }
    }

    fn decode_via_ffmpeg(
        &mut self,
        pkt: &VideoFramePacket,
        allow_software: bool,
    ) -> Option<Option<DecodedFrame>> {
        let needs_respawn = match &self.ffmpeg_dec {
            Some(dec) => dec.codec != pkt.codec || dec.dims != (pkt.width, pkt.height),
            None => true,
        };
        if needs_respawn {
            self.ffmpeg_dec = None;
            let backend = select_ffmpeg_hw_backend(self.hwdec_mode, pkt.codec, allow_software)?;
            match FfmpegSubprocessDecoder::spawn(
                pkt.codec,
                backend,
                pkt.width,
                pkt.height,
                self.on_frame.clone(),
            ) {
                Ok(dec) => {
                    log::info!(
                        "Initialized ffmpeg {:?} decoder ({:?}, {}x{}, low_delay)",
                        pkt.codec,
                        backend,
                        pkt.width,
                        pkt.height
                    );
                    self.ffmpeg_dec = Some(dec);
                }
                Err(e) => {
                    log::warn!("ffmpeg {:?} ({:?}) init failed: {e}", pkt.codec, backend);
                    return None;
                }
            }
        }
        let dec = self.ffmpeg_dec.as_mut()?;
        match dec.decode(&pkt.data) {
            Ok(frame) => Some(frame),
            Err(e) => {
                let backend = dec.backend;
                log::warn!("ffmpeg {:?} ({:?}) decode error: {e}", pkt.codec, backend);
                self.ffmpeg_dec = None;
                if allow_software && backend != FfmpegHwBackend::Software {
                    if let Ok(mut sw) = FfmpegSubprocessDecoder::spawn(
                        pkt.codec,
                        FfmpegHwBackend::Software,
                        pkt.width,
                        pkt.height,
                        self.on_frame.clone(),
                    ) {
                        log::info!(
                            "Falling back to ffmpeg software {:?} decoder ({}x{})",
                            pkt.codec,
                            pkt.width,
                            pkt.height
                        );
                        let res = sw.decode(&pkt.data).ok();
                        self.ffmpeg_dec = Some(sw);
                        return res;
                    }
                }
                None
            }
        }
    }

    fn decode_via_openh264(&mut self, pkt: &VideoFramePacket) -> Option<DecodedFrame> {
        if self.openh264_unavailable {
            return None;
        }
        if self.openh264_dims != (pkt.width, pkt.height) {
            self.openh264 = None;
            self.openh264_dims = (pkt.width, pkt.height);
            self.openh264_consecutive_errs = 0;
        }
        if self.openh264.is_none() {
            let cfg = openh264::decoder::DecoderConfig::new()
                .flush_after_decode(openh264::decoder::Flush::NoFlush);
            match openh264::decoder::Decoder::with_api_config(
                openh264::OpenH264API::from_source(),
                cfg,
            ) {
                Ok(dec) => {
                    log::info!(
                        "Initialized in-process OpenH264 software decoder ({}x{})",
                        pkt.width,
                        pkt.height
                    );
                    self.openh264 = Some(dec);
                }
                Err(e) => {
                    log::warn!("OpenH264 init failed ({e}); no H.264 decoder available");
                    self.openh264_unavailable = true;
                    return None;
                }
            }
        }
        if let Some(dec) = self.openh264.as_mut() {
            let mut decoded_frame: Option<DecodedFrame> = None;
            let mut had_err = false;
            for nal in split_annex_b_nals(&pkt.data) {
                match dec.decode(nal) {
                    Ok(Some(yuv)) => {
                        let (w, h, bgra) = yuv420_to_bgra(&yuv);
                        decoded_frame = Some(DecodedFrame {
                            width: w,
                            height: h,
                            bgra,
                        });
                        self.openh264_consecutive_errs = 0;
                    }
                    Ok(None) => {}
                    Err(e) => {
                        had_err = true;
                        log::debug!("OpenH264 NAL decode warning: {e}");
                    }
                }
            }
            if let Some(frame) = decoded_frame {
                return self.emit_frame(frame);
            }
            if had_err {
                self.openh264_consecutive_errs += 1;
                if self.openh264_consecutive_errs >= 15 {
                    log::warn!(
                        "OpenH264 failed {} consecutive frames at {}x{}; recreating decoder for next IDR",
                        self.openh264_consecutive_errs,
                        pkt.width,
                        pkt.height
                    );
                    self.openh264 = None;
                    self.openh264_consecutive_errs = 0;
                }
            }
        }
        None
    }
}

impl Default for FrameDecoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn converts_nv12_to_bgra_correctly() {
        // 2x2 limited-range BT.601: Y=235, U=128, V=128 -> pure white [255, 255, 255, 255]
        let nv12 = vec![235, 235, 235, 235, 128, 128];
        let bgra = nv12_to_bgra(&nv12, 2, 2, false);
        assert_eq!(bgra, vec![0xFF; 16]);

        // 2x2 limited-range BT.601: Y=16, U=128, V=128 -> pure opaque black [0, 0, 0, 255]
        let nv12_black = vec![16, 16, 16, 16, 128, 128];
        let bgra_black = nv12_to_bgra(&nv12_black, 2, 2, false);
        assert_eq!(
            bgra_black,
            vec![0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF]
        );

        // 2x2 full-range BT.601: Y=255, U=128, V=128 -> pure white
        let nv12_full = vec![255, 255, 255, 255, 128, 128];
        assert_eq!(nv12_to_bgra(&nv12_full, 2, 2, true), vec![0xFF; 16]);
    }

    #[test]
    fn converts_nv12_to_bgra_parallel_pool() {
        let w = 640u32;
        let h = 480u32;
        let y_len = (w * h) as usize;
        let uv_len = y_len / 2;
        let mut nv12 = vec![0u8; y_len + uv_len];
        nv12[..y_len].fill(235);
        nv12[y_len..].fill(128);
        let bgra = nv12_to_bgra(&nv12, w, h, false);
        assert_eq!(bgra.len(), y_len * 4);
        assert!(bgra.iter().all(|&b| b == 0xFF));
    }

    #[test]
    fn raw_bgra_invokes_frame_callback_immediately() {
        let mut decoder = FrameDecoder::new();
        let captured = Arc::new(Mutex::new(None::<DecodedFrame>));
        let cap_clone = Arc::clone(&captured);
        decoder.set_frame_callback(Arc::new(move |frame| {
            *cap_clone.lock().unwrap() = Some(frame);
        }));

        let pkt = VideoFramePacket {
            frame_id: 1,
            timestamp_us: 0,
            encode_us: 0,
            width: 2,
            height: 1,
            codec: VideoCodec::RawBgra,
            is_keyframe: true,
            data: vec![0x11, 0x22, 0x33, 0x00, 0xAA, 0xBB, 0xCC, 0xFF],
        };
        assert!(decoder.decode(&pkt).is_none());
        let frame = captured.lock().unwrap().clone().expect("callback fired");
        assert_eq!(frame.width, 2);
        assert_eq!(frame.height, 1);
        assert_eq!(frame.bgra, vec![0x11, 0x22, 0x33, 0xFF, 0xAA, 0xBB, 0xCC, 0xFF]);
    }

    #[test]
    fn parses_hwdec_env_modes() {
        assert_eq!(parse_hwdec_mode(None), HwDecMode::Auto);
        assert_eq!(parse_hwdec_mode(Some("auto")), HwDecMode::Auto);
        assert_eq!(parse_hwdec_mode(Some("1")), HwDecMode::Force);
        assert_eq!(parse_hwdec_mode(Some("true")), HwDecMode::Force);
        assert_eq!(parse_hwdec_mode(Some("0")), HwDecMode::Off);
        assert_eq!(parse_hwdec_mode(Some("OFF")), HwDecMode::Off);
    }

    #[test]
    fn builds_low_delay_ffmpeg_args_for_codecs() {
        let vaapi_h264 = build_ffmpeg_decoder_args(VideoCodec::H264, FfmpegHwBackend::Vaapi).unwrap();
        assert!(vaapi_h264.windows(2).any(|w| w == ["-hwaccel", "vaapi"]));
        assert!(vaapi_h264.windows(2).any(|w| w == ["-flags", "low_delay"]));
        assert!(vaapi_h264.windows(2).any(|w| w == ["-fflags", "nobuffer"]));
        assert!(vaapi_h264.windows(2).any(|w| w == ["-thread_type", "slice"]));
        assert!(vaapi_h264.windows(2).any(|w| w == ["-threads", "1"]));
        assert!(vaapi_h264.windows(2).any(|w| w == ["-f", "h264"]));

        let cuvid_h264 = build_ffmpeg_decoder_args(VideoCodec::H264, FfmpegHwBackend::Cuvid).unwrap();
        assert!(cuvid_h264.windows(2).any(|w| w == ["-c:v", "h264_cuvid"]));
        assert!(cuvid_h264.windows(2).any(|w| w == ["-thread_type", "slice"]));
        assert!(cuvid_h264.windows(2).any(|w| w == ["-threads", "1"]));

        let av1_sw = build_ffmpeg_decoder_args(VideoCodec::Av1, FfmpegHwBackend::Software).unwrap();
        assert!(av1_sw.windows(2).any(|w| w == ["-thread_type", "slice"]));
        assert!(av1_sw.windows(2).any(|w| w == ["-f", "obu"]));
        assert!(av1_sw.windows(2).any(|w| w == ["-pix_fmt", "bgra"]));

        assert!(build_ffmpeg_decoder_args(VideoCodec::RawBgra, FfmpegHwBackend::Software).is_none());
    }

    #[test]
    fn rejects_zero_and_oversized_dimensions() {
        let mut decoder = FrameDecoder::new();
        for (w, h) in [(0, 0), (0, 720), (1280, 0), (7681, 4320), (7680, 4321)] {
            let pkt = VideoFramePacket {
                frame_id: 1,
                timestamp_us: 0,
                encode_us: 0,
                width: w,
                height: h,
                codec: VideoCodec::H264,
                is_keyframe: true,
                data: vec![0, 0, 0, 1],
            };
            assert!(decoder.decode(&pkt).is_none());
        }
    }

    #[test]
    fn nv12_handles_odd_height_and_bt709_hd_and_decoder_reset() {
        // Odd-height 4x3 frame: bottom scanline must be converted (opaque alpha = 0xFF), not zeroed.
        let mut nv12 = vec![235u8; 4 * 3];
        nv12.extend(vec![128u8; 4 * 2]); // 2 UV rows (ceil(3/2))
        let bgra = nv12_to_bgra(&nv12, 4, 3, false);
        assert_eq!(bgra.len(), 4 * 3 * 4);
        // Check last row pixels are pure white [255, 255, 255, 255].
        let last_row = &bgra[(2 * 4 * 4)..];
        assert!(last_row.iter().all(|&b| b == 0xFF));

        // HD (height >= 720) uses BT.709 coefficients (verify pure white & non-zero chroma).
        let w = 2u32;
        let h = 720u32;
        let y_len = (w * h) as usize;
        let mut hd = vec![128u8; y_len + y_len / 2];
        hd[..y_len].fill(235);
        hd[y_len..].fill(128);
        let hd_bgra = nv12_to_bgra(&hd, w, h, false);
        assert_eq!(hd_bgra.len(), y_len * 4);
        assert!(hd_bgra.iter().all(|&b| b == 0xFF));

        // Reset clears decoder state without panicking.
        let mut dec = FrameDecoder::new();
        dec.reset();
        let pkt = VideoFramePacket {
            frame_id: 1,
            timestamp_us: 0,
            encode_us: 0,
            width: 2,
            height: 1,
            codec: VideoCodec::RawBgra,
            is_keyframe: true,
            data: vec![1, 2, 3, 0, 4, 5, 6, 0],
        };
        assert!(dec.decode(&pkt).is_some());
    }

    #[test]
    fn macos_ffmpeg_search_includes_homebrew_paths_and_windows_flag_matches_create_no_window() {
        let mac_candidates = ffmpeg_candidate_paths(true);
        assert_eq!(
            mac_candidates,
            &["ffmpeg", "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"]
        );
        assert_eq!(ffmpeg_candidate_paths(false), &["ffmpeg"]);
        assert_eq!(WINDOWS_CREATE_NO_WINDOW, 0x0800_0000);
    }

    #[test]
    fn avx2_nv12_to_bgra_matches_scalar_bit_exact_and_pools_buffers() {
        // Test both even (640x36) and odd-width (643x36) frames across all 4 color matrices.
        for &(w, h) in &[(640usize, 36usize), (643usize, 36usize)] {
            let pairs = h / 2;
            let y_len = w * h;
            let uv_len = w * pairs;
            let mut y = vec![0u8; y_len];
            let mut uv = vec![0u8; uv_len];
            for (i, px) in y.iter_mut().enumerate() {
                *px = ((i * 37 + 13) & 0xFF) as u8;
            }
            for (i, px) in uv.iter_mut().enumerate() {
                *px = ((i * 53 + 7) & 0xFF) as u8;
            }
            for full_range in [false, true] {
                for bt709 in [false, true] {
                    let mut dst_scalar = vec![0u8; y_len * 4];
                    let mut dst_fast = vec![0u8; y_len * 4];
                    nv12_to_bgra_pairs_scalar(&y, &uv, w, pairs, full_range, bt709, &mut dst_scalar);
                    nv12_to_bgra_pairs(&y, &uv, w, pairs, full_range, bt709, &mut dst_fast);
                    assert_eq!(
                        dst_fast, dst_scalar,
                        "AVX2 mismatch for {w}x{h} full_range={full_range} bt709={bt709}"
                    );
                }
            }
        }

        // Verify buffer pool recycles exact-size video buffers cleanly.
        let sz = 1280 * 720 * 4;
        let b1 = take_bgra_buffer(sz);
        assert_eq!(b1.len(), sz);
        let ptr1 = b1.as_ptr();
        recycle_bgra_buffer(b1);
        let b2 = take_bgra_buffer(sz);
        assert_eq!(b2.len(), sz);
        assert_eq!(b2.as_ptr(), ptr1);
        recycle_bgra_buffer(b2);
    }

    #[test]
    fn yuv420_avx2_and_parallel_pool_match_scalar_bit_exact() {
        for &(w, h, pad) in &[(16usize, 4usize, 0usize), (35, 6, 13), (640, 480, 32), (1280, 720, 64)] {
            let pairs = h / 2;
            let y_stride = w + pad;
            let uv_w = w / 2;
            let u_stride = uv_w + (pad / 2);
            let v_stride = uv_w + (pad / 2) + 4;
            let y: Vec<u8> = (0..(h * y_stride)).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();
            let u: Vec<u8> = (0..(pairs * u_stride)).map(|i| ((i * 17 + 73) & 0xFF) as u8).collect();
            let v: Vec<u8> = (0..(pairs * v_stride)).map(|i| ((i * 23 + 131) & 0xFF) as u8).collect();
            for &bt709 in &[false, true] {
                let mut dst_scalar = vec![0u8; pairs * 2 * w * 4];
                let mut dst_fast = vec![0u8; pairs * 2 * w * 4];
                let mut dst_mt = vec![0u8; pairs * 2 * w * 4];
                yuv420_to_bgra_pairs_scalar(
                    &y, &u, &v, w, y_stride, u_stride, v_stride, pairs, bt709, &mut dst_scalar,
                );
                yuv420_to_bgra_pairs(
                    &y, &u, &v, w, y_stride, u_stride, v_stride, pairs, bt709, &mut dst_fast,
                );
                ColorConvertPool::global().dispatch_yuv420(
                    &y, &u, &v, &mut dst_mt, w, y_stride, u_stride, v_stride, pairs, bt709,
                );
                assert_eq!(dst_fast, dst_scalar, "YUV420 AVX2 mismatch for {w}x{h} bt709={bt709}");
                assert_eq!(dst_mt, dst_scalar, "YUV420 MT mismatch for {w}x{h} bt709={bt709}");
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_1080p_nv12_to_bgra_scalar_vs_avx2() {
        let w = 1920usize;
        let h = 1080usize;
        let pairs = h / 2;
        let y_len = w * h;
        let uv_len = w * pairs;
        let mut nv12 = vec![0u8; y_len + uv_len];
        for (i, px) in nv12.iter_mut().enumerate() {
            *px = ((i * 31 + 17) & 0xFF) as u8;
        }
        let mut dst_s = vec![0u8; y_len * 4];
        let mut dst_a = vec![0u8; y_len * 4];
        let iters = 100usize;

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            nv12_to_bgra_pairs_scalar(&nv12[..y_len], &nv12[y_len..], w, pairs, false, true, &mut dst_s);
        }
        let scalar_us = t0.elapsed().as_micros() as f64 / iters as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            nv12_to_bgra_pairs(&nv12[..y_len], &nv12[y_len..], w, pairs, false, true, &mut dst_a);
        }
        let avx2_us = t1.elapsed().as_micros() as f64 / iters as f64;

        let t2 = std::time::Instant::now();
        for _ in 0..iters {
            let out = nv12_to_bgra(&nv12, w as u32, h as u32, false);
            recycle_bgra_buffer(out);
        }
        let pooled_mt_us = t2.elapsed().as_micros() as f64 / iters as f64;

        assert_eq!(dst_s, dst_a);
        println!(
            "BENCH 1080p NV12->BGRA: scalar_1t={scalar_us:.1} us | avx2_1t={avx2_us:.1} us ({:.2}x) | avx2_pooled_mt={pooled_mt_us:.1} us ({:.2}x)",
            scalar_us / avx2_us,
            scalar_us / pooled_mt_us
        );
    }
}
