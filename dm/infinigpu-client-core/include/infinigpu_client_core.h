/*
 * InfiniGPU Client Core — Zero-Runtime Formally Verified C-ABI Header
 *
 * Generated to match `infinigpu/dm/infinigpu-client-core/src/ffi_exports.dm` verbatim.
 * All functions are `no_alloc`, `no_unwind`, and link cleanly into Rust `infinigpu-client`
 * (GPUI shell on Linux ELF64, Windows x86_64 PE32+, and macOS) with zero Demantoid runtime deps.
 */

#ifndef INFINIGPU_CLIENT_CORE_H
#define INFINIGPU_CLIENT_CORE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IGPU_CLIENT_CORE_ABI_VERSION 0x00010000u

/* Codec wire IDs */
#define IGPU_CODEC_H264     0u
#define IGPU_CODEC_HEVC     1u
#define IGPU_CODEC_RAW_BGRA 2u
#define IGPU_CODEC_AV1      3u

/* INFINIGPU_HWDEC modes */
#define IGPU_HWDEC_OFF      0u
#define IGPU_HWDEC_AUTO     1u
#define IGPU_HWDEC_FORCE    2u

/* Selected decoder backends */
#define IGPU_DEC_NONE       0u
#define IGPU_DEC_OPENH264   1u
#define IGPU_DEC_NATIVE_HW  2u
#define IGPU_DEC_FFMPEG_HW  3u
#define IGPU_DEC_FFMPEG_SW  4u
#define IGPU_DEC_RAW_BGRA   5u

/* 1. ABI Version & Video / Decoder Policy */
uint32_t igpu_client_abi_version(void);
uint8_t  igpu_client_is_valid_video_dims(uint16_t width, uint16_t height);
uint64_t igpu_client_raw_bgra_bytes(uint16_t width, uint16_t height);
uint8_t  igpu_client_select_decoder_backend(
    uint8_t codec,
    uint8_t hwdec_mode,
    uint8_t native_hw_ok,
    uint8_t ffmpeg_hw_ok,
    uint8_t ffmpeg_sw_ok,
    uint8_t openh264_ok
);
uint64_t igpu_client_jitter_ewma_step(uint64_t prev_jitter_us, uint64_t delta_us);
uint32_t igpu_client_nv12_full_bt709_bgra(uint8_t y, uint8_t u, uint8_t v);
uint8_t  igpu_client_has_valid_annex_b(const uint8_t *ptr, uint64_t len);

/* 2. Telemetry, ABR & Reconnect Backoff */
uint64_t igpu_client_ewma_u64(uint64_t prev, uint64_t sample, uint64_t cap, uint8_t has_prev);
uint64_t igpu_client_next_backoff_ms(uint64_t cur_ms);
uint64_t igpu_client_compute_fps_x10(uint64_t frames, uint64_t elapsed_ms);
uint64_t igpu_client_compute_bitrate_kbps(uint64_t total_bytes, uint64_t elapsed_ms);

/* 3. Input Normalization, Clamping & Adaptive Mouse Pacing */
uint32_t igpu_client_clamp_even_width(uint32_t w);
uint32_t igpu_client_clamp_even_height(uint32_t h);
uint64_t igpu_client_normalize_coord(int32_t px, uint32_t viewport_dim, uint16_t stream_dim);
int32_t  igpu_client_clamp_mouse_delta(int32_t v);
int16_t  igpu_client_clamp_wheel_delta(int16_t d);
int32_t  igpu_client_clamp_stylus_pressure_q15(int32_t p);
int32_t  igpu_client_clamp_stylus_tilt_q15(int32_t t);
uint64_t igpu_client_adaptive_mouse_interval_us(
    int32_t x,
    int32_t y,
    uint8_t absolute,
    uint8_t has_last_abs,
    int32_t last_x,
    int32_t last_y
);
uint8_t  igpu_client_clamp_monitor_id(uint8_t requested_id, uint8_t monitor_count);

/* 4. Audio Playout, Cursor Validation, File Transfer & USB Redir */
uint64_t igpu_client_audio_align_down(uint64_t samples, uint64_t channels);
uint64_t igpu_client_audio_ms_to_samples(uint32_t sample_rate, uint8_t channels, uint64_t ms);
uint8_t  igpu_client_validate_cursor(
    uint16_t width,
    uint16_t height,
    uint16_t hot_x,
    uint16_t hot_y,
    uint64_t rgba_len,
    uint16_t *out_hot_x,
    uint16_t *out_hot_y
);
uint64_t igpu_client_file_next_chunk_len(uint64_t bytes_sent, uint64_t total_bytes);
uint64_t igpu_client_file_progress_pct(uint64_t bytes_sent, uint64_t total_bytes);
uint8_t  igpu_client_file_share_budget_ok(uint64_t file_count, uint64_t total_bytes);
uint8_t  igpu_client_file_should_emit_progress(
    uint64_t elapsed_ms,
    uint64_t new_pct,
    uint64_t last_pct,
    uint64_t bytes_sent,
    uint64_t total_bytes
);
uint8_t  igpu_client_file_rel_path_safe(const uint8_t *ptr, uint64_t len);
uint8_t  igpu_client_usb_rx_can_enqueue(uint64_t queued, uint64_t incoming);

#ifdef __cplusplus
}
#endif

#endif /* INFINIGPU_CLIENT_CORE_H */
