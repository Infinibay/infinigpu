# InfiniGPU Client Core — Audio Playout Ring, Cursor Validator, File Transfer & USB Redir (100% no_alloc)
# Owns:    AudioPlayoutController SPSC math, cursor surface validator, file-transfer tracker, 4-slot USB redir state
# Flow:    Incoming audio/cursor/file/USB events -> channel-aligned & budget-bounded controllers -> safe actions
# Failure: Total/infallible; overflow auto-detaches USB slot (USB_STATUS_OVERFLOW_DETACHED), bad paths return false
# Debug:   Verify all media invariants via `dm verify --audit-specs src/media_devices.dm`
#
# Exact parity with `infinigpu/crates/infinigpu-client/src/{audio.rs, files.rs, usb.rs}`:
#   - Audio playout SPSC ring-buffer accounting (`PREBUFFER_MS=24`, `TARGET_BUFFER_MS=36`,
#     `MAX_BUFFER_MS=70`, `UNDERRUN_FADE_SAMPLES=64`, `RING_CAPACITY=131072`) preserving
#     interleaved channel alignment (`ring_len % channels == 0`) so L/R channels never swap!
#   - Cursor RGBA surface validator (`<= 256x256`, exact `w*h*4` bytes, hotspot clamping)
#   - File-transfer chunking (`64 KiB` chunks, `500` files / `512 MiB` budget, `100 ms` progress
#     throttle) & zero-alloc relative path traversal validator
#   - USB redirection 4-slot session state machine with 8 MiB lossless-framing RX cap
#     (overflow auto-detaches slot rather than dropping mid-stream `usbredir` bytes)

module InfiniGpuClientMediaDevices
no_alloc

# Audio constants (`audio.rs:18-26`)
pub const AUDIO_PREBUFFER_MS: UInt64 = 24_u64
pub const AUDIO_TARGET_BUFFER_MS: UInt64 = 36_u64
pub const AUDIO_MAX_BUFFER_MS: UInt64 = 70_u64
pub const AUDIO_UNDERRUN_FADE_SAMPLES: UInt32 = 64_u32
pub const AUDIO_RING_CAPACITY: UInt64 = 131_072_u64 # 1 << 17

# Cursor constants
pub const MAX_CURSOR_DIM: UInt16 = 256_u16

# File-transfer constants (`files.rs:13-17`)
pub const FILE_CHUNK_SIZE: UInt64 = 65_536_u64
pub const FILE_PROGRESS_THROTTLE_MS: UInt64 = 100_u64
pub const MAX_SHARE_FILES: UInt64 = 500_u64
pub const MAX_SHARE_TOTAL_BYTES: UInt64 = 536_870_912_u64 # 512 MiB

# USB redirection constants (`usb.rs:81`)
pub const MAX_USB_SLOTS: UInt8 = 4_u8
pub const MAX_USB_READ_QUEUE_BYTES: UInt64 = 8_388_608_u64 # 8 MiB

pub const USB_STATUS_OK: UInt8 = 0_u8
pub const USB_STATUS_INVALID_SLOT: UInt8 = 1_u8
pub const USB_STATUS_SLOT_IN_USE: UInt8 = 2_u8
pub const USB_STATUS_NOT_ATTACHED: UInt8 = 3_u8
pub const USB_STATUS_OVERFLOW_DETACHED: UInt8 = 4_u8

# ============================================================================
# 1. Audio Playout Ring-Buffer & Underrun/Overrun Math (`audio.rs`)
# ============================================================================

pub verified total def audio_align_down(samples: UInt64, channels: UInt64) -> res: UInt64
  requires channels >= 1_u64 && channels <= 8_u64
  ensures  res <= samples
  ensures  (channels == 1_u64 ==> res == samples)
  ensures  (channels == 2_u64 ==> (res % 2_u64) == 0_u64)
  ensures  (channels == 4_u64 ==> (res % 4_u64) == 0_u64)
  ensures  (channels == 6_u64 ==> (res % 6_u64) == 0_u64)
  ensures  (channels == 8_u64 ==> (res % 8_u64) == 0_u64)

  if channels == 1_u64
    samples
  elsif channels == 2_u64
    samples - (samples % 2_u64)
  elsif channels == 3_u64
    samples - (samples % 3_u64)
  elsif channels == 4_u64
    samples - (samples % 4_u64)
  elsif channels == 5_u64
    samples - (samples % 5_u64)
  elsif channels == 6_u64
    samples - (samples % 6_u64)
  elsif channels == 7_u64
    samples - (samples % 7_u64)
  else
    samples - (samples % 8_u64)
  end
end

# Converts duration in ms to channel-aligned sample count: `((rate * ms) / 1000) * channels`.
pub verified total def audio_ms_to_samples(sample_rate: UInt32, channels: UInt8, ms: UInt64) -> res: UInt64
  requires sample_rate >= 8_000_u32 && sample_rate <= 192_000_u32
  requires channels >= 1_u8 && channels <= 8_u8
  requires ms <= 1_000_u64
  ensures  res <= 1_536_000_u64

  frames = (sample_rate.to_u64 * ms) / 1_000_u64
  frames * channels.to_u64
end

#[repr(C)]
pub struct AudioPlayoutController
  ring_len: UInt64
  ring_cap: UInt64
  prebuffer_samples: UInt64
  target_samples: UInt64
  max_samples: UInt64
  underrun_count: UInt64
  overrun_trim_count: UInt64
  samples_dropped_push: UInt64
  sample_rate: UInt32
  fade_remaining: UInt32
  channels: UInt8
  prebuffering: UInt8
  pad0: UInt16
  pad1: UInt32

  invariant @channels >= 1_u8 && @channels <= 8_u8
  invariant @sample_rate >= 8_000_u32 && @sample_rate <= 192_000_u32
  invariant @ring_cap >= 64_u64 && @ring_cap <= 131_072_u64
  invariant @ring_len <= @ring_cap
  invariant @prebuffering <= 1_u8
  invariant @fade_remaining <= 64_u32
end

impl AudioPlayoutController
  pub verified total def create(sample_rate: UInt32, channels: UInt8) -> res: AudioPlayoutController
    ensures res.ring_len == 0_u64 && res.prebuffering == 1_u8

    sr = if sample_rate < 8_000_u32 then 48_000_u32 elsif sample_rate > 192_000_u32 then 192_000_u32 else sample_rate end
    ch = if channels < 1_u8 then 2_u8 elsif channels > 8_u8 then 8_u8 else channels end
    pre = audio_ms_to_samples(sr, ch, 24_u64)
    tgt = audio_ms_to_samples(sr, ch, 36_u64)
    mx = audio_ms_to_samples(sr, ch, 70_u64)
    cap = audio_align_down(131_072_u64, ch.to_u64)
    AudioPlayoutController.new(
      ring_len: 0_u64,
      ring_cap: cap,
      prebuffer_samples: if pre > cap then cap else pre end,
      target_samples: if tgt > cap then cap else tgt end,
      max_samples: if mx > cap then cap else mx end,
      underrun_count: 0_u64,
      overrun_trim_count: 0_u64,
      samples_dropped_push: 0_u64,
      sample_rate: sr,
      fade_remaining: 0_u32,
      channels: ch,
      prebuffering: 1_u8,
      pad0: 0_u16,
      pad1: 0_u32
    )
  end

  # Producer push: writes largest channel-aligned multiple fitting in free ring capacity.
  # Guarantees L/R stereo order is preserved (`@ring_len % @channels == 0`) and never overflows.
  pub verified total def push_samples!(incoming: UInt64) -> written: UInt64
    ensures written <= incoming
    ensures written <= old(@ring_cap) - old(@ring_len)
    ensures @ring_len == old(@ring_len) + written

    avail = @ring_cap - @ring_len
    raw = if incoming < avail then incoming else avail end
    aligned = audio_align_down(raw, @channels.to_u64)
    @ring_len += aligned
    dropped = incoming - aligned
    if dropped <= UInt64::MAX - @samples_dropped_push
      @samples_dropped_push += dropped
    else
      @samples_dropped_push = UInt64::MAX
    end
    if @prebuffering == 1_u8 && @ring_len >= @prebuffer_samples
      @prebuffering = 0_u8
    end
    aligned
  end

  # Consumer pop: returns 0 while prebuffering; on underrun enters prebuffering + 64-sample fade.
  pub verified total def pop_samples!(requested: UInt64) -> read: UInt64
    ensures read <= requested
    ensures read <= old(@ring_len)
    ensures @ring_len == old(@ring_len) - read

    if @prebuffering == 1_u8
      return 0_u64
    end
    aligned_req = audio_align_down(requested, @channels.to_u64)
    if @ring_len >= aligned_req
      @ring_len -= aligned_req
      aligned_req
    else
      avail = @ring_len
      @ring_len = 0_u64
      @prebuffering = 1_u8
      @fade_remaining = 64_u32
      if @underrun_count < UInt64::MAX
        @underrun_count += 1_u64
      end
      avail
    end
  end

  # Consumer overrun trim (`audio.rs:129-140`): when `ring_len > max_samples`, drops oldest
  # channel-aligned excess down to `target_samples`.
  pub verified total def trim_overrun! -> trimmed: UInt64
    ensures trimmed <= old(@ring_len)
    ensures @ring_len == old(@ring_len) - trimmed

    if @ring_len > @max_samples && @ring_len > @target_samples
      excess = @ring_len - @target_samples
      aligned_excess = audio_align_down(excess, @channels.to_u64)
      if aligned_excess > 0_u64
        @ring_len -= aligned_excess
        if @overrun_trim_count < UInt64::MAX
          @overrun_trim_count += 1_u64
        end
        return aligned_excess
      end
    end
    0_u64
  end

  pub verified total def reset!
    ensures @ring_len == 0_u64 && @prebuffering == 1_u8 && @fade_remaining == 0_u32

    @ring_len = 0_u64
    @prebuffering = 1_u8
    @fade_remaining = 0_u32
  end
end

# ============================================================================
# 2. Cursor Surface Validator (`<= 256x256`, exact RGBA length, hotspot clamp)
# ============================================================================

#[repr(C)]
pub struct CursorValidationResult
  valid: UInt8
  pad0: UInt8
  clamped_hot_x: UInt16
  clamped_hot_y: UInt16
  pad1: UInt16
  expected_rgba_bytes: UInt64
end

pub verified total def validate_cursor_surface(
  width: UInt16,
  height: UInt16,
  hot_x: UInt16,
  hot_y: UInt16,
  rgba_len: UInt64
) -> res: CursorValidationResult
  ensures res.valid <= 1_u8
  ensures (width > 256_u16 || height > 256_u16 ==> res.valid == 0_u8)
  ensures (res.valid == 1_u8 && width >= 1_u16 ==> res.clamped_hot_x < width)
  ensures (res.valid == 1_u8 && height >= 1_u16 ==> res.clamped_hot_y < height)

  if width > 256_u16 || height > 256_u16
    return CursorValidationResult.new(valid: 0_u8, pad0: 0_u8, clamped_hot_x: 0_u16, clamped_hot_y: 0_u16, pad1: 0_u16, expected_rgba_bytes: 0_u64)
  end
  expected = width.to_u64 * height.to_u64 * 4_u64
  if rgba_len != expected
    return CursorValidationResult.new(valid: 0_u8, pad0: 0_u8, clamped_hot_x: 0_u16, clamped_hot_y: 0_u16, pad1: 0_u16, expected_rgba_bytes: expected)
  end
  hx = if width == 0_u16 then 0_u16 elsif hot_x >= width then width - 1_u16 else hot_x end
  hy = if height == 0_u16 then 0_u16 elsif hot_y >= height then height - 1_u16 else hot_y end
  CursorValidationResult.new(valid: 1_u8, pad0: 0_u8, clamped_hot_x: hx, clamped_hot_y: hy, pad1: 0_u16, expected_rgba_bytes: expected)
end

# ============================================================================
# 3. File-Transfer Chunking, Budget & Path-Safety State Machine (`files.rs`)
# ============================================================================

pub verified total def file_next_chunk_len(bytes_sent: UInt64, total_bytes: UInt64) -> res: UInt64
  ensures res <= 65_536_u64
  ensures (bytes_sent >= total_bytes ==> res == 0_u64)
  ensures (bytes_sent < total_bytes ==> res >= 1_u64 && res <= total_bytes - bytes_sent)

  if bytes_sent >= total_bytes
    0_u64
  else
    rem = total_bytes - bytes_sent
    if rem > 65_536_u64 then 65_536_u64 else rem end
  end
end

pub verified total def file_progress_pct(bytes_sent: UInt64, total_bytes: UInt64) -> res: UInt64
  requires bytes_sent <= 100_000_000_000_u64
  ensures  res <= 100_u64
  ensures  (total_bytes == 0_u64 ==> res == 100_u64)

  if total_bytes == 0_u64 || bytes_sent >= total_bytes
    100_u64
  else
    pct = (bytes_sent * 100_u64) / total_bytes
    if pct > 100_u64 then 100_u64 else pct end
  end
end

pub verified total def file_share_budget_ok?(file_count: UInt64, total_bytes: UInt64) -> res: Bool
  ensures res == (file_count <= 500_u64 && total_bytes <= 536_870_912_u64)

  file_count <= 500_u64 && total_bytes <= 536_870_912_u64
end

pub verified total def file_should_emit_progress?(
  elapsed_ms: UInt64,
  new_pct: UInt64,
  last_pct: UInt64,
  bytes_sent: UInt64,
  total_bytes: UInt64
) -> res: Bool
  ensures res == (elapsed_ms >= 100_u64 || new_pct > last_pct || bytes_sent >= total_bytes)

  elapsed_ms >= 100_u64 || new_pct > last_pct || bytes_sent >= total_bytes
end

# Single-pass BCE-clean relative-path traversal validator (rejects leading `/`, `\`, `:`, NUL, ctrl, `..` segments).
pub def file_rel_path_safe_bytes?(path: Bytes) -> Bool
  n = path.size
  return false if n == 0_u64 || n > 1024_u64
  mut seg_len: UInt64 = 0_u64
  mut seg_dots: UInt64 = 0_u64
  for idx in 0...n.to_i64
    i = idx.to_u64
    b = path.byte_at(i)
    return false if i == 0_u64 && b == 47_u8
    return false if b == 0_u8 || b == 92_u8 || b == 58_u8 || b < 32_u8 || b == 127_u8
    if b == 47_u8
      return false if seg_len == 2_u64 && seg_dots == 2_u64
      seg_len = 0_u64
      seg_dots = 0_u64
    else
      seg_len += 1_u64
      if b == 46_u8
        seg_dots += 1_u64
      end
    end
  end
  !(seg_len == 2_u64 && seg_dots == 2_u64)
end

#[repr(C)]
pub struct FileTransferTracker
  transfer_id: UInt32
  active: UInt8
  cancelled: UInt8
  pad0: UInt16
  last_pct: UInt64
  total_bytes: UInt64
  bytes_sent: UInt64
  last_emit_ms: UInt64

  invariant @active <= 1_u8 && @cancelled <= 1_u8 && @last_pct <= 100_u64
  invariant @bytes_sent <= @total_bytes
end

impl FileTransferTracker
  pub verified total def idle -> res: FileTransferTracker
    ensures res.active == 0_u8 && res.bytes_sent == 0_u64 && res.total_bytes == 0_u64

    FileTransferTracker.new(
      transfer_id: 0_u32, active: 0_u8, cancelled: 0_u8, pad0: 0_u16, last_pct: 0_u64,
      total_bytes: 0_u64, bytes_sent: 0_u64, last_emit_ms: 0_u64
    )
  end

  pub verified total def begin!(transfer_id: UInt32, total_bytes: UInt64, now_ms: UInt64)
    requires total_bytes <= 100_000_000_000_u64
    ensures  @active == 1_u8 && @cancelled == 0_u8 && @bytes_sent == 0_u64 && @total_bytes == total_bytes

    @transfer_id = transfer_id
    @active = 1_u8
    @cancelled = 0_u8
    @last_pct = 0_u64
    @total_bytes = total_bytes
    @bytes_sent = 0_u64
    @last_emit_ms = now_ms
  end

  pub verified total def advance_chunk!(chunk_len: UInt64, now_ms: UInt64) -> emit_progress: Bool
    requires @total_bytes <= 100_000_000_000_u64
    requires chunk_len <= 65_536_u64

    return false if @active == 0_u8 || @cancelled == 1_u8
    rem = @total_bytes - @bytes_sent
    step = if chunk_len > rem then rem else chunk_len end
    @bytes_sent += step
    pct = file_progress_pct(@bytes_sent, @total_bytes)
    elapsed = if now_ms >= @last_emit_ms then now_ms - @last_emit_ms else 0_u64 end
    should_emit = file_should_emit_progress?(elapsed, pct, @last_pct, @bytes_sent, @total_bytes)
    if should_emit
      @last_pct = pct
      @last_emit_ms = now_ms
    end
    should_emit
  end

  pub verified total def finish!
    ensures @active == 0_u8

    @active = 0_u8
  end

  pub verified total def cancel!
    ensures @active == 0_u8 && @cancelled == 1_u8

    @active = 0_u8
    @cancelled = 1_u8
  end
end

# ============================================================================
# 4. USB Redirection 4-Slot Lossless Session State Machine (`usb.rs`)
# ============================================================================

pub verified total def usb_rx_can_enqueue?(queued: UInt64, incoming: UInt64) -> res: Bool
  requires queued <= 8_388_608_u64
  ensures  res == (incoming <= 8_388_608_u64 - queued)

  incoming <= 8_388_608_u64 - queued
end

#[repr(C)]
pub struct UsbRedirSessionState
  attached: FixedArray[UInt8, 4]
  vendor_ids: FixedArray[UInt16, 4]
  product_ids: FixedArray[UInt16, 4]
  rx_queued: FixedArray[UInt64, 4]
  overflow_detaches: UInt64
end

impl UsbRedirSessionState
  pub def empty -> UsbRedirSessionState
    UsbRedirSessionState.new(
      attached: FixedArray.filled(0_u8),
      vendor_ids: FixedArray.filled(0_u16),
      product_ids: FixedArray.filled(0_u16),
      rx_queued: FixedArray.filled(0_u64),
      overflow_detaches: 0_u64
    )
  end

  pub verified total def active_count -> res: UInt8
    ensures res <= 4_u8

    mut c: UInt8 = 0_u8
    mut i: Int64 = 0
    while i < 4
      invariant i >= 0 && i <= 4
      invariant c <= 4_u8 && c.to_i64 <= i
      decreases 4 - i

      if @attached[i] == 1_u8
        c += 1_u8
      end
      i += 1
    end
    c
  end

  pub verified total def find_free_slot -> res: Int32
    ensures res >= -1_i32 && res < 4_i32
    ensures (res == -1_i32 ==> forall k in 0...4: @attached[k] != 0_u8)

    mut i: Int64 = 0
    while i < 4
      invariant i >= 0 && i <= 4
      invariant forall k in 0...i: @attached[k] != 0_u8
      decreases 4 - i

      if @attached[i] == 0_u8
        if i == 0
          return 0_i32
        elsif i == 1
          return 1_i32
        elsif i == 2
          return 2_i32
        else
          return 3_i32
        end
      end
      i += 1
    end
    -1_i32
  end

  pub def attach_slot!(slot: UInt8, vid: UInt16, pid: UInt16) -> UInt8
    return USB_STATUS_INVALID_SLOT if slot >= MAX_USB_SLOTS
    idx = slot.to_i64
    return USB_STATUS_SLOT_IN_USE if @attached[idx] == 1_u8
    @attached[idx] = 1_u8
    @vendor_ids[idx] = vid
    @product_ids[idx] = pid
    @rx_queued[idx] = 0_u64
    USB_STATUS_OK
  end

  pub def detach_slot!(slot: UInt8) -> UInt8
    return USB_STATUS_INVALID_SLOT if slot >= MAX_USB_SLOTS
    idx = slot.to_i64
    return USB_STATUS_NOT_ATTACHED if @attached[idx] == 0_u8
    @attached[idx] = 0_u8
    @vendor_ids[idx] = 0_u16
    @product_ids[idx] = 0_u16
    @rx_queued[idx] = 0_u64
    USB_STATUS_OK
  end

  pub verified total def detach_all!
    ensures forall k in 0...4: @attached[k] == 0_u8 && @rx_queued[k] == 0_u64

    mut i: Int64 = 0
    while i < 4
      invariant i >= 0 && i <= 4
      invariant forall k in 0...i: @attached[k] == 0_u8 && @rx_queued[k] == 0_u64
      decreases 4 - i

      @attached[i] = 0_u8
      @vendor_ids[i] = 0_u16
      @product_ids[i] = 0_u16
      @rx_queued[i] = 0_u64
      i += 1
    end
  end

  # Lossless framing cap (`usb.rs:123-128`): if incoming bytes would exceed 8 MiB,
  # cleanly detach the slot instead of silently dropping mid-stream `usbredir` bytes.
  pub def push_rx_bytes!(slot: UInt8, incoming_bytes: UInt64) -> UInt8
    return USB_STATUS_INVALID_SLOT if slot >= MAX_USB_SLOTS
    idx = slot.to_i64
    return USB_STATUS_NOT_ATTACHED if @attached[idx] == 0_u8
    cur = @rx_queued[idx]
    if cur > MAX_USB_READ_QUEUE_BYTES || !usb_rx_can_enqueue?(cur, incoming_bytes)
      @attached[idx] = 0_u8
      @vendor_ids[idx] = 0_u16
      @product_ids[idx] = 0_u16
      @rx_queued[idx] = 0_u64
      if @overflow_detaches < UInt64::MAX
        @overflow_detaches += 1_u64
      end
      return USB_STATUS_OVERFLOW_DETACHED
    end
    @rx_queued[idx] = cur + incoming_bytes
    USB_STATUS_OK
  end

  pub def consume_rx_bytes!(slot: UInt8, max_bytes: UInt64) -> UInt64
    return 0_u64 if slot >= MAX_USB_SLOTS
    idx = slot.to_i64
    return 0_u64 if @attached[idx] == 0_u8
    cur = @rx_queued[idx]
    taken = if max_bytes < cur then max_bytes else cur end
    @rx_queued[idx] = cur - taken
    taken
  end
end
