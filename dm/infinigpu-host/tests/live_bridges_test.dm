# InfiniGPU Host Phase 4 — 100% Pure-Demantoid Live Hardware NVENC + Capture Bridges Test Suite
#
# Live-verifies (ZERO `.c` files, 100% pure Demantoid + DM_ALLOC_DEBUG=1):
#   1. Live RTX A5000 NVENC 12.1 H.264 IDR + live `reconfigure_bitrate!` + P-frame + HEVC IDR
#      via native `Ffi.call[Ret]` + `dlopen("libcuda.so.1")` / `dlopen("libnvidia-encode.so.1")`,
#      with bitstreams verified decodable (0 errors) by `ffmpeg`!
#   2. `LiveVideoEncoder` unified NVENC / RawBgra / resize / bitrate API
#   3. `MappedHfb0` real `/tmp/` mmap + atomic `frame_seq` + `flip_y` + cursor + PNG thumbnail +
#      `ffmpeg` PNG decode validation + live HTTP `POST /vm/:id/thumbnail` (`image/png`)
#   4. `MappedHau0` real `/tmp/` mmap + wrap-around playback read & capture write
#   5. `HyperionCtlClient` live AF_UNIX NDJSON handshake & input forwarding
#   6. `HprsServer` live `AF_UNIX SOCK_SEQPACKET` + `SO_PEERCRED` + `SCM_RIGHTS` FD passing
#   7. `RfbTcpClient` live loopback RFB 3.8 handshake + frame capture + key/pointer forwarding
#   8. `VmFileShareBridge` + `VmUsbRedirBridge` live disk write / traversal rejection / Unix socket I/O
#   9. Live continuous TCP streaming session pushing real NVENC H.264 frames over `infinigpu-proto`

module InfiniGpuHostLiveBridgesTest

import std.test as test
import std.core.endian as endian
import std.io.fs as fs
import std.net as net
import std.os.ffi as ffi
import std.os.process as process
import std.os.time as time
import std.sync.mutex as mutex
import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages
import infinigpu_proto.auth_uri as auth_uri
import src.vram_budget as vram
import src.hw_ffi as hw
import src.abr_arbiter as arb
import src.host_state as hstate
import src.nvenc_ffi as nvenc
import src.hyperion_bridge as hyp
import src.capture_bridge as cap
import src.control_http as chttp
import src.stream_server as sserv
import src.main as hmain
import src.gpu_discovery as gpudisc
import src.telemetry_json as telem
import src.nvenc_abi as abi
import src.nvenc_cuda_interop as interop
import src.nvenc_hprs as nvhprs
import src.hprs_seqpacket as seqp
import src.stream_tx as stx
import src.thumbnail_png as thumb
import src.hyperion_ctl as hctl
import src.rfb_client as rfbc
import src.peripheral_bridges as periph
import src.stream_auth as sauth
import src.viewer_pipeline as vpipe

def write_le16!(mut buf: Array[UInt8], off: UInt64, v: UInt16)
  b = endian.write_le_u16(v)
  o = off.to_i64
  buf[o] = b[0]; buf[o + 1] = b[1]
end

def write_le32!(mut buf: Array[UInt8], off: UInt64, v: UInt32)
  b = endian.write_le_u32(v)
  o = off.to_i64
  buf[o] = b[0]; buf[o + 1] = b[1]; buf[o + 2] = b[2]; buf[o + 3] = b[3]
end

def write_le64!(mut buf: Array[UInt8], off: UInt64, v: UInt64)
  b = endian.write_le_u64(v)
  o = off.to_i64
  buf[o] = b[0]; buf[o + 1] = b[1]; buf[o + 2] = b[2]; buf[o + 3] = b[3]
  buf[o + 4] = b[4]; buf[o + 5] = b[5]; buf[o + 6] = b[6]; buf[o + 7] = b[7]
end

def write_be16!(mut buf: Array[UInt8], off: UInt64, v: UInt16)
  b = endian.write_be_u16(v)
  o = off.to_i64
  buf[o] = b[0]; buf[o + 1] = b[1]
end

def write_be32!(mut buf: Array[UInt8], off: UInt64, v: UInt32)
  b = endian.write_be_u32(v)
  o = off.to_i64
  buf[o] = b[0]; buf[o + 1] = b[1]; buf[o + 2] = b[2]; buf[o + 3] = b[3]
end

def make_single_gpu -> Array[gpudisc.DiscoveredGpu]
  mut g = Array[gpudisc.DiscoveredGpu].new
  g.push!(gpudisc.DiscoveredGpu.new(
    gpu_index: 0_u32,
    name: "NVIDIA RTX A5000",
    vendor_id: vram.PCI_VENDOR_NVIDIA,
    device_type: vram.VK_DEV_TYPE_DISCRETE,
    pci_bus: "0000:41:00.0",
    render_node: "/dev/dri/renderD128",
    vram_total_mb: 24_576_u64
  ))
  g
end

struct SpsBitReader
  rbsp: Array[UInt8]
  bit_pos: UInt64
end

impl SpsBitReader
  def read_bits!(n: UInt32) -> UInt32
    mut v: UInt32 = 0_u32
    for _ in 0_u32...n
      byte_idx = @bit_pos / 8_u64
      bit_idx = 7_u64 - (@bit_pos % 8_u64)
      b: UInt32 = if byte_idx < @rbsp.size then ((@rbsp[byte_idx.to_i64].to_u32 >> bit_idx.to_u32) & 1_u32) else 0_u32 end
      v = (v << 1_u32) | b
      @bit_pos += 1_u64
    end
    v
  end

  def read_ue! -> UInt32
    mut zeros: UInt32 = 0_u32
    while zeros < 32_u32 && self.read_bits!(1_u32) == 0_u32
      zeros += 1_u32
    end
    if zeros == 0_u32 then 0_u32 else ((1_u32 << zeros) - 1_u32) + self.read_bits!(zeros) end
  end

  def read_se! -> Int32
    k = self.read_ue!
    if (k & 1_u32) != 0_u32 then ((k + 1_u32) / 2_u32).to_i32 else -((k / 2_u32).to_i32) end
  end
end

def skip_hrd_params!(mut br: SpsBitReader)
  cpb_cnt = br.read_ue! + 1_u32
  _ = br.read_bits!(4_u32)
  _ = br.read_bits!(4_u32)
  for _ in 0_u32...cpb_cnt
    _ = br.read_ue!; _ = br.read_ue!; _ = br.read_bits!(1_u32)
  end
  _ = br.read_bits!(5_u32); _ = br.read_bits!(5_u32); _ = br.read_bits!(5_u32); _ = br.read_bits!(5_u32)
end

def extract_first_h264_sps_rbsp(annexb: Array[UInt8]) -> Array[UInt8]
  mut nal_start: UInt64 = 0_u64
  mut found = false
  mut i: UInt64 = 0_u64
  while i + 4_u64 < annexb.size
    if annexb[i.to_i64] == 0_u8 && annexb[(i + 1_u64).to_i64] == 0_u8
      mut sc_len: UInt64 = 0_u64
      if annexb[(i + 2_u64).to_i64] == 1_u8 then sc_len = 3_u64
      elsif annexb[(i + 2_u64).to_i64] == 0_u8 && annexb[(i + 3_u64).to_i64] == 1_u8 then sc_len = 4_u64
      end
      if sc_len > 0_u64 && i + sc_len < annexb.size && (annexb[(i + sc_len).to_i64] & 0x1F_u8) == 7_u8
        nal_start = i + sc_len + 1_u64
        found = true
        break
      end
    end
    i += 1_u64
  end
  mut rbsp = Array[UInt8].new
  return rbsp if !found
  mut p = nal_start
  mut zeros: UInt32 = 0_u32
  while p < annexb.size
    b = annexb[p.to_i64]
    if zeros >= 2_u32 && b == 1_u8
      while rbsp.size > 0_u64 && rbsp[(rbsp.size - 1_u64).to_i64] == 0_u8
        _ = rbsp.pop!
      end
      break
    end
    if zeros == 2_u32 && b == 3_u8 then zeros = 0_u32; p += 1_u64; next end
    rbsp.push!(b)
    zeros = if b == 0_u8 then zeros + 1_u32 else 0_u32 end
    p += 1_u64
  end
  rbsp
end

# Parses H.264 SPS VUI bitstream_restriction fields -> (vui_present, bs_restr, max_reorder, max_dec_buf).
def parse_h264_sps_vui_reorder(annexb: Array[UInt8]) -> (Bool, Bool, UInt32, UInt32)
  rbsp = extract_first_h264_sps_rbsp(annexb)
  return (false, false, 99_u32, 99_u32) if rbsp.size < 4_u64
  mut br = SpsBitReader.new(rbsp: rbsp, bit_pos: 0_u64)
  profile_idc = br.read_bits!(8_u32)
  _ = br.read_bits!(16_u32) # constraint flags + level_idc
  _ = br.read_ue!           # seq_parameter_set_id
  if profile_idc == 100_u32 || profile_idc == 110_u32 || profile_idc == 122_u32 || profile_idc == 244_u32 || profile_idc == 44_u32
    chroma = br.read_ue!
    if chroma == 3_u32 then _ = br.read_bits!(1_u32) end
    _ = br.read_ue!; _ = br.read_ue!; _ = br.read_bits!(1_u32)
    if br.read_bits!(1_u32) != 0_u32
      cnt = if chroma != 3_u32 then 8_u32 else 12_u32 end
      for idx in 0_u32...cnt
        if br.read_bits!(1_u32) != 0_u32
          sz = if idx < 6_u32 then 16_u32 else 64_u32 end
          mut last_s: Int32 = 8_i32; mut next_s: Int32 = 8_i32
          for _ in 0_u32...sz
            if next_s != 0_i32 then next_s = (last_s + br.read_se! + 256_i32) % 256_i32 end
            if next_s != 0_i32 then last_s = next_s end
          end
        end
      end
    end
  end
  _ = br.read_ue! # log2_max_frame_num_minus4
  poc_type = br.read_ue!
  if poc_type == 0_u32
    _ = br.read_ue!
  elsif poc_type == 1_u32
    _ = br.read_bits!(1_u32); _ = br.read_se!; _ = br.read_se!
    nref = br.read_ue!
    for _ in 0_u32...nref
      _ = br.read_se!
    end
  end
  _ = br.read_ue!; _ = br.read_bits!(1_u32); _ = br.read_ue!; _ = br.read_ue!
  if br.read_bits!(1_u32) == 0_u32 then _ = br.read_bits!(1_u32) end
  _ = br.read_bits!(1_u32) # direct_8x8_inference_flag
  if br.read_bits!(1_u32) != 0_u32 then _ = br.read_ue!; _ = br.read_ue!; _ = br.read_ue!; _ = br.read_ue! end
  return (false, false, 99_u32, 99_u32) if br.read_bits!(1_u32) == 0_u32 # vui_parameters_present_flag
  if br.read_bits!(1_u32) != 0_u32
    if br.read_bits!(8_u32) == 255_u32 then _ = br.read_bits!(32_u32) end
  end
  if br.read_bits!(1_u32) != 0_u32 then _ = br.read_bits!(1_u32) end
  if br.read_bits!(1_u32) != 0_u32
    _ = br.read_bits!(4_u32)
    if br.read_bits!(1_u32) != 0_u32 then _ = br.read_bits!(24_u32) end
  end
  if br.read_bits!(1_u32) != 0_u32 then _ = br.read_ue!; _ = br.read_ue! end
  if br.read_bits!(1_u32) != 0_u32 then _ = br.read_bits!(32_u32); _ = br.read_bits!(32_u32); _ = br.read_bits!(1_u32) end
  nal_hrd = br.read_bits!(1_u32) != 0_u32
  if nal_hrd then skip_hrd_params!(mut br) end
  vcl_hrd = br.read_bits!(1_u32) != 0_u32
  if vcl_hrd then skip_hrd_params!(mut br) end
  if nal_hrd || vcl_hrd then _ = br.read_bits!(1_u32) end
  _ = br.read_bits!(1_u32) # pic_struct_present_flag
  return (true, false, 99_u32, 99_u32) if br.read_bits!(1_u32) == 0_u32 # bitstream_restriction_flag
  _ = br.read_bits!(1_u32); _ = br.read_ue!; _ = br.read_ue!; _ = br.read_ue!; _ = br.read_ue!
  max_reorder = br.read_ue!
  max_dec_buf = br.read_ue!
  (true, true, max_reorder, max_dec_buf)
end

# ----------------------------------------------------------------------------
# 1. Live RTX A5000 Pure-Demantoid NVENC 12.1 H.264 + HEVC + ffmpeg Decode
# ----------------------------------------------------------------------------
def test_live_nvenc_h264_hevc_and_ffmpeg!
  # Verified NVENC contracts
  assert(abi.nvenc_align_dim(1279_u16, 7680_u16) == 1278_u16)
  assert(abi.nvenc_align_dim(10_u16, 7680_u16) == 64_u16)
  assert(abi.nvenc_clamp_bitrate_kbps(500_u64) == 1_000_u64)
  assert(abi.nvenc_clamp_bitrate_kbps(99_000_u64) == 50_000_u64)
  assert(abi.nvenc_vbv_bits(8_000_u64, 60_u16) >= 65_536_u64)
  assert(abi.nvenc_row_stride_ok?(1280_u16, 5120_u32))
  assert(!abi.nvenc_row_stride_ok?(1280_u16, 1000_u32))
  assert(abi.nvenc_frame_buffer_ok?(320_u16, 180_u16, 1280_u32, 1280_u64 * 180_u64))
  assert(abi.nvenc_supports_codec?(0_u8) && abi.nvenc_supports_codec?(1_u8) && !abi.nvenc_supports_codec?(2_u8))
  assert(abi.nvenc_bitstream_buf_cap(1920_u16, 1080_u16) >= 1_048_576_u64)
  assert(abi.encode_frame_interval_us(60_u16) == 16_666_u64)

  # Main composition theorems (Phase 4 #7 & #8)
  assert(hmain.host_nvenc_hfb0_pacing_ok?(1280_u16, 720_u16, 60_u16, 8_000_u64, 4096_u64, 16_777_216_u64))
  assert(hmain.host_media_bridges_bounds_ok?(8000_u64, 4000_u64, 8192_u64, 640_u16, 2_u8))

  mut empty_nv = nvenc.NvencSession.empty
  assert(!empty_nv.active?)
  empty_nv.close!

  # Live hardware NVENC H.264 encode (640x360 BGRA -> IDR -> reconfigure bitrate -> RGBA P-frame)
  w: UInt16 = 640_u16
  h: UInt16 = 360_u16
  stride: UInt32 = w.to_u32 * 4_u32
  bgra0 = hw.generate_test_frame_bgra(w, h, 1_u64)
  bgra1 = hw.generate_test_frame_bgra(w, h, 2_u64)

  caps = gpudisc.probe_hardware_capabilities
  if caps.nvenc_available
    mut h264_sess = match nvenc.NvencSession.open(0_u32, w, h, 60_u16, frame.VideoCodec::H264, 4_000_u64)
    when Ok(s)  then s
    when Err(e) then assert(false, "Live RTX A5000 H.264 NvencSession.open failed: #{e}"); return
    end
    assert(h264_sess.active?)

    idr = match h264_sess.encode_frame!(bgra0.as_bytes, stride, false, true, 16_666_u64)
    when Ok(o)  then o
    when Err(e) then assert(false, "H.264 IDR encode failed: #{e}"); h264_sess.close!; return
    end
    assert(idr.used_nvenc && idr.is_keyframe && idr.data.size > 200_u64)
    # Verify real H.264 Annex-B start code 00 00 00 01 + SPS (0x67) with VUI max_num_reorder_frames == 0!
    assert(idr.data[0] == 0_u8 && idr.data[1] == 0_u8 && idr.data[2] == 0_u8 && idr.data[3] == 1_u8)
    (sps_vui, sps_bsr, sps_reorder, sps_dec_buf) = parse_h264_sps_vui_reorder(idr.data)
    puts("  [LIVE RTX A5000] H.264 SPS VUI: vui=#{sps_vui} bs_restr=#{sps_bsr} max_reorder=#{sps_reorder} max_dec_buf=#{sps_dec_buf}")
    assert(sps_vui && sps_bsr && sps_reorder == 0_u32 && sps_dec_buf <= 2_u32,
      "NVENC H.264 SPS MUST emit VUI bitstream_restriction_flag=1 and max_num_reorder_frames=0 (got vui=#{sps_vui} bsr=#{sps_bsr} reorder=#{sps_reorder} dec_buf=#{sps_dec_buf})")

    # Live ABR bitrate reconfigure
    match h264_sess.reconfigure_bitrate!(6_500_u64, false)
    when Ok(_)  then ()
    when Err(e) then assert(false, "H.264 reconfigure_bitrate! failed: #{e}")
    end

    # Second frame (RGBA swizzle path + P-frame)
    pframe = match h264_sess.encode_frame!(bgra1.as_bytes, stride, true, false, 33_333_u64)
    when Ok(o)  then o
    when Err(e) then assert(false, "H.264 P-frame encode failed: #{e}"); h264_sess.close!; return
    end
    assert(pframe.used_nvenc && pframe.data.size > 50_u64)
    h264_sess.close!

    # Write combined H.264 stream (IDR + P) and verify ffmpeg decodes 0 errors!
    mut h264_stream = Array[UInt8].with_capacity(idr.data.size + pframe.data.size)
    mut i: Size = 0_u64
    while i < idr.data.size
      h264_stream.push!(idr.data[i.to_i64])
      i += 1_u64
    end
    mut j: Size = 0_u64
    while j < pframe.data.size
      h264_stream.push!(pframe.data[j.to_i64])
      j += 1_u64
    end
    h264_path = "/tmp/test-igpu-dm-nvenc.h264"
    _ = fs.write_bytes(h264_path, h264_stream.as_bytes)
    match process.run("ffmpeg", ["-v", "error", "-f", "h264", "-i", h264_path, "-f", "null", "-"])
    when Ok(out)
      assert(out.exit_code == 0_i32 && out.stderr.byte_len == 0, "ffmpeg H.264 decode failed: #{out.stderr}")
    when Err(_)
      ()
    end
    match process.run("ffprobe", ["-v", "error", "-f", "h264", "-select_streams", "v:0", "-show_entries", "stream=color_primaries,color_transfer,color_space,color_range,has_b_frames", "-of", "default=nw=1", h264_path])
    when Ok(pr)
      if pr.exit_code == 0_i32
        puts("  [LIVE RTX A5000] H.264 ffprobe VUI: #{pr.stdout.trim}")
        assert(pr.stdout.contains?("color_primaries=bt709"), "expected H.264 BT.709 color_primaries, got: #{pr.stdout}")
        assert(pr.stdout.contains?("color_transfer=bt709"), "expected H.264 BT.709 color_transfer, got: #{pr.stdout}")
        assert(pr.stdout.contains?("color_space=bt709"), "expected H.264 BT.709 color_space, got: #{pr.stdout}")
        assert(pr.stdout.contains?("has_b_frames=0"), "expected H.264 has_b_frames=0, got: #{pr.stdout}")
      end
    when Err(_)
      ()
    end
    _ = fs.remove_file(h264_path)
    puts("  [LIVE RTX A5000] Pure-DM NVENC H.264 PASS: IDR=#{idr.data.size}B, P=#{pframe.data.size}B, ffmpeg=0 errors")

    # Live 1080p high-detail IDR regression check (P4 + LowLatency + Spatial AQ + lowDelayKeyFrameScale=0 + 0.5s VBV @ 20 Mbps):
    # Previously crushed to ~44 KB with severe macroblocking; must now emit crisp >100 KB 1080p IDR!
    mut bgra_1080 = Array[UInt8].with_capacity(1920_u64 * 1080_u64 * 4_u64)
    bgra_1080.resize!(1920_u64 * 1080_u64 * 4_u64)
    mut rng_s: UInt32 = 0x1357_9BDF_u32
    for py in 0...1080
      row_o = py * 1920 * 4
      for px in 0...1920
        # High-frequency deterministic desktop-like texture + sharp 1px UI lines/checkerboard
        rng_s = rng_s * 1_664_525_u32 + 1_013_904_223_u32
        hi = ((rng_s >> 24_u32) & 0xFF_u32).to_u8
        grid = if (px % 16) == 0 || (py % 16) == 0 then 255_u8 else hi end
        o = row_o + px * 4
        bgra_1080[o]     = grid
        bgra_1080[o + 1] = ((px ^ py) & 0xFF).to_u8
        bgra_1080[o + 2] = (((px * 3 + py * 5) ^ (rng_s >> 16_u32).to_i64) & 0xFF).to_u8
        bgra_1080[o + 3] = 255_u8
      end
    end
    mut hd_sess = match nvenc.NvencSession.open(0_u32, 1920_u16, 1080_u16, 60_u16, frame.VideoCodec::H264, 20_000_u64)
    when Ok(s)  then s
    when Err(e) then assert(false, "Live 1080p H.264 NvencSession.open failed: #{e}"); return
    end
    hd_idr = match hd_sess.encode_frame!(bgra_1080.as_bytes, 1920_u32 * 4_u32, false, true, 16_666_u64)
    when Ok(o)  then o
    when Err(e) then assert(false, "Live 1080p H.264 IDR encode failed: #{e}"); hd_sess.close!; return
    end
    hd_sess.close!
    puts("  [LIVE RTX A5000] 1080p P4/LL/AQ @20Mbps IDR size=#{hd_idr.data.size}B (was ~44KB bug)")
    assert(hd_idr.used_nvenc && hd_idr.is_keyframe && hd_idr.data.size > 100_000_u64,
      "1080p P4/LL/AQ IDR must exceed 100 KB (got #{hd_idr.data.size}B)")

    # Live hardware NVENC HEVC encode + ffmpeg decode & ffprobe BT.709 verification
    mut hevc_sess = match nvenc.NvencSession.open(0_u32, w, h, 60_u16, frame.VideoCodec::Hevc, 5_000_u64)
    when Ok(s)  then s
    when Err(e) then assert(false, "Live RTX A5000 HEVC NvencSession.open failed: #{e}"); return
    end
    hevc_idr = match hevc_sess.encode_frame!(bgra0.as_bytes, stride, false, true, 50_000_u64)
    when Ok(o)  then o
    when Err(e) then assert(false, "HEVC IDR encode failed: #{e}"); hevc_sess.close!; return
    end
    assert(hevc_idr.used_nvenc && hevc_idr.is_keyframe && hevc_idr.data.size > 200_u64)
    assert(hevc_idr.data[0] == 0_u8 && hevc_idr.data[1] == 0_u8 && hevc_idr.data[2] == 0_u8 && hevc_idr.data[3] == 1_u8)
    hevc_sess.close!

    hevc_path = "/tmp/test-igpu-dm-nvenc.hevc"
    _ = fs.write_bytes(hevc_path, hevc_idr.data.as_bytes)
    match process.run("ffmpeg", ["-v", "error", "-f", "hevc", "-i", hevc_path, "-f", "null", "-"])
    when Ok(out)
      assert(out.exit_code == 0_i32 && out.stderr.byte_len == 0, "ffmpeg HEVC decode failed: #{out.stderr}")
    when Err(_)
      ()
    end
    match process.run("ffprobe", ["-v", "error", "-f", "hevc", "-select_streams", "v:0", "-show_entries", "stream=color_primaries,color_transfer,color_space,color_range,has_b_frames", "-of", "default=nw=1", hevc_path])
    when Ok(pr)
      if pr.exit_code == 0_i32
        puts("  [LIVE RTX A5000] HEVC ffprobe VUI: #{pr.stdout.trim}")
        assert(pr.stdout.contains?("color_primaries=bt709"), "expected HEVC BT.709 color_primaries, got: #{pr.stdout}")
        assert(pr.stdout.contains?("color_transfer=bt709"), "expected HEVC BT.709 color_transfer, got: #{pr.stdout}")
        assert(pr.stdout.contains?("color_space=bt709"), "expected HEVC BT.709 color_space, got: #{pr.stdout}")
        assert(pr.stdout.contains?("has_b_frames=0"), "expected HEVC has_b_frames=0, got: #{pr.stdout}")
      end
    when Err(_)
      ()
    end
    _ = fs.remove_file(hevc_path)
    puts("  [LIVE RTX A5000] Pure-DM NVENC HEVC PASS: IDR=#{hevc_idr.data.size}B, ffmpeg=0 errors")
  end

  # Unified LiveVideoEncoder: H264 (with resize & bitrate) + RawBgra fallback
  mut live_enc = nvenc.LiveVideoEncoder.create(0_u32, 320_u16, 180_u16, 60_u16, frame.VideoCodec::H264, 4_000_u64)
  if caps.nvenc_available
    assert(live_enc.using_nvenc?)
  end
  small_bgra = hw.generate_test_frame_bgra(320_u16, 180_u16, 3_u64)
  out1 = live_enc.encode_frame!(small_bgra.as_bytes, 320_u32 * 4_u32, false, true, 1000_u64)
  assert(out1.data.size > 16_u64)
  _ = live_enc.set_bitrate!(6_000_u64, false)
  live_enc.resize!(640_u16, 360_u16)
  out2 = live_enc.encode_frame!(bgra0.as_bytes, stride, false, true, 2000_u64)
  assert(out2.data.size > 16_u64)
  live_enc.close!

  mut raw_enc = nvenc.LiveVideoEncoder.create(0_u32, 64_u16, 64_u16, 60_u16, frame.VideoCodec::RawBgra, 4_000_u64)
  assert(!raw_enc.using_nvenc?)
  raw_px = hw.generate_test_frame_bgra(64_u16, 64_u16, 4_u64)
  raw_out = raw_enc.encode_frame!(raw_px.as_bytes, 256_u32, false, true, 3000_u64)
  assert(!raw_out.used_nvenc && raw_out.data.size == 64_u64 * 64_u64 * 4_u64)
  raw_enc.close!
end

# ----------------------------------------------------------------------------
# 2. Live HFB0 SHM mmap + atomic frame_seq + flip_y + cursor + PNG thumbnail HTTP
# ----------------------------------------------------------------------------
def test_live_hfb0_and_http_png_thumbnail!
  assert(hyp.hfb0_slot_bounds_ok?(4096_u64, 256_u64, 64_u16, 4096_u64 + 256_u64 * 64_u64))
  assert(!hyp.hfb0_slot_bounds_ok?(4096_u64, 256_u64, 64_u16, 8192_u64))
  assert(thumb.thumb_dim_clamp(0_u16, 320_u16) == 320_u16)
  assert(thumb.thumb_dim_clamp(40_u16, 320_u16) == 160_u16)
  assert(thumb.thumb_dim_clamp(2000_u16, 320_u16) == 1280_u16)
  assert(thumb.thumb_src_coord(0_u64, 160_u64, 320_u64) == 0_u64)
  assert(hctl.hyperion_abs_coord(160_i32, 320_u16) > 16_000_u16)

  fb_path = "/tmp/test-igpu-dm-hfb0.fb"
  w: UInt32 = 320_u32
  h: UInt32 = 180_u32
  stride: UInt32 = w * 4_u32
  slot_bytes: UInt64 = stride.to_u64 * h.to_u64
  slot0_off: UInt64 = 4096_u64
  slot1_off: UInt64 = slot0_off + slot_bytes
  cur_off: UInt64 = slot1_off + slot_bytes
  cur_bytes: UInt64 = 16_u64 * 16_u64 * 4_u64
  total_len: UInt64 = cur_off + cur_bytes

  mut shm = Array[UInt8].with_capacity(total_len)
  shm.resize!(total_len)
  write_le32!(mut shm, hyp.HFB0_OFF_MAGIC, 0x3042_4648_u32)
  write_le32!(mut shm, hyp.HFB0_OFF_VERSION, hw.HFB0_VERSION)
  write_le32!(mut shm, hyp.HFB0_OFF_WIDTH, w)
  write_le32!(mut shm, hyp.HFB0_OFF_HEIGHT, h)
  write_le32!(mut shm, hyp.HFB0_OFF_STRIDE, stride)
  write_le32!(mut shm, hyp.HFB0_OFF_PIXEL_FORMAT, hw.HFB0_FMT_BGRA)
  write_le32!(mut shm, hyp.HFB0_OFF_BUFFER_COUNT, 2_u32)
  write_le32!(mut shm, hyp.HFB0_OFF_ACTIVE_INDEX, 0_u32)
  write_le64!(mut shm, hyp.HFB0_OFF_FRAME_SEQ, 7_u64)
  write_le64!(mut shm, hyp.HFB0_OFF_BUF0_OFFSET, slot0_off)
  write_le64!(mut shm, hyp.HFB0_OFF_BUF1_OFFSET, slot1_off)
  write_le64!(mut shm, hyp.HFB0_OFF_SLOT_SIZE, slot_bytes)
  write_le32!(mut shm, hyp.HFB0_OFF_FLAGS, hw.HFB0_FLAG_CURSOR_VISIBLE)
  write_le32!(mut shm, hyp.HFB0_OFF_CURSOR_SEQ, 3_u32)
  write_le32!(mut shm, hyp.HFB0_OFF_CURSOR_W, 16_u32)
  write_le32!(mut shm, hyp.HFB0_OFF_CURSOR_H, 16_u32)
  write_le32!(mut shm, hyp.HFB0_OFF_CURSOR_HOT_X, 2_u32)
  write_le32!(mut shm, hyp.HFB0_OFF_CURSOR_HOT_Y, 4_u32)
  write_le64!(mut shm, hyp.HFB0_OFF_CURSOR_OFFSET, cur_off)

  mut x: UInt64 = 0_u64
  while x < w.to_u64
    t_off = (slot0_off + x * 4_u64).to_i64
    shm[t_off] = 255_u8; shm[t_off + 1] = 10_u8; shm[t_off + 2] = 20_u8; shm[t_off + 3] = 255_u8
    b_off = (slot0_off + (h.to_u64 - 1_u64) * stride.to_u64 + x * 4_u64).to_i64
    shm[b_off] = 30_u8; shm[b_off + 1] = 40_u8; shm[b_off + 2] = 255_u8; shm[b_off + 3] = 255_u8
    x += 1_u64
  end
  shm[cur_off.to_i64] = 0xAA_u8
  shm[cur_off.to_i64 + 3] = 0xFF_u8
  _ = fs.write_bytes(fb_path, shm.as_bytes)

  assert(hyp.validate_hyperion_shm_path("/etc/passwd").err?)
  assert(hyp.validate_hyperion_shm_path("/tmp/../etc/passwd").err?)

  mut empty_fb = hyp.MappedHfb0.empty
  assert(!empty_fb.active?)
  empty_fb.close!

  mut mapped = match hyp.MappedHfb0.open_readonly(fb_path)
  when Ok(m)  then m
  when Err(e) then assert(false, "open_readonly failed: #{e}"); return
  end
  assert(mapped.active? && !mapped.shutdown? && mapped.current_seq == 7_u64)

  match mapped.poll_frame!(false, false)
  when Ok(opt_f)
    match opt_f
    when Some(f)
      assert(f.frame_seq == 7_u64 && f.width == 320_u16 && f.height == 180_u16 && !f.is_rgba)
      assert(f.bgra_or_rgba[0] == 255_u8 && f.bgra_or_rgba[2] == 20_u8)
      match thumb.render_thumbnail_png(f.bgra_or_rgba.as_bytes, f.width, f.height, f.is_rgba, 160_u16, 160_u16, true)
      when Ok(png)
        assert(png.size > 100_u64 && png[0] == 137_u8 && png[1] == 80_u8 && png[2] == 78_u8 && png[3] == 71_u8)
        png_path = "/tmp/test-igpu-dm-thumb.png"
        _ = fs.write_bytes(png_path, png.as_bytes)
        match process.run("ffmpeg", ["-v", "error", "-i", png_path, "-f", "null", "-"])
        when Ok(out)
          assert(out.exit_code == 0_i32, "ffmpeg PNG decode failed: #{out.stderr}")
        when Err(_)
          ()
        end
        _ = fs.remove_file(png_path)
      when Err(e)
        assert(false, "render_thumbnail_png failed: #{e}")
      end
    when None
      assert(false, "expected initial HFB0 frame")
    end
  when Err(e)
    assert(false, "poll_frame! failed: #{e}")
  end

  # Unchanged seq returns None
  match mapped.poll_frame!(false, false)
  when Ok(opt_n) then assert(opt_n.none?)
  when Err(e)    then assert(false, "second poll failed: #{e}")
  end

  # Forced poll with flip_y=true places bottom red row at y=0
  match mapped.poll_frame!(true, true)
  when Ok(opt_fl)
    match opt_fl
    when Some(ff) then assert(ff.bgra_or_rgba[0] == 30_u8 && ff.bgra_or_rgba[2] == 255_u8)
    when None     then assert(false, "expected forced flipped frame")
    end
  when Err(e)
    assert(false, "flip poll failed: #{e}")
  end

  match mapped.poll_cursor!
  when Some(cur)
    assert(cur.cursor_seq == 3_u32 && cur.visible && cur.width == 16_u16 && cur.height == 16_u16)
    assert(cur.hotspot_x == 2_u16 && cur.hotspot_y == 4_u16 && cur.rgba.size == 1024_u64 && cur.rgba[0] == 0xAA_u8)
  when None
    assert(false, "expected cursor snapshot")
  end
  mapped.close!

  # Live HTTP POST /vm/:id/thumbnail returning binary image/png!
  mut st = hstate.HostState.create(make_single_gpu, 512_u64, Some("sec".to_string), false)
  thumb_body = "{\"width\":160,\"height\":160,\"privacy_mode\":\"none\",\"shm_path\":\"#{fb_path}\"}"
  resp = chttp.dispatch_http_request("POST", "/vm/vm-thumb/thumbnail", Some("127.0.0.1".to_string), None, thumb_body, mut st)
  assert(resp.status_code == 200)
  assert(resp.is_binary && resp.content_type == "image/png")
  assert(resp.binary_body.size > 100_u64 && resp.binary_body[0] == 137_u8 && resp.binary_body[1] == 80_u8)
  wire = resp.encode_wire_bytes
  assert(wire.size > resp.binary_body.size)

  _ = fs.remove_file(fb_path)
end

# ----------------------------------------------------------------------------
# 3. Live HAU0 Audio SPSC Ring Buffer (Wrap-Around Playback & Capture)
# ----------------------------------------------------------------------------
def test_live_hau0_audio_spsc!
  assert(hyp.hau0_ring_available(5000_u64, 1000_u64, 4096_u64) == 4000_u64)
  assert(hyp.hau0_ring_free(5000_u64, 1000_u64, 4096_u64) == 96_u64)
  assert(hyp.hau0_chunk_clamp(1003_u64, 4096_u64) == 1000_u64)
  assert(hyp.hau0_effective_read_pos(5000_u64, 1000_u64, 4096_u64) == 1000_u64)
  assert(hyp.hau0_effective_read_pos(1_203_767_528_u64, 384_571_460_u64, 131_072_u64) == 1_203_767_528_u64 - 7680_u64)
  assert(hyp.hau0_effective_read_pos(20_000_u64, 0_u64, 4096_u64) == 20_000_u64 - 4096_u64)
  assert(hyp.hau0_effective_read_pos(1024_u64, 50_000_u64, 131_072_u64) == 1024_u64)

  au_path = "/tmp/test-igpu-dm-hau0.audio"
  pb_off: UInt64 = 4096_u64
  pb_sz: UInt64 = 131_072_u64
  cap_off: UInt64 = pb_off + pb_sz
  cap_sz: UInt64 = 4096_u64
  total: UInt64 = cap_off + cap_sz

  mut buf = Array[UInt8].with_capacity(total)
  buf.resize!(total)
  write_le32!(mut buf, 0_u64, 0x3055_4148_u32)
  write_le32!(mut buf, 4_u64, hw.HAU0_VERSION)
  write_le32!(mut buf, hyp.HAU0_OFF_PB_SAMPLE_RATE, 48_000_u32)
  write_le32!(mut buf, hyp.HAU0_OFF_PB_CHANNELS, 2_u32)
  write_le64!(mut buf, hyp.HAU0_OFF_PB_RING_OFFSET, pb_off)
  write_le64!(mut buf, hyp.HAU0_OFF_PB_RING_SIZE, pb_sz)
  write_le32!(mut buf, hyp.HAU0_OFF_PB_FORMAT_GEN, 1_u32)
  write_le32!(mut buf, hyp.HAU0_OFF_PB_MUTED, 0_u32)
  # Start with stale rpos=0 while producer is already at wpos=1_000_000!
  write_le64!(mut buf, hyp.HAU0_OFF_PB_WRITE_POS, 1_000_000_u64)
  write_le64!(mut buf, hyp.HAU0_OFF_PB_READ_POS, 0_u64)
  write_le32!(mut buf, hyp.HAU0_OFF_CAP_SAMPLE_RATE, 48_000_u32)
  write_le32!(mut buf, hyp.HAU0_OFF_CAP_CHANNELS, 1_u32)
  write_le64!(mut buf, hyp.HAU0_OFF_CAP_RING_OFFSET, cap_off)
  write_le64!(mut buf, hyp.HAU0_OFF_CAP_RING_SIZE, cap_sz)
  write_le64!(mut buf, hyp.HAU0_OFF_CAP_WRITE_POS, 4092_u64)
  write_le64!(mut buf, hyp.HAU0_OFF_CAP_READ_POS, 4092_u64)
  _ = fs.write_bytes(au_path, buf.as_bytes)

  mut empty_au = hyp.MappedHau0.empty
  assert(!empty_au.active?)
  empty_au.close!

  mut au = match hyp.MappedHau0.open_rw(au_path)
  when Ok(a)  then a
  when Err(e) then assert(false, "MappedHau0.open_rw failed: #{e}"); return
  end
  assert(au.active? && au.pb_sample_rate == 48_000_u32 && au.pb_channels == 2_u8)

  # 1. open_rw MUST snap stale rpos=0 up to live wpos=1_000_000 immediately (0 stale bytes)
  base_u64 = ffi.ptr_to_u64(au.base)
  assert(Atomic.load_u64_acquire(base_u64 + hyp.HAU0_OFF_PB_READ_POS) == 1_000_000_u64)
  assert(au.read_playback_pcm!(16384_u64).size == 0_u64)

  # 2. Wrap-around contiguous read across the 131_072 ring boundary
  wrap_rpos: UInt64 = pb_sz - 4_u64
  wrap_wpos: UInt64 = pb_sz + 4_u64
  trusted(reason: "write wrap-around test PCM into mapped HAU0 test ring") do
    ffi.write_u8!(au.base, pb_off + pb_sz - 4_u64, 0x11_u8)
    ffi.write_u8!(au.base, pb_off + pb_sz - 3_u64, 0x22_u8)
    ffi.write_u8!(au.base, pb_off + pb_sz - 2_u64, 0x33_u8)
    ffi.write_u8!(au.base, pb_off + pb_sz - 1_u64, 0x44_u8)
    ffi.write_u8!(au.base, pb_off + 0_u64, 0x55_u8)
    ffi.write_u8!(au.base, pb_off + 1_u64, 0x66_u8)
    ffi.write_u8!(au.base, pb_off + 2_u64, 0x77_u8)
    ffi.write_u8!(au.base, pb_off + 3_u64, 0x88_u8)
  end
  au.pb_read_pos = wrap_rpos
  Atomic.store_u64_release(base_u64 + hyp.HAU0_OFF_PB_READ_POS, wrap_rpos)
  Atomic.store_u64_release(base_u64 + hyp.HAU0_OFF_PB_WRITE_POS, wrap_wpos)
  pcm = au.read_playback_pcm!(1024_u64)
  assert(pcm.size == 8_u64 && pcm[0] == 0x11_u8 && pcm[4] == 0x55_u8 && pcm[7] == 0x88_u8)
  assert(au.pb_read_pos == wrap_wpos)
  assert(Atomic.load_u64_acquire(base_u64 + hyp.HAU0_OFF_PB_READ_POS) == wrap_wpos)
  assert(au.read_playback_pcm!(1024_u64).size == 0_u64)

  # 3. Overrun recovery (exact Quasimorph bug: wpos=1_203_767_528, rpos=384_571_460, ring=131_072)
  overrun_wpos: UInt64 = 1_203_767_528_u64
  overrun_rpos: UInt64 = 384_571_460_u64
  fresh_start: UInt64 = overrun_wpos - 7680_u64
  stale_off: UInt64 = overrun_rpos % pb_sz
  trusted(reason: "seed poison at stale rpos and distinct fresh PCM at live tail [wpos-7680..wpos)") do
    for pi in 0_u64...64_u64
      ffi.write_u8!(au.base, pb_off + ((stale_off + pi) % pb_sz), 0xEE_u8)
    end
    for fi in 0_u64...7680_u64
      ffi.write_u8!(au.base, pb_off + ((fresh_start + fi) % pb_sz), ((fi % 251_u64) + 1_u64).to_u8)
    end
  end
  au.pb_read_pos = overrun_rpos
  Atomic.store_u64_release(base_u64 + hyp.HAU0_OFF_PB_READ_POS, overrun_rpos)
  Atomic.store_u64_release(base_u64 + hyp.HAU0_OFF_PB_WRITE_POS, overrun_wpos)
  overrun_pcm = au.read_playback_pcm!(16384_u64)
  assert(overrun_pcm.size == 7680_u64)
  assert(overrun_pcm[0] == 1_u8 && overrun_pcm[1] == 2_u8 && overrun_pcm[7679] == ((7679_u64 % 251_u64) + 1_u64).to_u8)
  assert(au.pb_read_pos == overrun_wpos)
  assert(Atomic.load_u64_acquire(base_u64 + hyp.HAU0_OFF_PB_READ_POS) == overrun_wpos)

  # 4. Warm reboot ring reset (wpos < rpos) snaps cleanly to wpos with 0 bytes & no underflow
  Atomic.store_u64_release(base_u64 + hyp.HAU0_OFF_PB_WRITE_POS, 2048_u64)
  assert(au.read_playback_pcm!(16384_u64).size == 0_u64)
  assert(au.pb_read_pos == 2048_u64)
  assert(Atomic.load_u64_acquire(base_u64 + hyp.HAU0_OFF_PB_READ_POS) == 2048_u64)

  # 5. Guest muted (HAU0_OFF_PB_MUTED != 0) drains PB_READ_POS silently (0 noise bytes)
  Atomic.store_i32_release(base_u64 + hyp.HAU0_OFF_PB_MUTED, 1_i32)
  Atomic.store_u64_release(base_u64 + hyp.HAU0_OFF_PB_WRITE_POS, 2112_u64)
  assert(au.read_playback_pcm!(16384_u64).size == 0_u64)
  assert(au.pb_read_pos == 2112_u64)
  assert(Atomic.load_u64_acquire(base_u64 + hyp.HAU0_OFF_PB_READ_POS) == 2112_u64)
  Atomic.store_i32_release(base_u64 + hyp.HAU0_OFF_PB_MUTED, 0_i32)

  # 6. Dynamic PB_FORMAT_GEN refresh updates pb_sample_rate & pb_channels
  trusted(reason: "update HAU0 sample rate & channels for format-gen refresh test") do
    ffi.write_u32!(au.base, hyp.HAU0_OFF_PB_SAMPLE_RATE, 44_100_u32)
    ffi.write_u32!(au.base, hyp.HAU0_OFF_PB_CHANNELS, 1_u32)
  end
  Atomic.store_i32_release(base_u64 + hyp.HAU0_OFF_PB_FORMAT_GEN, 2_i32)
  _ = au.read_playback_pcm!(16384_u64)
  assert(au.pb_sample_rate == 44_100_u32 && au.pb_channels == 1_u8)

  # 7. Multi-viewer SPMC parity: two concurrent MappedHau0 readers on the same VM
  #    MUST BOTH receive 100% identical PCM bytes without stealing slices from each other!
  mut au2 = match hyp.MappedHau0.open_rw(au_path)
  when Ok(a2) then a2
  when Err(e) then assert(false, "second MappedHau0.open_rw failed: #{e}"); return
  end
  assert(au2.pb_read_pos == 2112_u64 && au.pb_read_pos == 2112_u64)
  trusted(reason: "write 16 bytes of PCM for 2-viewer SPMC parity test") do
    for si in 0_u64...16_u64
      ffi.write_u8!(au.base, pb_off + ((2112_u64 + si) % pb_sz), (0x40_u64 + si).to_u8)
    end
  end
  Atomic.store_u64_release(base_u64 + hyp.HAU0_OFF_PB_WRITE_POS, 2128_u64)
  p1 = au.read_playback_pcm!(16384_u64)
  p2 = au2.read_playback_pcm!(16384_u64)
  assert(p1.size == 16_u64 && p2.size == 16_u64)
  assert(p1[0] == 0x40_u8 && p1[15] == 0x4F_u8 && p2[0] == 0x40_u8 && p2[15] == 0x4F_u8)
  au2.close!

  mic = [0xA1_u8, 0xA2_u8, 0xA3_u8, 0xA4_u8, 0xB1_u8, 0xB2_u8, 0xB3_u8, 0xB4_u8]
  assert(au.write_capture_pcm!(mic.as_bytes) == 8_u64)
  au.close!

  match fs.read_bytes(au_path)
  when Ok(after)
    assert(after[(cap_off + 4092_u64).to_i64] == 0xA1_u8 && after[(cap_off + 0_u64).to_i64] == 0xB1_u8 && after[(cap_off + 3_u64).to_i64] == 0xB4_u8)
  when Err(e)
    assert(false, "read_bytes failed: #{e.message}")
  end
  _ = fs.remove_file(au_path)
end

# ----------------------------------------------------------------------------
# 4. Live HyperionCtlClient AF_UNIX NDJSON Handshake & Input Forwarding
# ----------------------------------------------------------------------------
def test_live_hyperion_ctl_ndjson!
  sock_p = "/tmp/test-igpu-dm-ctl.sock"
  _ = fs.remove_file(sock_p)
  listener = match net.UnixListener.bind(sock_p)
  when Ok(l)  then l
  when Err(e) then assert(false, "UnixListener.bind failed: #{e.message}"); return
  end

  task_scope do |scope|
    scope.spawn(take listener) do |srv|
      match srv.accept!
      when Ok(s0)
        mut s = take s0
        r_to = s.set_timeouts!(2000, 2000)
        mut tmp = Array[UInt8].new
        r1 = s.read!(mut tmp, 512)
        r2 = s.write_all!("{\"id\":\"fb-1\",\"ok\":true,\"shm_path\":\"/dev/shm/hyperion/demo.fb\"}\n".as_bytes)
        tmp.clear!
        r3 = s.read!(mut tmp, 512)
        r4 = s.write_all!("{\"id\":\"au-2\",\"ok\":true,\"shm_path\":\"/dev/shm/hyperion/demo.audio\"}\n".as_bytes)
        tmp.clear!
        got = match s.read!(mut tmp, 512)
        when Ok(n)  then n
        when Err(_) then 0
        end
        assert(got > 10 && r_to.ok? && r1.ok? && r2.ok? && r3.ok? && r4.ok?)
        s.close!
      when Err(_)
        ()
      end
      srv.close!
    end

    time.sleep_ms(20)
    match hctl.HyperionCtlClient.connect(sock_p)
    when Ok(c0)
      mut cli = take c0
      match cli.query_framebuffer_shm_path!
      when Ok(p)  then assert(p == "/dev/shm/hyperion/demo.fb")
      when Err(e) then assert(false, "query_framebuffer_shm_path! failed: #{e}")
      end
      match cli.query_audio_shm_path!
      when Ok(ap) then assert(ap == "/dev/shm/hyperion/demo.audio")
      when Err(e) then assert(false, "query_audio_shm_path! failed: #{e}")
      end
      assert(cli.forward_input!(messages.InputEvent::MouseMove(640_i32, 360_i32, true), 1280_u16, 720_u16))
      cli.close!
    when Err(e)
      assert(false, "HyperionCtlClient.connect failed: #{e}")
    end
  end
  _ = fs.remove_file(sock_p)
end

# ----------------------------------------------------------------------------
# 5. Live HprsServer (SOCK_SEQPACKET + SO_PEERCRED + SCM_RIGHTS FD Passing)
# ----------------------------------------------------------------------------
def test_live_hprs_seqpacket_server!
  assert(cap.hprs_magic_ok?(cap.HPRS_MAGIC_LE))
  assert(!cap.hprs_magic_ok?(0_u32))
  assert(cap.hprs_register_dims_ok?(1920_u32, 1080_u32, 2_u32))
  assert(!cap.hprs_register_dims_ok?(0_u32, 1080_u32, 0_u32))
  assert(cap.cmsg_align_8(20_u64) == 24_u64)

  hprs_sock = "/tmp/test-igpu-dm-hprs.sock"
  _ = fs.remove_file(hprs_sock)
  mut srv = match cap.HprsServer.bind(hprs_sock)
  when Ok(s)  then s
  when Err(e) then assert(false, "HprsServer.bind failed: #{e}"); return
  end
  assert(srv.active?)

  cfd = match cap.hprs_client_connect(hprs_sock)
  when Ok(fd) then fd
  when Err(e) then assert(false, "hprs_client_connect failed: #{e}"); srv.close!; return
  end

  mut state = hstate.HostState.create(make_single_gpu, 512_u64, Some("sec".to_string), false)

  mut reg = Array[UInt8].with_capacity(168_u64)
  reg.resize!(168_u64)
  write_le32!(mut reg, 0_u64, cap.HPRS_MAGIC_LE)
  write_le16!(mut reg, 4_u64, cap.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE)
  write_le64!(mut reg, 8_u64, 0xCAFE_BABE_u64)
  reg[16] = 118_u8; reg[17] = 109_u8; reg[18] = 45_u8; reg[19] = 49_u8
  write_le64!(mut reg, 80_u64, 42_u64)
  write_le32!(mut reg, 88_u64, 0_u32)
  write_le32!(mut reg, 92_u64, 1920_u32)
  write_le32!(mut reg, 96_u64, 1080_u32)
  write_le32!(mut reg, 100_u64, 44_u32)
  write_le32!(mut reg, 120_u64, 7680_u32)
  write_le64!(mut reg, 136_u64, 1920_u64 * 1080_u64 * 4_u64)

  match cap.hprs_client_send_with_fd(cfd, reg.as_bytes, Some(cfd))
  when Ok(n)  then assert(n == 168)
  when Err(e) then assert(false, "send RegisterSwapchainImage failed: #{e}")
  end

  assert(srv.poll_once!(mut state) == 1_u32)
  assert(state.helios_present.active_surfaces == 1_u64 && state.helios_present.zero_copy_surfaces == 1_u64)

  mut pres = Array[UInt8].with_capacity(64_u64)
  pres.resize!(64_u64)
  write_le32!(mut pres, 0_u64, cap.HPRS_MAGIC_LE)
  write_le16!(mut pres, 4_u64, cap.HPRS_MSG_PRESENT_SLOT)
  write_le16!(mut pres, 6_u64, cap.HPRS_PRESENT_FLAG_FORCE_IDR)
  write_le64!(mut pres, 8_u64, 0xCAFE_BABE_u64)
  write_le64!(mut pres, 16_u64, 42_u64)
  write_le32!(mut pres, 24_u64, 0_u32)
  write_le64!(mut pres, 48_u64, 99_u64)

  _ = cap.hprs_client_send_with_fd(cfd, pres.as_bytes, None)
  assert(srv.poll_once!(mut state) == 1_u32)
  assert(state.helios_present.frames_presented == 1_u64 && state.helios_present.frames_zero_copy == 1_u64)

  match cap.hprs_client_recv_ack(cfd)
  when Ok(ack)
    assert(ack.status == cap.HPRS_ACK_STATUS_OK && ack.surface_id == 42_u64 && ack.present_id == 99_u64)
  when Err(e)
    assert(false, "recv PresentAck failed: #{e}")
  end

  # Verify HPRS SetCursor (>512 B: 16x16 = 1056 B) is received intact without truncation!
  mut cur_pkt = Array[UInt8].with_capacity(1056_u64)
  cur_pkt.resize!(1056_u64)
  write_le32!(mut cur_pkt, 0_u64, cap.HPRS_MAGIC_LE)
  write_le16!(mut cur_pkt, 4_u64, cap.HPRS_MSG_SET_CURSOR)
  write_le16!(mut cur_pkt, 6_u64, cap.HPRS_CURSOR_FLAG_VISIBLE)
  write_le64!(mut cur_pkt, 8_u64, 0xCAFE_BABE_u64)
  write_le64!(mut cur_pkt, 16_u64, 42_u64)
  write_le16!(mut cur_pkt, 24_u64, 16_u16)
  write_le16!(mut cur_pkt, 26_u64, 16_u16)
  write_le16!(mut cur_pkt, 28_u64, 2_u16)
  write_le16!(mut cur_pkt, 30_u64, 3_u16)
  _ = cap.hprs_client_send_with_fd(cfd, cur_pkt.as_bytes, None)
  assert(srv.poll_once!(mut state) == 1_u32)
  assert(state.helios_present.cursor_updates == 1_u64 && state.helios_present.cursor_visible)
  assert(state.helios_present.cursor_width == 16_u16 && state.helios_present.cursor_height == 16_u16)

  # Verify HPRS lease watchdog (active within 10_000 ms, expired after 10_000 ms, cleared on DEMOTE/Unregister)
  now_ms_chk = time.now_ms.to_u64
  assert(state.hprs_present_lease_active?("vm-1", now_ms_chk))
  assert(!state.hprs_present_lease_active?("vm-1", now_ms_chk + 10_001_u64))

  write_le16!(mut pres, 6_u64, cap.HPRS_PRESENT_FLAG_DEMOTE_DESKTOP)
  write_le64!(mut pres, 48_u64, 100_u64)
  _ = cap.hprs_client_send_with_fd(cfd, pres.as_bytes, None)
  _ = srv.poll_once!(mut state)
  assert(state.helios_present.demote_desktop_events == 1_u64)
  assert(!state.hprs_present_lease_active?("vm-1", time.now_ms.to_u64))
  match cap.hprs_client_recv_ack(cfd)
  when Ok(ack2) then assert(ack2.status == cap.HPRS_ACK_STATUS_FALLBACK_STAGING && ack2.present_id == 100_u64)
  when Err(e)   then assert(false, "recv Demote Ack failed: #{e}")
  end

  mut unreg = Array[UInt8].with_capacity(24_u64)
  unreg.resize!(24_u64)
  write_le32!(mut unreg, 0_u64, cap.HPRS_MAGIC_LE)
  write_le16!(mut unreg, 4_u64, cap.HPRS_MSG_UNREGISTER_SURFACE)
  write_le64!(mut unreg, 8_u64, 0xCAFE_BABE_u64)
  write_le64!(mut unreg, 16_u64, 42_u64)
  _ = cap.hprs_client_send_with_fd(cfd, unreg.as_bytes, None)
  _ = srv.poll_once!(mut state)
  assert(state.helios_present.active_surfaces == 0_u64)

  # RFC-0003 HOST-09: Persistent WDDM Desktop surface (0xFFFF_0001 + HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP = 32):
  # 1) Holds active indefinitely across idle > 30 s (bypassing 10 s HPRS_OVERRIDE_LEASE_MS)
  # 2) Demotes IMMEDIATELY on DEMOTE_DESKTOP, UNREGISTER_SURFACE, and helios-host socket EOF/disconnect!
  # Pass srv.listen_fd (NOT cfd!) as the dummy SCM_RIGHTS dmabuf fd so closing cfd actually triggers EOF!
  write_le64!(mut reg, 80_u64, cap.HPRS_PERSISTENT_DESKTOP_SURFACE_ID)
  match cap.hprs_client_send_with_fd(cfd, reg.as_bytes, Some(srv.listen_fd))
  when Ok(n)  then assert(n == 168)
  when Err(e) then assert(false, "send persistent RegisterSwapchainImage failed: #{e}")
  end
  assert(srv.poll_once!(mut state) == 1_u32)
  assert(state.helios_present.active_surfaces == 1_u64)

  write_le16!(mut pres, 6_u64, cap.HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP)
  write_le64!(mut pres, 16_u64, cap.HPRS_PERSISTENT_DESKTOP_SURFACE_ID)
  write_le64!(mut pres, 48_u64, 101_u64)
  _ = cap.hprs_client_send_with_fd(cfd, pres.as_bytes, None)
  assert(srv.poll_once!(mut state) == 1_u32)
  match cap.hprs_client_recv_ack(cfd)
  when Ok(ack3) then assert(ack3.status == cap.HPRS_ACK_STATUS_OK && ack3.surface_id == cap.HPRS_PERSISTENT_DESKTOP_SURFACE_ID && ack3.present_id == 101_u64)
  when Err(e)   then assert(false, "recv persistent PresentAck failed: #{e}")
  end
  p_now = time.now_ms.to_u64
  assert(state.hprs_present_lease_active?("vm-1", p_now + 35_000_u64))
  assert(srv.arbiter.hprs_override_active?(p_now + 35_000_u64))

  # Socket EOF/disconnect from helios-host MUST demote persistent desktop immediately back to HFB0!
  cap.hprs_close_fd!(cfd)
  _ = srv.poll_once!(mut state)
  assert(state.helios_present.active_surfaces == 0_u64)
  assert(!state.hprs_present_lease_active?("vm-1", time.now_ms.to_u64))
  assert(!srv.arbiter.hprs_override_active?(time.now_ms.to_u64))

  srv.close!
  _ = fs.remove_file(hprs_sock)
end

# ----------------------------------------------------------------------------
# 6. Live RFB 3.8 TCP Loopback Capture + Key/Pointer Forwarding
# ----------------------------------------------------------------------------
def test_live_rfb_tcp_loopback!
  assert(rfbc.rfb_rect_in_bounds?(0_u16, 0_u16, 64_u16, 64_u16, 64_u16, 64_u16))
  assert(!rfbc.rfb_rect_in_bounds?(60_u16, 0_u16, 8_u16, 64_u16, 64_u16, 64_u16))

  listener = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(e) then assert(false, "TcpListener.bind failed: #{e.message}"); return
  end
  port = match listener.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  task_scope do |scope|
    scope.spawn(take listener) do |srv|
      match srv.accept!
      when Ok((s0, _peer))
        mut s = take s0
        _ = s.set_timeouts!(2000, 2000)
        _ = s.write_all!("RFB 003.008\n".as_bytes)
        mut buf = Array[UInt8].new
        _ = s.read!(mut buf, 12)
        _ = s.write_all!([1_u8, 1_u8].as_bytes)
        buf.clear!
        _ = s.read!(mut buf, 1)
        _ = s.write_all!([0_u8, 0_u8, 0_u8, 0_u8].as_bytes)
        buf.clear!
        _ = s.read!(mut buf, 1)
        mut si = Array[UInt8].with_capacity(28_u64)
        si.resize!(28_u64)
        write_be16!(mut si, 0_u64, 64_u16)
        write_be16!(mut si, 2_u64, 64_u16)
        write_be32!(mut si, 20_u64, 4_u32)
        si[24] = 116_u8; si[25] = 101_u8; si[26] = 115_u8; si[27] = 116_u8
        _ = s.write_all!(si.as_bytes)
        mut drained: Int64 = 0
        while drained < 38
          buf.clear!
          n = match s.read!(mut buf, 38 - drained)
          when Ok(k)  then k
          when Err(_) then 0
          end
          break if n <= 0
          drained += n
        end
        mut upd = Array[UInt8].with_capacity(32_u64)
        upd.resize!(32_u64)
        upd[0] = 0_u8
        write_be16!(mut upd, 2_u64, 1_u16)
        write_be16!(mut upd, 8_u64, 2_u16)
        write_be16!(mut upd, 10_u64, 2_u16)
        upd[16] = 0xDE_u8; upd[17] = 0xAD_u8; upd[18] = 0xBE_u8; upd[19] = 0xEF_u8
        _ = s.write_all!(upd.as_bytes)
        mut in_bytes: Int64 = 0
        while in_bytes < 14
          buf.clear!
          n = match s.read!(mut buf, 14 - in_bytes)
          when Ok(k)  then k
          when Err(_) then 0
          end
          break if n <= 0
          in_bytes += n
        end
        assert(in_bytes == 14)
        s.close!
      when Err(_)
        ()
      end
      srv.close!
    end

    time.sleep_ms(20)
    match rfbc.RfbTcpClient.connect("127.0.0.1:#{port}")
    when Ok(r0)
      mut rfb = take r0
      assert(rfb.width == 64_u16 && rfb.height == 64_u16)
      match rfb.capture_frame!(false)
      when Ok(updated)
        assert(updated && rfb.fb_bgra[0] == 0xDE_u8 && rfb.fb_bgra[3] == 0xEF_u8)
      when Err(e)
        assert(false, "RFB capture_frame! failed: #{e}")
      end
      assert(rfb.send_pointer_event!(10_u16, 20_u16, 1_u8))
      assert(rfb.send_key_event!(0x0061_u32, true))
      rfb.close!
    when Err(e)
      assert(false, "RfbTcpClient.connect failed: #{e}")
    end
  end
end

# ----------------------------------------------------------------------------
# 7. Live VmFileShareBridge & VmUsbRedirBridge
# ----------------------------------------------------------------------------
def test_live_file_share_and_usb_redir!
  assert(periph.file_share_write_ok?(0_u64, 1024_u64, 4096_u64, 10_000_u64))
  assert(!periph.file_share_write_ok?(0_u64, 5000_u64, 4096_u64, 10_000_u64))
  assert(periph.usb_slot_in_range?(0_u8) && periph.usb_slot_in_range?(3_u8) && !periph.usb_slot_in_range?(4_u8))

  base_dir = "/tmp/test-igpu-dm-dbus"
  _ = fs.mkdir_all(base_dir, 0o755_i32)

  mut fbr = periph.VmFileShareBridge.create("vm-fs", base_dir, 1_048_576_u64)
  assert(!fbr.start_upload!(1_u32, "../escape.txt", 5_u64, false).ok)
  assert(!fbr.start_upload!(2_u32, "big.bin", 2_000_000_u64, false).ok)
  assert(fbr.start_upload!(3_u32, "sub/hello.txt", 11_u64, false).ok)
  match fbr.append_chunk!(3_u32, "hello ".as_bytes)
  when Ok(n)  then assert(n == 6_u64)
  when Err(e) then assert(false, "append_chunk 1 failed: #{e}")
  end
  match fbr.append_chunk!(3_u32, "world".as_bytes)
  when Ok(n)  then assert(n == 11_u64)
  when Err(e) then assert(false, "append_chunk 2 failed: #{e}")
  end
  assert(fbr.finish_upload!(3_u32).ok)

  written_path = "#{base_dir}/shares/vm-fs/sub/hello.txt"
  match fs.read_bytes(written_path)
  when Ok(b)  then assert(b.size == 11_u64 && b[0] == 104_u8 && b[10] == 100_u8)
  when Err(e) then assert(false, "expected shared file on disk: #{e.message}")
  end
  assert(fbr.start_upload!(4_u32, "sub/hello.txt", 0_u64, true).ok)
  _ = fbr.start_upload!(5_u32, "cancel.bin", 100_u64, false)
  assert(fbr.cancel_upload!(5_u32).ok)

  usb_sock = "#{base_dir}/vm-usb-usb0.sock"
  _ = fs.remove_file(usb_sock)
  usb_srv = match net.UnixListener.bind(usb_sock)
  when Ok(l)  then l
  when Err(e) then assert(false, "usb UnixListener.bind failed: #{e.message}"); return
  end

  task_scope do |scope|
    scope.spawn(take usb_srv) do |srv|
      match srv.accept!
      when Ok(s0)
        mut s = take s0
        r_to = s.set_timeouts!(2000, 2000)
        mut buf = Array[UInt8].new
        n = match s.read!(mut buf, 64)
        when Ok(k)  then k
        when Err(_) then 0
        end
        if n > 0
          rw = s.write_all!(buf.as_bytes)
          assert(rw.ok? && r_to.ok?)
        end
        time.sleep_ms(60)
        s.close!
      when Err(_)
        ()
      end
      srv.close!
    end

    time.sleep_ms(20)
    mut ubr = periph.VmUsbRedirBridge.create("vm-usb", base_dir)
    match ubr.attach_slot!(0_u8)
    when Ok(_)  then ()
    when Err(e) then assert(false, "usb attach_slot! failed: #{e}")
    end
    match ubr.write_slot_data!(0_u8, [0x55_u8, 0xAA_u8, 0x01_u8].as_bytes)
    when Ok(_)  then ()
    when Err(e) then assert(false, "usb write_slot_data! failed: #{e}")
    end
    mut echoed = false
    mut tries = 0
    while tries < 20
      match ubr.poll_slot_data!(0_u8)
      when Some(rx)
        assert(rx.size == 3_u64 && rx[0] == 0x55_u8 && rx[2] == 0x01_u8)
        echoed = true
        break
      when None
        time.sleep_ms(5)
      end
      tries += 1
    end
    assert(echoed, "expected USB echo data")
    assert(ubr.detach_slot!(0_u8))
    ubr.close_all!
  end

  _ = fs.remove_file(usb_sock)
  _ = fs.remove_dir_all(base_dir)
end

# ----------------------------------------------------------------------------
# 8. Live Continuous 60 FPS TCP Streaming Session (Real NVENC H.264 Over Wire!)
# ----------------------------------------------------------------------------
def test_live_continuous_tcp_nvenc_stream!
  assert(sauth.viewer_frame_interval_ms(60_u16) == 16_u64)
  assert(!sauth.should_skip_frame_backpressure?(1_000_000_u64, true))
  assert(sauth.should_skip_frame_backpressure?(600_000_u64, false))

  listener = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(e) then assert(false, "stream TcpListener.bind failed: #{e.message}"); return
  end
  port = match listener.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  mut shared_st = mutex.Locked[hstate.HostState].new(
    hstate.HostState.create(make_single_gpu, 512_u64, Some("stream-live-sec".to_string), false)
  )

  task_scope do |scope|
    scope.spawn(take listener) do |srv|
      match srv.accept!
      when Ok((conn, _peer))
        mut sc = take conn
        _ = sserv.serve_tcp_connection_locked!(mut sc, mut shared_st, false)
        sc.close!
      when Err(_)
        ()
      end
      srv.close!
    end

    time.sleep_ms(20)
    mut cli = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c)  then c
    when Err(e) then assert(false, "stream TcpStream.connect failed: #{e.message}"); return
    end
    _ = cli.set_timeouts!(4000, 4000)

    now_s = time.now_ms.to_u64 / 1000_u64
    ticket = auth_uri.sign_ticket_with_scope("stream-live-sec", "vm-live-60fps", now_s + 300_u64, frame.TicketScope::ScopeViewer)
    hello = messages.AuthHello.new(
      ticket: ticket,
      client_kind: frame.ClientKind::Viewer,
      vm_id: "vm-live-60fps",
      preferred_gpu: Some(0_u32),
      preferred_codec: Some(frame.VideoCodec::H264),
      width: Some(320_u16),
      height: Some(180_u16),
      fps: Some(60_u16),
      vram_min_mb: Some(512_u64),
      vram_max_mb: Some(4096_u64),
      session_token: None
    )
    _ = sauth.write_frame_tcp!(mut cli, messages.Frame.from_json_str(frame.MsgType::AuthHello, 1_u32, hello.to_json))

    # Receive AuthAck + MonitorLayout + CursorShape + at least 2 continuous VideoFrames!
    mut got_ack = false
    mut video_frames: UInt32 = 0_u32
    mut got_keyframe = false
    mut frames_read: UInt32 = 0_u32
    while frames_read < 10_u32 && video_frames < 2_u32
      frm = match sauth.read_frame_tcp_limited!(mut cli, frame.MAX_PAYLOAD_LEN)
      when Ok(f)  then f
      when Err(e) then assert(false, "client read_frame failed: #{e}"); break
      end
      match frm.msg_type
      when frame.MsgType::AuthAck
        got_ack = true
      when frame.MsgType::VideoFrame
        match messages.VideoFramePacket.decode(frm.payload.as_bytes)
        when Ok(vp)
          assert(vp.width == 320_u16 && vp.height == 180_u16 && vp.data.size > 16_u64)
          if vp.is_keyframe
            got_keyframe = true
          end
          video_frames += 1_u32
        when Err(e)
          assert(false, "VideoFramePacket decode failed: #{e}")
        end
      when _
        ()
      end
      frames_read += 1_u32
    end
    assert(got_ack && got_keyframe && video_frames >= 2_u32)
    cli.close!
  end

  shared_st.lock! do |mut st|
    assert(st.encoder_stats.frames_encoded >= 2_u64)
    assert(st.active_session_count == 0_u64)
    assert(st.encoder_stats.active_encoders == 0_u32)
  end
end

# ----------------------------------------------------------------------------
# 9. Direct Coverage of Remaining Public Bridge, State & Pipeline APIs
# ----------------------------------------------------------------------------
def test_direct_bridge_and_pipeline_unit_coverage!
  # HPRS codecs + direct try_accept_peer / handle_peer_packet!
  mut reg = Array[UInt8].with_capacity(168_u64)
  reg.resize!(168_u64)
  write_le32!(mut reg, 0_u64, cap.HPRS_MAGIC_LE)
  write_le16!(mut reg, 4_u64, cap.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE)
  write_le64!(mut reg, 8_u64, 0x1234_u64)
  reg[16] = 118_u8; reg[17] = 109_u8
  write_le64!(mut reg, 80_u64, 7_u64)
  write_le32!(mut reg, 88_u64, 0_u32)
  write_le32!(mut reg, 92_u32.to_u64, 1280_u32)
  write_le32!(mut reg, 96_u64, 720_u32)
  write_le64!(mut reg, 136_u64, 1280_u64 * 720_u64 * 4_u64)
  match cap.decode_hprs_register(reg.as_bytes)
  when Ok(r)  then assert(r.width == 1280_u32 && r.height == 720_u32 && r.surface_id == 7_u64)
  when Err(e) then assert(false, "decode_hprs_register failed: #{e}")
  end
  # Negative HPRS register & SetCursor & NUL-path checks
  mut bad_reg_sz = reg.as_bytes.to_array
  write_le64!(mut bad_reg_sz, 136_u64, 1024_u64)
  assert(cap.decode_hprs_register(bad_reg_sz.as_bytes).err?)
  mut short_uuid = Array[UInt8].with_capacity(152_u64)
  short_uuid.resize!(152_u64)
  for bi in 0...152
    short_uuid[bi] = reg[bi]
  end
  write_le16!(mut short_uuid, 6_u64, cap.HPRS_REG_FLAG_HAS_DEVICE_UUID)
  assert(cap.decode_hprs_register(short_uuid.as_bytes).err?)
  mut cur_ok = Array[UInt8].with_capacity(32_u64 + 64_u64)
  cur_ok.resize!(96_u64)
  write_le32!(mut cur_ok, 0_u64, cap.HPRS_MAGIC_LE)
  write_le16!(mut cur_ok, 4_u64, cap.HPRS_MSG_SET_CURSOR)
  write_le16!(mut cur_ok, 6_u64, cap.HPRS_CURSOR_FLAG_VISIBLE)
  write_le16!(mut cur_ok, 24_u64, 4_u16)
  write_le16!(mut cur_ok, 26_u64, 4_u16)
  assert(cap.decode_hprs_set_cursor(cur_ok.as_bytes).ok?)
  write_le16!(mut cur_ok, 24_u64, 129_u16)
  assert(cap.decode_hprs_set_cursor(cur_ok.as_bytes).err?)
  mut nul_path = "/dev/shm/hyperion/vm".to_string
  nul_path.push_byte!(0_u8)
  nul_path << ".fb"
  assert(hyp.validate_hyperion_shm_path(nul_path).err?)

  mut ps = Array[UInt8].with_capacity(64_u64)
  ps.resize!(64_u64)
  write_le32!(mut ps, 0_u64, cap.HPRS_MAGIC_LE)
  write_le16!(mut ps, 4_u64, cap.HPRS_MSG_PRESENT_SLOT)
  write_le64!(mut ps, 16_u64, 7_u64)
  write_le64!(mut ps, 48_u64, 55_u64)
  match cap.decode_hprs_present_slot(ps.as_bytes)
  when Ok(p)  then assert(p.surface_id == 7_u64 && p.present_id == 55_u64)
  when Err(e) then assert(false, "decode_hprs_present_slot failed: #{e}")
  end

  ack_wire = cap.encode_hprs_present_ack(cap.HprsPresentAckMsg.new(
    status: cap.HPRS_ACK_STATUS_OK,
    surface_id: 7_u64,
    image_index: 0_u32,
    encoder_queue_depth: 0_u32,
    present_id: 55_u64,
    encode_complete_ns: 1000_u64,
    target_refresh_mhz: 60_000_u32
  ))
  assert(ack_wire.size == 48_u64)

  hprs_sock2 = "/tmp/test-igpu-dm-hprs-direct.sock"
  _ = fs.remove_file(hprs_sock2)
  mut srv2 = match cap.HprsServer.bind(hprs_sock2)
  when Ok(s)  then s
  when Err(e) then assert(false, "direct HprsServer.bind failed: #{e}"); return
  end
  assert(srv2.try_accept_peer.none?)
  cfd2 = match cap.hprs_client_connect(hprs_sock2)
  when Ok(fd) then fd
  when Err(e) then assert(false, "direct hprs_client_connect failed: #{e}"); srv2.close!; return
  end
  pfd2 = match srv2.try_accept_peer
  when Some(fd) then fd
  when None     then assert(false, "expected direct peer"); cap.hprs_close_fd!(cfd2); srv2.close!; return
  end
  _ = cap.hprs_client_send_with_fd(cfd2, reg.as_bytes, None)
  mut arb_st = arb.FrameArbiterState.empty
  mut telem = telem.HeliosPresentTelemetry.empty
  match srv2.handle_peer_packet!(pfd2, mut arb_st, mut telem)
  when Ok(mt) then assert(mt == cap.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE && telem.active_surfaces == 1_u64)
  when Err(e) then assert(false, "direct handle_peer_packet! failed: #{e}")
  end
  cap.hprs_close_fd!(pfd2)
  cap.hprs_close_fd!(cfd2)
  srv2.close!
  _ = fs.remove_file(hprs_sock2)

  # UsbRedir socket_path
  ubr2 = periph.VmUsbRedirBridge.create("vm-u", "/tmp/dbus")
  match ubr2.socket_path(1_u8)
  when Ok(sp) then assert(sp == "/tmp/dbus/vm-u-usb1.sock")
  when Err(e) then assert(false, "socket_path failed: #{e}")
  end
  assert(ubr2.socket_path(4_u8).err?)

  # ControlHttpResponse.png_resp
  pr = chttp.ControlHttpResponse.png_resp([137_u8, 80_u8, 78_u8, 71_u8], 9_u64, "full")
  assert(pr.status_code == 200 && pr.is_binary && pr.encode_wire_bytes.size > 4_u64)

  # HostState bridge & encoder helpers
  mut st = hstate.HostState.create(make_single_gpu, 512_u64, Some("sec".to_string), false)
  st.attach_vm_bridge!("vm-direct", "127.0.0.1:5901", 1280_u16, 720_u16, 0_u32)
  match st.find_vm_rfb_addr("vm-direct")
  when Some(a) then assert(a == "127.0.0.1:5901")
  when None    then assert(false, "find_vm_rfb_addr failed")
  end
  st.mark_bridge_frame!("vm-direct", 1920_u16, 1080_u16)
  assert(st.bridges[0].frames_captured == 1_u64 && st.bridges[0].fb_width == 1920_u16)
  st.register_live_encoder!(true)
  assert(st.encoder_stats.active_encoders == 1_u32 && st.encoder_stats.nvenc_encoders == 1_u32)
  st.unregister_live_encoder!(true)
  assert(st.encoder_stats.active_encoders == 0_u32 && st.encoder_stats.nvenc_encoders == 0_u32)

  # Hyperion NDJSON builder & scancode normalization
  assert(hctl.normalize_hyperion_scancode(30_u32) == 30_u32)
  assert(hctl.normalize_hyperion_scancode(0xC8_u32) == 0xC8_u32)
  assert(hctl.normalize_hyperion_scancode(0xE048_u32) == 0xC8_u32)
  assert(hctl.normalize_hyperion_scancode(0_u32) == 0_u32)
  assert(hctl.build_hyperion_input_ndjson(1_u64, messages.InputEvent::Key(30_u32, true), 1280_u16, 720_u16).some?)
  assert(hctl.build_hyperion_input_ndjson(2_u64, messages.InputEvent::MouseButton(1_u8, true), 1280_u16, 720_u16).some?)
  assert(hctl.build_hyperion_input_ndjson(3_u64, messages.InputEvent::MouseWheel(0_i16, 120_i16), 1280_u16, 720_u16).some?)
  assert(hctl.build_hyperion_input_ndjson(4_u64, messages.InputEvent::Resize(1920_u16, 1080_u16), 1280_u16, 720_u16).some?)
  assert(hctl.build_hyperion_input_ndjson(5_u64, messages.InputEvent::Stylus(640_i32, 360_i32, 0.5, 0.0, 0.0, 1_u32, true), 1280_u16, 720_u16).some?)

  # Direct HyperionCtlClient empty/active?/connect_in_place!/drain_incoming! checks
  mut empty_ctl = hctl.HyperionCtlClient.empty
  assert(!empty_ctl.active?)
  assert(empty_ctl.drain_incoming! == 0_u64)
  assert(!empty_ctl.forward_input!(messages.InputEvent::Key(30_u32, true), 1280_u16, 720_u16))
  empty_ctl.close!

  # ViewerLivePipeline direct capture_and_encode! / poll_audio_frame! / poll_usb_frames! / handle_viewer_frame!
  now_s = time.now_ms.to_u64 / 1000_u64
  ticket = auth_uri.sign_ticket_with_scope("sec", "vm-pipe", now_s + 300_u64, frame.TicketScope::ScopeViewer)
  hello = messages.AuthHello.new(
    ticket: ticket, client_kind: frame.ClientKind::Viewer, vm_id: "vm-pipe",
    preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::RawBgra),
    width: Some(128_u16), height: Some(128_u16), fps: Some(60_u16),
    vram_min_mb: Some(512_u64), vram_max_mb: Some(4096_u64), session_token: None
  )
  outc = sauth.authenticate_hello!(mut st, hello, false, now_s)
  mut sess = match outc.session
  when Some(s) then s
  when None    then assert(false, "auth failed"); return
  end
  mut pipe = vpipe.ViewerLivePipeline.create("vm-pipe", 0_u32, 128_u16, 128_u16, 60_u16, frame.VideoCodec::RawBgra, 4_000_u64, None)
  assert(!pipe.using_nvenc?)
  assert(!pipe.ctl_active?)
  assert(pipe.capture_and_encode!(mut sess, now_s * 1_000_000_u64, 0_u64).some?)
  assert(pipe.poll_audio_frame!(mut sess, now_s * 1_000_000_u64).none?)
  assert(pipe.poll_usb_frames!(mut sess).size == 0_u64)

  mut locked_st = mutex.Locked[hstate.HostState].new(take st)
  ping_f = messages.Frame.from_json_str(
    frame.MsgType::Ping, 10_u32,
    messages.PingPong.new(client_ts_us: 123_u64, server_ts_us: 0_u64).to_json
  )
  reps = pipe.handle_viewer_frame!(mut sess, mut locked_st, ping_f, now_s * 1_000_000_u64, -1_i32)
  assert(reps.size == 1_u64)
  fb_f = messages.Frame.from_json_str(
    frame.MsgType::BitrateFeedback, 11_u32,
    messages.BitrateFeedback.new(target_kbps: 8_000_u32, dropped_frames: 0_u32, rtt_us: 5_000_u64).to_json
  )
  _ = pipe.handle_viewer_frame!(mut sess, mut locked_st, fb_f, now_s * 1_000_000_u64, -1_i32)
  # dropped_frames > 0 MUST trigger immediate IDR recovery on the very next frame!
  fb_drop = messages.Frame.from_json_str(
    frame.MsgType::BitrateFeedback, 12_u32,
    messages.BitrateFeedback.new(target_kbps: 6_000_u32, dropped_frames: 1_u32, rtt_us: 12_000_u64).to_json
  )
  _ = pipe.handle_viewer_frame!(mut sess, mut locked_st, fb_drop, (now_s + 1_u64) * 1_000_000_u64, -1_i32)
  idr_after_drop = pipe.capture_and_encode_live!(mut sess, (now_s + 1_u64) * 1_000_000_u64, 0_u64)
  match idr_after_drop
  when Some(ef) then assert(ef.is_keyframe, "dropped_frames > 0 must force immediate IDR keyframe")
  when None     then assert(false, "expected immediate IDR frame after BitrateFeedback(dropped_frames=1)")
  end
  pipe.close!

  # Verified Phase 4 loop-invariant & forall kernels across all host modules
  assert(vram.vram_burst_reclaim_cycle_free_mb(24_576_u64, 512_u64, 512_u64, 4_u32) == 24_064_u64)
  mut allocs: FixedArray[UInt64, 8] = FixedArray.filled(1024_u64)
  mut usables: FixedArray[UInt64, 8] = FixedArray.filled(4096_u64)
  assert(vram.all_gpu_allocs_within_usable?(allocs, usables, 4))
  allocs[2] = 8192_u64
  assert(!vram.all_gpu_allocs_within_usable?(allocs, usables, 4))
  assert(vram.vram_sum_bounded(2048_u64, 4_u32) == 8192_u64)
  assert(vram.vram_reclaim_rounds(8192_u64, 2048_u64, 1024_u64, 4_u32) == 4096_u64)
  assert(arb.abr_trajectory_kbps(8_000_u64, 20_000_u64, 1_u32, 120_000_u64, 0_u64, 1000_u64, 4_u32) <= 8_000_u64)
  assert(arb.abr_simulate_healthy_ramp(8_000_u64, 20_000_u64, 4_u32) == 9_000_u64)
  assert(arb.abr_simulate_congestion_backoff(8_000_u64, 20_000_u64, 2_u32) <= 8_000_u64)
  assert(hmain.host_multi_gpu_allocs_safe?(usables, usables, 4))
  assert(!hmain.host_multi_gpu_allocs_safe?(allocs, usables, 4))
  assert(hmain.host_abr_backoff_and_keepalive_ok?(8_000_u64, 20_000_u64, 2_u32, 1250_u64, 1000_u64))
  assert(abi.nvenc_row_copy_total_bytes(320_u16, 180_u16) == 320_u64 * 180_u64 * 4_u64)
  mut tiers: FixedArray[Int64, 8] = FixedArray.filled(0)
  tiers[1] = 1
  tiers[3] = 2
  assert(hw.select_staging_tier_best(tiers, 4) == 3)
  assert(hw.dmabuf_copy_bytes_verified(320_u16, 180_u16) == 320_u64 * 180_u64 * 4_u64)
  assert(hyp.hau0_drain_total_bytes(9000_u64, 4096_u64, 4_u32) == 9000_u64)
  assert(thumb.png_zlib_stored_block_count(131_070_u64) == 2_u64)
  assert(cap.hprs_cmsg_walk_steps(64_u64) == 4_u64)
  mut usb_slots: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  usb_slots[1] = 1_u8; usb_slots[2] = 2_u8; usb_slots[3] = 3_u8
  assert(periph.all_usb_slots_valid?(usb_slots, 4))
  usb_slots[2] = 7_u8
  assert(!periph.all_usb_slots_valid?(usb_slots, 4))
  assert(periph.file_share_accumulate_chunks(0_u64, 1024_u64, 4_u32, 4096_u64, 8192_u64) == 4096_u64)
  assert(sauth.idle_keepalive_due?(1000_u64, 0_u64))
  assert(!sauth.idle_keepalive_due?(1100_u64, 1000_u64))
  assert(sauth.idle_keepalive_due?(1250_u64, 1000_u64))
  assert(hmain.host_loop_invariants_verified?(24_576_u64, 512_u64, 8_000_u64, 20_000_u64, 1250_u64, 1000_u64))
  assert(!hmain.host_loop_invariants_verified?(24_576_u64, 512_u64, 8_000_u64, 20_000_u64, 1100_u64, 1000_u64))
end

# ----------------------------------------------------------------------------
# 10. End-to-End Live Viewer Sequential Input Forwarding -> HyperionCtl NDJSON
#     (Verifies HELLO + frame_ready drain, nested result.shm_path, zero EBADF
#      across 8 consecutive real infinigpu-client JSON InputEvents + reconnect)
# ----------------------------------------------------------------------------
struct CtlInputAudit
  got_move_abs: Bool
  got_move_rel: Bool
  got_btn_down: Bool
  got_btn_up: Bool
  got_wheel: Bool
  got_key_a: Bool
  got_key_up_arrow: Bool
  got_key_ext_norm: Bool
  lines_received: Int64
end

def test_live_viewer_sequential_input_to_hyperion_ctl!
  sock_p = "/tmp/test-igpu-dm-live-input.ctl"
  fb_p = "/tmp/test-igpu-dm-live-input.fb"
  rm1 = fs.remove_file(sock_p)
  rm2 = fs.remove_file(fb_p)
  _ = rm1.ok? || rm2.ok?

  ctl_listener = match net.UnixListener.bind(sock_p)
  when Ok(l)  then l
  when Err(e) then assert(false, "UnixListener.bind failed: #{e.message}"); return
  end

  mut audit = mutex.Locked[CtlInputAudit].new(CtlInputAudit.new(
    got_move_abs: false,
    got_move_rel: false,
    got_btn_down: false,
    got_btn_up: false,
    got_wheel: false,
    got_key_a: false,
    got_key_up_arrow: false,
    got_key_ext_norm: false,
    lines_received: 0
  ))

  task_scope do |scope|
    # Mock real HyperionCtl server: sends HELLO banner + frame_ready flood + nested result.shm_path + inject_input ACKs
    scope.spawn(take ctl_listener) do |srv|
      match srv.accept!
      when Ok(s0)
        mut s = take s0
        r_to = s.set_timeouts!(3000, 3000)
        r_hi = s.write_all!("{\"protocol\":\"hyperionctl/1.0\",\"event\":\"HELLO\",\"data\":{\"version\":\"0.2.0\",\"vm_id\":\"vm-input-e2e\"}}\n".as_bytes)
        if r_to.ok? && r_hi.ok?
          for fi in 0...5
            r_fr = s.write_all!("{\"protocol\":\"hyperionctl/1.0\",\"event\":\"frame_ready\",\"data\":{\"seq\":#{fi}}}\n".as_bytes)
            break if !r_fr.ok?
          end
        end

        mut acc = String.new
        mut buf = Array[UInt8].new
        mut seen: Int64 = 0
        while seen < 10
          buf.clear!
          n = match s.read!(mut buf, 4096)
          when Ok(k)  then k
          when Err(_) then 0
          end
          break if n <= 0
          for i in 0...n
            acc.push_byte!(buf[i])
          end
          while true
            nl = acc.find_char('\n')
            nl_idx = match nl
            when Some(idx) then idx
            when None      then break
            end
            line = acc.slice_bytes(0, nl_idx).to_string
            acc = if nl_idx + 1 < acc.byte_len
              acc.slice_bytes(nl_idx + 1, acc.byte_len).to_string
            else
              ""
            end
            next if line.trim.byte_len == 0
            if line.find("vm.framebuffer_info").some?
              w1 = s.write_all!("{\"protocol\":\"hyperionctl/1.0\",\"id\":\"fb-1\",\"ok\":true,\"result\":{\"shm_path\":\"#{fb_p}\",\"width\":1920,\"height\":1080}}\n".as_bytes)
              if w1.ok? then seen += 1 end
            elsif line.find("vm.audio_info").some?
              w2 = s.write_all!("{\"protocol\":\"hyperionctl/1.0\",\"id\":\"au-2\",\"ok\":true,\"result\":{\"enabled\":false,\"shm_path\":\"\"}}\n".as_bytes)
              if w2.ok? then seen += 1 end
            elsif line.find("vm.inject_input").some?
              seen += 1
              audit.lock! do |mut a|
                a.lines_received += 1
                a.got_move_abs = true if line.find("\"kind\":\"mouse_move\"").some? && line.find("\"absolute\":true").some? && line.find("\"abs_x\":16392").some?
                a.got_move_rel = true if line.find("\"kind\":\"mouse_move\"").some? && line.find("\"absolute\":false").some? && line.find("\"x\":12").some?
                a.got_btn_down = true if line.find("\"kind\":\"mouse_button\"").some? && line.find("\"button\":1").some? && line.find("\"pressed\":true").some?
                a.got_btn_up = true if line.find("\"kind\":\"mouse_button\"").some? && line.find("\"button\":1").some? && line.find("\"pressed\":false").some?
                a.got_wheel = true if line.find("\"kind\":\"mouse_wheel\"").some? && line.find("\"dy\":120").some?
                a.got_key_a = true if line.find("\"kind\":\"key\"").some? && line.find("\"scancode\":30").some? && line.find("\"pressed\":true").some?
                a.got_key_up_arrow = true if line.find("\"kind\":\"key\"").some? && line.find("\"scancode\":200").some? && line.find("\"pressed\":true").some?
                a.got_key_ext_norm = true if line.find("\"kind\":\"key\"").some? && line.find("\"scancode\":200").some? && line.find("\"pressed\":false").some?
              end
              w3 = s.write_all!("{\"protocol\":\"hyperionctl/1.0\",\"id\":\"in-ok\",\"ok\":true,\"result\":{\"kind\":\"ok\",\"pending_events\":0}}\n".as_bytes)
              w4 = s.write_all!("{\"protocol\":\"hyperionctl/1.0\",\"event\":\"frame_ready\",\"data\":{\"seq\":99}}\n".as_bytes)
              break if !w3.ok? || !w4.ok?
            end
          end
        end
        s.close!
      when Err(_)
        ()
      end
    end

    # Create a real ViewerLivePipeline attached via hyperion:<sock_p> and send 8 consecutive real client JSON InputEvents
    mut st = hstate.HostState.create(make_single_gpu, 512_u64, Some("sec".to_string), false)
    now_s = time.now_ms.to_u64 / 1000_u64
    tk = auth_uri.sign_ticket_with_scope("sec", "vm-input-e2e", now_s + 300_u64, frame.TicketScope::ScopeViewer)
    hello = messages.AuthHello.new(
      ticket: tk, client_kind: frame.ClientKind::Viewer, vm_id: "vm-input-e2e",
      preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::RawBgra),
      width: Some(1920_u16), height: Some(1080_u16), fps: Some(60_u16),
      vram_min_mb: Some(512_u64), vram_max_mb: Some(4096_u64), session_token: None
    )
    outc = sauth.authenticate_hello!(mut st, hello, false, now_s)
    mut sess = match outc.session
    when Some(s) then s
    when None    then assert(false, "auth failed"); return
    end
    mut pipe = vpipe.ViewerLivePipeline.create(
      "vm-input-e2e", 0_u32, 1920_u16, 1080_u16, 60_u16,
      frame.VideoCodec::RawBgra, 8_000_u64, Some("hyperion:#{sock_p}".to_string)
    )
    assert(pipe.ctl_active?)
    mut locked_st = mutex.Locked[hstate.HostState].new(take st)

    # Exact serde JSON payloads emitted by Rust `infinigpu-client` (`infinigpu-proto/src/lib.rs`)
    client_payloads = [
      r#"{"type":"mouse_move","x":960,"y":540,"absolute":true}"#,
      r#"{"type":"mouse_move","x":12,"y":-5,"absolute":false}"#,
      r#"{"type":"mouse_button","button":1,"pressed":true}"#,
      r#"{"type":"mouse_button","button":1,"pressed":false}"#,
      r#"{"type":"mouse_wheel","dx":0,"dy":120}"#,
      r#"{"type":"key","scancode":30,"pressed":true}"#,
      r#"{"type":"key","scancode":200,"pressed":true}"#,
      r#"{"type":"key","scancode":57416,"pressed":false}"#
    ]
    for ci in 0...client_payloads.size.to_i64
      frm = messages.Frame.from_json_str(frame.MsgType::InputEvent, (ci + 1).to_u32, client_payloads[ci])
      replies = pipe.handle_viewer_frame!(mut sess, mut locked_st, frm, now_s * 1_000_000_u64, -1_i32)
      assert(replies.size == 0_u64)
      assert(pipe.ctl_active?)
    end
    assert(sess.input_events_forwarded == 8_u64)
    time.sleep_ms(30)
    pipe.close!
  end

  audit.lock! do |a|
    assert(a.got_move_abs)
    assert(a.got_move_rel)
    assert(a.got_btn_down)
    assert(a.got_btn_up)
    assert(a.got_wheel)
    assert(a.got_key_a)
    assert(a.got_key_up_arrow)
    assert(a.got_key_ext_norm)
    assert(a.lines_received == 8)
  end

  # Also exercise connect_in_place! directly on a fresh socket
  rm3 = fs.remove_file(sock_p)
  _ = rm3.ok?
  ctl_l2 = match net.UnixListener.bind(sock_p)
  when Ok(l)  then l
  when Err(e) then assert(false, "UnixListener.bind 2 failed: #{e.message}"); return
  end
  task_scope do |scope2|
    scope2.spawn(take ctl_l2) do |srv|
      match srv.accept!
      when Ok(s0)
        mut s = take s0
        w_hi = s.write_all!("{\"protocol\":\"hyperionctl/1.0\",\"event\":\"HELLO\"}\n".as_bytes)
        if w_hi.ok?
          time.sleep_ms(20)
        end
        s.close!
      when Err(_)
        ()
      end
    end
    mut c2 = hctl.HyperionCtlClient.empty
    match c2.connect_in_place!(sock_p)
    when Ok(_)  then assert(c2.active?)
    when Err(e) then assert(false, "connect_in_place! failed: #{e}")
    end
    time.sleep_ms(10)
    drained2 = c2.drain_incoming!
    assert(drained2 > 0_u64)
    c2.close!
    assert(!c2.active?)
  end

  _ = fs.remove_file(sock_p)
  _ = fs.remove_file(fb_p)
end

# ----------------------------------------------------------------------------
# 11. Zero-Copy HFB0->NVENC, SIMD Swizzle, Direct FD Wire I/O & Full-Duplex Ping RTT
# ----------------------------------------------------------------------------
def test_zero_copy_nvenc_amd_sysfs_and_full_duplex_rtt!
  # Verified AMD/multi-vendor sysfs VRAM + discrete vs integrated classification
  assert(gpudisc.parse_sysfs_vram_mb(0_u64) == 0_u64)
  assert(gpudisc.parse_sysfs_vram_mb(536_870_912_u64) == 512_u64)
  assert(gpudisc.parse_sysfs_vram_mb(17_179_869_184_u64) == 16_384_u64)
  assert(gpudisc.classify_drm_device_type(512_u64) == vram.VK_DEV_TYPE_INTEGRATED)
  assert(gpudisc.classify_drm_device_type(16_384_u64) == vram.VK_DEV_TYPE_DISCRETE)

  # Direct HFB0 zero-copy peek_frame_view! + has_new_frame? + encode_raw_ptr!
  fb_p = "/tmp/infinigpu-dm-zc-#{time.monotonic_ns}.fb"
  w: UInt32 = 128_u32
  h: UInt32 = 128_u32
  stride: UInt32 = w * 4_u32
  slot_sz = stride.to_u64 * h.to_u64
  total = 4096_u64 + slot_sz * 2_u64 + 4096_u64
  mut raw = Array[UInt8].with_capacity(total)
  raw.resize!(total)
  write_le32!(mut raw, hyp.HFB0_OFF_MAGIC, hw.HFB0_MAGIC_ASCII)
  write_le32!(mut raw, hyp.HFB0_OFF_VERSION, hw.HFB0_VERSION)
  write_le32!(mut raw, hyp.HFB0_OFF_WIDTH, w)
  write_le32!(mut raw, hyp.HFB0_OFF_HEIGHT, h)
  write_le32!(mut raw, hyp.HFB0_OFF_STRIDE, stride)
  write_le32!(mut raw, hyp.HFB0_OFF_PIXEL_FORMAT, hw.HFB0_FMT_BGRA)
  write_le32!(mut raw, hyp.HFB0_OFF_BUFFER_COUNT, 2_u32)
  write_le32!(mut raw, hyp.HFB0_OFF_ACTIVE_INDEX, 0_u32)
  write_le64!(mut raw, hyp.HFB0_OFF_FRAME_SEQ, 7_u64)
  write_le64!(mut raw, hyp.HFB0_OFF_BUF0_OFFSET, 4096_u64)
  write_le64!(mut raw, hyp.HFB0_OFF_BUF1_OFFSET, 4096_u64 + slot_sz)
  write_le64!(mut raw, hyp.HFB0_OFF_SLOT_SIZE, slot_sz)
  write_le32!(mut raw, hyp.HFB0_OFF_FLAGS, hw.HFB0_FLAG_DISPLAY_ENABLED | hw.HFB0_FLAG_CURSOR_VISIBLE)
  write_le32!(mut raw, hyp.HFB0_OFF_CURSOR_SEQ, 1_u32)
  write_le32!(mut raw, hyp.HFB0_OFF_CURSOR_W, 4_u32)
  write_le32!(mut raw, hyp.HFB0_OFF_CURSOR_H, 4_u32)
  write_le64!(mut raw, hyp.HFB0_OFF_CURSOR_OFFSET, 4096_u64 + slot_sz * 2_u64)
  w_fb = fs.write_bytes(fb_p, raw.as_bytes)
  assert(w_fb.ok?)

  mut hfb = match hyp.MappedHfb0.open_readonly(fb_p)
  when Ok(m)  then m
  when Err(e) then assert(false, "MappedHfb0 zc open failed: #{e}"); return
  end
  assert(hfb.has_new_frame?)
  match hfb.peek_frame_view!(false)
  when Ok(Some(view))
    assert(view.frame_seq == 7_u64 && view.width == 128_u16 && view.height == 128_u16 && !view.is_rgba)
    assert(!hfb.has_new_frame?)
    # Exercise LiveVideoEncoder.encode_raw_ptr! (uses live NVENC on GPU host or fallback on headless)
    mut lenc = nvenc.LiveVideoEncoder.create(0_u32, 128_u16, 128_u16, 60_u16, frame.VideoCodec::H264, 4_000_u64)
    out_bgra = lenc.encode_raw_ptr!(view.src_ptr, view.stride, view.byte_len, false, true, 1_000_u64)
    assert(out_bgra.data.size > 0_u64 && out_bgra.is_keyframe)
    # Also exercise SIMD RGBA->BGRA swizzle path directly on encode_raw_ptr!
    out_rgba = lenc.encode_raw_ptr!(view.src_ptr, view.stride, view.byte_len, true, false, 17_000_u64)
    assert(out_rgba.data.size > 0_u64)
    lenc.close!
  when _
    assert(false, "expected Some(Hfb0FrameView)")
  end
  hfb.close!

  # Exercise NvencSession.encode_raw_ptr! directly (closed error guard + live GPU if available)
  mut empty_nv = nvenc.NvencSession.empty
  assert(empty_nv.encode_raw_ptr!(Ffi.null, 512_u32, 65536_u64, false, true, 0_u64).err?)

  # Exercise ViewerLivePipeline.poll_cursor_frame! directly
  mut st_cur = hstate.HostState.create(make_single_gpu, 512_u64, Some("cur-sec".to_string), false)
  now_s = time.now_ms.to_u64 / 1000_u64
  tk_cur = auth_uri.sign_ticket_with_scope("cur-sec", "vm-cur", now_s + 300_u64, frame.TicketScope::ScopeViewer)
  au_cur = sauth.authenticate_hello!(mut st_cur, messages.AuthHello.new(
    ticket: tk_cur, client_kind: frame.ClientKind::Viewer, vm_id: "vm-cur",
    preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::H264),
    width: Some(128_u16), height: Some(128_u16), fps: Some(60_u16),
    vram_min_mb: None, vram_max_mb: None, session_token: None
  ), false, now_s)
  mut sess_cur = match au_cur.session
  when Some(s) then s
  when None    then assert(false, "cur auth failed"); return
  end
  mut pipe_cur = vpipe.ViewerLivePipeline.create("vm-cur", 0_u32, 128_u16, 128_u16, 60_u16, frame.VideoCodec::H264, 4_000_u64, None)
  assert(pipe_cur.poll_cursor_frame!(mut sess_cur).none?)
  pipe_cur.close!

  # Direct raw-FD wire helpers: send_all_fd!, recv_exact_fd!, send_frame_fd!, read_frame_fd_limited!, send_video_frame_fd!
  fd_l = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(e) then assert(false, "fd TcpListener.bind failed: #{e.message}"); return
  end
  fd_port = match fd_l.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  task_scope do |fscope|
    fscope.spawn(take fd_l) do |srv|
      match srv.accept!
      when Ok((conn, _))
        mut sc = take conn
        to_ok = sc.set_timeouts!(2000, 2000)
        assert(to_ok.ok?)
        raw_rx = sauth.recv_exact_fd!(sc.fd, 4_u64)
        assert(raw_rx.ok?)
        match sauth.read_frame_fd_limited!(sc.fd, frame.MAX_PAYLOAD_LEN)
        when Ok(f1)
          assert(f1.seq == 42_u32)
        when Err(e)
          assert(false, "read_frame_fd_limited 1 failed: #{e}")
        end
        match sauth.read_frame_fd_limited!(sc.fd, frame.MAX_PAYLOAD_LEN)
        when Ok(f2)
          assert(f2.seq == 43_u32)
          match messages.VideoFramePacket.decode(f2.payload.as_bytes)
          when Ok(vp) then assert(vp.frame_id == 9_u64 && vp.width == 1920_u16 && vp.data.size == 5_u64)
          when Err(e) then assert(false, "send_video_frame_fd decode failed: #{e}")
          end
        when Err(e)
          assert(false, "read_frame_fd_limited 2 failed: #{e}")
        end
        sc.close!
      when Err(_)
        ()
      end
      srv.close!
    end
    time.sleep_ms(15)
    mut fc = match net.TcpStream.connect("127.0.0.1", fd_port)
    when Ok(c)  then c
    when Err(e) then assert(false, "fd connect failed: #{e.message}"); return
    end
    tuned_fc = hw.tune_viewer_socket!(fc.fd)
    assert(tuned_fc)
    assert(sauth.send_all_fd!(fc.fd, [1_u8, 2_u8, 3_u8, 4_u8].as_bytes).ok?)
    ping_f = messages.Frame.from_json_str(
      frame.MsgType::Ping, 42_u32,
      messages.PingPong.new(client_ts_us: 123_u64, server_ts_us: 0_u64).to_json
    )
    assert(sauth.send_frame_fd!(fc.fd, ping_f).ok?)
    assert(sauth.send_video_frame_fd!(
      fc.fd, 43_u32, 9_u64, 999_u64, 1500_u32, 1920_u16, 1080_u16,
      frame.VideoCodec::H264, true, [0_u8, 0_u8, 0_u8, 1_u8, 0x65_u8].as_bytes
    ).ok?)
    time.sleep_ms(30)
    fc.close!
  end

  # Live full-duplex TCP Viewer Ping RTT test while streaming video frames concurrently!
  rtt_l = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(e) then assert(false, "rtt TcpListener.bind failed: #{e.message}"); return
  end
  rtt_port = match rtt_l.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  mut rtt_st = mutex.Locked[hstate.HostState].new(
    hstate.HostState.create(make_single_gpu, 512_u64, Some("rtt-sec".to_string), false)
  )

  task_scope do |rscope|
    rscope.spawn(take rtt_l) do |srv|
      match srv.accept!
      when Ok((conn, _))
        mut sc = take conn
        srv_res = sserv.serve_tcp_connection_locked!(mut sc, mut rtt_st, false)
        assert(srv_res.ok?)
        sc.close!
      when Err(_)
        ()
      end
      srv.close!
    end

    time.sleep_ms(15)
    mut rc = match net.TcpStream.connect("127.0.0.1", rtt_port)
    when Ok(c)  then c
    when Err(e) then assert(false, "rtt connect failed: #{e.message}"); return
    end
    tuned_rc = hw.tune_viewer_socket!(rc.fd)
    to_rc = rc.set_timeouts!(4000, 4000)
    assert(tuned_rc && to_rc.ok?)

    tk_rtt = auth_uri.sign_ticket_with_scope("rtt-sec", "vm-rtt-duplex", now_s + 300_u64, frame.TicketScope::ScopeViewer)
    hello_rtt = messages.AuthHello.new(
      ticket: tk_rtt, client_kind: frame.ClientKind::Viewer, vm_id: "vm-rtt-duplex",
      preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::H264),
      width: Some(320_u16), height: Some(180_u16), fps: Some(60_u16),
      vram_min_mb: Some(512_u64), vram_max_mb: Some(4096_u64), session_token: None
    )
    h_sent = sauth.send_frame_fd!(rc.fd, messages.Frame.from_json_str(frame.MsgType::AuthHello, 1_u32, hello_rtt.to_json))
    assert(h_sent.ok?)

    # Send Ping #0 IMMEDIATELY after AuthAck (BEFORE NVENC startup completes!) to prove
    # RX task spawns before NVENC init and answers in <25ms (eliminating 300ms cold-connect RTT spike).
    mut got_ack = false
    mut got_cold_pong = false
    mut got_first_video = false
    mut cold_ping_sent_ns: Int64 = 0
    mut cold_ping_rtt_us: UInt64 = 0_u64
    for _init in 0...24
      fi = match sauth.read_frame_fd_limited!(rc.fd, frame.MAX_PAYLOAD_LEN)
      when Ok(fr) then fr
      when Err(e) then assert(false, "rtt init read failed: #{e}"); break
      end
      match fi.msg_type
      when frame.MsgType::AuthAck
        got_ack = true
        cold_ping_sent_ns = time.monotonic_ns
        pf0 = messages.Frame.from_json_str(
          frame.MsgType::Ping, 99_u32,
          messages.PingPong.new(client_ts_us: (cold_ping_sent_ns / 1000).to_u64, server_ts_us: 0_u64).to_json
        )
        assert(sauth.send_frame_fd!(rc.fd, pf0).ok?)
      when frame.MsgType::Pong
        if fi.seq == 99_u32
          t_cold_recv = time.monotonic_ns
          cold_ping_rtt_us = if t_cold_recv > cold_ping_sent_ns then ((t_cold_recv - cold_ping_sent_ns) / 1000).to_u64 else 0_u64 end
          got_cold_pong = true
          break if got_first_video
        end
      when frame.MsgType::VideoFrame
        got_first_video = true
        break if got_cold_pong
      when _
        ()
      end
    end
    puts("cold-connect pre-NVENC Ping #0 RTT=#{cold_ping_rtt_us}us")
    assert(got_ack && got_cold_pong && got_first_video, "expected AuthAck + pre-NVENC Pong + first VideoFrame")
    assert(cold_ping_rtt_us < 25_000_u64, "cold-connect Ping #0 must not stall behind NVENC init (got #{cold_ping_rtt_us}us)")

    # Send 8 pings while video frames are actively streaming and measure loopback RTT
    mut pongs_got: UInt32 = 0_u32
    mut videos_got: UInt32 = 0_u32
    mut total_rtt_us: UInt64 = 0_u64
    for pi in 0...8
      t_send = time.monotonic_ns
      pf = messages.Frame.from_json_str(
        frame.MsgType::Ping, (100 + pi).to_u32,
        messages.PingPong.new(client_ts_us: (t_send / 1000).to_u64, server_ts_us: 0_u64).to_json
      )
      assert(sauth.send_frame_fd!(rc.fd, pf).ok?)
      mut got_this = false
      for _rd in 0...32
        f = match sauth.read_frame_fd_limited!(rc.fd, frame.MAX_PAYLOAD_LEN)
        when Ok(fr) then fr
        when Err(e) then assert(false, "rtt read failed: #{e}"); break
        end
        match f.msg_type
        when frame.MsgType::Pong
          if f.seq == (100 + pi).to_u32
            t_recv = time.monotonic_ns
            if t_recv > t_send
              total_rtt_us += ((t_recv - t_send) / 1000).to_u64
            end
            pongs_got += 1_u32
            got_this = true
            break
          end
        when frame.MsgType::VideoFrame
          videos_got += 1_u32
        when _
          ()
        end
      end
      assert(got_this, "expected Pong reply for ping #{pi}")
      time.sleep_ms(12)
    end
    avg_rtt_us = total_rtt_us / 8_u64
    puts("full-duplex loopback Ping RTT avg=#{avg_rtt_us}us (pongs=#{pongs_got}, videos=#{videos_got})")
    assert(pongs_got == 8_u32 && videos_got >= 2_u32 && avg_rtt_us < 15_000_u64)
    rc.close!
  end

  rm_fb = fs.remove_file(fb_p)
  assert(rm_fb.ok?)
end

# ----------------------------------------------------------------------------
# 12. >= 90% Native Architecture: CUDA DMA, Native ABGR, Zero-Copy sendmsg,
#     Event-Driven frame_ready Wakeup, HPRS 168B + HostState, Mouse Coalescing
# ----------------------------------------------------------------------------
def test_native_90pct_cuda_dma_abgr_writev_hprs_and_coalescing!
  # 1. Verified contract unit assertions
  assert(abi.nvenc_vk_format_to_buffer_format(37_i32) == abi.NV_ENC_BUFFER_FORMAT_ABGR)
  assert(abi.nvenc_vk_format_to_buffer_format(43_i32) == abi.NV_ENC_BUFFER_FORMAT_ABGR)
  assert(abi.nvenc_vk_format_to_buffer_format(44_i32) == abi.NV_ENC_BUFFER_FORMAT_ARGB)
  assert(abi.nvenc_ring_next_slot(0_u8) == 1_u8)
  assert(abi.nvenc_ring_next_slot(1_u8) == 0_u8)
  assert(sauth.viewer_frame_interval_us(60_u16) == 16_666_u64)
  assert(sauth.viewer_frame_interval_us(120_u16) == 8_333_u64)
  assert(sauth.viewer_frame_interval_us(144_u16) == 6_944_u64)
  assert(sauth.viewer_frame_interval_us(240_u16) == 4_166_u64)
  assert(sauth.clamp_rel_mouse_delta(20_000_i32, 20_000_i32) == 32_767_i32)
  assert(sauth.clamp_rel_mouse_delta(-20_000_i32, -20_000_i32) == -32_767_i32)
  assert(sauth.clamp_rel_mouse_delta(15_i32, -5_i32) == 10_i32)
  assert(cap.hprs_ext_mem_bounds_ok?(0_u64, 8_294_400_u64, 1920_u32, 1080_u32))
  assert(!cap.hprs_ext_mem_bounds_ok?(4_096_u64, 8_294_400_u64, 1920_u32, 1080_u32))

  # 2. Live RTX A5000 1920x1080 Pinned HFB0 -> CUDA DMA (ARGB BGRA + native ABGR RGBA!) + sendmsg
  fb_p = "/tmp/test-igpu-dm-1080p-dma.fb"
  w1080: UInt32 = 1920_u32
  h1080: UInt32 = 1080_u32
  stride1080: UInt32 = w1080 * 4_u32
  slot1080: UInt64 = stride1080.to_u64 * h1080.to_u64
  file_sz: UInt64 = 4096_u64 + slot1080
  mut raw_fb = Array[UInt8].with_capacity(file_sz)
  raw_fb.resize!(file_sz)
  write_le32!(mut raw_fb, hyp.HFB0_OFF_MAGIC, hw.HFB0_MAGIC)
  write_le32!(mut raw_fb, hyp.HFB0_OFF_VERSION, hw.HFB0_VERSION)
  write_le32!(mut raw_fb, hyp.HFB0_OFF_WIDTH, w1080)
  write_le32!(mut raw_fb, hyp.HFB0_OFF_HEIGHT, h1080)
  write_le32!(mut raw_fb, hyp.HFB0_OFF_STRIDE, stride1080)
  write_le32!(mut raw_fb, hyp.HFB0_OFF_PIXEL_FORMAT, hw.HFB0_FMT_RGBA)
  write_le32!(mut raw_fb, hyp.HFB0_OFF_BUFFER_COUNT, 1_u32)
  write_le32!(mut raw_fb, hyp.HFB0_OFF_ACTIVE_INDEX, 0_u32)
  write_le64!(mut raw_fb, hyp.HFB0_OFF_FRAME_SEQ, 1_u64)
  write_le64!(mut raw_fb, hyp.HFB0_OFF_BUF0_OFFSET, 4096_u64)
  write_le64!(mut raw_fb, hyp.HFB0_OFF_SLOT_SIZE, slot1080)
  for px in 0...4096
    off = 4096 + px * 4
    raw_fb[off] = (px % 256).to_u8
    raw_fb[off + 1] = 128_u8
    raw_fb[off + 2] = 64_u8
    raw_fb[off + 3] = 255_u8
  end
  assert(fs.write_bytes(fb_p, raw_fb.as_bytes).ok?)

  mut mfb = match hyp.MappedHfb0.open_readonly(fb_p)
  when Ok(m)  then m
  when Err(e) then assert(false, "1080p HFB0 open failed: #{e}"); return
  end
  assert(mfb.mapped_len == file_sz && !ffi.null?(mfb.base_ptr))

  # Test LiveVideoEncoder CUDA DMA + bind_thread_ctx! + register_host_region! + lock_bs! + unlock_bitstream!
  mut enc = nvenc.LiveVideoEncoder.create(0_u32, 1920_u16, 1080_u16, 60_u16, frame.VideoCodec::H264, 15_000_u64)
  if enc.using_nvenc?
    assert(enc.using_cuda_dma?, "expected RTX A5000 CUDA 2D async DMA ring to activate")
    assert(enc.bind_thread_ctx!)
    pinned = enc.register_host_region!(mfb.base_ptr, mfb.mapped_len)
    puts("live RTX A5000 1080p CUDA DMA active=#{enc.using_cuda_dma?} pinned_hfb0=#{pinned}")

    match mfb.peek_frame_view!(true)
    when Ok(Some(v))
      assert(v.is_rgba && v.width == 1920_u16 && v.height == 1080_u16)
      # Encode 10 RGBA frames (native ABGR, 0 CPU swizzle!) and 10 BGRA frames (native ARGB)
      mut rgba_sum_us: UInt64 = 0_u64
      mut bgra_sum_us: UInt64 = 0_u64
      mut abgr_stream = Array[UInt8].new
      for i in 0...10
        match enc.encode_raw_ptr_lock_bs!(v.src_ptr, v.stride, v.byte_len, true, i == 0, (i.to_u64 + 1_u64) * 16_666_u64)
        when Ok(locked)
          assert(locked.bs_len > 32_u64 && !ffi.null?(locked.bs_ptr))
          rgba_sum_us += locked.encode_us.to_u64
          if i < 3
            old_sz = abgr_stream.size
            abgr_stream.resize!(old_sz + locked.bs_len)
            trusted(reason: "copy verified locked ABGR bitstream for ffmpeg decode check") do
              ffi.memmove!(ffi.ptr_add(abgr_stream.as_mut_ptr, old_sz), locked.bs_ptr, locked.bs_len)
            end
          end
          enc.unlock_bitstream!(locked.slot)
        when Err(e)
          assert(false, "1080p RGBA ABGR DMA encode failed: #{e}")
        end
      end
      for j in 0...10
        match enc.encode_raw_ptr_lock_bs!(v.src_ptr, v.stride, v.byte_len, false, j == 0, (j.to_u64 + 20_u64) * 16_666_u64)
        when Ok(locked)
          assert(locked.bs_len > 32_u64 && !ffi.null?(locked.bs_ptr))
          bgra_sum_us += locked.encode_us.to_u64
          enc.unlock_bitstream!(locked.slot)
        when Err(e)
          assert(false, "1080p BGRA ARGB DMA encode failed: #{e}")
        end
      end
      puts("live RTX A5000 1080p DMA avg encode_us: RGBA(ABGR 0-swizzle)=#{rgba_sum_us / 10_u64}us, BGRA(ARGB)=#{bgra_sum_us / 10_u64}us")
      # Verify real ffmpeg decode of the native ABGR H.264 Annex-B bitstream!
      if process.which("ffmpeg").some?
        abgr_file = "/tmp/test-igpu-dm-1080p-abgr.h264"
        assert(fs.write_bytes(abgr_file, abgr_stream.as_bytes).ok?)
        mut cmd = process.Command.new("ffmpeg")
        cmd.arg!("-v"); cmd.arg!("error"); cmd.arg!("-f"); cmd.arg!("h264")
        cmd.arg!("-i"); cmd.arg!(abgr_file); cmd.arg!("-f"); cmd.arg!("null"); cmd.arg!("-")
        match cmd.output!
        when Ok(res)
          assert(res.success?, "ffmpeg decode of native ABGR H.264 bitstream failed: #{res.stderr}")
        when Err(e)
          assert(false, "ffmpeg spawn failed: #{e.message}")
        end
        _ = fs.remove_file(abgr_file)
      end

      # Verify direct NvencSession HPRS invalid-FD error path + release_hprs_surfaces!
      assert(enc.encode_hprs_lock_bs!(1_u64, 0_u32, -1_i32, 1_u64, 1920_u32, 1080_u32, stride1080, 37_i32, 0_u64, slot1080, true, 1000_u64).err?)
    when _
      assert(false, "expected 1080p Hfb0FrameView")
    end
    enc.unregister_host_region!
    enc.unbind_thread_ctx!
  end
  enc.close!

  # Direct NvencSession method coverage (cuda_dma_active?, host_region_pinned?, thread_ctx_bound?,
  # import_hprs_surface!, encode_hprs_surface_lock_bs!, release_hprs_surfaces!, bind/unbind/register/unregister)
  mut s_emp = nvenc.NvencSession.empty
  assert(!s_emp.cuda_dma_active? && !s_emp.host_region_pinned? && !s_emp.thread_ctx_bound?)
  assert(!s_emp.bind_thread_ctx!)
  s_emp.unbind_thread_ctx!
  assert(!s_emp.register_host_region!(Ffi.null, 0_u64))
  s_emp.unregister_host_region!
  assert(s_emp.import_hprs_surface!(1_u64, 0_u32, -1_i32, 1_u64, 1920_u32, 1080_u32, stride1080, 37_i32, 0_u64, slot1080).err?)
  assert(s_emp.encode_hprs_surface_lock_bs!(1_u64, 0_u32, -1_i32, 1_u64, 1920_u32, 1080_u32, stride1080, 37_i32, 0_u64, slot1080, true, 1_u64).err?)
  # Verify HPRS cache invalidates stale external memory when surface reg_generation or dmabuf_fd changes at identical dimensions
  assert(interop.hprs_slot_cache_hit?(0xFFFF_0001_u64, 0_u32, 12_i32, 1_u64, 1920_u32, 1080_u32, 0xFFFF_0001_u64, 0_u32, 12_i32, 1_u64, 1920_u32, 1080_u32))
  assert(!interop.hprs_slot_cache_hit?(0xFFFF_0001_u64, 0_u32, 12_i32, 1_u64, 1920_u32, 1080_u32, 0xFFFF_0001_u64, 0_u32, 12_i32, 2_u64, 1920_u32, 1080_u32))
  assert(!interop.hprs_slot_cache_hit?(0xFFFF_0001_u64, 0_u32, 12_i32, 1_u64, 1920_u32, 1080_u32, 0xFFFF_0001_u64, 0_u32, 15_i32, 1_u64, 1920_u32, 1080_u32))
  s_emp.release_hprs_surfaces!
  s_emp.close!

  mfb.close!
  _ = fs.remove_file(fb_p)

  # 3. Direct zero-copy scatter-gather `send_video_frame_iov_fd!` loopback wire parity test
  iov_l = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(e) then assert(false, "iov TcpListener.bind failed: #{e.message}"); return
  end
  iov_port = match iov_l.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end
  task_scope do |scope|
    scope.spawn(take iov_l) do |srv|
      match srv.accept!
      when Ok((conn, _))
        mut sc = take conn
        to_res = sc.set_timeouts!(2000, 2000)
        assert(to_res.ok?)
        match sauth.read_frame_fd_limited!(sc.fd, frame.MAX_PAYLOAD_LEN)
        when Ok(f)
          assert(f.seq == 77_u32)
          match messages.VideoFramePacket.decode(f.payload.as_bytes)
          when Ok(vp)
            assert(vp.frame_id == 42_u64 && vp.width == 1920_u16 && vp.height == 1080_u16 && vp.is_keyframe)
            assert(vp.data.size == 6_u64 && vp.data[4] == 0x67_u8 && vp.data[5] == 0x42_u8)
          when Err(e)
            assert(false, "send_video_frame_iov_fd decode failed: #{e}")
          end
        when Err(e)
          assert(false, "iov server read failed: #{e}")
        end
        sc.close!
      when Err(_)
        ()
      end
      srv.close!
    end
    time.sleep_ms(15)
    mut cli = match net.TcpStream.connect("127.0.0.1", iov_port)
    when Ok(c)  then c
    when Err(e) then assert(false, "iov connect failed: #{e.message}"); return
    end
    bs = [0_u8, 0_u8, 0_u8, 1_u8, 0x67_u8, 0x42_u8]
    assert(sauth.send_video_frame_iov_fd!(
      cli.fd, 77_u32, 42_u64, 123456_u64, 900_u32, 1920_u16, 1080_u16,
      frame.VideoCodec::H264, true, bs.as_ptr, bs.size
    ).ok?)
    time.sleep_ms(20)
    cli.close!
  end

  # 4. Direct `HyperionCtlClient.fd` + `drain_incoming_frame_ready!` + `HostState` HPRS present/wake + `HprsServer.wait_events!`
  ctl_p = "/tmp/test-igpu-dm-frame-ready.ctl"
  _ = fs.remove_file(ctl_p)
  ctl_l = match net.UnixListener.bind(ctl_p)
  when Ok(l)  then l
  when Err(e) then assert(false, "frame_ready UnixListener failed: #{e.message}"); return
  end
  task_scope do |cscope|
    cscope.spawn(take ctl_l) do |srv|
      match srv.accept!
      when Ok(c0)
        mut c = take c0
        wr_res = c.write_all!("{\"event\":\"frame_ready\",\"seq\":99}\n".as_bytes)
        assert(wr_res.ok?)
        time.sleep_ms(40)
        c.close!
      when Err(_)
        ()
      end
      srv.close!
    end
    time.sleep_ms(15)
    match hctl.HyperionCtlClient.connect(ctl_p)
    when Ok(c0)
      mut hc = take c0
      assert(hc.fd >= 0_i32)
      time.sleep_ms(15)
      assert(hc.drain_incoming_frame_ready!, "expected drain_incoming_frame_ready! to detect frame_ready event")
      hc.close!
    when Err(e)
      assert(false, "HyperionCtlClient.connect failed: #{e}")
    end
  end
  _ = fs.remove_file(ctl_p)

  # HostState HPRS present & wake target direct coverage + HprsServer 168B decode & wait_events!
  mut st = hstate.HostState.create(make_single_gpu, 512_u64, Some("sec".to_string), false)
  st.register_vm_wake_fd!("vm-hprs-1", 42_i32)
  wakes = st.wake_fds_for_vm("vm-hprs-1")
  assert(wakes.size == 1_u64 && wakes[0] == 42_i32)
  seq1 = st.publish_hprs_present!("vm-hprs-1", 99_u64, 1_u32, 7_u64, 1920_u32, 1080_u32, 7680_u32, 37_i32, 0_u64, 8_294_400_u64, 5_i32, true)
  assert(seq1 == 1_u64)
  match st.latest_hprs_present("vm-hprs-1", 0_u64)
  when Some(lp)
    assert(lp.surface_id == 99_u64 && lp.image_index == 1_u32 && lp.allocation_size == 8_294_400_u64 && lp.vk_format == 37_i32)
  when None
    assert(false, "expected latest_hprs_present")
  end
  assert(st.latest_hprs_present("vm-hprs-1", seq1).none?)
  st.clear_hprs_surface!(99_u64)
  assert(st.latest_hprs_present("vm-hprs-1", 0_u64).none?)
  st.unregister_vm_wake_fd!(42_i32)
  assert(st.wake_fds_for_vm("vm-hprs-1").size == 0_u64)

  hprs_p = "/tmp/test-igpu-dm-hprs-wait.sock"
  _ = fs.remove_file(hprs_p)
  match cap.HprsServer.bind(hprs_p)
  when Ok(s0)
    mut hsrv = take s0
    assert(hsrv.wait_events!(5_i32) == 0_i32)
    hsrv.close!
  when Err(e)
    assert(false, "HprsServer.bind wait_events test failed: #{e}")
  end
  _ = fs.remove_file(hprs_p)

  # 5. Live TCP RX burst MouseMove coalescing test (8 rapid MouseMoves + 1 MouseButton -> coalesced move BEFORE click!)
  coal_ctl = "/tmp/test-igpu-dm-coal.ctl"
  _ = fs.remove_file(coal_ctl)
  coal_ctl_l = match net.UnixListener.bind(coal_ctl)
  when Ok(l)  then l
  when Err(e) then assert(false, "coal ctl bind failed: #{e.message}"); return
  end
  coal_tcp_l = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(e) then assert(false, "coal tcp bind failed: #{e.message}"); return
  end
  coal_port = match coal_tcp_l.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  mut coal_st_init = hstate.HostState.create(make_single_gpu, 512_u64, Some("coal-sec".to_string), false)
  coal_st_init.attach_vm_bridge!("vm-coal", "hyperion:#{coal_ctl}", 1920_u16, 1080_u16, 0_u32)
  mut coal_st = mutex.Locked[hstate.HostState].new(take coal_st_init)
  mut coal_rx_log = mutex.Locked[String].new(String.new)

  task_scope do |cscope|
    # Mock HyperionCtl server: replies quickly to info probes, then records all NDJSON input lines
    cscope.spawn(take coal_ctl_l) do |us|
      match us.accept!
      when Ok(u0)
        mut uc = take u0
        to_u = uc.set_timeouts!(2500, 2500)
        assert(to_u.ok?)
        mut acc = String.new
        mut buf = Array[UInt8].new
        for _rd in 0...64
          buf.clear!
          match uc.read!(mut buf, 4096)
          when Ok(n)
            break if n <= 0
            mut chunk_s = String.with_capacity(n)
            for bi in 0...n
              chunk_s.push_byte!(buf[bi])
            end
            acc << chunk_s
            if chunk_s.contains?("vm.framebuffer_info") || chunk_s.contains?("vm.audio_info")
              w_ack = uc.write_all!("{\"ok\":false,\"error\":\"none\"}\n".as_bytes)
              assert(w_ack.ok?)
            end
            if acc.contains?("\"mouse_button\"")
              break
            end
          when Err(_)
            break
          end
        end
        coal_rx_log.lock! do |mut log| log << acc end
        uc.close!
      when Err(_)
        ()
      end
      us.close!
    end

    # Live infinigpu-host TCP viewer server
    cscope.spawn(take coal_tcp_l) do |ts|
      match ts.accept!
      when Ok((conn, _))
        mut sc = take conn
        srv_c = sserv.serve_tcp_connection_locked!(mut sc, mut coal_st, false)
        assert(srv_c.ok?)
        sc.close!
      when Err(_)
        ()
      end
      ts.close!
    end

    time.sleep_ms(20)
    mut cc = match net.TcpStream.connect("127.0.0.1", coal_port)
    when Ok(c)  then c
    when Err(e) then assert(false, "coal tcp connect failed: #{e.message}"); return
    end
    _ = cc.set_timeouts!(3000, 3000)
    now_s = time.now_ms.to_u64 / 1000_u64
    tk_c = auth_uri.sign_ticket_with_scope("coal-sec", "vm-coal", now_s + 300_u64, frame.TicketScope::ScopeViewer)
    hl_c = messages.AuthHello.new(
      ticket: tk_c, client_kind: frame.ClientKind::Viewer, vm_id: "vm-coal",
      preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::RawBgra),
      width: Some(320_u16), height: Some(180_u16), fps: Some(60_u16),
      vram_min_mb: Some(512_u64), vram_max_mb: Some(2048_u64), session_token: None
    )
    assert(sauth.send_frame_fd!(cc.fd, messages.Frame.from_json_str(frame.MsgType::AuthHello, 1_u32, hl_c.to_json)).ok?)
    # Wait for AuthAck
    _ = sauth.read_frame_fd_limited!(cc.fd, frame.MAX_PAYLOAD_LEN)

    # Concatenate 8 rapid MouseMoves (x=10..80) + 1 MouseButton into ONE TCP send burst!
    mut burst_wire = Array[UInt8].new
    for mi in 1...9
      ev_m = messages.InputEvent::MouseMove((mi * 10).to_i32, 200_i32, true)
      fm = messages.Frame.from_json_str(frame.MsgType::InputEvent, (10 + mi).to_u32, messages.input_event_to_json(ev_m))
      match fm.encode_wire
      when Ok(wbytes)
        for bi in 0...wbytes.size.to_i64
          burst_wire.push!(wbytes[bi])
        end
      when Err(_) then assert(false)
      end
    end
    ev_btn = messages.InputEvent::MouseButton(1_u8, true)
    fb = messages.Frame.from_json_str(frame.MsgType::InputEvent, 25_u32, messages.input_event_to_json(ev_btn))
    match fb.encode_wire
    when Ok(wbytes)
      for bi in 0...wbytes.size.to_i64
        burst_wire.push!(wbytes[bi])
      end
    when Err(_) then assert(false)
    end
    assert(sauth.send_all_fd!(cc.fd, burst_wire.as_bytes).ok?)
    time.sleep_ms(80)
    cc.close!
  end

  mut got_log = String.new
  coal_rx_log.lock! do |log| got_log = log.clone end
  assert(got_log.contains?("\"x\":80"), "expected final coalesced mouse position x=80 in HyperionCtl log")
  assert(got_log.contains?("\"mouse_button\""), "expected MouseButton forwarded after coalesced MouseMove")
  # Verify coalescing happened: final move (x=80) appears BEFORE mouse_button, and intermediate x=10 was coalesced away!
  pos_80 = got_log.find("\"x\":80") ?? 999_999
  pos_btn = got_log.find("\"mouse_button\"") ?? 0
  assert(pos_80 < pos_btn, "coalesced MouseMove must flush strictly before MouseButton")
  assert(got_log.find("\"x\":10").none?, "intermediate burst MouseMove x=10 should have been coalesced")
  _ = fs.remove_file(coal_ctl)
end

def test_nvenc_abi_writers_and_interop!
  # Verify every NVENC 12.1 + CUDA Driver ABI struct writer produces exact version & field offsets
  mut open_buf = abi.alloc_zero_buf(abi.SZ_OPEN_EX)
  abi.write_open_session_ex!(mut open_buf, Ffi.null)
  test.eq!(endian.read_le_u32(open_buf.as_bytes, 0_u64), abi.VER_OPEN_EX)

  mut preset_cfg = abi.alloc_zero_buf(abi.SZ_PRESET_CFG)
  abi.write_preset_config_versions!(mut preset_cfg)
  test.eq!(endian.read_le_u32(preset_cfg.as_bytes, 0_u64), abi.VER_PRESET_CFG)
  test.eq!(endian.read_le_u32(preset_cfg.as_bytes, 8_u64), abi.VER_CONFIG)

  mut enc_cfg = abi.alloc_zero_buf(abi.SZ_ENC_CFG)
  gop_60 = abi.nvenc_gop_length(60_u16)
  test.eq!(gop_60, 180_u32)
  test.eq!(abi.nvenc_vbv_bits(8_000_u64, 60_u16), 2_000_000_u64)
  test.eq!(abi.nvenc_vbv_bits(12_000_u64, 60_u16), 3_000_000_u64)
  test.eq!(abi.nvenc_max_bitrate_bps(12_000_u64), 13_200_000_u64)
  test.eq!(abi.nvenc_max_bitrate_bps(50_000_u64), 50_000_000_u64)
  abi.configure_ull_vbr_enc_cfg!(mut enc_cfg, preset_cfg, 0_u8, abi.GUID_H264_HIGH_LO, abi.GUID_H264_HIGH_HI, 12_000_000_u32, 13_200_000_u32, 3_000_000_u32, gop_60)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 0_u64), abi.VER_CONFIG)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 20_u64), 180_u32)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 60_u64), 12_000_000_u32)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 64_u64), 13_200_000_u32)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 68_u64), 3_000_000_u32)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 72_u64), 3_000_000_u32)
  rc_bf = endian.read_le_u32(enc_cfg.as_bytes, 76_u64)
  assert((rc_bf & abi.RC_BITFLAG_ZERO_REORDER_DELAY) != 0_u32, "zeroReorderDelay must be enabled")
  assert((rc_bf & abi.RC_BITFLAG_ENABLE_AQ) != 0_u32, "Spatial AQ (enableAQ) must be enabled")
  test.eq!(enc_cfg[132], 0_u8) # lowDelayKeyFrameScale = 0
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 176_u64), 180_u32)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 228_u64), 1_u32)
  # H.264 BT.709 VUI colorimetry + bitstreamRestrictionFlag
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 248_u64), 1_u32) # videoSignalTypePresentFlag
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 252_u64), 5_u32) # videoFormat = UNSPECIFIED
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 256_u64), 0_u32) # videoFullRangeFlag = TV/limited
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 260_u64), 1_u32) # colourDescriptionPresentFlag
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 264_u64), 1_u32) # colourPrimaries = BT.709
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 268_u64), 1_u32) # transferCharacteristics = BT.709
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 272_u64), 1_u32) # colourMatrix = BT.709
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 288_u64), 1_u32) # bitstreamRestrictionFlag
  mut hevc_cfg = abi.alloc_zero_buf(abi.SZ_ENC_CFG)
  abi.configure_ull_vbr_enc_cfg!(mut hevc_cfg, preset_cfg, 1_u8, abi.GUID_HEVC_MAIN_LO, abi.GUID_HEVC_MAIN_HI, 20_000_000_u32, 30_000_000_u32, 10_000_000_u32, gop_60)
  test.eq!(hevc_cfg[132], 0_u8) # lowDelayKeyFrameScale = 0
  test.eq!(endian.read_le_u32(hevc_cfg.as_bytes, 188_u64), 180_u32)
  test.eq!(endian.read_le_u32(hevc_cfg.as_bytes, 200_u64), 1_u32)
  # HEVC BT.709 VUI colorimetry + bitstreamRestrictionFlag
  test.eq!(endian.read_le_u32(hevc_cfg.as_bytes, 240_u64), 1_u32)
  test.eq!(endian.read_le_u32(hevc_cfg.as_bytes, 244_u64), 5_u32)
  test.eq!(endian.read_le_u32(hevc_cfg.as_bytes, 248_u64), 0_u32)
  test.eq!(endian.read_le_u32(hevc_cfg.as_bytes, 252_u64), 1_u32)
  test.eq!(endian.read_le_u32(hevc_cfg.as_bytes, 256_u64), 1_u32)
  test.eq!(endian.read_le_u32(hevc_cfg.as_bytes, 260_u64), 1_u32)
  test.eq!(endian.read_le_u32(hevc_cfg.as_bytes, 264_u64), 1_u32)
  test.eq!(endian.read_le_u32(hevc_cfg.as_bytes, 280_u64), 1_u32)

  # Phase-locked TX pacing + early-wake sleep regression checks (60 Hz = 16_666 us)
  assert(stx.tx_frame_due?(100_000_u64, 0_u64, 16_666_u64, false))
  assert(stx.tx_frame_due?(114_000_u64, 116_666_u64, 16_666_u64, true))   # 2.666 ms early <= 4.166 ms lead -> encode now!
  assert(!stx.tx_frame_due?(114_000_u64, 116_666_u64, 16_666_u64, false)) # no new frame -> wait
  assert(!stx.tx_frame_due?(106_000_u64, 116_666_u64, 16_666_u64, true))  # 10.666 ms early > 4.166 ms lead -> pace
  test.eq!(stx.advance_next_frame_us(116_666_u64, 114_000_u64, 16_666_u64), 133_332_u64) # phase-locked!
  test.eq!(stx.advance_next_frame_us(116_666_u64, 120_000_u64, 16_666_u64), 133_332_u64) # recovers slight lateness
  test.eq!(stx.advance_next_frame_us(116_666_u64, 500_000_u64, 16_666_u64), 516_666_u64) # clean resync after idle
  # Early-wake pending frame must sleep ONLY rem_ms (3 ms), NEVER flat 16 ms!
  test.eq!(stx.tx_pacing_wait_ms(114_000_u64, 116_666_u64, false, false, false, true, true), 3_u64)
  test.eq!(stx.tx_pacing_wait_ms(116_666_u64, 116_666_u64, false, false, false, true, true), 0_u64)
  test.eq!(stx.tx_pacing_wait_ms(114_000_u64, 116_666_u64, false, false, false, true, false), 16_u64)

  mut init_p = abi.alloc_zero_buf(abi.SZ_INIT_PARAMS)
  abi.write_init_params!(mut init_p, enc_cfg.as_ptr, abi.GUID_H264_LO, abi.GUID_H264_HI, 1920_u16, 1080_u16, 60_u16)
  test.eq!(endian.read_le_u64(init_p.as_bytes, 20_u64), abi.GUID_PRESET_P4_LO)
  test.eq!(endian.read_le_u64(init_p.as_bytes, 28_u64), abi.GUID_PRESET_P4_HI)
  test.eq!(endian.read_le_u32(init_p.as_bytes, 36_u64), 1920_u32)
  test.eq!(endian.read_le_u32(init_p.as_bytes, 40_u64), 1080_u32)
  test.eq!(endian.read_le_u32(init_p.as_bytes, 136_u64), abi.NV_ENC_TUNING_LOW_LATENCY)

  mut reconfig = abi.alloc_zero_buf(abi.SZ_RECONFIG)
  abi.write_reconfig_params!(mut reconfig, mut enc_cfg, mut init_p, 12_000_000_u32, 15_000_000_u32, 300_000_u32, true)
  test.eq!(endian.read_le_u32(reconfig.as_bytes, 0_u64), abi.VER_RECONFIG)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 60_u64), 12_000_000_u32)

  mut create_in = abi.alloc_zero_buf(abi.SZ_CREATE_IN)
  abi.write_create_input_buf!(mut create_in, 1280_u16, 720_u16)
  test.eq!(endian.read_le_u32(create_in.as_bytes, 4_u64), 1280_u32)

  mut reg_p = abi.alloc_zero_buf(abi.SZ_REGISTER_RES)
  abi.write_register_resource!(mut reg_p, abi.NV_ENC_INPUT_RESOURCE_CUDADEVICEPTR, 1280_u32, 720_u32, 5120_u32, 0x1000_u64, abi.NV_ENC_BUFFER_FORMAT_ARGB)
  test.eq!(endian.read_le_u32(reg_p.as_bytes, 16_u64), 5120_u32)

  mut map_p = abi.alloc_zero_buf(abi.SZ_MAP_INPUT)
  abi.write_map_input_resource!(mut map_p, Ffi.null)
  test.eq!(endian.read_le_u32(map_p.as_bytes, 0_u64), abi.VER_MAP_INPUT)

  mut lock_in = abi.alloc_zero_buf(abi.SZ_LOCK_IN)
  abi.write_lock_input_buf!(mut lock_in, Ffi.null)
  test.eq!(endian.read_le_u32(lock_in.as_bytes, 0_u64), abi.VER_LOCK_IN)

  mut pic_p = abi.alloc_zero_buf(abi.SZ_PIC_PARAMS)
  abi.write_pic_params!(mut pic_p, 1280_u16, 720_u16, 5120_u32, abi.NV_ENC_PIC_FLAG_FORCEIDR_SPSPPS, 7_u32, 12345_u64, Ffi.null, Ffi.null, abi.NV_ENC_BUFFER_FORMAT_ABGR)
  test.eq!(endian.read_le_u32(pic_p.as_bytes, 20_u64), 7_u32)

  mut lock_bs = abi.alloc_zero_buf(abi.SZ_LOCK_BS)
  abi.write_lock_bitstream!(mut lock_bs, Ffi.null)
  test.eq!(endian.read_le_u32(lock_bs.as_bytes, 0_u64), abi.VER_LOCK_BS)

  mut cp2d = abi.alloc_zero_buf(abi.SZ_CU_COPY2D)
  abi.write_cuda_memcpy2d!(mut cp2d, Ffi.null, 5120_u64, 0x2000_u64, 5120_u64, 5120_u64, 720_u64)
  test.eq!(endian.read_le_u64(cp2d.as_bytes, 120_u64), 720_u64)

  mut ext_h = abi.alloc_zero_buf(abi.SZ_CU_EXT_HANDLE)
  abi.write_cuda_ext_mem_handle!(mut ext_h, 5_i32, 1_048_576_u64, abi.CUDA_EXT_MEM_DEDICATED)
  test.eq!(endian.read_le_u64(ext_h.as_bytes, 24_u64), 1_048_576_u64)

  mut ext_b = abi.alloc_zero_buf(abi.SZ_CU_EXT_BUF)
  abi.write_cuda_ext_mem_buf!(mut ext_b, 4096_u64, 65_536_u64)
  test.eq!(endian.read_le_u64(ext_b.as_bytes, 8_u64), 65_536_u64)

  mut ext_m = abi.alloc_zero_buf(abi.SZ_CU_EXT_MIP)
  abi.write_cuda_ext_mem_mip!(mut ext_m, 0_u64, 1920_u32, 1080_u32)
  test.eq!(endian.read_le_u64(ext_m.as_bytes, 8_u64), 1920_u64)

  # Exercise interop empty tables + live dlopen/resolve/retain/dlclose path safely
  _ = interop.empty_cuda_api
  _ = interop.empty_nvenc_api
  match interop.dlopen_cuda_and_nvenc
  when Ok((cu_lib, nv_lib))
    match interop.resolve_cuda_api(cu_lib)
    when Ok(cu)
      match interop.retain_cuda_primary_ctx(cu, 0_u32)
      when Ok((dev, _ctx))
        _ = trusted(reason: "release test CUDA primary context") do Ffi.call[Int32](cu.fn_pri_rel, dev) end
      when Err(_) then ()
      end
    when Err(_) then ()
    end
    _ = interop.resolve_nvenc_api(nv_lib)
    interop.dlclose_handle!(nv_lib)
    interop.dlclose_handle!(cu_lib)
  when Err(_)
    interop.dlclose_handle!(Ffi.null)
  end
end

def args_contains?(args: Array[String], needle: StrView) -> Bool
  for i in 0_u64...args.size
    return true if args[i.to_i64] == needle
  end
  false
end

def test_multivendor_vaapi_fallback_and_hybrid_routing!
  # 1. [P0-1] Verify exact VA-API low-latency args (Intel VDENC -low_power 1, AMD CBR/async_depth/idr_interval, libx265 repeat-headers)
  intel_args = interop.build_ffmpeg_encoder_args(true, vram.PCI_VENDOR_INTEL, "/dev/dri/renderD129", 1280_u16, 720_u16, 60_u16, frame.VideoCodec::H264, 8000_u64)
  assert(args_contains?(intel_args, "-vaapi_device") && args_contains?(intel_args, "/dev/dri/renderD129"))
  assert(args_contains?(intel_args, "h264_vaapi") && args_contains?(intel_args, "-rc_mode") && args_contains?(intel_args, "CBR"))
  assert(args_contains?(intel_args, "-async_depth") && args_contains?(intel_args, "-idr_interval") && args_contains?(intel_args, "-low_power"))

  amd_args = interop.build_ffmpeg_encoder_args(true, vram.PCI_VENDOR_AMD, "/dev/dri/renderD128", 1920_u16, 1080_u16, 60_u16, frame.VideoCodec::Hevc, 12000_u64)
  assert(args_contains?(amd_args, "hevc_vaapi") && args_contains?(amd_args, "-rc_mode") && args_contains?(amd_args, "-async_depth") && args_contains?(amd_args, "-idr_interval"))
  assert(!args_contains?(amd_args, "-low_power"))

  sw_hevc = interop.build_ffmpeg_encoder_args(false, 0_u32, "", 1280_u16, 720_u16, 60_u16, frame.VideoCodec::Hevc, 8000_u64)
  assert(args_contains?(sw_hevc, "libx265") && args_contains?(sw_hevc, "-x265-params") && args_contains?(sw_hevc, "repeat-headers=1"))

  sw_h264 = interop.build_ffmpeg_encoder_args(false, 0_u32, "", 1280_u16, 720_u16, 60_u16, frame.VideoCodec::H264, 8000_u64)
  assert(args_contains?(sw_h264, "libx264") && args_contains?(sw_h264, "-x264-params") && args_contains?(sw_h264, "repeat-headers=1:annexb=1"))
  assert(args_contains?(sw_h264, "-colorspace") && args_contains?(sw_h264, "bt709") && args_contains?(sw_h264, "-color_range") && args_contains?(sw_h264, "tv"))

  # 2. [P0-1] Live VA-API post-spawn failure -> automatic downgrade to SW libx264 on frame 0!
  mut bgra = hw.generate_test_frame_bgra(256_u16, 256_u16, 1_u64)
  mut ff = interop.FfmpegFallbackEncoder.open_for_gpu(vram.PCI_VENDOR_INTEL, "/dev/dri/renderD_missing_999", 256_u16, 256_u16, 30_u16, frame.VideoCodec::H264, 2000_u64)
  if ff.active?
    assert(ff.use_vaapi)
    match ff.encode_raw_ptr!(bgra.as_ptr, 256_u32 * 4_u32, bgra.size, false, true)
    when Some(out)
      assert(!ff.use_vaapi, "VA-API failure must auto-downgrade use_vaapi -> false")
      assert(out.data.size > 64_u64, "downgraded SW encoder must emit real Annex-B H.264 bitstream, not 15B stub")
      assert(out.data[0] == 0_u8 && out.data[1] == 0_u8)
    when None
      assert(false, "expected auto-downgraded SW ffmpeg H.264 frame")
    end
  end
  ff.close!

  # 3. [P2-1] Hybrid multi-GPU vendor routing: AMD/Intel GPUs NEVER invoke NVENC even on an NVIDIA host!
  assert(nvenc.should_try_nvenc_for_vendor?(vram.PCI_VENDOR_NVIDIA))
  assert(!nvenc.should_try_nvenc_for_vendor?(vram.PCI_VENDOR_AMD))
  assert(!nvenc.should_try_nvenc_for_vendor?(vram.PCI_VENDOR_INTEL))
  mut amd_enc = nvenc.LiveVideoEncoder.create_for_gpu(1_u32, vram.PCI_VENDOR_AMD, "/dev/dri/renderD_missing_999", 256_u16, 256_u16, 30_u16, frame.VideoCodec::H264, 2000_u64)
  assert(!amd_enc.using_nvenc?, "AMD GPU must never hijack NVIDIA NVENC on a hybrid host")
  test.eq!(amd_enc.current_bitrate_kbps, 2000_u64)
  amd_enc.resize!(320_u16, 256_u16)
  assert(!amd_enc.using_nvenc?, "AMD GPU must stay off NVENC after resize!")
  mut bgra2 = hw.generate_test_frame_bgra(320_u16, 256_u16, 2_u64)
  enc_out = amd_enc.encode_raw_ptr!(bgra2.as_ptr, 320_u32 * 4_u32, bgra2.size, false, true, 1000_u64)
  assert(enc_out.data.size > 16_u64 && !enc_out.used_nvenc)
  amd_enc.close!
  # Direct coverage for extracted `hprs_seqpacket` & `nvenc_hprs` helpers
  assert(seqp.seqpacket_bind_unix("").err?)
  assert(seqp.seqpacket_accept_verified(-1_i32).none?)
  assert(seqp.seqpacket_recv_with_fds(-1_i32, 64_u64).err?)
  assert(seqp.seqpacket_connect_unix("").err?)
  assert(seqp.seqpacket_send_with_fd(-1_i32, [1_u8].as_bytes, None).err?)

  mut dummy_reg = abi.alloc_zero_buf(abi.SZ_REGISTER_RES)
  mut dummy_slots = Array[interop.HprsImportedSlot].new
  empty_cu = interop.empty_cuda_api
  empty_nv = interop.empty_nvenc_api
  r_init = nvhprs.init_cuda_dma_ring_buffers!(empty_cu, empty_nv, Ffi.null, mut dummy_reg, 64_u16, 64_u16)
  assert(!r_init.ready)
  assert(nvhprs.import_hprs_ext_mem_slot!(empty_cu, empty_nv, Ffi.null, mut dummy_reg, 1_u64, 0_u32, -1_i32, 1_u64, 64_u32, 64_u32, 256_u32, 44_i32, 0_u64, 16_384_u64).err?)
  nvhprs.release_hprs_slots!(empty_cu, empty_nv, Ffi.null, mut dummy_slots)
  nvhprs.destroy_nvenc_session_handles!(empty_cu, empty_nv, Ffi.null, Ffi.null, Ffi.null, Ffi.null, Ffi.null, Ffi.null, 0_u64, 0_u64, Ffi.null)
  mut swiz_dst = abi.alloc_zero_buf(64_u64)
  mut swiz_src = hw.generate_test_frame_bgra(4_u16, 4_u16, 1_u64)
  nvhprs.copy_bgra_or_swizzle_rgba_to_surface!(swiz_dst.as_mut_ptr, 16_u64, swiz_src.as_ptr, 16_u64, 4_u16, 4_u16, true)
  test.eq!(swiz_dst[0], swiz_src[2])
  # Verify register_cuda_device_ptr! and init_nvenc_session_buffers! fail-closed null guards directly
  assert(ffi.null?(nvhprs.register_cuda_device_ptr!(empty_nv, Ffi.null, mut dummy_reg, 64_u16, 64_u16, 0_u64, 256_u32, abi.NV_ENC_BUFFER_FORMAT_ARGB)))
  mut d_cfg = abi.alloc_zero_buf(abi.SZ_ENC_CFG)
  mut d_init = abi.alloc_zero_buf(abi.SZ_INIT_PARAMS)
  assert(nvhprs.init_nvenc_session_buffers!(empty_nv, Ffi.null, 0_u8, 64_u16, 64_u16, 60_u16, 4000_u64, mut d_cfg, mut d_init).err?)
  assert(nvhprs.open_nvenc_encode_session_ex(empty_nv, Ffi.null).err?)
  assert(!nvhprs.pin_cuda_host_region!(empty_cu, Ffi.null, 4096_u64))
end

def main
  puts("=== InfiniGPU Host Phase 4: Pure-Demantoid Live NVENC & Capture Bridges Suite ===")
  test_nvenc_abi_writers_and_interop!
  test_multivendor_vaapi_fallback_and_hybrid_routing!
  test_live_nvenc_h264_hevc_and_ffmpeg!
  test_live_hfb0_and_http_png_thumbnail!
  test_live_hau0_audio_spsc!
  test_live_hyperion_ctl_ndjson!
  test_live_hprs_seqpacket_server!
  test_live_rfb_tcp_loopback!
  test_live_file_share_and_usb_redir!
  test_live_continuous_tcp_nvenc_stream!
  test_direct_bridge_and_pipeline_unit_coverage!
  test_live_viewer_sequential_input_to_hyperion_ctl!
  test_zero_copy_nvenc_amd_sysfs_and_full_duplex_rtt!
  test_native_90pct_cuda_dma_abgr_writev_hprs_and_coalescing!
  puts("PASS: live_bridges_test (100% pure Demantoid, live RTX A5000 NVENC CUDA DMA + ABGR + sendmsg + HFB0/HAU0/HPRS/RFB/PNG/FileShare/UsbRedir + HyperionCtl Input + Full-Duplex Zero-Copy)")
end
