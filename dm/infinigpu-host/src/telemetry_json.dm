# InfiniGPU Host — Telemetry Records & Control-Plane JSON Serializers
# Owns:    `ManagedGpuEntry`, `SessionRecord`, `BridgeStatus`, `HeliosPresentTelemetry`, `HprsLatestPresent`.
# Flow:    host_state -> telemetry_json.{to_json, format_health_json, format_telemetry_json} -> control_http
# Failure: Pure data & JSON serialization (zero I/O, infallible).
# Debug:   Inspect live state directly via `GET /health` and authorized `GET /telemetry`.

module InfiniGpuHostTelemetryJson

import std.data.json as json
import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages
import vram_budget as vram
import gpu_discovery as gpudisc
import hw_ffi as hw

pub struct ManagedGpuEntry
  info: gpudisc.DiscoveredGpu
  ledger: vram.GpuVramLedger
  utilization_pct: UInt32
  temperature_c: UInt32
end

impl ManagedGpuEntry
  pub def to_telemetry_entry -> messages.GpuTelemetryEntry
    messages.GpuTelemetryEntry.new(
      gpu_index: @info.gpu_index,
      name: @info.name.clone,
      pci_bus: @info.pci_bus.clone,
      render_node: @info.render_node.clone,
      vram_total_mb: @ledger.total_mb,
      vram_used_mb: @ledger.allocated_current_mb,
      vram_usable_mb: @ledger.usable_mb,
      vram_reserved_min_mb: @ledger.reserved_min_mb,
      vram_allocated_current_mb: @ledger.allocated_current_mb,
      vram_burst_free_mb: @ledger.burst_free_mb,
      utilization_pct: @utilization_pct,
      temperature_c: @temperature_c,
      active_vms: @ledger.active_vms,
      max_vms: @ledger.max_vms
    )
  end
end

pub struct SessionRecord
  session_id: String
  lease_id: UInt64
  vm_id: String
  client_kind: frame.ClientKind
  gpu_index: UInt32
  gpu_name: String
  vram_min_mb: UInt64
  vram_max_mb: UInt64
  vram_current_mb: UInt64
  codec: frame.VideoCodec
  width: UInt16
  height: UInt16
  fps: UInt16
  connected_at_us: UInt64
end

def video_codec_json_name(c: frame.VideoCodec) -> StrView
  match c
  when frame.VideoCodec::H264    then "H264"
  when frame.VideoCodec::Hevc    then "Hevc"
  when frame.VideoCodec::RawBgra then "RawBgra"
  when frame.VideoCodec::Av1     then "Av1"
  end
end

impl SessionRecord
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_str!("session_id", @session_id)
    jb.kv_str!("vm_id", @vm_id)
    jb.kv_str!("client_kind", frame.client_kind_str(@client_kind))
    jb.kv_i64!("gpu_index", @gpu_index.to_i64)
    jb.kv_str!("gpu_name", @gpu_name)
    jb.kv_i64!("vram_min_mb", @vram_min_mb.to_i64)
    jb.kv_i64!("vram_max_mb", @vram_max_mb.to_i64)
    jb.kv_i64!("vram_current_mb", @vram_current_mb.to_i64)
    jb.kv_str!("codec", video_codec_json_name(@codec))
    jb.kv_i64!("width", @width.to_i64)
    jb.kv_i64!("height", @height.to_i64)
    jb.kv_i64!("fps", @fps.to_i64)
    jb.kv_i64!("connected_at_us", @connected_at_us.to_i64)
    jb.finish_object!
  end
end

pub struct BridgeStatus
  vm_id: String
  rfb_addr: String
  connected: Bool
  gpu_index: UInt32
  fb_width: UInt16
  fb_height: UInt16
  frames_captured: UInt64
end

impl BridgeStatus
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_str!("vm_id", @vm_id)
    jb.kv_str!("rfb_addr", @rfb_addr)
    jb.kv_bool!("connected", @connected)
    jb.kv_i64!("fb_width", @fb_width.to_i64)
    jb.kv_i64!("fb_height", @fb_height.to_i64)
    jb.kv_i64!("frames_captured", @frames_captured.to_i64)
    jb.finish_object!
  end
end

pub struct HeliosPresentTelemetry
  active_surfaces: UInt64
  zero_copy_surfaces: UInt64
  frames_presented: UInt64
  frames_zero_copy: UInt64
  frames_fallback_staging: UInt64
  frames_zero_viewer_passthrough: UInt64
  demote_desktop_events: UInt64
  cursor_updates: UInt64
  cursor_visible: Bool
  cursor_width: UInt16
  cursor_height: UInt16
  last_encode_us: UInt32
  in_flight_presents: UInt32
end

impl HeliosPresentTelemetry
  pub def empty -> HeliosPresentTelemetry
    HeliosPresentTelemetry.new(
      active_surfaces: 0_u64,
      zero_copy_surfaces: 0_u64,
      frames_presented: 0_u64,
      frames_zero_copy: 0_u64,
      frames_fallback_staging: 0_u64,
      frames_zero_viewer_passthrough: 0_u64,
      demote_desktop_events: 0_u64,
      cursor_updates: 0_u64,
      cursor_visible: false,
      cursor_width: 0_u16,
      cursor_height: 0_u16,
      last_encode_us: 0_u32,
      in_flight_presents: 0_u32
    )
  end

  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("active_surfaces", @active_surfaces.to_i64)
    jb.kv_i64!("zero_copy_surfaces", @zero_copy_surfaces.to_i64)
    jb.kv_i64!("frames_presented", @frames_presented.to_i64)
    jb.kv_i64!("frames_zero_copy", @frames_zero_copy.to_i64)
    jb.kv_i64!("frames_fallback_staging", @frames_fallback_staging.to_i64)
    jb.kv_i64!("frames_zero_viewer_passthrough", @frames_zero_viewer_passthrough.to_i64)
    jb.kv_i64!("demote_desktop_events", @demote_desktop_events.to_i64)
    jb.kv_i64!("cursor_updates", @cursor_updates.to_i64)
    jb.kv_bool!("cursor_visible", @cursor_visible)
    jb.kv_i64!("cursor_width", @cursor_width.to_i64)
    jb.kv_i64!("cursor_height", @cursor_height.to_i64)
    jb.kv_i64!("last_encode_us", @last_encode_us.to_i64)
    jb.kv_i64!("in_flight_presents", @in_flight_presents.to_i64)
    jb.finish_object!
  end
end

pub const HPRS_PRESENT_LEASE_MS: UInt64 = 10_000_u64

# Latest Helios HPRS zero-copy GPU-to-GPU present slot published for a VM.
# `dmabuf_fd` is non-owning (owned by `HprsServer`, dup'd by `NvencSession.import_hprs_surface!`).
pub struct HprsLatestPresent
  vm_id: String
  surface_id: UInt64
  image_index: UInt32
  present_id: UInt64
  width: UInt32
  height: UInt32
  stride: UInt32
  vk_format: Int32
  offset: UInt64
  allocation_size: UInt64
  dmabuf_fd: Int32
  reg_generation: UInt64
  force_idr: Bool
  present_seq: UInt64
  expires_ms: UInt64
end

# Exact JSON schema for `GET /health`.
pub def format_health_json(
  gpus: Array[ManagedGpuEntry],
  session_count: UInt64,
  host_vram_reserve_mb: UInt64
) -> String
  mut total_usable: UInt64 = 0_u64
  mut total_min: UInt64 = 0_u64
  mut total_alloc: UInt64 = 0_u64
  mut total_burst: UInt64 = 0_u64
  for i in 0...gpus.size.to_i64
    l = gpus[i].ledger
    total_usable += l.usable_mb
    total_min += l.reserved_min_mb
    total_alloc += l.allocated_current_mb
    total_burst += l.burst_free_mb
  end
  mut jb = json.JsonBuilder.object
  jb.kv_str!("status", "ok")
  jb.kv_i64!("gpus", gpus.size.to_i64)
  jb.kv_i64!("active_sessions", session_count.to_i64)
  jb.kv_i64!("host_vram_reserve_mb", host_vram_reserve_mb.to_i64)
  jb.kv_i64!("total_vram_usable_mb", total_usable.to_i64)
  jb.kv_i64!("total_vram_reserved_min_mb", total_min.to_i64)
  jb.kv_i64!("total_vram_allocated_current_mb", total_alloc.to_i64)
  jb.kv_i64!("total_vram_burst_free_mb", total_burst.to_i64)
  jb.finish_object!
end

# Exact JSON schema for `GET /telemetry`.
pub def format_telemetry_json(
  gpus: Array[ManagedGpuEntry],
  sessions: Array[SessionRecord],
  bridges: Array[BridgeStatus],
  encoder_stats: hw.EncoderStatsSnapshot,
  helios_present: HeliosPresentTelemetry
) -> String
  mut g_arr = String.with_capacity(256)
  g_arr << "["
  for i in 0...gpus.size.to_i64
    g_arr << "," if i > 0
    g_arr << gpus[i].to_telemetry_entry.to_json
  end
  g_arr << "]"

  mut s_arr = String.with_capacity(128)
  s_arr << "["
  for j in 0...sessions.size.to_i64
    s_arr << "," if j > 0
    s_arr << sessions[j].to_json
  end
  s_arr << "]"

  mut b_arr = String.with_capacity(128)
  b_arr << "["
  for k in 0...bridges.size.to_i64
    b_arr << "," if k > 0
    b_arr << bridges[k].to_json
  end
  b_arr << "]"

  mut jb = json.JsonBuilder.object
  jb.kv_raw!("gpus", g_arr)
  jb.kv_raw!("active_sessions", s_arr)
  jb.kv_raw!("encoder_stats", encoder_stats.to_json)
  jb.kv_raw!("attached_bridges", b_arr)
  jb.kv_raw!("helios_present", helios_present.to_json)
  jb.finish_object!
end
