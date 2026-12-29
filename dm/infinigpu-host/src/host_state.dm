# InfiniGPU Host — Central HostState, Session Manager, Replay Guards & Control-Plane Schemas
#
# Exact JSON schema and security parity with `infinigpu/crates/infinigpu-host/src/server.rs`:
#   - `HealthResponse`, `TelemetryResponse`, `SessionRecord`, `BridgeStatus`,
#     `HeliosPresentTelemetry`, `AttachVmResponse`, `DetachVmResponse`, `UpdateVramPolicyResponse`
#   - Control-plane auth: loopback (`127.0.0.1` / `::1`) OR constant-time `X-InfiniGPU-Secret`
#     (NEVER bypasses auth for RFC1918 private IPs!)
#   - Single-use `jti` replay protection + CSPRNG 64-hex `session_token` issuance/consumption
#   - Per-GPU `GpuVramLedger` admission, burst, reclaim, and session teardown

module InfiniGpuHostState

import std.crypto as crypto
import std.crypto.encoding as enc
import std.crypto.rand as rand
import std.data.json as json
import std.net as net
import std.os.time as time
import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages
import vram_budget as vram
import abr_arbiter as arb
import hw_ffi as hw

pub const MAX_CONCURRENT_CONNECTIONS: UInt64 = 128_u64
pub const MAX_TRACKED_TOKENS: UInt64 = 10_000_u64
pub const SESSION_TOKEN_TTL_SECS: UInt64 = 900_u64 # 15 minutes

# ============================================================================
# Formally Verified Connection & Route Bounds Kernels
# ============================================================================

pub verified total def connection_slot_available?(active_conns: UInt64) -> res: Bool
  ensures res == (active_conns < 128_u64)

  active_conns < 128_u64
end

pub verified total def token_cache_needs_eviction?(count: UInt64) -> res: Bool
  ensures res == (count >= 10_000_u64)

  count >= 10_000_u64
end

pub verified total def vram_policy_valid?(min_mb: UInt64, max_mb: UInt64) -> res: Bool
  ensures res == (min_mb <= max_mb && max_mb <= 1_048_576_u64)

  min_mb <= max_mb && max_mb <= 1_048_576_u64
end

# ============================================================================
# Route Parsing & Constant-Time Control-Plane Authorization
# ============================================================================

def is_safe_route_vm_id?(inner: StrView) -> Bool
  return false if inner.byte_len == 0
  return false if inner[0] == 46_u8
  return false if inner.find("/").some? || inner.find("\\").some? || inner.find("..").some?
  for i in 0...inner.byte_len
    return false if inner[i] == 0_u8
  end
  true
end

def strip_query(path: StrView) -> StrView
  match path.find_char('?')
  when Some(idx) then path.slice_bytes(0, idx)
  when None      then path
  end
end

pub def parse_vm_attach_route(path: StrView) -> Option[String]
  clean = strip_query(path)
  return None if !clean.starts_with?("/vm/") || !clean.ends_with?("/attach")
  return None if clean.byte_len <= 11
  inner = clean.slice_bytes(4, clean.byte_len - 7)
  return None if !is_safe_route_vm_id?(inner)
  Some(inner.to_string)
end

pub def parse_vm_vram_policy_route(path: StrView) -> Option[String]
  clean = strip_query(path)
  return None if !clean.starts_with?("/vm/") || !clean.ends_with?("/vram-policy")
  return None if clean.byte_len <= 16
  inner = clean.slice_bytes(4, clean.byte_len - 12)
  return None if !is_safe_route_vm_id?(inner)
  Some(inner.to_string)
end

pub def parse_vm_thumbnail_route(path: StrView) -> Option[String]
  clean = strip_query(path)
  return None if !clean.starts_with?("/vm/") || !clean.ends_with?("/thumbnail")
  return None if clean.byte_len <= 14
  inner = clean.slice_bytes(4, clean.byte_len - 10)
  return None if !is_safe_route_vm_id?(inner)
  Some(inner.to_string)
end

pub def is_loopback_peer?(peer_ip: StrView) -> Bool
  t = peer_ip.trim
  return false if t.byte_len == 0
  # Strip optional :port or [ipv6]:port
  mut ip_s = t
  if t[0] == 91_u8 # '['
    match t.find_char(']')
    when Some(end_b) then ip_s = t.slice_bytes(1, end_b)
    when None        then return false
    end
  else
    # If single colon (IPv4:port), strip port
    c1 = t.find_char(':')
    c2 = t.rfind_char(':')
    match (c1, c2)
    when (Some(a), Some(b))
      if a == b
        ip_s = t.slice_bytes(0, a)
      end
    when _
      ()
    end
  end
  return true if ip_s == "::ffff:127.0.0.1"
  match net.parse_ip(ip_s)
  when Ok(ip) then net.ip_is_loopback?(ip)
  when Err(_) then false
  end
end

# Allow loopback (`127.0.0.1` / `::1`) OR constant-time `X-InfiniGPU-Secret`.
# NEVER bypasses auth for RFC1918 private IPs (`10/8`, `172.16/12`, `192.168/16`).
pub def is_control_plane_authorized?(
  peer_ip: Option[String],
  provided_secret: Option[String],
  configured_secret: Option[String]
) -> Bool
  match peer_ip
  when Some(ip)
    return true if is_loopback_peer?(ip)
  when None
    ()
  end
  match (configured_secret, provided_secret)
  when (Some(expected), Some(actual))
    expected.byte_len > 0 && crypto.ct_eq?(expected.as_bytes, actual.as_bytes)
  when _
    false
  end
end

# ============================================================================
# Managed GPU, Session, Bridge & Telemetry Records
# ============================================================================

pub struct ManagedGpuEntry
  info: hw.DiscoveredGpu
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

pub struct VmVramPolicy
  vm_id: String
  vram_min_mb: UInt64
  vram_max_mb: UInt64
end

pub struct TrackedToken
  token: String
  vm_id: String
  expires_s: UInt64
end

pub struct ConsumedJti
  jti: String
  expires_s: UInt64
end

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
  force_idr: Bool
  present_seq: UInt64
end

struct VmWakeTarget
  vm_id: String
  wake_fd: Int32
end

# ============================================================================
# Central HostState
# ============================================================================

pub struct HostState
  gpus: Array[ManagedGpuEntry]
  sessions: Array[SessionRecord]
  bridges: Array[BridgeStatus]
  vram_policies: Array[VmVramPolicy]
  session_tokens: Array[TrackedToken]
  consumed_jtis: Array[ConsumedJti]
  hprs_presents: Array[HprsLatestPresent]
  hprs_wake_targets: Array[VmWakeTarget]
  hprs_present_seq: UInt64
  encoder_stats: hw.EncoderStatsSnapshot
  helios_present: HeliosPresentTelemetry
  host_vram_reserve_mb: UInt64
  secret: Option[String]
  dev_no_auth: Bool
  dedicated_guest_listener: Bool
  next_session_id: UInt64
  next_lease_id: UInt64
  active_connections: UInt64
end

impl HostState
  pub def create(
    discovered: Array[hw.DiscoveredGpu],
    host_vram_reserve_mb: UInt64,
    secret: Option[String],
    requested_dev_no_auth: Bool
  ) -> HostState
    sec_present = match secret
    when Some(s) then s.byte_len > 0
    when None    then false
    end
    eff_dev_no_auth = vram.resolve_dev_no_auth(sec_present, requested_dev_no_auth)
    mut gpus = Array[ManagedGpuEntry].new
    for i in 0...discovered.size.to_i64
      d = discovered[i]
      capped_total = if d.vram_total_mb > vram.MAX_GPU_VRAM_MB then vram.MAX_GPU_VRAM_MB else d.vram_total_mb end
      ledger = vram.GpuVramLedger.create(capped_total, host_vram_reserve_mb, vram.DEFAULT_MAX_VMS_PER_GPU)
      gpus.push!(ManagedGpuEntry.new(
        info: hw.DiscoveredGpu.new(
          gpu_index: d.gpu_index,
          name: d.name.clone,
          vendor_id: d.vendor_id,
          device_type: d.device_type,
          pci_bus: d.pci_bus.clone,
          render_node: d.render_node.clone,
          vram_total_mb: capped_total
        ),
        ledger: ledger,
        utilization_pct: 0_u32,
        temperature_c: 40_u32
      ))
    end
    HostState.new(
      gpus: gpus,
      sessions: Array[SessionRecord].new,
      bridges: Array[BridgeStatus].new,
      vram_policies: Array[VmVramPolicy].new,
      session_tokens: Array[TrackedToken].new,
      consumed_jtis: Array[ConsumedJti].new,
      hprs_presents: Array[HprsLatestPresent].new,
      hprs_wake_targets: Array[VmWakeTarget].new,
      hprs_present_seq: 0_u64,
      encoder_stats: hw.EncoderStatsSnapshot.empty,
      helios_present: HeliosPresentTelemetry.empty,
      host_vram_reserve_mb: host_vram_reserve_mb,
      secret: secret,
      dev_no_auth: eff_dev_no_auth,
      dedicated_guest_listener: false,
      next_session_id: 1_u64,
      next_lease_id: 1_u64,
      active_connections: 0_u64
    )
  end

  pub def gpu_count -> UInt64 = @gpus.size
  pub def active_session_count -> UInt64 = @sessions.size

  pub def try_acquire_connection! -> Bool
    return false if !connection_slot_available?(@active_connections)
    @active_connections += 1_u64
    true
  end

  pub def release_connection!
    if @active_connections > 0_u64
      @active_connections -= 1_u64
    end
  end

  pub def alloc_session_id! -> String
    id = @next_session_id
    @next_session_id += 1_u64
    # Format sess-NNNNNN (matching Rust server.rs)
    if id < 10_u64 then "sess-00000#{id}"
    elsif id < 100_u64 then "sess-0000#{id}"
    elsif id < 1000_u64 then "sess-000#{id}"
    elsif id < 10000_u64 then "sess-00#{id}"
    elsif id < 100000_u64 then "sess-0#{id}"
    else "sess-#{id}"
    end
  end

  pub def issue_session_token_at!(vm_id: StrView, now_s: UInt64) -> String
    raw_bytes = rand.csprng_bytes(32)
    tok = enc.hex_encode(raw_bytes.as_bytes)
    # Prune expired entries
    mut kept = Array[TrackedToken].new
    for i in 0...@session_tokens.size.to_i64
      if @session_tokens[i].expires_s > now_s
        kept.push!(TrackedToken.new(
          token: @session_tokens[i].token.clone,
          vm_id: @session_tokens[i].vm_id.clone,
          expires_s: @session_tokens[i].expires_s
        ))
      end
    end
    @session_tokens = kept
    if token_cache_needs_eviction?(@session_tokens.size)
      @session_tokens.remove_at!(0)
    end
    @session_tokens.push!(TrackedToken.new(
      token: tok.clone,
      vm_id: vm_id.to_string,
      expires_s: now_s + SESSION_TOKEN_TTL_SECS
    ))
    tok
  end

  pub def consume_session_token_at!(token: StrView, vm_id: StrView, now_s: UInt64) -> Bool
    mut found = false
    mut kept = Array[TrackedToken].new
    for i in 0...@session_tokens.size.to_i64
      entry = @session_tokens[i]
      if entry.expires_s > now_s
        if !found && entry.vm_id == vm_id && crypto.ct_eq?(entry.token.as_bytes, token.as_bytes)
          found = true
        else
          kept.push!(TrackedToken.new(token: entry.token.clone, vm_id: entry.vm_id.clone, expires_s: entry.expires_s))
        end
      end
    end
    @session_tokens = kept
    found
  end

  pub def check_and_consume_jti_at!(jti: StrView, exp_s: UInt64, now_s: UInt64) -> Bool
    mut kept = Array[ConsumedJti].new
    mut dup = false
    for i in 0...@consumed_jtis.size.to_i64
      entry = @consumed_jtis[i]
      if entry.expires_s > now_s
        if entry.jti == jti
          dup = true
        end
        kept.push!(ConsumedJti.new(jti: entry.jti.clone, expires_s: entry.expires_s))
      end
    end
    @consumed_jtis = kept
    return false if dup
    if token_cache_needs_eviction?(@consumed_jtis.size)
      @consumed_jtis.remove_at!(0)
    end
    ttl = if exp_s > now_s + 60_u64 then exp_s else now_s + 60_u64 end
    @consumed_jtis.push!(ConsumedJti.new(jti: jti.to_string, expires_s: ttl))
    true
  end

  pub def lookup_vm_vram_policy(vm_id: StrView) -> Option[(UInt64, UInt64)]
    for i in 0...@vram_policies.size.to_i64
      if @vram_policies[i].vm_id == vm_id
        return Some((@vram_policies[i].vram_min_mb, @vram_policies[i].vram_max_mb))
      end
    end
    None
  end

  pub def update_vm_vram_policy!(vm_id: StrView, min_mb: UInt64, max_mb: UInt64) -> Result[UInt64, String]
    if !vram_policy_valid?(min_mb, max_mb)
      return Err("invalid VRAM policy: vram_min_mb must be <= vram_max_mb <= 1048576")
    end
    mut updated_policy = false
    for i in 0...@vram_policies.size.to_i64
      if @vram_policies[i].vm_id == vm_id
        @vram_policies[i].vram_min_mb = min_mb
        @vram_policies[i].vram_max_mb = max_mb
        updated_policy = true
      end
    end
    if !updated_policy
      @vram_policies.push!(VmVramPolicy.new(vm_id: vm_id.to_string, vram_min_mb: min_mb, vram_max_mb: max_mb))
    end
    mut updated_leases: UInt64 = 0_u64
    for j in 0...@sessions.size.to_i64
      if @sessions[j].vm_id == vm_id
        @sessions[j].vram_max_mb = max_mb
        updated_leases += 1_u64
      end
    end
    Ok(updated_leases)
  end

  pub def attach_vm_bridge!(vm_id: StrView, rfb_addr: StrView, width: UInt16, height: UInt16, gpu_index: UInt32)
    for i in 0...@bridges.size.to_i64
      if @bridges[i].vm_id == vm_id
        @bridges[i].rfb_addr = rfb_addr.to_string
        @bridges[i].gpu_index = gpu_index
        @bridges[i].fb_width = width
        @bridges[i].fb_height = height
        return
      end
    end
    @bridges.push!(BridgeStatus.new(
      vm_id: vm_id.to_string,
      rfb_addr: rfb_addr.to_string,
      connected: false,
      gpu_index: gpu_index,
      fb_width: width,
      fb_height: height,
      frames_captured: 0_u64
    ))
  end

  pub def detach_vm_bridge!(vm_id: StrView) -> Bool
    mut found = false
    mut kept = Array[BridgeStatus].new
    for i in 0...@bridges.size.to_i64
      b = @bridges[i]
      if b.vm_id == vm_id
        found = true
      else
        kept.push!(BridgeStatus.new(
          vm_id: b.vm_id.clone, rfb_addr: b.rfb_addr.clone, connected: b.connected,
          gpu_index: b.gpu_index, fb_width: b.fb_width, fb_height: b.fb_height,
          frames_captured: b.frames_captured
        ))
      end
    end
    @bridges = kept
    found
  end

  pub def find_vm_rfb_addr(vm_id: StrView) -> Option[String]
    for i in 0...@bridges.size.to_i64
      if @bridges[i].vm_id == vm_id
        return Some(@bridges[i].rfb_addr.clone)
      end
    end
    None
  end

  pub def mark_bridge_frame!(vm_id: StrView, width: UInt16, height: UInt16)
    for i in 0...@bridges.size.to_i64
      if @bridges[i].vm_id == vm_id
        @bridges[i].connected = true
        @bridges[i].fb_width = width
        @bridges[i].fb_height = height
        @bridges[i].frames_captured += 1_u64
        return
      end
    end
  end

  pub def register_live_encoder!(using_nvenc: Bool)
    @encoder_stats.active_encoders += 1_u32
    if using_nvenc
      @encoder_stats.nvenc_encoders += 1_u32
    end
  end

  pub def unregister_live_encoder!(using_nvenc: Bool)
    if @encoder_stats.active_encoders > 0_u32
      @encoder_stats.active_encoders -= 1_u32
    end
    if using_nvenc && @encoder_stats.nvenc_encoders > 0_u32
      @encoder_stats.nvenc_encoders -= 1_u32
    end
  end

  pub def register_vm_wake_fd!(vm_id: StrView, wake_fd: Int32)
    return if wake_fd < 0_i32
    @hprs_wake_targets.push!(VmWakeTarget.new(vm_id: vm_id.to_string, wake_fd: wake_fd))
  end

  pub def unregister_vm_wake_fd!(wake_fd: Int32)
    mut kept = Array[VmWakeTarget].new
    for i in 0...@hprs_wake_targets.size.to_i64
      t = @hprs_wake_targets[i]
      if t.wake_fd != wake_fd
        kept.push!(VmWakeTarget.new(vm_id: t.vm_id.clone, wake_fd: t.wake_fd))
      end
    end
    @hprs_wake_targets = kept
  end

  pub def wake_fds_for_vm(vm_id: StrView) -> Array[Int32]
    mut out = Array[Int32].new
    for i in 0...@hprs_wake_targets.size.to_i64
      if @hprs_wake_targets[i].vm_id == vm_id
        out.push!(@hprs_wake_targets[i].wake_fd)
      end
    end
    out
  end

  pub def publish_hprs_present!(
    vm_id: StrView,
    surface_id: UInt64,
    image_index: UInt32,
    present_id: UInt64,
    width: UInt32,
    height: UInt32,
    stride: UInt32,
    vk_format: Int32,
    offset: UInt64,
    allocation_size: UInt64,
    dmabuf_fd: Int32,
    force_idr: Bool
  ) -> UInt64
    @hprs_present_seq += 1_u64
    seq = @hprs_present_seq
    for i in 0...@hprs_presents.size.to_i64
      if @hprs_presents[i].vm_id == vm_id
        @hprs_presents[i].surface_id = surface_id
        @hprs_presents[i].image_index = image_index
        @hprs_presents[i].present_id = present_id
        @hprs_presents[i].width = width
        @hprs_presents[i].height = height
        @hprs_presents[i].stride = stride
        @hprs_presents[i].vk_format = vk_format
        @hprs_presents[i].offset = offset
        @hprs_presents[i].allocation_size = allocation_size
        @hprs_presents[i].dmabuf_fd = dmabuf_fd
        @hprs_presents[i].force_idr = force_idr
        @hprs_presents[i].present_seq = seq
        return seq
      end
    end
    @hprs_presents.push!(HprsLatestPresent.new(
      vm_id: vm_id.to_string,
      surface_id: surface_id,
      image_index: image_index,
      present_id: present_id,
      width: width,
      height: height,
      stride: stride,
      vk_format: vk_format,
      offset: offset,
      allocation_size: allocation_size,
      dmabuf_fd: dmabuf_fd,
      force_idr: force_idr,
      present_seq: seq
    ))
    seq
  end

  pub def clear_hprs_surface!(surface_id: UInt64)
    mut kept = Array[HprsLatestPresent].new
    for i in 0...@hprs_presents.size.to_i64
      p = @hprs_presents[i]
      if p.surface_id != surface_id
        kept.push!(HprsLatestPresent.new(
          vm_id: p.vm_id.clone,
          surface_id: p.surface_id,
          image_index: p.image_index,
          present_id: p.present_id,
          width: p.width,
          height: p.height,
          stride: p.stride,
          vk_format: p.vk_format,
          offset: p.offset,
          allocation_size: p.allocation_size,
          dmabuf_fd: p.dmabuf_fd,
          force_idr: p.force_idr,
          present_seq: p.present_seq
        ))
      end
    end
    @hprs_presents = kept
  end

  pub def latest_hprs_present(vm_id: StrView, after_seq: UInt64) -> Option[HprsLatestPresent]
    for i in 0...@hprs_presents.size.to_i64
      p = @hprs_presents[i]
      if p.vm_id == vm_id && p.present_seq > after_seq && p.dmabuf_fd >= 0_i32 && p.allocation_size > 0_u64
        return Some(HprsLatestPresent.new(
          vm_id: p.vm_id.clone,
          surface_id: p.surface_id,
          image_index: p.image_index,
          present_id: p.present_id,
          width: p.width,
          height: p.height,
          stride: p.stride,
          vk_format: p.vk_format,
          offset: p.offset,
          allocation_size: p.allocation_size,
          dmabuf_fd: p.dmabuf_fd,
          force_idr: p.force_idr,
          present_seq: p.present_seq
        ))
      end
    end
    None
  end

  pub def resolve_gpu_for_render_node(render_node: Option[String], fallback_index: Option[UInt32]) -> UInt32
    mut list = Array[hw.DiscoveredGpu].new
    for i in 0...@gpus.size.to_i64
      d = @gpus[i].info
      list.push!(hw.DiscoveredGpu.new(
        gpu_index: d.gpu_index, name: d.name.clone, vendor_id: d.vendor_id,
        device_type: d.device_type, pci_bus: d.pci_bus.clone,
        render_node: d.render_node.clone, vram_total_mb: d.vram_total_mb
      ))
    end
    hw.resolve_gpu_index_by_render_node(list, render_node, fallback_index)
  end

  # Least-loaded GPU admission using verified `GpuVramLedger.admit_session!`.
  pub def acquire_session!(
    vm_id: StrView,
    client_kind: frame.ClientKind,
    preferred_gpu: Option[UInt32],
    req_vram_min: Option[UInt64],
    req_vram_max: Option[UInt64],
    codec: frame.VideoCodec,
    width: UInt16,
    height: UInt16,
    fps: UInt16
  ) -> Result[SessionRecord, String]
    return Err("no suitable GPU available") if @gpus.size == 0_u64

    # Pick preferred GPU if specified, else best least-loaded candidate
    mut chosen_idx: Int64 = -1
    match preferred_gpu
    when Some(pref)
      for i in 0...@gpus.size.to_i64
        if @gpus[i].info.gpu_index == pref
          chosen_idx = i
          break
        end
      end
      return Err("invalid GPU index") if chosen_idx < 0
    when None
      chosen_idx = 0
      for i in 1...@gpus.size.to_i64
        cur_best = @gpus[chosen_idx]
        cand = @gpus[i]
        if vram.gpu_candidate_better?(
          cand.ledger.burst_free_mb, cand.ledger.active_vms, vram.device_type_rank(cand.info.device_type),
          cur_best.ledger.burst_free_mb, cur_best.ledger.active_vms, vram.device_type_rank(cur_best.info.device_type)
        )
          chosen_idx = i
        end
      end
    end

    usable = @gpus[chosen_idx].ledger.usable_mb
    has_exp_min = req_vram_min.some?
    raw_min = req_vram_min ?? 0_u64
    eff_min = if raw_min > vram.MAX_GPU_VRAM_MB
      return Err("requested vram_min_mb exceeds maximum")
    else
      vram.effective_session_min_vram_mb(has_exp_min, raw_min, usable)
    end
    if eff_min > usable
      return Err("insufficient guaranteed VRAM on GPU")
    end
    raw_max = req_vram_max ?? vram.DEFAULT_VRAM_MAX_MB
    capped_raw_max = if raw_max > vram.MAX_GPU_VRAM_MB then vram.MAX_GPU_VRAM_MB else raw_max end
    eff_max = vram.normalize_vram_policy_max(eff_min, capped_raw_max, usable)

    if !@gpus[chosen_idx].ledger.admit_session!(eff_min, eff_min)
      return Err("GPU at capacity or insufficient VRAM headroom")
    end

    sid = self.alloc_session_id!
    lid = @next_lease_id
    @next_lease_id += 1_u64
    now_us = (time.now_ms * 1000).to_u64
    rec = SessionRecord.new(
      session_id: sid.clone,
      lease_id: lid,
      vm_id: vm_id.to_string,
      client_kind: client_kind,
      gpu_index: @gpus[chosen_idx].info.gpu_index,
      gpu_name: @gpus[chosen_idx].info.name.clone,
      vram_min_mb: eff_min,
      vram_max_mb: eff_max,
      vram_current_mb: eff_min,
      codec: codec,
      width: width,
      height: height,
      fps: fps,
      connected_at_us: now_us
    )
    @sessions.push!(SessionRecord.new(
      session_id: rec.session_id.clone, lease_id: rec.lease_id, vm_id: rec.vm_id.clone,
      client_kind: rec.client_kind, gpu_index: rec.gpu_index, gpu_name: rec.gpu_name.clone,
      vram_min_mb: rec.vram_min_mb, vram_max_mb: rec.vram_max_mb, vram_current_mb: rec.vram_current_mb,
      codec: rec.codec, width: rec.width, height: rec.height, fps: rec.fps, connected_at_us: rec.connected_at_us
    ))
    Ok(rec)
  end

  pub def release_session!(session_id: StrView) -> Bool
    mut found = false
    mut rel_gpu: UInt32 = 0_u32
    mut rel_min: UInt64 = 0_u64
    mut rel_cur: UInt64 = 0_u64
    mut kept = Array[SessionRecord].new
    for i in 0...@sessions.size.to_i64
      s = @sessions[i]
      if !found && s.session_id == session_id
        found = true
        rel_gpu = s.gpu_index
        rel_min = s.vram_min_mb
        rel_cur = s.vram_current_mb
      else
        kept.push!(SessionRecord.new(
          session_id: s.session_id.clone, lease_id: s.lease_id, vm_id: s.vm_id.clone,
          client_kind: s.client_kind, gpu_index: s.gpu_index, gpu_name: s.gpu_name.clone,
          vram_min_mb: s.vram_min_mb, vram_max_mb: s.vram_max_mb, vram_current_mb: s.vram_current_mb,
          codec: s.codec, width: s.width, height: s.height, fps: s.fps, connected_at_us: s.connected_at_us
        ))
      end
    end
    @sessions = kept
    if found
      for g in 0...@gpus.size.to_i64
        if @gpus[g].info.gpu_index == rel_gpu
          l = @gpus[g].ledger
          if l.active_vms >= 1_u32 && rel_min <= rel_cur && rel_min <= l.reserved_min_mb && rel_cur <= l.allocated_current_mb && (l.reserved_min_mb - rel_min <= l.allocated_current_mb - rel_cur)
            @gpus[g].ledger.release_session!(rel_min, rel_cur)
          end
          break
        end
      end
    end
    found
  end

  pub def gpu_render_node(gpu_index: UInt32) -> String
    for i in 0...@gpus.size.to_i64
      if @gpus[i].info.gpu_index == gpu_index
        return @gpus[i].info.render_node.clone
      end
    end
    "/dev/dri/renderD128"
  end

  # Exact JSON schema for `GET /health`
  pub def health_json -> String
    mut total_usable: UInt64 = 0_u64
    mut total_min: UInt64 = 0_u64
    mut total_alloc: UInt64 = 0_u64
    mut total_burst: UInt64 = 0_u64
    for i in 0...@gpus.size.to_i64
      l = @gpus[i].ledger
      total_usable += l.usable_mb
      total_min += l.reserved_min_mb
      total_alloc += l.allocated_current_mb
      total_burst += l.burst_free_mb
    end
    mut jb = json.JsonBuilder.object
    jb.kv_str!("status", "ok")
    jb.kv_i64!("gpus", @gpus.size.to_i64)
    jb.kv_i64!("active_sessions", @sessions.size.to_i64)
    jb.kv_i64!("host_vram_reserve_mb", @host_vram_reserve_mb.to_i64)
    jb.kv_i64!("total_vram_usable_mb", total_usable.to_i64)
    jb.kv_i64!("total_vram_reserved_min_mb", total_min.to_i64)
    jb.kv_i64!("total_vram_allocated_current_mb", total_alloc.to_i64)
    jb.kv_i64!("total_vram_burst_free_mb", total_burst.to_i64)
    jb.finish_object!
  end

  # Exact JSON schema for `GET /telemetry`
  pub def telemetry_json -> String
    mut g_arr = String.with_capacity(256)
    g_arr << "["
    for i in 0...@gpus.size.to_i64
      g_arr << "," if i > 0
      g_arr << @gpus[i].to_telemetry_entry.to_json
    end
    g_arr << "]"

    mut s_arr = String.with_capacity(128)
    s_arr << "["
    for j in 0...@sessions.size.to_i64
      s_arr << "," if j > 0
      s_arr << @sessions[j].to_json
    end
    s_arr << "]"

    mut b_arr = String.with_capacity(128)
    b_arr << "["
    for k in 0...@bridges.size.to_i64
      b_arr << "," if k > 0
      b_arr << @bridges[k].to_json
    end
    b_arr << "]"

    mut jb = json.JsonBuilder.object
    jb.kv_raw!("gpus", g_arr)
    jb.kv_raw!("active_sessions", s_arr)
    jb.kv_raw!("encoder_stats", @encoder_stats.to_json)
    jb.kv_raw!("attached_bridges", b_arr)
    jb.kv_raw!("helios_present", @helios_present.to_json)
    jb.finish_object!
  end
end
