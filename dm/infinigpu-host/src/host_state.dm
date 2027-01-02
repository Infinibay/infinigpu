# InfiniGPU Host — Central HostState, Session Admission, Replay Guards & HPRS Routing
# Owns:    `HostState` (GPUs, sessions, bridges, VRAM policies, replay JTI/tokens, HPRS presents & wake targets).
# Flow:    main/control_http/stream_server/hprs_server -> HostState (under Locked[HostState]) -> telemetry_json
# Failure: Fail-closed auth & VRAM admission; returns `Err(reason)` or `false` on quota/replay violations.
# Debug:   Inspect live sessions, bridges, GPU ledgers, and HPRS stats via `GET /health` & `GET /telemetry`.

module InfiniGpuHostState

import std.crypto as crypto
import std.crypto.encoding as enc
import std.crypto.rand as rand
import std.net as net
import std.os.time as time
import infinigpu_proto.frame as frame
import vram_budget as vram
import gpu_discovery as gpudisc
import hw_ffi as hw
import telemetry_json as telem
import diag_probe as dprobe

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
  return false if inner.byte_len == 0 || inner[0] == 46_u8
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
  return None if !clean.starts_with?("/vm/") || !clean.ends_with?("/attach") || clean.byte_len <= 11
  inner = clean.slice_bytes(4, clean.byte_len - 7)
  if is_safe_route_vm_id?(inner) then Some(inner.to_string) else None end
end

pub def parse_vm_vram_policy_route(path: StrView) -> Option[String]
  clean = strip_query(path)
  return None if !clean.starts_with?("/vm/") || !clean.ends_with?("/vram-policy") || clean.byte_len <= 16
  inner = clean.slice_bytes(4, clean.byte_len - 12)
  if is_safe_route_vm_id?(inner) then Some(inner.to_string) else None end
end

pub def parse_vm_thumbnail_route(path: StrView) -> Option[String]
  clean = strip_query(path)
  return None if !clean.starts_with?("/vm/") || !clean.ends_with?("/thumbnail") || clean.byte_len <= 14
  inner = clean.slice_bytes(4, clean.byte_len - 10)
  if is_safe_route_vm_id?(inner) then Some(inner.to_string) else None end
end

pub def is_loopback_peer?(peer_ip: StrView) -> Bool
  t = peer_ip.trim
  return false if t.byte_len == 0
  mut ip_s = t
  if t[0] == 91_u8 # '['
    match t.find_char(']')
    when Some(end_b) then ip_s = t.slice_bytes(1, end_b)
    when None        then return false
    end
  else
    c1 = t.find_char(':')
    c2 = t.rfind_char(':')
    match (c1, c2)
    when (Some(a), Some(b))
      if a == b then ip_s = t.slice_bytes(0, a) end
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
# Central HostState & Token/Policy/HPRS Tracking
# ============================================================================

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

struct VmWakeTarget
  vm_id: String
  wake_fd: Int32
end

pub struct HostState
  gpus: Array[telem.ManagedGpuEntry]
  sessions: Array[telem.SessionRecord]
  bridges: Array[telem.BridgeStatus]
  vram_policies: Array[VmVramPolicy]
  session_tokens: Array[TrackedToken]
  consumed_jtis: Array[ConsumedJti]
  hprs_presents: Array[telem.HprsLatestPresent]
  hprs_wake_targets: Array[VmWakeTarget]
  hprs_present_seq: UInt64
  encoder_stats: hw.EncoderStatsSnapshot
  helios_present: telem.HeliosPresentTelemetry
  debug_traces: dprobe.VmDebugTraceTable
  diag_flags: UInt8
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
    discovered: Array[gpudisc.DiscoveredGpu],
    host_vram_reserve_mb: UInt64,
    secret: Option[String],
    requested_dev_no_auth: Bool
  ) -> HostState
    sec_present = match secret
    when Some(s) then s.byte_len > 0
    when None    then false
    end
    eff_dev_no_auth = vram.resolve_dev_no_auth(sec_present, requested_dev_no_auth)
    mut gpus = Array[telem.ManagedGpuEntry].new
    for i in 0...discovered.size.to_i64
      d = discovered[i]
      capped_total = if d.vram_total_mb > vram.MAX_GPU_VRAM_MB then vram.MAX_GPU_VRAM_MB else d.vram_total_mb end
      ledger = vram.GpuVramLedger.create(capped_total, host_vram_reserve_mb, vram.DEFAULT_MAX_VMS_PER_GPU)
      gpus.push!(telem.ManagedGpuEntry.new(
        info: gpudisc.DiscoveredGpu.new(
          gpu_index: d.gpu_index, name: d.name.clone, vendor_id: d.vendor_id,
          device_type: d.device_type, pci_bus: d.pci_bus.clone,
          render_node: d.render_node.clone, vram_total_mb: capped_total
        ),
        ledger: ledger, utilization_pct: 0_u32, temperature_c: 40_u32
      ))
    end
    HostState.new(
      gpus: gpus, sessions: Array[telem.SessionRecord].new, bridges: Array[telem.BridgeStatus].new,
      vram_policies: Array[VmVramPolicy].new, session_tokens: Array[TrackedToken].new,
      consumed_jtis: Array[ConsumedJti].new, hprs_presents: Array[telem.HprsLatestPresent].new,
      hprs_wake_targets: Array[VmWakeTarget].new, hprs_present_seq: 0_u64,
      encoder_stats: hw.EncoderStatsSnapshot.empty, helios_present: telem.HeliosPresentTelemetry.empty,
      debug_traces: dprobe.VmDebugTraceTable.empty, diag_flags: 0_u8,
      host_vram_reserve_mb: host_vram_reserve_mb, secret: secret, dev_no_auth: eff_dev_no_auth,
      dedicated_guest_listener: false, next_session_id: 1_u64, next_lease_id: 1_u64, active_connections: 0_u64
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
      token: tok.clone, vm_id: vm_id.to_string, expires_s: now_s + SESSION_TOKEN_TTL_SECS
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
        if entry.jti == jti then dup = true end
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
    @bridges.push!(telem.BridgeStatus.new(
      vm_id: vm_id.to_string, rfb_addr: rfb_addr.to_string, connected: false,
      gpu_index: gpu_index, fb_width: width, fb_height: height, frames_captured: 0_u64
    ))
  end

  pub def detach_vm_bridge!(vm_id: StrView) -> Bool
    mut found = false
    mut kept = Array[telem.BridgeStatus].new
    for i in 0...@bridges.size.to_i64
      b = @bridges[i]
      if b.vm_id == vm_id
        found = true
      else
        kept.push!(telem.BridgeStatus.new(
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
    if using_nvenc then @encoder_stats.nvenc_encoders += 1_u32 end
  end

  pub def unregister_live_encoder!(using_nvenc: Bool)
    if @encoder_stats.active_encoders > 0_u32 then @encoder_stats.active_encoders -= 1_u32 end
    if using_nvenc && @encoder_stats.nvenc_encoders > 0_u32 then @encoder_stats.nvenc_encoders -= 1_u32 end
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
    vm_id: StrView, surface_id: UInt64, image_index: UInt32, present_id: UInt64,
    width: UInt32, height: UInt32, stride: UInt32, vk_format: Int32,
    offset: UInt64, allocation_size: UInt64, dmabuf_fd: Int32, force_idr: Bool
  ) -> UInt64
    self.publish_hprs_present_gen!(vm_id, surface_id, image_index, present_id, width, height, stride, vk_format, offset, allocation_size, dmabuf_fd, 0_u64, force_idr)
  end

  pub def publish_hprs_present_gen!(
    vm_id: StrView, surface_id: UInt64, image_index: UInt32, present_id: UInt64,
    width: UInt32, height: UInt32, stride: UInt32, vk_format: Int32,
    offset: UInt64, allocation_size: UInt64, dmabuf_fd: Int32, reg_generation: UInt64, force_idr: Bool
  ) -> UInt64
    @hprs_present_seq += 1_u64
    seq = @hprs_present_seq
    exp_ms = time.now_ms.to_u64 + telem.HPRS_PRESENT_LEASE_MS
    for i in 0...@hprs_presents.size.to_i64
      if @hprs_presents[i].vm_id == vm_id
        @hprs_presents[i].surface_id = surface_id; @hprs_presents[i].image_index = image_index
        @hprs_presents[i].present_id = present_id; @hprs_presents[i].width = width
        @hprs_presents[i].height = height; @hprs_presents[i].stride = stride
        @hprs_presents[i].vk_format = vk_format; @hprs_presents[i].offset = offset
        @hprs_presents[i].allocation_size = allocation_size; @hprs_presents[i].dmabuf_fd = dmabuf_fd
        @hprs_presents[i].reg_generation = reg_generation
        @hprs_presents[i].force_idr = force_idr; @hprs_presents[i].present_seq = seq
        @hprs_presents[i].expires_ms = exp_ms
        return seq
      end
    end
    @hprs_presents.push!(telem.HprsLatestPresent.new(
      vm_id: vm_id.to_string, surface_id: surface_id, image_index: image_index,
      present_id: present_id, width: width, height: height, stride: stride,
      vk_format: vk_format, offset: offset, allocation_size: allocation_size,
      dmabuf_fd: dmabuf_fd, reg_generation: reg_generation, force_idr: force_idr, present_seq: seq, expires_ms: exp_ms
    ))
    seq
  end

  pub def set_hprs_persistent!(vm_id: StrView, surface_id: UInt64, persistent: Bool)
    for i in 0...@hprs_presents.size.to_i64
      if @hprs_presents[i].vm_id == vm_id && @hprs_presents[i].surface_id == surface_id
        @hprs_presents[i].expires_ms = if persistent then UInt64::MAX else time.now_ms.to_u64 + telem.HPRS_PRESENT_LEASE_MS end
      end
    end
  end

  pub def clear_hprs_surface!(surface_id: UInt64)
    mut kept = Array[telem.HprsLatestPresent].new
    for i in 0...@hprs_presents.size.to_i64
      p = @hprs_presents[i]
      if p.surface_id != surface_id
        kept.push!(telem.HprsLatestPresent.new(
          vm_id: p.vm_id.clone, surface_id: p.surface_id, image_index: p.image_index,
          present_id: p.present_id, width: p.width, height: p.height, stride: p.stride,
          vk_format: p.vk_format, offset: p.offset, allocation_size: p.allocation_size,
          dmabuf_fd: p.dmabuf_fd, reg_generation: p.reg_generation, force_idr: p.force_idr, present_seq: p.present_seq, expires_ms: p.expires_ms
        ))
      end
    end
    @hprs_presents = kept
  end

  pub def hprs_present_lease_active?(vm_id: StrView, now_ms: UInt64) -> Bool
    for i in 0...@hprs_presents.size.to_i64
      p = @hprs_presents[i]
      if p.vm_id == vm_id && p.dmabuf_fd >= 0_i32 && p.allocation_size > 0_u64 && (p.expires_ms == UInt64::MAX || now_ms < p.expires_ms)
        return true
      end
    end
    false
  end

  pub def latest_hprs_present(vm_id: StrView, after_seq: UInt64) -> Option[telem.HprsLatestPresent]
    now_ms = time.now_ms.to_u64
    for i in 0...@hprs_presents.size.to_i64
      p = @hprs_presents[i]
      if p.vm_id == vm_id && p.present_seq > after_seq && p.dmabuf_fd >= 0_i32 && p.allocation_size > 0_u64 && (p.expires_ms == UInt64::MAX || now_ms < p.expires_ms)
        return Some(telem.HprsLatestPresent.new(
          vm_id: p.vm_id.clone, surface_id: p.surface_id, image_index: p.image_index,
          present_id: p.present_id, width: p.width, height: p.height, stride: p.stride,
          vk_format: p.vk_format, offset: p.offset, allocation_size: p.allocation_size,
          dmabuf_fd: p.dmabuf_fd, reg_generation: p.reg_generation, force_idr: p.force_idr, present_seq: p.present_seq, expires_ms: p.expires_ms
        ))
      end
    end
    None
  end

  pub def resolve_gpu_for_render_node(render_node: Option[String], fallback_index: Option[UInt32]) -> UInt32
    mut list = Array[gpudisc.DiscoveredGpu].new
    for i in 0...@gpus.size.to_i64
      d = @gpus[i].info
      list.push!(gpudisc.DiscoveredGpu.new(
        gpu_index: d.gpu_index, name: d.name.clone, vendor_id: d.vendor_id,
        device_type: d.device_type, pci_bus: d.pci_bus.clone,
        render_node: d.render_node.clone, vram_total_mb: d.vram_total_mb
      ))
    end
    gpudisc.resolve_gpu_index_by_render_node(list, render_node, fallback_index)
  end

  def select_gpu_index(preferred_gpu: Option[UInt32]) -> Result[Int64, String]
    return Err("no suitable GPU available") if @gpus.size == 0_u64
    match preferred_gpu
    when Some(pref)
      for i in 0...@gpus.size.to_i64
        return Ok(i) if @gpus[i].info.gpu_index == pref
      end
      Err("invalid GPU index")
    when None
      mut best: Int64 = 0
      for i in 1...@gpus.size.to_i64
        cur_best = @gpus[best]
        cand = @gpus[i]
        if vram.gpu_candidate_better?(
          cand.ledger.burst_free_mb, cand.ledger.active_vms, vram.device_type_rank(cand.info.device_type),
          cur_best.ledger.burst_free_mb, cur_best.ledger.active_vms, vram.device_type_rank(cur_best.info.device_type)
        )
          best = i
        end
      end
      Ok(best)
    end
  end

  pub def acquire_session!(
    vm_id: StrView, client_kind: frame.ClientKind, preferred_gpu: Option[UInt32],
    req_vram_min: Option[UInt64], req_vram_max: Option[UInt64],
    codec: frame.VideoCodec, width: UInt16, height: UInt16, fps: UInt16
  ) -> Result[telem.SessionRecord, String]
    chosen_idx = try self.select_gpu_index(preferred_gpu)
    usable = @gpus[chosen_idx].ledger.usable_mb
    raw_min = req_vram_min ?? 0_u64
    return Err("requested vram_min_mb exceeds maximum") if raw_min > vram.MAX_GPU_VRAM_MB
    eff_min = vram.effective_session_min_vram_mb(req_vram_min.some?, raw_min, usable)
    return Err("insufficient guaranteed VRAM on GPU") if eff_min > usable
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
    rec = telem.SessionRecord.new(
      session_id: sid.clone, lease_id: lid, vm_id: vm_id.to_string,
      client_kind: client_kind, gpu_index: @gpus[chosen_idx].info.gpu_index,
      gpu_name: @gpus[chosen_idx].info.name.clone, vram_min_mb: eff_min,
      vram_max_mb: eff_max, vram_current_mb: eff_min, codec: codec,
      width: width, height: height, fps: fps, connected_at_us: now_us
    )
    @sessions.push!(telem.SessionRecord.new(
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
    mut kept = Array[telem.SessionRecord].new
    for i in 0...@sessions.size.to_i64
      s = @sessions[i]
      if !found && s.session_id == session_id
        found = true
        rel_gpu = s.gpu_index
        rel_min = s.vram_min_mb
        rel_cur = s.vram_current_mb
      else
        kept.push!(telem.SessionRecord.new(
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
      return @gpus[i].info.render_node.clone if @gpus[i].info.gpu_index == gpu_index
    end
    "/dev/dri/renderD128"
  end

  pub def gpu_vendor_id(gpu_index: UInt32) -> UInt32
    for i in 0...@gpus.size.to_i64
      return @gpus[i].info.vendor_id if @gpus[i].info.gpu_index == gpu_index
    end
    0_u32
  end

  pub def set_diag_runtime_flags!(nvenc: Bool, vaapi: Bool, vulkan: Bool, tls_en: Bool, hprs_on: Bool)
    mut f: UInt8 = 0_u8
    if nvenc then f = f | dprobe.DIAG_FLAG_NVENC end; if vaapi then f = f | dprobe.DIAG_FLAG_VAAPI end
    if vulkan then f = f | dprobe.DIAG_FLAG_VULKAN end; if tls_en then f = f | dprobe.DIAG_FLAG_TLS end
    if hprs_on then f = f | dprobe.DIAG_FLAG_HPRS end
    @diag_flags = f
  end

  pub def health_json -> String = telem.format_health_json(@gpus, @sessions.size, @host_vram_reserve_mb)
  pub def telemetry_json -> String = telem.format_telemetry_json(@gpus, @sessions, @bridges, @encoder_stats, @helios_present)
end
