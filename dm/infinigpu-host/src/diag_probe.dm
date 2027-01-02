# InfiniGPU Host — Phase 2 Zero-PII Diagnostic Endpoints, Daemon Heartbeat & Bounded Debug Trace Ring
# Owns:    `VmDebugTraceTable` (256-entry bounded TTL ring), atomic `daemon-meta.json` heartbeat, `/diag/gpu-caps`, `/diag/active-probe`.
# Flow:    main (startup + 10s heartbeat) / control_http (`/diag/*`, `/vm/:id/debug-trace`) -> diag_probe -> Zero-PII JSON
# Failure: Bounded ring/VM caps prevent unbounded heap growth; fails closed on invalid paths; NEVER emits PII/UUIDs/tickets.
# Debug:   Inspect `/run/infinigpu-dbus/daemon-meta.json`, `GET /diag/gpu-caps`, `POST /diag/active-probe`, `GET /vm/:id/debug-trace`.

module InfiniGpuHostDiagProbe

import std.data.json as json
import std.io.fs as fs
import std.os as os
import std.os.time as time

import abr_arbiter as abr
import hyperion_bridge as hyp
import nvenc_abi as abi
import vram_budget as vram

pub const DIAG_PROTO_VER: Int64 = 1
pub const DIAG_TRACE_RING_CAP: UInt32 = 256_u32
pub const DIAG_TRACE_MAX_VMS: Int64 = 64
pub const DIAG_DEFAULT_META_PATH: StrView = "/run/infinigpu-dbus/daemon-meta.json"

pub const DIAG_FLAG_NVENC: UInt8 = 1_u8
pub const DIAG_FLAG_VAAPI: UInt8 = 2_u8
pub const DIAG_FLAG_VULKAN: UInt8 = 4_u8
pub const DIAG_FLAG_TLS: UInt8 = 8_u8
pub const DIAG_FLAG_HPRS: UInt8 = 16_u8

# ============================================================================
# Formally Verified Diagnostic TTL, Ring Capacity & Zero-VRAM Probe Contracts
# ============================================================================

pub verified total def clamp_debug_trace_ttl_sec(raw_sec: UInt32) -> res: UInt32
  ensures res >= 60_u32 && res <= 7_200_u32

  if raw_sec == 0_u32
    1_800_u32
  elsif raw_sec < 60_u32
    60_u32
  elsif raw_sec > 7_200_u32
    7_200_u32
  else
    raw_sec
  end
end

pub verified total def diag_ephemeral_vram_min_mb -> res: UInt64
  ensures res == 0_u64

  0_u64
end

pub verified total def diag_trace_ring_capacity -> res: UInt32
  ensures res == 256_u32

  256_u32
end

# ============================================================================
# Route Helper & ProcFS Namespace / FD Inspection (Zero-PII)
# ============================================================================

def is_safe_diag_vm_id?(inner: StrView) -> Bool
  return false if inner.byte_len == 0 || inner[0] == 46_u8
  return false if inner.find("/").some? || inner.find("\\").some? || inner.find("..").some?
  for i in 0...inner.byte_len
    return false if inner[i] == 0_u8
  end
  true
end

pub def parse_vm_debug_trace_route(path: StrView) -> Option[String]
  clean = match path.find_char('?')
  when Some(idx) then path.slice_bytes(0, idx)
  when None      then path
  end
  return None if !clean.starts_with?("/vm/") || !clean.ends_with?("/debug-trace") || clean.byte_len <= 16
  inner = clean.slice_bytes(4, clean.byte_len - 12)
  if is_safe_diag_vm_id?(inner) then Some(inner.to_string) else None end
end

pub def parse_proc_ns_inode(link_target: StrView) -> UInt64
  lb = match link_target.find_char('[')
  when Some(i) then i
  when None    then return 0_u64
  end
  rb = match link_target.find_char(']')
  when Some(j) then j
  when None    then return 0_u64
  end
  return 0_u64 if rb <= lb + 1 || rb - (lb + 1) > 20
  mut acc: UInt64 = 0_u64
  for k in (lb + 1)...rb
    b = link_target[k]
    return 0_u64 if b < 48_u8 || b > 57_u8
    acc = acc * 10_u64 + (b - 48_u8).to_u64
  end
  acc
end

pub def read_proc_ns_inode(path: StrView) -> UInt64
  match fs.read_link(path)
  when Ok(target) then parse_proc_ns_inode(target)
  when Err(_)     then 0_u64
  end
end

pub def count_open_fds -> UInt64
  match fs.read_dir("/proc/self/fd")
  when Ok(entries) then entries.size
  when Err(_)      then 0_u64
  end
end

# ============================================================================
# Atomic Zero-PII `daemon-meta.json` Heartbeat Writer
# ============================================================================

pub def format_daemon_meta_json(
  version: StrView,
  netns_inode: UInt64,
  pidns_inode: UInt64,
  fd_count: UInt64,
  gpu_count: UInt64,
  nvenc: Bool,
  vaapi: Bool,
  tls_enabled: Bool,
  ts_unix: UInt64
) -> String
  mut jb = json.JsonBuilder.object
  jb.kv_str!("daemon", "infinigpu-host")
  jb.kv_i64!("proto_ver", DIAG_PROTO_VER)
  jb.kv_str!("version", version)
  jb.kv_i64!("netns_inode", netns_inode.to_i64)
  jb.kv_i64!("pidns_inode", pidns_inode.to_i64)
  jb.kv_i64!("fd_count", fd_count.to_i64)
  jb.kv_i64!("gpus", gpu_count.to_i64)
  jb.kv_bool!("nvenc", nvenc)
  jb.kv_bool!("vaapi", vaapi)
  jb.kv_bool!("tls_enabled", tls_enabled)
  jb.kv_i64!("ts_unix", ts_unix.to_i64)
  jb.finish_object!
end

pub def write_daemon_meta_json!(
  path: StrView,
  version: StrView,
  gpu_count: UInt64,
  nvenc: Bool,
  vaapi: Bool,
  tls_enabled: Bool
) -> Bool
  return false if path.byte_len == 0
  match path.rfind_char('/')
  when Some(slash_i)
    if slash_i > 0
      parent = path.slice_bytes(0, slash_i)
      _ = fs.mkdir_all(parent, 493_i32)
    end
  when None then ()
  end
  net_ino = read_proc_ns_inode("/proc/self/ns/net")
  pid_ino = read_proc_ns_inode("/proc/self/ns/pid")
  fds = count_open_fds
  ts_s = (time.now_ms / 1_000).to_u64
  body = format_daemon_meta_json(version, net_ino, pid_ino, fds, gpu_count, nvenc, vaapi, tls_enabled, ts_s)
  tmp_path = "#{path}.tmp"
  if fs.write_string(tmp_path, body).err?
    return false
  end
  fs.rename(tmp_path, path).ok?
end

# ============================================================================
# Bounded Per-VM Debug Trace Ring (256 entries, TTL 60..7200s, Zero-PII)
# ============================================================================

pub struct DebugTraceEntry
  ts_ms: UInt64
  category: String
  code: Int64
  detail_code: String
end

pub struct VmDebugTraceRing
  vm_id: String
  enabled: Bool
  ttl_sec: UInt32
  expires_ms: UInt64
  entries: Array[DebugTraceEntry]
end

pub struct VmDebugTraceTable
  rings: Array[VmDebugTraceRing]
end

impl DebugTraceEntry
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("ts_ms", @ts_ms.to_i64)
    jb.kv_str!("category", @category)
    jb.kv_i64!("code", @code)
    jb.kv_str!("detail_code", @detail_code)
    jb.finish_object!
  end
end

def push_ring_entry_bounded!(mut entries: Array[DebugTraceEntry], e: DebugTraceEntry)
  cap = diag_trace_ring_capacity.to_u64
  if entries.size >= cap
    mut shifted = Array[DebugTraceEntry].with_capacity(cap)
    for i in 1...entries.size.to_i64
      old = entries[i]
      shifted.push!(DebugTraceEntry.new(ts_ms: old.ts_ms, category: old.category.clone, code: old.code, detail_code: old.detail_code.clone))
    end
    shifted.push!(e)
    entries = shifted
  else
    entries.push!(e)
  end
end

impl VmDebugTraceTable
  pub def empty -> VmDebugTraceTable
    VmDebugTraceTable.new(rings: Array[VmDebugTraceRing].new)
  end

  def find_idx(vm_id: StrView) -> Int64
    for i in 0...@rings.size.to_i64
      return i if @rings[i].vm_id == vm_id
    end
    -1
  end

  pub def set_vm_trace!(vm_id: StrView, enabled: Bool, raw_ttl_sec: UInt32, now_ms: UInt64) -> (Bool, UInt32, UInt64, UInt32)
    eff_ttl = clamp_debug_trace_ttl_sec(raw_ttl_sec)
    exp_ms = if enabled then now_ms + eff_ttl.to_u64 * 1_000_u64 else 0_u64 end
    idx = self.find_idx(vm_id)
    if idx >= 0
      @rings[idx].enabled = enabled
      @rings[idx].ttl_sec = eff_ttl
      @rings[idx].expires_ms = exp_ms
      if enabled
        push_ring_entry_bounded!(mut @rings[idx].entries, DebugTraceEntry.new(
          ts_ms: now_ms, category: "debug_trace".to_string, code: 1, detail_code: "enabled".to_string
        ))
      end
      rem = if enabled && exp_ms > now_ms then (exp_ms - now_ms) / 1_000_u64 else 0_u64 end
      return (enabled, eff_ttl, rem, @rings[idx].entries.size.to_u32)
    end
    if @rings.size.to_i64 >= DIAG_TRACE_MAX_VMS
      return (false, eff_ttl, 0_u64, 0_u32)
    end
    mut ent = Array[DebugTraceEntry].new
    if enabled
      ent.push!(DebugTraceEntry.new(ts_ms: now_ms, category: "debug_trace".to_string, code: 1, detail_code: "enabled".to_string))
    end
    cnt = ent.size.to_u32
    @rings.push!(VmDebugTraceRing.new(vm_id: vm_id.to_string, enabled: enabled, ttl_sec: eff_ttl, expires_ms: exp_ms, entries: ent))
    rem = if enabled && exp_ms > now_ms then (exp_ms - now_ms) / 1_000_u64 else 0_u64 end
    (enabled, eff_ttl, rem, cnt)
  end

  pub def record_entry!(vm_id: StrView, category: StrView, code: Int64, detail_code: StrView, now_ms: UInt64) -> Bool
    idx = self.find_idx(vm_id)
    return false if idx < 0
    if !@rings[idx].enabled || now_ms >= @rings[idx].expires_ms
      @rings[idx].enabled = false
      return false
    end
    push_ring_entry_bounded!(mut @rings[idx].entries, DebugTraceEntry.new(
      ts_ms: now_ms, category: category.to_string, code: code, detail_code: detail_code.to_string
    ))
    true
  end

  pub def get_vm_trace_json!(vm_id: StrView, now_ms: UInt64) -> String
    idx = self.find_idx(vm_id)
    mut en = false
    mut rem: UInt64 = 0_u64
    mut arr = String.with_capacity(64)
    arr << "["
    if idx >= 0
      if @rings[idx].enabled && now_ms >= @rings[idx].expires_ms
        @rings[idx].enabled = false
      end
      en = @rings[idx].enabled
      if en && @rings[idx].expires_ms > now_ms
        rem = (@rings[idx].expires_ms - now_ms) / 1_000_u64
      end
      for ei in 0...@rings[idx].entries.size.to_i64
        arr << "," if ei > 0
        arr << @rings[idx].entries[ei].to_json
      end
    end
    arr << "]"
    mut jb = json.JsonBuilder.object
    jb.kv_bool!("enabled", en)
    jb.kv_i64!("remaining_sec", rem.to_i64)
    jb.kv_raw!("entries", arr)
    jb.finish_object!
  end
end

pub def format_set_trace_json(
  vm_registered: Bool,
  enabled: Bool,
  ttl_sec: UInt32,
  remaining_sec: UInt64,
  entries_count: UInt32
) -> String
  mut jb = json.JsonBuilder.object
  jb.kv_bool!("vm_id_registered", vm_registered)
  jb.kv_bool!("enabled", enabled)
  jb.kv_i64!("ttl_sec", ttl_sec.to_i64)
  jb.kv_i64!("remaining_sec", remaining_sec.to_i64)
  jb.kv_i64!("entries_count", entries_count.to_i64)
  jb.finish_object!
end

# ============================================================================
# Zero-PII `GET /diag/gpu-caps` & Non-Destructive `POST /diag/active-probe`
# ============================================================================

pub def format_diag_gpu_caps_json(
  version: StrView,
  gpu_count: UInt64,
  nvenc_avail: Bool,
  vaapi_avail: Bool,
  vulkan_avail: Bool,
  tls_enabled: Bool,
  hprs_listening: Bool,
  active_sessions: UInt64,
  attached_bridges: UInt64,
  total_vram_usable_mb: UInt64,
  total_vram_allocated_mb: UInt64
) -> String
  mut jb = json.JsonBuilder.object
  jb.kv_str!("status", "ok")
  jb.kv_i64!("proto_ver", DIAG_PROTO_VER)
  jb.kv_str!("version", version)
  jb.kv_i64!("gpu_count", gpu_count.to_i64)
  jb.kv_bool!("nvenc_available", nvenc_avail)
  jb.kv_bool!("vaapi_available", vaapi_avail)
  jb.kv_bool!("vulkan_available", vulkan_avail)
  jb.kv_bool!("tls_enabled", tls_enabled)
  jb.kv_bool!("hprs_listening", hprs_listening)
  jb.kv_i64!("active_sessions", active_sessions.to_i64)
  jb.kv_i64!("attached_bridges", attached_bridges.to_i64)
  jb.kv_i64!("total_vram_usable_mb", total_vram_usable_mb.to_i64)
  jb.kv_i64!("total_vram_allocated_mb", total_vram_allocated_mb.to_i64)
  jb.finish_object!
end

# Strictly non-destructive isolated check on synthetic `__diag_ephemeral__` (NEVER touches live VMs).
pub def run_active_probe_json(
  nvenc_avail: Bool,
  vaapi_avail: Bool,
  hprs_listening: Bool
) -> String
  t0_ns = time.monotonic_ns
  backend = if nvenc_avail then "nvenc" elsif vaapi_avail then "vaapi" else "software" end
  gop_ok = abi.nvenc_gop_length(60_u16) == 180_u32
  vbv_ok = abi.nvenc_vbv_bits(12_000_u64, 60_u16) == 3_000_000_u64 && abi.nvenc_max_bitrate_bps(12_000_u64) == 13_200_000_u64
  zero_reorder_ok = gop_ok && vbv_ok
  audio_align_ok = hyp.hau0_chunk_clamp(1_027_u64, 4_096_u64) == 1_024_u64
  input_clamp_ok = abr.clamp_negotiated_width(1_921_u16) == 1_920_u16 && abr.clamp_negotiated_height(1_081_u16) == 1_080_u16
  hprs_sock = os.env_or("HELIOS_PRESENT_SOCK", "/run/helios/present.sock")
  hprs_socket_ok = hprs_listening || fs.exists?(hprs_sock)

  # Ephemeral VRAM ledger check for `__diag_ephemeral__`: verifies 0 MiB reserve/release invariant!
  mut ephem_ledger = vram.GpuVramLedger.create(8_192_u64, 1_024_u64, 8_u32)
  req_min = diag_ephemeral_vram_min_mb
  admitted = ephem_ledger.admit_session!(req_min, req_min)
  zero_alloc = ephem_ledger.allocated_current_mb == 0_u64 && ephem_ledger.reserved_min_mb == 0_u64
  if admitted
    ephem_ledger.release_session!(req_min, req_min)
  end
  viewer_vram_zero_ok = admitted && zero_alloc && ephem_ledger.active_vms == 0_u32 && ephem_ledger.allocated_current_mb == 0_u64

  all_ok = zero_reorder_ok && audio_align_ok && input_clamp_ok && viewer_vram_zero_ok
  dur_ms = (time.monotonic_ns - t0_ns) / 1_000_000
  mut jb = json.JsonBuilder.object
  jb.kv_bool!("ok", all_ok)
  jb.kv_str!("encoder_backend", backend)
  jb.kv_bool!("zero_reorder_ok", zero_reorder_ok)
  jb.kv_bool!("hprs_socket_ok", hprs_socket_ok)
  jb.kv_bool!("audio_align_ok", audio_align_ok)
  jb.kv_bool!("input_clamp_ok", input_clamp_ok)
  jb.kv_bool!("viewer_vram_zero_ok", viewer_vram_zero_ok)
  jb.kv_i64!("duration_ms", if dur_ms < 0 then 0 else dur_ms end)
  jb.finish_object!
end
