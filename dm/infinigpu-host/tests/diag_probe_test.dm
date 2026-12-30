# InfiniGPU Host — Phase 2 Diagnostic Endpoints, Daemon Heartbeat & Bounded Debug Trace Tests

module DiagProbeTest

import std.data.json as json
import std.io.fs as fs
import std.test as test

import src.control_http as chttp
import src.diag_probe as dprobe
import src.gpu_discovery as gpudisc
import src.host_state as hstate
import src.vram_budget as vram

def make_diag_gpus -> Array[gpudisc.DiscoveredGpu]
  [gpudisc.DiscoveredGpu.new(
    gpu_index: 0_u32, name: "NVIDIA RTX A5000".to_string, vendor_id: vram.PCI_VENDOR_NVIDIA,
    device_type: 2_u32, pci_bus: "0000:41:00.0".to_string,
    render_node: "/dev/dri/renderD128".to_string, vram_total_mb: 24_576_u64
  )]
end

def test_verified_contracts_and_procfs_meta!
  test.eq!(dprobe.clamp_debug_trace_ttl_sec(0_u32), 1_800_u32)
  test.eq!(dprobe.clamp_debug_trace_ttl_sec(15_u32), 60_u32)
  test.eq!(dprobe.clamp_debug_trace_ttl_sec(90_000_u32), 7_200_u32)
  test.eq!(dprobe.clamp_debug_trace_ttl_sec(900_u32), 900_u32)
  test.eq!(dprobe.diag_ephemeral_vram_min_mb, 0_u64)
  test.eq!(dprobe.diag_trace_ring_capacity, 256_u32)

  # Route validation (accept safe VM IDs, reject traversal / NUL / dot)
  match dprobe.parse_vm_debug_trace_route("/vm/vm-alpha/debug-trace?x=1")
  when Some(id) then assert(id == "vm-alpha")
  when None     then assert(false, "expected valid debug-trace route")
  end
  assert(dprobe.parse_vm_debug_trace_route("/vm/../etc/debug-trace").none?)
  assert(dprobe.parse_vm_debug_trace_route("/vm/.hidden/debug-trace").none?)

  # ProcFS namespace inode parsing & live read
  test.eq!(dprobe.parse_proc_ns_inode("net:[4026531992]"), 4026531992_u64)
  test.eq!(dprobe.parse_proc_ns_inode("pid:[4026531836]"), 4026531836_u64)
  test.eq!(dprobe.parse_proc_ns_inode("invalid"), 0_u64)
  assert(dprobe.read_proc_ns_inode("/proc/self/ns/net") > 0_u64)
  assert(dprobe.read_proc_ns_inode("/proc/self/ns/pid") > 0_u64)
  assert(dprobe.count_open_fds >= 3_u64)

  # Atomic daemon-meta.json write & Zero-PII verification
  meta_p = "/tmp/test-igpu-dm-meta/daemon-meta.json"
  _ = fs.remove_file(meta_p)
  assert(dprobe.write_daemon_meta_json!(meta_p, "0.1.0-dm", 1_u64, true, false, true))
  assert(!fs.exists?("#{meta_p}.tmp"))
  raw = match fs.read_string(meta_p)
  when Ok(s)  then s
  when Err(_) then assert(false, "read daemon-meta.json failed"); ""
  end
  assert(json.valid?(raw))
  assert((json.get_str(raw, "daemon") ?? "".to_string) == "infinigpu-host")
  test.eq!(json.get_i64(raw, "proto_ver") ?? 0, 1)
  assert((json.get_i64(raw, "netns_inode") ?? 0) > 0)
  assert((json.get_i64(raw, "pidns_inode") ?? 0) > 0)
  assert((json.get_i64(raw, "fd_count") ?? 0) >= 3)
  assert(json.get_bool(raw, "nvenc") ?? false)
  assert(json.get_bool(raw, "tls_enabled") ?? false)
  _ = fs.remove_file(meta_p)
end

def test_bounded_debug_trace_ring_and_ttl_expiry!
  mut tbl = dprobe.VmDebugTraceTable.empty
  now0 = 1_000_000_u64
  (en, eff_ttl, rem, cnt) = tbl.set_vm_trace!("vm-trace-1", true, 120_u32, now0)
  assert(en && eff_ttl == 120_u32 && rem == 120_u64 && cnt == 1_u32)

  # Push 300 entries -> ring stays strictly bounded at 256!
  for i in 0...300
    assert(tbl.record_entry!("vm-trace-1", "video", i, "frame_ok", now0 + i.to_u64))
  end
  j_live = tbl.get_vm_trace_json!("vm-trace-1", now0 + 10_000_u64)
  assert(json.valid?(j_live))
  assert(json.get_bool(j_live, "enabled") ?? false)
  test.eq!(json.get_i64(j_live, "remaining_sec") ?? 0, 110)
  arr_raw = json.get_raw(j_live, "entries") ?? "[]"
  test.eq!(json.array_len(arr_raw), 256)
  # Ensure Zero-PII: vm_id does not leak into ring JSON!
  assert(!j_live.contains?("vm-trace-1"))

  # After TTL expiry (now0 + 121_000 ms), auto-expires and stops recording
  j_exp = tbl.get_vm_trace_json!("vm-trace-1", now0 + 121_000_u64)
  assert(!(json.get_bool(j_exp, "enabled") ?? true))
  test.eq!(json.get_i64(j_exp, "remaining_sec") ?? 1, 0)
  assert(!tbl.record_entry!("vm-trace-1", "video", 999, "late", now0 + 122_000_u64))
end

def test_http_diag_endpoints_auth_and_active_probe!
  mut st = hstate.HostState.create(make_diag_gpus, 1_024_u64, Some("diag-secret".to_string), false)
  st.set_diag_runtime_flags!(true, false, true, true, true)
  st.attach_vm_bridge!("vm-live-secret-99", "hyperion:/run/hyperion/vm-live-secret-99.ctl", 1920_u16, 1080_u16, 0_u32)

  # 1. Auth enforcement: non-loopback without secret -> 403; with secret -> 200
  r_deny = chttp.dispatch_http_request("GET", "/diag/gpu-caps", Some("10.0.0.9".to_string), None, "", mut st)
  test.eq!(r_deny.status_code, 403)
  r_caps = chttp.dispatch_http_request("GET", "/diag/gpu-caps", Some("10.0.0.9".to_string), Some("diag-secret".to_string), "", mut st)
  test.eq!(r_caps.status_code, 200)
  assert(json.valid?(r_caps.body))
  assert((json.get_str(r_caps.body, "status") ?? "".to_string) == "ok")
  test.eq!(json.get_i64(r_caps.body, "proto_ver") ?? 0, 1)
  test.eq!(json.get_i64(r_caps.body, "gpu_count") ?? 0, 1)
  assert(json.get_bool(r_caps.body, "nvenc_available") ?? false)
  assert(json.get_bool(r_caps.body, "vulkan_available") ?? false)
  assert(json.get_bool(r_caps.body, "tls_enabled") ?? false)
  assert(json.get_bool(r_caps.body, "hprs_listening") ?? false)
  test.eq!(json.get_i64(r_caps.body, "attached_bridges") ?? 0, 1)
  # Zero-PII: never emits VM IDs or PCI BDFs
  assert(!r_caps.body.contains?("vm-live-secret-99") && !r_caps.body.contains?("0000:41:00.0"))

  # 2. POST /diag/active-probe (isolated, non-destructive, 0 MiB VRAM delta)
  r_probe = chttp.dispatch_http_request("POST", "/diag/active-probe", Some("127.0.0.1".to_string), None, "{}", mut st)
  test.eq!(r_probe.status_code, 200)
  assert(json.valid?(r_probe.body))
  assert(json.get_bool(r_probe.body, "ok") ?? false)
  assert((json.get_str(r_probe.body, "encoder_backend") ?? "".to_string) == "nvenc")
  assert(json.get_bool(r_probe.body, "zero_reorder_ok") ?? false)
  assert(json.get_bool(r_probe.body, "hprs_socket_ok") ?? false)
  assert(json.get_bool(r_probe.body, "audio_align_ok") ?? false)
  assert(json.get_bool(r_probe.body, "input_clamp_ok") ?? false)
  assert(json.get_bool(r_probe.body, "viewer_vram_zero_ok") ?? false)
  # Live VM state untouched
  test.eq!(st.active_session_count, 0_u64)

  # 3. POST & GET /vm/:id/debug-trace
  r_tr_post = chttp.dispatch_http_request("POST", "/vm/vm-live-secret-99/debug-trace", Some("127.0.0.1".to_string), None, r#"{"enabled":true,"ttl_sec":300}"#, mut st)
  test.eq!(r_tr_post.status_code, 200)
  assert(json.get_bool(r_tr_post.body, "vm_id_registered") ?? false)
  assert(json.get_bool(r_tr_post.body, "enabled") ?? false)
  test.eq!(json.get_i64(r_tr_post.body, "ttl_sec") ?? 0, 300)
  r_tr_get = chttp.dispatch_http_request("GET", "/vm/vm-live-secret-99/debug-trace", Some("127.0.0.1".to_string), None, "", mut st)
  test.eq!(r_tr_get.status_code, 200)
  assert(json.get_bool(r_tr_get.body, "enabled") ?? false)
  assert(!r_tr_get.body.contains?("vm-live-secret-99"))
  r_tr_off = chttp.dispatch_http_request("POST", "/vm/vm-live-secret-99/debug-trace", Some("127.0.0.1".to_string), None, r#"{"enabled":false}"#, mut st)
  test.eq!(r_tr_off.status_code, 200)
  assert(!(json.get_bool(r_tr_off.body, "enabled") ?? true))

  # 4. Direct coverage of standalone diag_probe formatters & active-probe helper
  assert(json.valid?(dprobe.format_daemon_meta_json("0.1.0-dm", 1_u64, 2_u64, 10_u64, 1_u64, true, false, false, 1000_u64)))
  assert(json.valid?(dprobe.format_set_trace_json(true, true, 1800_u32, 1800_u64, 1_u32)))
  assert(json.valid?(dprobe.format_diag_gpu_caps_json("0.1.0-dm", 1_u64, true, false, true, false, true, 0_u64, 0_u64, 8192_u64, 0_u64)))
  sw_probe = dprobe.run_active_probe_json(false, false, false)
  assert(json.valid?(sw_probe) && (json.get_str(sw_probe, "encoder_backend") ?? "".to_string) == "software")
end

def main
  puts("=== InfiniGPU Host Phase 2 Diagnostic Endpoints & Debug Trace Test Suite ===")
  test_verified_contracts_and_procfs_meta!
  test_bounded_debug_trace_ring_and_ttl_expiry!
  test_http_diag_endpoints_auth_and_active_probe!
  puts("PASS: diag_probe_test")
end
