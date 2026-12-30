# InfiniGPU Host — Multi-Vendor GPU Discovery & Dynamic Hardware Capability Probing
# Owns:    RAII `DynLib` dlopen wrapper, `/dev/dri/renderD*` + sysfs VRAM probing, encoder backend selection.
# Flow:    main/host_state/nvenc -> gpu_discovery.{discover_host_gpus, probe_hardware_capabilities}
# Failure: Headless/non-NVIDIA hosts degrade cleanly to virtual GPU / VA-API / software encoder (never panic).
# Debug:   Startup summary prints discovered GPU count, vulkan/nvenc/vaapi flags, and render nodes.

module InfiniGpuHostGpuDiscovery

import std.io.fs as fs
import std.os.ffi as ffi
import vram_budget as vram

extern_spec("gpu_dl")
  def c_dlopen(filename: ffi.CStr, flags: Int32) -> RawPtr as "dlopen"
  def c_dlsym(handle: RawPtr, symbol: ffi.CStr) -> RawPtr as "dlsym"
  def c_dlclose(handle: RawPtr) -> Int32 as "dlclose"
end

pub const RTLD_NOW_LOCAL: Int32 = 2_i32 # RTLD_NOW (0x2) | RTLD_LOCAL (0x0) on Linux

# Verified sysfs VRAM byte-to-MiB parser (`0` when unreadable; otherwise clamped to `[256, 1_048_576]` MiB).
pub verified total def parse_sysfs_vram_mb(vram_bytes: UInt64) -> res: UInt64
  ensures (vram_bytes == 0_u64 ==> res == 0_u64)
  ensures (vram_bytes > 0_u64 ==> res >= 256_u64 && res <= 1_048_576_u64)

  if vram_bytes == 0_u64
    0_u64
  else
    mb = vram_bytes / 1_048_576_u64
    if mb < 256_u64
      256_u64
    elsif mb > 1_048_576_u64
      1_048_576_u64
    else
      mb
    end
  end
end

# Verified discrete vs integrated GPU classification from real sysfs VRAM size
# (prevents <= 2 GiB APUs/iGPUs from hijacking discrete GPUs on multi-GPU AMD/Intel hosts).
pub verified total def classify_drm_device_type(vram_mb: UInt64) -> res: UInt32
  ensures res == 1_u32 || res == 2_u32
  ensures (vram_mb >= 2048_u64 ==> res == 2_u32)
  ensures (vram_mb < 2048_u64 ==> res == 1_u32)

  if vram_mb >= 2048_u64
    2_u32 # VK_DEV_TYPE_DISCRETE
  else
    1_u32 # VK_DEV_TYPE_INTEGRATED
  end
end

# ============================================================================
# Safe RAII `dlopen` Wrapper & Multi-Vendor Hardware Stack Probe
# ============================================================================

pub struct DynLib
  handle: RawPtr
  name: String
end

impl Drop for DynLib
  def drop!
    self.close!
  end
end

impl DynLib
  pub def open(soname: StrView) -> Option[DynLib]
    owned = soname.to_string
    h = trusted(reason: "dlopen loads shared library by NUL-terminated name with RTLD_NOW|RTLD_LOCAL") do
      gpu_dl.c_dlopen(owned.as_cstr, RTLD_NOW_LOCAL)
    end
    return None if ffi.null?(h)
    Some(DynLib.new(handle: h, name: owned))
  end

  pub def loaded? -> Bool = !ffi.null?(@handle)

  pub def has_symbol?(sym: StrView) -> Bool
    return false if ffi.null?(@handle)
    owned = sym.to_string
    p = trusted(reason: "dlsym queries symbol address on valid non-null dlopen handle") do
      gpu_dl.c_dlsym(@handle, owned.as_cstr)
    end
    !ffi.null?(p)
  end

  pub def close!
    if !ffi.null?(@handle)
      trusted(reason: "dlclose releases dlopen handle at most once and zeroes @handle") do
        _ = gpu_dl.c_dlclose(@handle)
      end
      @handle = Ffi.null
    end
  end
end

pub struct HardwareCapabilities
  vulkan_available: Bool
  nvenc_available: Bool
  cuda_available: Bool
  vaapi_available: Bool
  egl_available: Bool
end

pub def probe_hardware_capabilities -> HardwareCapabilities
  vk = DynLib.open("libvulkan.so.1")
  nv = DynLib.open("libnvidia-encode.so.1")
  cu = DynLib.open("libcuda.so.1")
  va = DynLib.open("libva.so.2")
  eg = DynLib.open("libEGL.so.1")
  HardwareCapabilities.new(
    vulkan_available: vk.some?,
    nvenc_available: nv.some?,
    cuda_available: cu.some?,
    vaapi_available: va.some?,
    egl_available: eg.some?
  )
end

pub enum EncoderBackendKind = BackendNvenc | BackendVaapi | BackendSoftware

pub def select_encoder_backend(vendor_id: UInt32, caps: HardwareCapabilities) -> EncoderBackendKind
  if vram.vendor_supports_nvenc?(vendor_id) && caps.nvenc_available && caps.cuda_available
    EncoderBackendKind::BackendNvenc
  elsif vram.vendor_supports_vaapi?(vendor_id) && caps.vaapi_available
    EncoderBackendKind::BackendVaapi
  else
    EncoderBackendKind::BackendSoftware
  end
end

# ============================================================================
# Multi-Vendor Host GPU Discovery (DRM renderD* + sysfs VRAM + fallback)
# ============================================================================

pub struct DiscoveredGpu
  gpu_index: UInt32
  name: String
  vendor_id: UInt32
  device_type: UInt32
  pci_bus: String
  render_node: String
  vram_total_mb: UInt64
end

pub def resolve_gpu_index_by_render_node(
  gpus: Array[DiscoveredGpu],
  render_node: Option[String],
  fallback_index: Option[UInt32]
) -> UInt32
  match render_node
  when Some(rn)
    for i in 0_u64...gpus.size
      if gpus[i.to_i64].render_node == rn
        return gpus[i.to_i64].gpu_index
      end
    end
  when None
    ()
  end
  fallback_index ?? 0_u32
end

def parse_hex_u32(s: StrView) -> UInt32
  t = s.trim
  start = if t.starts_with?("0x") || t.starts_with?("0X") then 2 else 0 end
  mut acc: UInt32 = 0_u32
  for i in start...t.byte_len
    b = t[i]
    d: UInt32 = if b >= 48_u8 && b <= 57_u8
      (b - 48_u8).to_u32
    elsif b >= 65_u8 && b <= 70_u8
      (b - 55_u8).to_u32
    elsif b >= 97_u8 && b <= 102_u8
      (b - 87_u8).to_u32
    else
      break
    end
    acc = (acc << 4_u32) | d
  end
  acc
end

def parse_dec_u64(s: StrView) -> UInt64
  t = s.trim
  mut acc: UInt64 = 0_u64
  for i in 0...t.byte_len
    b = t[i]
    break if b < 48_u8 || b > 57_u8
    acc = acc * 10_u64 + (b - 48_u8).to_u64
  end
  acc
end

def vendor_display_name(vendor_id: UInt32) -> String
  if vendor_id == vram.PCI_VENDOR_NVIDIA
    "NVIDIA GPU"
  elsif vendor_id == vram.PCI_VENDOR_AMD
    "AMD Radeon GPU"
  elsif vendor_id == vram.PCI_VENDOR_INTEL
    "Intel GPU"
  else
    "Vulkan GPU"
  end
end

def read_render_node_pci_bus(rnum: Int64) -> String
  match fs.read_string("/sys/class/drm/renderD#{rnum}/device/uevent")
  when Ok(uev)
    match uev.find("PCI_SLOT_NAME=")
    when Some(pos)
      tail = uev.slice_bytes(pos + 14, uev.byte_len)
      end_ln = tail.find_char('\n') ?? tail.byte_len
      tail.slice_bytes(0, end_ln).to_string
    when None
      "0000:00:00.0"
    end
  when Err(_)
    "0000:00:00.0"
  end
end

def probe_render_node_gpu(rnum: Int64) -> Option[DiscoveredGpu]
  node = "/dev/dri/renderD#{rnum}"
  return None if !fs.exists?(node)
  vid = match fs.read_string("/sys/class/drm/renderD#{rnum}/device/vendor")
  when Ok(s)  then parse_hex_u32(s)
  when Err(_) then 0_u32
  end
  sysfs_mb = match fs.read_string("/sys/class/drm/renderD#{rnum}/device/mem_info_vram_total")
  when Ok(vs) then parse_sysfs_vram_mb(parse_dec_u64(vs))
  when Err(_) then 0_u64
  end
  real_vram_mb = if sysfs_mb > 0_u64 then sysfs_mb else 16_384_u64 end
  dev_ty = if sysfs_mb > 0_u64 then classify_drm_device_type(sysfs_mb) else vram.VK_DEV_TYPE_DISCRETE end
  Some(DiscoveredGpu.new(
    gpu_index: 0_u32,
    name: vendor_display_name(vid),
    vendor_id: vid,
    device_type: dev_ty,
    pci_bus: read_render_node_pci_bus(rnum),
    render_node: node,
    vram_total_mb: real_vram_mb
  ))
end

pub def discover_host_gpus -> Array[DiscoveredGpu]
  mut discrete = Array[DiscoveredGpu].new
  mut integrated = Array[DiscoveredGpu].new
  for rnum in 128...136
    match probe_render_node_gpu(rnum)
    when Some(entry)
      if entry.device_type == vram.VK_DEV_TYPE_DISCRETE
        discrete.push!(entry)
      else
        integrated.push!(entry)
      end
    when None
      ()
    end
  end
  # Prioritize discrete GPUs before integrated GPUs so APUs never hijack gpu_index 0
  mut out = Array[DiscoveredGpu].new
  mut idx: UInt32 = 0_u32
  for i in 0_u64...discrete.size
    mut g = discrete[i.to_i64]
    g.gpu_index = idx
    out.push!(g)
    idx += 1_u32
  end
  for j in 0_u64...integrated.size
    mut g = integrated[j.to_i64]
    g.gpu_index = idx
    out.push!(g)
    idx += 1_u32
  end
  if out.size == 0_u64
    out.push!(DiscoveredGpu.new(
      gpu_index: 0_u32,
      name: "InfiniGPU Virtual Device",
      vendor_id: 0_u32,
      device_type: vram.VK_DEV_TYPE_VIRTUAL,
      pci_bus: "0000:00:00.0",
      render_node: "/dev/dri/renderD128",
      vram_total_mb: 8_192_u64
    ))
  end
  out
end
