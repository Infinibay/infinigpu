# InfiniGPU Host — Multi-Vendor GPU Discovery (Vulkan-First + DRM Sysfs Fallback)
# Owns:    RAII `DynLib` dlopen wrapper, dynamic `libvulkan.so.1` GPU/VRAM/PCI discovery, DRM renderD* fallback, encoder selection.
# Flow:    main/host_state/nvenc -> gpu_discovery.{discover_host_gpus, probe_hardware_capabilities}
# Failure: Headless/non-Vulkan hosts degrade cleanly to DRM sysfs -> virtual GPU -> VA-API / software encoder (never panic).
# Debug:   Startup summary prints discovered GPU count, vulkan/nvenc/vaapi flags, vendor IDs, and render nodes.

module InfiniGpuHostGpuDiscovery

import std.core.endian as endian
import std.io.fs as fs
import std.os.ffi as ffi
import vram_budget as vram

extern_spec("gpu_dl")
  def c_dlopen(filename: ffi.CStr, flags: Int32) -> RawPtr as "dlopen"
  def c_dlsym(handle: RawPtr, symbol: ffi.CStr) -> RawPtr as "dlsym"
  def c_dlclose(handle: RawPtr) -> Int32 as "dlclose"
end

pub const RTLD_NOW_LOCAL: Int32 = 2_i32 # RTLD_NOW (0x2) | RTLD_LOCAL (0x0) on Linux

# Vulkan 1.1+ LP64 ABI constants for dynamic `libvulkan.so.1` discovery (0 hard link dep)
const VK_SUCCESS: Int32 = 0_i32
const VK_INCOMPLETE: Int32 = 5_i32
const VK_API_VERSION_1_1: UInt32 = 0x0040_1000_u32
const VK_STYPE_APP_INFO: UInt32 = 0_u32
const VK_STYPE_INST_CREATE: UInt32 = 1_u32
const VK_STYPE_PHYS_DEV_PROPS2: UInt32 = 1_000_059_001_u32
const VK_STYPE_PCI_BUS_INFO_EXT: UInt32 = 1_000_212_000_u32
const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: UInt32 = 1_u32
const VK_MAX_ENUM_GPUS: UInt32 = 16_u32

const VK_SZ_APP_INFO: UInt64 = 48_u64
const VK_SZ_INST_CREATE: UInt64 = 64_u64
const VK_SZ_PHYS_PROPS: UInt64 = 824_u64
const VK_SZ_PHYS_PROPS2: UInt64 = 840_u64
const VK_SZ_PCI_BUS_PROPS: UInt64 = 32_u64
const VK_SZ_MEM_PROPS: UInt64 = 520_u64
const VK_SZ_EXT_PROP: UInt64 = 260_u64
const VK_SZ_PTR: UInt64 = 8_u64
const VK_SZ_MEM_HEAP: UInt64 = 16_u64

const VK_APP_OFF_STYPE: Int64 = 0
const VK_APP_OFF_API_VER: Int64 = 44
const VK_INST_OFF_STYPE: Int64 = 0
const VK_INST_OFF_APP_INFO: Int64 = 24
const VK_PROPS2_OFF_STYPE: Int64 = 0
const VK_PROPS2_OFF_PNEXT: Int64 = 8
const VK_PROPS2_OFF_PROPS: UInt64 = 16_u64
const VK_PROPS_OFF_VENDOR_ID: UInt64 = 8_u64
const VK_PROPS_OFF_DEV_TYPE: UInt64 = 16_u64
const VK_PROPS_OFF_DEV_NAME: UInt64 = 20_u64
const VK_PCI_BUS_OFF_STYPE: Int64 = 0
const VK_PCI_BUS_OFF_DOMAIN: UInt64 = 16_u64
const VK_PCI_BUS_OFF_BUS: UInt64 = 20_u64
const VK_PCI_BUS_OFF_DEVICE: UInt64 = 24_u64
const VK_PCI_BUS_OFF_FUNC: UInt64 = 28_u64
const VK_MEM_OFF_HEAP_COUNT: UInt64 = 260_u64
const VK_MEM_OFF_HEAPS: UInt64 = 264_u64
const VK_MEM_HEAP_OFF_FLAGS: UInt64 = 8_u64

# Verified sysfs/Vulkan VRAM byte-to-MiB parser (`0` when unreadable; otherwise clamped to `[256, 1_048_576]` MiB).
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

# Verified predicate filtering software CPU rasterizers (llvmpipe) out of hardware GPU inventory.
pub verified total def vk_device_is_hardware?(device_type: UInt32) -> res: Bool
  ensures res == (device_type != 4_u32)

  device_type != 4_u32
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

  def sym_ptr(sym: StrView) -> RawPtr
    return Ffi.null if ffi.null?(@handle)
    owned = sym.to_string
    trusted(reason: "dlsym resolves Vulkan symbol on live dlopen handle") do
      gpu_dl.c_dlsym(@handle, owned.as_cstr)
    end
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
# Multi-Vendor Host GPU Discovery (Vulkan-First + DRM renderD* Matching)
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
  when None then ()
  end
  fallback_index ?? 0_u32
end

def hex_nibble(n: UInt32) -> UInt8
  v = n & 0x0F_u32
  if v < 10_u32 then (48_u32 + v).to_u8 else (87_u32 + v).to_u8 end
end

pub def format_pci_bus_bdf(domain: UInt32, bus: UInt32, dev: UInt32, func: UInt32) -> String
  mut s = String.with_capacity(12)
  s.push_byte!(hex_nibble(domain >> 12_u32)); s.push_byte!(hex_nibble(domain >> 8_u32))
  s.push_byte!(hex_nibble(domain >> 4_u32));  s.push_byte!(hex_nibble(domain))
  s.push_byte!(58_u8) # ':'
  s.push_byte!(hex_nibble(bus >> 4_u32));     s.push_byte!(hex_nibble(bus))
  s.push_byte!(58_u8) # ':'
  s.push_byte!(hex_nibble(dev >> 4_u32));     s.push_byte!(hex_nibble(dev))
  s.push_byte!(46_u8) # '.'
  s.push_byte!(hex_nibble(func))
  s
end

def parse_hex_u32(s: StrView) -> UInt32
  t = s.trim
  start = if t.starts_with?("0x") || t.starts_with?("0X") then 2 else 0 end
  mut acc: UInt32 = 0_u32
  for i in start...t.byte_len
    b = t[i]
    d: UInt32 = if b >= 48_u8 && b <= 57_u8 then (b - 48_u8).to_u32
    elsif b >= 65_u8 && b <= 70_u8         then (b - 55_u8).to_u32
    elsif b >= 97_u8 && b <= 102_u8        then (b - 87_u8).to_u32
    else break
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

def write_le32_arr!(mut buf: Array[UInt8], off: Int64, v: UInt32)
  b = endian.write_le_u32(v)
  buf[off] = b[0]; buf[off + 1] = b[1]; buf[off + 2] = b[2]; buf[off + 3] = b[3]
end

def write_le64_arr!(mut buf: Array[UInt8], off: Int64, v: UInt64)
  b = endian.write_le_u64(v)
  for i in 0...8
    buf[off + i] = b[i]
  end
end

def read_cstr_slice(bytes: Bytes, off: UInt64, max_len: UInt64) -> String
  mut s = String.with_capacity(64)
  for i in 0_u64...max_len
    break if off + i >= bytes.size
    b = bytes[(off + i).to_i64]
    break if b == 0_u8
    s.push_byte!(b)
  end
  s
end

def vendor_display_name(vendor_id: UInt32) -> String
  if vendor_id == vram.PCI_VENDOR_NVIDIA then "NVIDIA GPU"
  elsif vendor_id == vram.PCI_VENDOR_AMD then "AMD Radeon GPU"
  elsif vendor_id == vram.PCI_VENDOR_INTEL then "Intel GPU"
  else "Vulkan GPU"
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
    when None then "0000:00:00.0"
    end
  when Err(_) then "0000:00:00.0"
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
  # Conservative fallback when Vulkan is absent and sysfs has no VRAM file (Intel i915/xe)
  real_vram_mb = if sysfs_mb > 0_u64 then sysfs_mb elsif vid == vram.PCI_VENDOR_INTEL then 2_048_u64 else 16_384_u64 end
  dev_ty = if sysfs_mb > 0_u64 then classify_drm_device_type(sysfs_mb) elsif vid == vram.PCI_VENDOR_INTEL then vram.VK_DEV_TYPE_INTEGRATED else vram.VK_DEV_TYPE_DISCRETE end
  Some(DiscoveredGpu.new(
    gpu_index: 0_u32, name: vendor_display_name(vid), vendor_id: vid, device_type: dev_ty,
    pci_bus: read_render_node_pci_bus(rnum), render_node: node, vram_total_mb: real_vram_mb
  ))
end

def scan_drm_render_nodes -> Array[DiscoveredGpu]
  mut nodes = Array[DiscoveredGpu].new
  for rnum in 128...136
    match probe_render_node_gpu(rnum)
    when Some(g) then nodes.push!(g)
    when None    then ()
    end
  end
  nodes
end

struct VkProbeFns
  fn_create_inst: RawPtr
  fn_destroy_inst: RawPtr
  fn_enum_pdevs: RawPtr
  fn_get_props: RawPtr
  fn_get_props2: RawPtr
  fn_get_mem: RawPtr
  fn_enum_exts: RawPtr
end

def vk_pdev_has_pci_bus_ext(fns: VkProbeFns, pdev: RawPtr) -> Bool
  return false if ffi.null?(fns.fn_enum_exts)
  mut cnt_b = Array[UInt8].filled(4_u64, 0_u8)
  rc = trusted(reason: "vkEnumerateDeviceExtensionProperties count query") do
    Ffi.call[Int32](fns.fn_enum_exts, pdev, Ffi.null, cnt_b.as_mut_ptr, Ffi.null)
  end
  return false if rc != VK_SUCCESS && rc != VK_INCOMPLETE
  raw_ec = endian.read_le_u32(cnt_b.as_bytes, 0_u64)
  ec = if raw_ec > 1024_u32 then 1024_u32 else raw_ec end
  return false if ec == 0_u32
  write_le32_arr!(mut cnt_b, 0, ec)
  mut ext_buf = Array[UInt8].filled(ec.to_u64 * VK_SZ_EXT_PROP, 0_u8)
  rc2 = trusted(reason: "vkEnumerateDeviceExtensionProperties list query") do
    Ffi.call[Int32](fns.fn_enum_exts, pdev, Ffi.null, cnt_b.as_mut_ptr, ext_buf.as_mut_ptr)
  end
  return false if rc2 != VK_SUCCESS && rc2 != VK_INCOMPLETE
  got = endian.read_le_u32(cnt_b.as_bytes, 0_u64)
  lim = if got < ec then got else ec end
  eb = ext_buf.as_bytes
  for i in 0_u32...lim
    if read_cstr_slice(eb, i.to_u64 * VK_SZ_EXT_PROP, 256_u64) == "VK_EXT_pci_bus_info"
      return true
    end
  end
  false
end

def match_drm_render_node(
  drm_nodes: Array[DiscoveredGpu],
  mut used_drm: Array[Bool],
  pci_bus: StrView,
  vendor_id: UInt32
) -> (String, String)
  if pci_bus != "0000:00:00.0"
    for i in 0_u64...drm_nodes.size
      idx = i.to_i64
      if drm_nodes[idx].pci_bus == pci_bus
        used_drm[idx] = true
        return (drm_nodes[idx].render_node.clone, pci_bus.to_string)
      end
    end
  end
  for i in 0_u64...drm_nodes.size
    idx = i.to_i64
    if !used_drm[idx] && drm_nodes[idx].vendor_id == vendor_id
      used_drm[idx] = true
      bus = if pci_bus != "0000:00:00.0" then pci_bus.to_string else drm_nodes[idx].pci_bus.clone end
      return (drm_nodes[idx].render_node.clone, bus)
    end
  end
  ("/dev/dri/renderD128", pci_bus.to_string)
end

def probe_single_vk_gpu(
  fns: VkProbeFns,
  pdev_u64: UInt64,
  drm_nodes: Array[DiscoveredGpu],
  mut used_drm: Array[Bool]
) -> Option[DiscoveredGpu]
  return None if pdev_u64 == 0_u64
  pdev = trusted(reason: "cast non-null VkPhysicalDevice handle from vkEnumeratePhysicalDevices") do ffi.u64_to_ptr(pdev_u64) end
  mut props_off: UInt64 = 0_u64
  mut props_buf = Array[UInt8].filled(VK_SZ_PHYS_PROPS2, 0_u8)
  mut pci_bus = "0000:00:00.0"

  if !ffi.null?(fns.fn_get_props2) && vk_pdev_has_pci_bus_ext(fns, pdev)
    mut pci_buf = Array[UInt8].filled(VK_SZ_PCI_BUS_PROPS, 0_u8)
    write_le32_arr!(mut pci_buf, VK_PCI_BUS_OFF_STYPE, VK_STYPE_PCI_BUS_INFO_EXT)
    write_le32_arr!(mut props_buf, VK_PROPS2_OFF_STYPE, VK_STYPE_PHYS_DEV_PROPS2)
    write_le64_arr!(mut props_buf, VK_PROPS2_OFF_PNEXT, ffi.ptr_to_u64(pci_buf.as_mut_ptr))
    trusted(reason: "vkGetPhysicalDeviceProperties2 with chained VkPhysicalDevicePCIBusInfoPropertiesEXT") do
      _ = Ffi.call[Int32](fns.fn_get_props2, pdev, props_buf.as_mut_ptr)
    end
    props_off = VK_PROPS2_OFF_PROPS
    pb_pci = pci_buf.as_bytes
    pci_bus = format_pci_bus_bdf(
      endian.read_le_u32(pb_pci, VK_PCI_BUS_OFF_DOMAIN), endian.read_le_u32(pb_pci, VK_PCI_BUS_OFF_BUS),
      endian.read_le_u32(pb_pci, VK_PCI_BUS_OFF_DEVICE), endian.read_le_u32(pb_pci, VK_PCI_BUS_OFF_FUNC)
    )
  else
    trusted(reason: "vkGetPhysicalDeviceProperties into 824B buffer") do
      _ = Ffi.call[Int32](fns.fn_get_props, pdev, props_buf.as_mut_ptr)
    end
  end

  pb = props_buf.as_bytes
  vid = endian.read_le_u32(pb, props_off + VK_PROPS_OFF_VENDOR_ID)
  dev_ty = endian.read_le_u32(pb, props_off + VK_PROPS_OFF_DEV_TYPE)
  return None if !vk_device_is_hardware?(dev_ty)
  raw_name = read_cstr_slice(pb, props_off + VK_PROPS_OFF_DEV_NAME, 256_u64)
  name = if raw_name.byte_len > 0 then raw_name else vendor_display_name(vid) end

  mut mem_buf = Array[UInt8].filled(VK_SZ_MEM_PROPS, 0_u8)
  trusted(reason: "vkGetPhysicalDeviceMemoryProperties into 520B buffer") do
    _ = Ffi.call[Int32](fns.fn_get_mem, pdev, mem_buf.as_mut_ptr)
  end
  mb = mem_buf.as_bytes
  raw_hcnt = endian.read_le_u32(mb, VK_MEM_OFF_HEAP_COUNT)
  hcnt = if raw_hcnt > 16_u32 then 16_u32 else raw_hcnt end
  mut vram_bytes: UInt64 = 0_u64
  for hi in 0_u32...hcnt
    hoff = VK_MEM_OFF_HEAPS + hi.to_u64 * VK_SZ_MEM_HEAP
    if (endian.read_le_u32(mb, hoff + VK_MEM_HEAP_OFF_FLAGS) & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0_u32
      vram_bytes += endian.read_le_u64(mb, hoff)
    end
  end
  vram_mb = parse_sysfs_vram_mb(vram_bytes)
  eff_vram = if vram_mb > 0_u64 then vram_mb else 4_096_u64 end
  (rnode, final_bus) = match_drm_render_node(drm_nodes, mut used_drm, pci_bus, vid)
  Some(DiscoveredGpu.new(
    gpu_index: 0_u32, name: name, vendor_id: vid, device_type: dev_ty,
    pci_bus: final_bus, render_node: rnode, vram_total_mb: eff_vram
  ))
end

def discover_gpus_via_vulkan(drm_nodes: Array[DiscoveredGpu]) -> Array[DiscoveredGpu]
  mut out = Array[DiscoveredGpu].new
  mut vk_lib = match DynLib.open("libvulkan.so.1")
  when Some(l) then l
  when None    then return out
  end
  fns = VkProbeFns.new(
    fn_create_inst: vk_lib.sym_ptr("vkCreateInstance"),
    fn_destroy_inst: vk_lib.sym_ptr("vkDestroyInstance"),
    fn_enum_pdevs: vk_lib.sym_ptr("vkEnumeratePhysicalDevices"),
    fn_get_props: vk_lib.sym_ptr("vkGetPhysicalDeviceProperties"),
    fn_get_props2: vk_lib.sym_ptr("vkGetPhysicalDeviceProperties2"),
    fn_get_mem: vk_lib.sym_ptr("vkGetPhysicalDeviceMemoryProperties"),
    fn_enum_exts: vk_lib.sym_ptr("vkEnumerateDeviceExtensionProperties")
  )
  if ffi.null?(fns.fn_create_inst) || ffi.null?(fns.fn_destroy_inst) || ffi.null?(fns.fn_enum_pdevs) ||
     ffi.null?(fns.fn_get_props) || ffi.null?(fns.fn_get_mem)
    vk_lib.close!
    return out
  end

  mut app_info = Array[UInt8].filled(VK_SZ_APP_INFO, 0_u8)
  write_le32_arr!(mut app_info, VK_APP_OFF_STYPE, VK_STYPE_APP_INFO)
  write_le32_arr!(mut app_info, VK_APP_OFF_API_VER, VK_API_VERSION_1_1)
  mut inst_info = Array[UInt8].filled(VK_SZ_INST_CREATE, 0_u8)
  write_le32_arr!(mut inst_info, VK_INST_OFF_STYPE, VK_STYPE_INST_CREATE)
  write_le64_arr!(mut inst_info, VK_INST_OFF_APP_INFO, ffi.ptr_to_u64(app_info.as_ptr))
  mut inst_out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateInstance for multi-vendor GPU discovery") do
    Ffi.call[Int32](fns.fn_create_inst, inst_info.as_ptr, Ffi.null, inst_out.as_mut_ptr)
  end
  inst_u64 = endian.read_le_u64(inst_out.as_bytes, 0_u64)
  if rc != VK_SUCCESS || inst_u64 == 0_u64
    vk_lib.close!
    return out
  end
  inst = trusted(reason: "cast non-null VkInstance handle") do ffi.u64_to_ptr(inst_u64) end

  mut cnt_buf = Array[UInt8].filled(4_u64, 0_u8)
  rc_c = trusted(reason: "vkEnumeratePhysicalDevices count query") do
    Ffi.call[Int32](fns.fn_enum_pdevs, inst, cnt_buf.as_mut_ptr, Ffi.null)
  end
  mut dev_cnt = if rc_c == VK_SUCCESS || rc_c == VK_INCOMPLETE then endian.read_le_u32(cnt_buf.as_bytes, 0_u64) else 0_u32 end
  if dev_cnt > VK_MAX_ENUM_GPUS then dev_cnt = VK_MAX_ENUM_GPUS end
  if dev_cnt > 0_u32
    write_le32_arr!(mut cnt_buf, 0, dev_cnt)
    mut pdevs_buf = Array[UInt8].filled(dev_cnt.to_u64 * 8_u64, 0_u8)
    rc_e = trusted(reason: "vkEnumeratePhysicalDevices handle array query") do
      Ffi.call[Int32](fns.fn_enum_pdevs, inst, cnt_buf.as_mut_ptr, pdevs_buf.as_mut_ptr)
    end
    if rc_e == VK_SUCCESS || rc_e == VK_INCOMPLETE
      got = endian.read_le_u32(cnt_buf.as_bytes, 0_u64)
      lim = if got < dev_cnt then got else dev_cnt end
      mut used_drm = Array[Bool].filled(drm_nodes.size, false)
      for i in 0_u32...lim
        p_u64 = endian.read_le_u64(pdevs_buf.as_bytes, i.to_u64 * VK_SZ_PTR)
        match probe_single_vk_gpu(fns, p_u64, drm_nodes, mut used_drm)
        when Some(g) then out.push!(g)
        when None    then ()
        end
      end
    end
  end

  trusted(reason: "vkDestroyInstance after GPU discovery") do
    _ = Ffi.call[Int32](fns.fn_destroy_inst, inst, Ffi.null)
  end
  vk_lib.close!
  out
end

def rank_and_index_gpus(raw: Array[DiscoveredGpu]) -> Array[DiscoveredGpu]
  mut out = Array[DiscoveredGpu].new
  mut idx: UInt32 = 0_u32
  for target_rank in 0_u8...5_u8
    for i in 0_u64...raw.size
      if vram.device_type_rank(raw[i.to_i64].device_type) == target_rank
        mut g = raw[i.to_i64]
        g.gpu_index = idx
        out.push!(g)
        idx += 1_u32
      end
    end
  end
  out
end

pub def discover_host_gpus -> Array[DiscoveredGpu]
  drm_nodes = scan_drm_render_nodes
  vk_gpus = discover_gpus_via_vulkan(drm_nodes)
  raw = if vk_gpus.size > 0_u64 then vk_gpus else drm_nodes end
  mut out = rank_and_index_gpus(raw)
  if out.size == 0_u64
    out.push!(DiscoveredGpu.new(
      gpu_index: 0_u32, name: "InfiniGPU Virtual Device", vendor_id: 0_u32,
      device_type: vram.VK_DEV_TYPE_VIRTUAL, pci_bus: "0000:00:00.0",
      render_node: "/dev/dri/renderD128", vram_total_mb: 8_192_u64
    ))
  end
  out
end
