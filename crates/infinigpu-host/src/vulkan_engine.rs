use crate::vk_dispatcher::{
    query_physical_device_format_properties, query_physical_device_info, request_context_id,
    DirectPresentCallback, VkContextState,
};
use ash::vk;
use infinigpu_proto::vk_rpc::{VkRpcReq, VkRpcResp};
use infinigpu_proto::{
    now_us, GpuRpcRequest, GpuRpcResponse, GpuTelemetryEntry, PhysicalDeviceInfo, VramReclaimAck,
    VramReclaimRequest,
};
use log::{info, warn};
use std::collections::{HashMap, HashSet};
use std::ffi::CStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

pub const DEFAULT_HOST_VRAM_RESERVE_MB: u64 = 1024;
pub const DEFAULT_VRAM_MIN_MB: u64 = 2048;
pub const DEFAULT_VRAM_MAX_MB: u64 = 8192;
const MIN_VRAM_FLOOR_MB: u64 = 64;
const RECLAIM_ACK_TIMEOUT: Duration = Duration::from_millis(200);

/// Callback used by `VulkanEngine` to push a `VramReclaimRequest` to a live donor TCP connection.
pub type ReclaimNotifier = Arc<dyn Fn(VramReclaimRequest) -> bool + Send + Sync>;

/// Valid SPIR-V 1.0 compute shader compiled via `glslc --target-env=vulkan1.0 -O`:
/// ```glsl
/// #version 450
/// layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
/// layout(std430, set = 0, binding = 0) buffer DataBuf { float values[]; } buf;
/// layout(push_constant) uniform Params { uint count; float multiplier; } params;
/// void main() {
///     uint idx = gl_GlobalInvocationID.x;
///     if (idx < params.count) {
///         buf.values[idx] = buf.values[idx] * params.multiplier + 1.0;
///     }
/// }
/// ```
pub(crate) const COMPUTE_VERIFY_SPV: &[u32] = &[
    0x07230203, 0x00010000, 0x000d000b, 0x00000032, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00060010, 0x00000004,
    0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00040047, 0x0000000b, 0x0000000b, 0x0000001c,
    0x00030047, 0x00000012, 0x00000002, 0x00050048, 0x00000012, 0x00000000, 0x00000023, 0x00000000,
    0x00050048, 0x00000012, 0x00000001, 0x00000023, 0x00000004, 0x00040047, 0x0000001e, 0x00000006,
    0x00000004, 0x00030047, 0x0000001f, 0x00000003, 0x00050048, 0x0000001f, 0x00000000, 0x00000023,
    0x00000000, 0x00040047, 0x00000021, 0x00000021, 0x00000000, 0x00040047, 0x00000021, 0x00000022,
    0x00000000, 0x00040047, 0x00000031, 0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017, 0x00000009,
    0x00000006, 0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a,
    0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d,
    0x00000001, 0x00000006, 0x00030016, 0x00000011, 0x00000020, 0x0004001e, 0x00000012, 0x00000006,
    0x00000011, 0x00040020, 0x00000013, 0x00000009, 0x00000012, 0x0004003b, 0x00000013, 0x00000014,
    0x00000009, 0x00040015, 0x00000015, 0x00000020, 0x00000001, 0x0004002b, 0x00000015, 0x00000016,
    0x00000000, 0x00040020, 0x00000017, 0x00000009, 0x00000006, 0x00020014, 0x0000001a, 0x0003001d,
    0x0000001e, 0x00000011, 0x0003001e, 0x0000001f, 0x0000001e, 0x00040020, 0x00000020, 0x00000002,
    0x0000001f, 0x0004003b, 0x00000020, 0x00000021, 0x00000002, 0x00040020, 0x00000024, 0x00000002,
    0x00000011, 0x0004002b, 0x00000015, 0x00000027, 0x00000001, 0x00040020, 0x00000028, 0x00000009,
    0x00000011, 0x0004002b, 0x00000011, 0x0000002c, 0x3f800000, 0x0004002b, 0x00000006, 0x0000002f,
    0x00000040, 0x0004002b, 0x00000006, 0x00000030, 0x00000001, 0x0006002c, 0x00000009, 0x00000031,
    0x0000002f, 0x00000030, 0x00000030, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d,
    0x00000006, 0x0000000f, 0x0000000e, 0x00050041, 0x00000017, 0x00000018, 0x00000014, 0x00000016,
    0x0004003d, 0x00000006, 0x00000019, 0x00000018, 0x000500b0, 0x0000001a, 0x0000001b, 0x0000000f,
    0x00000019, 0x000300f7, 0x0000001d, 0x00000000, 0x000400fa, 0x0000001b, 0x0000001c, 0x0000001d,
    0x000200f8, 0x0000001c, 0x00060041, 0x00000024, 0x00000025, 0x00000021, 0x00000016, 0x0000000f,
    0x0004003d, 0x00000011, 0x00000026, 0x00000025, 0x00050041, 0x00000028, 0x00000029, 0x00000014,
    0x00000027, 0x0004003d, 0x00000011, 0x0000002a, 0x00000029, 0x00050085, 0x00000011, 0x0000002b,
    0x00000026, 0x0000002a, 0x00050081, 0x00000011, 0x0000002d, 0x0000002b, 0x0000002c, 0x0003003e,
    0x00000025, 0x0000002d, 0x000200f9, 0x0000001d, 0x000200f8, 0x0000001d, 0x000100fd, 0x00010038,
];

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("failed to load Vulkan library: {0}")]
    VulkanLoad(String),
    #[error("Vulkan error: {0:?}")]
    Vk(#[from] vk::Result),
    #[error("no suitable Vulkan GPU found")]
    NoGpuFound,
    #[error("invalid GPU index: {0}")]
    InvalidGpu(u32),
    #[error("GPU {0} is at max VM capacity ({1})")]
    GpuCapacityReached(u32, u32),
    #[error("insufficient guaranteed VRAM on GPU {gpu_index}: requested min {requested_min_mb} MiB, available {available_min_mb}/{usable_vram_mb} MiB")]
    InsufficientVram {
        gpu_index: u32,
        requested_min_mb: u64,
        available_min_mb: u64,
        usable_vram_mb: u64,
    },
    #[error("context not found: {0}")]
    ContextNotFound(u64),
    #[error("permission denied: {0}")]
    PermissionDenied(String),
    #[error("buffer not found: {0}")]
    BufferNotFound(u64),
    #[error("VRAM quota exceeded: requested {requested} bytes, used {used}/{quota} bytes")]
    VramQuotaExceeded {
        requested: u64,
        used: u64,
        quota: u64,
    },
    #[error("out of bounds buffer access")]
    OutOfBounds,
    #[error("compute verification mismatch: expected {expected}, got {actual}")]
    ComputeMismatch { expected: f64, actual: f64 },
    #[error("internal error: {0}")]
    Internal(String),
}

impl EngineError {
    pub fn vk_result_code(&self) -> i32 {
        match self {
            EngineError::Vk(r) => r.as_raw(),
            EngineError::VramQuotaExceeded { .. } | EngineError::InsufficientVram { .. } => {
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw()
            }
            EngineError::GpuCapacityReached(_, _) => vk::Result::ERROR_TOO_MANY_OBJECTS.as_raw(),
            EngineError::InvalidGpu(_)
            | EngineError::ContextNotFound(_)
            | EngineError::PermissionDenied(_)
            | EngineError::BufferNotFound(_) => vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
            _ => vk::Result::ERROR_UNKNOWN.as_raw(),
        }
    }
}

#[derive(Debug, Clone)]
struct NvidiaSmiRow {
    pci_bus_norm: String,
    pci_bus_raw: String,
    vram_total_mb: u64,
    vram_used_mb: u64,
    utilization_pct: u32,
    temperature_c: u32,
}

const PCI_VENDOR_NVIDIA: u32 = 0x10DE;
const PCI_VENDOR_AMD: u32 = 0x1002;
const PCI_VENDOR_INTEL: u32 = 0x8086;

const SMALL_VRAM_GPU_THRESHOLD_MB: u64 = 4096;

/// Caps `host_vram_reserve_mb` proportionally (`reserve.min(vram_total_mb / 4)`) on small-VRAM
/// GPUs (<= 4 GiB iGPUs/APUs) so they retain usable capacity instead of being starved, while
/// honoring explicit operator reserves on larger GPUs.
fn effective_host_vram_reserve_mb(vram_total_mb: u64, configured_reserve_mb: u64) -> u64 {
    if vram_total_mb <= SMALL_VRAM_GPU_THRESHOLD_MB {
        configured_reserve_mb.min(vram_total_mb / 4)
    } else {
        configured_reserve_mb.min(vram_total_mb.saturating_sub(MIN_VRAM_FLOOR_MB))
    }
}

/// Computes the effective guaranteed minimum VRAM for an admission request on a GPU with
/// `usable_vram_mb`. Explicit requests (`Some(min)`) are honored verbatim; unrequested
/// defaults (`None`) clamp `DEFAULT_VRAM_MIN_MB` to `usable_vram_mb` so small GPUs aren't rejected.
fn effective_session_min_vram_mb(requested_min_mb: Option<u64>, usable_vram_mb: u64) -> u64 {
    match requested_min_mb {
        Some(explicit) => explicit,
        None => DEFAULT_VRAM_MIN_MB.min(usable_vram_mb.max(MIN_VRAM_FLOOR_MB)),
    }
}

/// Deterministic device-type priority matching `helios-host`:
/// Discrete -> Integrated -> Virtual -> Other -> CPU.
fn device_type_rank(dt: vk::PhysicalDeviceType) -> u8 {
    match dt {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::OTHER => 3,
        vk::PhysicalDeviceType::CPU => 4,
        _ => 5,
    }
}

/// Matches a Vulkan physical device against `nvidia-smi` telemetry rows.
/// Strictly gated on `vendor_id == 0x10DE` and normalized PCI bus ID match so non-NVIDIA GPUs
/// on hybrid systems never inherit NVIDIA VRAM/utilization/temperature telemetry.
fn match_nvidia_smi_row<'a>(
    vendor_id: u32,
    pci_bus_norm: Option<&str>,
    smi_rows: &'a [NvidiaSmiRow],
) -> Option<&'a NvidiaSmiRow> {
    if vendor_id != PCI_VENDOR_NVIDIA {
        return None;
    }
    let bus = pci_bus_norm?;
    let norm = normalize_pci_bus(bus);
    smi_rows.iter().find(|r| r.pci_bus_norm == norm)
}

#[derive(Debug, Clone)]
pub struct ManagedGpu {
    pub gpu_index: u32,
    pub physical_device: vk::PhysicalDevice,
    pub compute_queue_family: u32,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub has_memory_budget: bool,
    pub info: PhysicalDeviceInfo,
}

struct AllocatedBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size_bytes: u64,
    _usage: u32,
}

#[derive(Debug, Clone)]
pub struct SessionGpuAllocation {
    pub lease_id: u64,
    pub info: PhysicalDeviceInfo,
    pub vram_min_mb: u64,
    pub vram_max_mb: u64,
    pub vram_current_mb: u64,
}

#[derive(Debug, Clone)]
pub struct VramAdjustment {
    pub context_id: u64,
    pub min_mb: u64,
    pub max_mb: u64,
    pub current_mb: u64,
    pub granted_mb: u64,
    pub reclaimed_from_peers_mb: u64,
    pub reason: String,
}

struct SessionLease {
    gpu_index: u32,
    vram_min_mb: u64,
    _vram_max_mb: u64,
    vram_current_mb: u64,
}

struct GpuContext {
    context_id: u64,
    session_lease_id: Option<u64>,
    gpu_index: u32,
    gpu_name: String,
    vram_min_mb: u64,
    vram_max_mb: u64,
    vram_current_mb: u64,
    vram_quota_bytes: u64,
    allocated_bytes: u64,
    last_activity_us: u64,
    device: ash::Device,
    compute_queue: vk::Queue,
    command_pool: vk::CommandPool,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    shader_module: vk::ShaderModule,
    compute_pipeline: vk::Pipeline,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    buffers: HashMap<u64, AllocatedBuffer>,
    next_buffer_id: u64,
    vk_state: Option<Box<VkContextState>>,
}

impl GpuContext {
    fn destroy_all(&mut self) {
        if let Some(mut vk_state) = self.vk_state.take() {
            let freed = vk_state.destroy();
            self.allocated_bytes = self.allocated_bytes.saturating_sub(freed);
        }
        unsafe {
            let _ = self.device.device_wait_idle();
            for (_, buf) in self.buffers.drain() {
                self.device.destroy_buffer(buf.buffer, None);
                self.device.free_memory(buf.memory, None);
            }
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_pipeline(self.compute_pipeline, None);
            self.device.destroy_shader_module(self.shader_module, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
        }
    }
}

struct EngineState {
    contexts: HashMap<u64, Arc<Mutex<GpuContext>>>,
    /// Active session-level VRAM leases (superseded once a session creates a GpuContext).
    session_leases: HashMap<u64, SessionLease>,
    /// Live TCP donor notification callbacks keyed by `context_id`.
    reclaim_notifiers: HashMap<u64, ReclaimNotifier>,
    /// In-flight cooperative reclaim waiters keyed by donor `context_id`.
    pending_reclaims: HashMap<u64, mpsc::Sender<VramReclaimAck>>,
}

impl EngineState {
    /// Returns `(vram_reserved_min_mb, vram_allocated_current_mb, active_vms)` for `gpu_index`.
    /// Any `SessionLease` that already owns at least one `GpuContext` on the GPU is not double-counted.
    fn gpu_vram_accounting(&self, gpu_index: u32, ignore_lease_id: Option<u64>) -> (u64, u64, u32) {
        let mut linked_leases: HashSet<u64> = HashSet::new();
        let mut reserved_min_mb: u64 = 0;
        let mut allocated_current_mb: u64 = 0;
        let mut ctx_count: u32 = 0;

        for ctx_arc in self.contexts.values() {
            let Ok(ctx) = ctx_arc.lock() else { continue };
            if ctx.gpu_index == gpu_index {
                reserved_min_mb = reserved_min_mb.saturating_add(ctx.vram_min_mb);
                allocated_current_mb = allocated_current_mb.saturating_add(ctx.vram_current_mb);
                ctx_count += 1;
                if let Some(lid) = ctx.session_lease_id {
                    linked_leases.insert(lid);
                }
            }
        }

        let mut unlinked_sessions: u32 = 0;
        for (&lid, lease) in &self.session_leases {
            if lease.gpu_index != gpu_index {
                continue;
            }
            if Some(lid) == ignore_lease_id || linked_leases.contains(&lid) {
                continue;
            }
            reserved_min_mb = reserved_min_mb.saturating_add(lease.vram_min_mb);
            allocated_current_mb = allocated_current_mb.saturating_add(lease.vram_current_mb);
            unlinked_sessions += 1;
        }

        (
            reserved_min_mb,
            allocated_current_mb,
            ctx_count.saturating_add(unlinked_sessions),
        )
    }
}

pub struct VulkanEngine {
    _entry: ash::Entry,
    instance: ash::Instance,
    gpus: Vec<ManagedGpu>,
    host_vram_reserve_mb: u64,
    next_context_id: AtomicU64,
    next_lease_id: AtomicU64,
    state: Mutex<EngineState>,
}

unsafe impl Send for VulkanEngine {}
unsafe impl Sync for VulkanEngine {}

impl Drop for VulkanEngine {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            for (_, ctx_arc) in st.contexts.drain() {
                if let Ok(mut ctx) = ctx_arc.lock() {
                    ctx.destroy_all();
                }
            }
        }
        unsafe {
            self.instance.destroy_instance(None);
        }
    }
}

impl VulkanEngine {
    pub fn new(host_vram_reserve_mb: u64) -> Result<Self, EngineError> {
        let entry =
            unsafe { ash::Entry::load() }.map_err(|e| EngineError::VulkanLoad(e.to_string()))?;

        let app_name = c"infinigpu-host";
        let engine_name = c"InfiniGPU";
        let loader_version = unsafe { entry.try_enumerate_instance_version() }
            .ok()
            .flatten()
            .unwrap_or(vk::API_VERSION_1_2);
        let api_version = if loader_version >= vk::API_VERSION_1_3 {
            vk::API_VERSION_1_3
        } else {
            vk::API_VERSION_1_2
        };

        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(api_version);

        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&create_info, None)? };

        let phys_devices = unsafe { instance.enumerate_physical_devices()? };
        if phys_devices.is_empty() {
            return Err(EngineError::NoGpuFound);
        }

        let smi_rows = query_nvidia_smi();
        let drm_map = discover_drm_render_nodes();

        // Collect all physical devices with metadata.
        struct Candidate {
            pdev: vk::PhysicalDevice,
            props: vk::PhysicalDeviceProperties,
            mem_props: vk::PhysicalDeviceMemoryProperties,
            compute_family: u32,
            pci_bus_norm: Option<String>,
            has_memory_budget: bool,
            name: String,
            is_cpu: bool,
        }

        let mut candidates = Vec::new();
        for pdev in phys_devices {
            let props = unsafe { instance.get_physical_device_properties(pdev) };
            let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
            let queue_families =
                unsafe { instance.get_physical_device_queue_family_properties(pdev) };
            let compute_family =
                match queue_families.iter().enumerate().find(|(_, q)| {
                    q.queue_flags.contains(vk::QueueFlags::COMPUTE) && q.queue_count > 0
                }) {
                    Some((idx, _)) => idx as u32,
                    None => continue,
                };

            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            let is_cpu = props.device_type == vk::PhysicalDeviceType::CPU
                || name.to_ascii_lowercase().contains("llvmpipe")
                || name.to_ascii_lowercase().contains("lavapipe");

            let (pci_bus_norm, has_memory_budget) = query_vk_device_ext_info(&instance, pdev);

            candidates.push(Candidate {
                pdev,
                props,
                mem_props,
                compute_family,
                pci_bus_norm,
                has_memory_budget,
                name,
                is_cpu,
            });
        }

        let has_hardware_gpu = candidates.iter().any(|c| !c.is_cpu);
        let mut filtered: Vec<Candidate> = if has_hardware_gpu {
            candidates.into_iter().filter(|c| !c.is_cpu).collect()
        } else {
            candidates
        };

        if filtered.is_empty() {
            return Err(EngineError::NoGpuFound);
        }

        // Deterministic ordering matching helios-host: Discrete -> Integrated -> Other, ascending PCI bus.
        filtered.sort_by(|a, b| {
            device_type_rank(a.props.device_type)
                .cmp(&device_type_rank(b.props.device_type))
                .then_with(|| {
                    a.pci_bus_norm
                        .as_deref()
                        .unwrap_or("zzzz")
                        .cmp(b.pci_bus_norm.as_deref().unwrap_or("zzzz"))
                })
                .then_with(|| a.name.cmp(&b.name))
        });

        let mut gpus = Vec::with_capacity(filtered.len());
        for (idx, cand) in filtered.into_iter().enumerate() {
            let gpu_index = idx as u32;

            // Match nvidia-smi strictly on NVIDIA vendor_id (0x10DE) and normalized PCI bus ID.
            let smi_match =
                match_nvidia_smi_row(cand.props.vendor_id, cand.pci_bus_norm.as_deref(), &smi_rows);

            let pci_bus_norm = cand
                .pci_bus_norm
                .clone()
                .or_else(|| smi_match.map(|r| r.pci_bus_norm.clone()))
                .unwrap_or_else(|| format!("0000:{:02x}:00.0", idx));

            let pci_bus_display = smi_match
                .map(|r| r.pci_bus_raw.clone())
                .unwrap_or_else(|| pci_bus_norm.clone());

            let render_node = drm_map
                .get(&pci_bus_norm)
                .cloned()
                .unwrap_or_else(|| format!("/dev/dri/renderD{}", 128 + idx));

            let vk_vram_mb = compute_device_local_vram_mb(&cand.mem_props);
            let amd_vram_total_mb = if cand.props.vendor_id == PCI_VENDOR_AMD {
                sysfs_gpu_device_dir(&render_node, &pci_bus_norm)
                    .and_then(|d| read_amd_sysfs_telemetry(&d).vram_total_mb)
                    .filter(|&m| m > 0)
            } else {
                None
            };
            let vram_total_mb = smi_match
                .map(|r| r.vram_total_mb)
                .filter(|&m| m > 0)
                .or(amd_vram_total_mb)
                .unwrap_or(vk_vram_mb);
            let reserve_mb = effective_host_vram_reserve_mb(vram_total_mb, host_vram_reserve_mb);
            let usable_vram_mb = vram_total_mb.saturating_sub(reserve_mb);
            let vram_quota_mb = DEFAULT_VRAM_MIN_MB.min(usable_vram_mb.max(MIN_VRAM_FLOOR_MB));

            let info = PhysicalDeviceInfo {
                gpu_index,
                device_name: cand.name.clone(),
                vendor_id: cand.props.vendor_id,
                device_id: cand.props.device_id,
                api_version: cand.props.api_version,
                driver_version: cand.props.driver_version,
                device_type: cand.props.device_type.as_raw() as u32,
                vram_total_mb,
                vram_quota_mb,
                pci_bus: pci_bus_display,
                render_node: render_node.clone(),
                supports_vulkan: true,
                supports_opengl_zink: true,
                supports_directx_dxvk: true,
            };

            info!(
                "Enumerated GPU {}: {} (vendor=0x{:04x}, VRAM={} MiB, reserve={} MiB, PCI={}, DRM={}, compute_qf={})",
                gpu_index,
                cand.name,
                cand.props.vendor_id,
                vram_total_mb,
                reserve_mb,
                info.pci_bus,
                render_node,
                cand.compute_family
            );

            gpus.push(ManagedGpu {
                gpu_index,
                physical_device: cand.pdev,
                compute_queue_family: cand.compute_family,
                memory_properties: cand.mem_props,
                has_memory_budget: cand.has_memory_budget,
                info,
            });
        }

        Ok(Self {
            _entry: entry,
            instance,
            gpus,
            host_vram_reserve_mb,
            next_context_id: AtomicU64::new(1),
            next_lease_id: AtomicU64::new(1),
            state: Mutex::new(EngineState {
                contexts: HashMap::new(),
                session_leases: HashMap::new(),
                reclaim_notifiers: HashMap::new(),
                pending_reclaims: HashMap::new(),
            }),
        })
    }

    pub fn gpu_count(&self) -> usize {
        self.gpus.len()
    }

    pub fn host_vram_reserve_mb(&self) -> u64 {
        self.host_vram_reserve_mb
    }

    pub fn usable_vram_mb(&self, gpu_index: u32) -> u64 {
        self.gpus
            .get(gpu_index as usize)
            .map(|g| {
                let reserve =
                    effective_host_vram_reserve_mb(g.info.vram_total_mb, self.host_vram_reserve_mb);
                g.info.vram_total_mb.saturating_sub(reserve)
            })
            .unwrap_or(0)
    }

    pub fn enumerate_devices(&self) -> Vec<PhysicalDeviceInfo> {
        self.gpus.iter().map(|g| g.info.clone()).collect()
    }

    pub fn get_gpu_info(&self, gpu_index: u32) -> Option<PhysicalDeviceInfo> {
        self.gpus.get(gpu_index as usize).map(|g| g.info.clone())
    }

    /// Returns the PCI bus address (e.g. `"0000:21:00.0"`) for `gpu_index`, used by HPRS to
    /// match CUDA devices to Vulkan physical devices safely on multi-GPU hosts.
    pub fn gpu_pci_bus(&self, gpu_index: u32) -> Option<String> {
        self.gpus
            .get(gpu_index as usize)
            .map(|g| g.info.pci_bus.clone())
            .filter(|s| !s.is_empty())
    }

    pub fn register_reclaim_notifier(&self, context_id: u64, notifier: ReclaimNotifier) {
        if let Ok(mut st) = self.state.lock() {
            st.reclaim_notifiers.insert(context_id, notifier);
        }
    }

    pub fn unregister_reclaim_notifier(&self, context_id: u64) {
        if let Ok(mut st) = self.state.lock() {
            st.reclaim_notifiers.remove(&context_id);
            st.pending_reclaims.remove(&context_id);
        }
    }

    /// Processes a `VramReclaimAck` from a donor VM, updating its soft-cap (never below `min_mb`)
    /// and waking up any blocked requester waiting for this donor.
    pub fn handle_reclaim_ack(&self, ack: VramReclaimAck) {
        let _ = self.handle_reclaim_ack_for_session(ack, None);
    }

    /// Session-scoped `VramReclaimAck` handler enforcing `context.session_lease_id == session_lease_id`
    /// when `session_lease_id` is `Some`. Returns `true` if the ACK was accepted.
    pub fn handle_reclaim_ack_for_session(
        &self,
        ack: VramReclaimAck,
        session_lease_id: Option<u64>,
    ) -> bool {
        if let Ok(mut st) = self.state.lock() {
            let Some(ctx_arc) = st.contexts.get(&ack.context_id) else {
                return false;
            };
            if let Ok(mut ctx) = ctx_arc.lock() {
                if let Some(lid) = session_lease_id {
                    if ctx.session_lease_id != Some(lid) {
                        warn!(
                            "Rejected cross-tenant VramReclaimAck for ctx={} from lease={}",
                            ack.context_id, lid
                        );
                        return false;
                    }
                }
                let new_current = ack
                    .new_current_mb
                    .clamp(ctx.vram_min_mb, ctx.vram_current_mb);
                ctx.vram_current_mb = new_current;
                ctx.vram_quota_bytes = new_current.saturating_mul(1024 * 1024);
            } else {
                return false;
            }
            if let Some(tx) = st.pending_reclaims.remove(&ack.context_id) {
                let _ = tx.send(ack);
            }
            return true;
        }
        false
    }

    /// Returns the live effective VRAM soft-cap (in MiB) for a session lease,
    /// checking its active contexts first and falling back to the session lease record.
    pub fn session_current_vram_mb(&self, lease_id: u64) -> Option<u64> {
        let st = self.state.lock().ok()?;
        let mut ctx_max: Option<u64> = None;
        for ctx_arc in st.contexts.values() {
            if let Ok(ctx) = ctx_arc.lock() {
                if ctx.session_lease_id == Some(lease_id) {
                    ctx_max =
                        Some(ctx_max.map_or(ctx.vram_current_mb, |m| m.max(ctx.vram_current_mb)));
                }
            }
        }
        ctx_max.or_else(|| st.session_leases.get(&lease_id).map(|l| l.vram_current_mb))
    }

    /// Returns `(min_mb, max_mb, current_mb)` for a live context.
    pub fn get_context_vram(&self, context_id: u64) -> Option<(u64, u64, u64)> {
        self.state.lock().ok().and_then(|st| {
            st.contexts.get(&context_id).and_then(|c| {
                c.lock()
                    .ok()
                    .map(|g| (g.vram_min_mb, g.vram_max_mb, g.vram_current_mb))
            })
        })
    }

    /// Reclaims up to `needed_mb` from bursted peer contexts on `gpu_index` (excluding `exclude_ctx_id`),
    /// sending `VramReclaimRequest` to live TCP donors, waiting up to 200ms for `VramReclaimAck`,
    /// and applying cooperative soft-cap reclaim down to each donor's `min_mb` (never below `min_mb`).
    /// Returns the total MiB reclaimed from peers.
    fn reclaim_from_peers(
        &self,
        gpu_index: u32,
        exclude_ctx_id: Option<u64>,
        needed_mb: u64,
        urgency: u8,
    ) -> Result<u64, EngineError> {
        if needed_mb == 0 {
            return Ok(0);
        }

        struct PlannedDonor {
            context_id: u64,
            initial_current_mb: u64,
            target_mb: u64,
            req: VramReclaimRequest,
            notifier: Option<ReclaimNotifier>,
            ack_rx: Option<mpsc::Receiver<VramReclaimAck>>,
        }

        let mut plan: Vec<PlannedDonor> = Vec::new();
        {
            let mut st = self
                .state
                .lock()
                .map_err(|_| EngineError::Internal("lock poisoned".into()))?;

            // Gather donor contexts with excess above min_mb:
            // ordered by largest excess descending, then oldest last_activity_us ascending.
            let mut donors: Vec<(u64, u64, u64, u64, u64)> = st
                .contexts
                .values()
                .filter_map(|c_arc| {
                    let c = c_arc.lock().ok()?;
                    if c.gpu_index == gpu_index
                        && Some(c.context_id) != exclude_ctx_id
                        && c.vram_current_mb > c.vram_min_mb
                    {
                        Some((
                            c.context_id,
                            c.vram_current_mb - c.vram_min_mb,
                            c.last_activity_us,
                            c.vram_current_mb,
                            c.vram_min_mb,
                        ))
                    } else {
                        None
                    }
                })
                .collect();

            donors.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

            let mut remaining = needed_mb;
            for (donor_id, excess, _last_act, cur_mb, min_mb) in donors {
                if remaining == 0 {
                    break;
                }
                let ask = excess.min(remaining);
                let target_mb = cur_mb.saturating_sub(ask).max(min_mb);
                let req = VramReclaimRequest {
                    context_id: donor_id,
                    current_mb: cur_mb,
                    target_mb,
                    reclaim_mb: ask,
                    urgency,
                };
                let notifier = st.reclaim_notifiers.get(&donor_id).cloned();
                let ack_rx = if notifier.is_some() {
                    let (tx, rx) = mpsc::channel();
                    st.pending_reclaims.insert(donor_id, tx);
                    Some(rx)
                } else {
                    None
                };
                plan.push(PlannedDonor {
                    context_id: donor_id,
                    initial_current_mb: cur_mb,
                    target_mb,
                    req,
                    notifier,
                    ack_rx,
                });
                remaining = remaining.saturating_sub(ask);
            }
        }

        if plan.is_empty() {
            return Ok(0);
        }

        // Notify live TCP donors outside the EngineState lock.
        let mut notified_rxs: Vec<(u64, mpsc::Receiver<VramReclaimAck>)> = Vec::new();
        for donor in &mut plan {
            if let Some(notifier) = donor.notifier.take() {
                if notifier(donor.req.clone()) {
                    if let Some(rx) = donor.ack_rx.take() {
                        notified_rxs.push((donor.context_id, rx));
                    }
                }
            }
        }

        // Wait briefly (up to RECLAIM_ACK_TIMEOUT total) for live donors to ACK.
        if !notified_rxs.is_empty() {
            let deadline = Instant::now() + RECLAIM_ACK_TIMEOUT;
            for (_donor_id, rx) in notified_rxs {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let _ = rx.recv_timeout(rem);
            }
        }

        // Finalize cooperative soft-cap reclaim (never below min_mb).
        let mut st = self
            .state
            .lock()
            .map_err(|_| EngineError::Internal("lock poisoned".into()))?;

        let mut total_reclaimed: u64 = 0;
        for donor in &plan {
            st.pending_reclaims.remove(&donor.context_id);
            if let Some(ctx_arc) = st.contexts.get(&donor.context_id) {
                if let Ok(mut ctx) = ctx_arc.lock() {
                    let floor_target = donor.target_mb.max(ctx.vram_min_mb);
                    if ctx.vram_current_mb > floor_target {
                        ctx.vram_current_mb = floor_target;
                        ctx.vram_quota_bytes = ctx.vram_current_mb.saturating_mul(1024 * 1024);
                    }
                    let released = donor.initial_current_mb.saturating_sub(ctx.vram_current_mb);
                    total_reclaimed = total_reclaimed.saturating_add(released);
                }
            } else {
                // Donor disconnected/destroyed its context while reclaiming, freeing all its VRAM.
                let released = donor.initial_current_mb.saturating_sub(donor.target_mb);
                total_reclaimed = total_reclaimed.saturating_add(released);
            }
        }

        Ok(total_reclaimed)
    }

    /// Assigns a GPU to a connecting VM/Viewer session using VRAM-guaranteed elastic admission.
    /// Prefers the GPU with the lowest `vram_reserved_min_mb / usable_vram_mb` ratio,
    /// breaking ties by highest `vram_burst_free_mb`.
    pub fn acquire_session_gpu(
        &self,
        preferred_gpu: Option<u32>,
        vram_min_mb: Option<u64>,
        vram_max_mb: Option<u64>,
    ) -> Result<SessionGpuAllocation, EngineError> {
        let req_max = vram_max_mb.unwrap_or(DEFAULT_VRAM_MAX_MB);

        let chosen_idx = {
            let st = self
                .state
                .lock()
                .map_err(|_| EngineError::Internal("lock poisoned".into()))?;

            let fits_on = |gpu_idx: u32| -> Option<(u64, u64, u64)> {
                let usable = self.usable_vram_mb(gpu_idx);
                let eff_min = effective_session_min_vram_mb(vram_min_mb, usable);
                let (reserved_min, alloc_cur, _) = st.gpu_vram_accounting(gpu_idx, None);
                if reserved_min.saturating_add(eff_min) <= usable {
                    let burst_free = usable.saturating_sub(alloc_cur);
                    Some((reserved_min, usable, burst_free))
                } else {
                    None
                }
            };

            if let Some(pref) = preferred_gpu {
                if self.gpus.get(pref as usize).is_some() && fits_on(pref).is_some() {
                    pref
                } else {
                    self.pick_least_loaded_gpu(&st, vram_min_mb, preferred_gpu)?
                }
            } else {
                self.pick_least_loaded_gpu(&st, vram_min_mb, None)?
            }
        };

        let chosen_usable = self.usable_vram_mb(chosen_idx);
        let req_min = effective_session_min_vram_mb(vram_min_mb, chosen_usable);

        // If bursted peers currently occupy more than usable - req_min, reclaim excess first.
        let need_reclaim = {
            let st = self
                .state
                .lock()
                .map_err(|_| EngineError::Internal("lock poisoned".into()))?;
            let usable = self.usable_vram_mb(chosen_idx);
            let (_, alloc_cur, _) = st.gpu_vram_accounting(chosen_idx, None);
            alloc_cur.saturating_add(req_min).saturating_sub(usable)
        };
        if need_reclaim > 0 {
            let _ = self.reclaim_from_peers(chosen_idx, None, need_reclaim, 2);
        }

        let mut st = self
            .state
            .lock()
            .map_err(|_| EngineError::Internal("lock poisoned".into()))?;
        let usable = self.usable_vram_mb(chosen_idx);
        let (reserved_min, _, _) = st.gpu_vram_accounting(chosen_idx, None);
        if reserved_min.saturating_add(req_min) > usable {
            return Err(EngineError::InsufficientVram {
                gpu_index: chosen_idx,
                requested_min_mb: req_min,
                available_min_mb: usable.saturating_sub(reserved_min),
                usable_vram_mb: usable,
            });
        }

        let clamped_max = req_max.min(usable).max(req_min);
        let lease_id = self.next_lease_id.fetch_add(1, Ordering::Relaxed);
        st.session_leases.insert(
            lease_id,
            SessionLease {
                gpu_index: chosen_idx,
                vram_min_mb: req_min,
                _vram_max_mb: clamped_max,
                vram_current_mb: req_min,
            },
        );

        let mut info = self.gpus[chosen_idx as usize].info.clone();
        info.vram_quota_mb = req_min;
        Ok(SessionGpuAllocation {
            lease_id,
            info,
            vram_min_mb: req_min,
            vram_max_mb: clamped_max,
            vram_current_mb: req_min,
        })
    }

    fn pick_least_loaded_gpu(
        &self,
        st: &EngineState,
        vram_min_mb: Option<u64>,
        preferred_gpu: Option<u32>,
    ) -> Result<u32, EngineError> {
        let mut best: Option<(u32, u64, u64, u64)> = None; // (gpu_idx, reserved_min, usable, burst_free)
        for gpu in &self.gpus {
            let usable = self.usable_vram_mb(gpu.gpu_index);
            let req_min_mb = effective_session_min_vram_mb(vram_min_mb, usable);
            let (reserved_min, alloc_cur, _) = st.gpu_vram_accounting(gpu.gpu_index, None);
            if reserved_min.saturating_add(req_min_mb) > usable {
                continue;
            }
            let burst_free = usable.saturating_sub(alloc_cur);
            let is_better = match best {
                None => true,
                Some((_, best_res, best_usable, best_burst)) => {
                    // Compare reserved_min / usable < best_res / best_usable using u128 cross-multiplication
                    let lhs = (reserved_min as u128).saturating_mul(best_usable.max(1) as u128);
                    let rhs = (best_res as u128).saturating_mul(usable.max(1) as u128);
                    if lhs != rhs {
                        lhs < rhs
                    } else {
                        burst_free > best_burst
                    }
                }
            };
            if is_better {
                best = Some((gpu.gpu_index, reserved_min, usable, burst_free));
            }
        }

        if let Some((idx, _, _, _)) = best {
            return Ok(idx);
        }

        let err_gpu = preferred_gpu.unwrap_or(0);
        let usable = self.usable_vram_mb(err_gpu);
        let req_min_mb = effective_session_min_vram_mb(vram_min_mb, usable);
        let (reserved_min, _, _) = st.gpu_vram_accounting(err_gpu, None);
        Err(EngineError::InsufficientVram {
            gpu_index: err_gpu,
            requested_min_mb: req_min_mb,
            available_min_mb: usable.saturating_sub(reserved_min),
            usable_vram_mb: usable,
        })
    }

    pub fn release_session_gpu(&self, lease_id: u64) {
        if let Ok(mut st) = self.state.lock() {
            st.session_leases.remove(&lease_id);
        }
    }

    /// Updates the elastic VRAM bounds (`vram_min_mb`, `vram_max_mb`) for active
    /// session leases and their associated GPU contexts on the fly.
    pub fn update_lease_vram_policy(
        &self,
        lease_ids: &[u64],
        vram_min_mb: u64,
        vram_max_mb: u64,
    ) -> Result<usize, EngineError> {
        if vram_min_mb < 512 || vram_max_mb < vram_min_mb {
            return Err(EngineError::Internal(
                "invalid VRAM policy: require 512 <= vram_min_mb <= vram_max_mb".into(),
            ));
        }

        let mut st = self
            .state
            .lock()
            .map_err(|_| EngineError::Internal("lock poisoned".into()))?;

        let mut updated = 0usize;
        for &lease_id in lease_ids {
            let Some(gpu_idx) = st.session_leases.get(&lease_id).map(|l| l.gpu_index) else {
                continue;
            };
            let usable = self.usable_vram_mb(gpu_idx);
            let old_min = st
                .session_leases
                .get(&lease_id)
                .map(|l| l.vram_min_mb)
                .unwrap_or(0);
            let (reserved_min, _, _) = st.gpu_vram_accounting(gpu_idx, None);
            let available_min_mb = usable.saturating_sub(reserved_min.saturating_sub(old_min));
            if vram_min_mb > available_min_mb {
                return Err(EngineError::InsufficientVram {
                    gpu_index: gpu_idx,
                    requested_min_mb: vram_min_mb,
                    available_min_mb,
                    usable_vram_mb: usable,
                });
            }

            let clamped_max = vram_max_mb.min(usable).max(vram_min_mb);
            if let Some(lease) = st.session_leases.get_mut(&lease_id) {
                lease.vram_min_mb = vram_min_mb;
                lease._vram_max_mb = clamped_max;
                lease.vram_current_mb = lease.vram_current_mb.clamp(vram_min_mb, clamped_max);
                updated += 1;
            }

            for ctx_arc in st.contexts.values() {
                if let Ok(mut ctx) = ctx_arc.lock() {
                    if ctx.session_lease_id == Some(lease_id) {
                        ctx.vram_min_mb = vram_min_mb;
                        ctx.vram_max_mb = clamped_max;
                        ctx.vram_current_mb = ctx.vram_current_mb.clamp(vram_min_mb, clamped_max);
                        ctx.vram_quota_bytes = ctx.vram_current_mb.saturating_mul(1024 * 1024);
                    }
                }
            }
        }
        Ok(updated)
    }

    pub fn create_context(
        &self,
        gpu_index: u32,
        vram_quota_mb: Option<u64>,
        vram_min_mb: Option<u64>,
        vram_max_mb: Option<u64>,
    ) -> Result<(u64, PhysicalDeviceInfo, u64), EngineError> {
        self.create_context_for_session(gpu_index, vram_quota_mb, vram_min_mb, vram_max_mb, None)
    }

    pub fn create_context_for_session(
        &self,
        gpu_index: u32,
        vram_quota_mb: Option<u64>,
        vram_min_mb: Option<u64>,
        vram_max_mb: Option<u64>,
        session_lease_id: Option<u64>,
    ) -> Result<(u64, PhysicalDeviceInfo, u64), EngineError> {
        let gpu = self
            .gpus
            .get(gpu_index as usize)
            .ok_or(EngineError::InvalidGpu(gpu_index))?;

        let usable_vram_mb = self.usable_vram_mb(gpu_index);

        let (min_mb, max_mb) = match (vram_min_mb, vram_max_mb, vram_quota_mb) {
            (Some(min), max_opt, quota_opt) => {
                let min_clamped = min.max(MIN_VRAM_FLOOR_MB);
                let max_clamped = max_opt
                    .or(quota_opt)
                    .unwrap_or(DEFAULT_VRAM_MAX_MB)
                    .min(usable_vram_mb)
                    .max(min_clamped);
                (min_clamped, max_clamped)
            }
            (None, None, Some(quota)) => {
                let min_clamped = quota.max(MIN_VRAM_FLOOR_MB);
                let max_clamped = min_clamped.min(usable_vram_mb).max(min_clamped);
                (min_clamped, max_clamped)
            }
            (None, max_opt, quota_opt) => {
                let min_clamped = DEFAULT_VRAM_MIN_MB.min(usable_vram_mb.max(MIN_VRAM_FLOOR_MB));
                let max_clamped = max_opt
                    .or(quota_opt)
                    .unwrap_or(DEFAULT_VRAM_MAX_MB)
                    .min(usable_vram_mb)
                    .max(min_clamped);
                (min_clamped, max_clamped)
            }
        };

        // Pre-flight admission check & burst reclaim if peers currently exceed usable - min_mb.
        let need_reclaim = {
            let st = self
                .state
                .lock()
                .map_err(|_| EngineError::Internal("lock poisoned".into()))?;
            let (reserved_min, alloc_cur, _) = st.gpu_vram_accounting(gpu_index, session_lease_id);
            if reserved_min.saturating_add(min_mb) > usable_vram_mb {
                return Err(EngineError::InsufficientVram {
                    gpu_index,
                    requested_min_mb: min_mb,
                    available_min_mb: usable_vram_mb.saturating_sub(reserved_min),
                    usable_vram_mb,
                });
            }
            alloc_cur
                .saturating_add(min_mb)
                .saturating_sub(usable_vram_mb)
        };

        if need_reclaim > 0 {
            let _ = self.reclaim_from_peers(gpu_index, None, need_reclaim, 2);
        }

        let quota_bytes = min_mb.saturating_mul(1024 * 1024);

        let queue_priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(gpu.compute_queue_family)
            .queue_priorities(&queue_priorities);
        let queue_infos = [queue_info];
        let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_infos);

        let device = unsafe {
            self.instance
                .create_device(gpu.physical_device, &device_info, None)?
        };
        let compute_queue = unsafe { device.get_device_queue(gpu.compute_queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(gpu.compute_queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None)? };

        let (
            descriptor_set_layout,
            pipeline_layout,
            shader_module,
            compute_pipeline,
            descriptor_pool,
            descriptor_set,
        ) = create_compute_pipeline(&device)?;

        let context_id = self.next_context_id.fetch_add(1, Ordering::Relaxed);
        let mut ctx = GpuContext {
            context_id,
            session_lease_id,
            gpu_index,
            gpu_name: gpu.info.device_name.clone(),
            vram_min_mb: min_mb,
            vram_max_mb: max_mb,
            vram_current_mb: min_mb,
            vram_quota_bytes: quota_bytes,
            allocated_bytes: 0,
            last_activity_us: now_us(),
            device,
            compute_queue,
            command_pool,
            descriptor_set_layout,
            pipeline_layout,
            shader_module,
            compute_pipeline,
            descriptor_pool,
            descriptor_set,
            memory_properties: gpu.memory_properties,
            buffers: HashMap::new(),
            next_buffer_id: 1,
            vk_state: None,
        };

        let mut st = self
            .state
            .lock()
            .map_err(|_| EngineError::Internal("lock poisoned".into()))?;
        let (reserved_min, _, _) = st.gpu_vram_accounting(gpu_index, session_lease_id);
        if reserved_min.saturating_add(min_mb) > usable_vram_mb {
            ctx.destroy_all();
            return Err(EngineError::InsufficientVram {
                gpu_index,
                requested_min_mb: min_mb,
                available_min_mb: usable_vram_mb.saturating_sub(reserved_min),
                usable_vram_mb,
            });
        }
        st.contexts.insert(context_id, Arc::new(Mutex::new(ctx)));

        Ok((context_id, gpu.info.clone(), min_mb))
    }

    fn get_context_arc_for_session(
        &self,
        context_id: u64,
        session_lease_id: Option<u64>,
    ) -> Result<Arc<Mutex<GpuContext>>, EngineError> {
        let ctx_arc = {
            let st = self
                .state
                .lock()
                .map_err(|_| EngineError::Internal("lock poisoned".into()))?;
            st.contexts
                .get(&context_id)
                .cloned()
                .ok_or(EngineError::ContextNotFound(context_id))?
        };
        if let Some(expected_lease) = session_lease_id {
            let ctx = ctx_arc
                .lock()
                .map_err(|_| EngineError::Internal("context lock poisoned".into()))?;
            if ctx.session_lease_id != Some(expected_lease) {
                return Err(EngineError::PermissionDenied(format!(
                    "context {context_id} does not belong to this session"
                )));
            }
        }
        Ok(ctx_arc)
    }

    pub fn destroy_context(&self, context_id: u64) -> Result<(), EngineError> {
        self.destroy_context_for_session(context_id, None)
    }

    pub fn destroy_context_for_session(
        &self,
        context_id: u64,
        session_lease_id: Option<u64>,
    ) -> Result<(), EngineError> {
        let ctx_arc = {
            let mut st = self
                .state
                .lock()
                .map_err(|_| EngineError::Internal("lock poisoned".into()))?;
            if let Some(expected_lease) = session_lease_id {
                let Some(existing) = st.contexts.get(&context_id) else {
                    return Err(EngineError::ContextNotFound(context_id));
                };
                let ctx = existing
                    .lock()
                    .map_err(|_| EngineError::Internal("context lock poisoned".into()))?;
                if ctx.session_lease_id != Some(expected_lease) {
                    return Err(EngineError::PermissionDenied(format!(
                        "context {context_id} does not belong to this session"
                    )));
                }
            }
            st.reclaim_notifiers.remove(&context_id);
            st.pending_reclaims.remove(&context_id);
            st.contexts
                .remove(&context_id)
                .ok_or(EngineError::ContextNotFound(context_id))?
        };
        let mut ctx = ctx_arc
            .lock()
            .map_err(|_| EngineError::Internal("context lock poisoned".into()))?;
        ctx.destroy_all();
        Ok(())
    }

    /// Elastic VRAM burst request: expands `context_id`'s current VRAM soft-cap up to `target_mb`
    /// (clamped to `[min_mb, max_mb]`), drawing from the GPU's free burst pool first and then
    /// cooperatively reclaiming excess above `min_mb` from peer contexts on the same GPU.
    pub fn request_vram(
        &self,
        context_id: u64,
        target_mb: u64,
    ) -> Result<VramAdjustment, EngineError> {
        self.request_vram_for_session(context_id, target_mb, None)
    }

    pub fn request_vram_for_session(
        &self,
        context_id: u64,
        target_mb: u64,
        session_lease_id: Option<u64>,
    ) -> Result<VramAdjustment, EngineError> {
        let (gpu_index, min_mb, max_mb, needed, shortfall) = {
            let st = self
                .state
                .lock()
                .map_err(|_| EngineError::Internal("lock poisoned".into()))?;
            let (gpu_index, min_mb, max_mb, cur_mb) = {
                let ctx_arc = st
                    .contexts
                    .get(&context_id)
                    .ok_or(EngineError::ContextNotFound(context_id))?;
                let mut ctx = ctx_arc
                    .lock()
                    .map_err(|_| EngineError::Internal("context lock poisoned".into()))?;
                if let Some(expected_lease) = session_lease_id {
                    if ctx.session_lease_id != Some(expected_lease) {
                        return Err(EngineError::PermissionDenied(format!(
                            "context {context_id} does not belong to this session"
                        )));
                    }
                }
                ctx.last_activity_us = now_us();
                (
                    ctx.gpu_index,
                    ctx.vram_min_mb,
                    ctx.vram_max_mb,
                    ctx.vram_current_mb,
                )
            };

            let clamped_target = target_mb.clamp(min_mb, max_mb);
            if clamped_target <= cur_mb {
                return Ok(VramAdjustment {
                    context_id,
                    min_mb,
                    max_mb,
                    current_mb: cur_mb,
                    granted_mb: 0,
                    reclaimed_from_peers_mb: 0,
                    reason: "already_at_or_above_target".into(),
                });
            }

            let needed = clamped_target - cur_mb;
            let usable = self.usable_vram_mb(gpu_index);
            let (_, alloc_cur, _) = st.gpu_vram_accounting(gpu_index, None);
            let burst_free = usable.saturating_sub(alloc_cur);

            if burst_free >= needed {
                let ctx_arc = st
                    .contexts
                    .get(&context_id)
                    .ok_or(EngineError::ContextNotFound(context_id))?;
                let mut ctx = ctx_arc
                    .lock()
                    .map_err(|_| EngineError::Internal("context lock poisoned".into()))?;
                ctx.vram_current_mb = cur_mb + needed;
                ctx.vram_quota_bytes = ctx.vram_current_mb.saturating_mul(1024 * 1024);
                return Ok(VramAdjustment {
                    context_id,
                    min_mb,
                    max_mb,
                    current_mb: ctx.vram_current_mb,
                    granted_mb: needed,
                    reclaimed_from_peers_mb: 0,
                    reason: "granted_from_burst_pool".into(),
                });
            }

            let shortfall = needed - burst_free;
            (gpu_index, min_mb, max_mb, needed, shortfall)
        };

        let reclaimed_from_peers_mb =
            self.reclaim_from_peers(gpu_index, Some(context_id), shortfall, 1)?;

        let st = self
            .state
            .lock()
            .map_err(|_| EngineError::Internal("lock poisoned".into()))?;
        let usable = self.usable_vram_mb(gpu_index);
        let (_, alloc_cur, _) = st.gpu_vram_accounting(gpu_index, None);
        let avail = usable.saturating_sub(alloc_cur);

        let ctx_arc = st
            .contexts
            .get(&context_id)
            .ok_or(EngineError::ContextNotFound(context_id))?;
        let mut ctx = ctx_arc
            .lock()
            .map_err(|_| EngineError::Internal("context lock poisoned".into()))?;
        if let Some(expected_lease) = session_lease_id {
            if ctx.session_lease_id != Some(expected_lease) {
                return Err(EngineError::PermissionDenied(format!(
                    "context {context_id} does not belong to this session"
                )));
            }
        }
        let max_add = ctx.vram_max_mb.saturating_sub(ctx.vram_current_mb);
        let granted_mb = needed.min(avail).min(max_add);
        ctx.vram_current_mb = ctx.vram_current_mb.saturating_add(granted_mb);
        ctx.vram_quota_bytes = ctx.vram_current_mb.saturating_mul(1024 * 1024);
        ctx.last_activity_us = now_us();

        let reason = if granted_mb == needed && reclaimed_from_peers_mb > 0 {
            "granted_with_peer_reclaim".to_string()
        } else if granted_mb > 0 && granted_mb < needed {
            "partially_granted_under_contention".to_string()
        } else if granted_mb == 0 {
            "no_burst_capacity_available".to_string()
        } else {
            "granted_from_burst_pool".to_string()
        };

        Ok(VramAdjustment {
            context_id,
            min_mb,
            max_mb,
            current_mb: ctx.vram_current_mb,
            granted_mb,
            reclaimed_from_peers_mb,
            reason,
        })
    }

    /// Cooperatively shrinks `context_id`'s current VRAM soft-cap toward `target_mb`
    /// (clamped to `[min_mb, current_mb]`), returning freed capacity to the GPU burst pool.
    pub fn release_vram(
        &self,
        context_id: u64,
        target_mb: u64,
    ) -> Result<VramAdjustment, EngineError> {
        self.release_vram_for_session(context_id, target_mb, None)
    }

    pub fn release_vram_for_session(
        &self,
        context_id: u64,
        target_mb: u64,
        session_lease_id: Option<u64>,
    ) -> Result<VramAdjustment, EngineError> {
        let ctx_arc = self.get_context_arc_for_session(context_id, session_lease_id)?;
        let mut ctx = ctx_arc
            .lock()
            .map_err(|_| EngineError::Internal("context lock poisoned".into()))?;
        ctx.last_activity_us = now_us();

        let new_current = target_mb.clamp(ctx.vram_min_mb, ctx.vram_current_mb);
        let released = ctx.vram_current_mb.saturating_sub(new_current);
        ctx.vram_current_mb = new_current;
        ctx.vram_quota_bytes = new_current.saturating_mul(1024 * 1024);

        Ok(VramAdjustment {
            context_id,
            min_mb: ctx.vram_min_mb,
            max_mb: ctx.vram_max_mb,
            current_mb: new_current,
            granted_mb: 0,
            reclaimed_from_peers_mb: 0,
            reason: format!("released_{released}_mb_to_burst_pool"),
        })
    }

    pub fn allocate_buffer(
        &self,
        context_id: u64,
        size_bytes: u64,
        usage: u32,
    ) -> Result<u64, EngineError> {
        self.allocate_buffer_for_session(context_id, size_bytes, usage, None)
    }

    pub fn allocate_buffer_for_session(
        &self,
        context_id: u64,
        size_bytes: u64,
        usage: u32,
        session_lease_id: Option<u64>,
    ) -> Result<u64, EngineError> {
        let ctx_arc = self.get_context_arc_for_session(context_id, session_lease_id)?;
        let mut ctx = ctx_arc
            .lock()
            .map_err(|_| EngineError::Internal("context lock poisoned".into()))?;

        let alloc_size = size_bytes.max(16);
        if ctx.allocated_bytes.saturating_add(alloc_size) > ctx.vram_quota_bytes {
            return Err(EngineError::VramQuotaExceeded {
                requested: alloc_size,
                used: ctx.allocated_bytes,
                quota: ctx.vram_quota_bytes,
            });
        }

        let vk_usage = vk::BufferUsageFlags::from_raw(usage)
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;

        let (buffer, memory) = allocate_host_visible_buffer(
            &ctx.device,
            &ctx.memory_properties,
            alloc_size,
            vk_usage,
        )?;

        let buffer_id = ctx.next_buffer_id;
        ctx.next_buffer_id += 1;
        ctx.allocated_bytes = ctx.allocated_bytes.saturating_add(alloc_size);
        ctx.last_activity_us = now_us();
        ctx.buffers.insert(
            buffer_id,
            AllocatedBuffer {
                buffer,
                memory,
                size_bytes: alloc_size,
                _usage: usage,
            },
        );
        Ok(buffer_id)
    }

    pub fn free_buffer(&self, context_id: u64, buffer_id: u64) -> Result<(), EngineError> {
        self.free_buffer_for_session(context_id, buffer_id, None)
    }

    pub fn free_buffer_for_session(
        &self,
        context_id: u64,
        buffer_id: u64,
        session_lease_id: Option<u64>,
    ) -> Result<(), EngineError> {
        let ctx_arc = self.get_context_arc_for_session(context_id, session_lease_id)?;
        let mut ctx = ctx_arc
            .lock()
            .map_err(|_| EngineError::Internal("context lock poisoned".into()))?;
        let buf = ctx
            .buffers
            .remove(&buffer_id)
            .ok_or(EngineError::BufferNotFound(buffer_id))?;

        unsafe {
            ctx.device.destroy_buffer(buf.buffer, None);
            ctx.device.free_memory(buf.memory, None);
        }
        ctx.allocated_bytes = ctx.allocated_bytes.saturating_sub(buf.size_bytes);
        ctx.last_activity_us = now_us();
        Ok(())
    }

    pub fn upload_buffer(
        &self,
        context_id: u64,
        buffer_id: u64,
        offset: u64,
        data: &[u8],
    ) -> Result<(), EngineError> {
        self.upload_buffer_for_session(context_id, buffer_id, offset, data, None)
    }

    pub fn upload_buffer_for_session(
        &self,
        context_id: u64,
        buffer_id: u64,
        offset: u64,
        data: &[u8],
        session_lease_id: Option<u64>,
    ) -> Result<(), EngineError> {
        let ctx_arc = self.get_context_arc_for_session(context_id, session_lease_id)?;
        let ctx = ctx_arc
            .lock()
            .map_err(|_| EngineError::Internal("context lock poisoned".into()))?;
        let buf = ctx
            .buffers
            .get(&buffer_id)
            .ok_or(EngineError::BufferNotFound(buffer_id))?;

        if offset.saturating_add(data.len() as u64) > buf.size_bytes {
            return Err(EngineError::OutOfBounds);
        }

        if !data.is_empty() {
            unsafe {
                let ptr = ctx.device.map_memory(
                    buf.memory,
                    offset,
                    data.len() as u64,
                    vk::MemoryMapFlags::empty(),
                )? as *mut u8;
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
                ctx.device.unmap_memory(buf.memory);
            }
        }
        Ok(())
    }

    pub fn read_buffer(
        &self,
        context_id: u64,
        buffer_id: u64,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, EngineError> {
        self.read_buffer_for_session(context_id, buffer_id, offset, size, None)
    }

    pub fn read_buffer_for_session(
        &self,
        context_id: u64,
        buffer_id: u64,
        offset: u64,
        size: u64,
        session_lease_id: Option<u64>,
    ) -> Result<Vec<u8>, EngineError> {
        let ctx_arc = self.get_context_arc_for_session(context_id, session_lease_id)?;
        let ctx = ctx_arc
            .lock()
            .map_err(|_| EngineError::Internal("context lock poisoned".into()))?;
        let buf = ctx
            .buffers
            .get(&buffer_id)
            .ok_or(EngineError::BufferNotFound(buffer_id))?;

        if offset.saturating_add(size) > buf.size_bytes {
            return Err(EngineError::OutOfBounds);
        }

        let mut out = vec![0u8; size as usize];
        if size > 0 {
            unsafe {
                let ptr =
                    ctx.device
                        .map_memory(buf.memory, offset, size, vk::MemoryMapFlags::empty())?
                        as *const u8;
                std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), size as usize);
                ctx.device.unmap_memory(buf.memory);
            }
        }
        Ok(out)
    }

    /// Executes a real SPIR-V 1.0 Vulkan compute shader on the assigned physical GPU.
    /// Computes `out[i] = in[i] * multiplier + 1.0` for `in[i] = (i as f32) * 0.5`.
    pub fn run_compute_verify(
        &self,
        context_id: u64,
        elements: u32,
        multiplier: f32,
    ) -> Result<(String, u32, f64, u32), EngineError> {
        self.run_compute_verify_for_session(context_id, elements, multiplier, None)
    }

    pub fn run_compute_verify_for_session(
        &self,
        context_id: u64,
        elements: u32,
        multiplier: f32,
        session_lease_id: Option<u64>,
    ) -> Result<(String, u32, f64, u32), EngineError> {
        let t0 = Instant::now();
        let count = elements.clamp(1, 16 * 1024 * 1024);
        let byte_len = (count as u64) * std::mem::size_of::<f32>() as u64;

        let ctx_arc = self.get_context_arc_for_session(context_id, session_lease_id)?;
        let ctx = ctx_arc
            .lock()
            .map_err(|_| EngineError::Internal("context lock poisoned".into()))?;

        if ctx.allocated_bytes.saturating_add(byte_len) > ctx.vram_quota_bytes {
            return Err(EngineError::VramQuotaExceeded {
                requested: byte_len,
                used: ctx.allocated_bytes,
                quota: ctx.vram_quota_bytes,
            });
        }

        let (buffer, memory) = allocate_host_visible_buffer(
            &ctx.device,
            &ctx.memory_properties,
            byte_len,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;

        // Upload input f32 data directly to GPU-visible Vulkan DeviceMemory.
        let mut expected_sum = 0.0f64;
        unsafe {
            let ptr = ctx
                .device
                .map_memory(memory, 0, byte_len, vk::MemoryMapFlags::empty())?
                as *mut f32;
            let slice = std::slice::from_raw_parts_mut(ptr, count as usize);
            for (i, slot) in slice.iter_mut().enumerate() {
                let v = (i as f32) * 0.5;
                *slot = v;
                expected_sum += (v * multiplier + 1.0) as f64;
            }
            ctx.device.unmap_memory(memory);
        }

        // Bind buffer to the compute descriptor set.
        let buf_info = vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range(byte_len);
        let buf_infos = [buf_info];
        let desc_write = vk::WriteDescriptorSet::default()
            .dst_set(ctx.descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&buf_infos);
        unsafe {
            ctx.device.update_descriptor_sets(&[desc_write], &[]);
        }

        // Record compute command buffer.
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(ctx.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd_buf = unsafe { ctx.device.allocate_command_buffers(&alloc_info)?[0] };

        let mut push_bytes = [0u8; 8];
        push_bytes[0..4].copy_from_slice(&count.to_le_bytes());
        push_bytes[4..8].copy_from_slice(&multiplier.to_le_bytes());

        let workgroups = count.div_ceil(64);

        unsafe {
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            ctx.device.begin_command_buffer(cmd_buf, &begin_info)?;
            ctx.device.cmd_bind_pipeline(
                cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                ctx.compute_pipeline,
            );
            ctx.device.cmd_bind_descriptor_sets(
                cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                ctx.pipeline_layout,
                0,
                &[ctx.descriptor_set],
                &[],
            );
            ctx.device.cmd_push_constants(
                cmd_buf,
                ctx.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push_bytes,
            );
            ctx.device.cmd_dispatch(cmd_buf, workgroups, 1, 1);

            let mem_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            ctx.device.cmd_pipeline_barrier(
                cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[mem_barrier],
                &[],
                &[],
            );
            ctx.device.end_command_buffer(cmd_buf)?;
        }

        // Submit to the physical GPU compute queue and synchronize via vk::Fence.
        let fence = unsafe {
            ctx.device
                .create_fence(&vk::FenceCreateInfo::default(), None)?
        };
        let cmd_bufs = [cmd_buf];
        let submit_info = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
        let submit_res = unsafe {
            ctx.device
                .queue_submit(ctx.compute_queue, &[submit_info], fence)
                .and_then(|_| ctx.device.wait_for_fences(&[fence], true, 10_000_000_000))
        };

        // Read back GPU results.
        let mut actual_sum = 0.0f64;
        if submit_res.is_ok() {
            unsafe {
                let ptr = ctx
                    .device
                    .map_memory(memory, 0, byte_len, vk::MemoryMapFlags::empty())?
                    as *const f32;
                let slice = std::slice::from_raw_parts(ptr, count as usize);
                for &val in slice {
                    actual_sum += val as f64;
                }
                ctx.device.unmap_memory(memory);
            }
        }

        // Always clean up temporary Vulkan objects.
        unsafe {
            ctx.device.destroy_fence(fence, None);
            ctx.device
                .free_command_buffers(ctx.command_pool, &[cmd_buf]);
            ctx.device.destroy_buffer(buffer, None);
            ctx.device.free_memory(memory, None);
        }

        submit_res?;

        // Verify checksum within floating-point tolerance.
        let tol = (expected_sum.abs() * 1e-4).max(1e-2);
        if (actual_sum - expected_sum).abs() > tol {
            return Err(EngineError::ComputeMismatch {
                expected: expected_sum,
                actual: actual_sum,
            });
        }

        let exec_us = t0.elapsed().as_micros() as u32;
        Ok((ctx.gpu_name.clone(), count, actual_sum, exec_us))
    }

    pub fn telemetry(&self) -> Vec<GpuTelemetryEntry> {
        let has_nvidia = self.gpus.iter().any(|g| g.info.vendor_id == PCI_VENDOR_NVIDIA);
        let smi_rows = if has_nvidia {
            query_nvidia_smi()
        } else {
            Vec::new()
        };
        let st = self.state.lock().ok();

        self.gpus
            .iter()
            .map(|gpu| {
                let norm_pci = normalize_pci_bus(&gpu.info.pci_bus);
                let smi = match_nvidia_smi_row(gpu.info.vendor_id, Some(&norm_pci), &smi_rows);

                let (vram_total_mb, vram_used_mb, utilization_pct, temperature_c) =
                    if let Some(r) = smi {
                        (
                            r.vram_total_mb,
                            r.vram_used_mb,
                            r.utilization_pct,
                            r.temperature_c,
                        )
                    } else if gpu.info.vendor_id == PCI_VENDOR_AMD {
                        let sysfs = sysfs_gpu_device_dir(&gpu.info.render_node, &norm_pci)
                            .map(|d| read_amd_sysfs_telemetry(&d))
                            .unwrap_or_default();
                        let vk_used = if sysfs.vram_used_mb.is_none() && gpu.has_memory_budget {
                            query_vk_memory_budget_used_mb(&self.instance, gpu.physical_device)
                        } else {
                            None
                        };
                        (
                            sysfs
                                .vram_total_mb
                                .filter(|&m| m > 0)
                                .unwrap_or(gpu.info.vram_total_mb),
                            sysfs.vram_used_mb.or(vk_used).unwrap_or(0),
                            sysfs.utilization_pct.unwrap_or(0),
                            sysfs.temperature_c.unwrap_or(0),
                        )
                    } else if gpu.info.vendor_id == PCI_VENDOR_INTEL {
                        let sysfs = sysfs_gpu_device_dir(&gpu.info.render_node, &norm_pci)
                            .map(|d| read_intel_sysfs_telemetry(&d))
                            .unwrap_or_default();
                        let vk_used = if gpu.has_memory_budget {
                            query_vk_memory_budget_used_mb(&self.instance, gpu.physical_device)
                        } else {
                            None
                        };
                        (
                            gpu.info.vram_total_mb,
                            vk_used.unwrap_or(0),
                            sysfs.utilization_pct.unwrap_or(0),
                            sysfs.temperature_c.unwrap_or(0),
                        )
                    } else {
                        let vk_used = if gpu.has_memory_budget {
                            query_vk_memory_budget_used_mb(&self.instance, gpu.physical_device)
                        } else {
                            None
                        };
                        (gpu.info.vram_total_mb, vk_used.unwrap_or(0), 0, 0)
                    };

                let reserve_mb =
                    effective_host_vram_reserve_mb(vram_total_mb, self.host_vram_reserve_mb);
                let vram_usable_mb = vram_total_mb.saturating_sub(reserve_mb);
                let (vram_reserved_min_mb, vram_allocated_current_mb, active_vms) = st
                    .as_ref()
                    .map(|s| s.gpu_vram_accounting(gpu.gpu_index, None))
                    .unwrap_or((0, 0, 0));
                let vram_burst_free_mb = vram_usable_mb.saturating_sub(vram_allocated_current_mb);
                let min_unit = DEFAULT_VRAM_MIN_MB.min(vram_usable_mb.max(MIN_VRAM_FLOOR_MB));
                let max_vms = (vram_usable_mb / min_unit.max(1)).max(1) as u32;

                GpuTelemetryEntry {
                    gpu_index: gpu.gpu_index,
                    name: gpu.info.device_name.clone(),
                    pci_bus: gpu.info.pci_bus.clone(),
                    render_node: gpu.info.render_node.clone(),
                    vram_total_mb,
                    vram_used_mb,
                    vram_usable_mb,
                    vram_reserved_min_mb,
                    vram_allocated_current_mb,
                    vram_burst_free_mb,
                    utilization_pct,
                    temperature_c,
                    active_vms,
                    max_vms,
                }
            })
            .collect()
    }

    /// Dispatches a compact binary [`VkRpcReq`] (`MsgType::GpuVkBinReq`).
    pub fn handle_vk_bin(
        &self,
        req: VkRpcReq,
        on_direct_present: Option<DirectPresentCallback<'_>>,
    ) -> VkRpcResp {
        match &req {
            VkRpcReq::GetPhysicalDeviceInfo { gpu_index } => {
                let Some(gpu) = self.gpus.get(*gpu_index as usize) else {
                    return VkRpcResp::Error {
                        vk_result: vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                        message: format!("invalid GPU index: {gpu_index}"),
                    };
                };
                return VkRpcResp::PhysicalDeviceInfo(Box::new(query_physical_device_info(
                    &self.instance,
                    gpu.physical_device,
                )));
            }
            VkRpcReq::GetPhysicalDeviceFormatProperties { gpu_index, format } => {
                let Some(gpu) = self.gpus.get(*gpu_index as usize) else {
                    return VkRpcResp::Error {
                        vk_result: vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                        message: format!("invalid GPU index: {gpu_index}"),
                    };
                };
                return VkRpcResp::FormatProperties(query_physical_device_format_properties(
                    &self.instance,
                    gpu.physical_device,
                    *format,
                ));
            }
            _ => {}
        }

        let Some(context_id) = request_context_id(&req) else {
            return VkRpcResp::Error {
                vk_result: vk::Result::ERROR_UNKNOWN.as_raw(),
                message: "missing context_id for binary Vulkan RPC".into(),
            };
        };

        let ctx_arc = match self.get_context_arc_for_session(context_id, None) {
            Ok(c) => c,
            Err(e) => {
                return VkRpcResp::Error {
                    vk_result: e.vk_result_code(),
                    message: e.to_string(),
                };
            }
        };
        let mut ctx = match ctx_arc.lock() {
            Ok(c) => c,
            Err(_) => {
                return VkRpcResp::Error {
                    vk_result: vk::Result::ERROR_UNKNOWN.as_raw(),
                    message: "context lock poisoned".into(),
                };
            }
        };
        ctx.last_activity_us = now_us();

        if ctx.vk_state.is_none() {
            let Some(gpu) = self.gpus.get(ctx.gpu_index as usize) else {
                return VkRpcResp::Error {
                    vk_result: vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                    message: format!("invalid GPU index: {}", ctx.gpu_index),
                };
            };
            match VkContextState::new(&self.instance, gpu.physical_device) {
                Ok(state) => ctx.vk_state = Some(Box::new(state)),
                Err(e) => {
                    return VkRpcResp::Error {
                        vk_result: e.as_raw(),
                        message: format!("failed to initialize VkContextState: {e:?}"),
                    };
                }
            }
        }

        let quota = ctx.vram_quota_bytes;
        let GpuContext {
            ref mut vk_state,
            ref mut allocated_bytes,
            ..
        } = *ctx;
        let Some(state) = vk_state.as_deref_mut() else {
            return VkRpcResp::Error {
                vk_result: vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                message: "VkContextState unavailable".into(),
            };
        };
        state.dispatch(req, allocated_bytes, quota, on_direct_present)
    }

    /// Dispatches a `GpuRpcRequest` (except `PresentFrame`, which is handled by the server/encoder layer).
    pub fn handle_rpc(&self, req: GpuRpcRequest) -> GpuRpcResponse {
        self.handle_rpc_for_session(req, None)
    }

    pub fn handle_rpc_for_session(
        &self,
        req: GpuRpcRequest,
        session_lease_id: Option<u64>,
    ) -> GpuRpcResponse {
        let t0 = Instant::now();
        match req {
            GpuRpcRequest::EnumeratePhysicalDevices => GpuRpcResponse::Devices {
                devices: self.enumerate_devices(),
                exec_us: t0.elapsed().as_micros() as u32,
            },
            GpuRpcRequest::CreateContext {
                gpu_index,
                vram_quota_mb,
                vram_min_mb,
                vram_max_mb,
            } => match self.create_context_for_session(
                gpu_index,
                vram_quota_mb,
                vram_min_mb,
                vram_max_mb,
                session_lease_id,
            ) {
                Ok((context_id, info, quota_mb)) => GpuRpcResponse::ContextCreated {
                    context_id,
                    gpu_index: info.gpu_index,
                    gpu_name: info.device_name,
                    vram_quota_mb: quota_mb,
                    exec_us: t0.elapsed().as_micros() as u32,
                },
                Err(e) => GpuRpcResponse::Error {
                    vk_result: e.vk_result_code(),
                    message: e.to_string(),
                },
            },
            GpuRpcRequest::DestroyContext { context_id } => {
                match self.destroy_context_for_session(context_id, session_lease_id) {
                    Ok(()) => GpuRpcResponse::Ok {
                        exec_us: t0.elapsed().as_micros() as u32,
                    },
                    Err(e) => GpuRpcResponse::Error {
                        vk_result: e.vk_result_code(),
                        message: e.to_string(),
                    },
                }
            }
            GpuRpcRequest::RequestVram {
                context_id,
                target_mb,
            } => match self.request_vram_for_session(context_id, target_mb, session_lease_id) {
                Ok(adj) => GpuRpcResponse::VramAdjusted {
                    context_id: adj.context_id,
                    min_mb: adj.min_mb,
                    max_mb: adj.max_mb,
                    current_mb: adj.current_mb,
                    granted_mb: adj.granted_mb,
                    reclaimed_from_peers_mb: adj.reclaimed_from_peers_mb,
                    reason: adj.reason,
                },
                Err(e) => GpuRpcResponse::Error {
                    vk_result: e.vk_result_code(),
                    message: e.to_string(),
                },
            },
            GpuRpcRequest::ReleaseVram {
                context_id,
                target_mb,
            } => match self.release_vram_for_session(context_id, target_mb, session_lease_id) {
                Ok(adj) => GpuRpcResponse::VramAdjusted {
                    context_id: adj.context_id,
                    min_mb: adj.min_mb,
                    max_mb: adj.max_mb,
                    current_mb: adj.current_mb,
                    granted_mb: adj.granted_mb,
                    reclaimed_from_peers_mb: adj.reclaimed_from_peers_mb,
                    reason: adj.reason,
                },
                Err(e) => GpuRpcResponse::Error {
                    vk_result: e.vk_result_code(),
                    message: e.to_string(),
                },
            },
            GpuRpcRequest::AllocateBuffer {
                context_id,
                size_bytes,
                usage,
            } => match self.allocate_buffer_for_session(
                context_id,
                size_bytes,
                usage,
                session_lease_id,
            ) {
                Ok(buffer_id) => GpuRpcResponse::BufferAllocated {
                    buffer_id,
                    size_bytes,
                    exec_us: t0.elapsed().as_micros() as u32,
                },
                Err(e) => GpuRpcResponse::Error {
                    vk_result: e.vk_result_code(),
                    message: e.to_string(),
                },
            },
            GpuRpcRequest::FreeBuffer {
                context_id,
                buffer_id,
            } => match self.free_buffer_for_session(context_id, buffer_id, session_lease_id) {
                Ok(()) => GpuRpcResponse::Ok {
                    exec_us: t0.elapsed().as_micros() as u32,
                },
                Err(e) => GpuRpcResponse::Error {
                    vk_result: e.vk_result_code(),
                    message: e.to_string(),
                },
            },
            GpuRpcRequest::UploadBuffer {
                context_id,
                buffer_id,
                offset,
                data,
            } => match self.upload_buffer_for_session(
                context_id,
                buffer_id,
                offset,
                &data,
                session_lease_id,
            ) {
                Ok(()) => GpuRpcResponse::Ok {
                    exec_us: t0.elapsed().as_micros() as u32,
                },
                Err(e) => GpuRpcResponse::Error {
                    vk_result: e.vk_result_code(),
                    message: e.to_string(),
                },
            },
            GpuRpcRequest::ReadBuffer {
                context_id,
                buffer_id,
                offset,
                size,
            } => match self.read_buffer_for_session(
                context_id,
                buffer_id,
                offset,
                size,
                session_lease_id,
            ) {
                Ok(data) => GpuRpcResponse::BufferData {
                    data,
                    exec_us: t0.elapsed().as_micros() as u32,
                },
                Err(e) => GpuRpcResponse::Error {
                    vk_result: e.vk_result_code(),
                    message: e.to_string(),
                },
            },
            GpuRpcRequest::RunComputeVerify {
                context_id,
                elements,
                multiplier,
            } => match self.run_compute_verify_for_session(
                context_id,
                elements,
                multiplier,
                session_lease_id,
            ) {
                Ok((gpu_name, elements, checksum, exec_us)) => GpuRpcResponse::ComputeVerified {
                    gpu_name,
                    elements,
                    checksum,
                    hardware_vulkan: true,
                    exec_us,
                },
                Err(e) => GpuRpcResponse::Error {
                    vk_result: e.vk_result_code(),
                    message: e.to_string(),
                },
            },
            GpuRpcRequest::GetTelemetry => GpuRpcResponse::Telemetry {
                gpus: self.telemetry(),
            },
            GpuRpcRequest::PresentFrame { .. } => GpuRpcResponse::Error {
                vk_result: vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                message: "PresentFrame must be routed through the streaming server".into(),
            },
        }
    }
}

fn create_compute_pipeline(
    device: &ash::Device,
) -> Result<
    (
        vk::DescriptorSetLayout,
        vk::PipelineLayout,
        vk::ShaderModule,
        vk::Pipeline,
        vk::DescriptorPool,
        vk::DescriptorSet,
    ),
    EngineError,
> {
    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let bindings = [binding];
    let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&dsl_info, None)? };

    let push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(8);
    let push_ranges = [push_range];
    let set_layouts = [descriptor_set_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    let pipeline_layout = unsafe { device.create_pipeline_layout(&pl_info, None)? };

    let sm_info = vk::ShaderModuleCreateInfo::default().code(COMPUTE_VERIFY_SPV);
    let shader_module = unsafe { device.create_shader_module(&sm_info, None)? };

    let stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader_module)
        .name(c"main");
    let cp_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(pipeline_layout);

    let compute_pipeline = unsafe {
        device
            .create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None)
            .map_err(|(_, e)| EngineError::Vk(e))?[0]
    };

    let pool_size = vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1);
    let pool_sizes = [pool_size];
    let dp_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(1)
        .pool_sizes(&pool_sizes);
    let descriptor_pool = unsafe { device.create_descriptor_pool(&dp_info, None)? };

    let ds_alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(descriptor_pool)
        .set_layouts(&set_layouts);
    let descriptor_set = unsafe { device.allocate_descriptor_sets(&ds_alloc)?[0] };

    Ok((
        descriptor_set_layout,
        pipeline_layout,
        shader_module,
        compute_pipeline,
        descriptor_pool,
        descriptor_set,
    ))
}

fn allocate_host_visible_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size_bytes: u64,
    usage: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), EngineError> {
    let buf_info = vk::BufferCreateInfo::default()
        .size(size_bytes)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.create_buffer(&buf_info, None)? };
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };

    let required = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mem_type_idx =
        find_memory_type(mem_props, reqs.memory_type_bits, required).ok_or_else(|| {
            unsafe { device.destroy_buffer(buffer, None) };
            EngineError::Internal("no HOST_VISIBLE | HOST_COHERENT memory type found".into())
        })?;

    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(mem_type_idx);
    let memory = match unsafe { device.allocate_memory(&alloc_info, None) } {
        Ok(m) => m,
        Err(e) => {
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(EngineError::Vk(e));
        }
    };

    if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
        unsafe {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
        }
        return Err(EngineError::Vk(e));
    }

    Ok((buffer, memory))
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_filter: u32,
    properties: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for i in 0..mem_props.memory_type_count {
        let supported = (type_filter & (1 << i)) != 0;
        let has_props = mem_props.memory_types[i as usize]
            .property_flags
            .contains(properties);
        if supported && has_props {
            return Some(i);
        }
    }
    None
}

fn compute_device_local_vram_mb(mem_props: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    let mut total_bytes: u64 = 0;
    for heap in mem_props
        .memory_heaps
        .iter()
        .take(mem_props.memory_heap_count as usize)
    {
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            total_bytes = total_bytes.saturating_add(heap.size);
        }
    }
    total_bytes / (1024 * 1024)
}

fn query_vk_device_ext_info(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
) -> (Option<String>, bool) {
    let Ok(exts) = (unsafe { instance.enumerate_device_extension_properties(pdev) }) else {
        return (None, false);
    };
    let mut has_pci = false;
    let mut has_memory_budget = false;
    for e in &exts {
        let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
        if name == ash::ext::pci_bus_info::NAME {
            has_pci = true;
        } else if name == ash::ext::memory_budget::NAME {
            has_memory_budget = true;
        }
    }
    let pci_bus = if has_pci {
        let mut pci_props = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pci_props);
        unsafe {
            instance.get_physical_device_properties2(pdev, &mut props2);
        }
        Some(format!(
            "{:04x}:{:02x}:{:02x}.{:x}",
            pci_props.pci_domain, pci_props.pci_bus, pci_props.pci_device, pci_props.pci_function
        ))
    } else {
        None
    };
    (pci_bus, has_memory_budget)
}

fn query_vk_memory_budget_used_mb(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
) -> Option<u64> {
    let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mem_props = {
        let mut mem_props2 =
            vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
        unsafe {
            instance.get_physical_device_memory_properties2(pdev, &mut mem_props2);
        }
        mem_props2.memory_properties
    };
    let heap_count = mem_props.memory_heap_count as usize;
    let mut used_bytes: u64 = 0;
    for i in 0..heap_count.min(budget_props.heap_usage.len()) {
        if mem_props.memory_heaps[i]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        {
            used_bytes = used_bytes.saturating_add(budget_props.heap_usage[i]);
        }
    }
    Some(used_bytes / (1024 * 1024))
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct SysfsGpuTelemetry {
    vram_total_mb: Option<u64>,
    vram_used_mb: Option<u64>,
    utilization_pct: Option<u32>,
    temperature_c: Option<u32>,
}

fn read_sysfs_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn read_hwmon_temp_c(dev_dir: &Path) -> Option<u32> {
    let hwmon_root = dev_dir.join("hwmon");
    let entries = fs::read_dir(hwmon_root).ok()?;
    let mut hwmon_dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("hwmon"))
        })
        .collect();
    hwmon_dirs.sort();
    for dir in hwmon_dirs {
        if let Some(milli_c) = read_sysfs_u64(&dir.join("temp1_input")) {
            if milli_c > 0 {
                return Some((milli_c / 1000) as u32);
            }
        }
    }
    None
}

fn read_amd_sysfs_telemetry(dev_dir: &Path) -> SysfsGpuTelemetry {
    let vram_total_mb = read_sysfs_u64(&dev_dir.join("mem_info_vram_total"))
        .map(|bytes| bytes / (1024 * 1024));
    let vram_used_mb =
        read_sysfs_u64(&dev_dir.join("mem_info_vram_used")).map(|bytes| bytes / (1024 * 1024));
    let utilization_pct =
        read_sysfs_u64(&dev_dir.join("gpu_busy_percent")).map(|v| v.min(100) as u32);
    let temperature_c = read_hwmon_temp_c(dev_dir);
    SysfsGpuTelemetry {
        vram_total_mb,
        vram_used_mb,
        utilization_pct,
        temperature_c,
    }
}

fn read_intel_sysfs_telemetry(dev_dir: &Path) -> SysfsGpuTelemetry {
    let temperature_c = read_hwmon_temp_c(dev_dir);
    SysfsGpuTelemetry {
        vram_total_mb: None,
        vram_used_mb: None,
        utilization_pct: None,
        temperature_c,
    }
}

fn sysfs_gpu_device_dir(render_node: &str, norm_pci: &str) -> Option<PathBuf> {
    if let Some(name) = Path::new(render_node).file_name().and_then(|s| s.to_str()) {
        let drm_dev = PathBuf::from(format!("/sys/class/drm/{name}/device"));
        if drm_dev.exists() {
            return Some(drm_dev);
        }
    }
    let pci_dev = PathBuf::from(format!("/sys/bus/pci/devices/{norm_pci}"));
    if pci_dev.exists() {
        return Some(pci_dev);
    }
    None
}

fn normalize_pci_bus(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    // Convert "00000000:21:00.0" -> "0000:21:00.0"
    let mut parts = trimmed.split(':');
    if let (Some(dom), Some(bus), Some(dev_fn)) = (parts.next(), parts.next(), parts.next()) {
        if let Ok(dom_val) = u32::from_str_radix(dom, 16) {
            return format!("{:04x}:{}:{}", dom_val, bus, dev_fn);
        }
    }
    trimmed
}

fn query_nvidia_smi() -> Vec<NvidiaSmiRow> {
    let out = match Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,pci.bus_id,memory.total,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        Ok(o) if o.status.success() => o,
        Ok(o) => {
            warn!("nvidia-smi exited with status {}", o.status);
            return Vec::new();
        }
        Err(_) => return Vec::new(),
    };

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut rows = Vec::new();
    for line in stdout.lines() {
        let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if cols.len() < 7 {
            continue;
        }
        let pci_bus_raw = cols[2].to_string();
        let pci_bus_norm = normalize_pci_bus(&pci_bus_raw);
        let vram_total_mb = cols[3].parse::<f64>().unwrap_or(0.0).round() as u64;
        let vram_used_mb = cols[4].parse::<f64>().unwrap_or(0.0).round() as u64;
        let utilization_pct = cols[5].parse::<f64>().unwrap_or(0.0).round() as u32;
        let temperature_c = cols[6].parse::<f64>().unwrap_or(0.0).round() as u32;

        rows.push(NvidiaSmiRow {
            pci_bus_norm,
            pci_bus_raw,
            vram_total_mb,
            vram_used_mb,
            utilization_pct,
            temperature_c,
        });
    }
    rows
}

/// Maps normalized PCI bus ID (e.g. `0000:21:00.0`) -> `/dev/dri/renderD128`.
fn discover_drm_render_nodes() -> HashMap<String, String> {
    let mut map = HashMap::new();
    let drm_dir = Path::new("/sys/class/drm");
    let entries = match fs::read_dir(drm_dir) {
        Ok(e) => e,
        Err(_) => return map,
    };

    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("renderD") {
            continue;
        }
        let dev_link = entry.path().join("device");
        if let Ok(target) = fs::read_link(&dev_link) {
            if let Some(bus_name) = target.file_name().and_then(|s| s.to_str()) {
                let norm = normalize_pci_bus(bus_name);
                map.insert(norm, format!("/dev/dri/{}", name));
            }
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_enumerates_hardware_gpus_and_telemetry() {
        let engine = VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB)
            .expect("VulkanEngine::new must succeed on host");
        let devices = engine.enumerate_devices();
        assert!(!devices.is_empty(), "expected at least one Vulkan GPU");
        for dev in &devices {
            assert!(dev.supports_vulkan);
            assert!(
                dev.vram_total_mb > 0,
                "expected positive VRAM for {}",
                dev.device_name
            );
            assert!(dev.render_node.starts_with("/dev/dri/renderD"));
        }
        let telem = engine.telemetry();
        assert_eq!(telem.len(), devices.len());
        for t in &telem {
            assert_eq!(
                t.vram_usable_mb,
                t.vram_total_mb.saturating_sub(DEFAULT_HOST_VRAM_RESERVE_MB)
            );
            assert_eq!(t.vram_reserved_min_mb, 0);
            assert_eq!(t.vram_allocated_current_mb, 0);
            assert_eq!(t.vram_burst_free_mb, t.vram_usable_mb);
        }
    }

    #[test]
    fn vulkan_spirv_compute_verify_executes_on_real_gpu() {
        let engine = VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine::new");
        let (ctx_id, info, _quota) = engine
            .create_context(0, Some(512), None, None)
            .expect("create_context");

        let elements = 65_536u32;
        let multiplier = 2.5f32;
        let (gpu_name, out_elems, checksum, exec_us) = engine
            .run_compute_verify(ctx_id, elements, multiplier)
            .expect("run_compute_verify must succeed on RTX A5000");

        assert_eq!(gpu_name, info.device_name);
        assert_eq!(out_elems, elements);
        assert!(checksum > 0.0);
        assert!(exec_us < 5_000_000);

        // Verify buffer alloc/upload/readback + quota enforcement.
        let buf_id = engine
            .allocate_buffer(ctx_id, 4096, 0)
            .expect("allocate_buffer");
        let payload = b"InfiniGPU real Vulkan buffer roundtrip!";
        engine
            .upload_buffer(ctx_id, buf_id, 0, payload)
            .expect("upload_buffer");
        let readback = engine
            .read_buffer(ctx_id, buf_id, 0, payload.len() as u64)
            .expect("read_buffer");
        assert_eq!(readback, payload);

        // Quota exceeded check (context quota is 512 MiB).
        let quota_err = engine.allocate_buffer(ctx_id, 1024 * 1024 * 1024, 0);
        assert!(matches!(
            quota_err,
            Err(EngineError::VramQuotaExceeded { .. })
        ));

        engine.free_buffer(ctx_id, buf_id).expect("free_buffer");
        engine.destroy_context(ctx_id).expect("destroy_context");
    }

    #[test]
    fn scheduler_least_loaded_multiplexing() {
        let engine = VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine::new");
        let gpu_count = engine.gpu_count();
        let g1 = engine
            .acquire_session_gpu(None, Some(2048), Some(8192))
            .expect("slot 1");
        let g2 = engine
            .acquire_session_gpu(None, Some(2048), Some(8192))
            .expect("slot 2");
        if gpu_count >= 2 {
            assert_ne!(
                g1.info.gpu_index, g2.info.gpu_index,
                "least-loaded should spread across GPUs"
            );
        }
        engine.release_session_gpu(g1.lease_id);
        engine.release_session_gpu(g2.lease_id);
    }

    #[test]
    fn elastic_8_vm_contention_reclaim_and_12th_rejection() {
        // Scale the per-VM unit so this test verifies identical 11-unit contention,
        // reclaim, and 12th-VM rejection invariants on 24 GiB, 16 GiB, 12 GiB, and 8 GiB GPUs.
        let probe = VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("probe");
        let gpu0_total = probe.get_gpu_info(0).expect("gpu0").vram_total_mb;
        let unit_mb: u64 = if gpu0_total >= 11 * 2048 {
            2048
        } else if gpu0_total >= 11 * 1024 {
            1024
        } else if gpu0_total >= 11 * 512 {
            512
        } else if gpu0_total >= 11 * 256 {
            256
        } else {
            return;
        };
        let target_usable_mb: u64 = 11 * unit_mb;
        let max_mb: u64 = 4 * unit_mb;
        let reserve_mb = gpu0_total - target_usable_mb;
        drop(probe);

        let engine = VulkanEngine::new(reserve_mb).expect("VulkanEngine::new");
        assert_eq!(engine.usable_vram_mb(0), target_usable_mb);

        // 1. Admit 8 VMs at 1 unit min / 4 units max (8 units min <= 11 units usable).
        let mut ctx_ids = Vec::new();
        for i in 0..8 {
            let (cid, _, cur) = engine
                .create_context(0, None, Some(unit_mb), Some(max_mb))
                .unwrap_or_else(|e| panic!("VM {} should be admitted: {e}", i + 1));
            assert_eq!(cur, unit_mb);
            ctx_ids.push(cid);
        }

        let telem = engine.telemetry();
        let g0 = &telem[0];
        assert_eq!(g0.active_vms, 8);
        assert_eq!(g0.vram_usable_mb, target_usable_mb);
        assert_eq!(g0.vram_reserved_min_mb, 8 * unit_mb);
        assert_eq!(g0.vram_allocated_current_mb, 8 * unit_mb);
        assert_eq!(g0.vram_burst_free_mb, 3 * unit_mb);

        // 2. VM 1 bursts from 1 unit -> 4 units using the 3-unit free burst pool.
        let burst1 = engine.request_vram(ctx_ids[0], max_mb).expect("VM 1 burst");
        assert_eq!(burst1.current_mb, max_mb);
        assert_eq!(burst1.granted_mb, 3 * unit_mb);
        assert_eq!(burst1.reclaimed_from_peers_mb, 0);

        let g0 = &engine.telemetry()[0];
        assert_eq!(g0.vram_allocated_current_mb, target_usable_mb);
        assert_eq!(g0.vram_burst_free_mb, 0);

        // 3. VM 2 requests 3 units -> triggers reclaim from VM 1 (2 units reclaimed).
        let burst2 = engine.request_vram(ctx_ids[1], 3 * unit_mb).expect("VM 2 burst");
        assert_eq!(burst2.current_mb, 3 * unit_mb);
        assert_eq!(burst2.granted_mb, 2 * unit_mb);
        assert_eq!(burst2.reclaimed_from_peers_mb, 2 * unit_mb);

        // Verify VM 1 was reclaimed to 2 units and NO VM dropped below min_mb.
        let (vm1_min, vm1_max, vm1_cur) = engine.get_context_vram(ctx_ids[0]).unwrap();
        assert_eq!((vm1_min, vm1_max, vm1_cur), (unit_mb, max_mb, 2 * unit_mb));
        for &cid in &ctx_ids {
            let (mn, _mx, cur) = engine.get_context_vram(cid).unwrap();
            assert!(
                cur >= mn,
                "VM context {cid} dropped below min_mb ({cur} < {mn})"
            );
        }

        // 4. Test explicit release_vram back toward min_mb.
        let rel = engine.release_vram(ctx_ids[1], unit_mb).expect("VM 2 release");
        assert_eq!(rel.current_mb, unit_mb);

        // 5. Admit VMs 9, 10, 11 (total 11 * unit_mb <= target_usable_mb).
        for i in 8..11 {
            let (cid, _, cur) = engine
                .create_context(0, None, Some(unit_mb), Some(max_mb))
                .unwrap_or_else(|e| panic!("VM {} should be admitted: {e}", i + 1));
            assert_eq!(cur, unit_mb);
            ctx_ids.push(cid);
        }
        // Everyone must still be >= unit_mb and total allocated <= target_usable_mb.
        for &cid in &ctx_ids {
            let (mn, _, cur) = engine.get_context_vram(cid).unwrap();
            assert_eq!(cur, mn);
        }

        // 6. 12th VM (12 units min > 11 units usable) MUST be cleanly rejected!
        let err12 = engine.create_context(0, None, Some(unit_mb), Some(max_mb));
        assert!(
            matches!(err12, Err(EngineError::InsufficientVram { .. })),
            "expected InsufficientVram for 12th VM, got {:?}",
            err12
        );

        for cid in ctx_ids {
            engine.destroy_context(cid).expect("destroy_context");
        }
    }

    #[test]
    fn cross_tenant_context_isolation_blocks_other_sessions() {
        let engine = VulkanEngine::new(DEFAULT_HOST_VRAM_RESERVE_MB).expect("VulkanEngine");
        let lease_a = engine.acquire_session_gpu(Some(0), None, None).unwrap();
        let lease_b = engine.acquire_session_gpu(Some(0), None, None).unwrap();

        let resp = engine.handle_rpc_for_session(
            GpuRpcRequest::CreateContext {
                gpu_index: lease_a.info.gpu_index,
                vram_quota_mb: Some(128),
                vram_min_mb: None,
                vram_max_mb: None,
            },
            Some(lease_a.lease_id),
        );
        let ctx_a = match resp {
            GpuRpcResponse::ContextCreated { context_id, .. } => context_id,
            other => panic!("expected ContextCreated, got {other:?}"),
        };

        // Tenant B must be denied every context_id-taking RPC against Tenant A's context.
        for bad_req in [
            GpuRpcRequest::RequestVram {
                context_id: ctx_a,
                target_mb: 256,
            },
            GpuRpcRequest::ReleaseVram {
                context_id: ctx_a,
                target_mb: 64,
            },
            GpuRpcRequest::AllocateBuffer {
                context_id: ctx_a,
                size_bytes: 1024,
                usage: 0,
            },
            GpuRpcRequest::ReadBuffer {
                context_id: ctx_a,
                buffer_id: 1,
                offset: 0,
                size: 64,
            },
            GpuRpcRequest::DestroyContext { context_id: ctx_a },
        ] {
            match engine.handle_rpc_for_session(bad_req, Some(lease_b.lease_id)) {
                GpuRpcResponse::Error { message, .. } => {
                    assert!(
                        message.contains("permission denied"),
                        "expected permission denied, got: {message}"
                    );
                }
                other => panic!("cross-tenant RPC must fail with Error, got {other:?}"),
            }
        }

        // Tenant B must also be blocked from forging a VramReclaimAck for Tenant A's context.
        let ack_applied = engine.handle_reclaim_ack_for_session(
            VramReclaimAck {
                context_id: ctx_a,
                released_mb: 64,
                new_current_mb: 64,
            },
            Some(lease_b.lease_id),
        );
        assert!(!ack_applied, "cross-tenant VramReclaimAck must be rejected");

        // Tenant A can still cleanly destroy its own context.
        let ok_destroy = engine.handle_rpc_for_session(
            GpuRpcRequest::DestroyContext { context_id: ctx_a },
            Some(lease_a.lease_id),
        );
        assert!(matches!(ok_destroy, GpuRpcResponse::Ok { .. }));
        engine.release_session_gpu(lease_a.lease_id);
        engine.release_session_gpu(lease_b.lease_id);
    }

    #[test]
    fn nvidia_smi_matching_strictly_gated_on_vendor_and_pci_bus() {
        let smi_rows = vec![NvidiaSmiRow {
            pci_bus_norm: "0000:01:00.0".into(),
            pci_bus_raw: "00000000:01:00.0".into(),
            vram_total_mb: 24576,
            vram_used_mb: 1200,
            utilization_pct: 42,
            temperature_c: 61,
        }];

        // Non-NVIDIA GPUs must NEVER match nvidia-smi rows even if they share index 0 or bus string.
        assert!(match_nvidia_smi_row(PCI_VENDOR_AMD, Some("0000:01:00.0"), &smi_rows).is_none());
        assert!(match_nvidia_smi_row(PCI_VENDOR_INTEL, Some("0000:00:02.0"), &smi_rows).is_none());
        assert!(match_nvidia_smi_row(PCI_VENDOR_INTEL, None, &smi_rows).is_none());

        // NVIDIA GPU with mismatched PCI bus must NOT match a different card's row.
        assert!(match_nvidia_smi_row(PCI_VENDOR_NVIDIA, Some("0000:02:00.0"), &smi_rows).is_none());
        assert!(match_nvidia_smi_row(PCI_VENDOR_NVIDIA, None, &smi_rows).is_none());

        // NVIDIA GPU with matching PCI bus (with 8-digit domain normalized to 4) matches cleanly.
        let matched = match_nvidia_smi_row(PCI_VENDOR_NVIDIA, Some("00000000:01:00.0"), &smi_rows)
            .expect("matching NVIDIA PCI bus must resolve");
        assert_eq!(matched.vram_total_mb, 24576);
        assert_eq!(matched.temperature_c, 61);
    }

    #[test]
    fn gpu_ordering_sorts_by_device_type_then_pci_bus() {
        let mut items = vec![
            (vk::PhysicalDeviceType::INTEGRATED_GPU, Some("0000:00:02.0"), "Intel iGPU"),
            (vk::PhysicalDeviceType::DISCRETE_GPU, Some("0000:21:00.0"), "NVIDIA B"),
            (vk::PhysicalDeviceType::OTHER, Some("0000:00:01.0"), "Other GPU"),
            (vk::PhysicalDeviceType::DISCRETE_GPU, Some("0000:01:00.0"), "AMD A"),
        ];
        items.sort_by(|a, b| {
            device_type_rank(a.0)
                .cmp(&device_type_rank(b.0))
                .then_with(|| a.1.unwrap_or("zzzz").cmp(b.1.unwrap_or("zzzz")))
                .then_with(|| a.2.cmp(b.2))
        });
        let names: Vec<&str> = items.into_iter().map(|i| i.2).collect();
        assert_eq!(names, vec!["AMD A", "NVIDIA B", "Intel iGPU", "Other GPU"]);
    }

    #[test]
    fn amd_and_intel_sysfs_telemetry_parsing() {
        let base = std::env::temp_dir().join(format!(
            "infinigpu-sysfs-test-{}",
            std::process::id()
        ));
        let amd_dir = base.join("amd");
        let amd_hwmon = amd_dir.join("hwmon").join("hwmon2");
        let intel_dir = base.join("intel");
        let intel_hwmon = intel_dir.join("hwmon").join("hwmon0");
        fs::create_dir_all(&amd_hwmon).unwrap();
        fs::create_dir_all(&intel_hwmon).unwrap();

        fs::write(amd_dir.join("mem_info_vram_total"), format!("{}\n", 16u64 * 1024 * 1024 * 1024)).unwrap();
        fs::write(amd_dir.join("mem_info_vram_used"), format!("{}\n", 2048u64 * 1024 * 1024)).unwrap();
        fs::write(amd_dir.join("gpu_busy_percent"), "67\n").unwrap();
        fs::write(amd_hwmon.join("temp1_input"), "58000\n").unwrap();

        fs::write(intel_hwmon.join("temp1_input"), "49500\n").unwrap();

        let amd = read_amd_sysfs_telemetry(&amd_dir);
        assert_eq!(amd.vram_total_mb, Some(16384));
        assert_eq!(amd.vram_used_mb, Some(2048));
        assert_eq!(amd.utilization_pct, Some(67));
        assert_eq!(amd.temperature_c, Some(58));

        let intel = read_intel_sysfs_telemetry(&intel_dir);
        assert_eq!(intel.temperature_c, Some(49));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn small_vram_reserve_cap_and_default_min_clamp() {
        // 2 GiB iGPU/APU: reserve capped to 2048 / 4 = 512 MiB -> usable = 1536 MiB.
        assert_eq!(effective_host_vram_reserve_mb(2048, DEFAULT_HOST_VRAM_RESERVE_MB), 512);
        let usable_2g = 2048 - effective_host_vram_reserve_mb(2048, DEFAULT_HOST_VRAM_RESERVE_MB);
        assert_eq!(usable_2g, 1536);

        // Unrequested default min clamps to usable_vram_mb (1536) instead of rejecting at 2048.
        assert_eq!(effective_session_min_vram_mb(None, usable_2g), 1536);
        // Explicit request above usable is preserved so admission rejects accurately.
        assert_eq!(effective_session_min_vram_mb(Some(2048), usable_2g), 2048);

        // Large discrete GPUs keep the full configured 1024 MiB reserve and 2048 MiB default min.
        assert_eq!(effective_host_vram_reserve_mb(24576, DEFAULT_HOST_VRAM_RESERVE_MB), 1024);
        assert_eq!(effective_session_min_vram_mb(None, 23552), DEFAULT_VRAM_MIN_MB);
    }
}
