//! Cross-platform Khronos Vulkan ICD guest driver for InfiniGPU.
//!
//! Compiles as a shared library for both:
//! - Linux (`x86_64-unknown-linux-gnu` -> `libinfinigpu_vk_icd.so`)
//! - Windows (`x86_64-pc-windows-gnu` -> `infinigpu_vk_icd.dll`)
//!
//! Forwards Vulkan device enumeration, context lifecycle, resources, and
//! batched command streams over `TCP_NODELAY` (plaintext or optional TLS) to
//! `infinigpu-host` using `infinigpu-proto` (`ClientKind::GuestIcd`).

// All exported `vk*` C ABI entrypoints follow the Khronos Vulkan specification's
// pointer and handle validity contracts.
#![allow(clippy::missing_safety_doc)]

pub mod cmd_stream;
pub mod memory;
pub mod rpc;
pub mod vk_types;
pub mod wsi;

use cmd_stream::{cmd_buf_ref, CommandPoolManager};
use infinigpu_proto::vk_rpc::{self, VkRpcReq, VkRpcResp};
use infinigpu_proto::{GpuRpcRequest, GpuRpcResponse, PhysicalDeviceInfo};
use memory::MemoryManager;
use rpc::{IcdError, RpcClient, RpcConfig};
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use vk::Handle;
use vk_types::*;

// ---------------------------------------------------------------------------
// FFI panic guard & shared pub(crate) helpers (also used by `wsi.rs`)
// ---------------------------------------------------------------------------

/// Guards an FFI entrypoint so a Rust panic can never unwind across the C ABI
/// boundary (which is undefined behavior).
#[inline]
pub(crate) fn ffi_guard<T>(default: T, f: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(default)
}

#[inline]
pub(crate) fn vk_result_from_err(e: &IcdError, fallback: vk::Result) -> vk::Result {
    match e {
        IcdError::HostError { vk_result, .. } => vk::Result::from_raw(*vk_result),
        _ => fallback,
    }
}

#[inline]
pub(crate) unsafe fn device_context_id(device: vk::Device) -> Option<u64> {
    let raw = device.as_raw() as *const IcdDevice;
    if raw.is_null() {
        None
    } else {
        Some((*raw).context_id)
    }
}

#[inline]
pub(crate) unsafe fn queue_context_id(queue: vk::Queue) -> Option<u64> {
    let raw = queue.as_raw() as *const IcdQueue;
    if raw.is_null() {
        None
    } else {
        Some((*raw).context_id)
    }
}

#[inline]
pub(crate) unsafe fn physical_device_queue_family_count(phys: vk::PhysicalDevice) -> u32 {
    let raw = phys.as_raw() as *const IcdPhysicalDevice;
    if raw.is_null() {
        0
    } else {
        (*raw).queue_family_count()
    }
}

#[inline]
unsafe fn slice_from_raw<'a, T>(ptr: *const T, count: u32) -> &'a [T] {
    if count == 0 || ptr.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, count as usize)
    }
}

#[inline]
unsafe fn cstr_to_string(ptr: *const c_char, default: &str) -> String {
    if ptr.is_null() {
        return default.to_string();
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(str::to_owned)
        .unwrap_or_else(|_| default.to_string())
}

/// Walks a const `p_next` chain looking for the first structure matching `target`.
unsafe fn find_pnext_const<T>(mut p_next: *const c_void, target: vk::StructureType) -> Option<&'static T> {
    while !p_next.is_null() {
        let base = &*(p_next as *const vk::BaseInStructure<'_>);
        if base.s_type == target {
            return Some(&*(p_next as *const T));
        }
        p_next = base.p_next as *const c_void;
    }
    None
}

// ---------------------------------------------------------------------------
// Dispatchable Vulkan ICD object wrappers
// ---------------------------------------------------------------------------
// Every dispatchable Vulkan handle MUST start with `loader_magic: usize`
// initialized to `ICD_LOADER_MAGIC` (0x01CDC0DE) at offset 0.

#[repr(C)]
pub(crate) struct IcdInstance {
    pub(crate) loader_magic: usize,
    // Heap-pinned `Box`es guarantee raw `VkPhysicalDevice` pointers stay valid
    // across `Vec` reallocations and subsequent enumerations.
    #[allow(clippy::vec_box)]
    physical_devices: Mutex<Vec<Box<IcdPhysicalDevice>>>,
}

#[repr(C)]
pub(crate) struct IcdPhysicalDevice {
    pub(crate) loader_magic: usize,
    info: PhysicalDeviceInfo,
    detailed: OnceLock<Option<Box<vk_rpc::VkPhysicalDeviceInfo>>>,
    format_cache: Mutex<HashMap<i32, vk::FormatProperties>>,
}

impl IcdPhysicalDevice {
    fn new(info: PhysicalDeviceInfo) -> Self {
        Self {
            loader_magic: ICD_LOADER_MAGIC,
            info,
            detailed: OnceLock::new(),
            format_cache: Mutex::new(HashMap::new()),
        }
    }

    fn detailed(&self) -> Option<&vk_rpc::VkPhysicalDeviceInfo> {
        self.detailed
            .get_or_init(|| {
                match RpcClient::global().call_vk_bin(&VkRpcReq::GetPhysicalDeviceInfo {
                    gpu_index: self.info.gpu_index,
                }) {
                    Ok(VkRpcResp::PhysicalDeviceInfo(info)) => {
                        let mut cache = self.format_cache.lock().unwrap_or_else(|p| p.into_inner());
                        for entry in &info.format_properties {
                            cache.insert(entry.format, to_vk_format_properties(entry.properties));
                        }
                        Some(info)
                    }
                    _ => None,
                }
            })
            .as_deref()
    }

    pub(crate) fn queue_family_count(&self) -> u32 {
        self.detailed()
            .map(|d| d.queue_families.len() as u32)
            .unwrap_or(0)
    }

    fn format_properties(&self, format: i32) -> vk::FormatProperties {
        let _ = self.detailed();
        if let Some(props) = self
            .format_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&format)
            .copied()
        {
            return props;
        }
        let fetched = match RpcClient::global().call_vk_bin(
            &VkRpcReq::GetPhysicalDeviceFormatProperties {
                gpu_index: self.info.gpu_index,
                format,
            },
        ) {
            Ok(VkRpcResp::FormatProperties(p)) => to_vk_format_properties(p),
            _ => vk::FormatProperties::default(),
        };
        self.format_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(format, fetched);
        fetched
    }
}

#[repr(C)]
pub(crate) struct IcdQueue {
    pub(crate) loader_magic: usize,
    pub(crate) context_id: u64,
    pub(crate) family_index: u32,
    pub(crate) queue_index: u32,
    device: *const IcdDevice,
}

// SAFETY: `IcdQueue` is owned by `IcdDevice` and all mutable access to `IcdDevice`
// goes through internal `Mutex`es.
unsafe impl Send for IcdQueue {}
unsafe impl Sync for IcdQueue {}

impl IcdQueue {
    pub(crate) fn device(&self) -> &IcdDevice {
        // SAFETY: `IcdQueue` never outlives its owning `IcdDevice`.
        unsafe { &*self.device }
    }
}

#[repr(C)]
pub(crate) struct IcdDevice {
    pub(crate) loader_magic: usize,
    context_id: u64,
    #[allow(dead_code)]
    gpu_index: u32,
    // Heap-pinned `Box<IcdQueue>` entries so `VkQueue` pointers stay valid until `vkDestroyDevice`.
    #[allow(clippy::vec_box)]
    queues: Mutex<HashMap<(u32, u32), Box<IcdQueue>>>,
    memory: MemoryManager,
    cmd_pools: CommandPoolManager,
    next_pipeline_cache_id: AtomicU64,
}

#[inline]
unsafe fn dev_ref<'a>(device: vk::Device) -> Option<&'a IcdDevice> {
    let raw = device.as_raw() as *const IcdDevice;
    if raw.is_null() {
        None
    } else {
        Some(&*raw)
    }
}

#[inline]
unsafe fn queue_ref<'a>(queue: vk::Queue) -> Option<&'a IcdQueue> {
    let raw = queue.as_raw() as *const IcdQueue;
    if raw.is_null() {
        None
    } else {
        Some(&*raw)
    }
}

#[inline]
unsafe fn phys_ref<'a>(phys: vk::PhysicalDevice) -> Option<&'a IcdPhysicalDevice> {
    let raw = phys.as_raw() as *const IcdPhysicalDevice;
    if raw.is_null() {
        None
    } else {
        Some(&*raw)
    }
}

const CORE_INSTANCE_EXTENSIONS: &[(&str, u32)] = &[
    ("VK_KHR_get_physical_device_properties2", 2),
    ("VK_KHR_external_memory_capabilities", 1),
    ("VK_KHR_external_semaphore_capabilities", 1),
    ("VK_KHR_external_fence_capabilities", 1),
];

// ---------------------------------------------------------------------------
// Public Rust helper API
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ComputeVerifyResult {
    pub gpu_name: String,
    pub elements: u32,
    pub checksum: f64,
    pub hardware_vulkan: bool,
    pub exec_us: u32,
}

/// Configures the global RPC client endpoint (useful for tests and embedded callers).
pub fn configure_rpc_endpoint(host: &str, ticket: Option<&str>, vm_id: Option<&str>) {
    RpcClient::global().reconfigure(RpcConfig::parse(host, ticket, vm_id));
}

/// Resets the global RPC client so the next call reads `INFINIGPU_HOST`,
/// `INFINIGPU_TICKET`, and `INFINIGPU_VM_ID` from the process environment.
pub fn reset_rpc_endpoint() {
    RpcClient::global().reset_to_env();
}

/// Fetches the list of physical GPUs exposed by `infinigpu-host`.
pub fn enumerate_devices() -> Result<Vec<PhysicalDeviceInfo>, IcdError> {
    match RpcClient::global().call(&GpuRpcRequest::EnumeratePhysicalDevices)? {
        GpuRpcResponse::Devices { devices, .. } => Ok(devices),
        GpuRpcResponse::Error { vk_result, message } => {
            Err(IcdError::HostError { vk_result, message })
        }
        other => Err(IcdError::UnexpectedResponse(format!("{other:?}"))),
    }
}

#[derive(Debug, Clone)]
pub struct VramAdjustmentInfo {
    pub context_id: u64,
    pub min_mb: u64,
    pub max_mb: u64,
    pub current_mb: u64,
    pub granted_mb: u64,
    pub reclaimed_from_peers_mb: u64,
    pub reason: String,
}

/// Requests elastic VRAM burst expansion for `context_id` up to `target_mb`.
pub fn request_vram(context_id: u64, target_mb: u64) -> Result<VramAdjustmentInfo, IcdError> {
    match RpcClient::global().request_vram(context_id, target_mb)? {
        GpuRpcResponse::VramAdjusted {
            context_id,
            min_mb,
            max_mb,
            current_mb,
            granted_mb,
            reclaimed_from_peers_mb,
            reason,
        } => Ok(VramAdjustmentInfo {
            context_id,
            min_mb,
            max_mb,
            current_mb,
            granted_mb,
            reclaimed_from_peers_mb,
            reason,
        }),
        GpuRpcResponse::Error { vk_result, message } => {
            Err(IcdError::HostError { vk_result, message })
        }
        other => Err(IcdError::UnexpectedResponse(format!("{other:?}"))),
    }
}

/// Cooperatively releases unused burst VRAM for `context_id` back toward `target_mb`.
pub fn release_vram(context_id: u64, target_mb: u64) -> Result<VramAdjustmentInfo, IcdError> {
    match RpcClient::global().release_vram(context_id, target_mb)? {
        GpuRpcResponse::VramAdjusted {
            context_id,
            min_mb,
            max_mb,
            current_mb,
            granted_mb,
            reclaimed_from_peers_mb,
            reason,
        } => Ok(VramAdjustmentInfo {
            context_id,
            min_mb,
            max_mb,
            current_mb,
            granted_mb,
            reclaimed_from_peers_mb,
            reason,
        }),
        GpuRpcResponse::Error { vk_result, message } => {
            Err(IcdError::HostError { vk_result, message })
        }
        other => Err(IcdError::UnexpectedResponse(format!("{other:?}"))),
    }
}

/// Executes a real hardware compute verification workload on `infinigpu-host`
/// for the specified GPU index.
pub fn run_compute_verify(
    gpu_index: u32,
    elements: u32,
    multiplier: f32,
) -> Result<ComputeVerifyResult, IcdError> {
    let client = RpcClient::global();

    let context_id = match client.call(&GpuRpcRequest::CreateContext {
        gpu_index,
        vram_quota_mb: None,
        vram_min_mb: None,
        vram_max_mb: None,
    })? {
        GpuRpcResponse::ContextCreated { context_id, .. } => context_id,
        GpuRpcResponse::Error { vk_result, message } => {
            return Err(IcdError::HostError { vk_result, message });
        }
        other => return Err(IcdError::UnexpectedResponse(format!("{other:?}"))),
    };

    let verify_res = client.call(&GpuRpcRequest::RunComputeVerify {
        context_id,
        elements,
        multiplier,
    });

    let _ = client.call(&GpuRpcRequest::DestroyContext { context_id });

    match verify_res? {
        GpuRpcResponse::ComputeVerified {
            gpu_name,
            elements,
            checksum,
            hardware_vulkan,
            exec_us,
        } => Ok(ComputeVerifyResult {
            gpu_name,
            elements,
            checksum,
            hardware_vulkan,
            exec_us,
        }),
        GpuRpcResponse::Error { vk_result, message } => {
            Err(IcdError::HostError { vk_result, message })
        }
        other => Err(IcdError::UnexpectedResponse(format!("{other:?}"))),
    }
}

// ---------------------------------------------------------------------------
// C ABI Verification Entrypoint
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "system" fn infinigpu_icd_run_compute_verify(
    gpu_index: u32,
    elements: u32,
    multiplier: f32,
    out_checksum: *mut f64,
    out_exec_us: *mut u32,
) -> i32 {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST.as_raw(), || {
        match run_compute_verify(gpu_index, elements, multiplier) {
            Ok(res) => {
                if !out_checksum.is_null() {
                    *out_checksum = res.checksum;
                }
                if !out_exec_us.is_null() {
                    *out_exec_us = res.exec_us;
                }
                vk::Result::SUCCESS.as_raw()
            }
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST).as_raw(),
        }
    })
}

// ---------------------------------------------------------------------------
// Khronos Vulkan ICD Loader Interface Entrypoints
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(
    p_supported_version: *mut u32,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_supported_version.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let loader_version = *p_supported_version;
        if loader_version < 1 {
            return vk::Result::ERROR_INCOMPATIBLE_DRIVER;
        }
        if loader_version > SUPPORTED_ICD_INTERFACE_VERSION {
            *p_supported_version = SUPPORTED_ICD_INTERFACE_VERSION;
        }
        vk::Result::SUCCESS
    })
}

fn resolve_physical_device_proc(name: &str) -> PfnVkVoidFunction {
    let p = match name {
        "vkGetPhysicalDeviceProperties" => vkGetPhysicalDeviceProperties as *mut c_void,
        "vkGetPhysicalDeviceProperties2" | "vkGetPhysicalDeviceProperties2KHR" => {
            vkGetPhysicalDeviceProperties2 as *mut c_void
        }
        "vkGetPhysicalDeviceFeatures" => vkGetPhysicalDeviceFeatures as *mut c_void,
        "vkGetPhysicalDeviceFeatures2" | "vkGetPhysicalDeviceFeatures2KHR" => {
            vkGetPhysicalDeviceFeatures2 as *mut c_void
        }
        "vkGetPhysicalDeviceFormatProperties" => vkGetPhysicalDeviceFormatProperties as *mut c_void,
        "vkGetPhysicalDeviceFormatProperties2" | "vkGetPhysicalDeviceFormatProperties2KHR" => {
            vkGetPhysicalDeviceFormatProperties2 as *mut c_void
        }
        "vkGetPhysicalDeviceImageFormatProperties" => {
            vkGetPhysicalDeviceImageFormatProperties as *mut c_void
        }
        "vkGetPhysicalDeviceImageFormatProperties2"
        | "vkGetPhysicalDeviceImageFormatProperties2KHR" => {
            vkGetPhysicalDeviceImageFormatProperties2 as *mut c_void
        }
        "vkGetPhysicalDeviceSparseImageFormatProperties" => {
            vkGetPhysicalDeviceSparseImageFormatProperties as *mut c_void
        }
        "vkGetPhysicalDeviceSparseImageFormatProperties2"
        | "vkGetPhysicalDeviceSparseImageFormatProperties2KHR" => {
            vkGetPhysicalDeviceSparseImageFormatProperties2 as *mut c_void
        }
        "vkGetPhysicalDeviceToolProperties" | "vkGetPhysicalDeviceToolPropertiesEXT" => {
            vkGetPhysicalDeviceToolProperties as *mut c_void
        }
        "vkGetPhysicalDeviceExternalBufferProperties"
        | "vkGetPhysicalDeviceExternalBufferPropertiesKHR" => {
            vkGetPhysicalDeviceExternalBufferProperties as *mut c_void
        }
        "vkGetPhysicalDeviceExternalFenceProperties"
        | "vkGetPhysicalDeviceExternalFencePropertiesKHR" => {
            vkGetPhysicalDeviceExternalFenceProperties as *mut c_void
        }
        "vkGetPhysicalDeviceExternalSemaphoreProperties"
        | "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR" => {
            vkGetPhysicalDeviceExternalSemaphoreProperties as *mut c_void
        }
        "vkEnumerateDeviceLayerProperties" => vkEnumerateDeviceLayerProperties as *mut c_void,
        "vkGetPhysicalDeviceQueueFamilyProperties" => {
            vkGetPhysicalDeviceQueueFamilyProperties as *mut c_void
        }
        "vkGetPhysicalDeviceQueueFamilyProperties2"
        | "vkGetPhysicalDeviceQueueFamilyProperties2KHR" => {
            vkGetPhysicalDeviceQueueFamilyProperties2 as *mut c_void
        }
        "vkGetPhysicalDeviceMemoryProperties" => vkGetPhysicalDeviceMemoryProperties as *mut c_void,
        "vkGetPhysicalDeviceMemoryProperties2" | "vkGetPhysicalDeviceMemoryProperties2KHR" => {
            vkGetPhysicalDeviceMemoryProperties2 as *mut c_void
        }
        "vkEnumerateDeviceExtensionProperties" => {
            vkEnumerateDeviceExtensionProperties as *mut c_void
        }
        "vkCreateDevice" => vkCreateDevice as *mut c_void,
        _ => ptr::null_mut(),
    };
    if !p.is_null() {
        return p;
    }
    wsi::get_instance_proc_addr(name)
}

fn resolve_device_proc(name: &str) -> PfnVkVoidFunction {
    let p = match name {
        "vkDestroyDevice" => vkDestroyDevice as *mut c_void,
        "vkGetDeviceProcAddr" => vkGetDeviceProcAddr as *mut c_void,
        "vkGetDeviceQueue" => vkGetDeviceQueue as *mut c_void,
        "vkGetDeviceQueue2" => vkGetDeviceQueue2 as *mut c_void,
        "vkDeviceWaitIdle" => vkDeviceWaitIdle as *mut c_void,
        "vkQueueSubmit" => vkQueueSubmit as *mut c_void,
        "vkQueueSubmit2" | "vkQueueSubmit2KHR" => vkQueueSubmit2 as *mut c_void,
        "vkQueueWaitIdle" => vkQueueWaitIdle as *mut c_void,
        // Memory & buffers
        "vkAllocateMemory" => vkAllocateMemory as *mut c_void,
        "vkFreeMemory" => vkFreeMemory as *mut c_void,
        "vkMapMemory" => vkMapMemory as *mut c_void,
        "vkUnmapMemory" => vkUnmapMemory as *mut c_void,
        "vkFlushMappedMemoryRanges" => vkFlushMappedMemoryRanges as *mut c_void,
        "vkInvalidateMappedMemoryRanges" => vkInvalidateMappedMemoryRanges as *mut c_void,
        "vkCreateBuffer" => vkCreateBuffer as *mut c_void,
        "vkDestroyBuffer" => vkDestroyBuffer as *mut c_void,
        "vkGetBufferMemoryRequirements" => vkGetBufferMemoryRequirements as *mut c_void,
        "vkGetBufferMemoryRequirements2" | "vkGetBufferMemoryRequirements2KHR" => {
            vkGetBufferMemoryRequirements2 as *mut c_void
        }
        "vkBindBufferMemory" => vkBindBufferMemory as *mut c_void,
        "vkBindBufferMemory2" | "vkBindBufferMemory2KHR" => vkBindBufferMemory2 as *mut c_void,
        // Images & samplers
        "vkCreateImage" => vkCreateImage as *mut c_void,
        "vkDestroyImage" => vkDestroyImage as *mut c_void,
        "vkGetImageMemoryRequirements" => vkGetImageMemoryRequirements as *mut c_void,
        "vkGetImageMemoryRequirements2" | "vkGetImageMemoryRequirements2KHR" => {
            vkGetImageMemoryRequirements2 as *mut c_void
        }
        "vkBindImageMemory" => vkBindImageMemory as *mut c_void,
        "vkBindImageMemory2" | "vkBindImageMemory2KHR" => vkBindImageMemory2 as *mut c_void,
        "vkCreateImageView" => vkCreateImageView as *mut c_void,
        "vkDestroyImageView" => vkDestroyImageView as *mut c_void,
        "vkCreateSampler" => vkCreateSampler as *mut c_void,
        "vkDestroySampler" => vkDestroySampler as *mut c_void,
        // Maintenance3 / Maintenance4
        "vkGetDescriptorSetLayoutSupport" | "vkGetDescriptorSetLayoutSupportKHR" => {
            vkGetDescriptorSetLayoutSupport as *mut c_void
        }
        "vkGetDeviceBufferMemoryRequirements" | "vkGetDeviceBufferMemoryRequirementsKHR" => {
            vkGetDeviceBufferMemoryRequirements as *mut c_void
        }
        "vkGetDeviceImageMemoryRequirements" | "vkGetDeviceImageMemoryRequirementsKHR" => {
            vkGetDeviceImageMemoryRequirements as *mut c_void
        }
        "vkGetDeviceImageSparseMemoryRequirements"
        | "vkGetDeviceImageSparseMemoryRequirementsKHR" => {
            vkGetDeviceImageSparseMemoryRequirements as *mut c_void
        }
        // Shaders, descriptors & pipelines
        "vkCreateShaderModule" => vkCreateShaderModule as *mut c_void,
        "vkDestroyShaderModule" => vkDestroyShaderModule as *mut c_void,
        "vkCreateDescriptorSetLayout" => vkCreateDescriptorSetLayout as *mut c_void,
        "vkDestroyDescriptorSetLayout" => vkDestroyDescriptorSetLayout as *mut c_void,
        "vkCreateDescriptorPool" => vkCreateDescriptorPool as *mut c_void,
        "vkDestroyDescriptorPool" => vkDestroyDescriptorPool as *mut c_void,
        "vkResetDescriptorPool" => vkResetDescriptorPool as *mut c_void,
        "vkAllocateDescriptorSets" => vkAllocateDescriptorSets as *mut c_void,
        "vkFreeDescriptorSets" => vkFreeDescriptorSets as *mut c_void,
        "vkUpdateDescriptorSets" => vkUpdateDescriptorSets as *mut c_void,
        "vkCreatePipelineLayout" => vkCreatePipelineLayout as *mut c_void,
        "vkDestroyPipelineLayout" => vkDestroyPipelineLayout as *mut c_void,
        "vkCreatePipelineCache" => vkCreatePipelineCache as *mut c_void,
        "vkDestroyPipelineCache" => vkDestroyPipelineCache as *mut c_void,
        "vkGetPipelineCacheData" => vkGetPipelineCacheData as *mut c_void,
        "vkMergePipelineCaches" => vkMergePipelineCaches as *mut c_void,
        "vkCreateComputePipelines" => vkCreateComputePipelines as *mut c_void,
        "vkCreateGraphicsPipelines" => vkCreateGraphicsPipelines as *mut c_void,
        "vkDestroyPipeline" => vkDestroyPipeline as *mut c_void,
        // Render pass & framebuffer
        "vkCreateRenderPass" => vkCreateRenderPass as *mut c_void,
        "vkCreateRenderPass2" | "vkCreateRenderPass2KHR" => vkCreateRenderPass2 as *mut c_void,
        "vkDestroyRenderPass" => vkDestroyRenderPass as *mut c_void,
        "vkCreateFramebuffer" => vkCreateFramebuffer as *mut c_void,
        "vkDestroyFramebuffer" => vkDestroyFramebuffer as *mut c_void,
        // Sync & queries
        "vkCreateFence" => vkCreateFence as *mut c_void,
        "vkDestroyFence" => vkDestroyFence as *mut c_void,
        "vkWaitForFences" => vkWaitForFences as *mut c_void,
        "vkResetFences" => vkResetFences as *mut c_void,
        "vkGetFenceStatus" => vkGetFenceStatus as *mut c_void,
        "vkCreateSemaphore" => vkCreateSemaphore as *mut c_void,
        "vkDestroySemaphore" => vkDestroySemaphore as *mut c_void,
        "vkGetSemaphoreCounterValue" | "vkGetSemaphoreCounterValueKHR" => {
            vkGetSemaphoreCounterValue as *mut c_void
        }
        "vkWaitSemaphores" | "vkWaitSemaphoresKHR" => vkWaitSemaphores as *mut c_void,
        "vkSignalSemaphore" | "vkSignalSemaphoreKHR" => vkSignalSemaphore as *mut c_void,
        "vkCreateQueryPool" => vkCreateQueryPool as *mut c_void,
        "vkDestroyQueryPool" => vkDestroyQueryPool as *mut c_void,
        "vkGetQueryPoolResults" => vkGetQueryPoolResults as *mut c_void,
        "vkResetQueryPool" | "vkResetQueryPoolEXT" => vkResetQueryPool as *mut c_void,
        // Command pools & allocation
        "vkCreateCommandPool" => vkCreateCommandPool as *mut c_void,
        "vkDestroyCommandPool" => vkDestroyCommandPool as *mut c_void,
        "vkResetCommandPool" => vkResetCommandPool as *mut c_void,
        "vkTrimCommandPool" | "vkTrimCommandPoolKHR" => vkTrimCommandPool as *mut c_void,
        "vkAllocateCommandBuffers" => vkAllocateCommandBuffers as *mut c_void,
        "vkFreeCommandBuffers" => vkFreeCommandBuffers as *mut c_void,
        _ => ptr::null_mut(),
    };
    if !p.is_null() {
        return p;
    }
    let p = cmd_stream::get_device_proc_addr(name);
    if !p.is_null() {
        return p;
    }
    let p = wsi::get_device_proc_addr(name);
    if p.is_null() && std::env::var("INFINIGPU_ICD_DEBUG").is_ok() {
        eprintln!("[infinigpu-icd] unresolved device proc: {name}");
    }
    p
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(
    instance: vk::Instance,
    p_name: *const c_char,
) -> PfnVkVoidFunction {
    ffi_guard(ptr::null_mut(), || {
        if p_name.is_null() {
            return ptr::null_mut();
        }
        let Ok(name) = CStr::from_ptr(p_name).to_str() else {
            return ptr::null_mut();
        };

        // Global functions (valid even when `instance` is null).
        match name {
            "vkEnumerateInstanceVersion" => return vkEnumerateInstanceVersion as *mut c_void,
            "vkEnumerateInstanceExtensionProperties" => {
                return vkEnumerateInstanceExtensionProperties as *mut c_void;
            }
            "vkEnumerateInstanceLayerProperties" => {
                return vkEnumerateInstanceLayerProperties as *mut c_void;
            }
            "vkCreateInstance" => return vkCreateInstance as *mut c_void,
            "vkGetInstanceProcAddr" => return vk_icdGetInstanceProcAddr as *mut c_void,
            _ => {}
        }

        if instance.is_null() {
            return ptr::null_mut();
        }

        match name {
            "vkDestroyInstance" => return vkDestroyInstance as *mut c_void,
            "vkEnumeratePhysicalDevices" => return vkEnumeratePhysicalDevices as *mut c_void,
            "vkEnumeratePhysicalDeviceGroups" | "vkEnumeratePhysicalDeviceGroupsKHR" => {
                return vkEnumeratePhysicalDeviceGroups as *mut c_void;
            }
            _ => {}
        }

        let p = resolve_physical_device_proc(name);
        if !p.is_null() {
            return p;
        }
        let p = resolve_device_proc(name);
        if p.is_null() && std::env::var("INFINIGPU_ICD_DEBUG").is_ok() {
            eprintln!("[infinigpu-icd] unresolved instance proc: {name}");
        }
        p
    })
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetPhysicalDeviceProcAddr(
    instance: vk::Instance,
    p_name: *const c_char,
) -> PfnVkVoidFunction {
    ffi_guard(ptr::null_mut(), || {
        if instance.is_null() || p_name.is_null() {
            return ptr::null_mut();
        }
        let Ok(name) = CStr::from_ptr(p_name).to_str() else {
            return ptr::null_mut();
        };
        resolve_physical_device_proc(name)
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetDeviceProcAddr(
    device: vk::Device,
    p_name: *const c_char,
) -> PfnVkVoidFunction {
    ffi_guard(ptr::null_mut(), || {
        if device.is_null() || p_name.is_null() {
            return ptr::null_mut();
        }
        let Ok(name) = CStr::from_ptr(p_name).to_str() else {
            return ptr::null_mut();
        };
        resolve_device_proc(name)
    })
}

// ---------------------------------------------------------------------------
// Instance & Extension Enumeration
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumerateInstanceVersion(p_api_version: *mut u32) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_api_version.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        *p_api_version = vk::API_VERSION_1_3;
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumerateInstanceLayerProperties(
    p_property_count: *mut u32,
    _p_properties: *mut vk::LayerProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_property_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        *p_property_count = 0;
        vk::Result::SUCCESS
    })
}

unsafe fn enumerate_extensions(
    list: &[(String, u32)],
    p_property_count: *mut u32,
    p_properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    if p_properties.is_null() {
        *p_property_count = list.len() as u32;
        return vk::Result::SUCCESS;
    }
    let capacity = *p_property_count as usize;
    let count = capacity.min(list.len());
    for (i, (ext_name, spec_version)) in list.iter().take(count).enumerate() {
        let mut prop = vk::ExtensionProperties::default();
        write_c_string(&mut prop.extension_name, ext_name);
        prop.spec_version = *spec_version;
        *p_properties.add(i) = prop;
    }
    *p_property_count = count as u32;
    if count < list.len() {
        vk::Result::INCOMPLETE
    } else {
        vk::Result::SUCCESS
    }
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumerateInstanceExtensionProperties(
    p_layer_name: *const c_char,
    p_property_count: *mut u32,
    p_properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_property_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        if !p_layer_name.is_null() && !CStr::from_ptr(p_layer_name).to_bytes().is_empty() {
            *p_property_count = 0;
            return vk::Result::SUCCESS;
        }
        let mut seen = HashSet::new();
        let mut list = Vec::new();
        for &(name, ver) in CORE_INSTANCE_EXTENSIONS
            .iter()
            .chain(wsi::INSTANCE_EXTENSIONS.iter())
        {
            if seen.insert(name) {
                list.push((name.to_string(), ver));
            }
        }
        enumerate_extensions(&list, p_property_count, p_properties)
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateInstance(
    _p_create_info: *const vk::InstanceCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_instance: *mut vk::Instance,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_instance.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let inst = Box::new(IcdInstance {
            loader_magic: ICD_LOADER_MAGIC,
            physical_devices: Mutex::new(Vec::new()),
        });
        *p_instance = vk::Instance::from_raw(Box::into_raw(inst) as u64);
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyInstance(
    instance: vk::Instance,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if !instance.is_null() {
            drop(Box::from_raw(instance.as_raw() as *mut IcdInstance));
        }
    });
}

// ---------------------------------------------------------------------------
// Physical Device Enumeration & Cached Real Queries
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumeratePhysicalDevices(
    instance: vk::Instance,
    p_physical_device_count: *mut u32,
    p_physical_devices: *mut vk::PhysicalDevice,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if instance.is_null() || p_physical_device_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let inst = &*(instance.as_raw() as *const IcdInstance);
        let mut cache = inst
            .physical_devices
            .lock()
            .unwrap_or_else(|p| p.into_inner());

        if cache.is_empty() {
            match enumerate_devices() {
                Ok(devices) => {
                    for info in devices {
                        cache.push(Box::new(IcdPhysicalDevice::new(info)));
                    }
                }
                Err(IcdError::HostError { vk_result, .. }) => {
                    return vk::Result::from_raw(vk_result);
                }
                Err(_) => {
                    *p_physical_device_count = 0;
                    return vk::Result::SUCCESS;
                }
            }
        }

        if p_physical_devices.is_null() {
            *p_physical_device_count = cache.len() as u32;
            return vk::Result::SUCCESS;
        }

        let capacity = *p_physical_device_count as usize;
        let count = capacity.min(cache.len());
        for (i, dev) in cache.iter().take(count).enumerate() {
            let ptr: *const IcdPhysicalDevice = dev.as_ref();
            *p_physical_devices.add(i) = vk::PhysicalDevice::from_raw(ptr as u64);
        }
        *p_physical_device_count = count as u32;
        if count < cache.len() {
            vk::Result::INCOMPLETE
        } else {
            vk::Result::SUCCESS
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumeratePhysicalDeviceGroups(
    instance: vk::Instance,
    p_group_count: *mut u32,
    p_group_properties: *mut vk::PhysicalDeviceGroupProperties<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_group_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let mut dev_count = 0u32;
        let res = vkEnumeratePhysicalDevices(instance, &mut dev_count, ptr::null_mut());
        if res != vk::Result::SUCCESS {
            return res;
        }
        if p_group_properties.is_null() {
            *p_group_count = dev_count;
            return vk::Result::SUCCESS;
        }
        let mut devs = vec![vk::PhysicalDevice::null(); dev_count as usize];
        let _ = vkEnumeratePhysicalDevices(instance, &mut dev_count, devs.as_mut_ptr());
        let to_copy = (*p_group_count).min(dev_count) as usize;
        for (i, &dev) in devs.iter().take(to_copy).enumerate() {
            let g = &mut *p_group_properties.add(i);
            g.physical_device_count = 1;
            g.physical_devices = [vk::PhysicalDevice::null(); vk::MAX_DEVICE_GROUP_SIZE];
            g.physical_devices[0] = dev;
            g.subset_allocation = vk::FALSE;
        }
        *p_group_count = to_copy as u32;
        if to_copy < dev_count as usize {
            vk::Result::INCOMPLETE
        } else {
            vk::Result::SUCCESS
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceProperties(
    physical_device: vk::PhysicalDevice,
    p_properties: *mut vk::PhysicalDeviceProperties,
) {
    ffi_guard((), || {
        let Some(phys) = phys_ref(physical_device) else {
            return;
        };
        if p_properties.is_null() {
            return;
        }
        if let Some(d) = phys.detailed() {
            *p_properties = to_vk_properties(&d.properties);
            return;
        }
        // Minimal fallback from EnumeratePhysicalDevices summary if binary query failed.
        let mut out = vk::PhysicalDeviceProperties {
            api_version: phys.info.api_version,
            driver_version: phys.info.driver_version,
            vendor_id: phys.info.vendor_id,
            device_id: phys.info.device_id,
            device_type: vk::PhysicalDeviceType::from_raw(phys.info.device_type as i32),
            ..Default::default()
        };
        write_c_string(&mut out.device_name, &phys.info.device_name);
        *p_properties = out;
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceProperties2(
    physical_device: vk::PhysicalDevice,
    p_properties: *mut vk::PhysicalDeviceProperties2<'_>,
) {
    ffi_guard((), || {
        let Some(phys) = phys_ref(physical_device) else {
            return;
        };
        if p_properties.is_null() {
            return;
        }
        vkGetPhysicalDeviceProperties(physical_device, &mut (*p_properties).properties);
        let Some(d) = phys.detailed() else {
            return;
        };
        let mut p_next = (*p_properties).p_next;
        while !p_next.is_null() {
            let base = &mut *(p_next as *mut vk::BaseOutStructure<'_>);
            match base.s_type {
                vk::StructureType::PHYSICAL_DEVICE_DRIVER_PROPERTIES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceDriverProperties<'_>);
                    dst.driver_id = vk::DriverId::from_raw(d.driver_properties.driver_id);
                    write_c_string(&mut dst.driver_name, &d.driver_properties.driver_name);
                    write_c_string(&mut dst.driver_info, &d.driver_properties.driver_info);
                    let cv = d.driver_properties.conformance_version;
                    dst.conformance_version = vk::ConformanceVersion {
                        major: cv[0],
                        minor: cv[1],
                        subminor: cv[2],
                        patch: cv[3],
                    };
                }
                vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_PROPERTIES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceSubgroupProperties<'_>);
                    dst.subgroup_size = d.subgroup_properties.subgroup_size;
                    dst.supported_stages =
                        vk::ShaderStageFlags::from_raw(d.subgroup_properties.supported_stages);
                    dst.supported_operations = vk::SubgroupFeatureFlags::from_raw(
                        d.subgroup_properties.supported_operations,
                    );
                    dst.quad_operations_in_all_stages =
                        bool32(d.subgroup_properties.quad_operations_in_all_stages);
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceVulkan12Properties<'_>);
                    dst.driver_id = vk::DriverId::from_raw(d.driver_properties.driver_id);
                    write_c_string(&mut dst.driver_name, &d.driver_properties.driver_name);
                    write_c_string(&mut dst.driver_info, &d.driver_properties.driver_info);
                    let cv = d.driver_properties.conformance_version;
                    dst.conformance_version = vk::ConformanceVersion {
                        major: cv[0],
                        minor: cv[1],
                        subminor: cv[2],
                        patch: cv[3],
                    };
                    dst.max_timeline_semaphore_value_difference = u64::MAX;
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceVulkan13Properties<'_>);
                    dst.min_subgroup_size = d.subgroup_properties.subgroup_size.max(1);
                    dst.max_subgroup_size = d.subgroup_properties.subgroup_size.max(1);
                    dst.max_buffer_size = u64::from(d.properties.limits.max_storage_buffer_range);
                }
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceMaintenance3Properties<'_>);
                    dst.max_per_set_descriptors =
                        d.properties.limits.max_per_stage_resources.max(1024);
                    dst.max_memory_allocation_size = d
                        .memory_properties
                        .memory_heaps
                        .iter()
                        .map(|h| h.size)
                        .max()
                        .unwrap_or(0);
                }
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceMaintenance4Properties<'_>);
                    dst.max_buffer_size = u64::from(d.properties.limits.max_storage_buffer_range);
                }
                vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES => {
                    let dst =
                        &mut *(p_next as *mut vk::PhysicalDeviceTimelineSemaphoreProperties<'_>);
                    dst.max_timeline_semaphore_value_difference = u64::MAX;
                }
                _ => {}
            }
            p_next = base.p_next as *mut c_void;
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceFeatures(
    physical_device: vk::PhysicalDevice,
    p_features: *mut vk::PhysicalDeviceFeatures,
) {
    ffi_guard((), || {
        let Some(phys) = phys_ref(physical_device) else {
            return;
        };
        if p_features.is_null() {
            return;
        }
        if let Some(d) = phys.detailed() {
            *p_features = to_vk_features(&d.features);
        } else {
            *p_features = vk::PhysicalDeviceFeatures::default();
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceFeatures2(
    physical_device: vk::PhysicalDevice,
    p_features: *mut vk::PhysicalDeviceFeatures2<'_>,
) {
    ffi_guard((), || {
        let Some(phys) = phys_ref(physical_device) else {
            return;
        };
        if p_features.is_null() {
            return;
        }
        vkGetPhysicalDeviceFeatures(physical_device, &mut (*p_features).features);
        let detailed = phys.detailed();
        let mut p_next = (*p_features).p_next;
        while !p_next.is_null() {
            let base = &mut *(p_next as *mut vk::BaseOutStructure<'_>);
            match base.s_type {
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceVulkan11Features<'_>);
                    if let Some(d) = detailed {
                        write_features11(dst, &d.features11);
                    }
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceVulkan12Features<'_>);
                    if let Some(d) = detailed {
                        write_features12(dst, &d.features12);
                    } else {
                        dst.buffer_device_address = vk::FALSE;
                        dst.buffer_device_address_capture_replay = vk::FALSE;
                        dst.buffer_device_address_multi_device = vk::FALSE;
                    }
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceVulkan13Features<'_>);
                    if let Some(d) = detailed {
                        write_features13(dst, &d.features13);
                    }
                }
                vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES => {
                    let dst =
                        &mut *(p_next as *mut vk::PhysicalDeviceTimelineSemaphoreFeatures<'_>);
                    dst.timeline_semaphore =
                        bool32(detailed.is_some_and(|d| d.features12.timeline_semaphore));
                }
                vk::StructureType::PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceDynamicRenderingFeatures<'_>);
                    dst.dynamic_rendering =
                        bool32(detailed.is_some_and(|d| d.features13.dynamic_rendering));
                }
                vk::StructureType::PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceSynchronization2Features<'_>);
                    dst.synchronization2 =
                        bool32(detailed.is_some_and(|d| d.features13.synchronization2));
                }
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceMaintenance4Features<'_>);
                    dst.maintenance4 = bool32(detailed.is_some_and(|d| d.features13.maintenance4));
                }
                vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES => {
                    let dst =
                        &mut *(p_next as *mut vk::PhysicalDeviceBufferDeviceAddressFeatures<'_>);
                    dst.buffer_device_address = vk::FALSE;
                    dst.buffer_device_address_capture_replay = vk::FALSE;
                    dst.buffer_device_address_multi_device = vk::FALSE;
                }
                vk::StructureType::PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES => {
                    let dst =
                        &mut *(p_next as *mut vk::PhysicalDeviceScalarBlockLayoutFeatures<'_>);
                    dst.scalar_block_layout =
                        bool32(detailed.is_some_and(|d| d.features12.scalar_block_layout));
                }
                vk::StructureType::PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES => {
                    let dst = &mut *(p_next
                        as *mut vk::PhysicalDeviceSeparateDepthStencilLayoutsFeatures<'_>);
                    dst.separate_depth_stencil_layouts = bool32(
                        detailed.is_some_and(|d| d.features12.separate_depth_stencil_layouts),
                    );
                }
                vk::StructureType::PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES => {
                    let dst = &mut *(p_next as *mut vk::PhysicalDeviceHostQueryResetFeatures<'_>);
                    dst.host_query_reset =
                        bool32(detailed.is_some_and(|d| d.features12.host_query_reset));
                }
                _ => {}
            }
            p_next = base.p_next as *mut c_void;
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceQueueFamilyProperties(
    physical_device: vk::PhysicalDevice,
    p_queue_family_property_count: *mut u32,
    p_queue_family_properties: *mut vk::QueueFamilyProperties,
) {
    ffi_guard((), || {
        let Some(phys) = phys_ref(physical_device) else {
            return;
        };
        if p_queue_family_property_count.is_null() {
            return;
        }
        let families: &[vk_rpc::VkQueueFamilyProperties] = phys
            .detailed()
            .map(|d| d.queue_families.as_slice())
            .unwrap_or(&[]);
        if p_queue_family_properties.is_null() {
            *p_queue_family_property_count = families.len() as u32;
            return;
        }
        let capacity = *p_queue_family_property_count as usize;
        let count = capacity.min(families.len());
        for (i, fam) in families.iter().take(count).enumerate() {
            *p_queue_family_properties.add(i) = to_vk_queue_family_properties(*fam);
        }
        *p_queue_family_property_count = count as u32;
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceQueueFamilyProperties2(
    physical_device: vk::PhysicalDevice,
    p_queue_family_property_count: *mut u32,
    p_queue_family_properties: *mut vk::QueueFamilyProperties2<'_>,
) {
    ffi_guard((), || {
        let Some(phys) = phys_ref(physical_device) else {
            return;
        };
        if p_queue_family_property_count.is_null() {
            return;
        }
        let families: &[vk_rpc::VkQueueFamilyProperties] = phys
            .detailed()
            .map(|d| d.queue_families.as_slice())
            .unwrap_or(&[]);
        if p_queue_family_properties.is_null() {
            *p_queue_family_property_count = families.len() as u32;
            return;
        }
        let capacity = *p_queue_family_property_count as usize;
        let count = capacity.min(families.len());
        for (i, fam) in families.iter().take(count).enumerate() {
            (*p_queue_family_properties.add(i)).queue_family_properties =
                to_vk_queue_family_properties(*fam);
        }
        *p_queue_family_property_count = count as u32;
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceMemoryProperties(
    physical_device: vk::PhysicalDevice,
    p_memory_properties: *mut vk::PhysicalDeviceMemoryProperties,
) {
    ffi_guard((), || {
        let Some(phys) = phys_ref(physical_device) else {
            return;
        };
        if p_memory_properties.is_null() {
            return;
        }
        if let Some(d) = phys.detailed() {
            *p_memory_properties = to_vk_memory_properties(&d.memory_properties);
        } else {
            *p_memory_properties = vk::PhysicalDeviceMemoryProperties::default();
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceMemoryProperties2(
    physical_device: vk::PhysicalDevice,
    p_memory_properties: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
) {
    ffi_guard((), || {
        if !p_memory_properties.is_null() {
            vkGetPhysicalDeviceMemoryProperties(
                physical_device,
                &mut (*p_memory_properties).memory_properties,
            );
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceFormatProperties(
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    p_format_properties: *mut vk::FormatProperties,
) {
    ffi_guard((), || {
        let Some(phys) = phys_ref(physical_device) else {
            return;
        };
        if !p_format_properties.is_null() {
            *p_format_properties = phys.format_properties(format.as_raw());
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceFormatProperties2(
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    p_format_properties: *mut vk::FormatProperties2<'_>,
) {
    ffi_guard((), || {
        if !p_format_properties.is_null() {
            vkGetPhysicalDeviceFormatProperties(
                physical_device,
                format,
                &mut (*p_format_properties).format_properties,
            );
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceImageFormatProperties(
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    ty: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
    p_image_format_properties: *mut vk::ImageFormatProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let Some(phys) = phys_ref(physical_device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_image_format_properties.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        if usage.is_empty() {
            return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
        }
        let unsupported_flags = vk::ImageCreateFlags::SPARSE_BINDING
            | vk::ImageCreateFlags::SPARSE_RESIDENCY
            | vk::ImageCreateFlags::SPARSE_ALIASED
            | vk::ImageCreateFlags::PROTECTED
            | vk::ImageCreateFlags::DISJOINT
            | vk::ImageCreateFlags::EXTENDED_USAGE
            | vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE;
        if flags.intersects(unsupported_flags) {
            return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
        }
        let fp = phys.format_properties(format.as_raw());
        let features = match tiling {
            vk::ImageTiling::LINEAR => {
                if ty == vk::ImageType::TYPE_3D
                    || flags.intersects(
                        vk::ImageCreateFlags::CUBE_COMPATIBLE
                            | vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE,
                    )
                {
                    return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
                }
                fp.linear_tiling_features
            }
            vk::ImageTiling::OPTIMAL => fp.optimal_tiling_features,
            _ => return vk::Result::ERROR_FORMAT_NOT_SUPPORTED,
        };
        if features.is_empty() {
            return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
        }
        let known_usage = vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::ImageUsageFlags::INPUT_ATTACHMENT
            | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT;
        if usage.intersects(!known_usage) {
            return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
        }
        if usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
            && !features.contains(vk::FormatFeatureFlags::TRANSFER_SRC)
        {
            return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
        }
        if usage.contains(vk::ImageUsageFlags::TRANSFER_DST)
            && !features.contains(vk::FormatFeatureFlags::TRANSFER_DST)
        {
            return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
        }
        if usage.contains(vk::ImageUsageFlags::SAMPLED)
            && !features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
        {
            return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
        }
        if usage.contains(vk::ImageUsageFlags::STORAGE)
            && !features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
        {
            return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
        }
        if usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            && !features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
        {
            return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
        }
        if usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            && !features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
        }
        if usage.contains(vk::ImageUsageFlags::INPUT_ATTACHMENT)
            && !features.intersects(
                vk::FormatFeatureFlags::COLOR_ATTACHMENT
                    | vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
            )
        {
            return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
        }
        let (max_1d, max_2d, max_3d, max_layers, max_size) = if let Some(d) = phys.detailed() {
            let l = &d.properties.limits;
            (
                l.max_image_dimension1_d,
                l.max_image_dimension2_d,
                l.max_image_dimension3_d,
                l.max_image_array_layers,
                d.memory_properties
                    .memory_heaps
                    .iter()
                    .map(|h| h.size)
                    .max()
                    .unwrap_or(1u64 << 31),
            )
        } else {
            (16384, 16384, 2048, 2048, 1u64 << 31)
        };
        let max_extent = match ty {
            vk::ImageType::TYPE_1D => vk::Extent3D {
                width: max_1d,
                height: 1,
                depth: 1,
            },
            vk::ImageType::TYPE_3D => vk::Extent3D {
                width: max_3d,
                height: max_3d,
                depth: max_3d,
            },
            _ => vk::Extent3D {
                width: max_2d,
                height: max_2d,
                depth: 1,
            },
        };
        let max_dim = max_extent.width.max(max_extent.height).max(max_extent.depth);
        let (max_mip_levels, max_array_layers) = if tiling == vk::ImageTiling::LINEAR {
            (1, 1)
        } else {
            let mips = if max_dim == 0 {
                1
            } else {
                32 - max_dim.leading_zeros()
            };
            (mips, max_layers)
        };
        *p_image_format_properties = vk::ImageFormatProperties {
            max_extent,
            max_mip_levels,
            max_array_layers,
            sample_counts: vk::SampleCountFlags::TYPE_1,
            max_resource_size: max_size,
        };
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceImageFormatProperties2(
    physical_device: vk::PhysicalDevice,
    p_image_format_info: *const vk::PhysicalDeviceImageFormatInfo2<'_>,
    p_image_format_properties: *mut vk::ImageFormatProperties2<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_image_format_info.is_null() || p_image_format_properties.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_image_format_info;
        vkGetPhysicalDeviceImageFormatProperties(
            physical_device,
            info.format,
            info.ty,
            info.tiling,
            info.usage,
            info.flags,
            &mut (*p_image_format_properties).image_format_properties,
        )
    })
}

#[allow(non_snake_case)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn vkGetPhysicalDeviceSparseImageFormatProperties(
    _physical_device: vk::PhysicalDevice,
    _format: vk::Format,
    _ty: vk::ImageType,
    _samples: vk::SampleCountFlags,
    _usage: vk::ImageUsageFlags,
    _tiling: vk::ImageTiling,
    p_property_count: *mut u32,
    _p_properties: *mut vk::SparseImageFormatProperties,
) {
    ffi_guard((), || {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceSparseImageFormatProperties2(
    _physical_device: vk::PhysicalDevice,
    _p_format_info: *const vk::PhysicalDeviceSparseImageFormatInfo2<'_>,
    p_property_count: *mut u32,
    _p_properties: *mut vk::SparseImageFormatProperties2<'_>,
) {
    ffi_guard((), || {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceToolProperties(
    _physical_device: vk::PhysicalDevice,
    p_tool_count: *mut u32,
    _p_tool_properties: *mut vk::PhysicalDeviceToolProperties<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if !p_tool_count.is_null() {
            *p_tool_count = 0;
        }
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceExternalBufferProperties(
    _physical_device: vk::PhysicalDevice,
    _p_external_buffer_info: *const vk::PhysicalDeviceExternalBufferInfo<'_>,
    p_external_buffer_properties: *mut vk::ExternalBufferProperties<'_>,
) {
    ffi_guard((), || {
        if !p_external_buffer_properties.is_null() {
            (*p_external_buffer_properties).external_memory_properties =
                vk::ExternalMemoryProperties::default();
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceExternalFenceProperties(
    _physical_device: vk::PhysicalDevice,
    _p_external_fence_info: *const vk::PhysicalDeviceExternalFenceInfo<'_>,
    p_external_fence_properties: *mut vk::ExternalFenceProperties<'_>,
) {
    ffi_guard((), || {
        if !p_external_fence_properties.is_null() {
            let props = &mut *p_external_fence_properties;
            props.export_from_imported_handle_types = vk::ExternalFenceHandleTypeFlags::empty();
            props.compatible_handle_types = vk::ExternalFenceHandleTypeFlags::empty();
            props.external_fence_features = vk::ExternalFenceFeatureFlags::empty();
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceExternalSemaphoreProperties(
    _physical_device: vk::PhysicalDevice,
    _p_external_semaphore_info: *const vk::PhysicalDeviceExternalSemaphoreInfo<'_>,
    p_external_semaphore_properties: *mut vk::ExternalSemaphoreProperties<'_>,
) {
    ffi_guard((), || {
        if !p_external_semaphore_properties.is_null() {
            let props = &mut *p_external_semaphore_properties;
            props.export_from_imported_handle_types = vk::ExternalSemaphoreHandleTypeFlags::empty();
            props.compatible_handle_types = vk::ExternalSemaphoreHandleTypeFlags::empty();
            props.external_semaphore_features = vk::ExternalSemaphoreFeatureFlags::empty();
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumerateDeviceLayerProperties(
    _physical_device: vk::PhysicalDevice,
    p_property_count: *mut u32,
    _p_properties: *mut vk::LayerProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumerateDeviceExtensionProperties(
    physical_device: vk::PhysicalDevice,
    p_layer_name: *const c_char,
    p_property_count: *mut u32,
    p_properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let Some(phys) = phys_ref(physical_device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_property_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        if !p_layer_name.is_null() && !CStr::from_ptr(p_layer_name).to_bytes().is_empty() {
            *p_property_count = 0;
            return vk::Result::SUCCESS;
        }
        let mut seen = HashSet::new();
        let mut list = Vec::new();
        if let Some(d) = phys.detailed() {
            for ext in &d.supported_extensions {
                if ext.extension_name == "VK_KHR_buffer_device_address"
                    || ext.extension_name == "VK_EXT_buffer_device_address"
                {
                    continue;
                }
                if seen.insert(ext.extension_name.clone()) {
                    list.push((ext.extension_name.clone(), ext.spec_version));
                }
            }
        }
        for &(name, ver) in wsi::DEVICE_EXTENSIONS {
            if seen.insert(name.to_string()) {
                list.push((name.to_string(), ver));
            }
        }
        enumerate_extensions(&list, p_property_count, p_properties)
    })
}

// ---------------------------------------------------------------------------
// Device & Queue Lifecycle
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateDevice(
    physical_device: vk::PhysicalDevice,
    _p_create_info: *const vk::DeviceCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_device: *mut vk::Device,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let Some(phys) = phys_ref(physical_device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_device.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let memory_types: Vec<vk::MemoryPropertyFlags> = phys
            .detailed()
            .map(|d| {
                d.memory_properties
                    .memory_types
                    .iter()
                    .map(|t| vk::MemoryPropertyFlags::from_raw(t.property_flags))
                    .collect()
            })
            .unwrap_or_default();

        let vram_quota_mb = if phys.info.vram_quota_mb > 0 {
            Some(phys.info.vram_quota_mb)
        } else {
            None
        };

        let resp = RpcClient::global().call(&GpuRpcRequest::CreateContext {
            gpu_index: phys.info.gpu_index,
            vram_quota_mb,
            vram_min_mb: None,
            vram_max_mb: None,
        });

        match resp {
            Ok(GpuRpcResponse::ContextCreated {
                context_id,
                gpu_index,
                ..
            }) => {
                let dev = Box::new(IcdDevice {
                    loader_magic: ICD_LOADER_MAGIC,
                    context_id,
                    gpu_index,
                    queues: Mutex::new(HashMap::new()),
                    memory: MemoryManager::new(context_id, memory_types),
                    cmd_pools: CommandPoolManager::new(),
                    next_pipeline_cache_id: AtomicU64::new(1),
                });
                let raw_dev = Box::into_raw(dev);
                {
                    let mut queues = (*raw_dev).queues.lock().unwrap_or_else(|p| p.into_inner());
                    queues.insert(
                        (0, 0),
                        Box::new(IcdQueue {
                            loader_magic: ICD_LOADER_MAGIC,
                            context_id,
                            family_index: 0,
                            queue_index: 0,
                            device: raw_dev,
                        }),
                    );
                }
                *p_device = vk::Device::from_raw(raw_dev as u64);
                vk::Result::SUCCESS
            }
            Ok(GpuRpcResponse::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            _ => vk::Result::ERROR_INITIALIZATION_FAILED,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyDevice(
    device: vk::Device,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if device.is_null() {
            return;
        }
        let dev = Box::from_raw(device.as_raw() as *mut IcdDevice);
        let _ = RpcClient::global().call(&GpuRpcRequest::DestroyContext {
            context_id: dev.context_id,
        });
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetDeviceQueue(
    device: vk::Device,
    queue_family_index: u32,
    queue_index: u32,
    p_queue: *mut vk::Queue,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if p_queue.is_null() {
            return;
        }
        let raw_dev = device.as_raw() as *const IcdDevice;
        let mut queues = dev.queues.lock().unwrap_or_else(|p| p.into_inner());
        let queue = queues
            .entry((queue_family_index, queue_index))
            .or_insert_with(|| {
                Box::new(IcdQueue {
                    loader_magic: ICD_LOADER_MAGIC,
                    context_id: dev.context_id,
                    family_index: queue_family_index,
                    queue_index,
                    device: raw_dev,
                })
            });
        let q_ptr: *const IcdQueue = queue.as_ref();
        *p_queue = vk::Queue::from_raw(q_ptr as u64);
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetDeviceQueue2(
    device: vk::Device,
    p_queue_info: *const vk::DeviceQueueInfo2<'_>,
    p_queue: *mut vk::Queue,
) {
    ffi_guard((), || {
        if p_queue_info.is_null() {
            return;
        }
        let info = &*p_queue_info;
        vkGetDeviceQueue(device, info.queue_family_index, info.queue_index, p_queue);
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDeviceWaitIdle(device: vk::Device) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        match RpcClient::global().call_vk_bin(&VkRpcReq::DeviceWaitIdle {
            context_id: dev.context_id,
        }) {
            Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkQueueWaitIdle(queue: vk::Queue) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(q) = queue_ref(queue) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        match RpcClient::global().call_vk_bin(&VkRpcReq::QueueWaitIdle {
            context_id: q.context_id,
            queue_family: q.family_index,
            queue_index: q.queue_index,
        }) {
            Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

// ---------------------------------------------------------------------------
// Queue Submission (flushes HOST_COHERENT memory + sends batched VkCmd)
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkQueueSubmit(
    queue: vk::Queue,
    submit_count: u32,
    p_submits: *const vk::SubmitInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(q) = queue_ref(queue) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let dev = q.device();
        if let Err(e) = dev.memory.flush_all_coherent() {
            return vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST);
        }
        let fence_id = fence.as_raw();
        let submits = slice_from_raw(p_submits, submit_count);
        if submits.is_empty() {
            if fence_id == 0 {
                return vk::Result::SUCCESS;
            }
            return match RpcClient::global().call_vk_bin(&VkRpcReq::QueueSubmit {
                context_id: q.context_id,
                queue_family: q.family_index,
                queue_index: q.queue_index,
                wait_semaphores: Vec::new(),
                signal_semaphores: Vec::new(),
                fence_id,
                commands: Vec::new(),
            }) {
                Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
                Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
                Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
                _ => vk::Result::ERROR_DEVICE_LOST,
            };
        }

        let last_idx = submits.len() - 1;
        for (idx, sub) in submits.iter().enumerate() {
            let timeline = find_pnext_const::<vk::TimelineSemaphoreSubmitInfo<'_>>(
                sub.p_next,
                vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO,
            );
            let wait_vals = timeline
                .map(|t| slice_from_raw(t.p_wait_semaphore_values, t.wait_semaphore_value_count))
                .unwrap_or(&[]);
            let sig_vals = timeline
                .map(|t| {
                    slice_from_raw(t.p_signal_semaphore_values, t.signal_semaphore_value_count)
                })
                .unwrap_or(&[]);

            let wait_sems = slice_from_raw(sub.p_wait_semaphores, sub.wait_semaphore_count);
            let wait_stages = slice_from_raw(sub.p_wait_dst_stage_mask, sub.wait_semaphore_count);
            let wait_semaphores = wait_sems
                .iter()
                .enumerate()
                .map(|(i, s)| vk_rpc::VkSemaphoreSubmit {
                    semaphore_id: s.as_raw(),
                    value: wait_vals.get(i).copied().unwrap_or(0),
                    stage_mask: wait_stages
                        .get(i)
                        .map(|st| u64::from(st.as_raw()))
                        .unwrap_or(0),
                })
                .collect();

            let sig_sems = slice_from_raw(sub.p_signal_semaphores, sub.signal_semaphore_count);
            let signal_semaphores = sig_sems
                .iter()
                .enumerate()
                .map(|(i, s)| vk_rpc::VkSemaphoreSubmit {
                    semaphore_id: s.as_raw(),
                    value: sig_vals.get(i).copied().unwrap_or(0),
                    stage_mask: 0,
                })
                .collect();

            let mut commands = Vec::new();
            for &cb_handle in slice_from_raw(sub.p_command_buffers, sub.command_buffer_count) {
                if let Some(cb) = cmd_buf_ref(cb_handle) {
                    commands.extend(cb.clone_commands());
                }
            }

            let req = VkRpcReq::QueueSubmit {
                context_id: q.context_id,
                queue_family: q.family_index,
                queue_index: q.queue_index,
                wait_semaphores,
                signal_semaphores,
                fence_id: if idx == last_idx { fence_id } else { 0 },
                commands,
            };
            match RpcClient::global().call_vk_bin(&req) {
                Ok(VkRpcResp::Ok) => {}
                Ok(VkRpcResp::Error { vk_result, .. }) => return vk::Result::from_raw(vk_result),
                Err(e) => return vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
                _ => return vk::Result::ERROR_DEVICE_LOST,
            }
        }
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkQueueSubmit2(
    queue: vk::Queue,
    submit_count: u32,
    p_submits: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(q) = queue_ref(queue) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let dev = q.device();
        if let Err(e) = dev.memory.flush_all_coherent() {
            return vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST);
        }
        let fence_id = fence.as_raw();
        let submits = slice_from_raw(p_submits, submit_count);
        if submits.is_empty() {
            if fence_id == 0 {
                return vk::Result::SUCCESS;
            }
            return match RpcClient::global().call_vk_bin(&VkRpcReq::QueueSubmit {
                context_id: q.context_id,
                queue_family: q.family_index,
                queue_index: q.queue_index,
                wait_semaphores: Vec::new(),
                signal_semaphores: Vec::new(),
                fence_id,
                commands: Vec::new(),
            }) {
                Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
                Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
                Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
                _ => vk::Result::ERROR_DEVICE_LOST,
            };
        }

        let last_idx = submits.len() - 1;
        for (idx, sub) in submits.iter().enumerate() {
            let wait_semaphores =
                slice_from_raw(sub.p_wait_semaphore_infos, sub.wait_semaphore_info_count)
                    .iter()
                    .map(|s| vk_rpc::VkSemaphoreSubmit {
                        semaphore_id: s.semaphore.as_raw(),
                        value: s.value,
                        stage_mask: s.stage_mask.as_raw(),
                    })
                    .collect();
            let signal_semaphores =
                slice_from_raw(sub.p_signal_semaphore_infos, sub.signal_semaphore_info_count)
                    .iter()
                    .map(|s| vk_rpc::VkSemaphoreSubmit {
                        semaphore_id: s.semaphore.as_raw(),
                        value: s.value,
                        stage_mask: s.stage_mask.as_raw(),
                    })
                    .collect();
            let mut commands = Vec::new();
            for cb_info in slice_from_raw(sub.p_command_buffer_infos, sub.command_buffer_info_count)
            {
                if let Some(cb) = cmd_buf_ref(cb_info.command_buffer) {
                    commands.extend(cb.clone_commands());
                }
            }
            let req = VkRpcReq::QueueSubmit {
                context_id: q.context_id,
                queue_family: q.family_index,
                queue_index: q.queue_index,
                wait_semaphores,
                signal_semaphores,
                fence_id: if idx == last_idx { fence_id } else { 0 },
                commands,
            };
            match RpcClient::global().call_vk_bin(&req) {
                Ok(VkRpcResp::Ok) => {}
                Ok(VkRpcResp::Error { vk_result, .. }) => return vk::Result::from_raw(vk_result),
                Err(e) => return vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
                _ => return vk::Result::ERROR_DEVICE_LOST,
            }
        }
        vk::Result::SUCCESS
    })
}

// ---------------------------------------------------------------------------
// Memory & Buffers
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkAllocateMemory(
    device: vk::Device,
    p_allocate_info: *const vk::MemoryAllocateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_memory: *mut vk::DeviceMemory,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_allocate_info.is_null() || p_memory.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_allocate_info;
        match RpcClient::global().call_vk_bin(&VkRpcReq::AllocateMemory {
            context_id: dev.context_id,
            size: info.allocation_size,
            memory_type_index: info.memory_type_index,
        }) {
            Ok(VkRpcResp::MemoryAllocated { mem_id }) => {
                dev.memory
                    .register_allocation(mem_id, info.allocation_size, info.memory_type_index);
                *p_memory = vk::DeviceMemory::from_raw(mem_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkFreeMemory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        let mem_id = memory.as_raw();
        if mem_id == 0 {
            return;
        }
        dev.memory.remove_allocation(mem_id);
        let _ = RpcClient::global().call_vk_bin(&VkRpcReq::FreeMemory {
            context_id: dev.context_id,
            mem_id,
        });
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkMapMemory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    _flags: vk::MemoryMapFlags,
    pp_data: *mut *mut c_void,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_MEMORY_MAP_FAILED, || {
        if !pp_data.is_null() {
            *pp_data = ptr::null_mut();
        }
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_MEMORY_MAP_FAILED;
        };
        if pp_data.is_null() || memory.as_raw() == 0 {
            return vk::Result::ERROR_MEMORY_MAP_FAILED;
        }
        match dev.memory.map_memory(memory.as_raw(), offset, size) {
            Ok(p) => {
                *pp_data = p;
                vk::Result::SUCCESS
            }
            Err(res) => res,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkUnmapMemory(device: vk::Device, memory: vk::DeviceMemory) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if memory.as_raw() != 0 {
            dev.memory.unmap_memory(memory.as_raw());
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkFlushMappedMemoryRanges(
    device: vk::Device,
    memory_range_count: u32,
    p_memory_ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let ranges = slice_from_raw(p_memory_ranges, memory_range_count);
        dev.memory.flush_ranges(ranges)
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkInvalidateMappedMemoryRanges(
    device: vk::Device,
    memory_range_count: u32,
    p_memory_ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let ranges = slice_from_raw(p_memory_ranges, memory_range_count);
        dev.memory.invalidate_ranges(ranges)
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateBuffer(
    device: vk::Device,
    p_create_info: *const vk::BufferCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_buffer: *mut vk::Buffer,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_create_info.is_null() || p_buffer.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let q_indices =
            slice_from_raw(info.p_queue_family_indices, info.queue_family_index_count).to_vec();
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateBuffer {
            context_id: dev.context_id,
            flags: info.flags.as_raw(),
            size: info.size,
            usage: info.usage.as_raw(),
            sharing_mode: info.sharing_mode.as_raw(),
            queue_family_indices: q_indices,
        }) {
            Ok(VkRpcResp::BufferCreated { buffer_id }) => {
                *p_buffer = vk::Buffer::from_raw(buffer_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyBuffer(
    device: vk::Device,
    buffer: vk::Buffer,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if buffer.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroyBuffer {
                context_id: dev.context_id,
                buffer_id: buffer.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetBufferMemoryRequirements(
    device: vk::Device,
    buffer: vk::Buffer,
    p_memory_requirements: *mut vk::MemoryRequirements,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if p_memory_requirements.is_null() {
            return;
        }
        if let Ok(VkRpcResp::MemoryRequirements(req)) =
            RpcClient::global().call_vk_bin(&VkRpcReq::GetBufferMemoryRequirements {
                context_id: dev.context_id,
                buffer_id: buffer.as_raw(),
            })
        {
            *p_memory_requirements = to_vk_memory_requirements(req);
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetBufferMemoryRequirements2(
    device: vk::Device,
    p_info: *const vk::BufferMemoryRequirementsInfo2<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        if !p_info.is_null() && !p_memory_requirements.is_null() {
            vkGetBufferMemoryRequirements(
                device,
                (*p_info).buffer,
                &mut (*p_memory_requirements).memory_requirements,
            );
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkBindBufferMemory(
    device: vk::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    memory_offset: vk::DeviceSize,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if buffer.as_raw() == 0 || memory.as_raw() == 0 {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        match RpcClient::global().call_vk_bin(&VkRpcReq::BindBufferMemory {
            context_id: dev.context_id,
            buffer_id: buffer.as_raw(),
            mem_id: memory.as_raw(),
            memory_offset,
        }) {
            Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkBindBufferMemory2(
    device: vk::Device,
    bind_info_count: u32,
    p_bind_infos: *const vk::BindBufferMemoryInfo<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        for info in slice_from_raw(p_bind_infos, bind_info_count) {
            let res = vkBindBufferMemory(device, info.buffer, info.memory, info.memory_offset);
            if res != vk::Result::SUCCESS {
                return res;
            }
        }
        vk::Result::SUCCESS
    })
}

// ---------------------------------------------------------------------------
// Images & Samplers
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateImage(
    device: vk::Device,
    p_create_info: *const vk::ImageCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_image: *mut vk::Image,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_create_info.is_null() || p_image.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let q_indices =
            slice_from_raw(info.p_queue_family_indices, info.queue_family_index_count).to_vec();
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateImage {
            context_id: dev.context_id,
            flags: info.flags.as_raw(),
            image_type: info.image_type.as_raw(),
            format: info.format.as_raw(),
            extent: from_vk_extent3d(info.extent),
            mip_levels: info.mip_levels,
            array_layers: info.array_layers,
            samples: info.samples.as_raw(),
            tiling: info.tiling.as_raw(),
            usage: info.usage.as_raw(),
            sharing_mode: info.sharing_mode.as_raw(),
            queue_family_indices: q_indices,
            initial_layout: info.initial_layout.as_raw(),
        }) {
            Ok(VkRpcResp::ImageCreated { image_id }) => {
                *p_image = vk::Image::from_raw(image_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyImage(
    device: vk::Device,
    image: vk::Image,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if image.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroyImage {
                context_id: dev.context_id,
                image_id: image.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetImageMemoryRequirements(
    device: vk::Device,
    image: vk::Image,
    p_memory_requirements: *mut vk::MemoryRequirements,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if p_memory_requirements.is_null() {
            return;
        }
        if let Ok(VkRpcResp::MemoryRequirements(req)) =
            RpcClient::global().call_vk_bin(&VkRpcReq::GetImageMemoryRequirements {
                context_id: dev.context_id,
                image_id: image.as_raw(),
            })
        {
            *p_memory_requirements = to_vk_memory_requirements(req);
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetImageMemoryRequirements2(
    device: vk::Device,
    p_info: *const vk::ImageMemoryRequirementsInfo2<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        if !p_info.is_null() && !p_memory_requirements.is_null() {
            vkGetImageMemoryRequirements(
                device,
                (*p_info).image,
                &mut (*p_memory_requirements).memory_requirements,
            );
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkBindImageMemory(
    device: vk::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    memory_offset: vk::DeviceSize,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if image.as_raw() == 0 || memory.as_raw() == 0 {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        match RpcClient::global().call_vk_bin(&VkRpcReq::BindImageMemory {
            context_id: dev.context_id,
            image_id: image.as_raw(),
            mem_id: memory.as_raw(),
            memory_offset,
        }) {
            Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkBindImageMemory2(
    device: vk::Device,
    bind_info_count: u32,
    p_bind_infos: *const vk::BindImageMemoryInfo<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        for info in slice_from_raw(p_bind_infos, bind_info_count) {
            let res = vkBindImageMemory(device, info.image, info.memory, info.memory_offset);
            if res != vk::Result::SUCCESS {
                return res;
            }
        }
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateImageView(
    device: vk::Device,
    p_create_info: *const vk::ImageViewCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_view: *mut vk::ImageView,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_create_info.is_null() || p_view.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateImageView {
            context_id: dev.context_id,
            flags: info.flags.as_raw(),
            image_id: info.image.as_raw(),
            view_type: info.view_type.as_raw(),
            format: info.format.as_raw(),
            components: from_vk_component_mapping(info.components),
            subresource_range: from_vk_subresource_range(info.subresource_range),
        }) {
            Ok(VkRpcResp::ImageViewCreated { view_id }) => {
                *p_view = vk::ImageView::from_raw(view_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyImageView(
    device: vk::Device,
    image_view: vk::ImageView,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if image_view.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroyImageView {
                context_id: dev.context_id,
                view_id: image_view.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateSampler(
    device: vk::Device,
    p_create_info: *const vk::SamplerCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_sampler: *mut vk::Sampler,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_create_info.is_null() || p_sampler.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateSampler {
            context_id: dev.context_id,
            flags: info.flags.as_raw(),
            mag_filter: info.mag_filter.as_raw(),
            min_filter: info.min_filter.as_raw(),
            mipmap_mode: info.mipmap_mode.as_raw(),
            address_mode_u: info.address_mode_u.as_raw(),
            address_mode_v: info.address_mode_v.as_raw(),
            address_mode_w: info.address_mode_w.as_raw(),
            mip_lod_bias: info.mip_lod_bias,
            anisotropy_enable: info.anisotropy_enable != vk::FALSE,
            max_anisotropy: info.max_anisotropy,
            compare_enable: info.compare_enable != vk::FALSE,
            compare_op: info.compare_op.as_raw(),
            min_lod: info.min_lod,
            max_lod: info.max_lod,
            border_color: info.border_color.as_raw(),
            unnormalized_coordinates: info.unnormalized_coordinates != vk::FALSE,
        }) {
            Ok(VkRpcResp::SamplerCreated { sampler_id }) => {
                *p_sampler = vk::Sampler::from_raw(sampler_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroySampler(
    device: vk::Device,
    sampler: vk::Sampler,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if sampler.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroySampler {
                context_id: dev.context_id,
                sampler_id: sampler.as_raw(),
            });
        }
    });
}

// ---------------------------------------------------------------------------
// Maintenance3 / Maintenance4
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetDescriptorSetLayoutSupport(
    _device: vk::Device,
    _p_create_info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    p_support: *mut vk::DescriptorSetLayoutSupport<'_>,
) {
    ffi_guard((), || {
        if !p_support.is_null() {
            (*p_support).supported = vk::TRUE;
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetDeviceBufferMemoryRequirements(
    device: vk::Device,
    p_info: *const vk::DeviceBufferMemoryRequirements<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        let info = &*p_info;
        let mut tmp_buf = vk::Buffer::null();
        if vkCreateBuffer(device, info.p_create_info, ptr::null(), &mut tmp_buf)
            == vk::Result::SUCCESS
        {
            vkGetBufferMemoryRequirements(
                device,
                tmp_buf,
                &mut (*p_memory_requirements).memory_requirements,
            );
            vkDestroyBuffer(device, tmp_buf, ptr::null());
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetDeviceImageMemoryRequirements(
    device: vk::Device,
    p_info: *const vk::DeviceImageMemoryRequirements<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        let info = &*p_info;
        let mut tmp_img = vk::Image::null();
        if vkCreateImage(device, info.p_create_info, ptr::null(), &mut tmp_img)
            == vk::Result::SUCCESS
        {
            vkGetImageMemoryRequirements(
                device,
                tmp_img,
                &mut (*p_memory_requirements).memory_requirements,
            );
            vkDestroyImage(device, tmp_img, ptr::null());
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetDeviceImageSparseMemoryRequirements(
    _device: vk::Device,
    _p_info: *const vk::DeviceImageMemoryRequirements<'_>,
    p_sparse_memory_requirement_count: *mut u32,
    _p_sparse_memory_requirements: *mut vk::SparseImageMemoryRequirements2<'_>,
) {
    ffi_guard((), || {
        if !p_sparse_memory_requirement_count.is_null() {
            *p_sparse_memory_requirement_count = 0;
        }
    });
}

// ---------------------------------------------------------------------------
// Shaders, Descriptors & Pipelines
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateShaderModule(
    device: vk::Device,
    p_create_info: *const vk::ShaderModuleCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_shader_module: *mut vk::ShaderModule,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_create_info.is_null() || p_shader_module.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        if info.code_size == 0 || !info.code_size.is_multiple_of(4) || info.p_code.is_null() {
            return vk::Result::ERROR_INVALID_SHADER_NV;
        }
        let code = std::slice::from_raw_parts(info.p_code as *const u8, info.code_size).to_vec();
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateShaderModule {
            context_id: dev.context_id,
            code,
        }) {
            Ok(VkRpcResp::ShaderModuleCreated { module_id }) => {
                *p_shader_module = vk::ShaderModule::from_raw(module_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_INITIALIZATION_FAILED),
            _ => vk::Result::ERROR_INITIALIZATION_FAILED,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyShaderModule(
    device: vk::Device,
    shader_module: vk::ShaderModule,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if shader_module.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroyShaderModule {
                context_id: dev.context_id,
                module_id: shader_module.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateDescriptorSetLayout(
    device: vk::Device,
    p_create_info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_set_layout: *mut vk::DescriptorSetLayout,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_create_info.is_null() || p_set_layout.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let bindings = slice_from_raw(info.p_bindings, info.binding_count)
            .iter()
            .map(|b| vk_rpc::VkDescriptorSetLayoutBinding {
                binding: b.binding,
                descriptor_type: b.descriptor_type.as_raw(),
                descriptor_count: b.descriptor_count,
                stage_flags: b.stage_flags.as_raw(),
                immutable_samplers: slice_from_raw(b.p_immutable_samplers, b.descriptor_count)
                    .iter()
                    .map(|s| s.as_raw())
                    .collect(),
            })
            .collect();
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateDescriptorSetLayout {
            context_id: dev.context_id,
            flags: info.flags.as_raw(),
            bindings,
        }) {
            Ok(VkRpcResp::DescriptorSetLayoutCreated { layout_id }) => {
                *p_set_layout = vk::DescriptorSetLayout::from_raw(layout_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyDescriptorSetLayout(
    device: vk::Device,
    descriptor_set_layout: vk::DescriptorSetLayout,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if descriptor_set_layout.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroyDescriptorSetLayout {
                context_id: dev.context_id,
                layout_id: descriptor_set_layout.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateDescriptorPool(
    device: vk::Device,
    p_create_info: *const vk::DescriptorPoolCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_descriptor_pool: *mut vk::DescriptorPool,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_create_info.is_null() || p_descriptor_pool.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let pool_sizes = slice_from_raw(info.p_pool_sizes, info.pool_size_count)
            .iter()
            .map(|ps| vk_rpc::VkDescriptorPoolSize {
                descriptor_type: ps.ty.as_raw(),
                descriptor_count: ps.descriptor_count,
            })
            .collect();
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateDescriptorPool {
            context_id: dev.context_id,
            flags: info.flags.as_raw(),
            max_sets: info.max_sets,
            pool_sizes,
        }) {
            Ok(VkRpcResp::DescriptorPoolCreated { pool_id }) => {
                *p_descriptor_pool = vk::DescriptorPool::from_raw(pool_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyDescriptorPool(
    device: vk::Device,
    descriptor_pool: vk::DescriptorPool,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if descriptor_pool.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroyDescriptorPool {
                context_id: dev.context_id,
                pool_id: descriptor_pool.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkResetDescriptorPool(
    device: vk::Device,
    descriptor_pool: vk::DescriptorPool,
    flags: vk::DescriptorPoolResetFlags,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        match RpcClient::global().call_vk_bin(&VkRpcReq::ResetDescriptorPool {
            context_id: dev.context_id,
            pool_id: descriptor_pool.as_raw(),
            flags: flags.as_raw(),
        }) {
            Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkAllocateDescriptorSets(
    device: vk::Device,
    p_allocate_info: *const vk::DescriptorSetAllocateInfo<'_>,
    p_descriptor_sets: *mut vk::DescriptorSet,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_POOL_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_allocate_info.is_null() || p_descriptor_sets.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_allocate_info;
        let set_layout_ids = slice_from_raw(info.p_set_layouts, info.descriptor_set_count)
            .iter()
            .map(|l| l.as_raw())
            .collect();
        match RpcClient::global().call_vk_bin(&VkRpcReq::AllocateDescriptorSets {
            context_id: dev.context_id,
            pool_id: info.descriptor_pool.as_raw(),
            set_layout_ids,
        }) {
            Ok(VkRpcResp::DescriptorSetsAllocated { set_ids }) => {
                if set_ids.len() < info.descriptor_set_count as usize {
                    return vk::Result::ERROR_OUT_OF_POOL_MEMORY;
                }
                for (i, id) in set_ids
                    .into_iter()
                    .take(info.descriptor_set_count as usize)
                    .enumerate()
                {
                    *p_descriptor_sets.add(i) = vk::DescriptorSet::from_raw(id);
                }
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_POOL_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_POOL_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkFreeDescriptorSets(
    device: vk::Device,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_count: u32,
    p_descriptor_sets: *const vk::DescriptorSet,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let set_ids = slice_from_raw(p_descriptor_sets, descriptor_set_count)
            .iter()
            .map(|s| s.as_raw())
            .collect();
        match RpcClient::global().call_vk_bin(&VkRpcReq::FreeDescriptorSets {
            context_id: dev.context_id,
            pool_id: descriptor_pool.as_raw(),
            set_ids,
        }) {
            Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkUpdateDescriptorSets(
    device: vk::Device,
    descriptor_write_count: u32,
    p_descriptor_writes: *const vk::WriteDescriptorSet<'_>,
    descriptor_copy_count: u32,
    p_descriptor_copies: *const vk::CopyDescriptorSet<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        let writes = slice_from_raw(p_descriptor_writes, descriptor_write_count)
            .iter()
            .map(|w| {
                let is_image = matches!(
                    w.descriptor_type,
                    vk::DescriptorType::SAMPLER
                        | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                        | vk::DescriptorType::SAMPLED_IMAGE
                        | vk::DescriptorType::STORAGE_IMAGE
                        | vk::DescriptorType::INPUT_ATTACHMENT
                );
                let is_buffer = matches!(
                    w.descriptor_type,
                    vk::DescriptorType::UNIFORM_BUFFER
                        | vk::DescriptorType::STORAGE_BUFFER
                        | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                        | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                );
                let is_texel = matches!(
                    w.descriptor_type,
                    vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                        | vk::DescriptorType::STORAGE_TEXEL_BUFFER
                );
                let image_info = if is_image {
                    slice_from_raw(w.p_image_info, w.descriptor_count)
                        .iter()
                        .map(|i| vk_rpc::VkDescriptorImageInfo {
                            sampler_id: i.sampler.as_raw(),
                            image_view_id: i.image_view.as_raw(),
                            image_layout: i.image_layout.as_raw(),
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let buffer_info = if is_buffer {
                    slice_from_raw(w.p_buffer_info, w.descriptor_count)
                        .iter()
                        .map(|b| vk_rpc::VkDescriptorBufferInfo {
                            buffer_id: b.buffer.as_raw(),
                            offset: b.offset,
                            range: b.range,
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let texel_buffer_views = if is_texel {
                    slice_from_raw(w.p_texel_buffer_view, w.descriptor_count)
                        .iter()
                        .map(|v| v.as_raw())
                        .collect()
                } else {
                    Vec::new()
                };
                vk_rpc::VkWriteDescriptorSet {
                    dst_set: w.dst_set.as_raw(),
                    dst_binding: w.dst_binding,
                    dst_array_element: w.dst_array_element,
                    descriptor_type: w.descriptor_type.as_raw(),
                    image_info,
                    buffer_info,
                    texel_buffer_views,
                }
            })
            .collect();
        let copies = slice_from_raw(p_descriptor_copies, descriptor_copy_count)
            .iter()
            .map(|c| vk_rpc::VkCopyDescriptorSet {
                src_set: c.src_set.as_raw(),
                src_binding: c.src_binding,
                src_array_element: c.src_array_element,
                dst_set: c.dst_set.as_raw(),
                dst_binding: c.dst_binding,
                dst_array_element: c.dst_array_element,
                descriptor_count: c.descriptor_count,
            })
            .collect();
        let _ = RpcClient::global().call_vk_bin(&VkRpcReq::UpdateDescriptorSets {
            context_id: dev.context_id,
            writes,
            copies,
        });
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreatePipelineLayout(
    device: vk::Device,
    p_create_info: *const vk::PipelineLayoutCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipeline_layout: *mut vk::PipelineLayout,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_create_info.is_null() || p_pipeline_layout.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let set_layout_ids = slice_from_raw(info.p_set_layouts, info.set_layout_count)
            .iter()
            .map(|l| l.as_raw())
            .collect();
        let push_constant_ranges =
            slice_from_raw(info.p_push_constant_ranges, info.push_constant_range_count)
                .iter()
                .map(|r| vk_rpc::VkPushConstantRange {
                    stage_flags: r.stage_flags.as_raw(),
                    offset: r.offset,
                    size: r.size,
                })
                .collect();
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreatePipelineLayout {
            context_id: dev.context_id,
            flags: info.flags.as_raw(),
            set_layout_ids,
            push_constant_ranges,
        }) {
            Ok(VkRpcResp::PipelineLayoutCreated { layout_id }) => {
                *p_pipeline_layout = vk::PipelineLayout::from_raw(layout_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyPipelineLayout(
    device: vk::Device,
    pipeline_layout: vk::PipelineLayout,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if pipeline_layout.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroyPipelineLayout {
                context_id: dev.context_id,
                layout_id: pipeline_layout.as_raw(),
            });
        }
    });
}

// Local no-op pipeline cache handles (pipelines are compiled/cached on the host).
#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreatePipelineCache(
    device: vk::Device,
    _p_create_info: *const vk::PipelineCacheCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipeline_cache: *mut vk::PipelineCache,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_pipeline_cache.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let id = dev.next_pipeline_cache_id.fetch_add(1, Ordering::Relaxed);
        *p_pipeline_cache = vk::PipelineCache::from_raw(id);
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyPipelineCache(
    _device: vk::Device,
    _pipeline_cache: vk::PipelineCache,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPipelineCacheData(
    _device: vk::Device,
    _pipeline_cache: vk::PipelineCache,
    p_data_size: *mut usize,
    _p_data: *mut c_void,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        if !p_data_size.is_null() {
            *p_data_size = 0;
        }
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkMergePipelineCaches(
    _device: vk::Device,
    _dst_cache: vk::PipelineCache,
    _src_cache_count: u32,
    _p_src_caches: *const vk::PipelineCache,
) -> vk::Result {
    vk::Result::SUCCESS
}

unsafe fn convert_shader_stage(
    s: &vk::PipelineShaderStageCreateInfo<'_>,
) -> vk_rpc::VkPipelineShaderStageCreateInfo {
    let specialization_info = if s.p_specialization_info.is_null() {
        None
    } else {
        let sp = &*s.p_specialization_info;
        let map_entries = slice_from_raw(sp.p_map_entries, sp.map_entry_count)
            .iter()
            .map(|e| vk_rpc::VkSpecializationMapEntry {
                constant_id: e.constant_id,
                offset: e.offset,
                size: e.size as u64,
            })
            .collect();
        let data = if sp.data_size == 0 || sp.p_data.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(sp.p_data as *const u8, sp.data_size).to_vec()
        };
        Some(vk_rpc::VkSpecializationInfo { map_entries, data })
    };
    vk_rpc::VkPipelineShaderStageCreateInfo {
        flags: s.flags.as_raw(),
        stage: s.stage.as_raw(),
        module_id: s.module.as_raw(),
        entry_point: cstr_to_string(s.p_name, "main"),
        specialization_info,
    }
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateComputePipelines(
    device: vk::Device,
    _pipeline_cache: vk::PipelineCache,
    create_info_count: u32,
    p_create_infos: *const vk::ComputePipelineCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipelines: *mut vk::Pipeline,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_pipelines.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let create_infos = slice_from_raw(p_create_infos, create_info_count)
            .iter()
            .map(|ci| vk_rpc::VkComputePipelineCreateInfo {
                flags: ci.flags.as_raw(),
                stage: convert_shader_stage(&ci.stage),
                layout_id: ci.layout.as_raw(),
                base_pipeline_id: ci.base_pipeline_handle.as_raw(),
                base_pipeline_index: ci.base_pipeline_index,
            })
            .collect();
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateComputePipelines {
            context_id: dev.context_id,
            create_infos,
        }) {
            Ok(VkRpcResp::PipelinesCreated { pipeline_ids }) => {
                if pipeline_ids.len() < create_info_count as usize {
                    return vk::Result::ERROR_INITIALIZATION_FAILED;
                }
                for (i, id) in pipeline_ids
                    .into_iter()
                    .take(create_info_count as usize)
                    .enumerate()
                {
                    *p_pipelines.add(i) = vk::Pipeline::from_raw(id);
                }
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

fn convert_stencil_op(s: vk::StencilOpState) -> vk_rpc::VkStencilOpState {
    vk_rpc::VkStencilOpState {
        fail_op: s.fail_op.as_raw(),
        pass_op: s.pass_op.as_raw(),
        depth_fail_op: s.depth_fail_op.as_raw(),
        compare_op: s.compare_op.as_raw(),
        compare_mask: s.compare_mask,
        write_mask: s.write_mask,
        reference: s.reference,
    }
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateGraphicsPipelines(
    device: vk::Device,
    _pipeline_cache: vk::PipelineCache,
    create_info_count: u32,
    p_create_infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipelines: *mut vk::Pipeline,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_pipelines.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let create_infos = slice_from_raw(p_create_infos, create_info_count)
            .iter()
            .map(|ci| {
                let stages = slice_from_raw(ci.p_stages, ci.stage_count)
                    .iter()
                    .map(|s| convert_shader_stage(s))
                    .collect();
                let vertex_input = if ci.p_vertex_input_state.is_null() {
                    vk_rpc::VkPipelineVertexInputState::default()
                } else {
                    let vi = &*ci.p_vertex_input_state;
                    vk_rpc::VkPipelineVertexInputState {
                        bindings: slice_from_raw(
                            vi.p_vertex_binding_descriptions,
                            vi.vertex_binding_description_count,
                        )
                        .iter()
                        .map(|b| vk_rpc::VkVertexInputBindingDescription {
                            binding: b.binding,
                            stride: b.stride,
                            input_rate: b.input_rate.as_raw(),
                        })
                        .collect(),
                        attributes: slice_from_raw(
                            vi.p_vertex_attribute_descriptions,
                            vi.vertex_attribute_description_count,
                        )
                        .iter()
                        .map(|a| vk_rpc::VkVertexInputAttributeDescription {
                            location: a.location,
                            binding: a.binding,
                            format: a.format.as_raw(),
                            offset: a.offset,
                        })
                        .collect(),
                    }
                };
                let input_assembly = if ci.p_input_assembly_state.is_null() {
                    vk_rpc::VkPipelineInputAssemblyState::default()
                } else {
                    let ia = &*ci.p_input_assembly_state;
                    vk_rpc::VkPipelineInputAssemblyState {
                        topology: ia.topology.as_raw(),
                        primitive_restart_enable: ia.primitive_restart_enable != vk::FALSE,
                    }
                };
                let tessellation_patch_control_points = if ci.p_tessellation_state.is_null() {
                    None
                } else {
                    Some((*ci.p_tessellation_state).patch_control_points)
                };
                let viewport_state = if ci.p_viewport_state.is_null() {
                    None
                } else {
                    let vp = &*ci.p_viewport_state;
                    Some(vk_rpc::VkPipelineViewportState {
                        viewports: slice_from_raw(vp.p_viewports, vp.viewport_count)
                            .iter()
                            .copied()
                            .map(from_vk_viewport)
                            .collect(),
                        viewport_count: vp.viewport_count,
                        scissors: slice_from_raw(vp.p_scissors, vp.scissor_count)
                            .iter()
                            .copied()
                            .map(from_vk_rect2d)
                            .collect(),
                        scissor_count: vp.scissor_count,
                    })
                };
                let rasterization = if ci.p_rasterization_state.is_null() {
                    vk_rpc::VkPipelineRasterizationState::default()
                } else {
                    let rs = &*ci.p_rasterization_state;
                    vk_rpc::VkPipelineRasterizationState {
                        depth_clamp_enable: rs.depth_clamp_enable != vk::FALSE,
                        rasterizer_discard_enable: rs.rasterizer_discard_enable != vk::FALSE,
                        polygon_mode: rs.polygon_mode.as_raw(),
                        cull_mode: rs.cull_mode.as_raw(),
                        front_face: rs.front_face.as_raw(),
                        depth_bias_enable: rs.depth_bias_enable != vk::FALSE,
                        depth_bias_constant_factor: rs.depth_bias_constant_factor,
                        depth_bias_clamp: rs.depth_bias_clamp,
                        depth_bias_slope_factor: rs.depth_bias_slope_factor,
                        line_width: rs.line_width,
                    }
                };
                let multisample = if ci.p_multisample_state.is_null() {
                    None
                } else {
                    let ms = &*ci.p_multisample_state;
                    let mask_words = ((ms.rasterization_samples.as_raw().max(1)) as usize).div_ceil(32);
                    let sample_mask = if ms.p_sample_mask.is_null() {
                        Vec::new()
                    } else {
                        std::slice::from_raw_parts(ms.p_sample_mask, mask_words).to_vec()
                    };
                    Some(vk_rpc::VkPipelineMultisampleState {
                        rasterization_samples: ms.rasterization_samples.as_raw(),
                        sample_shading_enable: ms.sample_shading_enable != vk::FALSE,
                        min_sample_shading: ms.min_sample_shading,
                        sample_mask,
                        alpha_to_coverage_enable: ms.alpha_to_coverage_enable != vk::FALSE,
                        alpha_to_one_enable: ms.alpha_to_one_enable != vk::FALSE,
                    })
                };
                let depth_stencil = if ci.p_depth_stencil_state.is_null() {
                    None
                } else {
                    let ds = &*ci.p_depth_stencil_state;
                    Some(vk_rpc::VkPipelineDepthStencilState {
                        depth_test_enable: ds.depth_test_enable != vk::FALSE,
                        depth_write_enable: ds.depth_write_enable != vk::FALSE,
                        depth_compare_op: ds.depth_compare_op.as_raw(),
                        depth_bounds_test_enable: ds.depth_bounds_test_enable != vk::FALSE,
                        stencil_test_enable: ds.stencil_test_enable != vk::FALSE,
                        front: convert_stencil_op(ds.front),
                        back: convert_stencil_op(ds.back),
                        min_depth_bounds: ds.min_depth_bounds,
                        max_depth_bounds: ds.max_depth_bounds,
                    })
                };
                let color_blend = if ci.p_color_blend_state.is_null() {
                    None
                } else {
                    let cb = &*ci.p_color_blend_state;
                    Some(vk_rpc::VkPipelineColorBlendState {
                        logic_op_enable: cb.logic_op_enable != vk::FALSE,
                        logic_op: cb.logic_op.as_raw(),
                        attachments: slice_from_raw(cb.p_attachments, cb.attachment_count)
                            .iter()
                            .map(|a| vk_rpc::VkPipelineColorBlendAttachmentState {
                                blend_enable: a.blend_enable != vk::FALSE,
                                src_color_blend_factor: a.src_color_blend_factor.as_raw(),
                                dst_color_blend_factor: a.dst_color_blend_factor.as_raw(),
                                color_blend_op: a.color_blend_op.as_raw(),
                                src_alpha_blend_factor: a.src_alpha_blend_factor.as_raw(),
                                dst_alpha_blend_factor: a.dst_alpha_blend_factor.as_raw(),
                                alpha_blend_op: a.alpha_blend_op.as_raw(),
                                color_write_mask: a.color_write_mask.as_raw(),
                            })
                            .collect(),
                        blend_constants: cb.blend_constants,
                    })
                };
                let dynamic_states = if ci.p_dynamic_state.is_null() {
                    Vec::new()
                } else {
                    let ds = &*ci.p_dynamic_state;
                    slice_from_raw(ds.p_dynamic_states, ds.dynamic_state_count)
                        .iter()
                        .map(|s| s.as_raw())
                        .collect()
                };
                let rendering_info = find_pnext_const::<vk::PipelineRenderingCreateInfo<'_>>(
                    ci.p_next,
                    vk::StructureType::PIPELINE_RENDERING_CREATE_INFO,
                )
                .map(|ri| vk_rpc::VkPipelineRenderingCreateInfo {
                    view_mask: ri.view_mask,
                    color_attachment_formats: slice_from_raw(
                        ri.p_color_attachment_formats,
                        ri.color_attachment_count,
                    )
                    .iter()
                    .map(|f| f.as_raw())
                    .collect(),
                    depth_attachment_format: ri.depth_attachment_format.as_raw(),
                    stencil_attachment_format: ri.stencil_attachment_format.as_raw(),
                });
                vk_rpc::VkGraphicsPipelineCreateInfo {
                    flags: ci.flags.as_raw(),
                    stages,
                    vertex_input,
                    input_assembly,
                    tessellation_patch_control_points,
                    viewport_state,
                    rasterization,
                    multisample,
                    depth_stencil,
                    color_blend,
                    dynamic_states,
                    layout_id: ci.layout.as_raw(),
                    render_pass_id: ci.render_pass.as_raw(),
                    subpass: ci.subpass,
                    base_pipeline_id: ci.base_pipeline_handle.as_raw(),
                    base_pipeline_index: ci.base_pipeline_index,
                    rendering_info,
                }
            })
            .collect();
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateGraphicsPipelines {
            context_id: dev.context_id,
            create_infos,
        }) {
            Ok(VkRpcResp::PipelinesCreated { pipeline_ids }) => {
                if pipeline_ids.len() < create_info_count as usize {
                    return vk::Result::ERROR_INITIALIZATION_FAILED;
                }
                for (i, id) in pipeline_ids
                    .into_iter()
                    .take(create_info_count as usize)
                    .enumerate()
                {
                    *p_pipelines.add(i) = vk::Pipeline::from_raw(id);
                }
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyPipeline(
    device: vk::Device,
    pipeline: vk::Pipeline,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if pipeline.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroyPipeline {
                context_id: dev.context_id,
                pipeline_id: pipeline.as_raw(),
            });
        }
    });
}

// ---------------------------------------------------------------------------
// RenderPass & Framebuffer
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateRenderPass(
    device: vk::Device,
    p_create_info: *const vk::RenderPassCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_render_pass: *mut vk::RenderPass,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_create_info.is_null() || p_render_pass.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let attachments = slice_from_raw(info.p_attachments, info.attachment_count)
            .iter()
            .map(|a| vk_rpc::VkAttachmentDescription {
                flags: a.flags.as_raw(),
                format: a.format.as_raw(),
                samples: a.samples.as_raw(),
                load_op: a.load_op.as_raw(),
                store_op: a.store_op.as_raw(),
                stencil_load_op: a.stencil_load_op.as_raw(),
                stencil_store_op: a.stencil_store_op.as_raw(),
                initial_layout: a.initial_layout.as_raw(),
                final_layout: a.final_layout.as_raw(),
            })
            .collect();
        let conv_ref = |r: &vk::AttachmentReference| vk_rpc::VkAttachmentReference {
            attachment: r.attachment,
            layout: r.layout.as_raw(),
        };
        let subpasses = slice_from_raw(info.p_subpasses, info.subpass_count)
            .iter()
            .map(|sp| vk_rpc::VkSubpassDescription {
                flags: sp.flags.as_raw(),
                pipeline_bind_point: sp.pipeline_bind_point.as_raw(),
                input_attachments: slice_from_raw(sp.p_input_attachments, sp.input_attachment_count)
                    .iter()
                    .map(conv_ref)
                    .collect(),
                color_attachments: slice_from_raw(sp.p_color_attachments, sp.color_attachment_count)
                    .iter()
                    .map(conv_ref)
                    .collect(),
                resolve_attachments: slice_from_raw(
                    sp.p_resolve_attachments,
                    sp.color_attachment_count,
                )
                .iter()
                .map(conv_ref)
                .collect(),
                depth_stencil_attachment: if sp.p_depth_stencil_attachment.is_null() {
                    None
                } else {
                    Some(conv_ref(&*sp.p_depth_stencil_attachment))
                },
                preserve_attachments: slice_from_raw(
                    sp.p_preserve_attachments,
                    sp.preserve_attachment_count,
                )
                .to_vec(),
            })
            .collect();
        let dependencies = slice_from_raw(info.p_dependencies, info.dependency_count)
            .iter()
            .map(|d| vk_rpc::VkSubpassDependency {
                src_subpass: d.src_subpass,
                dst_subpass: d.dst_subpass,
                src_stage_mask: d.src_stage_mask.as_raw(),
                dst_stage_mask: d.dst_stage_mask.as_raw(),
                src_access_mask: d.src_access_mask.as_raw(),
                dst_access_mask: d.dst_access_mask.as_raw(),
                dependency_flags: d.dependency_flags.as_raw(),
            })
            .collect();
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateRenderPass {
            context_id: dev.context_id,
            flags: info.flags.as_raw(),
            attachments,
            subpasses,
            dependencies,
        }) {
            Ok(VkRpcResp::RenderPassCreated { render_pass_id }) => {
                *p_render_pass = vk::RenderPass::from_raw(render_pass_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateRenderPass2(
    device: vk::Device,
    p_create_info: *const vk::RenderPassCreateInfo2<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_render_pass: *mut vk::RenderPass,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_create_info.is_null() || p_render_pass.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let attachments = slice_from_raw(info.p_attachments, info.attachment_count)
            .iter()
            .map(|a| vk_rpc::VkAttachmentDescription {
                flags: a.flags.as_raw(),
                format: a.format.as_raw(),
                samples: a.samples.as_raw(),
                load_op: a.load_op.as_raw(),
                store_op: a.store_op.as_raw(),
                stencil_load_op: a.stencil_load_op.as_raw(),
                stencil_store_op: a.stencil_store_op.as_raw(),
                initial_layout: a.initial_layout.as_raw(),
                final_layout: a.final_layout.as_raw(),
            })
            .collect();
        let conv_ref = |r: &vk::AttachmentReference2<'_>| vk_rpc::VkAttachmentReference {
            attachment: r.attachment,
            layout: r.layout.as_raw(),
        };
        let subpasses = slice_from_raw(info.p_subpasses, info.subpass_count)
            .iter()
            .map(|sp| vk_rpc::VkSubpassDescription {
                flags: sp.flags.as_raw(),
                pipeline_bind_point: sp.pipeline_bind_point.as_raw(),
                input_attachments: slice_from_raw(sp.p_input_attachments, sp.input_attachment_count)
                    .iter()
                    .map(conv_ref)
                    .collect(),
                color_attachments: slice_from_raw(sp.p_color_attachments, sp.color_attachment_count)
                    .iter()
                    .map(conv_ref)
                    .collect(),
                resolve_attachments: slice_from_raw(
                    sp.p_resolve_attachments,
                    sp.color_attachment_count,
                )
                .iter()
                .map(conv_ref)
                .collect(),
                depth_stencil_attachment: if sp.p_depth_stencil_attachment.is_null() {
                    None
                } else {
                    Some(conv_ref(&*sp.p_depth_stencil_attachment))
                },
                preserve_attachments: slice_from_raw(
                    sp.p_preserve_attachments,
                    sp.preserve_attachment_count,
                )
                .to_vec(),
            })
            .collect();
        let dependencies = slice_from_raw(info.p_dependencies, info.dependency_count)
            .iter()
            .map(|d| vk_rpc::VkSubpassDependency {
                src_subpass: d.src_subpass,
                dst_subpass: d.dst_subpass,
                src_stage_mask: d.src_stage_mask.as_raw(),
                dst_stage_mask: d.dst_stage_mask.as_raw(),
                src_access_mask: d.src_access_mask.as_raw(),
                dst_access_mask: d.dst_access_mask.as_raw(),
                dependency_flags: d.dependency_flags.as_raw(),
            })
            .collect();
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateRenderPass {
            context_id: dev.context_id,
            flags: info.flags.as_raw(),
            attachments,
            subpasses,
            dependencies,
        }) {
            Ok(VkRpcResp::RenderPassCreated { render_pass_id }) => {
                *p_render_pass = vk::RenderPass::from_raw(render_pass_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyRenderPass(
    device: vk::Device,
    render_pass: vk::RenderPass,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if render_pass.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroyRenderPass {
                context_id: dev.context_id,
                render_pass_id: render_pass.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateFramebuffer(
    device: vk::Device,
    p_create_info: *const vk::FramebufferCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_framebuffer: *mut vk::Framebuffer,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_create_info.is_null() || p_framebuffer.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let attachment_view_ids = slice_from_raw(info.p_attachments, info.attachment_count)
            .iter()
            .map(|v| v.as_raw())
            .collect();
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateFramebuffer {
            context_id: dev.context_id,
            flags: info.flags.as_raw(),
            render_pass_id: info.render_pass.as_raw(),
            attachment_view_ids,
            width: info.width,
            height: info.height,
            layers: info.layers,
        }) {
            Ok(VkRpcResp::FramebufferCreated { framebuffer_id }) => {
                *p_framebuffer = vk::Framebuffer::from_raw(framebuffer_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyFramebuffer(
    device: vk::Device,
    framebuffer: vk::Framebuffer,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if framebuffer.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroyFramebuffer {
                context_id: dev.context_id,
                framebuffer_id: framebuffer.as_raw(),
            });
        }
    });
}

// ---------------------------------------------------------------------------
// Sync & Queries
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateFence(
    device: vk::Device,
    p_create_info: *const vk::FenceCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_fence: *mut vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_fence.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let signaled = !p_create_info.is_null()
            && (*p_create_info).flags.contains(vk::FenceCreateFlags::SIGNALED);
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateFence {
            context_id: dev.context_id,
            signaled,
        }) {
            Ok(VkRpcResp::FenceCreated { fence_id }) => {
                *p_fence = vk::Fence::from_raw(fence_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyFence(
    device: vk::Device,
    fence: vk::Fence,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if fence.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroyFence {
                context_id: dev.context_id,
                fence_id: fence.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkWaitForFences(
    device: vk::Device,
    fence_count: u32,
    p_fences: *const vk::Fence,
    wait_all: vk::Bool32,
    timeout: u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let fence_ids = slice_from_raw(p_fences, fence_count)
            .iter()
            .map(|f| f.as_raw())
            .collect();
        match RpcClient::global().call_vk_bin(&VkRpcReq::WaitForFences {
            context_id: dev.context_id,
            fence_ids,
            wait_all: wait_all != vk::FALSE,
            timeout_ns: timeout,
        }) {
            Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
            Ok(VkRpcResp::VkResult { result }) => vk::Result::from_raw(result),
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkResetFences(
    device: vk::Device,
    fence_count: u32,
    p_fences: *const vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let fence_ids = slice_from_raw(p_fences, fence_count)
            .iter()
            .map(|f| f.as_raw())
            .collect();
        match RpcClient::global().call_vk_bin(&VkRpcReq::ResetFences {
            context_id: dev.context_id,
            fence_ids,
        }) {
            Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetFenceStatus(
    device: vk::Device,
    fence: vk::Fence,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        match RpcClient::global().call_vk_bin(&VkRpcReq::GetFenceStatus {
            context_id: dev.context_id,
            fence_id: fence.as_raw(),
        }) {
            Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
            Ok(VkRpcResp::VkResult { result }) => vk::Result::from_raw(result),
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateSemaphore(
    device: vk::Device,
    p_create_info: *const vk::SemaphoreCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_semaphore: *mut vk::Semaphore,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_semaphore.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let initial_timeline = if p_create_info.is_null() {
            None
        } else {
            find_pnext_const::<vk::SemaphoreTypeCreateInfo<'_>>(
                (*p_create_info).p_next,
                vk::StructureType::SEMAPHORE_TYPE_CREATE_INFO,
            )
            .and_then(|st| {
                (st.semaphore_type == vk::SemaphoreType::TIMELINE).then_some(st.initial_value)
            })
        };
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateSemaphore {
            context_id: dev.context_id,
            initial_timeline,
        }) {
            Ok(VkRpcResp::SemaphoreCreated { semaphore_id }) => {
                *p_semaphore = vk::Semaphore::from_raw(semaphore_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroySemaphore(
    device: vk::Device,
    semaphore: vk::Semaphore,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if semaphore.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroySemaphore {
                context_id: dev.context_id,
                semaphore_id: semaphore.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetSemaphoreCounterValue(
    device: vk::Device,
    semaphore: vk::Semaphore,
    p_value: *mut u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_value.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        match RpcClient::global().call_vk_bin(&VkRpcReq::GetSemaphoreCounterValue {
            context_id: dev.context_id,
            semaphore_id: semaphore.as_raw(),
        }) {
            Ok(VkRpcResp::SemaphoreCounterValue { value }) => {
                *p_value = value;
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkWaitSemaphores(
    device: vk::Device,
    p_wait_info: *const vk::SemaphoreWaitInfo<'_>,
    timeout: u64,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_wait_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_wait_info;
        let semaphore_ids = slice_from_raw(info.p_semaphores, info.semaphore_count)
            .iter()
            .map(|s| s.as_raw())
            .collect();
        let values = slice_from_raw(info.p_values, info.semaphore_count).to_vec();
        match RpcClient::global().call_vk_bin(&VkRpcReq::WaitSemaphores {
            context_id: dev.context_id,
            flags: info.flags.as_raw(),
            semaphore_ids,
            values,
            timeout_ns: timeout,
        }) {
            Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
            Ok(VkRpcResp::VkResult { result }) => vk::Result::from_raw(result),
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkSignalSemaphore(
    device: vk::Device,
    p_signal_info: *const vk::SemaphoreSignalInfo<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_signal_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_signal_info;
        match RpcClient::global().call_vk_bin(&VkRpcReq::SignalSemaphore {
            context_id: dev.context_id,
            semaphore_id: info.semaphore.as_raw(),
            value: info.value,
        }) {
            Ok(VkRpcResp::Ok) => vk::Result::SUCCESS,
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateQueryPool(
    device: vk::Device,
    p_create_info: *const vk::QueryPoolCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_query_pool: *mut vk::QueryPool,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_create_info.is_null() || p_query_pool.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        match RpcClient::global().call_vk_bin(&VkRpcReq::CreateQueryPool {
            context_id: dev.context_id,
            flags: info.flags.as_raw(),
            query_type: info.query_type.as_raw(),
            query_count: info.query_count,
            pipeline_statistics: info.pipeline_statistics.as_raw(),
        }) {
            Ok(VkRpcResp::QueryPoolCreated { query_pool_id }) => {
                *p_query_pool = vk::QueryPool::from_raw(query_pool_id);
                vk::Result::SUCCESS
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            _ => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyQueryPool(
    device: vk::Device,
    query_pool: vk::QueryPool,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if query_pool.as_raw() != 0 {
            let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroyQueryPool {
                context_id: dev.context_id,
                query_pool_id: query_pool.as_raw(),
            });
        }
    });
}

#[allow(non_snake_case)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn vkGetQueryPoolResults(
    device: vk::Device,
    query_pool: vk::QueryPool,
    first_query: u32,
    query_count: u32,
    data_size: usize,
    p_data: *mut c_void,
    stride: vk::DeviceSize,
    flags: vk::QueryResultFlags,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        match RpcClient::global().call_vk_bin(&VkRpcReq::GetQueryPoolResults {
            context_id: dev.context_id,
            query_pool_id: query_pool.as_raw(),
            first_query,
            query_count,
            data_size: data_size as u64,
            stride,
            flags: flags.as_raw(),
        }) {
            Ok(VkRpcResp::QueryPoolResults { result, data }) => {
                if !p_data.is_null() && !data.is_empty() {
                    let copy_len = data.len().min(data_size);
                    ptr::copy_nonoverlapping(data.as_ptr(), p_data as *mut u8, copy_len);
                }
                vk::Result::from_raw(result)
            }
            Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
            Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
            _ => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkResetQueryPool(
    device: vk::Device,
    query_pool: vk::QueryPool,
    first_query: u32,
    query_count: u32,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        // Host query reset is queued as a single-command batch on queue (0, 0).
        let _ = RpcClient::global().call_vk_bin(&VkRpcReq::QueueSubmit {
            context_id: dev.context_id,
            queue_family: 0,
            queue_index: 0,
            wait_semaphores: Vec::new(),
            signal_semaphores: Vec::new(),
            fence_id: 0,
            commands: vec![vk_rpc::VkCmd::ResetQueryPool {
                query_pool_id: query_pool.as_raw(),
                first_query,
                query_count,
            }],
        });
    });
}

// ---------------------------------------------------------------------------
// Command Pools & Buffer Allocation (local zero-RTT)
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateCommandPool(
    device: vk::Device,
    _p_create_info: *const vk::CommandPoolCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_command_pool: *mut vk::CommandPool,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_command_pool.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let id = dev.cmd_pools.create_pool();
        *p_command_pool = vk::CommandPool::from_raw(id);
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyCommandPool(
    device: vk::Device,
    command_pool: vk::CommandPool,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        if command_pool.as_raw() != 0 {
            dev.cmd_pools.destroy_pool(command_pool.as_raw());
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkResetCommandPool(
    device: vk::Device,
    command_pool: vk::CommandPool,
    flags: vk::CommandPoolResetFlags,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        dev.cmd_pools.reset_pool(
            command_pool.as_raw(),
            flags.contains(vk::CommandPoolResetFlags::RELEASE_RESOURCES),
        );
        vk::Result::SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkTrimCommandPool(
    _device: vk::Device,
    _command_pool: vk::CommandPool,
    _flags: vk::CommandPoolTrimFlags,
) {
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkAllocateCommandBuffers(
    device: vk::Device,
    p_allocate_info: *const vk::CommandBufferAllocateInfo<'_>,
    p_command_buffers: *mut vk::CommandBuffer,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        let Some(dev) = dev_ref(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        if p_allocate_info.is_null() || p_command_buffers.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_allocate_info;
        match dev.cmd_pools.allocate(
            info.command_pool.as_raw(),
            info.level,
            info.command_buffer_count as usize,
        ) {
            Ok(cbs) => {
                for (i, cb) in cbs.into_iter().enumerate() {
                    *p_command_buffers.add(i) = cb;
                }
                vk::Result::SUCCESS
            }
            Err(res) => res,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkFreeCommandBuffers(
    device: vk::Device,
    command_pool: vk::CommandPool,
    command_buffer_count: u32,
    p_command_buffers: *const vk::CommandBuffer,
) {
    ffi_guard((), || {
        let Some(dev) = dev_ref(device) else {
            return;
        };
        let cbs = slice_from_raw(p_command_buffers, command_buffer_count);
        dev.cmd_pools.free(command_pool.as_raw(), cbs);
    });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use infinigpu_proto::{AuthAck, AuthHello, ClientKind, Frame, MsgType, VideoCodec};
    use std::ffi::CString;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn vulkan_abi_struct_sizes_match_spec() {
        assert_eq!(std::mem::size_of::<vk::ExtensionProperties>(), 260);
        assert_eq!(std::mem::size_of::<vk::QueueFamilyProperties>(), 24);
        assert_eq!(std::mem::size_of::<vk::MemoryType>(), 8);
        assert_eq!(std::mem::size_of::<vk::MemoryHeap>(), 16);
        assert_eq!(std::mem::size_of::<vk::PhysicalDeviceMemoryProperties>(), 520);
        assert_eq!(std::mem::size_of::<vk::PhysicalDeviceFeatures>(), 220);
        assert_eq!(std::mem::size_of::<vk::PhysicalDeviceLimits>(), 504);
        assert_eq!(std::mem::size_of::<vk::PhysicalDeviceProperties>(), 824);
        assert_eq!(std::mem::size_of::<vk::ExternalMemoryProperties>(), 12);
        assert_eq!(std::mem::size_of::<vk::ExternalBufferProperties<'_>>(), 32);
        assert_eq!(std::mem::size_of::<vk::ExternalFenceProperties<'_>>(), 32);
        assert_eq!(std::mem::size_of::<vk::ExternalSemaphoreProperties<'_>>(), 32);
    }

    #[test]
    fn vk_map_memory_null_device_returns_error() {
        unsafe {
            let mut mapped: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let res = vkMapMemory(
                vk::Device::null(),
                vk::DeviceMemory::from_raw(1),
                0,
                4096,
                vk::MemoryMapFlags::empty(),
                &mut mapped,
            );
            assert_eq!(res, vk::Result::ERROR_MEMORY_MAP_FAILED);
            assert!(mapped.is_null());
            assert_eq!(
                vkMapMemory(
                    vk::Device::null(),
                    vk::DeviceMemory::from_raw(1),
                    0,
                    4096,
                    vk::MemoryMapFlags::empty(),
                    ptr::null_mut(),
                ),
                vk::Result::ERROR_MEMORY_MAP_FAILED
            );
        }
    }

    #[test]
    fn external_properties_zero_payload_only() {
        unsafe {
            let sentinel = 0x1234usize as *mut c_void;

            let mut buf_props = vk::ExternalBufferProperties {
                s_type: vk::StructureType::EXTERNAL_BUFFER_PROPERTIES,
                p_next: sentinel,
                external_memory_properties: vk::ExternalMemoryProperties {
                    external_memory_features: vk::ExternalMemoryFeatureFlags::from_raw(0xFF),
                    export_from_imported_handle_types:
                        vk::ExternalMemoryHandleTypeFlags::from_raw(0xFF),
                    compatible_handle_types: vk::ExternalMemoryHandleTypeFlags::from_raw(0xFF),
                },
                ..Default::default()
            };
            vkGetPhysicalDeviceExternalBufferProperties(
                vk::PhysicalDevice::null(),
                ptr::null(),
                &mut buf_props,
            );
            assert_eq!(
                buf_props.s_type,
                vk::StructureType::EXTERNAL_BUFFER_PROPERTIES
            );
            assert_eq!(buf_props.p_next, sentinel);
            assert!(buf_props
                .external_memory_properties
                .external_memory_features
                .is_empty());

            let mut fence_props = vk::ExternalFenceProperties {
                s_type: vk::StructureType::EXTERNAL_FENCE_PROPERTIES,
                p_next: sentinel,
                export_from_imported_handle_types:
                    vk::ExternalFenceHandleTypeFlags::from_raw(0xFF),
                compatible_handle_types: vk::ExternalFenceHandleTypeFlags::from_raw(0xFF),
                external_fence_features: vk::ExternalFenceFeatureFlags::from_raw(0xFF),
                ..Default::default()
            };
            vkGetPhysicalDeviceExternalFenceProperties(
                vk::PhysicalDevice::null(),
                ptr::null(),
                &mut fence_props,
            );
            assert_eq!(
                fence_props.s_type,
                vk::StructureType::EXTERNAL_FENCE_PROPERTIES
            );
            assert_eq!(fence_props.p_next, sentinel);
            assert!(fence_props.external_fence_features.is_empty());

            let mut sem_props = vk::ExternalSemaphoreProperties {
                s_type: vk::StructureType::EXTERNAL_SEMAPHORE_PROPERTIES,
                p_next: sentinel,
                export_from_imported_handle_types:
                    vk::ExternalSemaphoreHandleTypeFlags::from_raw(0xFF),
                compatible_handle_types: vk::ExternalSemaphoreHandleTypeFlags::from_raw(0xFF),
                external_semaphore_features: vk::ExternalSemaphoreFeatureFlags::from_raw(0xFF),
                ..Default::default()
            };
            vkGetPhysicalDeviceExternalSemaphoreProperties(
                vk::PhysicalDevice::null(),
                ptr::null(),
                &mut sem_props,
            );
            assert_eq!(
                sem_props.s_type,
                vk::StructureType::EXTERNAL_SEMAPHORE_PROPERTIES
            );
            assert_eq!(sem_props.p_next, sentinel);
            assert!(sem_props.external_semaphore_features.is_empty());
        }
    }

    #[test]
    fn ffi_guard_catches_panic() {
        let res = ffi_guard(vk::Result::ERROR_DEVICE_LOST, || -> vk::Result {
            panic!("simulated internal panic");
        });
        assert_eq!(res, vk::Result::ERROR_DEVICE_LOST);
    }

    #[test]
    fn negotiate_icd_interface_version() {
        unsafe {
            let mut v = 7u32;
            assert_eq!(
                vk_icdNegotiateLoaderICDInterfaceVersion(&mut v),
                vk::Result::SUCCESS
            );
            assert_eq!(v, 5);

            let mut v3 = 3u32;
            assert_eq!(
                vk_icdNegotiateLoaderICDInterfaceVersion(&mut v3),
                vk::Result::SUCCESS
            );
            assert_eq!(v3, 3);

            let mut v0 = 0u32;
            assert_eq!(
                vk_icdNegotiateLoaderICDInterfaceVersion(&mut v0),
                vk::Result::ERROR_INCOMPATIBLE_DRIVER
            );
        }
    }

    #[test]
    fn dispatchable_handles_start_with_loader_magic() {
        unsafe {
            let mut instance = vk::Instance::null();
            assert_eq!(
                vkCreateInstance(ptr::null(), ptr::null(), &mut instance),
                vk::Result::SUCCESS
            );
            assert!(!instance.is_null());
            let magic = *(instance.as_raw() as *const usize);
            assert_eq!(magic, ICD_LOADER_MAGIC);
            vkDestroyInstance(instance, ptr::null());
        }
    }

    #[test]
    fn rpc_config_tls_defaults() {
        assert!(!RpcConfig::parse("127.0.0.1:9443", None, None).use_tls);
        assert!(!RpcConfig::parse("10.0.0.2:9444", None, None).use_tls);
        assert!(!RpcConfig::parse("infinibay://connect?host=127.0.0.1&port=9443&vm=v&ticket=t", None, None).use_tls);
        assert!(RpcConfig::parse("infinibay://connect?host=gpu.example.com&port=9443&vm=v&ticket=t", None, None).use_tls);
    }

    fn mock_phys_info() -> vk_rpc::VkPhysicalDeviceInfo {
        let mut info = vk_rpc::VkPhysicalDeviceInfo::default();
        info.properties.api_version = vk::API_VERSION_1_3;
        info.properties.driver_version = 550;
        info.properties.vendor_id = 0x10DE;
        info.properties.device_id = 0x2231;
        info.properties.device_type = vk::PhysicalDeviceType::DISCRETE_GPU.as_raw();
        info.properties.device_name = "NVIDIA RTX A5000".into();
        info.features.sampler_anisotropy = true;
        info.features12.timeline_semaphore = true;
        info.features12.buffer_device_address = true; // ICD must mask this off!
        info.features13.synchronization2 = true;
        info.features13.dynamic_rendering = true;
        info.queue_families.push(vk_rpc::VkQueueFamilyProperties {
            queue_flags: (vk::QueueFlags::GRAPHICS
                | vk::QueueFlags::COMPUTE
                | vk::QueueFlags::TRANSFER)
                .as_raw(),
            queue_count: 16,
            timestamp_valid_bits: 64,
            min_image_transfer_granularity: vk_rpc::VkExtent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
        });
        info.memory_properties.memory_heaps.push(vk_rpc::VkMemoryHeap {
            size: 4096 * 1024 * 1024,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL.as_raw(),
        });
        info.memory_properties.memory_heaps.push(vk_rpc::VkMemoryHeap {
            size: 8 * 1024 * 1024 * 1024,
            flags: 0,
        });
        info.memory_properties.memory_types.push(vk_rpc::VkMemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw(),
            heap_index: 0,
        });
        info.memory_properties.memory_types.push(vk_rpc::VkMemoryType {
            property_flags: (vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT)
                .as_raw(),
            heap_index: 1,
        });
        info.supported_extensions.push(vk_rpc::VkExtensionProperties {
            extension_name: "VK_KHR_buffer_device_address".into(),
            spec_version: 1,
        });
        info.supported_extensions.push(vk_rpc::VkExtensionProperties {
            extension_name: "VK_KHR_timeline_semaphore".into(),
            spec_version: 2,
        });
        info
    }

    #[test]
    fn full_icd_lifecycle_memory_and_cmd_batch_against_mock_host() {
        let _guard = TEST_LOCK.lock().unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let submitted_cmds: Arc<Mutex<Vec<vk_rpc::VkCmd>>> = Arc::new(Mutex::new(Vec::new()));
        let submitted_cmds_srv = Arc::clone(&submitted_cmds);
        let mem_store: Arc<Mutex<HashMap<u64, Vec<u8>>>> = Arc::new(Mutex::new(HashMap::new()));
        let mem_store_srv = Arc::clone(&mem_store);

        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let hello_frame = Frame::read_from(&mut stream).unwrap();
            assert_eq!(hello_frame.msg_type, MsgType::AuthHello);
            let hello: AuthHello = serde_json::from_slice(&hello_frame.payload).unwrap();
            assert_eq!(hello.client_kind, ClientKind::GuestIcd);

            let ack = AuthAck {
                ok: true,
                session_id: "sess-test".into(),
                gpu_index: 0,
                gpu_name: "NVIDIA RTX A5000".into(),
                render_node: "/dev/dri/renderD128".into(),
                vram_quota_mb: 4096,
                vram_min_mb: 2048,
                vram_max_mb: 8192,
                vram_current_mb: 4096,
                codec: VideoCodec::H264,
                width: 1920,
                height: 1080,
                fps: 60,
                error: None,
                session_token: None,
            };
            Frame::json(MsgType::AuthAck, hello_frame.seq, &ack)
                .unwrap()
                .write_to(&mut stream)
                .unwrap();

            let mut next_id = 100u64;
            let mut used_bytes = 0u64;
            let quota_bytes = 4 * 1024 * 1024u64;

            while let Ok(frame) = Frame::read_from(&mut stream) {
                match frame.msg_type {
                    MsgType::GpuRpcRequest => {
                        let req: GpuRpcRequest = serde_json::from_slice(&frame.payload).unwrap();
                        let resp = match req {
                            GpuRpcRequest::EnumeratePhysicalDevices => GpuRpcResponse::Devices {
                                devices: vec![PhysicalDeviceInfo {
                                    gpu_index: 0,
                                    device_name: "NVIDIA RTX A5000".into(),
                                    vendor_id: 0x10DE,
                                    device_id: 0x2231,
                                    api_version: vk::API_VERSION_1_3,
                                    driver_version: 550,
                                    device_type: vk::PhysicalDeviceType::DISCRETE_GPU.as_raw()
                                        as u32,
                                    vram_total_mb: 24576,
                                    vram_quota_mb: 4096,
                                    pci_bus: "0000:01:00.0".into(),
                                    render_node: "/dev/dri/renderD128".into(),
                                    supports_vulkan: true,
                                    supports_opengl_zink: true,
                                    supports_directx_dxvk: true,
                                }],
                                exec_us: 120,
                            },
                            GpuRpcRequest::CreateContext { gpu_index, .. } => {
                                GpuRpcResponse::ContextCreated {
                                    context_id: 42,
                                    gpu_index,
                                    gpu_name: "NVIDIA RTX A5000".into(),
                                    vram_quota_mb: 4096,
                                    exec_us: 80,
                                }
                            }
                            GpuRpcRequest::RunComputeVerify {
                                elements,
                                multiplier,
                                ..
                            } => {
                                let checksum = (0..elements)
                                    .map(|i| (i as f64) * (multiplier as f64))
                                    .sum::<f64>();
                                GpuRpcResponse::ComputeVerified {
                                    gpu_name: "NVIDIA RTX A5000".into(),
                                    elements,
                                    checksum,
                                    hardware_vulkan: true,
                                    exec_us: 350,
                                }
                            }
                            GpuRpcRequest::DestroyContext { .. } => {
                                GpuRpcResponse::Ok { exec_us: 15 }
                            }
                            _ => GpuRpcResponse::Ok { exec_us: 1 },
                        };
                        Frame::json(MsgType::GpuRpcResponse, frame.seq, &resp)
                            .unwrap()
                            .write_to(&mut stream)
                            .unwrap();
                    }
                    MsgType::GpuVkBinReq => {
                        let req = VkRpcReq::decode(&frame.payload).unwrap();
                        let resp = match req {
                            VkRpcReq::GetPhysicalDeviceInfo { .. } => {
                                VkRpcResp::PhysicalDeviceInfo(Box::new(mock_phys_info()))
                            }
                            VkRpcReq::CreateBuffer { .. } => {
                                let id = next_id;
                                next_id += 1;
                                VkRpcResp::BufferCreated { buffer_id: id }
                            }
                            VkRpcReq::DestroyBuffer { .. } => VkRpcResp::Ok,
                            VkRpcReq::AllocateMemory { size, .. } => {
                                if used_bytes + size > quota_bytes {
                                    VkRpcResp::Error {
                                        vk_result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw(),
                                        message: "VRAM quota exceeded".into(),
                                    }
                                } else {
                                    used_bytes += size;
                                    let id = next_id;
                                    next_id += 1;
                                    mem_store_srv
                                        .lock()
                                        .unwrap()
                                        .insert(id, vec![0u8; size as usize]);
                                    VkRpcResp::MemoryAllocated { mem_id: id }
                                }
                            }
                            VkRpcReq::FreeMemory { mem_id, .. } => {
                                if let Some(buf) = mem_store_srv.lock().unwrap().remove(&mem_id) {
                                    used_bytes = used_bytes.saturating_sub(buf.len() as u64);
                                }
                                VkRpcResp::Ok
                            }
                            VkRpcReq::FlushMemory {
                                mem_id,
                                offset,
                                data,
                                ..
                            } => {
                                let mut store = mem_store_srv.lock().unwrap();
                                let buf = store.get_mut(&mem_id).unwrap();
                                let start = offset as usize;
                                buf[start..start + data.len()].copy_from_slice(&data);
                                VkRpcResp::Ok
                            }
                            VkRpcReq::InvalidateMemory {
                                mem_id,
                                offset,
                                size,
                                ..
                            } => {
                                let store = mem_store_srv.lock().unwrap();
                                let buf = store.get(&mem_id).unwrap();
                                let start = offset as usize;
                                VkRpcResp::MemoryData {
                                    data: buf[start..start + size as usize].to_vec(),
                                }
                            }
                            VkRpcReq::QueueSubmit { commands, .. } => {
                                submitted_cmds_srv.lock().unwrap().extend(commands);
                                VkRpcResp::Ok
                            }
                            VkRpcReq::DeviceWaitIdle { .. } => VkRpcResp::Ok,
                            _ => VkRpcResp::Ok,
                        };
                        resp.encode_frame(frame.seq)
                            .unwrap()
                            .write_to(&mut stream)
                            .unwrap();
                    }
                    _ => {}
                }
            }
        });

        configure_rpc_endpoint(&addr.to_string(), Some("test-ticket"), Some("vm-test-1"));

        unsafe {
            let p_create = CString::new("vkCreateInstance").unwrap();
            assert!(!vk_icdGetInstanceProcAddr(vk::Instance::null(), p_create.as_ptr()).is_null());

            let mut instance = vk::Instance::null();
            assert_eq!(
                vkCreateInstance(ptr::null(), ptr::null(), &mut instance),
                vk::Result::SUCCESS
            );

            let mut dev_count = 0u32;
            assert_eq!(
                vkEnumeratePhysicalDevices(instance, &mut dev_count, ptr::null_mut()),
                vk::Result::SUCCESS
            );
            assert_eq!(dev_count, 1);

            let mut phys = vk::PhysicalDevice::null();
            assert_eq!(
                vkEnumeratePhysicalDevices(instance, &mut dev_count, &mut phys),
                vk::Result::SUCCESS
            );
            assert_eq!(*(phys.as_raw() as *const usize), ICD_LOADER_MAGIC);

            // Real cached properties + features + BDA masked off
            let mut props = vk::PhysicalDeviceProperties::default();
            vkGetPhysicalDeviceProperties(phys, &mut props);
            assert_eq!(props.vendor_id, 0x10DE);
            assert_eq!(props.device_id, 0x2231);
            assert_eq!(
                CStr::from_ptr(props.device_name.as_ptr()).to_str().unwrap(),
                "NVIDIA RTX A5000"
            );

            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
            vkGetPhysicalDeviceFeatures2(phys, &mut f2);
            assert_eq!(f2.features.sampler_anisotropy, vk::TRUE);
            assert_eq!(f12.timeline_semaphore, vk::TRUE);
            assert_eq!(f12.buffer_device_address, vk::FALSE);

            // Device extensions must not advertise VK_KHR_buffer_device_address
            let mut ext_count = 0u32;
            assert_eq!(
                vkEnumerateDeviceExtensionProperties(
                    phys,
                    ptr::null(),
                    &mut ext_count,
                    ptr::null_mut()
                ),
                vk::Result::SUCCESS
            );
            let mut exts = vec![vk::ExtensionProperties::default(); ext_count as usize];
            assert_eq!(
                vkEnumerateDeviceExtensionProperties(
                    phys,
                    ptr::null(),
                    &mut ext_count,
                    exts.as_mut_ptr()
                ),
                vk::Result::SUCCESS
            );
            let ext_names: Vec<&str> = exts
                .iter()
                .map(|e| CStr::from_ptr(e.extension_name.as_ptr()).to_str().unwrap())
                .collect();
            assert!(!ext_names.contains(&"VK_KHR_buffer_device_address"));
            assert!(ext_names.contains(&"VK_KHR_timeline_semaphore"));
            assert!(ext_names.contains(&"VK_KHR_swapchain"));

            // Create logical device & queue
            let mut device = vk::Device::null();
            assert_eq!(
                vkCreateDevice(phys, ptr::null(), ptr::null(), &mut device),
                vk::Result::SUCCESS
            );
            assert_eq!(*(device.as_raw() as *const usize), ICD_LOADER_MAGIC);

            let mut queue = vk::Queue::null();
            vkGetDeviceQueue(device, 0, 0, &mut queue);
            assert_eq!(*(queue.as_raw() as *const usize), ICD_LOADER_MAGIC);
            assert_eq!(vkDeviceWaitIdle(device), vk::Result::SUCCESS);

            // Buffer + HOST_VISIBLE|HOST_COHERENT memory mapping + dirty flush on submit
            let buf_info = vk::BufferCreateInfo::default()
                .size(1024 * 1024)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
            let mut buffer = vk::Buffer::null();
            assert_eq!(
                vkCreateBuffer(device, &buf_info, ptr::null(), &mut buffer),
                vk::Result::SUCCESS
            );

            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(8192)
                .memory_type_index(1); // HOST_VISIBLE | HOST_COHERENT
            let mut mem = vk::DeviceMemory::null();
            assert_eq!(
                vkAllocateMemory(device, &alloc_info, ptr::null(), &mut mem),
                vk::Result::SUCCESS
            );

            let mut mapped: *mut c_void = ptr::null_mut();
            assert_eq!(
                vkMapMemory(
                    device,
                    mem,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                    &mut mapped
                ),
                vk::Result::SUCCESS
            );
            assert!(!mapped.is_null());
            *(mapped as *mut u32) = 0xCAFE_BABE;

            // Command pool + command buffer (ICD_LOADER_MAGIC) + batched submit
            let mut pool = vk::CommandPool::null();
            let pool_info = vk::CommandPoolCreateInfo::default();
            assert_eq!(
                vkCreateCommandPool(device, &pool_info, ptr::null(), &mut pool),
                vk::Result::SUCCESS
            );
            let mut cb = vk::CommandBuffer::null();
            let cb_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            assert_eq!(
                vkAllocateCommandBuffers(device, &cb_info, &mut cb),
                vk::Result::SUCCESS
            );
            assert_eq!(*(cb.as_raw() as *const usize), ICD_LOADER_MAGIC);

            assert_eq!(
                cmd_stream::vkBeginCommandBuffer(cb, ptr::null()),
                vk::Result::SUCCESS
            );
            cmd_stream::vkCmdBindPipeline(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                vk::Pipeline::from_raw(7),
            );
            cmd_stream::vkCmdDispatch(cb, 4, 1, 1);
            assert_eq!(cmd_stream::vkEndCommandBuffer(cb), vk::Result::SUCCESS);

            let cbs = [cb];
            let sub = vk::SubmitInfo::default().command_buffers(&cbs);
            assert_eq!(
                vkQueueSubmit(queue, 1, &sub, vk::Fence::null()),
                vk::Result::SUCCESS
            );

            // Verify coherent memory was flushed to host on submit!
            {
                let store = mem_store.lock().unwrap();
                let bytes = store.get(&mem.as_raw()).unwrap();
                assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 0xCAFE_BABE);
            }
            // Verify host modification is visible after invalidate
            {
                let mut store = mem_store.lock().unwrap();
                store.get_mut(&mem.as_raw()).unwrap()[4..8]
                    .copy_from_slice(&0x1234_5678u32.to_le_bytes());
            }
            let range = vk::MappedMemoryRange::default()
                .memory(mem)
                .offset(0)
                .size(16);
            assert_eq!(
                vkInvalidateMappedMemoryRanges(device, 1, &range),
                vk::Result::SUCCESS
            );
            assert_eq!(*(mapped.add(4) as *const u32), 0x1234_5678);

            // Verify batched commands arrived
            assert_eq!(submitted_cmds.lock().unwrap().len(), 2);

            vkUnmapMemory(device, mem);
            vkDestroyCommandPool(device, pool, ptr::null());

            // Quota exceeded (5 MiB > 4 MiB)
            let big_alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(5 * 1024 * 1024)
                .memory_type_index(0);
            let mut mem_oom = vk::DeviceMemory::null();
            assert_eq!(
                vkAllocateMemory(device, &big_alloc, ptr::null(), &mut mem_oom),
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            );

            vkFreeMemory(device, mem, ptr::null());
            vkDestroyBuffer(device, buffer, ptr::null());

            // C ABI compute verify entrypoint
            let mut checksum = 0.0f64;
            let mut exec_us = 0u32;
            assert_eq!(
                infinigpu_icd_run_compute_verify(0, 10, 2.0, &mut checksum, &mut exec_us),
                vk::Result::SUCCESS.as_raw()
            );
            assert!((checksum - 90.0).abs() < 1e-6);
            assert_eq!(exec_us, 350);

            vkDestroyDevice(device, ptr::null());
            vkDestroyInstance(instance, ptr::null());
        }

        reset_rpc_endpoint();
        server.join().unwrap();
    }
}
