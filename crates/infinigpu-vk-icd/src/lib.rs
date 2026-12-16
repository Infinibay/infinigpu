//! Cross-platform Khronos Vulkan ICD guest driver for InfiniGPU.
//!
//! Compiles as a shared library for both:
//! - Linux (`x86_64-unknown-linux-gnu` -> `libinfinigpu_vk_icd.so`)
//! - Windows (`x86_64-pc-windows-gnu` -> `infinigpu_vk_icd.dll`)
//!
//! Forwards Vulkan device enumeration, context creation, VRAM/buffer allocation,
//! and compute verification over `TCP_NODELAY` to `infinigpu-host` using
//! `infinigpu-proto` (`ClientKind::GuestIcd`).

// All exported `vk*` C ABI entrypoints follow the Khronos Vulkan specification's
// pointer and handle validity contracts.
#![allow(clippy::missing_safety_doc)]

pub mod rpc;
pub mod vk_types;

use infinigpu_proto::{GpuRpcRequest, GpuRpcResponse, PhysicalDeviceInfo};
use rpc::{IcdError, RpcClient, RpcConfig};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use std::sync::Mutex;
use vk_types::*;

// ---------------------------------------------------------------------------
// FFI panic guard
// ---------------------------------------------------------------------------

/// Guards an FFI entrypoint so a Rust panic can never unwind across the C ABI
/// boundary (which is undefined behavior).
#[inline]
fn ffi_guard<T>(default: T, f: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(default)
}

// ---------------------------------------------------------------------------
// Dispatchable Vulkan ICD object wrappers
// ---------------------------------------------------------------------------
// Every dispatchable Vulkan handle MUST start with `loader_magic: usize`
// initialized to `ICD_LOADER_MAGIC` (0x01CDC0DE) at offset 0.

#[repr(C)]
struct IcdInstance {
    loader_magic: usize,
    // Heap-pinned `Box`es are required for FFI pointer stability: raw
    // `VkPhysicalDevice` pointers handed to the Vulkan loader/application must
    // remain valid across `Vec` reallocations and subsequent enumerations.
    #[allow(clippy::vec_box)]
    physical_devices: Mutex<Vec<Box<IcdPhysicalDevice>>>,
}

#[repr(C)]
struct IcdPhysicalDevice {
    loader_magic: usize,
    info: PhysicalDeviceInfo,
}

#[repr(C)]
struct IcdQueue {
    loader_magic: usize,
    #[allow(dead_code)]
    family_index: u32,
    #[allow(dead_code)]
    queue_index: u32,
}

#[repr(C)]
struct IcdDevice {
    loader_magic: usize,
    context_id: u64,
    #[allow(dead_code)]
    gpu_index: u32,
    // Heap-pinned `Box<IcdQueue>` entries protected by a `Mutex` so
    // `vkGetDeviceQueue` never creates a `&mut IcdDevice` alias concurrently
    // with other threads, and returned `VkQueue` pointers remain valid until
    // `vkDestroyDevice`.
    queues: Mutex<HashMap<(u32, u32), Box<IcdQueue>>>,
    buffer_sizes: Mutex<HashMap<u64, u64>>,
}

const INSTANCE_EXTENSIONS: &[(&str, u32)] = &[
    ("VK_KHR_get_physical_device_properties2", 2),
];

const DEVICE_EXTENSIONS: &[(&str, u32)] = &[("VK_KHR_swapchain", 70)];

// ---------------------------------------------------------------------------
// Rust helper API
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

    // Best-effort cleanup of the temporary verification context.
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

/// Runs a hardware compute verification workload through the ICD RPC channel.
///
/// Returns `VK_SUCCESS` (`0`) on success, or a negative `VkResult` on failure.
#[no_mangle]
pub unsafe extern "system" fn infinigpu_icd_run_compute_verify(
    gpu_index: u32,
    elements: u32,
    multiplier: f32,
    out_checksum: *mut f64,
    out_exec_us: *mut u32,
) -> i32 {
    ffi_guard(VK_ERROR_DEVICE_LOST, || {
        match run_compute_verify(gpu_index, elements, multiplier) {
            Ok(res) => {
                if !out_checksum.is_null() {
                    *out_checksum = res.checksum;
                }
                if !out_exec_us.is_null() {
                    *out_exec_us = res.exec_us;
                }
                VK_SUCCESS
            }
            Err(IcdError::HostError { vk_result, .. }) => vk_result,
            Err(_) => VK_ERROR_DEVICE_LOST,
        }
    })
}

// ---------------------------------------------------------------------------
// Khronos Vulkan ICD Loader Interface Entrypoints
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(
    p_supported_version: *mut u32,
) -> VkResult {
    if p_supported_version.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let loader_version = *p_supported_version;
    if loader_version < 1 {
        return VK_ERROR_INCOMPATIBLE_DRIVER;
    }
    if loader_version > SUPPORTED_ICD_INTERFACE_VERSION {
        *p_supported_version = SUPPORTED_ICD_INTERFACE_VERSION;
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(
    instance: VkInstance,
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
            "vkCreateInstance" => return vkCreateInstance as *mut c_void,
            "vkGetInstanceProcAddr" => return vk_icdGetInstanceProcAddr as *mut c_void,
            _ => {}
        }

        if instance.is_null() {
            return ptr::null_mut();
        }

        match name {
            "vkDestroyInstance" => vkDestroyInstance as *mut c_void,
            "vkEnumeratePhysicalDevices" => vkEnumeratePhysicalDevices as *mut c_void,
            "vkEnumeratePhysicalDeviceGroups" | "vkEnumeratePhysicalDeviceGroupsKHR" => {
                vkEnumeratePhysicalDeviceGroups as *mut c_void
            }
            "vkGetPhysicalDeviceProperties" => vkGetPhysicalDeviceProperties as *mut c_void,
            "vkGetPhysicalDeviceProperties2" | "vkGetPhysicalDeviceProperties2KHR" => {
                vkGetPhysicalDeviceProperties2 as *mut c_void
            }
            "vkGetPhysicalDeviceFeatures" => vkGetPhysicalDeviceFeatures as *mut c_void,
            "vkGetPhysicalDeviceFeatures2" | "vkGetPhysicalDeviceFeatures2KHR" => {
                vkGetPhysicalDeviceFeatures2 as *mut c_void
            }
            "vkGetPhysicalDeviceFormatProperties" => {
                vkGetPhysicalDeviceFormatProperties as *mut c_void
            }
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
            "vkEnumerateDeviceLayerProperties" => {
                vkEnumerateDeviceLayerProperties as *mut c_void
            }
            "vkGetPhysicalDeviceQueueFamilyProperties" => {
                vkGetPhysicalDeviceQueueFamilyProperties as *mut c_void
            }
            "vkGetPhysicalDeviceQueueFamilyProperties2"
            | "vkGetPhysicalDeviceQueueFamilyProperties2KHR" => {
                vkGetPhysicalDeviceQueueFamilyProperties2 as *mut c_void
            }
            "vkGetPhysicalDeviceMemoryProperties" => {
                vkGetPhysicalDeviceMemoryProperties as *mut c_void
            }
            "vkGetPhysicalDeviceMemoryProperties2" | "vkGetPhysicalDeviceMemoryProperties2KHR" => {
                vkGetPhysicalDeviceMemoryProperties2 as *mut c_void
            }
            "vkEnumerateDeviceExtensionProperties" => {
                vkEnumerateDeviceExtensionProperties as *mut c_void
            }
            "vkCreateDevice" => vkCreateDevice as *mut c_void,
            // Device-level functions can also be queried via vkGetInstanceProcAddr.
            other => {
                let p = resolve_device_proc(other);
                if p.is_null() && std::env::var("INFINIGPU_ICD_DEBUG").is_ok() {
                    eprintln!("[infinigpu-icd] unresolved instance proc: {other}");
                }
                p
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetPhysicalDeviceProcAddr(
    instance: VkInstance,
    p_name: *const c_char,
) -> PfnVkVoidFunction {
    if instance.is_null() || p_name.is_null() {
        return ptr::null_mut();
    }
    let Ok(name) = CStr::from_ptr(p_name).to_str() else {
        return ptr::null_mut();
    };

    match name {
        "vkGetPhysicalDeviceProperties" => vkGetPhysicalDeviceProperties as *mut c_void,
        "vkGetPhysicalDeviceProperties2" | "vkGetPhysicalDeviceProperties2KHR" => {
            vkGetPhysicalDeviceProperties2 as *mut c_void
        }
        "vkGetPhysicalDeviceFeatures" => vkGetPhysicalDeviceFeatures as *mut c_void,
        "vkGetPhysicalDeviceFeatures2" | "vkGetPhysicalDeviceFeatures2KHR" => {
            vkGetPhysicalDeviceFeatures2 as *mut c_void
        }
        "vkGetPhysicalDeviceFormatProperties" => {
            vkGetPhysicalDeviceFormatProperties as *mut c_void
        }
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
        "vkEnumerateDeviceLayerProperties" => {
            vkEnumerateDeviceLayerProperties as *mut c_void
        }
        "vkGetPhysicalDeviceQueueFamilyProperties" => {
            vkGetPhysicalDeviceQueueFamilyProperties as *mut c_void
        }
        "vkGetPhysicalDeviceQueueFamilyProperties2"
        | "vkGetPhysicalDeviceQueueFamilyProperties2KHR" => {
            vkGetPhysicalDeviceQueueFamilyProperties2 as *mut c_void
        }
        "vkGetPhysicalDeviceMemoryProperties" => {
            vkGetPhysicalDeviceMemoryProperties as *mut c_void
        }
        "vkGetPhysicalDeviceMemoryProperties2" | "vkGetPhysicalDeviceMemoryProperties2KHR" => {
            vkGetPhysicalDeviceMemoryProperties2 as *mut c_void
        }
        "vkEnumerateDeviceExtensionProperties" => {
            vkEnumerateDeviceExtensionProperties as *mut c_void
        }
        "vkCreateDevice" => vkCreateDevice as *mut c_void,
        _ => ptr::null_mut(),
    }
}

fn resolve_device_proc(name: &str) -> PfnVkVoidFunction {
    let ptr = match name {
        "vkDestroyDevice" => vkDestroyDevice as *mut c_void,
        "vkGetDeviceProcAddr" => vkGetDeviceProcAddr as *mut c_void,
        "vkGetDeviceQueue" => vkGetDeviceQueue as *mut c_void,
        "vkDeviceWaitIdle" => vkDeviceWaitIdle as *mut c_void,
        "vkQueueSubmit" => vkQueueSubmit as *mut c_void,
        "vkQueueWaitIdle" => vkQueueWaitIdle as *mut c_void,
        "vkCreateBuffer" => vkCreateBuffer as *mut c_void,
        "vkDestroyBuffer" => vkDestroyBuffer as *mut c_void,
        "vkGetBufferMemoryRequirements" => vkGetBufferMemoryRequirements as *mut c_void,
        "vkBindBufferMemory" => vkBindBufferMemory as *mut c_void,
        "vkCreateImage" => vkCreateImage as *mut c_void,
        "vkDestroyImage" => vkDestroyImage as *mut c_void,
        "vkGetImageMemoryRequirements" => vkGetImageMemoryRequirements as *mut c_void,
        "vkBindImageMemory" => vkBindImageMemory as *mut c_void,
        "vkAllocateMemory" => vkAllocateMemory as *mut c_void,
        "vkFreeMemory" => vkFreeMemory as *mut c_void,
        "vkMapMemory" => vkMapMemory as *mut c_void,
        "vkUnmapMemory" => vkUnmapMemory as *mut c_void,
        "vkCreateFence" => vkCreateFence as *mut c_void,
        "vkDestroyFence" => vkDestroyFence as *mut c_void,
        "vkWaitForFences" => vkWaitForFences as *mut c_void,
        "vkResetFences" => vkResetFences as *mut c_void,
        "vkCreateCommandPool" => vkCreateCommandPool as *mut c_void,
        "vkDestroyCommandPool" => vkDestroyCommandPool as *mut c_void,
        _ => ptr::null_mut(),
    };
    if ptr.is_null() && std::env::var("INFINIGPU_ICD_DEBUG").is_ok() {
        eprintln!("[infinigpu-icd] unresolved device proc: {name}");
    }
    ptr
}

// ---------------------------------------------------------------------------
// Core Vulkan ICD Entrypoints
// ---------------------------------------------------------------------------

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceFormatProperties(
    _physical_device: VkPhysicalDevice,
    _format: u32,
    p_format_properties: *mut [u32; 3],
) {
    if !p_format_properties.is_null() {
        // Advertise standard linear/optimal/buffer feature bits (sampled, transfer, color/storage)
        *p_format_properties = [0x0000_007F, 0x0000_1FFF, 0x0000_007F];
    }
}

#[repr(C)]
pub struct VkImageFormatProperties {
    pub max_extent: [u32; 3],
    pub max_mip_levels: u32,
    pub max_array_layers: u32,
    pub sample_counts: u32,
    pub max_resource_size: u64,
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceImageFormatProperties(
    _physical_device: VkPhysicalDevice,
    _format: u32,
    _ty: u32,
    _tiling: u32,
    _usage: u32,
    _flags: u32,
    p_image_format_properties: *mut VkImageFormatProperties,
) -> VkResult {
    if p_image_format_properties.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *p_image_format_properties = VkImageFormatProperties {
        max_extent: [16384, 16384, 2048],
        max_mip_levels: 15,
        max_array_layers: 2048,
        sample_counts: 0x0F,
        max_resource_size: 1u64 << 32,
    };
    VK_SUCCESS
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceSparseImageFormatProperties(
    _physical_device: VkPhysicalDevice,
    _format: u32,
    _ty: u32,
    _samples: u32,
    _usage: u32,
    _tiling: u32,
    p_property_count: *mut u32,
    _p_properties: *mut c_void,
) {
    if !p_property_count.is_null() {
        *p_property_count = 0;
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceProperties2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub properties: VkPhysicalDeviceProperties,
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceProperties2(
    physical_device: VkPhysicalDevice,
    p_properties: *mut VkPhysicalDeviceProperties2,
) {
    if !p_properties.is_null() {
        vkGetPhysicalDeviceProperties(physical_device, &mut (*p_properties).properties);
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceFeatures2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub features: VkPhysicalDeviceFeatures,
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceFeatures2(
    physical_device: VkPhysicalDevice,
    p_features: *mut VkPhysicalDeviceFeatures2,
) {
    if !p_features.is_null() {
        vkGetPhysicalDeviceFeatures(physical_device, &mut (*p_features).features);
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceMemoryProperties2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub memory_properties: VkPhysicalDeviceMemoryProperties,
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceMemoryProperties2(
    physical_device: VkPhysicalDevice,
    p_memory_properties: *mut VkPhysicalDeviceMemoryProperties2,
) {
    if !p_memory_properties.is_null() {
        vkGetPhysicalDeviceMemoryProperties(
            physical_device,
            &mut (*p_memory_properties).memory_properties,
        );
    }
}

#[repr(C)]
pub struct VkQueueFamilyProperties2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub queue_family_properties: VkQueueFamilyProperties,
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceQueueFamilyProperties2(
    physical_device: VkPhysicalDevice,
    p_queue_family_property_count: *mut u32,
    p_queue_family_properties: *mut VkQueueFamilyProperties2,
) {
    if p_queue_family_property_count.is_null() {
        return;
    }
    if p_queue_family_properties.is_null() {
        *p_queue_family_property_count = 1;
        return;
    }
    if *p_queue_family_property_count >= 1 {
        let mut count = 1u32;
        vkGetPhysicalDeviceQueueFamilyProperties(
            physical_device,
            &mut count,
            &mut (*p_queue_family_properties).queue_family_properties,
        );
        *p_queue_family_property_count = count;
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceGroupProperties {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub physical_device_count: u32,
    pub physical_devices: [VkPhysicalDevice; 32],
    pub subset_allocation: u32,
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumeratePhysicalDeviceGroups(
    instance: VkInstance,
    p_group_count: *mut u32,
    p_group_properties: *mut VkPhysicalDeviceGroupProperties,
) -> VkResult {
    if p_group_count.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let mut dev_count = 0u32;
    let res = vkEnumeratePhysicalDevices(instance, &mut dev_count, ptr::null_mut());
    if res != VK_SUCCESS {
        return res;
    }
    if p_group_properties.is_null() {
        *p_group_count = dev_count;
        return VK_SUCCESS;
    }
    let mut devs = vec![ptr::null_mut(); dev_count as usize];
    let _ = vkEnumeratePhysicalDevices(instance, &mut dev_count, devs.as_mut_ptr());
    let to_copy = (*p_group_count).min(dev_count) as usize;
    for (i, &dev) in devs.iter().take(to_copy).enumerate() {
        let g = &mut *p_group_properties.add(i);
        g.physical_device_count = 1;
        g.physical_devices = [ptr::null_mut(); 32];
        g.physical_devices[0] = dev;
        g.subset_allocation = 0;
    }
    *p_group_count = to_copy as u32;
    if to_copy < dev_count as usize {
        VK_INCOMPLETE
    } else {
        VK_SUCCESS
    }
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceToolProperties(
    _physical_device: VkPhysicalDevice,
    p_tool_count: *mut u32,
    _p_tool_properties: *mut c_void,
) -> VkResult {
    if !p_tool_count.is_null() {
        *p_tool_count = 0;
    }
    VK_SUCCESS
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceExternalBufferProperties(
    _physical_device: VkPhysicalDevice,
    _p_external_buffer_info: *const c_void,
    p_external_buffer_properties: *mut VkExternalBufferProperties,
) {
    if !p_external_buffer_properties.is_null() {
        (*p_external_buffer_properties).external_memory_properties =
            VkExternalMemoryProperties::default();
    }
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceExternalFenceProperties(
    _physical_device: VkPhysicalDevice,
    _p_external_fence_info: *const c_void,
    p_external_fence_properties: *mut VkExternalFenceProperties,
) {
    if !p_external_fence_properties.is_null() {
        let props = &mut *p_external_fence_properties;
        props.export_from_imported_handle_types = 0;
        props.compatible_handle_types = 0;
        props.external_fence_features = 0;
    }
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceExternalSemaphoreProperties(
    _physical_device: VkPhysicalDevice,
    _p_external_semaphore_info: *const c_void,
    p_external_semaphore_properties: *mut VkExternalSemaphoreProperties,
) {
    if !p_external_semaphore_properties.is_null() {
        let props = &mut *p_external_semaphore_properties;
        props.export_from_imported_handle_types = 0;
        props.compatible_handle_types = 0;
        props.external_semaphore_features = 0;
    }
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumerateDeviceLayerProperties(
    _physical_device: VkPhysicalDevice,
    p_property_count: *mut u32,
    _p_properties: *mut c_void,
) -> VkResult {
    if !p_property_count.is_null() {
        *p_property_count = 0;
    }
    VK_SUCCESS
}

#[repr(C)]
pub struct VkFormatProperties2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub format_properties: [u32; 3],
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceFormatProperties2(
    physical_device: VkPhysicalDevice,
    format: u32,
    p_format_properties: *mut VkFormatProperties2,
) {
    if !p_format_properties.is_null() {
        vkGetPhysicalDeviceFormatProperties(
            physical_device,
            format,
            &mut (*p_format_properties).format_properties,
        );
    }
}

#[repr(C)]
pub struct VkImageFormatProperties2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub image_format_properties: VkImageFormatProperties,
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceImageFormatProperties2(
    physical_device: VkPhysicalDevice,
    _p_image_format_info: *const c_void,
    p_image_format_properties: *mut VkImageFormatProperties2,
) -> VkResult {
    if p_image_format_properties.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    vkGetPhysicalDeviceImageFormatProperties(
        physical_device,
        0,
        0,
        0,
        0,
        0,
        &mut (*p_image_format_properties).image_format_properties,
    )
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceSparseImageFormatProperties2(
    _physical_device: VkPhysicalDevice,
    _p_format_info: *const c_void,
    p_property_count: *mut u32,
    _p_properties: *mut c_void,
) {
    if !p_property_count.is_null() {
        *p_property_count = 0;
    }
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkQueueSubmit(
    _queue: *mut c_void,
    _submit_count: u32,
    _p_submits: *const c_void,
    _fence: u64,
) -> VkResult {
    ffi_guard(VK_ERROR_DEVICE_LOST, || VK_SUCCESS)
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkQueueWaitIdle(_queue: *mut c_void) -> VkResult {
    VK_SUCCESS
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateImage(
    _device: VkDevice,
    _p_create_info: *const c_void,
    _p_allocator: *const c_void,
    p_image: *mut u64,
) -> VkResult {
    if p_image.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *p_image = 0x1000_0001;
    VK_SUCCESS
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyImage(
    _device: VkDevice,
    _image: u64,
    _p_allocator: *const c_void,
) {
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetImageMemoryRequirements(
    _device: VkDevice,
    _image: u64,
    p_memory_requirements: *mut VkMemoryRequirements,
) {
    if !p_memory_requirements.is_null() {
        *p_memory_requirements = VkMemoryRequirements {
            size: 65536,
            alignment: 4096,
            memory_type_bits: 0x3,
        };
    }
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkBindImageMemory(
    _device: VkDevice,
    _image: u64,
    _memory: u64,
    _memory_offset: u64,
) -> VkResult {
    VK_SUCCESS
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkMapMemory(
    _device: VkDevice,
    _memory: u64,
    _offset: u64,
    _size: u64,
    _flags: u32,
    pp_data: *mut *mut c_void,
) -> VkResult {
    if !pp_data.is_null() {
        *pp_data = ptr::null_mut();
    }
    VK_ERROR_MEMORY_MAP_FAILED
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkUnmapMemory(_device: VkDevice, _memory: u64) {}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateFence(
    _device: VkDevice,
    _p_create_info: *const c_void,
    _p_allocator: *const c_void,
    p_fence: *mut u64,
) -> VkResult {
    if p_fence.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *p_fence = 0x2000_0001;
    VK_SUCCESS
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyFence(
    _device: VkDevice,
    _fence: u64,
    _p_allocator: *const c_void,
) {
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkWaitForFences(
    _device: VkDevice,
    _fence_count: u32,
    _p_fences: *const u64,
    _wait_all: u32,
    _timeout: u64,
) -> VkResult {
    VK_SUCCESS
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkResetFences(
    _device: VkDevice,
    _fence_count: u32,
    _p_fences: *const u64,
) -> VkResult {
    VK_SUCCESS
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateCommandPool(
    _device: VkDevice,
    _p_create_info: *const c_void,
    _p_allocator: *const c_void,
    p_command_pool: *mut u64,
) -> VkResult {
    if p_command_pool.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *p_command_pool = 0x3000_0001;
    VK_SUCCESS
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyCommandPool(
    _device: VkDevice,
    _command_pool: u64,
    _p_allocator: *const c_void,
) {
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumerateInstanceVersion(p_api_version: *mut u32) -> VkResult {
    if p_api_version.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *p_api_version = VK_API_VERSION_1_3;
    VK_SUCCESS
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumerateInstanceExtensionProperties(
    p_layer_name: *const c_char,
    p_property_count: *mut u32,
    p_properties: *mut VkExtensionProperties,
) -> VkResult {
    if p_property_count.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if !p_layer_name.is_null() {
        let layer = CStr::from_ptr(p_layer_name).to_bytes();
        if !layer.is_empty() {
            *p_property_count = 0;
            return VK_SUCCESS;
        }
    }
    enumerate_extensions(INSTANCE_EXTENSIONS, p_property_count, p_properties)
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumerateDeviceExtensionProperties(
    physical_device: VkPhysicalDevice,
    p_layer_name: *const c_char,
    p_property_count: *mut u32,
    p_properties: *mut VkExtensionProperties,
) -> VkResult {
    if physical_device.is_null() || p_property_count.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if !p_layer_name.is_null() {
        let layer = CStr::from_ptr(p_layer_name).to_bytes();
        if !layer.is_empty() {
            *p_property_count = 0;
            return VK_SUCCESS;
        }
    }
    enumerate_extensions(DEVICE_EXTENSIONS, p_property_count, p_properties)
}

unsafe fn enumerate_extensions(
    list: &[(&str, u32)],
    p_property_count: *mut u32,
    p_properties: *mut VkExtensionProperties,
) -> VkResult {
    if p_properties.is_null() {
        *p_property_count = list.len() as u32;
        return VK_SUCCESS;
    }
    let capacity = *p_property_count as usize;
    let count = capacity.min(list.len());
    for (i, &(ext_name, spec_version)) in list.iter().take(count).enumerate() {
        let mut prop = VkExtensionProperties::default();
        write_c_string(&mut prop.extension_name, ext_name);
        prop.spec_version = spec_version;
        *p_properties.add(i) = prop;
    }
    *p_property_count = count as u32;
    if count < list.len() {
        VK_INCOMPLETE
    } else {
        VK_SUCCESS
    }
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateInstance(
    _p_create_info: *const c_void,
    _p_allocator: *const c_void,
    p_instance: *mut VkInstance,
) -> VkResult {
    ffi_guard(VK_ERROR_INITIALIZATION_FAILED, || {
        if p_instance.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let inst = Box::new(IcdInstance {
            loader_magic: ICD_LOADER_MAGIC,
            physical_devices: Mutex::new(Vec::new()),
        });
        *p_instance = Box::into_raw(inst) as VkInstance;
        VK_SUCCESS
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyInstance(
    instance: VkInstance,
    _p_allocator: *const c_void,
) {
    ffi_guard((), || {
        if !instance.is_null() {
            drop(Box::from_raw(instance as *mut IcdInstance));
        }
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkEnumeratePhysicalDevices(
    instance: VkInstance,
    p_physical_device_count: *mut u32,
    p_physical_devices: *mut VkPhysicalDevice,
) -> VkResult {
    ffi_guard(VK_ERROR_INITIALIZATION_FAILED, || {
        if instance.is_null() || p_physical_device_count.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let inst = &*(instance as *const IcdInstance);
        let mut cache = inst
            .physical_devices
            .lock()
            .unwrap_or_else(|p| p.into_inner());

        // Populate once while cache is empty; never clear or drop existing
        // `Box<IcdPhysicalDevice>` entries while the instance is alive so raw
        // `VkPhysicalDevice` pointers returned to the loader/app never dangle.
        if cache.is_empty() {
            match enumerate_devices() {
                Ok(devices) => {
                    for info in devices {
                        cache.push(Box::new(IcdPhysicalDevice {
                            loader_magic: ICD_LOADER_MAGIC,
                            info,
                        }));
                    }
                }
                Err(IcdError::HostError { vk_result, .. }) => return vk_result,
                Err(_) => {
                    // Host unreachable: report 0 devices cleanly so loader does not crash.
                    *p_physical_device_count = 0;
                    return VK_SUCCESS;
                }
            }
        }

        if p_physical_devices.is_null() {
            *p_physical_device_count = cache.len() as u32;
            return VK_SUCCESS;
        }

        let capacity = *p_physical_device_count as usize;
        let count = capacity.min(cache.len());
        for (i, dev) in cache.iter().take(count).enumerate() {
            let ptr: *const IcdPhysicalDevice = dev.as_ref();
            *p_physical_devices.add(i) = ptr as VkPhysicalDevice;
        }
        *p_physical_device_count = count as u32;
        if count < cache.len() {
            VK_INCOMPLETE
        } else {
            VK_SUCCESS
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceProperties(
    physical_device: VkPhysicalDevice,
    p_properties: *mut VkPhysicalDeviceProperties,
) {
    if physical_device.is_null() || p_properties.is_null() {
        return;
    }
    let phys = &*(physical_device as *const IcdPhysicalDevice);
    let info = &phys.info;

    let api_version = if info.api_version != 0 {
        info.api_version
    } else {
        VK_API_VERSION_1_3
    };
    let driver_version = if info.driver_version != 0 {
        info.driver_version
    } else {
        vk_make_api_version(0, 0, 1, 0)
    };
    let vendor_id = if info.vendor_id != 0 {
        info.vendor_id
    } else {
        NVIDIA_VENDOR_ID
    };
    let device_id = info.device_id;
    let device_type = if info.device_type != 0 {
        info.device_type
    } else {
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    };

    let name = if info.device_name.is_empty() {
        "InfiniGPU Virtual Vulkan Device"
    } else {
        &info.device_name
    };
    let mut device_name = [0 as c_char; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    write_c_string(&mut device_name, name);

    // Deterministic pipeline cache UUID derived from vendor/device/gpu_index.
    let mut pipeline_cache_uuid = [0u8; VK_UUID_SIZE];
    pipeline_cache_uuid[0..4].copy_from_slice(b"IGPU");
    pipeline_cache_uuid[4..8].copy_from_slice(&vendor_id.to_le_bytes());
    pipeline_cache_uuid[8..12].copy_from_slice(&device_id.to_le_bytes());
    pipeline_cache_uuid[12..16].copy_from_slice(&info.gpu_index.to_le_bytes());

    *p_properties = VkPhysicalDeviceProperties {
        api_version,
        driver_version,
        vendor_id,
        device_id,
        device_type,
        device_name,
        pipeline_cache_uuid,
        ..VkPhysicalDeviceProperties::default()
    };
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceFeatures(
    physical_device: VkPhysicalDevice,
    p_features: *mut VkPhysicalDeviceFeatures,
) {
    if physical_device.is_null() || p_features.is_null() {
        return;
    }
    *p_features = VkPhysicalDeviceFeatures::default_discrete_gpu();
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceQueueFamilyProperties(
    physical_device: VkPhysicalDevice,
    p_queue_family_property_count: *mut u32,
    p_queue_family_properties: *mut VkQueueFamilyProperties,
) {
    if physical_device.is_null() || p_queue_family_property_count.is_null() {
        return;
    }
    let families = [VkQueueFamilyProperties {
        queue_flags: VK_QUEUE_GRAPHICS_BIT
            | VK_QUEUE_COMPUTE_BIT
            | VK_QUEUE_TRANSFER_BIT
            | VK_QUEUE_SPARSE_BINDING_BIT,
        queue_count: 16,
        timestamp_valid_bits: 64,
        min_image_transfer_granularity: VkExtent3D {
            width: 1,
            height: 1,
            depth: 1,
        },
    }];

    if p_queue_family_properties.is_null() {
        *p_queue_family_property_count = families.len() as u32;
        return;
    }

    let capacity = *p_queue_family_property_count as usize;
    let count = capacity.min(families.len());
    for (i, family) in families.iter().take(count).enumerate() {
        *p_queue_family_properties.add(i) = *family;
    }
    *p_queue_family_property_count = count as u32;
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetPhysicalDeviceMemoryProperties(
    physical_device: VkPhysicalDevice,
    p_memory_properties: *mut VkPhysicalDeviceMemoryProperties,
) {
    if physical_device.is_null() || p_memory_properties.is_null() {
        return;
    }
    let phys = &*(physical_device as *const IcdPhysicalDevice);
    let vram_mb = if phys.info.vram_quota_mb > 0 {
        phys.info.vram_quota_mb
    } else if phys.info.vram_total_mb > 0 {
        phys.info.vram_total_mb
    } else {
        4096
    };
    let vram_bytes = vram_mb.saturating_mul(1024 * 1024);
    let sys_bytes: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB host-visible staging heap

    let mut memory_heaps = [VkMemoryHeap::default(); VK_MAX_MEMORY_HEAPS];
    memory_heaps[0] = VkMemoryHeap {
        size: vram_bytes,
        flags: VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
    };
    memory_heaps[1] = VkMemoryHeap {
        size: sys_bytes,
        flags: 0,
    };

    let mut memory_types = [VkMemoryType::default(); VK_MAX_MEMORY_TYPES];
    memory_types[0] = VkMemoryType {
        property_flags: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        heap_index: 0,
    };
    memory_types[1] = VkMemoryType {
        property_flags: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        heap_index: 1,
    };
    memory_types[2] = VkMemoryType {
        property_flags: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        heap_index: 0,
    };
    memory_types[3] = VkMemoryType {
        property_flags: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        heap_index: 1,
    };

    *p_memory_properties = VkPhysicalDeviceMemoryProperties {
        memory_type_count: 4,
        memory_types,
        memory_heap_count: 2,
        memory_heaps,
    };
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateDevice(
    physical_device: VkPhysicalDevice,
    _p_create_info: *const c_void,
    _p_allocator: *const c_void,
    p_device: *mut VkDevice,
) -> VkResult {
    ffi_guard(VK_ERROR_INITIALIZATION_FAILED, || {
        if physical_device.is_null() || p_device.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let phys = &*(physical_device as *const IcdPhysicalDevice);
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
                let mut queues = HashMap::new();
                queues.insert(
                    (0, 0),
                    Box::new(IcdQueue {
                        loader_magic: ICD_LOADER_MAGIC,
                        family_index: 0,
                        queue_index: 0,
                    }),
                );
                let dev = Box::new(IcdDevice {
                    loader_magic: ICD_LOADER_MAGIC,
                    context_id,
                    gpu_index,
                    queues: Mutex::new(queues),
                    buffer_sizes: Mutex::new(HashMap::new()),
                });
                *p_device = Box::into_raw(dev) as VkDevice;
                VK_SUCCESS
            }
            Ok(GpuRpcResponse::Error { vk_result, .. }) => vk_result,
            _ => VK_ERROR_INITIALIZATION_FAILED,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyDevice(device: VkDevice, _p_allocator: *const c_void) {
    ffi_guard((), || {
        if device.is_null() {
            return;
        }
        let dev = Box::from_raw(device as *mut IcdDevice);
        let _ = RpcClient::global().call(&GpuRpcRequest::DestroyContext {
            context_id: dev.context_id,
        });
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetDeviceProcAddr(
    device: VkDevice,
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

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetDeviceQueue(
    device: VkDevice,
    queue_family_index: u32,
    queue_index: u32,
    p_queue: *mut VkQueue,
) {
    ffi_guard((), || {
        if device.is_null() || p_queue.is_null() {
            return;
        }
        let dev = &*(device as *const IcdDevice);
        let mut queues = dev.queues.lock().unwrap_or_else(|p| p.into_inner());
        let queue = queues
            .entry((queue_family_index, queue_index))
            .or_insert_with(|| {
                Box::new(IcdQueue {
                    loader_magic: ICD_LOADER_MAGIC,
                    family_index: queue_family_index,
                    queue_index,
                })
            });
        let q_ptr: *const IcdQueue = queue.as_ref();
        *p_queue = q_ptr as VkQueue;
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDeviceWaitIdle(device: VkDevice) -> VkResult {
    if device.is_null() {
        return VK_ERROR_DEVICE_LOST;
    }
    VK_SUCCESS
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkCreateBuffer(
    device: VkDevice,
    p_create_info: *const VkBufferCreateInfo,
    _p_allocator: *const c_void,
    p_buffer: *mut VkBuffer,
) -> VkResult {
    ffi_guard(VK_ERROR_INITIALIZATION_FAILED, || {
        if device.is_null() || p_create_info.is_null() || p_buffer.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const IcdDevice);
        let info = &*p_create_info;

        let resp = RpcClient::global().call(&GpuRpcRequest::AllocateBuffer {
            context_id: dev.context_id,
            size_bytes: info.size,
            usage: info.usage,
        });

        match resp {
            Ok(GpuRpcResponse::BufferAllocated {
                buffer_id,
                size_bytes,
                ..
            }) => {
                if let Ok(mut map) = dev.buffer_sizes.lock() {
                    map.insert(buffer_id, size_bytes);
                }
                *p_buffer = buffer_id;
                VK_SUCCESS
            }
            Ok(GpuRpcResponse::Error { vk_result, .. }) => vk_result,
            _ => VK_ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkDestroyBuffer(
    device: VkDevice,
    buffer: VkBuffer,
    _p_allocator: *const c_void,
) {
    ffi_guard((), || {
        if device.is_null() || buffer == 0 {
            return;
        }
        let dev = &*(device as *const IcdDevice);
        if let Ok(mut map) = dev.buffer_sizes.lock() {
            map.remove(&buffer);
        }
        let _ = RpcClient::global().call(&GpuRpcRequest::FreeBuffer {
            context_id: dev.context_id,
            buffer_id: buffer,
        });
    });
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkGetBufferMemoryRequirements(
    device: VkDevice,
    buffer: VkBuffer,
    p_memory_requirements: *mut VkMemoryRequirements,
) {
    if device.is_null() || p_memory_requirements.is_null() {
        return;
    }
    let dev = &*(device as *const IcdDevice);
    let size = dev
        .buffer_sizes
        .lock()
        .ok()
        .and_then(|m| m.get(&buffer).copied())
        .unwrap_or(256);
    *p_memory_requirements = VkMemoryRequirements {
        size,
        alignment: 256,
        memory_type_bits: 0b1111,
    };
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkBindBufferMemory(
    device: VkDevice,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    _memory_offset: VkDeviceSize,
) -> VkResult {
    if device.is_null() || buffer == 0 || memory == 0 {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VK_SUCCESS
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkAllocateMemory(
    device: VkDevice,
    p_allocate_info: *const VkMemoryAllocateInfo,
    _p_allocator: *const c_void,
    p_memory: *mut VkDeviceMemory,
) -> VkResult {
    ffi_guard(VK_ERROR_OUT_OF_DEVICE_MEMORY, || {
        if device.is_null() || p_allocate_info.is_null() || p_memory.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const IcdDevice);
        let info = &*p_allocate_info;

        // Forward allocation to infinigpu-host so per-VM VRAM quota is enforced.
        let resp = RpcClient::global().call(&GpuRpcRequest::AllocateBuffer {
            context_id: dev.context_id,
            size_bytes: info.allocation_size,
            usage: 0x0000_0080 | info.memory_type_index,
        });

        match resp {
            Ok(GpuRpcResponse::BufferAllocated { buffer_id, .. }) => {
                *p_memory = buffer_id;
                VK_SUCCESS
            }
            Ok(GpuRpcResponse::Error { vk_result, .. }) => vk_result,
            _ => VK_ERROR_OUT_OF_DEVICE_MEMORY,
        }
    })
}

#[allow(non_snake_case)]
pub unsafe extern "system" fn vkFreeMemory(
    device: VkDevice,
    memory: VkDeviceMemory,
    _p_allocator: *const c_void,
) {
    ffi_guard((), || {
        if device.is_null() || memory == 0 {
            return;
        }
        let dev = &*(device as *const IcdDevice);
        let _ = RpcClient::global().call(&GpuRpcRequest::FreeBuffer {
            context_id: dev.context_id,
            buffer_id: memory,
        });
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
    use std::sync::Mutex;
    use std::thread;

    // Serialize tests that touch the global RPC client endpoint.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn vulkan_abi_struct_sizes_match_spec() {
        assert_eq!(std::mem::size_of::<VkExtensionProperties>(), 260);
        assert_eq!(std::mem::size_of::<VkQueueFamilyProperties>(), 24);
        assert_eq!(std::mem::size_of::<VkMemoryType>(), 8);
        assert_eq!(std::mem::size_of::<VkMemoryHeap>(), 16);
        assert_eq!(std::mem::size_of::<VkPhysicalDeviceMemoryProperties>(), 520);
        assert_eq!(std::mem::size_of::<VkPhysicalDeviceFeatures>(), 220);
        assert_eq!(std::mem::size_of::<VkPhysicalDeviceLimits>(), 504);
        assert_eq!(std::mem::size_of::<VkPhysicalDeviceProperties>(), 824);
        assert_eq!(std::mem::size_of::<VkExternalMemoryProperties>(), 12);
        assert_eq!(std::mem::size_of::<VkExternalBufferProperties>(), 32);
        assert_eq!(std::mem::size_of::<VkExternalFenceProperties>(), 32);
        assert_eq!(std::mem::size_of::<VkExternalSemaphoreProperties>(), 32);
    }

    #[test]
    fn vk_map_memory_returns_error_not_null_success() {
        unsafe {
            let mut mapped: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let res = vkMapMemory(ptr::null_mut(), 1, 0, 4096, 0, &mut mapped);
            assert_eq!(res, VK_ERROR_MEMORY_MAP_FAILED);
            assert!(mapped.is_null());
            assert_eq!(
                vkMapMemory(ptr::null_mut(), 1, 0, 4096, 0, ptr::null_mut()),
                VK_ERROR_MEMORY_MAP_FAILED
            );
        }
    }

    #[test]
    fn external_properties_zero_payload_only() {
        unsafe {
            let sentinel = 0x1234usize as *mut c_void;

            let mut buf_props = VkExternalBufferProperties {
                s_type: 1000071001,
                p_next: sentinel,
                external_memory_properties: VkExternalMemoryProperties {
                    external_memory_features: 0xFF,
                    export_from_imported_handle_types: 0xFF,
                    compatible_handle_types: 0xFF,
                },
            };
            vkGetPhysicalDeviceExternalBufferProperties(
                ptr::null_mut(),
                ptr::null(),
                &mut buf_props,
            );
            assert_eq!(buf_props.s_type, 1000071001);
            assert_eq!(buf_props.p_next, sentinel);
            assert_eq!(buf_props.external_memory_properties.external_memory_features, 0);
            assert_eq!(
                buf_props.external_memory_properties.export_from_imported_handle_types,
                0
            );
            assert_eq!(buf_props.external_memory_properties.compatible_handle_types, 0);

            let mut fence_props = VkExternalFenceProperties {
                s_type: 1000112002,
                p_next: sentinel,
                export_from_imported_handle_types: 0xFF,
                compatible_handle_types: 0xFF,
                external_fence_features: 0xFF,
            };
            vkGetPhysicalDeviceExternalFenceProperties(
                ptr::null_mut(),
                ptr::null(),
                &mut fence_props,
            );
            assert_eq!(fence_props.s_type, 1000112002);
            assert_eq!(fence_props.p_next, sentinel);
            assert_eq!(fence_props.export_from_imported_handle_types, 0);
            assert_eq!(fence_props.compatible_handle_types, 0);
            assert_eq!(fence_props.external_fence_features, 0);

            let mut sem_props = VkExternalSemaphoreProperties {
                s_type: 1000076001,
                p_next: sentinel,
                export_from_imported_handle_types: 0xFF,
                compatible_handle_types: 0xFF,
                external_semaphore_features: 0xFF,
            };
            vkGetPhysicalDeviceExternalSemaphoreProperties(
                ptr::null_mut(),
                ptr::null(),
                &mut sem_props,
            );
            assert_eq!(sem_props.s_type, 1000076001);
            assert_eq!(sem_props.p_next, sentinel);
            assert_eq!(sem_props.export_from_imported_handle_types, 0);
            assert_eq!(sem_props.compatible_handle_types, 0);
            assert_eq!(sem_props.external_semaphore_features, 0);
        }
    }

    #[test]
    fn ffi_guard_catches_panic() {
        let res = ffi_guard(VK_ERROR_DEVICE_LOST, || -> VkResult {
            panic!("simulated internal panic");
        });
        assert_eq!(res, VK_ERROR_DEVICE_LOST);
    }

    #[test]
    fn negotiate_icd_interface_version() {
        unsafe {
            let mut v = 7u32;
            assert_eq!(vk_icdNegotiateLoaderICDInterfaceVersion(&mut v), VK_SUCCESS);
            assert_eq!(v, 5);

            let mut v3 = 3u32;
            assert_eq!(vk_icdNegotiateLoaderICDInterfaceVersion(&mut v3), VK_SUCCESS);
            assert_eq!(v3, 3);

            let mut v0 = 0u32;
            assert_eq!(
                vk_icdNegotiateLoaderICDInterfaceVersion(&mut v0),
                VK_ERROR_INCOMPATIBLE_DRIVER
            );
        }
    }

    #[test]
    fn dispatchable_handles_start_with_loader_magic() {
        unsafe {
            let mut instance: VkInstance = ptr::null_mut();
            assert_eq!(
                vkCreateInstance(ptr::null(), ptr::null(), &mut instance),
                VK_SUCCESS
            );
            assert!(!instance.is_null());
            let magic = *(instance as *const usize);
            assert_eq!(magic, ICD_LOADER_MAGIC);
            vkDestroyInstance(instance, ptr::null());
        }
    }

    #[test]
    fn full_icd_lifecycle_against_mock_host() {
        let _guard = TEST_LOCK.lock().unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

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
            };
            Frame::json(MsgType::AuthAck, hello_frame.seq, &ack)
                .unwrap()
                .write_to(&mut stream)
                .unwrap();

            let mut next_buf_id = 100u64;
            let mut used_bytes = 0u64;
            let quota_bytes = 4 * 1024 * 1024u64; // 4 MiB mock quota

            while let Ok(frame) = Frame::read_from(&mut stream) {
                if frame.msg_type != MsgType::GpuRpcRequest {
                    continue;
                }
                let req: GpuRpcRequest = serde_json::from_slice(&frame.payload).unwrap();
                let resp = match req {
                    GpuRpcRequest::EnumeratePhysicalDevices => GpuRpcResponse::Devices {
                        devices: vec![PhysicalDeviceInfo {
                            gpu_index: 0,
                            device_name: "NVIDIA RTX A5000".into(),
                            vendor_id: 0x10DE,
                            device_id: 0x2231,
                            api_version: VK_API_VERSION_1_3,
                            driver_version: 550,
                            device_type: VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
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
                    GpuRpcRequest::AllocateBuffer { size_bytes, .. } => {
                        if used_bytes + size_bytes > quota_bytes {
                            GpuRpcResponse::Error {
                                vk_result: VK_ERROR_OUT_OF_DEVICE_MEMORY,
                                message: "VRAM quota exceeded".into(),
                            }
                        } else {
                            used_bytes += size_bytes;
                            let id = next_buf_id;
                            next_buf_id += 1;
                            GpuRpcResponse::BufferAllocated {
                                buffer_id: id,
                                size_bytes,
                                exec_us: 40,
                            }
                        }
                    }
                    GpuRpcRequest::FreeBuffer { .. } => GpuRpcResponse::Ok { exec_us: 10 },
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
                    GpuRpcRequest::DestroyContext { .. } => GpuRpcResponse::Ok { exec_us: 15 },
                    _ => GpuRpcResponse::Ok { exec_us: 1 },
                };
                Frame::json(MsgType::GpuRpcResponse, frame.seq, &resp)
                    .unwrap()
                    .write_to(&mut stream)
                    .unwrap();
            }
        });

        configure_rpc_endpoint(&addr.to_string(), Some("test-ticket"), Some("vm-test-1"));

        unsafe {
            // 1. Instance creation via vk_icdGetInstanceProcAddr
            let p_create = CString::new("vkCreateInstance").unwrap();
            let create_fn = vk_icdGetInstanceProcAddr(ptr::null_mut(), p_create.as_ptr());
            assert!(!create_fn.is_null());

            let mut instance: VkInstance = ptr::null_mut();
            assert_eq!(
                vkCreateInstance(ptr::null(), ptr::null(), &mut instance),
                VK_SUCCESS
            );

            // 2. Enumerate physical devices
            let mut dev_count = 0u32;
            assert_eq!(
                vkEnumeratePhysicalDevices(instance, &mut dev_count, ptr::null_mut()),
                VK_SUCCESS
            );
            assert_eq!(dev_count, 1);

            let mut phys: VkPhysicalDevice = ptr::null_mut();
            assert_eq!(
                vkEnumeratePhysicalDevices(instance, &mut dev_count, &mut phys),
                VK_SUCCESS
            );
            assert!(!phys.is_null());
            assert_eq!(*(phys as *const usize), ICD_LOADER_MAGIC);

            // 3. Query properties, features, queue families, memory properties
            let mut props = VkPhysicalDeviceProperties::default();
            vkGetPhysicalDeviceProperties(phys, &mut props);
            assert_eq!(props.vendor_id, 0x10DE);
            assert_eq!(props.device_id, 0x2231);
            let dev_name = CStr::from_ptr(props.device_name.as_ptr()).to_str().unwrap();
            assert_eq!(dev_name, "NVIDIA RTX A5000");

            let mut features = VkPhysicalDeviceFeatures::default();
            vkGetPhysicalDeviceFeatures(phys, &mut features);
            assert_eq!(features.sampler_anisotropy, VK_TRUE);

            let mut q_count = 0u32;
            vkGetPhysicalDeviceQueueFamilyProperties(phys, &mut q_count, ptr::null_mut());
            assert_eq!(q_count, 1);
            let mut q_props = VkQueueFamilyProperties::default();
            vkGetPhysicalDeviceQueueFamilyProperties(phys, &mut q_count, &mut q_props);
            assert_ne!(q_props.queue_flags & VK_QUEUE_COMPUTE_BIT, 0);

            let mut mem_props = VkPhysicalDeviceMemoryProperties::default();
            vkGetPhysicalDeviceMemoryProperties(phys, &mut mem_props);
            assert_eq!(mem_props.memory_heap_count, 2);
            assert_eq!(mem_props.memory_heaps[0].size, 4096 * 1024 * 1024);

            // 4. Create logical device & get queue
            let mut device: VkDevice = ptr::null_mut();
            assert_eq!(
                vkCreateDevice(phys, ptr::null(), ptr::null(), &mut device),
                VK_SUCCESS
            );
            assert_eq!(*(device as *const usize), ICD_LOADER_MAGIC);

            let mut queue: VkQueue = ptr::null_mut();
            vkGetDeviceQueue(device, 0, 0, &mut queue);
            assert_eq!(*(queue as *const usize), ICD_LOADER_MAGIC);
            assert_eq!(vkDeviceWaitIdle(device), VK_SUCCESS);

            // 5. Buffer + VRAM allocation respecting quota
            let buf_info = VkBufferCreateInfo {
                s_type: 12,
                p_next: ptr::null(),
                flags: 0,
                size: 1024 * 1024,
                usage: 0x80,
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: ptr::null(),
            };
            let mut buffer: VkBuffer = 0;
            assert_eq!(
                vkCreateBuffer(device, &buf_info, ptr::null(), &mut buffer),
                VK_SUCCESS
            );
            assert!(buffer >= 100);

            let alloc_info = VkMemoryAllocateInfo {
                s_type: 5,
                p_next: ptr::null(),
                allocation_size: 2 * 1024 * 1024,
                memory_type_index: 0,
            };
            let mut mem: VkDeviceMemory = 0;
            assert_eq!(
                vkAllocateMemory(device, &alloc_info, ptr::null(), &mut mem),
                VK_SUCCESS
            );

            // Quota exceeded (1 MiB + 2 MiB + 2 MiB > 4 MiB)
            let mut mem_oom: VkDeviceMemory = 0;
            assert_eq!(
                vkAllocateMemory(device, &alloc_info, ptr::null(), &mut mem_oom),
                VK_ERROR_OUT_OF_DEVICE_MEMORY
            );

            vkFreeMemory(device, mem, ptr::null());
            vkDestroyBuffer(device, buffer, ptr::null());

            // 6. C ABI compute verify entrypoint
            let mut checksum = 0.0f64;
            let mut exec_us = 0u32;
            assert_eq!(
                infinigpu_icd_run_compute_verify(0, 10, 2.0, &mut checksum, &mut exec_us),
                VK_SUCCESS
            );
            assert!((checksum - 90.0).abs() < 1e-6);
            assert_eq!(exec_us, 350);

            // 7. Cleanup
            vkDestroyDevice(device, ptr::null());
            vkDestroyInstance(instance, ptr::null());
        }

        // Drop client connection so mock server exits cleanly.
        reset_rpc_endpoint();
        server.join().unwrap();
    }
}
