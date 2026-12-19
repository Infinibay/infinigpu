//! Window System Integration (WSI) implementation for `infinigpu-vk-icd`.
//!
//! Exposes `VK_KHR_surface`, `VK_KHR_swapchain`, `VK_EXT_headless_surface`, plus
//! platform surface extensions (`VK_KHR_wayland_surface` and `VK_KHR_xcb_surface`
//! on Linux, `VK_KHR_win32_surface` on Windows) with **zero extra crate dependencies**:
//! - Linux Wayland: dynamic `dlopen("libwayland-client.so.0")` + `memfd_create` `wl_shm`
//! - Linux XCB: dynamic `dlopen("libxcb.so.1")` + `xcb_put_image` (strip-chunked)
//! - Windows: `user32.dll` / `gdi32.dll` `StretchDIBits` (top-down 32bpp DIB)
//! - Headless or `INFINIGPU_ICD_DIRECT_STREAM=1`: `PresentMode::DirectStream`
//!
//! Every readback present copies pixels row-by-row from the host's explicit
//! tight-stride buffer (`width * 4` bytes) into the destination surface, avoiding
//! NVIDIA EGL's `EGL_DMA_BUF_PLANE0_PITCH_EXT` stride skew at arbitrary window
//! sizes (including `500x500`).

use ash::vk::{self, Handle};
use infinigpu_proto::vk_rpc::{PresentMode, VkRpcReq, VkRpcResp};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::slice;
use std::sync::{Mutex, OnceLock};

use crate::rpc::RpcClient;
use crate::{
    device_context_id, ffi_guard, physical_device_queue_family_count, queue_context_id,
    vk_result_from_err,
};

// ---------------------------------------------------------------------------
// Advertised WSI extensions
// ---------------------------------------------------------------------------

pub(crate) const INSTANCE_EXTENSIONS: &[(&str, u32)] = &[
    ("VK_KHR_surface", 25),
    ("VK_EXT_headless_surface", 1),
    #[cfg(target_os = "linux")]
    ("VK_KHR_wayland_surface", 6),
    #[cfg(target_os = "linux")]
    ("VK_KHR_xcb_surface", 6),
    #[cfg(windows)]
    ("VK_KHR_win32_surface", 6),
];

pub(crate) const DEVICE_EXTENSIONS: &[(&str, u32)] = &[("VK_KHR_swapchain", 70)];

const SUPPORTED_FORMATS: &[vk::SurfaceFormatKHR] = &[
    vk::SurfaceFormatKHR {
        format: vk::Format::B8G8R8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    },
    vk::SurfaceFormatKHR {
        format: vk::Format::B8G8R8A8_UNORM,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    },
];

const SUPPORTED_PRESENT_MODES: &[vk::PresentModeKHR] = &[
    vk::PresentModeKHR::FIFO,
    vk::PresentModeKHR::IMMEDIATE,
    vk::PresentModeKHR::MAILBOX,
];

// ---------------------------------------------------------------------------
// Proc-address lookup
// ---------------------------------------------------------------------------

pub(crate) fn get_instance_proc_addr(name: &str) -> *mut c_void {
    match name {
        "vkDestroySurfaceKHR" => vk_destroy_surface_khr as *mut c_void,
        "vkGetPhysicalDeviceSurfaceSupportKHR" => {
            vk_get_physical_device_surface_support_khr as *mut c_void
        }
        "vkGetPhysicalDeviceSurfaceCapabilitiesKHR" => {
            vk_get_physical_device_surface_capabilities_khr as *mut c_void
        }
        "vkGetPhysicalDeviceSurfaceFormatsKHR" => {
            vk_get_physical_device_surface_formats_khr as *mut c_void
        }
        "vkGetPhysicalDeviceSurfacePresentModesKHR" => {
            vk_get_physical_device_surface_present_modes_khr as *mut c_void
        }
        "vkCreateHeadlessSurfaceEXT" => vk_create_headless_surface_ext as *mut c_void,
        #[cfg(target_os = "linux")]
        "vkCreateWaylandSurfaceKHR" => vk_create_wayland_surface_khr as *mut c_void,
        #[cfg(target_os = "linux")]
        "vkGetPhysicalDeviceWaylandPresentationSupportKHR" => {
            vk_get_physical_device_wayland_presentation_support_khr as *mut c_void
        }
        #[cfg(target_os = "linux")]
        "vkCreateXcbSurfaceKHR" => vk_create_xcb_surface_khr as *mut c_void,
        #[cfg(target_os = "linux")]
        "vkGetPhysicalDeviceXcbPresentationSupportKHR" => {
            vk_get_physical_device_xcb_presentation_support_khr as *mut c_void
        }
        #[cfg(windows)]
        "vkCreateWin32SurfaceKHR" => vk_create_win32_surface_khr as *mut c_void,
        #[cfg(windows)]
        "vkGetPhysicalDeviceWin32PresentationSupportKHR" => {
            vk_get_physical_device_win32_presentation_support_khr as *mut c_void
        }
        _ => ptr::null_mut(),
    }
}

pub(crate) fn get_device_proc_addr(name: &str) -> *mut c_void {
    match name {
        "vkCreateSwapchainKHR" => vk_create_swapchain_khr as *mut c_void,
        "vkDestroySwapchainKHR" => vk_destroy_swapchain_khr as *mut c_void,
        "vkGetSwapchainImagesKHR" => vk_get_swapchain_images_khr as *mut c_void,
        "vkAcquireNextImageKHR" => vk_acquire_next_image_khr as *mut c_void,
        "vkAcquireNextImage2KHR" => vk_acquire_next_image2_khr as *mut c_void,
        "vkQueuePresentKHR" => vk_queue_present_khr as *mut c_void,
        _ => ptr::null_mut(),
    }
}

// ---------------------------------------------------------------------------
// Khronos ICD loader VkIcdSurface* ABI (vulkan/vk_icd.h)
// ---------------------------------------------------------------------------

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const VK_ICD_WSI_PLATFORM_WAYLAND: u32 = 1;
#[cfg_attr(not(windows), allow(dead_code))]
const VK_ICD_WSI_PLATFORM_WIN32: u32 = 2;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const VK_ICD_WSI_PLATFORM_XCB: u32 = 3;
const VK_ICD_WSI_PLATFORM_HEADLESS: u32 = 9;

#[repr(C)]
#[derive(Clone, Copy)]
struct VkIcdSurfaceBase {
    platform: u32,
}

#[repr(C)]
struct VkIcdSurfaceHeadless {
    base: VkIcdSurfaceBase,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct VkIcdSurfaceWayland {
    base: VkIcdSurfaceBase,
    display: *mut vk::wl_display,
    surface: *mut vk::wl_surface,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct VkIcdSurfaceXcb {
    base: VkIcdSurfaceBase,
    connection: *mut vk::xcb_connection_t,
    window: vk::xcb_window_t,
}

#[cfg(windows)]
#[repr(C)]
struct VkIcdSurfaceWin32 {
    base: VkIcdSurfaceBase,
    #[allow(dead_code)]
    hinstance: vk::HINSTANCE,
    hwnd: vk::HWND,
}

/// Tracks surfaces allocated by this ICD so `vkDestroySurfaceKHR` never frees
/// a surface owned by the loader or double-frees an already destroyed handle.
fn owned_surfaces() -> &'static Mutex<HashMap<u64, u32>> {
    static SURFACES: OnceLock<Mutex<HashMap<u64, u32>>> = OnceLock::new();
    SURFACES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn register_surface<T>(boxed: Box<T>, platform: u32) -> vk::SurfaceKHR {
    let raw = Box::into_raw(boxed) as usize as u64;
    if let Ok(mut map) = owned_surfaces().lock() {
        map.insert(raw, platform);
    }
    vk::SurfaceKHR::from_raw(raw)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SurfaceTarget {
    Headless,
    #[cfg(target_os = "linux")]
    Wayland {
        display: usize,
        surface: usize,
    },
    #[cfg(target_os = "linux")]
    Xcb {
        connection: usize,
        window: u32,
    },
    #[cfg(windows)]
    Win32 {
        hwnd: isize,
    },
}

/// Reads the Khronos `VkIcdSurface*` header from either an ICD-allocated or
/// loader-allocated `VkSurfaceKHR`.
unsafe fn inspect_surface(surface: vk::SurfaceKHR) -> Option<SurfaceTarget> {
    let raw = surface.as_raw() as usize;
    if raw == 0 {
        return None;
    }
    let base = unsafe { *(raw as *const VkIcdSurfaceBase) };
    match base.platform {
        VK_ICD_WSI_PLATFORM_HEADLESS => Some(SurfaceTarget::Headless),
        #[cfg(target_os = "linux")]
        VK_ICD_WSI_PLATFORM_WAYLAND => {
            let s = unsafe { &*(raw as *const VkIcdSurfaceWayland) };
            if s.display.is_null() || s.surface.is_null() {
                None
            } else {
                Some(SurfaceTarget::Wayland {
                    display: s.display as usize,
                    surface: s.surface as usize,
                })
            }
        }
        #[cfg(target_os = "linux")]
        VK_ICD_WSI_PLATFORM_XCB => {
            let s = unsafe { &*(raw as *const VkIcdSurfaceXcb) };
            if s.connection.is_null() || s.window == 0 {
                None
            } else {
                Some(SurfaceTarget::Xcb {
                    connection: s.connection as usize,
                    window: s.window,
                })
            }
        }
        #[cfg(windows)]
        VK_ICD_WSI_PLATFORM_WIN32 => {
            let s = unsafe { &*(raw as *const VkIcdSurfaceWin32) };
            if s.hwnd == 0 {
                None
            } else {
                Some(SurfaceTarget::Win32 { hwnd: s.hwnd })
            }
        }
        _ => None,
    }
}

fn direct_stream_env_enabled() -> bool {
    std::env::var("INFINIGPU_ICD_DIRECT_STREAM")
        .map(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")
        })
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// Surface creation & destruction
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_create_headless_surface_ext(
    _instance: vk::Instance,
    p_create_info: *const vk::HeadlessSurfaceCreateInfoEXT<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_surface: *mut vk::SurfaceKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_create_info.is_null() || p_surface.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let surface = Box::new(VkIcdSurfaceHeadless {
            base: VkIcdSurfaceBase {
                platform: VK_ICD_WSI_PLATFORM_HEADLESS,
            },
        });
        unsafe {
            *p_surface = register_surface(surface, VK_ICD_WSI_PLATFORM_HEADLESS);
        }
        vk::Result::SUCCESS
    })
}

#[cfg(target_os = "linux")]
unsafe extern "system" fn vk_create_wayland_surface_khr(
    _instance: vk::Instance,
    p_create_info: *const vk::WaylandSurfaceCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_surface: *mut vk::SurfaceKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_create_info.is_null() || p_surface.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let ci = unsafe { &*p_create_info };
        if ci.display.is_null() || ci.surface.is_null() {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        let surface = Box::new(VkIcdSurfaceWayland {
            base: VkIcdSurfaceBase {
                platform: VK_ICD_WSI_PLATFORM_WAYLAND,
            },
            display: ci.display,
            surface: ci.surface,
        });
        unsafe {
            *p_surface = register_surface(surface, VK_ICD_WSI_PLATFORM_WAYLAND);
        }
        vk::Result::SUCCESS
    })
}

#[cfg(target_os = "linux")]
unsafe extern "system" fn vk_create_xcb_surface_khr(
    _instance: vk::Instance,
    p_create_info: *const vk::XcbSurfaceCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_surface: *mut vk::SurfaceKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_create_info.is_null() || p_surface.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let ci = unsafe { &*p_create_info };
        if ci.connection.is_null() || ci.window == 0 {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        let surface = Box::new(VkIcdSurfaceXcb {
            base: VkIcdSurfaceBase {
                platform: VK_ICD_WSI_PLATFORM_XCB,
            },
            connection: ci.connection,
            window: ci.window,
        });
        unsafe {
            *p_surface = register_surface(surface, VK_ICD_WSI_PLATFORM_XCB);
        }
        vk::Result::SUCCESS
    })
}

#[cfg(windows)]
unsafe extern "system" fn vk_create_win32_surface_khr(
    _instance: vk::Instance,
    p_create_info: *const vk::Win32SurfaceCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_surface: *mut vk::SurfaceKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_create_info.is_null() || p_surface.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let ci = unsafe { &*p_create_info };
        if ci.hwnd == 0 {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        let surface = Box::new(VkIcdSurfaceWin32 {
            base: VkIcdSurfaceBase {
                platform: VK_ICD_WSI_PLATFORM_WIN32,
            },
            hinstance: ci.hinstance,
            hwnd: ci.hwnd,
        });
        unsafe {
            *p_surface = register_surface(surface, VK_ICD_WSI_PLATFORM_WIN32);
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn vk_destroy_surface_khr(
    _instance: vk::Instance,
    surface: vk::SurfaceKHR,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let raw = surface.as_raw();
        if raw == 0 {
            return;
        }
        let platform = owned_surfaces()
            .lock()
            .ok()
            .and_then(|mut map| map.remove(&raw));
        let Some(platform) = platform else {
            return;
        };
        let ptr = raw as usize;
        unsafe {
            match platform {
                VK_ICD_WSI_PLATFORM_HEADLESS => {
                    drop(Box::from_raw(ptr as *mut VkIcdSurfaceHeadless));
                }
                #[cfg(target_os = "linux")]
                VK_ICD_WSI_PLATFORM_WAYLAND => {
                    drop(Box::from_raw(ptr as *mut VkIcdSurfaceWayland));
                }
                #[cfg(target_os = "linux")]
                VK_ICD_WSI_PLATFORM_XCB => {
                    drop(Box::from_raw(ptr as *mut VkIcdSurfaceXcb));
                }
                #[cfg(windows)]
                VK_ICD_WSI_PLATFORM_WIN32 => {
                    drop(Box::from_raw(ptr as *mut VkIcdSurfaceWin32));
                }
                _ => {}
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Surface capability & presentation support queries
// ---------------------------------------------------------------------------

unsafe extern "system" fn vk_get_physical_device_surface_support_khr(
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
    surface: vk::SurfaceKHR,
    p_supported: *mut vk::Bool32,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_supported.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let qf_count = unsafe { physical_device_queue_family_count(physical_device) };
        let valid_surface = unsafe { inspect_surface(surface).is_some() };
        let supported = valid_surface && queue_family_index < qf_count;
        unsafe {
            *p_supported = if supported { vk::TRUE } else { vk::FALSE };
        }
        if valid_surface {
            vk::Result::SUCCESS
        } else {
            vk::Result::ERROR_SURFACE_LOST_KHR
        }
    })
}

#[cfg(target_os = "linux")]
unsafe extern "system" fn vk_get_physical_device_wayland_presentation_support_khr(
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
    display: *mut vk::wl_display,
) -> vk::Bool32 {
    ffi_guard(vk::FALSE, || {
        if display.is_null() {
            return vk::FALSE;
        }
        let qf_count = unsafe { physical_device_queue_family_count(physical_device) };
        if queue_family_index < qf_count {
            vk::TRUE
        } else {
            vk::FALSE
        }
    })
}

#[cfg(target_os = "linux")]
unsafe extern "system" fn vk_get_physical_device_xcb_presentation_support_khr(
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
    connection: *mut vk::xcb_connection_t,
    _visual_id: vk::xcb_visualid_t,
) -> vk::Bool32 {
    ffi_guard(vk::FALSE, || {
        if connection.is_null() {
            return vk::FALSE;
        }
        let qf_count = unsafe { physical_device_queue_family_count(physical_device) };
        if queue_family_index < qf_count {
            vk::TRUE
        } else {
            vk::FALSE
        }
    })
}

#[cfg(windows)]
unsafe extern "system" fn vk_get_physical_device_win32_presentation_support_khr(
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
) -> vk::Bool32 {
    ffi_guard(vk::FALSE, || {
        let qf_count = unsafe { physical_device_queue_family_count(physical_device) };
        if queue_family_index < qf_count {
            vk::TRUE
        } else {
            vk::FALSE
        }
    })
}

unsafe extern "system" fn vk_get_physical_device_surface_capabilities_khr(
    _physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    p_surface_capabilities: *mut vk::SurfaceCapabilitiesKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_surface_capabilities.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Some(target) = (unsafe { inspect_surface(surface) }) else {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        };

        let current_extent = match target {
            SurfaceTarget::Headless => vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            },
            #[cfg(target_os = "linux")]
            SurfaceTarget::Wayland { .. } => vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            },
            #[cfg(target_os = "linux")]
            SurfaceTarget::Xcb { connection, window } => {
                linux_xcb::query_window_extent(connection, window).unwrap_or(vk::Extent2D {
                    width: u32::MAX,
                    height: u32::MAX,
                })
            }
            #[cfg(windows)]
            SurfaceTarget::Win32 { hwnd } => {
                win32::query_window_extent(hwnd).unwrap_or(vk::Extent2D {
                    width: u32::MAX,
                    height: u32::MAX,
                })
            }
        };

        unsafe {
            *p_surface_capabilities = vk::SurfaceCapabilitiesKHR {
                min_image_count: 2,
                max_image_count: 8,
                current_extent,
                min_image_extent: vk::Extent2D {
                    width: 1,
                    height: 1,
                },
                max_image_extent: vk::Extent2D {
                    width: 16384,
                    height: 16384,
                },
                max_image_array_layers: 1,
                supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY,
                current_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
                supported_composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
                supported_usage_flags: vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED,
            };
        }
        vk::Result::SUCCESS
    })
}

unsafe fn enumerate_slice<T: Copy>(items: &[T], p_count: *mut u32, p_out: *mut T) -> vk::Result {
    if p_count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if p_out.is_null() {
        unsafe {
            *p_count = items.len() as u32;
        }
        return vk::Result::SUCCESS;
    }
    let cap = unsafe { *p_count } as usize;
    let to_copy = cap.min(items.len());
    unsafe {
        ptr::copy_nonoverlapping(items.as_ptr(), p_out, to_copy);
        *p_count = to_copy as u32;
    }
    if to_copy < items.len() {
        vk::Result::INCOMPLETE
    } else {
        vk::Result::SUCCESS
    }
}

unsafe extern "system" fn vk_get_physical_device_surface_formats_khr(
    _physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    p_surface_format_count: *mut u32,
    p_surface_formats: *mut vk::SurfaceFormatKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if unsafe { inspect_surface(surface).is_none() } {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        unsafe { enumerate_slice(SUPPORTED_FORMATS, p_surface_format_count, p_surface_formats) }
    })
}

unsafe extern "system" fn vk_get_physical_device_surface_present_modes_khr(
    _physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    p_present_mode_count: *mut u32,
    p_present_modes: *mut vk::PresentModeKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if unsafe { inspect_surface(surface).is_none() } {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        }
        unsafe {
            enumerate_slice(
                SUPPORTED_PRESENT_MODES,
                p_present_mode_count,
                p_present_modes,
            )
        }
    })
}

// ---------------------------------------------------------------------------
// Swapchain lifecycle & presentation
// ---------------------------------------------------------------------------

struct IcdSwapchain {
    host_swapchain_id: u64,
    context_id: u64,
    image_ids: Vec<u64>,
    direct_stream: bool,
    presenter: Mutex<PlatformPresenter>,
}

enum PlatformPresenter {
    None,
    #[cfg(target_os = "linux")]
    Wayland(linux_wayland::WaylandPresenter),
    #[cfg(target_os = "linux")]
    Xcb(linux_xcb::XcbPresenter),
    #[cfg(windows)]
    Win32(win32::Win32Presenter),
}

impl PlatformPresenter {
    fn from_target(target: SurfaceTarget, direct_stream: bool) -> Self {
        if direct_stream {
            return Self::None;
        }
        match target {
            SurfaceTarget::Headless => Self::None,
            #[cfg(target_os = "linux")]
            SurfaceTarget::Wayland { display, surface } => {
                Self::Wayland(linux_wayland::WaylandPresenter::new(display, surface))
            }
            #[cfg(target_os = "linux")]
            SurfaceTarget::Xcb { connection, window } => {
                Self::Xcb(linux_xcb::XcbPresenter::new(connection, window))
            }
            #[cfg(windows)]
            SurfaceTarget::Win32 { hwnd } => Self::Win32(win32::Win32Presenter::new(hwnd)),
        }
    }

    fn present(
        &mut self,
        width: u32,
        height: u32,
        src_stride: u32,
        format: i32,
        pixels: &[u8],
    ) -> vk::Result {
        if width == 0 || height == 0 {
            return vk::Result::SUCCESS;
        }
        match self {
            Self::None => vk::Result::SUCCESS,
            #[cfg(target_os = "linux")]
            Self::Wayland(p) => p.present(width, height, src_stride, format, pixels),
            #[cfg(target_os = "linux")]
            Self::Xcb(p) => p.present(width, height, src_stride, format, pixels),
            #[cfg(windows)]
            Self::Win32(p) => p.present(width, height, src_stride, format, pixels),
        }
    }
}

unsafe fn swapchain_ref<'a>(swapchain: vk::SwapchainKHR) -> Option<&'a IcdSwapchain> {
    let raw = swapchain.as_raw() as usize;
    if raw == 0 {
        None
    } else {
        Some(unsafe { &*(raw as *const IcdSwapchain) })
    }
}

fn is_rgba_format(format: i32) -> bool {
    format == vk::Format::R8G8B8A8_UNORM.as_raw()
        || format == vk::Format::R8G8B8A8_SRGB.as_raw()
        || format == vk::Format::R8G8B8A8_SNORM.as_raw()
        || format == vk::Format::R8G8B8A8_UINT.as_raw()
}

/// Copies a `width x height` 32bpp image row-by-row from `src` (with `src_stride`)
/// into `dst` (with `dst_stride`, typically exact tight `width * 4`), converting
/// `R8G8B8A8` to `B8G8R8A8` when `swizzle_rb` is true.
fn copy_rows_to_bgra(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    swizzle_rb: bool,
) -> bool {
    let Some(row_bytes) = width.checked_mul(4) else {
        return false;
    };
    if row_bytes == 0 || height == 0 {
        return true;
    }
    if src_stride < row_bytes || dst_stride < row_bytes {
        return false;
    }
    let Some(src_needed) = (height - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    let Some(dst_needed) = (height - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    if src.len() < src_needed || dst.len() < dst_needed {
        return false;
    }

    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
        if swizzle_rb {
            for x in (0..row_bytes).step_by(4) {
                d_row[x] = s_row[x + 2];
                d_row[x + 1] = s_row[x + 1];
                d_row[x + 2] = s_row[x];
                d_row[x + 3] = s_row[x + 3];
            }
        } else {
            d_row.copy_from_slice(s_row);
        }
    }
    true
}

unsafe extern "system" fn vk_create_swapchain_khr(
    device: vk::Device,
    p_create_info: *const vk::SwapchainCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_swapchain: *mut vk::SwapchainKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let Some(context_id) = (unsafe { device_context_id(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_swapchain.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let ci = unsafe { &*p_create_info };
        let Some(target) = (unsafe { inspect_surface(ci.surface) }) else {
            return vk::Result::ERROR_SURFACE_LOST_KHR;
        };
        let width = ci.image_extent.width;
        let height = ci.image_extent.height;
        if width == 0 || height == 0 || width == u32::MAX || height == u32::MAX {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let image_count = ci.min_image_count.clamp(2, 8);
        let req = VkRpcReq::CreateSwapchain {
            context_id,
            width,
            height,
            format: ci.image_format.as_raw(),
            image_count,
            present_mode: ci.present_mode.as_raw(),
        };
        let resp = match RpcClient::global().call_vk_bin(&req) {
            Ok(r) => r,
            Err(e) => return vk_result_from_err(&e, vk::Result::ERROR_INITIALIZATION_FAILED),
        };
        match resp {
            VkRpcResp::SwapchainCreated {
                swapchain_id,
                image_ids,
            } => {
                let direct_stream =
                    matches!(target, SurfaceTarget::Headless) || direct_stream_env_enabled();
                let sc = Box::new(IcdSwapchain {
                    host_swapchain_id: swapchain_id,
                    context_id,
                    image_ids,
                    direct_stream,
                    presenter: Mutex::new(PlatformPresenter::from_target(target, direct_stream)),
                });
                unsafe {
                    *p_swapchain = vk::SwapchainKHR::from_raw(Box::into_raw(sc) as usize as u64);
                }
                vk::Result::SUCCESS
            }
            VkRpcResp::Error { vk_result, .. } => vk::Result::from_raw(vk_result),
            _ => vk::Result::ERROR_INITIALIZATION_FAILED,
        }
    })
}

unsafe extern "system" fn vk_destroy_swapchain_khr(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let raw = swapchain.as_raw() as usize;
        if raw == 0 {
            return;
        }
        let sc = unsafe { Box::from_raw(raw as *mut IcdSwapchain) };
        let context_id = unsafe { device_context_id(device) }.unwrap_or(sc.context_id);
        let _ = RpcClient::global().call_vk_bin(&VkRpcReq::DestroySwapchain {
            context_id,
            swapchain_id: sc.host_swapchain_id,
        });
        drop(sc);
    });
}

unsafe extern "system" fn vk_get_swapchain_images_khr(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    p_swapchain_image_count: *mut u32,
    p_swapchain_images: *mut vk::Image,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if unsafe { device_context_id(device).is_none() } {
            return vk::Result::ERROR_DEVICE_LOST;
        }
        let Some(sc) = (unsafe { swapchain_ref(swapchain) }) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let handles: Vec<vk::Image> = sc
            .image_ids
            .iter()
            .copied()
            .map(vk::Image::from_raw)
            .collect();
        unsafe { enumerate_slice(&handles, p_swapchain_image_count, p_swapchain_images) }
    })
}

fn acquire_next_image_impl(
    context_id: u64,
    swapchain: vk::SwapchainKHR,
    timeout: u64,
    semaphore: vk::Semaphore,
    fence: vk::Fence,
    p_image_index: *mut u32,
) -> vk::Result {
    if p_image_index.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let Some(sc) = (unsafe { swapchain_ref(swapchain) }) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let req = VkRpcReq::AcquireNextImage {
        context_id,
        swapchain_id: sc.host_swapchain_id,
        timeout_ns: timeout,
        semaphore_id: semaphore.as_raw(),
        fence_id: fence.as_raw(),
    };
    let resp = match RpcClient::global().call_vk_bin(&req) {
        Ok(r) => r,
        Err(e) => return vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
    };
    match resp {
        VkRpcResp::ImageAcquired {
            image_index,
            result,
        } => {
            unsafe {
                *p_image_index = image_index;
            }
            vk::Result::from_raw(result)
        }
        VkRpcResp::Error { vk_result, .. } => vk::Result::from_raw(vk_result),
        _ => vk::Result::ERROR_DEVICE_LOST,
    }
}

unsafe extern "system" fn vk_acquire_next_image_khr(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    timeout: u64,
    semaphore: vk::Semaphore,
    fence: vk::Fence,
    p_image_index: *mut u32,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(context_id) = (unsafe { device_context_id(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        acquire_next_image_impl(
            context_id,
            swapchain,
            timeout,
            semaphore,
            fence,
            p_image_index,
        )
    })
}

unsafe extern "system" fn vk_acquire_next_image2_khr(
    device: vk::Device,
    p_acquire_info: *const vk::AcquireNextImageInfoKHR<'_>,
    p_image_index: *mut u32,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(context_id) = (unsafe { device_context_id(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_acquire_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = unsafe { &*p_acquire_info };
        acquire_next_image_impl(
            context_id,
            info.swapchain,
            info.timeout,
            info.semaphore,
            info.fence,
            p_image_index,
        )
    })
}

unsafe extern "system" fn vk_queue_present_khr(
    queue: vk::Queue,
    p_present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        let Some(context_id) = (unsafe { queue_context_id(queue) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_present_info.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let info = unsafe { &*p_present_info };
        if info.swapchain_count == 0 {
            return vk::Result::SUCCESS;
        }
        if info.p_swapchains.is_null() || info.p_image_indices.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }

        let count = info.swapchain_count as usize;
        let swapchains = unsafe { slice::from_raw_parts(info.p_swapchains, count) };
        let image_indices = unsafe { slice::from_raw_parts(info.p_image_indices, count) };
        let mut wait_semaphores: Vec<u64> = if info.wait_semaphore_count > 0
            && !info.p_wait_semaphores.is_null()
        {
            unsafe {
                slice::from_raw_parts(info.p_wait_semaphores, info.wait_semaphore_count as usize)
            }
            .iter()
            .map(|s| s.as_raw())
            .collect()
        } else {
            Vec::new()
        };

        let mut overall = vk::Result::SUCCESS;

        for i in 0..count {
            let sems = if i == 0 {
                std::mem::take(&mut wait_semaphores)
            } else {
                Vec::new()
            };
            let res = match unsafe { swapchain_ref(swapchains[i]) } {
                None => vk::Result::ERROR_INITIALIZATION_FAILED,
                Some(sc) => {
                    let mode = if sc.direct_stream {
                        PresentMode::DirectStream
                    } else {
                        PresentMode::ReadbackLinear
                    };
                    let req = VkRpcReq::PresentSwapchain {
                        context_id,
                        swapchain_id: sc.host_swapchain_id,
                        image_index: image_indices[i],
                        wait_semaphores: sems,
                        mode,
                    };
                    match RpcClient::global().call_vk_bin(&req) {
                        Ok(VkRpcResp::PresentedDirect { .. }) | Ok(VkRpcResp::Ok) => {
                            vk::Result::SUCCESS
                        }
                        Ok(VkRpcResp::PresentedReadback {
                            width,
                            height,
                            stride,
                            format,
                            pixels,
                        }) => match sc.presenter.lock() {
                            Ok(mut presenter) => {
                                presenter.present(width, height, stride, format, &pixels)
                            }
                            Err(_) => vk::Result::ERROR_SURFACE_LOST_KHR,
                        },
                        Ok(VkRpcResp::VkResult { result }) => vk::Result::from_raw(result),
                        Ok(VkRpcResp::Error { vk_result, .. }) => vk::Result::from_raw(vk_result),
                        Ok(_) => vk::Result::ERROR_DEVICE_LOST,
                        Err(e) => vk_result_from_err(&e, vk::Result::ERROR_DEVICE_LOST),
                    }
                }
            };

            if !info.p_results.is_null() {
                unsafe {
                    *info.p_results.add(i) = res;
                }
            }
            if overall == vk::Result::SUCCESS && res != vk::Result::SUCCESS {
                overall = res;
            } else if overall == vk::Result::SUBOPTIMAL_KHR && res.as_raw() < 0 {
                overall = res;
            }
        }

        overall
    })
}

// ---------------------------------------------------------------------------
// Linux dynamic loader helper (zero extra crate dependencies)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod linux_dl {
    use std::ffi::{c_char, c_int, c_void};

    pub const RTLD_LAZY: c_int = 0x00001;
    pub const RTLD_LOCAL: c_int = 0x00000;

    unsafe extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        #[allow(dead_code)]
        pub fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub unsafe fn sym<T: Copy>(handle: *mut c_void, name: &[u8]) -> Option<T> {
        let p = unsafe { dlsym(handle, name.as_ptr() as *const c_char) };
        if p.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
        }
    }
}

// ---------------------------------------------------------------------------
// Linux Wayland `wl_shm` presenter (double-buffered, dynamic libwayland-client)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod linux_wayland {
    use super::linux_dl;
    use super::{copy_rows_to_bgra, is_rgba_format};
    use ash::vk;
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
    use std::ptr;
    use std::slice;
    use std::sync::OnceLock;

    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_SHARED: c_int = 1;
    const MFD_CLOEXEC: c_uint = 0x0001;

    const WL_DISPLAY_GET_REGISTRY: u32 = 1;
    const WL_REGISTRY_BIND: u32 = 0;
    const WL_SHM_CREATE_POOL: u32 = 0;
    const WL_SHM_POOL_CREATE_BUFFER: u32 = 0;
    const WL_SHM_POOL_DESTROY: u32 = 1;
    const WL_BUFFER_DESTROY: u32 = 0;
    const WL_SURFACE_ATTACH: u32 = 1;
    const WL_SURFACE_DAMAGE: u32 = 2;
    const WL_SURFACE_COMMIT: u32 = 6;
    const WL_SHM_FORMAT_XRGB8888: u32 = 1;

    unsafe extern "C" {
        fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
        fn ftruncate(fd: c_int, length: i64) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union WlArgument {
        i: i32,
        u: u32,
        s: *const c_char,
        o: *mut c_void,
        n: u32,
        h: i32,
    }

    #[repr(C)]
    struct WlRegistryListener {
        global: unsafe extern "C" fn(
            data: *mut c_void,
            registry: *mut c_void,
            name: u32,
            interface: *const c_char,
            version: u32,
        ),
        global_remove: unsafe extern "C" fn(data: *mut c_void, registry: *mut c_void, name: u32),
    }

    struct WaylandApi {
        _lib: usize,
        display_create_queue: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
        display_roundtrip_queue: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
        display_flush: unsafe extern "C" fn(*mut c_void) -> c_int,
        display_get_error: unsafe extern "C" fn(*mut c_void) -> c_int,
        event_queue_destroy: unsafe extern "C" fn(*mut c_void),
        proxy_create_wrapper: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
        proxy_wrapper_destroy: unsafe extern "C" fn(*mut c_void),
        proxy_set_queue: unsafe extern "C" fn(*mut c_void, *mut c_void),
        proxy_add_listener: unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void) -> c_int,
        proxy_marshal_array: unsafe extern "C" fn(*mut c_void, u32, *mut WlArgument),
        proxy_marshal_array_constructor:
            unsafe extern "C" fn(*mut c_void, u32, *mut WlArgument, *const c_void) -> *mut c_void,
        proxy_marshal_array_constructor_versioned: unsafe extern "C" fn(
            *mut c_void,
            u32,
            *mut WlArgument,
            *const c_void,
            u32,
        ) -> *mut c_void,
        proxy_destroy: unsafe extern "C" fn(*mut c_void),
        registry_interface: usize,
        shm_interface: usize,
        shm_pool_interface: usize,
        buffer_interface: usize,
    }

    // Raw function pointers and immutable `wl_interface` globals loaded from
    // `libwayland-client.so.0` are safe to share across threads.
    unsafe impl Send for WaylandApi {}
    unsafe impl Sync for WaylandApi {}

    fn api() -> Option<&'static WaylandApi> {
        static API: OnceLock<Option<WaylandApi>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            let lib = linux_dl::dlopen(
                b"libwayland-client.so.0\0".as_ptr() as *const c_char,
                linux_dl::RTLD_LAZY | linux_dl::RTLD_LOCAL,
            );
            if lib.is_null() {
                return None;
            }
            Some(WaylandApi {
                _lib: lib as usize,
                display_create_queue: linux_dl::sym(lib, b"wl_display_create_queue\0")?,
                display_roundtrip_queue: linux_dl::sym(lib, b"wl_display_roundtrip_queue\0")?,
                display_flush: linux_dl::sym(lib, b"wl_display_flush\0")?,
                display_get_error: linux_dl::sym(lib, b"wl_display_get_error\0")?,
                event_queue_destroy: linux_dl::sym(lib, b"wl_event_queue_destroy\0")?,
                proxy_create_wrapper: linux_dl::sym(lib, b"wl_proxy_create_wrapper\0")?,
                proxy_wrapper_destroy: linux_dl::sym(lib, b"wl_proxy_wrapper_destroy\0")?,
                proxy_set_queue: linux_dl::sym(lib, b"wl_proxy_set_queue\0")?,
                proxy_add_listener: linux_dl::sym(lib, b"wl_proxy_add_listener\0")?,
                proxy_marshal_array: linux_dl::sym(lib, b"wl_proxy_marshal_array\0")?,
                proxy_marshal_array_constructor: linux_dl::sym(
                    lib,
                    b"wl_proxy_marshal_array_constructor\0",
                )?,
                proxy_marshal_array_constructor_versioned: linux_dl::sym(
                    lib,
                    b"wl_proxy_marshal_array_constructor_versioned\0",
                )?,
                proxy_destroy: linux_dl::sym(lib, b"wl_proxy_destroy\0")?,
                registry_interface: linux_dl::dlsym(
                    lib,
                    b"wl_registry_interface\0".as_ptr() as *const c_char,
                ) as usize,
                shm_interface: linux_dl::dlsym(lib, b"wl_shm_interface\0".as_ptr() as *const c_char)
                    as usize,
                shm_pool_interface: linux_dl::dlsym(
                    lib,
                    b"wl_shm_pool_interface\0".as_ptr() as *const c_char,
                ) as usize,
                buffer_interface: linux_dl::dlsym(
                    lib,
                    b"wl_buffer_interface\0".as_ptr() as *const c_char,
                ) as usize,
            })
            .filter(|a| {
                a.registry_interface != 0
                    && a.shm_interface != 0
                    && a.shm_pool_interface != 0
                    && a.buffer_interface != 0
            })
        })
        .as_ref()
    }

    struct RegistryState {
        api: &'static WaylandApi,
        shm: *mut c_void,
    }

    unsafe extern "C" fn on_global(
        data: *mut c_void,
        registry: *mut c_void,
        name: u32,
        interface: *const c_char,
        version: u32,
    ) {
        if data.is_null() || interface.is_null() {
            return;
        }
        let state = unsafe { &mut *(data as *mut RegistryState) };
        if !state.shm.is_null() {
            return;
        }
        let Ok(iface_str) = unsafe { CStr::from_ptr(interface) }.to_str() else {
            return;
        };
        if iface_str == "wl_shm" {
            let bind_ver = version.min(1);
            let mut args = [
                WlArgument { u: name },
                WlArgument { s: interface },
                WlArgument { u: bind_ver },
                WlArgument { n: 0 },
            ];
            state.shm = unsafe {
                (state.api.proxy_marshal_array_constructor_versioned)(
                    registry,
                    WL_REGISTRY_BIND,
                    args.as_mut_ptr(),
                    state.api.shm_interface as *const c_void,
                    bind_ver,
                )
            };
        }
    }

    unsafe extern "C" fn on_global_remove(_data: *mut c_void, _registry: *mut c_void, _name: u32) {}

    static REGISTRY_LISTENER: WlRegistryListener = WlRegistryListener {
        global: on_global,
        global_remove: on_global_remove,
    };

    const SLOTS: usize = 2;

    struct ShmRing {
        width: u32,
        height: u32,
        stride: usize,
        slot_bytes: usize,
        total_bytes: usize,
        fd: c_int,
        mapping: *mut u8,
        pool: *mut c_void,
        buffers: [*mut c_void; SLOTS],
        next_slot: usize,
    }

    pub struct WaylandPresenter {
        display: usize,
        surface: usize,
        queue: usize,
        registry: usize,
        shm: usize,
        ring: Option<ShmRing>,
    }

    // Always accessed behind `IcdSwapchain::presenter: Mutex<PlatformPresenter>`.
    unsafe impl Send for WaylandPresenter {}

    impl WaylandPresenter {
        pub fn new(display: usize, surface: usize) -> Self {
            Self {
                display,
                surface,
                queue: 0,
                registry: 0,
                shm: 0,
                ring: None,
            }
        }

        fn ensure_shm(&mut self, wl: &'static WaylandApi) -> bool {
            if self.shm != 0 {
                return true;
            }
            let display = self.display as *mut c_void;
            if display.is_null() {
                return false;
            }
            unsafe {
                if (wl.display_get_error)(display) != 0 {
                    return false;
                }
                let queue = (wl.display_create_queue)(display);
                if queue.is_null() {
                    return false;
                }
                let wrapper = (wl.proxy_create_wrapper)(display);
                if wrapper.is_null() {
                    (wl.event_queue_destroy)(queue);
                    return false;
                }
                (wl.proxy_set_queue)(wrapper, queue);

                let mut reg_args = [WlArgument { n: 0 }];
                let registry = (wl.proxy_marshal_array_constructor)(
                    wrapper,
                    WL_DISPLAY_GET_REGISTRY,
                    reg_args.as_mut_ptr(),
                    wl.registry_interface as *const c_void,
                );
                (wl.proxy_wrapper_destroy)(wrapper);
                if registry.is_null() {
                    (wl.event_queue_destroy)(queue);
                    return false;
                }

                let mut state = RegistryState {
                    api: wl,
                    shm: ptr::null_mut(),
                };
                (wl.proxy_add_listener)(
                    registry,
                    &REGISTRY_LISTENER as *const _ as *const c_void,
                    &mut state as *mut _ as *mut c_void,
                );
                let rt = (wl.display_roundtrip_queue)(display, queue);
                if rt < 0 || state.shm.is_null() {
                    (wl.proxy_destroy)(registry);
                    (wl.event_queue_destroy)(queue);
                    return false;
                }
                self.queue = queue as usize;
                self.registry = registry as usize;
                self.shm = state.shm as usize;
                true
            }
        }

        fn destroy_ring(&mut self, wl: &'static WaylandApi) {
            if let Some(ring) = self.ring.take() {
                unsafe {
                    for buf in ring.buffers {
                        if !buf.is_null() {
                            (wl.proxy_marshal_array)(buf, WL_BUFFER_DESTROY, ptr::null_mut());
                            (wl.proxy_destroy)(buf);
                        }
                    }
                    if !ring.pool.is_null() {
                        (wl.proxy_marshal_array)(ring.pool, WL_SHM_POOL_DESTROY, ptr::null_mut());
                        (wl.proxy_destroy)(ring.pool);
                    }
                    if !ring.mapping.is_null() && ring.mapping != usize::MAX as *mut u8 {
                        munmap(ring.mapping as *mut c_void, ring.total_bytes);
                    }
                    if ring.fd >= 0 {
                        close(ring.fd);
                    }
                }
            }
        }

        fn ensure_ring(&mut self, wl: &'static WaylandApi, width: u32, height: u32) -> bool {
            if let Some(ref r) = self.ring {
                if r.width == width && r.height == height {
                    return true;
                }
            }
            self.destroy_ring(wl);

            let Some(stride) = (width as usize).checked_mul(4) else {
                return false;
            };
            let Some(slot_bytes) = stride.checked_mul(height as usize) else {
                return false;
            };
            let Some(total_bytes) = slot_bytes.checked_mul(SLOTS) else {
                return false;
            };
            if total_bytes == 0 || total_bytes > i32::MAX as usize {
                return false;
            }

            unsafe {
                let fd = memfd_create(b"infinigpu-vk-shm\0".as_ptr() as *const c_char, MFD_CLOEXEC);
                if fd < 0 {
                    return false;
                }
                if ftruncate(fd, total_bytes as i64) != 0 {
                    close(fd);
                    return false;
                }
                let mapped = mmap(
                    ptr::null_mut(),
                    total_bytes,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    fd,
                    0,
                );
                if mapped.is_null() || mapped == usize::MAX as *mut c_void {
                    close(fd);
                    return false;
                }

                let mut pool_args = [
                    WlArgument { n: 0 },
                    WlArgument { h: fd },
                    WlArgument {
                        i: total_bytes as i32,
                    },
                ];
                let pool = (wl.proxy_marshal_array_constructor)(
                    self.shm as *mut c_void,
                    WL_SHM_CREATE_POOL,
                    pool_args.as_mut_ptr(),
                    wl.shm_pool_interface as *const c_void,
                );
                if pool.is_null() {
                    munmap(mapped, total_bytes);
                    close(fd);
                    return false;
                }

                let mut buffers: [*mut c_void; SLOTS] = [ptr::null_mut(); SLOTS];
                for (idx, slot) in buffers.iter_mut().enumerate() {
                    let mut buf_args = [
                        WlArgument { n: 0 },
                        WlArgument {
                            i: (idx * slot_bytes) as i32,
                        },
                        WlArgument { i: width as i32 },
                        WlArgument { i: height as i32 },
                        WlArgument { i: stride as i32 },
                        WlArgument {
                            u: WL_SHM_FORMAT_XRGB8888,
                        },
                    ];
                    let buf = (wl.proxy_marshal_array_constructor)(
                        pool,
                        WL_SHM_POOL_CREATE_BUFFER,
                        buf_args.as_mut_ptr(),
                        wl.buffer_interface as *const c_void,
                    );
                    if buf.is_null() {
                        for prev in &buffers[..idx] {
                            if !prev.is_null() {
                                (wl.proxy_marshal_array)(*prev, WL_BUFFER_DESTROY, ptr::null_mut());
                                (wl.proxy_destroy)(*prev);
                            }
                        }
                        (wl.proxy_marshal_array)(pool, WL_SHM_POOL_DESTROY, ptr::null_mut());
                        (wl.proxy_destroy)(pool);
                        munmap(mapped, total_bytes);
                        close(fd);
                        return false;
                    }
                    *slot = buf;
                }

                self.ring = Some(ShmRing {
                    width,
                    height,
                    stride,
                    slot_bytes,
                    total_bytes,
                    fd,
                    mapping: mapped as *mut u8,
                    pool,
                    buffers,
                    next_slot: 0,
                });
                true
            }
        }

        pub fn present(
            &mut self,
            width: u32,
            height: u32,
            src_stride: u32,
            format: i32,
            pixels: &[u8],
        ) -> vk::Result {
            let Some(wl) = api() else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            if !self.ensure_shm(wl) || !self.ensure_ring(wl, width, height) {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            }
            let Some(ref mut ring) = self.ring else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };

            let slot = ring.next_slot;
            ring.next_slot = (slot + 1) % SLOTS;

            let dst = unsafe {
                slice::from_raw_parts_mut(ring.mapping.add(slot * ring.slot_bytes), ring.slot_bytes)
            };
            if !copy_rows_to_bgra(
                pixels,
                src_stride as usize,
                dst,
                ring.stride,
                width as usize,
                height as usize,
                is_rgba_format(format),
            ) {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            }

            let surface = self.surface as *mut c_void;
            let display = self.display as *mut c_void;
            let buffer = ring.buffers[slot];
            unsafe {
                let mut attach_args = [
                    WlArgument { o: buffer },
                    WlArgument { i: 0 },
                    WlArgument { i: 0 },
                ];
                (wl.proxy_marshal_array)(surface, WL_SURFACE_ATTACH, attach_args.as_mut_ptr());

                let mut dmg_args = [
                    WlArgument { i: 0 },
                    WlArgument { i: 0 },
                    WlArgument { i: width as i32 },
                    WlArgument { i: height as i32 },
                ];
                (wl.proxy_marshal_array)(surface, WL_SURFACE_DAMAGE, dmg_args.as_mut_ptr());

                (wl.proxy_marshal_array)(surface, WL_SURFACE_COMMIT, ptr::null_mut());
                if (wl.display_flush)(display) < 0 {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
            }
            vk::Result::SUCCESS
        }
    }

    impl Drop for WaylandPresenter {
        fn drop(&mut self) {
            if let Some(wl) = api() {
                self.destroy_ring(wl);
                unsafe {
                    if self.shm != 0 {
                        (wl.proxy_destroy)(self.shm as *mut c_void);
                        self.shm = 0;
                    }
                    if self.registry != 0 {
                        (wl.proxy_destroy)(self.registry as *mut c_void);
                        self.registry = 0;
                    }
                    if self.queue != 0 {
                        (wl.event_queue_destroy)(self.queue as *mut c_void);
                        self.queue = 0;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Linux XCB presenter (dynamic libxcb.so.1, strip-chunked xcb_put_image)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod linux_xcb {
    use super::linux_dl;
    use super::{copy_rows_to_bgra, is_rgba_format};
    use ash::vk;
    use std::ffi::{c_char, c_int, c_void};
    use std::ptr;
    use std::sync::OnceLock;

    const XCB_IMAGE_FORMAT_Z_PIXMAP: u8 = 2;

    unsafe extern "C" {
        fn free(ptr: *mut c_void);
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct XcbVoidCookie {
        sequence: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct XcbGetGeometryCookie {
        sequence: u32,
    }

    #[repr(C)]
    #[allow(dead_code)]
    struct XcbGetGeometryReply {
        response_type: u8,
        depth: u8,
        sequence: u16,
        length: u32,
        root: u32,
        x: i16,
        y: i16,
        width: u16,
        height: u16,
        border_width: u16,
        _pad0: [u8; 2],
    }

    struct XcbApi {
        _lib: usize,
        generate_id: unsafe extern "C" fn(*mut c_void) -> u32,
        create_gc: unsafe extern "C" fn(*mut c_void, u32, u32, u32, *const c_void) -> XcbVoidCookie,
        free_gc: unsafe extern "C" fn(*mut c_void, u32) -> XcbVoidCookie,
        put_image: unsafe extern "C" fn(
            *mut c_void,
            u8,
            u32,
            u32,
            u16,
            u16,
            i16,
            i16,
            u8,
            u8,
            u32,
            *const u8,
        ) -> XcbVoidCookie,
        flush: unsafe extern "C" fn(*mut c_void) -> c_int,
        connection_has_error: unsafe extern "C" fn(*mut c_void) -> c_int,
        get_geometry: unsafe extern "C" fn(*mut c_void, u32) -> XcbGetGeometryCookie,
        get_geometry_reply: unsafe extern "C" fn(
            *mut c_void,
            XcbGetGeometryCookie,
            *mut *mut c_void,
        ) -> *mut XcbGetGeometryReply,
    }

    unsafe impl Send for XcbApi {}
    unsafe impl Sync for XcbApi {}

    fn api() -> Option<&'static XcbApi> {
        static API: OnceLock<Option<XcbApi>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            let lib = linux_dl::dlopen(
                b"libxcb.so.1\0".as_ptr() as *const c_char,
                linux_dl::RTLD_LAZY | linux_dl::RTLD_LOCAL,
            );
            if lib.is_null() {
                return None;
            }
            Some(XcbApi {
                _lib: lib as usize,
                generate_id: linux_dl::sym(lib, b"xcb_generate_id\0")?,
                create_gc: linux_dl::sym(lib, b"xcb_create_gc\0")?,
                free_gc: linux_dl::sym(lib, b"xcb_free_gc\0")?,
                put_image: linux_dl::sym(lib, b"xcb_put_image\0")?,
                flush: linux_dl::sym(lib, b"xcb_flush\0")?,
                connection_has_error: linux_dl::sym(lib, b"xcb_connection_has_error\0")?,
                get_geometry: linux_dl::sym(lib, b"xcb_get_geometry\0")?,
                get_geometry_reply: linux_dl::sym(lib, b"xcb_get_geometry_reply\0")?,
            })
        })
        .as_ref()
    }

    pub fn query_window_extent(connection: usize, window: u32) -> Option<vk::Extent2D> {
        let xcb = api()?;
        let conn = connection as *mut c_void;
        if conn.is_null() || window == 0 {
            return None;
        }
        unsafe {
            if (xcb.connection_has_error)(conn) != 0 {
                return None;
            }
            let cookie = (xcb.get_geometry)(conn, window);
            let reply = (xcb.get_geometry_reply)(conn, cookie, ptr::null_mut());
            if reply.is_null() {
                return None;
            }
            let extent = vk::Extent2D {
                width: u32::from((*reply).width),
                height: u32::from((*reply).height),
            };
            free(reply as *mut c_void);
            Some(extent)
        }
    }

    pub struct XcbPresenter {
        connection: usize,
        window: u32,
        gc: u32,
        depth: u8,
        staging: Vec<u8>,
    }

    unsafe impl Send for XcbPresenter {}

    impl XcbPresenter {
        pub fn new(connection: usize, window: u32) -> Self {
            Self {
                connection,
                window,
                gc: 0,
                depth: 24,
                staging: Vec::new(),
            }
        }

        fn ensure_gc(&mut self, xcb: &'static XcbApi) -> bool {
            let conn = self.connection as *mut c_void;
            if conn.is_null() || self.window == 0 {
                return false;
            }
            unsafe {
                if (xcb.connection_has_error)(conn) != 0 {
                    return false;
                }
                if self.gc == 0 {
                    let cookie = (xcb.get_geometry)(conn, self.window);
                    let reply = (xcb.get_geometry_reply)(conn, cookie, ptr::null_mut());
                    if !reply.is_null() {
                        if (*reply).depth == 24 || (*reply).depth == 32 {
                            self.depth = (*reply).depth;
                        }
                        free(reply as *mut c_void);
                    }
                    let gc = (xcb.generate_id)(conn);
                    (xcb.create_gc)(conn, gc, self.window, 0, ptr::null());
                    self.gc = gc;
                }
            }
            true
        }

        pub fn present(
            &mut self,
            width: u32,
            height: u32,
            src_stride: u32,
            format: i32,
            pixels: &[u8],
        ) -> vk::Result {
            let Some(xcb) = api() else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            if !self.ensure_gc(xcb) {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            }
            if width > u16::MAX as u32 || height > u16::MAX as u32 {
                return vk::Result::ERROR_OUT_OF_DATE_KHR;
            }

            let w = width as usize;
            let h = height as usize;
            let Some(tight_stride) = w.checked_mul(4) else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            let swizzle = is_rgba_format(format);
            let data: &[u8] = if !swizzle && src_stride as usize == tight_stride {
                let Some(needed) = tight_stride.checked_mul(h) else {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                };
                if pixels.len() < needed {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
                &pixels[..needed]
            } else {
                let Some(needed) = tight_stride.checked_mul(h) else {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                };
                if self.staging.len() != needed {
                    self.staging.resize(needed, 0);
                }
                if !copy_rows_to_bgra(
                    pixels,
                    src_stride as usize,
                    &mut self.staging,
                    tight_stride,
                    w,
                    h,
                    swizzle,
                ) {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
                &self.staging
            };

            // Chunk into ~1 MiB horizontal strips so every `xcb_put_image` stays
            // well under standard X11 request-length limits.
            let max_strip_bytes = 1024 * 1024usize;
            let rows_per_strip = (max_strip_bytes / tight_stride).max(1);
            let conn = self.connection as *mut c_void;
            let mut y = 0usize;
            unsafe {
                while y < h {
                    let strip_h = rows_per_strip.min(h - y);
                    let offset = y * tight_stride;
                    let len = strip_h * tight_stride;
                    (xcb.put_image)(
                        conn,
                        XCB_IMAGE_FORMAT_Z_PIXMAP,
                        self.window,
                        self.gc,
                        width as u16,
                        strip_h as u16,
                        0,
                        y as i16,
                        0,
                        self.depth,
                        len as u32,
                        data.as_ptr().add(offset),
                    );
                    y += strip_h;
                }
                if (xcb.flush)(conn) <= 0 {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
            }
            vk::Result::SUCCESS
        }
    }

    impl Drop for XcbPresenter {
        fn drop(&mut self) {
            if self.gc != 0 && self.connection != 0 {
                if let Some(xcb) = api() {
                    let conn = self.connection as *mut c_void;
                    unsafe {
                        if (xcb.connection_has_error)(conn) == 0 {
                            (xcb.free_gc)(conn, self.gc);
                            (xcb.flush)(conn);
                        }
                    }
                }
                self.gc = 0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Windows Win32 presenter (StretchDIBits via gdi32.dll / user32.dll)
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod win32 {
    use super::{copy_rows_to_bgra, is_rgba_format};
    use ash::vk;
    use std::ffi::c_void;

    const BI_RGB: u32 = 0;
    const DIB_RGB_COLORS: u32 = 0;
    const SRCCOPY: u32 = 0x00CC_0020;

    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    struct BitmapInfo {
        bmi_header: BitmapInfoHeader,
        bmi_colors: [u32; 1],
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetDC(hwnd: isize) -> isize;
        fn ReleaseDC(hwnd: isize, hdc: isize) -> i32;
        fn GetClientRect(hwnd: isize, lp_rect: *mut Rect) -> i32;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn StretchDIBits(
            hdc: isize,
            x_dest: i32,
            y_dest: i32,
            dest_width: i32,
            dest_height: i32,
            x_src: i32,
            y_src: i32,
            src_width: i32,
            src_height: i32,
            lp_bits: *const c_void,
            lpbmi: *const BitmapInfo,
            i_usage: u32,
            rop: u32,
        ) -> i32;
    }

    pub fn query_window_extent(hwnd: isize) -> Option<vk::Extent2D> {
        if hwnd == 0 {
            return None;
        }
        let mut rect = Rect {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        let ok = unsafe { GetClientRect(hwnd, &mut rect) };
        if ok == 0 {
            return None;
        }
        Some(vk::Extent2D {
            width: (rect.right - rect.left).max(0) as u32,
            height: (rect.bottom - rect.top).max(0) as u32,
        })
    }

    pub struct Win32Presenter {
        hwnd: isize,
        staging: Vec<u8>,
    }

    impl Win32Presenter {
        pub fn new(hwnd: isize) -> Self {
            Self {
                hwnd,
                staging: Vec::new(),
            }
        }

        pub fn present(
            &mut self,
            width: u32,
            height: u32,
            src_stride: u32,
            format: i32,
            pixels: &[u8],
        ) -> vk::Result {
            if self.hwnd == 0 {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            }
            let w = width as usize;
            let h = height as usize;
            let Some(tight_stride) = w.checked_mul(4) else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            let Some(needed) = tight_stride.checked_mul(h) else {
                return vk::Result::ERROR_SURFACE_LOST_KHR;
            };
            let swizzle = is_rgba_format(format);
            let ptr = if !swizzle && src_stride as usize == tight_stride {
                if pixels.len() < needed {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
                pixels.as_ptr()
            } else {
                if self.staging.len() != needed {
                    self.staging.resize(needed, 0);
                }
                if !copy_rows_to_bgra(
                    pixels,
                    src_stride as usize,
                    &mut self.staging,
                    tight_stride,
                    w,
                    h,
                    swizzle,
                ) {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
                self.staging.as_ptr()
            };

            let bmi = BitmapInfo {
                bmi_header: BitmapInfoHeader {
                    bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                    bi_width: width as i32,
                    // Negative height specifies a top-down DIB.
                    bi_height: -(height as i32),
                    bi_planes: 1,
                    bi_bit_count: 32,
                    bi_compression: BI_RGB,
                    bi_size_image: needed as u32,
                    bi_x_pels_per_meter: 0,
                    bi_y_pels_per_meter: 0,
                    bi_clr_used: 0,
                    bi_clr_important: 0,
                },
                bmi_colors: [0],
            };

            unsafe {
                let hdc = GetDC(self.hwnd);
                if hdc == 0 {
                    return vk::Result::ERROR_SURFACE_LOST_KHR;
                }
                let lines = StretchDIBits(
                    hdc,
                    0,
                    0,
                    width as i32,
                    height as i32,
                    0,
                    0,
                    width as i32,
                    height as i32,
                    ptr as *const c_void,
                    &bmi,
                    DIB_RGB_COLORS,
                    SRCCOPY,
                );
                ReleaseDC(self.hwnd, hdc);
                if lines == 0 {
                    vk::Result::ERROR_SURFACE_LOST_KHR
                } else {
                    vk::Result::SUCCESS
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_rows_500x500_tight_and_padded_stride() {
        let w = 500usize;
        let h = 500usize;
        let tight = w * 4;
        // Simulate 256-byte aligned row pitch (2048 > 2000).
        let padded = 2048usize;
        let mut src = vec![0xEEu8; padded * h];
        for y in 0..h {
            for x in 0..w {
                let o = y * padded + x * 4;
                src[o] = (x & 0xFF) as u8;
                src[o + 1] = (y & 0xFF) as u8;
                src[o + 2] = ((x ^ y) & 0xFF) as u8;
                src[o + 3] = 0xFF;
            }
        }
        let mut dst = vec![0u8; tight * h];
        assert!(copy_rows_to_bgra(
            &src, padded, &mut dst, tight, w, h, false
        ));
        for y in 0..h {
            for x in 0..w {
                let o = y * tight + x * 4;
                assert_eq!(dst[o], (x & 0xFF) as u8);
                assert_eq!(dst[o + 1], (y & 0xFF) as u8);
                assert_eq!(dst[o + 2], ((x ^ y) & 0xFF) as u8);
                assert_eq!(dst[o + 3], 0xFF);
            }
        }

        // Exact tight-stride copy with RGBA -> BGRA swizzle.
        let mut swizzled = vec![0u8; tight * h];
        assert!(copy_rows_to_bgra(
            &dst,
            tight,
            &mut swizzled,
            tight,
            w,
            h,
            true
        ));
        assert_eq!(swizzled[0], dst[2]);
        assert_eq!(swizzled[1], dst[1]);
        assert_eq!(swizzled[2], dst[0]);
        assert_eq!(swizzled[3], dst[3]);

        // Reject truncated source buffer.
        assert!(!copy_rows_to_bgra(
            &dst[..tight * h - 1],
            tight,
            &mut swizzled,
            tight,
            w,
            h,
            false
        ));
    }

    #[test]
    fn headless_surface_lifecycle_and_queries() {
        let ci = vk::HeadlessSurfaceCreateInfoEXT::default();
        let mut surface = vk::SurfaceKHR::null();
        let res = unsafe {
            vk_create_headless_surface_ext(vk::Instance::null(), &ci, ptr::null(), &mut surface)
        };
        assert_eq!(res, vk::Result::SUCCESS);
        assert_ne!(surface, vk::SurfaceKHR::null());
        assert_eq!(
            unsafe { inspect_surface(surface) },
            Some(SurfaceTarget::Headless)
        );

        let mut caps = vk::SurfaceCapabilitiesKHR::default();
        assert_eq!(
            unsafe {
                vk_get_physical_device_surface_capabilities_khr(
                    vk::PhysicalDevice::null(),
                    surface,
                    &mut caps,
                )
            },
            vk::Result::SUCCESS
        );
        assert_eq!(caps.current_extent.width, u32::MAX);
        assert_eq!(caps.current_extent.height, u32::MAX);

        let mut fmt_count = 0u32;
        assert_eq!(
            unsafe {
                vk_get_physical_device_surface_formats_khr(
                    vk::PhysicalDevice::null(),
                    surface,
                    &mut fmt_count,
                    ptr::null_mut(),
                )
            },
            vk::Result::SUCCESS
        );
        assert_eq!(fmt_count, 2);

        let mut one_fmt = [vk::SurfaceFormatKHR::default(); 1];
        let mut cap = 1u32;
        assert_eq!(
            unsafe {
                vk_get_physical_device_surface_formats_khr(
                    vk::PhysicalDevice::null(),
                    surface,
                    &mut cap,
                    one_fmt.as_mut_ptr(),
                )
            },
            vk::Result::INCOMPLETE
        );
        assert_eq!(one_fmt[0].format, vk::Format::B8G8R8A8_SRGB);

        let mut modes = [vk::PresentModeKHR::FIFO; 4];
        let mut mode_count = 4u32;
        assert_eq!(
            unsafe {
                vk_get_physical_device_surface_present_modes_khr(
                    vk::PhysicalDevice::null(),
                    surface,
                    &mut mode_count,
                    modes.as_mut_ptr(),
                )
            },
            vk::Result::SUCCESS
        );
        assert_eq!(mode_count, 3);
        assert_eq!(modes[0], vk::PresentModeKHR::FIFO);
        assert_eq!(modes[1], vk::PresentModeKHR::IMMEDIATE);
        assert_eq!(modes[2], vk::PresentModeKHR::MAILBOX);

        unsafe { vk_destroy_surface_khr(vk::Instance::null(), surface, ptr::null()) };
        // Double-destroy must be a safe no-op.
        unsafe { vk_destroy_surface_khr(vk::Instance::null(), surface, ptr::null()) };
    }

    #[test]
    fn proc_addr_and_extensions_present() {
        assert!(INSTANCE_EXTENSIONS
            .iter()
            .any(|(n, _)| *n == "VK_KHR_surface"));
        assert!(INSTANCE_EXTENSIONS
            .iter()
            .any(|(n, _)| *n == "VK_EXT_headless_surface"));
        assert!(DEVICE_EXTENSIONS
            .iter()
            .any(|(n, _)| *n == "VK_KHR_swapchain"));

        for name in [
            "vkDestroySurfaceKHR",
            "vkGetPhysicalDeviceSurfaceSupportKHR",
            "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
            "vkGetPhysicalDeviceSurfaceFormatsKHR",
            "vkGetPhysicalDeviceSurfacePresentModesKHR",
            "vkCreateHeadlessSurfaceEXT",
        ] {
            assert!(!get_instance_proc_addr(name).is_null(), "missing {name}");
        }
        #[cfg(target_os = "linux")]
        for name in [
            "vkCreateWaylandSurfaceKHR",
            "vkGetPhysicalDeviceWaylandPresentationSupportKHR",
            "vkCreateXcbSurfaceKHR",
            "vkGetPhysicalDeviceXcbPresentationSupportKHR",
        ] {
            assert!(!get_instance_proc_addr(name).is_null(), "missing {name}");
        }
        #[cfg(windows)]
        for name in [
            "vkCreateWin32SurfaceKHR",
            "vkGetPhysicalDeviceWin32PresentationSupportKHR",
        ] {
            assert!(!get_instance_proc_addr(name).is_null(), "missing {name}");
        }
        assert!(get_instance_proc_addr("vkNotARealWsiFunc").is_null());

        for name in [
            "vkCreateSwapchainKHR",
            "vkDestroySwapchainKHR",
            "vkGetSwapchainImagesKHR",
            "vkAcquireNextImageKHR",
            "vkAcquireNextImage2KHR",
            "vkQueuePresentKHR",
        ] {
            assert!(!get_device_proc_addr(name).is_null(), "missing {name}");
        }
        assert!(get_device_proc_addr("vkNotARealDeviceFunc").is_null());
    }
}
