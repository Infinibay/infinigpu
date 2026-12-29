//! Thread-safe registry of HPRS swapchain surfaces with PCI-safe multi-GPU CUDA context
//! matching, non-blocking `<50 µs` async `PresentSlot` handling, 0-viewer GPU-only timeline
//! pass-through, and deterministic desktop restoration via `FrameSourceArbiter`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::fd::OwnedFd;

use log::{debug, error, info, warn};
use serde::Serialize;

use crate::server::HostState;

use super::wire::{
    ExtraPlaneLayout, PresentAck, PresentSlot, RegisterSwapchainImage, HELIOS_PRESENT_MAGIC,
    HPRS_MSG_PRESENT_ACK, MAX_SWAPCHAIN_DIM, MAX_SWAPCHAIN_IMAGES, PRESENT_ACK_RESERVED_CLIENT_VRR,
    PRESENT_ACK_STATUS_FALLBACK_STAGING, PRESENT_ACK_STATUS_OK,
    PRESENT_ACK_STATUS_SURFACE_NOT_FOUND, PRESENT_FLAG_DEMOTE_DESKTOP, PRESENT_FLAG_FORCE_IDR,
    REG_FLAG_HAS_TIMELINE_SEM, REG_FLAG_OPAQUE_FD,
};

#[cfg(unix)]
use super::cuda_ext::{
    enqueue_deferred_drop, CudaGpuContext, CudaImportedImage, CudaImportedTimelineSemaphore,
    GpuFrameHandle,
};

/// Maximum concurrent surfaces tracked across all VMs.
const MAX_SURFACES: usize = 256;

#[cfg(unix)]
struct RegisteredSlot {
    width: u32,
    height: u32,
    vk_format: i32,
    _drm_fourcc: u32,
    _drm_modifier: u64,
    _stride: u32,
    _offset: u64,
    _allocation_size: u64,
    _extra_planes: Vec<ExtraPlaneLayout>,
    _mem_fd: Option<OwnedFd>,
    cuda_image: Option<Arc<CudaImportedImage>>,
}

#[cfg(unix)]
struct RegisteredSurface {
    owner_client_id: u64,
    vm_id: String,
    gpu_index: u32,
    slots: HashMap<u32, RegisteredSlot>,
    cuda_sem: Option<Arc<CudaImportedTimelineSemaphore>>,
    _timeline_sem_fd: Option<OwnedFd>,
    aborted: Arc<AtomicBool>,
    consecutive_timeouts: Arc<AtomicU32>,
    max_timeline_value: u64,
}

/// Telemetry snapshot exposed via `GET /telemetry` under `helios_present`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct HeliosPresentTelemetry {
    pub active_surfaces: usize,
    pub zero_copy_surfaces: usize,
    pub frames_presented: u64,
    pub frames_zero_copy: u64,
    pub frames_fallback_staging: u64,
    pub frames_zero_viewer_passthrough: u64,
    pub demote_desktop_events: u64,
    pub cursor_updates: u64,
    pub cursor_visible: bool,
    pub cursor_width: u16,
    pub cursor_height: u16,
    pub last_encode_us: u32,
    pub in_flight_presents: u32,
}

/// Key for caching retained CUDA contexts without cross-GPU aliasing.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CudaCtxKey {
    Uuid([u8; 16]),
    GpuIndex(u32),
}

/// Thread-safe registry of Helios swapchain surfaces imported over `/run/helios/present.sock`.
pub struct HeliosPresentRegistry {
    #[cfg(unix)]
    surfaces: Mutex<HashMap<(u64, u64), RegisteredSurface>>,
    #[cfg(unix)]
    cuda_ctxs: Mutex<HashMap<CudaCtxKey, Arc<CudaGpuContext>>>,
    next_client_id: AtomicU64,
    frames_presented: AtomicU64,
    frames_zero_copy: AtomicU64,
    frames_fallback_staging: AtomicU64,
    frames_zero_viewer_passthrough: AtomicU64,
    demote_desktop_events: AtomicU64,
    cursor_updates: AtomicU64,
    cursor_visible: AtomicBool,
    cursor_dims: AtomicU32,
    last_encode_us: AtomicU32,
    in_flight_presents: AtomicU32,
}

impl Default for HeliosPresentRegistry {
    fn default() -> Self {
        Self::new()
    }
}

fn make_ack(
    req: &PresentSlot,
    status: u16,
    encoder_queue_depth: u32,
    target_refresh_mhz: u32,
    reserved: u32,
) -> PresentAck {
    PresentAck {
        magic: HELIOS_PRESENT_MAGIC,
        msg_type: HPRS_MSG_PRESENT_ACK,
        status,
        surface_id: req.surface_id,
        image_index: req.image_index,
        encoder_queue_depth,
        present_id: req.present_id,
        encode_complete_ns: now_ns(),
        target_refresh_mhz,
        reserved,
    }
}

impl HeliosPresentRegistry {
    pub fn new() -> Self {
        Self {
            #[cfg(unix)]
            surfaces: Mutex::new(HashMap::new()),
            #[cfg(unix)]
            cuda_ctxs: Mutex::new(HashMap::new()),
            next_client_id: AtomicU64::new(1),
            frames_presented: AtomicU64::new(0),
            frames_zero_copy: AtomicU64::new(0),
            frames_fallback_staging: AtomicU64::new(0),
            frames_zero_viewer_passthrough: AtomicU64::new(0),
            demote_desktop_events: AtomicU64::new(0),
            cursor_updates: AtomicU64::new(0),
            cursor_visible: AtomicBool::new(false),
            cursor_dims: AtomicU32::new(0),
            last_encode_us: AtomicU32::new(0),
            in_flight_presents: AtomicU32::new(0),
        }
    }

    pub fn alloc_client_id(&self) -> u64 {
        self.next_client_id.fetch_add(1, Ordering::Relaxed)
    }

    #[cfg(unix)]
    fn get_or_init_cuda_ctx(
        &self,
        gpu_index: u32,
        device_uuid: Option<[u8; 16]>,
        host_state: Option<&HostState>,
    ) -> Result<Arc<CudaGpuContext>, String> {
        let key = match device_uuid {
            Some(u) => CudaCtxKey::Uuid(u),
            None => CudaCtxKey::GpuIndex(gpu_index),
        };
        let mut guard = self.cuda_ctxs.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(ctx) = guard.get(&key) {
            if !ctx.is_poisoned() {
                return Ok(Arc::clone(ctx));
            }
            if ctx.uses_dedicated_context() {
                error!(
                    "Helios HPRS dedicated CUDA context for gpu_index={} was poisoned; recreating fresh context",
                    gpu_index
                );
                if let Some(old_ctx) = guard.remove(&key) {
                    enqueue_deferred_drop(old_ctx);
                }
            } else {
                return Ok(Arc::clone(ctx));
            }
        }
        let pci_bus = host_state.and_then(|st| st.engine.gpu_pci_bus(gpu_index));
        let ctx = Arc::new(CudaGpuContext::retain(
            gpu_index,
            pci_bus.as_deref(),
            device_uuid,
        )?);
        info!(
            "Helios HPRS retained CUDA context for gpu_index={} (dedicated={}, uuid_matched={}, pci={:?}, cuda_dev={})",
            gpu_index,
            ctx.uses_dedicated_context(),
            device_uuid.is_some(),
            pci_bus,
            ctx.device
        );
        guard.insert(key, Arc::clone(&ctx));
        Ok(ctx)
    }

    /// Registers a swapchain image FD (and optional timeline semaphore FD) for
    /// `(vm_id_hash, surface_id, image_index)`.
    #[cfg(unix)]
    pub fn register_swapchain_image_for_client(
        &self,
        reg: &RegisterSwapchainImage,
        extra_planes: Vec<ExtraPlaneLayout>,
        mut fds: Vec<OwnedFd>,
        owner_client_id: u64,
        host_state: Option<&HostState>,
    ) -> Result<bool, String> {
        if reg.width == 0
            || reg.height == 0
            || reg.width > MAX_SWAPCHAIN_DIM
            || reg.height > MAX_SWAPCHAIN_DIM
        {
            return Err(format!(
                "invalid swapchain dimensions {}x{}",
                reg.width, reg.height
            ));
        }
        if reg.image_index >= MAX_SWAPCHAIN_IMAGES {
            return Err(format!(
                "image_index {} exceeds max {}",
                reg.image_index, MAX_SWAPCHAIN_IMAGES
            ));
        }
        let vm_id = reg.vm_id_str();
        if vm_id.is_empty() {
            return Err("empty vm_id in RegisterSwapchainImage".to_string());
        }

        let has_sem = (reg.flags & REG_FLAG_HAS_TIMELINE_SEM) != 0;
        let mem_fd = if !fds.is_empty() {
            Some(fds.remove(0))
        } else {
            None
        };
        let sem_fd = if has_sem && !fds.is_empty() {
            Some(fds.remove(0))
        } else {
            None
        };

        let is_opaque_fd = (reg.flags & REG_FLAG_OPAQUE_FD) != 0;
        let mut cuda_image: Option<Arc<CudaImportedImage>> = None;
        let mut cuda_sem: Option<Arc<CudaImportedTimelineSemaphore>> = None;
        let mut remaining_mem_fd = mem_fd;
        let mut remaining_sem_fd = sem_fd;

        // Import Vulkan OPAQUE_FD + TIMELINE_SEMAPHORE_FD directly into CUDA on the exact physical GPU.
        if is_opaque_fd {
            match self.get_or_init_cuda_ctx(reg.gpu_index, reg.device_uuid_opt(), host_state) {
                Ok(cuda_ctx) => {
                    if let Some(fd) = remaining_mem_fd.take() {
                        match CudaImportedImage::import_opaque_fd(
                            Arc::clone(&cuda_ctx),
                            fd,
                            reg.allocation_size,
                            reg.offset,
                            reg.width,
                            reg.height,
                            reg.vk_format,
                        ) {
                            Ok(img) => {
                                debug!(
                                    "Helios HPRS imported CUDA image vm={} surf={} img={} {}x{} fmt={:?} (vk={})",
                                    vm_id, reg.surface_id, reg.image_index, reg.width, reg.height, img.format, reg.vk_format
                                );
                                cuda_image = Some(Arc::new(img));
                            }
                            Err(e) => {
                                warn!(
                                    "Helios HPRS CUDA image import failed for vm={} surf={} img={} (vk_fmt={}): {e}",
                                    vm_id, reg.surface_id, reg.image_index, reg.vk_format
                                );
                            }
                        }
                    }
                    if let Some(sfd) = remaining_sem_fd.take() {
                        match CudaImportedTimelineSemaphore::import_timeline_fd(
                            Arc::clone(&cuda_ctx),
                            sfd,
                        ) {
                            Ok(sem) => {
                                cuda_sem = Some(Arc::new(sem));
                            }
                            Err(e) => {
                                warn!(
                                    "Helios HPRS CUDA timeline semaphore import failed for vm={} surf={}: {e}",
                                    vm_id, reg.surface_id
                                );
                            }
                        }
                    }
                }
                Err(e) => {
                    debug!(
                        "Helios HPRS CUDA context unavailable (gpu={}): {e}",
                        reg.gpu_index
                    );
                }
            }
        }

        let zero_copy_ready = cuda_image.is_some();
        let key = (reg.vm_id_hash, reg.surface_id);
        let replaced_slot = {
            let mut surfaces = self.surfaces.lock().unwrap_or_else(|p| p.into_inner());
            if !surfaces.contains_key(&key) && surfaces.len() >= MAX_SURFACES {
                return Err(format!("HPRS surface table full (max {MAX_SURFACES})"));
            }

            let entry = surfaces.entry(key).or_insert_with(|| RegisteredSurface {
                owner_client_id,
                vm_id: vm_id.clone(),
                gpu_index: reg.gpu_index,
                slots: HashMap::new(),
                cuda_sem: None,
                _timeline_sem_fd: None,
                aborted: Arc::new(AtomicBool::new(false)),
                consecutive_timeouts: Arc::new(AtomicU32::new(0)),
                max_timeline_value: 0,
            });
            entry.owner_client_id = owner_client_id;
            entry.vm_id = vm_id;
            entry.gpu_index = reg.gpu_index;
            if let Some(sem) = cuda_sem {
                entry.cuda_sem = Some(sem);
            }
            if let Some(sfd) = remaining_sem_fd {
                entry._timeline_sem_fd = Some(sfd);
            }
            entry.slots.insert(
                reg.image_index,
                RegisteredSlot {
                    width: reg.width,
                    height: reg.height,
                    vk_format: reg.vk_format,
                    _drm_fourcc: reg.drm_fourcc,
                    _drm_modifier: reg.drm_modifier,
                    _stride: reg.stride,
                    _offset: reg.offset,
                    _allocation_size: reg.allocation_size,
                    _extra_planes: extra_planes,
                    _mem_fd: remaining_mem_fd,
                    cuda_image,
                },
            )
        };
        if let Some(old_slot) = replaced_slot {
            enqueue_deferred_drop(old_slot);
        }
        Ok(zero_copy_ready)
    }

    /// Unregisters a swapchain surface if owned by `owner_client_id` (or unconditionally if `None`),
    /// immediately releasing any active HPRS display override so the desktop restores cleanly.
    #[cfg(unix)]
    pub fn unregister_surface_for_client(
        &self,
        vm_id_hash: u64,
        surface_id: u64,
        owner_client_id: Option<u64>,
        host_state: Option<&HostState>,
    ) -> bool {
        let key = (vm_id_hash, surface_id);
        let removed_surface = {
            let mut surfaces = self.surfaces.lock().unwrap_or_else(|p| p.into_inner());
            let should_remove = surfaces
                .get(&key)
                .is_some_and(|s| owner_client_id.is_none_or(|cid| s.owner_client_id == cid));
            if should_remove {
                surfaces.remove(&key)
            } else {
                None
            }
        };
        if let Some(surf) = removed_surface {
            // 1. Signal abort immediately so any viewer polling this surface bails out right away.
            surf.aborted.store(true, Ordering::Release);
            // 2. Force-signal the external timeline semaphore on the unstalled recovery_stream so
            //    any in-flight GPU wait (from an OOM/crashed Vulkan producer) drains cleanly.
            if surf.max_timeline_value > 0 {
                if let Some(ref sem) = surf.cuda_sem {
                    let _ = sem.force_signal_on_recovery_stream(surf.max_timeline_value);
                }
            }
            // 3. Release HPRS display override to restore the desktop immediately and clear any
            //    DirectZeroCopy cursor overlay so desktop DWM's software cursor is not duplicated.
            self.cursor_visible.store(false, Ordering::Release);
            self.cursor_dims.store(0, Ordering::Release);
            if let Some(st) = host_state {
                let slot = st.vm_frame_slot(&surf.vm_id);
                slot.release_hprs_override(Some(key));
                if let Some(bridge) = st.bridges.get(&surf.vm_id) {
                    bridge
                        .cursor_slot()
                        .publish(infinigpu_proto::CursorShapePacket {
                            width: 0,
                            height: 0,
                            hotspot_x: 0,
                            hotspot_y: 0,
                            visible: false,
                            rgba: Vec::new(),
                        });
                }
            }
            // 4. Destroy CUDA external resources off the HPRS IPC thread so the socket loop can
            //    never stall.
            enqueue_deferred_drop(surf);
            true
        } else {
            false
        }
    }

    /// Publishes a guest hardware cursor update (`HPRS_MSG_SET_CURSOR`) for an active
    /// `DirectZeroCopy` swapchain onto the VM's `CursorSlot` so viewers render the exact
    /// Windows/game cursor with zero latency.
    #[cfg(unix)]
    pub fn handle_set_cursor(
        &self,
        hdr: &super::wire::SetCursorHeader,
        rgba: &[u8],
        host_state: Option<&HostState>,
    ) {
        let key = (hdr.vm_id_hash, hdr.surface_id);
        let vm_id = {
            let surfaces = self.surfaces.lock().unwrap_or_else(|p| p.into_inner());
            surfaces.get(&key).map(|s| s.vm_id.clone())
        };
        let Some(vm_id) = vm_id else {
            return;
        };
        let visible = (hdr.flags & super::wire::CURSOR_FLAG_VISIBLE) != 0
            && hdr.width > 0
            && hdr.height > 0
            && hdr.width <= super::wire::MAX_HPRS_CURSOR_DIM
            && hdr.height <= super::wire::MAX_HPRS_CURSOR_DIM;
        let pkt = if visible {
            let expected = (hdr.width as usize) * (hdr.height as usize) * 4;
            if rgba.len() != expected {
                return;
            }
            self.cursor_updates.fetch_add(1, Ordering::Relaxed);
            self.cursor_visible.store(true, Ordering::Release);
            self.cursor_dims.store(
                ((hdr.width as u32) << 16) | (hdr.height as u32),
                Ordering::Release,
            );
            infinigpu_proto::CursorShapePacket {
                width: hdr.width,
                height: hdr.height,
                hotspot_x: hdr.hotspot_x,
                hotspot_y: hdr.hotspot_y,
                visible: true,
                rgba: rgba.to_vec(),
            }
        } else {
            self.cursor_updates.fetch_add(1, Ordering::Relaxed);
            self.cursor_visible.store(false, Ordering::Release);
            self.cursor_dims.store(0, Ordering::Release);
            infinigpu_proto::CursorShapePacket {
                width: 0,
                height: 0,
                hotspot_x: 0,
                hotspot_y: 0,
                visible: false,
                rgba: Vec::new(),
            }
        };
        if let Some(st) = host_state {
            if let Some(bridge) = st.bridges.get(&vm_id) {
                bridge.cursor_slot().publish(pkt);
            }
        }
    }

    #[cfg(not(unix))]
    pub fn unregister_surface_for_client(
        &self,
        _vm_id_hash: u64,
        _surface_id: u64,
        _owner_client_id: Option<u64>,
        _host_state: Option<&HostState>,
    ) -> bool {
        false
    }

    /// Handles a `PresentSlot` request asynchronously in `<50 µs` (**ZERO `cuStreamSynchronize`**).
    #[cfg(unix)]
    pub fn handle_present_slot(
        &self,
        req: &PresentSlot,
        _sync_fd: Option<OwnedFd>,
        host_state: Option<&HostState>,
    ) -> PresentAck {
        self.frames_presented.fetch_add(1, Ordering::Relaxed);
        let t0 = Instant::now();
        let key = (req.vm_id_hash, req.surface_id);

        // Snapshot Arc handles under the registry mutex and drop the mutex immediately so
        // CUDA/slot operations never contend on the registry lock.
        let lookup = {
            let mut surfaces = self.surfaces.lock().unwrap_or_else(|p| p.into_inner());
            surfaces.get_mut(&key).map(|surf| {
                surf.max_timeline_value = surf
                    .max_timeline_value
                    .max(req.wait_timeline_value)
                    .max(req.signal_timeline_value);
                let slot_info = surf.slots.get(&req.image_index).map(|sl| {
                    (
                        sl.width,
                        sl.height,
                        sl.vk_format,
                        sl.cuda_image.as_ref().map(Arc::clone),
                    )
                });
                (
                    surf.vm_id.clone(),
                    surf.gpu_index,
                    surf.cuda_sem.as_ref().map(Arc::clone),
                    Arc::clone(&surf.aborted),
                    Arc::clone(&surf.consecutive_timeouts),
                    slot_info,
                )
            })
        };

        let Some((vm_id, gpu_index, cuda_sem, surface_aborted, surface_timeouts, slot_info)) =
            lookup
        else {
            return make_ack(req, PRESENT_ACK_STATUS_SURFACE_NOT_FOUND, 0, 60_000, 0);
        };

        let (target_refresh_mhz, client_vrr) = host_state
            .map(|st| st.viewer_target_refresh_mhz(&vm_id))
            .unwrap_or((60_000, false));
        let ack_reserved = if client_vrr {
            PRESENT_ACK_RESERVED_CLIENT_VRR
        } else {
            0
        };
        let queue_depth = host_state
            .map(|st| st.encoder_stats.in_flight_frames())
            .unwrap_or(0);

        // Explicit desktop demotion (e.g. windowed app or Alt-Tab): release HPRS override now
        // and pass through any pending timeline semaphore asynchronously on GPU.
        if (req.flags & PRESENT_FLAG_DEMOTE_DESKTOP) != 0 {
            self.demote_desktop_events.fetch_add(1, Ordering::Relaxed);
            self.cursor_visible.store(false, Ordering::Release);
            self.cursor_dims.store(0, Ordering::Release);
            if let Some(st) = host_state {
                st.vm_frame_slot(&vm_id).release_hprs_override(Some(key));
                if let Some(bridge) = st.bridges.get(&vm_id) {
                    bridge
                        .cursor_slot()
                        .publish(infinigpu_proto::CursorShapePacket {
                            width: 0,
                            height: 0,
                            hotspot_x: 0,
                            hotspot_y: 0,
                            visible: false,
                            rgba: Vec::new(),
                        });
                }
            }
            if let Some(ref sem) = cuda_sem {
                let _ = sem.passthrough_async(req.wait_timeline_value, req.signal_timeline_value);
            }
            let elapsed_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
            self.last_encode_us.store(elapsed_us, Ordering::Relaxed);
            return make_ack(
                req,
                PRESENT_ACK_STATUS_OK,
                queue_depth,
                target_refresh_mhz,
                ack_reserved,
            );
        }

        let Some((width, height, vk_format, cuda_image)) = slot_info else {
            return make_ack(
                req,
                PRESENT_ACK_STATUS_SURFACE_NOT_FOUND,
                queue_depth,
                target_refresh_mhz,
                ack_reserved,
            );
        };

        let Some(image) = cuda_image else {
            self.frames_fallback_staging.fetch_add(1, Ordering::Relaxed);
            return make_ack(
                req,
                PRESENT_ACK_STATUS_FALLBACK_STAGING,
                queue_depth,
                target_refresh_mhz,
                ack_reserved,
            );
        };

        // If this surface previously timed out / aborted (e.g. guest GPU OOM), do not push more
        // doomed zero-copy handles; force-signal the timeline and instruct fallback staging.
        if surface_aborted.load(Ordering::Acquire) {
            if let Some(ref sem) = cuda_sem {
                let target = req.wait_timeline_value.max(req.signal_timeline_value);
                let _ = sem.force_signal_on_recovery_stream(target);
            }
            self.frames_fallback_staging.fetch_add(1, Ordering::Relaxed);
            return make_ack(
                req,
                PRESENT_ACK_STATUS_FALLBACK_STAGING,
                queue_depth,
                target_refresh_mhz,
                ack_reserved,
            );
        }

        let has_viewer = host_state.is_some_and(|st| st.has_active_viewer(&vm_id));
        if !has_viewer {
            if let Some(ref sem) = cuda_sem {
                if let Err(e) =
                    sem.passthrough_async(req.wait_timeline_value, req.signal_timeline_value)
                {
                    warn!("Helios HPRS 0-viewer GPU passthrough failed: {e}");
                    self.frames_fallback_staging.fetch_add(1, Ordering::Relaxed);
                    return make_ack(
                        req,
                        PRESENT_ACK_STATUS_FALLBACK_STAGING,
                        queue_depth,
                        target_refresh_mhz,
                        ack_reserved,
                    );
                }
            }
            self.frames_zero_copy.fetch_add(1, Ordering::Relaxed);
            self.frames_zero_viewer_passthrough
                .fetch_add(1, Ordering::Relaxed);
            let elapsed_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
            self.last_encode_us.store(elapsed_us, Ordering::Relaxed);
            return make_ack(
                req,
                PRESENT_ACK_STATUS_OK,
                queue_depth,
                target_refresh_mhz,
                ack_reserved,
            );
        }

        // Active viewer(s): hand off an RAII GpuFrameHandle into the VM's ExternalFrameSlot.
        let handle = Arc::new(GpuFrameHandle::new_cuda(
            image,
            cuda_sem,
            key,
            width,
            height,
            vk_format,
            gpu_index,
            req.wait_timeline_value,
            req.signal_timeline_value,
            surface_aborted,
            surface_timeouts,
        ));
        let force_idr = (req.flags & PRESENT_FLAG_FORCE_IDR) != 0;
        if let Some(st) = host_state {
            st.vm_frame_slot(&vm_id)
                .push_hprs_gpu_frame(handle, force_idr);
        }

        self.frames_zero_copy.fetch_add(1, Ordering::Relaxed);
        let elapsed_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
        self.last_encode_us.store(elapsed_us, Ordering::Relaxed);
        make_ack(
            req,
            PRESENT_ACK_STATUS_OK,
            queue_depth,
            target_refresh_mhz,
            ack_reserved,
        )
    }

    pub fn telemetry(&self) -> HeliosPresentTelemetry {
        #[cfg(unix)]
        let (active_surfaces, zero_copy_surfaces) = {
            let guard = self.surfaces.lock().unwrap_or_else(|p| p.into_inner());
            let active = guard.len();
            let zc = guard
                .values()
                .filter(|s| s.slots.values().any(|sl| sl.cuda_image.is_some()))
                .count();
            (active, zc)
        };
        #[cfg(not(unix))]
        let (active_surfaces, zero_copy_surfaces) = (0, 0);

        let dims = self.cursor_dims.load(Ordering::Acquire);
        HeliosPresentTelemetry {
            active_surfaces,
            zero_copy_surfaces,
            frames_presented: self.frames_presented.load(Ordering::Relaxed),
            frames_zero_copy: self.frames_zero_copy.load(Ordering::Relaxed),
            frames_fallback_staging: self.frames_fallback_staging.load(Ordering::Relaxed),
            frames_zero_viewer_passthrough: self
                .frames_zero_viewer_passthrough
                .load(Ordering::Relaxed),
            demote_desktop_events: self.demote_desktop_events.load(Ordering::Relaxed),
            cursor_updates: self.cursor_updates.load(Ordering::Relaxed),
            cursor_visible: self.cursor_visible.load(Ordering::Acquire),
            cursor_width: (dims >> 16) as u16,
            cursor_height: (dims & 0xFFFF) as u16,
            last_encode_us: self.last_encode_us.load(Ordering::Relaxed),
            in_flight_presents: self.in_flight_presents.load(Ordering::Relaxed),
        }
    }
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::helios_present::wire::{
        SetCursorHeader, CURSOR_FLAG_VISIBLE, HPRS_MSG_PRESENT_SLOT, HPRS_MSG_SET_CURSOR,
        MAX_HPRS_CURSOR_DIM,
    };

    #[test]
    fn registry_unknown_surface_demote_and_cursor_telemetry() {
        let reg = HeliosPresentRegistry::new();
        let t0 = reg.telemetry();
        assert_eq!(t0.active_surfaces, 0);
        assert_eq!(t0.zero_copy_surfaces, 0);
        assert_eq!(t0.frames_presented, 0);
        assert_eq!(t0.cursor_updates, 0);
        assert!(now_ns() > 0);

        // Presenting on an unregistered surface returns SURFACE_NOT_FOUND
        let ps = PresentSlot {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_PRESENT_SLOT,
            flags: 0,
            vm_id_hash: 0xDEAD,
            surface_id: 42,
            image_index: 0,
            reserved: 0,
            wait_timeline_value: 1,
            signal_timeline_value: 2,
            present_id: 7,
            guest_submit_ns: 100,
        };
        let ack = reg.handle_present_slot(&ps, None, None);
        assert_eq!(ack.magic, HELIOS_PRESENT_MAGIC);
        assert_eq!(ack.msg_type, HPRS_MSG_PRESENT_ACK);
        assert_eq!(ack.status, PRESENT_ACK_STATUS_SURFACE_NOT_FOUND);
        assert_eq!(ack.surface_id, 42);
        assert_eq!(ack.present_id, 7);

        // Unregister on missing surface is a safe no-op
        reg.unregister_surface_for_client(0xDEAD, 42, Some(1), None);

        // SetCursor on unregistered surface is ignored
        let cur_hdr = SetCursorHeader {
            magic: HELIOS_PRESENT_MAGIC,
            msg_type: HPRS_MSG_SET_CURSOR,
            flags: CURSOR_FLAG_VISIBLE,
            vm_id_hash: 0xDEAD,
            surface_id: 42,
            width: 2,
            height: 2,
            hotspot_x: 1,
            hotspot_y: 1,
        };
        reg.handle_set_cursor(&cur_hdr, &[0xFF; 16], None);
        assert_eq!(reg.telemetry().cursor_updates, 0);

        // Register a mock surface entry so SetCursor updates telemetry
        #[cfg(unix)]
        {
            reg.surfaces.lock().unwrap().insert(
                (0xDEAD, 42),
                RegisteredSurface {
                    vm_id: "vm-cursor-test".into(),
                    owner_client_id: 1,
                    gpu_index: 0,
                    slots: HashMap::new(),
                    _timeline_sem_fd: None,
                    cuda_sem: None,
                    aborted: Arc::new(AtomicBool::new(false)),
                    consecutive_timeouts: Arc::new(AtomicU32::new(0)),
                    max_timeline_value: 0,
                },
            );
            reg.handle_set_cursor(&cur_hdr, &[0xFF; 16], None);
            let t1 = reg.telemetry();
            assert_eq!(t1.cursor_updates, 1);
            assert!(t1.cursor_visible);
            assert_eq!((t1.cursor_width, t1.cursor_height), (2, 2));

            // Mismatched RGBA payload length is rejected without incrementing cursor_updates
            reg.handle_set_cursor(&cur_hdr, &[0xFF; 8], None);
            assert_eq!(reg.telemetry().cursor_updates, 1);

            // Oversized cursor (> MAX_HPRS_CURSOR_DIM) hides cursor cleanly
            let mut bad_cur = cur_hdr;
            bad_cur.width = MAX_HPRS_CURSOR_DIM + 1;
            reg.handle_set_cursor(&bad_cur, &[], None);
            let t2 = reg.telemetry();
            assert_eq!(t2.cursor_updates, 2);
            assert!(!t2.cursor_visible);

            // Explicit hidden cursor updates telemetry
            let mut hide_cur = cur_hdr;
            hide_cur.flags = 0;
            hide_cur.width = 0;
            hide_cur.height = 0;
            reg.handle_set_cursor(&hide_cur, &[], None);
            let t3 = reg.telemetry();
            assert_eq!(t3.cursor_updates, 3);
            assert!(!t3.cursor_visible);

            // Unregister removes the surface
            assert!(reg.unregister_surface_for_client(0xDEAD, 42, Some(1), None));
            assert_eq!(reg.telemetry().active_surfaces, 0);
        }
    }
}
