//! Production vfio-user callback/worker split.
//!
//! The vfio-user crate invokes every [`ServerBackend`] method on one socket thread while QEMU has
//! the guest vCPU stopped in a non-posted MMIO access. GPU replay, broker throttling and fence waits
//! therefore cannot run in a doorbell callback. This wrapper keeps the PCI/config/register surface
//! on that callback thread and moves the existing [`InfinigpuBackend`] execution engine — including
//! its `DmaTable`, resource state, scheduler ticket, GPU and presenter — to one per-VM worker.
//!
//! A doorbell sets one bit per context and posts a single latest-wins wake token. Only the token is
//! coalesced: descriptors remain in the guest's bounded SPSC ring and the worker drains them FIFO,
//! so resource lifecycle commands and 3D submissions are never dropped as though they were display
//! frames. DMA map/unmap, reset and legacy-ring operations use a reliable control channel with an
//! acknowledgement. The socket server is serial, so a synchronous lifecycle command also forms the
//! required barrier against all earlier doorbells. MSI-X and retired-register mirrors are shared
//! independently of the worker, making completion polling a non-blocking atomic read.

use super::*;
use std::array;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

struct AsyncRegisters {
    global_status: AtomicU32,
    ring_base: [AtomicU64; NUM_CONTEXTS],
    ring_index: [AtomicU64; NUM_CONTEXTS],
    ring_cap: [AtomicU32; NUM_CONTEXTS],
    ring_retired: [AtomicU64; NUM_CONTEXTS],
}

impl AsyncRegisters {
    fn from_engine(engine: &InfinigpuBackend) -> Self {
        Self {
            global_status: AtomicU32::new(engine.global_status),
            ring_base: array::from_fn(|ctx| AtomicU64::new(engine.ring_base[ctx])),
            ring_index: array::from_fn(|ctx| AtomicU64::new(engine.ring_index[ctx])),
            ring_cap: array::from_fn(|ctx| AtomicU32::new(engine.ring_cap[ctx])),
            ring_retired: array::from_fn(|ctx| AtomicU64::new(engine.ring_retired[ctx])),
        }
    }

    fn clear_rings(&self) {
        for ctx in 0..NUM_CONTEXTS {
            self.ring_base[ctx].store(0, Ordering::Release);
            self.ring_index[ctx].store(0, Ordering::Release);
            self.ring_cap[ctx].store(0, Ordering::Release);
            self.ring_retired[ctx].store(0, Ordering::Release);
        }
    }

    fn load_into(&self, engine: &mut InfinigpuBackend) {
        for ctx in 0..NUM_CONTEXTS {
            engine.ring_base[ctx] = self.ring_base[ctx].load(Ordering::Acquire);
            engine.ring_index[ctx] = self.ring_index[ctx].load(Ordering::Acquire);
            engine.ring_cap[ctx] = self.ring_cap[ctx].load(Ordering::Acquire);
        }
    }

    fn publish_from(&self, engine: &InfinigpuBackend, ctx: usize) {
        self.ring_retired[ctx].store(engine.ring_retired[ctx], Ordering::Release);
        self.global_status
            .store(engine.global_status, Ordering::Release);
    }
}

struct SharedIrqs {
    vectors: Mutex<Vec<Option<File>>>,
}

struct WorkerShared {
    regs: Arc<AsyncRegisters>,
    irqs: Arc<SharedIrqs>,
    pending_contexts: Arc<AtomicU64>,
    alive: Arc<AtomicBool>,
}

struct WorkerAlive(Arc<AtomicBool>);

impl Drop for WorkerAlive {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl SharedIrqs {
    fn new(vectors: Vec<Option<File>>) -> Self {
        Self {
            vectors: Mutex::new(vectors),
        }
    }

    fn raise(&self, vector: usize) {
        if let Some(Some(fd)) = self
            .vectors
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(vector)
        {
            let _ = fd.write_all(&1u64.to_le_bytes());
        }
    }

    fn set(&self, start: u32, count: u32, flags: u32, fds: Vec<File>) {
        let mut vectors = self.vectors.lock().unwrap_or_else(|e| e.into_inner());
        if flags & (VFIO_IRQ_SET_DATA_EVENTFD | VFIO_IRQ_SET_ACTION_TRIGGER) != 0 && !fds.is_empty()
        {
            for (i, fd) in fds.into_iter().enumerate() {
                if let Some(slot) = vectors.get_mut(start as usize + i) {
                    *slot = Some(fd);
                }
            }
        } else {
            for vector in start..start.saturating_add(count) {
                if let Some(slot) = vectors.get_mut(vector as usize) {
                    *slot = None;
                }
            }
        }
    }
}

enum WorkerControl {
    Admit {
        global_ctrl: u32,
        ack: SyncSender<io::Result<()>>,
    },
    DmaMap {
        flags: DmaMapFlags,
        offset: u64,
        address: u64,
        size: u64,
        fd: Option<File>,
        ack: SyncSender<io::Result<()>>,
    },
    DmaUnmap {
        flags: DmaUnmapFlags,
        address: u64,
        size: u64,
        ack: SyncSender<io::Result<()>>,
    },
    Reset {
        ack: SyncSender<io::Result<()>>,
    },
    /// The ABI-0 bring-up ring promises synchronous retirement. It is not the negotiated
    /// POLL_SUBMIT path, but retaining its blocking semantics keeps old guests and the probe-time
    /// KMS self-test correct while every real multi-descriptor ring is asynchronous.
    LegacyDoorbell {
        ctx: usize,
        ack: SyncSender<io::Result<()>>,
    },
    Shutdown,
}

/// The object passed to `vfio_user::Server::run` in production.
pub(super) struct AsyncInfinigpuBackend {
    config: Vec<u8>,
    irqs: Arc<SharedIrqs>,
    regs: Arc<AsyncRegisters>,
    global_ctrl: u32,
    irq_mask: u32,
    cursor_plane_enabled: bool,
    pending_contexts: Arc<AtomicU64>,
    wake: mailbox::Sender<()>,
    controls: mpsc::Sender<WorkerControl>,
    alive: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl AsyncInfinigpuBackend {
    pub(super) fn new(engine: InfinigpuBackend) -> io::Result<Self> {
        Self::new_inner(engine, None)
    }

    fn new_inner(
        mut engine: InfinigpuBackend,
        #[cfg(test)] before_drain: Option<Arc<dyn Fn() + Send + Sync>>,
        #[cfg(not(test))] _before_drain: Option<()>,
    ) -> io::Result<Self> {
        let config = std::mem::take(&mut engine.config);
        let irqs = Arc::new(SharedIrqs::new(std::mem::take(&mut engine.msix)));
        let regs = Arc::new(AsyncRegisters::from_engine(&engine));
        let cursor_plane_enabled = engine.cursor_plane_enabled;
        let global_ctrl = engine.global_ctrl;
        let irq_mask = engine.irq_mask;
        let pending_contexts = Arc::new(AtomicU64::new(0));
        let (wake, wake_rx) = mailbox::mailbox::<()>();
        let (controls, control_rx) = mpsc::channel();
        let alive = Arc::new(AtomicBool::new(true));

        let worker_shared = WorkerShared {
            regs: Arc::clone(&regs),
            irqs: Arc::clone(&irqs),
            pending_contexts: Arc::clone(&pending_contexts),
            alive: Arc::clone(&alive),
        };
        #[cfg(test)]
        let worker_before_drain = before_drain;
        let worker = thread::Builder::new()
            .name(format!("infinigpu-vm-{}", engine.vm_config.vm_id))
            .spawn(move || {
                run_worker(
                    engine,
                    worker_shared,
                    wake_rx,
                    control_rx,
                    #[cfg(test)]
                    worker_before_drain,
                )
            })?;

        Ok(Self {
            config,
            irqs,
            regs,
            global_ctrl,
            irq_mask,
            cursor_plane_enabled,
            pending_contexts,
            wake,
            controls,
            alive,
            worker: Some(worker),
        })
    }

    #[cfg(test)]
    fn with_before_drain(
        engine: InfinigpuBackend,
        before_drain: Arc<dyn Fn() + Send + Sync>,
    ) -> io::Result<Self> {
        Self::new_inner(engine, Some(before_drain))
    }

    fn wake_worker(&self) -> io::Result<()> {
        if !self.alive.load(Ordering::Acquire) {
            self.regs
                .global_status
                .fetch_or(regs::global_status::FATAL, Ordering::AcqRel);
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "infinigpu execution worker stopped",
            ));
        }
        // Replacing an existing unit token is intentional: pending_contexts contains the durable
        // bitset, so the mailbox token is only a bounded wakeup edge.
        let _ = self.wake.post(());
        Ok(())
    }

    fn control(
        &self,
        build: impl FnOnce(SyncSender<io::Result<()>>) -> WorkerControl,
    ) -> io::Result<()> {
        if !self.alive.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "infinigpu execution worker stopped",
            ));
        }
        let (ack_tx, ack_rx) = mpsc::sync_channel(0);
        self.controls.send(build(ack_tx)).map_err(|_| {
            io::Error::new(io::ErrorKind::BrokenPipe, "worker control channel closed")
        })?;
        self.wake_worker()?;
        ack_rx
            .recv()
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "worker exited before ack"))?
    }

    fn ctx_block(off: u64) -> Option<(usize, u64)> {
        InfinigpuBackend::ctx_block(off)
    }

    fn bar0_read_u32(&self, off: u64) -> u32 {
        use regs::ctrl::*;

        if let Some((ctx, field)) = Self::ctx_block(off) {
            return match field {
                CMD_RING_BASE_LO => self.regs.ring_base[ctx].load(Ordering::Acquire) as u32,
                CMD_RING_BASE_HI => (self.regs.ring_base[ctx].load(Ordering::Acquire) >> 32) as u32,
                CMD_RING_SIZE => self.regs.ring_cap[ctx].load(Ordering::Acquire),
                CMD_RING_RETIRED_LO => self.regs.ring_retired[ctx].load(Ordering::Acquire) as u32,
                CMD_RING_RETIRED_HI => {
                    (self.regs.ring_retired[ctx].load(Ordering::Acquire) >> 32) as u32
                }
                CMD_RING_INDEX_LO => self.regs.ring_index[ctx].load(Ordering::Acquire) as u32,
                CMD_RING_INDEX_HI => {
                    (self.regs.ring_index[ctx].load(Ordering::Acquire) >> 32) as u32
                }
                _ => 0,
            };
        }

        match off {
            DEV_MAGIC => infinigpu_abi::DEV_MAGIC,
            ABI_VERSION => infinigpu_abi::abi_version(),
            DEV_CAPS if self.cursor_plane_enabled => regs::PHASE2_DEV_CAPS,
            DEV_CAPS => regs::PHASE1_DEV_CAPS,
            NUM_CONTEXTS => super::NUM_CONTEXTS as u32,
            MAX_RING_ENTRIES => 256,
            BAR2_APERTURE_MB => 0,
            GLOBAL_CTRL => self.global_ctrl,
            GLOBAL_STATUS => self.regs.global_status.load(Ordering::Acquire),
            IRQ_MASK => self.irq_mask,
            CMD_RING0_RETIRED_LO => self.regs.ring_retired[0].load(Ordering::Acquire) as u32,
            CMD_RING0_RETIRED_HI => {
                (self.regs.ring_retired[0].load(Ordering::Acquire) >> 32) as u32
            }
            _ => 0,
        }
    }

    fn update_u64(word: &AtomicU64, high: bool, value: u32) {
        let mut old = word.load(Ordering::Acquire);
        loop {
            let new = if high {
                (old & 0xffff_ffff) | (u64::from(value) << 32)
            } else {
                (old & !0xffff_ffff) | u64::from(value)
            };
            match word.compare_exchange_weak(old, new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(actual) => old = actual,
            }
        }
    }

    fn bar0_write_u32(&mut self, off: u64, value: u32) -> io::Result<()> {
        use regs::ctrl::*;

        if (regs::doorbell::PAGE..regs::doorbell::PAGE + 0x1000).contains(&off) {
            if off == regs::doorbell::CTRL {
                self.irqs.raise(0);
            } else if off >= regs::doorbell::CMD_BASE {
                let ctx = ((off - regs::doorbell::CMD_BASE) / 4) as usize;
                if ctx < super::NUM_CONTEXTS {
                    if self.regs.ring_index[ctx].load(Ordering::Acquire) != 0 {
                        self.pending_contexts
                            .fetch_or(1u64 << ctx, Ordering::AcqRel);
                        self.wake_worker()?;
                    } else {
                        // Old single-descriptor ABI: preserve its explicit synchronous contract.
                        self.control(|ack| WorkerControl::LegacyDoorbell { ctx, ack })?;
                    }
                }
            }
            return Ok(());
        }

        if let Some((ctx, field)) = Self::ctx_block(off) {
            match field {
                CMD_RING_BASE_LO => Self::update_u64(&self.regs.ring_base[ctx], false, value),
                CMD_RING_BASE_HI => Self::update_u64(&self.regs.ring_base[ctx], true, value),
                CMD_RING_SIZE => self.regs.ring_cap[ctx].store(value, Ordering::Release),
                CMD_RING_INDEX_LO => Self::update_u64(&self.regs.ring_index[ctx], false, value),
                CMD_RING_INDEX_HI => Self::update_u64(&self.regs.ring_index[ctx], true, value),
                _ => {}
            }
            return Ok(());
        }

        match off {
            GLOBAL_CTRL => {
                self.global_ctrl = value;
                if value & regs::global_ctrl::DEVICE_ENABLE != 0 {
                    self.control(|ack| WorkerControl::Admit {
                        global_ctrl: value,
                        ack,
                    })?;
                }
            }
            DEVICE_RESET if value & 1 != 0 => self.reset_async()?,
            IRQ_MASK => self.irq_mask = value,
            _ => {}
        }
        Ok(())
    }

    fn read_bar0(&self, offset: u64, data: &mut [u8]) {
        let mut done = 0;
        while done < data.len() {
            let cur = offset + done as u64;
            let aligned = cur & !3;
            let within = (cur - aligned) as usize;
            let word = self.bar0_read_u32(aligned).to_le_bytes();
            let n = core::cmp::min(4 - within, data.len() - done);
            data[done..done + n].copy_from_slice(&word[within..within + n]);
            done += n;
        }
    }

    fn write_bar0(&mut self, offset: u64, data: &[u8]) -> io::Result<()> {
        let mut done = 0;
        while done < data.len() {
            let cur = offset + done as u64;
            let aligned = cur & !3;
            let within = (cur - aligned) as usize;
            let n = core::cmp::min(4 - within, data.len() - done);
            let mut word = self.bar0_read_u32(aligned).to_le_bytes();
            word[within..within + n].copy_from_slice(&data[done..done + n]);
            self.bar0_write_u32(aligned, u32::from_le_bytes(word))?;
            done += n;
        }
        Ok(())
    }

    fn reset_async(&mut self) -> io::Result<()> {
        // Make the reset generation invisible to future doorbells before waiting for the worker.
        // A batch already executing finishes before the reliable Reset command is acknowledged.
        self.pending_contexts.store(0, Ordering::Release);
        self.regs.clear_rings();
        self.global_ctrl = 0;
        self.control(|ack| WorkerControl::Reset { ack })
    }
}

impl Drop for AsyncInfinigpuBackend {
    fn drop(&mut self) {
        if self.worker.is_none() {
            return;
        }
        let _ = self.controls.send(WorkerControl::Shutdown);
        let _ = self.wake.post(());
        if let Some(worker) = self.worker.take() {
            if worker.join().is_err() {
                log::error!("infinigpu execution worker panicked during shutdown");
            }
        }
    }
}

impl ServerBackend for AsyncInfinigpuBackend {
    fn region_read(&mut self, region: u32, offset: u64, data: &mut [u8]) -> io::Result<()> {
        if region == VFIO_PCI_CONFIG_REGION_INDEX {
            for (i, byte) in data.iter_mut().enumerate() {
                *byte = self.config.get(offset as usize + i).copied().unwrap_or(0);
            }
            if offset == 0 && data.len() >= 4 {
                info!(
                    "config read @0x00 (PCI enumeration): {:#06x}:{:#06x}",
                    u16::from_le_bytes([data[0], data[1]]),
                    u16::from_le_bytes([data[2], data[3]])
                );
            }
        } else if region == VFIO_PCI_BAR0_REGION_INDEX {
            self.read_bar0(offset, data);
        } else {
            data.fill(0);
        }
        Ok(())
    }

    fn region_write(&mut self, region: u32, offset: u64, data: &[u8]) -> io::Result<()> {
        if region == VFIO_PCI_CONFIG_REGION_INDEX {
            for (i, byte) in data.iter().enumerate() {
                if let Some(dst) = self.config.get_mut(offset as usize + i) {
                    *dst = *byte;
                }
            }
            Ok(())
        } else if region == VFIO_PCI_BAR0_REGION_INDEX {
            self.write_bar0(offset, data)
        } else {
            Ok(())
        }
    }

    fn dma_map(
        &mut self,
        flags: DmaMapFlags,
        offset: u64,
        address: u64,
        size: u64,
        fd: Option<File>,
    ) -> io::Result<()> {
        self.control(|ack| WorkerControl::DmaMap {
            flags,
            offset,
            address,
            size,
            fd,
            ack,
        })
    }

    fn dma_unmap(&mut self, flags: DmaUnmapFlags, address: u64, size: u64) -> io::Result<()> {
        self.control(|ack| WorkerControl::DmaUnmap {
            flags,
            address,
            size,
            ack,
        })
    }

    fn reset(&mut self) -> io::Result<()> {
        self.reset_async()
    }

    fn set_irqs(
        &mut self,
        index: u32,
        flags: u32,
        start: u32,
        count: u32,
        fds: Vec<File>,
    ) -> io::Result<()> {
        if index == VFIO_PCI_MSIX_IRQ_INDEX {
            self.irqs.set(start, count, flags, fds);
        }
        Ok(())
    }
}

fn run_worker(
    mut engine: InfinigpuBackend,
    shared: WorkerShared,
    wake: mailbox::Receiver<()>,
    controls: mpsc::Receiver<WorkerControl>,
    #[cfg(test)] before_drain: Option<Arc<dyn Fn() + Send + Sync>>,
) {
    let _alive = WorkerAlive(Arc::clone(&shared.alive));
    let mut shutdown = false;
    while !shutdown {
        let now = Instant::now();
        let woke = match engine.pending_cursor_wait(now) {
            Some(wait) => wake.recv_timeout(wait),
            None => wake.recv(),
        };
        if woke.is_none() && wake.is_closed() {
            break;
        }
        loop {
            let pending = shared.pending_contexts.swap(0, Ordering::AcqRel);
            if pending != 0 {
                #[cfg(test)]
                if let Some(hook) = &before_drain {
                    hook();
                }
                shared.regs.load_into(&mut engine);
                for ctx in 0..NUM_CONTEXTS {
                    if pending & (1u64 << ctx) == 0 || engine.ring_index[ctx] == 0 {
                        continue;
                    }
                    let before = engine.ring_retired[ctx];
                    engine.drain_ctx(ctx);
                    shared.regs.publish_from(&engine, ctx);
                    if engine.ring_retired[ctx] != before {
                        shared.irqs.raise(ctx + 1);
                    }
                }
            }

            // The vfio-user server is serial. Lifecycle commands sent after a doorbell therefore
            // arrive here only after its pending bit was published; processing controls after the
            // ring preserves DMA/reset ordering without putting those operations on the hot path.
            while let Ok(control) = controls.try_recv() {
                match control {
                    WorkerControl::Admit { global_ctrl, ack } => {
                        engine.global_ctrl = global_ctrl;
                        if global_ctrl & regs::global_ctrl::DEVICE_ENABLE != 0 {
                            engine.ensure_admitted();
                        }
                        shared
                            .regs
                            .global_status
                            .store(engine.global_status, Ordering::Release);
                        let _ = ack.send(Ok(()));
                    }
                    WorkerControl::DmaMap {
                        flags,
                        offset,
                        address,
                        size,
                        fd,
                        ack,
                    } => {
                        let result = engine.dma_map(flags, offset, address, size, fd);
                        let _ = ack.send(result);
                    }
                    WorkerControl::DmaUnmap {
                        flags,
                        address,
                        size,
                        ack,
                    } => {
                        let result = engine.dma_unmap(flags, address, size);
                        let _ = ack.send(result);
                    }
                    WorkerControl::Reset { ack } => {
                        engine.reset_state();
                        shared
                            .regs
                            .global_status
                            .store(engine.global_status, Ordering::Release);
                        for ctx in 0..NUM_CONTEXTS {
                            shared.regs.ring_retired[ctx]
                                .store(engine.ring_retired[ctx], Ordering::Release);
                        }
                        let _ = ack.send(Ok(()));
                    }
                    WorkerControl::LegacyDoorbell { ctx, ack } => {
                        shared.regs.load_into(&mut engine);
                        engine.process_ring(ctx);
                        shared.regs.publish_from(&engine, ctx);
                        shared.irqs.raise(ctx + 1);
                        let _ = ack.send(Ok(()));
                    }
                    WorkerControl::Shutdown => {
                        shutdown = true;
                        break;
                    }
                }
            }

            if shutdown || shared.pending_contexts.load(Ordering::Acquire) == 0 {
                break;
            }
        }
        if !shutdown {
            // Drain freshly signalled guest work before timer maintenance: a hide, DEFINE, or WARP
            // published at the deadline must supersede older coalesced state rather than be overtaken
            // by it. On a timeout there is no ring work, so this still delivers the final MOVE/DEFINE
            // without waiting for another doorbell.
            engine.service_pending_cursor(Instant::now());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infinigpu_abi::wire::Descriptor;
    use std::os::fd::FromRawFd;
    use std::time::{Duration, Instant};

    fn write_reg(backend: &mut AsyncInfinigpuBackend, off: u64, value: u32) {
        backend
            .region_write(VFIO_PCI_BAR0_REGION_INDEX, off, &value.to_le_bytes())
            .unwrap();
    }

    fn program_ring(
        backend: &mut AsyncInfinigpuBackend,
        ctx: usize,
        desc_iova: u64,
        index_iova: u64,
        cap: usize,
    ) {
        let block = regs::ctrl::CMD_RING_CFG + ctx as u64 * regs::CMD_RING_STRIDE;
        write_reg(
            backend,
            block + regs::ctrl::CMD_RING_BASE_LO,
            desc_iova as u32,
        );
        write_reg(
            backend,
            block + regs::ctrl::CMD_RING_BASE_HI,
            (desc_iova >> 32) as u32,
        );
        write_reg(backend, block + regs::ctrl::CMD_RING_SIZE, cap as u32);
        write_reg(
            backend,
            block + regs::ctrl::CMD_RING_INDEX_LO,
            index_iova as u32,
        );
        write_reg(
            backend,
            block + regs::ctrl::CMD_RING_INDEX_HI,
            (index_iova >> 32) as u32,
        );
    }

    #[test]
    fn real_ring_doorbell_returns_before_the_worker_executes() {
        const GUEST_BASE: u64 = 0xa000_0000;
        const SIZE: usize = 0x2000;
        const IDX_OFF: usize = 0;
        const DESC_OFF: usize = 0x40;
        const CAP: usize = 8;

        let fd = unsafe { libc::memfd_create(c"async-ring".as_ptr(), 0) };
        assert!(fd >= 0);
        assert_eq!(unsafe { libc::ftruncate(fd, SIZE as libc::off_t) }, 0);
        let ram = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        } as *mut u8;
        assert_ne!(ram as *mut libc::c_void, libc::MAP_FAILED);

        let ring = unsafe { drain::ring_over_shared(ram.add(IDX_OFF), ram.add(DESC_OFF), CAP) }
            .expect("ring");
        ring.push(Descriptor {
            msg_type: 0xffff_fffe,
            flags: 0,
            len: 0,
            data_offset: 0,
            seqno: 1,
            payload_addr: 0,
        })
        .unwrap();

        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let entered = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let hook = {
            let gate = Arc::clone(&gate);
            let entered = Arc::clone(&entered);
            Arc::new(move || {
                let (entered_lock, entered_cv) = &*entered;
                *entered_lock.lock().unwrap() = true;
                entered_cv.notify_all();
                let (gate_lock, gate_cv) = &*gate;
                let guard = gate_lock.lock().unwrap();
                let _ = gate_cv
                    .wait_timeout_while(guard, Duration::from_millis(250), |open| !*open)
                    .unwrap();
            }) as Arc<dyn Fn() + Send + Sync>
        };

        let engine = InfinigpuBackend::new();
        let mut backend = AsyncInfinigpuBackend::with_before_drain(engine, hook).unwrap();
        let file = unsafe { File::from_raw_fd(fd) };
        backend
            .dma_map(
                DmaMapFlags::READ_WRITE,
                0,
                GUEST_BASE,
                SIZE as u64,
                Some(file),
            )
            .unwrap();

        let desc = GUEST_BASE + DESC_OFF as u64;
        let idx = GUEST_BASE + IDX_OFF as u64;
        program_ring(&mut backend, 0, desc, idx, CAP);

        let started = Instant::now();
        write_reg(&mut backend, regs::doorbell::CMD_BASE, 1);
        assert!(
            started.elapsed() < Duration::from_millis(50),
            "the vfio-user callback waited for the deliberately blocked worker"
        );

        let (entered_lock, entered_cv) = &*entered;
        let entered_guard = entered_lock.lock().unwrap();
        let (entered_guard, timeout) = entered_cv
            .wait_timeout_while(entered_guard, Duration::from_secs(1), |seen| !*seen)
            .unwrap();
        assert!(
            *entered_guard && !timeout.timed_out(),
            "worker never reached the drain hook"
        );
        assert_eq!(
            ring.retired(),
            0,
            "work retired while the worker was blocked"
        );

        let (gate_lock, gate_cv) = &*gate;
        *gate_lock.lock().unwrap() = true;
        gate_cv.notify_all();
        let deadline = Instant::now() + Duration::from_secs(1);
        while ring.retired() != 1 {
            assert!(
                Instant::now() < deadline,
                "worker did not retire the descriptor"
            );
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(backend.bar0_read_u32(regs::ctrl::CMD_RING0_RETIRED_LO), 1);

        drop(backend);
        unsafe { libc::munmap(ram as *mut libc::c_void, SIZE) };
    }

    /// The mailbox is allowed to replace wake tokens, but never ring contents. Hold the worker
    /// before its first drain, publish more work on two contexts, then issue many doorbells while
    /// that one wake token is already outstanding. Both FIFO rings must drain completely and expose
    /// their independent highest seqnos through the shared page and BAR mirrors.
    #[test]
    fn coalesced_wakes_drain_all_descriptors_across_contexts() {
        const GUEST_BASE: u64 = 0xb000_0000;
        const SIZE: usize = 0x4000;
        const CAP: usize = 8;
        const IDX0_OFF: usize = 0;
        const DESC0_OFF: usize = 0x40;
        const IDX1_OFF: usize = 0x1000;
        const DESC1_OFF: usize = 0x1040;

        let fd = unsafe { libc::memfd_create(c"async-multiring".as_ptr(), 0) };
        assert!(fd >= 0);
        assert_eq!(unsafe { libc::ftruncate(fd, SIZE as libc::off_t) }, 0);
        let ram = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        } as *mut u8;
        assert_ne!(ram as *mut libc::c_void, libc::MAP_FAILED);

        let ring0 = unsafe { drain::ring_over_shared(ram.add(IDX0_OFF), ram.add(DESC0_OFF), CAP) }
            .expect("context-0 ring");
        let ring1 = unsafe { drain::ring_over_shared(ram.add(IDX1_OFF), ram.add(DESC1_OFF), CAP) }
            .expect("context-1 ring");
        let desc = |seqno| Descriptor {
            msg_type: 0xffff_fffe,
            flags: 0,
            len: 0,
            data_offset: 0,
            seqno,
            payload_addr: 0,
        };
        ring0.push(desc(1)).unwrap();

        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let entered = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let hook = {
            let gate = Arc::clone(&gate);
            let entered = Arc::clone(&entered);
            Arc::new(move || {
                let (entered_lock, entered_cv) = &*entered;
                *entered_lock.lock().unwrap() = true;
                entered_cv.notify_all();
                let (gate_lock, gate_cv) = &*gate;
                let guard = gate_lock.lock().unwrap();
                let _ = gate_cv
                    .wait_timeout_while(guard, Duration::from_secs(2), |open| !*open)
                    .unwrap();
            }) as Arc<dyn Fn() + Send + Sync>
        };

        let engine = InfinigpuBackend::new();
        let mut backend = AsyncInfinigpuBackend::with_before_drain(engine, hook).unwrap();
        let file = unsafe { File::from_raw_fd(fd) };
        backend
            .dma_map(
                DmaMapFlags::READ_WRITE,
                0,
                GUEST_BASE,
                SIZE as u64,
                Some(file),
            )
            .unwrap();
        program_ring(
            &mut backend,
            0,
            GUEST_BASE + DESC0_OFF as u64,
            GUEST_BASE + IDX0_OFF as u64,
            CAP,
        );
        program_ring(
            &mut backend,
            1,
            GUEST_BASE + DESC1_OFF as u64,
            GUEST_BASE + IDX1_OFF as u64,
            CAP,
        );

        write_reg(&mut backend, regs::doorbell::CMD_BASE, 1);
        let (entered_lock, entered_cv) = &*entered;
        let entered_guard = entered_lock.lock().unwrap();
        let (entered_guard, timeout) = entered_cv
            .wait_timeout_while(entered_guard, Duration::from_secs(1), |seen| !*seen)
            .unwrap();
        assert!(*entered_guard && !timeout.timed_out());
        drop(entered_guard);

        // Publish after the first doorbell was consumed. The subsequent storm collapses to at most
        // one mailbox token, while the context bitset and the SPSC tails remain durable.
        for seqno in 2..=8 {
            ring0.push(desc(seqno)).unwrap();
        }
        for seqno in 101..=106 {
            ring1.push(desc(seqno)).unwrap();
        }
        let storm_started = Instant::now();
        for _ in 0..64 {
            write_reg(&mut backend, regs::doorbell::CMD_BASE, 1);
            write_reg(&mut backend, regs::doorbell::CMD_BASE + 4, 1);
        }
        assert!(
            storm_started.elapsed() < Duration::from_millis(100),
            "doorbell storm blocked on the execution worker"
        );
        assert_eq!(ring0.retired(), 0);
        assert_eq!(ring1.retired(), 0);

        let (gate_lock, gate_cv) = &*gate;
        *gate_lock.lock().unwrap() = true;
        gate_cv.notify_all();
        let deadline = Instant::now() + Duration::from_secs(2);
        while ring0.retired() != 8 || ring1.retired() != 106 {
            assert!(Instant::now() < deadline, "coalesced work did not retire");
            thread::sleep(Duration::from_millis(1));
        }
        assert!(ring0.is_empty());
        assert!(ring1.is_empty());
        assert_eq!(
            backend.bar0_read_u32(regs::ctrl::CMD_RING_CFG + regs::ctrl::CMD_RING_RETIRED_LO),
            8
        );
        assert_eq!(
            backend.bar0_read_u32(
                regs::ctrl::CMD_RING_CFG + regs::CMD_RING_STRIDE + regs::ctrl::CMD_RING_RETIRED_LO
            ),
            106
        );

        drop(backend);
        unsafe { libc::munmap(ram as *mut libc::c_void, SIZE) };
    }

    /// A008 hardware certificate: the production wrapper must return the trapped doorbell while its
    /// worker is deliberately unable to begin, then execute a real 1080p Vulkan graphics workload,
    /// DMA-write its pixels and publish the fence only after GPU completion. Run on the target host
    /// with `--ignored --exact async_backend::tests::async_ring_executes_vulkan_after_callback`.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn async_ring_executes_vulkan_after_callback() {
        use infinigpu_abi::wire::{encoding, msg_type, vk_op, SubmitCmd, VulkanWorkload};
        use zerocopy::IntoBytes;

        const GUEST_BASE: u64 = 0xc000_0000;
        const IDX_OFF: usize = 0;
        const DESC_OFF: usize = 0x40;
        const PAY_OFF: usize = 0x400;
        const SCAN_OFF: usize = 0x2000;
        const CAP: usize = 8;
        const SEQNO: u64 = 7;
        const WIDTH: u32 = 1920;
        const HEIGHT: u32 = 1080;
        let frame_bytes = WIDTH as usize * HEIGHT as usize * 4;
        let size = SCAN_OFF + frame_bytes + 0x1000;

        let fd = unsafe { libc::memfd_create(c"async-vulkan-gate".as_ptr(), 0) };
        assert!(fd >= 0);
        assert_eq!(unsafe { libc::ftruncate(fd, size as libc::off_t) }, 0);
        let ram = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        } as *mut u8;
        assert_ne!(ram as *mut libc::c_void, libc::MAP_FAILED);
        unsafe { std::ptr::write_bytes(ram.add(SCAN_OFF), 0xa5, frame_bytes) };

        let workload = VulkanWorkload {
            op: vk_op::TRIANGLE,
            width: WIDTH,
            height: HEIGHT,
            color_format: 0,
            bg: [0.02, 0.02, 0.05, 1.0],
            scanout_addr: GUEST_BASE + SCAN_OFF as u64,
        };
        let submit = SubmitCmd {
            ctx_id: 0,
            encoding: encoding::VULKAN_VENUSLIKE,
            payload_len: core::mem::size_of::<VulkanWorkload>() as u32,
            flags: 0,
            seqno: SEQNO,
            in_fence: 0,
            out_fence: SEQNO,
        };
        let payload_len = submit.as_bytes().len() + workload.as_bytes().len();
        unsafe {
            std::ptr::copy_nonoverlapping(
                submit.as_bytes().as_ptr(),
                ram.add(PAY_OFF),
                submit.as_bytes().len(),
            );
            std::ptr::copy_nonoverlapping(
                workload.as_bytes().as_ptr(),
                ram.add(PAY_OFF + submit.as_bytes().len()),
                workload.as_bytes().len(),
            );
        }
        let ring = unsafe { drain::ring_over_shared(ram.add(IDX_OFF), ram.add(DESC_OFF), CAP) }
            .expect("hardware-gate ring");
        ring.push(Descriptor {
            msg_type: msg_type::SUBMIT_CMD,
            flags: 0,
            len: payload_len as u32,
            data_offset: (PAY_OFF - DESC_OFF) as u32,
            seqno: SEQNO,
            payload_addr: 0,
        })
        .unwrap();

        let engine = InfinigpuBackend::new();
        let Some(device_name) = engine.shared_gpu.device_name() else {
            eprintln!("skipping A008 hardware gate: no Vulkan GPU");
            unsafe {
                libc::munmap(ram as *mut libc::c_void, size);
                libc::close(fd);
            }
            return;
        };
        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let entered = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let hook = {
            let gate = Arc::clone(&gate);
            let entered = Arc::clone(&entered);
            Arc::new(move || {
                let (entered_lock, entered_cv) = &*entered;
                *entered_lock.lock().unwrap() = true;
                entered_cv.notify_all();
                let (gate_lock, gate_cv) = &*gate;
                let guard = gate_lock.lock().unwrap();
                let _ = gate_cv
                    .wait_timeout_while(guard, Duration::from_secs(5), |open| !*open)
                    .unwrap();
            }) as Arc<dyn Fn() + Send + Sync>
        };

        let mut backend = AsyncInfinigpuBackend::with_before_drain(engine, hook).unwrap();
        let file = unsafe { File::from_raw_fd(fd) };
        backend
            .dma_map(
                DmaMapFlags::READ_WRITE,
                0,
                GUEST_BASE,
                size as u64,
                Some(file),
            )
            .unwrap();
        program_ring(
            &mut backend,
            0,
            GUEST_BASE + DESC_OFF as u64,
            GUEST_BASE + IDX_OFF as u64,
            CAP,
        );

        let callback_started = Instant::now();
        write_reg(&mut backend, regs::doorbell::CMD_BASE, 1);
        let callback_elapsed = callback_started.elapsed();
        assert!(
            callback_elapsed < Duration::from_millis(10),
            "trapped doorbell took {:?} while the worker was blocked",
            callback_elapsed
        );
        let (entered_lock, entered_cv) = &*entered;
        let entered_guard = entered_lock.lock().unwrap();
        let (entered_guard, timeout) = entered_cv
            .wait_timeout_while(entered_guard, Duration::from_secs(1), |seen| !*seen)
            .unwrap();
        assert!(*entered_guard && !timeout.timed_out());
        drop(entered_guard);
        assert_eq!(ring.retired(), 0, "fence retired before GPU execution");

        let execution_started = Instant::now();
        let (gate_lock, gate_cv) = &*gate;
        *gate_lock.lock().unwrap() = true;
        gate_cv.notify_all();
        let deadline = Instant::now() + Duration::from_secs(5);
        while ring.retired() != SEQNO {
            assert!(Instant::now() < deadline, "Vulkan fence did not retire");
            thread::sleep(Duration::from_millis(1));
        }
        let execution_elapsed = execution_started.elapsed();
        assert!(ring.is_empty());
        assert_eq!(
            backend.bar0_read_u32(regs::ctrl::CMD_RING_CFG + regs::ctrl::CMD_RING_RETIRED_LO),
            SEQNO as u32
        );

        let pixels = unsafe { std::slice::from_raw_parts(ram.add(SCAN_OFF), frame_bytes) };
        let lit_pixels = pixels
            .chunks_exact(4)
            .filter(|p| u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2]) > 96)
            .count();
        assert!(
            lit_pixels > 0,
            "real Vulkan triangle produced no lit scanout pixels"
        );
        assert!(
            pixels.iter().any(|&byte| byte != 0xa5),
            "GPU never replaced the scanout sentinel"
        );
        eprintln!(
            "A008 hardware gate: gpu={device_name:?} callback={} us, 1080p GPU+DMA+fence={} us, lit_pixels={lit_pixels}",
            callback_elapsed.as_micros(),
            execution_elapsed.as_micros()
        );

        drop(backend);
        unsafe { libc::munmap(ram as *mut libc::c_void, size) };
    }
}
