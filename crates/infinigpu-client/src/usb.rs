use crate::protocol::ClientWriter;

/// Metadata for a locally connected USB device.
#[derive(Debug, Clone)]
pub struct UsbDeviceInfo {
    pub bus: u8,
    pub address: u8,
    pub vendor_id: u16,
    pub product_id: u16,
    pub device_class: u8,
    pub manufacturer: Option<String>,
    pub product: Option<String>,
}

impl UsbDeviceInfo {
    pub fn vid_pid_string(&self) -> String {
        format!("{:04x}:{:04x}", self.vendor_id, self.product_id)
    }

    pub fn display_name(&self) -> String {
        match (&self.manufacturer, &self.product) {
            (Some(m), Some(p)) if !m.is_empty() && !p.is_empty() => format!("{m} {p}"),
            (Some(m), _) if !m.is_empty() => m.clone(),
            (_, Some(p)) if !p.is_empty() => p.clone(),
            _ => format!("USB Device {:04x}:{:04x}", self.vendor_id, self.product_id),
        }
    }

    pub fn class_name(&self) -> &'static str {
        match self.device_class {
            0x00 => "Per-Interface",
            0x01 => "Audio",
            0x02 => "Communications",
            0x03 => "HID",
            0x05 => "Physical",
            0x06 => "Image",
            0x07 => "Printer",
            0x08 => "Mass Storage",
            0x09 => "Hub",
            0x0a => "CDC-Data",
            0x0b => "Smart Card",
            0x0e => "Video",
            0x10 => "Audio/Video",
            0x11 => "Billboard",
            0xdc => "Diagnostic",
            0xe0 => "Wireless",
            0xef => "Miscellaneous",
            0xfe => "Application",
            0xff => "Vendor-Specific",
            _ => "Unknown",
        }
    }
}

/// Parses a `VID:PID` hexadecimal string such as `"045e:02ea"` or `"0x045e:0x02ea"`.
pub fn parse_vid_pid(raw: &str) -> Result<(u16, u16), String> {
    let (vid_str, pid_str) = raw
        .trim()
        .split_once(':')
        .ok_or_else(|| format!("expected VID:PID hex format (e.g. 045e:02ea), got '{raw}'"))?;
    let vid_hex = vid_str
        .trim()
        .strip_prefix("0x")
        .or_else(|| vid_str.trim().strip_prefix("0X"))
        .unwrap_or(vid_str.trim());
    let pid_hex = pid_str
        .trim()
        .strip_prefix("0x")
        .or_else(|| pid_str.trim().strip_prefix("0X"))
        .unwrap_or(pid_str.trim());
    let vid = u16::from_str_radix(vid_hex, 16)
        .map_err(|_| format!("invalid hex vendor ID '{vid_str}' in '{raw}'"))?;
    let pid = u16::from_str_radix(pid_hex, 16)
        .map_err(|_| format!("invalid hex product ID '{pid_str}' in '{raw}'"))?;
    Ok((vid, pid))
}

/// Hard safety cap on queued incoming `usbredir` bytes per USB slot (8 MiB).
/// We never drop mid-stream `usbredir` bytes (which would corrupt `usbredirparser` framing);
/// if a stalled device ever exceeds this cap, the slot is cleanly detached instead.
pub(crate) const MAX_USB_READ_QUEUE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UsbQueueOverflow;

#[derive(Default)]
struct UsbRxQueueState {
    buf: std::collections::VecDeque<u8>,
    closed: bool,
    overflowed: bool,
}

/// Lossless bounded byte buffer feeding `usbredirhost`'s `cb_read_guest_data`.
/// Preserves exact byte stream framing and signals overflow cleanly so the caller
/// can detach the slot rather than corrupting parser framing with dropped chunks.
pub(crate) struct UsbHostRxBuffer {
    max_bytes: usize,
    state: std::sync::Mutex<UsbRxQueueState>,
    cvar: std::sync::Condvar,
}

impl UsbHostRxBuffer {
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            state: std::sync::Mutex::new(UsbRxQueueState {
                buf: std::collections::VecDeque::with_capacity(4096),
                closed: false,
                overflowed: false,
            }),
            cvar: std::sync::Condvar::new(),
        }
    }

    pub(crate) fn push(&self, bytes: &[u8]) -> Result<(), UsbQueueOverflow> {
        if bytes.is_empty() {
            return Ok(());
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed || st.overflowed {
            return Err(UsbQueueOverflow);
        }
        let overflow = if self.max_bytes == MAX_USB_READ_QUEUE_BYTES {
            !crate::dm_core::usb_rx_can_enqueue(st.buf.len() as u64, bytes.len() as u64)
        } else {
            st.buf.len().saturating_add(bytes.len()) > self.max_bytes
        };
        if overflow {
            st.overflowed = true;
            st.buf.clear();
            self.cvar.notify_all();
            return Err(UsbQueueOverflow);
        }
        st.buf.extend(bytes);
        self.cvar.notify_one();
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn read_into(&self, out: &mut [u8]) -> isize {
        let Ok(mut st) = self.state.lock() else {
            return -1;
        };
        if st.overflowed {
            return -1;
        }
        if st.buf.is_empty() {
            return 0;
        }
        let to_copy = out.len().min(st.buf.len());
        for b in &mut out[..to_copy] {
            *b = st.buf.pop_front().unwrap();
        }
        to_copy as isize
    }

    #[allow(dead_code)]
    pub(crate) fn wait_for_data(&self) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.buf.is_empty() && !st.closed && !st.overflowed {
            st = self.cvar.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        !st.closed && !st.overflowed && !st.buf.is_empty()
    }

    #[allow(dead_code)]
    pub(crate) fn close(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        self.cvar.notify_all();
    }

    #[allow(dead_code)]
    pub(crate) fn is_overflowed(&self) -> bool {
        self.state
            .lock()
            .map(|st| st.overflowed)
            .unwrap_or(true)
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use infinigpu_proto::{UsbRedirAction, UsbRedirControl};
    use log::{debug, error, info, warn};
    use std::ffi::{c_char, c_int, c_long, c_uchar, c_void, CStr, CString};
    use std::ptr;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::{self, JoinHandle};

    pub use infinigpu_proto::MAX_USB_SLOTS;

    #[repr(C)]
    struct LibusbContext {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct LibusbDevice {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct LibusbDeviceHandle {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct UsbredirHost {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct Timeval {
        tv_sec: c_long,
        tv_usec: c_long,
    }

    #[repr(C)]
    struct LibusbDeviceDescriptor {
        b_length: u8,
        b_descriptor_type: u8,
        bcd_usb: u16,
        b_device_class: u8,
        b_device_sub_class: u8,
        b_device_protocol: u8,
        b_max_packet_size0: u8,
        id_vendor: u16,
        id_product: u16,
        bcd_device: u16,
        i_manufacturer: u8,
        i_product: u8,
        i_serial_number: u8,
        b_num_configurations: u8,
    }

    type UsbredirparserLog = Option<unsafe extern "C" fn(priv_: *mut c_void, level: c_int, msg: *const c_char)>;
    type UsbredirparserRead = Option<unsafe extern "C" fn(priv_: *mut c_void, data: *mut u8, count: c_int) -> c_int>;
    type UsbredirparserWrite = Option<unsafe extern "C" fn(priv_: *mut c_void, data: *mut u8, count: c_int) -> c_int>;
    type UsbredirhostFlushWrites = Option<unsafe extern "C" fn(priv_: *mut c_void)>;
    type UsbredirparserAllocLock = Option<unsafe extern "C" fn() -> *mut c_void>;
    type UsbredirparserLock = Option<unsafe extern "C" fn(lock: *mut c_void)>;
    type UsbredirparserUnlock = Option<unsafe extern "C" fn(lock: *mut c_void)>;
    type UsbredirparserFreeLock = Option<unsafe extern "C" fn(lock: *mut c_void)>;

    extern "C" {
        fn libusb_init(ctx: *mut *mut LibusbContext) -> c_int;
        fn libusb_exit(ctx: *mut LibusbContext);
        fn libusb_error_name(error_code: c_int) -> *const c_char;
        fn libusb_get_device_list(
            ctx: *mut LibusbContext,
            list: *mut *mut *mut LibusbDevice,
        ) -> isize;
        fn libusb_free_device_list(list: *mut *mut LibusbDevice, unref_devices: c_int);
        fn libusb_get_device_descriptor(
            dev: *mut LibusbDevice,
            desc: *mut LibusbDeviceDescriptor,
        ) -> c_int;
        fn libusb_open(
            dev: *mut LibusbDevice,
            dev_handle: *mut *mut LibusbDeviceHandle,
        ) -> c_int;
        fn libusb_close(dev_handle: *mut LibusbDeviceHandle);
        fn libusb_set_auto_detach_kernel_driver(
            dev_handle: *mut LibusbDeviceHandle,
            enable: c_int,
        ) -> c_int;
        fn libusb_get_string_descriptor_ascii(
            dev_handle: *mut LibusbDeviceHandle,
            desc_index: u8,
            data: *mut c_uchar,
            length: c_int,
        ) -> c_int;
        fn libusb_handle_events_timeout(
            ctx: *mut LibusbContext,
            tv: *mut Timeval,
        ) -> c_int;

        fn usbredirhost_open_full(
            usb_ctx: *mut LibusbContext,
            usb_dev_handle: *mut LibusbDeviceHandle,
            log_func: UsbredirparserLog,
            read_guest_data_func: UsbredirparserRead,
            write_guest_data_func: UsbredirparserWrite,
            flush_writes_func: UsbredirhostFlushWrites,
            alloc_lock_func: UsbredirparserAllocLock,
            lock_func: UsbredirparserLock,
            unlock_func: UsbredirparserUnlock,
            free_lock_func: UsbredirparserFreeLock,
            func_priv: *mut c_void,
            version: *const c_char,
            verbose: c_int,
            flags: c_int,
        ) -> *mut UsbredirHost;
        fn usbredirhost_close(host: *mut UsbredirHost);
        fn usbredirhost_read_guest_data(host: *mut UsbredirHost) -> c_int;
        fn usbredirhost_has_data_to_write(host: *mut UsbredirHost) -> c_int;
        fn usbredirhost_write_guest_data(host: *mut UsbredirHost) -> c_int;
    }

    fn libusb_err_str(code: c_int) -> String {
        unsafe {
            let p = libusb_error_name(code);
            if p.is_null() {
                format!("libusb error {code}")
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    fn read_usb_string(handle: *mut LibusbDeviceHandle, index: u8) -> Option<String> {
        if index == 0 {
            return None;
        }
        let mut buf = [0u8; 256];
        let n = unsafe {
            libusb_get_string_descriptor_ascii(handle, index, buf.as_mut_ptr(), buf.len() as c_int)
        };
        if n > 0 {
            let s = String::from_utf8_lossy(&buf[..n as usize]).trim().to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
        None
    }

    /// Raw lock/unlock primitive for `usbredirhost_open_full` without depending on `libc`.
    struct RawMutex {
        locked: Mutex<bool>,
        cvar: Condvar,
    }

    impl RawMutex {
        fn new() -> Self {
            Self {
                locked: Mutex::new(false),
                cvar: Condvar::new(),
            }
        }
        fn lock(&self) {
            let mut g = self.locked.lock().unwrap_or_else(|e| e.into_inner());
            while *g {
                g = self.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            *g = true;
        }
        fn unlock(&self) {
            let mut g = self.locked.lock().unwrap_or_else(|e| e.into_inner());
            *g = false;
            self.cvar.notify_one();
        }
    }

    unsafe extern "C" fn cb_alloc_lock() -> *mut c_void {
        Box::into_raw(Box::new(RawMutex::new())) as *mut c_void
    }

    unsafe extern "C" fn cb_lock(lock: *mut c_void) {
        if !lock.is_null() {
            (*(lock as *const RawMutex)).lock();
        }
    }

    unsafe extern "C" fn cb_unlock(lock: *mut c_void) {
        if !lock.is_null() {
            (*(lock as *const RawMutex)).unlock();
        }
    }

    unsafe extern "C" fn cb_free_lock(lock: *mut c_void) {
        if !lock.is_null() {
            drop(Box::from_raw(lock as *mut RawMutex));
        }
    }

    struct SlotPriv {
        slot: u8,
        writer: ClientWriter,
        rx_buf: Arc<UsbHostRxBuffer>,
        write_pending: AtomicBool,
    }

    unsafe extern "C" fn cb_log(priv_: *mut c_void, level: c_int, msg: *const c_char) {
        let slot = if priv_.is_null() {
            255
        } else {
            (*(priv_ as *const SlotPriv)).slot
        };
        let text = if msg.is_null() {
            ""
        } else {
            CStr::from_ptr(msg).to_str().unwrap_or("<non-utf8>")
        };
        match level {
            1 => error!("usbredir[slot {slot}]: {text}"),
            2 => warn!("usbredir[slot {slot}]: {text}"),
            3 => info!("usbredir[slot {slot}]: {text}"),
            _ => debug!("usbredir[slot {slot}]: {text}"),
        }
    }

    unsafe extern "C" fn cb_read_guest_data(
        priv_: *mut c_void,
        data: *mut u8,
        count: c_int,
    ) -> c_int {
        if priv_.is_null() || data.is_null() || count <= 0 {
            return 0;
        }
        let state = &*(priv_ as *const SlotPriv);
        let out = std::slice::from_raw_parts_mut(data, count as usize);
        state.rx_buf.read_into(out) as c_int
    }

    unsafe extern "C" fn cb_write_guest_data(
        priv_: *mut c_void,
        data: *mut u8,
        count: c_int,
    ) -> c_int {
        if priv_.is_null() || data.is_null() || count <= 0 {
            return 0;
        }
        let state = &*(priv_ as *const SlotPriv);
        let bytes = std::slice::from_raw_parts(data, count as usize);
        match state.writer.send_usb_redir_data(state.slot, bytes) {
            Ok(_) => count,
            Err(e) => {
                debug!("usbredir[slot {}] write failed: {e}", state.slot);
                -1
            }
        }
    }

    unsafe extern "C" fn cb_flush_writes(priv_: *mut c_void) {
        if !priv_.is_null() {
            let state = &*(priv_ as *const SlotPriv);
            state.write_pending.store(true, Ordering::Release);
        }
    }

    /// Raw pointer wrapper so we can share `usbredirhost` + `libusb_context` with the event thread.
    struct SendPtr<T>(*mut T);
    unsafe impl<T> Send for SendPtr<T> {}
    unsafe impl<T> Sync for SendPtr<T> {}

    struct ActiveSlot {
        slot: u8,
        vendor_id: u16,
        product_id: u16,
        label: String,
        ctx: SendPtr<LibusbContext>,
        host: Arc<Mutex<SendPtr<UsbredirHost>>>,
        priv_ptr: *mut SlotPriv,
        writer: ClientWriter,
        stop: Arc<AtomicBool>,
        rx_buf: Arc<UsbHostRxBuffer>,
        host_data_thread: Option<JoinHandle<()>>,
        event_thread: Option<JoinHandle<()>>,
    }

    unsafe impl Send for ActiveSlot {}

    /// RAII guard that frees `usbredirhost`, `libusb_context`, `SlotPriv`, and notifies
    /// the host to detach if thread spawning fails during `attach()`.
    struct UsbInitGuard {
        slot: u8,
        vid: u16,
        pid: u16,
        label: String,
        ctx: *mut LibusbContext,
        host: *mut UsbredirHost,
        priv_ptr: *mut SlotPriv,
        writer: ClientWriter,
        armed: bool,
    }

    impl Drop for UsbInitGuard {
        fn drop(&mut self) {
            if !self.armed {
                return;
            }
            unsafe {
                if !self.host.is_null() {
                    usbredirhost_close(self.host);
                }
                if !self.ctx.is_null() {
                    libusb_exit(self.ctx);
                }
                if !self.priv_ptr.is_null() {
                    drop(Box::from_raw(self.priv_ptr));
                }
            }
            let detach_ctrl = UsbRedirControl {
                slot: self.slot,
                action: UsbRedirAction::Detach,
                vendor_id: Some(self.vid),
                product_id: Some(self.pid),
                label: Some(self.label.clone()),
            };
            let _ = self.writer.send_usb_redir_control(&detach_ctrl);
        }
    }

    impl ActiveSlot {
        fn flush_writes_locked(host: *mut UsbredirHost) {
            unsafe {
                while usbredirhost_has_data_to_write(host) > 0 {
                    if usbredirhost_write_guest_data(host) < 0 {
                        break;
                    }
                }
            }
        }

        /// Buffers incoming host USB data directly into `rx_buf` without ever dropping
        /// mid-stream bytes. Returns `false` if the hard safety cap was exceeded so the
        /// manager can cleanly detach the slot instead of corrupting `usbredir` framing.
        fn handle_host_data(&self, bytes: &[u8]) -> bool {
            if bytes.is_empty() {
                return true;
            }
            if self.rx_buf.push(bytes).is_err() {
                warn!(
                    "usbredir[slot {}] read_queue exceeded {} byte safety cap; detaching slot cleanly to avoid parser desync",
                    self.slot, MAX_USB_READ_QUEUE_BYTES
                );
                return false;
            }
            true
        }

        fn shutdown(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            self.rx_buf.close();
            if let Some(handle) = self.host_data_thread.take() {
                let _ = handle.join();
            }
            if let Some(handle) = self.event_thread.take() {
                let _ = handle.join();
            }
            if let Ok(mut guard) = self.host.lock() {
                if !guard.0.is_null() {
                    unsafe {
                        usbredirhost_close(guard.0);
                    }
                    guard.0 = ptr::null_mut();
                }
            }
            if !self.ctx.0.is_null() {
                unsafe {
                    libusb_exit(self.ctx.0);
                }
                self.ctx.0 = ptr::null_mut();
            }
            if !self.priv_ptr.is_null() {
                unsafe {
                    drop(Box::from_raw(self.priv_ptr));
                }
                self.priv_ptr = ptr::null_mut();
            }
            let ctrl = UsbRedirControl {
                slot: self.slot,
                action: UsbRedirAction::Detach,
                vendor_id: Some(self.vendor_id),
                product_id: Some(self.product_id),
                label: Some(self.label.clone()),
            };
            let _ = self.writer.send_usb_redir_control(&ctrl);
            info!(
                "USB device {:04x}:{:04x} ({}) detached from slot {}",
                self.vendor_id, self.product_id, self.label, self.slot
            );
        }
    }

    /// Manages up to `MAX_USB_SLOTS` (4) active USB redirection sessions.
    pub struct UsbRedirManager {
        slots: [Option<ActiveSlot>; MAX_USB_SLOTS],
    }

    impl UsbRedirManager {
        pub fn new() -> Self {
            Self {
                slots: std::array::from_fn(|_| None),
            }
        }

        pub fn attach(
            &mut self,
            slot: u8,
            vid: u16,
            pid: u16,
            writer: ClientWriter,
        ) -> Result<String, String> {
            let idx = slot as usize;
            if idx >= MAX_USB_SLOTS {
                return Err(format!(
                    "USB slot {slot} out of range (max {} slots)",
                    MAX_USB_SLOTS
                ));
            }
            if self.slots[idx].is_some() {
                self.detach(slot);
            }

            unsafe {
                let mut ctx: *mut LibusbContext = ptr::null_mut();
                let rc = libusb_init(&mut ctx);
                if rc != 0 {
                    return Err(format!("libusb_init failed: {}", libusb_err_str(rc)));
                }

                let mut list: *mut *mut LibusbDevice = ptr::null_mut();
                let count = libusb_get_device_list(ctx, &mut list);
                if count < 0 {
                    libusb_exit(ctx);
                    return Err(format!(
                        "libusb_get_device_list failed: {}",
                        libusb_err_str(count as c_int)
                    ));
                }

                let mut found_handle: *mut LibusbDeviceHandle = ptr::null_mut();
                let mut label = format!("USB {:04x}:{:04x}", vid, pid);
                let mut open_err: Option<String> = None;

                for i in 0..count {
                    let dev = *list.offset(i);
                    if dev.is_null() {
                        continue;
                    }
                    let mut desc = std::mem::zeroed::<LibusbDeviceDescriptor>();
                    if libusb_get_device_descriptor(dev, &mut desc) != 0 {
                        continue;
                    }
                    if desc.id_vendor == vid && desc.id_product == pid {
                        let mut handle: *mut LibusbDeviceHandle = ptr::null_mut();
                        let open_rc = libusb_open(dev, &mut handle);
                        if open_rc == 0 && !handle.is_null() {
                            let mfg = read_usb_string(handle, desc.i_manufacturer);
                            let prod = read_usb_string(handle, desc.i_product);
                            if let Some(p) = prod {
                                label = match mfg {
                                    Some(m) if !m.is_empty() => format!("{m} {p}"),
                                    _ => p,
                                };
                            }
                            found_handle = handle;
                            break;
                        } else {
                            open_err = Some(format!(
                                "libusb_open({:04x}:{:04x}) failed: {} (check udev permissions)",
                                vid,
                                pid,
                                libusb_err_str(open_rc)
                            ));
                        }
                    }
                }

                libusb_free_device_list(list, 1);

                if found_handle.is_null() {
                    libusb_exit(ctx);
                    return Err(open_err.unwrap_or_else(|| {
                        format!("USB device {:04x}:{:04x} not found", vid, pid)
                    }));
                }

                let detach_rc = libusb_set_auto_detach_kernel_driver(found_handle, 1);
                if detach_rc != 0 {
                    debug!(
                        "libusb_set_auto_detach_kernel_driver returned {}",
                        libusb_err_str(detach_rc)
                    );
                }

                // Notify host before opening usbredirhost so the QEMU chardev socket is ready
                // for the initial usbredir hello / device_connect packets.
                let ctrl = UsbRedirControl {
                    slot,
                    action: UsbRedirAction::Attach,
                    vendor_id: Some(vid),
                    product_id: Some(pid),
                    label: Some(label.clone()),
                };
                if let Err(e) = writer.send_usb_redir_control(&ctrl) {
                    libusb_close(found_handle);
                    libusb_exit(ctx);
                    return Err(format!("failed to send UsbRedirControl(Attach): {e}"));
                }

                let rx_buf = Arc::new(UsbHostRxBuffer::new(MAX_USB_READ_QUEUE_BYTES));
                let priv_box = Box::new(SlotPriv {
                    slot,
                    writer: writer.clone(),
                    rx_buf: Arc::clone(&rx_buf),
                    write_pending: AtomicBool::new(false),
                });
                let priv_ptr = Box::into_raw(priv_box);

                let version = CString::new(format!("infinigpu-client {}", env!("CARGO_PKG_VERSION")))
                    .unwrap_or_else(|_| CString::new("infinigpu-client").unwrap());

                // usbredirhost_open_full takes ownership of `found_handle` (and closes it on failure).
                let host_ptr = usbredirhost_open_full(
                    ctx,
                    found_handle,
                    Some(cb_log),
                    Some(cb_read_guest_data),
                    Some(cb_write_guest_data),
                    Some(cb_flush_writes),
                    Some(cb_alloc_lock),
                    Some(cb_lock),
                    Some(cb_unlock),
                    Some(cb_free_lock),
                    priv_ptr as *mut c_void,
                    version.as_ptr(),
                    2, // usbredirparser_warning
                    0,
                );

                if host_ptr.is_null() {
                    drop(Box::from_raw(priv_ptr));
                    libusb_exit(ctx);
                    let detach_ctrl = UsbRedirControl {
                        slot,
                        action: UsbRedirAction::Detach,
                        vendor_id: Some(vid),
                        product_id: Some(pid),
                        label: Some(label),
                    };
                    let _ = writer.send_usb_redir_control(&detach_ctrl);
                    return Err(format!(
                        "usbredirhost_open_full failed for {:04x}:{:04x}",
                        vid, pid
                    ));
                }

                // Flush initial hello + device_connect packets immediately.
                ActiveSlot::flush_writes_locked(host_ptr);

                let mut init_guard = UsbInitGuard {
                    slot,
                    vid,
                    pid,
                    label: label.clone(),
                    ctx,
                    host: host_ptr,
                    priv_ptr,
                    writer: writer.clone(),
                    armed: true,
                };

                let host_arc = Arc::new(Mutex::new(SendPtr(host_ptr)));
                let stop = Arc::new(AtomicBool::new(false));
                let thread_stop = Arc::clone(&stop);
                let thread_host = Arc::clone(&host_arc);
                let thread_ctx = SendPtr(ctx);
                let thread_priv = SendPtr(priv_ptr);

                let rx_stop = Arc::clone(&stop);
                let rx_host = Arc::clone(&host_arc);
                let rx_buf_thread = Arc::clone(&rx_buf);

                let host_data_thread = thread::Builder::new()
                    .name(format!("infinigpu-usb-rx-{slot}"))
                    .spawn(move || {
                        while !rx_stop.load(Ordering::Relaxed) && rx_buf_thread.wait_for_data() {
                            if rx_stop.load(Ordering::Relaxed) {
                                break;
                            }
                            if let Ok(guard) = rx_host.lock() {
                                if !guard.0.is_null() {
                                    let rc = usbredirhost_read_guest_data(guard.0);
                                    if rc < 0 {
                                        warn!(
                                            "usbredir[slot {slot}] read_guest_data returned {rc}"
                                        );
                                    }
                                    ActiveSlot::flush_writes_locked(guard.0);
                                }
                            }
                        }
                    })
                    .map_err(|e| format!("failed to spawn USB host-data thread: {e}"))?;

                let event_thread = match thread::Builder::new()
                    .name(format!("infinigpu-usb-{slot}"))
                    .spawn(move || {
                        let ctx_ptr = thread_ctx;
                        let priv_wrap = thread_priv;
                        while !thread_stop.load(Ordering::Relaxed) {
                            let mut tv = Timeval {
                                tv_sec: 0,
                                tv_usec: 20_000, // 20 ms
                            };
                            let ev_rc = libusb_handle_events_timeout(ctx_ptr.0, &mut tv);
                            if ev_rc < 0 && !thread_stop.load(Ordering::Relaxed) {
                                debug!(
                                    "usbredir[slot {slot}] libusb_handle_events_timeout: {}",
                                    libusb_err_str(ev_rc)
                                );
                            }
                            let pending = (*priv_wrap.0).write_pending.swap(false, Ordering::AcqRel);
                            if let Ok(guard) = thread_host.lock() {
                                if !guard.0.is_null()
                                    && (pending || usbredirhost_has_data_to_write(guard.0) > 0)
                                {
                                    ActiveSlot::flush_writes_locked(guard.0);
                                }
                            }
                        }
                    }) {
                    Ok(h) => h,
                    Err(e) => {
                        stop.store(true, Ordering::SeqCst);
                        rx_buf.close();
                        let _ = host_data_thread.join();
                        return Err(format!("failed to spawn USB event thread: {e}"));
                    }
                };

                init_guard.armed = false;

                info!(
                    "USB device {:04x}:{:04x} ({label}) attached to slot {slot}",
                    vid, pid
                );

                self.slots[idx] = Some(ActiveSlot {
                    slot,
                    vendor_id: vid,
                    product_id: pid,
                    label: label.clone(),
                    ctx: SendPtr(ctx),
                    host: host_arc,
                    priv_ptr,
                    writer,
                    stop,
                    rx_buf,
                    host_data_thread: Some(host_data_thread),
                    event_thread: Some(event_thread),
                });

                Ok(label)
            }
        }

        pub fn handle_host_data(&mut self, slot: u8, bytes: &[u8]) -> bool {
            let idx = slot as usize;
            if idx < MAX_USB_SLOTS {
                if let Some(active) = &self.slots[idx] {
                    if !active.handle_host_data(bytes) {
                        self.detach(slot);
                        return false;
                    }
                }
            }
            true
        }

        pub fn detach(&mut self, slot: u8) {
            let idx = slot as usize;
            if idx < MAX_USB_SLOTS {
                if let Some(mut active) = self.slots[idx].take() {
                    active.shutdown();
                }
            }
        }

        pub fn detach_all(&mut self) {
            for slot in 0..MAX_USB_SLOTS {
                self.detach(slot as u8);
            }
        }
    }

    impl Drop for UsbRedirManager {
        fn drop(&mut self) {
            self.detach_all();
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod fallback {
    use super::*;

    pub use infinigpu_proto::MAX_USB_SLOTS;

    pub struct UsbRedirManager;

    impl UsbRedirManager {
        pub fn new() -> Self {
            Self
        }

        pub fn attach(
            &mut self,
            slot: u8,
            _vid: u16,
            _pid: u16,
            _writer: ClientWriter,
        ) -> Result<String, String> {
            if (slot as usize) >= MAX_USB_SLOTS {
                return Err(format!(
                    "USB slot {slot} out of range (max {MAX_USB_SLOTS} slots)"
                ));
            }
            #[cfg(target_os = "windows")]
            {
                Err(
                    "USB redirection on Windows requires libusb-1.0.dll, usbredirhost.dll, and the UsbDk driver (see infinigpu/packaging/windows/README.md)."
                        .to_string(),
                )
            }
            #[cfg(target_os = "macos")]
            {
                Err(
                    "USB redirection on macOS is experimental and not yet enabled in this build (requires libusb, usbredirhost, and elevated USB access)."
                        .to_string(),
                )
            }
            #[cfg(not(any(target_os = "windows", target_os = "macos")))]
            {
                Err("USB redirection is currently supported on Linux hosts only.".to_string())
            }
        }

        pub fn handle_host_data(&mut self, _slot: u8, _bytes: &[u8]) -> bool {
            true
        }

        pub fn detach(&mut self, _slot: u8) {}

        pub fn detach_all(&mut self) {}
    }
}

/// Cross-platform fallback to Linux sysfs when opening a USB device fails due to permissions.
#[cfg(target_os = "linux")]
fn read_sysfs_strings_global(bus: u8, address: u8) -> (Option<String>, Option<String>) {
    let Ok(entries) = std::fs::read_dir("/sys/bus/usb/devices") else {
        return (None, None);
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(busnum) = std::fs::read_to_string(p.join("busnum")) else {
            continue;
        };
        let Ok(devnum) = std::fs::read_to_string(p.join("devnum")) else {
            continue;
        };
        if busnum.trim().parse::<u8>().ok() == Some(bus)
            && devnum.trim().parse::<u8>().ok() == Some(address)
        {
            let mfg = std::fs::read_to_string(p.join("manufacturer"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let prod = std::fs::read_to_string(p.join("product"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            return (mfg, prod);
        }
    }
    (None, None)
}

#[cfg(not(target_os = "linux"))]
fn read_sysfs_strings_global(_bus: u8, _address: u8) -> (Option<String>, Option<String>) {
    (None, None)
}

/// Enumerates all non-hub USB devices attached to the local host via `rusb` (cross-platform),
/// falling back to `/sys/bus/usb/devices` on Linux when string descriptors require privileges.
pub fn list_usb_devices() -> Vec<UsbDeviceInfo> {
    const LIBUSB_CLASS_HUB: u8 = 0x09;
    let Ok(list) = rusb::devices() else {
        log::warn!("rusb::devices() failed");
        return Vec::new();
    };
    let mut devices = Vec::new();
    for dev in list.iter() {
        let Ok(desc) = dev.device_descriptor() else {
            continue;
        };
        if desc.class_code() == LIBUSB_CLASS_HUB {
            continue;
        }
        let bus = dev.bus_number();
        let address = dev.address();
        let (manufacturer, product) = match dev.open() {
            Ok(handle) => {
                let m = desc
                    .manufacturer_string_index()
                    .and_then(|_| handle.read_manufacturer_string_ascii(&desc).ok())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                let p = desc
                    .product_string_index()
                    .and_then(|_| handle.read_product_string_ascii(&desc).ok())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                (m, p)
            }
            Err(_) => read_sysfs_strings_global(bus, address),
        };
        devices.push(UsbDeviceInfo {
            bus,
            address,
            vendor_id: desc.vendor_id(),
            product_id: desc.product_id(),
            device_class: desc.class_code(),
            manufacturer,
            product,
        });
    }
    devices.sort_by_key(|d| (d.bus, d.address));
    devices
}

#[cfg(target_os = "linux")]
pub use linux::{UsbRedirManager, MAX_USB_SLOTS};

#[cfg(not(target_os = "linux"))]
pub use fallback::{UsbRedirManager, MAX_USB_SLOTS};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_vid_pid_formats() {
        assert_eq!(parse_vid_pid("045e:02ea").unwrap(), (0x045e, 0x02ea));
        assert_eq!(parse_vid_pid("0x046D:0xC52B").unwrap(), (0x046d, 0xc52b));
        assert!(parse_vid_pid("invalid").is_err());
        assert!(parse_vid_pid("zzzz:0001").is_err());
    }

    #[test]
    fn usb_rx_buffer_never_drops_mid_stream_and_signals_overflow_cleanly() {
        let buf = UsbHostRxBuffer::new(1024);
        // Push >64 chunks (previously `sync_channel(64)` dropped chunk 65+ silently!).
        let mut expected = Vec::new();
        for i in 0..80u8 {
            let chunk = [i, i.wrapping_add(1), i.wrapping_add(2), i.wrapping_add(3)];
            buf.push(&chunk).expect("chunks within cap must never drop");
            expected.extend_from_slice(&chunk);
        }
        let mut drained = vec![0u8; expected.len()];
        assert_eq!(buf.read_into(&mut drained), expected.len() as isize);
        assert_eq!(drained, expected);
        assert!(!buf.is_overflowed());

        // Exceeding the hard safety cap returns Err(UsbQueueOverflow) so the slot detaches cleanly.
        let big = vec![0xABu8; 600];
        assert!(buf.push(&big).is_ok());
        assert_eq!(buf.push(&big), Err(UsbQueueOverflow));
        assert!(buf.is_overflowed());
        assert_eq!(buf.read_into(&mut [0u8; 16]), -1);
    }

    #[test]
    fn usb_device_info_formatting_and_class_names() {
        let full = UsbDeviceInfo {
            bus: 1,
            address: 5,
            vendor_id: 0x046d,
            product_id: 0xc52b,
            device_class: 0x03,
            manufacturer: Some("Logitech".into()),
            product: Some("Unifying Receiver".into()),
        };
        assert_eq!(full.vid_pid_string(), "046d:c52b");
        assert_eq!(full.display_name(), "Logitech Unifying Receiver");
        assert_eq!(full.class_name(), "HID");

        let prod_only = UsbDeviceInfo {
            manufacturer: None,
            device_class: 0x08,
            ..full.clone()
        };
        assert_eq!(prod_only.display_name(), "Unifying Receiver");
        assert_eq!(prod_only.class_name(), "Mass Storage");

        let mfg_only = UsbDeviceInfo {
            product: None,
            device_class: 0x01,
            ..full.clone()
        };
        assert_eq!(mfg_only.display_name(), "Logitech");
        assert_eq!(mfg_only.class_name(), "Audio");

        let bare = UsbDeviceInfo {
            manufacturer: None,
            product: None,
            device_class: 0xFF,
            ..full
        };
        assert_eq!(bare.display_name(), "USB Device 046d:c52b");
        assert_eq!(bare.class_name(), "Vendor-Specific");

        // Manager handles inactive slots cleanly without touching hardware
        let mut mgr = UsbRedirManager::new();
        assert!(mgr.handle_host_data(0, &[1, 2, 3]));
        mgr.detach(0);
        mgr.detach(99);
        mgr.detach_all();
    }
}
