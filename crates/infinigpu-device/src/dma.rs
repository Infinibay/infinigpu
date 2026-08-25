//! Guest IOVA → host-VA translation (research/24 §4). QEMU (launched with
//! `memory-backend-memfd,share=on`) sends one or a few `DMA_MAP`s carrying the
//! guest-RAM memfd as an `SCM_RIGHTS` fd; we `mmap` each and record the interval.
//! Translation is then a pointer add — zero copy, no socket round-trip.
//!
//! Every lookup is **fail-closed and bounds-checked**: a hostile guest handing us
//! an IOVA/length outside a mapped interval gets `None`, never an out-of-bounds host
//! read (ERRATA #7).

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;

struct Mapping {
    size: usize,
    host: *mut u8,
    // The mmap keeps the pages alive independently, but holding the File keeps the
    // fd valid and makes ownership explicit; dropped in `Drop`.
    _fd: File,
}

/// A set of non-overlapping guest-physical → host-virtual mappings.
#[derive(Default)]
pub struct DmaTable {
    maps: BTreeMap<u64, Mapping>,
}

impl DmaTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Map `[iova, iova+size)` to `mmap(fd, offset, size)`.
    ///
    /// **The non-overlap invariant this type's doc claims is enforced HERE, because nothing else
    /// can.** `Mapping` has no `Drop` — only `unmap`/`clear` call `munmap` — so replacing an entry in
    /// the map silently leaked its mmap for the life of the process. Worse than the leak: `resolve`
    /// finds a mapping with `range(..=addr).next_back()`, so a stale interval left behind by an
    /// overlapping re-map can be selected, pass its own bounds check, and hand out a pointer into
    /// pages the guest no longer owns. Every present would then read, and every write-back would
    /// write, dead memory — with no error anywhere in the stack.
    ///
    /// QEMU re-registering guest RAM (a guest reboot, a memory hotplug) is the ordinary way this
    /// happens, so it is a live path, not a hostile one. An existing entry at the same base is
    /// unmapped and replaced; an entry that OVERLAPS at a different base is refused, because the two
    /// intervals cannot both be true and guessing which one the guest meant is how the stale pointer
    /// gets handed out.
    pub fn map(&mut self, iova: u64, offset: u64, size: u64, fd: File) -> io::Result<()> {
        if size == 0 {
            return Ok(());
        }
        let end = iova.checked_add(size).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "dma map: iova+size overflows")
        })?;
        // Exact re-map of a live interval: release the old mmap before taking its place.
        self.unmap(iova);
        if let Some((base, m)) = self
            .maps
            .range(..end)
            .next_back()
            .filter(|(b, m)| **b + m.size as u64 > iova)
            .map(|(b, m)| (*b, m.size))
        {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!(
                    "dma map [{iova:#x}, {end:#x}) overlaps the live mapping [{base:#x}, {:#x}) —                      refused, because resolving an address inside both could hand out a pointer into                      pages the guest no longer owns",
                    base + m as u64
                ),
            ));
        }
        // SAFETY: standard shared mmap of a file descriptor; MAP_FAILED is checked.
        let host = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size as libc::size_t,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                offset as libc::off_t,
            )
        };
        if host == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        self.maps.insert(
            iova,
            Mapping {
                size: size as usize,
                host: host as *mut u8,
                _fd: fd,
            },
        );
        Ok(())
    }

    /// Unmap a single interval by its base IOVA.
    pub fn unmap(&mut self, iova: u64) {
        if let Some(m) = self.maps.remove(&iova) {
            // SAFETY: `host`/`size` came from a successful `mmap` above.
            unsafe { libc::munmap(m.host as *mut libc::c_void, m.size) };
        }
    }

    pub fn clear(&mut self) {
        let keys: Vec<u64> = self.maps.keys().copied().collect();
        for k in keys {
            self.unmap(k);
        }
    }

    /// Resolve `[addr, addr+len)` to a host pointer, or `None` if it isn't fully
    /// inside a single mapping. Fail-closed; never returns a partial/OOB pointer.
    fn resolve(&self, addr: u64, len: usize) -> Option<*mut u8> {
        let (&base, m) = self.maps.range(..=addr).next_back()?;
        let end = addr.checked_add(len as u64)?;
        if end <= base.checked_add(m.size as u64)? {
            // SAFETY: (addr - base) < size, checked above.
            Some(unsafe { m.host.add((addr - base) as usize) })
        } else {
            None
        }
    }

    /// Resolve `[addr, addr+len)` to a host pointer, or `None` if it isn't fully inside a single
    /// mapping (fail-closed; never a partial/OOB pointer). The 2D-ADR PR4 ring drainer uses this to
    /// validate a guest IOVA / resource backing **before** any host dereference, for the zero-copy
    /// present/convert paths (vs `read`/`write`, which copy). The pointer is valid only while the
    /// `DmaTable` is borrowed and the mapping stays mapped.
    ///
    /// # Safety
    /// The returned pointer aliases shared guest memory: a hostile guest may mutate it concurrently,
    /// so callers must treat reads as untrusted (re-validate any offsets derived from the bytes) and
    /// must not assume exclusive access.
    pub unsafe fn host_ptr(&self, addr: u64, len: usize) -> Option<*mut u8> {
        self.resolve(addr, len)
    }

    /// Copy `buf.len()` bytes from guest memory at `addr`. Returns false if the
    /// range is not fully mapped.
    pub fn read(&self, addr: u64, buf: &mut [u8]) -> bool {
        match self.resolve(addr, buf.len()) {
            // SAFETY: `resolve` bounds-checked the full range against one mapping.
            Some(p) => {
                unsafe { std::ptr::copy_nonoverlapping(p, buf.as_mut_ptr(), buf.len()) };
                true
            }
            None => false,
        }
    }

    /// Copy `buf.len()` bytes into guest memory at `addr`. Returns false if unmapped.
    pub fn write(&self, addr: u64, buf: &[u8]) -> bool {
        match self.resolve(addr, buf.len()) {
            // SAFETY: bounds-checked; the mapping is shared and writable.
            Some(p) => {
                unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), p, buf.len()) };
                true
            }
            None => false,
        }
    }

    pub fn read_u32(&self, addr: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read(addr, &mut b).then(|| u32::from_le_bytes(b))
    }

    pub fn write_u32(&self, addr: u64, val: u32) -> bool {
        self.write(addr, &val.to_le_bytes())
    }

    pub fn len(&self) -> usize {
        self.maps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.maps.is_empty()
    }
}

impl Drop for DmaTable {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::FromRawFd;

    /// A page-sized anonymous file to map. `memfd_create` rather than a temp file so the test touches
    /// no filesystem and cannot leave anything behind.
    fn memfd(size: u64) -> File {
        // SAFETY: standard memfd_create + ftruncate; both results are checked before the fd is owned.
        unsafe {
            let fd = libc::memfd_create(c"dma-test".as_ptr(), 0);
            assert!(fd >= 0, "memfd_create: {}", io::Error::last_os_error());
            assert_eq!(libc::ftruncate(fd, size as libc::off_t), 0, "ftruncate");
            File::from_raw_fd(fd)
        }
    }

    /// **An overlapping map is refused and an exact re-map replaces cleanly.**
    ///
    /// `Mapping` has no `Drop`, so an entry replaced in the map used to leak its mmap — and, far
    /// worse, `resolve` picks a mapping with `range(..=addr).next_back()`, so a stale overlapping
    /// interval can be selected, pass its own bounds check, and yield a pointer into pages the guest
    /// no longer owns. Nothing downstream reports that: presents read dead memory and write-backs
    /// write it. QEMU re-registering guest RAM across a guest reboot is the ordinary way it happens.
    #[test]
    fn map_refuses_an_overlap_and_replaces_an_exact_remap() {
        const PAGE: u64 = 4096;
        let mut t = DmaTable::new();
        t.map(0x1000, 0, PAGE * 2, memfd(PAGE * 2)).expect("first map");
        assert_eq!(t.len(), 1);

        // Overlapping at a different base: refused, and the live mapping is untouched.
        let e = t.map(0x2000, 0, PAGE * 2, memfd(PAGE * 2)).expect_err("overlap accepted");
        assert_eq!(e.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(t.len(), 1, "a refused map still altered the table");
        assert!(t.resolve(0x1000, PAGE as usize).is_some(), "the live mapping was disturbed");

        // Exact re-map: replaces in place, one entry, and the range still resolves.
        t.map(0x1000, 0, PAGE * 2, memfd(PAGE * 2)).expect("exact remap");
        assert_eq!(t.len(), 1, "an exact re-map left a duplicate entry");
        assert!(t.resolve(0x1000, (PAGE * 2) as usize).is_some());

        // Adjacent but not overlapping is fine — the guard must not reject legitimate neighbours.
        t.map(0x3000, 0, PAGE, memfd(PAGE)).expect("adjacent map");
        assert_eq!(t.len(), 2);
        assert!(t.map(u64::MAX, 0, PAGE, memfd(PAGE)).is_err(), "iova+size overflow accepted");
        t.clear();
        assert_eq!(t.len(), 0);
    }

    /// `read` is an all-or-nothing operation over one DMA mapping. Cursor DEFINE relies on this:
    /// a pitched sprite that crosses a mapping boundary must be rejected rather than partially copied,
    /// even when an adjacent mapping covers the remaining guest addresses.
    #[test]
    fn read_rejects_partial_cross_mapping_and_address_overflow() {
        const PAGE: u64 = 4096;
        let mut t = DmaTable::new();
        t.map(0x1000, 0, PAGE, memfd(PAGE)).expect("first page");
        t.map(0x2000, 0, PAGE, memfd(PAGE)).expect("adjacent page");

        let mut exact = vec![0xA5; PAGE as usize];
        assert!(t.read(0x1000, &mut exact), "an exact mapped range was rejected");

        let mut crossing = vec![0xA5; 2];
        assert!(
            !t.read(0x1fff, &mut crossing),
            "a read spanning two mappings was partially accepted"
        );
        assert_eq!(crossing, [0xA5; 2], "a rejected read modified its destination");

        let mut wrapped = [0xA5; 2];
        assert!(!t.read(u64::MAX, &mut wrapped), "an overflowing guest range was accepted");
        assert_eq!(wrapped, [0xA5; 2], "an overflowing read modified its destination");
    }
}
