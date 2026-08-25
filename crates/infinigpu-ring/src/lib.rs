//! # infinigpu-ring
//!
//! A `no_std`, allocation-free **single-producer / single-consumer** descriptor
//! ring with seqno completion — the data-structure half of the wire protocol
//! (ADR-0004, research/11 §2). The guest is the producer (submits descriptors),
//! the host is the consumer (drains and retires them); a monotonic **retired
//! seqno** word publishes completion so fences resolve without a second ring.
//!
//! The ring is a *view* over caller-provided memory ([`Ring::from_parts`]): in
//! production those are the mmap'd shared index page + the descriptor array in
//! guest RAM. The crate itself allocates nothing.
//!
//! ## Memory ordering
//!
//! Producer owns `tail`/`seqno_submit`; consumer owns `head`/`seqno_retired`/
//! `status`. The publish protocol is the classic SPSC pair — producer writes the
//! slot then `Release`-stores `tail`; consumer `Acquire`-loads `tail` before
//! reading the slot (symmetrically for `head`). This establishes the
//! happens-before that makes the slot data race-free. The ordering is verified
//! under [`loom`](https://docs.rs/loom) (see `tests/loom_ring.rs`), per ADR-0004.
//!
//! ## The producer is not assumed to be cooperative
//!
//! In production the producer is a **guest**, and a guest can violate the protocol:
//! publish `tail`, then keep rewriting the slot it just published. The ordering above
//! still buys the consumer everything it can — it is what makes the *first* observation
//! of a slot well-defined — but it cannot buy exclusivity. So the consumer reads slots
//! with `read_volatile` and treats the result as **attacker-chosen input**, never as a
//! value the protocol vouches for; every field is re-validated downstream before it
//! reaches anything that acts on it.
//!
//! That is also why `T` carries a bit-pattern requirement (see [`Ring`]): a concurrent
//! rewrite of a plain-old-data descriptor yields a wrong number, which validation
//! catches, while the same rewrite of a type with invalid bit patterns would be
//! undefined behaviour, which nothing downstream can catch.

#![cfg_attr(not(test), no_std)]
#![allow(clippy::missing_safety_doc)]

use core::marker::PhantomData;

/// Atomics + interior-mutability cell, sourced from `loom` under `--cfg loom` and
/// from `core` otherwise, so the exact same ring code is model-checked and shipped.
mod sync {
    #[cfg(loom)]
    pub use loom::cell::UnsafeCell;
    #[cfg(loom)]
    pub use loom::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};

    #[cfg(not(loom))]
    pub use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};

    // A tiny shim giving `core::cell::UnsafeCell` the same `with`/`with_mut`
    // closure API loom uses, so ring code is identical in both builds.
    #[cfg(not(loom))]
    #[derive(Debug)]
    pub struct UnsafeCell<T>(core::cell::UnsafeCell<T>);

    #[cfg(not(loom))]
    impl<T> UnsafeCell<T> {
        #[inline]
        pub const fn new(v: T) -> Self {
            Self(core::cell::UnsafeCell::new(v))
        }
        #[inline]
        pub fn with<R>(&self, f: impl FnOnce(*const T) -> R) -> R {
            f(self.0.get())
        }
        #[inline]
        pub fn with_mut<R>(&self, f: impl FnOnce(*mut T) -> R) -> R {
            f(self.0.get())
        }
    }
}

use sync::{fence, AtomicU32, AtomicU64, Ordering, UnsafeCell};

/// One ring slot. Under the SPSC protocol the producer writes a slot before publishing
/// `tail` and the consumer reads it before `head` frees it, so a *cooperative* pair never
/// touches one slot concurrently. When the producer is a guest that ignores the protocol,
/// the consumer's `read_volatile` keeps the read defined and hands the result to
/// validation — see the crate-level "producer is not assumed to be cooperative".
#[repr(transparent)]
pub struct Slot<T>(UnsafeCell<T>);

// SAFETY: the tail/head Release/Acquire edges order every protocol-abiding access to a
// slot. They do not, by themselves, exclude a producer that keeps writing a slot it has
// already published — the consumer handles that case by reading with `read_volatile`
// (defined for the bit patterns `T` is required to accept) rather than by assuming
// exclusivity, so no access through this type is undefined even against a hostile guest.
unsafe impl<T: Send> Sync for Slot<T> {}

#[cfg(not(loom))]
impl<T> Slot<T> {
    /// `const` so slot arrays can be statically initialised in the guest driver.
    #[inline]
    pub const fn new(v: T) -> Self {
        Slot(UnsafeCell::new(v))
    }
}

#[cfg(loom)]
impl<T> Slot<T> {
    #[inline]
    pub fn new(v: T) -> Self {
        Slot(UnsafeCell::new(v))
    }
}

/// The atomic index words — the runtime, in-memory view of
/// [`infinigpu_abi::wire::RingIndices`]. Field semantics and ownership match that
/// struct exactly; only the representation (atomics vs. plain ints) differs.
///
/// `#[repr(C, align(64))]` makes the (non-loom) layout **byte-identical** to `RingIndices`
/// (`tail@0, head@4, seqno_submit@8, seqno_retired@16, status@24`, one 64-byte cacheline), so the
/// host can run this loom-verified SPSC protocol directly over the guest-shared sparse-mmap index
/// page via [`Indices::from_ptr`] — no copy, no separate host mirror. (Under `--cfg loom` the
/// fields are loom's instrumented atomics, which are not layout-compatible; `from_ptr` is therefore
/// non-loom only, and loom tests use an owned `Indices`.)
#[derive(Debug)]
#[repr(C, align(64))]
pub struct Indices {
    tail: AtomicU32,
    head: AtomicU32,
    seqno_submit: AtomicU64,
    seqno_retired: AtomicU64,
    status: AtomicU32,
}

impl Indices {
    #[inline]
    pub fn new() -> Self {
        Self {
            tail: AtomicU32::new(0),
            head: AtomicU32::new(0),
            seqno_submit: AtomicU64::new(0),
            seqno_retired: AtomicU64::new(0),
            status: AtomicU32::new(0),
        }
    }
}

#[cfg(not(loom))]
impl Indices {
    /// Reinterpret a shared-page pointer as the atomic index words, so the SPSC protocol runs
    /// directly over the guest-shared index page.
    ///
    /// # Safety
    /// `ptr` must point to at least 64 readable+writable bytes laid out as [`Indices`]
    /// (== `RingIndices`), aligned to 64, valid for `'a`, and be the sole typed view (all access
    /// goes through the returned atomics). An all-zero page is a valid, empty ring.
    #[inline]
    pub unsafe fn from_ptr<'a>(ptr: *const u8) -> &'a Indices {
        &*(ptr as *const Indices)
    }
}

// Layout pinned to the wire struct (non-loom only — loom atomics are not repr-compatible).
#[cfg(not(loom))]
const _: () = {
    use core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<Indices>() == size_of::<infinigpu_abi::wire::RingIndices>());
    assert!(size_of::<Indices>() == 64);
    assert!(align_of::<Indices>() == 64);
    assert!(offset_of!(Indices, tail) == 0x00);
    assert!(offset_of!(Indices, head) == 0x04);
    assert!(offset_of!(Indices, seqno_submit) == 0x08);
    assert!(offset_of!(Indices, seqno_retired) == 0x10);
    assert!(offset_of!(Indices, status) == 0x18);
};

impl Default for Indices {
    fn default() -> Self {
        Self::new()
    }
}

/// Errors from ring operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingError {
    /// Capacity is not a non-zero power of two, or slots/capacity disagree.
    BadGeometry,
    /// The ring is full (producer) — retry after the consumer drains.
    Full,
    /// The guest-published producer index is more than one capacity ahead of the consumer.
    CorruptDistance,
}

/// Per-ring status bits published by the consumer in [`Indices::status`].
pub mod status {
    /// The producer published an impossible tail/head distance; reset is required.
    pub const TRANSPORT_FAULT: u32 = 1 << 0;
}

/// An SPSC descriptor ring viewed over caller-provided `slots` + `indices`.
///
/// `capacity` (== `slots.len()`) must be a power of two. The same `Ring` value
/// exposes both ends; by the SPSC contract exactly one thread calls the producer
/// methods ([`push`](Ring::push)) and one calls the consumer methods
/// ([`pop`](Ring::pop)).
///
/// **Requirement on `T` when the slots live in memory the other side can write**
/// (i.e. every production ring, whose slots are in guest RAM): every bit pattern of
/// `T`'s size must be a valid `T` — plain-old-data integers and `repr(C)` aggregates
/// of them, as the wire `Descriptor` is. `Copy` alone does not give
/// that; `bool`, `char`, and fieldless enums are `Copy` and still have invalid bit
/// patterns. The reason is in the crate docs: a hostile producer can rewrite a slot
/// mid-read, and the resulting value has to be *wrong* rather than *undefined*.
pub struct Ring<'a, T: Copy> {
    slots: &'a [Slot<T>],
    idx: &'a Indices,
    mask: u32,
    _pd: PhantomData<T>,
}

impl<'a, T: Copy> Ring<'a, T> {
    /// Build a ring view. `slots.len()` must be a non-zero power of two ≤ `u32::MAX`.
    pub fn from_parts(slots: &'a [Slot<T>], idx: &'a Indices) -> Result<Self, RingError> {
        let cap = slots.len();
        if cap == 0 || !cap.is_power_of_two() || cap > u32::MAX as usize {
            return Err(RingError::BadGeometry);
        }
        Ok(Ring {
            slots,
            idx,
            mask: (cap - 1) as u32,
            _pd: PhantomData,
        })
    }

    #[inline]
    pub fn capacity(&self) -> u32 {
        self.mask + 1
    }

    /// Number of unconsumed entries (observed; may be stale by the time it returns).
    #[inline]
    pub fn len(&self) -> u32 {
        let tail = self.idx.tail.load(Ordering::Acquire);
        let head = self.idx.head.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    // ---- Producer side (guest) — owns `tail`, `seqno_submit` ----

    /// Publish one entry. Returns the assigned submission seqno on success, or
    /// [`RingError::Full`]. Producer-only.
    pub fn push(&self, item: T) -> Result<u64, RingError> {
        let tail = self.idx.tail.load(Ordering::Relaxed); // producer owns tail
        let head = self.idx.head.load(Ordering::Acquire); // observe freed slots
        if tail.wrapping_sub(head) >= self.capacity() {
            return Err(RingError::Full);
        }

        let slot = &self.slots[(tail & self.mask) as usize];
        // SAFETY: slot `tail & mask` is free (checked above) and not aliased by
        // the consumer, which cannot reach it until we publish `tail` below.
        slot.0.with_mut(|p| unsafe { p.write(item) });

        // 1-based and monotonic over the FULL 64-bit space, taken from the producer-owned
        // `seqno_submit` rather than widened from the 32-bit ring index. `tail + 1 as u64` agrees
        // with this only until the index wraps, after 2^32 submissions; past that it restarts near
        // zero while `seqno_retired` — a u64 the consumer keeps climbing — does not, so every fence
        // comparison inverts and the guest sees work as complete the moment it is queued. The wire
        // struct already reserves 64 bits for exactly this; nothing was using them.
        //
        // Relaxed is correct on both halves: this field is producer-owned, and the happens-before the
        // consumer needs is carried by the Release store of `tail` below.
        let seqno = self.idx.seqno_submit.load(Ordering::Relaxed).wrapping_add(1);
        self.idx.seqno_submit.store(seqno, Ordering::Relaxed);

        // Release: everything above (slot write) happens-before the consumer's
        // Acquire load of `tail`.
        self.idx.tail.store(tail.wrapping_add(1), Ordering::Release);
        Ok(seqno)
    }

    // ---- Consumer side (host) — owns `head`, `seqno_retired`, `status` ----

    /// Consume one entry, distinguish an empty ring from corrupt producer indices. Consumer-only.
    pub fn try_pop(&self) -> Result<Option<T>, RingError> {
        let head = self.idx.head.load(Ordering::Relaxed); // consumer owns head
        let tail = self.idx.tail.load(Ordering::Acquire); // observe published slots
        let available = tail.wrapping_sub(head);
        if available == 0 {
            return Ok(None);
        }
        if available > self.capacity() {
            // A guest owns `tail` and can publish an impossible distance. Do not replay stale slots:
            // even a stale descriptor can be structurally valid, so downstream validation cannot
            // detect it. Leave `head` untouched and require the transport to reset the ring.
            return Err(RingError::CorruptDistance);
        }

        let slot = &self.slots[(head & self.mask) as usize];
        // SAFETY: slot `head & mask` was published (Acquire on `tail` synchronises with the
        // producer's Release), so it is initialised and readable for the ring's lifetime.
        //
        // A protocol-abiding producer will not touch it again until we advance `head`. A guest
        // is not obliged to be one, and may keep rewriting the slot it just published — which
        // is why this is `read_volatile` and not `read`. A plain `read` is only sound when the
        // compiler may assume nothing else writes the location; here something else demonstrably
        // may, so the assumption would be false and the read a data race (UB), not merely a
        // stale value. `read_volatile` yields exactly one load of an arbitrary-but-defined
        // value, and `T`'s bit-pattern requirement (see the type docs) makes every such value a
        // valid `T`. The caller validates what comes out — `pop` promises a well-formed read,
        // never a trustworthy one.
        let item = slot.0.with(|p| unsafe { p.read_volatile() });

        // Release: the slot read happens-before the producer sees the slot freed.
        self.idx.head.store(head.wrapping_add(1), Ordering::Release);
        Ok(Some(item))
    }

    /// Consume one entry, or `None` if empty or corrupt. Prefer [`Ring::try_pop`] in transports
    /// that can surface corruption; this compatibility wrapper preserves the original API.
    #[inline]
    pub fn pop(&self) -> Option<T> {
        self.try_pop().ok().flatten()
    }

    /// Publish the highest retired seqno (completion). Consumer-only. Signalling
    /// the guest (MSI-X) is the transport's job; this only publishes the word.
    #[inline]
    pub fn retire(&self, seqno: u64) {
        self.idx.seqno_retired.store(seqno, Ordering::Release);
    }

    /// Observe the highest retired seqno. Any side; guest uses it to resolve fences.
    #[inline]
    pub fn retired(&self) -> u64 {
        self.idx.seqno_retired.load(Ordering::Acquire)
    }

    /// Highest submitted seqno (producer-published).
    #[inline]
    pub fn submitted(&self) -> u64 {
        self.idx.seqno_submit.load(Ordering::Acquire)
    }

    /// A submission with `out_fence == seqno` is done once `retired() >= seqno`
    /// (wrap-safe over the 64-bit space).
    #[inline]
    pub fn is_fence_signaled(&self, seqno: u64) -> bool {
        // ONE load. Two calls to `retired()` could observe different values — the consumer retires
        // concurrently — so the pair could disagree, and the `>=` half is not wrap-safe anyway: it is
        // the thing the first half exists to replace. The subtraction alone is the wrap-safe form,
        // and with a single observation it is also self-consistent.
        self.retired().wrapping_sub(seqno) < (1u64 << 63)
    }

    /// Consumer sets per-ring status/error bits (`Release`).
    #[inline]
    pub fn set_status(&self, bits: u32) {
        self.idx.status.store(bits, Ordering::Release);
        fence(Ordering::Release);
    }

    /// Read per-ring status/error bits.
    #[inline]
    pub fn status(&self) -> u32 {
        self.idx.status.load(Ordering::Acquire)
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    fn make(cap: usize) -> (alloc_vec::Vec<Slot<u64>>, Indices) {
        let mut v = alloc_vec::Vec::with_capacity(cap);
        for _ in 0..cap {
            v.push(Slot::new(0u64));
        }
        (v, Indices::new())
    }

    // std is available under `cfg(test)`, so lean on it for the test harness only.
    mod alloc_vec {
        pub use std::vec::Vec;
    }

    #[test]
    fn rejects_non_power_of_two() {
        let (slots, idx) = make(3);
        assert_eq!(
            Ring::from_parts(&slots, &idx).err(),
            Some(RingError::BadGeometry)
        );
    }


    /// **The completion seqno must outlive the 32-bit ring index.**
    ///
    /// It used to be `tail.wrapping_add(1) as u64`, which agrees with a real 64-bit counter only
    /// until the index wraps after 2^32 submissions. Past that it restarts near zero while
    /// `seqno_retired` — a u64 the consumer keeps climbing — does not, so `is_fence_signaled` reports
    /// every new submission as already complete and the guest reuses buffers the host is still
    /// reading. Hours of uptime, then silent corruption; nothing in a short test would ever see it.
    #[test]
    fn the_submit_seqno_does_not_restart_when_the_ring_index_wraps() {
        let (slots, idx) = make(4);
        // Walk the producer index to the 32-bit boundary without touching seqno_submit, which is
        // where a long-lived ring ends up.
        idx.tail.store(u32::MAX, Ordering::Relaxed);
        idx.head.store(u32::MAX, Ordering::Relaxed);
        idx.seqno_submit.store(u32::MAX as u64, Ordering::Relaxed);
        let r = Ring::from_parts(&slots, &idx).unwrap();

        let last = r.push(1u64).expect("push at the boundary");
        assert_eq!(last, 1u64 << 32, "the seqno wrapped with the index instead of carrying");
        let next = r.push(2u64).expect("push past the boundary");
        assert!(next > last, "the seqno went backwards across the index wrap ({last} -> {next})");

        // A fence for work that has NOT retired must not read as signalled.
        assert!(!r.is_fence_signaled(next), "unretired work reported complete");
        r.retire(next);
        assert!(r.is_fence_signaled(next), "retired work reported incomplete");
        assert!(r.is_fence_signaled(last), "an earlier seqno regressed to incomplete");
    }

    #[test]
    fn corrupt_tail_cannot_replay_stale_slots() {
        let (slots, idx) = make(4);
        let ring = Ring::from_parts(&slots, &idx).unwrap();
        ring.push(0xCAFE).unwrap();
        assert_eq!(ring.pop(), Some(0xCAFE));

        // A hostile guest advances its producer-owned tail beyond the ring capacity without
        // publishing slots. Before the bound check, pop() returned the stale 0xCAFE descriptor
        // again and advanced head, allowing a valid-looking command to execute repeatedly.
        idx.tail.store(6, Ordering::Release);
        assert_eq!(ring.try_pop(), Err(RingError::CorruptDistance));
        assert_eq!(ring.pop(), None, "compatibility API must also fail closed");
        assert_eq!(
            idx.head.load(Ordering::Relaxed),
            1,
            "corrupt input must not advance head"
        );
    }

    #[test]
    fn push_pop_fifo() {
        let (slots, idx) = make(4);
        let ring = Ring::from_parts(&slots, &idx).unwrap();
        assert!(ring.is_empty());
        for i in 0..4u64 {
            assert_eq!(ring.push(i * 10).unwrap(), i + 1);
        }
        // capacity 4 is now full
        assert_eq!(ring.push(999).err(), Some(RingError::Full));
        for i in 0..4u64 {
            assert_eq!(ring.pop(), Some(i * 10));
        }
        assert_eq!(ring.pop(), None);
    }

    #[test]
    fn wraps_around_indefinitely() {
        let (slots, idx) = make(2);
        let ring = Ring::from_parts(&slots, &idx).unwrap();
        // Push/pop far past capacity to exercise index wraparound.
        for i in 0..1000u64 {
            assert_eq!(ring.push(i).unwrap(), i + 1);
            assert_eq!(ring.pop(), Some(i));
        }
        assert!(ring.is_empty());
        assert_eq!(ring.submitted(), 1000);
    }

    #[test]
    fn fence_signaling_is_monotonic() {
        let (slots, idx) = make(2);
        let ring = Ring::from_parts(&slots, &idx).unwrap();
        assert!(!ring.is_fence_signaled(5));
        ring.retire(4);
        assert!(!ring.is_fence_signaled(5));
        ring.retire(5);
        assert!(ring.is_fence_signaled(5));
        assert!(ring.is_fence_signaled(4));
    }

    #[test]
    fn spsc_two_threads_lossless() {
        use std::sync::Arc;
        struct Storage {
            slots: Vec<Slot<u64>>,
            idx: Indices,
        }
        // SAFETY: Slot<u64>: Sync (SPSC), Indices is atomics → Storage is Sync.
        unsafe impl Sync for Storage {}

        const N: u64 = 100_000;
        let mut slots = Vec::new();
        for _ in 0..8 {
            slots.push(Slot::new(0u64));
        }
        let store = Arc::new(Storage {
            slots,
            idx: Indices::new(),
        });

        let prod = {
            let store = Arc::clone(&store);
            std::thread::spawn(move || {
                let ring = Ring::from_parts(&store.slots, &store.idx).unwrap();
                let mut i = 1u64;
                while i <= N {
                    if ring.push(i).is_ok() {
                        i += 1;
                    } else {
                        std::hint::spin_loop();
                    }
                }
            })
        };

        let ring = Ring::from_parts(&store.slots, &store.idx).unwrap();
        let mut expected = 1u64;
        while expected <= N {
            if let Some(v) = ring.pop() {
                assert_eq!(v, expected, "SPSC delivered out of order / lost an item");
                expected += 1;
            } else {
                std::hint::spin_loop();
            }
        }
        prod.join().unwrap();
        assert_eq!(expected, N + 1);
    }
}
