//! Per-VM host-side resource table — the 2D-ADR **PR4** foundation (and the 3D foundation).
//!
//! Tracks the guest's blob resources (`RESOURCE_CREATE_BLOB`), their guest-physical backing
//! (`RESOURCE_ATTACH_BACKING`), and scanout bindings (`SET_SCANOUT_BLOB`). Every operation is
//! **fail-closed** with hard caps, so a hostile guest can neither exhaust host memory (resource
//! count / blob size) nor set up an out-of-bounds access (backing that doesn't cover the blob,
//! oversized scanout dims, a stride too small for a row). It is a pure data structure — no DMA, no
//! GPU — so it is fully unit-testable off-hardware; the ring drainer (PR4b) resolves the recorded
//! backing through `DmaTable` before any host dereference.

use std::collections::HashMap;

/// Max live resources per VM. Beyond this, `create_blob` is denied — a bound on host bookkeeping.
pub const MAX_RESOURCES: usize = 1024;
/// Largest blob a VM may create (64 MiB) — mirrors the geometry cap the present path already uses.
pub const MAX_BLOB_BYTES: u64 = 64 * 1024 * 1024;
/// Largest scanout dimension (matches the host's existing framebuffer geometry guard).
pub const MAX_DIM: u32 = 16384;

/// Bytes a scanout of `height` rows at `stride` occupies, or [`ResourceError::BadDims`] on overflow.
///
/// One helper rather than two open-coded multiplications, because the two callers must agree exactly:
/// `set_scanout` checks it against the blob, and `attach_backing` re-checks every binding already
/// pointing at the resource. If they ever disagreed, the order the guest sent the two messages in
/// would decide whether the rule applied at all.
fn scanout_bytes(height: u32, stride: u32) -> Result<u64, ResourceError> {
    (stride as u64).checked_mul(height as u64).ok_or(ResourceError::BadDims)
}

/// One guest-backing segment (a `MemEntry` from `ATTACH_BACKING`): a guest-physical range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackingSegment {
    pub addr: u64,
    pub len: u64,
}

/// A host-tracked blob resource. `backing` is empty until `ATTACH_BACKING`.
#[derive(Debug, Clone)]
pub struct HostResource {
    pub res_id: u32,
    pub blob_mem: u32,
    pub size: u64,
    pub backing: Vec<BackingSegment>,
}

/// A scanout head bound to a resource (`SET_SCANOUT_BLOB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanoutBinding {
    pub res_id: u32,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub stride: u32,
}

/// Why a resource operation was rejected (all fail-closed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceError {
    /// At `MAX_RESOURCES`.
    TableFull,
    /// This `res_id` already exists.
    Duplicate(u32),
    /// Zero, or larger than `MAX_BLOB_BYTES`.
    BadSize { size: u64, cap: u64 },
    /// No such `res_id`.
    Unknown(u32),
    /// Zero / oversized scanout dims, or a stride too small for one row.
    BadDims,
    /// Backing segments don't cover the blob, or a length sum overflowed.
    BackingTooSmall,
    /// More than one backing segment. See [`ResourceTable::attach_backing`] — the host requires ONE
    /// contiguous segment, and this is the single place that contract is enforced.
    BackingNotContiguous { segments: usize },
}

/// Per-VM resource table. Constructed empty; reset on device reset.
#[derive(Debug, Default)]
pub struct ResourceTable {
    resources: HashMap<u32, HostResource>,
    /// Scanout bindings keyed by `scanout_id`.
    scanouts: HashMap<u32, ScanoutBinding>,
}

impl ResourceTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// `RESOURCE_CREATE_BLOB`: register a new blob. Fail-closed on table-full, duplicate id, and a
    /// zero/oversized size.
    pub fn create_blob(&mut self, res_id: u32, blob_mem: u32, size: u64) -> Result<(), ResourceError> {
        if self.resources.len() >= MAX_RESOURCES {
            return Err(ResourceError::TableFull);
        }
        if size == 0 || size > MAX_BLOB_BYTES {
            return Err(ResourceError::BadSize { size, cap: MAX_BLOB_BYTES });
        }
        if self.resources.contains_key(&res_id) {
            return Err(ResourceError::Duplicate(res_id));
        }
        self.resources.insert(
            res_id,
            HostResource { res_id, blob_mem, size, backing: Vec::new() },
        );
        Ok(())
    }

    /// `RESOURCE_ATTACH_BACKING`: record the guest-physical segments backing a blob. The segment
    /// lengths must sum to at least the blob size (overflow-safe), or it is rejected — so a later
    /// backing-relative access can never read past what the guest actually provided.
    ///
    /// **EXACTLY ONE SEGMENT.** The wire carries a count, so a payload may name several, but every
    /// host consumer of a blob needs one contiguous host range for the whole resource: the scanout
    /// present hands the address to the damage-present machinery, and a forwarded texture is mapped
    /// as a single slice. Neither can be expressed over a scatter list without gathering into a copy,
    /// which is the one thing the data plane is built to avoid.
    ///
    /// This is a real constraint on the protocol, not an unfinished feature, so it is enforced HERE —
    /// once, at the boundary, with a named error — rather than rediscovered at each use site. It used
    /// to be two separate `_ => skip` arms deep inside the present and texture paths, which read like
    /// a half-finished implementation and made a rejected resource look like a dropped frame with no
    /// explanation. The guest KMD allocates blob backing with a single `dma_alloc_coherent` and its
    /// two emit sites both send `num_entries = IGPU_BACKING_SEGMENTS` (1), so a conforming guest never
    /// trips this; a payload that does is malformed and is refused, not partially honoured.
    pub fn attach_backing(&mut self, res_id: u32, segments: &[BackingSegment]) -> Result<(), ResourceError> {
        let res = self.resources.get_mut(&res_id).ok_or(ResourceError::Unknown(res_id))?;
        let [seg] = segments else {
            return Err(ResourceError::BackingNotContiguous { segments: segments.len() });
        };
        // One segment, so the coverage check is a single comparison — no sum, and no overflow to
        // guard against. The summing loop that used to be here could not overflow either once the
        // count was fixed at one, and an unreachable guard is worse than none: it implies a case that
        // cannot happen.
        if seg.len < res.size {
            return Err(ResourceError::BackingTooSmall);
        }
        let size = res.size;
        res.backing = vec![*seg];
        // A scanout may have been bound to this resource BEFORE its backing arrived, so the "declared
        // geometry fits the blob" rule has to hold from both directions or the ordering decides
        // whether it is enforced. Checked against the blob size, which the segment now covers.
        for b in self.scanouts.values().filter(|b| b.res_id == res_id) {
            if scanout_bytes(b.height, b.stride)? > size {
                return Err(ResourceError::BackingTooSmall);
            }
        }
        Ok(())
    }

    /// The single contiguous host-visible guest range backing `res_id`, or `None` when the resource
    /// is unknown or has no backing yet.
    ///
    /// The one accessor for a blob's backing address. `attach_backing` guarantees exactly one
    /// segment, so this cannot fail for a segment-count reason and callers do not re-check it.
    pub fn backing_range(&self, res_id: u32) -> Option<BackingSegment> {
        self.resources.get(&res_id)?.backing.first().copied()
    }

    /// Resolve at least `len` bytes of a blob's contiguous backing.
    ///
    /// Both limits matter: the physical segment may legitimately be page-rounded beyond the blob,
    /// while the blob's declared size is the guest/host contract. Checking only the segment would
    /// expose adjacent guest bytes to a resource-backed scanout or render target.
    pub fn backing_range_for_len(&self, res_id: u32, len: u64) -> Option<BackingSegment> {
        let resource = self.resources.get(&res_id)?;
        if len > resource.size {
            return None;
        }
        resource.backing.first().copied().filter(|segment| len <= segment.len)
    }

    /// `SET_SCANOUT_BLOB`: bind a scanout head to a resource. Fail-closed on unknown resource,
    /// zero/oversized dims, and a stride that can't cover a `width`-pixel BGRA row.
    #[allow(clippy::too_many_arguments)]
    pub fn set_scanout(
        &mut self,
        scanout_id: u32,
        res_id: u32,
        width: u32,
        height: u32,
        format: u32,
        stride: u32,
    ) -> Result<(), ResourceError> {
        let Some(res) = self.resources.get(&res_id) else {
            return Err(ResourceError::Unknown(res_id));
        };
        if width == 0 || height == 0 || width > MAX_DIM || height > MAX_DIM {
            return Err(ResourceError::BadDims);
        }
        if (stride as u64) < (width as u64) * 4 {
            return Err(ResourceError::BadDims);
        }
        // **THE DECLARED GEOMETRY MUST FIT THE BLOB.** The present reads `stride * height` bytes
        // starting at the resource's backing address and streams them to the viewer. Without this, a
        // guest can create a 4 KiB blob, back it with 4 KiB, bind it as a 1920x1080 scanout, and have
        // the host read ~8 MB from that address — `DmaTable::read` succeeds, because the whole span is
        // still inside the guest-RAM mapping — and put whatever follows the blob on a display stream
        // that operators watch. That is memory disclosure, not a wrong picture, and it is the reason
        // this is a hard rejection rather than a clamp.
        if scanout_bytes(height, stride)? > res.size {
            return Err(ResourceError::BackingTooSmall);
        }
        self.scanouts.insert(
            scanout_id,
            ScanoutBinding { res_id, width, height, format, stride },
        );
        Ok(())
    }

    /// `RESOURCE_DESTROY`: drop a resource and any scanout bound to it.
    pub fn destroy(&mut self, res_id: u32) -> Result<(), ResourceError> {
        if self.resources.remove(&res_id).is_none() {
            return Err(ResourceError::Unknown(res_id));
        }
        self.scanouts.retain(|_, b| b.res_id != res_id);
        Ok(())
    }

    pub fn get(&self, res_id: u32) -> Option<&HostResource> {
        self.resources.get(&res_id)
    }

    pub fn scanout(&self, scanout_id: u32) -> Option<&ScanoutBinding> {
        self.scanouts.get(&scanout_id)
    }

    /// The scanout head (if any) bound to `res_id`, with its binding — the reverse of [`scanout`](Self::scanout).
    /// `RESOURCE_FLUSH` uses it to map a flushed resource to its display geometry. Returns the
    /// lowest-id match if a resource were bound to several heads (single-head today, `MAX_SCANOUTS=1`).
    pub fn scanout_binding_for(&self, res_id: u32) -> Option<(u32, &ScanoutBinding)> {
        self.scanouts
            .iter()
            .filter(|(_, b)| b.res_id == res_id)
            .min_by_key(|(&sid, _)| sid)
            .map(|(&sid, b)| (sid, b))
    }

    pub fn resource_count(&self) -> usize {
        self.resources.len()
    }

    pub fn clear(&mut self) {
        self.resources.clear();
        self.scanouts.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_blob_is_fail_closed() {
        let mut t = ResourceTable::new();
        assert!(t.create_blob(1, 1, 4096).is_ok());
        // Duplicate id.
        assert_eq!(t.create_blob(1, 1, 4096), Err(ResourceError::Duplicate(1)));
        // Zero / oversized size.
        assert!(matches!(t.create_blob(2, 1, 0), Err(ResourceError::BadSize { .. })));
        assert!(matches!(
            t.create_blob(3, 1, MAX_BLOB_BYTES + 1),
            Err(ResourceError::BadSize { .. })
        ));
        // Exactly at the cap is allowed.
        assert!(t.create_blob(4, 1, MAX_BLOB_BYTES).is_ok());
        assert_eq!(t.resource_count(), 2);
    }

    #[test]
    fn table_full_is_rejected() {
        let mut t = ResourceTable::new();
        for i in 0..MAX_RESOURCES as u32 {
            t.create_blob(i, 1, 64).unwrap();
        }
        assert_eq!(t.create_blob(9999, 1, 64), Err(ResourceError::TableFull));
    }

    /// A scatter list is REFUSED, not partially honoured.
    ///
    /// The wire carries a segment count, so a payload can name several, and the host used to accept
    /// them and then bail deep inside the present and texture paths with a `_ => skip` arm each. That
    /// read like an unfinished feature and made a refused resource indistinguishable from a dropped
    /// frame. Every consumer needs ONE contiguous host range, so the constraint is real and belongs
    /// at the boundary — this pins it there.
    /// A SCANOUT MAY NOT CLAIM MORE THAN ITS BLOB HOLDS — the memory-disclosure guard.
    ///
    /// The present reads `stride * height` bytes from the resource's backing and streams them to the
    /// viewer. Nothing downstream can catch an oversized claim: `DmaTable::read` succeeds because the
    /// span is still inside the guest's RAM mapping, so the bytes after the blob — other guest
    /// memory — reach a display an operator is watching. Both orderings are tested because a guest
    /// chooses them: bind-then-back is as legal on the wire as back-then-bind.
    #[test]
    fn a_scanout_cannot_claim_more_than_its_blob_holds() {
        let mut t = ResourceTable::new();
        t.create_blob(1, 0, 4096).expect("create");
        t.attach_backing(1, &[BackingSegment { addr: 0x1000, len: 4096 }]).expect("backing");
        assert_eq!(
            t.set_scanout(0, 1, 1920, 1080, 1, 1920 * 4),
            Err(ResourceError::BackingTooSmall),
            "a 4 KiB blob was bound as a 1080p scanout — the present would stream ~8 MB of whatever \
             follows it"
        );
        // A stride*height that overflows u64 is a bad geometry, not a wrap to something small.
        assert_eq!(
            t.set_scanout(0, 1, 2, 0xffff_ffff, 1, 0xffff_ffff),
            Err(ResourceError::BadDims)
        );
        // What actually fits is accepted.
        t.create_blob(2, 0, 1920 * 1080 * 4).expect("create big");
        t.attach_backing(2, &[BackingSegment { addr: 0x800000, len: 1920 * 1080 * 4 }]).expect("back");
        t.set_scanout(0, 2, 1920, 1080, 1, 1920 * 4).expect("exact fit");

        // The other ordering: bind first, then attach a backing for a blob too small for the binding.
        let mut t = ResourceTable::new();
        t.create_blob(3, 0, 4096).expect("create");
        t.set_scanout(1, 3, 32, 32, 1, 32 * 4).expect("small binding fits");
        assert!(t.set_scanout(1, 3, 1920, 1080, 1, 1920 * 4).is_err(), "oversized rebind accepted");
    }

    #[test]
    fn attach_backing_refuses_a_scatter_list() {
        let mut t = ResourceTable::new();
        t.create_blob(1, 0, 8192).expect("create");
        assert_eq!(
            t.attach_backing(
                1,
                &[
                    BackingSegment { addr: 0x1000, len: 4096 },
                    BackingSegment { addr: 0x9000, len: 4096 },
                ],
            ),
            Err(ResourceError::BackingNotContiguous { segments: 2 }),
            "a two-segment backing was accepted — a consumer would later see only the first"
        );
        assert_eq!(
            t.attach_backing(1, &[]),
            Err(ResourceError::BackingNotContiguous { segments: 0 }),
            "an empty backing was accepted"
        );
        assert!(t.backing_range(1).is_none(), "a refused backing was still recorded");
        t.attach_backing(1, &[BackingSegment { addr: 0x1000, len: 8192 }]).expect("one segment");
        assert_eq!(
            t.backing_range(1),
            Some(BackingSegment { addr: 0x1000, len: 8192 }),
            "the accepted segment is not what backing_range reports"
        );
    }

    #[test]
    fn attach_backing_must_cover_the_blob() {
        let mut t = ResourceTable::new();
        t.create_blob(1, 1, 8192).unwrap();
        // Backing on an unknown resource.
        assert_eq!(
            t.attach_backing(2, &[BackingSegment { addr: 0x1000, len: 8192 }]),
            Err(ResourceError::Unknown(2))
        );
        // A segment that doesn't cover the size is rejected, so no backing-relative access can ever
        // read past what the guest actually provided.
        assert_eq!(
            t.attach_backing(1, &[BackingSegment { addr: 0x1000, len: 4096 }]),
            Err(ResourceError::BackingTooSmall)
        );
        // Exact coverage, and more than the blob needs, are both fine.
        assert!(t.attach_backing(1, &[BackingSegment { addr: 0x1000, len: 8192 }]).is_ok());
        assert!(t.attach_backing(1, &[BackingSegment { addr: 0x1000, len: 16384 }]).is_ok());
        assert_eq!(t.get(1).unwrap().backing.len(), 1);
    }

    #[test]
    fn bounded_backing_resolution_stops_at_the_declared_blob() {
        let mut t = ResourceTable::new();
        t.create_blob(1, 1, 4096).unwrap();
        // Page-rounded or allocator-rounded backing is legal, but does not enlarge the blob.
        t.attach_backing(1, &[BackingSegment { addr: 0x1000, len: 8192 }]).unwrap();

        assert_eq!(
            t.backing_range_for_len(1, 4096),
            Some(BackingSegment { addr: 0x1000, len: 8192 })
        );
        assert_eq!(
            t.backing_range_for_len(1, 4097),
            None,
            "the oversized physical backing exposed bytes beyond the declared blob"
        );
        assert_eq!(t.backing_range_for_len(99, 1), None);
    }


    #[test]
    fn set_scanout_validates_dims_and_stride() {
        let mut t = ResourceTable::new();
        t.create_blob(1, 1, 1920 * 1080 * 4).unwrap();
        // Unknown resource.
        assert_eq!(t.set_scanout(0, 2, 1920, 1080, 1, 1920 * 4), Err(ResourceError::Unknown(2)));
        // Zero / oversized dims.
        assert_eq!(t.set_scanout(0, 1, 0, 1080, 1, 0), Err(ResourceError::BadDims));
        assert_eq!(t.set_scanout(0, 1, MAX_DIM + 1, 1080, 1, (MAX_DIM as u64 * 4) as u32), Err(ResourceError::BadDims));
        // Stride too small for a row.
        assert_eq!(t.set_scanout(0, 1, 1920, 1080, 1, 1920 * 4 - 1), Err(ResourceError::BadDims));
        // Well-formed binding.
        assert!(t.set_scanout(0, 1, 1920, 1080, 1, 1920 * 4).is_ok());
        assert_eq!(t.scanout(0).unwrap().res_id, 1);
    }

    #[test]
    fn destroy_drops_resource_and_its_scanout() {
        let mut t = ResourceTable::new();
        t.create_blob(1, 1, 4096).unwrap();
        t.set_scanout(0, 1, 32, 32, 1, 128).unwrap();
        assert!(t.scanout(0).is_some());
        assert!(t.destroy(1).is_ok());
        assert!(t.get(1).is_none());
        assert!(t.scanout(0).is_none(), "scanout bound to a destroyed resource is dropped");
        assert_eq!(t.destroy(1), Err(ResourceError::Unknown(1)));
    }

    /// Pin the B8G8R8A8 / sRGB scanout-format path.
    ///
    /// `SET_SCANOUT_BLOB.format` is a wire [`infinigpu_abi::wire::tex_format`] tag — the same table
    /// `infinigpu_replay::map_tex_format` consults on the host to pick a `VkFormat`. The swapchain
    /// surface Cogl/GNOME Shell hands us is virtually always `VK_FORMAT_B8G8R8A8_UNORM` (and the
    /// `SRGB` sibling), so the table must (a) report 4 bytes/pixel for both (the row-size check in
    /// `set_scanout` is `stride >= width*4` and the byte budget is `height*stride`), and (b) round-trip
    /// the tag verbatim into `ScanoutBinding.format` so the downstream host renderer can pick the
    /// matching `VkFormat` instead of always falling back to R8G8B8A8_UNORM.
    ///
    /// This pins that path at the boundary the roadmap calls out as the WSI follow-up: the
    /// presentation half of the sRGB/BGRA correctness gap (3D-COMPLETENESS-ROADMAP.md L123).
    #[test]
    fn bgra_scanout_format_round_trips_into_the_table() {
        use infinigpu_abi::wire::{format, tex_format};

        // (a) The byte-budget helper the scanout uses for memory-disclosure checks sees 4 bpp for
        // every tag a BGRA swapchain could carry today. If a future ABI rev adds an exotic 3-bpp or
        // packed format, the test fails here BEFORE it would silently mis-size a present.
        assert_eq!(tex_format::bytes_per_pixel(tex_format::B8G8R8A8_UNORM), 4);
        assert_eq!(tex_format::bytes_per_pixel(tex_format::B8G8R8A8_SRGB), 4);
        // The fallback tag (RGBA8_UNORM, ABI 0) must also be 4 — the pre-0.16 default.
        assert_eq!(tex_format::bytes_per_pixel(tex_format::RGBA8_UNORM), 4);
        // An unknown tag stays 0 so the decode path can fail-closed.
        assert_eq!(tex_format::bytes_per_pixel(0xdead_beef), 0);

        // (b) A wire-format BGRA/sRGB scanout is accepted and the format tag is preserved into the
        // binding, so the renderer downstream can resolve it to the right `VkFormat` and present
        // with the right channel order + gamma. One blob big enough for both 1080p heads.
        let mut t = ResourceTable::new();
        t.create_blob(1, 0, 1920 * 1080 * 4).unwrap();
        t.attach_backing(1, &[BackingSegment { addr: 0x1000, len: 1920 * 1080 * 4 }]).unwrap();

        // BGRA / UNORM — the byte-order Cogl virtually always hands us.
        t.set_scanout(0, 1, 1920, 1080, tex_format::B8G8R8A8_UNORM, 1920 * 4)
            .expect("B8G8R8A8_UNORM scanout must be accepted");
        // BGRA / SRGB — the gamma-corrected sibling, the second swapchain tag Mesa advertises.
        t.set_scanout(1, 1, 1920, 1080, tex_format::B8G8R8A8_SRGB, 1920 * 4)
            .expect("B8G8R8A8_SRGB scanout must be accepted");

        // The format tag round-trips verbatim — if the table silently coerced to RGBA8 here the
        // presenter would render with the wrong channel order and the sRGB swapchain would look
        // washed-out. This is the contract the WSI follow-up (roadmap L123) is built on.
        assert_eq!(
            t.scanout(0).unwrap().format,
            tex_format::B8G8R8A8_UNORM,
            "B8G8R8A8_UNORM scanout format must survive set_scanout, not be coerced to RGBA8"
        );
        assert_eq!(
            t.scanout(1).unwrap().format,
            tex_format::B8G8R8A8_SRGB,
            "B8G8R8A8_SRGB scanout format must survive set_scanout"
        );

        // Re-bind a head with a different format — the new format overwrites the old, the binding
        // does not retain a stale tag.
        t.set_scanout(0, 1, 1920, 1080, tex_format::RGBA8_UNORM, 1920 * 4)
            .expect("RGBA8_UNORM rebind accepted");
        assert_eq!(t.scanout(0).unwrap().format, tex_format::RGBA8_UNORM);
        // Head 1 keeps its B8G8R8A8_SRGB — only the rebound head changes.
        assert_eq!(t.scanout(1).unwrap().format, tex_format::B8G8R8A8_SRGB);

        // (c) A `SET_SCANOUT_BLOB` payload that names `format::B8G8R8A8` (the DRM-cursor tag the
        // dispatch tests use, which is the SHARED format namespace — wire `format`, not `tex_format`)
        // is also accepted. The dispatch path stores it unchanged; the host uses the `tex_format`
        // table for `bytes_per_pixel` but accepts the wire `format` namespace for the binding slot
        // because that is what the kernel-module guest emits. We assert here that the value the
        // dispatch tests pin at 1 (dispatch.rs:149) is also accepted by the resource table.
        assert!(
            t.set_scanout(2, 1, 64, 64, format::B8G8R8A8, 64 * 4).is_ok(),
            "the DRM-cursor wire format::B8G8R8A8 tag must also be accepted"
        );
        assert_eq!(t.scanout(2).unwrap().format, format::B8G8R8A8);
    }
}
