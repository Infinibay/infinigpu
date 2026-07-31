//! FFI declarations for the guest PR4 ring-producer C reference (`csrc/guest_ring_ref.c`), plus
//! thin safe wrappers. The C reference is the exact wire-protocol logic the Linux `.ko`
//! (`guest/linux/infinigpu.c`) uses to drive a real DMA-resident ring; the value of this crate is
//! `tests/interop.rs`, which builds a ring + `RESOURCE_*` stream with these functions and drains it
//! with the *tested* Rust device consumer (`infinigpu_device::drain` + `dispatch`), proving the
//! guest↔device PR4 protocol interoperates entirely off-hardware.
//!
//! The wrappers take raw base pointers + byte offsets (a single caller-owned buffer stands in for
//! guest RAM) and are `unsafe` for the same reason the device's `host_ptr` path is: the caller must
//! guarantee the offsets stay in bounds of the backing allocation.

/// Mirror of the C `struct ForwardedUbo` (guest/icd/infinigpu_forwarded.h) — one uniform buffer to
/// forward: its bytes, length, and the `(set, binding)` the guest bound it at. Passed as an array to
/// the cmdlist encoder (ABI 0.14 multi-UBO; `set` since 0.31). `#[repr(C)]` so the field layout
/// matches the C struct byte-for-byte.
#[repr(C)]
struct ForwardedUbo {
    data: *const u8,
    len: u32,
    binding: u32,
    set: u32,
}

unsafe extern "C" {
    fn igpu_gref_push(
        idx_base: *mut u8,
        desc_base: *mut u8,
        cap: u32,
        msg_type: u32,
        data_offset: u32,
        len: u32,
    ) -> u64;
    fn igpu_gref_retired(idx_base: *const u8) -> u64;
    fn igpu_gref_create_blob(buf: *mut u8, res_id: u32, size: u64) -> u32;
    fn igpu_gref_attach_backing(buf: *mut u8, res_id: u32, addr: u64, len: u64) -> u32;
    fn igpu_gref_set_scanout(
        buf: *mut u8,
        scanout_id: u32,
        res_id: u32,
        w: u32,
        h: u32,
        fmt: u32,
        stride: u32,
    ) -> u32;
    fn igpu_gref_flush(buf: *mut u8, res_id: u32, x: u32, y: u32, w: u32, h: u32) -> u32;

    // ABI 0.24 segment batching: the C header encoder shared with the ICD, plus a tiny shim that
    // exposes the C-side layout constant so the test cannot silently disagree with it.
    fn infinigpu_encode_batch_header(
        out: *mut u8,
        cap: usize,
        width: u32,
        height: u32,
        color_format: u32,
        seg_lens: *const u32,
        seg_count: u32,
    ) -> usize;
    fn igpu_gref_batch_data_offset() -> usize;

    // The forwarded-draw encoder shared with the Mesa ICD (guest/icd/infinigpu_forwarded.c).
    fn infinigpu_encode_forwarded(
        out: *mut u8,
        cap: usize,
        width: u32,
        height: u32,
        bg: *const f32,
        scanout_addr: u64,
        color_format: u32,
        vertex_count: u32,
        topology: u32,
        vspirv: *const u32,
        vspirv_words: u32,
        fspirv: *const u32,
        fspirv_words: u32,
        vertex_entry: *const std::os::raw::c_char,
        fragment_entry: *const std::os::raw::c_char,
    ) -> usize;

    // The Phase-2b forwarded command-list encoder (a real mesh) — same source file, shared with the
    // Mesa ICD. attrs/draws are passed as raw bytes (repr(C) wire structs) to avoid re-declaring the
    // C structs in Rust; the C reads them as VertexAttrWire[]/DrawCmdWire[].
    #[allow(clippy::too_many_arguments)]
    fn infinigpu_encode_forwarded_cmdlist(
        out: *mut u8,
        cap: usize,
        width: u32,
        height: u32,
        bg: *const f32,
        scanout_addr: u64,
        color_format: u32,
        vspirv: *const u32,
        vspirv_words: u32,
        fspirv: *const u32,
        fspirv_words: u32,
        vertex_entry: *const std::os::raw::c_char,
        fragment_entry: *const std::os::raw::c_char,
        vertex_stride: u32,
        attrs: *const u8,
        attr_count: u32,
        vertex_data: *const u8,
        vertex_data_len: u32,
        // ABI 0.23 per-INSTANCE stream (binding 1). 0/NULL/0 ⇒ absent, the pre-0.23 payload.
        instance_stride: u32,
        instance_data: *const u8,
        instance_data_len: u32,
        index_data: *const u8,
        index_data_len: u32,
        index_type: u32,
        topology: u32,
        depth_flags: u32,
        push_const: *const u8,
        push_const_len: u32,
        ubos: *const ForwardedUbo,
        ubo_count: u32,
        ssbo: *const u8,
        ssbo_len: u32,
        ssbo_binding: u32,
        draws: *const u8,
        draw_count: u32,
        texs: *const u8,
        tex_count: u32,
        tex_binding: u32,
        texpix: *const u8,
        texpix_len: u32,
        raster_flags: u32,
        color_write_mask: u32,
        clear_rect: *const i32,
        blend_constants: *const f32,
        // ABI 0.25 MULTISAMPLE. This MUST be declared: the C definition
        // (guest/icd/infinigpu_forwarded.h) takes it as its final parameter, and omitting it here is
        // undefined behaviour — the encoder reads the sample count from an uninitialised stack slot
        // and stamps it into every payload's `ForwardedCmdListTail::raster_samples`. It was masked
        // only because the device clamps anything that is not 2 or 4 back to 1; the moment the stale
        // slot happened to hold a 2 or a 4 (both very common small integers here — a draw count, an
        // attr count, a stride) the fixture would silently become a multisample payload and the
        // byte-for-byte batch fixtures would stop being reproducible across build profiles.
        raster_samples: u32,
        // ABI 0.28 POLYGON MODE, declared for the same reason raster_samples is: the C definition
        // requires it, and an argument the Rust side omits is read off an uninitialised stack slot.
        polygon_mode: u32,
        // ABI 0.30 INPUT FLAGS (primitive restart), declared for the same reason the two above are:
        // the C definition requires it, and an argument the Rust side omits is read off an
        // uninitialised stack slot. It bites harder than its predecessors did — the host now REJECTS
        // an input_flags word carrying a bit it does not know, so a stale slot does not skew a
        // fixture, it fails the decode outright.
        input_flags: u32,
        // ABI 0.32 MULTIPLE RENDER TARGETS: `extras` is `extra_count` ColorAttachmentWire records
        // for colour attachments 1..N. Declared for the same reason the three above are — the C
        // definition takes them, and an argument the Rust side omits is read off an uninitialised
        // stack slot. NULL/0 ⇒ a single-target pass, the pre-0.32 payload byte for byte.
        extras: *const infinigpu_abi::wire::ColorAttachmentWire,
        extra_count: u32,
        // ABI 0.33 STENCIL + the raster_flags overflow word, declared for the same reason every
        // parameter above is: the C definition takes them, and an argument the Rust side omits is
        // read off an uninitialised stack slot. This crate exists precisely to catch that class of
        // drift — the first run after the C signature grew and this did not SIGSEGV'd, which is the
        // loud failure the whole fixture is designed to produce instead of a wrong picture.
        // `0`/NULL ⇒ no stencil test and default rasterization, the pre-0.33 payload byte for byte.
        stencil_flags: u32,
        stencil_front: *const infinigpu_abi::wire::StencilFaceWire,
        stencil_back: *const infinigpu_abi::wire::StencilFaceWire,
        raster_flags2: u32,
        // ABI 0.34 TRANSFORM FEEDBACK: the capture outputs, the counters and the counter-driven
        // draws. Declared for the same reason every parameter above is — an argument the Rust side
        // omits is read off an uninitialised stack slot, and the 0.33 bump proved that costs a
        // SIGSEGV rather than a wrong number. NULL/0 ⇒ no capture, the pre-0.34 payload byte for byte.
        xfb_out: *const infinigpu_abi::wire::XfbBufferWire,
        xfb_out_count: u32,
        xfb_counters: *const infinigpu_abi::wire::XfbBufferWire,
        xfb_counter_count: u32,
        xfb_indirect: *const infinigpu_abi::wire::XfbIndirectDrawWire,
        xfb_indirect_count: u32,
        // ABI 0.36: the two stages' specialization records and the data blob they index.
        vs_spec: *const infinigpu_abi::wire::SpecConstWire,
        vs_spec_count: u32,
        fs_spec: *const infinigpu_abi::wire::SpecConstWire,
        fs_spec_count: u32,
        spec_data: *const u8,
        spec_data_len: u32,
    ) -> usize;

    // The EDS1 static-vs-dynamic state resolver the ICD's driver_submit uses to fold the app's
    // vkCmdSet* values into the forwarded raster_flags/depth_flags/topology (guest/icd/infinigpu_forwarded.c).
    #[allow(clippy::too_many_arguments)]
    fn infinigpu_resolve_forwarded_state(
        static_raster: u32,
        static_depth: u32,
        static_topo: u32,
        dynamic_mask: u32,
        set_mask: u32,
        dyn_cull: u32,
        dyn_front_cw: u32,
        dyn_depth_test: u32,
        dyn_depth_write: u32,
        dyn_depth_compare: u32,
        dyn_topo: u32,
        out_raster: *mut u32,
        out_depth: *mut u32,
        out_topo: *mut u32,
    );
}

/// The resolved `(raster_flags, depth_flags, topology)` from a pipeline's static capture + a command
/// buffer's dynamic values (EDS1), computed by the exact C resolver the ICD's `driver_submit` uses.
/// `dynamic_mask`/`set_mask` are `INFINIGPU_DYN_*` bitfields; a state is overridden only where both are
/// set. Inputs are already wire-normalized (see the C prototype). Proves the resolve logic off-hardware.
#[allow(clippy::too_many_arguments)]
pub fn resolve_forwarded_state(
    static_raster: u32,
    static_depth: u32,
    static_topo: u32,
    dynamic_mask: u32,
    set_mask: u32,
    dyn_cull: u32,
    dyn_front_cw: u32,
    dyn_depth_test: u32,
    dyn_depth_write: u32,
    dyn_depth_compare: u32,
    dyn_topo: u32,
) -> (u32, u32, u32) {
    let (mut r, mut d, mut t) = (0u32, 0u32, 0u32);
    unsafe {
        infinigpu_resolve_forwarded_state(
            static_raster,
            static_depth,
            static_topo,
            dynamic_mask,
            set_mask,
            dyn_cull,
            dyn_front_cw,
            dyn_depth_test,
            dyn_depth_write,
            dyn_depth_compare,
            dyn_topo,
            &mut r,
            &mut d,
            &mut t,
        );
    }
    (r, d, t)
}

/// Build a `vk_op::FORWARDED_CMDLIST` SUBMIT_CMD payload (a real mesh) with the exact C encoder the
/// guest ICD's `driver_submit` uses — proving the Phase-2b guest↔host wire byte-for-byte. `attrs`
/// and `draws` are the wire structs from `infinigpu_abi`; SPIR-V slices are u32 words; index data
/// empty ⇒ non-indexed. Panics if the encoder rejects the geometry (degenerate / doesn't fit).
#[allow(clippy::too_many_arguments)]
pub fn encode_forwarded_cmdlist(
    width: u32,
    height: u32,
    bg: [f32; 4],
    scanout_addr: u64,
    color_format: u32,
    vspirv: &[u32],
    fspirv: &[u32],
    vertex_entry: &std::ffi::CStr,
    fragment_entry: &std::ffi::CStr,
    vertex_stride: u32,
    attrs: &[infinigpu_abi::wire::VertexAttrWire],
    vertex_data: &[u8],
    // ABI 0.23 per-INSTANCE stream (binding 1) — one element per instance, fetched at
    // `firstInstance + instance`. `(0, &[])` ⇒ no instance stream, which is the pre-0.23 wire byte for
    // byte; every attribute then reads binding 0 at VK_VERTEX_INPUT_RATE_VERTEX, as it always did.
    instance_stride: u32,
    instance_data: &[u8],
    index_data: &[u8],
    index_u32: bool,
    topology: u32,
    depth_flags: u32,
    push_const: &[u8],
    draws: &[infinigpu_abi::wire::DrawCmdWire],
    texs: &[infinigpu_abi::wire::TextureDescWire],
    texpix: &[u8],
    ubo: &[u8],
    ubo_binding: u32,
    ssbo: &[u8],
    ssbo_binding: u32,
    tex_binding: u32,
    raster_flags: u32,
    // ABI 0.17 `color_write_mask` bitfield (`wire::color_write_mask::pack`); `0` ⇒ RGBA, the pre-0.17
    // default, so a caller that passes 0 gets the historical bytes.
    color_write_mask: u32,
    // ABI 0.20 rect clear `[x, y, w, h]`; `None` ⇒ no rect clear (the load-op alone decides the
    // attachment), which is the pre-0.20 wire byte for byte.
    clear_rect: Option<[i32; 4]>,
    // ABI 0.21 blend constants (the app's glBlendColor). `None` ⇒ the field is ABSENT: the encoder
    // leaves `blend_flags`/`blend_constants` zero and the host uses `(0,0,0,0)`, the pre-0.21 wire byte
    // for byte. `Some([0.0; 4])` is a DIFFERENT payload — an explicit all-zero constant colour, which
    // is a legal value and is exactly why the field needs a marker bit rather than a zero sentinel.
    blend_constants: Option<[f32; 4]>,
    // ABI 0.32 colour attachments 1..N, in `pColorAttachments` order. Empty ⇒ a single-target pass,
    // which is the pre-0.32 wire byte for byte — attachment 0 is NOT in here, it is the submit's
    // writeback target named by `width`/`height`/`color_format`/`scanout_addr` above.
    extras: &[infinigpu_abi::wire::ColorAttachmentWire],
    // ABI 0.33 STENCIL. `None` ⇒ no stencil test: the encoder leaves the whole 36-byte block zero and
    // the host builds a depth-only attachment, which is the pre-0.33 wire byte for byte.
    stencil: Option<(infinigpu_abi::wire::StencilFaceWire, infinigpu_abi::wire::StencilFaceWire)>,
    // ABI 0.33 `raster_flags2` — rasterizer discard + the 2-bit line mode. `0` ⇒ rasterization on and
    // the default line mode, again the pre-0.33 bytes.
    raster_flags2: u32,
    // ABI 0.34 transform feedback: `(outputs, counters, counter-driven draws)`. All empty ⇒ no
    // capture, which is the pre-0.34 wire byte for byte.
    xfb: (
        &[infinigpu_abi::wire::XfbBufferWire],
        &[infinigpu_abi::wire::XfbBufferWire],
        &[infinigpu_abi::wire::XfbIndirectDrawWire],
    ),
) -> Vec<u8> {
    // The fixed header is counted EXACTLY (it was a hardcoded 128 B of slack, which the ABI 0.20 tail
    // growth 84 → 100 B silently overran — the encoder then returned 0 and every interop test failed
    // on "did not fit" rather than on anything to do with the new field).
    let cap = std::mem::size_of::<infinigpu_abi::wire::VulkanWorkload>()
        + std::mem::size_of::<infinigpu_abi::wire::ForwardedCmdListTail>()
        + vspirv.len() * 4
        + fspirv.len() * 4
        + std::mem::size_of_val(attrs) // VertexAttrWire is 16 B since ABI 0.23 (was 12)
        + std::mem::size_of_val(draws) // DrawCmdWire is 64 B since ABI 0.23 (60 in 0.22, 48 in 0.17)
        + std::mem::size_of_val(texs) // TextureDescWire is 32 B since ABI 0.20 (28 in 0.19, 20 in 0.16)
        + vertex_data.len()
        + instance_data.len()
        + index_data.len()
        + push_const.len()
        // The UBO block is self-describing (ABI 0.14): one `[set][binding][len]` header per record
        // (12 B since 0.31, 8 before it). It used to fit in the slack above; the 0.17 tail growth ate
        // that, so count it explicitly.
        + if ubo.is_empty() { 0 } else { 12 + ubo.len() }
        + ssbo.len()
        + texpix.len()
        + vertex_entry.to_bytes_with_nul().len()
        + fragment_entry.to_bytes_with_nul().len()
        // ABI 0.32: the extra colour attachments are a fixed-stride array appended after the
        // texdescs. Counted exactly, for the reason the header above is — slack is what let the 0.20
        // tail growth silently overrun this estimate.
        + std::mem::size_of_val(extras);
    // The stencil block lives INSIDE the tail (already counted above), so it adds nothing here — it
    // is named only so the next reader does not go looking for a missing term.
    let cap = cap
        + std::mem::size_of_val(xfb.0)
        + std::mem::size_of_val(xfb.1)
        + std::mem::size_of_val(xfb.2);
    let mut out = vec![0u8; cap];
    // ABI 0.14: the encoder takes an array of UBOs. This wrapper forwards a single UBO (the C ICD's
    // common case for these interop tests), so build a one-element array (empty ⇒ zero UBOs).
    let ubos: Vec<ForwardedUbo> = if ubo.is_empty() {
        Vec::new()
    } else {
        vec![ForwardedUbo { data: ubo.as_ptr(), len: ubo.len() as u32, binding: ubo_binding, set: 0 }]
    };
    let n = unsafe {
        infinigpu_encode_forwarded_cmdlist(
            out.as_mut_ptr(),
            out.len(),
            width,
            height,
            bg.as_ptr(),
            scanout_addr,
            color_format,
            vspirv.as_ptr(),
            vspirv.len() as u32,
            fspirv.as_ptr(),
            fspirv.len() as u32,
            vertex_entry.as_ptr(),
            fragment_entry.as_ptr(),
            vertex_stride,
            attrs.as_ptr() as *const u8,
            attrs.len() as u32,
            vertex_data.as_ptr(),
            vertex_data.len() as u32,
            instance_stride,
            instance_data.as_ptr(),
            instance_data.len() as u32,
            index_data.as_ptr(),
            index_data.len() as u32,
            if index_u32 { 1 } else { 0 },
            topology,
            depth_flags,
            push_const.as_ptr(),
            push_const.len() as u32,
            ubos.as_ptr(),
            ubos.len() as u32,
            ssbo.as_ptr(),
            ssbo.len() as u32,
            ssbo_binding,
            draws.as_ptr() as *const u8,
            draws.len() as u32,
            texs.as_ptr() as *const u8,
            texs.len() as u32,
            tex_binding,
            texpix.as_ptr(),
            texpix.len() as u32,
            raster_flags,
            color_write_mask,
            clear_rect.as_ref().map_or(std::ptr::null(), |r| r.as_ptr()),
            blend_constants.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
            // ABI 0.25 `raster_samples`, passed EXPLICITLY. Until now this argument was simply absent
            // from the `extern "C"` block while the C definition required it, so the encoder read the
            // sample count off an uninitialised stack slot: undefined behaviour, and a payload whose
            // multisample field varied with build profile and with whatever the caller last left in
            // that slot. `1` is single-sample, which reproduces the pre-0.25 payload byte for byte —
            // i.e. every existing fixture keeps its exact expected bytes, now by construction instead
            // of by luck.
            //
            // KNOWN GAP, stated rather than papered over: this wrapper therefore only ever encodes
            // single-sample payloads, so the conformance suite still has NO coverage of a
            // `raster_samples` of 2 or 4 crossing the C encoder. Closing it means threading the count
            // through this wrapper and its 15 call sites; until that lands, the multisample wire field
            // is proven only by the host-side GPU test, not by the C-vs-Rust byte comparison.
            1,
            // ABI 0.28 `polygon_mode`: FILL, which is what every payload before 0.28 meant, so the
            // byte-for-byte fixtures are unchanged.
            infinigpu_abi::wire::polygon_mode::FILL,
            // ABI 0.30 `input_flags`: no primitive restart, which is what every payload before 0.30
            // meant, so the byte-for-byte fixtures are unchanged.
            0,
            // ABI 0.32 extra colour attachments. An empty slice passes NULL/0, which the encoder
            // treats as a single-target pass — the pre-0.32 bytes exactly.
            if extras.is_empty() { std::ptr::null() } else { extras.as_ptr() },
            extras.len() as u32,
            // ABI 0.33 stencil. `None` leaves the flags word zero and passes NULL faces, so the
            // encoder zero-fills the whole block — the pre-0.33 bytes exactly.
            if stencil.is_some() { infinigpu_abi::wire::stencil_flags::TEST } else { 0 },
            stencil.as_ref().map_or(std::ptr::null(), |(f, _)| f as *const _),
            stencil.as_ref().map_or(std::ptr::null(), |(_, b)| b as *const _),
            raster_flags2,
            // ABI 0.34: an empty slice passes NULL/0, which the encoder treats as no capture.
            if xfb.0.is_empty() { std::ptr::null() } else { xfb.0.as_ptr() },
            xfb.0.len() as u32,
            if xfb.1.is_empty() { std::ptr::null() } else { xfb.1.as_ptr() },
            xfb.1.len() as u32,
            if xfb.2.is_empty() { std::ptr::null() } else { xfb.2.as_ptr() },
            xfb.2.len() as u32,
            // ABI 0.36: no specialization constants. NULL/0 is what every payload before 0.36 meant,
            // so the byte-for-byte fixtures below are unchanged — which is the point of passing them
            // here rather than giving this helper another parameter nothing but one test would use.
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
        )
    };
    assert!(n > 0, "C cmdlist encoder returned 0 (degenerate geometry or did not fit)");
    out.truncate(n);
    out
}

/// Build a `vk_op::FORWARDED` SUBMIT_CMD payload with the C encoder the guest ICD uses — the exact
/// bytes `driver_submit` will emit. Returns the serialized payload (panics if the encoder rejects
/// the geometry). `topology` is a `vk_topology` value; SPIR-V slices are u32 words.
#[allow(clippy::too_many_arguments)]
pub fn encode_forwarded(
    width: u32,
    height: u32,
    bg: [f32; 4],
    scanout_addr: u64,
    color_format: u32,
    vertex_count: u32,
    topology: u32,
    vspirv: &[u32],
    fspirv: &[u32],
    vertex_entry: &std::ffi::CStr,
    fragment_entry: &std::ffi::CStr,
) -> Vec<u8> {
    let cap = 64
        + vspirv.len() * 4
        + fspirv.len() * 4
        + vertex_entry.to_bytes_with_nul().len()
        + fragment_entry.to_bytes_with_nul().len()
        + 16;
    let mut out = vec![0u8; cap];
    let n = unsafe {
        infinigpu_encode_forwarded(
            out.as_mut_ptr(),
            out.len(),
            width,
            height,
            bg.as_ptr(),
            scanout_addr,
            color_format,
            vertex_count,
            topology,
            vspirv.as_ptr(),
            vspirv.len() as u32,
            fspirv.as_ptr(),
            fspirv.len() as u32,
            vertex_entry.as_ptr(),
            fragment_entry.as_ptr(),
        )
    };
    assert!(n > 0, "C encoder returned 0 (payload did not fit the buffer)");
    out.truncate(n);
    out
}

/// Assemble a `vk_op::FORWARDED_CMDLIST_BATCH` payload (ABI 0.24) out of already-encoded
/// single-segment payloads, using the C header encoder the guest ICD uses and the C layout macros for
/// the data offset and the 4-byte sub-payload alignment. The sub-payloads are copied in VERBATIM —
/// that is the property under test: a batched segment must be byte-for-byte the segment sent alone,
/// so the host can decode it with the unmodified single-segment decoder.
pub fn encode_forwarded_batch(
    width: u32,
    height: u32,
    color_format: u32,
    segments: &[Vec<u8>],
) -> Vec<u8> {
    assert!(!segments.is_empty(), "a batch carries at least one segment");
    let data_off = unsafe { igpu_gref_batch_data_offset() };
    let lens: Vec<u32> = segments.iter().map(|s| s.len() as u32).collect();
    // Header + every sub-payload padded up to its 4-byte start.
    let body: usize = segments.iter().map(|s| (s.len() + 3) & !3usize).sum();
    let mut out = vec![0u8; data_off + body];
    let n = unsafe {
        infinigpu_encode_batch_header(
            out.as_mut_ptr(),
            out.len(),
            width,
            height,
            color_format,
            lens.as_ptr(),
            lens.len() as u32,
        )
    };
    assert_eq!(n, data_off, "C batch header must occupy exactly the reserved region");
    let mut off = data_off;
    for s in segments {
        out[off..off + s.len()].copy_from_slice(s);
        off = (off + s.len() + 3) & !3usize;
    }
    out.truncate(off);
    out
}

/// The C `INFINIGPU_BATCH_DATA_OFFSET` — where sub-payload 0 starts. Read from C rather than
/// recomputed in Rust so a change to `INFINIGPU_MAX_BATCH_SEGMENTS` cannot desynchronize the two.
pub fn batch_data_offset() -> usize {
    unsafe { igpu_gref_batch_data_offset() }
}

/// Push one descriptor through the C SPSC producer. Returns the assigned seqno (0 if the ring is
/// full). `idx_base`/`desc_base` are the index page and descriptor array; `cap` is the (pow2) slot
/// count. `data_offset` is the payload offset relative to `desc_base` (the device's convention).
///
/// # Safety
/// `idx_base` must point to ≥64 bytes and `desc_base` to ≥ `cap * 32` bytes, both writable.
pub unsafe fn push(
    idx_base: *mut u8,
    desc_base: *mut u8,
    cap: u32,
    msg_type: u32,
    data_offset: u32,
    len: u32,
) -> u64 {
    unsafe { igpu_gref_push(idx_base, desc_base, cap, msg_type, data_offset, len) }
}

/// Read the host-published highest retired seqno from the index page.
///
/// # Safety
/// `idx_base` must point to ≥64 readable bytes laid out as the index page.
pub unsafe fn retired(idx_base: *const u8) -> u64 {
    unsafe { igpu_gref_retired(idx_base) }
}

/// Build a `RESOURCE_CREATE_BLOB` body at `buf`, returning its length.
///
/// # Safety
/// `buf` must have room for the body (24 bytes).
pub unsafe fn create_blob(buf: *mut u8, res_id: u32, size: u64) -> u32 {
    unsafe { igpu_gref_create_blob(buf, res_id, size) }
}

/// Build a single-segment `RESOURCE_ATTACH_BACKING` body (header + one `MemEntry`).
///
/// # Safety
/// `buf` must have room for 24 bytes.
pub unsafe fn attach_backing(buf: *mut u8, res_id: u32, addr: u64, len: u64) -> u32 {
    unsafe { igpu_gref_attach_backing(buf, res_id, addr, len) }
}

/// Build a `SET_SCANOUT_BLOB` body.
///
/// # Safety
/// `buf` must have room for 24 bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn set_scanout(
    buf: *mut u8,
    scanout_id: u32,
    res_id: u32,
    w: u32,
    h: u32,
    fmt: u32,
    stride: u32,
) -> u32 {
    unsafe { igpu_gref_set_scanout(buf, scanout_id, res_id, w, h, fmt, stride) }
}

/// Build a `RESOURCE_FLUSH` body.
///
/// # Safety
/// `buf` must have room for 24 bytes.
pub unsafe fn flush(buf: *mut u8, res_id: u32, x: u32, y: u32, w: u32, h: u32) -> u32 {
    unsafe { igpu_gref_flush(buf, res_id, x, y, w, h) }
}
