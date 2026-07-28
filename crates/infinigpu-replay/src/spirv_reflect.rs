//! Minimal SPIR-V **descriptor reflection** for the shaders the guest ICD forwards.
//!
//! The wire carries no descriptor-set index — it says "a UBO at binding B", "N textures from base
//! binding B" and nothing more — so the host used to *invent* a layout: one descriptor set at index
//! 0, each texture declared as `SAMPLED_IMAGE@b` + `SAMPLER@b+1`. zink emits neither shape. Its
//! fragment samplers are a single `COMBINED_IMAGE_SAMPLER` at `set = 2, binding = 128`, its push
//! set a UBO at `set = 0`. Bound against the invented layout the shader's real `(set, binding)`
//! resolves to nothing, every `texture()` returns `(0,0,0,0)`, and a premultiplied-over blend leaves
//! the attachment at its opaque-black clear — the all-black GNOME desktop.
//!
//! The forwarded SPIR-V, though, carries the truth byte-for-byte as zink emitted it (the guest ICD
//! does a bare `memcpy`, no rewrite). This module reads it back out: just enough of the SPIR-V
//! binary format to recover each resource variable's `(set, binding, descriptor type, count,
//! stages)`. No validation, no cross-referencing, no dependency — the module is walked once, its
//! decorations and type instructions are indexed, and every `OpVariable` carrying a `Binding`
//! decoration is classified by its pointee type.
//!
//! **Fail-closed.** These are guest-controlled bytes: a zero-length instruction, an instruction that
//! runs past the end, or a header that isn't SPIR-V abandons the whole walk and yields an EMPTY
//! vector. Callers treat empty as "reflection unavailable" and fall back to the legacy set-0
//! synthesis, so a hostile or merely unusual module can never do worse than the previous behaviour.

use ash::vk;
use std::collections::HashMap;

/// One descriptor-bound resource a shader stage declares, as the SPIR-V itself spells it out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReflectedRes {
    pub set: u32,
    pub binding: u32,
    pub ty: vk::DescriptorType,
    /// Array length; `1` for a plain (non-array) declaration.
    pub count: u32,
    /// The stages that declare it. One [`reflect`] call tags a single stage; the caller ORs the
    /// flags for a `(set, binding)` that both stages declare.
    pub stages: vk::ShaderStageFlags,
}

// ─── the sliver of the SPIR-V binary format we need ────────────────────────────────────────────
//
// A module is a 5-word header followed by instructions; each instruction's first word packs its
// word count in the high half and its opcode in the low half. Only the opcodes below carry
// descriptor information; everything else is skipped by its length.

/// Magic number of the SPIR-V header (word 0). A byte-swapped or non-SPIR-V blob fails here.
const MAGIC: u32 = 0x0723_0203;
/// Words 0..5 are `magic, version, generator, id bound, schema`; instructions start at word 5.
const HEADER_WORDS: usize = 5;

const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;

const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;

/// `Uniform` — a `Block`-decorated struct here is a UBO, a `BufferBlock`-decorated one the pre-1.3
/// spelling of an SSBO.
const SC_UNIFORM: u32 = 2;
/// `StorageBuffer` (SPIR-V 1.3 / `SPV_KHR_storage_buffer_storage_class`) — always an SSBO.
const SC_STORAGE_BUFFER: u32 = 12;

/// How many nested `OpTypeArray`s we will unwrap before giving up. Real shaders nest at most one or
/// two; the bound exists so a cyclic (hostile) type graph cannot spin here.
const MAX_ARRAY_NESTING: usize = 8;

/// Fail-closed ceiling on a declared `DescriptorSet` index. The set count derived from these
/// decorations SIZES a per-set `Vec` host-side (`desc_set_layouts`), so an untrusted module must not
/// be able to name set 0xFFFF_FFFE and turn that into a multi-GB allocation in the shared device
/// process. Vulkan only guarantees `maxBoundDescriptorSets >= 4`; 32 is far above anything a real
/// driver emits (zink's highest is set 2) and still bounds the allocation to nothing.
const MAX_DESCRIPTOR_SET: u32 = 32;

/// Fail-closed ceiling on a declared descriptor ARRAY length, for exactly the reason above one level
/// down. The folded array count reaches `VkDescriptorSetLayoutBinding::descriptor_count` and the
/// fallback pool's `VkDescriptorPoolSize::descriptor_count`, so it SIZES DRIVER ALLOCATIONS from a
/// guest literal: a module declaring `uniform sampler2D s[1 << 20]` would have the shared device
/// process call `vkCreateDescriptorPool` with a million combined image samplers, once per segment,
/// per frame, while it is serving other VMs. Vulkan only guarantees
/// `maxPerStageDescriptorSampledImages >= 16`; 4096 is orders of magnitude above anything zink or
/// DXVK emits and still bounds the allocation to nothing.
const MAX_DESCRIPTOR_COUNT: u32 = 4096;

/// The few type forms a descriptor's pointee can take.
#[derive(Clone, Copy)]
enum TypeKind {
    /// `OpTypeImage`; the literal is its "Sampled" operand (1 = sampled, 2 = storage).
    Image(u32),
    SampledImage,
    Sampler,
    Struct,
    /// `OpTypeArray(element type id, length constant id)`.
    Array(u32, u32),
}

/// Reflect every descriptor-bound resource `words` declares, tagged as visible to `stage`.
///
/// Returns an EMPTY vector when the module cannot be parsed (see the module docs) — the caller's
/// signal to fall back to the legacy layout synthesis rather than guess.
pub fn reflect(words: &[u32], stage: vk::ShaderStageFlags) -> Vec<ReflectedRes> {
    walk(words, stage).unwrap_or_default()
}

/// The walk itself. `None` ⇒ the module is truncated/malformed and NOTHING it said may be trusted.
fn walk(words: &[u32], stage: vk::ShaderStageFlags) -> Option<Vec<ReflectedRes>> {
    if words.len() < HEADER_WORDS || words[0] != MAGIC {
        return None;
    }
    // id → decoration / type / constant tables, filled in one pass. SPIR-V requires types and
    // decorations to precede their uses, but nothing here depends on that: the classification below
    // runs after the whole module has been indexed.
    let mut sets: HashMap<u32, u32> = HashMap::new();
    let mut bindings: HashMap<u32, u32> = HashMap::new();
    // id → is_buffer_block, for the struct types decorated Block / BufferBlock.
    let mut blocks: HashMap<u32, bool> = HashMap::new();
    let mut types: HashMap<u32, TypeKind> = HashMap::new();
    // pointer type id → pointee type id (OpTypePointer).
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    // constant id → its 32-bit literal (array lengths).
    let mut consts: HashMap<u32, u32> = HashMap::new();
    // (pointer type id, result id, storage class) for every OpVariable.
    let mut vars: Vec<(u32, u32, u32)> = Vec::new();

    let mut i = HEADER_WORDS;
    while i < words.len() {
        let head = words[i];
        let op = head & 0xffff;
        let len = (head >> 16) as usize;
        // Fail-closed: a zero-length instruction would loop forever and one that overruns the blob
        // means the module is truncated — abandon the reflection instead of reading past the end.
        if len == 0 || i + len > words.len() {
            return None;
        }
        let inst = &words[i..i + len];
        // Each arm rejects an instruction shorter than its mandatory operands: that is a malformed
        // module, not a form we merely don't understand.
        match op {
            OP_DECORATE => {
                // OpDecorate <target> <decoration> [literal]
                if len < 3 {
                    return None;
                }
                let target = inst[1];
                match inst[2] {
                    DEC_BINDING => {
                        if len < 4 {
                            return None;
                        }
                        bindings.insert(target, inst[3]);
                    }
                    DEC_DESCRIPTOR_SET => {
                        if len < 4 || inst[3] > MAX_DESCRIPTOR_SET {
                            return None;
                        }
                        sets.insert(target, inst[3]);
                    }
                    // A struct may carry only one of the two; `BufferBlock` wins if both appear.
                    DEC_BLOCK => {
                        blocks.entry(target).or_insert(false);
                    }
                    DEC_BUFFER_BLOCK => {
                        blocks.insert(target, true);
                    }
                    _ => {}
                }
            }
            OP_TYPE_IMAGE => {
                // OpTypeImage <result> <sampled type> <dim> <depth> <arrayed> <MS> <sampled> <format>
                if len < 9 {
                    return None;
                }
                types.insert(inst[1], TypeKind::Image(inst[7]));
            }
            OP_TYPE_SAMPLER => {
                // OpTypeSampler <result>
                if len < 2 {
                    return None;
                }
                types.insert(inst[1], TypeKind::Sampler);
            }
            OP_TYPE_SAMPLED_IMAGE => {
                // OpTypeSampledImage <result> <image type> — GLSL's `sampler2D`, zink's samplers.
                if len < 3 {
                    return None;
                }
                types.insert(inst[1], TypeKind::SampledImage);
            }
            OP_TYPE_ARRAY => {
                // OpTypeArray <result> <element type> <length constant>
                if len < 4 {
                    return None;
                }
                types.insert(inst[1], TypeKind::Array(inst[2], inst[3]));
            }
            OP_TYPE_STRUCT => {
                // OpTypeStruct <result> [member types...]
                if len < 2 {
                    return None;
                }
                types.insert(inst[1], TypeKind::Struct);
            }
            OP_TYPE_POINTER => {
                // OpTypePointer <result> <storage class> <type>
                if len < 4 {
                    return None;
                }
                pointers.insert(inst[1], inst[3]);
            }
            OP_CONSTANT => {
                // OpConstant <result type> <result> <literal...>; array lengths are 32-bit ints, so
                // the first literal word is the value (a > 32-bit length is not a descriptor count).
                if len < 4 {
                    return None;
                }
                consts.insert(inst[2], inst[3]);
            }
            OP_VARIABLE => {
                // OpVariable <result type (a pointer)> <result> <storage class> [initializer]
                if len < 4 {
                    return None;
                }
                vars.push((inst[1], inst[2], inst[3]));
            }
            _ => {}
        }
        i += len;
    }

    let mut out: Vec<ReflectedRes> = Vec::new();
    for (ptr_ty, id, storage_class) in vars {
        // Only variables reached through a descriptor set matter. Stage inputs/outputs, push
        // constants and function locals carry no `Binding` decoration, so this one test filters
        // every non-resource variable out.
        let Some(&binding) = bindings.get(&id) else {
            continue;
        };
        let set = sets.get(&id).copied().unwrap_or(0);
        let Some(&pointee) = pointers.get(&ptr_ty) else {
            continue; // unresolvable pointer — skip this variable, not the whole module
        };
        // Unwrap `OpTypeArray`s down to the element type, folding their lengths into the count.
        let mut ty_id = pointee;
        let mut count: u32 = 1;
        for _ in 0..MAX_ARRAY_NESTING {
            match types.get(&ty_id).copied() {
                Some(TypeKind::Array(elem, len_id)) => match consts.get(&len_id) {
                    Some(&n) => {
                        count = count.saturating_mul(n);
                        // Abandon the walk exactly as an over-range `DescriptorSet` does: the caller
                        // then falls back to the legacy set-0 synthesis instead of sizing a driver
                        // allocation from a hostile literal.
                        if count > MAX_DESCRIPTOR_COUNT {
                            return None;
                        }
                        ty_id = elem;
                    }
                    // A spec-constant / runtime length is not a descriptor count we can honour.
                    None => {
                        count = 0;
                        break;
                    }
                },
                _ => break,
            }
        }
        if count == 0 {
            continue;
        }
        let ty = match types.get(&ty_id).copied() {
            Some(TypeKind::Image(1)) => vk::DescriptorType::SAMPLED_IMAGE,
            Some(TypeKind::Image(2)) => vk::DescriptorType::STORAGE_IMAGE,
            Some(TypeKind::SampledImage) => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            Some(TypeKind::Sampler) => vk::DescriptorType::SAMPLER,
            Some(TypeKind::Struct) => match (storage_class, blocks.get(&ty_id).copied()) {
                (SC_UNIFORM, Some(false)) => vk::DescriptorType::UNIFORM_BUFFER,
                (SC_UNIFORM, Some(true)) => vk::DescriptorType::STORAGE_BUFFER,
                (SC_STORAGE_BUFFER, _) => vk::DescriptorType::STORAGE_BUFFER,
                // A struct behind a descriptor that is neither ⇒ not a form we can bind; skip it
                // rather than guess a type the pipeline layout would then disagree with.
                _ => continue,
            },
            // Nested arrays past the bound, unknown types, missing types: skip the variable.
            _ => continue,
        };
        // One module cannot legally declare the same (set, binding) twice; if a hostile one does,
        // keep the FIRST — a duplicate layout binding is rejected by vkCreateDescriptorSetLayout.
        if out.iter().any(|r| r.set == set && r.binding == binding) {
            continue;
        }
        out.push(ReflectedRes { set, binding, ty, count, stages: stage });
    }
    // Sorted by (set, binding) — a stable, diffable order for the layout groups and the log, NOT a
    // routing contract: since ABI 0.19 a forwarded texture is matched to its slot by an exact
    // (set, binding) lookup, never by position. The list is deliberately SPARSE — zink's
    // `zink_binding()` is `gl_shader_stage * 32 + index`, so a fragment sampler is binding 128+ with
    // nothing declared between 0 and 128 — and no caller may assume contiguity.
    out.sort_by_key(|r| (r.set, r.binding));
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encode one instruction: the head word packs `(word count << 16) | opcode`.
    fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
        let len = operands.len() as u32 + 1;
        let mut v = vec![(len << 16) | op];
        v.extend_from_slice(operands);
        v
    }

    /// Wrap instructions in a minimal, valid SPIR-V header.
    fn module(insts: &[Vec<u32>]) -> Vec<u32> {
        let mut m = vec![MAGIC, 0x0001_0000, 0, 256, 0];
        for i in insts {
            m.extend_from_slice(i);
        }
        m
    }

    /// zink's shape: `layout(set = 2, binding = 128) uniform sampler2D` — an `OpTypeSampledImage`
    /// behind a `UniformConstant` pointer. This is the exact declaration the all-black desktop bug
    /// hinged on, so it is the first thing reflection must get right.
    #[test]
    fn combined_sampler_at_set2_binding128() {
        let m = module(&[
            inst(OP_DECORATE, &[3, DEC_DESCRIPTOR_SET, 2]),
            inst(OP_DECORATE, &[3, DEC_BINDING, 128]),
            inst(OP_TYPE_IMAGE, &[9, 8, 1, 0, 0, 0, 1, 0]),
            inst(OP_TYPE_SAMPLED_IMAGE, &[1, 9]),
            inst(OP_TYPE_POINTER, &[2, 0, 1]),
            inst(OP_VARIABLE, &[2, 3, 0]),
        ]);
        let got = reflect(&m, vk::ShaderStageFlags::FRAGMENT);
        assert_eq!(
            got,
            vec![ReflectedRes {
                set: 2,
                binding: 128,
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                count: 1,
                stages: vk::ShaderStageFlags::FRAGMENT,
            }]
        );
    }

    /// A `Block`-decorated struct behind a `Uniform` pointer at (set 0, binding 0) — zink's push
    /// set, and the shape every forwarded UBO takes.
    #[test]
    fn uniform_buffer_at_set0_binding0() {
        let m = module(&[
            inst(OP_DECORATE, &[10, DEC_BLOCK]),
            inst(OP_DECORATE, &[12, DEC_DESCRIPTOR_SET, 0]),
            inst(OP_DECORATE, &[12, DEC_BINDING, 0]),
            inst(OP_TYPE_STRUCT, &[10, 5]),
            inst(OP_TYPE_POINTER, &[11, SC_UNIFORM, 10]),
            inst(OP_VARIABLE, &[11, 12, SC_UNIFORM]),
        ]);
        let got = reflect(&m, vk::ShaderStageFlags::VERTEX);
        assert_eq!(
            got,
            vec![ReflectedRes {
                set: 0,
                binding: 0,
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::VERTEX,
            }]
        );
    }

    /// `layout(set = 1, binding = 7) uniform sampler s[4]` — the array length comes from the
    /// referenced `OpConstant` and lands in `count`.
    #[test]
    fn sampler_array_takes_its_count_from_the_constant() {
        let m = module(&[
            inst(OP_DECORATE, &[24, DEC_DESCRIPTOR_SET, 1]),
            inst(OP_DECORATE, &[24, DEC_BINDING, 7]),
            inst(OP_TYPE_SAMPLER, &[20]),
            inst(OP_CONSTANT, &[7, 21, 4]),
            inst(OP_TYPE_ARRAY, &[22, 20, 21]),
            inst(OP_TYPE_POINTER, &[23, 0, 22]),
            inst(OP_VARIABLE, &[23, 24, 0]),
        ]);
        let got = reflect(&m, vk::ShaderStageFlags::FRAGMENT);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].ty, vk::DescriptorType::SAMPLER);
        assert_eq!((got[0].set, got[0].binding, got[0].count), (1, 7, 4));
    }

    /// Fail-closed: a module whose last instruction runs past the end reflects NOTHING, so the
    /// caller keeps its legacy layout instead of acting on a half-read declaration.
    #[test]
    fn truncated_module_reflects_nothing() {
        let mut m = module(&[
            inst(OP_DECORATE, &[3, DEC_DESCRIPTOR_SET, 2]),
            inst(OP_DECORATE, &[3, DEC_BINDING, 128]),
            inst(OP_TYPE_SAMPLED_IMAGE, &[1, 9]),
            inst(OP_TYPE_POINTER, &[2, 0, 1]),
            inst(OP_VARIABLE, &[2, 3, 0]),
        ]);
        m.pop(); // the OpVariable now claims one more word than the blob holds
        assert!(reflect(&m, vk::ShaderStageFlags::FRAGMENT).is_empty());
        // …as does a blob that is not SPIR-V at all, or shorter than the header.
        assert!(reflect(&[1, 2, 3, 4, 5, 6], vk::ShaderStageFlags::FRAGMENT).is_empty());
        assert!(reflect(&[MAGIC, 0], vk::ShaderStageFlags::FRAGMENT).is_empty());
    }
}
