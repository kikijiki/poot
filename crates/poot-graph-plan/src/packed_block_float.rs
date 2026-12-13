//! Card 542a's descriptor-driven packed kernel lowering table: which generated op a packed weight's
//! format admits, on which backend.
#![cfg_attr(
    not(any(test, feature = "test-support")),
    expect(
        unreachable_pub,
        reason = "ADR-0113: PACKED_LOWERING and PackedLoweringRow are inspected outside poot-graph-plan only under test-support"
    )
)]

use poot_quant::PackedWeight;
use poot_target::DeviceCaps;

// --- Card 542a: the descriptor-driven packed kernel lowering table -----------------------------

/// A generated packed kernel's op, without the [`poot_kernelgen::Schedule`] detail a lowering-table row
/// does not admit or refuse on (dquant.md D3, section 5): the schedule is chosen from shapes, never from
/// the format, so it cannot change whether a row admits a format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackedKernelOpKind {
    /// Gathers whole rows of a packed table by index (an embedding lookup).
    RowGather,
    /// Contracts an activation against a packed weight.
    Contraction,
}

/// One row of the descriptor-driven packed lowering table (dquant.md D3, section 5). `admits` is a
/// descriptor PREDICATE, never a list of scheme names (the 539a rule applied to planning): a new
/// format that satisfies an existing predicate needs no new row.
pub struct PackedLoweringRow {
    /// The kernel op the row lowers.
    pub op: PackedKernelOpKind,
    /// Whether the row lowers on a device. A predicate over the device's caps, never a list of backend names.
    pub devices: fn(&DeviceCaps) -> bool,
    /// The descriptor predicate a format must satisfy for the row to admit it.
    pub admits: fn(&poot_quant::FormatDescriptor) -> bool,
}

/// Every block-storage descriptor (dquant.md D3's staging predicates): card 542a's block-32 formats
/// (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, MXFP4, no `SubScale`/`SubMin`) plus 542b's
/// K-quant super-blocks (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, packed `SubScale`/`SubMin`
/// sub-factors): `DecodePlan` (`poot-kernelgen`) reads both shapes off the same descriptor fields, so
/// admission never distinguishes them.
fn admits_blocks(descriptor: &poot_quant::FormatDescriptor) -> bool {
    matches!(descriptor.storage, poot_quant::OperandStorage::Blocks(_))
}

/// Every planar-storage descriptor (card 542c, dquant.md D3/D4's staging predicate): the six E4M3
/// per-channel/128x128 scale encodings, E2M1 row-32, GPTQ (contiguous and act-order) and AWQ.
/// `poot-kernelgen`'s `PlanarPlan` reads the same descriptor fields for every one of them, so
/// admission is the storage shape, never a format list (`admits_blocks`'s doc, restated for the
/// other front end).
fn admits_planar(descriptor: &poot_quant::FormatDescriptor) -> bool {
    matches!(descriptor.storage, poot_quant::OperandStorage::Planar(_))
}

/// `admits_blocks(d) || admits_planar(d)`: every descriptor `poot-kernelgen`'s two front ends cover
/// (dquant.md D4, "two addressing front ends... come from `OperandStorage`"). `Contraction` admits both storages; `RowGather` stays block-only (`admits_blocks`) - its one
/// production consumer is GGUF token-embedding gather, and no planar format's row is gathered today
/// (`poot_kernelgen::packed::row_gather`'s explicit refusal for `OperandStorage::Planar`).
fn admits_blocks_or_planar(descriptor: &poot_quant::FormatDescriptor) -> bool {
    admits_blocks(descriptor) || admits_planar(descriptor)
}

/// A row that lowers on every backend.
fn every_device(_: &DeviceCaps) -> bool {
    true
}

/// The descriptor-driven packed kernel lowering table (card 542a covers `RowGather` and `Contraction`
/// for the block-32 formats on every backend; 542b widens block admission to every block-storage
/// descriptor; 542c adds the planar-storage predicate for `Contraction`). There is no standalone
/// dequantize row: no target materializes a packed weight (the escape gate refuses a `PackedDequant`
/// no contraction or row gather claims).
pub const PACKED_LOWERING: &[PackedLoweringRow] = &[
    PackedLoweringRow {
        op: PackedKernelOpKind::RowGather,
        devices: every_device,
        admits: admits_blocks,
    },
    PackedLoweringRow {
        op: PackedKernelOpKind::Contraction,
        devices: every_device,
        admits: admits_blocks_or_planar,
    },
];

/// Whether `table` has a row admitting `weight`'s descriptor for `kind` on the device `caps` describes: the weight's format when
/// it does, else the equation is refused by name (`Capability::PackedLowering`) at claim time, never a panic
/// (dquant.md section 5, SC-006).
pub(crate) fn admit_packed(
    table: &[PackedLoweringRow],
    weight: PackedWeight,
    kind: PackedKernelOpKind,
    caps: &DeviceCaps,
) -> Result<poot_quant::WeightFormat, crate::refusal::Capability> {
    let format = weight.format();
    let descriptor = format.descriptor();
    let admitted = table
        .iter()
        .any(|row| row.op == kind && (row.devices)(caps) && (row.admits)(&descriptor));
    if !admitted {
        return Err(crate::refusal::Capability::PackedLowering { format, op: kind });
    }
    Ok(format)
}

/// Refuse (by name, at claim time) a packed `weight` whose uploaded source is larger than `backend`'s
/// kernels can address by bit offset: a kernel reads a block at `block * block_bits` in `usize`
/// ([`poot_target::Backend::index_bits`]), so on a 32-bit backend a source past `u32::MAX` bits would wrap
/// and silently read the wrong rows. The bound is the backend's own: a 64-bit backend admits every size its
/// device holds (`max_buffer_bytes` bounds that). The source is the uploaded word transport, guard word
/// included ([`PackedWeight::slab_words`] plus one).
pub(crate) fn check_source_addressable(
    weight: PackedWeight,
    backend: poot_target::Backend,
) -> Result<(), crate::refusal::Capability> {
    let max_bits = backend.max_bit_offset();
    for role in weight.sources() {
        let source_bits = (weight.slab_words(role) as u64 + 1) * 32;
        if source_bits > max_bits {
            return Err(crate::refusal::Capability::PackedSourceAddressing {
                format: weight.format(),
                source_bits,
                max_bits,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod packed_lowering_tests {
    use poot_quant::{GroupMap, ScaleEncoding, WeightFormat};

    use super::*;
    use crate::refusal::Capability;
    use poot_target::Backend;
    use poot_test_util::device_caps::default_caps_for;

    /// A test table row that lowers on the SPIR-V backend only.
    fn spirv_only(caps: &DeviceCaps) -> bool {
        !caps.native_two_byte_floats
    }

    /// SC-006 (card 542a): a test-only table without the Gemv row yields
    /// `Refusal { missing: PackedLowering { format, op } }` naming the equation at claim time, not a
    /// panic. Mutation: restore the row (use `PACKED_LOWERING`, which does have every op); the
    /// refusal row goes red (the call succeeds instead of refusing).
    #[test]
    fn a_table_without_the_gemv_row_refuses_by_name_not_a_panic() {
        let table = &[
            PackedLoweringRow {
                op: PackedKernelOpKind::RowGather,
                devices: spirv_only,
                admits: admits_blocks,
            },
            // No Contraction row: a Gemv contraction has nothing to admit it.
        ];
        let weight = PackedWeight::try_new(WeightFormat::Q4_0, [4, 32]).unwrap();
        let kind = PackedKernelOpKind::Contraction;
        assert_eq!(
            admit_packed(table, weight, kind, &default_caps_for(Backend::SpirvVulkan)),
            Err(Capability::PackedLowering {
                format: WeightFormat::Q4_0,
                op: kind,
            })
        );
        // Restoring the row (the real table) makes the same call succeed.
        assert_eq!(
            admit_packed(
                PACKED_LOWERING,
                weight,
                kind,
                &default_caps_for(Backend::SpirvVulkan)
            ),
            Ok(WeightFormat::Q4_0)
        );
    }

    /// Card 542b: `admits_blocks` widens 542a's block-32-only predicate to every block-storage
    /// descriptor, so a K-quant super-block format (`SubScale`/`SubMin` sub-factors) is now admitted
    /// against the real table on every backend and op, the opposite of 542a's own
    /// `the_real_table_refuses_a_format_admits_blocks_declines` (superseded: it asserted the pre-542b
    /// refusal this row now proves lifted).
    #[test]
    fn the_real_table_now_admits_a_kquant_format_on_every_backend() {
        let weight = PackedWeight::try_new(WeightFormat::Q4_K, [4, 256]).unwrap();
        for backend in [
            Backend::SpirvVulkan,
            Backend::Nvptx,
            Backend::AmdGcn(poot_target::AmdArch::gfx1151()),
        ] {
            assert_eq!(
                admit_packed(
                    PACKED_LOWERING,
                    weight,
                    PackedKernelOpKind::Contraction,
                    &default_caps_for(backend)
                ),
                Ok(WeightFormat::Q4_K),
                "{backend:?}: Q4_K (SubScale/SubMin) must now be admitted (card 542b)"
            );
        }
    }

    /// SC-003 (card 542b): a test-only table with the Tiled row removed yields a typed `Refusal`
    /// naming the equation, not a panic, as 542a's SC-006. Mutation: restore the row (use
    /// `PACKED_LOWERING`, which does admit `Contraction` on every backend); the refusal row goes red
    /// (the call succeeds instead of refusing).
    #[test]
    fn a_table_without_the_contraction_row_refuses_a_tiled_claim_by_name_not_a_panic() {
        let table = &[
            PackedLoweringRow {
                op: PackedKernelOpKind::RowGather,
                devices: spirv_only,
                admits: admits_blocks,
            },
            // No Contraction row: a Tiled contraction has nothing to admit it.
        ];
        let weight = PackedWeight::try_new(WeightFormat::Q4_K, [4, 256]).unwrap();
        let kind = PackedKernelOpKind::Contraction;
        assert_eq!(
            admit_packed(table, weight, kind, &default_caps_for(Backend::SpirvVulkan)),
            Err(Capability::PackedLowering {
                format: WeightFormat::Q4_K,
                op: kind,
            })
        );
        // Restoring the row (the real table) makes the same call succeed.
        assert_eq!(
            admit_packed(
                PACKED_LOWERING,
                weight,
                kind,
                &default_caps_for(Backend::SpirvVulkan)
            ),
            Ok(WeightFormat::Q4_K)
        );
    }

    /// Card 542c: `admits_planar` widens the table to every planar-storage descriptor, so a GPTQ
    /// format (three sources: `Codes`, `Zero`, `Scale`) is now admitted for `Contraction` on every
    /// backend - the planar counterpart of
    /// `the_real_table_now_admits_a_kquant_format_on_every_backend`.
    #[test]
    fn the_real_table_now_admits_a_planar_format_on_every_backend() {
        let format = WeightFormat::Gptq {
            groups: GroupMap::Contiguous {
                size: std::num::NonZeroUsize::new(8).unwrap(),
            },
        };
        let weight = PackedWeight::try_new(format, [4, 16]).unwrap();
        for backend in [
            Backend::SpirvVulkan,
            Backend::Nvptx,
            Backend::AmdGcn(poot_target::AmdArch::gfx1151()),
        ] {
            assert_eq!(
                admit_packed(
                    PACKED_LOWERING,
                    weight,
                    PackedKernelOpKind::Contraction,
                    &default_caps_for(backend)
                ),
                Ok(format),
                "{backend:?}: GPTQ Contraction must be admitted (card 542c)"
            );
        }
    }

    /// Card 542c: `RowGather` stays block-only - no production consumer gathers a planar-format
    /// row, and `poot_kernelgen::packed::row_gather` itself refuses `OperandStorage::Planar` (the emitter's
    /// own precondition this table's `RowGather` row must never route past).
    #[test]
    fn the_real_table_does_not_admit_a_planar_format_for_row_gather() {
        let format = WeightFormat::E2m1Row32;
        let weight = PackedWeight::try_new(format, [4, 64]).unwrap();
        assert_eq!(
            admit_packed(
                PACKED_LOWERING,
                weight,
                PackedKernelOpKind::RowGather,
                &default_caps_for(Backend::SpirvVulkan)
            ),
            Err(Capability::PackedLowering {
                format,
                op: PackedKernelOpKind::RowGather,
            })
        );
    }

    /// Card 542d, ADR-0104: whether a format executes is decided here, at planning, never by a
    /// loader-side registry. An unregistered-but-described format (`E4m3PerChannel` - never one of
    /// the four `PackedLinearFormat` cells card 542d deleted) has a descriptor (so `admits_planar`
    /// would admit it for `Contraction`), but `RowGather` stays block-only, so it is refused here by
    /// name, a typed `Refusal`, not a panic - the same shape as
    /// `the_real_table_does_not_admit_a_planar_format_for_row_gather` above, for a format that was
    /// never registered at all.
    #[test]
    fn an_unregistered_planar_format_is_refused_at_planning_by_name_not_a_panic() {
        let format = WeightFormat::E4m3PerChannel {
            scale: ScaleEncoding::F32,
        };
        let weight = PackedWeight::try_new(format, [4, 8]).unwrap();
        assert_eq!(
            admit_packed(
                PACKED_LOWERING,
                weight,
                PackedKernelOpKind::RowGather,
                &default_caps_for(Backend::SpirvVulkan)
            ),
            Err(Capability::PackedLowering {
                format,
                op: PackedKernelOpKind::RowGather,
            })
        );
        // The same format IS admitted for Contraction (ADR-0104: the loader never gated on
        // registration, and neither does planning admission - `admits_planar` is a storage-shape
        // predicate, not a format list).
        assert_eq!(
            admit_packed(
                PACKED_LOWERING,
                weight,
                PackedKernelOpKind::Contraction,
                &default_caps_for(Backend::SpirvVulkan)
            ),
            Ok(format)
        );
    }

    /// SC-003 (card 542c): a test-only table with the planar row removed yields a typed `Refusal`
    /// naming the equation, not a panic, as 542a's SC-006 and 542b's SC-003. Mutation: restore the
    /// row (use `PACKED_LOWERING`, which does admit `Contraction` for planar storage); the refusal
    /// row goes red (the call succeeds instead of refusing).
    #[test]
    fn a_table_without_the_planar_row_refuses_a_planar_contraction_by_name_not_a_panic() {
        let table = &[
            PackedLoweringRow {
                op: PackedKernelOpKind::RowGather,
                devices: spirv_only,
                admits: admits_blocks,
            },
            PackedLoweringRow {
                op: PackedKernelOpKind::Contraction,
                devices: spirv_only,
                admits: admits_blocks,
            },
            // Every row admits block storage only: a planar descriptor has nothing to admit it.
        ];
        let format = WeightFormat::Awq {
            group_size: std::num::NonZeroUsize::new(8).unwrap(),
        };
        let weight = PackedWeight::try_new(format, [8, 16]).unwrap();
        let kind = PackedKernelOpKind::Contraction;
        assert_eq!(
            admit_packed(table, weight, kind, &default_caps_for(Backend::SpirvVulkan)),
            Err(Capability::PackedLowering { format, op: kind })
        );
        // Restoring the row (the real table) makes the same call succeed.
        assert_eq!(
            admit_packed(
                PACKED_LOWERING,
                weight,
                kind,
                &default_caps_for(Backend::SpirvVulkan)
            ),
            Ok(format)
        );
    }
}
