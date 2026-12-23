//! The register probe of a candidate tiling (POOT-1505): the body the generator emits for a contraction's shape under
//! one tiling, its operands, weight format and rows as the shape states them, with no epilogue. A device's compiler
//! compiles it to say whether the tiling spills ([`Feasibility::Compiled`]); every place the selection asks (the
//! precision pass, the expert grouping, the final plan) asks of this one body, so they cannot disagree.

use poot_graph_ir::{FragmentDtype, OperandPrecision};
use poot_kernel_ir::Body;
use poot_target::BufferStorage;

use super::{DenseTiledWeight, RegisterTiling, StagedWeight, TiledExtents, TiledRows, TiledShape};
use crate::KernelGenError;
use crate::helpers::WeightLayout;

/// A device compiler's answer for a probe: whether the compiled body keeps its values in registers (no local memory).
/// Implemented by the planner's compile feedback.
pub trait SpillCheck {
    /// Whether `probe` compiles without spilling; `false` when it spills or does not compile.
    fn holds(&self, probe: &Body) -> bool;
}

/// What decides whether the device runs a candidate tiling's registers.
#[derive(Clone, Copy)]
pub enum Feasibility<'a> {
    /// The register model alone: what a tiling holds across its loop within the held share of the lane's registers
    /// (`poot_target::RegisterBudget::loop_registers`).
    Model,
    /// The device's compiler: the candidate's probe ([`probe_body`]) compiles without spilling. The register model
    /// only prunes what the lane's registers cannot hold at all (`poot_target::RegisterBudget::lane_registers`).
    Compiled(&'a dyn SpillCheck),
}

impl std::fmt::Debug for Feasibility<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Model => f.write_str("Model"),
            Self::Compiled(_) => f.write_str("Compiled"),
        }
    }
}

/// The precision `shape`'s operands are read at: exact, or narrowed to their fragment dtype.
fn precision_of(shape: TiledShape) -> OperandPrecision {
    match shape.narrowed {
        None => OperandPrecision::Exact,
        Some(dtype) => OperandPrecision::Narrow(dtype),
    }
}

/// The body the generator emits for `shape` under `tiling`, with no epilogue (POOT-1505): a packed weight's
/// contraction (grouped rows: the expert-indexed one), or a dense weight's (grouped rows: the indexed contraction over
/// a stacked weight). A 16-bit dense weight is staged from its stored half dtype (bf16 when unspecified), a 32-bit one
/// from f32; the activation uses `shape.activation_stored` verbatim. The metadata's values are runtime arguments, not
/// part of what the compiler allocates.
pub(crate) fn probe_body(
    shape: TiledShape,
    tiling: RegisterTiling,
    caps: &poot_target::DeviceCaps,
) -> Result<Body, KernelGenError> {
    let conversions = caps.rounding_conversions;
    let lds_bytes = caps.lds_bytes;
    let precision = precision_of(shape);
    let schedule = tiling.schedule();
    let (k, n) = (shape.k as u32, shape.out_per_block as u32);
    let name = format!(
        "register_probe_{:?}_{:?}_{k}x{n}_{:?}",
        shape.weight, precision, schedule
    )
    .replace(|c: char| !c.is_ascii_alphanumeric(), "_");
    let grouped = matches!(shape.rows, TiledRows::Grouped { .. });
    let experts = match shape.rows {
        TiledRows::Grouped { groups, .. } => groups.saturating_sub(1) as u32,
        TiledRows::Dense => 0,
    };
    match shape.weight {
        StagedWeight::Packed(format) => {
            let meta: Vec<u32> = if grouped {
                vec![k, n, experts, 0, 0, 0, 0]
            } else {
                vec![k, n]
            };
            crate::packed::packed_contraction(
                &name,
                format,
                schedule,
                &meta,
                None,
                if grouped {
                    crate::PackedRows::Indexed
                } else {
                    crate::PackedRows::Blocks
                },
                super::TiledRead {
                    precision,
                    activation_stored: shape.activation_stored,
                    conversions,
                },
                lds_bytes,
            )
        }
        StagedWeight::Dense { .. } | StagedWeight::DenseStored(_) => {
            let storage = match shape.weight {
                StagedWeight::Dense { bits: 16 }
                | StagedWeight::DenseStored(FragmentDtype::Bf16) => BufferStorage::bf16_packed(),
                StagedWeight::DenseStored(FragmentDtype::F16) => BufferStorage::f16_packed(),
                _ => BufferStorage::f32(),
            };
            if grouped {
                super::indexed_contraction(
                    &name,
                    schedule,
                    shape.layout,
                    storage,
                    &[k, n, 0, 0, 0, experts],
                    None,
                    precision,
                    conversions,
                    lds_bytes,
                )
            } else {
                let weight = match shape.layout {
                    WeightLayout::Nk => DenseTiledWeight::Nk(storage),
                    WeightLayout::Kn => DenseTiledWeight::KnF32,
                };
                super::dense_tiled_contraction(
                    &name,
                    weight,
                    schedule,
                    TiledExtents {
                        k: shape.k,
                        out_per_block: shape.out_per_block,
                        split_k: 1,
                    },
                    None,
                    super::TiledRead {
                        precision,
                        activation_stored: shape.activation_stored,
                        conversions,
                    },
                    lds_bytes,
                )
            }
        }
    }
}

/// Probe body for a co-located `Combined` [`super::SiblingTiledSpec`] over `siblings` equal-`N`
/// accumulators, compiled by `RegisterFeedback` to verify zero register spills.
pub(crate) fn combined_sibling_probe_body(
    shape: TiledShape,
    tiling: RegisterTiling,
    siblings: usize,
    caps: &poot_target::DeviceCaps,
) -> Result<Body, KernelGenError> {
    let precision = precision_of(shape);
    let schedule = tiling.schedule();
    let k = shape.k.max(1);
    let n = shape.out_per_block.max(1);
    let m = shape.m_per_block.max(1);
    let name = format!(
        "register_probe_combined{siblings}_{:?}_{:?}_{k}x{n}_{:?}",
        shape.weight, precision, schedule
    )
    .replace(|c: char| !c.is_ascii_alphanumeric(), "_");
    let grouped_experts = match shape.rows {
        TiledRows::Grouped { groups, .. } => Some(groups.saturating_sub(1).max(1)),
        TiledRows::Dense => None,
    };
    let weights = match (shape.weight, grouped_experts) {
        (StagedWeight::Packed(format), Some(experts)) => {
            super::SiblingTiledWeights::PackedIndexed {
                format,
                experts,
                act_row_divisor: 1,
            }
        }
        (StagedWeight::Packed(format), None) => super::SiblingTiledWeights::Packed(format),
        (StagedWeight::Dense { bits: 16 } | StagedWeight::DenseStored(FragmentDtype::Bf16), _) => {
            super::SiblingTiledWeights::Dense(BufferStorage::bf16_packed())
        }
        (StagedWeight::DenseStored(FragmentDtype::F16), _) => {
            super::SiblingTiledWeights::Dense(BufferStorage::f16_packed())
        }
        (StagedWeight::Dense { .. }, _) => super::SiblingTiledWeights::Dense(BufferStorage::f32()),
    };
    let mut steps = Vec::with_capacity(siblings.saturating_sub(1));
    for s in 1..siblings {
        let lhs = if s == 1 {
            super::EpilogueInput::Head
        } else {
            super::EpilogueInput::Step(s - 2)
        };
        steps.push(super::EpilogueStep {
            op: crate::FloatOp::new(crate::FusedScalarOp::Binary(poot_kernel_ir::BinOp::Mul))
                .expect("float Mul"),
            inputs: vec![lhs, super::EpilogueInput::Sibling(s)],
        });
    }
    let output = if steps.is_empty() {
        super::EpilogueInput::Head
    } else {
        super::EpilogueInput::Step(steps.len() - 1)
    };
    let epilogue = super::Epilogue {
        dt: poot_kernel_ir::Ty::F32,
        out_shape: vec![m, n],
        leaves: Vec::new(),
        steps,
        output,
    };
    let mut meta = vec![k as u32, m as u32, 1, 0, 1];
    if let super::SiblingTiledWeights::PackedIndexed {
        format, experts, ..
    } = weights
    {
        let (edge_m, _) = tiling.output_tile();
        let positions = poot_graph_ir::ExpertGrouping {
            rows: m,
            experts,
            block: edge_m,
        }
        .positions()
        .max(edge_m);
        meta.push(positions as u32);
        meta.push(experts as u32);
        let sources_per = match format.descriptor().storage {
            poot_quant::OperandStorage::Blocks(_) => 1,
            poot_quant::OperandStorage::Planar(l) => l.operands.len(),
        };
        meta.resize(meta.len() + siblings * sources_per, 0);
    }
    let spec = super::SiblingTiledSpec {
        weights,
        schedule,
        k,
        m_rows: m,
        ns: vec![n; siblings],
        epilogues: Vec::new(),
        combined: Some(epilogue),
        precision,
        activation_stored: shape.activation_stored,
        grid: [tiling.workgroup_lanes() as u32, 1, 1],
        meta,
    };
    super::sibling_tiled_contraction(&name, &spec, caps)
}
