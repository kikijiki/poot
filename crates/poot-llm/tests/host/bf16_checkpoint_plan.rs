//! Card 298 regression (CPU only, no GPU and no checkpoint needed): every equation of a
//! natively-bf16 checkpoint's prefill and decode graph must plan on wgpu and on ROCm with every BF16 const
//! kept BF16 (Card 1011: no pass retypes a const to F32).
//!
//! A natively BF16 checkpoint declares every weight const BF16 while the activation stays F32. Every BF16
//! weight const stays BF16, and `compile`'s dense contraction fold reads each projection's weight as stored
//! through a `DenseContraction` (residency; no f32 device shadow).
//!
//! Synthetic configs reproduce the operand shapes without loading weights. Covers the tracer's
//! dtype choice and `compile` planning on wgpu and ROCm.

use poot_tensor::DType;
use std::collections::BTreeSet;

use poot_graph_ir::{Atom, Eqn, Graph, OpKind, Storage, ValueId};
use poot_graph_plan::{CompileLimits, CompileOptions, Target, compile};
use poot_models::model::{LogitRows, StepSpec};
use poot_models::test_support::dense::{Dense, Family, step};
use poot_target::Backend;

/// olmo2-1b proportions with vocab/layers shrunk; hidden, heads, head_dim and inter are real. The
/// checkpoint is natively BF16 (zeros: only the traced graph is read).
fn olmo2_like(family: Family) -> Dense {
    Dense::new(family)
        .vocab(512)
        .dims(2048, 8192, 2)
        .heads(16, 16)
        .head_dim(128)
        .max_positions(4096)
}

/// `dense`'s BF16 checkpoint traced as one step program (`tokens` new tokens over `cap` positions).
fn traced(dense: &Dense, tokens: usize, cap: usize) -> Graph {
    let m = dense.zeroed_model(DType::BF16);
    m.model
        .trace(
            &StepSpec::step(step(1, tokens, cap, LogitRows::Last)),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap()
}

fn backends() -> Vec<Backend> {
    vec![
        Backend::SpirvVulkan,
        Backend::AmdGcn(poot_target::AmdArch::gfx1151()),
    ]
}

/// Whether `eqn` is an unfolded `MatMul` reading a BF16 operand.
fn bf16_matmul(g: &Graph, eqn: &Eqn) -> bool {
    eqn.op == OpKind::matmul()
        && eqn
            .inputs
            .iter()
            .any(|operand| matches!(operand, Atom::Value(v) if g.aval(*v).dtype == DType::BF16))
}

/// The BF16 consts of `g`.
fn bf16_consts(g: &Graph) -> BTreeSet<ValueId> {
    g.values()
        .iter_enumerated()
        .filter(|(_, meta)| meta.storage == Storage::Const && meta.aval.dtype == DType::BF16)
        .map(|(id, _)| id)
        .collect()
}

/// The `Cast{BF16 -> F32}` equations of `g`.
fn bf16_widening_casts(g: &Graph) -> usize {
    g.eqns()
        .iter()
        .filter(|e| {
            matches!(e.op, OpKind::Cast { to: DType::F32 })
                && e.inputs.first().is_some_and(|operand| {
                    let Atom::Value(v) = operand else {
                        return false;
                    };
                    g.aval(*v).dtype == DType::BF16
                })
        })
        .count()
}

#[test]
fn bf16_prefill_and_decode_graphs_plan_on_wgpu_and_rocm() {
    let (n, cap) = (32usize, 64usize);
    let olmo2 = olmo2_like(Family::Olmo2);
    let graphs = [
        ("olmo2 prefill", traced(&olmo2, n, cap)),
        ("olmo2 decode", traced(&olmo2, 1, cap)),
        ("qwen2 prefill", traced(&olmo2_like(Family::Qwen2), n, cap)),
    ];

    let options = CompileOptions::new(CompileLimits::STANDARD)
        .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);

    for (what, raw) in &graphs {
        for backend in backends() {
            let target = Target::Gpu {
                backend,
                caps: poot_test_util::device_caps::default_caps_for(backend),
            };
            let program = compile(raw, &target, &options)
                .unwrap_or_else(|e| panic!("{what} on {backend:?}: compile failed: {e}"));
            let prepared = program.graph();

            // Card 1011: no BF16 const is retyped to F32 -- the BF16 const set is untouched. Every BF16
            // projection is folded into a `DenseContraction` that reads the checkpoint weight as stored
            // (decode as the generated `[N, K]` Gemv, prefill as the generated tiled body), so no BF16
            // `MatMul` is left and the pass adds no widening Cast for a weight.
            assert_eq!(
                bf16_consts(prepared),
                bf16_consts(raw),
                "{what} on {backend:?}: a BF16 const was retyped"
            );
            assert!(
                !bf16_consts(raw).is_empty(),
                "{what} on {backend:?}: the checkpoint graph must hold BF16 consts"
            );
            assert!(
                !prepared.eqns().iter().any(|e| bf16_matmul(prepared, e)),
                "{what} on {backend:?}: a BF16 MatMul survived the dense fold"
            );
            assert!(
                prepared.eqns().iter().any(|e| matches!(
                    e.op,
                    OpKind::DenseContraction { .. }
                        | OpKind::ContractionEpilogue {
                            head: poot_graph_ir::ContractionHead::Dense { .. },
                            ..
                        }
                        | OpKind::SiblingContraction {
                            kind: poot_graph_ir::SiblingKind::Dense { .. },
                            ..
                        }
                )),
                "{what} on {backend:?}: the BF16 projections must fold into DenseContractions"
            );
            assert!(
                bf16_widening_casts(prepared) <= bf16_widening_casts(raw),
                "{what} on {backend:?}: the pass adds no widening Cast for a weight"
            );
        }
    }
}
