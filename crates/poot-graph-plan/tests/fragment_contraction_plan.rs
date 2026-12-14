//! POOT-1436: the planner takes a fragment tiling for a narrowed contraction where the device has a matrix unit for
//! the operands, and the scalar tiling everywhere else.
//!
//! Every row drives the production `compile` and reads the schedule of the kernel request the plan holds. The
//! choice reads the policy (through the operand precision `select_operand_precision` writes), the target's matrix
//! units and the shapes, and nothing else.

use poot_graph_ir::ContractionHead;
use poot_graph_ir::{
    Builder, FragmentDtype, Graph, MatmulPrecision, OpKind, OperandPrecision, TensorType,
};
use poot_graph_plan::{CompileLimits, CompileOptions, KernelChoice, Program, Target, compile};
use poot_kernelgen::{ContractionSpec, KernelRequest, Schedule};
use poot_quant::PackedWeight;
use poot_quant::WeightFormat;
use poot_target::{
    AmdArch, Backend, DeviceCaps, FragmentLayout, LaneMap, MatrixUnits, Queried, SubgroupSupport,
};
use poot_tensor::DType;

/// The long prefill projection of the bank (`prefill-dense-bf16-nk`): 2048 rows by a 3072 x 1024 weight.
const M: usize = 2048;
const K: usize = 1024;
const N: usize = 3072;

/// ROCm caps with the RDNA3 WMMA lowering (bf16 and f16 fragments, declared lane map), as the ROCm runtime reports
/// them on gfx11.
fn rocm_wmma() -> Target {
    let mut caps = DeviceCaps::rocm_default();
    caps.matrix_units = Queried::Known(MatrixUnits::amd("gfx1151", 32));
    // The wavefront is the device's: a live agent query reports it, the fixture states it.
    caps.subgroup = Queried::Known(SubgroupSupport::Present {
        min_size: 32,
        max_size: 32,
    });
    Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps,
    }
}

/// wgpu over RADV: an opaque f16 cooperative matrix, one subgroup per workgroup.
fn wgpu() -> Target {
    Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
    }
}

/// Raw Vulkan over RADV: the same unit, with several subgroups per workgroup.
fn vulkan() -> Target {
    Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: poot_test_util::device_caps::vulkan_rdna3_igpu(),
    }
}

fn rocm_without_units() -> Target {
    Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps: DeviceCaps::rocm_default(),
    }
}

fn compiled(g: &Graph, target: &Target, policy: MatmulPrecision) -> Program {
    let options = CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(policy);
    compile(g, target, &options).expect("the graph compiles")
}

/// `matmul(x, transpose(w))` with a bf16 `[N, K]` checkpoint weight: the dense fold turns it into one
/// `DenseContraction` over the weight as stored.
fn dense_bf16() -> Graph {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![M, K])).unwrap();
    let w = b
        .constant("w", TensorType::new(vec![N, K], DType::BF16))
        .unwrap();
    let out = b.matmul(x, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
    b.finish(out).unwrap()
}

/// `matmul(x, w)` over an f32 `[K, N]` weight: the plain matmul's tiled route.
fn matmul_f32() -> Graph {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![M, K])).unwrap();
    let w = b.constant("w", TensorType::f32(vec![K, N])).unwrap();
    let out = b.matmul(x, w).unwrap();
    b.finish(out).unwrap()
}

/// A packed (Q8_0) linear over `M` rows.
fn packed_q8() -> Graph {
    let descriptor = PackedWeight::try_new(WeightFormat::Q8_0, [N, K]).unwrap();
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![M, K])).unwrap();
    let out = poot_graph_ir::test_support::packed_graphs::packed_linear(
        &b, x, "layer", descriptor, None, None,
    )
    .unwrap();
    b.finish(out).unwrap()
}

/// `IndexedMatMul(x [M, K], w [8, K, N], ids [M])`: each row reads its own expert's slab.
fn indexed() -> Graph {
    let experts = 8;
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![M, K])).unwrap();
    let w = b
        .constant("w", TensorType::f32(vec![experts, K, 512]))
        .unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![M], DType::I32),
            poot_graph_ir::IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let out = b.indexed_matmul(x, w, ids).unwrap();
    b.finish(out).unwrap()
}

/// The schedule of the kernel request behind the first equation `want` selects.
fn schedule_of(program: &Program, want: impl Fn(&OpKind) -> bool) -> Schedule {
    let (eqn, _) = program
        .planned()
        .find(|(eqn, _)| want(&eqn.op))
        .expect("the equation is planned");
    match program.kernel_choice(eqn) {
        KernelChoice::Generated(KernelRequest::Contraction(spec)) => match spec {
            ContractionSpec::DenseTiled(spec) => spec.schedule,
            ContractionSpec::Indexed(spec) => spec.schedule,
            ContractionSpec::Packed(spec) => spec.schedule,
            other => panic!("not a tiled contraction: {other:?}"),
        },
        other => panic!("expected a generated contraction, got {other:?}"),
    }
}

/// Each family is matched bare or as an epilogue's head.
fn is_dense(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::DenseContraction { .. }
            | OpKind::ContractionEpilogue {
                head: ContractionHead::Dense { .. },
                ..
            }
    )
}

fn is_matmul(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::MatMul { .. }
            | OpKind::ContractionEpilogue {
                head: ContractionHead::MatMul { .. },
                ..
            }
    )
}

fn is_packed(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::PackedContraction { .. }
            | OpKind::ContractionEpilogue {
                head: ContractionHead::Packed { .. },
                ..
            }
    )
}

fn is_indexed(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::IndexedMatMul { .. }
            | OpKind::ContractionEpilogue {
                head: ContractionHead::Indexed { .. },
                ..
            }
    )
}

/// The fragment dtype, layout and waves of a fragment schedule.
fn fragment(schedule: Schedule) -> (FragmentDtype, FragmentLayout, u32) {
    match schedule {
        Schedule::FragmentTiled {
            waves_m,
            waves_n,
            tile,
            ..
        } => (tile.dtype, tile.layout, waves_m.get() * waves_n.get()),
        other => panic!("expected a fragment tiling, got {other:?}"),
    }
}

/// A `Narrow` policy on ROCm plans every prefill-shaped dense and packed contraction family on the
/// f16 fragment (POOT-1458: f16 first where the unit has it) with the declared lane map: a dense contraction over
/// a bf16 weight, a plain matmul over an f32 `[K, N]` weight, and a packed (quantized) contraction. Mutation: in `RegisterTiling::candidates`, drop the
/// fragment chain; every row plans the scalar tiling and goes red with `expected a fragment tiling`.
#[test]
fn a_narrow_policy_plans_the_fragment_tiling_on_rocm() {
    let target = rocm_wmma();
    let declared = FragmentLayout::Declared(LaneMap::Rdna3);
    for (name, graph, want) in [
        (
            "dense bf16 nk",
            dense_bf16(),
            is_dense as fn(&OpKind) -> bool,
        ),
        ("matmul f32 kn", matmul_f32(), is_matmul),
        ("packed q8_0", packed_q8(), is_packed),
    ] {
        let program = compiled(&graph, &target, MatmulPrecision::Narrow);
        let schedule = schedule_of(&program, want);
        let (dtype, layout, waves) = fragment(schedule);
        assert_eq!(
            (dtype, layout),
            (FragmentDtype::F16, declared),
            "{name}: {schedule:?}"
        );
        assert!(
            waves > 1,
            "{name}: a long prefill takes several waves: {schedule:?}"
        );
        let (rows, cols) = schedule.output_tile().unwrap();
        assert!(
            rows >= 64 && cols >= 64,
            "{name}: a long prefill takes a large output tile, got {rows} x {cols}"
        );
    }
}

/// Without a `Narrow` policy, or without a matrix unit for the operands, the scalar tiling plans: the policy is a
/// permission and the device's units are the other half of it. Mutation: let `candidates` offer fragments to a
/// contraction whose `TiledShape::narrowed` is `None`; the exact row goes red.
#[test]
fn an_exact_policy_or_a_device_without_units_plans_the_scalar_tiling() {
    for (name, target, policy) in [
        ("exact policy", rocm_wmma(), MatmulPrecision::Exact),
        ("no units", rocm_without_units(), MatmulPrecision::Narrow),
    ] {
        let program = compiled(&dense_bf16(), &target, policy);
        let schedule = schedule_of(&program, is_dense);
        assert!(
            matches!(schedule, Schedule::RegisterTiled { .. }),
            "{name}: {schedule:?}"
        );
    }
}

/// POOT-1757: RADV has an opaque f16 cooperative-matrix unit; with aliased `Opaque` scratch LDS (fitting
/// `128 x 128` in `<= 65,536` B) and direct hardware `F16` LDS staging (`OpFConvert`), prefill projections
/// narrow onto `Schedule::FragmentTiled` under the `narrow` policy on multi-wave raw Vulkan (`128 x 128`),
/// while one-wave `wgpu` stays on exact scalar `RegisterTiled`. A declared narrowing under `MatmulPrecision::Exact`
/// also plans opaque f16 fragments.
/// Mutation: let `register_tiled_launch` fall back to `RegisterTiling::choose` for a narrowed shape; the
/// declared row plans a narrowed register tiling and goes red.
#[test]
fn radv_vulkan_narrows_to_128x128_fragments_while_one_wave_wgpu_stays_exact() {
    let program = compiled(&dense_bf16(), &vulkan(), MatmulPrecision::Narrow);
    let schedule = schedule_of(&program, is_dense);
    let (dtype, layout, waves) = fragment(schedule);
    assert_eq!(
        (dtype, layout),
        (FragmentDtype::F16, FragmentLayout::Opaque),
        "raw Vulkan narrows prefill projections onto opaque f16 fragments: {schedule:?}"
    );
    assert!(waves > 1, "raw Vulkan runs several subgroups: {waves}");
    assert_eq!(
        schedule.output_tile(),
        Some((128, 128)),
        "aliased scratch unlocks 128x128 tiles within 64 KiB LDS: {schedule:?}"
    );

    let wgpu_program = compiled(&dense_bf16(), &wgpu(), MatmulPrecision::Narrow);
    let wgpu_schedule = schedule_of(&wgpu_program, is_dense);
    assert!(
        matches!(wgpu_schedule, Schedule::RegisterTiled { .. }),
        "1-wave wgpu stays exact RegisterTiled under Narrow: {wgpu_schedule:?}"
    );

    let declared = {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![M, K])).unwrap();
        let w = b.constant("w", TensorType::f32(vec![K, N])).unwrap();
        let out = b
            .matmul_as(x, w, OperandPrecision::Narrow(FragmentDtype::F16))
            .unwrap();
        b.finish(out).unwrap()
    };
    let program = compiled(&declared, &vulkan(), MatmulPrecision::Exact);
    let (dtype, layout, waves) = fragment(schedule_of(&program, is_matmul));
    assert_eq!(
        (dtype, layout),
        (FragmentDtype::F16, FragmentLayout::Opaque)
    );
    assert!(waves > 1, "raw Vulkan runs several subgroups: {waves}");
}

/// An indexed prefill (each row reads its own expert's slab) runs the fragment tiling under a narrow policy: compile
/// groups its rows by expert (POOT-1451), so every fragment's rows share one expert's weight tile, and the tiling's
/// output tile is the grouping's block. Mutation: drop the fragment dtype from the indexed planner's terms
/// (`fragment: None` in `indexed_tiled_shape`); the request keeps the scalar tiling and this row goes red.
#[test]
fn an_indexed_prefill_runs_the_fragment_tiling_over_its_grouped_rows_under_a_narrow_policy() {
    let program = compiled(&indexed(), &rocm_wmma(), MatmulPrecision::Narrow);
    let schedule = schedule_of(&program, is_indexed);
    assert!(
        matches!(schedule, Schedule::FragmentTiled { .. }),
        "{schedule:?}"
    );
    let block = program
        .planned()
        .find_map(|(eqn, _)| match eqn.op {
            OpKind::ExpertGroup { block, .. } => Some(block),
            _ => None,
        })
        .expect("the rows are grouped");
    assert_eq!(schedule.output_tile().map(|(rows, _)| rows), Some(block));
}

/// POOT-1757 (SC-001): on Strix Halo Vulkan (`vulkan_rdna3_igpu` caps) under `MatmulPrecision::Narrow`, every
/// `Qwen3-4B` (`Q4_K_M` and `BF16`) trunk projection at `M >= 128` plans onto `Schedule::FragmentTiled` (zero
/// `RegisterTiled` fallbacks), `128 x 128` tiles fit within `65,536` B LDS, and `M = 1` `lm_head` stays on
/// `Schedule::Gemv`. Mutation: disable scratch LDS aliasing (`staged + scratch` in `contraction/tiled.rs`);
/// `128 x 128` exceeds `65,536` B LDS and this test fails.
#[test]
fn strix_halo_vulkan_plans_qwen3_4b_prefill_projections_onto_fragment_tiled() {
    let target = vulkan();
    let projections = [
        ("q_proj", 2560usize, 4096usize),
        ("kv_proj", 2560, 1024),
        ("o_proj", 4096, 2560),
        ("gate_up_proj", 2560, 9728),
        ("down_proj", 9728, 2560),
    ];
    let mut saw_128x128 = 0usize;
    let mut fragment_count = 0usize;
    for m in [128usize, 512, 2048] {
        for &(label, k, n) in &projections {
            // BF16 dense trunk projection
            let bf16_graph = {
                let b = Builder::for_tests();
                let x = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
                let w = b
                    .constant("w", TensorType::new(vec![n, k], DType::BF16))
                    .unwrap();
                let out = b.matmul(x, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
                b.finish(out).unwrap()
            };
            // Q4_K packed trunk projection
            let q4k_graph = {
                let descriptor = PackedWeight::try_new(WeightFormat::Q4_K, [n, k]).unwrap();
                let b = Builder::for_tests();
                let x = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
                let out = poot_graph_ir::test_support::packed_graphs::packed_linear(
                    &b, x, "layer", descriptor, None, None,
                )
                .unwrap();
                b.finish(out).unwrap()
            };
            for (kind, graph, want) in [
                ("BF16", bf16_graph, is_dense as fn(&OpKind) -> bool),
                ("Q4_K", q4k_graph, is_packed as fn(&OpKind) -> bool),
            ] {
                let program = compiled(&graph, &target, MatmulPrecision::Narrow);
                let schedule = schedule_of(&program, want);
                match schedule {
                    Schedule::FragmentTiled { tile, .. } => {
                        fragment_count += 1;
                        assert_eq!(tile.dtype, FragmentDtype::F16, "{label} {kind} M={m}");
                        assert_eq!(tile.layout, FragmentLayout::Opaque, "{label} {kind} M={m}");
                        if schedule.output_tile() == Some((128, 128)) {
                            saw_128x128 += 1;
                        }
                    }
                    Schedule::RegisterTiled { .. } => {
                        panic!(
                            "{label} {kind} M={m} fell back to RegisterTiled on Strix Halo Vulkan: {schedule:?}"
                        );
                    }
                    other => panic!("{label} {kind} M={m}: unexpected schedule {other:?}"),
                }
                for (_, plan) in program.planned() {
                    if let Some(dispatch) = plan.single() {
                        let used = poot_kernelgen::BodyUse::measure(dispatch.body())
                            .expect("measurable LDS");
                        assert!(
                            used.lds_bytes <= 65_536,
                            "{label} {kind} M={m}: LDS {} B > 65,536 B",
                            used.lds_bytes
                        );
                    }
                }
            }
        }
    }
    assert_eq!(fragment_count, 3 * projections.len() * 2);
    assert!(
        saw_128x128 > 0,
        "large Qwen3-4B prefill projections must unlock 128x128 FragmentTiled tiles within 65,536 B LDS"
    );

    // Decode lm_head (M = 1, K = 2560, N = 151936) stays on Schedule::Gemv.
    let lm_head = {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![1, 2560])).unwrap();
        let w = b
            .constant("w", TensorType::new(vec![151_936, 2560], DType::BF16))
            .unwrap();
        let out = b.matmul(x, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
        b.finish(out).unwrap()
    };
    let program = compiled(&lm_head, &target, MatmulPrecision::Narrow);
    let (eqn, _) = program
        .planned()
        .find(|(eqn, _)| is_dense(&eqn.op))
        .expect("lm_head is planned");
    assert!(
        matches!(
            program.kernel_choice(eqn),
            KernelChoice::Generated(KernelRequest::Contraction(
                ContractionSpec::DenseGemv { .. }
            ))
        ),
        "M=1 lm_head must stay on DenseGemv, got {:?}",
        program.kernel_choice(eqn)
    );
}
