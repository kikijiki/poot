//! POOT-1437: the planner takes a fragment tiling for a narrowed prefill attention where the device has a matrix unit
//! for the operands. A narrowed attention has no other schedule: where no fragment tiling beats the exact register
//! tiles the pass leaves the attention `Exact`, and a declared narrowing there is a typed refusal (POOT-1476).
//!
//! Every row drives the production `compile` and reads the schedule of the attention kernel request the plan holds.
//! The choice reads the equation's operand precision, the target's matrix units and the shapes, and nothing else.

use poot_graph_ir::{
    Atom, AttentionAttrs, Builder, FragmentDtype, Graph, MatmulPrecision, OpKind, OperandPrecision,
    TensorType,
};
use poot_graph_plan::{
    Capability, CompileError, CompileLimits, CompileOptions, KernelChoice, PlanError, Program,
    Target, compile,
};
use poot_kernelgen::{
    AttentionMicro, AttentionSchedule, AttentionSpec, KernelRequest, KvLane, QOperand, WaveTile,
};
use poot_target::{
    AmdArch, Backend, DeviceCaps, FragmentLayout, LaneMap, MatrixUnits, Queried, RegisterFile,
    SubgroupSupport,
};
use poot_tensor::DType;

/// A causal prefill of the bank's `prefill-attention-2048` shape: 32 query heads over 8 key/value heads of width
/// 128, 2048 positions, an f16 KV cache.
const HQ: usize = 32;
const HKV: usize = 8;
const L: usize = 2048;

/// ROCm caps with the RDNA3 WMMA lowering (bf16 and f16 fragments, declared lane map), as the ROCm runtime reports
/// them on gfx11.
fn rocm_wmma() -> Target {
    let mut caps = DeviceCaps::rocm_default();
    caps.matrix_units = Queried::Known(MatrixUnits::amd("gfx1151", 32));
    caps.register_file = AmdArch::gfx1151().register_file();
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
        caps: DeviceCaps {
            // The wavefront is the device's, and the clustered attention walk needs it reported.
            subgroup: Queried::Known(poot_target::SubgroupSupport::Present {
                min_size: 32,
                max_size: 32,
            }),
            ..DeviceCaps::rocm_default()
        },
    }
}

/// One attention equation declaring `precision` over `[1, HQ, L, d]` queries and an f16 KV cache.
fn attention(precision: OperandPrecision, d: usize) -> Graph {
    attention_of(precision, HQ, d)
}

/// [`attention`] over `hq` query heads.
fn attention_of(precision: OperandPrecision, hq: usize, d: usize) -> Graph {
    let b = Builder::for_tests();
    let q = b.constant("q", TensorType::f32(vec![1, hq, L, d])).unwrap();
    let kv = TensorType::new(vec![1, HKV, L, d], DType::F16);
    let k = b.constant("k", kv.clone()).unwrap();
    let v = b.constant("v", kv).unwrap();
    let mask = b
        .constant("mask", TensorType::f32(vec![1, 1, L, L]))
        .unwrap();
    let mut plan = b.append_plan(0).unwrap();
    let out = plan
        .equation(
            OpKind::Attention(AttentionAttrs {
                precision,
                ..AttentionAttrs::new(hq / HKV, 0.25, None)
            }),
            [q, k, v, mask].map(|t| Atom::Value(t.id())).to_vec(),
        )
        .expect("the attention types");
    plan.declare_result(out).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let out = b.commit_append(&mut prepared).unwrap();
    b.finish(out).unwrap()
}

/// `g` compiled under the exact policy: each graph declares its own per-equation precision, which the narrow
/// policy would otherwise override.
fn compiled(g: &Graph, target: &Target) -> Program {
    let options =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);
    compile(g, target, &options).expect("the graph compiles")
}

/// The capability `g` is refused for on `target` under the exact policy (so only a declared precision narrows).
fn refused(g: &Graph, target: &Target) -> Capability {
    refused_or_planned(g, target).expect("the graph must be refused")
}

/// The capability `g` is refused for on `target` under the exact policy, or `None` when it compiles.
fn refused_or_planned(g: &Graph, target: &Target) -> Option<Capability> {
    let options =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);
    match compile(g, target, &options) {
        Err(CompileError::Plan(error)) => match *error {
            PlanError::Refused(refusal) => Some(refusal.missing),
            other => panic!("expected a typed refusal or a program, got {other:?}"),
        },
        Err(other) => panic!("expected a typed refusal or a program, got {other:?}"),
        Ok(_) => None,
    }
}

/// The precision the `narrow` policy gives the one attention of `g` on `target`.
fn selected(g: &Graph, target: &Target) -> OperandPrecision {
    let options =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Narrow);
    let program = compile(g, target, &options).expect("the graph compiles");
    program
        .planned()
        .find_map(|(eqn, _)| match &eqn.op {
            OpKind::Attention(attrs) => Some(attrs.precision),
            _ => None,
        })
        .expect("the attention equation is planned")
}

/// The attention kernel request behind the plan's one attention equation.
fn spec_of(program: &Program) -> AttentionSpec {
    let (eqn, _) = program
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::Attention(_)))
        .expect("the attention equation is planned");
    match program.kernel_choice(eqn) {
        KernelChoice::Generated(KernelRequest::Attention(spec)) => spec.clone(),
        KernelChoice::Generated(KernelRequest::AttentionRows(rows)) => rows.spec.clone(),
        other => panic!("expected a generated attention, got {other:?}"),
    }
}

/// The fragment micro-tile of the tiled schedule `spec` holds: `(lanes, dtype, layout, score, out)`.
fn fragment_of(
    spec: &AttentionSpec,
) -> Option<(usize, FragmentDtype, FragmentLayout, WaveTile, WaveTile)> {
    match spec.schedule {
        AttentionSchedule::Tiled {
            lanes,
            micro:
                AttentionMicro::Fragment {
                    dtype,
                    layout,
                    score,
                    out,
                    ..
                },
            ..
        } => Some((lanes, dtype, layout, score, out)),
        _ => None,
    }
}

/// On the gfx11 matrix unit an f16-narrowed attention plans fragments of f16 with the declared lane map: a
/// workgroup of whole waves, both products' wave grids covering exactly those waves. The rows pass `select`
/// through the equation alone, with no driver option.
#[test]
fn a_narrowed_prefill_attention_plans_declared_f16_fragments_on_the_rocm_matrix_unit() {
    let program = compiled(
        &attention(OperandPrecision::Narrow(FragmentDtype::F16), 128),
        &rocm_wmma(),
    );
    let spec = spec_of(&program);
    assert_eq!(spec.kv, KvLane::F16);
    let (lanes, dtype, layout, score, out) =
        fragment_of(&spec).unwrap_or_else(|| panic!("a fragment tiling, got {:?}", spec.schedule));
    assert_eq!(dtype, FragmentDtype::F16);
    assert_eq!(layout, FragmentLayout::Declared(LaneMap::Rdna3));
    assert_eq!(lanes % 32, 0, "whole waves: {lanes} lanes");
    assert_eq!((score.waves_m, score.waves_n), (lanes / 32, 1));
    assert_eq!((out.waves_m, out.waves_n), (lanes / 32, 1));
    let (_, plan) = program
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::Attention(_)))
        .expect("attention planned");
    let body = plan.dispatches()[0].body();
    assert_eq!(
        body.workgroup_locals.len(),
        4,
        "Split-Q Rdna3 Single allocates [K_ARRAY, P_ARRAY, Q_ARRAY, V_ARRAY] with zero softmax LDS"
    );
    let barriers = body
        .blocks
        .iter()
        .filter(|b| matches!(b.terminator, poot_kernel_ir::Terminator::Barrier { .. }))
        .count();
    assert_eq!(
        barriers, 3,
        "1 pre-loop barrier + 2 software-pipelined K/V loop barriers on Rdna3"
    );
}

/// bf16 operands on the same unit plan bf16 fragments (the K and V an f16 cache holds are converted as they are
/// staged).
#[test]
fn a_bf16_narrowed_prefill_attention_plans_bf16_fragments_on_the_rocm_matrix_unit() {
    let program = compiled(
        &attention(OperandPrecision::Narrow(FragmentDtype::Bf16), 128),
        &rocm_wmma(),
    );
    let (_, dtype, ..) = fragment_of(&spec_of(&program)).expect("a fragment tiling");
    assert_eq!(dtype, FragmentDtype::Bf16);
}

/// A fragment tiling spends the workgroup memory on tile rows before workgroup width, and at equal rows takes the
/// narrowest workgroup: every key block is restaged once per `rows`, and more waves over the same rows measured
/// slower even with a wider key block (the bank's `prefill-attention-8192` with an f16 cache on gfx1151: POOT-1440,
/// 64 rows over 512 lanes 25.2 ms, 128 rows over 256 lanes 18.8 ms; POOT-1447, 128 rows with Q held over 512 lanes
/// 20.5 ms at a 64-key block, against 18.2 ms over 256 lanes at 32 keys with Q staged). The bank's 16-head,
/// 8-key/value-head, 128-wide prefill therefore plans the most rows the planner holds (128: `br` 64 of 2 heads) over
/// 256 lanes (the register tiles' width), a key block of 32 (the widest that fits beside them in the 64 KiB of
/// workgroup memory) and Q staged (held, its 64 registers do not fit beside the 80 of the accumulators).
///
/// Mutation: rank the fragment candidates `(lanes, rows, bc)` as the register tiles are; the plan is 32 rows over
/// 512 lanes and the rows assertion reads `left: 64, right: 128`. Mutation: give the softmax's maxima and sums
/// separate partial arrays; the 128-row, 32-key tiling needs 73 KiB, the plan falls back to a 16-key block and the
/// key-block assertion goes red. Mutation: rank the widest workgroup first at equal rows (the order before POOT-1447);
/// the plan is 512 lanes with a 64-key block and Q held, and the key-block assertion reads `left: 64, right: 32`.
#[test]
fn a_fragment_attention_spends_its_workgroup_memory_on_rows_before_lanes() {
    let target = rocm_wmma();
    let Target::Gpu { caps, .. } = &target else {
        unreachable!("a GPU target")
    };
    for dtype in [FragmentDtype::F16, FragmentDtype::Bf16] {
        let program = compiled(
            &attention_of(OperandPrecision::Narrow(dtype), 16, 128),
            &target,
        );
        let spec = spec_of(&program);
        let AttentionSchedule::Tiled { br, bc, lanes, .. } = spec.schedule else {
            panic!("{dtype:?}: a tiled schedule, got {:?}", spec.schedule);
        };
        assert!(fragment_of(&spec).is_some(), "{dtype:?}: fragments");
        assert_eq!(br * spec.n_rep, 128, "{dtype:?}: tile rows");
        assert_eq!(bc, 32, "{dtype:?}: key block");
        assert_eq!(lanes, 256, "{dtype:?}: lanes");
        assert!(
            matches!(
                spec.schedule,
                AttentionSchedule::Tiled {
                    micro: AttentionMicro::Fragment {
                        q: QOperand::Staged,
                        ..
                    },
                    ..
                }
            ),
            "{dtype:?}: Q staged"
        );
        let lds = spec.tiled_lds_bytes().expect("tiled").expect("fits");
        assert!(
            lds <= caps.lds_bytes as usize,
            "{dtype:?}: {lds} bytes of LDS"
        );
    }
}

/// Raw Vulkan over RADV reports an f16 cooperative matrix with an opaque layout and runs several subgroups per
/// workgroup: it plans opaque fragments over a workgroup as wide as the register tiles' (a head of width 64 here).
#[test]
fn a_narrowed_prefill_attention_plans_opaque_f16_fragments_on_raw_vulkan() {
    let program = compiled(
        &attention(OperandPrecision::Narrow(FragmentDtype::F16), 64),
        &vulkan(),
    );
    let spec = spec_of(&program);
    let (lanes, dtype, layout, ..) =
        fragment_of(&spec).unwrap_or_else(|| panic!("a fragment tiling, got {:?}", spec.schedule));
    assert_eq!(
        (dtype, layout),
        (FragmentDtype::F16, FragmentLayout::Opaque)
    );
    assert!(lanes > 32, "{lanes} lanes: several waves");
    assert!(
        matches!(
            spec.schedule,
            AttentionSchedule::Tiled {
                micro: AttentionMicro::Fragment {
                    q: QOperand::Held,
                    ..
                },
                ..
            }
        ),
        "an opaque fragment holds Q in registers too: {:?}",
        spec.schedule
    );
}

/// wgpu cannot widen its subgroups, so its fragment workgroup is one wave: measured on the bank's prefill attention
/// cells that is 11.6x to 13.8x slower than the register tiles, so the planner has no fragment tiling there. A
/// narrowed attention then has no schedule (the register tiles would round for no speed): the `narrow` policy leaves
/// it `Exact`, and a declared narrowing is the typed refusal. Mutation: let `attention_tiling` fall back to the
/// register tiles for a narrowed spec; the declared row plans scalar tiles and goes red.
#[test]
fn a_one_wave_fragment_workgroup_is_not_planned_where_register_tiles_run_wider() {
    let declared = attention(OperandPrecision::Narrow(FragmentDtype::F16), 64);
    assert_eq!(
        refused(&declared, &wgpu()),
        Capability::NoMatrixUnitSchedule
    );
    let exact = attention(OperandPrecision::Exact, 64);
    assert!(selected(&exact, &wgpu()).is_exact());
    assert!(matches!(
        spec_of(&compiled(&exact, &wgpu())).schedule,
        AttentionSchedule::Tiled {
            micro: AttentionMicro::Scalar { .. },
            ..
        }
    ));
}

/// RADV has no bf16 fragment and a device without a matrix unit has none for any dtype: a narrowed attention is
/// refused there, the `narrow` policy leaves it `Exact`, and an exact attention keeps the register tiles on every
/// device.
#[test]
fn attention_keeps_register_tiles_without_a_matrix_unit_for_its_dtype_or_when_exact() {
    for (label, target, precision) in [
        (
            "radv bf16",
            wgpu(),
            OperandPrecision::Narrow(FragmentDtype::Bf16),
        ),
        (
            "no unit",
            rocm_without_units(),
            OperandPrecision::Narrow(FragmentDtype::F16),
        ),
    ] {
        assert_eq!(
            refused(&attention(precision, 128), &target),
            Capability::NoMatrixUnitSchedule,
            "{label}"
        );
        assert!(
            selected(&attention(OperandPrecision::Exact, 128), &target).is_exact(),
            "{label}"
        );
    }
    for (label, target) in [("exact rocm", rocm_wmma()), ("exact wgpu", wgpu())] {
        let spec = spec_of(&compiled(&attention(OperandPrecision::Exact, 128), &target));
        assert!(
            matches!(
                spec.schedule,
                AttentionSchedule::Tiled {
                    micro: AttentionMicro::Scalar { .. },
                    ..
                }
            ),
            "{label}: {:?}",
            spec.schedule
        );
    }
}

/// A head width that is not a whole number of fragment depths cannot run the score product on fragments: the
/// narrowed attention has no matrix-unit schedule, so the policy keeps it `Exact` and a declared narrowing is refused.
#[test]
fn a_head_width_off_the_fragment_depth_keeps_register_tiles() {
    assert_eq!(
        refused(
            &attention(OperandPrecision::Narrow(FragmentDtype::F16), 72),
            &rocm_wmma()
        ),
        Capability::NoMatrixUnitSchedule,
        "dk 72 is not a multiple of 16"
    );
    assert!(selected(&attention(OperandPrecision::Exact, 72), &rocm_wmma()).is_exact());
}

/// The tiled schedule of the bank's 16-head, 8-key/value-head, 128-wide prefill on `target`: `(rows, bc, lanes, q)`
/// of its fragment micro-tile, `None` where the device has none (the narrowed attention is then refused).
fn bank_fragment_tiling(target: &Target) -> Option<(usize, usize, usize, QOperand)> {
    let g = attention_of(OperandPrecision::Narrow(FragmentDtype::F16), 16, 128);
    if refused_or_planned(&g, target) == Some(Capability::NoMatrixUnitSchedule) {
        return None;
    }
    let spec = spec_of(&compiled(&g, target));
    match spec.schedule {
        AttentionSchedule::Tiled {
            br,
            bc,
            lanes,
            micro: AttentionMicro::Fragment { q, .. },
        } => Some((br * spec.n_rep, bc, lanes, q)),
        _ => None,
    }
}

/// gfx1151's matrix unit with a register file of `per_workgroup` registers summed over a workgroup's lanes.
fn rocm_wmma_with_file(file: Queried<RegisterFile>) -> Target {
    let Target::Gpu { backend, mut caps } = rocm_wmma() else {
        unreachable!("a GPU target")
    };
    caps.register_file = file;
    Target::Gpu { backend, caps }
}

/// A workgroup keeps only its share of the register file resident: with 32 768 registers a workgroup, a lane of a
/// 256-lane workgroup holds 128, half of them for held fragments, so the 128-row tiling (80 held registers) does
/// not fit and the plan keeps 64 rows (40). Mutation: make `RegisterFile::per_lane_of` return `per_lane` alone; the
/// plan reads 128 rows.
#[test]
fn a_workgroup_too_wide_for_its_share_of_the_register_file_is_not_planned() {
    let tiling = bank_fragment_tiling(&rocm_wmma_with_file(Queried::Known(RegisterFile {
        per_lane: 256,
        per_workgroup: 32_768,
    })))
    .expect("a fragment tiling");
    assert_eq!(
        (tiling.0, tiling.2),
        (64, 256),
        "{tiling:?}: rows and lanes"
    );
}

/// Where a held Q fits beside the accumulators of the narrowest workgroup it is held: a 64-wide head costs 32 Q
/// registers per fragment row, so the 64-wide prefill on gfx1151 plans 128 rows over 256 lanes with Q held (a held Q
/// measured 17.5 against 18.2 ms with Q staged at the same tiling of the 128-wide bank cell, POOT-1447).
/// Mutation: rank a staged Q ahead of a held one; the plan stages Q.
#[test]
fn a_fragment_attention_holds_q_where_it_fits_the_register_file() {
    let spec = spec_of(&compiled(
        &attention_of(OperandPrecision::Narrow(FragmentDtype::F16), 16, 64),
        &rocm_wmma(),
    ));
    let AttentionSchedule::Tiled {
        br,
        lanes,
        micro: AttentionMicro::Fragment { q, .. },
        ..
    } = spec.schedule
    else {
        panic!("a fragment tiling, got {:?}", spec.schedule);
    };
    assert_eq!(
        (br * spec.n_rep, lanes, q),
        (128, 256, QOperand::Held),
        "{:?}",
        spec.schedule
    );
}

/// A fragment tiling's register budget is the device's: where the runtime cannot tell its register file the
/// planner holds no fragments (the narrowed attention is refused, never run on register tiles). Mutation: assume a 256-register lane when the file is
/// `Unknown` in `attention_tiling_of`; the plan is a fragment tiling.
#[test]
fn an_unknown_register_file_plans_no_fragments() {
    assert_eq!(
        bank_fragment_tiling(&rocm_wmma_with_file(Queried::Unknown)),
        None
    );
}

/// POOT-1496: the fragment attention is chosen by structure, not by the matrix unit's `fma_rate`: its row groups
/// (`hkv * lq` at the smallest fragment tile of 16 rows, 4 query heads per key/value head) must fill the device's
/// compute units. `f16_range`'s attention prefill of 640 positions fills every NVIDIA part the pod lanes rent
/// (RTX 3090 82 SMs to RTX PRO 6000 Blackwell 188), where its former 160 positions filled none past 160 SMs and the
/// planner kept the attention `Exact` on an RTX 4090 (128). Mutation: build the shape with 160 positions; the
/// A100 row (108 SMs) reads `Exact`, and so would the larger parts.
#[test]
fn a_prefill_that_fills_the_device_narrows_its_attention_on_every_nvidia_part() {
    let (hq, hkv, d, l) = (16usize, 4usize, 64usize, 640usize);
    let b = Builder::for_tests();
    let q = b.constant("q", TensorType::f32(vec![1, hq, l, d])).unwrap();
    let kv = TensorType::new(vec![1, hkv, l, d], DType::F16);
    let k = b.constant("k", kv.clone()).unwrap();
    let v = b.constant("v", kv).unwrap();
    let mask = b
        .constant("mask", TensorType::f32(vec![1, 1, l, l]))
        .unwrap();
    let mut plan = b.append_plan(0).unwrap();
    let out = plan
        .equation(
            OpKind::Attention(AttentionAttrs::new(hq / hkv, 0.25, None)),
            [q, k, v, mask].map(|t| Atom::Value(t.id())).to_vec(),
        )
        .unwrap();
    plan.declare_result(out).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let out = b.commit_append(&mut prepared).unwrap();
    let g = b.finish(out).unwrap();
    for (name, cc, sms) in [
        ("A100", (8, 0), 108),
        ("RTX 3090", (8, 6), 82),
        ("RTX 4090", (8, 9), 128),
        ("H100", (9, 0), 132),
        ("RTX 5090", (12, 0), 170),
        ("RTX PRO 6000 Blackwell", (12, 0), 188),
    ] {
        let mut caps = DeviceCaps::ptx_default();
        caps.matrix_units = Queried::Known(MatrixUnits::nvidia(cc));
        caps.compute_units = Queried::Known(sms);
        let target = Target::Gpu {
            backend: Backend::Nvptx,
            caps,
        };
        assert_eq!(
            selected(&g, &target),
            OperandPrecision::Narrow(FragmentDtype::F16),
            "{name}"
        );
    }
}

/// Build a `SelectedAttention` graph (`hq` query heads over `hkv` key/value heads of width `d`, `lq` queries over
/// `lk` stored f16 keys, `k` blocks of `ratio` selected) declaring `precision`.
fn selected_attention_graph(
    precision: OperandPrecision,
    (hq, hkv, d): (usize, usize, usize),
    (lq, lk): (usize, usize),
    (ratio, k): (usize, usize),
) -> Graph {
    let b = Builder::for_tests();
    let q = b
        .constant("q", TensorType::f32(vec![1, hq, lq, d]))
        .unwrap();
    let kv = TensorType::new(vec![1, hkv, lk, d], DType::F16);
    let key = b.constant("k", kv.clone()).unwrap();
    let val = b.constant("v", kv).unwrap();
    let ids = b
        .constant("ids", TensorType::new(vec![1, 1, lq, k], DType::I32))
        .unwrap();
    let pos = b
        .constant("pos", TensorType::new(vec![1, lq], DType::I32))
        .unwrap();
    let mut plan = b.append_plan(0).unwrap();
    let out = plan
        .equation(
            OpKind::SelectedAttention(poot_graph_ir::SelectedAttentionAttrs {
                n_rep: hq / hkv,
                scale: 1.0 / (d as f32).sqrt(),
                softcap: None,
                ratio,
                k,
                key: poot_graph_ir::KeyLayout::Single,
                precision,
            }),
            [q, key, val, ids, pos]
                .map(|t| Atom::Value(t.id()))
                .to_vec(),
        )
        .expect("the selected attention types");
    plan.declare_result(out).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let out = b.commit_append(&mut prepared).unwrap();
    b.finish(out).unwrap()
}

fn selected_precision_of(g: &Graph, target: &Target) -> (OperandPrecision, AttentionSpec) {
    let options =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Narrow);
    let program = compile(g, target, &options).expect("the graph compiles");
    let (eqn, _) = program
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::SelectedAttention(_)))
        .expect("the selected attention equation is planned");
    let OpKind::SelectedAttention(attrs) = &eqn.op else {
        unreachable!()
    };
    let spec = match program.kernel_choice(eqn) {
        KernelChoice::Generated(KernelRequest::Attention(spec)) => spec.clone(),
        KernelChoice::Generated(KernelRequest::AttentionRows(rows)) => rows.spec.clone(),
        other => panic!("expected a generated selected attention, got {other:?}"),
    };
    (attrs.precision, spec)
}

/// POOT-1353, POOT-1774 & POOT-1788: Flash-Next (`n_rep = 12, d = 256`) and Qwen4 (`n_rep = 8, d = 256`)
/// block-selected prefill chunks narrow under `MatmulPrecision::Narrow`:
/// - On Strix Halo ROCm (`Declared(LaneMap::Rdna3)`), in-wave `SubgroupShuffleXor` `RED_ARRAY` pre-reduction
///   unlocks 4-wave (`128`-lane) `bc = 64` `(64, 16)` fragment tiling within `<= 24,064` B of LDS (`<= 32 KiB`,
///   2+ WG/CU and 5 WG/WGP, `br == 1` for `n_rep = 12`, `br == 2` for `n_rep = 8`);
/// - On Raw Vulkan (`Opaque`), scratch aliases onto `KV_ARRAY` (`0` B dedicated scratch) keeping 2-wave
///   (`64`-lane) unchunked `(256, 32)` within `<= 32,768` B (`2` WG/CU);
/// - On every rented NVIDIA GPU, `DoubleAsync` stays within `48 KiB` static `.shared`.
///
/// Also checks small-`lq` fallback to `br == 1` and a graph traced through `ops::selected_attention`.
#[test]
fn a_selected_prefill_narrows_to_fragment_tiling_on_rocm_vulkan_and_every_nvidia_part() {
    let flash_next = selected_attention_graph(
        OperandPrecision::Exact,
        (24, 2, 256),
        (1024, 32_768),
        (4, 512),
    );

    // ROCm gfx1151: Declared(LaneMap::Rdna3), 4-wave (128-lane) bc=64 (64, 16) within <= 24 KiB (5 WG/WGP).
    let (prec, rocm_spec) = selected_precision_of(&flash_next, &rocm_wmma());
    assert_eq!(prec, OperandPrecision::Narrow(FragmentDtype::F16));
    assert!(
        matches!(
            rocm_spec.schedule,
            AttentionSchedule::Tiled {
                br: 1,
                bc: 64,
                lanes: 128,
                micro: AttentionMicro::Fragment {
                    dtype: FragmentDtype::F16,
                    layout: FragmentLayout::Declared(LaneMap::Rdna3),
                    q: QOperand::Staged,
                    k_chunk: 64,
                    v_chunk: 16,
                    ..
                },
            }
        ),
        "ROCm schedule: {:?}",
        rocm_spec.schedule
    );
    assert!(rocm_spec.tiled_lds_bytes().unwrap().unwrap() <= 32_768);

    // Raw Vulkan over RADV: Opaque scratch aliases onto KV_ARRAY (0 B dedicated scratch) -> unchunked
    // (256, 32) <= 32 KiB (2 WG/CU).
    let (prec, vk_spec) = selected_precision_of(&flash_next, &vulkan());
    assert_eq!(prec, OperandPrecision::Narrow(FragmentDtype::F16));
    assert!(
        matches!(
            vk_spec.schedule,
            AttentionSchedule::Tiled {
                br: 1,
                bc: 32,
                lanes: 64,
                micro: AttentionMicro::Fragment {
                    dtype: FragmentDtype::F16,
                    layout: FragmentLayout::Opaque,
                    q: QOperand::Staged,
                    k_chunk: 256,
                    v_chunk: 32,
                    ..
                },
            }
        ),
        "Vulkan schedule: {:?}",
        vk_spec.schedule
    );
    assert!(vk_spec.tiled_lds_bytes().unwrap().unwrap() <= 32_768);
    let vk_program = compile(
        &flash_next,
        &vulkan(),
        &CompileOptions::new(CompileLimits::STANDARD)
            .with_matmul_precision(MatmulPrecision::Narrow),
    )
    .expect("flash_next compiles on Vulkan");
    let (_, vk_plan) = vk_program
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::SelectedAttention(_)))
        .expect("selected attention planned");
    let vk_body = vk_plan.dispatches()[0].body();
    assert_eq!(
        vk_body.workgroup_locals.len(),
        9,
        "Opaque br=1 aliases scratch into KV_ARRAY: [KV(u32), P, RED, M, L, NEW_M, ALPHA, Q(u32), cand(i32)]"
    );
    assert_eq!(
        vk_body.workgroup_locals[0].elem_ty,
        poot_kernel_ir::Ty::U32,
        "KV_ARRAY is packed u32 so Opaque scratch aliases it"
    );

    // Every NVIDIA architecture (48 KiB = 49_152 B static shared memory): Declared(NvptxM16N8K16) unlocks
    // unchunked DoubleAsync (256, 32) at 64 lanes within 48 KiB static .shared (<= 49_152 B).
    for (name, cc, sms) in [
        ("A100", (8, 0), 108),
        ("RTX 3090", (8, 6), 82),
        ("RTX 4090", (8, 9), 128),
        ("H100", (9, 0), 132),
        ("RTX 5090", (12, 0), 170),
        ("RTX PRO 6000 Blackwell", (12, 0), 188),
    ] {
        let mut caps = DeviceCaps::ptx_default();
        caps.matrix_units = Queried::Known(MatrixUnits::nvidia(cc));
        caps.compute_units = Queried::Known(sms);
        let target = Target::Gpu {
            backend: Backend::Nvptx,
            caps,
        };
        let (prec, ptx_spec) = selected_precision_of(&flash_next, &target);
        assert_eq!(prec, OperandPrecision::Narrow(FragmentDtype::F16), "{name}");
        assert!(
            matches!(
                ptx_spec.schedule,
                AttentionSchedule::Tiled {
                    br: 1,
                    bc: 32,
                    lanes: 64,
                    micro: AttentionMicro::Fragment {
                        dtype: FragmentDtype::F16,
                        layout: FragmentLayout::Declared(LaneMap::NvptxM16N8K16),
                        q: QOperand::Staged,
                        k_chunk: 256,
                        v_chunk: 32,
                        pipeline: poot_kernelgen::StagePipeline::DoubleAsync,
                        ..
                    },
                }
            ),
            "{name} schedule: {:?}",
            ptx_spec.schedule
        );
        assert!(
            ptx_spec.tiled_lds_bytes().unwrap().unwrap() <= 49_152,
            "{name} static .shared bytes"
        );
    }

    // POOT-1774 / POOT-1788: Qwen4 QSA dimensions (n_rep = 8, dk = dv = 256, lq = 1024, lk = 8196, ratio = 4,
    // k = 512, kv = F16) select br = 2, bc = 64, lanes = 128, (64, 16) at 24,064 B LDS on Strix Halo ROCm
    // (Declared(Rdna3)) and keep br = 2, bc = 32, lanes = 64, unchunked (256, 32) at 32,768 B LDS on Vulkan
    // (Opaque, 0 B dedicated scratch).
    let qwen4_qsa = selected_attention_graph(
        OperandPrecision::Exact,
        (16, 2, 256),
        (1024, 8196),
        (4, 512),
    );
    for (
        label,
        target,
        expected_bc,
        expected_lanes,
        expected_chunks,
        expected_layout,
        expected_locals,
    ) in [
        (
            "ROCm Qwen4 QSA",
            rocm_wmma(),
            64usize,
            128usize,
            (64usize, 16usize),
            FragmentLayout::Declared(LaneMap::Rdna3),
            10usize,
        ),
        (
            "Vulkan Qwen4 QSA",
            vulkan(),
            32usize,
            64usize,
            (256usize, 32usize),
            FragmentLayout::Opaque,
            10usize,
        ),
    ] {
        let (prec, spec) = selected_precision_of(&qwen4_qsa, &target);
        assert_eq!(
            prec,
            OperandPrecision::Narrow(FragmentDtype::F16),
            "{label}"
        );
        assert!(
            matches!(
                spec.schedule,
                AttentionSchedule::Tiled {
                    br: 2,
                    bc,
                    lanes,
                    micro: AttentionMicro::Fragment {
                        dtype: FragmentDtype::F16,
                        layout,
                        q: QOperand::Staged,
                        k_chunk,
                        v_chunk,
                        ..
                    },
                } if bc == expected_bc
                    && lanes == expected_lanes
                    && (k_chunk, v_chunk) == expected_chunks
                    && layout == expected_layout
            ),
            "{label} schedule: {:?}",
            spec.schedule
        );
        let lds = spec.tiled_lds_bytes().unwrap().unwrap();
        assert!(
            lds <= 32_768,
            "{label}: expected lds <= 32768 (2 WG/CU), got {lds}"
        );
        let prog = compile(
            &qwen4_qsa,
            &target,
            &CompileOptions::new(CompileLimits::STANDARD)
                .with_matmul_precision(MatmulPrecision::Narrow),
        )
        .expect("qwen4_qsa compiles");
        let (_, plan) = prog
            .planned()
            .find(|(eqn, _)| matches!(eqn.op, OpKind::SelectedAttention(_)))
            .expect("selected attention planned");
        let body = plan.dispatches()[0].body();
        assert_eq!(
            body.workgroup_locals.len(),
            expected_locals,
            "{label}: expected {expected_locals} locals (0 dedicated scratch): {:?}",
            body.workgroup_locals
        );
    }

    // Small-lq fallback: when br = 2 would drop row_groups below compute_units (20 < 40), br = 1 is kept.
    let small_qwen4 =
        selected_attention_graph(OperandPrecision::Exact, (8, 1, 256), (40, 256), (4, 32));
    let (_, small_spec) = selected_precision_of(&small_qwen4, &rocm_wmma());
    assert!(
        matches!(small_spec.schedule, AttentionSchedule::Tiled { br: 1, .. }),
        "small lq falls back to br=1 to fill all CUs: {:?}",
        small_spec.schedule
    );

    // Traced composition via `ops::selected_attention`: `form_selection` forms `OpKind::SelectedAttention` and
    // `select_operand_precision` narrows it on the matrix unit.
    let b = Builder::for_tests();
    let q = b
        .constant("q", TensorType::f32(vec![1, 24, 128, 64]))
        .unwrap();
    let k_in = b
        .constant("k", TensorType::new(vec![1, 2, 256, 64], DType::F16))
        .unwrap();
    let v_in = b
        .constant("v", TensorType::new(vec![1, 2, 256, 64], DType::F16))
        .unwrap();
    let ids = b
        .slot_named_ranged(
            poot_graph_ir::Slot::Token,
            "ids",
            TensorType::new(vec![1, 1, 128, 16], DType::I32),
            poot_graph_ir::IndexRange::new(-1, 64).unwrap(),
        )
        .unwrap();
    let pos = b
        .slot_ranged(
            poot_graph_ir::Slot::Pos,
            TensorType::new(vec![1, 128], DType::I32),
            poot_graph_ir::IndexRange::below(256).unwrap(),
        )
        .unwrap();
    let out = poot_graph_ir::ops::selected_attention(
        &b,
        poot_graph_ir::ops::BlockSelectedAttention {
            q,
            k: k_in,
            v: v_in,
            ids,
            pos,
            n_rep: 12,
            scale: 0.125,
            softcap: None,
            ratio: 4,
            precision: OperandPrecision::Exact,
        },
    )
    .unwrap();
    let traced = b.finish(poot_graph_ir::Outputs::new(out)).unwrap();
    let (prec, traced_spec) = selected_precision_of(&traced, &rocm_wmma());
    assert_eq!(prec, OperandPrecision::Narrow(FragmentDtype::F16));
    assert!(fragment_of(&traced_spec).is_some());
}

/// POOT-1353: decode (`lq == 1`), single-wave `wgpu` (`config.waves == 1`), a device without matrix units, and a
/// head width off the fragment depth keep `SelectedAttention` `Exact` under `MatmulPrecision::Narrow` (running
/// `SplitKv` or `Streaming`) and refuse a declared `Narrow` precision with `Capability::NoMatrixUnitSchedule` -
/// never falling back silently to a slow path.
#[test]
fn a_selected_attention_stays_exact_on_decode_one_wave_wgpu_or_without_a_matrix_unit() {
    // 1. Decode (`lq == 1`) keeps SplitKv under Narrow, refuses declared Narrow.
    let decode_exact =
        selected_attention_graph(OperandPrecision::Exact, (24, 2, 256), (1, 32_768), (4, 512));
    let (prec, decode_spec) = selected_precision_of(&decode_exact, &rocm_wmma());
    assert!(prec.is_exact());
    assert!(
        matches!(decode_spec.schedule, AttentionSchedule::SplitKv { .. }),
        "decode keeps SplitKv: {:?}",
        decode_spec.schedule
    );
    let decode_narrow = selected_attention_graph(
        OperandPrecision::Narrow(FragmentDtype::F16),
        (24, 2, 256),
        (1, 32_768),
        (4, 512),
    );
    assert_eq!(
        refused(&decode_narrow, &rocm_wmma()),
        Capability::NoMatrixUnitSchedule
    );

    // 2. Single-wave wgpu (both d=64 and d=256), no matrix units, and unaligned head width (d = 72).
    for (label, target, d) in [
        ("one-wave wgpu d64", wgpu(), 64usize),
        ("one-wave wgpu d256", wgpu(), 256),
        ("no matrix unit", rocm_without_units(), 256),
        ("unaligned dk/dv 72", rocm_wmma(), 72),
    ] {
        let exact =
            selected_attention_graph(OperandPrecision::Exact, (24, 2, d), (1024, 4096), (4, 64));
        let (prec, spec) = selected_precision_of(&exact, &target);
        assert!(prec.is_exact(), "{label}");
        assert!(
            matches!(spec.schedule, AttentionSchedule::Streaming { .. }),
            "{label}: {:?}",
            spec.schedule
        );
        let declared = selected_attention_graph(
            OperandPrecision::Narrow(FragmentDtype::F16),
            (24, 2, d),
            (1024, 4096),
            (4, 64),
        );
        assert_eq!(
            refused(&declared, &target),
            Capability::NoMatrixUnitSchedule,
            "{label}"
        );
    }
}
