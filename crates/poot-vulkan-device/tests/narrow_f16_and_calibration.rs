//! POOT-1775 / POOT-1778 live raw-Vulkan verification:
//! - SC-001: on live Strix Halo raw Vulkan (`POOT_VULKAN_VALIDATION=1`), compiled
//!   `MatmulPrecision::Narrow` prefill graphs store eligible `F16`-consumed activations as
//!   `DType::F16`, read them via `activation_stored: Some(FragmentDtype::F16)`, pass `spirv-val`
//!   with zero validation warnings/errors, and match `poot_eval` within `Tier2Class::NarrowStorage`
//!   across dense `Nk`, packed `Blocks`, and grouped `Indexed` (`Q6_K`) contractions, while native
//!   `BF16` lowering remains refused with `Capability::DtypeLowering`.

use std::sync::Arc;

use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::{Device, Engine, Executor, NoSync, StepInputs};
use poot_executor_parity::{StepFixture, assert_within_class};
use poot_graph_ir::analysis::Tier2Class;
use poot_graph_ir::ops::{rmsnorm, silu};
use poot_graph_ir::test_support::const_weights::ConstWeights;
use poot_graph_ir::{
    Atom, Builder, ContractionRows, ElementwiseBinOp, FragmentDtype, Graph, IndexRange,
    MatmulPrecision, OpKind, OperandPrecision, Slot, TensorType, Traced, packed_source_constants,
    packed_stack_source_type,
};
use poot_graph_plan::staged::StagedProgram;
use poot_graph_plan::test_support::compile_single;
use poot_graph_plan::{
    Capability, CompileError, CompileLimits, CompileOptions, KernelChoice, PlanError, Program,
    Target, compile,
};
use poot_kernelgen::{ContractionSpec, KernelRequest, PackedRows, Schedule};
use poot_quant::test_support::packed::prescribed_scale_payload;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore, WeightStoreBuilder};
use poot_quant::{PackedWeight, StoredBytes, WeightFormat};
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_target::TwoByteFloats;
use poot_tensor::{DType, HostTensor};
use poot_vulkan_device::VulkanDevice;

fn f32_values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state >> 40) % 512) as f32 / 256.0 - 1.0) * scale
        })
        .collect()
}

fn dense_f32_weight(shape: Vec<usize>, values: Vec<f32>) -> WeightEntry {
    let bytes: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
    WeightEntry::Dense(DenseWeight::try_new(DType::F32, shape, StoredBytes::from(bytes)).unwrap())
}

fn dense_bf16_weight(shape: Vec<usize>, seed: u64, scale: f32) -> WeightEntry {
    let count: usize = shape.iter().product();
    let bytes: Vec<u8> = f32_values(count, seed, scale)
        .into_iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    WeightEntry::Dense(DenseWeight::try_new(DType::BF16, shape, StoredBytes::from(bytes)).unwrap())
}

fn narrow_stored_values(program: &Program) -> Vec<(String, DType)> {
    program
        .graph()
        .eqns()
        .iter()
        .filter_map(|eqn| {
            let dtype = program.graph().aval(eqn.out).dtype;
            matches!(dtype, DType::BF16 | DType::F16).then(|| {
                let kind = eqn
                    .op
                    .name()
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_string();
                (kind, dtype)
            })
        })
        .collect()
}

fn insert_packed_linear(
    store: &mut WeightStoreBuilder,
    prefix: &str,
    format: WeightFormat,
    shape: [usize; 2],
    seed: u64,
) -> PackedWeight {
    let payload = Arc::new(prescribed_scale_payload(format, shape, seed));
    let desc = payload.weight();
    store
        .insert(prefix.to_string(), WeightEntry::Packed(payload))
        .unwrap();
    desc
}

fn insert_packed_stack(
    store: &mut WeightStoreBuilder,
    prefix: &str,
    format: WeightFormat,
    experts: usize,
    shape: [usize; 2],
    seed: u64,
) -> PackedWeight {
    let mut desc = None;
    for e in 0..experts {
        let payload = Arc::new(prescribed_scale_payload(
            format,
            shape,
            seed + 17 * e as u64,
        ));
        desc = Some(payload.weight());
        store
            .insert(format!("{prefix}.{e}"), WeightEntry::Packed(payload))
            .unwrap();
    }
    desc.expect("at least one expert")
}

fn emit_packed_linear(b: &Builder, x: Traced, prefix: &str, desc: PackedWeight) -> Traced {
    poot_graph_ir::test_support::packed_graphs::packed_linear(b, x, prefix, desc, None, None)
        .unwrap()
}

fn emit_indexed_linear(
    b: &Builder,
    x: Traced,
    ids: Traced,
    prefix: &str,
    desc: PackedWeight,
    experts: usize,
) -> Traced {
    let mut operands = vec![Atom::Value(x.id()), Atom::Value(ids.id())];
    for ((name, _), role) in packed_source_constants(prefix, desc)
        .into_iter()
        .zip(desc.sources())
    {
        let carrier = b
            .constant(name.as_str(), packed_stack_source_type(desc, experts, role))
            .unwrap();
        operands.push(Atom::Value(carrier.id()));
    }
    let mut plan = b.append_plan(0).unwrap();
    let out = plan
        .equation(
            OpKind::PackedContraction {
                descriptor: desc,
                rows: ContractionRows::per_row(experts),
                precision: OperandPrecision::Exact,
            },
            operands,
        )
        .unwrap();
    plan.declare_result(out).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    b.commit_append(&mut prepared).unwrap()
}

fn slot_key_of(graph: &Graph, dtype: DType) -> poot_graph_ir::SlotKey {
    graph
        .inputs()
        .iter()
        .find_map(|&id| {
            (graph.aval(id).dtype == dtype)
                .then(|| graph.meta(id).slot_key().cloned())
                .flatten()
        })
        .expect("slot key for dtype")
}

fn run_single_step_and_check_oracle(
    engine: &mut Engine<VulkanDevice>,
    target: Target,
    graph: &Graph,
    store: WeightStore,
    opts: &CompileOptions,
    step_tensors: Vec<(poot_graph_ir::SlotKey, HostTensor)>,
    label: &str,
) -> StagedProgram {
    let mut weights = ConstWeights::new(&store);
    let bound_graph = weights.graph(graph);
    let weight_map = Arc::new(weights.map());
    let staged = compile_single(&bound_graph, target, opts).expect("compile_single");
    {
        let program = staged.stages().next().expect("one stage").2;
        assert_eq!(
            program.numerics_class(),
            Tier2Class::NarrowStorage,
            "{label}: narrowed program must publish Tier2Class::NarrowStorage"
        );

        let exe = engine
            .load_weights(Arc::new(store.clone()), weight_map, None)
            .expect("load weights");
        let entry = engine.add_entry(exe, &staged).expect("add entry");

        let mut inputs = StepInputs::new();
        for (key, tensor) in &step_tensors {
            inputs.push(key.clone(), tensor.shape(), tensor.view());
        }

        let mut got_out = engine
            .step(exe, entry, &inputs, &mut NoSync)
            .expect("vulkan step");
        let got_host = got_out.to_host().expect("to_host");
        let got = got_host.as_f32().expect("f32 output");

        let oracle_fixtures: Vec<StepFixture> = step_tensors
            .into_iter()
            .map(|(key, tensor)| StepFixture { key, tensor })
            .collect();
        let oracle_program = compile(graph, &target, opts).expect("compile for oracle");
        let mut declared_oracle = oracle_for(oracle_program.graph(), &store);
        let declared_host = declared_oracle(&oracle_fixtures);
        let declared = declared_host.as_f32().expect("f32 declared oracle output");
        assert_within_class(
            program.numerics_class(),
            &format!("{label} (vs declared narrowed graph)"),
            got,
            declared,
        );
        engine.unload(exe).expect("unload");
    }
    staged
}

/// SC-001 (POOT-1775 / POOT-1778): on live Strix Halo raw Vulkan (`POOT_VULKAN_VALIDATION=1`),
/// `VulkanDevice::device_caps().two_byte_floats` reports `F16_ONLY`, `store_narrowed_activations`
/// narrows eligible `F16`-consumed activations to `DType::F16` and reads them with
/// `activation_stored: Some(FragmentDtype::F16)` across dense `Nk`, packed `Blocks` (`Q8_0`), and
/// grouped `Indexed` (`Q6_K`), runs cleanly under Vulkan validation with zero errors/warnings, and
/// matches `poot_eval` within `Tier2Class::NarrowStorage`. Native `BF16` casts and stores remain
/// refused with `Capability::DtypeLowering`.
#[test]
fn vulkan_narrow_f16_activation_storage_runs_and_matches_oracle_while_bf16_is_refused() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let target = device.target();
    let Target::Gpu { caps, .. } = target else {
        panic!("expected GPU target");
    };
    if !caps.two_byte_floats.f16 {
        return;
    }
    assert_eq!(
        caps.two_byte_floats,
        TwoByteFloats::F16_ONLY,
        "raw Vulkan must report F16_ONLY when storageBuffer16 + shaderFloat16 are enabled"
    );

    let mut engine = Engine::new(device);
    let opts =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Narrow);

    // 1. Dense Nk transformer block (FusedRow rmsnorm + gated ContractionEpilogue + DenseContraction).
    {
        let (m, k, f) = (160usize, 64usize, 96usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
            .unwrap();
        let norm = b.constant("norm", TensorType::f32(vec![k])).unwrap();
        let wq = b
            .constant("wq", TensorType::new(vec![k, k], DType::BF16))
            .unwrap();
        let wg = b
            .constant("wg", TensorType::new(vec![f, k], DType::BF16))
            .unwrap();
        let wu = b
            .constant("wu", TensorType::new(vec![f, k], DType::BF16))
            .unwrap();
        let wd = b
            .constant("wd", TensorType::new(vec![k, f], DType::BF16))
            .unwrap();

        let h = rmsnorm(&b, x, norm, 1e-6).unwrap();
        let q = b.matmul(h, b.transpose(wq, vec![1, 0]).unwrap()).unwrap();
        let gate = silu(
            &b,
            b.matmul(h, b.transpose(wg, vec![1, 0]).unwrap()).unwrap(),
        )
        .unwrap();
        let up = b.matmul(h, b.transpose(wu, vec![1, 0]).unwrap()).unwrap();
        let act = b.binary(ElementwiseBinOp::Mul, gate, up).unwrap();
        let down = b.matmul(act, b.transpose(wd, vec![1, 0]).unwrap()).unwrap();
        let out = b
            .binary(
                ElementwiseBinOp::Add,
                b.binary(ElementwiseBinOp::Add, x, q).unwrap(),
                down,
            )
            .unwrap();
        let graph = b.finish(out).unwrap();

        let mut sb = WeightStore::builder();
        sb.insert("norm", dense_f32_weight(vec![k], f32_values(k, 11, 0.5)))
            .unwrap();
        for (name, rows, cols, seed) in [
            ("wq", k, k, 12),
            ("wg", f, k, 13),
            ("wu", f, k, 14),
            ("wd", k, f, 15),
        ] {
            sb.insert(name, dense_bf16_weight(vec![rows, cols], seed, 0.2))
                .unwrap();
        }
        let store = sb.build();
        let kx = slot_key_of(&graph, DType::F32);
        let x_tensor = HostTensor::f32(vec![m, k], f32_values(m * k, 10, 0.5));
        let staged = run_single_step_and_check_oracle(
            &mut engine,
            target,
            &graph,
            store,
            &opts,
            vec![(kx, x_tensor)],
            "vulkan_narrow_f16_dense_nk",
        );
        let program = staged.stages().next().expect("one stage").2;
        assert_eq!(
            narrow_stored_values(program),
            vec![
                ("fused_row".to_string(), DType::F16),
                ("contraction_epilogue".to_string(), DType::F16),
            ],
            "dense Nk: norm and gated epilogue must store F16 on raw Vulkan"
        );
        let dense_stored: Vec<_> = program
            .planned()
            .filter_map(|(eqn, _)| match program.kernel_choice(eqn) {
                KernelChoice::Generated(KernelRequest::Contraction(
                    ContractionSpec::DenseTiled(spec),
                )) => Some((
                    spec.activation_stored,
                    matches!(spec.schedule, Schedule::FragmentTiled { .. }),
                )),
                _ => None,
            })
            .collect();
        assert_eq!(dense_stored.len(), 4);
        for (stored, is_frag) in dense_stored {
            assert_eq!(stored, Some(FragmentDtype::F16));
            assert!(is_frag);
        }
    }

    // 2. Packed Blocks (`Q8_0`) block (FusedRow rmsnorm + gated ContractionEpilogue + PackedContraction).
    {
        let (m, k, f) = (160usize, 256usize, 256usize);
        let mut sb = WeightStore::builder();
        sb.insert("norm", dense_f32_weight(vec![k], f32_values(k, 21, 0.0002)))
            .unwrap();
        let dq = insert_packed_linear(&mut sb, "wq", WeightFormat::Q8_0, [k, k], 22);
        let dg = insert_packed_linear(&mut sb, "wg", WeightFormat::Q8_0, [f, k], 23);
        let du = insert_packed_linear(&mut sb, "wu", WeightFormat::Q8_0, [f, k], 24);
        let dd = insert_packed_linear(&mut sb, "wd", WeightFormat::Q8_0, [k, f], 25);
        let store = sb.build();

        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
            .unwrap();
        let norm = b.constant("norm", TensorType::f32(vec![k])).unwrap();
        let h = rmsnorm(&b, x, norm, 1e-6).unwrap();
        let q = emit_packed_linear(&b, h, "wq", dq);
        let graph_q = b.finish(q).unwrap();
        let kx_q = slot_key_of(&graph_q, DType::F32);
        let x_tensor_q = HostTensor::f32(vec![m, k], f32_values(m * k, 20, 0.5));
        let _ = run_single_step_and_check_oracle(
            &mut engine,
            target,
            &graph_q,
            store.clone(),
            &opts,
            vec![(kx_q, x_tensor_q)],
            "vulkan_narrow_f16_packed_blocks_q8_0_single",
        );

        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
            .unwrap();
        let norm = b.constant("norm", TensorType::f32(vec![k])).unwrap();
        let h = rmsnorm(&b, x, norm, 1e-6).unwrap();
        let q = emit_packed_linear(&b, h, "wq", dq);
        let gate = silu(&b, emit_packed_linear(&b, h, "wg", dg)).unwrap();
        let up = emit_packed_linear(&b, h, "wu", du);
        let act = b.binary(ElementwiseBinOp::Mul, gate, up).unwrap();
        let down = emit_packed_linear(&b, act, "wd", dd);
        let out = b
            .binary(
                ElementwiseBinOp::Add,
                b.binary(ElementwiseBinOp::Add, x, q).unwrap(),
                down,
            )
            .unwrap();
        let graph = b.finish(out).unwrap();
        let kx = slot_key_of(&graph, DType::F32);
        let x_tensor = HostTensor::f32(vec![m, k], f32_values(m * k, 20, 0.5));
        let staged = run_single_step_and_check_oracle(
            &mut engine,
            target,
            &graph,
            store,
            &opts,
            vec![(kx, x_tensor)],
            "vulkan_narrow_f16_packed_blocks_q8_0",
        );
        let program = staged.stages().next().expect("one stage").2;
        assert_eq!(
            narrow_stored_values(program),
            vec![
                ("fused_row".to_string(), DType::F16),
                ("contraction_epilogue".to_string(), DType::F16),
            ],
            "packed Blocks: norm and gated epilogue must store F16 on raw Vulkan"
        );
        let packed_plans: Vec<_> = program
            .planned()
            .filter_map(|(eqn, _)| match program.kernel_choice(eqn) {
                KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(
                    spec,
                ))) => Some((
                    spec.rows,
                    spec.activation_stored,
                    matches!(spec.schedule, Schedule::FragmentTiled { .. }),
                )),
                _ => None,
            })
            .collect();
        assert_eq!(packed_plans.len(), 4);
        for (rows, stored, is_frag) in packed_plans {
            assert_eq!(rows, PackedRows::Blocks);
            assert_eq!(stored, Some(FragmentDtype::F16));
            assert!(is_frag);
        }
    }

    // 3. Grouped Indexed (`Q6_K`) MoE MLP (FusedRow rmsnorm + gated ContractionEpilogue + Indexed Q6_K).
    {
        let (experts, m, k, f) = (4usize, 160usize, 256usize, 256usize);
        let mut sb = WeightStore::builder();
        sb.insert(
            "norm",
            dense_f32_weight(vec![k], f32_values(k, 31, 0.00004)),
        )
        .unwrap();
        let dg = insert_packed_stack(&mut sb, "moe.gate", WeightFormat::Q6_K, experts, [f, k], 32);
        let du = insert_packed_stack(&mut sb, "moe.up", WeightFormat::Q6_K, experts, [f, k], 33);
        let dd = insert_packed_stack(&mut sb, "moe.down", WeightFormat::Q6_K, experts, [k, f], 34);
        let store = sb.build();

        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
            .unwrap();
        let ids = b
            .slot_named_ranged(
                Slot::Activation,
                "ids",
                TensorType::new(vec![m], DType::I32),
                IndexRange::below(experts).unwrap(),
            )
            .unwrap();
        let norm = b.constant("norm", TensorType::f32(vec![k])).unwrap();
        let h = rmsnorm(&b, x, norm, 1e-6).unwrap();
        let gate = silu(&b, emit_indexed_linear(&b, h, ids, "moe.gate", dg, experts)).unwrap();
        let up = emit_indexed_linear(&b, h, ids, "moe.up", du, experts);
        let act = b.binary(ElementwiseBinOp::Mul, gate, up).unwrap();
        let out = emit_indexed_linear(&b, act, ids, "moe.down", dd, experts);
        let graph = b.finish(out).unwrap();
        let kx = slot_key_of(&graph, DType::F32);
        let ki = slot_key_of(&graph, DType::I32);
        let x_tensor = HostTensor::f32(vec![m, k], f32_values(m * k, 30, 0.5));
        let ids_vec: Vec<i32> = (0..m).map(|i| ((i * 5 + 1) % experts) as i32).collect();
        let ids_tensor = HostTensor::i32(vec![m], ids_vec);
        let staged = run_single_step_and_check_oracle(
            &mut engine,
            target,
            &graph,
            store,
            &opts,
            vec![(kx, x_tensor), (ki, ids_tensor)],
            "vulkan_narrow_f16_grouped_indexed_q6_k",
        );
        let program = staged.stages().next().expect("one stage").2;
        assert_eq!(
            narrow_stored_values(program),
            vec![
                ("fused_row".to_string(), DType::F16),
                ("sibling_contraction".to_string(), DType::F16),
            ],
            "grouped Indexed Q6_K: norm and combined gate+up sibling contraction must store F16 on raw Vulkan"
        );
        let indexed_plans: Vec<_> = program
            .planned()
            .filter_map(|(eqn, _)| match program.kernel_choice(eqn) {
                KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(
                    spec,
                ))) => Some((
                    spec.rows,
                    spec.activation_stored,
                    matches!(spec.schedule, Schedule::FragmentTiled { .. }),
                )),
                KernelChoice::Generated(KernelRequest::Contraction(
                    ContractionSpec::SiblingTiled(poot_kernelgen::SiblingTiledSpec {
                        weights: poot_kernelgen::SiblingTiledWeights::PackedIndexed { .. },
                        activation_stored,
                        schedule,
                        ..
                    }),
                )) => Some((
                    PackedRows::Indexed,
                    *activation_stored,
                    matches!(schedule, Schedule::FragmentTiled { .. }),
                )),
                _ => None,
            })
            .collect();
        assert_eq!(indexed_plans.len(), 2);
        for (rows, stored, is_frag) in indexed_plans {
            assert_eq!(rows, PackedRows::Indexed);
            assert_eq!(stored, Some(FragmentDtype::F16));
            assert!(is_frag);
        }
    }

    // 4. Native BF16 lowering remains refused on live Vulkan with Capability::DtypeLowering.
    {
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![64]))
            .unwrap();
        let y = b.cast(x, DType::BF16).unwrap();
        let graph = b.finish(y).unwrap();
        match compile(&graph, &target, &opts) {
            Err(CompileError::Plan(err)) => match *err {
                PlanError::Refused(refusal) => {
                    assert_eq!(
                        refusal.missing,
                        Capability::DtypeLowering,
                        "native F32->BF16 cast must be refused with DtypeLowering on Vulkan"
                    );
                }
                other => {
                    panic!("expected DtypeLowering refusal for BF16 cast on Vulkan, got {other:?}")
                }
            },
            other => {
                panic!("expected DtypeLowering refusal for BF16 cast on Vulkan, got {other:?}")
            }
        }
    }
}
