//! POOT-1448: a value whose every reader narrows it is stored narrow, rounded once by the region that computes it
//! (`store_narrowed_activations`, POOT-1448).
//!
//! Every row drives the production `compile` on a transformer block (a norm, three projections of it, a gated MLP
//! and the residual adds) and reads the program it returns. The bf16 rows run on a gfx11 device whose unit offers
//! bf16 alone: where the unit also has f16 a contraction takes f16 (POOT-1458), whose activations are stored f16
//! by the regions that compute them (the f16 rows).

use std::collections::HashMap;

use crate::{CompileLimits, CompileOptions, Program, Target, compile};
use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::ElementwiseBinOp;
use poot_graph_ir::ops::rmsnorm;
use poot_graph_ir::ops::silu;
use poot_graph_ir::{Builder, FragmentDtype, Graph, MatmulPrecision, OpKind, TensorType, ValueId};
use poot_target::{
    AmdArch, Backend, DeviceCaps, FragmentConfig, FragmentLayout, LaneMap, MatrixUnits, Queried,
    SubgroupSupport,
};
use poot_tensor::{DType, HostTensor};

const M: usize = 160;
const K: usize = 64;
const F: usize = 96;

/// ROCm caps with the RDNA3 WMMA lowering, as the ROCm runtime reports them on gfx11: native two-byte elements.
fn rocm_wmma() -> Target {
    let mut caps = DeviceCaps::rocm_default();
    caps.matrix_units = Queried::Known(MatrixUnits::amd("gfx1151", 32));
    caps.subgroup = Queried::Known(SubgroupSupport::Present {
        min_size: 32,
        max_size: 32,
    });
    Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps,
    }
}

/// The same device whose matrix unit offers bf16 fragments alone, so the narrow policy multiplies in bf16.
fn rocm_bf16() -> Target {
    let Target::Gpu { backend, mut caps } = rocm_wmma() else {
        unreachable!("a GPU target")
    };
    caps.matrix_units = Queried::Known(MatrixUnits::of([FragmentConfig::m16n16k16(
        FragmentDtype::Bf16,
        FragmentLayout::Declared(LaneMap::Rdna3),
        32,
        FragmentConfig::ANY_WAVES,
        Queried::Known(poot_target::calibration::GFX11_MATRIX_FMA_RATE),
    )]));
    Target::Gpu { backend, caps }
}

/// `target` with no native two-byte element (a SPIR-V device's buffers hold BF16 and F16 only as packed words): the
/// planner has nowhere to store a narrowed value.
fn without_two_byte_elements(target: Target) -> Target {
    let Target::Gpu { backend, mut caps } = target else {
        unreachable!("a GPU target")
    };
    caps.two_byte_floats = poot_target::TwoByteFloats::NONE;
    Target::Gpu { backend, caps }
}

/// The block, and its constants by id (every input is a constant, so the oracle evaluates it as compiled):
/// `h = rmsnorm(x)`, `out = x + h Wq^T + (silu(h Wg^T) * h Wu^T) Wd^T`, BF16 checkpoint-order weights.
/// `extra_reader` also adds `h` itself to the output, an f32 reader of the normed value.
fn block(extra_reader: bool) -> (Graph, HashMap<ValueId, Value>) {
    blocks(1, extra_reader)
}

/// `layers` blocks, each reading the previous one's output as its `x`.
fn blocks(layers: usize, extra_reader: bool) -> (Graph, HashMap<ValueId, Value>) {
    let b = Builder::for_tests();
    let mut inputs = HashMap::new();
    let x = b.constant("x", TensorType::f32(vec![M, K])).unwrap();
    inputs.insert(
        x.id(),
        Value::Host(HostTensor::f32(vec![M, K], values(M * K, 1))),
    );
    let mut out = x;
    for layer in 0..layers {
        let x = out;
        let norm = b
            .constant(&format!("norm{layer}"), TensorType::f32(vec![K]))
            .unwrap();
        inputs.insert(
            norm.id(),
            Value::Host(HostTensor::f32(vec![K], values(K, 2 + 10 * layer as u64))),
        );
        let mut weight = |name: &str, rows: usize, cols: usize, seed: u64| {
            let (name, seed) = (format!("{name}{layer}"), seed + 10 * layer as u64);
            let name = name.as_str();
            let w = b
                .constant(name, TensorType::new(vec![rows, cols], DType::BF16))
                .unwrap();
            let bits = values(rows * cols, seed)
                .into_iter()
                .map(|v| (v.to_bits() >> 16) as u16)
                .collect();
            inputs.insert(
                w.id(),
                Value::Host(HostTensor::bf16(vec![rows, cols], bits)),
            );
            b.transpose(w, vec![1, 0]).unwrap()
        };
        let (wq, wg, wu, wd) = (
            weight("wq", K, K, 3),
            weight("wg", F, K, 4),
            weight("wu", F, K, 5),
            weight("wd", K, F, 6),
        );
        let h = rmsnorm(&b, x, norm, 1e-6).unwrap();
        let q = b.matmul(h, wq).unwrap();
        let gate = silu(&b, b.matmul(h, wg).unwrap()).unwrap();
        let act = b
            .binary(ElementwiseBinOp::Mul, gate, b.matmul(h, wu).unwrap())
            .unwrap();
        let down = b.matmul(act, wd).unwrap();
        out = b
            .binary(
                ElementwiseBinOp::Add,
                b.binary(ElementwiseBinOp::Add, x, q).unwrap(),
                down,
            )
            .unwrap();
        if extra_reader {
            out = b.binary(ElementwiseBinOp::Add, out, h).unwrap();
        }
    }
    (b.finish(out).unwrap(), inputs)
}

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        })
        .collect()
}

fn compiled(g: &Graph, target: &Target, policy: MatmulPrecision) -> Program {
    compile(
        g,
        target,
        &CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(policy),
    )
    .expect("the block compiles")
}

/// The block under the narrow policy with the f16 fragments alone (RADV's narrowing).
fn compiled_f16(g: &Graph, target: &Target) -> Program {
    let options = CompileOptions {
        fragment_only: Some(FragmentDtype::F16),
        ..CompileOptions::new(CompileLimits::STANDARD)
            .with_matmul_precision(MatmulPrecision::Narrow)
    };
    compile(g, target, &options).expect("the block compiles")
}

/// The op name and dtype of every value the program computes in a two-byte float.
fn narrow_values(program: &Program) -> Vec<(String, DType)> {
    program
        .planned()
        .filter_map(|(eqn, _)| {
            let dtype = program.graph().aval(eqn.out).dtype;
            matches!(dtype, DType::BF16 | DType::F16)
                .then(|| (eqn.op.kind_name().to_string(), dtype))
        })
        .collect()
}

/// The number of kernel launches the program's plans hold.
fn dispatches(program: &Program) -> usize {
    program
        .planned()
        .map(|(_, plan)| plan.dispatches().len())
        .sum()
}

/// The output of `g` over `inputs`.
fn output_bits(g: &Graph, inputs: &HashMap<ValueId, Value>) -> Vec<u32> {
    eval(g, inputs, EvalOptions::default())
        .expect("the graph evaluates")
        .output
        .into_host()
        .expect("a dense graph")
        .as_f32()
        .expect("an f32 output")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// Under the narrow policy on a device with native two-byte elements, the norm's output (read by the three
/// projections) and the gated activation (read by the down projection) are stored bf16, written by the row region
/// and the up projection's epilogue that compute them; the residual stream, which f32 arithmetic reads, stays f32.
/// The program launches what the same program does with nothing stored narrow (no pass, no copy). Mutation: in
/// `store_narrowed_activations` commit a value without probing (`if true`); the device without two-byte elements
/// then narrows too and the row goes red.
#[test]
fn a_value_every_reader_narrows_is_stored_narrow_by_its_producer() {
    let (g, _) = block(false);
    let narrowed = compiled(&g, &rocm_bf16(), MatmulPrecision::Narrow);
    assert_eq!(
        narrow_values(&narrowed),
        vec![
            ("fused_row".to_string(), DType::BF16),
            ("contraction_epilogue".to_string(), DType::BF16),
        ],
        "the norm and the gated activation are stored narrow, nothing else"
    );
    assert!(
        narrowed
            .passes()
            .any(|pass| pass == "store_narrowed_activations")
    );
    let unnarrowed = compiled(
        &g,
        &without_two_byte_elements(rocm_bf16()),
        MatmulPrecision::Narrow,
    );
    assert_eq!(
        narrow_values(&unnarrowed),
        Vec::new(),
        "no buffer to store it in"
    );
    assert_eq!(
        (narrowed.graph().eqns().len(), dispatches(&narrowed)),
        (unnarrowed.graph().eqns().len(), dispatches(&unnarrowed)),
        "no equation and no dispatch is added"
    );
}

/// With f16 fragments each projection reads its activation unscaled (POOT-1474): the norm's region stores its output
/// f16 and the up projection's epilogue stores the gated activation f16, as they store bf16 on the bf16 device.
/// Nothing is added for the narrow storage itself (no scale step). Mutation: in `store_narrowed_activations` commit a
/// value without probing (`if true`); the device without two-byte elements narrows too and the row goes red.
#[test]
fn an_f16_activation_is_stored_f16_by_the_region_that_computes_it() {
    let (g, _) = block(false);
    let narrowed = compiled_f16(&g, &rocm_wmma());
    assert_eq!(
        narrow_values(&narrowed),
        vec![
            ("fused_row".to_string(), DType::F16),
            ("contraction_epilogue".to_string(), DType::F16),
        ],
        "the norm and the gated activation are stored narrow, nothing else"
    );
    let unnarrowed = compiled_f16(&g, &without_two_byte_elements(rocm_wmma()));
    assert_eq!(narrow_values(&unnarrowed), Vec::new());
    assert_eq!(
        (narrowed.graph().eqns().len(), dispatches(&narrowed)),
        (unnarrowed.graph().eqns().len(), dispatches(&unnarrowed)),
        "no equation and no dispatch is added"
    );
}

/// A value one f32 reader reads is not stored narrow, whatever its other readers do. Mutation: in
/// `narrowing_dtype` accept the readers when any one narrows (`dtypes.any(..)`); the norm is narrowed and the
/// f32 add that reads it no longer types.
#[test]
fn a_value_an_f32_reader_reads_stays_f32() {
    let (g, _) = block(true);
    let program = compiled(&g, &rocm_bf16(), MatmulPrecision::Narrow);
    assert_eq!(
        narrow_values(&program),
        vec![("contraction_epilogue".to_string(), DType::BF16)],
        "only the gated activation, which the down projection alone reads"
    );
}

/// The narrowed program computes what the declared semantics compute, bit for bit: the oracle of the compiled
/// graph, whose values are stored narrow, equals the oracle of the traced graph under the same operand precision,
/// whose values are f32 and rounded by each reader (the producer's `Cast` and the readers' narrowing are one
/// rounding), on the bf16 device and on the gfx11 one, whose contractions read f16.
/// Mutation: in `OperandPrecision::stored_activation` map `Narrow(Bf16)` to `F16`; the readers round an f16 value
/// to bf16 again and the bf16 device's bits differ.
#[test]
fn the_narrowed_program_evaluates_bit_for_bit_as_the_declared_one() {
    let (g, inputs) = block(false);
    for target in [rocm_bf16(), rocm_wmma()] {
        let program = compiled(&g, &target, MatmulPrecision::Narrow);
        assert!(!narrow_values(&program).is_empty(), "the program narrows");
        let declared = crate::passes::test_only::with_operand_precision(
            &g,
            &target,
            MatmulPrecision::Narrow,
            None,
        )
        .unwrap();
        assert_eq!(
            output_bits(program.graph(), &inputs),
            output_bits(&declared, &inputs)
        );
    }
}

/// Under the exact policy no reader narrows, so nothing is stored narrow and the pass leaves no trace: the exact
/// program is the one it was before the pass existed (its plan digests do not move, `plan_summary`). Mutation: in
/// `narrowing_dtype` accept an exact reader (`stored_activation()` of `Narrow(Bf16)` for every precision); the exact
/// block narrows.
#[test]
fn an_exact_program_stores_nothing_narrow() {
    let (g, _) = block(false);
    let program = compiled(&g, &rocm_wmma(), MatmulPrecision::Exact);
    assert_eq!(narrow_values(&program), Vec::new());
    assert!(
        !program
            .passes()
            .any(|pass| pass == "store_narrowed_activations")
    );
    assert!(
        program
            .graph()
            .eqns()
            .iter()
            .all(|eqn| !matches!(eqn.op, OpKind::Cast { .. }))
    );
}

/// POOT-1450: a value stored narrow shares an untyped arena slot of bytes with f32 values whose lifetimes it
/// does not overlap, so narrowing never costs the f32 values the slots they shared before; every non-export
/// slot is untyped. Mutation: color the arena per storage class again (group `plan_buffers`' keys by the value's
/// storage); no bf16 value shares a slot with an f32 one and the row goes red.
#[test]
fn a_value_stored_narrow_shares_its_arena_slot_with_f32_values() {
    let (g, _) = blocks(2, false);
    let program = compiled(&g, &rocm_bf16(), MatmulPrecision::Narrow);
    let plan = program.buffer_plan();
    let slot_storage: HashMap<_, _> = plan
        .slots()
        .map(|(slot, storage, _)| (slot, storage))
        .collect();
    let mut occupants: HashMap<_, Vec<DType>> = HashMap::new();
    for (eqn, _) in program.planned() {
        if let Some(slot) = plan.slot(eqn.out) {
            occupants
                .entry(slot)
                .or_default()
                .push(program.graph().aval(eqn.out).dtype);
        }
    }
    let mixed = occupants
        .iter()
        .filter(|(_, dtypes)| dtypes.contains(&DType::BF16) && dtypes.contains(&DType::F32))
        .count();
    assert!(
        mixed > 0,
        "a bf16 value and an f32 value share a slot: {occupants:?}"
    );
    for (slot, dtypes) in &occupants {
        if !plan.slot_outlives_stage(*slot) {
            assert_eq!(
                slot_storage[slot],
                poot_target::BufferStorage::untyped(),
                "slot {slot:?} of {dtypes:?}"
            );
        }
    }
}

/// PTX sm_80 target with native two-byte elements and BF16 + F16 matrix units, as the PTX runtime reports it.
fn ptx_sm80() -> Target {
    let mut caps = poot_test_util::device_caps::default_caps_for(Backend::Nvptx);
    caps.matrix_units = Queried::Known(MatrixUnits::nvidia((8, 0)));
    caps.compute_units = Queried::Known(108);
    Target::Gpu {
        backend: Backend::Nvptx,
        caps,
    }
}

/// PTX sm_80 target whose matrix unit offers f16 fragments alone.
fn ptx_f16() -> Target {
    let Target::Gpu { backend, mut caps } = ptx_sm80() else {
        unreachable!("a GPU target")
    };
    caps.matrix_units = Queried::Known(MatrixUnits::of([FragmentConfig::m16n16k16(
        FragmentDtype::F16,
        FragmentLayout::Opaque,
        32,
        FragmentConfig::ANY_WAVES,
        Queried::Known(poot_target::calibration::GFX11_MATRIX_FMA_RATE),
    )]));
    Target::Gpu { backend, caps }
}

/// ROCm target whose matrix unit offers f16 fragments alone.
fn rocm_f16() -> Target {
    let Target::Gpu { backend, mut caps } = rocm_wmma() else {
        unreachable!("a GPU target")
    };
    caps.matrix_units = Queried::Known(MatrixUnits::of([FragmentConfig::m16n16k16(
        FragmentDtype::F16,
        FragmentLayout::Declared(LaneMap::Rdna3),
        32,
        FragmentConfig::ANY_WAVES,
        Queried::Known(poot_target::calibration::GFX11_MATRIX_FMA_RATE),
    )]));
    Target::Gpu { backend, caps }
}

/// PTX sm_80 target whose matrix unit offers bf16 fragments alone.
fn ptx_bf16() -> Target {
    let Target::Gpu { backend, mut caps } = ptx_sm80() else {
        unreachable!("a GPU target")
    };
    caps.matrix_units = Queried::Known(MatrixUnits::of([FragmentConfig::m16n16k16(
        FragmentDtype::Bf16,
        FragmentLayout::Opaque,
        32,
        FragmentConfig::ANY_WAVES,
        Queried::Known(poot_target::calibration::GFX11_MATRIX_FMA_RATE),
    )]));
    Target::Gpu { backend, caps }
}

/// Every planned `PackedContraction` or `PackedIndexed` `SiblingTiled` in `program`, as
/// `(rows, activation_stored, is_fragment)`.
fn packed_contraction_plans(
    program: &Program,
) -> Vec<(poot_kernelgen::PackedRows, Option<FragmentDtype>, bool)> {
    use crate::KernelChoice;
    use poot_kernelgen::{
        ContractionSpec, KernelRequest, PackedContraction, PackedRows, Schedule, SiblingTiledSpec,
        SiblingTiledWeights,
    };
    program
        .planned()
        .filter_map(|(eqn, _)| match program.kernel_choice(eqn) {
            KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(
                PackedContraction {
                    rows,
                    schedule,
                    activation_stored,
                    ..
                },
            ))) => Some((
                *rows,
                *activation_stored,
                matches!(schedule, Schedule::FragmentTiled { .. }),
            )),
            KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::SiblingTiled(
                SiblingTiledSpec {
                    weights: SiblingTiledWeights::PackedIndexed { .. },
                    schedule,
                    activation_stored,
                    ..
                },
            ))) => Some((
                PackedRows::Indexed,
                *activation_stored,
                matches!(schedule, Schedule::FragmentTiled { .. }),
            )),
            _ => None,
        })
        .collect()
}

/// Build a packed `Blocks(1)` transformer block (`M` rows, `K = 256`, `F = 128`) over `format` weights:
/// `h = rmsnorm(x)`, `out = x + h Wq^T + (silu(h Wg^T) * h Wu^T) Wd^T`.
/// When `extra_reader` is true, also adds `h` directly to `out` (an f32 reader of `h`).
fn packed_blocks_graph(
    format: poot_quant::WeightFormat,
    m: usize,
    extra_reader: bool,
) -> (Graph, HashMap<ValueId, Value>) {
    use std::sync::Arc;
    const PK: usize = 256;
    const PF: usize = 256;

    let b = Builder::for_tests();
    let mut inputs = HashMap::new();
    let x = b.constant("x", TensorType::f32(vec![m, PK])).unwrap();
    inputs.insert(
        x.id(),
        Value::Host(HostTensor::f32(vec![m, PK], values(m * PK, 11))),
    );
    let norm = b.constant("norm", TensorType::f32(vec![PK])).unwrap();
    inputs.insert(
        norm.id(),
        Value::Host(HostTensor::f32(vec![PK], values(PK, 12))),
    );
    let mut add_packed = |id: &str, out_dim: usize, in_dim: usize, seed: u64| {
        let payload = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
            format,
            [out_dim, in_dim],
            seed,
        ));
        let descriptor = payload.weight();
        let carriers: Vec<_> = descriptor
            .sources()
            .into_iter()
            .map(|role| {
                let name = poot_graph_ir::PackedSourceName::new(id, role).to_string();
                let ty = TensorType::new(descriptor.source_shape(role).to_vec(), DType::I8);
                let carrier = b.constant(&name, ty).unwrap();
                inputs.insert(
                    carrier.id(),
                    Value::Packed(poot_quant::PackedComponentRef::new(
                        Arc::clone(&payload),
                        role,
                    )),
                );
                carrier
            })
            .collect();
        let w = b.packed_dequant(&carriers, descriptor).unwrap();
        b.transpose(w, vec![1, 0]).unwrap()
    };
    let wq = add_packed("wq", PK, PK, 21);
    let wg = add_packed("wg", PF, PK, 22);
    let wu = add_packed("wu", PF, PK, 23);
    let wd = add_packed("wd", PK, PF, 24);

    let h = rmsnorm(&b, x, norm, 1e-6).unwrap();
    let q = b.matmul(h, wq).unwrap();
    let gate = silu(&b, b.matmul(h, wg).unwrap()).unwrap();
    let act = b
        .binary(ElementwiseBinOp::Mul, gate, b.matmul(h, wu).unwrap())
        .unwrap();
    let down = b.matmul(act, wd).unwrap();
    let mut out = b
        .binary(
            ElementwiseBinOp::Add,
            b.binary(ElementwiseBinOp::Add, x, q).unwrap(),
            down,
        )
        .unwrap();
    if extra_reader {
        out = b.binary(ElementwiseBinOp::Add, out, h).unwrap();
    }
    (b.finish(out).unwrap(), inputs)
}

/// Build a packed `Indexed` MoE gated MLP (`M` rows, `K = 256`, `F = 128`, `experts = 4`) over `format` stacks:
/// `h = rmsnorm(x)`, `gate = indexed(h, wg, ids)`, `up = indexed(h, wu, ids)`,
/// `act = silu(gate) * up`, `out = indexed(act, wd, ids)`.
fn packed_indexed_graph(
    format: poot_quant::WeightFormat,
    m: usize,
) -> (Graph, HashMap<ValueId, Value>) {
    use std::sync::Arc;
    const PK: usize = 256;
    const PF: usize = 256;
    const EXPERTS: usize = 4;

    let b = Builder::for_tests();
    let mut inputs = HashMap::new();
    let x = b.constant("x", TensorType::f32(vec![m, PK])).unwrap();
    inputs.insert(
        x.id(),
        Value::Host(HostTensor::f32(vec![m, PK], values(m * PK, 31))),
    );
    let norm = b.constant("norm", TensorType::f32(vec![PK])).unwrap();
    inputs.insert(
        norm.id(),
        Value::Host(HostTensor::f32(vec![PK], values(PK, 32))),
    );
    let ids_data: Vec<i32> = (0..m).map(|r| ((r * 3 + 1) % EXPERTS) as i32).collect();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![m], DType::I32),
            poot_graph_ir::IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    inputs.insert(ids.id(), Value::Host(HostTensor::i32(vec![m], ids_data)));

    let mut indexed_proj =
        |id: &str, act: poot_graph_ir::Traced, out_dim: usize, in_dim: usize, seed: u64| {
            let owners: Vec<Arc<poot_quant::PackedPayload>> = (0..EXPERTS)
                .map(|e| {
                    Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
                        format,
                        [out_dim, in_dim],
                        seed + e as u64 * 13,
                    ))
                })
                .collect();
            let stack = Arc::new(poot_quant::PackedStack::try_new(owners).unwrap());
            let descriptor = stack.weight();
            let carriers: Vec<_> = descriptor
                .sources()
                .into_iter()
                .map(|role| {
                    let name = poot_graph_ir::PackedSourceName::new(id, role).to_string();
                    let shape = vec![EXPERTS, descriptor.slab_bytes(role)];
                    let carrier = b
                        .constant(&name, TensorType::new(shape, DType::I8))
                        .unwrap();
                    inputs.insert(
                        carrier.id(),
                        Value::PackedStack(poot_quant::PackedStackComponentRef::new(
                            Arc::clone(&stack),
                            role,
                        )),
                    );
                    carrier
                })
                .collect();
            let mut plan = b.append_plan(0).unwrap();
            let mut operands = vec![
                poot_graph_ir::Atom::Value(act.id()),
                poot_graph_ir::Atom::Value(ids.id()),
            ];
            operands.extend(carriers.iter().map(|c| poot_graph_ir::Atom::Value(c.id())));
            let result = plan
                .equation(
                    OpKind::packed_contraction(
                        descriptor,
                        poot_graph_ir::ContractionRows::Indexed {
                            experts: EXPERTS,
                            rows: poot_graph_ir::ExpertRows::PerRow,
                        },
                    ),
                    operands,
                )
                .unwrap();
            plan.declare_result(result).unwrap();
            let mut prepared = b.preflight_append(plan).unwrap();
            b.commit_append(&mut prepared).unwrap()
        };

    let h = rmsnorm(&b, x, norm, 1e-6).unwrap();
    let gate = silu(&b, indexed_proj("wg", h, PF, PK, 41)).unwrap();
    let up = indexed_proj("wu", h, PF, PK, 51);
    let act = b.binary(ElementwiseBinOp::Mul, gate, up).unwrap();
    let out = indexed_proj("wd", act, PK, PF, 61);
    (b.finish(out).unwrap(), inputs)
}

/// POOT-1339 Option A: `store_narrowed_activations` narrows activation inputs for `PackedContraction { rows: Blocks }`
/// (both `FusedRow` RMSNorm and packed `ContractionEpilogue` gated MLP intermediates) on ROCm and PTX targets where
/// `caps.two_byte_floats` supports that dtype, sets `activation_stored: Some(dtype)` on every reading `PackedContraction`,
/// leaves `caps.two_byte_floats == TwoByteFloats::NONE` and `MatmulPrecision::Exact` and values with an f32 reader untouched,
/// and evaluates bit-for-bit identically to the declared un-narrowed program.
#[test]
fn packed_blocks_activations_are_stored_narrow_when_native_two_byte_floats() {
    use poot_kernelgen::PackedRows;
    use poot_quant::WeightFormat;

    for format in [WeightFormat::Q8_0, WeightFormat::Q4_K] {
        let (g, inputs) = packed_blocks_graph(format, M, false);
        for (label, target, expected_dtype, expected_frag) in [
            ("rocm-bf16", rocm_bf16(), DType::BF16, FragmentDtype::Bf16),
            ("rocm-f16", rocm_f16(), DType::F16, FragmentDtype::F16),
            ("ptx-bf16", ptx_bf16(), DType::BF16, FragmentDtype::Bf16),
            ("ptx-f16", ptx_f16(), DType::F16, FragmentDtype::F16),
        ] {
            let narrowed = compiled(&g, &target, MatmulPrecision::Narrow);
            assert_eq!(
                narrow_values(&narrowed),
                vec![
                    ("fused_row".to_string(), expected_dtype),
                    ("contraction_epilogue".to_string(), expected_dtype),
                ],
                "{format:?} {label}: norm and packed gated epilogue are stored narrow"
            );
            assert!(
                narrowed
                    .passes()
                    .any(|pass| pass == "store_narrowed_activations"),
                "{format:?} {label}: store_narrowed_activations ran"
            );
            let plans = packed_contraction_plans(&narrowed);
            assert_eq!(plans.len(), 4, "{format:?} {label}: 4 packed projections");
            for (rows, stored, is_fragment) in &plans {
                assert_eq!(*rows, PackedRows::Blocks, "{format:?} {label}");
                assert_eq!(*stored, Some(expected_frag), "{format:?} {label}");
                assert!(*is_fragment, "{format:?} {label}: FragmentTiled schedule");
            }

            // Target with two_byte_floats == NONE must NOT narrow.
            let no_half_target = without_two_byte_elements(target);
            let unnarrowed = compiled(&g, &no_half_target, MatmulPrecision::Narrow);
            assert_eq!(
                narrow_values(&unnarrowed),
                Vec::new(),
                "{format:?} {label}: two_byte_floats=NONE must not narrow"
            );
            for (_, stored, _) in packed_contraction_plans(&unnarrowed) {
                assert_eq!(
                    stored, None,
                    "{format:?} {label}: activation_stored must be None"
                );
            }
            assert_eq!(
                (narrowed.graph().eqns().len(), dispatches(&narrowed)),
                (unnarrowed.graph().eqns().len(), dispatches(&unnarrowed)),
                "{format:?} {label}: no extra equation or dispatch"
            );

            // Bit-for-bit oracle parity against the un-narrowed declared graph.
            let declared = crate::passes::test_only::with_operand_precision(
                &g,
                &target,
                MatmulPrecision::Narrow,
                None,
            )
            .unwrap();
            assert_eq!(
                output_bits(narrowed.graph(), &inputs),
                output_bits(&declared, &inputs),
                "{format:?} {label}: bit-for-bit oracle parity"
            );
        }

        // Exact policy stores nothing narrow.
        let exact = compiled(&g, &rocm_wmma(), MatmulPrecision::Exact);
        assert_eq!(
            narrow_values(&exact),
            Vec::new(),
            "{format:?}: exact stays f32"
        );
        assert!(
            !exact
                .passes()
                .any(|pass| pass == "store_narrowed_activations"),
            "{format:?}: exact skips pass"
        );

        // An extra f32 reader keeps `h` (fused_row) f32 while `act` (packed epilogue) still narrows.
        let (g_extra, _) = packed_blocks_graph(format, M, true);
        let extra = compiled(&g_extra, &rocm_bf16(), MatmulPrecision::Narrow);
        assert_eq!(
            narrow_values(&extra),
            vec![("contraction_epilogue".to_string(), DType::BF16)],
            "{format:?}: f32 reader keeps norm f32 while packed epilogue narrows"
        );
    }
}

/// POOT-1339 Option A: a plain `PackedContraction` (no fused epilogue) whose output is read only by a narrowed
/// `PackedContraction` becomes a narrow-storing `ContractionEpilogue` when `caps.two_byte_floats` supports it,
/// stays f32 when `false`, and evaluates bit-for-bit identically to the declared graph.
#[test]
fn plain_packed_contraction_narrows_its_output_for_narrowed_packed_reader() {
    use poot_quant::WeightFormat;
    use std::sync::Arc;

    const PK: usize = 256;
    let b = Builder::for_tests();
    let mut inputs = HashMap::new();
    let x = b.constant("x", TensorType::f32(vec![M, PK])).unwrap();
    inputs.insert(
        x.id(),
        Value::Host(HostTensor::f32(vec![M, PK], values(M * PK, 71))),
    );
    let mut add_packed = |id: &str, seed: u64| {
        let payload = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
            WeightFormat::Q8_0,
            [PK, PK],
            seed,
        ));
        let descriptor = payload.weight();
        let carriers: Vec<_> = descriptor
            .sources()
            .into_iter()
            .map(|role| {
                let name = poot_graph_ir::PackedSourceName::new(id, role).to_string();
                let ty = TensorType::new(descriptor.source_shape(role).to_vec(), DType::I8);
                let carrier = b.constant(&name, ty).unwrap();
                inputs.insert(
                    carrier.id(),
                    Value::Packed(poot_quant::PackedComponentRef::new(
                        Arc::clone(&payload),
                        role,
                    )),
                );
                carrier
            })
            .collect();
        let w = b.packed_dequant(&carriers, descriptor).unwrap();
        b.transpose(w, vec![1, 0]).unwrap()
    };
    let w1 = add_packed("w1", 72);
    let w2 = add_packed("w2", 73);
    let mid = b.matmul(x, w1).unwrap();
    let out = b.matmul(mid, w2).unwrap();
    let g = b.finish(out).unwrap();

    for target in [rocm_bf16(), ptx_bf16()] {
        let narrowed = compiled(&g, &target, MatmulPrecision::Narrow);
        assert_eq!(
            narrow_values(&narrowed),
            vec![("contraction_epilogue".to_string(), DType::BF16)],
            "producer PackedContraction becomes narrow-storing ContractionEpilogue"
        );
        let plans = packed_contraction_plans(&narrowed);
        assert_eq!(plans.len(), 2);
        // First contraction reads f32 graph input; second reads narrowed BF16 intermediate.
        assert_eq!(plans[0].1, None);
        assert_eq!(plans[1].1, Some(FragmentDtype::Bf16));

        let unnarrowed = compiled(
            &g,
            &without_two_byte_elements(target),
            MatmulPrecision::Narrow,
        );
        assert_eq!(narrow_values(&unnarrowed), Vec::new());
        assert!(
            packed_contraction_plans(&unnarrowed)
                .iter()
                .all(|p| p.1.is_none())
        );

        let declared = crate::passes::test_only::with_operand_precision(
            &g,
            &target,
            MatmulPrecision::Narrow,
            None,
        )
        .unwrap();
        assert_eq!(
            output_bits(narrowed.graph(), &inputs),
            output_bits(&declared, &inputs)
        );
    }
}

/// POOT-1339 Option A: `store_narrowed_activations` narrows activation inputs for `PackedContraction { rows: Indexed }`
/// (both the `FusedRow` norm feeding `gate`/`up` and the indexed packed `ContractionEpilogue` feeding `down`) on ROCm
/// and PTX where `caps.two_byte_floats == TwoByteFloats::BOTH`, keeps `TwoByteFloats::NONE` f32, and matches the
/// declared un-narrowed graph bit for bit.
#[test]
fn packed_indexed_activations_are_stored_narrow_when_native_two_byte_floats() {
    use poot_kernelgen::PackedRows;
    use poot_quant::WeightFormat;

    for format in [WeightFormat::Q8_0, WeightFormat::Q4_K] {
        let (g, inputs) = packed_indexed_graph(format, M);
        for (label, target, expected_dtype, expected_frag, expected_gated_op, expected_plans) in [
            (
                "rocm-bf16",
                rocm_bf16(),
                DType::BF16,
                FragmentDtype::Bf16,
                "sibling_contraction",
                2usize,
            ),
            (
                "rocm-f16",
                rocm_f16(),
                DType::F16,
                FragmentDtype::F16,
                "sibling_contraction",
                2usize,
            ),
            (
                "ptx-bf16",
                ptx_bf16(),
                DType::BF16,
                FragmentDtype::Bf16,
                "contraction_epilogue",
                3usize,
            ),
            (
                "ptx-f16",
                ptx_f16(),
                DType::F16,
                FragmentDtype::F16,
                "contraction_epilogue",
                3usize,
            ),
        ] {
            let narrowed = compiled(&g, &target, MatmulPrecision::Narrow);
            assert_eq!(
                narrow_values(&narrowed),
                vec![
                    ("fused_row".to_string(), expected_dtype),
                    (expected_gated_op.to_string(), expected_dtype),
                ],
                "{format:?} {label}: norm and gated MoE intermediate are stored narrow"
            );
            let plans = packed_contraction_plans(&narrowed);
            assert_eq!(
                plans.len(),
                expected_plans,
                "{format:?} {label}: expected {expected_plans} indexed plans"
            );
            for (rows, stored, is_fragment) in &plans {
                assert_eq!(*rows, PackedRows::Indexed, "{format:?} {label}");
                assert_eq!(*stored, Some(expected_frag), "{format:?} {label}");
                assert!(
                    *is_fragment,
                    "{format:?} {label}: grouped FragmentTiled schedule"
                );
            }

            let no_half_target = without_two_byte_elements(target);
            let unnarrowed = compiled(&g, &no_half_target, MatmulPrecision::Narrow);
            assert_eq!(
                narrow_values(&unnarrowed),
                Vec::new(),
                "{format:?} {label}: two_byte_floats=NONE must not narrow"
            );
            for (_, stored, _) in packed_contraction_plans(&unnarrowed) {
                assert_eq!(stored, None, "{format:?} {label}");
            }

            let declared = crate::passes::test_only::with_operand_precision(
                &g,
                &target,
                MatmulPrecision::Narrow,
                None,
            )
            .unwrap();
            assert_eq!(
                output_bits(narrowed.graph(), &inputs),
                output_bits(&declared, &inputs),
                "{format:?} {label}: bit-for-bit oracle parity"
            );
        }
    }
}

/// POOT-1339 Option A: `M == 1` decode packed contractions stay `Schedule::Gemv` (exact) and never store activations
/// narrow even when `caps.two_byte_floats == TwoByteFloats::BOTH`.
#[test]
fn packed_decode_gemv_stays_f32_even_when_native_two_byte_floats() {
    use poot_quant::WeightFormat;

    for (label, g) in [
        (
            "blocks",
            packed_blocks_graph(WeightFormat::Q8_0, 1, false).0,
        ),
        ("indexed", packed_indexed_graph(WeightFormat::Q8_0, 1).0),
    ] {
        for target in [rocm_wmma(), ptx_sm80()] {
            let program = compiled(&g, &target, MatmulPrecision::Narrow);
            assert_eq!(
                narrow_values(&program),
                Vec::new(),
                "{label}: M=1 decode must not narrow"
            );
            let plans = packed_contraction_plans(&program);
            assert!(!plans.is_empty());
            for (_, stored, is_fragment) in plans {
                assert_eq!(stored, None, "{label}: M=1 activation_stored must be None");
                assert!(!is_fragment, "{label}: M=1 stays Gemv");
            }
        }
    }
}

/// POOT-1775 / POOT-1778 SC-001: raw Vulkan (`vulkan_rdna3_igpu`, `TwoByteFloats::F16_ONLY`)
/// enables `store_narrowed_activations` for `F16`-consumed activations and sets
/// `activation_stored: Some(FragmentDtype::F16)` across dense `Nk`, packed `Blocks`, and grouped
/// `Indexed` (`Q6_K`) contractions, while wgpu (`TwoByteFloats::NONE`) stays `F32` and native
/// `BF16` casts, narrow stores, activation reads, and `Select` branches are refused on Vulkan
/// with `Capability::DtypeLowering` (while `F16` `Select` succeeds and `BF16` constants stay on
/// `Bf16ConstLane::Packed`).
/// Mutation: set `two_byte_floats.f16 = false` on `vulkan_rdna3_igpu` or admit `BF16` when
/// `bf16 == false`; the narrow-storage assertions or BF16 refusal assertions go red.
#[test]
fn vulkan_f16_only_stores_f16_activations_and_refuses_bf16_narrow_storage() {
    use poot_kernelgen::PackedRows;
    use poot_quant::WeightFormat;
    use poot_target::TwoByteFloats;

    let vulkan_caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    assert_eq!(vulkan_caps.two_byte_floats, TwoByteFloats::F16_ONLY);
    let vulkan = Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: vulkan_caps,
    };
    let wgpu = Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
    };

    // 1. Dense Nk transformer block narrows to F16 on raw Vulkan, stays F32 on wgpu.
    let (dense_g, dense_inputs) = block(false);
    let dense_vk = compiled(&dense_g, &vulkan, MatmulPrecision::Narrow);
    assert_eq!(
        narrow_values(&dense_vk),
        vec![
            ("fused_row".to_string(), DType::F16),
            ("contraction_epilogue".to_string(), DType::F16),
        ],
        "Vulkan F16_ONLY narrows dense Nk norm and gated epilogue to F16"
    );
    let dense_stored: Vec<_> = dense_vk
        .planned()
        .filter_map(|(eqn, _)| match dense_vk.kernel_choice(eqn) {
            crate::KernelChoice::Generated(poot_kernelgen::KernelRequest::Contraction(
                poot_kernelgen::ContractionSpec::DenseTiled(spec),
            )) => Some(spec.activation_stored),
            _ => None,
        })
        .collect();
    assert_eq!(dense_stored, vec![Some(FragmentDtype::F16); 4]);
    let dense_declared = crate::passes::test_only::with_operand_precision(
        &dense_g,
        &vulkan,
        MatmulPrecision::Narrow,
        None,
    )
    .unwrap();
    assert_eq!(
        output_bits(dense_vk.graph(), &dense_inputs),
        output_bits(&dense_declared, &dense_inputs),
        "dense Nk bit-for-bit oracle parity on Vulkan F16_ONLY"
    );
    let dense_wgpu = compiled(&dense_g, &wgpu, MatmulPrecision::Narrow);
    assert_eq!(narrow_values(&dense_wgpu), Vec::new());

    // 2. Packed Blocks (Q8_0, Q4_K) narrow to F16 on raw Vulkan, stay F32 on wgpu.
    for format in [WeightFormat::Q8_0, WeightFormat::Q4_K] {
        let (g, inputs) = packed_blocks_graph(format, M, false);
        let vk = compiled(&g, &vulkan, MatmulPrecision::Narrow);
        assert_eq!(
            narrow_values(&vk),
            vec![
                ("fused_row".to_string(), DType::F16),
                ("contraction_epilogue".to_string(), DType::F16),
            ],
            "{format:?}: Vulkan F16_ONLY narrows packed Blocks activations to F16"
        );
        let plans = packed_contraction_plans(&vk);
        assert_eq!(plans.len(), 4);
        for (rows, stored, is_frag) in plans {
            assert_eq!(rows, PackedRows::Blocks);
            assert_eq!(stored, Some(FragmentDtype::F16));
            assert!(is_frag);
        }
        let declared = crate::passes::test_only::with_operand_precision(
            &g,
            &vulkan,
            MatmulPrecision::Narrow,
            None,
        )
        .unwrap();
        assert_eq!(
            output_bits(vk.graph(), &inputs),
            output_bits(&declared, &inputs)
        );

        let wg = compiled(&g, &wgpu, MatmulPrecision::Narrow);
        assert_eq!(narrow_values(&wg), Vec::new());
    }

    // 3. Grouped Indexed (Q6_K) narrows to F16 on raw Vulkan, stays F32 on wgpu.
    let (indexed_g, indexed_inputs) = packed_indexed_graph(WeightFormat::Q6_K, M);
    let indexed_vk = compiled(&indexed_g, &vulkan, MatmulPrecision::Narrow);
    assert_eq!(
        narrow_values(&indexed_vk),
        vec![
            ("fused_row".to_string(), DType::F16),
            ("sibling_contraction".to_string(), DType::F16),
        ],
        "Q6_K Indexed: Vulkan F16_ONLY narrows norm and combined gate+up sibling contraction to F16"
    );
    let idx_plans = packed_contraction_plans(&indexed_vk);
    assert_eq!(idx_plans.len(), 2);
    for (rows, stored, is_frag) in idx_plans {
        assert_eq!(rows, PackedRows::Indexed);
        assert_eq!(stored, Some(FragmentDtype::F16));
        assert!(is_frag);
    }
    let idx_declared = crate::passes::test_only::with_operand_precision(
        &indexed_g,
        &vulkan,
        MatmulPrecision::Narrow,
        None,
    )
    .unwrap();
    assert_eq!(
        output_bits(indexed_vk.graph(), &indexed_inputs),
        output_bits(&idx_declared, &indexed_inputs)
    );
    let indexed_wgpu = compiled(&indexed_g, &wgpu, MatmulPrecision::Narrow);
    assert_eq!(narrow_values(&indexed_wgpu), Vec::new());

    // 4. Native BF16 lowering is refused on Vulkan F16_ONLY with Capability::DtypeLowering,
    //    while native F16 Select succeeds and BF16 const weights stay packed.
    let opts =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Narrow);
    let assert_refused_dtype = |g: &Graph, what: &str| match compile(g, &vulkan, &opts) {
        Err(crate::CompileError::Plan(err)) => match *err {
            crate::PlanError::Refused(refusal) => {
                assert_eq!(
                    refusal.missing,
                    crate::Capability::DtypeLowering,
                    "{what}: expected Capability::DtypeLowering"
                );
            }
            other => panic!("{what}: expected PlanError::Refused, got {other:?}"),
        },
        other => panic!("{what}: expected DtypeLowering refusal, got {other:?}"),
    };

    // 4a. F32 -> BF16 cast refused.
    {
        let b = Builder::for_tests();
        let x = b
            .slot_named(
                poot_graph_ir::Slot::Activation,
                "x",
                TensorType::f32(vec![64]),
            )
            .unwrap();
        let y = b.cast(x, DType::BF16).unwrap();
        assert_refused_dtype(&b.finish(y).unwrap(), "F32->BF16 cast on Vulkan");
    }

    // 4b. BF16 Select refused, while F16 Select succeeds on Vulkan F16_ONLY.
    {
        let b = Builder::for_tests();
        let cond = b
            .slot_named(
                poot_graph_ir::Slot::Activation,
                "c",
                TensorType::new(vec![64], DType::I32),
            )
            .unwrap();
        let a = b
            .slot_named(
                poot_graph_ir::Slot::Activation,
                "a",
                TensorType::new(vec![64], DType::BF16),
            )
            .unwrap();
        let d = b
            .slot_named(
                poot_graph_ir::Slot::Activation,
                "d",
                TensorType::new(vec![64], DType::BF16),
            )
            .unwrap();
        let y = b.select(cond, a, d).unwrap();
        assert_refused_dtype(&b.finish(y).unwrap(), "BF16 Select on Vulkan");
    }
    {
        let b = Builder::for_tests();
        let cond = b
            .slot_named(
                poot_graph_ir::Slot::Activation,
                "c",
                TensorType::new(vec![64], DType::I32),
            )
            .unwrap();
        let a = b
            .slot_named(
                poot_graph_ir::Slot::Activation,
                "a",
                TensorType::new(vec![64], DType::F16),
            )
            .unwrap();
        let d = b
            .slot_named(
                poot_graph_ir::Slot::Activation,
                "d",
                TensorType::new(vec![64], DType::F16),
            )
            .unwrap();
        let y = b.select(cond, a, d).unwrap();
        compile(&b.finish(y).unwrap(), &vulkan, &opts)
            .expect("F16 Select succeeds on Vulkan F16_ONLY");
    }

    // 4c. FusedRow narrowing output to BF16 is refused by planner even on Vulkan F16_ONLY.
    {
        let b = Builder::for_tests();
        let x = b
            .slot_named(
                poot_graph_ir::Slot::Activation,
                "x",
                TensorType::f32(vec![16, 64]),
            )
            .unwrap();
        let norm = b.constant("norm", TensorType::f32(vec![64])).unwrap();
        let h = rmsnorm(&b, x, norm, 1e-6).unwrap();
        let y = b.cast(h, DType::F32).unwrap();
        let g = b.finish(y).unwrap();
        let fused = crate::passes::fuse(&g, crate::passes::RowOutputs::Multiple).unwrap();
        let row_idx = fused
            .eqns()
            .iter()
            .position(|e| matches!(e.op, OpKind::FusedRow(_)))
            .expect("rmsnorm fuses to FusedRow");
        let OpKind::FusedRow(region) = &fused.eqns()[row_idx].op else {
            unreachable!();
        };
        let mut edit = fused.edit();
        edit.eqn_mut(row_idx).op = OpKind::FusedRow(region.clone().narrowing_output(DType::BF16));
        let out_id = fused.eqns()[row_idx].out;
        edit.set_value_dtype(out_id, DType::BF16);
        let bf16_row = edit.commit().unwrap();
        let err = crate::planner::test_only::plan_eqn(
            &bf16_row,
            &bf16_row.eqns()[row_idx],
            Backend::SpirvVulkan,
            &vulkan_caps,
            &crate::test_support::roomy_body_limits(),
        )
        .unwrap_err();
        assert!(
            matches!(err, crate::PlanError::Refused(ref r) if r.missing == crate::Capability::DtypeLowering),
            "BF16 FusedRow narrow store must refuse with DtypeLowering on Vulkan F16_ONLY, got {err:?}"
        );
    }

    // 4d. BF16 constant weight remains on Bf16ConstLane::Packed on Vulkan F16_ONLY.
    for &id in dense_vk.graph().inputs() {
        if dense_vk.graph().aval(id).dtype == DType::BF16 {
            assert_eq!(
                dense_vk.storage().storage(id).buffer_storage(),
                poot_target::BufferStorage::bf16_packed(),
                "Vulkan F16_ONLY must keep BF16 constants on Bf16ConstLane::Packed"
            );
        }
    }
}

/// POOT-1782 (FR-003): `store_narrowed_activations` looks through trees of unpinned `OpKind::Reshape`
/// aliases: when a narrow-capable producer (`FusedRow`, `[1, T, K]`) is read both directly (e.g.,
/// router `[1, T, K]`) and through one or more unpinned `OpKind::Reshape` aliases (`[T, K]`,
/// `[T, 1, K]`) by narrowing contractions, both the producer and every intermediate `Reshape` alias
/// narrow to `DType::F16` with zero extra dispatches and bit-for-bit oracle parity. When any leaf
/// reader across the alias tree is an `F32` op, or when an intermediate `Reshape` output is pinned,
/// neither the producer nor its aliases narrow.
#[test]
fn reshape_alias_tree_narrows_producer_and_aliases_when_all_leaves_narrow() {
    let build = |extra_f32_reader_on_alias: bool, pin_alias: bool| {
        let b = Builder::for_tests();
        let mut inputs = HashMap::new();
        let x = b.constant("x", TensorType::f32(vec![1, M, K])).unwrap();
        inputs.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![1, M, K], values(M * K, 101))),
        );
        let norm = b.constant("norm", TensorType::f32(vec![K])).unwrap();
        inputs.insert(
            norm.id(),
            Value::Host(HostTensor::f32(vec![K], values(K, 102))),
        );
        let mut weight = |name: &str, rows: usize, cols: usize, seed: u64| {
            let w = b
                .constant(name, TensorType::new(vec![rows, cols], DType::BF16))
                .unwrap();
            let bits = values(rows * cols, seed)
                .into_iter()
                .map(|v| (v.to_bits() >> 16) as u16)
                .collect();
            inputs.insert(
                w.id(),
                Value::Host(HostTensor::bf16(vec![rows, cols], bits)),
            );
            b.transpose(w, vec![1, 0]).unwrap()
        };
        let wr = weight("wr", K, K, 103);
        let wg = weight("wg", F, K, 104);
        let wu = weight("wu", F, K, 105);
        let wd = weight("wd", K, F, 106);

        let h = rmsnorm(&b, x, norm, 1e-6).unwrap(); // [1, M, K]
        let router = b.matmul(h, wr).unwrap(); // direct reader on [1, M, K]
        let h_flat = b.reshape(h, vec![M, K]).unwrap(); // Reshape alias [M, K]
        let gate = silu(&b, b.matmul(h_flat, wg).unwrap()).unwrap();
        let up = b.matmul(h_flat, wu).unwrap();
        let act = b.binary(ElementwiseBinOp::Mul, gate, up).unwrap();
        let down = b.matmul(act, wd).unwrap();
        let down_3d = b.reshape(down, vec![1, M, K]).unwrap();
        let mut out = b.binary(ElementwiseBinOp::Add, router, down_3d).unwrap();
        if extra_f32_reader_on_alias {
            let h_alias_3d = b.reshape(h_flat, vec![1, M, K]).unwrap();
            out = b.binary(ElementwiseBinOp::Add, out, h_alias_3d).unwrap();
        }
        let g = if pin_alias {
            b.finish(
                poot_graph_ir::Outputs::new(out)
                    .with_export(poot_graph_ir::BoundaryId(h_flat.id()), h_flat),
            )
            .unwrap()
        } else {
            b.finish(out).unwrap()
        };
        (g, inputs)
    };

    // 1. All leaf readers narrow: both FusedRow and Reshape narrow to F16 with bit-exact parity.
    let (g, inputs) = build(false, false);
    let program = compiled_f16(&g, &rocm_wmma());
    let narrowed = narrow_values(&program);
    assert!(
        narrowed.contains(&("fused_row".to_string(), DType::F16)),
        "FusedRow producer must narrow to F16 across Reshape alias: {narrowed:?}"
    );
    assert!(
        narrowed.contains(&("reshape".to_string(), DType::F16)),
        "intermediate Reshape alias must narrow to F16: {narrowed:?}"
    );
    let declared = crate::passes::test_only::with_operand_precision(
        &g,
        &rocm_f16(),
        MatmulPrecision::Narrow,
        None,
    )
    .unwrap();
    assert_eq!(
        output_bits(program.graph(), &inputs),
        output_bits(&declared, &inputs),
        "Reshape-narrowed program must evaluate bit-for-bit identically to declared precision"
    );

    // 2. An F32 leaf reader behind the Reshape alias blocks narrowing of both producer and alias.
    let (g_f32, _) = build(true, false);
    let prog_f32 = compiled_f16(&g_f32, &rocm_wmma());
    let narrowed_f32 = narrow_values(&prog_f32);
    assert!(
        !narrowed_f32.contains(&("fused_row".to_string(), DType::F16))
            && !narrowed_f32.contains(&("reshape".to_string(), DType::F16)),
        "F32 reader behind Reshape alias must keep producer and alias F32: {narrowed_f32:?}"
    );

    // 3. A pinned intermediate Reshape alias blocks narrowing of both producer and alias.
    let (g_pin, _) = build(false, true);
    let prog_pin = compiled_f16(&g_pin, &rocm_wmma());
    let narrowed_pin = narrow_values(&prog_pin);
    assert!(
        !narrowed_pin.contains(&("fused_row".to_string(), DType::F16))
            && !narrowed_pin.contains(&("reshape".to_string(), DType::F16)),
        "pinned Reshape alias must keep producer and alias F32: {narrowed_pin:?}"
    );
}
