//! POOT-761: an `IndexedMatMul` compiles to one generated indexed contraction on every backend, the Gemv at a decode
//! row count and the tiled schedule over the rows grouped by expert above it (POOT-1451), and a routed gate weighting
//! fuses into it as one `ContractionEpilogue { head: Indexed }`.
//!
//! Every row drives the production `compile` for each backend and reads what `Program::planned()` holds.

use poot_graph_ir::{Builder, Graph, MatmulPrecision, OpKind, TensorType};
use poot_graph_ir::{ContractionHead, ElementwiseBinOp, RedOp};
use poot_graph_plan::{
    CompileLimits, CompileOptions, IndexedRows, KernelChoice, Plan, Program, Target, compile,
};
use poot_kernelgen::{ContractionSpec, IndexedContraction, KernelRequest, Schedule, WeightLayout};
use poot_target::{AmdArch, Backend, BufferStorage, DeviceCaps};
use poot_tensor::DType;

const EXPERTS: usize = 4;
const K: usize = 36;
const N: usize = 21;

fn backends() -> [Backend; 3] {
    [
        Backend::SpirvVulkan,
        Backend::Nvptx,
        Backend::AmdGcn(AmdArch::gfx1151()),
    ]
}

fn target(backend: Backend) -> Target {
    Target::Gpu {
        backend,
        caps: match backend {
            Backend::SpirvVulkan => poot_test_util::device_caps::wgpu_rdna3_igpu(),
            Backend::Nvptx => DeviceCaps::ptx_default(),
            Backend::AmdGcn(_) => DeviceCaps::rocm_default(),
        },
    }
}

/// The rows of the prefill shape these rows pin to the grouped tiling; every fewer is a decode shape.
const PREFILL_ROWS: usize = 160;

/// The schedule a row of `m` rows tests. At these dimensions (a few dozen wide) the cost model plans every row count
/// as the Gemv, so a row about the Gemv or about the tiling of the rows grouped by expert names it
/// (`CompileOptions::indexed_rows_pin`); where the model's boundary lies is `indexed_rows_choice.rs`'s question.
fn schedule_for(m: usize) -> IndexedRows {
    if m >= PREFILL_ROWS {
        IndexedRows::Grouped
    } else {
        IndexedRows::Gemv
    }
}

fn options() -> CompileOptions {
    CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact)
}

/// The options with every indexed contraction pinned to `rows`.
fn pinned(rows: IndexedRows) -> CompileOptions {
    CompileOptions {
        indexed_rows_pin: Some(rows),
        ..options()
    }
}

/// `g` compiled for `backend` through the full pipeline, its indexed contraction pinned to `rows`.
fn program(g: &Graph, backend: Backend, rows: IndexedRows) -> Program {
    compile(g, &target(backend), &pinned(rows)).expect("the graph compiles")
}

/// `IndexedMatMul(x [m, K], w [E, K, N], ids [m])`, all f32; with `gate`, the product times `gate[m]` (`[m, 1]`
/// after a reshape), the routed gate weighting.
fn indexed(m: usize, gate: bool) -> Graph {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![m, K])).unwrap();
    let w = b
        .constant("w", TensorType::f32(vec![EXPERTS, K, N]))
        .unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![m], DType::I32),
            poot_graph_ir::IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let mut out = b.indexed_matmul(x, w, ids).unwrap();
    if gate {
        let gate = b.constant("gate", TensorType::f32(vec![m])).unwrap();
        out = b
            .binary(
                ElementwiseBinOp::Mul,
                out,
                b.reshape(gate, vec![m, 1]).unwrap(),
            )
            .unwrap();
    }
    b.finish(out).unwrap()
}

fn is_indexed_head(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::IndexedMatMul { .. }
            | OpKind::ContractionEpilogue {
                head: ContractionHead::Indexed { .. },
                ..
            }
    )
}

fn count(program: &Program, want: impl Fn(&OpKind) -> bool) -> usize {
    program.planned().filter(|(eqn, _)| want(&eqn.op)).count()
}

/// The indexed contraction request behind the program's one indexed equation.
fn indexed_request(program: &Program) -> &IndexedContraction {
    let (eqn, _) = program
        .planned()
        .find(|(eqn, _)| is_indexed_head(&eqn.op))
        .expect("the indexed equation is planned");
    match program.kernel_choice(eqn) {
        KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Indexed(request))) => {
            request
        }
        other => panic!("expected a generated indexed contraction, got {other:?}"),
    }
}

/// SC-003: an indexed contraction pinned to the Gemv (`M = 5`) plans `Schedule::Gemv` over the per-row ids on wgpu,
/// ROCm and PTX, and one pinned to the grouping (`M = 160`) the register-tiled schedule (exact operands) over the rows
/// grouped by expert: one `ExpertGroup` whose block is the tiling's tile rows, and the grid's rows its padded
/// positions (POOT-1451).
///
/// Mutation: restore the `SpirvVulkan`-only condition on the Gemv choice (`indexed_gemv_in` gated on the backend);
/// ROCm and PTX plan the register-tiled schedule at `M = 5` and the decode row goes red.
#[test]
fn decode_shape_plans_the_gemv_on_every_backend_and_prefill_the_register_tiled_grouped_rows() {
    for backend in backends() {
        for (m, gemv) in [(5, true), (160, false)] {
            let label = format!("{backend:?} M={m}");
            let program = program(&indexed(m, false), backend, schedule_for(m));
            let request = indexed_request(&program);
            let groupings: Vec<usize> = program
                .planned()
                .filter_map(|(eqn, _)| match eqn.op {
                    OpKind::ExpertGroup { block, .. } => Some(block),
                    _ => None,
                })
                .collect();
            let rows = match request.schedule {
                Schedule::Gemv { .. } => {
                    assert!(gemv && groupings.is_empty(), "{label}: {groupings:?}");
                    m
                }
                Schedule::RegisterTiled { .. } => {
                    let block = request.schedule.output_tile().unwrap().0;
                    assert!(!gemv && groupings == [block], "{label}: {groupings:?}");
                    poot_graph_ir::ExpertGrouping {
                        rows: m,
                        experts: EXPERTS,
                        block,
                    }
                    .positions()
                }
                Schedule::FragmentTiled { .. } => panic!("{label}: exact operands tile scalar"),
            };
            // `[K, N, M, x_groups, tile_offset, E]`: the shapes the shape-generic body reads, `M` the grid's rows.
            assert_eq!(
                [&request.meta[..3], &request.meta[5..6]].concat(),
                [K as u32, N as u32, rows as u32, EXPERTS as u32],
                "{label}"
            );
        }
    }
}

/// SC-005 (plan half): the routed gate weighting compiles to exactly one `ContractionEpilogue { head: Indexed }`,
/// with no standalone `IndexedMatMul` or `Mul` left, and its request carries the epilogue.
///
/// Mutation: remove the `IndexedMatMul` arm of `epilogue_head`; the fused count falls to zero and this row goes red.
#[test]
fn routed_gate_weighting_compiles_to_one_indexed_contraction_epilogue() {
    for backend in backends() {
        for m in [5, 160] {
            let label = format!("{backend:?} M={m}");
            let g = indexed(m, true);
            let fused = program(&g, backend, schedule_for(m));
            assert_eq!(
                count(&fused, |op| matches!(
                    op,
                    OpKind::ContractionEpilogue {
                        head: ContractionHead::Indexed { .. },
                        ..
                    }
                )),
                1,
                "{label}"
            );
            assert_eq!(
                count(&fused, |op| matches!(op, OpKind::IndexedMatMul { .. })),
                0,
                "{label}"
            );
            assert_eq!(
                count(&fused, |op| matches!(
                    op,
                    OpKind::Binary(ElementwiseBinOp::Mul)
                )),
                0,
                "{label}"
            );
            assert!(indexed_request(&fused).epilogue.is_some(), "{label}");
        }
    }
}

/// An F32 id operand never reaches the planner: inference admits an I32 id only, with a typed `DtypeOp` error.
///
/// Mutation: admit `F32` in `check_index_dtype` (`op/infer.rs`); the F32 id infers and this row goes red.
#[test]
fn an_f32_id_operand_is_refused_by_inference() {
    let error = OpKind::indexed_matmul()
        .infer(&[
            TensorType::f32(vec![5, K]),
            TensorType::f32(vec![EXPERTS, K, N]),
            TensorType::f32(vec![5]),
        ])
        .expect_err("an F32 id operand must be refused");
    assert!(
        matches!(
            error,
            poot_graph_ir::ShapeError::DtypeOp {
                op: "IndexedMatMul",
                dtype: DType::F32
            }
        ),
        "{error:?}"
    );
}

/// The checkpoint-order spelling: `indexed_matmul(x, transpose(w_enk, [0, 2, 1]), ids)` with `w_enk` `[E, N, K]`.
/// With `second_consumer`, the transposed value is also read by a `Gather` (a `LayoutDemand::Dense` consumer that
/// cannot read a strided view) and its sum is added to the product.
fn checkpoint_order(m: usize, second_consumer: bool) -> Graph {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![m, K])).unwrap();
    let w = b
        .constant("w", TensorType::f32(vec![EXPERTS, N, K]))
        .unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![m], DType::I32),
            poot_graph_ir::IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let w_ekn = b.transpose(w, vec![0, 2, 1]).unwrap();
    let out = b.indexed_matmul(x, w_ekn, ids).unwrap();
    if second_consumer {
        let gathered = b.gather(w_ekn, 0, ids).unwrap();
        let sum = |t, axis, keepdim| b.reduce(RedOp::Sum, t, axis, keepdim).unwrap();
        let per_row = sum(sum(gathered, 2, false), 1, false);
        let total = b.reshape(sum(per_row, 0, true), vec![1, 1]).unwrap();
        let joined = b.binary(ElementwiseBinOp::Add, out, total).unwrap();
        return b.finish(joined).unwrap();
    }
    b.finish(out).unwrap()
}

/// The `Transpose` equations that launch a kernel: one that planned as a view moves no data.
fn transposes(program: &Program) -> usize {
    program
        .planned()
        .filter(|(eqn, plan)| {
            matches!(eqn.op, OpKind::Transpose { .. }) && matches!(plan, Plan::Dispatches(_))
        })
        .count()
}

/// POOT-646 SC-002: the checkpoint-order program plans one indexed contraction reading the stored `[E, N, K]`
/// weight (`WeightLayout::Nk`) and no `transpose` dispatch, on every backend, at the Gemv and the register-tiled shapes.
///
/// Mutation: drop the indexed arm of `moe::layout_demand`; the `Transpose` is materialized, a
/// `transpose` dispatch appears, the request reads `Kn` and this row goes red.
#[test]
fn checkpoint_order_experts_plan_one_contraction_and_no_transpose() {
    for backend in backends() {
        for m in [1, 5, 160] {
            let label = format!("{backend:?} M={m}");
            let program = program(&checkpoint_order(m, false), backend, schedule_for(m));
            assert_eq!(count(&program, is_indexed_head), 1, "{label}");
            assert_eq!(transposes(&program), 0, "{label}: a transpose dispatch ran");
            assert_eq!(
                indexed_request(&program).layout,
                WeightLayout::Nk,
                "{label}"
            );
        }
    }
}

/// POOT-646 guard: a transposed weight another `LayoutDemand::Dense` consumer also reads is a real value, so the
/// `Transpose` stays materialized and the contraction reads the plain `[E, K, N]` result of it.
///
/// Mutation: in `compute_views`, promote when `any` reader's demand is not `Dense` instead of `all`; the `Transpose`
/// becomes a view the `Gather` then reads as a plain buffer, the `Transpose` dispatch disappears and this row
/// goes red.
#[test]
fn a_transposed_weight_with_a_second_consumer_keeps_its_transpose() {
    for backend in backends() {
        let program = program(&checkpoint_order(5, true), backend, IndexedRows::Gemv);
        assert_eq!(transposes(&program), 1, "{backend:?}");
        assert_eq!(
            indexed_request(&program).layout,
            WeightLayout::Kn,
            "{backend:?}"
        );
    }
}

/// POOT-646 SC-003: the `[E, K, N]` orientation (no transpose, the gpt-oss layout) plans `WeightLayout::Kn`.
///
/// Mutation: force `WeightLayout::Nk` for every indexed contraction in `weight_layout` (`planner/moe.rs`).
#[test]
fn the_ekn_orientation_plans_the_plain_layout() {
    for backend in backends() {
        for m in [1, 5, 160] {
            let program = program(&indexed(m, false), backend, schedule_for(m));
            assert_eq!(
                indexed_request(&program).layout,
                WeightLayout::Kn,
                "{backend:?} M={m}"
            );
        }
    }
}

/// POOT-1576 SC-b5: a weight view the indexed contraction cannot read is copied, never refused and never read as if
/// it were a plain or a transposed stack. A `slice` of the stored `[E, N, K + 3]` weight before the transpose has
/// different strides than the exact `[E, N, K]` transpose, so `IndexedWeight` does not admit it: the slice is a
/// view and the transpose is one copy that reads the stored weight through both, and the contraction reads the
/// plain `[E, K, N]` result of it.
///
/// Mutation: drop the `admits` test from the bar loop (`compute_views`); the transpose stays a view the
/// contraction cannot read and `compile` fails with the invariant's `OperandLayout` refusal.
#[test]
fn an_unreadable_weight_view_is_copied_not_refused() {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![5, K])).unwrap();
    let w = b
        .constant("w", TensorType::f32(vec![EXPERTS, N, K + 3]))
        .unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![5], DType::I32),
            poot_graph_ir::IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let sliced = b.slice(w, 2, 0, K).unwrap();
    let out = b
        .indexed_matmul(x, b.transpose(sliced, vec![0, 2, 1]).unwrap(), ids)
        .unwrap();
    let g = b.finish(out).unwrap();
    for backend in backends() {
        let program = compile(&g, &target(backend), &options())
            .unwrap_or_else(|error| panic!("{backend:?}: the weight view is copied: {error:?}"));
        assert_eq!(
            transposes(&program),
            1,
            "{backend:?}: one copy materializes the weight"
        );
        let slices = program
            .planned()
            .filter(|(eqn, plan)| {
                matches!(eqn.op, OpKind::Slice { .. }) && matches!(plan, Plan::Dispatches(_))
            })
            .count();
        assert_eq!(slices, 0, "{backend:?}: the slice under the copy is a view");
        assert_eq!(
            indexed_request(&program).layout,
            WeightLayout::Kn,
            "{backend:?}"
        );
    }
}

/// POOT-646: the routed gate weighting fuses into one `ContractionEpilogue { head: Indexed }` that reads the
/// checkpoint-order `[E, N, K]` weight in place: no `transpose` dispatch, and the request's layout is `Nk`.
///
/// Mutation: drop the `ContractionEpilogue` arm of `moe::layout_demand`; the `Transpose` is
/// materialized and this row goes red.
#[test]
fn a_checkpoint_order_weight_under_the_gate_epilogue_plans_no_transpose() {
    for backend in backends() {
        for m in [5, 160] {
            let b = Builder::for_tests();
            let x = b.constant("x", TensorType::f32(vec![m, K])).unwrap();
            let w = b
                .constant("w", TensorType::f32(vec![EXPERTS, N, K]))
                .unwrap();
            let ids = b
                .constant_ranged(
                    "ids",
                    TensorType::new(vec![m], DType::I32),
                    poot_graph_ir::IndexRange::below(EXPERTS).unwrap(),
                )
                .unwrap();
            let gate = b.constant("gate", TensorType::f32(vec![m])).unwrap();
            let product = b
                .indexed_matmul(x, b.transpose(w, vec![0, 2, 1]).unwrap(), ids)
                .unwrap();
            let out = b
                .binary(
                    ElementwiseBinOp::Mul,
                    product,
                    b.reshape(gate, vec![m, 1]).unwrap(),
                )
                .unwrap();
            let program = program(&b.finish(out).unwrap(), backend, schedule_for(m));
            let label = format!("{backend:?} M={m}");
            assert_eq!(
                count(&program, |op| matches!(
                    op,
                    OpKind::ContractionEpilogue {
                        head: ContractionHead::Indexed { .. },
                        ..
                    }
                )),
                1,
                "{label}"
            );
            assert_eq!(transposes(&program), 0, "{label}: a transpose dispatch ran");
            let request = indexed_request(&program);
            assert_eq!(request.layout, WeightLayout::Nk, "{label}");
            assert!(request.epilogue.is_some(), "{label}");
        }
    }
}

/// POOT-1028: `IndexedMatMul(x, w, ids)` over a BF16 const expert stack (`[E, K, N]`, or the checkpoint's
/// `[E, N, K]` behind a `Transpose`), optionally under the routed gate weighting. The activation, ids and output
/// stay f32: only the stack is BF16, which is how a BF16 checkpoint loads.
fn bf16_experts(m: usize, checkpoint_order: bool, gate: bool) -> Graph {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![m, K])).unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![m], DType::I32),
            poot_graph_ir::IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let w = if checkpoint_order {
        let w = b
            .constant("w", TensorType::new(vec![EXPERTS, N, K], DType::BF16))
            .unwrap();
        b.transpose(w, vec![0, 2, 1]).unwrap()
    } else {
        b.constant("w", TensorType::new(vec![EXPERTS, K, N], DType::BF16))
            .unwrap()
    };
    let mut out = b.indexed_matmul(x, w, ids).unwrap();
    if gate {
        let gate = b.constant("gate", TensorType::f32(vec![m])).unwrap();
        out = b
            .binary(
                ElementwiseBinOp::Mul,
                out,
                b.reshape(gate, vec![m, 1]).unwrap(),
            )
            .unwrap();
    }
    b.finish(out).unwrap()
}

/// POOT-1028: a BF16 expert stack plans one indexed contraction that reads it as packed BF16 lanes, on every
/// backend, at the Gemv and the register-tiled shapes, in both orientations and under the gate epilogue, and the stack's
/// buffer is the packed lane the request reads: no f32 copy of the stack and no `Cast` over it exists. The
/// checkpoint-order spelling still plans no `transpose` dispatch (the const is packed through its view).
///
/// Mutations: restore the all-f32 operand check in `indexed_matmul_lowers` (`predicates.rs`) and every row is
/// refused (`Refused { op: IndexedMatMul, dtypes: [F32, BF16, I32], missing: DtypeLowering }`); drop the indexed
/// arm of `packed_bf16_reader` (`dtype_widen.rs`) and the AMD and NVPTX consts upload native BF16, which
/// `check_param_elements` refuses against the packed-lane body.
#[test]
fn a_bf16_expert_stack_plans_the_packed_lane_without_a_widened_copy() {
    for backend in backends() {
        for m in [1, 5, 160] {
            for (checkpoint_order, gate) in
                [(false, false), (true, false), (true, true), (false, true)]
            {
                let label = format!("{backend:?} M={m} nk={checkpoint_order} gate={gate}");
                let program = program(
                    &bf16_experts(m, checkpoint_order, gate),
                    backend,
                    schedule_for(m),
                );
                assert_eq!(count(&program, is_indexed_head), 1, "{label}");
                assert_eq!(transposes(&program), 0, "{label}: a transpose dispatch ran");
                assert_eq!(
                    count(&program, |op| matches!(op, OpKind::Cast { .. })),
                    0,
                    "{label}: the stack was widened by a cast"
                );
                let request = indexed_request(&program);
                assert_eq!(request.weight, BufferStorage::bf16_packed(), "{label}");
                assert_eq!(
                    request.layout,
                    if checkpoint_order {
                        WeightLayout::Nk
                    } else {
                        WeightLayout::Kn
                    },
                    "{label}"
                );
                assert_eq!(request.epilogue.is_some(), gate, "{label}");
                let graph = program.graph();
                let stack = graph
                    .consts()
                    .iter()
                    .copied()
                    .find(|&id| graph.meta(id).name().as_deref() == Some("w"))
                    .expect("the expert stack is a const");
                assert_eq!(
                    program.storage().storage(stack).buffer_storage(),
                    BufferStorage::bf16_packed(),
                    "{label}: the stack's buffer is not the packed BF16 lane"
                );
            }
        }
    }
}

/// POOT-1028: a BF16 stack that is not a const has no packed upload lane, so it is refused with the typed
/// `DtypeLowering` rather than read as packed words from a native buffer.
///
/// Mutation: accept any BF16 weight in `indexed_matmul_lowers` (drop the `Storage::Const` check); the program
/// compiles and this row goes red.
#[test]
fn a_computed_bf16_expert_stack_is_refused() {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![5, K])).unwrap();
    let w = b
        .constant("w", TensorType::f32(vec![EXPERTS, K, N]))
        .unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![5], DType::I32),
            poot_graph_ir::IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let out = b
        .indexed_matmul(x, b.cast(w, DType::BF16).unwrap(), ids)
        .unwrap();
    let g = b.finish(out).unwrap();
    for backend in backends() {
        let error = compile(&g, &target(backend), &options())
            .err()
            .unwrap_or_else(|| panic!("{backend:?}: a computed BF16 stack must be refused"));
        assert!(
            format!("{error:?}").contains("DtypeLowering"),
            "{backend:?}: {error:?}"
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum SecondReader {
    Reduce,
    Cast,
    Binary,
    Fused,
}

/// POOT-1028: the BF16 `[E, N, K]` const behind a `Transpose` that the indexed contraction shares with a second
/// reader (a last-axis `Reduce`, or a `Cast` to f32 feeding one). That reader reads a plain buffer, so the
/// `Transpose` is not a view: the stack the contraction would read is a computed BF16 value with no packed upload
/// lane.
fn bf16_checkpoint_order_shared(reader: SecondReader) -> Graph {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![5, K])).unwrap();
    let w = b
        .constant("w", TensorType::new(vec![EXPERTS, N, K], DType::BF16))
        .unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![5], DType::I32),
            poot_graph_ir::IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let w_ekn = b.transpose(w, vec![0, 2, 1]).unwrap();
    let out = b.indexed_matmul(x, w_ekn, ids).unwrap();
    let shared = match reader {
        SecondReader::Reduce => w_ekn,
        SecondReader::Cast => b.cast(w_ekn, DType::F32).unwrap(),
        // A pointwise reader: the view promotion would accept it were the dtype not a gate.
        // A cast and an elementwise step over it fuse into one region that widens its BF16 input in-register,
        // reading it flat: the one reader that would take a BF16 view without refusing it.
        SecondReader::Fused => {
            let other = b
                .constant("other", TensorType::f32(vec![EXPERTS, K, N]))
                .unwrap();
            b.binary(
                ElementwiseBinOp::Mul,
                b.cast(w_ekn, DType::F32).unwrap(),
                other,
            )
            .unwrap()
        }
        SecondReader::Binary => {
            let other = b
                .constant("other", TensorType::new(vec![EXPERTS, K, N], DType::BF16))
                .unwrap();
            b.cast(
                b.binary(ElementwiseBinOp::Add, w_ekn, other).unwrap(),
                DType::F32,
            )
            .unwrap()
        }
    };
    let sum = |t, axis, keepdim| b.reduce(RedOp::Sum, t, axis, keepdim).unwrap();
    let per_expert = sum(sum(shared, 2, false), 1, false);
    let total = b.reshape(sum(per_expert, 0, true), vec![1, 1]).unwrap();
    // The `Reduce` form sums BF16; widen its scalar for the join with the f32 product.
    let total = match reader {
        SecondReader::Reduce => b.cast(total, DType::F32).unwrap(),
        SecondReader::Cast | SecondReader::Binary | SecondReader::Fused => total,
    };
    let joined = b.binary(ElementwiseBinOp::Add, out, total).unwrap();
    b.finish(joined).unwrap()
}

/// POOT-1028: a BF16 checkpoint-order stack whose `Transpose` another reader also reads is refused with the typed
/// `DtypeLowering` at the `IndexedMatMul`, identically on wgpu, ROCm and PTX: the transposed value is a materialized BF16 buffer, never a
/// const or a promoted view of one.
///
/// Mutation: force the BF16 admission in `compute_views` (`predicates.rs`) to `true`; the `Binary` reader's
/// `Transpose` becomes a view, the contraction plans, and the refusal moves to the `Binary` (wgpu) or the fused
/// epilogue (ROCm, PTX): the `Binary` rows go red. The other readers read flat (`Dense`), so they never promote
/// the view and stay green.
#[test]
fn a_bf16_stack_transpose_with_a_second_reader_is_refused_on_every_backend() {
    for reader in [
        SecondReader::Reduce,
        SecondReader::Cast,
        SecondReader::Binary,
        SecondReader::Fused,
    ] {
        let g = bf16_checkpoint_order_shared(reader);
        for backend in backends() {
            let error = compile(&g, &target(backend), &options())
                .err()
                .unwrap_or_else(|| {
                    panic!("{backend:?} {reader:?}: a shared BF16 transpose must be refused")
                });
            // The contraction itself is the refused equation: its weight is neither a const nor a promoted view.
            let error = format!("{error:?}");
            assert!(
                error.contains("op: IndexedMatMul") && error.contains("DtypeLowering"),
                "{backend:?} {reader:?}: {error}"
            );
        }
    }
}

/// POOT-1028: an F16 expert stack has no indexed lowering and is refused `DtypeLowering` on every backend.
///
/// Mutation: admit `DType::F16` in `indexed_matmul_lowers` and map it to `BufferStorage::f16_packed()` in
/// `plan_indexed`; the generator refuses it with `Unsupported` instead, and the row goes red.
#[test]
fn an_f16_expert_stack_is_refused() {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![5, K])).unwrap();
    let w = b
        .constant("w", TensorType::new(vec![EXPERTS, K, N], DType::F16))
        .unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![5], DType::I32),
            poot_graph_ir::IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let out = b.indexed_matmul(x, w, ids).unwrap();
    let g = b.finish(out).unwrap();
    for backend in backends() {
        let error = compile(&g, &target(backend), &options())
            .err()
            .unwrap_or_else(|| panic!("{backend:?}: an F16 stack must be refused"));
        assert!(
            format!("{error:?}").contains("DtypeLowering"),
            "{backend:?}: {error:?}"
        );
    }
}

/// POOT-1758 SC-001 (plan half): for `M = 10,240, E = 512, block = 32`, `OpKind::ExpertGroup`
/// lowers to a 3-dispatch multi-workgroup pipeline (`Histogram` -> `Prefix` -> `Scatter`) with
/// `grid.x >= 10` workgroups (`40` workgroups of `256` lanes) and two `i32` scratch buffers
/// (`40 * 513` counts + `41 * 513 + 1` offsets). For `M = 256 < 512`, it stays on the single-WG path.
#[test]
fn sc001_expert_group_plans_multi_workgroup_for_large_m_and_single_for_small_m() {
    for backend in backends() {
        // Large M = 10,240, E = 512, block = 32 -> 3-dispatch parallel plan with 40 workgroups.
        let b = Builder::for_tests();
        let ids = b
            .constant("ids", TensorType::new(vec![10_240], DType::I32))
            .unwrap();
        let out = b.expert_group(ids, 512, 32).unwrap();
        let g = b.finish(out).unwrap();
        let compiled = compile(&g, &target(backend), &options()).unwrap();
        let (_, plan) = compiled
            .planned()
            .find(|(eqn, _)| matches!(eqn.op, OpKind::ExpertGroup { .. }))
            .expect("ExpertGroup equation");
        let Plan::Dispatches(dispatches) = plan else {
            panic!("{backend:?}: expected Dispatches plan");
        };
        assert_eq!(dispatches.len(), 3, "{backend:?}: 3-stage pipeline");
        assert_eq!(dispatches.scratch().len(), 2, "{backend:?}: 2 scratch bufs");
        assert_eq!(dispatches.scratch()[0].elems(), 40 * 513);
        assert_eq!(dispatches.scratch()[1].elems(), 41 * 513 + 1);
        let hist_wg = dispatches[0].body().workgroup_size[0];
        let hist_groups = dispatches[0].launch().grid[0] / hist_wg;
        let scatter_wg = dispatches[2].body().workgroup_size[0];
        let scatter_groups = dispatches[2].launch().grid[0] / scatter_wg;
        assert_eq!(hist_wg, 256);
        assert_eq!(scatter_wg, 256);
        assert!(
            hist_groups >= 10 && hist_groups == 40,
            "{backend:?}: expected 40 hist groups >= 10, got {hist_groups}"
        );
        assert_eq!(scatter_groups, 40, "{backend:?}: scatter groups");

        // Small M = 256 < 512 -> single-workgroup plan with zero scratch.
        let b_small = Builder::for_tests();
        let ids_small = b_small
            .constant("ids", TensorType::new(vec![256], DType::I32))
            .unwrap();
        let out_small = b_small.expert_group(ids_small, 512, 32).unwrap();
        let g_small = b_small.finish(out_small).unwrap();
        let compiled_small = compile(&g_small, &target(backend), &options()).unwrap();
        let (_, small_plan) = compiled_small
            .planned()
            .find(|(eqn, _)| matches!(eqn.op, OpKind::ExpertGroup { .. }))
            .expect("small ExpertGroup equation");
        let Plan::Dispatches(small_dispatches) = small_plan else {
            panic!("{backend:?}: expected small Dispatches plan");
        };
        assert_eq!(small_dispatches.len(), 1, "{backend:?}: single dispatch");
        assert!(small_dispatches.scratch().is_empty());
        assert_eq!(
            small_dispatches[0].launch().grid[0] / small_dispatches[0].body().workgroup_size[0],
            1
        );
    }
}

/// POOT-1758: large (`>= 1M` elements) elementwise and movement ops widen from `workgroup_x = 64`
/// to `256` (within `caps.max_workgroup_size[0]` / `max_workgroup_invocations`), and proven-aligned
/// 32-bit contiguous/broadcast/transpose/gather ops lower to 4-element `VectorLoad`/`VectorStore`.
#[test]
fn large_elementwise_and_movement_widen_to_256_and_vectorize_when_aligned() {
    use poot_kernel_ir::{Rvalue, Statement};

    let has_vec_ops = |body: &poot_kernel_ir::Body| {
        let mut load = false;
        let mut store = false;
        for stmt in body.blocks.iter().flat_map(|b| &b.statements) {
            if matches!(stmt, Statement::Assign(_, Rvalue::VectorLoad { .. })) {
                load = true;
            }
            if matches!(stmt, Statement::VectorStore { .. }) {
                store = true;
            }
        }
        (load, store)
    };

    for backend in backends() {
        // 1. Large aligned Binary(Mul) with inner broadcast [1024, 1024] * [1024, 1].
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![1024, 1024])).unwrap();
        let w = b.constant("w", TensorType::f32(vec![1024, 1])).unwrap();
        let y = b.binary(ElementwiseBinOp::Mul, x, w).unwrap();
        let g = b.finish(y).unwrap();
        let compiled = compile(&g, &target(backend), &options()).unwrap();
        let (_, plan) = compiled.planned().last().unwrap();
        let Plan::Dispatches(d) = plan else { panic!() };
        assert_eq!(d[0].body().workgroup_size[0], 256, "{backend:?} mul wg");
        assert_eq!(
            d[0].launch().grid[0],
            1024 * 1024 / 4,
            "{backend:?} mul vec4 grid"
        );
        assert_eq!(
            has_vec_ops(d[0].body()),
            (true, true),
            "{backend:?} mul vec4 ops"
        );

        // 2. Large non-vec4 Unary(Exp) over [1024, 1024]: scalar, still widened to workgroup_x = 256.
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![1024, 1024])).unwrap();
        let y = b.unary(poot_graph_ir::ElementwiseUnOp::Exp, x).unwrap();
        let g = b.finish(y).unwrap();
        let compiled = compile(&g, &target(backend), &options()).unwrap();
        let (_, plan) = compiled.planned().last().unwrap();
        let Plan::Dispatches(d) = plan else { panic!() };
        assert_eq!(d[0].body().workgroup_size[0], 256, "{backend:?} exp wg");
        assert_eq!(
            d[0].launch().grid[0],
            1024 * 1024,
            "{backend:?} exp scalar grid"
        );
        assert_eq!(has_vec_ops(d[0].body()), (false, false));

        // 3. Large aligned Transpose [256, 4, 1024] -> [4, 256, 1024] (pinned output materializes).
        let b = Builder::for_tests();
        let x = b
            .constant("x", TensorType::f32(vec![256, 4, 1024]))
            .unwrap();
        let y = b.transpose(x, vec![1, 0, 2]).unwrap();
        let g = b.finish(y).unwrap();
        let compiled = compile(&g, &target(backend), &options()).unwrap();
        let (_, plan) = compiled.planned().last().unwrap();
        let Plan::Dispatches(d) = plan else { panic!() };
        assert_eq!(
            d[0].body().workgroup_size[0],
            256,
            "{backend:?} transpose wg"
        );
        assert_eq!(d[0].launch().grid[0], 256 * 4 * 1024 / 4);
        assert_eq!(has_vec_ops(d[0].body()), (true, true));

        // 4. Small tensor [4, 256] stays scalar workgroup_x = 64.
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![4, 256])).unwrap();
        let y = b.binary(ElementwiseBinOp::Add, x, x).unwrap();
        let g = b.finish(y).unwrap();
        let compiled = compile(&g, &target(backend), &options()).unwrap();
        let (_, plan) = compiled.planned().last().unwrap();
        let Plan::Dispatches(d) = plan else { panic!() };
        assert_eq!(
            d[0].body().workgroup_size[0],
            64,
            "{backend:?} small stays 64"
        );
        assert_eq!(has_vec_ops(d[0].body()), (false, false));
    }

    // 5. Device with max_workgroup_size[0] = 64 never exceeds its workgroup cap.
    let mut narrow_caps = poot_test_util::device_caps::default_caps_for(Backend::Nvptx);
    narrow_caps.max_workgroup_size[0] = 64;
    narrow_caps.max_workgroup_invocations = 64;
    let narrow_target = Target::Gpu {
        backend: Backend::Nvptx,
        caps: narrow_caps,
    };
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![1024, 1024])).unwrap();
    let y = b.binary(ElementwiseBinOp::Add, x, x).unwrap();
    let g = b.finish(y).unwrap();
    let compiled = compile(&g, &narrow_target, &options()).unwrap();
    let (_, plan) = compiled.planned().last().unwrap();
    let Plan::Dispatches(d) = plan else { panic!() };
    assert_eq!(d[0].body().workgroup_size[0], 64);
}
