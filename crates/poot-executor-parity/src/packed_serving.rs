//! Backend-parameterized packed-serving acceptance rows for the executor contract: decode, prefill,
//! indexed MoE stacks (including split, wide 64-bit, unaligned, and grouped prefill above the Gemv
//! grid limit), quantized/dense-E4M3 row gathers, dense-activation packed loaders, and fused packed
//! Gemv heads/epilogues.
//!
//! Each backend's `tests/packed_serving.rs` opens its own [`poot_executor::Device`], constructs an
//! [`poot_executor::Engine`], and calls these shared checks alongside any backend-specific rows.

use std::collections::HashMap;
use std::sync::Arc;

use poot_eval::Value;
use poot_executor::{Executor, NoSync, StepInputs};
use poot_graph_ir::analysis::Tier2Class;
use poot_graph_ir::test_support::const_weights::ConstWeights;
use poot_graph_ir::{
    Builder, ContractionHead, ElementwiseBinOp, ElementwiseUnOp, Graph, OpKind, PackedSourceName,
    Scalar, Slot, SlotKey, StateRole, TensorType, ValueId,
};
use poot_graph_plan::staged::StagedProgram;
use poot_graph_plan::{CompileLimits, CompileOptions, IndexedRows, Target};
use poot_quant::test_support::formats::{packed_block_formats, packed_formats};
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_quant::{PackedComponentRef, PackedPayload, StoredBytes, WeightFormat};
use poot_tensor::{DType, HostTensor, HostView};

/// Packed contraction input width for the standard serving rows.
pub const K: usize = 256;
/// Packed contraction output width for the standard serving rows.
pub const OUT: usize = 8;
/// Decode steps run in the stateful decode rows.
pub const STEPS: usize = 4;

const EXPERTS: usize = 3;
const ROWS: usize = 5;
const PREFILL_ROWS: usize = 70;
const PREFILL_OUT: usize = 11;
/// 17 Q8_0 `[4096, 8192]` experts are 606 MiB of one source, past `u32::MAX` bits.
const WIDE_EXPERTS: usize = 17;
/// 17.0M outputs: past the 65,535 x 256 the packed Gemv body can address on wgpu.
const GRID_LIMIT_ROWS: usize = 4096;
const GRID_LIMIT_OUT: usize = 4160;

/// Every packed format of the shared list: block layouts and planar cells.
pub fn formats() -> Vec<WeightFormat> {
    packed_formats()
}

/// The decode column one step selects.
pub fn column(step: usize) -> usize {
    (step * 67 + 5) % K
}

/// The oracle value a one-hot contraction produces, zero sign canonicalized.
pub fn canonical(value: f32) -> u32 {
    (value + 0.0).to_bits()
}

/// Compile `graph` for `target` through the executor contract's single-device helper.
pub fn staged(target: Target, graph: &Graph) -> StagedProgram {
    staged_rows(target, graph, None, None)
}

/// [`staged`] with every per-row indexed contraction pinned to `rows` (`None`: the cost model's choice)
/// and an optional single-buffer cap for `legalize`.
fn staged_rows(
    target: Target,
    graph: &Graph,
    rows: Option<IndexedRows>,
    buffer_limit: Option<std::num::NonZeroU64>,
) -> StagedProgram {
    poot_graph_plan::test_support::compile_single(
        graph,
        target,
        &CompileOptions {
            indexed_rows_pin: rows,
            buffer_limit,
            ..CompileOptions::new(CompileLimits::STANDARD)
                .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact)
        },
    )
    .expect("compile the packed graph")
}

/// Encode `f32` values as little-endian bytes.
pub fn f32_bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Encode `i32` values as little-endian bytes.
pub fn i32_bytes(data: &[i32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Decode little-endian bytes into `f32` values.
pub fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Build a `[rows, cols]` one-hot `f32` matrix encoded as little-endian bytes.
pub fn one_hot_bytes(rows: usize, cols: usize, hot: impl Fn(usize) -> usize) -> Vec<u8> {
    let mut data = vec![0.0f32; rows * cols];
    for r in 0..rows {
        data[r * cols + hot(r)] = 1.0;
    }
    f32_bytes(&data)
}

/// A deterministic fill in `[-0.5, 0.5)` with no zero element, so a dropped term changes every output.
pub fn fill(seed: u64, count: usize) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.9 - 0.45 + 0.05
        })
        .collect()
}

/// Build [`StepInputs`] from `(key, shape, dtype, bytes)` tuples.
pub fn slot_inputs<'a>(values: &'a [(SlotKey, Vec<usize>, DType, Vec<u8>)]) -> StepInputs<'a> {
    let mut inputs = StepInputs::new();
    for (key, shape, dtype, bytes) in values {
        let elems = shape.iter().product();
        inputs.push(
            key.clone(),
            shape,
            HostView::new(*dtype, elems, bytes).unwrap(),
        );
    }
    inputs
}

/// The packed carriers of `graph`, bound as components of `owner` by the role their names carry.
pub fn carriers(graph: &Graph, owner: &Arc<PackedPayload>) -> HashMap<ValueId, Value> {
    graph
        .inputs()
        .iter()
        .filter_map(|&id| {
            let name = PackedSourceName::parse(graph.meta(id).name().as_deref()?)?;
            assert_eq!(graph.aval(id).dtype, DType::I8);
            Some((
                id,
                PackedComponentRef::new(Arc::clone(owner), name.role()).into(),
            ))
        })
        .collect()
}

/// A `WeightStore` with one packed entry per named linear carrier the graph's inputs name.
pub fn store_for(graph: &Graph, owners: &HashMap<String, Arc<PackedPayload>>) -> Arc<WeightStore> {
    let mut builder = WeightStore::builder();
    let mut seen = std::collections::HashSet::new();
    for &id in graph.inputs() {
        let Some(name) = graph
            .meta(id)
            .name()
            .as_deref()
            .and_then(PackedSourceName::parse)
        else {
            continue;
        };
        if !seen.insert(name.linear_id().to_string()) {
            continue;
        }
        if let Some(owner) = owners.get(name.linear_id()) {
            builder
                .insert(name.linear_id(), WeightEntry::Packed(Arc::clone(owner)))
                .unwrap();
            continue;
        }
        let experts: Vec<_> = (0..)
            .map_while(|expert| owners.get(&format!("{}.{expert}", name.linear_id())))
            .collect();
        assert!(
            !experts.is_empty(),
            "no payload registered for linear_id {}",
            name.linear_id()
        );
        for (expert, owner) in experts.into_iter().enumerate() {
            builder
                .insert(
                    format!("{}.{expert}", name.linear_id()),
                    WeightEntry::Packed(Arc::clone(owner)),
                )
                .unwrap();
        }
    }
    Arc::new(builder.build())
}

/// Assert that a one-hot contraction output row matches column `k` of `owner`'s oracle decode.
pub fn assert_decode_row(what: &str, owner: &PackedPayload, got: &[f32], k: usize) {
    assert_eq!(got.len(), OUT, "{what}");
    let mut row = vec![0.0f32; K];
    for (o, value) in got.iter().enumerate() {
        owner.decode_row(o, &mut row).unwrap();
        let expected = row[k];
        assert_eq!(
            canonical(*value),
            canonical(expected),
            "{what}: [{o}, k={k}] device {value} vs oracle {expected}"
        );
    }
}

/// A graph whose sole output is the named state value, to read carried state through a real step.
pub fn state_probe_graph(name: &str, aval: TensorType) -> Graph {
    let b = Builder::for_tests();
    let state = b.state_input(name, aval, StateRole::Recurrent).unwrap();
    b.finish(poot_graph_ir::Outputs::new(state).with_state(&[(state, state)]))
        .unwrap()
}

/// Decode over an explicit one-hot activation slot: `y = x @ W^T`, the `[STEPS, OUT]` cache written
/// at the `Pos` slot.
pub fn slot_decode_graph(descriptor: poot_quant::PackedWeight) -> (Graph, SlotKey, SlotKey) {
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "onehot", TensorType::f32(vec![1, K]))
        .unwrap();
    let y = poot_graph_ir::test_support::packed_graphs::packed_linear(
        &b, x, "layer", descriptor, None, None,
    )
    .unwrap();
    let pos = b
        .slot(Slot::Pos, TensorType::new(vec![], DType::I32))
        .unwrap();
    let cache = b
        .state_input(
            "decoded",
            TensorType::f32(vec![STEPS, OUT]),
            StateRole::Recurrent,
        )
        .unwrap();
    let cache_out = b.dynamic_update_slice_dyn(cache, y, pos, 0).unwrap();
    let g = b
        .finish(poot_graph_ir::Outputs::new(y).with_state(&[(cache, cache_out)]))
        .unwrap();
    let xk = g.meta(x.id()).slot_key().unwrap().clone();
    let pk = g.meta(pos.id()).slot_key().unwrap().clone();
    (g, xk, pk)
}

fn assert_claims_packed_contraction(g: &Graph) {
    assert!(
        g.eqns().iter().any(|eqn| matches!(
            eqn.op,
            OpKind::PackedContraction { .. }
                | OpKind::ContractionEpilogue {
                    head: ContractionHead::Packed { .. },
                    ..
                }
        )),
        "compile claims the packed linear"
    );
}

/// W9 decode: one decode entry stepped `STEPS` times with carried state, bit-exact against the oracle
/// decoder across every format.
pub fn assert_packed_decode_bit_exact(exec: &mut dyn Executor, target: Target) {
    for (seed, format) in formats().into_iter().enumerate() {
        let owner = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
            format,
            [OUT, K],
            seed as u64 + 11,
        ));
        let (graph, x_key, pos_key) = slot_decode_graph(owner.weight());
        let owners = HashMap::from([("layer".to_string(), Arc::clone(&owner))]);
        let store = store_for(&graph, &owners);
        let mut weights = ConstWeights::new(&store);
        let named = weights.graph(&graph);
        let program = staged(target, &named);
        assert_claims_packed_contraction(program.stages().next().unwrap().2.graph());
        let exe = exec
            .load_weights(Arc::clone(&store), Arc::new(weights.map()), None)
            .unwrap();
        let entry = exec.add_entry(exe, &program).unwrap();
        for step in 0..STEPS {
            let k = column(step);
            let values = [
                (
                    x_key.clone(),
                    vec![1, K],
                    DType::F32,
                    one_hot_bytes(1, K, |_| k),
                ),
                (
                    pos_key.clone(),
                    vec![],
                    DType::I32,
                    i32_bytes(&[step as i32]),
                ),
            ];
            let inputs = slot_inputs(&values);
            let bytes = exec
                .step(exe, entry, &inputs, &mut NoSync)
                .unwrap_or_else(|e| panic!("{format:?} step {step}: {e}"))
                .read()
                .unwrap();
            assert_decode_row(
                &format!("{format:?} step {step}"),
                &owner,
                &bytes_to_f32(&bytes),
                k,
            );
        }
        exec.remove_entry(exe, entry).unwrap();

        let probe_graph = state_probe_graph("decoded", TensorType::f32(vec![STEPS, OUT]));
        let probe_entry = exec.add_entry(exe, &staged(target, &probe_graph)).unwrap();
        let cache = bytes_to_f32(
            &exec
                .step(exe, probe_entry, &StepInputs::new(), &mut NoSync)
                .unwrap()
                .read()
                .unwrap(),
        );
        for step in 0..STEPS {
            assert_decode_row(
                &format!("{format:?} carried row {step}"),
                &owner,
                &cache[step * OUT..(step + 1) * OUT],
                column(step),
            );
        }
        exec.remove_entry(exe, probe_entry).unwrap();
        exec.unload(exe).unwrap();
    }
}

/// W9 prefill: an identity activation decodes the whole weight in one forward, bit-exact per element
/// for both the output and the carried state.
pub fn assert_packed_prefill_bit_exact(exec: &mut dyn Executor, target: Target) {
    for (seed, format) in formats().into_iter().enumerate() {
        let owner = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
            format,
            [OUT, K],
            seed as u64 + 29,
        ));
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "onehot", TensorType::f32(vec![K, K]))
            .unwrap();
        let y = poot_graph_ir::test_support::packed_graphs::packed_linear(
            &b,
            x,
            "layer",
            owner.weight(),
            None,
            None,
        )
        .unwrap();
        let cache = b
            .state_input(
                "decoded",
                TensorType::f32(vec![K, OUT]),
                StateRole::Recurrent,
            )
            .unwrap();
        let cache_out = b.dynamic_update_slice(cache, y, 0, 0).unwrap();
        let graph = b
            .finish(poot_graph_ir::Outputs::new(y).with_state(&[(cache, cache_out)]))
            .unwrap();
        let x_key = graph.meta(x.id()).slot_key().unwrap().clone();

        let owners = HashMap::from([("layer".to_string(), Arc::clone(&owner))]);
        let store = store_for(&graph, &owners);
        let mut weights = ConstWeights::new(&store);
        let named = weights.graph(&graph);
        let program = staged(target, &named);
        assert_claims_packed_contraction(program.stages().next().unwrap().2.graph());
        let exe = exec
            .load_weights(Arc::clone(&store), Arc::new(weights.map()), None)
            .unwrap();
        let entry = exec.add_entry(exe, &program).unwrap();
        let values = [(x_key, vec![K, K], DType::F32, one_hot_bytes(K, K, |r| r))];
        let inputs = slot_inputs(&values);
        let y_bytes = exec
            .step(exe, entry, &inputs, &mut NoSync)
            .unwrap_or_else(|e| panic!("{format:?} prefill: {e}"))
            .read()
            .unwrap();
        let y_data = bytes_to_f32(&y_bytes);
        exec.remove_entry(exe, entry).unwrap();

        let probe_graph = state_probe_graph("decoded", TensorType::f32(vec![K, OUT]));
        let probe_entry = exec.add_entry(exe, &staged(target, &probe_graph)).unwrap();
        let cache = bytes_to_f32(
            &exec
                .step(exe, probe_entry, &StepInputs::new(), &mut NoSync)
                .unwrap()
                .read()
                .unwrap(),
        );
        for r in 0..K {
            let row = &y_data[r * OUT..(r + 1) * OUT];
            assert_decode_row(&format!("{format:?} row {r}"), &owner, row, r);
            let carried = &cache[r * OUT..(r + 1) * OUT];
            assert_decode_row(&format!("{format:?} carried {r}"), &owner, carried, r);
        }
        exec.remove_entry(exe, probe_entry).unwrap();
        exec.unload(exe).unwrap();
    }
}

fn interleaved(m: usize) -> usize {
    (m * 2 + 1) % EXPERTS
}

fn gapped(m: usize) -> usize {
    if m % 64 < 32 {
        [2, 0, 2, 0, 0, 2, 2, 0][m % 8]
    } else {
        interleaved(m)
    }
}

fn across_the_wide_table(m: usize) -> usize {
    [0, WIDE_EXPERTS / 2, WIDE_EXPERTS - 1][m]
}

fn column_of(m: usize, k: usize) -> usize {
    (m * 67 + 5) % k
}

fn decoded_rows(owner: &PackedPayload) -> Vec<f32> {
    let [out, k] = owner.weight().shape();
    let mut decoded = vec![0.0f32; out * k];
    for (o, row) in decoded.chunks_mut(k).enumerate() {
        owner.decode_row(o, row).unwrap();
    }
    decoded
}

fn assert_indexed_row(what: &str, decoded: &[f32], k: usize, got: &[f32], column: usize) {
    assert_eq!(got.len() * k, decoded.len(), "{what}");
    for (o, value) in got.iter().enumerate() {
        let want = decoded[o * k + column];
        assert_eq!(
            canonical(*value),
            canonical(want),
            "{what}: [{o}, k={column}] device {value} vs oracle {want}"
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StackBuffers {
    One,
    Split,
}

impl StackBuffers {
    fn buffer_limit(self, descriptor: poot_quant::PackedWeight) -> Option<std::num::NonZeroU64> {
        match self {
            Self::One => None,
            Self::Split => {
                let slab = descriptor
                    .sources()
                    .into_iter()
                    .map(|role| descriptor.slab_bytes(role))
                    .max()
                    .expect("a packed weight has a source") as u64;
                assert!(
                    2 * slab < 4096,
                    "a limit this small is used as is, not rounded"
                );
                Some(std::num::NonZeroU64::new(2 * slab).expect("non-zero slab"))
            }
        }
    }

    fn carrier_experts(self, sources: usize, experts: usize) -> Vec<usize> {
        match self {
            Self::One => vec![experts; sources],
            Self::Split => [[2].repeat(sources), [1].repeat(sources)].concat(),
        }
    }
}

struct IndexedCase {
    format: WeightFormat,
    experts: usize,
    dims: (usize, usize, usize),
    expert_of: fn(usize) -> usize,
    buffers: StackBuffers,
    indexed_rows: IndexedRows,
}

fn run_indexed_case(exec: &mut dyn Executor, target: Target, case: IndexedCase) {
    let IndexedCase {
        format,
        experts,
        dims: (rows, out, k),
        expert_of,
        buffers,
        indexed_rows,
    } = case;
    let owners_vec: Vec<Arc<PackedPayload>> = (0..experts)
        .map(|e| {
            Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
                format,
                [out, k],
                e as u64 * 7 + 101,
            ))
        })
        .collect();
    let table = poot_graph_ir::test_support::packed_graphs::PackedExpertStack {
        stack: poot_graph_ir::test_support::packed_graphs::TEST_STACK,
        descriptor: owners_vec[0].weight(),
        experts,
    };
    let what = format!("{format:?}");
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "moe-x", TensorType::f32(vec![rows, k]))
        .unwrap();
    let ids = b
        .slot_named_ranged(
            Slot::Activation,
            "moe-ids",
            TensorType::new(vec![rows], DType::I32),
            poot_graph_ir::IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let y = poot_graph_ir::test_support::packed_graphs::packed_indexed_linear(&b, x, ids, &table)
        .unwrap();
    let graph = b.finish(y).unwrap();
    let x_key = graph.meta(x.id()).slot_key().unwrap().clone();
    let ids_key = graph.meta(ids.id()).slot_key().unwrap().clone();

    let owners: HashMap<String, Arc<PackedPayload>> = (0..experts)
        .map(|e| {
            let stack = poot_graph_ir::test_support::packed_graphs::TEST_STACK.const_name();
            (format!("{stack}.{e}"), Arc::clone(&owners_vec[e]))
        })
        .collect();
    let store = store_for(&graph, &owners);
    let mut weights = ConstWeights::new(&store);
    let named = weights.graph(&graph);
    let exe = exec
        .load_weights(Arc::clone(&store), Arc::new(weights.map()), None)
        .unwrap();
    let program = staged_rows(
        target,
        &named,
        Some(indexed_rows),
        buffers.buffer_limit(table.descriptor),
    );
    let compiled = program.stages().next().expect("single stage").2.graph();
    let carriers: Vec<usize> = compiled
        .consts()
        .iter()
        .map(|&id| compiled.aval(id).shape[0])
        .collect();
    assert_eq!(
        carriers,
        buffers.carrier_experts(table.descriptor.sources().len(), experts),
        "{what}: the experts each stacked carrier holds"
    );
    if buffers == StackBuffers::One {
        let (contraction, grouped) = match compiled.eqns() {
            [contraction] => (contraction, false),
            [grouping, contraction] if matches!(grouping.op, OpKind::ExpertGroup { .. }) => {
                (contraction, true)
            }
            eqns => panic!("{what}: one contraction, got {eqns:?}"),
        };
        assert_eq!(
            grouped,
            indexed_rows == IndexedRows::Grouped,
            "{what}: the plan follows the pinned rows"
        );
        assert!(
            matches!(
                contraction.op,
                OpKind::PackedContraction {
                    rows: poot_graph_ir::ContractionRows::Indexed { experts: stacked, .. },
                    ..
                } if stacked == experts
            ),
            "{what}: {:?}",
            compiled.eqns()
        );
    }
    let entry = exec.add_entry(exe, &program).unwrap();

    let selected: Vec<i32> = (0..rows).map(|m| expert_of(m) as i32).collect();
    let values = [
        (
            x_key,
            vec![rows, k],
            DType::F32,
            one_hot_bytes(rows, k, |m| column_of(m, k)),
        ),
        (ids_key, vec![rows], DType::I32, i32_bytes(&selected)),
    ];
    let inputs = slot_inputs(&values);
    let got = bytes_to_f32(
        &exec
            .step(exe, entry, &inputs, &mut NoSync)
            .unwrap_or_else(|e| panic!("{what}: {e}"))
            .read()
            .unwrap(),
    );
    exec.remove_entry(exe, entry).unwrap();
    exec.unload(exe).unwrap();
    // Only the routed experts are decoded: a stack past 512 MiB must not cost a host decode of every expert.
    let decoded: HashMap<usize, Vec<f32>> = (0..rows)
        .map(expert_of)
        .map(|e| (e, decoded_rows(&owners_vec[e])))
        .collect();
    for m in 0..rows {
        assert_indexed_row(
            &format!("{what} row {m} expert {}", expert_of(m)),
            &decoded[&expert_of(m)],
            k,
            &got[m * out..(m + 1) * out],
            column_of(m, k),
        );
    }
}

/// SC-001: `packed_indexed_linear` over a stacked table of every format runs bit-exact.
pub fn assert_packed_indexed_contraction_bit_exact(exec: &mut dyn Executor, target: Target) {
    for format in formats() {
        run_indexed_case(
            exec,
            target,
            IndexedCase {
                format,
                experts: EXPERTS,
                dims: (ROWS, OUT, K),
                expert_of: interleaved,
                buffers: StackBuffers::One,
                indexed_rows: IndexedRows::Gemv,
            },
        );
    }
}

/// Card 1067: an expert stack split across multiple buffers by `legalize` runs bit-exact.
pub fn assert_split_expert_stack_bit_exact(exec: &mut dyn Executor, target: Target) {
    for format in formats() {
        run_indexed_case(
            exec,
            target,
            IndexedCase {
                format,
                experts: EXPERTS,
                dims: (ROWS, 2, K),
                expert_of: interleaved,
                buffers: StackBuffers::Split,
                indexed_rows: IndexedRows::Gemv,
            },
        );
    }
}

/// POOT-1323: a stacked table past 512 MiB stays whole and runs bit-exact with 64-bit offsets.
pub fn assert_stack_past_512_mib_bit_exact(exec: &mut dyn Executor, target: Target) {
    run_indexed_case(
        exec,
        target,
        IndexedCase {
            format: WeightFormat::Q8_0,
            experts: WIDE_EXPERTS,
            dims: (3, 4096, 8192),
            expert_of: across_the_wide_table,
            buffers: StackBuffers::One,
            indexed_rows: IndexedRows::Gemv,
        },
    );
}

/// SC-002: an unaligned expert slab (102 bytes padded to 104) runs bit-exact across experts.
pub fn assert_unaligned_expert_slab_table_bit_exact(exec: &mut dyn Executor, target: Target) {
    run_indexed_case(
        exec,
        target,
        IndexedCase {
            format: WeightFormat::Q8_0,
            experts: EXPERTS,
            dims: (ROWS, 3, 32),
            expert_of: interleaved,
            buffers: StackBuffers::One,
            indexed_rows: IndexedRows::Gemv,
        },
    );
}

/// Prefill-sized routed table pinned to grouped tiled rows across every format.
pub fn assert_packed_indexed_prefill_bit_exact(exec: &mut dyn Executor, target: Target) {
    for format in formats() {
        run_indexed_case(
            exec,
            target,
            IndexedCase {
                format,
                experts: EXPERTS,
                dims: (PREFILL_ROWS, PREFILL_OUT, K),
                expert_of: gapped,
                buffers: StackBuffers::One,
                indexed_rows: IndexedRows::Grouped,
            },
        );
    }
}

/// Routed prefill above the 65,535 x 256 Gemv grid limit using grouped tiled dispatch folding.
pub fn assert_packed_indexed_prefill_above_gemv_grid_limit_bit_exact(
    exec: &mut dyn Executor,
    target: Target,
) {
    run_indexed_case(
        exec,
        target,
        IndexedCase {
            format: WeightFormat::Q8_0,
            experts: EXPERTS,
            dims: (GRID_LIMIT_ROWS, GRID_LIMIT_OUT, 64),
            expert_of: gapped,
            buffers: StackBuffers::One,
            indexed_rows: IndexedRows::Grouped,
        },
    );
}

/// Card 545a: quantized token-embedding lookup (`PackedRowGather`) is bit-exact against decode.
pub fn assert_packed_embedding_row_gather_bit_exact(exec: &mut dyn Executor, target: Target) {
    const VOCAB: usize = 12;
    for (seed, format) in packed_block_formats().into_iter().enumerate() {
        let owner = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
            format,
            [VOCAB, K],
            seed as u64 + 61,
        ));
        for ids in [vec![7usize], vec![3, 0, 11, 3, 5]] {
            let what = format!("{format:?} ids {ids:?}");
            let shape = if ids.len() == 1 {
                vec![]
            } else {
                vec![ids.len()]
            };
            let b = Builder::for_tests();
            let token = b
                .slot(Slot::Token, TensorType::new(shape.clone(), DType::I32))
                .unwrap();
            let rows = poot_graph_ir::test_support::packed_graphs::packed_embedding(
                &b,
                token,
                "model.embed_tokens",
                owner.weight(),
            )
            .unwrap();
            let graph = b.finish(rows).unwrap();
            let token_key = graph.meta(token.id()).slot_key().unwrap().clone();
            let owners = HashMap::from([("model.embed_tokens".to_string(), Arc::clone(&owner))]);
            let store = store_for(&graph, &owners);
            let mut weights = ConstWeights::new(&store);
            let named = weights.graph(&graph);
            let program = staged(target, &named);
            assert!(
                program
                    .stages()
                    .next()
                    .unwrap()
                    .2
                    .graph()
                    .eqns()
                    .iter()
                    .any(|eqn| matches!(eqn.op, OpKind::PackedRowGather { .. })),
                "{what}: compile claims the embedding"
            );
            let exe = exec
                .load_weights(Arc::clone(&store), Arc::new(weights.map()), None)
                .unwrap();
            let entry = exec.add_entry(exe, &program).unwrap();
            let token_ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
            let values = [(token_key, shape, DType::I32, i32_bytes(&token_ids))];
            let inputs = slot_inputs(&values);
            let out = bytes_to_f32(
                &exec
                    .step(exe, entry, &inputs, &mut NoSync)
                    .unwrap_or_else(|e| panic!("{what}: {e}"))
                    .read()
                    .unwrap(),
            );
            exec.remove_entry(exe, entry).unwrap();
            exec.unload(exe).unwrap();
            assert_eq!(out.len(), ids.len() * K, "{what}");
            let mut expected = vec![0.0f32; K];
            for (r, &id) in ids.iter().enumerate() {
                owner.decode_row(id, &mut expected).unwrap();
                for (c, (got, want)) in out[r * K..(r + 1) * K].iter().zip(&expected).enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{what}: row {r} (id {id}) col {c}: device {got} vs oracle {want}"
                    );
                }
            }
        }
    }
}

/// POOT-1060: dense E4M3FN row gather (`DenseRowGather`) is bit-exact across odd and even widths.
pub fn assert_dense_e4m3_row_gather_bit_exact(exec: &mut dyn Executor, target: Target) {
    for width in [1usize, 3, 4, 6, 8] {
        let rows = 256 / width + 3;
        let table: Vec<u8> = (0..rows * width).map(|i| (i % 256) as u8).collect();
        let ids: Vec<i32> = vec![rows as i32 - 1, 0, rows as i32 / 2, rows as i32 - 1, 1];
        let b = Builder::for_tests();
        let table_value = b
            .constant(
                "ple.table",
                TensorType::new(vec![rows, width], DType::E4M3FN),
            )
            .unwrap();
        let idx = b
            .slot_named(
                Slot::Activation,
                "idx",
                TensorType::new(vec![ids.len()], DType::I32),
            )
            .unwrap();
        let gathered = b
            .cast(b.gather(table_value, 0, idx).unwrap(), DType::F32)
            .unwrap();
        let graph = b.finish(gathered).unwrap();
        let idx_key = graph.meta(idx.id()).slot_key().unwrap().clone();

        let store = {
            let mut builder = WeightStore::builder();
            let dense = DenseWeight::try_new(
                DType::E4M3FN,
                vec![rows, width],
                StoredBytes::from(table.clone()),
            )
            .unwrap();
            builder
                .insert("ple.table", WeightEntry::Dense(dense))
                .unwrap();
            Arc::new(builder.build())
        };
        let mut weights = ConstWeights::new(&store);
        let named = weights.graph(&graph);
        let exe = exec
            .load_weights(Arc::clone(&store), Arc::new(weights.map()), None)
            .unwrap();
        let entry = exec.add_entry(exe, &staged(target, &named)).unwrap();
        let id_bytes = i32_bytes(&ids);
        let shape = [ids.len()];
        let mut inputs = StepInputs::new();
        inputs.push(
            idx_key,
            &shape,
            HostView::new(DType::I32, ids.len(), &id_bytes).unwrap(),
        );
        let bytes = exec
            .step(exe, entry, &inputs, &mut NoSync)
            .unwrap()
            .read()
            .unwrap();
        let out = bytes_to_f32(&bytes);
        assert_eq!(out.len(), ids.len() * width, "width {width}");
        for (r, &id) in ids.iter().enumerate() {
            for c in 0..width {
                let byte = table[id as usize * width + c];
                let want = poot_tensor::float::e4m3fn_to_f32(byte);
                let got = out[r * width + c];
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "width {width} row {r} (id {id}) col {c} byte {byte:#04x}: device {got} vs oracle {want}"
                );
            }
        }
        exec.remove_entry(exe, entry).unwrap();
        exec.unload(exe).unwrap();
    }
}

/// Step `graph` once on `exec`, binding its packed weight as `owner`, activation slot `x_key` to
/// `activation`, and any dense F32 constants in `consts`.
pub fn run_dense_activation(
    exec: &mut dyn Executor,
    target: Target,
    graph: &Graph,
    owner: &Arc<PackedPayload>,
    x_key: &SlotKey,
    activation: (&[usize], &[f32]),
    consts: &[(&str, &[usize], &[f32])],
) -> (Vec<f32>, Tier2Class) {
    let mut builder = WeightStore::builder();
    let mut seen = std::collections::HashSet::new();
    for &id in graph.inputs() {
        let Some(name) = graph
            .meta(id)
            .name()
            .as_deref()
            .and_then(PackedSourceName::parse)
        else {
            continue;
        };
        if seen.insert(name.linear_id().to_string()) {
            builder
                .insert(name.linear_id(), WeightEntry::Packed(Arc::clone(owner)))
                .unwrap();
        }
    }
    for (name, shape, values) in consts {
        let dense = DenseWeight::try_new(
            DType::F32,
            shape.to_vec(),
            StoredBytes::from(f32_bytes(values)),
        )
        .unwrap();
        builder
            .insert(name.to_string(), WeightEntry::Dense(dense))
            .unwrap();
    }
    let store = Arc::new(builder.build());
    let mut weights = ConstWeights::new(&store);
    let named = weights.graph(graph);
    let exe = exec
        .load_weights(Arc::clone(&store), Arc::new(weights.map()), None)
        .unwrap();
    let program = staged(target, &named);
    let entry = exec.add_entry(exe, &program).unwrap();
    let activation_bytes = f32_bytes(activation.1);
    let values = [(
        x_key.clone(),
        activation.0.to_vec(),
        DType::F32,
        activation_bytes,
    )];
    let inputs = slot_inputs(&values);
    let bytes = exec
        .step(exe, entry, &inputs, &mut NoSync)
        .unwrap()
        .read()
        .unwrap();
    exec.remove_entry(exe, entry).unwrap();
    exec.unload(exe).unwrap();
    (bytes_to_f32(&bytes), program.numerics_class())
}

/// POOT-728 SC-001: dense-activation packed contractions match the CPU oracle at `m = 1` and `m = 17`.
pub fn assert_packed_loaders_match_oracle(exec: &mut dyn Executor, target: Target) {
    for (seed, format) in formats().into_iter().enumerate() {
        let owner = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
            format,
            [OUT, K],
            seed as u64 + 31,
        ));
        for m in [1usize, 17] {
            let what = format!("{format:?} m={m}");
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, K]))
                .unwrap();
            let y = poot_graph_ir::test_support::packed_graphs::packed_linear(
                &b,
                x,
                "layer",
                owner.weight(),
                None,
                None,
            )
            .unwrap();
            let graph = b.finish(y).unwrap();
            let x_key = graph.meta(x.id()).slot_key().unwrap().clone();
            let activation = fill(7 + m as u64, m * K);
            let (got, class) = run_dense_activation(
                exec,
                target,
                &graph,
                &owner,
                &x_key,
                (&[m, K], &activation),
                &[],
            );
            let mut oracle_inputs = carriers(&graph, &owner);
            oracle_inputs.insert(x.id(), HostTensor::f32(vec![m, K], activation).into());
            let want = poot_eval::eval(&graph, &oracle_inputs, poot_eval::EvalOptions::default())
                .unwrap()
                .output
                .into_host()
                .unwrap();
            assert_eq!(got.len(), want.shape().iter().product::<usize>(), "{what}");
            poot_test_util::assert_close_scaled(
                &got,
                want.as_f32().unwrap(),
                class.tolerance(),
                &what,
            );
        }
    }
}

/// POOT-728 SC-003 (head half): a fused packed Gemv head + bias is bit-identical to standalone head + bias.
pub fn assert_packed_gemv_head_shared(exec: &mut dyn Executor, target: Target) {
    for (seed, format) in formats().into_iter().enumerate() {
        let owner = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
            format,
            [OUT, K],
            seed as u64 + 51,
        ));
        let what = format!("{format:?}");
        let activation: Vec<f32> = fill(3, K).into_iter().map(|v| v * 0.02).collect();
        let build = |with_bias: bool| {
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, K]))
                .unwrap();
            let head = poot_graph_ir::test_support::packed_graphs::packed_linear(
                &b,
                x,
                "layer",
                owner.weight(),
                None,
                None,
            )
            .unwrap();
            let out = if with_bias {
                let bias = b.constant("bias", TensorType::f32(vec![OUT])).unwrap();
                b.binary(ElementwiseBinOp::Add, head, bias).unwrap()
            } else {
                head
            };
            let g = b.finish(out).unwrap();
            let key = g.meta(x.id()).slot_key().unwrap().clone();
            (g, key)
        };

        let (head_graph, head_key) = build(false);
        let (head, _) = run_dense_activation(
            exec,
            target,
            &head_graph,
            &owner,
            &head_key,
            (&[1, K], &activation),
            &[],
        );

        let (graph, x_key) = build(true);
        let fused_program = staged(target, &graph);
        let fused_graph = fused_program.stages().next().unwrap().2.graph();
        let heads: Vec<ContractionHead> = fused_graph
            .eqns()
            .iter()
            .filter_map(|eqn| match &eqn.op {
                OpKind::ContractionEpilogue { head, .. } => Some(*head),
                _ => None,
            })
            .collect();
        assert!(
            matches!(heads.as_slice(), [ContractionHead::Packed { .. }]),
            "{what}: one fused packed contraction: {:?}",
            fused_graph.eqns()
        );
        for (label, bias_values) in [
            ("generic bias", fill(4, OUT)),
            (
                "cancelling bias",
                head.iter().map(|v| -v).collect::<Vec<f32>>(),
            ),
        ] {
            let (fused, _) = run_dense_activation(
                exec,
                target,
                &graph,
                &owner,
                &x_key,
                (&[1, K], &activation),
                &[("bias", &[OUT], &bias_values)],
            );
            let want: Vec<f32> = head
                .iter()
                .zip(&bias_values)
                .map(|(head, bias)| head + bias)
                .collect();
            poot_test_util::assert_close_scaled(
                &fused,
                &want,
                0.0,
                &format!("{what} {label}: fused head vs the standalone head plus the bias"),
            );
        }
    }
}

/// Compare a packed Gemv with pointwise epilogue `tanh(head + bias) * 0.5 + residual`. When
/// `compare_standalone_chain` is true, compare against the chain evaluated over the standalone device
/// head (ROCm); otherwise compare the generic-bias run against the CPU oracle (PTX/wgpu). Both modes
/// verify the cancelling-bias case against `residual` to within 64 ulps of the head's magnitude.
pub fn assert_packed_gemv_epilogue(
    exec: &mut dyn Executor,
    target: Target,
    compare_standalone_chain: bool,
) {
    for (seed, format) in formats().into_iter().enumerate() {
        let owner = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
            format,
            [OUT, K],
            seed as u64 + 51,
        ));
        let what = format!("{format:?}");
        let activation: Vec<f32> = fill(3, K).into_iter().map(|v| v * 0.02).collect();
        let build = |with_chain: bool| {
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, K]))
                .unwrap();
            let head = poot_graph_ir::test_support::packed_graphs::packed_linear(
                &b,
                x,
                "layer",
                owner.weight(),
                None,
                None,
            )
            .unwrap();
            if !with_chain {
                let g = b.finish(head).unwrap();
                let key = g.meta(x.id()).slot_key().unwrap().clone();
                return (g, x.id(), key, None);
            }
            let bias = b.constant("bias", TensorType::f32(vec![OUT])).unwrap();
            let residual = b
                .constant("residual", TensorType::f32(vec![1, OUT]))
                .unwrap();
            let biased = b.binary(ElementwiseBinOp::Add, head, bias).unwrap();
            let activated = b.unary(ElementwiseUnOp::Tanh, biased).unwrap();
            let scaled = b
                .binary_scalar(ElementwiseBinOp::Mul, activated, Scalar::F32(0.5))
                .unwrap();
            let out = b.binary(ElementwiseBinOp::Add, scaled, residual).unwrap();
            let g = b.finish(out).unwrap();
            let key = g.meta(x.id()).slot_key().unwrap().clone();
            (g, x.id(), key, Some((bias.id(), residual.id())))
        };

        let (head_graph, _, head_key, _) = build(false);
        let (head, _) = run_dense_activation(
            exec,
            target,
            &head_graph,
            &owner,
            &head_key,
            (&[1, K], &activation),
            &[],
        );
        let head_scale = head.iter().fold(0.0f32, |m, v| m.max(v.abs()));

        let (graph, x_id, x_key, leaves) = build(true);
        let (bias_id, residual_id) = leaves.unwrap();
        let residual_values = fill(5, OUT);
        let fused_program = staged(target, &graph);
        let fused_graph = fused_program.stages().next().unwrap().2.graph();
        let heads: Vec<ContractionHead> = fused_graph
            .eqns()
            .iter()
            .filter_map(|eqn| match &eqn.op {
                OpKind::ContractionEpilogue { head, .. } => Some(*head),
                _ => None,
            })
            .collect();
        assert!(
            matches!(heads.as_slice(), [ContractionHead::Packed { .. }]),
            "{what}: one fused packed contraction: {:?}",
            fused_graph.eqns()
        );
        for (label, bias_values) in [
            ("generic bias", fill(4, OUT)),
            (
                "cancelling bias",
                head.iter().map(|v| -v).collect::<Vec<f32>>(),
            ),
        ] {
            let (fused, class) = run_dense_activation(
                exec,
                target,
                &graph,
                &owner,
                &x_key,
                (&[1, K], &activation),
                &[
                    ("bias", &[OUT], &bias_values),
                    ("residual", &[1, OUT], &residual_values),
                ],
            );
            if compare_standalone_chain {
                let want: Vec<f32> = head
                    .iter()
                    .zip(&bias_values)
                    .zip(&residual_values)
                    .map(|((head, bias), residual)| (head + bias).tanh() * 0.5 + residual)
                    .collect();
                poot_test_util::assert_close_scaled(
                    &fused,
                    &want,
                    1e-5,
                    &format!("{what} {label}: fused vs the chain over the standalone head"),
                );
            } else if label == "generic bias" {
                let mut oracle_inputs = carriers(&graph, &owner);
                oracle_inputs.insert(x_id, HostTensor::f32(vec![1, K], activation.clone()).into());
                oracle_inputs.insert(
                    bias_id,
                    HostTensor::f32(vec![OUT], bias_values.clone()).into(),
                );
                oracle_inputs.insert(
                    residual_id,
                    HostTensor::f32(vec![1, OUT], residual_values.clone()).into(),
                );
                let oracle =
                    poot_eval::eval(&graph, &oracle_inputs, poot_eval::EvalOptions::default())
                        .unwrap()
                        .output
                        .into_host()
                        .unwrap();
                poot_test_util::assert_close_scaled(
                    &fused,
                    oracle.as_f32().unwrap(),
                    class.tolerance(),
                    &format!("{what}: fused vs the oracle"),
                );
            }
            if label == "cancelling bias" {
                let tolerance = 64.0 * f32::EPSILON * head_scale.max(1.0);
                for (index, (&got, &want)) in fused.iter().zip(&residual_values).enumerate() {
                    assert!(
                        (got - want).abs() <= tolerance,
                        "{what}: column {index}: {got} against the residual {want} (tolerance {tolerance}); \
                         the epilogue must see each column's completed sum"
                    );
                }
            }
        }
    }
}
