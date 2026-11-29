//! Card 496 (R467-001, R467-002): the flash-attention and rope matchers fuse only operand shapes the
//! fused op is defined for. Each case checks the optimized graph against the CPU oracle on the raw
//! graph, element by element and bit for bit, and plans every optimized equation on each backend.
use std::collections::HashMap;

use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::analysis::dispatch_count;
use poot_graph_ir::builder::Builder;
use poot_graph_ir::op::{ElementwiseBinOp, ElementwiseUnOp, OpKind};
use poot_graph_ir::ops::{attention_masked, attention_prefill};
use poot_graph_ir::types::TensorType;
use poot_graph_ir::{Graph, ValueId};
use poot_graph_plan::test_support::plan_eqn;
use poot_target::AmdArch;
use poot_target::Backend;
use poot_tensor::HostTensor;

/// `g` as `compile` prepares it for a representative GPU target: the graph the production planner is handed.
fn compiled(
    g: &poot_graph_ir::Graph,
) -> Result<poot_graph_ir::Graph, poot_graph_plan::CompileError> {
    poot_graph_plan::test_support::compiled_graph(
        g,
        poot_target::Backend::SpirvVulkan,
        &poot_test_util::device_caps::wgpu_rdna3_igpu(),
        poot_graph_ir::MatmulPrecision::Exact,
    )
}

/// Deterministic inputs in `[-0.5, 0.5)`, one stream per input id.
fn inputs(g: &Graph) -> HashMap<ValueId, Value> {
    g.inputs()
        .iter()
        .map(|&id| {
            let shape = g.aval(id).shape.clone();
            let mut s = (id.index() as u64 + 7).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let data = (0..shape.iter().product::<usize>())
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                })
                .collect();
            (id, Value::from(HostTensor::f32(shape, data)))
        })
        .collect()
}

/// The optimized graph validates and its oracle result equals the raw graph's in every element, bit for
/// bit (a NaN never equals).
fn assert_optimize_preserves(name: &str, raw: &Graph, optimized: &Graph) {
    let ins = inputs(raw);
    let want = eval(raw, &ins, EvalOptions::default())
        .unwrap_or_else(|e| panic!("{name}: raw eval: {e}"))
        .output
        .into_host()
        .unwrap_or_else(|e| panic!("{name}: raw output not dense: {e}"));
    let got = eval(optimized, &ins, EvalOptions::default())
        .unwrap_or_else(|e| panic!("{name}: optimized eval: {e}"))
        .output
        .into_host()
        .unwrap_or_else(|e| panic!("{name}: optimized output not dense: {e}"));
    assert_eq!(got.shape(), want.shape(), "{name}: output shape");
    for (i, (g, w)) in got
        .as_f32()
        .unwrap()
        .iter()
        .zip(want.as_f32().unwrap().iter())
        .enumerate()
    {
        assert!(
            !w.is_nan() && g.to_bits() == w.to_bits(),
            "{name}: element {i}: optimized {g} != raw {w}"
        );
    }
}

fn flash_ops(g: &Graph) -> Vec<String> {
    g.eqns()
        .iter()
        .filter(|e| matches!(e.op, OpKind::Attention(_)))
        .map(|e| e.op.name())
        .collect()
}

/// `plan_eqn` over every equation, on every backend: zero refusals.
fn assert_plans_everywhere(name: &str, g: &Graph) {
    let backends = [
        ("SpirvVulkan", Backend::SpirvVulkan),
        ("AmdGcn", Backend::AmdGcn(AmdArch::gfx1151())),
        ("Nvptx", Backend::Nvptx),
    ];
    for (backend_name, backend) in backends {
        for (i, eqn) in g.eqns().iter().enumerate() {
            if let Err(e) = plan_eqn(
                g,
                eqn,
                backend,
                &poot_test_util::device_caps::default_caps_for(backend),
            ) {
                panic!(
                    "{name}: {backend_name} refuses eqn {i} ({}): {e}",
                    eqn.op.name()
                );
            }
        }
    }
}

/// A decode attention (`ops::attention_masked`) over constant operands of the given shapes.
fn decode_attention(q: [usize; 4], kv: [usize; 4], mask: [usize; 4], n_rep: usize) -> Graph {
    let b = Builder::for_tests();
    let q = b.constant("q", TensorType::f32(q.to_vec())).unwrap();
    let k = b.constant("k", TensorType::f32(kv.to_vec())).unwrap();
    let v = b.constant("v", TensorType::f32(kv.to_vec())).unwrap();
    let mask = b.constant("mask", TensorType::f32(mask.to_vec())).unwrap();
    let out = attention_masked(&b, q, k, v, n_rep, 0.25, mask).unwrap();
    b.finish(out).unwrap()
}

/// A prefill attention (`ops::attention_prefill`) with `hkv` KV heads repeated `n_rep` times.
fn prefill_attention(hkv: usize, n_rep: usize, l: usize, d: usize) -> Graph {
    let b = Builder::for_tests();
    let q = b
        .constant("q", TensorType::f32(vec![1, hkv * n_rep, l, d]))
        .unwrap();
    let k = b
        .constant("k", TensorType::f32(vec![1, hkv, l, d]))
        .unwrap();
    let v = b
        .constant("v", TensorType::f32(vec![1, hkv, l, d]))
        .unwrap();
    let mask = b
        .constant("mask", TensorType::f32(vec![1, 1, l, l]))
        .unwrap();
    let out = attention_prefill(&b, q, k, v, n_rep, 0.25, mask).unwrap();
    b.finish(out).unwrap()
}

/// SC-001 (R467-001, 467 probe p10): K/V with a size-1 head axis (MQA by broadcast) or a size-1 batch axis
/// (one KV shared by every batch row) is a valid decomposition that the fused decode op would index past.
/// It stays the decomposition: no flash op, the two attention contractions and the unfused softmax
/// remain (the scale and the mask ride in the score contraction's epilogue), and the oracle result equals
/// the raw graph's.
#[test]
fn broadcast_kv_attention_stays_decomposed_and_matches_the_oracle() {
    let cases = [
        (
            "MQA by broadcast",
            [1, 4, 1, 16],
            [1, 1, 8, 16],
            [1, 1, 1, 8],
        ),
        (
            "KV shared over batch",
            [2, 4, 1, 16],
            [1, 4, 8, 16],
            [2, 1, 1, 8],
        ),
    ];
    for (name, q, kv, mask) in cases {
        let raw = decode_attention(q, kv, mask, 1);
        let optimized = compiled(&raw).unwrap();
        assert_eq!(flash_ops(&optimized), Vec::<String>::new(), "{name}: fused");
        let kinds: Vec<&str> = optimized
            .eqns()
            .iter()
            .map(|e| match e.op {
                OpKind::Transpose { .. } => "transpose",
                OpKind::MatMul { .. } => "matmul",
                OpKind::Fused(_) => "fused",
                OpKind::FusedRow(_) => "fused_row",
                OpKind::ContractionEpilogue { .. } => "contraction_epilogue",
                _ => "other",
            })
            .collect();
        // K^T, Q K^T with the scale and the mask in its epilogue, the softmax in one row kernel (its `exp`, read by
        // the sum and the divide, is internal to the region, POOT-1456), P V.
        assert_eq!(
            kinds,
            ["transpose", "contraction_epilogue", "fused_row", "matmul"],
            "{name}: optimized op kinds"
        );
        assert_eq!(
            dispatch_count(&optimized),
            4,
            "{name}: optimized dispatches"
        );
        assert_optimize_preserves(name, &raw, &optimized);
    }
}

/// SC-003 (R467-002, 467 probe p04): a rotate-half chain whose per-head cos/sin broadcast a shared x up
/// (`x[1,1,S,D]`, `cos[1,H,S,D]`) optimizes to a graph that validates, equals the raw oracle, and plans on
/// every backend. Before the fix `rope_fusion` emitted a `Rope` typed as x (`[1,1,S,D]`) against the
/// declared `[1,H,S,D]`: `Graph::validate` refuses it, while the planner alone (`plan_eqn`,
/// then named `plan_eqn`) accepts it and plans a rope body over x's shape launched over the larger
/// output.
#[test]
fn rope_chain_that_broadcasts_x_up_optimizes_to_a_plannable_graph() {
    let b = Builder::for_tests();
    let (s, d) = (3, 8);
    let x = b.constant("x", TensorType::f32(vec![1, 1, s, d])).unwrap();
    let cos = b
        .constant("cos", TensorType::f32(vec![1, 4, s, d]))
        .unwrap();
    let sin = b
        .constant("sin", TensorType::f32(vec![1, 4, s, d]))
        .unwrap();
    let x1 = b.slice(x, 3, 0, d / 2).unwrap();
    let x2 = b.slice(x, 3, d / 2, d).unwrap();
    let neg_x2 = b.unary(ElementwiseUnOp::Neg, x2).unwrap();
    let rotate_half = b.concat(3, &[neg_x2, x1]).unwrap();
    let xc = b.binary(ElementwiseBinOp::Mul, x, cos).unwrap();
    let rs = b.binary(ElementwiseBinOp::Mul, rotate_half, sin).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, xc, rs).unwrap();
    let raw = b.finish(out).unwrap();
    let optimized = compiled(&raw).unwrap();
    assert_plans_everywhere("rope broadcasting x", &optimized);
    assert_optimize_preserves("rope broadcasting x", &raw, &optimized);
}

/// SC-004: `optimize` over attention head layouts. The layouts the fused op is defined for (MHA, GQA and
/// MQA via `repeat_kv`, decode and prefill) fuse to one flash op; the broadcast layouts (MQA by broadcast,
/// KV shared over batch) stay decomposed. Every case validates and equals the raw oracle bit for bit.
#[test]
fn optimize_preserves_attention_over_head_layouts() {
    let decode = |hkv: usize, n_rep: usize, bsz: usize| {
        let hq = hkv * n_rep;
        decode_attention([bsz, hq, 1, 8], [bsz, hkv, 6, 8], [bsz, 1, 1, 6], n_rep)
    };
    let cases: [(&str, Graph, bool); 9] = [
        ("decode MHA", decode(4, 1, 1), true),
        ("decode GQA", decode(2, 2, 1), true),
        ("decode MQA via repeat_kv", decode(1, 4, 1), true),
        ("decode batched GQA", decode(2, 2, 2), true),
        ("prefill MHA", prefill_attention(4, 1, 5, 8), true),
        ("prefill GQA", prefill_attention(2, 2, 5, 8), true),
        (
            "prefill MQA via repeat_kv",
            prefill_attention(1, 4, 5, 8),
            true,
        ),
        (
            "decode MQA by broadcast",
            decode_attention([1, 4, 1, 8], [1, 1, 6, 8], [1, 1, 1, 6], 1),
            false,
        ),
        (
            "decode KV shared over batch",
            decode_attention([2, 4, 1, 8], [1, 4, 6, 8], [2, 1, 1, 6], 1),
            false,
        ),
    ];
    for (name, raw, fuses) in cases {
        let optimized = compiled(&raw).unwrap();
        assert_eq!(
            flash_ops(&optimized).len(),
            usize::from(fuses),
            "{name}: flash ops {:?}",
            flash_ops(&optimized)
        );
        assert_optimize_preserves(name, &raw, &optimized);
    }
}
