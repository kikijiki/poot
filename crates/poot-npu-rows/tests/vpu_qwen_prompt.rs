//! POOT-1278: a real model's wide step runs on the Intel NPU, two consecutive chunks of one prompt.
//!
//! The model is Qwen2.5-0.5B-Instruct from its official F16 GGUF (`qwen2.5-0.5b-instruct-fp16.gguf`: every matrix
//! F16, every vector F32). F16 binds as stored on the NPU, so nothing is re-encoded. The shipped Qwen2 tracer's
//! step of 128 tokens over a 256-position cache compiles through the production route (planner under the
//! device's `NarrowingContract`, one whole-graph region, `emit_vpu`, the vendor graph compiler, Level Zero) and
//! runs twice: positions 0..127, then 128..255 over the KV the first chunk wrote.
//!
//! Each chunk is compared with the CPU oracle evaluating the same step in F32 over the same prompt: every element
//! of the 48 KV states and of the last position's logits, at tier 2 (ADR-0101: a stated tolerance, a NaN or
//! infinity where the oracle is finite fails). The F32 evaluation is the reference the narrowing contract bounds
//! (`NarrowingContract`: the narrowed region against "the same region evaluated in F32"). The CPU evaluation of
//! the *narrowed* graph is not the comparison: it rounds every intermediate to F16 where the device's fused
//! kernels do not (the receipt of the first run is in the card's outcome), so it is a harsher model than the part.
//!
//! The KV states are read back through a second entry of the same executable that shares them by (name, aval,
//! storage) and returns them concatenated: the engine reads only an entry's own output.
//!
//! ```text
//! POOT_MODELS_DIR=$HOME/models nix develop .#npu-intel -c cargo nextest run -p poot-npu-rows --features vpu --test vpu_qwen_prompt --test-threads=1 --no-capture
//! ```

#![cfg(feature = "vpu")]

mod common;

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::{Duration, Instant};

use poot_eval::test_support::weight_map_oracle::eval_mapped;
use poot_executor::{Device, Engine, Executor, NoSync, StepInputs};
use poot_executor_parity::token_step::TokenStep;
use poot_graph_ir::{Builder, ForwardSlotMap, Graph, Slot, SlotKey};
use poot_graph_plan::test_support::compile_single;
use poot_graph_plan::{CompileLimits, WeightFormats, bind_packed_weights, staged::StagedProgram};
use poot_models::model::{KvDtype, KvLayout, StepShape, StepSpec};
use poot_models::test_support::dense::{Dense, Family};
use poot_models::test_support::weight_map::{Projections, random};
use poot_npu::test_support::stack_pin;
use poot_npu::{VpuConfig, VpuDevice};
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_target::{Queried, StepWidths, VendorCompilerId};
use poot_tensor::{DType, HostTensor, HostView};

/// Tokens per chunk: the one step width the device is configured for.
const WIDTH: usize = 128;
/// Cache positions: two chunks of the prompt.
const CAPACITY: usize = 256;

/// The tier 2 tolerance of a 24-layer step: `max |npu - oracle| / max |oracle|` per tensor
/// (`poot_test_util::check_close_normwise`), the quantity the narrowing contract bounds. Measured on the laptop
/// NPU (driver compiler 1.38.0): worst 1.9e-2 over the KV states and 6.0e-3 over the logits of two chunks; the
/// bound is about twice the worst. This whole-step figure stands beside the contract's recorded 5e-3
/// (`NPU4_F32_NARROWING`), which is the fragment-class figure (a block's MLP and attention core) and does not
/// extend to 24 chained layers. The reference is the F32 evaluation: the narrowed graph's F16 types describe the
/// region's interface, and the interior precision is the vendor compiler's, which is why `npu-stack.pin` pins
/// its version.
const RELATIVE_BOUND: f32 = 4.0e-2;

/// The pinned compiler `(major, minor)`: the vendor compiler version the bound above was measured against, from
/// `poot-npu`'s stack pin, whose `release` its model-free `npu_stack_pin` row ties to the flake.
fn pinned_compiler() -> VendorCompilerId {
    let value = stack_pin("compiler");
    let (major, minor) = value.split_once('.').expect("compiler is `major.minor`");
    VendorCompilerId {
        major: major.parse().expect("compiler major"),
        minor: minor.parse().expect("compiler minor"),
    }
}

/// The normwise error of the tensor `label`, which must be within [`RELATIVE_BOUND`].
fn within_bound(label: &str, got: &[f32], want: &[f32]) -> f32 {
    poot_test_util::check_close_normwise(got, want, RELATIVE_BOUND)
        .unwrap_or_else(|off| panic!("{label}: normwise {off}, past {RELATIVE_BOUND}"))
}

fn zeros_like(graph: &Graph, input: poot_graph_ir::ValueId) -> HostTensor {
    let aval = graph.aval(input);
    match aval.dtype {
        DType::F16 => HostTensor::f16(
            aval.shape.clone(),
            vec![0; aval.shape.iter().product::<usize>()],
        ),
        DType::F32 => HostTensor::zeros(aval.shape.clone()),
        DType::I32 => HostTensor::i32(
            aval.shape.clone(),
            vec![0; aval.shape.iter().product::<usize>()],
        ),
        other => panic!("no zero state for {other:?}"),
    }
}

/// A program that returns every float carried state of `graph` concatenated, flat, in `graph.state()` order: an
/// entry of the same executable shares those states and so reads what the step wrote (skipping integer states such
/// as a paged layout's `kv.table`).
fn state_reader(graph: &Graph) -> Graph {
    let b = Builder::for_tests();
    let parts: Vec<_> = graph
        .state()
        .filter(|(input, _)| graph.aval(*input).dtype != DType::I32)
        .map(|(input, _)| {
            let meta = graph.meta(input);
            let aval = graph.aval(input).clone();
            let numel = aval.shape.iter().product::<usize>();
            let role = graph.state_role(input).expect("a state has a role");
            let name = meta.name().expect("a state has a name");
            let state = b.state_input(&name, aval, role).unwrap();
            b.reshape(state, vec![numel]).unwrap()
        })
        .collect();
    let all = b.concat(0, &parts).unwrap();
    b.finish(all).unwrap()
}

#[test]
fn two_prompt_chunks_of_qwen2_5_0_5b_match_the_oracle_on_the_npu() {
    let Some(path) = poot_test_util::model_path(poot_test_util::checkpoint!(
        "qwen2.5-0.5b-gguf/qwen2.5-0.5b-instruct-fp16.gguf"
    )) else {
        return;
    };
    // The lock first: two runs never share the device.
    let lock = common::lock();
    let config = VpuConfig {
        run_timeout: Duration::from_secs(120),
        cache_dir: Some(std::env::temp_dir().join("poot-vpu-qwen-prompt-cache")),
        step_widths: StepWidths::new([WIDTH]).unwrap(),
    };
    let Some(device) = open_or_skip(DeviceBackend::IntelNpu, VpuDevice::open_with(config)) else {
        return;
    };
    // The bound is only evidence for the compiler it was measured against: the contract leaves interior precision
    // to the vendor compiler, so another version is a re-validation, not a pass.
    assert_eq!(
        device.caps().compiler,
        Queried::Known(pinned_compiler()),
        "the device's driver compiler differs from the pin in poot-npu/npu-stack.pin: re-validate the whole-step \
         bound against the new compiler, then update the pin and the flake together"
    );
    let mut engine = Engine::new(device);

    let (model, store) = common::model(&path);
    let map = Arc::new(model.weights().clone());

    let shape = StepShape::new(
        NonZeroUsize::MIN,
        NonZeroUsize::new(WIDTH).unwrap(),
        NonZeroUsize::new(CAPACITY).unwrap(),
    )
    .with_kv_dtype(KvDtype::F16);
    let traced = model
        .trace(
            &StepSpec::step(shape),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let traced = bind_packed_weights(&traced, &WeightFormats::from_weight_map(&map)).unwrap();

    let target = engine.device().target();
    let options = engine
        .compile_options(CompileLimits::STANDARD)
        .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);
    let compile_started = Instant::now();
    let program: StagedProgram =
        compile_single(&traced, target, &options).expect("the step compiles");
    println!("planned in {:?}", compile_started.elapsed());
    let stages: Vec<_> = program.stages().collect();
    assert_eq!(stages.len(), 1, "one program, no host stage");
    let narrowed = stages[0].2.graph().clone();
    let reader =
        compile_single(&state_reader(&narrowed), target, &options).expect("the reader compiles");

    let exe = engine
        .load_weights(Arc::clone(&store), Arc::clone(&map), None)
        .unwrap();
    let vendor_started = Instant::now();
    let entry = engine.add_entry(exe, &program).unwrap();
    let read_entry = engine.add_entry(exe, &reader).unwrap();
    println!(
        "vendor compile of both entries: {:?}",
        vendor_started.elapsed()
    );
    println!("compiles on the device: {}", engine.device().compiles());

    // One prompt of two chunks: ids spread over the common part of the vocabulary.
    let prompt: Vec<i32> = (0..2 * WIDTH)
        .map(|i| 1000 + (i as i32 * 37) % 4000)
        .collect();
    let steps = [
        TokenStep::new(&prompt[..WIDTH], 0),
        TokenStep::new(&prompt[WIDTH..], WIDTH),
    ];
    let state_names: Vec<String> = narrowed
        .state()
        .map(|(input, _)| narrowed.meta(input).name().unwrap().into_owned())
        .collect();
    // The F32 reference: the traced graph evaluated without narrowing, over the same prompt.
    let mut reference_state: Vec<HostTensor> = traced
        .state()
        .map(|(input, _)| zeros_like(&traced, input))
        .collect();
    let mut worst_kv = 0.0f32;
    let mut worst_logits = 0.0f32;
    for (i, step) in steps.iter().enumerate() {
        let started = Instant::now();
        let got = engine
            .step(exe, entry, &step.inputs(), &mut NoSync)
            .unwrap()
            .to_host()
            .unwrap();
        let step_time = started.elapsed();
        let (reference, next) = eval_mapped(&traced, &store, &map, &step.slots(), &reference_state);
        reference_state = next;
        let got_logits = got.to_f32().unwrap();
        let want_logits = reference.to_f32().unwrap();
        let logits = within_bound(&format!("chunk {i} logits"), &got_logits, &want_logits);
        let flat = engine
            .step(exe, read_entry, &StepInputs::new(), &mut NoSync)
            .unwrap()
            .to_host()
            .unwrap();
        let flat = flat.to_f32().unwrap();
        let mut at = 0;
        let mut kv = 0.0f32;
        let mut worst_state = "";
        for (name, oracle) in state_names.iter().zip(&reference_state) {
            let want = oracle.to_f32().unwrap();
            let got = &flat[at..at + want.len()];
            at += want.len();
            let error = within_bound(&format!("chunk {i} state {name}"), got, &want);
            if error > kv {
                (kv, worst_state) = (error, name);
            }
        }
        assert_eq!(at, flat.len(), "every state element is accounted for");
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        println!(
            "RECEIPT chunk {i}: step {step_time:?}; logits error {logits:.3e}; worst KV error {kv:.3e} \
             ({worst_state}) over {} states; argmax npu {} oracle {}",
            state_names.len(),
            argmax(&got_logits),
            argmax(&want_logits),
        );
        assert_eq!(
            argmax(&got_logits),
            argmax(&want_logits),
            "chunk {i}: the greedy token"
        );
        worst_kv = worst_kv.max(kv);
        worst_logits = worst_logits.max(logits);
    }
    println!(
        "RECEIPT worst: logits {worst_logits:.3e}, KV {worst_kv:.3e} (bound {RELATIVE_BOUND})"
    );
    engine.unload(exe).unwrap();
    drop(lock);
}

/// POOT-1735: a two-row step (`rows = 2`, 8 tokens per row, 14 query heads over 2 key/value heads of 64) of the
/// shipped Qwen2 tracer compiles and matches the F32 CPU oracle on the Intel NPU over both `KvLayout::Contiguous`
/// and `KvLayout::Paged`, with distinct token ids and causal positions per row.
///
/// Mutation: lower `VpuOp::Add` with `auto_broadcast="numpy"` and no explicit `Broadcast` (`binary(e, &name,
/// "Add")` in `emit_vpu`); `vpux-compiler` 8.3 aborts in `DecomposeAttention` with `Got non broadcastable
/// dimensions pair : '28' and 4'`.
#[test]
fn two_rows_of_a_grouped_query_step_match_the_oracle_on_the_npu() {
    const ROWS: usize = 2;
    const TOKENS: usize = 8;
    const CAP: usize = 32;
    const POOL_SLOTS: usize = 64;
    const VOCAB: usize = 64;

    let lock = common::lock();
    let config = VpuConfig {
        run_timeout: Duration::from_secs(60),
        cache_dir: None,
        step_widths: StepWidths::new([ROWS * TOKENS]).unwrap(),
    };
    let Some(device) = open_or_skip(DeviceBackend::IntelNpu, VpuDevice::open_with(config)) else {
        return;
    };
    let mut engine = Engine::new(device);

    let mapped = Dense::new(Family::Qwen2)
        .vocab(VOCAB)
        .dims(896, 256, 2)
        .heads(14, 2)
        .head_dim(64)
        .max_positions(CAP)
        .build(
            Projections::Bf16,
            DType::F32,
            Some(&|name, shape| {
                let n = shape.iter().product();
                let values = random(n, name.len() as u64 + 1);
                if name.contains("norm") {
                    values.iter().map(|u| 1.0 + 0.2 * u).collect()
                } else {
                    values.iter().map(|u| 0.05 * u).collect()
                }
            }),
        );
    let formats = WeightFormats::from_weight_map(&mapped.map);
    let target = engine.device().target();
    let options = engine
        .compile_options(CompileLimits::STANDARD)
        .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);
    let i32_bytes =
        |words: &[i32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };

    for (label, kv) in [
        ("contiguous", KvLayout::Contiguous),
        (
            "paged",
            KvLayout::Paged {
                pool_slots: NonZeroUsize::new(POOL_SLOTS).unwrap(),
                seqs: NonZeroUsize::new(ROWS).unwrap(),
            },
        ),
    ] {
        let shape = StepShape::new(
            NonZeroUsize::new(ROWS).unwrap(),
            NonZeroUsize::new(TOKENS).unwrap(),
            NonZeroUsize::new(CAP).unwrap(),
        )
        .with_kv_dtype(KvDtype::F16)
        .with_kv(kv);
        let traced = mapped
            .model
            .trace(
                &StepSpec::step(shape),
                poot_graph_ir::TraceLimits::for_tests_with_tokens(
                    NonZeroUsize::new(ROWS * TOKENS).unwrap(),
                ),
            )
            .unwrap();
        let traced = bind_packed_weights(&traced, &formats).unwrap();
        let program: StagedProgram =
            compile_single(&traced, target, &options).expect("the two-row GQA step compiles");
        let narrowed = program.stages().next().unwrap().2.graph().clone();
        let reader = compile_single(&state_reader(&narrowed), target, &options)
            .expect("the reader compiles");

        let exe = engine
            .load_weights(Arc::clone(&mapped.store), Arc::clone(&mapped.map), None)
            .unwrap();
        let started = Instant::now();
        let entry = engine.add_entry(exe, &program).unwrap();
        let read_entry = engine.add_entry(exe, &reader).unwrap();
        println!("RECEIPT {label}: vendor compile {:?}", started.elapsed());

        let mut reference_state: Vec<HostTensor> = traced
            .state()
            .map(|(input, _)| {
                if traced.meta(input).name().as_deref() == Some("kv.table") {
                    // Sequence 0 owns blocks [0, 1] (slots 0..32); sequence 1 owns [3, 2] (slots 48..64, 32..48).
                    HostTensor::i32(vec![ROWS, 2], vec![0, 1, 3, 2])
                } else {
                    zeros_like(&traced, input)
                }
            })
            .collect();
        if matches!(kv, KvLayout::Paged { .. }) {
            for (row, blocks) in [(0, [0i32, 1]), (1, [3i32, 2])] {
                let bytes = i32_bytes(&blocks);
                engine
                    .write_state_range(
                        exe,
                        "kv.table",
                        row,
                        0,
                        HostView::new(DType::I32, blocks.len(), &bytes).unwrap(),
                    )
                    .unwrap();
            }
        }

        let float_states: Vec<(usize, String)> = narrowed
            .state()
            .enumerate()
            .filter(|(_, (input, _))| narrowed.aval(*input).dtype != DType::I32)
            .map(|(idx, (input, _))| (idx, narrowed.meta(input).name().unwrap().into_owned()))
            .collect();

        // Step 0: both rows start at 0..8 with distinct tokens.
        // Step 1: row 0 continues at 8..16, row 1 at 4..12, so the two rows carry distinct causal masks.
        let step_specs: [([usize; ROWS], [i32; ROWS * TOKENS]); 2] = [
            (
                [0, 0],
                [1, 2, 3, 4, 5, 6, 7, 8, 17, 18, 19, 20, 21, 22, 23, 24],
            ),
            (
                [8, 4],
                [
                    9, 10, 11, 12, 13, 14, 15, 16, 25, 26, 27, 28, 29, 30, 31, 32,
                ],
            ),
        ];
        let state_read = [0i32, 1];
        let state_read_bytes = i32_bytes(&state_read);
        for (step_idx, (starts, tokens)) in step_specs.iter().enumerate() {
            let pos: Vec<i32> = starts
                .iter()
                .flat_map(|&start| (start..start + TOKENS).map(|p| p as i32))
                .collect();
            let token_bytes = i32_bytes(tokens);
            let pos_bytes = i32_bytes(&pos);
            let write_slots: Vec<i32> = (starts[0]..starts[0] + TOKENS)
                .chain((48 + starts[1])..(48 + starts[1] + TOKENS))
                .map(|s| s as i32)
                .collect();
            let write_map = ForwardSlotMap::new(write_slots.clone(), POOL_SLOTS).unwrap();

            let mut inputs = StepInputs::new();
            inputs.push(
                SlotKey::new(Slot::Token, None),
                &[ROWS, TOKENS],
                HostView::new(DType::I32, tokens.len(), &token_bytes).unwrap(),
            );
            inputs.push(
                SlotKey::new(Slot::Pos, None),
                &[ROWS, TOKENS],
                HostView::new(DType::I32, pos.len(), &pos_bytes).unwrap(),
            );
            let mut oracle_slots = vec![
                (
                    SlotKey::new(Slot::Token, None),
                    HostTensor::i32(vec![ROWS, TOKENS], tokens.to_vec()),
                ),
                (
                    SlotKey::new(Slot::Pos, None),
                    HostTensor::i32(vec![ROWS, TOKENS], pos),
                ),
            ];
            if matches!(kv, KvLayout::Paged { .. }) {
                inputs.push(
                    SlotKey::new(Slot::Activation, Some("state_read")),
                    &[ROWS],
                    HostView::new(DType::I32, state_read.len(), &state_read_bytes).unwrap(),
                );
                inputs.push_write_map(SlotKey::new(Slot::WriteMap, Some("write")), &write_map);
                oracle_slots.push((
                    SlotKey::new(Slot::Activation, Some("state_read")),
                    HostTensor::i32(vec![ROWS], state_read.to_vec()),
                ));
                oracle_slots.push((
                    SlotKey::new(Slot::WriteMap, Some("write")),
                    HostTensor::i32(vec![ROWS * TOKENS], write_slots),
                ));
            }

            let got = engine
                .step(exe, entry, &inputs, &mut NoSync)
                .unwrap()
                .to_host()
                .unwrap();
            let (reference, next) = eval_mapped(
                &traced,
                &mapped.store,
                &mapped.map,
                &oracle_slots,
                &reference_state,
            );
            reference_state = next;
            assert_eq!(got.shape(), &[ROWS, 1, VOCAB]);
            let got_logits = got.to_f32().unwrap();
            let want_logits = reference.to_f32().unwrap();
            assert_ne!(
                &got_logits[..VOCAB],
                &got_logits[VOCAB..],
                "{label} step {step_idx}: distinct rows produce distinct logits"
            );
            let logits_err = within_bound(
                &format!("{label} step {step_idx} logits"),
                &got_logits,
                &want_logits,
            );

            let flat = engine
                .step(exe, read_entry, &StepInputs::new(), &mut NoSync)
                .unwrap()
                .to_host()
                .unwrap();
            let flat = flat.to_f32().unwrap();
            let mut at = 0;
            let mut worst_kv = 0.0f32;
            for (state_idx, name) in &float_states {
                let want = reference_state[*state_idx].to_f32().unwrap();
                let got_state = &flat[at..at + want.len()];
                at += want.len();
                let err = within_bound(
                    &format!("{label} step {step_idx} state {name}"),
                    got_state,
                    &want,
                );
                worst_kv = worst_kv.max(err);
            }
            assert_eq!(
                at,
                flat.len(),
                "{label}: every float state element accounted for"
            );
            println!(
                "RECEIPT {label} step {step_idx}: logits error {logits_err:.3e}, worst KV error {worst_kv:.3e} (bound {RELATIVE_BOUND})"
            );
        }
        engine.unload(exe).unwrap();
    }
    drop(lock);
}
