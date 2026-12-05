//! POOT-1726: greedy `SampleToken` (`SampleRule::Greedy`) over arbitrary vocabulary sizes up to
//! Qwen2.5-0.5B's `151_936` on the real XDNA2 NPU (`/dev/accel/accel0`), through `poot_graph_plan::compile`,
//! Peano + IRON, the shared `Engine`, and XRT.
//!
//! Verifies bit-for-bit agreement with the CPU oracle (`poot-eval`) and the shared parity contract
//! (`poot-executor-parity::sample_token`): lowest index wins on ties (including across vocabulary chunk
//! boundaries and `-0.0` vs `+0.0`), and any `NaN`, `+inf` or `-inf` logit forces `(0, lowest_non_finite_index)`
//! so the driver refuses non-finite logits by name (`SamplerFault::NonFiniteLogit`).
//!
//! ```text
//! nix develop .#npu -c cargo nextest run -p poot-npu --features xdna --test aie_greedy --test-threads=1
//! ```

#![cfg(feature = "xdna")]

mod common;

use poot_eval::test_support::StepFixture;
use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::Device;
use poot_executor_parity::sample_token::{assert_greedy_pick_is_exact, greedy_pair};
use poot_executor_parity::{Fixture, run_outputs};
use poot_graph_ir::op::SampleRule;
use poot_graph_ir::{Builder, Slot, TensorType};
use poot_graph_plan::{
    AieSchedule, Capability, CompileError, CompileLimits, CompileOptions, KernelChoice, PlanError,
    compile,
};
use poot_kernelgen::{AieRunTiling, ErrorBound, GreedyPickCut};
use poot_quant::weights::WeightStore;
use poot_tensor::{DType, HostTensor};

use common::{npu, slot_key};

/// Qwen2.5-0.5B vocabulary width (`151_936 = 32 * 4748`).
const PRODUCTION_VOCAB: usize = 151_936;
/// Vocabulary chunk size chosen for `PRODUCTION_VOCAB` on XDNA2 (`4748 * 4 * 2 = 37,984 B <= 64,512 B`).
const CHUNK_V: usize = 4_748;

fn pairs(tensor: &HostTensor) -> Vec<(i32, i32)> {
    tensor
        .as_i32()
        .expect("SampleToken publishes I32 pairs")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[token, flag]| (token, flag))
        .collect()
}

/// Every shared greedy-pick parity case (`greedy_unique_maxima`, `greedy_tie_across_a_chunk_boundary`,
/// `greedy_all_equal_and_signed_zero`, `greedy_non_finite_row_forces_token_zero`,
/// `greedy_single_chunk_ties`, `greedy_production_vocab` at `[4, 151_936]`) matches the CPU oracle and the
/// contract bit-for-bit on the real XDNA2 NPU.
///
/// Mutation: change `BinOp::Gt` to `BinOp::Ge` in `poot-kernelgen`'s `greedy_pick::update_candidate`; the
/// tie cases fail naming the wrong (later) token index.
#[test]
fn greedy_pick_parity_bank_is_exact_on_the_npu() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    assert_greedy_pick_is_exact(&mut npu.engine, target);
}

/// The exact Qwen2.5-0.5B step-graph shape `F32[1, 1, 151_936] -> I32[1, 1, 2]` compiles to one
/// vocab-streamed tile (`tiles = 1, steps = 32, chunk_v = 4748`) with a 5-word `I32` scratch state and
/// replays across six changing steps on one compiled recording: deep-chunk winner (`index 100_000`), exact
/// tie across the AIE chunk boundary (`4747` vs `4748`), signed-zero tie (`-0.0` vs `+0.0`), `NaN` in a
/// later chunk, `-inf` before `+inf` across later chunks, and a clean step after a faulted step (proving
/// step 0 resets tile-local scratch cleanly across replays).
///
/// Mutation: in `poot-kernelgen`'s `greedy_pick::update_candidate` flip `BinOp::Lt` on `mag < F32_INF_MAG`
/// to always treat logits as finite (or ignore `bad_idx`); the `NaN`/`+-inf` steps return `flag = -1`
/// instead of flagging the lowest non-finite index with `token = 0`.
#[test]
fn qwen2_vocab_greedy_pick_replays_ties_and_non_finite_across_chunks_on_the_npu() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();

    let b = Builder::for_tests();
    let x = b
        .slot_named(
            Slot::Activation,
            "logits",
            TensorType::f32(vec![1, 1, PRODUCTION_VOCAB]),
        )
        .unwrap();
    let out = b
        .sample_token(SampleRule::Greedy, x, None, None, None)
        .unwrap();
    let graph = b.finish(out).unwrap();

    let program = compile(
        &graph,
        &target,
        &CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    )
    .expect("F32[1, 1, 151_936] greedy SampleToken compiles for XDNA2");
    assert_eq!(program.regions().len(), 1, "one region expected");
    let eqn = program.graph().eqns().last().unwrap();
    assert!(
        matches!(
            program.kernel_choice(eqn),
            KernelChoice::Serialized {
                contract,
                schedule: AieSchedule::Run(run),
                ..
            } if contract.bound == ErrorBound::Exact
                && matches!(
                    run.tiling,
                    AieRunTiling::GreedyPick {
                        tiles: 1,
                        steps: 32,
                        cut: GreedyPickCut::Vocab { chunk_v: CHUNK_V },
                    }
                )
        ),
        "expected Exact vocab-streamed GreedyPick (tiles=1, steps=32, chunk_v={CHUNK_V}), got {:?}",
        program.kernel_choice(eqn)
    );

    let ramp = |base: f32| -> Vec<f32> {
        (0..PRODUCTION_VOCAB)
            .map(|i| base - (i as f32) * 1e-4)
            .collect()
    };
    let with = |mut row: Vec<f32>, edits: &[(usize, f32)]| -> Vec<f32> {
        for &(i, v) in edits {
            row[i] = v;
        }
        row
    };

    let step_rows = vec![
        // Step 0: unique winner deep in chunk 21 (`100_000` of `151_936`).
        with(ramp(-1.0), &[(100_000, 12.5)]),
        // Step 1: exact tie straddling the AIE chunk boundary (`4747` in chunk 0, `4748` in chunk 1, and last index).
        with(
            ramp(-1.0),
            &[
                (CHUNK_V - 1, 7.25),
                (CHUNK_V, 7.25),
                (PRODUCTION_VOCAB - 1, 7.25),
            ],
        ),
        // Step 2: signed-zero tie straddling the AIE chunk boundary (`-0.0` at 4747, `+0.0` at 4748).
        with(
            vec![-1.0f32; PRODUCTION_VOCAB],
            &[(CHUNK_V - 1, -0.0), (CHUNK_V, 0.0), (100_000, -0.0)],
        ),
        // Step 3: NaN in chunk 21 (`100_005`) while chunk 0 has a large finite maximum (`50.0` at index 3).
        with(ramp(-1.0), &[(3, 50.0), (100_005, f32::NAN)]),
        // Step 4: -inf in chunk 10 (`47_480`) before +inf in chunk 20 (`94_960`) and NaN at `151_935`.
        with(
            ramp(-1.0),
            &[
                (10, 99.0),
                (CHUNK_V * 10, f32::NEG_INFINITY),
                (CHUNK_V * 20, f32::INFINITY),
                (PRODUCTION_VOCAB - 1, f32::NAN),
            ],
        ),
        // Step 5: clean step replayed immediately after faulted steps -> scratch must reset cleanly.
        with(ramp(-1.0), &[(PRODUCTION_VOCAB - 1, 4.5)]),
    ];
    let expected_pairs = [
        (100_000, -1),
        ((CHUNK_V - 1) as i32, -1),
        ((CHUNK_V - 1) as i32, -1),
        (0, 100_005),
        (0, (CHUNK_V * 10) as i32),
        ((PRODUCTION_VOCAB - 1) as i32, -1),
    ];

    let steps: Vec<Vec<StepFixture>> = step_rows
        .iter()
        .map(|row| {
            vec![StepFixture {
                key: slot_key("logits"),
                tensor: HostTensor::f32(vec![1, 1, PRODUCTION_VOCAB], row.clone()),
            }]
        })
        .collect();
    let fixture = Fixture {
        name: "qwen2_vocab_greedy_pick_replay",
        graph,
        store: WeightStore::builder().build(),
        steps,
    };

    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = run_outputs(&mut npu.engine, target, &fixture).expect("XDNA2 replay succeeds");
    assert_eq!(outputs.len(), step_rows.len());
    for (step, ((got, row), &want_pair)) in outputs
        .iter()
        .zip(&step_rows)
        .zip(&expected_pairs)
        .enumerate()
    {
        assert_eq!(greedy_pair(row), want_pair, "step {step}: contract pair");
        let want_oracle = oracle(&fixture.steps[step]);
        assert_eq!(got.shape(), &[1, 1, 2], "step {step}: shape");
        assert_eq!(got.dtype(), DType::I32, "step {step}: dtype");
        assert_eq!(
            got.view().bytes(),
            want_oracle.view().bytes(),
            "step {step}: NPU output differs from CPU oracle"
        );
        assert_eq!(pairs(got), [want_pair], "step {step}: decoded pair");
    }
    // Verify the one compiled artifact ran once per step (6 runs, 1 context).
    assert_eq!(npu.engine.device().kernel_runs(), step_rows.len() as u64);
}

/// Non-greedy `SampleToken` rules (`Gumbel`, `GumbelTopK`, `GumbelTopKTopP`) remain refused with
/// `Capability::GpuOnly` against the real XDNA2 device target.
#[test]
fn non_greedy_sample_rules_are_refused_with_gpu_only_on_the_npu() {
    let Some(npu) = npu() else { return };
    let target = npu.engine.device().target();
    for rule in [
        SampleRule::Gumbel,
        SampleRule::GumbelTopK,
        SampleRule::GumbelTopKTopP,
    ] {
        let b = Builder::for_tests();
        let logits = b.constant("logits", TensorType::f32(vec![1, 32])).unwrap();
        let noise = b.constant("noise", TensorType::f32(vec![1, 32])).unwrap();
        let params_cols = if rule == SampleRule::GumbelTopKTopP {
            4
        } else {
            3
        };
        let params = b
            .constant("params", TensorType::f32(vec![1, params_cols]))
            .unwrap();
        let top_k = if rule == SampleRule::Gumbel {
            None
        } else {
            Some(
                b.constant("top_k", TensorType::new(vec![1], DType::I32))
                    .unwrap(),
            )
        };
        let out = b
            .sample_token(rule, logits, Some(noise), Some(params), top_k)
            .unwrap();
        let graph = b.finish(out).unwrap();
        let err = compile(
            &graph,
            &target,
            &CompileOptions {
                npu: Some(poot_npu::npu_lowering()),
                ..CompileOptions::new(CompileLimits::STANDARD)
            },
        )
        .expect_err("non-greedy rule must be refused on XDNA2");
        assert!(
            matches!(
                &err,
                CompileError::Plan(plan_err)
                    if matches!(
                        plan_err.as_ref(),
                        PlanError::Refused(r) if r.missing == Capability::GpuOnly
                    )
            ),
            "{rule:?}: expected Capability::GpuOnly, got {err:?}"
        );
    }
}
