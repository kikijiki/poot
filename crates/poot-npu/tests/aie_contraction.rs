//! POOT-1283, POOT-1665: contraction on the XDNA2 NPU, against the numerical contract the planner attached to it.
//!
//! A dense `[M, K] x [K, N]` matmul to F32 is cut by the NPU's lowering as far as the tile memory requires: one
//! tile in one run, `K` streamed through the object FIFOs, and `N` split over several tiles. Under the `exact`
//! operand-precision policy an F32 matmul runs the scalar F32 schedule; under the default policy a matmul that
//! cuts into whole fragments is narrowed to bf16 and runs on the core's matrix unit. Each row drives the
//! production route: `poot_graph_plan::compile` plans the contraction and its tiling, the real Peano and IRON
//! driver link it, the engine loads it and XRT runs it, and the result is compared with the CPU oracle's under
//! the contract read back from the compiled program. Each row also checks the tiling it claims to cover, and
//! that the whole contraction ran in one invocation. A box without the NPU or the toolchain fails these rows
//! when `POOT_REQUIRE_NPU=1`; it never passes them silently.
//!
//! ```text
//! nix develop .#npu -c cargo nextest run -p poot-npu --features xdna --test aie_contraction --test-threads=1
//! ```

#![cfg(feature = "xdna")]

mod common;

use std::time::Duration;

use poot_eval::test_support::StepFixture;
use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::Device;
use poot_executor_parity::Fixture;
use poot_graph_ir::op::OpKind;
use poot_graph_ir::{Builder, FragmentDtype, MatmulPrecision, OperandPrecision, Slot, TensorType};
use poot_graph_plan::{
    AieSchedule, Capability, CompileLimits, CompileOptions, KernelChoice, Program, Target, compile,
};
use poot_kernelgen::{AieMultiply, FragmentOperand, NumericalContract};
use poot_npu::XdnaConfig;
use poot_npu_artifacts::AieLimitRefusal;
use poot_target::Queried;
use poot_tensor::DType;
use poot_tensor::HostTensor;
use poot_tensor::float::{bf16_to_f32, f32_to_bf16};

use common::{Const, Stream, constant, constant_bf16, npu, refusal_of, slot_key, store};
use poot_npu::test_support::worst_against;

/// A matmul of constants `a [m, k]` and `b [k, n]`, with the magnitude sum `|a| |b|` of every output, which
/// the contract's bound is relative to.
struct Case {
    name: &'static str,
    fixture: Fixture,
    extents: [usize; 3],
    /// The tiling the row covers, as (tiles, runs of `K`).
    tiling: (usize, usize),
    terms: Vec<f32>,
}

fn magnitude_sums(a: &[f32], b: &[f32], [m, k, n]: [usize; 3]) -> Vec<f32> {
    (0..m * n)
        .map(|i| {
            (0..k)
                .map(|kk| (a[(i / n) * k + kk] * b[kk * n + i % n]).abs())
                .sum()
        })
        .collect()
}

fn matmul(name: &'static str, extents: [usize; 3], tiling: (usize, usize), seed: u64) -> Case {
    let [m, k, n] = extents;
    let mut s = Stream(seed);
    let a = s.linear(m * k, -8.0, 8.0);
    let b = s.linear(k * n, -8.0, 8.0);
    let builder = Builder::for_tests();
    let x = builder.constant("a", TensorType::f32(vec![m, k])).unwrap();
    let w = builder.constant("b", TensorType::f32(vec![k, n])).unwrap();
    let out = builder.matmul(x, w).unwrap();
    let consts: [Const; 2] = [
        constant("a", &[m, k], |i| a[i]),
        constant("b", &[k, n], |i| b[i]),
    ];
    Case {
        name,
        fixture: Fixture {
            name,
            graph: builder.finish(out).unwrap(),
            store: store(&consts),
            steps: vec![Vec::new()],
        },
        extents,
        tiling,
        terms: magnitude_sums(&a, &b, extents),
    }
}

/// `x @ x` of one square constant: both operands are one value, so the region reads one host binding that
/// feeds two streams.
fn square(name: &'static str, n: usize, tiling: (usize, usize)) -> Case {
    let mut s = Stream(0x2545_F491_4F6C_DD1D);
    let x = s.linear(n * n, -4.0, 4.0);
    let builder = Builder::for_tests();
    let value = builder.constant("x", TensorType::f32(vec![n, n])).unwrap();
    let out = builder.matmul(value, value).unwrap();
    Case {
        name,
        fixture: Fixture {
            name,
            graph: builder.finish(out).unwrap(),
            store: store(&[constant("x", &[n, n], |i| x[i])]),
            steps: vec![Vec::new()],
        },
        extents: [n, n, n],
        tiling,
        terms: magnitude_sums(&x, &x, [n, n, n]),
    }
}

/// `fixture` compiled for `target` under the operand-precision policy `policy`.
fn compiled(fixture: &Fixture, target: &Target, policy: MatmulPrecision) -> Program {
    compile(
        &fixture.graph,
        target,
        &CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        }
        .with_matmul_precision(policy),
    )
    .unwrap_or_else(|e| {
        panic!(
            "{}: the graph does not compile for the NPU: {e}",
            fixture.name
        )
    })
}

/// The contract, multiply and tiling the planner gave the program's one matmul, and the precision it reads its
/// operands at.
struct Planned {
    contract: NumericalContract,
    multiply: AieMultiply,
    /// (tiles, runs)
    tiling: (usize, usize),
    precision: OperandPrecision,
}

fn planned(program: &Program, name: &str) -> Planned {
    let matmuls: Vec<_> = program
        .graph()
        .eqns()
        .iter()
        .filter(|eqn| {
            matches!(
                eqn.op,
                OpKind::MatMul { .. } | OpKind::DenseContraction { .. }
            )
        })
        .collect();
    let [eqn] = matmuls.as_slice() else {
        panic!("{name}: expected one matmul, found {}", matmuls.len());
    };
    match program.kernel_choice(eqn) {
        KernelChoice::Serialized {
            contract,
            schedule: AieSchedule::Contraction(contraction),
            ..
        } => Planned {
            contract: *contract,
            multiply: contraction.multiply,
            tiling: (contraction.tiling.tiles(), contraction.tiling.steps()),
            precision: eqn.op.operand_precision().unwrap_or_default(),
        },
        other => panic!("{name}: the matmul is planned as {other:?}"),
    }
}

/// Run each case on the NPU and hold every element to its contract; a failure names the case and element.
fn check(cases: Vec<Case>) {
    let mut failures = Vec::new();
    for case in cases {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let program = compiled(&case.fixture, &target, MatmulPrecision::Exact);
        let Planned {
            contract,
            multiply,
            tiling,
            ..
        } = planned(&program, case.name);
        assert_eq!(
            multiply,
            AieMultiply::ScalarF32,
            "{}: the scalar schedule",
            case.name
        );
        assert_eq!(
            tiling, case.tiling,
            "{}: the tiling the row covers (tiles, runs)",
            case.name
        );
        assert_eq!(program.regions().len(), 1, "{}: one artifact", case.name);
        let mut oracle = oracle_for(&case.fixture.graph, &case.fixture.store);
        let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &case.fixture)
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        assert_eq!(
            npu.engine.device().kernel_runs(),
            1,
            "{}: the whole contraction is one invocation",
            case.name
        );
        let want = oracle(&case.fixture.steps[0]);
        let [m, _, n] = case.extents;
        assert_eq!(outputs[0].shape(), want.shape(), "{}: shape", case.name);
        assert_eq!(outputs[0].shape(), [m, n], "{}: shape", case.name);
        let (got, want) = (outputs[0].to_f32().unwrap(), want.to_f32().unwrap());
        let (worst, at) = worst_against(&contract, &[], &case.terms, &got, &want);
        eprintln!(
            "{}: {} tiles x {} runs, {} worst error/allowed {worst:.4}",
            case.name, tiling.0, tiling.1, contract.id
        );
        if worst > 1.0 {
            failures.push(format!(
                "{} ({}): element {at} (row {}, column {}) of {}: the NPU computed {}, the oracle {}, \
                 the contract allows {:?} of the magnitude sum {}",
                case.name,
                contract.id,
                at / n,
                at % n,
                got.len(),
                got[at],
                want[at],
                contract.bound,
                case.terms[at]
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// SC-001: a contraction inside one tile's memory budget is a scalar tiled schedule on one core, run in one
/// invocation, every element within its contract. The shapes have an even and an odd `K`, a single output row
/// and non-square outputs.
///
/// Mutation: swap the K-loop operand index in `matmul_batched_impl` (read `a[pb]` and `b[pa]`); every case
/// reads the operands at each other's offsets and fails on the first element outside the bound.
#[test]
fn a_contraction_within_one_tile_runs_on_one_core_and_meets_its_contract() {
    check(vec![
        matmul(
            "one tile 32x64x32",
            [32, 64, 32],
            (1, 1),
            0x9E37_79B9_7F4A_7C15,
        ),
        matmul(
            "one tile 16x37x24",
            [16, 37, 24],
            (1, 1),
            0xBF58_476D_1CE4_E5B9,
        ),
        matmul(
            "one tile 1x96x80",
            [1, 96, 80],
            (1, 1),
            0x94D0_49BB_1331_11EB,
        ),
    ]);
}

/// SC-002: `K` past one tile's budget streams through the object FIFOs in runs, the core holding its output
/// across them; an output past one tile's budget splits `N` over compute tiles, each streaming its own columns
/// of `B` and draining its own columns of the result; and both at once. Every element meets the same contract
/// as the uncut contraction.
///
/// Mutation: drop one tile's share of `N`: in `aie-link/poot-aie-link.py`, skip the last host drain of the
/// runtime sequence (`transfers[:-1]`); the last tile's columns are never written and every multi-tile row
/// fails on them (or the run times out waiting for the undrained stream).
/// Mutation: start the carried program's accumulator at zero (the `AccumulatorStart::Carried` arm of
/// `matmul_batched_impl` reading `0.0`); every streamed case fails.
#[test]
fn a_streamed_and_a_multi_tile_contraction_meet_the_same_contract() {
    check(vec![
        matmul(
            "streamed 8x1024x64",
            [8, 1024, 64],
            (1, 16),
            0xD6E8_FEB8_6659_FD93,
        ),
        matmul(
            "multi-tile 64x8x512",
            [64, 8, 512],
            (8, 1),
            0xA076_1D64_78BD_642F,
        ),
        matmul(
            "multi-tile streamed 64x64x512",
            [64, 64, 512],
            (8, 4),
            0xE703_7ED1_A0B4_28DB,
        ),
        matmul(
            "two tiles 48x40x256",
            [48, 40, 256],
            (2, 4),
            0x8EBC_6AF0_9C88_C6E3,
        ),
        // 2 tiles x 4 runs is exactly the 64512 bytes of the tile.
        square("self product 96", 96, (2, 4)),
    ]);
}

/// SC-002: the shim's bounds are on each loop the driver passes it, so a contraction whose runs of `K`
/// continue one another across thousands of rows still streams. `[8, 2048] x [2048, 2048]` and
/// `[64, 2048] x [2048, 512]` hand the shim runs of rows and counts of runs that are each within the bound.
/// `[1100, 1] x [1, 8]` drains each tile's output through two loops whose outer one is past 1023, and
/// `[2, 2^20] x [2^20, 1]` reads `A` with a stride of exactly 2^20, the largest the shim takes.
///
/// Mutation: bound the two innermost merged loops in `validate_shim_transfer` (merge a loop into the one
/// inside it where it continues it, then bound two); the first two shapes are refused as `AieSchedule`.
#[test]
fn a_contraction_with_long_shim_transfers_meets_the_same_contract() {
    check(vec![
        matmul(
            "prompt step 8x2048x2048",
            [8, 2048, 2048],
            (8, 128),
            0x2127_599B_F432_5C37,
        ),
        matmul(
            "prompt step 64x2048x512",
            [64, 2048, 512],
            (8, 128),
            0x880B_6E6F_1B87_3593,
        ),
        matmul(
            "two-loop output 1100x1x8",
            [1100, 1, 8],
            (2, 1),
            0x4CF5_AD43_2745_937F,
        ),
        matmul(
            "the largest stride 2x1048576x1",
            [2, 1 << 20, 1],
            (1, 2048),
            0x1B87_3593_CC9E_2D51,
        ),
    ]);
}

/// A contraction that fits one tile is an ordinary tile of a region: it chains with the equation that reads
/// its result over an on-chip FIFO, in one artifact and one invocation. A tiled contraction beside an add is
/// two regions, the contraction alone in its own.
///
/// Mutation: treat every contraction as tiled in `aie_region_recipe` (replace the `tiles > 1 || steps > 1`
/// filter with `true`): the one-tile contraction no longer shares its region, and the first program is two.
#[test]
fn a_one_tile_contraction_chains_and_a_tiled_one_is_a_region_of_its_own() {
    for ([m, k, n], regions) in [([16, 32, 16], 1), ([8, 1024, 64], 2)] {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let mut s = Stream(0x1571_6B67_C3B6_2D4F);
        let a = s.linear(m * k, -2.0, 2.0);
        let b = s.linear(k * n, -2.0, 2.0);
        let builder = Builder::for_tests();
        let x = builder.constant("a", TensorType::f32(vec![m, k])).unwrap();
        let w = builder.constant("b", TensorType::f32(vec![k, n])).unwrap();
        let bias = builder.constant("c", TensorType::f32(vec![m, n])).unwrap();
        let product = builder.matmul(x, w).unwrap();
        let out = builder
            .binary(poot_graph_ir::ElementwiseBinOp::Mul, product, bias)
            .unwrap();
        let fixture = Fixture {
            name: "matmul then mul",
            graph: builder.finish(out).unwrap(),
            store: store(&[
                constant("a", &[m, k], |i| a[i]),
                constant("b", &[k, n], |i| b[i]),
                // Powers of two: the product with the contraction's result rounds nothing, so the
                // contraction's contract, scaled, covers the output.
                constant("c", &[m, n], |i| if i % 2 == 0 { 2.0 } else { -0.5 }),
            ]),
            steps: vec![Vec::new()],
        };
        let program = compiled(&fixture, &target, MatmulPrecision::Exact);
        assert_eq!(program.regions().len(), regions, "[{m}, {k}] x [{k}, {n}]");
        let contract = planned(&program, fixture.name).contract;
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
            .expect("the program runs on the NPU");
        assert_eq!(npu.engine.device().kernel_runs(), regions as u64);
        let want = oracle(&fixture.steps[0]);
        let want = want.to_f32().unwrap();
        let terms: Vec<f32> = magnitude_sums(&a, &b, [m, k, n])
            .into_iter()
            .enumerate()
            .map(|(i, sum)| sum * if i % 2 == 0 { 2.0 } else { 0.5 })
            .collect();
        let got = outputs[0].to_f32().unwrap();
        let (worst, at) = worst_against(&contract, &[], &terms, &got, &want);
        assert!(
            worst <= 1.0,
            "[{m}, {k}] x [{k}, {n}]: element {at}: the NPU computed {}, the oracle {}",
            got[at],
            want[at]
        );
    }
}

/// SC-002: a shape no tiling fits within the device's limits is refused as `Capability::AieSchedule` when it is
/// planned, before any body is compiled or anything linked. `M` is not cut, which leaves such shapes:
/// `[8192, 4] x [4, 4]` needs more than a tile for one column of its output and one run of `A`;
/// `[1024, 16] x [16, 1]` fits a tile only with `K` streamed, where `A`'s shim transfer then has an inner loop
/// of 1024 rows, one more than the shim links; and `[2, 2^20 + 512] x [2^20 + 512, 1]` reads `A` with a
/// stride past the shim's. One row fewer than 1024 links and runs.
///
/// Mutation: drop the tile-memory bound (the `validate_recipe_tile_local` call in `validate_region_recipe`):
/// the planner picks the one-tile tiling of the first shape, and the link fails in `aiecc` ("buffer
/// descriptor length (32768 32-bit words) exceeds the maximum of 16383") where the row expects the typed
/// refusal.
/// Mutation: drop the shim bound (the `validate_shim_transfer` loop): the second shape plans and its link fails
/// in `aiecc` ("Buffer descriptor length does not match").
/// Mutation: drop the stride bound (the second loop of `validate_shim_transfer`): the third shape plans and its
/// link fails in `aiecc` ("exceeds the [1:1048576] range").
#[test]
fn a_contraction_no_tiling_fits_is_refused_before_linking() {
    // Prime M > MAX_INVOCATIONS (4096) with K too wide for Mode M or stride > 2^20 cannot be tiled.
    for [m, k, n] in [[8191, 8191, 4], [5003, 8192, 1], [5003, (1 << 20) + 512, 1]] {
        let Some(npu) = npu() else { return };
        let target = npu.engine.device().target();
        let builder = Builder::for_tests();
        let x = builder.constant("a", TensorType::f32(vec![m, k])).unwrap();
        let w = builder.constant("b", TensorType::f32(vec![k, n])).unwrap();
        let out = builder.matmul(x, w).unwrap();
        let graph = builder.finish(out).unwrap();
        let admitted = compile(
            &graph,
            &target,
            &CompileOptions {
                npu: Some(poot_npu::npu_lowering()),
                ..CompileOptions::new(CompileLimits::STANDARD)
            },
        );
        assert!(
            admitted.is_err(),
            "[{m}, {k}, {n}] was unexpectedly admitted for the NPU"
        );
        let refusal = refusal_of(graph, target);
        assert_eq!(refusal.missing, Capability::AieSchedule, "[{m}, {k}, {n}]");
    }
    check(vec![matmul(
        "the longest shim loop 1023x16x1",
        [1023, 16, 1],
        (1, 4),
        0x5851_F42D_4C95_7F2D,
    )]);
}

/// A run is bounded by the work its busiest tile does: the driver ends a command after about 2 s, and a run
/// that is ended poisons the device. A device gives each tile three quarters of what it does at its slowest
/// within the sooner of the driver's limit and its own deadline, so a shorter deadline admits less. A shape
/// over that is refused when it is planned. `[511, 2^16] x [2^16, 1]` is 41.9 million of work on its one tile,
/// and takes longer than the driver allows. `[64, 2048] x [2048, 960]` is over the bound on 8 tiles and under
/// it on 12. `[4, 61440] x [61440, 720]` gives each of 15 tiles 11.98 million, 99.8 percent of the bound, in 480
/// runs: it runs, in about 1.35 s on an idle machine, so the margin under the driver's limit is itself under
/// test. A completion the device sees past its own deadline fails the run, and the driver ends one past 2 s.
///
/// Mutation: drop the work check in `choose_tiling`: the long shape plans, the driver ends its run
/// ("the command ended in state 8") and the row fails where it expects the refusal.
#[test]
fn a_contraction_longer_than_a_run_may_be_is_refused_or_split_further() {
    let budget = |run_timeout| {
        let (_lock, device) = common::device(XdnaConfig {
            run_timeout,
            ..XdnaConfig::default()
        })?;
        Some(device.caps().region.core_work_per_run)
    };
    // The sooner of the two deadlines: the driver's for the default 5 s and for a longer one.
    for (run_timeout, work) in [
        (XdnaConfig::default().run_timeout, 12_000_000),
        (Duration::from_secs(60), 12_000_000),
        (Duration::from_millis(500), 3_000_000),
    ] {
        let Some(declared) = budget(run_timeout) else {
            return;
        };
        assert_eq!(declared, Queried::Known(work), "{run_timeout:?}");
    }
    {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let case = matmul("past a run", [1, 1 << 24, 1], (0, 0), 1);
        let options = CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        };
        if compile(&case.fixture.graph, &target, &options).is_ok() {
            let ran = poot_executor_parity::run_outputs(&mut npu.engine, target, &case.fixture);
            panic!(
                "a run past the work bound was admitted; running it gave: {}",
                match ran {
                    Ok(_) => "a result".to_string(),
                    Err(e) => e.to_string(),
                }
            );
        }
        let refusal = refusal_of(case.fixture.graph.clone(), target);
        assert!(
            matches!(
                refusal.missing,
                Capability::AieLimit(AieLimitRefusal::Exceeded {
                    resource: "core work per run",
                    available: 12_000_000,
                    ..
                })
            ),
            "{:?}",
            refusal.missing
        );
    }
    check(vec![
        matmul(
            "split past the fewest tiles 64x2048x960",
            [64, 2048, 960],
            (12, 128),
            0x3C6E_F372_FE94_F82B,
        ),
        matmul(
            "at the bound 4x61440x720",
            [4, 61440, 720],
            (15, 480),
            0xA54F_F53A_5F1D_36F1,
        ),
    ]);
}

/// A narrowed matmul of constants: an F32 `A [m, k]` and a `B [k, n]` bound as `weight`, compiled under the
/// default operand-precision policy.
struct Narrowed {
    name: &'static str,
    extents: [usize; 3],
    weight: FragmentOperand,
    /// The tiling the row covers, as (tiles, runs of `K`).
    tiling: (usize, usize),
    a: Vec<f32>,
    b: Vec<f32>,
}

fn narrowed(
    name: &'static str,
    extents: [usize; 3],
    weight: FragmentOperand,
    tiling: (usize, usize),
    seed: u64,
) -> Narrowed {
    let [m, k, n] = extents;
    let mut s = Stream(seed);
    let a = s.heavy_tailed(m * k);
    let b = s.heavy_tailed(k * n);
    Narrowed {
        name,
        extents,
        weight,
        tiling,
        a,
        b,
    }
}

impl Narrowed {
    fn fixture(&self) -> Fixture {
        let [m, k, n] = self.extents;
        let builder = Builder::for_tests();
        let x = builder.constant("a", TensorType::f32(vec![m, k])).unwrap();
        let dtype = match self.weight {
            FragmentOperand::F32 => DType::F32,
            FragmentOperand::Bf16 => DType::BF16,
        };
        let w = builder
            .constant("b", TensorType::new(vec![k, n], dtype))
            .unwrap();
        let out = builder.matmul(x, w).unwrap();
        let (a, b) = (&self.a, &self.b);
        let weight = match self.weight {
            FragmentOperand::F32 => constant("b", &[k, n], |i| b[i]),
            FragmentOperand::Bf16 => constant_bf16("b", &[k, n], |i| b[i]),
        };
        Fixture {
            name: self.name,
            graph: builder.finish(out).unwrap(),
            store: store(&[constant("a", &[m, k], |i| a[i]), weight]),
            steps: vec![Vec::new()],
        }
    }

    /// The magnitude sums of the products the narrowed contraction adds: both operands rounded to bf16.
    fn terms(&self) -> Vec<f32> {
        let rounded = |values: &[f32]| -> Vec<f32> {
            values
                .iter()
                .map(|&v| bf16_to_f32(f32_to_bf16(v)))
                .collect()
        };
        magnitude_sums(&rounded(&self.a), &rounded(&self.b), self.extents)
    }
}

/// One narrowed case run on the NPU through the production route.
struct NarrowRun {
    contract: NumericalContract,
    got: Vec<f32>,
    /// The CPU oracle of the program's declared semantics, the contraction narrowed to bf16.
    want: Vec<f32>,
    terms: Vec<f32>,
}

/// Compile `case` for the NPU under the default policy, check that the precision pass narrowed it and the
/// planner put it on the matrix unit under the tiling the row covers, run it, and evaluate the oracle of the
/// declared semantics; `None` when the box has no NPU.
fn run_narrowed(case: &Narrowed) -> Option<NarrowRun> {
    let mut npu = npu()?;
    let target = npu.engine.device().target();
    let fixture = case.fixture();
    let program = compiled(&fixture, &target, MatmulPrecision::DEFAULT);
    let plan = planned(&program, case.name);
    assert_eq!(
        plan.precision,
        OperandPrecision::Narrow(FragmentDtype::Bf16),
        "{}: the precision pass narrows the contraction onto the matrix unit",
        case.name
    );
    assert_eq!(
        plan.multiply,
        AieMultiply::Bf16Fragments {
            a: FragmentOperand::F32,
            b: case.weight,
            out: FragmentOperand::F32,
        },
        "{}: the matrix unit's schedule",
        case.name
    );
    assert_eq!(
        plan.tiling, case.tiling,
        "{}: the tiling the row covers (tiles, runs)",
        case.name
    );
    assert_eq!(program.regions().len(), 1, "{}: one artifact", case.name);
    let declared = poot_graph_plan::with_operand_precision(
        &fixture.graph,
        &target,
        MatmulPrecision::DEFAULT,
        Some(&poot_npu::npu_lowering()),
    )
    .unwrap();
    let outputs = poot_executor_parity::run_outputs_under(
        &mut npu.engine,
        target,
        &fixture,
        MatmulPrecision::DEFAULT,
    )
    .unwrap_or_else(|e| panic!("{}: {e}", case.name));
    assert_eq!(
        npu.engine.device().kernel_runs(),
        1,
        "{}: the whole contraction is one invocation",
        case.name
    );
    let want = oracle_for(&declared, &fixture.store)(&fixture.steps[0]);
    let [m, _, n] = case.extents;
    assert_eq!(outputs[0].shape(), [m, n], "{}: shape", case.name);
    Some(NarrowRun {
        contract: plan.contract,
        got: outputs[0].to_f32().unwrap().to_vec(),
        want: want.to_f32().unwrap().to_vec(),
        terms: case.terms(),
    })
}

/// Run every case and hold every element to the contract the planner attached; a failure names the case and
/// the worst element. The returned figure is the largest coefficient any case measured: the error over
/// `k * 2^-23` of the magnitude sum.
fn check_narrowed(cases: Vec<Narrowed>) -> Option<f32> {
    let mut failures = Vec::new();
    let mut measured = 0.0f32;
    for case in cases {
        let run = run_narrowed(&case)?;
        let [_, k, n] = case.extents;
        assert_eq!(run.contract.id, "bf16-contraction-aie2p-mmul-v1");
        let (worst, at) = worst_against(&run.contract, &[], &run.terms, &run.got, &run.want);
        // Against a bound of one unit per term, error over allowed is the coefficient itself.
        let per_term = NumericalContract {
            bound: poot_kernelgen::ErrorBound::TermsUlps(u32::try_from(k).unwrap()),
            ..run.contract
        };
        let (coefficient, _) = worst_against(&per_term, &[], &run.terms, &run.got, &run.want);
        measured = measured.max(coefficient);
        eprintln!(
            "{}: {} tiles x {} runs, worst error/allowed {worst:.4}, error / (k 2^-23 sum) \
             {coefficient:.4}",
            case.name, case.tiling.0, case.tiling.1
        );
        if worst > 1.0 {
            failures.push(format!(
                "{} ({}): element {at} (row {}, column {}): the NPU computed {}, the oracle {}, the \
                 contract allows {:?} of the magnitude sum {}",
                case.name,
                run.contract.id,
                at / n,
                at % n,
                run.got[at],
                run.want[at],
                run.contract.bound,
                run.terms[at]
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Some(measured)
}

/// POOT-1665 SC-001: a `MatMul(F32, BF16)` and a `MatMul(F32, F32)` the precision pass narrows to bf16 are
/// planned on the AIE core's matrix unit, on one tile, on several, with `K` streamed and both at once, run on
/// XDNA2 in one invocation, and meet the matrix unit's contract over every element against the CPU oracle of
/// the narrowed contraction. The F32 `A` and `B` are rounded to bf16 by the core.
///
/// Mutation: swap the K-loop operand index in the tile program (in `tile_program`, find `A`'s fragment with
/// `B`'s blocks and `B`'s with `A`'s): the core reads fragments at each other's places and every case is
/// outside its contract.
#[test]
fn a_narrowed_contraction_runs_on_the_matrix_unit_and_meets_its_contract() {
    use FragmentOperand::{Bf16, F32};
    check_narrowed(vec![
        narrowed("one tile 16x64x32", [16, 64, 32], Bf16, (1, 1), 0x9E37_79B9),
        narrowed(
            "streamed 8x2048x64",
            [8, 2048, 64],
            Bf16,
            (1, 16),
            0xBF58_476D,
        ),
        narrowed(
            "multi-tile 64x16x512",
            [64, 16, 512],
            Bf16,
            (8, 1),
            0x94D0_49BB,
        ),
        narrowed(
            "multi-tile streamed 64x256x512",
            [64, 256, 512],
            Bf16,
            (8, 8),
            0xD6E8_FEB8,
        ),
        narrowed(
            "one tile F32 32x64x32",
            [32, 64, 32],
            F32,
            (1, 1),
            0xA076_1D64,
        ),
        narrowed(
            "streamed F32 8x512x64",
            [8, 512, 64],
            F32,
            (1, 8),
            0xE703_7ED1,
        ),
    ]);
}

/// POOT-1665 SC-002: the shim lays out `B` in the unit's `8 x 8` blocks, which takes four loops where a tile
/// has several column blocks and several runs of `K`, the outermost the runs. The shim repeats the inner three
/// at most 64 times: past that it delivers wrong elements without a fault. So a contraction whose one tile would
/// need 128 runs is split over two tiles of one column block, whose `B` takes three loops. Four loops at 4 and at
/// 64 repeats, and three loops at 128 runs, all run on XDNA2 and meet the contract.
///
/// Mutation: drop the four-loop repeat bound in `validate_shim_transfer`: the planner puts the last shape on
/// one tile in 128 runs of four loops, and the row fails on its tiling. Mutation: give `A` the unblocked layout
/// (the scalar program's `A` window under the matrix unit in `operand_windows`): the core reads `A` row-major
/// as blocks and every case is outside its contract.
#[test]
fn a_matrix_unit_contraction_keeps_its_four_loop_transfers_within_the_shims_repeats() {
    use FragmentOperand::Bf16;
    check_narrowed(vec![
        narrowed(
            "four loops 4x2048x16",
            [4, 2048, 16],
            Bf16,
            (1, 4),
            0x8EBC_6AF0,
        ),
        narrowed(
            "four loops at 64 repeats 4x32768x16",
            [4, 32768, 16],
            Bf16,
            (1, 64),
            0x4CF5_AD43,
        ),
        narrowed(
            "past 64 runs 4x65536x16",
            [4, 65536, 16],
            Bf16,
            (2, 128),
            0x1B87_3593,
        ),
    ]);
}

/// POOT-1665: the contract's flush term is for results alone. The unit reads a subnormal bf16 operand exactly,
/// whether the core rounded it from F32 or the weight was bound as stored, so those sums equal the oracle bit
/// for bit; a product below `2^-126` is flushed to zero, which the contract's flush term covers.
///
/// Mutation: give `fragment_contraction_contract` no flushes (`flushes: 0`): the flushed-product case is
/// outside its contract.
#[test]
fn the_matrix_unit_reads_subnormal_operands_exactly() {
    use FragmentOperand::{Bf16, F32};
    let [m, k, n] = [4usize, 8, 8];
    // 2^-130 is a subnormal of F32 and of bf16 alike; 0x007f0000 is bf16's largest subnormal.
    let (subnormal, largest_subnormal) = (f32::from_bits(0x0008_0000), f32::from_bits(0x007f_0000));
    let constants = |name, a: f32, b: f32, weight| Narrowed {
        name,
        extents: [m, k, n],
        weight,
        tiling: (1, 1),
        a: vec![a; m * k],
        b: vec![b; k * n],
    };
    let operands = [
        constants(
            "subnormal A, rounded by the core",
            subnormal,
            2f32.powi(100),
            Bf16,
        ),
        constants(
            "subnormal B, bound as stored",
            2f32.powi(20),
            largest_subnormal,
            Bf16,
        ),
        constants(
            "subnormal A and large B, both rounded",
            subnormal,
            2f32.powi(100),
            F32,
        ),
    ];
    for case in &operands {
        let Some(run) = run_narrowed(case) else {
            return;
        };
        assert!(run.want.iter().all(|&w| w != 0.0), "{}", case.name);
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&run.got), bits(&run.want), "{}", case.name);
    }
    // Each product is 2^-140, below the unit's smallest normal result, and the oracle's sum of the eight is
    // 2^-137, a subnormal (spelled by its bits: `2f32.powi(-137)` overflows on the way to 0).
    let flushed = constants("subnormal products", 2f32.powi(-70), 2f32.powi(-70), Bf16);
    let Some(run) = run_narrowed(&flushed) else {
        return;
    };
    let sum = f32::from_bits(0x0000_1000);
    assert!(run.want.iter().all(|&w| w == sum), "{:?}", run.want);
    assert!(run.got.iter().all(|&g| g == 0.0), "{:?}", run.got);
    let (worst, at) = worst_against(&run.contract, &[], &run.terms, &run.got, &run.want);
    assert!(
        worst <= 1.0,
        "{}: element {at}: {} is {worst} times the allowed {:?} from the oracle's {}",
        flushed.name,
        run.got[at],
        run.contract.bound,
        run.want[at]
    );
}

/// POOT-1665 review F2: the edge of the matrix unit's contract. The oracle's product of two finite bf16
/// operands is an infinity from `2^128` up. The unit adds a product to its accumulator before it rounds, so such
/// a product need not reach the result as an infinity. Each output row is the sum of up to three products in
/// `k` order. Where one of them leaves the f32 range, the unit gives a finite value or another non-finite class
/// than the oracle, and the contract promises nothing; the judge reports each such element as a failure. A
/// partial sum that overflows out of finite products stays an infinity on the unit too, and the rows in range
/// meet the contract.
///
/// The unit's column of the table is what the part was observed to give, not a value the contract promises. A
/// toolchain that changes one fails the row without breaking the contract: update the table, and what
/// `fragment_contraction_contract` and the website's NPU page say the unit may give if it no longer holds.
///
/// Mutation: remove both the judge's (`worst_against`) non-finite-oracle branch and its allowance guard: the
/// infinite magnitude sum of an overflowed row gives a NaN ratio, which is dropped, and a finite device value
/// against `+inf` passes.
#[test]
fn past_the_f32_range_the_matrix_unit_need_not_match_the_oracle() {
    const INF: f32 = f32::INFINITY;
    const NAN: f32 = f32::NAN;
    let two = |exponent: i32| 2f32.powi(exponent);
    // `B` is `2^64` in each of its first three rows, so `A[row, k]` is the `k`th term over `2^64`.
    let b_term = two(64);
    // (the `k`-ordered terms over `2^64`, the oracle's sum, the unit's)
    let rows: [([f32; 3], f32, f32); 8] = [
        // -1.5 * 2^127, then +2^128.
        ([-1.5 * two(63), two(64), 0.0], INF, two(126)),
        // -2^127, then +2^128.
        ([-two(63), two(64), 0.0], INF, two(127)),
        // +2^191, then -2^191.
        ([two(127), -two(127), 0.0], NAN, INF),
        // +2^128, then -2^128.
        ([two(64), -two(64), 0.0], NAN, INF),
        // +2^140, then -2^140.
        ([two(76), -two(76), 0.0], NAN, INF),
        // Finite products whose second partial sum is 2^128: an infinity on both.
        ([two(63), two(63), -two(63)], INF, INF),
        // In range.
        ([1.0, 1.0, 0.0], two(65), two(65)),
        ([-two(62), two(63), -two(61)], two(125), two(125)),
    ];
    let [m, k, n] = [8, 8, 8];
    let case = Narrowed {
        name: "past the f32 range",
        extents: [m, k, n],
        weight: FragmentOperand::Bf16,
        tiling: (1, 1),
        a: (0..m * k)
            .map(|i| rows[i / k].0.get(i % k).copied().unwrap_or(0.0))
            .collect(),
        b: (0..k * n)
            .map(|i| if i / n < 3 { b_term } else { 0.0 })
            .collect(),
    };
    assert!(
        case.a.iter().chain(&case.b).all(|v| v.is_finite()),
        "every operand is finite"
    );
    let Some(run) = run_narrowed(&case) else {
        return;
    };
    let same =
        |got: f32, want: f32| got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
    for (element, (&got, &want)) in run.got.iter().zip(&run.want).enumerate() {
        let row = element / n;
        let (_, oracle, unit) = rows[row];
        assert!(
            same(want, oracle),
            "row {row}: the oracle computed {want}, expected {oracle}"
        );
        assert!(
            same(got, unit),
            "row {row}: the NPU computed {got:e}, expected {unit:e} against the oracle's {want}"
        );
        // The judge fails exactly the elements the unit and the oracle disagree on.
        let (ratio, _) = worst_against(
            &run.contract,
            &[],
            &run.terms[element..=element],
            &run.got[element..=element],
            &run.want[element..=element],
        );
        let agrees = same(oracle, unit);
        assert_eq!(
            ratio <= 1.0,
            agrees,
            "row {row}: {got:e} against the oracle's {want} is judged {ratio}"
        );
    }
}

/// POOT-1665 SC-003: the matrix unit's contract over a heavy-tailed bank, and the coefficient the bank measures:
/// the error of each element over `k * 2^-23` of the sum of its product magnitudes, against the CPU oracle of
/// the narrowed contraction. The contract allows `1.5 k * 2^-23` of that sum, which the faithful adds of the
/// unit and the rounding ones of the oracle give; the bank's worst figure is printed. The F32 operands are rounded
/// by the core, so a core whose conversion rounds toward minus infinity (the mode of a fresh context) computes
/// with other operands than the oracle and is far outside the bound.
///
/// Mutation: write `rnd_floor` in the core's prologue (`AIE_CORE_PROLOGUE` in `poot-codegen`): every case is
/// outside its contract by a factor the failure names.
#[test]
fn the_matrix_unit_contract_holds_on_a_heavy_tailed_bank() {
    use FragmentOperand::{Bf16, F32};
    let mut cases = Vec::new();
    for seed in 1..=6u64 {
        let seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        cases.push(narrowed("bank 4x8x8", [4, 8, 8], Bf16, (1, 1), seed));
        cases.push(narrowed(
            "bank 16x64x32",
            [16, 64, 32],
            Bf16,
            (1, 1),
            seed ^ 1,
        ));
        cases.push(narrowed(
            "bank 8x512x64",
            [8, 512, 64],
            F32,
            (1, 8),
            seed ^ 2,
        ));
        cases.push(narrowed(
            "bank 4x2048x16",
            [4, 2048, 16],
            Bf16,
            (1, 4),
            seed ^ 3,
        ));
    }
    let Some(measured) = check_narrowed(cases) else {
        return;
    };
    eprintln!("bank: the largest error / (k 2^-23 sum) over every element is {measured:.4}");
}

/// Compute `|a| @ |b|` for a batched contraction `[batch, m, k] x [batch, k, n]` (with optional BF16 rounding
/// and optional transposed `B[n, k]` when `batch == 1`).
fn batched_magnitude_sums(
    a: &[f32],
    b: &[f32],
    [batch, m, k, n]: [usize; 4],
    b_transposed: bool,
    narrow_bf16: bool,
) -> Vec<f32> {
    let norm = |v: f32| {
        if narrow_bf16 {
            bf16_to_f32(f32_to_bf16(v)).abs()
        } else {
            v.abs()
        }
    };
    let mut terms = vec![0.0f32; batch * m * n];
    for bi in 0..batch {
        for r in 0..m {
            let a_row = &a[(bi * m + r) * k..(bi * m + r + 1) * k];
            for c in 0..n {
                let mut sum = 0.0f32;
                if b_transposed {
                    let b_row = &b[c * k..(c + 1) * k];
                    for kk in 0..k {
                        sum += norm(a_row[kk]) * norm(b_row[kk]);
                    }
                } else {
                    let b_base = bi * k * n + c;
                    for kk in 0..k {
                        sum += norm(a_row[kk]) * norm(b[b_base + kk * n]);
                    }
                }
                terms[(bi * m + r) * n + c] = sum;
            }
        }
    }
    terms
}

/// Run a 3D `[1, m, k] x BF16[k, n]` (or transposed `Transpose(BF16[n, k])`) contraction on XDNA2 and hold
/// every element to its numerical contract against the CPU oracle.
fn run_model_bf16_projection(
    name: &'static str,
    [m, k, n]: [usize; 3],
    transposed_weight: bool,
    policy: MatmulPrecision,
    seed: u64,
) {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let mut s = Stream(seed);
    let a = s.linear(m * k, -1.5, 1.5);
    let b = s.linear(k * n, -0.5, 0.5);
    let builder = Builder::for_tests();
    let x = builder
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, m, k]))
        .unwrap();
    let (w_shape, out) = if transposed_weight {
        let w = builder
            .constant("w", TensorType::new(vec![n, k], DType::BF16))
            .unwrap();
        let wt = builder.transpose(w, vec![1, 0]).unwrap();
        (vec![n, k], builder.matmul(x, wt).unwrap())
    } else {
        let w = builder
            .constant("w", TensorType::new(vec![k, n], DType::BF16))
            .unwrap();
        (vec![k, n], builder.matmul(x, w).unwrap())
    };
    let graph = builder.finish(out).unwrap();
    let w_const = constant_bf16("w", &w_shape, |i| b[i]);
    let fixture = Fixture {
        name,
        graph,
        store: store(&[w_const]),
        steps: vec![vec![StepFixture {
            key: slot_key("x"),
            tensor: HostTensor::f32(vec![1, m, k], a.clone()),
        }]],
    };
    let program = compiled(&fixture, &target, policy);
    let plan = planned(&program, name);
    assert_eq!(program.regions().len(), 1, "{name}: one artifact");
    let narrow = plan.precision != OperandPrecision::Exact;
    let declared = poot_graph_plan::with_operand_precision(
        &fixture.graph,
        &target,
        policy,
        Some(&poot_npu::npu_lowering()),
    )
    .unwrap();
    let outputs =
        poot_executor_parity::run_outputs_under(&mut npu.engine, target, &fixture, policy)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(
        npu.engine.device().kernels_loaded(),
        1,
        "{name}: must load into one hardware context"
    );
    let want = oracle_for(&declared, &fixture.store)(&fixture.steps[0]);
    assert_eq!(outputs[0].shape(), [1, m, n], "{name}: output shape");
    let (got, want) = (outputs[0].to_f32().unwrap(), want.to_f32().unwrap());
    let terms = batched_magnitude_sums(&a, &b, [1, m, k, n], transposed_weight, narrow);
    let (worst, at) = worst_against(&plan.contract, &[], &terms, &got, &want);
    eprintln!(
        "{name}: {:?}, runs={}, {} worst error/allowed {worst:.4}",
        plan.multiply,
        npu.engine.device().kernel_runs(),
        plan.contract.id
    );
    assert!(
        worst <= 1.0,
        "{name} ({}): element {at}: NPU computed {}, oracle {}, contract {:?} over terms {}",
        plan.contract.id,
        got[at],
        want[at],
        plan.contract.bound,
        terms[at]
    );
}

/// POOT-1725: Qwen2.5-0.5B 3D projections (`K/V`, `Q/O`) and oversized FFN contractions (`gate/up`, `down`),
/// both as untransposed `MatMul` and as folded transposed `DenseContraction`, run on XDNA2 within 1 hardware
/// context and meet their numerical contracts against the CPU oracle.
///
/// Mutation: drop the `im * cm * k` row offset in `stage_and_run_chunked` (copy chunk 0 of `A` for every `im`);
/// multi-invocation FFN gate/up and down fail `worst <= 1.0` on rows past the first chunk.
#[test]
fn model_shape_projections_and_ffn_run_on_the_npu() {
    // K/V projection [1, 64, 896] x [896, 128]
    run_model_bf16_projection(
        "qwen2 kv matmul 1x64x896x128",
        [64, 896, 128],
        false,
        MatmulPrecision::DEFAULT,
        0x1010_2020_3030_4041,
    );
    run_model_bf16_projection(
        "qwen2 kv dense_contraction 1x64x896x128",
        [64, 896, 128],
        true,
        MatmulPrecision::DEFAULT,
        0x1010_2020_3030_4042,
    );
    // Q/O projection [1, 64, 896] x [896, 896]
    run_model_bf16_projection(
        "qwen2 qo matmul 1x64x896x896",
        [64, 896, 896],
        false,
        MatmulPrecision::DEFAULT,
        0x1010_2020_3030_4043,
    );
    run_model_bf16_projection(
        "qwen2 qo dense_contraction 1x64x896x896",
        [64, 896, 896],
        true,
        MatmulPrecision::DEFAULT,
        0x1010_2020_3030_4044,
    );
    // FFN gate/up [1, 64, 896] x [896, 4864] (multi-invocation)
    run_model_bf16_projection(
        "qwen2 ffn gate_up matmul 1x64x896x4864",
        [64, 896, 4864],
        false,
        MatmulPrecision::DEFAULT,
        0x1010_2020_3030_4045,
    );
    run_model_bf16_projection(
        "qwen2 ffn gate_up dense_contraction 1x64x896x4864",
        [64, 896, 4864],
        true,
        MatmulPrecision::DEFAULT,
        0x1010_2020_3030_4046,
    );
    // FFN down [1, 64, 4864] x [4864, 896] (multi-invocation)
    run_model_bf16_projection(
        "qwen2 ffn down matmul 1x64x4864x896",
        [64, 4864, 896],
        false,
        MatmulPrecision::DEFAULT,
        0x1010_2020_3030_4047,
    );
    run_model_bf16_projection(
        "qwen2 ffn down dense_contraction 1x64x4864x896",
        [64, 4864, 896],
        true,
        MatmulPrecision::DEFAULT,
        0x1010_2020_3030_4048,
    );
}

/// POOT-1725: the Qwen2.5-0.5B `M = 1` vocabulary head (`[1, 1, 896] x BF16[896, 151936]` and folded
/// `Transpose(BF16[151936, 896])`, where `151936 = 128 * 1187` has a prime factor past the shim's 4-loop
/// repeat limit) runs on XDNA2 via Mode N streaming and multi-invocation `inv_n` chunking in 1 hardware
/// context, meeting its numerical contract against the CPU oracle.
///
/// Mutation: drop the `in_ * cn` column offset when scattering `C` in `stage_and_run_chunked`; the second half
/// of the 151936 vocabulary logits stays unpopulated and fails `worst <= 1.0`.
#[test]
fn model_shape_vocab_head_runs_on_the_npu() {
    run_model_bf16_projection(
        "qwen2 vocab matmul 1x1x896x151936",
        [1, 896, 151_936],
        false,
        MatmulPrecision::DEFAULT,
        0x2020_3030_4040_5051,
    );
    run_model_bf16_projection(
        "qwen2 vocab dense_contraction narrow 1x1x896x151936",
        [1, 896, 151_936],
        true,
        MatmulPrecision::DEFAULT,
        0x2020_3030_4040_5052,
    );
    run_model_bf16_projection(
        "qwen2 vocab dense_contraction exact 1x1x896x151936",
        [1, 896, 151_936],
        true,
        MatmulPrecision::Exact,
        0x2020_3030_4040_5053,
    );
}

/// Run a 4D batched two-runtime-F32-operand contraction `[1, heads, m, k] x [1, heads, k, n]` on XDNA2 over
/// two distinct runtime input steps under `policy` and hold every element of every step to its contract.
fn run_batched_runtime_f32(
    name: &'static str,
    [heads, m, k, n]: [usize; 4],
    policy: MatmulPrecision,
    seed: u64,
) {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let builder = Builder::for_tests();
    let qa = builder
        .slot_named(Slot::Activation, "a", TensorType::f32(vec![1, heads, m, k]))
        .unwrap();
    let kb = builder
        .slot_named(Slot::Activation, "b", TensorType::f32(vec![1, heads, k, n]))
        .unwrap();
    let out = builder.matmul(qa, kb).unwrap();
    let graph = builder.finish(out).unwrap();
    let mut s = Stream(seed);
    let step_data: Vec<(Vec<f32>, Vec<f32>)> = (0..2)
        .map(|_| {
            (
                s.linear(heads * m * k, -1.5, 1.5),
                s.linear(heads * k * n, -1.5, 1.5),
            )
        })
        .collect();
    let steps = step_data
        .iter()
        .map(|(a, b)| {
            vec![
                StepFixture {
                    key: slot_key("a"),
                    tensor: HostTensor::f32(vec![1, heads, m, k], a.clone()),
                },
                StepFixture {
                    key: slot_key("b"),
                    tensor: HostTensor::f32(vec![1, heads, k, n], b.clone()),
                },
            ]
        })
        .collect();
    let fixture = Fixture {
        name,
        graph,
        store: store(&[]),
        steps,
    };
    let program = compiled(&fixture, &target, policy);
    let plan = planned(&program, name);
    assert_eq!(program.regions().len(), 1, "{name}: one artifact");
    let narrow = plan.precision != OperandPrecision::Exact;
    let declared = poot_graph_plan::with_operand_precision(
        &fixture.graph,
        &target,
        policy,
        Some(&poot_npu::npu_lowering()),
    )
    .unwrap();
    let outputs =
        poot_executor_parity::run_outputs_under(&mut npu.engine, target, &fixture, policy)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(
        npu.engine.device().kernels_loaded(),
        1,
        "{name}: one hardware context across both replay steps"
    );
    let mut oracle = oracle_for(&declared, &fixture.store);
    for (step_idx, ((a, b), got_tensor)) in step_data.iter().zip(&outputs).enumerate() {
        let want = oracle(&fixture.steps[step_idx]);
        assert_eq!(
            got_tensor.shape(),
            [1, heads, m, n],
            "{name} step {step_idx}: shape"
        );
        let (got, want) = (got_tensor.to_f32().unwrap(), want.to_f32().unwrap());
        let terms = batched_magnitude_sums(a, b, [heads, m, k, n], false, narrow);
        let (worst, at) = worst_against(&plan.contract, &[], &terms, &got, &want);
        eprintln!(
            "{name} step {step_idx}: {:?}, {} worst error/allowed {worst:.4}",
            plan.multiply, plan.contract.id
        );
        assert!(
            worst <= 1.0,
            "{name} step {step_idx} ({}): element {at}: NPU computed {}, oracle {}, contract {:?} over terms {}",
            plan.contract.id,
            got[at],
            want[at],
            plan.contract.bound,
            terms[at]
        );
    }
}

/// POOT-1725: Qwen2.5-0.5B 4D batched attention matmuls with two runtime F32 activation operands (`Q @ K^T`
/// `[1, 14, 64, 64] x [1, 14, 64, 256]` and `probs @ V` `[1, 14, 64, 256] x [1, 14, 256, 64]`) replay over
/// changing inputs on XDNA2 under both `MatmulPrecision::DEFAULT` (narrowed matrix unit) and
/// `MatmulPrecision::Exact` (exact scalar F32), meeting their numerical contracts.
///
/// Mutation: drop the `ib * cb * k * n` batch offset for `B` in `stage_and_run_chunked`; `probs @ V` reads
/// head-chunk 0's `V` for later heads and fails `worst <= 1.0`.
#[test]
fn model_shape_batched_runtime_f32_attention_contractions_run_on_the_npu() {
    run_batched_runtime_f32(
        "qwen2 qkt narrow 1x14x64x64x256",
        [14, 64, 64, 256],
        MatmulPrecision::DEFAULT,
        0x3030_4040_5050_6061,
    );
    run_batched_runtime_f32(
        "qwen2 qkt exact 1x14x64x64x256",
        [14, 64, 64, 256],
        MatmulPrecision::Exact,
        0x3030_4040_5050_6062,
    );
    run_batched_runtime_f32(
        "qwen2 pv narrow 1x14x64x256x64",
        [14, 64, 256, 64],
        MatmulPrecision::DEFAULT,
        0x3030_4040_5050_6063,
    );
    run_batched_runtime_f32(
        "qwen2 pv exact 1x14x64x256x64",
        [14, 64, 256, 64],
        MatmulPrecision::Exact,
        0x3030_4040_5050_6064,
    );
}

/// POOT-1725: splitting `M` (Mode M row streaming and multi-invocation `inv_m` chunking) and non-multiple-of-4
/// fragment rows (`M = 6` with full 4-row block + 2-row tail, both single-step and carried `k_steps > 1`, plus
/// chunked `x @ x` self-product) run on XDNA2 and meet their numerical contracts against the CPU oracle.
///
/// Mutation: omit the tail-row emission (`emit_tail`) in `fragment.rs`; rows 4 and 5 of `M = 6` stay garbage
/// and fail `worst <= 1.0`.
#[test]
fn model_shape_m_splitting_and_tail_rows_run_on_the_npu() {
    // Non-multiple-of-4 rows on the matrix unit: single-step and carried (k_steps > 1), untransposed & transposed.
    run_model_bf16_projection(
        "tail rows single-step 1x6x32x16",
        [6, 32, 16],
        false,
        MatmulPrecision::DEFAULT,
        0x4040_5050_6060_7071,
    );
    run_model_bf16_projection(
        "tail rows carried 1x6x2048x64",
        [6, 2048, 64],
        false,
        MatmulPrecision::DEFAULT,
        0x4040_5050_6060_7072,
    );
    run_model_bf16_projection(
        "tail rows carried transposed 1x6x2048x64",
        [6, 2048, 64],
        true,
        MatmulPrecision::DEFAULT,
        0x4040_5050_6060_7073,
    );

    // Previously-refused M-split shapes now run on XDNA2 under Exact scalar (Mode M / multi-invocation):
    for (name, [m, k, n], seed) in [
        ("m-streamed 1024x16x1", [1024, 16, 1], 0x4040_5050_6060_7074),
        ("m-streamed 2000x4x1", [2000, 4, 1], 0x4040_5050_6060_7075),
        ("m-chunked 8192x4x4", [8192, 4, 4], 0x4040_5050_6060_7076),
    ] {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let case = matmul(name, [m, k, n], (0, 0), seed);
        let program = compiled(&case.fixture, &target, MatmulPrecision::Exact);
        let plan = planned(&program, name);
        let mut oracle = oracle_for(&case.fixture.graph, &case.fixture.store);
        let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &case.fixture)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let want = oracle(&case.fixture.steps[0]);
        let (got, want) = (outputs[0].to_f32().unwrap(), want.to_f32().unwrap());
        let (worst, at) = worst_against(&plan.contract, &[], &case.terms, &got, &want);
        eprintln!(
            "{name}: runs={}, {} worst error/allowed {worst:.4}",
            npu.engine.device().kernel_runs(),
            plan.contract.id
        );
        assert!(
            worst <= 1.0,
            "{name} ({}): element {at}: NPU computed {}, oracle {}",
            plan.contract.id,
            got[at],
            want[at]
        );
    }

    // Previously-refused prompt-step F32 matmul [32, 2048] x [2048, 2048] now runs via multi-invocation M cut!
    {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let mut s = Stream(0x4040_5050_6060_7077);
        let a = s.linear(32 * 2048, -1.5, 1.5);
        let b = s.linear(2048 * 2048, -1.5, 1.5);
        let builder = Builder::for_tests();
        let x = builder
            .constant("a", TensorType::f32(vec![32, 2048]))
            .unwrap();
        let w = builder
            .constant("b", TensorType::f32(vec![2048, 2048]))
            .unwrap();
        let out = builder.matmul(x, w).unwrap();
        let fixture = Fixture {
            name: "prompt step narrow 32x2048x2048",
            graph: builder.finish(out).unwrap(),
            store: store(&[
                constant("a", &[32, 2048], |i| a[i]),
                constant("b", &[2048, 2048], |i| b[i]),
            ]),
            steps: vec![Vec::new()],
        };
        let program = compiled(&fixture, &target, MatmulPrecision::DEFAULT);
        let plan = planned(&program, fixture.name);
        let declared = poot_graph_plan::with_operand_precision(
            &fixture.graph,
            &target,
            MatmulPrecision::DEFAULT,
            Some(&poot_npu::npu_lowering()),
        )
        .unwrap();
        let outputs = poot_executor_parity::run_outputs_under(
            &mut npu.engine,
            target,
            &fixture,
            MatmulPrecision::DEFAULT,
        )
        .unwrap_or_else(|e| panic!("{}: {e}", fixture.name));
        assert!(
            npu.engine.device().kernel_runs() > 1,
            "32x2048x2048 should split across multiple sequential invocations"
        );
        assert_eq!(npu.engine.device().kernels_loaded(), 1);
        let want = oracle_for(&declared, &fixture.store)(&fixture.steps[0]);
        let (got, want) = (outputs[0].to_f32().unwrap(), want.to_f32().unwrap());
        let terms = batched_magnitude_sums(&a, &b, [1, 32, 2048, 2048], false, true);
        let (worst, at) = worst_against(&plan.contract, &[], &terms, &got, &want);
        eprintln!(
            "{}: runs={}, {} worst error/allowed {worst:.4}",
            fixture.name,
            npu.engine.device().kernel_runs(),
            plan.contract.id
        );
        assert!(
            worst <= 1.0,
            "{} ({}): element {at}: NPU computed {}, oracle {}",
            fixture.name,
            plan.contract.id,
            got[at],
            want[at]
        );
    }
}

struct Bf16Run {
    got: Vec<u16>,
    want: Vec<u16>,
    tiling: (usize, usize),
    runs: u64,
}

/// Run a `MatMul(BF16, BF16) -> BF16` fixture (2D or batched) on XDNA2 through the production route, asserting
/// the BF16 output dtype, matrix-unit BF16-result contract, and `worst <= 1.0` against the CPU oracle.
fn run_bf16_result_matmul(
    name: &'static str,
    a_shape: &[usize],
    b_shape: &[usize],
    a: &[f32],
    b: &[f32],
) -> Option<Bf16Run> {
    let mut npu = npu()?;
    let target = npu.engine.device().target();
    let builder = Builder::for_tests();
    let x = builder
        .constant("a", TensorType::new(a_shape.to_vec(), DType::BF16))
        .unwrap();
    let w = builder
        .constant("b", TensorType::new(b_shape.to_vec(), DType::BF16))
        .unwrap();
    let out = builder.matmul(x, w).unwrap();
    let graph = builder.finish(out).unwrap();
    let fixture = Fixture {
        name,
        graph,
        store: store(&[
            constant_bf16("a", a_shape, |i| a[i]),
            constant_bf16("b", b_shape, |i| b[i]),
        ]),
        steps: vec![Vec::new()],
    };
    let program = compiled(&fixture, &target, MatmulPrecision::DEFAULT);
    let plan = planned(&program, name);
    assert_eq!(
        plan.precision,
        OperandPrecision::Narrow(FragmentDtype::Bf16),
        "{name}: precision pass narrows BF16 x BF16 onto the matrix unit"
    );
    assert_eq!(
        plan.multiply,
        AieMultiply::Bf16Fragments {
            a: FragmentOperand::Bf16,
            b: FragmentOperand::Bf16,
            out: FragmentOperand::Bf16,
        },
        "{name}: BF16-result matrix-unit schedule"
    );
    assert_eq!(
        plan.contract.id, "bf16-contraction-aie2p-mmul-bf16-v1",
        "{name}: BF16-result contract id"
    );
    assert_eq!(program.regions().len(), 1, "{name}: one artifact");
    let declared = poot_graph_plan::with_operand_precision(
        &fixture.graph,
        &target,
        MatmulPrecision::DEFAULT,
        Some(&poot_npu::npu_lowering()),
    )
    .unwrap();
    let outputs = poot_executor_parity::run_outputs_under(
        &mut npu.engine,
        target,
        &fixture,
        MatmulPrecision::DEFAULT,
    )
    .unwrap_or_else(|e| panic!("{name}: {e}"));
    let runs = npu.engine.device().kernel_runs();
    assert_eq!(
        npu.engine.device().kernels_loaded(),
        1,
        "{name}: one hardware context"
    );
    assert_eq!(outputs[0].dtype(), DType::BF16, "{name}: BF16 output dtype");
    let want = oracle_for(&declared, &fixture.store)(&fixture.steps[0]);
    assert_eq!(want.dtype(), DType::BF16, "{name}: oracle BF16 dtype");
    assert_eq!(outputs[0].shape(), want.shape(), "{name}: output shape");

    let (got_f32, want_f32) = (outputs[0].to_f32().unwrap(), want.to_f32().unwrap());
    let ra = a_shape.len();
    let batch: usize = a_shape[..ra - 2].iter().product::<usize>().max(1);
    let (m, k, n) = (a_shape[ra - 2], a_shape[ra - 1], b_shape[b_shape.len() - 1]);
    let terms = batched_magnitude_sums(a, b, [batch, m, k, n], false, true);
    let (worst, at) = worst_against(&plan.contract, &[], &terms, &got_f32, &want_f32);
    eprintln!(
        "{name}: {} tiles x {} steps, runs={runs}, {} worst error/allowed {worst:.4}",
        plan.tiling.0, plan.tiling.1, plan.contract.id
    );
    assert!(
        worst <= 1.0,
        "{name} ({}): element {at}: NPU computed {}, oracle {}, contract {:?} over terms {}",
        plan.contract.id,
        got_f32[at],
        want_f32[at],
        plan.contract.bound,
        terms[at]
    );
    let got: Vec<u16> = got_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    let want: Vec<u16> = want_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    Some(Bf16Run {
        got,
        want,
        tiling: plan.tiling,
        runs,
    })
}

/// POOT-1666 SC-001 (and POOT-1665 N3 BF16 `A` hardware verification): a K-streamed `MatMul(BF16, BF16) -> BF16`
/// accumulates in a tile-local `F32` scratch buffer (`first` -> `carried`* -> `last`) and rounds once (RNE) to
/// `BF16` on the final step, matching the CPU oracle on XDNA2.
///
/// - On targeted data where step 0 produces `256.75` (rounds to `256.0` in BF16) and each later step adds `0.75`
///   (lost if rounded per step against `256.0`), both 2-step (`first` + `last`, no `carried`) and 4-step (`first` +
///   `carried` + `last`) K-streamed contractions match the oracle bit for bit (`258.0` and `260.0`, vs `256.0` if
///   rounded every step).
/// - On heavy-tailed data, single-step (`k_steps == 1`, no scratch), 2-step, multi-step, multi-tile, tail-row
///   (`M = 6`, `M = 1`), batched, and multi-invocation `MatMul(BF16, BF16) -> BF16` all run on XDNA2 and meet
///   `bf16-contraction-aie2p-mmul-bf16-v1`, exercising BF16 `A` DMA windows on hardware.
///
/// Mutation: keep the running sum in the BF16 output buffer, rounding every K step (`SingleBf16` / BF16 carry
/// instead of F32 scratch + `last`); the targeted K-streamed cases return `256.0` instead of `258.0`/`260.0`
/// and fail both the bit-exact check and the contract bound.
#[test]
fn a_k_streamed_bf16_result_contraction_accumulates_in_f32_scratch_and_rounds_once() {
    // 1. Targeted per-step-vs-once rounding cases: `k_steps == 2` (`first` + `last`) and `k_steps == 4`
    //    (`first` + `carried` + `last`).
    for (name, [m, k, n], expected_steps) in [
        ("bf16 round-once 2-step 16x512x32", [16, 512, 32], 2usize),
        ("bf16 round-once 4-step 16x1024x16", [16, 1024, 16], 4usize),
    ] {
        let run_k = k / expected_steps;
        let mut a = vec![0.0f32; m * k];
        let b = vec![1.0f32; k * n];
        for r in 0..m {
            // Step 0 sums to 256.0 + 0.75 = 256.75 (rounds to 256.0 in BF16).
            a[r * k] = 256.0;
            a[r * k + 1] = 0.75;
            // Every later step adds 0.75 (exact in BF16 and F32; lost if rounded per step against 256.0).
            for s in 1..expected_steps {
                a[r * k + s * run_k] = 0.75;
            }
        }
        let per_step_bf16: Vec<u16> = (0..m * n)
            .map(|i| {
                let r = i / n;
                let mut acc = 0.0f32;
                for s in 0..expected_steps {
                    let mut step_sum = acc;
                    for kk in s * run_k..(s + 1) * run_k {
                        step_sum += a[r * k + kk] * b[kk * n + i % n];
                    }
                    acc = bf16_to_f32(f32_to_bf16(step_sum));
                }
                f32_to_bf16(acc)
            })
            .collect();
        let Some(Bf16Run {
            got,
            want,
            tiling,
            runs,
        }) = run_bf16_result_matmul(name, &[m, k], &[k, n], &a, &b)
        else {
            return;
        };
        assert_eq!(runs, 1, "{name}: one invocation");
        assert_eq!(
            tiling,
            (1, expected_steps),
            "{name}: expected K-streamed tiling"
        );
        assert_ne!(
            want, per_step_bf16,
            "{name}: test data must distinguish per-step BF16 rounding from rounding once"
        );
        assert_eq!(
            got, want,
            "{name}: K-streamed BF16 contraction must accumulate in F32 scratch and round once"
        );
    }

    // 2. Heavy-tailed BF16 x BF16 -> BF16 across single-step, K-streamed, multi-tile, tail rows, batched,
    //    and multi-invocation (also verifying POOT-1665 N3 BF16 A operand DMA windows on XDNA2).
    let heavy_cases: &[(&str, &[usize], &[usize], u64)] = &[
        (
            "bf16 single-step 16x64x32",
            &[16, 64],
            &[64, 32],
            0x1666_1001,
        ),
        (
            "bf16 k-streamed 8x2048x64",
            &[8, 2048],
            &[2048, 64],
            0x1666_1002,
        ),
        (
            "bf16 multi-tile streamed 64x256x512",
            &[64, 256],
            &[256, 512],
            0x1666_1003,
        ),
        (
            "bf16 tail single-step 6x64x16",
            &[6, 64],
            &[64, 16],
            0x1666_1004,
        ),
        (
            "bf16 tail k-streamed 6x2048x64",
            &[6, 2048],
            &[2048, 64],
            0x1666_1005,
        ),
        (
            "bf16 m1 k-streamed 1x2048x64",
            &[1, 2048],
            &[2048, 64],
            0x1666_1006,
        ),
        (
            "bf16 batched 1x4x8x64x16",
            &[1, 4, 8, 64],
            &[1, 4, 64, 16],
            0x1666_1007,
        ),
        (
            "bf16 chunked 64x4864x128",
            &[64, 4864],
            &[4864, 128],
            0x1666_1008,
        ),
    ];
    for &(name, a_shape, b_shape, seed) in heavy_cases {
        let mut s = Stream(seed);
        let a = s.heavy_tailed(a_shape.iter().product());
        let b = s.heavy_tailed(b_shape.iter().product());
        if run_bf16_result_matmul(name, a_shape, b_shape, &a, &b).is_none() {
            return;
        }
    }
}

/// POOT-1666 SC-002 on XDNA2: the tile-local `F32` scratch buffer counts in the 64,512-byte tile budget before
/// linking.
///
/// - `[64, 64] x [64, 128]` `BF16` cannot fit in `k_steps = 1` (81,920 B FIFOs > 64,512 B), and fits 1 tile
///   at `k_steps = 2` ONLY without its 32,768 B `F32` scratch (57,344 B FIFOs <= 64,512 B; 90,112 B with
///   scratch > 64,512 B). Counting scratch forces the planner to split across multiple tiles, which links and
///   runs cleanly on XDNA2.
/// - `[1, 16] x [16, 8]` `BF16` at a tight 336 B tile budget (fits 320 B FIFOs only without the 32 B scratch)
///   is refused with `Capability::AieSchedule` before linking.
///
/// Mutation: drop tile-local scratch from `busiest_tile_bytes` and `search_invocation`; `[64, 64] x [64, 128]`
/// plans as 1 tile (90,112 B > 64 KB) and fails in `aiecc` during linking, and `[1, 16] x [16, 8]` at 336 B
/// plans instead of returning `Capability::AieSchedule`.
#[test]
fn bf16_result_scratch_fits_the_tile_budget_and_refuses_overflow_before_linking() {
    let Some(npu_ref) = npu() else { return };
    let Target::Npu(poot_graph_plan::NpuTarget::Aie { target, mut caps }) =
        npu_ref.engine.device().target()
    else {
        panic!("expected AIE target");
    };
    drop(npu_ref);

    // 1. Real 64,512 B XDNA2 budget: `[64, 64] x [64, 128]` BF16 must not pick 1 tile (90,112 B with scratch
    //    > 64 KB); it splits, links, and matches the oracle on XDNA2.
    let mut s = Stream(0x1666_2002);
    let a = s.linear(64 * 64, -1.0, 1.0);
    let b = s.linear(64 * 128, -1.0, 1.0);
    let Some(Bf16Run { tiling, runs, .. }) = run_bf16_result_matmul(
        "bf16 scratch budget 64x64x128",
        &[64, 64],
        &[64, 128],
        &a,
        &b,
    ) else {
        return;
    };
    assert!(
        tiling.0 > 1 || runs > 1,
        "64x64x128 BF16 must split beyond 1 tile because of its 32,768 B F32 scratch, got {tiling:?} runs={runs}"
    );

    // 2. Tight-budget unsplittable shape `[1, 16] x [16, 8]` BF16 refused as `Capability::AieSchedule` before
    //    linking when scratch pushes it over `tile_local_bytes`.
    caps.tile_local_bytes = Queried::Known(336);
    let tight_target = Target::Npu(poot_graph_plan::NpuTarget::Aie { target, caps });
    let builder = Builder::for_tests();
    let x = builder
        .constant("a", TensorType::new(vec![1, 16], DType::BF16))
        .unwrap();
    let w = builder
        .constant("b", TensorType::new(vec![16, 8], DType::BF16))
        .unwrap();
    let out = builder.matmul(x, w).unwrap();
    let tight_graph = builder.finish(out).unwrap();
    let refusal = refusal_of(tight_graph, tight_target);
    assert_eq!(refusal.missing, Capability::AieSchedule);
}
