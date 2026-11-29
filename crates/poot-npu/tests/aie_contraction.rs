//! POOT-1283: contraction on the XDNA2 NPU, against the numerical contract the planner attached to it.
//!
//! A dense `[M, K] x [K, N]` F32 matmul is cut by the NPU's lowering as far as the tile memory requires: one
//! tile in one run, `K` streamed through the object FIFOs, and `N` split over several tiles. Each row drives the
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

use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::Device;
use poot_executor_parity::Fixture;
use poot_graph_ir::op::OpKind;
use poot_graph_ir::{Builder, TensorType};
use poot_graph_plan::{
    Capability, CompileLimits, CompileOptions, KernelChoice, Program, Target, compile,
};
use poot_kernelgen::NumericalContract;
use poot_npu::XdnaConfig;
use poot_npu_artifacts::AieLimitRefusal;
use poot_target::Queried;

use common::{Const, Stream, constant, npu, refusal_of, store, worst_against};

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

fn compiled(fixture: &Fixture, target: &Target) -> Program {
    compile(
        &fixture.graph,
        target,
        &CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{}: the graph does not compile for the NPU: {e}",
            fixture.name
        )
    })
}

/// The contract and the tiling, as (tiles, runs), the planner gave the program's one matmul.
fn planned(program: &Program, name: &str) -> (NumericalContract, (usize, usize)) {
    let matmuls: Vec<_> = program
        .graph()
        .eqns()
        .iter()
        .filter(|eqn| matches!(eqn.op, OpKind::MatMul { .. }))
        .collect();
    let [eqn] = matmuls.as_slice() else {
        panic!("{name}: expected one matmul, found {}", matmuls.len());
    };
    match program.kernel_choice(eqn) {
        KernelChoice::Serialized {
            contract,
            contraction: Some(contraction),
            ..
        } => (
            *contract,
            (contraction.tiling.tiles(), contraction.tiling.steps()),
        ),
        other => panic!("{name}: the matmul is planned as {other:?}"),
    }
}

/// Run each case on the NPU and hold every element to its contract; a failure names the case and element.
fn check(cases: Vec<Case>) {
    let mut failures = Vec::new();
    for case in cases {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let program = compiled(&case.fixture, &target);
        let (contract, tiling) = planned(&program, case.name);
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
        if worst.is_nan() || worst > 1.0 {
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
/// Mutation: drop one tile's share of `N`: in `scripts/poot-aie-link.py`, skip the last host drain of the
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
        let program = compiled(&fixture, &target);
        assert_eq!(program.regions().len(), regions, "[{m}, {k}] x [{k}, {n}]");
        let (contract, _) = planned(&program, fixture.name);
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
    for extents in [[8192, 4, 4], [1024, 16, 1], [2, (1 << 20) + 512, 1]] {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let case = matmul("past every tiling", extents, (0, 0), 1);
        let admitted = compile(
            &case.fixture.graph,
            &target,
            &CompileOptions {
                npu: Some(poot_npu::npu_lowering()),
                ..CompileOptions::new(CompileLimits::STANDARD)
            },
        );
        if admitted.is_ok() {
            // Reached only if planning admitted it: load it, so the failure names what the toolchain says of
            // a program planning should have refused.
            let ran = poot_executor_parity::run_outputs(&mut npu.engine, target, &case.fixture);
            panic!(
                "{extents:?} was admitted for the NPU; loading and running it gave: {}",
                match ran {
                    Ok(_) => "a result".to_string(),
                    Err(e) => e.to_string(),
                }
            );
        }
        let refusal = refusal_of(case.fixture.graph.clone(), target);
        assert_eq!(refusal.missing, Capability::AieSchedule, "{extents:?}");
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
        let (_lock, device) = common::device(XdnaConfig { run_timeout })?;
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
        let case = matmul("past a run", [511, 1 << 16, 1], (0, 0), 1);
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
