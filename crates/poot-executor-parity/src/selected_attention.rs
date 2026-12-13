//! Selected-attention fixtures (POOT-1143 stage 3): attention over the blocks a selection names, on every
//! executor, against the independent f64 attention of `poot_graph_ir::test_support::selected_attention` (tier 2)
//! and, where it is cheap, the oracle's dense definition.

use poot_eval::test_support::StepFixture;
use poot_graph_ir::test_support::block_top_k::{grid_scores, reference_row};
use poot_graph_ir::test_support::selected_attention::{Case, cases, selected_ids};
use poot_graph_ir::{Builder, IndexRange, Outputs, Slot, TensorType, ops};
use poot_graph_plan::{KernelChoice, Target};
use poot_tensor::{DType, HostTensor};

use crate::{Fixture, store_from_tensors};

/// One case: the op's program over seeded operands, and the f64 reference output it must match.
pub struct SelectedAttentionCase {
    /// The selected-attention program, its constants (`q`, `k`, `v`) and the selection slots.
    pub fixture: Fixture,
    /// The reference output `[batch, hq, lq, d]`, row-major.
    pub expected: Vec<f64>,
    /// Whether the oracle's dense definition is cheap enough to run on `fixture` too.
    pub oracle: bool,
}

/// The cases: the shared selection cases (decode over a GQA pair, a prefill with empty and short selections,
/// every block selected), and `wide`, the design's deep decode: 24 query heads over 2 key/value heads of 256,
/// 32768 stored positions (8192 blocks of four), 512 blocks selected by the plain selection of random scores.
/// The device sums 2052 keys per head where the dense definition would sum 32768.
pub fn all() -> Vec<SelectedAttentionCase> {
    let mut all: Vec<SelectedAttentionCase> = cases()
        .into_iter()
        .zip([
            "selected_attention_decode",
            "selected_attention_prefill_short_selections",
            "selected_attention_every_block",
            "selected_attention_prefill_wide_gqa_group",
        ])
        .map(|(case, name)| build(name, &case, true))
        .collect();
    let (ratio, blocks, k) = (4, 8192, 512);
    let pos = vec![(ratio * blocks - 1) as i32];
    let ids = reference_row(&grid_scores(blocks, 1 << 20, 99), pos[0], ratio, k)[..k].to_vec();
    all.push(build(
        "selected_attention_wide",
        &Case {
            label: "wide".into(),
            batch: 1,
            hq: 24,
            n_rep: 12,
            lq: 1,
            lk: ratio * blocks,
            d: 256,
            ratio,
            k,
            pos,
            ids,
        },
        false,
    ));
    all
}

fn build(name: &'static str, case: &Case, oracle: bool) -> SelectedAttentionCase {
    let [q, k, v] = case.operands(21);
    let expected = case.reference(&q, &k, &v);
    build_with(name, case, [q, k, v], expected, oracle)
}

fn build_with(
    name: &'static str,
    case: &Case,
    [q, k, v]: [Vec<f32>; 3],
    expected: Vec<f64>,
    oracle: bool,
) -> SelectedAttentionCase {
    let (batch, hq, lq, lk, d, hkv) = (case.batch, case.hq, case.lq, case.lk, case.d, case.hkv());
    let b = Builder::for_tests();
    let q_in = b
        .constant("q", TensorType::f32(vec![batch, hq, lq, d]))
        .unwrap();
    let k_in = b
        .constant("k", TensorType::f32(vec![batch, hkv, lk, d]))
        .unwrap();
    let v_in = b
        .constant("v", TensorType::f32(vec![batch, hkv, lk, d]))
        .unwrap();
    let blocks = lk.div_ceil(case.ratio);
    // The words a real step declares (a block id or `-1`, a position inside the cache): the mask's casts to
    // F32 are proven exact from them.
    let ids_in = b
        .slot_named_ranged(
            Slot::Token,
            "ids",
            TensorType::new(vec![batch, 1, lq, case.k], DType::I32),
            IndexRange::new(-1, blocks as i64).unwrap(),
        )
        .unwrap();
    let pos_in = b
        .slot_ranged(
            Slot::Pos,
            TensorType::new(vec![batch, lq], DType::I32),
            IndexRange::below(lk).unwrap(),
        )
        .unwrap();
    // The tracer's composition; `compile` forms the `SelectedAttention` the row runs the kernel of.
    let out = ops::selected_attention(
        &b,
        ops::BlockSelectedAttention {
            q: q_in,
            k: k_in,
            v: v_in,
            ids: ids_in,
            pos: pos_in,
            n_rep: case.n_rep,
            scale: case.scale(),
            softcap: None,
            ratio: case.ratio,
            precision: poot_graph_ir::OperandPrecision::Exact,
        },
    )
    .unwrap();
    let graph = b.finish(Outputs::new(out)).unwrap();
    let step = || {
        [
            (
                ids_in,
                HostTensor::i32(vec![batch, 1, lq, case.k], case.ids.clone()),
            ),
            (pos_in, HostTensor::i32(vec![batch, lq], case.pos.clone())),
        ]
        .into_iter()
        .map(|(slot, tensor)| StepFixture {
            key: graph
                .meta(slot.id())
                .slot_key()
                .expect("a slot input has a key")
                .clone(),
            tensor,
        })
        .collect::<Vec<_>>()
    };
    let steps = vec![step(), step()];
    SelectedAttentionCase {
        fixture: Fixture {
            name,
            graph,
            store: store_from_tensors(vec![
                ("q", HostTensor::f32(vec![batch, hq, lq, d], q)),
                ("k", HostTensor::f32(vec![batch, hkv, lk, d], k)),
                ("v", HostTensor::f32(vec![batch, hkv, lk, d], v)),
            ]),
            steps,
        },
        expected,
        oracle,
    }
}

/// `fixture`'s program, compiled for `target`, runs its one attention through the generated kernel, not a
/// decomposition into dense primitives.
fn assert_runs_the_kernel(fixture: &Fixture, target: Target) {
    let staged = crate::staged(fixture, target);
    let kernels = staged
        .stages()
        .flat_map(|(_, _, program)| {
            program.planned().filter(move |(eqn, _)| {
                eqn.op.name().starts_with("selected_attention")
                    && matches!(
                        program.kernel_choice(eqn),
                        KernelChoice::Generated(request) if request.family() == "attention"
                    )
            })
        })
        .count();
    assert_eq!(
        kernels, 1,
        "{}: the attention runs the kernel",
        fixture.name
    );
}

/// Run `case` on `exec`: the program ran the kernel, and the device's output equals the f64 reference within
/// the tier-2 tolerance at every step. The caller then compares the device with the oracle's dense definition
/// through `run_parity` where [`SelectedAttentionCase::oracle`].
pub fn assert_device_attends(
    exec: &mut dyn poot_executor::Executor,
    target: Target,
    case: &SelectedAttentionCase,
) {
    let name = case.fixture.name;
    assert_runs_the_kernel(&case.fixture, target);
    let outputs = crate::run_outputs(exec, target, &case.fixture).unwrap_or_else(|e| panic!("{e}"));
    for (step, got) in outputs.iter().enumerate() {
        let got = got.as_f32().expect("an F32 attention output");
        assert_eq!(
            got.len(),
            case.expected.len(),
            "{name} step {step}: output length"
        );
        for (i, (g, w)) in got.iter().zip(&case.expected).enumerate() {
            assert!(
                (f64::from(*g) - w).abs() <= 2e-4 * (1.0 + w.abs()),
                "{name} step {step}: output element {i}: the device has {g}, the reference {w}"
            );
        }
    }
}

/// The deep decode of the perf receipt at `lk` stored positions (24 query heads over 2 key/value heads of 256,
/// blocks of four, 512 selected by the plain selection of random scores): the selected attention and, over the
/// same operands, the dense attention every key position of the cache goes through. No reference output is
/// computed (the receipt times the kernels; the cases of [`all`] check them).
pub fn deep_decode_pair(lk: usize) -> (Fixture, Fixture) {
    let (ratio, k) = (4, 512);
    let blocks = lk / ratio;
    let pos = vec![(lk - 1) as i32];
    let ids = reference_row(&grid_scores(blocks, 1 << 20, 99), pos[0], ratio, k)[..k].to_vec();
    let case = Case {
        label: "deep decode".into(),
        batch: 1,
        hq: 24,
        n_rep: 12,
        lq: 1,
        lk,
        d: 256,
        ratio,
        k,
        pos,
        ids,
    };
    let operands = case.operands(33);
    let selected = build_with(
        "selected_attention_deep_decode",
        &case,
        operands.clone(),
        Vec::new(),
        false,
    )
    .fixture;

    // Dense: the same q, k, v under the all-visible causal mask, the plain attention of a dense layer.
    let [q, kk, v] = operands;
    let b = Builder::for_tests();
    let (hq, hkv, d) = (case.hq, case.hkv(), case.d);
    let q_in = b.constant("q", TensorType::f32(vec![1, hq, 1, d])).unwrap();
    let k_in = b
        .constant("k", TensorType::f32(vec![1, hkv, lk, d]))
        .unwrap();
    let v_in = b
        .constant("v", TensorType::f32(vec![1, hkv, lk, d]))
        .unwrap();
    let mask_in = b
        .constant("mask", TensorType::f32(vec![1, 1, 1, lk]))
        .unwrap();
    let out = poot_graph_ir::ops::masked_attention(
        &b,
        poot_graph_ir::ops::MaskedAttention::new(
            q_in,
            k_in,
            v_in,
            case.n_rep,
            case.scale(),
            mask_in,
        ),
    )
    .unwrap();
    let dense = Fixture {
        name: "dense_attention_deep_decode",
        graph: b.finish(Outputs::new(out)).unwrap(),
        store: store_from_tensors(vec![
            ("q", HostTensor::f32(vec![1, hq, 1, d], q)),
            ("k", HostTensor::f32(vec![1, hkv, lk, d], kk)),
            ("v", HostTensor::f32(vec![1, hkv, lk, d], v)),
            ("mask", HostTensor::f32(vec![1, 1, 1, lk], vec![0.0; lk])),
        ]),
        steps: vec![Vec::new(), Vec::new()],
    };
    (selected, dense)
}

/// The prefill chunk of the perf receipt: the last 1024 queries of a prompt of `lk` stored positions (24 query
/// heads over 2 key/value heads of 256, blocks of four, 512 selected by the plain selection of per-query random
/// scores), the shape Flash-Next runs at chunk 1024 of a long prompt. Past the first few blocks every query
/// visits its full 2052 candidates, so the cost per chunk is flat in `lk`. No reference output is computed.
pub fn prefill_chunk_fixture(lk: usize) -> Fixture {
    let (ratio, k, chunk) = (4, 512, 1024);
    let pos: Vec<i32> = ((lk - chunk) as i32..lk as i32).collect();
    let case = Case {
        label: "prefill chunk".into(),
        batch: 1,
        hq: 24,
        n_rep: 12,
        lq: chunk,
        lk,
        d: 256,
        ratio,
        k,
        ids: selected_ids(&pos, lk / ratio, ratio, k, 1 << 20),
        pos,
    };
    let operands = case.operands(33);
    build_with(
        "selected_attention_prefill_chunk",
        &case,
        operands,
        Vec::new(),
        false,
    )
    .fixture
}

/// One TSV line of a perf receipt: `receipt backend fixture median_us min_us max_us samples`.
fn print_receipt_line(backend: &str, name: &str, mut samples: Vec<std::time::Duration>) {
    samples.sort();
    let us = |d: std::time::Duration| d.as_secs_f64() * 1e6;
    println!(
        "receipt\t{backend}\t{name}\t{:.1}\t{:.1}\t{:.1}\t{}",
        us(samples[samples.len() / 2]),
        us(samples[0]),
        us(*samples.last().expect("samples")),
        samples.len()
    );
}

/// The perf receipt of the block top-k kernel on `exec` (device timestamps, not host wall) at 2048, 8192 and
/// 32768 blocks, one query of 512 kept: prints a line per size, returns how many.
pub fn print_top_k_receipt(
    exec: &mut dyn poot_executor::Executor,
    target: Target,
    backend: &str,
) -> usize {
    let top_k: Vec<Fixture> = [2048, 8192, 32768]
        .into_iter()
        .map(crate::block_top_k::timing_fixture)
        .collect();
    let refs: Vec<&Fixture> = top_k.iter().collect();
    let samples = crate::receipt(exec, target, &refs, 4, 8).unwrap_or_else(|e| panic!("{e}"));
    for (fixture, samples) in top_k.iter().zip(samples) {
        print_receipt_line(backend, fixture.name, samples);
    }
    top_k.len()
}

/// The perf receipt of the selected attention over the deep decode at `lk` stored positions, against the dense
/// attention over the same operands when `dense` (the dense row at 128K is the longest dispatch of the family: a
/// device that cannot run it, as wgpu on this box cannot, passes `false`). Prints a line per fixture, returns
/// how many.
pub fn print_attention_receipt(
    exec: &mut dyn poot_executor::Executor,
    target: Target,
    backend: &str,
    lk: usize,
    dense: bool,
) -> usize {
    let (selected, dense_fixture) = deep_decode_pair(lk);
    let fixtures: Vec<&Fixture> = if dense {
        vec![&selected, &dense_fixture]
    } else {
        vec![&selected]
    };
    let samples = crate::receipt(exec, target, &fixtures, 4, 8).unwrap_or_else(|e| panic!("{e}"));
    for (fixture, samples) in fixtures.iter().zip(samples) {
        print_receipt_line(backend, &format!("{}_{lk}", fixture.name), samples);
    }
    fixtures.len()
}

/// The perf receipt of the selected attention over the prefill chunk of [`prefill_chunk_fixture`] at `lk`
/// stored positions (device timestamps). Prints a line, returns how many.
pub fn print_prefill_receipt(
    exec: &mut dyn poot_executor::Executor,
    target: Target,
    backend: &str,
    lk: usize,
) -> usize {
    let fixture = prefill_chunk_fixture(lk);
    let samples = crate::receipt(exec, target, &[&fixture], 4, 8).unwrap_or_else(|e| panic!("{e}"));
    for samples in samples {
        print_receipt_line(backend, &format!("{}_{lk}", fixture.name), samples);
    }
    1
}

/// Build a `SelectedAttention` fixture with an F16 KV cache (matching Flash-Next's production cache dtype) and
/// return both the `SelectedAttentionCase` (whose `expected` is the independent f64 reference over the f16-rounded
/// K and V) and the `Case`.
fn build_f16_kv_case(name: &'static str, case: &Case, compute_ref: bool) -> SelectedAttentionCase {
    let (batch, hq, lq, lk, d, hkv) = (case.batch, case.hq, case.lq, case.lk, case.d, case.hkv());
    let [q, k_raw, v_raw] = case.operands(33);
    let to_f16 = |xs: &[f32]| -> (Vec<u16>, Vec<f32>) {
        let halfs: Vec<u16> = xs
            .iter()
            .copied()
            .map(poot_tensor::float::f32_to_f16)
            .collect();
        let widened: Vec<f32> = halfs
            .iter()
            .copied()
            .map(poot_tensor::float::f16_to_f32)
            .collect();
        (halfs, widened)
    };
    let (k_half, k_widened) = to_f16(&k_raw);
    let (v_half, v_widened) = to_f16(&v_raw);
    let expected = if compute_ref {
        case.reference(&q, &k_widened, &v_widened)
    } else {
        Vec::new()
    };
    let b = Builder::for_tests();
    let q_in = b
        .constant("q", TensorType::f32(vec![batch, hq, lq, d]))
        .unwrap();
    let kv_ty = TensorType::new(vec![batch, hkv, lk, d], DType::F16);
    let k_in = b.constant("k", kv_ty.clone()).unwrap();
    let v_in = b.constant("v", kv_ty).unwrap();
    let blocks = lk.div_ceil(case.ratio);
    let ids_in = b
        .slot_named_ranged(
            Slot::Token,
            "ids",
            TensorType::new(vec![batch, 1, lq, case.k], DType::I32),
            IndexRange::new(-1, (blocks + 2) as i64).unwrap(),
        )
        .unwrap();
    let pos_in = b
        .slot_ranged(
            Slot::Pos,
            TensorType::new(vec![batch, lq], DType::I32),
            IndexRange::below(lk).unwrap(),
        )
        .unwrap();
    let out = ops::selected_attention(
        &b,
        ops::BlockSelectedAttention {
            q: q_in,
            k: k_in,
            v: v_in,
            ids: ids_in,
            pos: pos_in,
            n_rep: case.n_rep,
            scale: case.scale(),
            softcap: None,
            ratio: case.ratio,
            precision: poot_graph_ir::OperandPrecision::Exact,
        },
    )
    .unwrap();
    let graph = b.finish(Outputs::new(out)).unwrap();
    let step = || {
        [
            (
                ids_in,
                HostTensor::i32(vec![batch, 1, lq, case.k], case.ids.clone()),
            ),
            (pos_in, HostTensor::i32(vec![batch, lq], case.pos.clone())),
        ]
        .into_iter()
        .map(|(slot, tensor)| StepFixture {
            key: graph
                .meta(slot.id())
                .slot_key()
                .expect("a slot input has a key")
                .clone(),
            tensor,
        })
        .collect::<Vec<_>>()
    };
    let steps = vec![step(), step()];
    SelectedAttentionCase {
        fixture: Fixture {
            name,
            graph,
            store: store_from_tensors(vec![
                ("q", HostTensor::f32(vec![batch, hq, lq, d], q)),
                ("k", HostTensor::f16(vec![batch, hkv, lk, d], k_half)),
                ("v", HostTensor::f16(vec![batch, hkv, lk, d], v_half)),
            ]),
            steps,
        },
        expected,
        oracle: false,
    }
}

fn planned_selected_attention_schedule(
    exec: &dyn poot_executor::Executor,
    fixture: &Fixture,
    target: Target,
    policy: poot_graph_ir::MatmulPrecision,
) -> (
    poot_graph_ir::OperandPrecision,
    poot_kernelgen::AttentionSchedule,
) {
    let staged = crate::staged_under(exec, fixture, target, policy);
    staged
        .stages()
        .flat_map(|(_, _, program)| {
            program.planned().filter_map(move |(eqn, _)| {
                let poot_graph_ir::OpKind::SelectedAttention(attrs) = &eqn.op else {
                    return None;
                };
                let spec = match program.kernel_choice(eqn) {
                    KernelChoice::Generated(poot_kernelgen::KernelRequest::Attention(spec)) => spec,
                    KernelChoice::Generated(poot_kernelgen::KernelRequest::AttentionRows(rows)) => {
                        &rows.spec
                    }
                    other => panic!(
                        "{}: expected generated attention, got {other:?}",
                        fixture.name
                    ),
                };
                Some((attrs.precision, spec.schedule))
            })
        })
        .next()
        .unwrap_or_else(|| panic!("{}: planned SelectedAttention equation", fixture.name))
}

/// POOT-1353: on a multi-wave matrix-unit backend (ROCm, Raw Vulkan, PTX), a Flash-Next-grouped block-selected
/// prefill (`hq = 24, n_rep = 12` heads per KV group, `lq = 128`, `lk = 513` padded off the block size, `ratio = 4,
/// k = 32`, F16 KV cache, at both `d = 64` and Flash-Next's `d = 256`) compiles under `MatmulPrecision::Narrow` to
/// the `br == 1` tensor-core fragment tiling and matches the independent f64 reference at recording and replay -
/// including zero-candidate empty queries, unfinished tail blocks, `-1` padding, future block IDs (past `pos`),
/// and stray block IDs at and past the stored `lk` extent.
pub fn assert_narrow_selected_attention_on_device(
    exec: &mut dyn poot_executor::Executor,
    target: Target,
) {
    for (name, d) in [
        ("selected_attention_narrow_fragment_d64", 64usize),
        ("selected_attention_narrow_fragment_d256", 256usize),
    ] {
        let (ratio, blocks, k, lq) = (4, 128, 32, 128);
        // Padded cache extent (`513 = 128 * 4 + 1`) so an out-of-range block ID is tested alongside real keys.
        let lk = ratio * blocks + 1;
        // Positions 0..16 cover empty selections, block boundaries and unfinished blocks; positions 16..128 cover deep
        // multi-block selections up to `lk - 1`.
        let mut pos: Vec<i32> = (0..lq)
            .map(|i| {
                if i < 16 {
                    i as i32
                } else {
                    (ratio * blocks - lq + i) as i32
                }
            })
            .collect();
        let mut ids = selected_ids(&pos, blocks, ratio, k, 1 << 20);
        // Query 3 (`pos = 3`) sits on a completed block boundary so its unfinished tail slot is empty; clearing its
        // selected ids exercises a true zero-candidate empty query (`l == 0`).
        ids[3 * k..4 * k].fill(-1);
        // Inject future block IDs on query 9 (`pos = 9`: blocks 0..1 complete, block 2 unfinished, blocks 5..6 future),
        // boundary block `128` on query 126 (`pos = 510`), and out-of-range block `129` on query 127 (`pos = 512`,
        // whose unfinished tail visits stored key `512 < lk = 513` cleanly once).
        ids[9 * k] = 0;
        ids[9 * k + 1] = 5;
        ids[9 * k + 2] = 6;
        ids[126 * k + (k - 1)] = 128;
        pos[127] = 512;
        ids[127 * k + (k - 1)] = 129;
        let case = Case {
            label: name.into(),
            batch: 1,
            hq: 24,
            n_rep: 12,
            lq,
            lk,
            d,
            ratio,
            k,
            ids,
            pos,
        };
        let built = build_f16_kv_case(name, &case, true);
        let (precision, schedule) = planned_selected_attention_schedule(
            exec,
            &built.fixture,
            target,
            poot_graph_ir::MatmulPrecision::Narrow,
        );
        assert!(
            !precision.is_exact(),
            "{name}: expected narrowed precision on matrix-unit target, got {precision:?}"
        );
        assert!(
            matches!(
                schedule,
                poot_kernelgen::AttentionSchedule::Tiled {
                    br: 1,
                    micro: poot_kernelgen::AttentionMicro::Fragment { .. },
                    ..
                }
            ),
            "{name}: expected br=1 fragment tiling, got {schedule:?}"
        );
        let outputs = crate::run_outputs_under(
            exec,
            target,
            &built.fixture,
            poot_graph_ir::MatmulPrecision::Narrow,
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        for (step, got) in outputs.iter().enumerate() {
            let got = got.as_f32().expect("an F32 attention output");
            assert_eq!(
                got.len(),
                built.expected.len(),
                "{name} step {step}: length"
            );
            for (i, (g, w)) in got.iter().zip(&built.expected).enumerate() {
                if (i / d) % lq == 3 {
                    assert_eq!(
                        *g, 0.0,
                        "{name} step {step}: empty query element {i} != 0.0"
                    );
                }
                assert!(
                    g.is_finite() && (f64::from(*g) - w).abs() <= 2.5e-3 * (1.0 + w.abs()),
                    "{name} step {step}: element {i}: device {g}, reference {w}"
                );
            }
        }
    }
}

/// POOT-1353: on a single-wave device (`wgpu`, `config.waves == 1`), `MatmulPrecision::Narrow` leaves
/// `SelectedAttention` `Exact` (`Streaming`) and never silently runs a 1-wave fragment kernel.
pub fn assert_narrow_policy_stays_exact_on_single_wave_device(
    exec: &mut dyn poot_executor::Executor,
    target: Target,
) {
    let (ratio, lk, k, lq) = (4, 256, 16, 64);
    let pos: Vec<i32> = (0..lq).map(|i| (lk - lq + i) as i32).collect();
    let case = Case {
        label: "wgpu_selected_attention_stays_exact".into(),
        batch: 1,
        hq: 24,
        n_rep: 12,
        lq,
        lk,
        d: 64,
        ratio,
        k,
        ids: selected_ids(&pos, lk / ratio, ratio, k, 1 << 20),
        pos,
    };
    let built = build_f16_kv_case("selected_attention_wgpu_stays_exact", &case, true);
    let (precision, schedule) = planned_selected_attention_schedule(
        exec,
        &built.fixture,
        target,
        poot_graph_ir::MatmulPrecision::Narrow,
    );
    assert!(
        precision.is_exact(),
        "single-wave target must stay Exact under Narrow policy, got {precision:?}"
    );
    assert!(
        matches!(
            schedule,
            poot_kernelgen::AttentionSchedule::Streaming { .. }
        ),
        "single-wave target must keep Streaming schedule, got {schedule:?}"
    );
    let outputs = crate::run_outputs_under(
        exec,
        target,
        &built.fixture,
        poot_graph_ir::MatmulPrecision::Narrow,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    for (step, got) in outputs.iter().enumerate() {
        let got = got.as_f32().expect("an F32 attention output");
        for (i, (g, w)) in got.iter().zip(&built.expected).enumerate() {
            assert!(
                (f64::from(*g) - w).abs() <= 2e-4 * (1.0 + w.abs()),
                "step {step} element {i}: device {g}, reference {w}"
            );
        }
    }
}

/// POOT-1353 interleaved A/B perf receipt at `lk` stored positions for the Flash-Next 1024-token prefill chunk
/// (`1024` queries, `24` query heads over `2` key/value heads of width `256`, `512` blocks of `4` = `2052`
/// candidates): compares the `Exact` clustered scalar baseline against the `Narrow` tensor-core fragment schedule
/// over both F32 KV and production F16 KV, printing three TSV lines and returning `3`.
pub fn print_prefill_comparison_receipt(
    exec: &mut dyn poot_executor::Executor,
    target: Target,
    backend: &str,
    lk: usize,
) -> usize {
    let (ratio, k, chunk) = (4, 512, 1024);
    let pos: Vec<i32> = ((lk - chunk) as i32..lk as i32).collect();
    let case = Case {
        label: "prefill chunk".into(),
        batch: 1,
        hq: 24,
        n_rep: 12,
        lq: chunk,
        lk,
        d: 256,
        ratio,
        k,
        ids: selected_ids(&pos, lk / ratio, ratio, k, 1 << 20),
        pos,
    };
    let f32_kv = build_with(
        "selected_attention_prefill_chunk",
        &case,
        case.operands(33),
        Vec::new(),
        false,
    )
    .fixture;
    let f16_kv = build_f16_kv_case("selected_attention_prefill_chunk_f16kv", &case, false).fixture;

    let (_, exact_sched) = planned_selected_attention_schedule(
        exec,
        &f32_kv,
        target,
        poot_graph_ir::MatmulPrecision::Exact,
    );
    assert!(
        matches!(
            exact_sched,
            poot_kernelgen::AttentionSchedule::Streaming { .. }
        ),
        "exact baseline must run Streaming, got {exact_sched:?}"
    );
    for (label, fix) in [("narrow_f32kv", &f32_kv), ("narrow_f16kv", &f16_kv)] {
        let (prec, sched) = planned_selected_attention_schedule(
            exec,
            fix,
            target,
            poot_graph_ir::MatmulPrecision::Narrow,
        );
        assert!(
            !prec.is_exact()
                && matches!(
                    sched,
                    poot_kernelgen::AttentionSchedule::Tiled {
                        br: 1,
                        micro: poot_kernelgen::AttentionMicro::Fragment { .. },
                        ..
                    }
                ),
            "{label}: expected narrowed br=1 fragment tiling, got ({prec:?}, {sched:?})"
        );
    }

    let entries = [
        (
            &f32_kv,
            crate::Policy::from(poot_graph_ir::MatmulPrecision::Exact),
        ),
        (
            &f32_kv,
            crate::Policy::from(poot_graph_ir::MatmulPrecision::Narrow),
        ),
        (
            &f16_kv,
            crate::Policy::from(poot_graph_ir::MatmulPrecision::Narrow),
        ),
    ];
    let labels = [
        format!("selected_attention_prefill_chunk_exact_f32kv_{lk}"),
        format!("selected_attention_prefill_chunk_narrow_f32kv_{lk}"),
        format!("selected_attention_prefill_chunk_narrow_f16kv_{lk}"),
    ];
    let samples =
        crate::receipt_under(exec, target, &entries, 4, 8).unwrap_or_else(|e| panic!("{e}"));
    for (label, samples) in labels.iter().zip(samples) {
        print_receipt_line(backend, label, samples);
    }
    entries.len()
}
