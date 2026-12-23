//! The real-dimension launch census: a committed record of every contraction and attention schedule `compile`
//! plans for the reference models at their real dimensions, on each reference target.
//!
//! The plan digests (`plan_summary.rs`) are taken over fixtures a few dozen wide, where the Gemv cols rule, the fill
//! factor and the register budget mostly do not bind: a digest there can stay equal while a real plan moves. This
//! census is the evidence a launch-geometry change is judged by. `tests/launch_census/real_dims.tsv` has one row per
//! distinct request: the model, step shape, target, op and the request's `kind` (family, form and, for a dense Gemv,
//! its schedule and shape), how many equations of the program plan exactly that request, and the request's
//! `Debug` text (a reading aid; the request's identity is its typed encoding, not this text), which states every field of its schedule (width, cols, unroll, tiling lanes, output tile, micro
//! tile, depth, key block, grid). A change to a figure the planner reads therefore changes a row.
//!
//! A card that changes plans by design regenerates the file with `just test-launch-census-regen`, reads `git diff`
//! of it and lists every changed row in its landing note. A card that must not change plans leaves the diff empty
//! on the targets it names.
//!
//! The census answers questions of the form "which request does this contraction reach": `rg dense_gemv` over the
//! file lists every equation the dense decode Gemv serves.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use poot_graph_plan::KernelChoice;
use poot_kernelgen::KernelRequest;

#[path = "support/corpus.rs"]
mod corpus;
#[path = "support/real_dims.rs"]
mod real_dims;
#[path = "support/targets.rs"]
mod targets;

use targets::{RefTarget, reference_targets};

/// The environment variable that turns the comparison into a rewrite of the committed file. The
/// `test-launch-census-regen` recipe sets it.
const REGEN_ENV: &str = "POOT_LAUNCH_CENSUS_REGEN";

const HEADER: &str = "model\tshape\ttarget\top\tkind\tequations\trequest\n";

/// The request of `choice` when it is a contraction or an attention schedule: the equations this census records.
fn scheduled(choice: &KernelChoice) -> Option<&KernelRequest> {
    let (KernelChoice::Generated(request) | KernelChoice::Serialized { request, .. }) = choice
    else {
        return None;
    };
    match request {
        KernelRequest::Contraction(_)
        | KernelRequest::Attention(_)
        | KernelRequest::AttentionRows(_)
        | KernelRequest::AttentionCombine(_) => Some(request),
        _ => None,
    }
}

/// One census row's identity; equal rows are counted, not repeated (a 56-layer model plans the same request
/// once per layer).
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Row {
    model: String,
    shape: &'static str,
    target: &'static str,
    op: String,
    kind: String,
    request: String,
}

/// The census text over every real-dimension model, step shape and reference target. A graph `compile` refuses
/// at these dimensions has no row (the supported-models tables record the refusal).
fn render_census() -> String {
    let root = poot_test_util::repo_root();
    let options = targets::options();
    let mut rows: BTreeMap<Row, usize> = BTreeMap::new();
    for model in real_dims::real_models(&root) {
        for &shape in model.shapes() {
            let graph = model.trace(shape);
            for RefTarget { id, target, .. } in reference_targets() {
                let Ok(program) = targets::compile_production(&graph, &target, &options) else {
                    continue;
                };
                for (_, _, stage) in program.stages() {
                    for (eqn, _) in stage.planned() {
                        let choice = stage.kernel_choice(eqn);
                        let Some(request) = scheduled(choice) else {
                            continue;
                        };
                        let row = Row {
                            model: model.label.clone(),
                            shape: shape.name,
                            target: id,
                            op: eqn.op.name().to_string(),
                            kind: request.display_label(),
                            request: format!("{choice:?}"),
                        };
                        *rows.entry(row).or_default() += 1;
                    }
                }
            }
        }
    }
    let mut out = String::from(HEADER);
    for (row, equations) in rows {
        // Every free-text cell is a Debug or label string: none holds a tab or a newline.
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{equations}\t{}",
            row.model, row.shape, row.target, row.op, row.kind, row.request
        )
        .expect("write to a String");
    }
    out
}

fn census_path() -> PathBuf {
    poot_test_util::manifest_dir()
        .join("tests")
        .join("launch_census")
        .join("real_dims.tsv")
}

/// The first rows that differ between two census texts, one `- old` / `+ new` pair each, capped so a sweeping
/// change stays readable (the full diff is `git diff` after the regen recipe).
fn diff(expected: &str, actual: &str) -> String {
    const SHOWN: usize = 12;
    let (old, new): (Vec<&str>, Vec<&str>) = (expected.lines().collect(), actual.lines().collect());
    let removed = old.iter().filter(|line| !new.contains(line));
    let added = new.iter().filter(|line| !old.contains(line));
    let mut out = String::new();
    let (mut removed_count, mut added_count) = (0usize, 0usize);
    for line in removed {
        removed_count += 1;
        if removed_count <= SHOWN {
            writeln!(out, "- {}", line.replace('\t', " | ")).expect("write to a String");
        }
    }
    for line in added {
        added_count += 1;
        if added_count <= SHOWN {
            writeln!(out, "+ {}", line.replace('\t', " | ")).expect("write to a String");
        }
    }
    format!("{removed_count} rows removed, {added_count} rows added\n{out}")
}

/// The committed census equals what `compile` plans now. Mutation: change a figure the planner reads for a
/// real-dimension contraction (for example `GEMV_WIDTH` in `poot-graph-plan`'s predicates, or the Gemv `cols` rule):
/// the rows that carry it change and the failure names them. Without this row the census is a stale report.
#[test]
fn the_launch_census_matches_the_checked_in_file() {
    let actual = render_census();
    let path = census_path();
    if std::env::var_os(REGEN_ENV).is_some() {
        std::fs::create_dir_all(path.parent().expect("the census file has a parent"))
            .expect("create tests/launch_census");
        std::fs::write(&path, &actual).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
        return;
    }
    let expected = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "read {}: {e}\nregenerate with `just test-launch-census-regen`",
            path.display()
        )
    });
    assert!(
        expected == actual,
        "the launch census differs from {}\n{}\n\
         If the plan change is intended, run `just test-launch-census-regen` and list every changed row in \
         the card's landing note.",
        path.display(),
        diff(&expected, &actual)
    );
}

/// POOT-1757 (SC-001): on Strix Halo raw Vulkan (`vulkan_rdna3_igpu`, 65,536 B LDS, `ANY_WAVES` F16 cooperative
/// matrix), a full 36-layer Qwen3-4B BF16 prefill (`M = 512`) compiled under the default narrow policy schedules
/// every contraction onto `Schedule::FragmentTiled` (including 128x128 tiles) with zero `Schedule::RegisterTiled`.
#[test]
fn strix_halo_vulkan_qwen3_4b_prefill_selects_fragment_tiled() {
    use poot_graph_plan::{CompileLimits, CompileOptions};
    use poot_kernelgen::{ContractionSpec, Schedule};
    use poot_models::io::ProgramId;
    use poot_models::test_support::dense::{Dense, Family};

    let qwen3_4b = Dense::new(Family::Qwen3)
        .vocab(151_936)
        .dims(2560, 9728, 36)
        .heads(32, 8)
        .head_dim(128)
        .max_positions(40_960);
    let shape = corpus::Shape {
        name: "prefill",
        program: ProgramId::STEP,
        tokens: 512,
        capacity: 512,
    };
    let fixture = corpus::Fixtured::at(
        "Qwen3-4B".to_string(),
        qwen3_4b.config(),
        std::sync::Arc::from(qwen3_4b.zeroed_model(poot_tensor::DType::BF16).model),
        vec![shape],
    );
    let graph = fixture.trace(shape);
    let vulkan = targets::vulkan_target();
    let options = CompileOptions::new(CompileLimits::STANDARD);
    let program = targets::compile_production(&graph, &vulkan.target, &options)
        .expect("Qwen3-4B BF16 prefill compiles for Strix Halo Vulkan");

    let mut fragment_tiled = 0usize;
    let mut fragment_128x128 = 0usize;
    let mut register_tiled = 0usize;
    let mut gemv = 0usize;
    for (_, _, stage) in program.stages() {
        for (eqn, _) in stage.planned() {
            let Some(KernelRequest::Contraction(spec)) = scheduled(stage.kernel_choice(eqn)) else {
                continue;
            };
            let (schedule, projections) = match spec {
                ContractionSpec::DenseTiled(s) => (s.schedule, 1),
                ContractionSpec::Packed(s) => (s.schedule, 1),
                ContractionSpec::Indexed(s) => (s.schedule, 1),
                ContractionSpec::SiblingTiled(s) => (s.schedule, s.ns.len()),
                _ => {
                    gemv += 1;
                    continue;
                }
            };
            match schedule {
                Schedule::FragmentTiled { pipeline, .. } => {
                    assert_eq!(
                        pipeline,
                        poot_kernelgen::StagePipeline::Single,
                        "Strix Halo Vulkan must stay on StagePipeline::Single"
                    );
                    fragment_tiled += projections;
                    if schedule.output_tile() == Some((128, 128)) {
                        fragment_128x128 += projections;
                    }
                }
                Schedule::RegisterTiled { .. } => register_tiled += projections,
                Schedule::Gemv { .. } => gemv += projections,
            }
        }
    }
    assert_eq!(
        register_tiled, 0,
        "expected 0 RegisterTiled contractions on Strix Halo Vulkan Qwen3-4B prefill, got {register_tiled} \
         (fragment_tiled={fragment_tiled}, fragment_128x128={fragment_128x128}, gemv={gemv})"
    );
    assert_eq!(
        fragment_tiled,
        36 * 7,
        "expected all 252 Qwen3-4B trunk projections (36 layers x 7) on FragmentTiled, got {fragment_tiled} \
         (fragment_128x128={fragment_128x128}, gemv={gemv})"
    );
    assert!(
        fragment_128x128 >= 36 * 5,
        "expected at least 180 Qwen3-4B projections (36 layers x 5, or all 252 with SiblingTiled qkv) on 128x128 FragmentTiled tiles within 65,536 B LDS, \
         got {fragment_128x128} of {fragment_tiled}"
    );
    assert_eq!(gemv, 1, "expected only the 1-row lm_head on Gemv");
}

/// POOT-1762 (`SC-001`, W4-7 Split-K): on 188-SM `sm_120` caps (`ptx_sm120`), small-`N` (`N <= 512`, large `K`,
/// `M >= 128`) `DenseTiled` projections launch `>= 128` CTAs via Split-K (accompanied by a Stage-2 `RowSpec::Fused`
/// reduction over an FP32 partial scratch buffer, with the epilogue never running per partial slice).
///
/// Mutation: disable Split-K when `grid < CUs / 2` in `crates/poot-graph-plan/src/planner/matmul.rs`
/// (`choose_split_k`); small-`N` dispatches drop back to 4..64 CTAs and the `>= 128` CTA assertions fail.
#[test]
fn sm120_small_n_dense_tiled_launches_at_least_128_ctas_via_split_k() {
    use poot_graph_ir::{
        Builder, ElementwiseBinOp, ElementwiseUnOp, MatmulPrecision, OpKind, TensorType,
    };
    use poot_graph_plan::{CompileLimits, CompileOptions, Plan, Target, compile};
    use poot_kernelgen::{ContractionSpec, DenseTiledContraction, RowSpec};
    use poot_target::Backend;
    use poot_tensor::DType;

    let sm120 = Target::Gpu {
        backend: Backend::Nvptx,
        caps: poot_test_util::device_caps::ptx_sm120(),
    };

    // Cover representative small-N prefill projections (GDN gates N=48, KV/small heads N=128/256, MoE router N=512)
    // across M >= 128, large K, both Narrow (FragmentTiled) and Exact (RegisterTiled), plain and with fused epilogue.
    let cases = [
        (
            "gdn_gate_m128_n48_k2560",
            128usize,
            2560usize,
            48usize,
            true,
            true,
        ),
        ("gdn_gate_m512_n48_k5120", 512, 5120, 48, true, true),
        ("gdn_gate_m1024_n48_k5120", 1024, 5120, 48, true, true),
        ("small_proj_m128_n128_k2560", 128, 2560, 128, false, true),
        ("small_proj_m128_n256_k2560", 128, 2560, 256, false, true),
        ("moe_router_m128_n512_k2560", 128, 2560, 512, false, true),
        ("moe_router_m1024_n512_k2560", 1024, 2560, 512, true, false),
    ];

    for precision in [MatmulPrecision::Narrow, MatmulPrecision::Exact] {
        let options = CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(precision);
        for (label, m, k, n, with_epilogue, must_split_k) in cases {
            let b = Builder::for_tests();
            let x = b.constant("x", TensorType::f32(vec![1, m, k])).unwrap();
            let w = b
                .constant("w", TensorType::new(vec![n, k], DType::BF16))
                .unwrap();
            let w_f32 = b.cast(w, DType::F32).unwrap();
            let w_t = b.transpose(w_f32, vec![1, 0]).unwrap();
            let mm = b.matmul(x, w_t).unwrap();
            let out = if with_epilogue {
                let bias = b
                    .constant("bias", TensorType::new(vec![n], DType::BF16))
                    .unwrap();
                let bias_f32 = b.cast(bias, DType::F32).unwrap();
                let biased = b.binary(ElementwiseBinOp::Add, mm, bias_f32).unwrap();
                let neg = b.unary(ElementwiseUnOp::Neg, biased).unwrap();
                let exp = b.unary(ElementwiseUnOp::Exp, neg).unwrap();
                let denom = b
                    .binary_scalar(ElementwiseBinOp::Add, exp, poot_graph_ir::Scalar::F32(1.0))
                    .unwrap();
                b.binary(ElementwiseBinOp::Div, biased, denom).unwrap()
            } else {
                mm
            };
            let graph = b.finish(out).unwrap();
            let program = compile(&graph, &sm120, &options)
                .unwrap_or_else(|e| panic!("{label} ({precision:?}): compile failed: {e}"));
            let (_, plan) = program
                .planned()
                .find(|(eqn, _)| {
                    matches!(
                        eqn.op,
                        OpKind::DenseContraction { .. } | OpKind::ContractionEpilogue { .. }
                    )
                })
                .unwrap_or_else(|| panic!("{label} ({precision:?}): contraction not planned"));
            let Plan::Dispatches(dispatches) = plan else {
                panic!("{label} ({precision:?}): expected Plan::Dispatches");
            };
            let stage0 = &dispatches[0];
            let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::DenseTiled(
                DenseTiledContraction {
                    epilogue,
                    grid,
                    meta,
                    schedule,
                    ..
                },
            ))) = stage0.choice()
            else {
                panic!(
                    "{label} ({precision:?}): expected DenseTiled, got {:?}",
                    stage0.choice()
                );
            };
            let wg = stage0.body().workgroup_size;
            let ctas = (grid[0] / wg[0]) * grid[1];
            let (tile_m, tile_n) = schedule
                .output_tile()
                .expect("DenseTiled schedule must have an output tile");
            let base_tiles = m.div_ceil(tile_m) * n.div_ceil(tile_n);
            assert!(
                ctas >= 128,
                "{label} ({precision:?}): expected >= 128 CTAs on 188-SM sm_120, got {ctas} \
                 (base_tiles={base_tiles}, meta={meta:?})"
            );
            let expect_split_k = must_split_k || base_tiles * 4 < 188 * 3;
            if expect_split_k {
                assert_eq!(
                    dispatches.len(),
                    2,
                    "{label} ({precision:?}): expected 2-stage Split-K pipeline (base_tiles={base_tiles}), got {} dispatches",
                    dispatches.len()
                );
                assert!(
                    meta.len() == 6 && meta[5] >= 2,
                    "{label} ({precision:?}): expected split_k >= 2 in meta[5], got {meta:?}"
                );
                assert!(
                    epilogue.is_none(),
                    "{label} ({precision:?}): Split-K Stage 0 must not run epilogue per partial slice"
                );
                assert_eq!(
                    dispatches.scratch().len(),
                    1,
                    "{label} ({precision:?}): expected 1 FP32 partial scratch buffer"
                );
                assert!(
                    matches!(
                        dispatches[1].choice(),
                        KernelChoice::Generated(KernelRequest::Row(RowSpec::Fused { .. }))
                    ),
                    "{label} ({precision:?}): Stage 1 must be RowSpec::Fused reduction, got {:?}",
                    dispatches[1].choice()
                );
            } else {
                assert_eq!(
                    dispatches.len(),
                    1,
                    "{label} ({precision:?}): already-saturated grid (base_tiles={base_tiles}) should stay single-dispatch"
                );
            }
        }
    }
}

/// POOT-150b (`SC-301`, `FR-301`, `FR-304`): on `sm_120` PTX (`ptx_sm120()`, 101,376 B block LDS,
/// 102,400 B/SM -> `two_stage_lds_cap = 51,200` B), under `compile_production`, `select_operand_precision`
/// narrows all 252 trunk contractions of a full 36-layer `Qwen3-4B BF16` prefill (`M = 512`) to
/// `OperandPrecision::Narrow(FragmentDtype::F16)`. As a result, 216 contractions (`q, k, v, gate, up, down`)
/// run hybrid `Schedule::FragmentTiled { pipeline: StagePipeline::DoubleAsync, .. }` (`F16`-narrowed activation
/// via `cp.async`, `Bf16Packed` weight converted `BF16 -> F32 -> F16` synchronously in `stage_row_weight`),
/// while 36 `o_proj` contractions (`F32` activation + `Bf16Packed` weight) stay on `StagePipeline::Single`;
/// all 36 attention equations run `AttentionSchedule::Tiled { micro: AttentionMicro::Fragment { pipeline:
/// StagePipeline::DoubleAsync, .. }, .. }`, and every `DoubleAsync` body fits within `51,200` B LDS (2 CTAs/SM
/// residency).
#[test]
fn sm120_ptx_qwen3_4b_prefill_selects_double_async_with_2cta_lds() {
    use poot_graph_plan::{CompileLimits, CompileOptions, Target};
    use poot_kernelgen::{
        AttentionMicro, AttentionSchedule, BodyUse, ContractionSpec, Schedule, StagePipeline,
    };
    use poot_models::io::ProgramId;
    use poot_models::test_support::dense::{Dense, Family};

    let qwen3_4b = Dense::new(Family::Qwen3)
        .vocab(151_936)
        .dims(2560, 9728, 36)
        .heads(32, 8)
        .head_dim(128)
        .max_positions(40_960);
    let shape = corpus::Shape {
        name: "prefill",
        program: ProgramId::STEP,
        tokens: 512,
        capacity: 512,
    };
    let fixture = corpus::Fixtured::at(
        "Qwen3-4B".to_string(),
        qwen3_4b.config(),
        std::sync::Arc::from(qwen3_4b.zeroed_model(poot_tensor::DType::BF16).model),
        vec![shape],
    );
    let graph = fixture.trace(shape);
    let caps = poot_test_util::device_caps::ptx_sm120();
    let target = Target::Gpu {
        backend: poot_target::Backend::Nvptx,
        caps,
    };
    let options = CompileOptions::new(CompileLimits::STANDARD);
    let program = targets::compile_production(&graph, &target, &options)
        .expect("Qwen3-4B BF16 prefill compiles for sm_120 PTX");

    let lds_cap = caps.two_stage_lds_cap() as u64;
    assert_eq!(lds_cap, 51_200);
    let mut async_contractions = 0usize;
    let mut single_contractions = 0usize;
    let mut async_attentions = 0usize;
    let mut gemv = 0usize;

    for (_, _, stage) in program.stages() {
        for (eqn, plan) in stage.planned() {
            let Some(req) = scheduled(stage.kernel_choice(eqn)) else {
                continue;
            };
            let max_lds = match plan {
                poot_graph_plan::Plan::Dispatches(dispatches) => dispatches
                    .iter()
                    .map(|d| {
                        BodyUse::measure(d.body())
                            .expect("measurable LDS")
                            .lds_bytes
                    })
                    .max()
                    .unwrap_or(0),
                _ => 0,
            };
            match req {
                KernelRequest::Contraction(spec) => {
                    let schedule = match spec {
                        ContractionSpec::DenseTiled(s) => s.schedule,
                        ContractionSpec::Packed(s) => s.schedule,
                        ContractionSpec::Indexed(s) => s.schedule,
                        _ => {
                            gemv += 1;
                            continue;
                        }
                    };
                    match schedule {
                        Schedule::FragmentTiled {
                            pipeline: StagePipeline::DoubleAsync,
                            ..
                        } => {
                            assert!(
                                max_lds <= lds_cap,
                                "DoubleAsync contraction LDS {max_lds} B > {lds_cap} B"
                            );
                            async_contractions += 1;
                        }
                        Schedule::FragmentTiled {
                            pipeline: StagePipeline::Single,
                            ..
                        } => single_contractions += 1,
                        Schedule::RegisterTiled { .. } => {
                            panic!("unexpected RegisterTiled on sm_120 Qwen3-4B prefill")
                        }
                        Schedule::Gemv { .. } => gemv += 1,
                    }
                }
                KernelRequest::Attention(spec) => match spec.schedule {
                    AttentionSchedule::Tiled {
                        micro:
                            AttentionMicro::Fragment {
                                pipeline: StagePipeline::DoubleAsync,
                                ..
                            },
                        ..
                    } => {
                        assert!(
                            max_lds <= lds_cap,
                            "DoubleAsync attention LDS {max_lds} B > {lds_cap} B"
                        );
                        async_attentions += 1;
                    }
                    other => {
                        panic!("expected DoubleAsync tiled attention on sm_120, got {other:?}")
                    }
                },
                _ => {}
            }
        }
    }
    // Under `compile_production`, `select_operand_precision` narrows all 252 trunk contractions of
    // `Qwen3-4B BF16` to `OperandPrecision::Narrow(FragmentDtype::F16)`: 6 of 7 projections per layer
    // (`q, k, v, gate, up, down` = 216) run hybrid `DoubleAsync` (`F16`-narrowed activation via `cp.async`,
    // `Bf16Packed` weight converted `BF16 -> F32 -> F16` synchronously in `stage_row_weight`), while
    // `o_proj` (36, `F32` activation + `Bf16Packed` weight) stays on `Single`.
    assert_eq!(async_contractions, 36 * 6);
    assert_eq!(single_contractions, 36);
    assert_eq!(async_attentions, 36);
    assert_eq!(gemv, 1);
}
