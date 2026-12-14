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
                Schedule::FragmentTiled { .. } => {
                    fragment_tiled += 1;
                    if schedule.output_tile() == Some((128, 128)) {
                        fragment_128x128 += 1;
                    }
                }
                Schedule::RegisterTiled { .. } => register_tiled += 1,
                Schedule::Gemv { .. } => gemv += 1,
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
    assert_eq!(
        fragment_128x128,
        36 * 5,
        "expected all 180 large Qwen3-4B projections (36 layers x 5) on 128x128 FragmentTiled tiles within 65,536 B LDS, \
         got {fragment_128x128} of {fragment_tiled}"
    );
    assert_eq!(gemv, 1, "expected only the 1-row lm_head on Gemv");
}
