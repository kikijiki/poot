//! The recurrence scan composite (POOT-634) through compile, for both families: a generated schedule whose
//! body does not grow with the sequence, one launch for the whole sequence, distinct buffers for
//! `y` and `s_out`, and `s_out` published as state. No device.

use poot_graph_ir::test_support::scan::ScanFixture;
use poot_graph_ir::{Graph, MatmulPrecision, OpKind};
use poot_graph_plan::test_support::{gpu_caps, gpu_caps_mut};
use poot_graph_plan::{
    Capability, CompileError, CompileLimits, CompileOptions, KernelChoice, Plan, PlanError,
    Program, Target, compile,
};
use poot_kernelgen::{
    BodyUse, DELTA_CHUNK_SIZE, DeltaChunkSpec, DeltaChunkStage, KernelRequest, ScanKernel,
    ScanSpec, TriMask,
};
use poot_models::model::{LogitRows, StepSpec};
use poot_models::registry::Registry;
use poot_models::test_support::dense::step;
use poot_target::{AmdArch, Backend};

fn targets() -> [(&'static str, Target); 3] {
    [
        Backend::SpirvVulkan,
        Backend::Nvptx,
        Backend::AmdGcn(AmdArch::gfx1151()),
    ]
    .map(|backend| {
        (
            match backend {
                Backend::SpirvVulkan => "spirv",
                Backend::Nvptx => "nvptx",
                _ => "amdgcn",
            },
            Target::Gpu {
                backend,
                caps: poot_test_util::device_caps::default_caps_for(backend),
            },
        )
    })
}

fn compiled(graph: &Graph, target: &Target) -> Result<Program, CompileError> {
    compile(graph, target, &CompileOptions::new(CompileLimits::STANDARD))
}

fn compiled_exact(graph: &Graph, target: &Target) -> Result<Program, CompileError> {
    compile(
        graph,
        target,
        &CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact),
    )
}

fn families(len: usize) -> [ScanFixture; 2] {
    [
        ScanFixture::delta_rule(2, len, 8, 8),
        ScanFixture::ssd(2, len, 8, 4, 8),
    ]
}

/// The generated scan request, and the scan equation's instruction counts per dispatch.
fn scan_plan(program: &Program) -> (ScanSpec, Vec<usize>) {
    let (eqn, plan) = program
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::Scan(_)))
        .expect("the compiled program keeps the scan");
    let KernelChoice::Generated(KernelRequest::Scan(spec)) = program.kernel_choice(eqn) else {
        panic!(
            "the scan is not generated: {:?}",
            program.kernel_choice(eqn)
        );
    };
    let Plan::Dispatches(dispatches) = plan else {
        panic!("the scan launches: {plan:?}");
    };
    let sizes = dispatches
        .iter()
        .map(|d| {
            d.body()
                .blocks
                .iter()
                .map(|block| block.statements.len() + 1)
                .sum()
        })
        .collect();
    (spec.clone(), sizes)
}

/// The traced graph holds one scan equation and the generated body is the same size for every sequence
/// length: the sequence loop is a runtime loop, not one body copy per chunk.
#[test]
fn graph_and_body_do_not_grow_with_the_chunk_count() {
    let lens = [8, 64, 4096];
    for (family, make) in [
        (
            "delta_rule",
            (|len| families(len)[0]) as fn(usize) -> ScanFixture,
        ),
        ("ssd", |len| families(len)[1]),
    ] {
        let equations: Vec<usize> = lens.map(|len| make(len).graph().graph.eqns().len()).into();
        assert!(
            equations.windows(2).all(|w| w[0] == w[1]),
            "{family}: the traced graph grows with the sequence: equations at L={lens:?} are {equations:?}"
        );
        for (name, target) in targets() {
            let sizes: Vec<_> = lens
                .map(|len| {
                    let program = compiled(&make(len).graph().graph, &target)
                        .unwrap_or_else(|e| panic!("{family} {name} L={len}: {e:?}"));
                    scan_plan(&program).1
                })
                .into();
            eprintln!("{family} {name}: generated scan body instructions at L={lens:?}: {sizes:?}");
            assert!(
                sizes.windows(2).all(|w| w[0] == w[1]),
                "{family} {name}: the generated body grows with the sequence: instructions at L={lens:?} are {sizes:?}"
            );
        }
    }
}

/// `y` and `s_out` are distinct values with distinct buffers, both distinct from the packed result they
/// project, and `s_out` is the committed state.
#[test]
fn results_have_distinct_buffers_and_s_out_is_committed() {
    for fixture in families(6) {
        for (name, target) in targets() {
            let program = compiled(&fixture.graph().graph, &target).unwrap();
            let graph = program.graph();
            let scan_eqn = graph
                .eqns()
                .iter()
                .find(|e| matches!(e.op, OpKind::Scan(_)))
                .unwrap();
            let scan_out = scan_eqn.out;
            let y = graph.result();
            let (s_in, s_out) = graph.state().next().unwrap();
            let plan = program.buffer_plan();
            let label = format!("{:?} {name}", fixture.family);
            let split_state = matches!(
                scan_eqn.op,
                OpKind::Scan(attrs) if attrs.output == poot_graph_ir::ScanOutput::SplitY
            );
            if split_state {
                assert_eq!(scan_out, y, "{label}: split-state scan writes y directly");
                assert!(
                    plan.slot(y).is_some() && plan.slot(s_out).is_some(),
                    "{label}: y and s_out are arena-backed"
                );
                assert_ne!(
                    plan.slot(y),
                    plan.slot(s_out),
                    "{label}: y and s_out are distinct buffers"
                );
            } else {
                let slots = [scan_out, y, s_out].map(|v| plan.slot(v));
                assert!(
                    slots.iter().all(Option::is_some),
                    "{label}: every result is arena-backed: {slots:?}"
                );
                assert_ne!(
                    slots[0], slots[1],
                    "{label}: y does not alias the packed result"
                );
                assert_ne!(
                    slots[0], slots[2],
                    "{label}: s_out does not alias the packed result"
                );
                assert_ne!(
                    slots[1], slots[2],
                    "{label}: y and s_out are distinct buffers"
                );
            }
            assert!(
                program
                    .state_commit()
                    .copies
                    .iter()
                    .any(|c| c.state_output == s_out && c.state_input == s_in),
                "{label}: s_out is committed over s_in: {:?}",
                program.state_commit()
            );
        }
    }
}

fn refusal(error: CompileError) -> Capability {
    let CompileError::Plan(error) = error else {
        panic!("expected a plan refusal, got {error:?}");
    };
    let PlanError::Refused(refusal) = *error else {
        panic!("expected a typed refusal, got {error:?}");
    };
    refusal.missing
}

/// A state column that cannot fit workgroup memory is refused at plan time naming the capability.
#[test]
fn a_state_column_that_cannot_fit_is_refused_before_dispatch() {
    let (_, mut target) = targets().into_iter().next().unwrap();
    gpu_caps_mut(&mut target).lds_bytes = 64; // 16 floats: a 32-row column does not fit
    for fixture in [
        ScanFixture::delta_rule(1, 4, 32, 4),
        ScanFixture::ssd(1, 4, 4, 32, 4),
    ] {
        let missing = refusal(compiled(&fixture.graph().graph, &target).unwrap_err());
        assert_eq!(
            missing,
            Capability::ScanLds {
                rows: 32,
                lds_bytes: 64
            },
            "{:?}",
            fixture.family
        );
    }
}

/// A scan runs as one launch that covers every token, on every backend.
#[test]
fn a_scan_is_one_launch_over_the_whole_sequence() {
    for fixture in families(48) {
        for (name, target) in targets() {
            let label = format!("{:?} {name}", fixture.family);
            let (spec, launches) = scan_plan(&compiled(&fixture.graph().graph, &target).unwrap());
            assert_eq!(launches.len(), 1, "{label}: one launch");
            assert_eq!(spec.len, 48, "{label}: the launch covers the sequence");
            assert_eq!(
                spec.kernel,
                match fixture.family {
                    poot_graph_ir::ScanFamily::DeltaRule => ScanKernel::DeltaRule,
                    poot_graph_ir::ScanFamily::Kda => ScanKernel::Kda,
                    poot_graph_ir::ScanFamily::Ssd => ScanKernel::Ssd,
                }
            );
        }
    }
}

/// Small and large per-head states in three regimes: a short sequence keeps one lane per state column; a long
/// sequence whose unsplit launch leaves the device under-filled shares each column's rows between lanes (a
/// state of 16 rows or more); a long sequence with enough heads to fill the device keeps one lane per column.
/// Whatever the regime, the body it plans uses exactly the workgroup memory the request declares (measured from
/// the body, so a declaration cannot understate it), never more than the device offers, and the workgroup is
/// the widest whose columns fit.
#[test]
fn per_head_states_stay_within_the_declared_resources() {
    for (name, target) in targets() {
        let fill = |width: usize| {
            gpu_caps(&target)
                .compute_units
                .known()
                .expect("a device test needs a known count") as usize
                * 64
                / width
                + 1
        };
        for rows in [4usize, 32, 128, 256] {
            for (regime, filled, len, shares) in [
                ("short", false, 16usize, false),
                ("long", false, 1024, true),
                ("filled", true, 1024, false),
            ] {
                // A filled device: enough heads that one lane per column already launches a wave per unit.
                let heads = |width: usize| if filled { fill(width) } else { 2 };
                for fixture in [
                    ScanFixture::delta_rule(heads(rows), len, rows, 8),
                    ScanFixture::ssd(heads(8), len, 8, rows, 8),
                ] {
                    let label = format!("{regime} {:?} rows={rows} on {name}", fixture.family);
                    let program = compiled_exact(&fixture.graph().graph, &target)
                        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
                    let (spec, _) = scan_plan(&program);
                    let (_, plan) = program
                        .planned()
                        .find(|(eqn, _)| matches!(eqn.op, OpKind::Scan(_)))
                        .unwrap();
                    let Plan::Dispatches(dispatches) = plan else {
                        unreachable!("asserted above")
                    };
                    let used = poot_kernelgen::BodyUse::measure(dispatches[0].body())
                        .expect("measurable workgroup memory");
                    assert_eq!(
                        used.lds_bytes,
                        spec.lds_bytes(),
                        "{label}: declared against measured LDS"
                    );
                    assert!(
                        used.lds_bytes <= u64::from(gpu_caps(&target).lds_bytes),
                        "{label}: LDS {} over the device",
                        used.lds_bytes
                    );
                    assert_eq!(
                        used.workgroup,
                        [spec.cols as u32, 1, 1],
                        "{label}: workgroup"
                    );
                    assert!(
                        spec.cols as u32 <= gpu_caps(&target).max_workgroup_size[0]
                            && spec.cols as u32 <= gpu_caps(&target).max_workgroup_invocations,
                        "{label}: {} lanes over the device's workgroup limits",
                        spec.cols
                    );
                    assert_eq!(
                        rows % spec.row_split,
                        0,
                        "{label}: the split divides the rows"
                    );
                    assert!(
                        spec.row_split == 1 || rows / spec.row_split >= 8,
                        "{label}: split {} leaves a lane under 8 rows",
                        spec.row_split
                    );
                    assert_eq!(
                        spec.row_split > 1,
                        shares && rows >= 16,
                        "{label}: row split {} in this regime",
                        spec.row_split
                    );
                    let planes = if spec.row_split == 1 {
                        0
                    } else {
                        2 * spec.row_split
                    };
                    let wider = spec.state_cols() * 2;
                    let lanes_limit = if spec.row_split == 1 { 64 } else { 256 }
                        .min(gpu_caps(&target).max_workgroup_size[0] as usize);
                    assert!(
                        4 * wider * (rows + planes) > gpu_caps(&target).lds_bytes as usize
                            || wider * spec.row_split > lanes_limit
                            || spec.state_cols() == spec.width.min(64),
                        "{label}: {} columns is not the widest that fits",
                        spec.state_cols()
                    );
                }
            }
        }
    }
}

// ---- the model prefills the scan composite is emitted into ------------------------------------------------

const PROMPT: usize = 4;

fn registered(family: &str, rows: usize, tokens: usize, cap: usize) -> Graph {
    let registry = Registry::builtin().expect("the builtin registry");
    // `family/variant` names one of the family's option fixtures (llama's Mixtral, granite's granitemoe).
    let (name, variant) = family.split_once('/').unwrap_or((family, ""));
    let entry = registry
        .entries()
        .iter()
        .find(|entry| entry.family.as_str() == name)
        .unwrap_or_else(|| panic!("no registered family {name}"));
    let fixture = match variant {
        "" => poot_models::test_support::family_fixtures::base(entry.family),
        variant => poot_models::test_support::family_fixtures::variant(entry.family, variant),
    };
    let model =
        (entry.build)(&fixture.raw(), &fixture.store).unwrap_or_else(|e| panic!("{family}: {e}"));
    model
        .model
        .trace(
            &StepSpec::step(step(rows, tokens, cap, LogitRows::Last)),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap_or_else(|e| panic!("{family}: {e}"))
}

/// The scans of `program` and, for each, the generated request and the dispatches it launches.
fn scans(program: &Program) -> Vec<(ScanSpec, usize)> {
    program
        .planned()
        .filter(|(eqn, _)| matches!(eqn.op, OpKind::Scan(_)))
        .map(|(eqn, plan)| {
            let KernelChoice::Generated(KernelRequest::Scan(spec)) = program.kernel_choice(eqn)
            else {
                panic!(
                    "a scan equation is not generated: {:?}",
                    program.kernel_choice(eqn)
                );
            };
            let Plan::Dispatches(dispatches) = plan else {
                panic!("a scan launches: {plan:?}");
            };
            (spec.clone(), dispatches.len())
        })
        .collect()
}

/// `qwen4exp.prefill` (GDN), `qwen3next.prefill` (GDN) and `nemotron_h.prefill` (SSD) each plan their scans as
/// generated, admitted schedules on every target, with declared resources (the LDS the body states and the serial
/// work). The bound-driven refusal of an oversized state column is
/// `a_state_column_that_cannot_fit_is_refused_before_dispatch`
/// (a whole-model graph cannot take a synthetic budget: every other kernel in it is bounded by it too).
#[test]
fn the_model_prefills_plan_bounded_generated_scans() {
    let graphs: [(&str, ScanKernel, Graph); 3] = [
        (
            "qwen4exp.prefill",
            ScanKernel::DeltaRule,
            registered("qwen4exp", 1, PROMPT, PROMPT),
        ),
        (
            "qwen3next.prefill",
            ScanKernel::DeltaRule,
            registered("qwen3next", 1, PROMPT, PROMPT),
        ),
        (
            "nemotron_h.prefill",
            ScanKernel::Ssd,
            registered("nemotron_h", 1, PROMPT, PROMPT),
        ),
    ];
    for (name, kernel, graph) in &graphs {
        for (target_name, target) in targets() {
            let label = format!("{name} on {target_name}");
            let program = compile(
                graph,
                &target,
                &CompileOptions::new(CompileLimits::STANDARD),
            )
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            let planned = scans(&program);
            assert!(!planned.is_empty(), "{label}: the prefill plans no scan");
            for (spec, launches) in &planned {
                assert_eq!(spec.kernel, *kernel, "{label}");
                assert_eq!(*launches, 1, "{label}: the scan launches once");
                assert!(
                    spec.lds_bytes() <= u64::from(gpu_caps(&target).lds_bytes),
                    "{label}: LDS"
                );
            }
        }
    }
}

/// A recurrent layer's decode step (one token) and its prefill (several) are one recurrence definition: both plan
/// the same generated scan kernel, the decode as a length-1 scan, one per recurrent layer, with no second
/// decode-only composition beside it. The delta-rule families (GDN) and the Kimi delta rule (KDA) both. Mutation:
/// restore the `t == 1` special case in `gdn_scan` (the decode traces `delta_rule_step` again), or trace
/// `kda`'s recurrence token by token again: the decode graph holds no scan (or, for KDA, the prefill's size grows
/// with its tokens) and the row goes red.
#[test]
fn recurrent_decode_and_prefill_plan_the_one_scan_kernel() {
    for (family, kernel) in [
        ("qwen4exp", ScanKernel::DeltaRule),
        ("qwen3next", ScanKernel::DeltaRule),
        ("glm53_flash", ScanKernel::Kda),
    ] {
        for (target_name, target) in targets() {
            let label = format!("{family} on {target_name}");
            let planned = |tokens: usize| {
                let graph = registered(family, 1, tokens, PROMPT);
                let program = compile(
                    &graph,
                    &target,
                    &CompileOptions::new(CompileLimits::STANDARD),
                )
                .unwrap_or_else(|e| panic!("{label} at {tokens} tokens: {e:?}"));
                scans(&program)
            };
            let (decode, prefill) = (planned(1), planned(PROMPT));
            assert!(
                !decode.is_empty(),
                "{label}: the decode step plans no scan (a decode-only recurrence is traced instead)"
            );
            assert_eq!(
                decode.len(),
                prefill.len(),
                "{label}: decode and prefill hold a different number of recurrence kernels"
            );
            for ((d, d_launches), (p, p_launches)) in decode.iter().zip(&prefill) {
                assert_eq!((d.kernel, d.len), (kernel, 1), "{label}");
                assert_eq!(p.kernel, d.kernel, "{label}");
                assert_eq!(
                    (*d_launches, *p_launches),
                    (1, 1),
                    "{label}: one launch each"
                );
                assert_eq!(
                    (d.heads, d.rows, d.width),
                    (p.heads, p.rows, p.width),
                    "{label}: the two steps run the same recurrence layout"
                );
            }
        }
    }
}

/// A KDA prefill's graph does not grow with its tokens: the recurrence is one scan equation however many
/// tokens a step holds (it was `tokens` copies of the update, 14 equations each). Mutation: trace the
/// recurrence token by token again in `kda`; the 8-token graph holds more equations than the 4-token one.
#[test]
fn a_kda_prefill_graph_does_not_grow_with_its_tokens() {
    let eqns = |tokens: usize| {
        registered("glm53_flash", 1, tokens, 2 * PROMPT)
            .eqns()
            .len()
    };
    assert_eq!(
        eqns(2 * PROMPT),
        eqns(PROMPT),
        "the equation count of a KDA step is independent of its token count"
    );
}

/// The schedule is a function of the scan's layout and the device, not of the model it came from: every scan
/// the registered model prefills plan (at their largest traceable prompt) gets exactly the request a synthetic
/// fixture of the same layout gets, on every target. Renaming a family or adding one cannot change the choice
/// because nothing the planner reads names it. The test configs top out at 64 tokens, under the sequence gate
/// of the shared-column schedule, so the split regimes are pinned by the fixture test above, not here.
#[test]
fn a_model_prefill_scan_gets_the_schedule_of_its_layout() {
    const CAPACITY: usize = 64;
    for (family, kernel) in [
        ("qwen4exp", ScanKernel::DeltaRule),
        ("qwen3next", ScanKernel::DeltaRule),
        ("nemotron_h", ScanKernel::Ssd),
    ] {
        let graph = registered(family, 1, CAPACITY, CAPACITY);
        for (target_name, target) in targets() {
            let label = format!("{family} on {target_name}");
            let program = compile(
                &graph,
                &target,
                &CompileOptions::new(CompileLimits::STANDARD),
            )
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            let planned = scans(&program);
            assert!(!planned.is_empty(), "{label}: the prefill plans no scan");
            for (spec, _) in planned {
                let fixture = match kernel {
                    ScanKernel::DeltaRule => {
                        ScanFixture::delta_rule(spec.heads, spec.len, spec.width, 8)
                    }
                    ScanKernel::Kda => ScanFixture::kda(spec.heads, spec.len, spec.width),
                    ScanKernel::Ssd => {
                        ScanFixture::ssd(spec.heads, spec.len, spec.width, spec.rows, 8)
                    }
                };
                let synthetic = scan_plan(&compiled(&fixture.graph().graph, &target).unwrap()).0;
                assert_eq!(
                    (synthetic.cols, synthetic.row_split),
                    (spec.cols, spec.row_split),
                    "{label}: the model's scan and a synthetic scan of the same layout differ"
                );
            }
        }
    }
}

/// The row split of the one streaming scan `fixture` plans on `target` under `MatmulPrecision::Exact`.
fn planned_row_split(fixture: &ScanFixture, target: &Target) -> usize {
    scan_plan(&compiled_exact(&fixture.graph().graph, target).unwrap())
        .0
        .row_split
}

/// SSD shares the rows in the same regime as the delta rule (long sequence, device under-filled, state of
/// 128 rows): its split was measured to win there on wgpu and ROCm (POOT-1112 bank cases), so the family does
/// not enter the rule. Mutation: in `scan_geometry`, return the unsplit shape when `layout.state_rows` is
/// not a delta rule's `layout.width` (a family test by another name); the SSD row goes red with `row_split 1`.
#[test]
fn ssd_splits_in_the_same_regime_as_the_delta_rule() {
    for (name, target) in targets() {
        let delta = ScanFixture::delta_rule(2, 1024, 128, 8);
        let ssd = ScanFixture::ssd(2, 1024, 8, 128, 8);
        assert!(
            planned_row_split(&delta, &target) > 1,
            "{name}: the delta rule is split in the long, under-filled regime"
        );
        assert!(
            planned_row_split(&ssd, &target) > 1,
            "{name}: SSD in the same regime shares the rows"
        );
    }
}

/// The sequence gate is exactly 512 steps: 511 keeps one lane per column, 512 shares the rows (the device
/// is under-filled by two heads, the delta rule). Mutation: change `MIN_SPLIT_STEPS` to 511 or 513; the 511
/// row (`row_split` 16 where 1 is due) or the 512 row goes red.
#[test]
fn the_sequence_gate_sits_at_512_steps() {
    for (name, target) in targets() {
        let at = |len| planned_row_split(&ScanFixture::delta_rule(2, len, 128, 8), &target);
        assert_eq!(at(511), 1, "{name}: 511 steps");
        assert!(at(512) > 1, "{name}: 512 steps share the rows");
    }
}

/// POOT-1761: on multi-wave matrix-unit GPU targets (raw Vulkan, ROCm, NVPTX) under default
/// `MatmulPrecision::Narrow`, `OpKind::Scan(DeltaRule)` at `len >= 64` and `32 <= D <= 128` lowers
/// to the 3-dispatch chunkwise `C = 64` UT/WY matrix-fragment pipeline (`>= 75%` of GDN FLOPs on
/// hardware matrix fragments), with `TriMask::Strict` on `WyPrep` and `TriMask::Inclusive` on
/// `ChunkOut`, narrowed `:u32` index width on `nvptx`, and constant `3` unique compiled kernels
/// across sequence lengths. For `len < 64`, `D > 128`, `MatmulPrecision::Exact`, or
/// non-matrix-unit targets, it retains `ScanKernel::DeltaRule`.
#[test]
fn chunkwise_delta_rule_plans_fragment_tiled_and_respects_gates() {
    use std::collections::HashSet;

    let matrix_targets = [
        (
            "vulkan",
            Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: poot_test_util::device_caps::vulkan_rdna3_igpu(),
            },
        ),
        (
            "rocm",
            Target::Gpu {
                backend: Backend::AmdGcn(AmdArch::gfx1151()),
                caps: poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(
                    AmdArch::gfx1151(),
                )),
            },
        ),
        (
            "nvptx",
            Target::Gpu {
                backend: Backend::Nvptx,
                caps: poot_test_util::device_caps::default_caps_for(Backend::Nvptx),
            },
        ),
    ];

    for (name, target) in &matrix_targets {
        let mut unique_keys_by_len = Vec::new();
        for (heads, len, dim) in [
            (4, 64, 32),
            (4, 100, 32),
            (48, 64, 128),
            (48, 100, 128),
            (48, 512, 128),
            (48, 1024, 128),
            (48, 2048, 128),
        ] {
            let fixture = ScanFixture::delta_rule(heads, len, dim, DELTA_CHUNK_SIZE);
            let program = compiled(&fixture.graph().graph, target)
                .unwrap_or_else(|e| panic!("{name} H={heads} L={len} D={dim}: {e:?}"));
            let (eqn, plan) = program
                .planned()
                .find(|(eqn, _)| matches!(eqn.op, OpKind::Scan(_)))
                .expect("compiled program keeps OpKind::Scan");
            assert!(
                matches!(
                    program.kernel_choice(eqn),
                    KernelChoice::Generated(KernelRequest::DeltaChunk(_))
                ),
                "{name} H={heads} L={len} D={dim}: expected DeltaChunk pipeline, got {:?}",
                program.kernel_choice(eqn)
            );
            let Plan::Dispatches(dispatches) = plan else {
                panic!("{name}: expected dispatches");
            };
            assert_eq!(
                dispatches.len(),
                3,
                "{name} H={heads} L={len} D={dim}: expected 3-dispatch pipeline"
            );
            assert_eq!(
                dispatches.scratch().len(),
                2,
                "{name} H={heads} L={len} D={dim}: expected 2 scratch buffers"
            );
            let mut has_strict_solve = false;
            let mut has_state_carry = false;
            let mut has_inclusive_mask = false;
            let mut fragment_flops: u128 = 0;
            let mut unique_keys: HashSet<&str> = HashSet::new();
            for dispatch in dispatches.iter() {
                unique_keys.insert(dispatch.key());
                if *name == "nvptx" {
                    assert!(
                        dispatch.key().ends_with(":u32"),
                        "nvptx DeltaChunk dispatch must narrow to 32-bit index math: {}",
                        dispatch.key()
                    );
                }
                let KernelChoice::Generated(KernelRequest::DeltaChunk(spec)) = dispatch.choice()
                else {
                    panic!(
                        "{name} L={len} D={dim}: expected DeltaChunk dispatch, got {:?}",
                        dispatch.choice()
                    );
                };
                let used = BodyUse::measure(dispatch.body()).unwrap();
                assert!(
                    !used.fragments.is_empty(),
                    "{name} L={len} D={dim}: stage {:?} must execute matrix fragments",
                    spec.stage
                );
                assert_eq!(
                    used.lds_bytes,
                    spec.lds_bytes(),
                    "{name} L={len} D={dim}: stage {:?} static LDS mismatch",
                    spec.stage
                );
                let b = (spec.heads as u128) * (spec.len.div_ceil(DELTA_CHUNK_SIZE) as u128);
                let c = DELTA_CHUNK_SIZE as u128;
                let d_u = spec.dim as u128;
                fragment_flops += match spec.stage {
                    DeltaChunkStage::WyPrep { .. } => 3 * (2 * b * c * c * d_u),
                    DeltaChunkStage::StateCarry { .. } => 3 * (2 * b * c * d_u * d_u),
                    DeltaChunkStage::ChunkOut { .. } => 2 * (2 * b * c * c * d_u),
                };
                match spec.stage {
                    DeltaChunkStage::WyPrep {
                        mask: TriMask::Strict,
                        ..
                    } => has_strict_solve = true,
                    DeltaChunkStage::StateCarry { .. } => has_state_carry = true,
                    DeltaChunkStage::ChunkOut {
                        mask: TriMask::Inclusive,
                        ..
                    } => has_inclusive_mask = true,
                    other => panic!("{name}: unexpected stage {other:?}"),
                }
            }
            assert!(
                has_strict_solve && has_state_carry && has_inclusive_mask,
                "{name} L={len} D={dim}: missing Strict WyPrep, StateCarry, or Inclusive ChunkOut"
            );
            // Total GDN matmul + solve + state-update FLOPs per chunk:
            // 5*(2*C*C*D) + 3*(2*C*D*D) + C^3/3.
            let nc = len.div_ceil(DELTA_CHUNK_SIZE) as u128;
            let c = DELTA_CHUNK_SIZE as u128;
            let h_u = heads as u128;
            let d_u = dim as u128;
            let total_flops =
                h_u * nc * (5 * 2 * c * c * d_u + 3 * 2 * c * d_u * d_u + c * c * c / 3);
            let frac = fragment_flops as f64 / total_flops as f64;
            assert!(
                frac >= 0.75,
                "{name} H={heads} L={len} D={dim}: FragmentTiled FLOP share {frac:.3} < 0.75 \
                 (fragment_flops={fragment_flops}, total_flops={total_flops})"
            );
            if heads == 48 && dim == 128 && len % DELTA_CHUNK_SIZE == 0 {
                unique_keys_by_len.push((len, unique_keys.len()));
            }
        }
        // Unique compiled kernel count is identically 3 across all L.
        assert!(
            unique_keys_by_len.iter().all(|&(_, k)| k == 3),
            "{name}: expected exactly 3 unique DeltaChunk kernels: {unique_keys_by_len:?}"
        );

        // Gate 1: len < 64 keeps ScanKernel::DeltaRule.
        for short_len in [1usize, 16, 63] {
            let short = ScanFixture::delta_rule(4, short_len, 128, DELTA_CHUNK_SIZE);
            let (spec, launches) = scan_plan(&compiled(&short.graph().graph, target).unwrap());
            assert_eq!(spec.kernel, ScanKernel::DeltaRule);
            assert_eq!(launches.len(), 1);
        }

        // Gate 2: D > 128 keeps ScanKernel::DeltaRule.
        let wide_dim = ScanFixture::delta_rule(4, 128, 192, DELTA_CHUNK_SIZE);
        let (spec, launches) = scan_plan(&compiled(&wide_dim.graph().graph, target).unwrap());
        assert_eq!(spec.kernel, ScanKernel::DeltaRule);
        assert_eq!(launches.len(), 1);

        // Gate 3: MatmulPrecision::Exact keeps ScanKernel::DeltaRule even at L = 1024, D = 128.
        let exact_fx = ScanFixture::delta_rule(4, 1024, 128, DELTA_CHUNK_SIZE);
        let (spec, launches) = scan_plan(&compiled_exact(&exact_fx.graph().graph, target).unwrap());
        assert_eq!(spec.kernel, ScanKernel::DeltaRule);
        assert_eq!(launches.len(), 1);

        // Gate 4: non-matrix-unit target keeps ScanKernel::DeltaRule even at L = 1024, D = 128.
        let mut no_matrix = *target;
        gpu_caps_mut(&mut no_matrix).matrix_units =
            poot_target::Queried::Known(poot_target::MatrixUnits::NONE);
        let (spec, launches) = scan_plan(&compiled(&exact_fx.graph().graph, &no_matrix).unwrap());
        assert_eq!(spec.kernel, ScanKernel::DeltaRule);
        assert_eq!(launches.len(), 1);
    }
}

#[test]
fn chunkwise_delta_rule_falls_back_on_subgroup_and_budget_limits_and_keys_x_groups() {
    use poot_target::{Queried, SubgroupSupport};

    let fx = ScanFixture::delta_rule(48, 1024, 128, DELTA_CHUNK_SIZE);
    let base_target = Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: poot_test_util::device_caps::vulkan_rdna3_igpu(),
    };

    // Incompatible or unknown subgroup caps fall back cleanly to ScanKernel::DeltaRule.
    for subgroup in [
        Queried::Unknown,
        Queried::Known(SubgroupSupport::Absent),
        Queried::Known(SubgroupSupport::Present {
            min_size: 64,
            max_size: 64,
        }),
    ] {
        let mut t = base_target;
        gpu_caps_mut(&mut t).subgroup = subgroup;
        let (spec, _) = scan_plan(&compiled(&fx.graph().graph, &t).unwrap());
        assert_eq!(spec.kernel, ScanKernel::DeltaRule);
    }

    // Tight grid Y cap (1) with max_grid[0] = 1024 (fits 96-WG streaming scan, refuses 3072-WG
    // WyPrep / 6144-WG ChunkOut) or tight body instruction budget falls back cleanly.
    let long_fx = ScanFixture::delta_rule(48, 4096, 128, DELTA_CHUNK_SIZE);
    let mut y1 = base_target;
    gpu_caps_mut(&mut y1).max_grid = [1024, 1, 1];
    let (spec, _) = scan_plan(&compiled(&long_fx.graph().graph, &y1).unwrap());
    assert_eq!(spec.kernel, ScanKernel::DeltaRule);

    let tight_limits = CompileLimits {
        max_body_instructions: std::num::NonZeroUsize::new(500).unwrap(),
        ..CompileLimits::STANDARD
    };
    let tight_program = compile(
        &fx.graph().graph,
        &base_target,
        &CompileOptions::new(tight_limits),
    )
    .expect("streaming ScanKernel::DeltaRule fits 500-instruction budget");
    let (spec, _) = scan_plan(&tight_program);
    assert_eq!(spec.kernel, ScanKernel::DeltaRule);

    // Targets differing only in max_grid[0] produce distinct DeltaChunk kernel keys when folded.
    let mut wide = base_target;
    gpu_caps_mut(&mut wide).max_grid[0] = u32::MAX;
    let mut narrow = base_target;
    gpu_caps_mut(&mut narrow).max_grid[0] = 1024;
    let key_of = |program: &Program| {
        let (_, plan) = program
            .planned()
            .find(|(eqn, _)| matches!(eqn.op, OpKind::Scan(_)))
            .unwrap();
        let Plan::Dispatches(dispatches) = plan else {
            panic!("expected dispatches");
        };
        dispatches
            .iter()
            .find(|d| {
                matches!(
                    d.choice(),
                    KernelChoice::Generated(KernelRequest::DeltaChunk(DeltaChunkSpec {
                        stage: DeltaChunkStage::WyPrep { .. },
                        ..
                    }))
                )
            })
            .expect("WyPrep dispatch")
            .key()
            .to_string()
    };
    let key_wide = key_of(&compiled(&long_fx.graph().graph, &wide).unwrap());
    let key_narrow = key_of(&compiled(&long_fx.graph().graph, &narrow).unwrap());
    assert_ne!(
        key_wide, key_narrow,
        "folded x_groups must isolate DeltaChunk dispatch keys across max_grid[0]"
    );
}
