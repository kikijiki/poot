//! POOT-1505 / POOT-1509: the PTX register oracle against the POOT-1509 sweep. Every kernel the sweep compiled for
//! sm_120 (826 tilings of eight shapes, 457 distinct bodies) is rebuilt the way the sweep built it, then asked of the
//! CUDA driver's JIT through the engine's compile feedback (the engine lowers the probe, [`PtxKernelRegisters`] compiles it); the verdict must be the one `ptxas` and the JIT gave then
//! (`tests/data/ptxas_sweep_sm120.tsv`). A host without an NVIDIA device skips.

#![expect(
    unsafe_code,
    reason = "the row points the kernel cache at its own directory through the environment"
)]

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use poot_executor::{Engine, Executor};
use poot_graph_ir::{
    Builder, FragmentDtype, IndexRange, MatmulPrecision, OperandPrecision, Slot, TensorType,
};
use poot_graph_plan::{
    CompileLimits, CompileOptions, FeedbackError, IndexedRows, RegisterFeedback, RegisterProbe,
    Target, compile,
};
use poot_kernelgen::{RegisterTiling, StagedWeight, TiledRows, TiledShape, WeightLayout};
use poot_ptx_device::PtxDevice;
use poot_ptx_runtime::ProbeError;
use poot_quant::WeightFormat;
use poot_runtime_common::DeviceBackend;
use poot_target::calibration::Calibrated;
use poot_target::{Backend, DeviceCaps, KernelCompiler, MatrixUnits, Queried, RegisterFile};
use poot_tensor::DType;

/// The driver the sweep's verdicts were taken on (`cuDriverGetVersion` of 595.91.07): the table says nothing of
/// another compiler, so a row on a different driver fails by name and the sweep is repeated.
const SWEEP_DRIVER_RELEASE: u32 = 13_020;

/// A part the oracle is tabled for: its compute capability and the verdicts of the sweep's kernels on it. The kernels
/// are the same on every part (the PTX is sm_80 text planned under sm_120's register model); the verdicts are not: the
/// narrow fragment kernels near the 255-register ceiling spill on one part and hold on another (POOT-1577: 55 of the
/// 826 differ between sm_120 and sm_86, all of them narrow), so each part is compared with its own table. The sm_120
/// table is ptxas' (POOT-1537) and says the driver agrees with ptxas there; the others are the driver's own verdicts
/// and say the oracle reports what this driver compiles, with no claim about ptxas.
#[derive(Clone, Copy)]
struct Part {
    compute_capability: (u32, u32),
    table: &'static str,
}

const PARTS: [Part; 3] = [
    Part {
        compute_capability: (12, 0),
        table: include_str!("data/ptxas_sweep_sm120.tsv"),
    },
    Part {
        compute_capability: (8, 9),
        table: include_str!("data/jit_verdicts_sm89.tsv"),
    },
    Part {
        compute_capability: (8, 6),
        table: include_str!("data/jit_verdicts_sm86.tsv"),
    },
];

/// The part the sweep's kernels were planned for (its register model) and ptxas was run on.
const SWEEP_PART: Part = PARTS[0];

impl Part {
    /// The part's table rows by key `shape rows precision block schedule`: the registers and whether the kernel spills.
    fn rows(self) -> BTreeMap<String, (u32, bool)> {
        self.table
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| {
                let f: Vec<&str> = line.split('\t').collect();
                (f[..5].join(" "), (f[5].parse().unwrap(), f[6] == "1"))
            })
            .collect()
    }
}
/// The distinct kernel bodies of the sm_120 sweep. The table was swept at 385 (POOT-1509), when a narrowed bf16 dense
/// weight was stored f16 and shared its body with the f16 shape; since POOT-1535 it stays bf16 and the narrowed
/// contraction rounds it in staging, a body of its own. It was swept again on a pod (POOT-1537) after the run readers,
/// the attention walk and the stable rank changed the kernels the planner emits: 457 bodies.
///
/// POOT-1759 (`:u32`, `VectorLoad`, `opt -O2`) and POOT-1760 (switching NVIDIA units from `FragmentLayout::Opaque` to
/// `Declared(NvptxM16N8K16)` with `mma.sync.m16n8k16` + `ldmatrix`) changed NVPTX fragment layout and register counts;
/// the historical POOT-1537 `.tsv` verdict tables stay untouched until the batched Wave-4 RunPod re-sweep regenerates
/// them on live CUDA hardware (`the_ptx_oracle_matches_the_ptxas_sweep_verdicts` stays red until re-swept).
const SWEEP_DISTINCT_BODIES: usize = 457;

#[derive(Clone, Copy)]
enum Kind {
    Grouped(WeightFormat, usize),
    PackedDense(WeightFormat),
    Dense(DType),
}

struct Shape {
    id: &'static str,
    kind: Kind,
    k: usize,
    n: usize,
    rows: &'static [usize],
}

fn shapes() -> Vec<Shape> {
    use WeightFormat::*;
    vec![
        Shape {
            id: "G1",
            kind: Kind::Grouped(Iq2_Xs, 512),
            k: 2560,
            n: 640,
            rows: &[128, 1280, 5120, 20480, 81920],
        },
        Shape {
            id: "G2",
            kind: Kind::Grouped(Iq4_Nl, 512),
            k: 640,
            n: 2560,
            rows: &[1280, 20480],
        },
        Shape {
            id: "G3",
            kind: Kind::Grouped(Q4_K, 128),
            k: 2048,
            n: 768,
            rows: &[1024, 16384],
        },
        Shape {
            id: "D1",
            kind: Kind::PackedDense(Q4_K),
            k: 2560,
            n: 9728,
            rows: &[16, 512, 2048],
        },
        Shape {
            id: "D2",
            kind: Kind::PackedDense(Q6_K),
            k: 9728,
            n: 2560,
            rows: &[512],
        },
        Shape {
            id: "D3",
            kind: Kind::PackedDense(Q8_0),
            k: 2048,
            n: 2048,
            rows: &[512],
        },
        Shape {
            id: "D4",
            kind: Kind::Dense(DType::BF16),
            k: 1024,
            n: 3072,
            rows: &[2048],
        },
        Shape {
            id: "D5",
            kind: Kind::Dense(DType::F16),
            k: 2560,
            n: 9728,
            rows: &[512],
        },
    ]
}

/// sm_120 as the sweep planned it. `lifted` gives the lane a register file far larger than the device's, so the
/// planner's register model admits every tiling the sweep compiled (the sweep lifted that bound to see what the
/// compiler does with them); the kernels are the same, only the enumeration differs.
fn caps(lifted: bool) -> DeviceCaps {
    let file = if lifted {
        RegisterFile {
            per_lane: 4096,
            per_workgroup: 4096 * 1024,
        }
    } else {
        RegisterFile::nvidia(12).unwrap()
    };
    DeviceCaps {
        matrix_units: Queried::Known(MatrixUnits::nvidia((12, 0))),
        register_file: Queried::Known(file),
        compute_units: Queried::Known(188),
        perf_calibration: Calibrated::of_cuda_compute_capability(12, 0),
        // Historical POOT-1537 sweep planned synchronous StagePipeline::Single schedules prior to POOT-150b.
        async_global_to_lds: false,
        ..DeviceCaps::ptx_default()
    }
}

fn graph(shape: &Shape, rows: usize) -> poot_graph_ir::Graph {
    use poot_graph_ir::test_support::packed_graphs::{
        PackedExpertStack, TEST_STACK, packed_indexed_linear, packed_linear,
    };
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![rows, shape.k]))
        .unwrap();
    let out = match shape.kind {
        Kind::Grouped(format, experts) => {
            let ids = b
                .slot_named_ranged(
                    Slot::Activation,
                    "ids",
                    TensorType::new(vec![rows], DType::I32),
                    IndexRange::below(experts).unwrap(),
                )
                .unwrap();
            let table = PackedExpertStack {
                stack: TEST_STACK,
                descriptor: poot_quant::PackedWeight::try_new(format, [shape.n, shape.k]).unwrap(),
                experts,
            };
            packed_indexed_linear(&b, x, ids, &table).unwrap()
        }
        Kind::PackedDense(format) => packed_linear(
            &b,
            x,
            "layer",
            poot_quant::PackedWeight::try_new(format, [shape.n, shape.k]).unwrap(),
            None,
            None,
        )
        .unwrap(),
        Kind::Dense(dtype) => {
            let w = b
                .constant("w", TensorType::new(vec![shape.n, shape.k], dtype))
                .unwrap();
            let wt = b.transpose(w, vec![1, 0]).unwrap();
            b.matmul(x, wt).unwrap()
        }
    };
    b.finish(out).unwrap()
}

/// The shape every candidate tiling is enumerated over: rows free, the weight as the planner stages it.
fn tiled_shape(shape: &Shape, rows: usize, narrow: bool) -> TiledShape {
    let precision = if narrow {
        OperandPrecision::Narrow(FragmentDtype::F16)
    } else {
        OperandPrecision::Exact
    };
    let weight = match shape.kind {
        Kind::Grouped(format, _) | Kind::PackedDense(format) => StagedWeight::Packed(format),
        Kind::Dense(_) => StagedWeight::Dense { bits: 16 },
    };
    TiledShape {
        blocks: 1,
        m_per_block: rows,
        out_per_block: shape.n,
        k: shape.k,
        layout: WeightLayout::Nk,
        rows: TiledRows::Dense,
        narrowed: precision.fragment_dtype(),
        weight,
        activation_stored: None,
    }
}

/// One sweep kernel: its table key, the verdict the sweep recorded, and the body the planner emits for it.
struct Kernel {
    key: String,
    ptxas_registers: u32,
    spills: bool,
    probe: RegisterProbe,
}

/// Plan `shape` at `rows` and `precision` with `tiling` pinned, and take the contraction's body.
fn contraction_body(
    shape: &Shape,
    rows: usize,
    narrow: bool,
    tiling: RegisterTiling,
    caps: DeviceCaps,
) -> Option<poot_kernel_ir::Body> {
    let target = Target::Gpu {
        backend: Backend::Nvptx,
        caps,
    };
    let mut options =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(if narrow {
            MatmulPrecision::Narrow
        } else {
            MatmulPrecision::Exact
        });
    options.declare_precision = narrow;
    options.fragment_only = narrow.then_some(FragmentDtype::F16);
    options.tiling_pin = Some(tiling);
    if matches!(shape.kind, Kind::Grouped(..)) {
        options.indexed_rows_pin = Some(IndexedRows::Grouped);
    }
    let program = compile(&graph(shape, rows), &target, &options).ok()?;
    program
        .planned()
        .flat_map(|(_, plan)| plan.dispatches())
        .find(|d| d.label().starts_with("contraction"))
        .map(|d| d.body().clone())
}

/// Every kernel of the sweep, rebuilt, with `part`'s verdicts: the candidate tilings of each shape under the device's
/// register model and under the lifted one (the sweep's union), those the table names, each planned with its tiling
/// pinned.
fn sweep_kernels(part: Part) -> Vec<Kernel> {
    let table = part.rows();
    let mut seen = HashSet::new();
    let mut kernels = Vec::new();
    let mut promoted_count = 0usize;
    for shape in shapes() {
        for &rows in shape.rows {
            for narrow in [false, true] {
                for lifted in [false, true] {
                    let caps = caps(lifted);
                    for tiling in
                        RegisterTiling::candidates(tiled_shape(&shape, rows, narrow), &caps)
                    {
                        let key = format!(
                            "{} {} {} {} {:?}",
                            shape.id,
                            rows,
                            if narrow { "narrow" } else { "exact" },
                            tiling.output_tile().0,
                            tiling.schedule()
                        );
                        // POOT-1760 switched NVIDIA matrix units from `Opaque` to
                        // `Declared(NvptxM16N8K16)`, eliminating `SCRATCH_ARRAY` and freeing LDS so
                        // `fragment_depth` promotes `83` previously `Opaque` `depth: 32` geometries
                        // to `depth: 64`; POOT-150b added `pipeline: StagePipeline` to
                        // `Schedule::FragmentTiled` (these historical shapes plan as `Single`). Map
                        // layout, `pipeline: Single`, and those `depth: 64 -> 32` promotions solely
                        // for looking up the untouched historical POOT-1537 `.tsv` rows while
                        // rebuilding real `Declared(NvptxM16N8K16)` bodies from the current planner
                        // (until the batched Wave-4 RunPod re-sweep updates the `.tsv` tables for
                        // `Declared(NvptxM16N8K16)`, opt-in `101,376` B LDS, `POOT-150b`, and POOT-1759).
                        let table_key = key
                            .replace("layout: Declared(NvptxM16N8K16)", "layout: Opaque")
                            .replace(", pipeline: Single", "");
                        let (matched_key, &(ptxas_registers, spills), promoted) =
                            if let Some(verdict) = table.get(&table_key) {
                                (table_key, verdict, false)
                            } else if let Some(promoted_key) = table_key
                                .strip_suffix("depth: 64 }")
                                .map(|prefix| format!("{prefix}depth: 32 }}"))
                                && let Some(verdict) = table.get(&promoted_key)
                            {
                                (promoted_key, verdict, true)
                            } else {
                                continue;
                            };
                        if !seen.insert(matched_key) {
                            continue;
                        }
                        if promoted {
                            promoted_count += 1;
                        }
                        let body = contraction_body(&shape, rows, narrow, tiling, caps)
                            .unwrap_or_else(|| panic!("{key}: no contraction body"));
                        kernels.push(Kernel {
                            key,
                            ptxas_registers,
                            spills,
                            probe: RegisterProbe { body },
                        });
                    }
                }
            }
        }
    }
    assert_eq!(
        kernels.len(),
        table.len(),
        "every row of the sweep table is a kernel the planner emits"
    );
    assert_eq!(
        promoted_count, 83,
        "exactly the 83 Opaque depth: 32 tilings promoted to Declared depth: 64 after SCRATCH_ARRAY removal"
    );
    kernels
}

/// The sweep's kernels are rebuilt from the planner, not read from a file: all 826 tilings of the table, 457 distinct
/// bodies. Needs no device. Mutation: leave `lifted` out of the enumeration in `sweep_kernels`; the tilings only the
/// lifted register model admits are missing.
#[test]
fn the_sweep_table_is_the_planners_kernels() {
    let kernels = sweep_kernels(SWEEP_PART);
    let distinct: HashSet<_> = kernels.iter().map(|k| k.probe.digest()).collect();
    assert_eq!(distinct.len(), SWEEP_DISTINCT_BODIES);
    assert_eq!(kernels.iter().filter(|k| k.spills).count(), 374);
}

/// Every part's table names the sweep's kernels, no more and no fewer: a table of another part is the same 826 keys
/// with that part's verdicts. Needs no device.
#[test]
fn every_parts_table_names_the_sweeps_kernels() {
    let keys: Vec<_> = SWEEP_PART.rows().into_keys().collect();
    for part in PARTS {
        let rows = part.rows();
        assert!(
            rows.keys().eq(keys.iter()),
            "sm_{}{}: the table's kernels are not the sweep's",
            part.compute_capability.0,
            part.compute_capability.1
        );
    }
}

/// The device and the table of the part it is. A part with no table has nothing to be compared with: the row fails
/// naming it, so the sweep is taken there and a table added, instead of the row asserting another part's verdicts.
fn open() -> Option<(PtxDevice, Part)> {
    isolated_kernel_cache();
    let device =
        poot_runtime_common::device_skip::open_or_skip(DeviceBackend::Ptx, PtxDevice::new())?;
    let compute_capability = device
        .context()
        .compiler_probe()
        .expect("the device's compiler")
        .compute_capability();
    let part = PARTS
        .into_iter()
        .find(|part| part.compute_capability == compute_capability)
        .unwrap_or_else(|| {
            panic!(
                "no verdict table for sm_{}{}: sweep the kernels on this part and add its table (POOT-1577)",
                compute_capability.0, compute_capability.1
            )
        });
    Some((device, part))
}

/// This process keeps its kernels and verdicts in a directory of its own: a verdict a run of the lane (or of a mutated
/// build) left in the shared cache must not stand in for a compile this row asks for. Set before any engine opens its
/// cache; every test of this binary asks for the same directory.
fn isolated_kernel_cache() {
    static DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("poot-register-oracle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: set once, before this process's tests open an engine, and read only by the kernel cache.
        unsafe { std::env::set_var("POOT_KERNEL_CACHE_DIR", &dir) };
        dir
    });
}

/// The engine over `device` and the compile feedback it plans with.
fn engine_feedback(device: PtxDevice) -> (Engine<PtxDevice>, RegisterFeedback) {
    let engine = Engine::new(device);
    let feedback = engine
        .compile_options(CompileLimits::STANDARD)
        .register_feedback
        .expect("the PTX engine plans with the driver's feedback");
    (engine, feedback)
}

/// The oracle reports the sweep's verdict on every kernel of the sm_120 sweep, from any thread, and names the
/// compiler it asked. Mutation: report `local_bytes: 0` in `PtxKernelRegisters::registers`; the 187 distinct bodies
/// (374 tilings) the compiler spills read "holds".
#[test]
fn the_ptx_oracle_matches_the_ptxas_sweep_verdicts() {
    let Some((device, part)) = open() else { return };
    let kernels = sweep_kernels(part);
    let (_engine, feedback) = engine_feedback(device);
    assert_eq!(
        feedback.compiler(),
        KernelCompiler {
            release: SWEEP_DRIVER_RELEASE,
            compute_capability: part.compute_capability,
        },
        "the sweep's verdicts are the driver 595.91.07's; another compiler needs the sweep repeated"
    );
    let distinct: HashSet<_> = kernels.iter().map(|k| k.probe.digest()).collect();
    let next = AtomicUsize::new(0);
    let wrong = std::sync::Mutex::new(Vec::new());
    let register_gap = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                while let Some(kernel) = kernels.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let verdict = feedback.oracle().compile(&kernel.probe);
                    match verdict {
                        Ok(verdict) => {
                            if verdict.spills() != kernel.spills {
                                wrong.lock().unwrap().push(format!(
                                    "{}: the sweep says {}, the oracle {} bytes of local memory",
                                    kernel.key,
                                    if kernel.spills { "spills" } else { "clean" },
                                    verdict.local_bytes
                                ));
                            }
                            if verdict.registers.abs_diff(kernel.ptxas_registers) > 2 {
                                register_gap.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        Err(error) => wrong
                            .lock()
                            .unwrap()
                            .push(format!("{}: {error}", kernel.key)),
                    }
                }
            });
        }
    });
    println!(
        "compiler {:?}; {} tilings, {} distinct bodies, {} off ptxas by more than 2 registers",
        feedback.compiler(),
        kernels.len(),
        distinct.len(),
        register_gap.load(Ordering::Relaxed)
    );
    let wrong = wrong.into_inner().unwrap();
    assert!(
        wrong.is_empty(),
        "{} of {} kernels disagree with the sweep:\n{}",
        wrong.len(),
        kernels.len(),
        wrong.join("\n")
    );
}

/// The smallest sweep kernel that spills, and one that does not: probes for the rows below.
fn probes(part: Part) -> (RegisterProbe, RegisterProbe) {
    let kernels = sweep_kernels(part);
    let pick = |spills| {
        kernels
            .iter()
            .find(|k| k.spills == spills && k.key.starts_with("D3 512"))
            .expect("a D3 kernel")
            .probe
            .clone()
    };
    (pick(true), pick(false))
}

/// A verdict is compiled once: the second `compile` of a probe through the engine's feedback does not reach the
/// driver, and a fresh engine (a later process, here a second device handle) over the same cache directory reads the
/// verdict from disk and compiles nothing. Mutation: write no verdict file in `VerdictCache::compile`; the fresh
/// engine compiles.
#[test]
fn a_ptx_verdict_is_compiled_once() {
    let Some((device, part)) = open() else { return };
    let (spilling, clean) = probes(part);
    let probes_of =
        |engine: &Engine<PtxDevice>| engine.device().context().native_counters().register_probes;
    let (first, feedback) = engine_feedback(device);
    let oracle = feedback.oracle();
    let verdict = oracle.compile(&spilling).unwrap();
    assert!(verdict.spills(), "the probe is a spilling kernel");
    assert_eq!(oracle.compile(&spilling).unwrap(), verdict);
    assert_eq!(oracle.compile(&clean).unwrap().local_bytes, 0);
    assert_eq!(probes_of(&first), 2, "each probe reaches the driver once");
    let second = PtxDevice::new().expect("a second handle on the device");
    let (second, feedback) = engine_feedback(second);
    let oracle = feedback.oracle();
    assert_eq!(
        oracle.compile(&spilling).unwrap(),
        verdict,
        "the verdict on disk"
    );
    assert_eq!(oracle.compile(&clean).unwrap().local_bytes, 0);
    assert_eq!(
        probes_of(&second),
        0,
        "a fresh engine over the same directory compiles nothing"
    );
}

/// A probe with no verdict is a `Compile` error that names it and does not hold, whether the body does not lower or
/// the driver's JIT refuses its PTX; a thread with no current context asks the same feedback about a probe it has not seen (a cached verdict would not reach the driver) and gets a verdict.
/// Mutation: do not bind the context in `PtxCompilerProbe::function_registers` (call the driver without
/// `with_current`); the second thread's call fails.
#[test]
fn a_probe_the_jit_refuses_is_a_compile_error() {
    let Some((device, part)) = open() else { return };
    let (spilling, clean) = probes(part);
    let compiler = device
        .context()
        .compiler_probe()
        .expect("the device's compiler");
    let (_engine, feedback) = engine_feedback(device);
    // A body with no blocks does not lower.
    let unlowerable = RegisterProbe {
        body: poot_kernel_ir::Body::new("a_body_that_does_not_lower", 0, Vec::new(), Vec::new()),
    };
    match feedback.oracle().compile(&unlowerable) {
        Err(FeedbackError::Compile { name, reason }) => {
            assert_eq!(name, "a_body_that_does_not_lower");
            println!("does not lower: {reason}");
        }
        other => panic!("expected a compile error naming the probe, got {other:?}"),
    }
    assert!(!feedback.holds(&unlowerable));
    // Text the driver's JIT refuses is a refusal, not a device failure.
    match compiler.function_registers("this is not PTX", "a_kernel") {
        Err(ProbeError::Refused(reason)) => println!("refused: {reason}"),
        other => panic!("expected a JIT refusal, got {other:?}"),
    }
    assert!(
        feedback.holds(&clean),
        "the clean probe still holds after a refusal"
    );
    std::thread::scope(|scope| {
        scope
            .spawn(|| feedback.oracle().compile(&spilling))
            .join()
            .expect("the thread does not panic")
            .expect("a thread with no current context gets a verdict")
    });
}
