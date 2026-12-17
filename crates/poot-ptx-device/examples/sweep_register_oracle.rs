//! Sweeps every candidate contraction tiling for the POOT-1509/POOT-1537 register-oracle corpus
//! under Wave-4 `sm_120` capabilities and prints TSV rows (`shape_id\trows\tprecision\tblock\tschedule\tregs\tspills`)
//! to stdout for `crates/poot-ptx-device/tests/data/{ptxas_sweep_sm120,jit_verdicts_sm89,jit_verdicts_sm86}.tsv`.
//!
//! Usage:
//! - `sweep_register_oracle [--ptxas]`: run on a CUDA host (`--ptxas` also invokes `ptxas -arch=sm_<maj><min> -v`)
//! - `sweep_register_oracle --enumerate-only`: CPU-only enumeration and IR lowering check

use std::collections::{BTreeMap, HashSet};
use std::process::{Command, ExitCode};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use poot_executor::{Device, Engine, Executor};
use poot_graph_ir::{
    Builder, FragmentDtype, IndexRange, MatmulPrecision, OperandPrecision, Slot, TensorType,
};
use poot_graph_plan::{
    CompileLimits, CompileOptions, IndexedRows, RegisterProbe, RegisterVerdict, Target, compile,
};
use poot_kernelgen::{RegisterTiling, StagedWeight, TiledRows, TiledShape, WeightLayout};
use poot_ptx_device::PtxDevice;
use poot_quant::WeightFormat;
use poot_target::{Backend, DeviceCaps, Queried, RegisterFile};
use poot_tensor::DType;
use poot_test_util::device_caps::ptx_sm120;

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
    use WeightFormat::{Iq2_Xs, Iq4_Nl, Q4_K, Q6_K, Q8_0};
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

fn caps(lifted: bool) -> DeviceCaps {
    let mut base = ptx_sm120();
    if lifted {
        base.register_file = Queried::Known(RegisterFile {
            per_lane: 4096,
            per_workgroup: 4096 * 1024,
        });
    }
    base
}

fn graph(shape: &Shape, rows: usize) -> poot_graph_ir::Graph {
    use poot_graph_ir::test_support::packed_graphs::{
        PackedExpertStack, TEST_STACK, packed_indexed_linear, packed_linear,
    };
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![rows, shape.k]))
        .expect("activation slot");
    let out = match shape.kind {
        Kind::Grouped(format, experts) => {
            let ids = b
                .slot_named_ranged(
                    Slot::Activation,
                    "ids",
                    TensorType::new(vec![rows], DType::I32),
                    IndexRange::below(experts).expect("expert index range"),
                )
                .expect("ids slot");
            let table = PackedExpertStack {
                stack: TEST_STACK,
                descriptor: poot_quant::PackedWeight::try_new(format, [shape.n, shape.k])
                    .expect("packed descriptor"),
                experts,
            };
            packed_indexed_linear(&b, x, ids, &table).expect("packed indexed linear")
        }
        Kind::PackedDense(format) => packed_linear(
            &b,
            x,
            "layer",
            poot_quant::PackedWeight::try_new(format, [shape.n, shape.k])
                .expect("packed descriptor"),
            None,
            None,
        )
        .expect("packed linear"),
        Kind::Dense(dtype) => {
            let w = b
                .constant("w", TensorType::new(vec![shape.n, shape.k], dtype))
                .expect("dense constant");
            let wt = b.transpose(w, vec![1, 0]).expect("transpose");
            b.matmul(x, wt).expect("matmul")
        }
    };
    b.finish(out).expect("finish graph")
}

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

struct EnumeratedRow {
    shape_id: &'static str,
    rows: usize,
    precision: &'static str,
    block: usize,
    schedule: String,
    key: String,
    digest: [u8; 32],
}

fn enumerate_corpus() -> (Vec<EnumeratedRow>, BTreeMap<[u8; 32], RegisterProbe>) {
    let mut seen_keys = HashSet::new();
    let mut rows_out = Vec::new();
    let mut bodies = BTreeMap::new();
    for shape in shapes() {
        for &rows in shape.rows {
            for narrow in [false, true] {
                let precision = if narrow { "narrow" } else { "exact" };
                for lifted in [false, true] {
                    let c = caps(lifted);
                    for tiling in RegisterTiling::candidates(tiled_shape(&shape, rows, narrow), &c)
                    {
                        let block = tiling.output_tile().0;
                        let schedule = format!("{:?}", tiling.schedule());
                        let key =
                            format!("{} {} {} {} {}", shape.id, rows, precision, block, schedule);
                        if !seen_keys.insert(key.clone()) {
                            continue;
                        }
                        let Some(body) = contraction_body(&shape, rows, narrow, tiling, c) else {
                            continue;
                        };
                        let probe = RegisterProbe { body };
                        let digest = *probe.digest().as_bytes();
                        bodies.entry(digest).or_insert(probe);
                        rows_out.push(EnumeratedRow {
                            shape_id: shape.id,
                            rows,
                            precision,
                            block,
                            schedule,
                            key,
                            digest,
                        });
                    }
                }
            }
        }
    }
    rows_out.sort_by(|a, b| a.key.cmp(&b.key));
    (rows_out, bodies)
}

#[derive(Clone, Copy)]
struct PtxasVerdict {
    registers: u32,
    spill_bytes: u32,
}

fn run_ptxas(arch: &str, ptx_path: &std::path::Path) -> Result<PtxasVerdict, String> {
    let out = Command::new("ptxas")
        .arg(format!("-arch={arch}"))
        .arg("-v")
        .arg("-o")
        .arg("/dev/null")
        .arg(ptx_path)
        .output()
        .map_err(|e| format!("spawn ptxas: {e}"))?;
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if !out.status.success() {
        return Err(format!("ptxas exited {:?}: {combined}", out.status.code()));
    }
    let regs = parse_ptxas_u32(&combined, "Used ", " registers")
        .ok_or_else(|| format!("ptxas reported no register count:\n{combined}"))?;
    let spill_bytes = parse_ptxas_u32(&combined, " ", " bytes spill stores").unwrap_or(0);
    Ok(PtxasVerdict {
        registers: regs,
        spill_bytes,
    })
}

fn parse_ptxas_u32(text: &str, prefix: &str, suffix: &str) -> Option<u32> {
    for line in text.lines() {
        if let Some(idx) = line.find(suffix) {
            let before = &line[..idx];
            if let Some(start) = before.rfind(prefix) {
                let digits = before[start + prefix.len()..].trim();
                if let Ok(val) = digits.parse::<u32>() {
                    return Some(val);
                }
            }
        }
    }
    None
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut with_ptxas = false;
    let mut enumerate_only = false;
    for arg in args {
        match arg.as_str() {
            "--ptxas" => with_ptxas = true,
            "--enumerate-only" => enumerate_only = true,
            other => {
                return Err(format!(
                    "unknown argument {other:?}; expected [--ptxas] [--enumerate-only]"
                ));
            }
        }
    }

    let (rows, bodies_map) = enumerate_corpus();
    let distinct: Vec<([u8; 32], RegisterProbe)> = bodies_map.into_iter().collect();
    eprintln!(
        "enumerated {} tilings across {} distinct bodies under sm_120 Wave-4 caps",
        rows.len(),
        distinct.len()
    );
    if enumerate_only {
        for r in rows.iter().filter(|r| {
            r.shape_id == "D1"
                && (r.rows == 512 || r.rows == 2048)
                && r.precision == "narrow"
                && r.block == 64
        }) {
            eprintln!("sample D1 row: {}", r.key);
        }
        return Ok(());
    }

    let device = PtxDevice::new().map_err(|e| format!("open PtxDevice: {e}"))?;
    let live_caps = device.context().device_caps();
    let probe_handle = device
        .context()
        .compiler_probe()
        .map_err(|e| format!("compiler_probe: {e}"))?;
    let driver_release = probe_handle.driver_release();
    let cc = probe_handle.compute_capability();
    let arch = format!("sm_{}{}", cc.0, cc.1);
    let identity = device.identity();
    eprintln!(
        "device={:?} cc=sm_{}{} driver_release={} live_caps={{lds_bytes: {}, lds_per_cu: {:?}, async_global_to_lds: {}, compute_units: {:?}}}",
        identity,
        cc.0,
        cc.1,
        driver_release,
        live_caps.lds_bytes,
        live_caps.lds_bytes_per_compute_unit,
        live_caps.async_global_to_lds,
        live_caps.compute_units
    );

    let engine = Engine::new(device);
    let feedback = engine
        .compile_options(CompileLimits::STANDARD)
        .register_feedback
        .expect("PTX engine provides register_feedback");

    let ptx_dir = with_ptxas.then(|| {
        let dir = std::env::temp_dir().join(format!("poot-sweep-ptxas-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create ptxas temp dir");
        dir
    });

    type VerdictMap = BTreeMap<[u8; 32], (RegisterVerdict, Option<PtxasVerdict>)>;
    let next = AtomicUsize::new(0);
    let verdicts: Mutex<VerdictMap> = Mutex::new(BTreeMap::new());
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let distinct_ref = &distinct;
    let next_ref = &next;
    let feedback_ref = &feedback;
    let ptx_dir_ref = ptx_dir.as_deref();
    let arch_ref = arch.as_str();
    let verdicts_ref = &verdicts;
    let errors_ref = &errors;

    std::thread::scope(|scope| {
        for tid in 0..8 {
            scope.spawn(move || {
                while let Some((digest, probe)) =
                    distinct_ref.get(next_ref.fetch_add(1, Ordering::Relaxed))
                {
                    let jit = match feedback_ref.oracle().compile(probe) {
                        Ok(v) => v,
                        Err(e) => {
                            errors_ref
                                .lock()
                                .unwrap()
                                .push(format!("oracle compile {} failed: {e}", probe.body.name));
                            return;
                        }
                    };
                    let ptxas_v = if let Some(dir) = ptx_dir_ref {
                        let ptx_path = dir.join(format!("worker_{tid}_{}.ptx", probe.body.name));
                        if let Err(e) =
                            poot_codegen::compile_kernel(&probe.body, Backend::Nvptx, &ptx_path)
                        {
                            errors_ref
                                .lock()
                                .unwrap()
                                .push(format!("compile_kernel {} failed: {e}", probe.body.name));
                            return;
                        }
                        let pv = match run_ptxas(arch_ref, &ptx_path) {
                            Ok(v) => v,
                            Err(e) => {
                                errors_ref
                                    .lock()
                                    .unwrap()
                                    .push(format!("ptxas {} failed: {e}", probe.body.name));
                                return;
                            }
                        };
                        let _ = std::fs::remove_file(&ptx_path);
                        Some(pv)
                    } else {
                        None
                    };
                    verdicts_ref.lock().unwrap().insert(*digest, (jit, ptxas_v));
                }
            });
        }
    });

    if let Some(dir) = ptx_dir.as_ref() {
        let _ = std::fs::remove_dir_all(dir);
    }

    let errors = errors.into_inner().unwrap();
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }

    let verdicts = verdicts.into_inner().unwrap();
    let mut spill_disagreements = 0usize;
    let mut reg_disagreements = 0usize;
    for r in &rows {
        let (jit, ptxas_v) = verdicts[&r.digest];
        let (regs, spills) = match ptxas_v {
            Some(pv) => {
                let ptxas_spills = pv.spill_bytes > 0;
                if ptxas_spills != jit.spills() {
                    spill_disagreements += 1;
                    eprintln!(
                        "SPILL DISAGREE {}: ptxas=(regs={}, spill_bytes={}) vs jit=(regs={}, local_bytes={})",
                        r.key, pv.registers, pv.spill_bytes, jit.registers, jit.local_bytes
                    );
                }
                if pv.registers.abs_diff(jit.registers) > 2 {
                    reg_disagreements += 1;
                    eprintln!(
                        "REG DIFF > 2 {}: ptxas={} vs jit={}",
                        r.key, pv.registers, jit.registers
                    );
                }
                if r.shape_id == "D1"
                    && (r.rows == 512 || r.rows == 2048)
                    && r.precision == "narrow"
                    && r.block == 64
                {
                    eprintln!(
                        "D1_SC002 {}: ptxas_regs={} ptxas_spill={} jit_regs={} jit_local={}",
                        r.key, pv.registers, pv.spill_bytes, jit.registers, jit.local_bytes
                    );
                }
                (pv.registers, u8::from(jit.spills()))
            }
            None => (jit.registers, u8::from(jit.spills())),
        };
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.shape_id, r.rows, r.precision, r.block, r.schedule, regs, spills
        );
    }
    eprintln!(
        "completed {} rows ({} distinct bodies): spill_disagreements={} reg_diffs_over_2={}",
        rows.len(),
        distinct.len(),
        spill_disagreements,
        reg_disagreements
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("sweep_register_oracle: {error}");
            ExitCode::FAILURE
        }
    }
}
