//! PTX execution check: load poot-emitted `.ptx` files (generated locally by poot-codegen via `llc`) and
//! run them on an NVIDIA GPU, verifying the results against the obvious CPU computation. This is the
//! NVPTX-path executor-equivalence check (oracle stage 2), run on a rented GPU since the dev box has no
//! NVIDIA card.
//!
//! It dispatches through `poot_ptx_runtime::PtxContext`, so it doubles as the runtime's integration test:
//! upload, dispatch (the `(ptr, i64 len)` ABI) and download.
//!
//! Usage: `ptx-check <DIR>` where DIR holds `add.ptx`, `square.ptx`, `matmul.ptx`, ...

#![expect(
    unsafe_code,
    reason = "CompiledKernel has one sanctioned unsafe constructor"
)]

use std::cell::{Cell, RefCell};

use poot_codegen::{
    ArgSchema, CompiledKernel, KernelCode, NVPTX_COMPILE_ONLY_FIXTURES as COMPILE_ONLY,
};
use poot_ptx_runtime::{PtxBuffer, PtxContext, PtxError};
use poot_runtime_common::{BufferRole, DeviceBackend};
use poot_target::ArgAccess;
use poot_target::{Backend, BufferStorage, ElementKind, TargetId};

/// Wrap a poot-codegen-emitted `.ptx` file's text as a dispatchable [`CompiledKernel`] (card 608's
/// sanctioned "imported kernel" escape hatch: this binary loads compiled `.ptx` text straight off disk,
/// not through `poot_codegen::kernel_handle`, so it builds the handle itself). `elements` is one entry
/// per data buffer in binding order, inputs first, the single output (`ArgAccess::Write`) last.
fn ptx_kernel(ptx: &str, entry: &str, elements: &[ElementKind]) -> CompiledKernel {
    let args: Vec<ArgSchema> = elements
        .iter()
        .enumerate()
        .map(|(i, &element)| {
            let access = if i + 1 == elements.len() {
                ArgAccess::Write
            } else {
                ArgAccess::Read
            };
            ArgSchema::new(element, access)
        })
        .collect();
    // SAFETY: `ptx` is poot-codegen's `CodegenTarget::Nvptx` output for `entry` (this binary's usage doc), whose
    // parameters are the caller-declared `elements` in binding order.
    unsafe {
        CompiledKernel::new(
            TargetId::Gpu(Backend::Nvptx),
            entry,
            KernelCode::Ptx(ptx.into()),
            args,
            false,
        )
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| ".".to_string());

    // Capture `c = a + b`, replay it, then update `b` in place and replay again: a captured graph must
    // replay with one host call and re-read updated buffer contents at the recorded (stable) address.
    if args.iter().any(|a| a == "--graph-probe") {
        std::process::exit(graph_probe(&dir));
    }

    let ctx = PtxContext::new().expect("init PtxContext (libcuda present?)");
    let probe = Probe {
        ctx: &ctx,
        dir: &dir,
    };
    let fixtures = Fixtures::new(&dir);
    let mut failures = 0;

    // Base fixtures (add/square/matmul/tanh/erf/reduce/bcast/gather/dus): each is individually
    // staged-gated (`Fixtures`) so a partial PTX dir is reported as not staged instead of panicking; a staged but
    // wrong fixture still runs and can still fail the check.
    // add: c = a + b
    if fixtures.staged("add") {
        {
            let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
            let b: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0, 50.0];
            let n = a.len();
            let launch = ProbeLaunch {
                block: [64, 1, 1],
                threads: [n as u32, 1, 1],
            };
            let c = run(&probe, "add", &[&a, &b], n, launch);
            let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
            report("add", &c, &want, &mut failures);
        }
    }
    // square: y = x * x
    if fixtures.staged("square") {
        {
            let x: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
            let n = x.len();
            let launch = ProbeLaunch {
                block: [64, 1, 1],
                threads: [n as u32, 1, 1],
            };
            let y = run(&probe, "square", &[&x], n, launch);
            let want: Vec<f32> = x.iter().map(|v| v * v).collect();
            report("square", &y, &want, &mut failures);
        }
    }
    // matmul: C[2,3] = A[2,4] @ B[4,3] (2D grid: x = N cols, y = M rows; 16x16 block).
    if fixtures.staged("matmul") {
        {
            let (m, n, k) = (2usize, 3, 4);
            let a: Vec<f32> = (0..m * k).map(|i| i as f32).collect();
            let b: Vec<f32> = (0..k * n).map(|i| (i as f32) * 0.5).collect();
            let launch = ProbeLaunch {
                block: [16, 16, 1],
                threads: [n as u32, m as u32, 1],
            };
            let c = run(&probe, "matmul", &[&a, &b], m * n, launch);
            let mut want = vec![0.0f32; m * n];
            for r in 0..m {
                for col in 0..n {
                    let mut acc = 0.0;
                    for kk in 0..k {
                        acc += a[r * k + kk] * b[kk * n + col];
                    }
                    want[r * n + col] = acc;
                }
            }
            report("matmul", &c, &want, &mut failures);
        }
    }

    // generated kernels (from kernelgen): exercise the NVPTX emitter paths.
    if fixtures.staged("tanh") {
        let x: Vec<f32> = vec![0.0, 1.0, -1.0, 2.0];
        let t = run(&probe, "tanh", &[&x], 4, ProbeLaunch::row(4));
        report_close(
            "tanh",
            &t,
            &x.iter().map(|v| v.tanh()).collect::<Vec<_>>(),
            2e-3,
            &mut failures,
        );
    }
    if fixtures.staged("erf") {
        // erf(0.5) = 0.5204999 and erf(1.5) = 0.9661051 (f32 literals; std has no erf).
        let x: Vec<f32> = vec![0.0, 0.5, -0.5, 1.5];
        let e = run(&probe, "erf", &[&x], 4, ProbeLaunch::row(4));
        report_close(
            "erf",
            &e,
            &[0.0, 0.5204999, -0.5204999, 0.9661051],
            2e-3,
            &mut failures,
        );
    }
    if fixtures.staged("reduce") {
        // reduce_last sum over cols=4, 2 rows.
        let xr: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let r = run(&probe, "reduce", &[&xr], 2, ProbeLaunch::row(2));
        report("reduce", &r, &[10.0, 100.0], &mut failures);
    }
    // broadcast [3] -> [2,3]
    if fixtures.staged("bcast") {
        let bias: Vec<f32> = vec![10.0, 20.0, 30.0];
        let b = run(&probe, "bcast", &[&bias], 6, ProbeLaunch::row(6));
        report(
            "bcast",
            &b,
            &[10.0, 20.0, 30.0, 10.0, 20.0, 30.0],
            &mut failures,
        );
    }
    // gather_axis0: the staged kernel gathers two rows of a four-row [4,2] table through an I32 index
    // (`support/gather.rs::gather_axis0_dt`); the kernel's argument schema is (F32 table, I32 index, F32 out).
    if fixtures.staged("gather") {
        let data: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let index: Vec<i32> = vec![3, 1];
        let g = run_inputs(
            &probe,
            "gather",
            &[Input::F32(&data), Input::I32(&index)],
            4,
            ProbeLaunch::row(4),
        );
        report("gather", &g, &[6.0, 7.0, 2.0, 3.0], &mut failures);
    }
    // DynamicUpdateSlice (KV slot write): operand[2,4,3]=0..24, write update[2,1,3] at slot idx=2
    // on axis 1; slot 2 (flat 6..9 and 18..21) is overwritten, the rest preserved.
    if fixtures.staged("dus") {
        let operand: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let update: Vec<f32> = vec![100.0, 200.0, 300.0, 400.0, 500.0, 600.0];
        let dus = run(
            &probe,
            "dus",
            &[&operand, &update],
            24,
            ProbeLaunch::row(24),
        );
        let mut want_dus: Vec<f32> = (0..24).map(|i| i as f32).collect();
        want_dus[6..9].copy_from_slice(&[100.0, 200.0, 300.0]);
        want_dus[18..21].copy_from_slice(&[400.0, 500.0, 600.0]);
        report("dus", &dus, &want_dus, &mut failures);
    }

    // Attention decode: the generated clustered key-walk kernel, one 32-lane workgroup per KV head (the n_rep
    // query heads of a group share its walk). Dims match the staged kernel (Hq=4, n_rep=2, 6 keys, D=8); compared
    // to the textbook two-pass attention.
    if fixtures.staged("attention_decode") {
        let (hq, n_rep, cap, d, lanes) = (4usize, 2usize, 6usize, 8usize, 32usize);
        let hkv = hq / n_rep;
        let scale = 0.35355338f32;
        let q = det_fill(hq * d, 1);
        let k = det_fill(hkv * cap * d, 2);
        let v = det_fill(hkv * cap * d, 3);
        let mask: Vec<f32> = (0..cap)
            .map(|t| if t <= 3 { 0.0 } else { -1.0e9 })
            .collect();
        let launch = ProbeLaunch {
            block: [lanes as u32, 1, 1],
            threads: [((hq / n_rep) * lanes) as u32, 1, 1],
        };
        let got = run(
            &probe,
            "attention_decode",
            &[&q, &k, &v, &mask],
            hq * d,
            launch,
        );
        let want = attention_decode_ref(
            DecodeOperands {
                q: &q,
                k: &k,
                v: &v,
                mask: &mask,
            },
            DecodeDims { hq, n_rep, cap, d },
            scale,
        );
        report_close("attention_decode", &got, &want, 1e-4, &mut failures);
    }

    match fixtures.verdict(
        failures,
        DeviceBackend::Ptx.required(|name| std::env::var(name).ok()),
    ) {
        Ok(summary) => println!("{summary}"),
        Err(reason) => {
            eprintln!("{reason}");
            std::process::exit(1);
        }
    }
}

/// One kernel input: the host data and, through its variant, the element kind the kernel's schema declares.
enum Input<'a> {
    F32(&'a [f32]),
    I32(&'a [i32]),
}

/// Where the probes run: the context and the directory the staged kernels are in.
struct Probe<'a> {
    ctx: &'a PtxContext,
    dir: &'a str,
}

/// One probe's launch shape.
#[derive(Clone, Copy)]
struct ProbeLaunch {
    block: [u32; 3],
    threads: [u32; 3],
}

impl ProbeLaunch {
    /// `threads` threads in one dimension, in blocks of 64.
    fn row(threads: u32) -> Self {
        Self {
            block: [64, 1, 1],
            threads: [threads, 1, 1],
        }
    }
}

/// [`run_inputs`] over all-F32 inputs.
fn run(
    probe: &Probe<'_>,
    name: &str,
    inputs: &[&[f32]],
    out_len: usize,
    launch: ProbeLaunch,
) -> Vec<f32> {
    let inputs: Vec<Input> = inputs.iter().map(|d| Input::F32(d)).collect();
    run_inputs(probe, name, &inputs, out_len, launch)
}

/// Upload host i32 as a weight buffer through the runtime's production storage-typed allocate-and-write path
/// (the one the executor binds with), not a test-support helper.
fn upload_i32(ctx: &PtxContext, data: &[i32]) -> Result<PtxBuffer, PtxError> {
    let buffer = ctx.alloc_storage(BufferRole::Weight, BufferStorage::i32(), data.len())?;
    ctx.write_with(&buffer, 0, data.len() * 4, &mut |range, out| {
        let (slots, _) = out.as_chunks_mut::<4>();
        for (slot, value) in slots.iter_mut().zip(&data[range.start / 4..range.end / 4]) {
            *slot = value.to_le_bytes();
        }
    })?;
    Ok(buffer)
}

/// Load `<dir>/<name>.ptx`, dispatch its entry `name` through the PtxContext with read-only `inputs` (uploaded as
/// their own element kind) and one writable F32 output of `out_len` (allocated), and return the output.
fn run_inputs(
    probe: &Probe<'_>,
    name: &str,
    inputs: &[Input],
    out_len: usize,
    launch: ProbeLaunch,
) -> Vec<f32> {
    let Probe { ctx, dir } = *probe;
    let ProbeLaunch { block, threads } = launch;
    let path = format!("{dir}/{name}.ptx");
    let ptx = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let in_bufs: Vec<_> = inputs
        .iter()
        .map(|input| match input {
            Input::F32(d) => ctx.upload_f32(d),
            Input::I32(d) => upload_i32(ctx, d),
        })
        .collect::<Result<_, _>>()
        .expect("upload");
    let in_refs: Vec<_> = in_bufs.iter().collect();
    let in_lens: Vec<usize> = in_bufs.iter().map(|b| b.elem_count()).collect();
    let out = ctx.alloc_f32(out_len).expect("alloc out");
    let elements: Vec<ElementKind> = inputs
        .iter()
        .map(|input| match input {
            Input::F32(_) => ElementKind::F32,
            Input::I32(_) => ElementKind::I32,
        })
        .chain(std::iter::once(ElementKind::F32))
        .collect();
    let kernel = ptx_kernel(&ptx, name, &elements);
    ctx.dispatch_dev(
        &kernel,
        block,
        threads,
        &in_refs
            .iter()
            .zip(&in_lens)
            .map(|(buffer, &len)| poot_ptx_runtime::PtxBinding::at_base(buffer, len))
            .collect::<Vec<_>>(),
        poot_ptx_runtime::PtxBinding::at_base(&out, out.elem_count()),
    )
    .expect("dispatch");
    ctx.download_f32(&out).expect("download")
}

/// Deterministic pseudo-random fill in [-1, 1) (xorshift64), matching `poot-kernelgen`'s `tests/flash_interp.rs::fill`.
fn det_fill(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32) / ((1u64 << 23) as f32) - 1.0
        })
        .collect()
}

/// The host operands of the decode-attention reference.
struct DecodeOperands<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    mask: &'a [f32],
}

/// Its dimensions: query heads, query heads per key/value head, cached keys and head width.
struct DecodeDims {
    hq: usize,
    n_rep: usize,
    cap: usize,
    d: usize,
}

/// The textbook two-pass decode attention: `softmax(scale * q.k + mask) @ v` per head, GQA `kv = h / n_rep`.
fn attention_decode_ref(operands: DecodeOperands<'_>, dims: DecodeDims, scale: f32) -> Vec<f32> {
    let DecodeOperands { q, k, v, mask } = operands;
    let DecodeDims { hq, n_rep, cap, d } = dims;
    let mut out = vec![0.0f32; hq * d];
    for h in 0..hq {
        let kv = h / n_rep;
        let scores: Vec<f32> = (0..cap)
            .map(|t| {
                let dot: f32 = (0..d)
                    .map(|c| q[h * d + c] * k[kv * cap * d + t * d + c])
                    .sum();
                dot * scale + mask[t]
            })
            .collect();
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
        let denominator: f32 = weights.iter().sum();
        for c in 0..d {
            let acc: f32 = (0..cap)
                .map(|t| weights[t] * v[kv * cap * d + t * d + c])
                .sum();
            out[h * d + c] = acc / denominator;
        }
    }
    out
}

fn report_close(name: &str, got: &[f32], want: &[f32], tol: f32, failures: &mut u32) {
    let ok = got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| (g - w).abs() <= tol * w.abs().max(1.0));
    if ok {
        println!("  {name}: PASS  {got:?}");
    } else {
        *failures += 1;
        eprintln!("  {name}: FAIL  got {got:?} want {want:?}");
    }
}

fn report(name: &str, got: &[f32], want: &[f32], failures: &mut u32) {
    if got == want {
        println!("  {name}: PASS  {got:?}");
    } else {
        *failures += 1;
        eprintln!("  {name}: FAIL  got {got:?} want {want:?}");
    }
}

/// Capture/replay probe. Returns a process exit code (0 = pass). Uses a non-profiled context so the
/// captured dispatch does not sync the stream mid-capture.
fn graph_probe(dir: &str) -> i32 {
    let ctx = PtxContext::new().expect("init PtxContext (libcuda present?)");
    let path = format!("{dir}/add.ptx");
    let ptx = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));

    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0];
    let b = [10.0f32, 20.0, 30.0, 40.0, 50.0];
    let da = ctx.upload_f32(&a).expect("upload a");
    let db = ctx.upload_f32(&b).expect("upload b");
    let dc = ctx.alloc_f32(a.len()).expect("alloc c");

    let kernel = ptx_kernel(
        &ptx,
        "add",
        &[ElementKind::F32, ElementKind::F32, ElementKind::F32],
    );

    // warm up outside capture: the first dispatch loads + JITs the module (cuModuleLoadData), which must
    // not happen mid-capture.
    ctx.dispatch_dev(
        &kernel,
        [64, 1, 1],
        [a.len() as u32, 1, 1],
        &[
            poot_ptx_runtime::PtxBinding::at_base(&da, da.elem_count()),
            poot_ptx_runtime::PtxBinding::at_base(&db, db.elem_count()),
        ],
        poot_ptx_runtime::PtxBinding::at_base(&dc, dc.elem_count()),
    )
    .expect("warmup dispatch");
    ctx.synchronize().expect("warmup sync");

    // capture one dispatch (c = a + b) into a replayable graph.
    ctx.begin_capture().expect("begin_capture");
    ctx.dispatch_dev(
        &kernel,
        [64, 1, 1],
        [a.len() as u32, 1, 1],
        &[
            poot_ptx_runtime::PtxBinding::at_base(&da, da.elem_count()),
            poot_ptx_runtime::PtxBinding::at_base(&db, db.elem_count()),
        ],
        poot_ptx_runtime::PtxBinding::at_base(&dc, dc.elem_count()),
    )
    .expect("dispatch during capture");
    let exec = ctx.end_capture().expect("end_capture");

    let mut failures = 0u32;
    // replay #1: should compute a + b.
    exec.launch().expect("launch 1");
    ctx.synchronize().expect("sync 1");
    let c1 = ctx.download_f32(&dc).expect("download 1");
    report(
        "graph replay (a+b)",
        &c1,
        &[11.0, 22.0, 33.0, 44.0, 55.0],
        &mut failures,
    );

    // update b in place at its stable address, then replay the same graph: must re-read new b.
    let b2 = [100.0f32, 200.0, 300.0, 400.0, 500.0];
    ctx.update_f32(&db, &b2).expect("update b");
    exec.launch().expect("launch 2");
    ctx.synchronize().expect("sync 2");
    let c2 = ctx.download_f32(&dc).expect("download 2");
    report(
        "graph replay after in-place update (a+b2)",
        &c2,
        &[101.0, 202.0, 303.0, 404.0, 505.0],
        &mut failures,
    );

    if failures == 0 {
        println!("PTX GRAPH PROBE PASSED (capture + replay + stable-buffer in-place update)");
        0
    } else {
        eprintln!("{failures} PTX GRAPH PROBE CHECK(S) FAILED");
        1
    }
}

/// The `.ptx` fixtures one run looks for in its directory: which were staged, which were not.
///
/// A check that ran nothing is not a pass: [`Fixtures::verdict`] fails a run that found no staged fixture, and
/// fails one that lacks any fixture when the PTX backend is required (`POOT_REQUIRE_PTX=1`, set by `just
/// test-device-ptx`). Without the requirement a partial directory checks what is present and reports the rest as
/// skipped, as a developer staging one kernel wants.
struct Fixtures<'a> {
    dir: &'a str,
    staged: Cell<u32>,
    missing: RefCell<Vec<String>>,
    /// Every label [`Self::staged`] was asked about: the fixtures this binary has a case for.
    looked_for: RefCell<Vec<String>>,
}

impl<'a> Fixtures<'a> {
    fn new(dir: &'a str) -> Self {
        Self {
            dir,
            staged: Cell::new(0),
            missing: RefCell::new(Vec::new()),
            looked_for: RefCell::new(Vec::new()),
        }
    }

    /// The labels of the `.ptx` files in the directory, sorted. An unreadable directory has none.
    fn on_disk(&self) -> Vec<String> {
        let mut labels: Vec<String> = std::fs::read_dir(self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                (path.extension()? == "ptx")
                    .then(|| path.file_stem()?.to_str().map(str::to_string))
                    .flatten()
            })
            .collect();
        labels.sort();
        labels
    }

    /// True when `{dir}/{label}.ptx` is staged. A missing one is reported as not staged (never with a skip marker: the required-case gate reads a skip report in
    /// any test's captured output as a skipped row, and the host tests below call this) and is remembered for
    /// [`Self::verdict`]. A staged fixture runs and can still fail the check.
    fn staged(&self, label: &str) -> bool {
        self.looked_for.borrow_mut().push(label.to_string());
        if std::path::Path::new(&format!("{}/{label}.ptx", self.dir)).exists() {
            self.staged.set(self.staged.get() + 1);
            true
        } else {
            println!("  {label}: not staged");
            self.missing.borrow_mut().push(label.to_string());
            false
        }
    }

    /// The run's outcome once every fixture was looked for: `Ok` with the summary line, or `Err` with the reason it
    /// is not a pass.
    fn verdict(&self, failures: u32, required: bool) -> Result<String, NotAPass> {
        let staged = self.staged.get();
        let missing = self.missing.borrow();
        let dir = || self.dir.to_string();
        if failures > 0 {
            return Err(NotAPass::Failed { failures });
        }
        if staged == 0 {
            return Err(NotAPass::NothingStaged {
                dir: dir(),
                looked_for: missing.len(),
            });
        }
        let on_disk = self.on_disk();
        let looked_for = self.looked_for.borrow();
        let unchecked: Vec<String> = on_disk
            .iter()
            .filter(|label| {
                !looked_for.iter().any(|l| l == *label) && !COMPILE_ONLY.contains(&label.as_str())
            })
            .cloned()
            .collect();
        if !unchecked.is_empty() {
            return Err(NotAPass::Unchecked {
                dir: dir(),
                labels: unchecked,
            });
        }
        if required && !missing.is_empty() {
            return Err(NotAPass::RequiredMissing {
                dir: dir(),
                labels: missing.clone(),
            });
        }
        let stale: Vec<String> = COMPILE_ONLY
            .iter()
            .copied()
            .filter(|label| !on_disk.iter().any(|l| l == label))
            .map(str::to_string)
            .collect();
        if required && !stale.is_empty() {
            return Err(NotAPass::StaleCompileOnly {
                dir: dir(),
                labels: stale,
            });
        }
        Ok(format!(
            "ALL PTX CHECKS PASSED ({staged} fixtures run, {} skipped)",
            missing.len()
        ))
    }
}

/// Why a run that looked for every fixture is not a pass.
#[derive(Debug, thiserror::Error)]
enum NotAPass {
    #[error("{failures} PTX CHECK(S) FAILED")]
    Failed { failures: u32 },
    #[error("no fixture staged in {dir}: nothing was checked ({looked_for} looked for)")]
    NothingStaged { dir: String, looked_for: usize },
    #[error(
        "staged in {dir} but neither checked nor listed in COMPILE_ONLY: {}",
        .labels.join(", ")
    )]
    Unchecked { dir: String, labels: Vec<String> },
    #[error(
        "POOT_REQUIRE_PTX=1 and {} fixture(s) not staged in {dir}: {}",
        .labels.len(),
        .labels.join(", ")
    )]
    RequiredMissing { dir: String, labels: Vec<String> },
    #[error(
        "POOT_REQUIRE_PTX=1 and COMPILE_ONLY lists fixture(s) nothing staged in {dir}: {}",
        .labels.join(", ")
    )]
    StaleCompileOnly { dir: String, labels: Vec<String> },
}

#[cfg(test)]
mod tests {
    use super::{Fixtures, NotAPass};

    fn stage(name: &str, files: &[&str]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("ptx-check-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for file in files {
            std::fs::write(dir.join(format!("{file}.ptx")), "// fake ptx for gate test").unwrap();
        }
        dir
    }

    #[test]
    fn missing_fixture_is_skipped_not_run() {
        let dir = stage("missing", &[]);
        let fixtures = Fixtures::new(dir.to_str().unwrap());
        assert!(!fixtures.staged("add"));
        assert!(!fixtures.staged("matmul"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn staged_fixture_is_run_not_skipped() {
        let dir = stage("present", &["add"]);
        let fixtures = Fixtures::new(dir.to_str().unwrap());
        assert!(fixtures.staged("add"));
        assert!(!fixtures.staged("square"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A directory with no fixture is a failed check, required or not (SC-003 of card 1218).
    #[test]
    fn a_directory_with_no_fixture_is_not_a_pass() {
        let dir = stage("empty", &[]);
        let fixtures = Fixtures::new(dir.to_str().unwrap());
        assert!(!fixtures.staged("add"));
        for required in [false, true] {
            let error = fixtures.verdict(0, required).unwrap_err();
            assert!(matches!(error, NotAPass::NothingStaged { .. }), "{error}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A partial directory passes unless the backend is required, in which case the missing fixtures fail it.
    #[test]
    fn a_partial_directory_fails_only_when_ptx_is_required() {
        let dir = stage("partial", &["add"]);
        let fixtures = Fixtures::new(dir.to_str().unwrap());
        assert!(fixtures.staged("add"));
        assert!(!fixtures.staged("square"));
        assert!(
            fixtures
                .verdict(0, false)
                .unwrap()
                .contains("1 fixtures run, 1 skipped")
        );
        let error = fixtures.verdict(0, true).unwrap_err();
        assert!(
            matches!(&error, NotAPass::RequiredMissing { labels, .. } if labels.contains(&"square".to_string())),
            "{error}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A kernel staged by the emit tests that this binary neither checks nor lists as compile-only is a failed run,
    /// required or not: the directory is the source of truth for what exists.
    #[test]
    fn a_staged_fixture_nobody_checks_fails_the_run() {
        let dir = stage("unchecked", &["add", "a_new_kernel"]);
        let fixtures = Fixtures::new(dir.to_str().unwrap());
        assert!(fixtures.staged("add"));
        for required in [false, true] {
            let error = fixtures.verdict(0, required).unwrap_err();
            assert!(
                matches!(&error, NotAPass::Unchecked { labels, .. } if *labels == ["a_new_kernel"]),
                "{error}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A compile-only fixture is no unchecked one; a required run whose directory lacks one is stale.
    #[test]
    fn compile_only_fixtures_are_allowed_and_must_exist_when_required() {
        let mut files = vec!["add"];
        files.extend(super::COMPILE_ONLY);
        let dir = stage("compile-only", &files);
        let fixtures = Fixtures::new(dir.to_str().unwrap());
        assert!(fixtures.staged("add"));
        assert!(fixtures.verdict(0, false).is_ok());
        let _ = std::fs::remove_dir_all(&dir);

        let dir = stage("compile-only-stale", &["add"]);
        let fixtures = Fixtures::new(dir.to_str().unwrap());
        assert!(fixtures.staged("add"));
        let error = fixtures.verdict(0, true).unwrap_err();
        assert!(
            matches!(&error, NotAPass::StaleCompileOnly { labels, .. } if labels.contains(&"wg_sum".to_string())),
            "{error}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_required_run_fails_for_each_compile_only_fixture_left_unstaged() {
        for left_out in super::COMPILE_ONLY {
            let mut files = vec!["add"];
            files.extend(
                super::COMPILE_ONLY
                    .iter()
                    .filter(|label| *label != left_out),
            );
            let dir = stage(&format!("unstaged-{left_out}"), &files);
            let fixtures = Fixtures::new(dir.to_str().unwrap());
            assert!(fixtures.staged("add"));
            let error = fixtures.verdict(0, true).unwrap_err();
            assert!(
                matches!(&error, NotAPass::StaleCompileOnly { labels, .. } if *labels == [*left_out]),
                "{left_out}: {error}"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
        let mut files = vec!["add"];
        files.extend(super::COMPILE_ONLY);
        let dir = stage("all-staged", &files);
        let fixtures = Fixtures::new(dir.to_str().unwrap());
        assert!(fixtures.staged("add"));
        assert!(fixtures.verdict(0, true).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failed_comparison_fails_the_run() {
        let dir = stage("failed", &["add"]);
        let fixtures = Fixtures::new(dir.to_str().unwrap());
        assert!(fixtures.staged("add"));
        assert!(matches!(
            fixtures.verdict(2, false),
            Err(NotAPass::Failed { failures: 2 })
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
