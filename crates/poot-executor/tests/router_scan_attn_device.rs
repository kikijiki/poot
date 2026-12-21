//! End-to-end executor contract tests (`Engine<InterpDevice>` executing every dispatched KIR body
//! over real `WeightStore` uploads, `SideOutput` bindings, and inline state commits) for:
//! - `StableRank` top-`k` `SideOutput(0)` (`0` `ArgTopK` dispatches)
//! - `Attention` with `BF16` const `sinks` (`PerHeadBf16Packed`, `0` `Cast` dispatches)
//! - `Scan(DeltaRule)` with `Tiled(2)` GQA `q`/`k` and `SplitY` `SideOutput(0)` carried across
//!   consecutive steps via inline state commit (`1` dispatch per step).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use poot_codegen::CompiledKernel;
use poot_executor::{
    CopyMechanism, Device, DeviceDispatch, DeviceTime, Engine, ExecError, Executor, LaunchKind,
    NoSync, StepInputs,
};
use poot_graph_ir::test_support::const_weights::ConstWeights;
use poot_graph_ir::{
    Builder, Graph, MatmulPrecision, OpKind, Outputs, ScanAttrs, ScanFamily, Slot, SlotKey,
    StateRole, TensorType, ops,
};
use poot_graph_plan::staged::StagedProgram;
use poot_graph_plan::{CompileLimits, CompileOptions, Plan, Target};
use poot_kernel_ir::test_support::dispatch::{BoundBytes, run_over_bytes};
use poot_kernel_ir::{Body, Ty};
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_runtime_common::{BufferRole, MemoryCounterSnapshot, MemoryCounters};
use poot_target::{Backend, BufferStorage, DeviceCaps, MemoryDomain, MemoryTopology};
use poot_tensor::float::{bf16_to_f32, f32_to_bf16};
use poot_tensor::{DType, HostView};
use poot_test_util::assert_close_scaled;
use poot_test_util::device_caps::vulkan_rdna3_igpu;

#[derive(Clone)]
struct MemBuf {
    data: Rc<RefCell<Vec<u8>>>,
    storage: BufferStorage,
    elems: usize,
}

#[derive(Debug, thiserror::Error)]
#[error("interp device error: {0}")]
struct InterpErr(String);

#[derive(Clone)]
enum RecordedOp {
    Dispatch {
        body: Body,
        args: Vec<(MemBuf, u64, usize)>,
        workgroups: [u32; 3],
    },
    Copy {
        src: MemBuf,
        src_offset: u64,
        dst: MemBuf,
    },
}

type BodyTable = Rc<RefCell<HashMap<String, Body>>>;

struct InterpDevice {
    caps: DeviceCaps,
    memory: MemoryCounters,
    bodies: BodyTable,
    dispatches: Rc<RefCell<usize>>,
    open: Option<Vec<RecordedOp>>,
}

impl InterpDevice {
    fn new() -> (Self, BodyTable, Rc<RefCell<usize>>) {
        let bodies = Rc::new(RefCell::new(HashMap::new()));
        let dispatches = Rc::new(RefCell::new(0));
        (
            Self {
                caps: vulkan_rdna3_igpu(),
                memory: MemoryCounters::new(),
                bodies: Rc::clone(&bodies),
                dispatches: Rc::clone(&dispatches),
                open: None,
            },
            bodies,
            dispatches,
        )
    }

    fn execute(&self, op: &RecordedOp) -> Result<(), InterpErr> {
        match op {
            RecordedOp::Dispatch {
                body,
                args,
                workgroups,
            } => {
                *self.dispatches.borrow_mut() += 1;
                let bound: Vec<BoundBytes> = args
                    .iter()
                    .map(|(buf, offset, elems)| {
                        let raw = buf.data.borrow();
                        let start = *offset as usize;
                        let width = buf.storage.element().byte_width();
                        let byte_len = *elems * width;
                        BoundBytes {
                            bytes: raw[start..start + byte_len].to_vec(),
                            elems: *elems,
                        }
                    })
                    .collect();
                let written = run_over_bytes(body, *workgroups, &bound).map_err(InterpErr)?;
                for ((param, (buf, offset, _)), bytes) in body.params().zip(args).zip(&written) {
                    let is_mut = matches!(body.local_ty(param), Ty::Ref { mutable: true, .. });
                    if is_mut {
                        let start = *offset as usize;
                        buf.data.borrow_mut()[start..start + bytes.len()].copy_from_slice(bytes);
                    }
                }
                Ok(())
            }
            RecordedOp::Copy {
                src,
                src_offset,
                dst,
            } => {
                let len = dst.elems * dst.storage.element().byte_width();
                let off = *src_offset as usize;
                let bytes = src.data.borrow()[off..off + len].to_vec();
                dst.data.borrow_mut()[..len].copy_from_slice(&bytes);
                Ok(())
            }
        }
    }
}

fn record_bodies(program: &StagedProgram, map: &BodyTable) {
    let mut bodies = map.borrow_mut();
    for (_, _, stage) in program.stages() {
        for (_, plan) in stage.planned() {
            if let Plan::Dispatches(dispatches) = plan {
                for dispatch in dispatches.iter() {
                    bodies
                        .entry(dispatch.key().to_string())
                        .or_insert_with(|| dispatch.body().clone());
                }
            }
        }
    }
}

impl Device for InterpDevice {
    type Buffer = MemBuf;
    type Kernel = Body;
    type Recording = Vec<RecordedOp>;
    type Error = InterpErr;

    fn backend_name(&self) -> &'static str {
        "interp"
    }

    fn target(&self) -> Target {
        Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: self.caps,
        }
    }

    fn memory_topology(&self) -> MemoryTopology {
        MemoryTopology::unmeasured(MemoryDomain::Host)
    }

    fn copy_mechanism(&mut self) -> CopyMechanism<'_, Self::Error> {
        CopyMechanism::Native
    }

    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.memory.snapshot_all()
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<Self::Buffer, Self::Error> {
        let bytes = elems * storage.element().byte_width();
        std::mem::forget(self.memory.record_alloc(role, bytes as u64));
        Ok(MemBuf {
            data: Rc::new(RefCell::new(vec![0u8; bytes])),
            storage,
            elems,
        })
    }

    fn view(
        &self,
        buffer: &Self::Buffer,
        storage: BufferStorage,
    ) -> Result<Self::Buffer, Self::Error> {
        let elems = buffer
            .storage
            .view_elems(buffer.elems, storage)
            .map_err(|e| InterpErr(format!("{e:?}")))?;
        Ok(MemBuf {
            data: Rc::clone(&buffer.data),
            storage,
            elems,
        })
    }

    fn buffer_elems(&self, buffer: &Self::Buffer) -> usize {
        buffer.elems
    }

    fn load_kernel(&mut self, key: &str, _kernel: CompiledKernel) -> Result<Body, Self::Error> {
        self.bodies
            .borrow()
            .get(key)
            .cloned()
            .ok_or_else(|| InterpErr(format!("missing body for key {key}")))
    }

    fn begin(&mut self) -> Result<(), Self::Error> {
        self.open = Some(Vec::new());
        Ok(())
    }

    fn dispatch(&mut self, d: DeviceDispatch<'_, Self>) -> Result<(), Self::Error> {
        let LaunchKind::Grid { threads, workgroup } = d.launch else {
            return Err(InterpErr("expected Grid launch".into()));
        };
        let workgroups = [
            threads[0].div_ceil(workgroup[0]),
            threads[1].div_ceil(workgroup[1]),
            threads[2].div_ceil(workgroup[2]),
        ];
        let args = d
            .inputs
            .iter()
            .chain(std::iter::once(&d.output))
            .map(|arg| (arg.buffer.clone(), arg.offset, arg.elems))
            .collect();
        self.open
            .as_mut()
            .expect("recording open")
            .push(RecordedOp::Dispatch {
                body: d.kernel.clone(),
                args,
                workgroups,
            });
        Ok(())
    }

    fn copy(
        &mut self,
        src: &Self::Buffer,
        src_offset: u64,
        dst: &Self::Buffer,
    ) -> Result<(), Self::Error> {
        self.open
            .as_mut()
            .expect("recording open")
            .push(RecordedOp::Copy {
                src: src.clone(),
                src_offset,
                dst: dst.clone(),
            });
        Ok(())
    }

    fn finish(&mut self) -> Result<Vec<RecordedOp>, Self::Error> {
        Ok(self.open.take().expect("recording open"))
    }

    fn replay(&mut self, recording: &Vec<RecordedOp>) -> Result<(), Self::Error> {
        for op in recording {
            self.execute(op)?;
        }
        Ok(())
    }

    fn write_with(
        &mut self,
        dst: &Self::Buffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), Self::Error> {
        let mut guard = dst.data.borrow_mut();
        fill(0..len, &mut guard[offset..offset + len]);
        Ok(())
    }

    fn read(&mut self, src: &Self::Buffer, out: &mut [u8]) -> Result<(), Self::Error> {
        let guard = src.data.borrow();
        out.copy_from_slice(&guard[..out.len()]);
        Ok(())
    }

    fn synchronize(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn device_time(&self) -> DeviceTime {
        DeviceTime::Unknown
    }

    fn abort(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

fn compile_single(g: &Graph, target: Target) -> StagedProgram {
    let options =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);
    poot_graph_plan::test_support::compile_single(g, target, &options)
        .expect("compile_single succeeds")
}

fn bind_empty_weights(g: &Graph) -> (Graph, Arc<WeightStore>, Arc<poot_weights::WeightMap>) {
    let store = Arc::new(WeightStore::builder().build());
    let mut cw = ConstWeights::new(&store);
    let g = cw.graph(g);
    let map = Arc::new(cw.map());
    (g, store, map)
}

#[test]
fn executor_runs_stable_rank_side_output_topk_with_zero_arg_top_k_dispatches()
-> Result<(), ExecError> {
    let (rows, experts, k) = (2, 64, 4);
    let b = Builder::for_tests();
    let scores = b
        .slot_named(
            Slot::Activation,
            "scores",
            TensorType::f32(vec![rows, experts]),
        )
        .unwrap();
    let rank = ops::stable_descending_rank(&b, scores).unwrap();
    let top_k = b.arg_top_k(rank, k).unwrap();
    let g = b.finish(top_k).unwrap();
    let (g, store, map) = bind_empty_weights(&g);

    let (dev, bodies, dispatches) = InterpDevice::new();
    let target = dev.target();
    let staged = compile_single(&g, target);
    record_bodies(&staged, &bodies);
    let prog = &staged.stages().next().unwrap().2;
    assert!(
        !prog
            .graph()
            .eqns()
            .iter()
            .any(|e| matches!(e.op, OpKind::ArgTopK { .. })),
        "ArgTopK must be fused into StableRank SideOutput(0)"
    );

    let mut engine = Engine::new(dev);
    let exe = engine.load_weights(store, map, None)?;
    let entry = engine.add_entry(exe, &staged)?;

    let mut score_vals = vec![-1.0f32; rows * experts];
    score_vals[17] = 10.0;
    score_vals[3] = 8.0;
    score_vals[51] = 8.0; // tie with 3 -> 3 wins (lower index)
    score_vals[40] = 5.0;
    score_vals[experts + 60] = 9.0;
    score_vals[experts + 2] = 7.0;
    score_vals[experts + 12] = 6.0;
    score_vals[experts] = 4.0;

    let shape = [rows, experts];
    let mut inputs = StepInputs::new();
    inputs.push(
        SlotKey::new(Slot::Activation, Some("scores")),
        &shape,
        HostView::new(
            DType::F32,
            score_vals.len(),
            bytemuck::cast_slice(&score_vals),
        )
        .unwrap(),
    );
    let bytes = engine.step(exe, entry, &inputs, &mut NoSync)?.read()?;
    assert_eq!(
        *dispatches.borrow(),
        1,
        "only 1 StableRank dispatch executes (no ArgTopK dispatch)"
    );
    let ids: &[i32] = bytemuck::cast_slice(&bytes);
    assert_eq!(ids, &[17, 3, 51, 40, 60, 2, 12, 0]);
    Ok(())
}

#[test]
fn executor_runs_attention_with_bf16_const_sinks_with_zero_cast_dispatches() -> Result<(), ExecError>
{
    let (batch, hq, n_rep, lq, lk, dk) = (1, 4, 2, 1, 8, 16);
    let hkv = hq / n_rep;
    let b = Builder::for_tests();
    let q = b
        .slot_named(
            Slot::Activation,
            "q",
            TensorType::f32(vec![batch, hq, lq, dk]),
        )
        .unwrap();
    let k = b
        .constant("k", TensorType::f32(vec![batch, hkv, lk, dk]))
        .unwrap();
    let v = b
        .constant("v", TensorType::f32(vec![batch, hkv, lk, dk]))
        .unwrap();
    let mask = b
        .constant("mask", TensorType::f32(vec![batch, 1, lq, lk]))
        .unwrap();
    let sinks_bf16 = b
        .constant("sinks", TensorType::new(vec![hq], DType::BF16))
        .unwrap();
    let sinks_f32 = b.cast(sinks_bf16, DType::F32).unwrap();
    let out = ops::masked_attention(
        &b,
        ops::MaskedAttention {
            q,
            keys: ops::AttentionKeys::Single(k),
            v,
            mask,
            n_rep,
            scale: 1.0 / (dk as f32).sqrt(),
            attn_logit_softcap: None,
            sinks: Some(sinks_f32),
        },
    )
    .unwrap();
    let g = b.finish(out).unwrap();

    let k_vals: Vec<f32> = (0..batch * hkv * lk * dk)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
        .collect();
    let v_vals: Vec<f32> = (0..batch * hkv * lk * dk)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.15)
        .collect();
    let mask_vals = vec![0.0f32; batch * lq * lk];
    let sink_vals = [0.5f32, -1.0, 2.0, 0.25];
    let sink_bf16_bytes: Vec<u8> = sink_vals
        .iter()
        .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
        .collect();

    let mut wb = WeightStore::builder();
    wb.insert(
        "k",
        WeightEntry::Dense(
            DenseWeight::try_new(
                DType::F32,
                vec![batch, hkv, lk, dk],
                StoredBytes::from(bytemuck::cast_slice(&k_vals).to_vec()),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    wb.insert(
        "v",
        WeightEntry::Dense(
            DenseWeight::try_new(
                DType::F32,
                vec![batch, hkv, lk, dk],
                StoredBytes::from(bytemuck::cast_slice(&v_vals).to_vec()),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    wb.insert(
        "mask",
        WeightEntry::Dense(
            DenseWeight::try_new(
                DType::F32,
                vec![batch, 1, lq, lk],
                StoredBytes::from(bytemuck::cast_slice(&mask_vals).to_vec()),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    wb.insert(
        "sinks",
        WeightEntry::Dense(
            DenseWeight::try_new(DType::BF16, vec![hq], StoredBytes::from(sink_bf16_bytes))
                .unwrap(),
        ),
    )
    .unwrap();
    let store = Arc::new(wb.build());
    let mut cw = ConstWeights::new(&store);
    let g = cw.graph(&g);
    let map = Arc::new(cw.map());

    let (dev, bodies, dispatches) = InterpDevice::new();
    let target = dev.target();
    let staged = compile_single(&g, target);
    record_bodies(&staged, &bodies);
    let prog = &staged.stages().next().unwrap().2;
    assert!(
        !prog
            .graph()
            .eqns()
            .iter()
            .any(|e| matches!(e.op, OpKind::Cast { .. })),
        "Cast(sinks) must be eliminated"
    );

    let mut engine = Engine::new(dev);
    let exe = engine.load_weights(store, map, None)?;
    let entry = engine.add_entry(exe, &staged)?;

    let q_vals: Vec<f32> = (0..batch * hq * lq * dk)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.2)
        .collect();
    let q_shape = [batch, hq, lq, dk];
    let mut inputs = StepInputs::new();
    inputs.push(
        SlotKey::new(Slot::Activation, Some("q")),
        &q_shape,
        HostView::new(DType::F32, q_vals.len(), bytemuck::cast_slice(&q_vals)).unwrap(),
    );
    let bytes = engine.step(exe, entry, &inputs, &mut NoSync)?.read()?;
    assert_eq!(
        *dispatches.borrow(),
        1,
        "only 1 Attention dispatch executes (no BF16 sink Cast dispatch)"
    );
    let got: &[f32] = bytemuck::cast_slice(&bytes);

    let scale = 1.0f64 / (dk as f64).sqrt();
    let mut expected = vec![0.0f32; hq * dk];
    for h in 0..hq {
        let kh = h / n_rep;
        let mut scores = Vec::with_capacity(lk);
        for t in 0..lk {
            let mut dot = 0.0f64;
            for d in 0..dk {
                dot += f64::from(q_vals[h * dk + d]) * f64::from(k_vals[(kh * lk + t) * dk + d]);
            }
            scores.push(dot * scale);
        }
        let sink = f64::from(bf16_to_f32(f32_to_bf16(sink_vals[h])));
        let m = scores.iter().copied().fold(sink, f64::max);
        let denom = (sink - m).exp() + scores.iter().map(|&s| (s - m).exp()).sum::<f64>();
        for d in 0..dk {
            let mut acc = 0.0f64;
            for t in 0..lk {
                let p = (scores[t] - m).exp() / denom;
                acc += p * f64::from(v_vals[(kh * lk + t) * dk + d]);
            }
            expected[h * dk + d] = acc as f32;
        }
    }
    assert_close_scaled(got, &expected, 1e-5, "bf16 const sink attention");
    Ok(())
}

#[test]
fn executor_runs_tiled_gqa_split_state_scan_across_two_steps_with_one_dispatch()
-> Result<(), ExecError> {
    let (h_qk, n_rep, width) = (2, 2, 8);
    let h = h_qk * n_rep;
    let b = Builder::for_tests();
    let q_in = b
        .slot_named(
            Slot::Activation,
            "q",
            TensorType::f32(vec![1, h_qk, 1, width]),
        )
        .unwrap();
    let k_in = b
        .constant("k", TensorType::f32(vec![1, h_qk, 1, width]))
        .unwrap();
    let v_in = b
        .constant("v", TensorType::f32(vec![1, h, 1, width]))
        .unwrap();
    let g_in = b.constant("g", TensorType::f32(vec![1, h, 1, 1])).unwrap();
    let beta_in = b
        .constant("beta", TensorType::f32(vec![1, h, 1, 1]))
        .unwrap();
    let s_in = b
        .state_input(
            "s_in",
            TensorType::f32(vec![1, h, width, width]),
            StateRole::Recurrent,
        )
        .unwrap();
    let q_exp = ops::repeat_kv_tiled(&b, q_in, n_rep).unwrap();
    let k_exp = ops::repeat_kv_tiled(&b, k_in, n_rep).unwrap();
    let res = b
        .scan(
            ScanAttrs::new(ScanFamily::DeltaRule, 1),
            &[q_exp, k_exp, v_in, g_in, beta_in, s_in],
        )
        .unwrap();
    let g = b
        .finish(Outputs::new(res.y).with_state(&[(s_in, res.s_out)]))
        .unwrap();

    let k_vals: Vec<f32> = (0..h_qk * width)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.15)
        .collect();
    let v_vals: Vec<f32> = (0..h * width)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.2)
        .collect();
    let g_vals = vec![-0.1f32, -0.2, -0.15, -0.05];
    let beta_vals = vec![0.4f32, 0.3, 0.5, 0.25];

    let mut wb = WeightStore::builder();
    for (name, shape, data) in [
        ("k", vec![1, h_qk, 1, width], &k_vals),
        ("v", vec![1, h, 1, width], &v_vals),
        ("g", vec![1, h, 1, 1], &g_vals),
        ("beta", vec![1, h, 1, 1], &beta_vals),
    ] {
        wb.insert(
            name,
            WeightEntry::Dense(
                DenseWeight::try_new(
                    DType::F32,
                    shape,
                    StoredBytes::from(bytemuck::cast_slice(data).to_vec()),
                )
                .unwrap(),
            ),
        )
        .unwrap();
    }
    let store = Arc::new(wb.build());
    let mut cw = ConstWeights::new(&store);
    let g = cw.graph(&g);
    let map = Arc::new(cw.map());

    let (dev, bodies, dispatches) = InterpDevice::new();
    let target = dev.target();
    let staged = compile_single(&g, target);
    record_bodies(&staged, &bodies);
    let mut engine = Engine::new(dev);
    let exe = engine.load_weights(store, map, None)?;
    let entry = engine.add_entry(exe, &staged)?;

    let q_steps = [
        (0..h_qk * width)
            .map(|i| ((i % 6) as f32 - 2.5) * 0.2)
            .collect::<Vec<_>>(),
        (0..h_qk * width)
            .map(|i| ((i % 4) as f32 - 1.5) * 0.3)
            .collect::<Vec<_>>(),
    ];
    let q_shape = [1, h_qk, 1, width];
    let mut state = vec![0.0f64; h * width * width];
    let scale = 1.0 / (width as f64).sqrt();
    for (step_idx, q_step) in q_steps.iter().enumerate() {
        *dispatches.borrow_mut() = 0;
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Activation, Some("q")),
            &q_shape,
            HostView::new(DType::F32, q_step.len(), bytemuck::cast_slice(q_step)).unwrap(),
        );
        let bytes = engine.step(exe, entry, &inputs, &mut NoSync)?.read()?;
        assert_eq!(
            *dispatches.borrow(),
            1,
            "step {step_idx}: exactly 1 Scan dispatch (no Broadcast or Slice copies)"
        );
        let got: &[f32] = bytemuck::cast_slice(&bytes);

        let mut expected = vec![0.0f32; h * width];
        for head in 0..h {
            let qk_head = head % h_qk;
            let decay = f64::from(g_vals[head]).exp();
            let beta = f64::from(beta_vals[head]);
            for col in 0..width {
                let mut kv = 0.0f64;
                for row in 0..width {
                    let idx = (head * width + row) * width + col;
                    state[idx] *= decay;
                    kv += f64::from(k_vals[qk_head * width + row]) * state[idx];
                }
                let delta = beta * (f64::from(v_vals[head * width + col]) - kv);
                let mut o = 0.0f64;
                for row in 0..width {
                    let idx = (head * width + row) * width + col;
                    state[idx] += f64::from(k_vals[qk_head * width + row]) * delta;
                    o += f64::from(q_step[qk_head * width + row]) * scale * state[idx];
                }
                expected[head * width + col] = o as f32;
            }
        }
        assert_close_scaled(
            got,
            &expected,
            1e-5,
            &format!("tiled split scan step {step_idx}"),
        );
    }
    Ok(())
}
