//! POOT-1768 Part 1 kernelgen tests:
//! - Planar narrow reads (`read_narrow`), multi-word contiguous `Float` runs up to 128 bits (`read_run`),
//!   and `E2m1Row32` `FactorRun { factor_run: 32 }` sharing vs GPTQ/AWQ `Elementwise` preservation.
//! - Structural IR checks on `E2m1Row32` `count = 32` (`K = 2880`) confirming vector/4-word loads and zero
//!   funnel shifts, and hoisted `ExpertRows` with zero `Div`/`Rem` or `ids`/`metadata` loads in the `K` loop.
//! - 32-bit NVPTX ISA assertions (`IndexWidth::U32`) on `packed_indexed_gemv`, `SiblingGemv(PackedIndexed)`,
//!   and dense `indexed_gemv`: zero `div.u64`/`rem.u64` anywhere and zero `div`/`rem` inside `K`-loop blocks.
//! - KIR interpreter parity for `SiblingGemv(PackedIndexed, Combined)` (`Q6_K` and `E2m1Row32`), including
//!   out-of-range `ids[m]` NaN poisoning on invalid rows while valid rows stay exact.

use std::num::NonZeroUsize;
use std::sync::Arc;

use poot_codegen::{CodegenTarget, artifact_path, compile as codegen_compile};
use poot_graph_ir::OperandPrecision;
use poot_kernel_ir::interp::{Buffer, run};
use poot_kernel_ir::test_support::workgroups_covering;
use poot_kernel_ir::{
    BinOp, Body, IndexWidth, MathOp, Place, Rvalue, Statement, Terminator, Ty, UnOp,
};
use poot_kernelgen::{
    BodyLimits, ContractionSpec, Epilogue, EpilogueInput as In, EpilogueStep as Step, FloatOp,
    FusedScalarOp as Op, GemvActivation, GemvRows, IndexedContraction, KernelRequest, LoadDepth,
    PackedContraction, PackedRows, PackedRunSharing, Schedule, SiblingGemvMode, SiblingGemvSpec,
    SiblingGemvWeights, WeightLayout, generate, index_bound, packed_run_sharing,
};
use poot_quant::test_support::packed::prescribed_scale_payload;
use poot_quant::{
    GroupMap, PackedPayload, PackedStack, PackedWeight, ScaleEncoding, WeightFormat,
    packed_source_words,
};
use poot_target::{BufferStorage, DeviceCaps};

fn test_limits() -> BodyLimits {
    BodyLimits {
        max_instructions: NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: NonZeroUsize::new(1 << 16).unwrap(),
    }
}

fn f32_values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state >> 40) % 512) as f32 / 256.0 - 1.0) * scale
        })
        .collect()
}

fn plain_source_words(payload: &PackedPayload) -> Vec<Vec<u32>> {
    payload
        .weight()
        .sources()
        .into_iter()
        .map(|role| packed_source_words(payload.bytes(role)))
        .collect()
}

fn stacked_source_words(stack: &PackedStack) -> Vec<Vec<u32>> {
    let weight = stack.weight();
    weight
        .sources()
        .into_iter()
        .map(|role| {
            let slab = weight.slab_bytes(role);
            let mut bytes = Vec::with_capacity(slab * stack.experts());
            for expert in 0..stack.experts() {
                bytes.extend_from_slice(stack.owner(expert).bytes(role));
                bytes.resize((expert + 1) * slab, 0);
            }
            packed_source_words(&bytes)
        })
        .collect()
}

fn make_stack(
    format: WeightFormat,
    experts: usize,
    shape: [usize; 2],
    seed: u64,
) -> Arc<PackedStack> {
    let owners: Vec<Arc<PackedPayload>> = (0..experts)
        .map(|e| {
            Arc::new(prescribed_scale_payload(
                format,
                shape,
                seed + 17 * e as u64,
            ))
        })
        .collect();
    Arc::new(PackedStack::try_new(owners).unwrap())
}

fn swiglu_epilogue(out_shape: Vec<usize>) -> Epilogue {
    Epilogue {
        dt: Ty::F32,
        out_shape,
        leaves: Vec::new(),
        steps: vec![
            Step {
                op: FloatOp::new(Op::Unary(UnOp::Neg)).unwrap(),
                inputs: vec![In::Head],
            },
            Step {
                op: FloatOp::new(Op::Math(MathOp::Exp)).unwrap(),
                inputs: vec![In::Step(0)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Add)).unwrap(),
                inputs: vec![In::Step(1), In::Lit(1.0)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Div)).unwrap(),
                inputs: vec![In::Head, In::Step(2)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Mul)).unwrap(),
                inputs: vec![In::Step(3), In::Sibling(1)],
            },
        ],
        output: In::Step(4),
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Find basic blocks belonging to the main `K` loop (every block inside a backward-edge cycle in the CFG).
fn k_loop_blocks(body: &Body) -> Vec<usize> {
    let mut blocks = Vec::new();
    for (idx, bb) in body.blocks.iter().enumerate() {
        let back_target = match bb.terminator {
            Terminator::Goto { target } if (target.index as usize) <= idx => {
                Some(target.index as usize)
            }
            _ => None,
        };
        if let Some(head) = back_target {
            for b in head..=idx {
                if !blocks.contains(&b) {
                    blocks.push(b);
                }
            }
        }
    }
    blocks
}

#[test]
fn planar_run_sharing_gives_mxfp4_factor_run_32_and_keeps_gptq_awq_elementwise() {
    assert_eq!(
        packed_run_sharing(WeightFormat::E2m1Row32).unwrap(),
        PackedRunSharing::FactorRun { factor_run: 32 }
    );
    assert_eq!(
        packed_run_sharing(WeightFormat::E4m3Block128 {
            scale: ScaleEncoding::F32
        })
        .unwrap(),
        PackedRunSharing::FactorRun { factor_run: 128 }
    );
    assert_eq!(
        packed_run_sharing(WeightFormat::E4m3PerChannel {
            scale: ScaleEncoding::Bf16
        })
        .unwrap(),
        PackedRunSharing::WholeRow
    );
    assert_eq!(
        packed_run_sharing(WeightFormat::Gptq {
            groups: GroupMap::Contiguous {
                size: NonZeroUsize::new(128).unwrap(),
            },
        })
        .unwrap(),
        PackedRunSharing::Elementwise
    );
    assert_eq!(
        packed_run_sharing(WeightFormat::Gptq {
            groups: GroupMap::Indexed {
                groups: NonZeroUsize::new(32).unwrap(),
            },
        })
        .unwrap(),
        PackedRunSharing::Elementwise
    );
    assert_eq!(
        packed_run_sharing(WeightFormat::Awq {
            group_size: NonZeroUsize::new(128).unwrap(),
        })
        .unwrap(),
        PackedRunSharing::Elementwise
    );
}

#[test]
fn planar_narrow_and_multi_word_runs_match_decode_row_parity() {
    let caps = DeviceCaps::rocm_default();
    let limits = test_limits();

    // 1. E2m1Row32 Blocks(1) and Indexed(PerRow) at unroll in {8, 16, 32} (32, 64, 128-bit runs).
    for unroll in [8u32, 16, 32] {
        let (out, k) = (6usize, 128usize);
        let schedule = Schedule::Gemv {
            width: 32,
            cols: 2,
            unroll,
            activation: GemvActivation::Vec4,
            rows: GemvRows::new(2).unwrap(),
            depth: LoadDepth::new(2).unwrap(),
        };

        // Plain Blocks(1).
        let payload =
            prescribed_scale_payload(WeightFormat::E2m1Row32, [out, k], 71 + unroll as u64);
        let x = f32_values(k, 101 + unroll as u64, 0.5);
        let meta = vec![k as u32, out as u32];
        let req = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
            format: WeightFormat::E2m1Row32,
            rows: PackedRows::Blocks,
            schedule,
            epilogue: None,
            grid: [schedule.grid_threads(1, 1, out) as u32, 1, 1],
            meta: meta.clone(),
            precision: OperandPrecision::Exact,
            activation_stored: None,
            broadcast_activation: false,
            prologue: None,
        }));
        let generated = generate(&req, &caps, &limits).unwrap();
        let mut buffers = vec![Buffer::from_f32s(&x)];
        buffers.extend(
            plain_source_words(&payload)
                .iter()
                .map(|w| Buffer::from_u32s(w)),
        );
        buffers.push(Buffer::from_u32s(&meta));
        buffers.push(Buffer::from_f32s(&vec![0.0; out]));
        let last = buffers.len() - 1;
        run(
            &generated.body,
            workgroups_covering(&generated.body, generated.launch.grid[0] as usize),
            &mut buffers,
        )
        .unwrap();
        let got = buffers[last].to_f32s().unwrap();
        let mut decoded = vec![0.0f32; k];
        for (n, &got_n) in got.iter().enumerate().take(out) {
            payload.decode_row(n, &mut decoded).unwrap();
            let want: f32 = (0..k).map(|c| x[c] * decoded[c]).sum();
            assert!(
                (got_n - want).abs() <= 1e-3 * want.abs().max(1.0),
                "E2m1Row32 Blocks unroll={unroll} col {n}: got {got_n} vs want {want}",
            );
        }

        // Indexed PerRow with invalid ids (-1 and experts).
        let experts = 4usize;
        let ids = [2i32, -1, 0, experts as i32, 3];
        let m = ids.len();
        let stack = make_stack(
            WeightFormat::E2m1Row32,
            experts,
            [out, k],
            301 + unroll as u64,
        );
        let x_m = f32_values(m * k, 401 + unroll as u64, 0.5);
        let weight = stack.weight();
        let mut idx_meta = vec![k as u32, out as u32, m as u32, 0, 0, experts as u32];
        for role in weight.sources() {
            idx_meta.push(weight.slab_words(role) as u32);
        }
        let idx_req = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
            format: WeightFormat::E2m1Row32,
            rows: PackedRows::Indexed,
            schedule,
            epilogue: None,
            grid: [schedule.grid_threads(1, m, out) as u32, 1, 1],
            meta: idx_meta.clone(),
            precision: OperandPrecision::Exact,
            activation_stored: None,
            broadcast_activation: false,
            prologue: None,
        }));
        let idx_gen = generate(&idx_req, &caps, &limits).unwrap();
        let mut idx_bufs = vec![Buffer::from_f32s(&x_m), Buffer::from_i32s(&ids)];
        idx_bufs.extend(
            stacked_source_words(&stack)
                .iter()
                .map(|w| Buffer::from_u32s(w)),
        );
        idx_bufs.push(Buffer::from_u32s(&idx_meta));
        idx_bufs.push(Buffer::from_f32s(&vec![0.0; m * out]));
        let idx_last = idx_bufs.len() - 1;
        run(
            &idx_gen.body,
            workgroups_covering(&idx_gen.body, idx_gen.launch.grid[0] as usize),
            &mut idx_bufs,
        )
        .unwrap();
        let idx_got = idx_bufs[idx_last].to_f32s().unwrap();
        for (row_m, &id) in ids.iter().enumerate() {
            let valid = (0..experts as i32).contains(&id);
            for n in 0..out {
                let got_val = idx_got[row_m * out + n];
                if valid {
                    stack.decode_row(id as usize, n, &mut decoded).unwrap();
                    let want: f32 = (0..k).map(|c| x_m[row_m * k + c] * decoded[c]).sum();
                    assert!(
                        (got_val - want).abs() <= 1e-3 * want.abs().max(1.0),
                        "E2m1Row32 Indexed unroll={unroll} m={row_m} n={n}: got {got_val} vs {want}"
                    );
                } else {
                    assert!(
                        got_val.is_nan(),
                        "E2m1Row32 Indexed unroll={unroll} invalid id={id} m={row_m} n={n}: expected NaN, got {got_val}"
                    );
                }
            }
        }
    }

    // 2. E4m3PerChannel (including odd K = 6, unroll = 2) and E4m3Block128 (unroll = 4, 8, 16; aligned K = 128 and odd K = 17).
    let fp8_cases = [
        (
            WeightFormat::E4m3PerChannel {
                scale: ScaleEncoding::F32,
            },
            5usize,
            6usize,
            2u32,
        ),
        (
            WeightFormat::E4m3PerChannel {
                scale: ScaleEncoding::Bf16,
            },
            5,
            17,
            4,
        ),
        (
            WeightFormat::E4m3Block128 {
                scale: ScaleEncoding::E8m0,
            },
            6,
            17,
            4,
        ),
        (
            WeightFormat::E4m3Block128 {
                scale: ScaleEncoding::F32,
            },
            6,
            128,
            8,
        ),
        (
            WeightFormat::E4m3Block128 {
                scale: ScaleEncoding::Bf16,
            },
            6,
            128,
            16,
        ),
    ];
    for (format, out, k, unroll) in fp8_cases {
        let schedule = Schedule::Gemv {
            width: 32,
            cols: 2,
            unroll,
            activation: GemvActivation::Scalar,
            rows: GemvRows::ONE,
            depth: LoadDepth::ONE,
        };
        let payload = prescribed_scale_payload(format, [out, k], 503 + k as u64);
        let x = f32_values(k, 607 + unroll as u64, 0.5);
        let meta = vec![k as u32, out as u32];
        let req = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
            format,
            rows: PackedRows::Blocks,
            schedule,
            epilogue: None,
            grid: [schedule.grid_threads(1, 1, out) as u32, 1, 1],
            meta: meta.clone(),
            precision: OperandPrecision::Exact,
            activation_stored: None,
            broadcast_activation: false,
            prologue: None,
        }));
        let generated = generate(&req, &caps, &limits).unwrap();
        let mut buffers = vec![Buffer::from_f32s(&x)];
        buffers.extend(
            plain_source_words(&payload)
                .iter()
                .map(|w| Buffer::from_u32s(w)),
        );
        buffers.push(Buffer::from_u32s(&meta));
        buffers.push(Buffer::from_f32s(&vec![0.0; out]));
        let last = buffers.len() - 1;
        run(
            &generated.body,
            workgroups_covering(&generated.body, generated.launch.grid[0] as usize),
            &mut buffers,
        )
        .unwrap();
        let got = buffers[last].to_f32s().unwrap();
        let mut decoded = vec![0.0f32; k];
        for (n, &got_n) in got.iter().enumerate().take(out) {
            payload.decode_row(n, &mut decoded).unwrap();
            let want: f32 = (0..k).map(|c| x[c] * decoded[c]).sum();
            assert!(
                (got_n - want).abs() <= 1e-3 * want.abs().max(1.0),
                "{format:?} k={k} unroll={unroll} col {n}: got {got_n} vs want {want}",
            );
        }
    }
}

#[test]
fn e2m1_count32_body_uses_aligned_runs_without_funnel_shifts_or_in_loop_expert_select() {
    let caps = DeviceCaps::rocm_default();
    let limits = test_limits();
    let schedule = Schedule::Gemv {
        width: 32,
        cols: 1,
        unroll: 32,
        activation: GemvActivation::Vec4,
        rows: GemvRows::ONE,
        depth: LoadDepth::ONE,
    };

    // 1. Plain Blocks(1) E2m1Row32 at K = 2880, unroll = 32:
    //    Params: 1=act, 2=codes, 3=scales, 4=meta, 5=out.
    //    Expect 1 VectorLoad (u32x4) from codes, 1 scalar load from scales, 0 Shl funnel shifts in K loop.
    let plain_req = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
        format: WeightFormat::E2m1Row32,
        rows: PackedRows::Blocks,
        schedule,
        epilogue: None,
        grid: [schedule.grid_threads(1, 1, 5760) as u32, 1, 1],
        meta: vec![2880, 5760],
        precision: OperandPrecision::Exact,
        activation_stored: None,
        broadcast_activation: false,
        prologue: None,
    }));
    let plain = generate(&plain_req, &caps, &limits).unwrap().body;
    // The full-run loop body is the first loop block sequence (before the tail loop).
    let full_loop_body = &plain.blocks[4];
    let mut code_vec_loads = 0usize;
    let mut code_scalar_loads = 0usize;
    let mut scale_loads = 0usize;
    let mut funnel_shls = 0usize;
    for stmt in &full_loop_body.statements {
        match stmt {
            Statement::Assign(
                _,
                Rvalue::VectorLoad {
                    place: Place { local, .. },
                    ..
                },
            ) if local.index == 2 => {
                code_vec_loads += 1;
            }
            Statement::Assign(
                _,
                Rvalue::Use(poot_kernel_ir::Operand::Copy(Place { local, projection })),
            ) if !projection.is_empty() && local.index == 2 => {
                code_scalar_loads += 1;
            }
            Statement::Assign(
                _,
                Rvalue::Use(poot_kernel_ir::Operand::Copy(Place { local, projection })),
            ) if !projection.is_empty() && local.index == 3 => {
                scale_loads += 1;
            }
            // Funnel shifts in read_bits/read_run shift u32 values left by runtime shift; float_decode
            // only shifts by compile-time constants (e.g., 23, 29). Check specifically for non-const Shl.
            Statement::Assign(
                _,
                Rvalue::BinaryOp(BinOp::Shl, _, poot_kernel_ir::Operand::Copy(_)),
            ) => {
                funnel_shls += 1;
            }
            _ => {}
        }
    }
    assert_eq!(
        code_vec_loads, 1,
        "expected 1 u32x4 VectorLoad for 32 E2M1 codes"
    );
    assert_eq!(
        code_scalar_loads, 0,
        "expected 0 scalar code loads on aligned plain E2m1Row32"
    );
    assert_eq!(
        scale_loads, 1,
        "expected 1 narrow scale load per 32 E2M1 codes"
    );
    assert_eq!(
        funnel_shls, 0,
        "expected 0 runtime funnel shifts on aligned E2m1Row32"
    );

    // 2. Indexed E2m1Row32 at [32, 5760, 2880], M = 4, unroll = 32:
    //    Params: 1=act, 2=ids, 3=codes, 4=scales, 5=meta, 6=out.
    //    Expect 1 u32x4 VectorLoad (and 0 scalar loads) on aligned expert slabs, 1 narrow scale load,
    //    0 ids/meta loads, 0 funnel shifts, 0 non-const Div/Rem.
    let weight = PackedWeight::try_new(WeightFormat::E2m1Row32, [5760, 2880]).unwrap();
    let mut idx_meta = vec![2880, 5760, 4, 0, 0, 32];
    for role in weight.sources() {
        idx_meta.push(weight.slab_words(role) as u32);
    }
    let idx_req = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
        format: WeightFormat::E2m1Row32,
        rows: PackedRows::Indexed,
        schedule,
        epilogue: None,
        grid: [schedule.grid_threads(1, 4, 5760) as u32, 1, 1],
        meta: idx_meta,
        precision: OperandPrecision::Exact,
        activation_stored: None,
        broadcast_activation: false,
        prologue: None,
    }));
    let indexed = generate(&idx_req, &caps, &limits).unwrap().body;
    let idx_body = &indexed.blocks[4];
    let mut idx_code_vec_loads = 0usize;
    let mut idx_code_scalar_loads = 0usize;
    let mut idx_scale_loads = 0usize;
    let mut ids_or_meta_loads = 0usize;
    let mut runtime_div_rems = 0usize;
    let mut idx_funnel_shls = 0usize;
    for stmt in &idx_body.statements {
        match stmt {
            Statement::Assign(
                _,
                Rvalue::VectorLoad {
                    place: Place { local, .. },
                    align_bytes: 16,
                },
            ) if local.index == 3 => {
                idx_code_vec_loads += 1;
            }
            Statement::Assign(
                _,
                Rvalue::Use(poot_kernel_ir::Operand::Copy(Place { local, projection })),
            ) if !projection.is_empty() => match local.index {
                3 => idx_code_scalar_loads += 1,
                4 => idx_scale_loads += 1,
                2 | 5 => ids_or_meta_loads += 1,
                _ => {}
            },
            Statement::Assign(
                _,
                Rvalue::BinaryOp(BinOp::Div | BinOp::Rem, _, poot_kernel_ir::Operand::Copy(_)),
            ) => {
                runtime_div_rems += 1;
            }
            Statement::Assign(
                _,
                Rvalue::BinaryOp(BinOp::Shl, _, poot_kernel_ir::Operand::Copy(_)),
            ) => {
                idx_funnel_shls += 1;
            }
            _ => {}
        }
    }
    assert_eq!(
        idx_code_vec_loads, 1,
        "expected 1 u32x4 VectorLoad for 32 stacked E2M1 codes"
    );
    assert_eq!(
        idx_code_scalar_loads, 0,
        "expected 0 scalar u32 code loads on aligned stacked E2m1Row32"
    );
    assert_eq!(
        idx_scale_loads, 1,
        "expected 1 narrow scale load for 32 stacked E2M1 codes"
    );
    assert_eq!(
        ids_or_meta_loads, 0,
        "expected 0 ids/metadata loads inside K loop"
    );
    assert_eq!(
        runtime_div_rems, 0,
        "expected 0 runtime Div/Rem inside K loop"
    );
    assert_eq!(
        idx_funnel_shls, 0,
        "expected 0 runtime funnel shifts on aligned stacked E2m1Row32"
    );
}

fn compile_nvptx(body: &Body, name: &str) -> String {
    let dir = std::env::temp_dir()
        .join("poot-kernelgen-moe-gemv-planar-ptx")
        .join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let out = artifact_path(&dir, name, CodegenTarget::Nvptx);
    codegen_compile(body, CodegenTarget::Nvptx, &out).expect("compile to NVPTX");
    std::fs::read_to_string(&out).unwrap()
}

/// Assert that emitted PTX has zero 64-bit div/rem anywhere and zero div/rem inside any backward-edge loop.
fn assert_ptx_no_u64_div_and_no_loop_div(name: &str, ptx: &str) {
    assert!(ptx.contains(".visible .entry"), "{name}: missing PTX entry");
    for line in ptx.lines() {
        let trimmed = line.trim();
        assert!(
            !trimmed.starts_with("div.u64")
                && !trimmed.starts_with("rem.u64")
                && !trimmed.starts_with("div.s64")
                && !trimmed.starts_with("rem.s64"),
            "{name}: unexpected 64-bit div/rem in U32-narrowed PTX: {trimmed}"
        );
    }

    // Parse basic blocks (label -> instructions) and identify backward-edge loops.
    let mut labels: Vec<String> = Vec::new();
    let mut blocks: Vec<Vec<String>> = Vec::new();
    labels.push("__entry".to_string());
    blocks.push(Vec::new());
    for raw in ptx.lines() {
        let line = raw.trim();
        if let Some(label) = line.strip_suffix(':')
            && label.starts_with("$L__BB")
        {
            labels.push(label.to_string());
            blocks.push(Vec::new());
            continue;
        }
        blocks.last_mut().unwrap().push(line.to_string());
    }
    let mut label_idx = std::collections::HashMap::new();
    for (i, label) in labels.iter().enumerate() {
        label_idx.insert(label.as_str(), i);
    }
    let mut in_loop = vec![false; blocks.len()];
    for (i, insns) in blocks.iter().enumerate() {
        for insn in insns {
            if let Some(pos) = insn.find("$L__BB") {
                let target_label: String = insn[pos..]
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
                    .collect();
                if let Some(&target) = label_idx.get(target_label.as_str())
                    && target <= i
                {
                    for flag in &mut in_loop[target..=i] {
                        *flag = true;
                    }
                }
            }
        }
    }
    for (i, insns) in blocks.iter().enumerate() {
        if !in_loop[i] {
            continue;
        }
        for insn in insns {
            assert!(
                !insn.starts_with("div.") && !insn.starts_with("rem."),
                "{name}: unexpected div/rem inside PTX loop block {}:\n  {insn}",
                labels[i]
            );
        }
    }
}

#[test]
fn hoisted_indexed_and_sibling_gemvs_compile_to_32bit_nvptx_without_loop_div() {
    let caps = DeviceCaps::ptx_default();
    let limits = test_limits();

    let schedule_q6k = Schedule::Gemv {
        width: 128,
        cols: 4,
        unroll: 16,
        activation: GemvActivation::Vec4,
        rows: GemvRows::ONE,
        depth: LoadDepth::ONE,
    };
    let schedule_mxfp4 = Schedule::Gemv {
        width: 128,
        cols: 4,
        unroll: 32,
        activation: GemvActivation::Vec4,
        rows: GemvRows::ONE,
        depth: LoadDepth::ONE,
    };

    // 1. Q6_K [256, 512, 2048], M = 8 (qwen4-35b-a3b-q6 shape).
    let q6_weight = PackedWeight::try_new(WeightFormat::Q6_K, [512, 2048]).unwrap();
    let q6_longest = q6_weight
        .sources()
        .into_iter()
        .map(|r| q6_weight.slab_words(r) as u64 * 256 + 1)
        .max()
        .unwrap();
    let mut q6_meta = vec![2048, 512, 8, 0, 0, 256];
    for r in q6_weight.sources() {
        q6_meta.push(q6_weight.slab_words(r) as u32);
    }
    let q6_req = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
        format: WeightFormat::Q6_K,
        rows: PackedRows::Indexed,
        schedule: schedule_q6k,
        epilogue: None,
        grid: [schedule_q6k.grid_threads(1, 8, 512) as u32, 1, 1],
        meta: q6_meta,
        precision: OperandPrecision::Exact,
        activation_stored: None,
        broadcast_activation: false,
        prologue: None,
    }));

    // 2. E2m1Row32 [32, 5760, 2880], M = 4 (gpt-oss-20b shape).
    let mxfp4_weight = PackedWeight::try_new(WeightFormat::E2m1Row32, [5760, 2880]).unwrap();
    let mxfp4_longest = mxfp4_weight
        .sources()
        .into_iter()
        .map(|r| mxfp4_weight.slab_words(r) as u64 * 32 + 1)
        .max()
        .unwrap();
    let mut mxfp4_meta = vec![2880, 5760, 4, 0, 0, 32];
    for r in mxfp4_weight.sources() {
        mxfp4_meta.push(mxfp4_weight.slab_words(r) as u32);
    }
    let mxfp4_req = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
        format: WeightFormat::E2m1Row32,
        rows: PackedRows::Indexed,
        schedule: schedule_mxfp4,
        epilogue: None,
        grid: [schedule_mxfp4.grid_threads(1, 4, 5760) as u32, 1, 1],
        meta: mxfp4_meta,
        precision: OperandPrecision::Exact,
        activation_stored: None,
        broadcast_activation: false,
        prologue: None,
    }));

    // 3. PackedIndexed Combined SiblingGemv Q6_K [256, 512, 2048], M = 8 (qwen4-35b-a3b-q6 Gate+Up+SwiGLU).
    let q6_sib_req = KernelRequest::Contraction(ContractionSpec::SiblingGemv(SiblingGemvSpec {
        weights: SiblingGemvWeights::PackedIndexed {
            format: WeightFormat::Q6_K,
            experts: 256,
            m: 8,
            broadcast_activation: false,
        },
        mode: SiblingGemvMode::Combined {
            siblings: 2,
            n: 512,
            epilogue: swiglu_epilogue(vec![8, 512]),
        },
        schedule: schedule_q6k,
        k: 2048,
        prologue: None,
    }));

    // 4. PackedIndexed Combined SiblingGemv E2m1Row32 [32, 5760, 2880], M = 4.
    let mxfp4_sib_req = KernelRequest::Contraction(ContractionSpec::SiblingGemv(SiblingGemvSpec {
        weights: SiblingGemvWeights::PackedIndexed {
            format: WeightFormat::E2m1Row32,
            experts: 32,
            m: 4,
            broadcast_activation: false,
        },
        mode: SiblingGemvMode::Combined {
            siblings: 2,
            n: 5760,
            epilogue: swiglu_epilogue(vec![4, 5760]),
        },
        schedule: schedule_mxfp4,
        k: 2880,
        prologue: None,
    }));

    // 5. Dense Indexed GEMV BF16 [32, 5760, 2880], M = 4.
    let dense_idx_req = KernelRequest::Contraction(ContractionSpec::Indexed(IndexedContraction {
        schedule: Schedule::Gemv {
            width: 128,
            cols: 4,
            unroll: 8,
            activation: GemvActivation::Vec4,
            rows: GemvRows::ONE,
            depth: LoadDepth::ONE,
        },
        layout: WeightLayout::Nk,
        weight: BufferStorage::bf16_packed(),
        epilogue: None,
        grid: [128 * 5760, 1, 1],
        meta: vec![2880, 5760, 4, 0, 0, 32],
        precision: OperandPrecision::Exact,
    }));
    let dense_longest = (32u64 * 5760 * 2880).div_ceil(2);

    let cases = [
        ("q6k_indexed_gemv", q6_req, q6_longest),
        ("e2m1_indexed_gemv", mxfp4_req, mxfp4_longest),
        ("q6k_indexed_sibling_swiglu", q6_sib_req, q6_longest),
        ("e2m1_indexed_sibling_swiglu", mxfp4_sib_req, mxfp4_longest),
        ("bf16_dense_indexed_gemv", dense_idx_req, dense_longest),
    ];

    for (name, req, longest) in cases {
        let bound = index_bound(&req)
            .unwrap_or_else(|| panic!("{name}: expected Some(IndexBound) for U32 lowering"));
        assert!(
            bound.fits_u32(longest),
            "{name}: bound {bound:?} should fit longest={longest}"
        );
        let mut body = generate(&req, &caps, &limits).unwrap().body;
        body.verify()
            .unwrap_or_else(|e| panic!("{name}: KIR verify failed: {e}"));
        // Verify no K-loop block in KIR contains a runtime Div/Rem.
        for b in k_loop_blocks(&body) {
            for stmt in &body.blocks[b].statements {
                assert!(
                    !matches!(
                        stmt,
                        Statement::Assign(
                            _,
                            Rvalue::BinaryOp(
                                BinOp::Div | BinOp::Rem,
                                _,
                                poot_kernel_ir::Operand::Copy(_)
                            )
                        )
                    ),
                    "{name}: KIR K-loop block {b} contains runtime Div/Rem: {stmt:?}"
                );
            }
        }
        body.name = name.to_string();
        body.index_width = IndexWidth::U32(bound);
        let ptx = compile_nvptx(&body, name);
        assert_ptx_no_u64_div_and_no_loop_div(name, &ptx);
    }

    // Verify SPIR-V validation on PackedIndexed Combined SiblingGemv if spirv-val is installed.
    let spirv_caps = DeviceCaps::rocm_default();
    let spv_req = KernelRequest::Contraction(ContractionSpec::SiblingGemv(SiblingGemvSpec {
        weights: SiblingGemvWeights::PackedIndexed {
            format: WeightFormat::Q6_K,
            experts: 256,
            m: 8,
            broadcast_activation: false,
        },
        mode: SiblingGemvMode::Combined {
            siblings: 2,
            n: 512,
            epilogue: swiglu_epilogue(vec![8, 512]),
        },
        schedule: Schedule::Gemv {
            width: 64,
            cols: 2,
            unroll: 8,
            activation: GemvActivation::Vec4,
            rows: GemvRows::new(2).unwrap(),
            depth: LoadDepth::ONE,
        },
        k: 2048,
        prologue: None,
    }));
    let spv_body = generate(&spv_req, &spirv_caps, &limits).unwrap().body;
    let spv_dir = std::env::temp_dir().join("poot-kernelgen-moe-gemv-planar-spv");
    std::fs::create_dir_all(&spv_dir).unwrap();
    let spv_path = artifact_path(
        &spv_dir,
        "q6k_indexed_sibling_swiglu",
        CodegenTarget::SpirvVulkan,
    );
    codegen_compile(&spv_body, CodegenTarget::SpirvVulkan, &spv_path).expect("compile SPIR-V");
    if std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        let out = std::process::Command::new("spirv-val")
            .arg("--target-env")
            .arg("vulkan1.3")
            .arg(&spv_path)
            .output()
            .expect("run spirv-val");
        assert!(
            out.status.success(),
            "spirv-val failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn packed_indexed_combined_sibling_gemv_matches_oracle_including_nan_poison() {
    let caps = DeviceCaps::rocm_default();
    let limits = test_limits();

    for (format, n, k, experts, unroll) in [
        (WeightFormat::Q6_K, 8usize, 256usize, 4usize, 16u32),
        (WeightFormat::E2m1Row32, 8usize, 128usize, 4usize, 32u32),
    ] {
        let gate_stack = make_stack(format, experts, [n, k], 701);
        let up_stack = make_stack(format, experts, [n, k], 907);
        let ids = [3i32, -1, 0, experts as i32, 2, i32::MIN];
        let m = ids.len();
        let x = f32_values(m * k, 1103, 0.25);

        let mut expected = vec![0.0f32; m * n];
        let mut g_row = vec![0.0f32; k];
        let mut u_row = vec![0.0f32; k];
        for (row_m, &id) in ids.iter().enumerate() {
            let valid = (0..experts as i32).contains(&id);
            for col in 0..n {
                if valid {
                    gate_stack.decode_row(id as usize, col, &mut g_row).unwrap();
                    up_stack.decode_row(id as usize, col, &mut u_row).unwrap();
                    let g: f32 = (0..k).map(|c| x[row_m * k + c] * g_row[c]).sum();
                    let u: f32 = (0..k).map(|c| x[row_m * k + c] * u_row[c]).sum();
                    expected[row_m * n + col] = silu(g) * u;
                } else {
                    expected[row_m * n + col] = f32::NAN;
                }
            }
        }

        for (rows, depth, run_len, activation) in [
            (1u32, 1u32, unroll, GemvActivation::Scalar),
            (2u32, 1u32, 8u32, GemvActivation::Vec4),
        ] {
            let schedule = Schedule::Gemv {
                width: 32,
                cols: 2,
                unroll: run_len,
                activation,
                rows: GemvRows::new(rows).unwrap(),
                depth: LoadDepth::new(depth).unwrap(),
            };
            let spec = SiblingGemvSpec {
                weights: SiblingGemvWeights::PackedIndexed {
                    format,
                    experts,
                    m,
                    broadcast_activation: false,
                },
                mode: SiblingGemvMode::Combined {
                    siblings: 2,
                    n,
                    epilogue: swiglu_epilogue(vec![m, n]),
                },
                schedule,
                k,
                prologue: None,
            };
            let meta = spec.metadata();
            let req = KernelRequest::Contraction(ContractionSpec::SiblingGemv(spec));
            let generated = generate(&req, &caps, &limits).unwrap();
            generated.body.verify().unwrap();

            // Params: [activation, gate_sources.., up_sources.., ids, metadata, out].
            let mut buffers = vec![Buffer::from_f32s(&x)];
            buffers.extend(
                stacked_source_words(&gate_stack)
                    .iter()
                    .map(|w| Buffer::from_u32s(w)),
            );
            buffers.extend(
                stacked_source_words(&up_stack)
                    .iter()
                    .map(|w| Buffer::from_u32s(w)),
            );
            buffers.push(Buffer::from_i32s(&ids));
            buffers.push(Buffer::from_u32s(&meta));
            buffers.push(Buffer::from_f32s(&vec![0.0; m * n]));
            let last = buffers.len() - 1;

            run(
                &generated.body,
                workgroups_covering(&generated.body, generated.launch.grid[0] as usize),
                &mut buffers,
            )
            .unwrap();
            let got = buffers[last].to_f32s().unwrap();
            for (idx, (&g, &w)) in got.iter().zip(&expected).enumerate() {
                if w.is_nan() {
                    assert!(
                        g.is_nan(),
                        "{format:?} r={rows} d={depth} idx={idx}: expected NaN for invalid id, got {g}"
                    );
                } else {
                    assert!(
                        (g - w).abs() <= 1e-3 * w.abs().max(1.0),
                        "{format:?} r={rows} d={depth} idx={idx}: got {g} vs want {w}"
                    );
                }
            }
        }
    }
}
