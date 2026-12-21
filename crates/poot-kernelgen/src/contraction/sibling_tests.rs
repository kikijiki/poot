//! KIR interpreter parity and backend codegen (`SpirvVulkan`, `Nvptx` 64-bit and narrowed 32-bit) tests for
//! [`ContractionSpec::SiblingGemv`]:
//! - `SiblingGemvMode::Separate` (grid-partitioned 2-, 3-, and 4-way over dense `F32`/`BF16`/`F16` and packed
//!   `Q8_0`/`Q4_K`, distinct `N_i`, `K` tails, `rows = 1, 2`, `depth = 1, 2`, per-sibling epilogues).
//! - `SiblingGemvMode::Combined` (co-located equal-`N` 2-way SwiGLU, biased SwiGLU, and 3-way DAG over dense
//!   and packed weights, `rows = 1, 2`, `depth = 1, 2`).

use std::num::NonZeroUsize;

use poot_kernel_ir::interp::{Buffer, run};
use poot_kernel_ir::test_support::workgroups_covering;
use poot_kernel_ir::{BinOp, IndexWidth, MathOp, Ty, UnOp};
use poot_quant::WeightFormat;
use poot_target::{Backend, BufferStorage, DeviceCaps};

use super::{SiblingGemvMode, SiblingGemvSpec, SiblingGemvWeights};
use crate::contraction::{
    Epilogue, EpilogueInput as In, EpilogueLeaf, EpilogueStep as Step, GemvActivation, GemvRows,
    LoadDepth, Schedule,
};
use crate::fused::{FloatOp, FusedScalarOp as Op};
use crate::helpers::BodyLimits;
use crate::{ContractionSpec, KernelRequest, PackedContraction, PackedRows, generate, index_bound};

fn test_limits() -> BodyLimits {
    BodyLimits {
        max_instructions: NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: NonZeroUsize::new(1 << 16).unwrap(),
    }
}

/// Exact half-representable values in `[-1, 1)` so `F32`, `BF16`, and `F16` hold the exact same numbers.
fn exact_values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) % 128) as f32 / 64.0 - 1.0
        })
        .collect()
}

fn dense_buffer(storage: BufferStorage, values: &[f32]) -> Buffer {
    let pack_halves = |encode: fn(f32) -> u16| -> Buffer {
        let words: Vec<u32> = values
            .chunks(2)
            .map(|pair| {
                u32::from(encode(pair[0]))
                    | (u32::from(pair.get(1).map_or(0, |&v| encode(v))) << 16)
            })
            .collect();
        Buffer::from_u32s(&words)
    };
    if storage == BufferStorage::bf16_packed() {
        pack_halves(poot_tensor::float::f32_to_bf16)
    } else if storage == BufferStorage::f16_packed() {
        pack_halves(poot_tensor::float::f32_to_f16)
    } else {
        Buffer::from_f32s(values)
    }
}

fn hex_bytes(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

fn pack_u32_words(bytes: &[u8]) -> Vec<u32> {
    let mut words: Vec<u32> = bytes
        .chunks(4)
        .map(|chunk| {
            let mut arr = [0u8; 4];
            arr[..chunk.len()].copy_from_slice(chunk);
            u32::from_le_bytes(arr)
        })
        .collect();
    // D9 packed word transport always carries one trailing zero guard word for unaligned bit-window reads.
    words.push(0);
    words
}

/// Deterministic valid GGUF block words (`u32`) for `[n, k]` in `Q8_0` (`k % 32 == 0`) or `Q4_K` (`k % 256 == 0`).
fn packed_weight_words(format: WeightFormat, n: usize, k: usize, seed: u64) -> Vec<u32> {
    let (base_block, block_elems, header_bytes) = match format {
        WeightFormat::Q8_0 => (
            hex_bytes("04230f9e167c0081016eefe8f408aad58096763bee663bf085c2c81e773207646c57"),
            32usize,
            2usize,
        ),
        WeightFormat::Q4_K => (
            hex_bytes(concat!(
                "451fc9219d1b645efb1d0f891f7c9a3575baad5711b8b0937499e433c92297b3",
                "75d815440095827c5450bb1709de3034def600c254b5c9d329f373a8c85aba7e",
                "e354b9a43dae4cf652843c4f9a82d24f47705a7fd09054d8eb19d3fc8eee07ed",
                "1bce13c0b61a602e2962b5d55aa5f7a312de08a01e726c42af359e0fc5d702ae",
                "dbd3a000d371cb5ca84a616b0201a2ac",
            )),
            256usize,
            4usize,
        ),
        other => panic!("unexpected packed test format {other:?}"),
    };
    assert_eq!(k % block_elems, 0);
    let blocks = n * (k / block_elems);
    let mut bytes = Vec::with_capacity(blocks * base_block.len());
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for _ in 0..blocks {
        bytes.extend_from_slice(&base_block[..header_bytes]);
        for &b in &base_block[header_bytes..] {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            bytes.push(b ^ (state >> 48) as u8);
        }
    }
    pack_u32_words(&bytes)
}

fn bias_epilogue(n: usize, storage: Option<BufferStorage>) -> Epilogue {
    Epilogue {
        dt: Ty::F32,
        out_shape: vec![1, n],
        leaves: vec![EpilogueLeaf {
            shape: vec![n],
            storage,
        }],
        steps: vec![Step {
            op: FloatOp::new(Op::Binary(BinOp::Add)).unwrap(),
            inputs: vec![In::Head, In::Leaf(0)],
        }],
        output: In::Step(0),
    }
}

fn swiglu_combined_epilogue(n: usize) -> Epilogue {
    Epilogue {
        dt: Ty::F32,
        out_shape: vec![1, n],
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

fn biased_swiglu_combined_epilogue(n: usize) -> Epilogue {
    Epilogue {
        dt: Ty::F32,
        out_shape: vec![1, n],
        leaves: vec![
            EpilogueLeaf {
                shape: vec![n],
                storage: Some(BufferStorage::bf16_packed()),
            },
            EpilogueLeaf {
                shape: vec![n],
                storage: Some(BufferStorage::bf16_packed()),
            },
        ],
        steps: vec![
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Add)).unwrap(),
                inputs: vec![In::Head, In::Leaf(0)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Add)).unwrap(),
                inputs: vec![In::Sibling(1), In::Leaf(1)],
            },
            Step {
                op: FloatOp::new(Op::Unary(UnOp::Neg)).unwrap(),
                inputs: vec![In::Step(0)],
            },
            Step {
                op: FloatOp::new(Op::Math(MathOp::Exp)).unwrap(),
                inputs: vec![In::Step(2)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Add)).unwrap(),
                inputs: vec![In::Step(3), In::Lit(1.0)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Div)).unwrap(),
                inputs: vec![In::Step(0), In::Step(4)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Mul)).unwrap(),
                inputs: vec![In::Step(5), In::Step(1)],
            },
        ],
        output: In::Step(6),
    }
}

fn three_way_combined_epilogue(n: usize) -> Epilogue {
    Epilogue {
        dt: Ty::F32,
        out_shape: vec![1, n],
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
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Add)).unwrap(),
                inputs: vec![In::Step(4), In::Sibling(2)],
            },
        ],
        output: In::Step(5),
    }
}

fn assert_bits_eq(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "{label}[{idx}]: non-finite {g} vs {w}"
        );
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}[{idx}]: {g} ({:#010x}) != {w} ({:#010x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

/// SC-001 (KIR interpreter, dense `Separate`): 2-, 3-, and 4-way grid-partitioned dense sibling GEMVs over
/// `F32`, `BF16`, and `F16` weights with ragged `N_i`, `K` tails (`64`, `36`, `17`), `rows = 1, 2`,
/// `depth = 1, 2`, and per-sibling epilogues match standalone `DenseGemv` runs bit for bit across primary
/// `out_0` (bound last) and every `side_out_1..`.
///
/// Mutation: in `emit_arm_lane_setup` (`contraction/sibling.rs`), replace `group - wg_offset` with `group`;
/// sibling `s = 0` stays green while `s = 1/2` fails at element 0 with
/// `-999 (0xc479c000) != -1.9438477 (0xbff8d000)`.
#[test]
fn separate_dense_sibling_gemv_matches_single_gemv_to_bits() {
    let caps = DeviceCaps::rocm_default();
    let limits = test_limits();
    let schedules = [
        Schedule::Gemv {
            width: 64,
            cols: 4,
            unroll: 4,
            activation: GemvActivation::Scalar,
            rows: GemvRows::new(1).unwrap(),
            depth: LoadDepth::new(1).unwrap(),
        },
        Schedule::Gemv {
            width: 64,
            cols: 4,
            unroll: 4,
            activation: GemvActivation::Vec4,
            rows: GemvRows::new(2).unwrap(),
            depth: LoadDepth::new(2).unwrap(),
        },
    ];
    let storages = [
        BufferStorage::f32(),
        BufferStorage::bf16_packed(),
        BufferStorage::f16_packed(),
    ];
    let ns_cases: &[&[usize]] = &[&[24, 8], &[32, 16, 8], &[24, 16, 12, 8]];

    for &storage in &storages {
        for &k in &[64usize, 36, 17] {
            let act = exact_values(k, 11);
            for &schedule in &schedules {
                let Schedule::Gemv { activation, .. } = schedule else {
                    unreachable!()
                };
                if activation == GemvActivation::Vec4 && !k.is_multiple_of(4) {
                    continue;
                }
                for ns in ns_cases {
                    let s_count = ns.len();
                    let weights: Vec<Vec<f32>> = ns
                        .iter()
                        .enumerate()
                        .map(|(i, &n)| exact_values(n * k, 100 + i as u64))
                        .collect();
                    let biases: Vec<Option<(Option<BufferStorage>, Vec<f32>)>> = ns
                        .iter()
                        .enumerate()
                        .map(|(i, &n)| match i % 3 {
                            0 => Some((
                                Some(BufferStorage::bf16_packed()),
                                exact_values(n, 200 + i as u64),
                            )),
                            1 => None,
                            _ => Some((None, exact_values(n, 200 + i as u64))),
                        })
                        .collect();
                    let epilogues: Vec<Option<Epilogue>> = ns
                        .iter()
                        .zip(&biases)
                        .map(|(&n, b)| b.as_ref().map(|(st, _)| bias_epilogue(n, *st)))
                        .collect();

                    let spec = SiblingGemvSpec {
                        weights: SiblingGemvWeights::Dense(storage),
                        schedule,
                        k,
                        mode: SiblingGemvMode::Separate {
                            ns: ns.to_vec(),
                            epilogues: epilogues.clone(),
                        },
                        prologue: None,
                    };
                    let req =
                        KernelRequest::Contraction(ContractionSpec::SiblingGemv(spec.clone()));
                    assert_eq!(req.side_writes(), s_count - 1);
                    let generated = generate(&req, &caps, &limits).unwrap();
                    generated
                        .body
                        .verify()
                        .expect("dense Separate SiblingGemv verifies");

                    // Parameter order: [act, W_0..W_{S-1}, extras.., meta, side_1..side_{S-1}, out_0].
                    let mut buffers = vec![Buffer::from_f32s(&act)];
                    for w in &weights {
                        buffers.push(dense_buffer(storage, w));
                    }
                    for b in biases.iter().flatten() {
                        buffers.push(dense_buffer(b.0.unwrap_or(BufferStorage::f32()), &b.1));
                    }
                    buffers.push(Buffer::from_u32s(&spec.metadata()));
                    let out_start = buffers.len();
                    for &n in &ns[1..] {
                        buffers.push(Buffer::from_f32s(&vec![-999.0; n]));
                    }
                    buffers.push(Buffer::from_f32s(&vec![-999.0; ns[0]]));

                    run(
                        &generated.body,
                        workgroups_covering(&generated.body, spec.grid_threads().unwrap()),
                        &mut buffers,
                    )
                    .unwrap();

                    for s in 0..s_count {
                        let got_buf_idx = if s == 0 {
                            out_start + (s_count - 1)
                        } else {
                            out_start + (s - 1)
                        };
                        let got = buffers[got_buf_idx].to_f32s().unwrap();

                        let single_req = KernelRequest::Contraction(ContractionSpec::DenseGemv {
                            weight: storage,
                            schedule,
                            k,
                            n: ns[s],
                            epilogue: epilogues[s].clone(),
                            prologue: None,
                        });
                        let single = generate(&single_req, &caps, &limits).unwrap().body;
                        let mut sbuf =
                            vec![Buffer::from_f32s(&act), dense_buffer(storage, &weights[s])];
                        if let Some((st, bvals)) = &biases[s] {
                            sbuf.push(dense_buffer(st.unwrap_or(BufferStorage::f32()), bvals));
                        }
                        sbuf.push(Buffer::from_u32s(&[k as u32, ns[s] as u32]));
                        sbuf.push(Buffer::from_f32s(&vec![0.0; ns[s]]));
                        let out_pos = sbuf.len() - 1;
                        run(
                            &single,
                            workgroups_covering(&single, schedule.grid_threads(1, 1, ns[s])),
                            &mut sbuf,
                        )
                        .unwrap();
                        let want = sbuf[out_pos].to_f32s().unwrap();
                        assert_bits_eq(
                            &format!(
                                "dense Separate {storage:?} k={k} s={s}/{s_count} {schedule:?}"
                            ),
                            &got,
                            &want,
                        );
                    }
                }
            }
        }
    }
}

/// SC-001 (KIR interpreter, packed `Separate`): 2-, 3-, and 4-way grid-partitioned packed sibling GEMVs over
/// `Q8_0` and `Q4_K` with distinct `N_i` and per-sibling epilogues match standalone `Packed` GEMV runs bit for
/// bit across `rows = 1, 2` and `depth = 1, 2`.
#[test]
fn separate_packed_sibling_gemv_matches_single_packed_gemv_to_bits() {
    let caps = DeviceCaps::rocm_default();
    let limits = test_limits();
    let schedules = [
        Schedule::Gemv {
            width: 64,
            cols: 4,
            unroll: 8,
            activation: GemvActivation::Scalar,
            rows: GemvRows::new(1).unwrap(),
            depth: LoadDepth::new(1).unwrap(),
        },
        Schedule::Gemv {
            width: 64,
            cols: 4,
            unroll: 16,
            activation: GemvActivation::Vec4,
            rows: GemvRows::new(2).unwrap(),
            depth: LoadDepth::new(2).unwrap(),
        },
    ];
    let ns_cases: &[&[usize]] = &[&[24, 12], &[24, 16, 8], &[24, 16, 12, 8]];

    for (format, k) in [(WeightFormat::Q8_0, 64usize), (WeightFormat::Q4_K, 256)] {
        let act = exact_values(k, 77);
        for schedule in schedules {
            for ns in ns_cases {
                let s_count = ns.len();
                let weight_words: Vec<Vec<u32>> = ns
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| packed_weight_words(format, n, k, 400 + i as u64))
                    .collect();
                let biases: Vec<Option<Vec<f32>>> = ns
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| (i % 2 == 0).then(|| exact_values(n, 500 + i as u64)))
                    .collect();
                let epilogues: Vec<Option<Epilogue>> = ns
                    .iter()
                    .zip(&biases)
                    .map(|(&n, b)| {
                        b.as_ref()
                            .map(|_| bias_epilogue(n, Some(BufferStorage::bf16_packed())))
                    })
                    .collect();

                let spec = SiblingGemvSpec {
                    weights: SiblingGemvWeights::Packed(format),
                    schedule,
                    k,
                    mode: SiblingGemvMode::Separate {
                        ns: ns.to_vec(),
                        epilogues: epilogues.clone(),
                    },
                    prologue: None,
                };
                let req = KernelRequest::Contraction(ContractionSpec::SiblingGemv(spec.clone()));
                let generated = generate(&req, &caps, &limits).unwrap();
                generated
                    .body
                    .verify()
                    .expect("packed Separate SiblingGemv verifies");

                let mut buffers = vec![Buffer::from_f32s(&act)];
                for words in &weight_words {
                    buffers.push(Buffer::from_u32s(words));
                }
                for b in biases.iter().flatten() {
                    buffers.push(dense_buffer(BufferStorage::bf16_packed(), b));
                }
                buffers.push(Buffer::from_u32s(&spec.metadata()));
                let out_start = buffers.len();
                for &n in &ns[1..] {
                    buffers.push(Buffer::from_f32s(&vec![-999.0; n]));
                }
                buffers.push(Buffer::from_f32s(&vec![-999.0; ns[0]]));

                run(
                    &generated.body,
                    workgroups_covering(&generated.body, spec.grid_threads().unwrap()),
                    &mut buffers,
                )
                .unwrap();

                for s in 0..s_count {
                    let got_idx = if s == 0 {
                        out_start + (s_count - 1)
                    } else {
                        out_start + (s - 1)
                    };
                    let got = buffers[got_idx].to_f32s().unwrap();

                    let single_req =
                        KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
                            format,
                            rows: PackedRows::Blocks,
                            schedule,
                            epilogue: epilogues[s].clone(),
                            grid: [schedule.grid_threads(1, 1, ns[s]) as u32, 1, 1],
                            meta: vec![k as u32, ns[s] as u32],
                            precision: poot_graph_ir::OperandPrecision::Exact,
                            activation_stored: None,
                            broadcast_activation: false,
                            prologue: None,
                        }));
                    let single = generate(&single_req, &caps, &limits).unwrap().body;
                    let mut sbuf =
                        vec![Buffer::from_f32s(&act), Buffer::from_u32s(&weight_words[s])];
                    if let Some(bvals) = &biases[s] {
                        sbuf.push(dense_buffer(BufferStorage::bf16_packed(), bvals));
                    }
                    sbuf.push(Buffer::from_u32s(&[k as u32, ns[s] as u32]));
                    sbuf.push(Buffer::from_f32s(&vec![0.0; ns[s]]));
                    let out_pos = sbuf.len() - 1;
                    run(
                        &single,
                        workgroups_covering(&single, schedule.grid_threads(1, 1, ns[s])),
                        &mut sbuf,
                    )
                    .unwrap();
                    let want = sbuf[out_pos].to_f32s().unwrap();
                    assert_bits_eq(
                        &format!("packed Separate {format:?} s={s}/{s_count} {schedule:?}"),
                        &got,
                        &want,
                    );
                }
            }
        }
    }
}

/// SC-001 (KIR interpreter, `Combined`): co-located 2-way SwiGLU, biased SwiGLU, and 3-way combined sibling GEMVs
/// over dense (`F32`, `BF16`) and packed (`Q8_0`, `Q4_K`) weights match standalone sibling GEMVs + combined
/// epilogue bit for bit across `rows = 1, 2` and `depth = 1, 2`.
#[test]
fn combined_dense_and_packed_sibling_gemv_matches_single_gemvs_to_bits() {
    let caps = DeviceCaps::rocm_default();
    let limits = test_limits();
    let silu = |x: f32| x / ((-x).exp() + 1.0);

    let schedules = [
        Schedule::Gemv {
            width: 64,
            cols: 4,
            unroll: 4,
            activation: GemvActivation::Scalar,
            rows: GemvRows::new(1).unwrap(),
            depth: LoadDepth::new(1).unwrap(),
        },
        Schedule::Gemv {
            width: 64,
            cols: 4,
            unroll: 4,
            activation: GemvActivation::Vec4,
            rows: GemvRows::new(2).unwrap(),
            depth: LoadDepth::new(2).unwrap(),
        },
    ];

    let (k, n) = (36usize, 20usize);
    let act = exact_values(k, 41);
    for storage in [BufferStorage::f32(), BufferStorage::bf16_packed()] {
        let w0 = exact_values(n * k, 42);
        let w1 = exact_values(n * k, 43);
        let w2 = exact_values(n * k, 44);
        let b0 = exact_values(n, 45);
        let b1 = exact_values(n, 46);

        for schedule in schedules {
            let run_single = |w: &[f32]| -> Vec<f32> {
                let single_req = KernelRequest::Contraction(ContractionSpec::DenseGemv {
                    weight: storage,
                    schedule,
                    k,
                    n,
                    epilogue: None,
                    prologue: None,
                });
                let single = generate(&single_req, &caps, &limits).unwrap().body;
                let mut bufs = [
                    Buffer::from_f32s(&act),
                    dense_buffer(storage, w),
                    Buffer::from_u32s(&[k as u32, n as u32]),
                    Buffer::from_f32s(&vec![0.0; n]),
                ];
                run(
                    &single,
                    workgroups_covering(&single, schedule.grid_threads(1, 1, n)),
                    &mut bufs,
                )
                .unwrap();
                bufs[3].to_f32s().unwrap()
            };
            let s0 = run_single(&w0);
            let s1 = run_single(&w1);
            let s2 = run_single(&w2);

            // 1. 2-way SwiGLU
            let spec_swi = SiblingGemvSpec {
                weights: SiblingGemvWeights::Dense(storage),
                schedule,
                k,
                mode: SiblingGemvMode::Combined {
                    siblings: 2,
                    n,
                    epilogue: swiglu_combined_epilogue(n),
                },
                prologue: None,
            };
            let req_swi =
                KernelRequest::Contraction(ContractionSpec::SiblingGemv(spec_swi.clone()));
            assert_eq!(req_swi.side_writes(), 0);
            let gen_swi = generate(&req_swi, &caps, &limits).unwrap();
            gen_swi.body.verify().unwrap();
            let mut bufs_swi = [
                Buffer::from_f32s(&act),
                dense_buffer(storage, &w0),
                dense_buffer(storage, &w1),
                Buffer::from_u32s(&spec_swi.metadata()),
                Buffer::from_f32s(&vec![0.0; n]),
            ];
            run(
                &gen_swi.body,
                workgroups_covering(&gen_swi.body, spec_swi.grid_threads().unwrap()),
                &mut bufs_swi,
            )
            .unwrap();
            let want_swi: Vec<f32> = s0.iter().zip(&s1).map(|(&g, &u)| silu(g) * u).collect();
            assert_bits_eq(
                &format!("dense Combined SwiGLU {storage:?} {schedule:?}"),
                &bufs_swi[4].to_f32s().unwrap(),
                &want_swi,
            );

            // 2. 2-way biased SwiGLU (BF16 leaves)
            let spec_bias = SiblingGemvSpec {
                weights: SiblingGemvWeights::Dense(storage),
                schedule,
                k,
                mode: SiblingGemvMode::Combined {
                    siblings: 2,
                    n,
                    epilogue: biased_swiglu_combined_epilogue(n),
                },
                prologue: None,
            };
            let gen_bias = generate(
                &KernelRequest::Contraction(ContractionSpec::SiblingGemv(spec_bias.clone())),
                &caps,
                &limits,
            )
            .unwrap();
            gen_bias.body.verify().unwrap();
            let mut bufs_bias = [
                Buffer::from_f32s(&act),
                dense_buffer(storage, &w0),
                dense_buffer(storage, &w1),
                dense_buffer(BufferStorage::bf16_packed(), &b0),
                dense_buffer(BufferStorage::bf16_packed(), &b1),
                Buffer::from_u32s(&spec_bias.metadata()),
                Buffer::from_f32s(&vec![0.0; n]),
            ];
            run(
                &gen_bias.body,
                workgroups_covering(&gen_bias.body, spec_bias.grid_threads().unwrap()),
                &mut bufs_bias,
            )
            .unwrap();
            let want_bias: Vec<f32> = (0..n)
                .map(|i| silu(s0[i] + b0[i]) * (s1[i] + b1[i]))
                .collect();
            assert_bits_eq(
                &format!("dense Combined biased SwiGLU {storage:?} {schedule:?}"),
                &bufs_bias[6].to_f32s().unwrap(),
                &want_bias,
            );

            // 3. 3-way combined DAG
            let spec_3 = SiblingGemvSpec {
                weights: SiblingGemvWeights::Dense(storage),
                schedule,
                k,
                mode: SiblingGemvMode::Combined {
                    siblings: 3,
                    n,
                    epilogue: three_way_combined_epilogue(n),
                },
                prologue: None,
            };
            let gen_3 = generate(
                &KernelRequest::Contraction(ContractionSpec::SiblingGemv(spec_3.clone())),
                &caps,
                &limits,
            )
            .unwrap();
            gen_3.body.verify().unwrap();
            let mut bufs_3 = [
                Buffer::from_f32s(&act),
                dense_buffer(storage, &w0),
                dense_buffer(storage, &w1),
                dense_buffer(storage, &w2),
                Buffer::from_u32s(&spec_3.metadata()),
                Buffer::from_f32s(&vec![0.0; n]),
            ];
            run(
                &gen_3.body,
                workgroups_covering(&gen_3.body, spec_3.grid_threads().unwrap()),
                &mut bufs_3,
            )
            .unwrap();
            let want_3: Vec<f32> = (0..n).map(|i| silu(s0[i]) * s1[i] + s2[i]).collect();
            assert_bits_eq(
                &format!("dense Combined 3-way {storage:?} {schedule:?}"),
                &bufs_3[5].to_f32s().unwrap(),
                &want_3,
            );
        }
    }

    // Packed Combined SwiGLU on Q8_0 and Q4_K with distinct weights per sibling.
    let packed_schedule = Schedule::Gemv {
        width: 64,
        cols: 4,
        unroll: 16,
        activation: GemvActivation::Vec4,
        rows: GemvRows::new(1).unwrap(),
        depth: LoadDepth::new(1).unwrap(),
    };
    for (format, pk) in [(WeightFormat::Q8_0, 64usize), (WeightFormat::Q4_K, 256)] {
        let out_n = 16usize;
        let pact = exact_values(pk, 91);
        let words0 = packed_weight_words(format, out_n, pk, 601);
        let words1 = packed_weight_words(format, out_n, pk, 602);
        let spec = SiblingGemvSpec {
            weights: SiblingGemvWeights::Packed(format),
            schedule: packed_schedule,
            k: pk,
            mode: SiblingGemvMode::Combined {
                siblings: 2,
                n: out_n,
                epilogue: swiglu_combined_epilogue(out_n),
            },
            prologue: None,
        };
        let generated = generate(
            &KernelRequest::Contraction(ContractionSpec::SiblingGemv(spec.clone())),
            &caps,
            &limits,
        )
        .unwrap();
        generated.body.verify().unwrap();
        let mut bufs = [
            Buffer::from_f32s(&pact),
            Buffer::from_u32s(&words0),
            Buffer::from_u32s(&words1),
            Buffer::from_u32s(&spec.metadata()),
            Buffer::from_f32s(&vec![0.0; out_n]),
        ];
        run(
            &generated.body,
            workgroups_covering(&generated.body, spec.grid_threads().unwrap()),
            &mut bufs,
        )
        .unwrap();
        let got = bufs[4].to_f32s().unwrap();

        let run_packed_single = |words: &[u32]| -> Vec<f32> {
            let single_req =
                KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
                    format,
                    rows: PackedRows::Blocks,
                    schedule: packed_schedule,
                    epilogue: None,
                    grid: [packed_schedule.grid_threads(1, 1, out_n) as u32, 1, 1],
                    meta: vec![pk as u32, out_n as u32],
                    precision: poot_graph_ir::OperandPrecision::Exact,
                    activation_stored: None,
                    broadcast_activation: false,
                    prologue: None,
                }));
            let single = generate(&single_req, &caps, &limits).unwrap().body;
            let mut sbuf = [
                Buffer::from_f32s(&pact),
                Buffer::from_u32s(words),
                Buffer::from_u32s(&[pk as u32, out_n as u32]),
                Buffer::from_f32s(&vec![0.0; out_n]),
            ];
            run(
                &single,
                workgroups_covering(&single, packed_schedule.grid_threads(1, 1, out_n)),
                &mut sbuf,
            )
            .unwrap();
            sbuf[3].to_f32s().unwrap()
        };
        let ref0 = run_packed_single(&words0);
        let ref1 = run_packed_single(&words1);
        let want_bits: Vec<f32> = ref0.iter().zip(&ref1).map(|(&g, &u)| silu(g) * u).collect();
        assert_bits_eq(
            &format!("packed Combined {format:?} vs single"),
            &got,
            &want_bits,
        );
    }
}

/// SC-001 (SPIR-V & NVPTX codegen + 32-bit index narrowing): real Qwen3-0.6B (`1024 -> [2048,1024,1024]` and
/// `3072`) and Qwen3-4B (`2560 -> [4096,1024,1024]` and `9728`) `Separate` and `Combined` `SiblingGemv` kernels
/// validate through `SpirvVulkan` (`spirv-val`) and compile to `Nvptx` under narrowed 32-bit `IndexWidth::U32`.
#[test]
fn sibling_gemv_compiles_to_valid_spirv_and_narrowed_nvptx_at_real_qwen_dimensions() {
    poot_test_util::toolchain::require_tools(&["llc"]);
    if std::env::var_os("POOT_REQUIRE_PTX").is_none() {
        poot_test_util::toolchain::require_tools(&["spirv-val"]);
    }
    let has_spirv_val = crate::unit_helpers::which("spirv-val");
    if !has_spirv_val {
        poot_test_util::skip_report("poot-kernelgen", &"spirv-val not on PATH");
    }

    let spirv_caps = poot_test_util::device_caps::default_caps_for(Backend::SpirvVulkan);
    let nvptx_caps = poot_test_util::device_caps::default_caps_for(Backend::Nvptx);
    let limits = test_limits();
    let schedule_dense = Schedule::Gemv {
        width: 256,
        cols: 4,
        unroll: 4,
        activation: GemvActivation::Vec4,
        rows: GemvRows::new(2).unwrap(),
        depth: LoadDepth::new(2).unwrap(),
    };
    let schedule_r1_d1 = Schedule::Gemv {
        width: 256,
        cols: 4,
        unroll: 4,
        activation: GemvActivation::Vec4,
        rows: GemvRows::new(1).unwrap(),
        depth: LoadDepth::new(1).unwrap(),
    };
    let schedule_packed = Schedule::Gemv {
        width: 256,
        cols: 4,
        unroll: 16,
        activation: GemvActivation::Vec4,
        rows: GemvRows::new(1).unwrap(),
        depth: LoadDepth::new(1).unwrap(),
    };

    let validate_spirv = |name: &str, body: &poot_kernel_ir::Body| {
        let dir = std::env::temp_dir()
            .join("poot-kernelgen-unit-test")
            .join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let spv_path =
            poot_codegen::artifact_path(&dir, name, poot_codegen::CodegenTarget::SpirvVulkan);
        poot_codegen::compile(body, poot_codegen::CodegenTarget::SpirvVulkan, &spv_path)
            .unwrap_or_else(|e| panic!("{name}: SpirvVulkan compile failed: {e}"));
        if has_spirv_val {
            for env in ["vulkan1.2", "vulkan1.3"] {
                let mut cmd = std::process::Command::new("spirv-val");
                if env == "vulkan1.2" {
                    cmd.arg("--relax-block-layout");
                }
                let out = cmd
                    .arg("--target-env")
                    .arg(env)
                    .arg(&spv_path)
                    .output()
                    .expect("execute spirv-val");
                assert!(
                    out.status.success(),
                    "{name}: spirv-val (--target-env {env}) failed:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
    };

    let requests = [
        (
            "qwen3_0_6b_bf16_qkv_sep",
            KernelRequest::Contraction(ContractionSpec::SiblingGemv(SiblingGemvSpec {
                weights: SiblingGemvWeights::Dense(BufferStorage::bf16_packed()),
                schedule: schedule_dense,
                k: 1024,
                mode: SiblingGemvMode::Separate {
                    ns: vec![2048, 1024, 1024],
                    epilogues: vec![None, None, None],
                },
                prologue: None,
            })),
        ),
        (
            "qwen3_0_6b_bf16_gate_up_comb",
            KernelRequest::Contraction(ContractionSpec::SiblingGemv(SiblingGemvSpec {
                weights: SiblingGemvWeights::Dense(BufferStorage::bf16_packed()),
                schedule: schedule_dense,
                k: 1024,
                mode: SiblingGemvMode::Combined {
                    siblings: 2,
                    n: 3072,
                    epilogue: swiglu_combined_epilogue(3072),
                },
                prologue: None,
            })),
        ),
        (
            "qwen3_4b_q4k_qkv_sep",
            KernelRequest::Contraction(ContractionSpec::SiblingGemv(SiblingGemvSpec {
                weights: SiblingGemvWeights::Packed(WeightFormat::Q4_K),
                schedule: schedule_packed,
                k: 2560,
                mode: SiblingGemvMode::Separate {
                    ns: vec![4096, 1024, 1024],
                    epilogues: vec![None, None, None],
                },
                prologue: None,
            })),
        ),
        (
            "qwen3_4b_q4k_gate_up_comb",
            KernelRequest::Contraction(ContractionSpec::SiblingGemv(SiblingGemvSpec {
                weights: SiblingGemvWeights::Packed(WeightFormat::Q4_K),
                schedule: schedule_packed,
                k: 2560,
                mode: SiblingGemvMode::Combined {
                    siblings: 2,
                    n: 9728,
                    epilogue: swiglu_combined_epilogue(9728),
                },
                prologue: None,
            })),
        ),
    ];

    for (name, req) in &requests {
        // 1. SPIR-V compilation + spirv-val validation (vulkan1.2 relax-block-layout & vulkan1.3).
        let gen_spv = generate(req, &spirv_caps, &limits).unwrap();
        let spv_handle = crate::unit_helpers::spv(&gen_spv.body, name);
        assert!(crate::unit_helpers::spirv_word_count(&spv_handle) > 0);
        validate_spirv(name, &gen_spv.body);

        // 2. NVPTX compilation after 32-bit index narrowing using `index_bound(req)`.
        let bound = index_bound(req).expect("SiblingGemv declares an exact index bound");
        assert!(bound.fits_u32(16_000_000));
        let gen_ptx = generate(req, &nvptx_caps, &limits).unwrap();
        let mut narrowed = gen_ptx.body;
        narrowed.name = (*name).to_owned();
        narrowed.index_width = IndexWidth::U32(bound);
        let ptx_text = crate::unit_helpers::ptx(&narrowed, name);
        assert!(
            ptx_text.contains(".visible .entry"),
            "{name}: expected PTX entry in output"
        );
        // Count virtual PTX registers declared in the entry for visibility.
        let reg_lines: Vec<&str> = ptx_text
            .lines()
            .map(str::trim)
            .filter(|l| l.starts_with(".reg "))
            .collect();
        eprintln!("{name} PTX .reg declarations: {reg_lines:?}");
    }

    // Additional Separate fanouts (2-, 4-, and 6-way with subsets of epilogues and depth 1/2)
    // guarding against multi-exit structurization bugs in spirv-val.
    let extra_spirv_cases = [
        (
            "sep_2way_r1_d1",
            KernelRequest::Contraction(ContractionSpec::SiblingGemv(SiblingGemvSpec {
                weights: SiblingGemvWeights::Dense(BufferStorage::bf16_packed()),
                schedule: schedule_r1_d1,
                k: 1024,
                mode: SiblingGemvMode::Separate {
                    ns: vec![2048, 1024],
                    epilogues: vec![None, None],
                },
                prologue: None,
            })),
        ),
        (
            "qwen3_8_27b_gdn_4way_r1_d1",
            KernelRequest::Contraction(ContractionSpec::SiblingGemv(SiblingGemvSpec {
                weights: SiblingGemvWeights::Packed(WeightFormat::Q4_K),
                schedule: schedule_packed,
                k: 5120,
                mode: SiblingGemvMode::Separate {
                    ns: vec![4096, 4096, 32, 32],
                    epilogues: vec![None, None, None, None],
                },
                prologue: None,
            })),
        ),
        (
            "sep_6way_epilogues_r1_d1",
            KernelRequest::Contraction(ContractionSpec::SiblingGemv(SiblingGemvSpec {
                weights: SiblingGemvWeights::Dense(BufferStorage::bf16_packed()),
                schedule: schedule_r1_d1,
                k: 1024,
                mode: SiblingGemvMode::Separate {
                    ns: vec![512, 256, 256, 128, 128, 64],
                    epilogues: vec![
                        Some(bias_epilogue(512, Some(BufferStorage::bf16_packed()))),
                        None,
                        Some(bias_epilogue(256, None)),
                        None,
                        Some(bias_epilogue(128, Some(BufferStorage::bf16_packed()))),
                        None,
                    ],
                },
                prologue: None,
            })),
        ),
        (
            "sep_6way_epilogues_r2_d2",
            KernelRequest::Contraction(ContractionSpec::SiblingGemv(SiblingGemvSpec {
                weights: SiblingGemvWeights::Dense(BufferStorage::bf16_packed()),
                schedule: schedule_dense,
                k: 1024,
                mode: SiblingGemvMode::Separate {
                    ns: vec![512, 256, 256, 128, 128, 64],
                    epilogues: vec![
                        Some(bias_epilogue(512, Some(BufferStorage::bf16_packed()))),
                        None,
                        Some(bias_epilogue(256, None)),
                        None,
                        Some(bias_epilogue(128, Some(BufferStorage::bf16_packed()))),
                        None,
                    ],
                },
                prologue: None,
            })),
        ),
    ];

    for (name, req) in &extra_spirv_cases {
        let gen_spv = generate(req, &spirv_caps, &limits).unwrap();
        let spv_handle = crate::unit_helpers::spv(&gen_spv.body, name);
        assert!(crate::unit_helpers::spirv_word_count(&spv_handle) > 0);
        validate_spirv(name, &gen_spv.body);
    }
}
