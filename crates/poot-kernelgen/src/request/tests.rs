use crate::fused::{LeafId, RowValue, StepId};
use crate::{EpilogueInput, EpilogueLeaf, EpilogueStep, FloatOp, FusedScalarOp};
use std::num::NonZeroUsize;

use super::*;
use crate::error::BodyResource;

/// Limits no fixture here comes near, so the rows below test what they name and not the cap.
fn roomy() -> BodyLimits {
    BodyLimits {
        max_instructions: NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: NonZeroUsize::new(1 << 16).unwrap(),
    }
}

/// Card 727: a request's display label is built from typed names, never from its `Debug`
/// text. The dense Gemv names its storage, layout, launch and `K x N`; another contraction its form; any
/// other request its family. Mutation: label every contraction but the dense Gemv `"contraction"`; the
/// serial row goes red (`left: "contraction"`, `right: "contraction:serial"`).
#[test]
fn display_labels_name_the_family_form_and_dense_gemv_shape() {
    let fold = Fold {
        numel: 6,
        two_d: false,
        width: 256,
    };
    let cases = [
        (
            KernelRequest::Contraction(ContractionSpec::DenseGemv {
                weight: BufferStorage::bf16_packed(),
                schedule: Schedule::Gemv {
                    width: 256,
                    cols: 4,
                    unroll: 4,
                    activation: crate::GemvActivation::Scalar,
                    rows: crate::GemvRows::ONE,
                    depth: crate::LoadDepth::ONE,
                },
                k: 896,
                n: 4864,
                epilogue: None,
                prologue: None,
            }),
            format!(
                "contraction:dense_gemv:{}:w256c4u4:896x4864",
                BufferStorage::bf16_packed()
            ),
        ),
        (
            KernelRequest::Contraction(ContractionSpec::Serial {
                dt: Ty::F32,
                epilogue: None,
                shapes: MatmulShapes {
                    out_shape: vec![2, 3],
                    a_shape: vec![2, 4],
                    b_shape: vec![4, 3],
                },
                fold,
            }),
            "contraction:serial".to_string(),
        ),
        (
            KernelRequest::Contraction(ContractionSpec::AttnScoresVGemv {
                cap: 8,
                d: 4,
                width: 128,
                numel: 4,
            }),
            "contraction:attn_scores_v_gemv".to_string(),
        ),
        (
            KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
                format: poot_quant::WeightFormat::Q5_K,
                rows: PackedRows::Blocks,
                schedule: Schedule::Gemv {
                    width: 128,
                    cols: 2,
                    unroll: 1,
                    activation: crate::GemvActivation::Scalar,
                    rows: crate::GemvRows::ONE,
                    depth: crate::LoadDepth::ONE,
                },
                epilogue: None,
                grid: [64, 1, 1],
                meta: vec![5120, 17408],
                precision: poot_graph_ir::OperandPrecision::Exact,
                activation_stored: None,
                broadcast_activation: false,
                prologue: None,
            })),
            "contraction:packed:Q5_K:Blocks:w128c2u1:5120x17408".to_string(),
        ),
        (
            KernelRequest::Cast(CastSpec::F32ToBf16 { numel: 4 }, Workgroup::Narrow),
            "cast".to_string(),
        ),
        (
            dense_unary(FusedScalarOp::Unary(UnOp::Neg), 4),
            "pointwise".to_string(),
        ),
        (
            KernelRequest::TopK(TopKSpec {
                e: 8,
                k: 2,
                numel: 2,
                workgroup: Workgroup::Narrow,
            }),
            "topk".to_string(),
        ),
        (
            KernelRequest::ExpertGroup(ExpertGroupSpec {
                experts: 8,
                block: 16,
                stage: ExpertGroupStage::Single,
            }),
            "expert_group".to_string(),
        ),
    ];
    for (request, want) in cases {
        assert_eq!(request.display_label(), want, "{request:?}");
    }
}

/// Card 636 SC-002 (dkernel B1): the decode `scores @ V` GEMV launches one workgroup of `width` lanes
/// per OUTPUT ELEMENT, and the output holds `batch * n` elements, so the request carries `numel =
/// n * batch` and the grid is derived from it, not from `n` alone. Mutation: derive the grid from
/// `d` (the per-row width) instead of `numel`; a batch of 3 launches a third of the workgroups and
/// this row goes red.
#[test]
fn the_attn_gemv_grid_covers_every_output_row_of_the_batch() {
    let (d, batch, width) = (32usize, 3usize, 128usize);
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let generated = generate(
        &KernelRequest::Contraction(ContractionSpec::AttnScoresVGemv {
            cap: 64,
            d,
            width,
            numel: d * batch,
        }),
        &caps,
        &roomy(),
    )
    .expect("the attention GEMV is stateable on SPIR-V");
    assert_eq!(
        generated.launch.grid,
        [(d * batch * width) as u32, 1, 1],
        "one {width}-lane workgroup per output element of all {batch} rows, not per column"
    );
    assert_eq!(generated.launch.meta, None);
}

/// A one-dispatch [`ContractionSpec::DenseTiled`] of `m` rows over an `[N, K]` (or `[K, N]`) `weight`, the
/// tiling the planner would choose on `caps` and every tile on the X grid (the shapes here are small).
fn dense_tiled(
    weight: DenseTiledWeight,
    (m, k, n): (usize, usize, usize),
    epilogue: Option<Epilogue>,
    caps: &DeviceCaps,
) -> ContractionSpec {
    let tiling = crate::RegisterTiling::choose(
        crate::TiledShape {
            blocks: 1,
            m_per_block: m,
            out_per_block: n,
            k,
            layout: weight.layout(),
            rows: crate::TiledRows::Dense,
            narrowed: None,
            weight: crate::StagedWeight::Dense {
                bits: weight.bits(),
            },
            activation_stored: None,
        },
        caps,
    );
    let (tile_rows, tile_cols) = tiling.output_tile();
    let tiles = m.div_ceil(tile_rows) * n.div_ceil(tile_cols);
    let lanes = tiling.workgroup_lanes();
    ContractionSpec::DenseTiled(DenseTiledContraction {
        weight,
        schedule: tiling.schedule(),
        epilogue,
        grid: [(tiles * lanes) as u32, 1, 1],
        meta: vec![k as u32, n as u32, m as u32, tiles as u32, 0],
        precision: poot_graph_ir::OperandPrecision::Exact,
        activation_stored: None,
    })
}

/// Finite BF16 bit patterns (both signs, exponents around zero) from a fixed xorshift stream.
fn finite_bf16_bits(count: usize, seed: u64) -> Vec<u16> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let bits = (state >> 32) as u16;
            let exponent = 0x70 + ((bits >> 7) & 0xff) % 0x18;
            (bits & 0x8000) | (exponent << 7) | (bits & 0x7f)
        })
        .collect()
}

/// Run `request` in the KIR interpreter over `[activation, weight, leaf, meta.., out]` and return `out`.
fn interpret_with_leaf(
    request: &KernelRequest,
    weight: poot_kernel_ir::interp::Buffer,
    activation: &[f32],
    leaf: poot_kernel_ir::interp::Buffer,
    out_len: usize,
) -> Vec<f32> {
    use poot_kernel_ir::interp::{Buffer, run};
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let generated = generate(request, &caps, &roomy()).expect("stateable");
    let workgroup = generated.body.workgroup_size;
    let workgroups =
        std::array::from_fn(|axis| generated.launch.grid[axis].div_ceil(workgroup[axis]));
    let mut buffers = vec![Buffer::from_f32s(activation), weight, leaf];
    buffers.extend(generated.launch.meta.as_deref().map(Buffer::from_u32s));
    buffers.push(Buffer::from_f32s(&vec![0.0; out_len]));
    run(&generated.body, workgroups, &mut buffers).expect("interpreter");
    buffers.last().unwrap().to_f32s().unwrap()
}

/// A bias stored BF16 and widened by a `Cast` step reads, through the packed lane of every epilogue body (the
/// decode GEMV, the one-thread-per-output dense kernel and the `[K, N]` generated kernel), to the bit what the
/// same bias reads from an f32 buffer holding its widened values. The bias is odd-sized, so the last packed word
/// carries one element and a zero pad. Mutation: in `Epilogue::leaf_param` declare a packed leaf as an f32
/// slice; the three bodies stop verifying (or read the wrong words).
#[test]
fn epilogue_bodies_read_a_packed_bf16_bias_as_its_widened_values() {
    use poot_kernel_ir::interp::Buffer;
    let (k, n) = (6usize, 5usize);
    let bias_bits = finite_bf16_bits(n, 11);
    let widened: Vec<f32> = bias_bits
        .iter()
        .map(|&b| f32::from_bits(u32::from(b) << 16))
        .collect();
    let words: Vec<u32> = bias_bits
        .chunks(2)
        .map(|pair| u32::from(pair[0]) | (u32::from(pair.get(1).copied().unwrap_or(0)) << 16))
        .collect();
    let weight_values: Vec<f32> = (0..n * k).map(|i| ((i % 7) as f32) * 0.25 - 0.5).collect();
    let activation: Vec<f32> = (0..k).map(|i| (i as f32) * 0.5 - 1.0).collect();
    // `head + bias`, the bias read through `lane`: a Widen step over a packed leaf, or the f32 leaf itself.
    let epilogue = |storage: Option<BufferStorage>| match storage {
        Some(_) => Epilogue {
            dt: Ty::F32,
            out_shape: vec![1, n],
            leaves: vec![EpilogueLeaf {
                shape: vec![n],
                storage,
            }],
            steps: vec![
                EpilogueStep {
                    op: FloatOp::new(FusedScalarOp::Widen).expect("an f32 op"),
                    inputs: vec![EpilogueInput::Leaf(0)],
                },
                EpilogueStep {
                    op: FloatOp::new(FusedScalarOp::Binary(BinOp::Add)).expect("an f32 op"),
                    inputs: vec![EpilogueInput::Head, EpilogueInput::Step(0)],
                },
            ],
            output: EpilogueInput::Step(1),
        },
        None => Epilogue {
            dt: Ty::F32,
            out_shape: vec![1, n],
            leaves: vec![EpilogueLeaf {
                shape: vec![n],
                storage: None,
            }],
            steps: vec![EpilogueStep {
                op: FloatOp::new(FusedScalarOp::Binary(BinOp::Add)).expect("an f32 op"),
                inputs: vec![EpilogueInput::Head, EpilogueInput::Leaf(0)],
            }],
            output: EpilogueInput::Step(0),
        },
    };
    let shapes = |b_shape: Vec<usize>| MatmulShapes {
        out_shape: vec![1, n],
        a_shape: vec![1, k],
        b_shape,
    };
    let fold = Fold {
        numel: n,
        two_d: false,
        width: 64,
    };
    let bodies = |storage: Option<BufferStorage>| {
        [
            (
                ContractionSpec::DenseGemv {
                    weight: BufferStorage::f32(),
                    schedule: Schedule::Gemv {
                        width: 16,
                        cols: 2,
                        unroll: 2,
                        activation: crate::GemvActivation::Scalar,
                        rows: crate::GemvRows::ONE,
                        depth: crate::LoadDepth::ONE,
                    },
                    k,
                    n,
                    epilogue: Some(epilogue(storage)),
                    prologue: None,
                },
                weight_values.clone(),
            ),
            (
                dense_tiled(
                    DenseTiledWeight::Nk(BufferStorage::f32()),
                    (1, k, n),
                    Some(epilogue(storage)),
                    &poot_test_util::device_caps::wgpu_rdna3_igpu(),
                ),
                weight_values.clone(),
            ),
            (
                ContractionSpec::Serial {
                    dt: Ty::F32,
                    epilogue: Some(epilogue(storage)),
                    shapes: shapes(vec![k, n]),
                    fold,
                },
                // the same weight, `[K, N]`
                (0..k * n)
                    .map(|i| weight_values[(i % n) * k + i / n])
                    .collect(),
            ),
        ]
    };
    let packed = bodies(Some(BufferStorage::bf16_packed()));
    let wide = bodies(None);
    for ((packed_spec, weight), (wide_spec, _)) in packed.iter().zip(&wide) {
        let name = packed_spec_name(packed_spec);
        let got = interpret_with_leaf(
            &KernelRequest::Contraction(packed_spec.clone()),
            Buffer::from_f32s(weight),
            &activation,
            Buffer::from_u32s(&words),
            n,
        );
        let want = interpret_with_leaf(
            &KernelRequest::Contraction(wide_spec.clone()),
            Buffer::from_f32s(weight),
            &activation,
            Buffer::from_f32s(&widened),
            n,
        );
        let (got_bits, want_bits): (Vec<u32>, Vec<u32>) = (
            got.iter().map(|v| v.to_bits()).collect(),
            want.iter().map(|v| v.to_bits()).collect(),
        );
        assert_eq!(got_bits, want_bits, "{name}: packed BF16 bias differs");
    }
}

fn packed_spec_name(spec: &ContractionSpec) -> &'static str {
    match spec {
        ContractionSpec::DenseGemv { .. } => "dense gemv",
        ContractionSpec::DenseTiled(_) => "dense tiled",
        _ => "serial",
    }
}

/// Finite binary16 bit patterns (zero, subnormal and normal, both signs; the packed decode's admitted
/// domain excludes exponent `0x1f`) from a fixed xorshift stream, kept small enough that a K-term dot stays
/// far from f32 overflow.
fn finite_f16_bits(count: usize, seed: u64) -> Vec<u16> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let bits = (state >> 32) as u16;
            let sign = bits & 0x8000;
            let exponent = ((bits >> 10) & 0x1f) % 18;
            sign | (exponent << 10) | (bits & 0x03ff)
        })
        .collect()
}

/// Two binary16 elements per little-endian `u32` word, the last word zero-padded: the
/// `BufferStorage::f16_packed` lane exactly as the checkpoint's bytes fill it.
fn pack_f16_words(bits: &[u16]) -> Vec<u32> {
    bits.chunks(2)
        .map(|pair| u32::from(pair[0]) | (u32::from(pair.get(1).copied().unwrap_or(0)) << 16))
        .collect()
}

/// Run `request` in the KIR interpreter over `[activation, weight, out]` and return `out`.
fn interpret(
    request: &KernelRequest,
    weight: poot_kernel_ir::interp::Buffer,
    activation: &[f32],
    out_len: usize,
) -> Vec<f32> {
    use poot_kernel_ir::interp::{Buffer, run};
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let generated = generate(request, &caps, &roomy()).expect("stateable");
    let workgroup = generated.body.workgroup_size;
    let workgroups =
        std::array::from_fn(|axis| generated.launch.grid[axis].div_ceil(workgroup[axis]));
    let mut buffers = vec![Buffer::from_f32s(activation), weight];
    buffers.extend(generated.launch.meta.as_deref().map(Buffer::from_u32s));
    buffers.push(Buffer::from_f32s(&vec![0.0; out_len]));
    run(&generated.body, workgroups, &mut buffers).expect("interpreter");
    buffers.last().unwrap().to_f32s().unwrap()
}

/// Card 1007: every `DenseContraction` body (the M == 1 GEMV and the register-tiled GEMM at M = 4 and 33, with
/// an odd `K` read element by element and an even one in whole words) reads a packed-F16 `[N, K]` weight
/// to the bit what it reads from an f32 buffer holding the same weight's decoded values, and that f32 body
/// matches a host dot product. The weights are odd-sized, so the last packed word carries one element and a
/// zero pad. Mutation: in `WeightLane::read` take the half at `(1 - idx % 2) * 16` (the other element of each
/// word); the row goes red at its first shape, the GEMV.
#[test]
fn dense_contraction_bodies_read_a_packed_f16_weight_as_its_decoded_values() {
    use poot_kernel_ir::interp::Buffer;
    let f16 = BufferStorage::f16_packed();
    let f32_storage = BufferStorage::f32();
    // (m, k, n): GEMV; register-tiled (odd K read element by element, then even K in whole words).
    for (m, k, n) in [
        (1usize, 37usize, 5usize),
        (4, 37, 5),
        (33, 64, 7),
        (4, 19, 3),
    ] {
        let bits = finite_f16_bits(n * k, (m * 1000 + k * 10 + n) as u64);
        let decoded: Vec<f32> = bits
            .iter()
            .map(|&b| poot_tensor::float::f16_to_f32(b))
            .collect();
        let activation: Vec<f32> = finite_f16_bits(m * k, 7 + m as u64)
            .iter()
            .map(|&b| poot_tensor::float::f16_to_f32(b))
            .collect();
        let request = |weight: BufferStorage| {
            KernelRequest::Contraction(match (m, k) {
                (1, _) => ContractionSpec::DenseGemv {
                    weight,
                    schedule: Schedule::Gemv {
                        width: 16,
                        cols: 2,
                        unroll: 2,
                        activation: crate::GemvActivation::Scalar,
                        rows: crate::GemvRows::ONE,
                        depth: crate::LoadDepth::ONE,
                    },
                    k,
                    n,
                    epilogue: None,
                    prologue: None,
                },
                _ => dense_tiled(
                    DenseTiledWeight::Nk(weight),
                    (m, k, n),
                    None,
                    &poot_test_util::device_caps::wgpu_rdna3_igpu(),
                ),
            })
        };
        let packed = interpret(
            &request(f16),
            Buffer::from_u32s(&pack_f16_words(&bits)),
            &activation,
            m * n,
        );
        let wide = interpret(
            &request(f32_storage),
            Buffer::from_f32s(&decoded),
            &activation,
            m * n,
        );
        let packed_bits: Vec<u32> = packed.iter().map(|v| v.to_bits()).collect();
        let wide_bits: Vec<u32> = wide.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            packed_bits, wide_bits,
            "m={m} k={k} n={n}: packed F16 differs from its decoded f32 weight"
        );
        for row in 0..m {
            for col in 0..n {
                let terms = (0..k)
                    .map(|i| f64::from(activation[row * k + i]) * f64::from(decoded[col * k + i]));
                let want: f64 = terms.clone().sum();
                let scale: f64 = terms.map(f64::abs).sum::<f64>().max(1e-30);
                let got = f64::from(wide[row * n + col]);
                assert!(
                    (got - want).abs() <= 1e-5 * scale,
                    "m={m} k={k} n={n} out[{row}, {col}] = {got}, host dot {want}"
                );
            }
        }
    }
}

/// Card 1007: a dense-contraction request names the weight's storage, and a storage no generated body reads
/// (native two-byte F16, exact-I32 words) is a typed `Unsupported`, never a body that reads the buffer at the
/// wrong width. Mutation: map every non-f32 storage to the packed-F16 lane in `WeightLane::of`; this row goes
/// red.
#[test]
fn a_dense_contraction_over_an_unread_weight_storage_is_unsupported() {
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    for weight in [BufferStorage::f16(), BufferStorage::i32()] {
        let request = KernelRequest::Contraction(ContractionSpec::DenseGemv {
            weight,
            schedule: Schedule::Gemv {
                width: 16,
                cols: 2,
                unroll: 2,
                activation: crate::GemvActivation::Scalar,
                rows: crate::GemvRows::ONE,
                depth: crate::LoadDepth::ONE,
            },
            k: 8,
            n: 4,
            epilogue: None,
            prologue: None,
        });
        match generate(&request, &caps, &roomy()) {
            Err(KernelGenError::Unsupported { request, .. }) => {
                assert_eq!(request, "dense_contraction")
            }
            Err(other) => panic!("{weight}: expected Unsupported, got {other}"),
            Ok(_) => panic!("{weight}: expected Unsupported, got a generated body"),
        }
    }
}

/// `n * k` weight values in `[-1, 1)` with a nonzero contribution in every position, from a seeded xorshift.
fn weight_values(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let unit = ((s >> 40) as f32) / (1u64 << 24) as f32;
            let v = 2.0 * unit - 1.0;
            if v == 0.0 { 0.5 } else { v }
        })
        .collect()
}

/// Card 727 SC-002 (interpreter rehearsal of the device rows): the dense Gemv over an `[N, K]` weight in each
/// storage lane (f32, packed F16, packed BF16), at the admitted launches (`cols` 4 and 2 at width 256 and
/// unroll 4), a wide `cols` 64, and a narrow launch whose `unroll` does not divide `K`, equals an f64 host
/// dot product within ADR-0101 tier 2 on every output. The shapes leave a `K` tail past the last full run, an
/// `N` that is not a multiple of `cols`, and an odd `K` (packed rows that start mid-word). Mutation: in
/// `emit_partial_run` (`contraction/gemv.rs`) skip the tail runs (the `k0 < K` block), or start every lane one run late in `emit_lane_setup`; every shape with a
/// `K` tail goes red.
#[test]
fn the_dense_gemv_matches_a_host_dot_product_in_every_lane_and_launch() {
    use poot_kernel_ir::interp::Buffer;
    let launches = [(256u32, 4u32, 4u32), (256, 2, 4), (256, 64, 4), (16, 2, 3)];
    // (k, n): K tail past full runs, N not a multiple of any cols; an odd K; a K below one run.
    let shapes = [(1037usize, 70usize), (515, 33), (3, 5)];
    for (width, cols, unroll) in launches {
        for (k, n) in shapes {
            let f16_bits = finite_f16_bits(n * k, (k * 31 + n) as u64);
            let values: Vec<f32> = f16_bits
                .iter()
                .map(|&b| poot_tensor::float::f16_to_f32(b))
                .collect();
            let activation = weight_values(k, 17 + k as u64);
            for weight in [
                BufferStorage::f32(),
                BufferStorage::f16_packed(),
                BufferStorage::bf16_packed(),
            ] {
                // The stored weight and the values it holds (BF16 truncates each value's low bits).
                let (buffer, held): (Buffer, Vec<f32>) = if weight == BufferStorage::f32() {
                    (Buffer::from_f32s(&values), values.clone())
                } else if weight == BufferStorage::f16_packed() {
                    (
                        Buffer::from_u32s(&pack_f16_words(&f16_bits)),
                        values.clone(),
                    )
                } else {
                    let bits: Vec<u16> =
                        values.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
                    let held = bits
                        .iter()
                        .map(|&b| f32::from_bits(u32::from(b) << 16))
                        .collect();
                    (Buffer::from_u32s(&pack_f16_words(&bits)), held)
                };
                let request = KernelRequest::Contraction(ContractionSpec::DenseGemv {
                    weight,
                    schedule: Schedule::Gemv {
                        width,
                        cols,
                        unroll,
                        activation: crate::GemvActivation::Scalar,
                        rows: crate::GemvRows::ONE,
                        depth: crate::LoadDepth::ONE,
                    },
                    k,
                    n,
                    epilogue: None,
                    prologue: None,
                });
                let got = interpret(&request, buffer, &activation, n);
                for (col, &value) in got.iter().enumerate() {
                    let terms =
                        (0..k).map(|i| f64::from(activation[i]) * f64::from(held[col * k + i]));
                    let want: f64 = terms.clone().sum();
                    let scale: f64 = terms.map(f64::abs).sum::<f64>().max(1e-30);
                    assert!(
                        (f64::from(value) - want).abs() <= 1e-5 * scale,
                        "{weight} Gemv {{ {width}, {cols}, {unroll} }} k={k} n={n}: \
                             out[{col}] = {value}, host dot {want}"
                    );
                }
            }
        }
    }
}

fn limits(instructions: usize, locals: usize) -> BodyLimits {
    BodyLimits {
        max_instructions: NonZeroUsize::new(instructions).unwrap(),
        max_locals: NonZeroUsize::new(locals).unwrap(),
    }
}

/// Card 666 SC-002, the emission boundary: a budget of 8 instructions and 4 locals takes exactly 8
/// and 4, refuses the 9th instruction and the 5th local, and a refusal records nothing, so the
/// statements an emitter pushes after each reservation stop at the limit. Mutation: compare with `>=`
/// instead of `>` in `BodyBudget::reserve`; the exact-fit reservation is refused and this row goes
/// red. Compare with `> limit + 1`; the 9th is taken and the pushed count reaches 9.
#[test]
fn a_body_budget_takes_exactly_its_limits_and_refuses_the_next_reservation() {
    let mut budget = BodyBudget::new(limits(8, 4));
    let mut emitted = Vec::new();
    let refusal = (0..9)
        .find_map(|i| {
            let size = BodySize {
                instructions: 1,
                locals: 0,
            };
            match budget.reserve("fixture", BodyStage::Sizing, size) {
                Ok(()) => {
                    emitted.push(i);
                    None
                }
                Err(error) => Some(error),
            }
        })
        .expect("the 9th instruction is refused");
    assert_eq!(emitted.len(), 8, "exactly the limit is emitted");
    assert_eq!(
        refusal,
        KernelGenError::BodyLimit {
            generator: "fixture",
            resource: BodyResource::Instructions,
            stage: BodyStage::Sizing,
            attempted: 9,
            limit: 8,
        }
    );
    budget
        .reserve(
            "fixture",
            BodyStage::Sizing,
            BodySize {
                instructions: 0,
                locals: 4,
            },
        )
        .expect("4 locals fit exactly");
    let fifth = budget.reserve(
        "fixture",
        BodyStage::Sizing,
        BodySize {
            instructions: 0,
            locals: 1,
        },
    );
    assert_eq!(
        fifth,
        Err(KernelGenError::BodyLimit {
            generator: "fixture",
            resource: BodyResource::Locals,
            stage: BodyStage::Sizing,
            attempted: 5,
            limit: 4,
        })
    );
    assert_eq!(
        budget.reserved,
        BodySize {
            instructions: 8,
            locals: 4
        },
        "refusals leave the reserved total where it was"
    );
}

/// An f32 fused region of `steps` erf steps over one `[4]` leaf, as the planner would request it.
fn erf_chain(steps: usize) -> KernelRequest {
    let shape = vec![4usize];
    KernelRequest::Pointwise(PointwiseSpec {
        out_shape: shape.clone(),
        numel: 4,
        leaves: vec![ViewOperand {
            shape: shape.clone(),
            layout: Layout::contiguous(&shape),
        }],
        kernel: FusedKernel {
            leaf_tys: vec![crate::LeafTy::F32; 1],
            steps: (0..steps)
                .map(|s| crate::fused::ScalarStep {
                    op: crate::fused::FusedScalarOp::Erf,
                    inputs: vec![if s == 0 {
                        FusedInput::Leaf(LeafId::new(0))
                    } else {
                        FusedInput::Step(StepId::new(s - 1))
                    }],
                })
                .collect(),
            output: FusedInput::Step(StepId::new(steps - 1)),
        },
        form: PointwiseForm::Float {
            fold: Fold {
                numel: 1,
                two_d: false,
                width: 256,
            },
        },
    })
}

/// Card 666 SC-002, production seam: a real fused region through [`generate`] is refused from its
/// checked size, at the `Sizing` stage, when the cap sits one under the bound, and generates when the
/// cap equals it. The `Sizing` stage is the proof nothing was built: a generator that ran first
/// would be caught by the `Finished` measurement instead, with the built body's own count. Mutation:
/// remove the `recipe_size` reservation in `generate`; the refusal arrives at `Finished` with the
/// built body's count and the stage assertion fails.
#[test]
fn a_fused_region_over_the_body_limits_is_refused_before_generation() {
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let request = erf_chain(6);
    let bound = recipe_size(&request).expect("a pointwise request is sized from its recipe");
    let fits = generate(&request, &caps, &limits(bound.instructions, bound.locals))
        .expect("a cap equal to the bound admits the region");
    assert!(
        BodySize::of(&fits.body).instructions <= bound.instructions,
        "the bound covers the built body"
    );
    let refused = generate(
        &request,
        &caps,
        &limits(bound.instructions - 1, bound.locals),
    )
    .unwrap_err();
    assert_eq!(
        refused,
        KernelGenError::BodyLimit {
            generator: "pointwise",
            resource: BodyResource::Instructions,
            stage: BodyStage::Sizing,
            attempted: bound.instructions,
            limit: bound.instructions - 1,
        }
    );
    let refused = generate(
        &request,
        &caps,
        &limits(bound.instructions, bound.locals - 1),
    )
    .unwrap_err();
    assert!(
        matches!(
            refused,
            KernelGenError::BodyLimit {
                resource: BodyResource::Locals,
                stage: BodyStage::Sizing,
                ..
            }
        ),
        "the locals cap refuses before generation too: {refused}"
    );
}

/// A request whose size does not follow from a recipe is measured once built and refused rather than
/// returned. Mutation: drop the `Finished` reservation; the over-limit body comes back `Ok`.
#[test]
fn a_body_over_the_limits_is_refused_after_generation_when_its_request_cannot_be_sized() {
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let request = KernelRequest::TopK(TopKSpec {
        e: 8,
        k: 2,
        numel: 4,
        workgroup: Workgroup::Narrow,
    });
    assert!(recipe_size(&request).is_none());
    let built = generate(&request, &caps, &roomy()).expect("generates under roomy limits");
    let size = BodySize::of(&built.body);
    let refused =
        generate(&request, &caps, &limits(size.instructions - 1, size.locals)).unwrap_err();
    assert_eq!(
        refused,
        KernelGenError::BodyLimit {
            generator: "topk",
            resource: BodyResource::Instructions,
            stage: BodyStage::Finished,
            attempted: size.instructions,
            limit: size.instructions - 1,
        }
    );
}

// ---- POOT-1161: the AIE schedule is the ordinary body with its grid serialized -----------------------

/// The pointwise region of one F32 `op` step over `operands` dense leaves of `shape`: the request the planner
/// builds for a unary or binary equation.
fn pointwise_request(op: FusedScalarOp, shape: &[usize], operands: usize) -> KernelRequest {
    let numel = shape.iter().product();
    KernelRequest::Pointwise(PointwiseSpec {
        out_shape: shape.to_vec(),
        numel,
        leaves: (0..operands)
            .map(|_| ViewOperand {
                shape: shape.to_vec(),
                layout: Layout::contiguous(shape),
            })
            .collect(),
        kernel: FusedKernel::one_step(
            op,
            vec![LeafTy::F32; operands],
            (0..operands)
                .map(|leaf| FusedInput::Leaf(crate::fused::LeafId::new(leaf)))
                .collect(),
        ),
        form: PointwiseForm::Float {
            fold: Fold {
                numel,
                two_d: false,
                width: 256,
            },
        },
    })
}

fn dense_binary(op: BinOp, shape: &[usize]) -> KernelRequest {
    pointwise_request(FusedScalarOp::Binary(op), shape, 2)
}

fn dense_unary(op: FusedScalarOp, numel: usize) -> KernelRequest {
    pointwise_request(op, &[numel], 1)
}

/// Every op with a contract, as the request the planner builds for it.
fn admitted_requests(numel: usize) -> Vec<(AieOp, KernelRequest)> {
    let binary = [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::Div,
        BinOp::Max,
        BinOp::Ge,
    ]
    .map(|op| (AieOp::Binary(op), dense_binary(op, &[numel])));
    let unary = [
        FusedScalarOp::Unary(UnOp::Neg),
        FusedScalarOp::Recip,
        FusedScalarOp::Math(MathOp::Exp),
        FusedScalarOp::Math(MathOp::Log),
        FusedScalarOp::Math(MathOp::Sqrt),
        FusedScalarOp::Tanh,
        FusedScalarOp::Erf,
    ]
    .map(|op| (AieOp::Unary(op), dense_unary(op, numel)));
    binary.into_iter().chain(unary).collect()
}

fn aie_limits() -> crate::BodyLimits {
    crate::BodyLimits {
        max_instructions: NonZeroUsize::new(4096).unwrap(),
        max_locals: NonZeroUsize::new(256).unwrap(),
    }
}

fn f32_buffers(inputs: usize, numel: usize) -> Vec<poot_kernel_ir::interp::Buffer> {
    use poot_kernel_ir::interp::Buffer;
    let sample = |k: usize| -> Vec<f32> {
        (0..numel)
            .map(|i| 0.3 + 0.17 * ((i * (k + 3)) % 29) as f32)
            .collect()
    };
    (0..inputs)
        .map(|k| Buffer::from_f32s(&sample(k)))
        .chain([Buffer::from_f32s(&vec![f32::NAN; numel])])
        .collect()
}

/// Tier 1 on the production bodies: the AIE schedule of each admitted request, run as one thread, writes
/// exactly what the ordinary GPU body writes when run over its grid. 70 elements is not a whole number of
/// the GPU body's 64-thread workgroups, so the ordinary body's bounds guard is part of what is compared.
///
/// Mutation: in `serialized_schedule` serialize over `Grid { threads: [1, 1, 1] }`; only the first element
/// is written and the buffers differ.
#[test]
fn the_aie_schedule_computes_what_the_grid_body_computes() {
    use poot_kernel_ir::interp::run;
    const NUMEL: usize = 70;
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    for (op, request) in admitted_requests(NUMEL) {
        let inputs = if matches!(op, AieOp::Unary(_)) { 1 } else { 2 };
        let grid_body = generate(&request, &caps, &aie_limits()).unwrap();
        let [x, ..] = grid_body.launch.grid;
        let [wg, ..] = grid_body.body.workgroup_size;
        let mut want = f32_buffers(inputs, NUMEL);
        run(&grid_body.body, [x.div_ceil(wg), 1, 1], &mut want).unwrap();

        let scheduled = serialized_schedule(&request, &aie_limits()).unwrap();
        assert_eq!(scheduled.body.workgroup_size, [1, 1, 1], "{op:?}");
        let mut got = f32_buffers(inputs, NUMEL);
        run(&scheduled.body, [1, 1, 1], &mut got).unwrap();

        let out = inputs;
        assert!(
            want[out].to_f32s().unwrap().iter().all(|v| !v.is_nan()),
            "{op:?}: the grid body leaves an element unwritten"
        );
        assert_eq!(got, want, "{op:?}");
    }
}

/// The serialized body of a binary over broadcast operands, and of one over an operand and a literal, run as one
/// thread: each element is the op of the operands at its broadcast position, and each operand is accessed over its
/// own elements, a literal being no parameter. The extents are not powers of two, so the offsets are divisions.
///
/// Mutation: in `serialized_pointwise` generate every leaf at the output's shape; the body reads past an operand
/// and the run faults. Mutation: give every leaf the output's element count as its access; the access assertion
/// fails.
#[test]
fn the_aie_schedule_reads_broadcast_and_literal_operands_where_they_broadcast() {
    use poot_kernel_ir::interp::{Buffer, run};
    let operand = |shape: &[usize]| ViewOperand {
        shape: shape.to_vec(),
        layout: Layout::contiguous(shape),
    };
    let request = |leaves: Vec<ViewOperand>, second: FusedInput| {
        KernelRequest::Pointwise(PointwiseSpec {
            out_shape: vec![3, 5, 7],
            numel: 105,
            kernel: FusedKernel::one_step(
                FusedScalarOp::Binary(BinOp::Sub),
                vec![LeafTy::F32; leaves.len()],
                vec![FusedInput::Leaf(LeafId::new(0)), second],
            ),
            leaves,
            form: PointwiseForm::Float {
                fold: Fold {
                    numel: 105,
                    two_d: false,
                    width: 256,
                },
            },
        })
    };
    let a: Vec<f32> = (0..21).map(|i| 1000.0 + i as f32).collect();
    let b: Vec<f32> = (0..5).map(|i| 0.25 * i as f32).collect();
    // `a` is [3, 1, 7] and `b` is [5, 1], both broadcast into [3, 5, 7].
    let broadcast = request(
        vec![operand(&[3, 1, 7]), operand(&[5, 1])],
        FusedInput::Leaf(LeafId::new(1)),
    );
    let literal = request(vec![operand(&[3, 1, 7])], FusedInput::Lit(0.5));
    let cases = [
        (broadcast, vec![&a, &b], vec![21u64, 5, 105]),
        (literal, vec![&a], vec![21, 105]),
    ];
    for (request, inputs, accessed) in cases {
        let scheduled = serialized_schedule(&request, &aie_limits()).unwrap();
        assert_eq!(
            scheduled
                .accesses
                .iter()
                .map(|access| access.accessed)
                .collect::<Vec<_>>(),
            accessed
        );
        let mut buffers: Vec<Buffer> = inputs
            .iter()
            .map(|values| Buffer::from_f32s(values))
            .chain([Buffer::from_f32s(&[f32::NAN; 105])])
            .collect();
        run(&scheduled.body, [1, 1, 1], &mut buffers).unwrap();
        let want: Vec<f32> = (0..105)
            .map(|i| {
                let (outer, middle, inner) = (i / 35, i / 7 % 5, i % 7);
                let second = if inputs.len() == 2 { b[middle] } else { 0.5 };
                a[outer * 7 + inner] - second
            })
            .collect();
        assert_eq!(buffers[inputs.len()].to_f32s().unwrap(), want);
    }
}

/// RMSNorm over `[rows, cols]` with a `[cols]` weight, as the planner requests it for a row of `width`
/// lanes (`x * w / sqrt(mean(x^2) + 1e-5)`; the steps the graph's `rmsnorm` fuses into).
fn rmsnorm_request(rows: usize, cols: usize, width: usize) -> KernelRequest {
    use crate::fused::{RowOp, RowReduce};
    let step = |op, inputs: Vec<FusedInput>| RowOp::Pointwise { op, inputs };
    let binary = FusedScalarOp::Binary;
    let operand = |shape: &[usize]| ViewOperand {
        shape: shape.to_vec(),
        layout: Layout::contiguous(shape),
    };
    KernelRequest::Row(RowSpec::Fused {
        row_shape: vec![rows, cols],
        numel: rows * cols,
        leaves: vec![operand(&[rows, cols]), operand(&[cols])],
        kernel: RowKernel {
            n_leaves: 2,
            leaf_storage: vec![BufferStorage::f32(); 2],
            n_cols: cols,
            steps: vec![
                step(
                    binary(BinOp::Mul),
                    vec![
                        FusedInput::Leaf(LeafId::new(0)),
                        FusedInput::Leaf(LeafId::new(0)),
                    ],
                ),
                RowOp::Reduce {
                    op: RowReduce::Sum,
                    input: FusedInput::Step(StepId::new(0)),
                },
                step(
                    binary(BinOp::Mul),
                    vec![
                        FusedInput::Step(StepId::new(1)),
                        FusedInput::Lit(1.0 / cols as f32),
                    ],
                ),
                step(
                    binary(BinOp::Add),
                    vec![FusedInput::Step(StepId::new(2)), FusedInput::Lit(1e-5)],
                ),
                step(
                    FusedScalarOp::Math(MathOp::Sqrt),
                    vec![FusedInput::Step(StepId::new(3))],
                ),
                step(
                    binary(BinOp::Div),
                    vec![
                        FusedInput::Leaf(LeafId::new(0)),
                        FusedInput::Step(StepId::new(4)),
                    ],
                ),
                step(
                    binary(BinOp::Mul),
                    vec![
                        FusedInput::Step(StepId::new(5)),
                        FusedInput::Leaf(LeafId::new(1)),
                    ],
                ),
            ],
            output: RowValue::Step(StepId::new(6)),
            side_outputs: Vec::new(),
        },
        width,
        schedule: RowSchedule::SCALAR,
    })
}

/// Tier 1 on a norm: the one-lane row body the AIE schedules, run serialized as one thread, writes
/// exactly what the same body writes over its grid, and the sum it reassociates differs from the
/// 64-lane body's tree only by rounding. The row count is not a power of two and the column count is
/// not a multiple of the lane count of the cooperative body, so its strided column loop is compared too.
///
/// Mutation: in `fused_row_parallel_views` write `acc_reg` from the wrong local for `w == 1` (the
/// accumulator instead of the partial); the serialized norm disagrees with the cooperative one.
#[test]
fn the_aie_row_schedule_is_the_one_lane_body_and_agrees_with_the_cooperative_one() {
    use poot_kernel_ir::interp::{Buffer, run};
    const ROWS: usize = 5;
    const COLS: usize = 70;
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let x: Vec<f32> = (0..ROWS * COLS)
        .map(|i| ((i * 37) % 101) as f32 * 0.05 - 2.5)
        .collect();
    let w: Vec<f32> = (0..COLS).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let buffers = || {
        vec![
            Buffer::from_f32s(&x),
            Buffer::from_f32s(&w),
            Buffer::from_f32s(&vec![f32::NAN; ROWS * COLS]),
        ]
    };

    let scheduled = serialized_schedule(&rmsnorm_request(ROWS, COLS, 1), &aie_limits()).unwrap();
    assert_eq!(scheduled.body.workgroup_size, [1, 1, 1]);
    assert!(scheduled.body.workgroup_locals.is_empty());
    let mut serial = buffers();
    run(&scheduled.body, [1, 1, 1], &mut serial).unwrap();

    // The same one-lane body, over its grid of one workgroup per row.
    let grid = generate_row(&rmsnorm_request(ROWS, COLS, 1), &caps);
    let mut over_grid = buffers();
    run(&grid.body, [ROWS as u32, 1, 1], &mut over_grid).unwrap();
    assert_eq!(serial, over_grid, "serializing the grid changed the result");

    // The cooperative body: the sum is reassociated, so the result agrees to rounding only.
    let wide = generate_row(&rmsnorm_request(ROWS, COLS, 64), &caps);
    let mut cooperative = buffers();
    run(&wide.body, [ROWS as u32, 1, 1], &mut cooperative).unwrap();
    let (got, want) = (
        serial[2].to_f32s().unwrap(),
        cooperative[2].to_f32s().unwrap(),
    );
    assert!(
        got.iter().all(|v| v.is_finite()),
        "an element was left unwritten"
    );
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-5 * w.abs().max(1e-3),
            "element {i}: one lane {g}, cooperative {w}"
        );
    }
}

fn generate_row(request: &KernelRequest, caps: &DeviceCaps) -> Generated {
    generate(request, caps, &aie_limits()).unwrap()
}

/// A last-axis reduction and a gather: the serialized body writes what the ordinary body writes over
/// its grid, for a row count and a gather extent that are not workgroup multiples.
///
/// Mutation: in `serialized_movement` run the body over `KernelLaunch::flat(spec.fold.numel - 1)`; the last
/// gathered element stays unwritten.
#[test]
fn the_aie_reduction_and_gather_schedules_compute_what_the_grid_bodies_compute() {
    use poot_kernel_ir::interp::{Buffer, run};
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let (rows, cols) = (7usize, 9usize);
    let sum = |op| {
        KernelRequest::Row(RowSpec::ReduceLast {
            dt: Ty::F32,
            op,
            input: ViewOperand {
                shape: vec![rows, cols],
                layout: Layout::contiguous(&[rows, cols]),
            },
            cols,
            init_bits: if op == BinOp::Max {
                f32::NEG_INFINITY.to_bits()
            } else {
                0.0f32.to_bits()
            },
            numel: rows,
            workgroup: Workgroup::Narrow,
        })
    };
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 13) % 17) as f32 - 8.0)
        .collect();
    for op in [BinOp::Add, BinOp::Max] {
        let request = sum(op);
        let buffers = || {
            vec![
                Buffer::from_f32s(&x),
                Buffer::from_f32s(&vec![f32::NAN; rows]),
            ]
        };
        let grid = generate_row(&request, &caps);
        let mut want = buffers();
        let [threads, ..] = grid.launch.grid;
        run(
            &grid.body,
            [threads.div_ceil(grid.body.workgroup_size[0]), 1, 1],
            &mut want,
        )
        .unwrap();
        let scheduled = serialized_schedule(&request, &aie_limits()).unwrap();
        let mut got = buffers();
        run(&scheduled.body, [1, 1, 1], &mut got).unwrap();
        assert_eq!(got, want, "{op:?}");
        assert!(got[1].to_f32s().unwrap().iter().all(|v| !v.is_nan()));
    }

    // Gather rows 0..9 of a [10, 3] table by an index of 9 positions (27 elements).
    let (vocab, width, len) = (10usize, 3usize, 9usize);
    let request = KernelRequest::Movement(MovementSpec::new(
        LaneStorage::Elements { carrier: Ty::F32 },
        vec![len, width],
        MovementOp::Gather {
            in_shape: vec![vocab, width],
            axis: 0,
            index_numel: len,
        },
    ));
    let table: Vec<f32> = (0..vocab * width).map(|i| i as f32 * 0.5 - 3.0).collect();
    let ids: Vec<i32> = (0..len as i32)
        .map(|i| (i * 7 + 2) % vocab as i32)
        .collect();
    let buffers = || {
        vec![
            Buffer::from_f32s(&table),
            Buffer::from_i32s(&ids),
            Buffer::from_f32s(&vec![f32::NAN; len * width]),
        ]
    };
    let grid = generate_row(&request, &caps);
    let mut want = buffers();
    let [threads, ..] = grid.launch.grid;
    run(
        &grid.body,
        [threads.div_ceil(grid.body.workgroup_size[0]), 1, 1],
        &mut want,
    )
    .unwrap();
    let scheduled = serialized_schedule(&request, &aie_limits()).unwrap();
    assert_eq!(
        scheduled.accesses.as_ref(),
        [
            SerializedAccess {
                element: ElementKind::F32,
                writes: false,
                accessed: (vocab * width) as u64
            },
            SerializedAccess {
                element: ElementKind::I32,
                writes: false,
                accessed: len as u64
            },
            SerializedAccess {
                element: ElementKind::F32,
                writes: true,
                accessed: (len * width) as u64
            },
        ]
    );
    let mut got = buffers();
    run(&scheduled.body, [1, 1, 1], &mut got).unwrap();
    assert_eq!(got, want);
    assert!(got[2].to_f32s().unwrap().iter().all(|v| !v.is_nan()));
}

/// What the AIE row and movement schedules refuse is a typed `Unsupported`, never a body: a cooperative
/// row kernel, a norm with a step that has no derived bound (a subtraction can cancel, `exp` is a
/// pointwise contract not a row one, a `sqrt` of something that may be zero), a reduction other than
/// sum or max, a non-F32 row, a scatter movement that has no serialized schedule, and an F16 movement.
///
/// Mutation: add `BinOp::Sub` to the `Mul` arm of `row_contract`; the refusal row turns `Ok`.
#[test]
fn the_aie_row_and_gather_schedules_refuse_what_has_no_proved_bound() {
    use crate::fused::{RowOp, RowReduce};
    let unsupported = |request: &KernelRequest| match serialized_schedule(request, &aie_limits()) {
        Err(KernelGenError::Unsupported { reason, .. }) => reason,
        other => panic!("expected an unsupported refusal, got {other:?}"),
    };
    // Several lanes cooperate through workgroup memory.
    let cooperative = unsupported(&rmsnorm_request(4, 64, 64));
    assert!(cooperative.contains("one-lane"), "{cooperative}");

    // A row kernel over one leaf with a single step `op(x, x)` / `op(x)` reduced or written out.
    let kernel = |steps: Vec<RowOp>, output: RowValue| {
        KernelRequest::Row(RowSpec::Fused {
            row_shape: vec![3, 8],
            numel: 24,
            leaves: vec![ViewOperand {
                shape: vec![3, 8],
                layout: Layout::contiguous(&[3, 8]),
            }],
            kernel: RowKernel {
                n_leaves: 1,
                leaf_storage: vec![BufferStorage::f32()],
                n_cols: 8,
                steps,
                output,
                side_outputs: Vec::new(),
            },
            width: 1,
            schedule: RowSchedule::SCALAR,
        })
    };
    let leaf_pair = || {
        vec![
            FusedInput::Leaf(LeafId::new(0)),
            FusedInput::Leaf(LeafId::new(0)),
        ]
    };
    let point = |op, inputs| RowOp::Pointwise { op, inputs };
    // x - x: may cancel, no relative bound.
    let sub = kernel(
        vec![point(FusedScalarOp::Binary(BinOp::Sub), leaf_pair())],
        RowValue::Step(StepId::new(0)),
    );
    assert_eq!(unsupported(&sub), crate::aie_row::NO_BOUND_REASON);
    // A running sum of values of either sign has no relative bound in a fused kernel.
    let signed_sum = kernel(
        vec![RowOp::Reduce {
            op: RowReduce::Sum,
            input: FusedInput::Leaf(LeafId::new(0)),
        }],
        RowValue::Step(StepId::new(0)),
    );
    assert_eq!(unsupported(&signed_sum), crate::aie_row::NO_BOUND_REASON);
    // sqrt of a value that may be negative or zero.
    let sqrt = kernel(
        vec![point(
            FusedScalarOp::Math(MathOp::Sqrt),
            vec![FusedInput::Leaf(LeafId::new(0))],
        )],
        RowValue::Step(StepId::new(0)),
    );
    assert_eq!(unsupported(&sqrt), crate::aie_row::NO_BOUND_REASON);
    // A reduction other than sum and max, and a half-precision row.
    let product = KernelRequest::Row(RowSpec::ReduceLast {
        dt: Ty::F32,
        op: BinOp::Mul,
        input: ViewOperand {
            shape: vec![3, 4],
            layout: Layout::contiguous(&[3, 4]),
        },
        cols: 4,
        init_bits: 1.0f32.to_bits(),
        numel: 3,
        workgroup: Workgroup::Narrow,
    });
    assert!(unsupported(&product).contains("sum or a max"));
    let half = KernelRequest::Row(RowSpec::ReduceLast {
        dt: Ty::BF16,
        op: BinOp::Add,
        input: ViewOperand {
            shape: vec![3, 4],
            layout: Layout::contiguous(&[3, 4]),
        },
        cols: 4,
        init_bits: 0,
        numel: 3,
        workgroup: Workgroup::Narrow,
    });
    assert!(unsupported(&half).contains("F32"));
    // A scatter-rows update has no AIE serialized movement schedule.
    let scatter = KernelRequest::Movement(MovementSpec::new(
        LaneStorage::Elements { carrier: Ty::F32 },
        vec![4, 2],
        MovementOp::ScatterRows {
            src_shape: vec![2, 2],
            window: None,
        },
    ));
    assert!(unsupported(&scatter).contains("ScatterRows"));
    // A gather of F16 elements has no AIE element type.
    let f16 = KernelRequest::Movement(MovementSpec::new(
        LaneStorage::Elements { carrier: Ty::F16 },
        vec![3, 2],
        MovementOp::Gather {
            in_shape: vec![4, 2],
            axis: 0,
            index_numel: 3,
        },
    ));
    assert!(unsupported(&f16).contains("F32, I32 or BF16"));
}

/// The schedule states its iteration space, bindings and contract, and its entry symbol is the AIE
/// core's. Mutation: widen `accessed` past the element count or drop the `writes` flag of the output;
/// the equalities below fail.
#[test]
fn the_aie_schedule_states_its_iteration_space_bindings_and_contract() {
    let binary = serialized_schedule(&dense_binary(BinOp::Add, &[2, 3]), &aie_limits()).unwrap();
    assert_eq!(binary.body.name, AIE_ENTRY);
    assert_eq!(
        binary.contract,
        AieOp::Binary(BinOp::Add).contract().unwrap()
    );
    assert_eq!(
        binary.accesses.as_ref(),
        [false, false, true].map(|writes| SerializedAccess {
            element: ElementKind::F32,
            writes,
            accessed: 6,
        })
    );
    assert!(binary.body.verify().is_ok());

    let unary = serialized_schedule(&dense_unary(FusedScalarOp::Tanh, 5), &aie_limits()).unwrap();
    assert_eq!(
        unary.accesses.iter().map(|a| a.writes).collect::<Vec<_>>(),
        [false, true]
    );
    assert!(unary.accesses.iter().all(|a| a.accessed == 5));
}

/// An op has an AIE schedule exactly when it has a numerical contract, and an op without one is a typed
/// refusal that names the missing lowering, never a body under another op's contract.
/// Mutation: give `round` a contract; the refusal row below turns `Ok`.
#[test]
fn an_op_without_a_contract_has_no_aie_schedule() {
    for (op, request) in admitted_requests(4) {
        assert!(op.contract().is_some(), "{op:?}");
        assert!(
            serialized_schedule(&request, &aie_limits()).is_ok(),
            "{op:?}"
        );
    }
    let without = [
        dense_binary(BinOp::BitAnd, &[4]),
        dense_binary(BinOp::Rem, &[4]),
        dense_unary(FusedScalarOp::Math(MathOp::Round), 4),
        dense_unary(FusedScalarOp::Math(MathOp::Sin), 4),
    ];
    for request in without {
        let error = serialized_schedule(&request, &aie_limits()).unwrap_err();
        let KernelGenError::Unsupported { request, reason } = error else {
            panic!("expected Unsupported, got {error:?}");
        };
        assert_eq!(request, "serialized_schedule");
        assert!(reason.contains("no proved lowering"), "{reason}");
    }
}

/// A launch with no threads is the serializer's refusal, surfaced as its own typed variant carrying the
/// `SerializeError`, not folded into `Unsupported`. Mutation: map the serializer's error back to
/// `unsupported(..)` in `serialized_schedule`; the match below fails.
#[test]
fn a_grid_the_serializer_refuses_is_its_own_typed_error() {
    let error =
        serialized_schedule(&dense_unary(FusedScalarOp::Tanh, 0), &aie_limits()).unwrap_err();
    let KernelGenError::Serialize { generator, source } = error else {
        panic!("expected Serialize, got {error:?}");
    };
    assert_eq!(generator, "serialized_schedule");
    assert!(
        matches!(
            source,
            poot_kernel_ir::serialize::SerializeError::EmptyGrid { .. }
        ),
        "{source:?}"
    );
}

/// What the AIE shape ABI cannot bind is refused before any body is built: a strided operand, a literal outside
/// the contract's domain, operands read out of order, a folded launch, a non-F32 element, a view, a cast to
/// anything but F32, another family, and an element count the launch cannot state. Mutation: delete the literal
/// domain check, the leaf-order check, the stride check or the `two_d` check; the matching row is admitted.
#[test]
fn a_request_the_aie_abi_cannot_bind_is_refused() {
    let refused = |request: KernelRequest, needle: &str| {
        let error = serialized_schedule(&request, &aie_limits()).unwrap_err();
        match error {
            KernelGenError::Unsupported { reason, .. } => {
                assert!(
                    reason.contains(needle),
                    "{reason} does not mention {needle}"
                )
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    };
    let KernelRequest::Pointwise(base) = dense_binary(BinOp::Add, &[2, 3]) else {
        unreachable!()
    };
    let fold = Fold {
        numel: 6,
        two_d: false,
        width: 256,
    };
    let edited = |edit: &dyn Fn(&mut PointwiseSpec)| {
        let mut spec = base.clone();
        edit(&mut spec);
        KernelRequest::Pointwise(spec)
    };
    refused(
        edited(&|spec| {
            spec.leaves.truncate(1);
            spec.kernel.leaf_tys.truncate(1);
            spec.kernel.steps[0].inputs[1] = FusedInput::Lit(f32::NEG_INFINITY);
        }),
        "literal operand",
    );
    refused(
        edited(&|spec| spec.kernel.steps[0].inputs.reverse()),
        "only F32",
    );
    refused(
        KernelRequest::Cast(CastSpec::F32ToBf16 { numel: 6 }, Workgroup::Narrow),
        "only a cast of BF16 or I32",
    );
    refused(
        edited(&|spec| {
            spec.leaves[0].layout = Layout {
                strides: vec![1, 2],
                offset: 0,
            }
        }),
        "strided",
    );
    refused(
        edited(&|spec| {
            spec.form = PointwiseForm::Float {
                fold: Fold {
                    two_d: true,
                    ..fold
                },
            }
        }),
        "2-D folded",
    );
    refused(
        edited(&|spec| spec.form = PointwiseForm::ExactI32 { fold }),
        "only F32",
    );
    let KernelRequest::Pointwise(mut view) = dense_unary(FusedScalarOp::Tanh, 6) else {
        unreachable!()
    };
    view.leaves[0].layout = Layout {
        strides: vec![2],
        offset: 0,
    };
    refused(KernelRequest::Pointwise(view), "strided");
    refused(
        KernelRequest::TopK(TopKSpec {
            e: 8,
            k: 2,
            numel: 4,
            workgroup: Workgroup::Narrow,
        }),
        "no AIE schedule",
    );
    refused(
        KernelRequest::ExpertGroup(ExpertGroupSpec {
            experts: 8,
            block: 16,
            stage: ExpertGroupStage::Single,
        }),
        "no AIE schedule",
    );
    let huge = dense_unary(FusedScalarOp::Tanh, u32::MAX as usize + 1);
    assert!(matches!(
        serialized_schedule(&huge, &aie_limits()),
        Err(KernelGenError::ExceedsBound { .. })
    ));
}

/// The finished body is measured against the limits. Mutation: drop the `Finished` reservation in
/// `serialized_schedule`; the over-limit body comes back `Ok`.
#[test]
fn a_serialized_body_over_the_limits_is_refused() {
    let request = dense_binary(BinOp::Add, &[4]);
    let scheduled = serialized_schedule(&request, &aie_limits()).unwrap();
    let size = BodySize::of(&scheduled.body);
    let error =
        serialized_schedule(&request, &limits(size.instructions - 1, size.locals)).unwrap_err();
    assert!(
        matches!(
            error,
            KernelGenError::BodyLimit {
                stage: BodyStage::Finished,
                ..
            }
        ),
        "{error:?}"
    );
}
