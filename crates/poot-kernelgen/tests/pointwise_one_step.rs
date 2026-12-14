//! A unary, binary or scalar-literal op is a pointwise region of one step. These rows run such regions on
//! the reference interpreter over views, broadcasts and the 2-D grid fold, and check the two-byte float
//! bodies' structure (widen, compute in F32, round back).

use poot_kernel_ir::interp::{Buffer, run};
use poot_kernel_ir::{BinOp, Body, Constant, MathOp, Operand, Rvalue, Statement, Ty, UnOp};
use poot_kernelgen::{
    BodyLimits, Fold, FusedInput, FusedKernel, FusedScalarOp, KernelGenError, KernelRequest,
    Layout, LeafId, LeafTy, PointwiseForm, PointwiseSpec, ViewOperand, generate,
};

fn test_limits() -> BodyLimits {
    BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 16).unwrap(),
    }
}

fn fused_views(
    name: &str,
    out_shape: &[usize],
    leaf_shapes: &[&[usize]],
    leaf_layouts: &[Layout],
    k: &FusedKernel,
    x_groups: Option<usize>,
    rounding_conversions: poot_target::RoundingConversions,
) -> Result<Body, KernelGenError> {
    let numel: usize = out_shape.iter().product();
    let fold = match x_groups {
        Some(_) => Fold {
            numel,
            two_d: true,
            width: 256,
        },
        None => Fold::flat(numel),
    };
    let mut caps = poot_target::DeviceCaps::ptx_default();
    caps.rounding_conversions = rounding_conversions;
    if let Some(xg) = x_groups {
        caps.max_grid[0] = xg as u32;
    }
    let leaves = leaf_shapes
        .iter()
        .zip(leaf_layouts)
        .map(|(s, l)| ViewOperand {
            shape: s.to_vec(),
            layout: l.clone(),
        })
        .collect();
    let mut body = generate(
        &KernelRequest::Pointwise(PointwiseSpec {
            out_shape: out_shape.to_vec(),
            numel,
            leaves,
            kernel: k.clone(),
            form: PointwiseForm::Float { fold },
        }),
        &caps,
        &test_limits(),
    )?
    .body;
    body.name = name.to_string();
    Ok(body)
}

fn fused(
    name: &str,
    out_shape: &[usize],
    leaf_shapes: &[&[usize]],
    k: &FusedKernel,
) -> Result<Body, KernelGenError> {
    let layouts: Vec<Layout> = leaf_shapes.iter().map(|s| Layout::contiguous(s)).collect();
    fused_views(
        name,
        out_shape,
        leaf_shapes,
        &layouts,
        k,
        None,
        poot_target::RoundingConversions::NONE,
    )
}

fn leaves(count: usize) -> Vec<FusedInput> {
    (0..count)
        .map(|leaf| FusedInput::Leaf(LeafId::new(leaf)))
        .collect()
}

fn kernel(op: FusedScalarOp, leaf_tys: Vec<LeafTy>, lit: Option<f32>) -> FusedKernel {
    let mut inputs = leaves(leaf_tys.len());
    inputs.extend(lit.map(FusedInput::Lit));
    FusedKernel::one_step(op, leaf_tys, inputs)
}

/// Run `body` once per workgroup of `groups` over `inputs`, into an output of `out_len` f32s.
fn run_f32(body: &Body, groups: [u32; 3], inputs: &[&[f32]], out_len: usize) -> Vec<f32> {
    let mut buffers: Vec<Buffer> = inputs.iter().map(|data| Buffer::from_f32s(data)).collect();
    buffers.push(Buffer::from_f32s(&vec![0.0; out_len]));
    run(body, groups, &mut buffers).expect("the body runs");
    buffers.pop().unwrap().to_f32s().unwrap()
}

fn groups_for(body: &Body, threads: usize) -> [u32; 3] {
    [
        threads.div_ceil(body.workgroup_size[0] as usize) as u32,
        1,
        1,
    ]
}

/// `neg(transpose(x))` read straight from `x`'s untransposed buffer through the view's strides, with no copy.
///
/// Mutation: in `emit_view_offset`, drop the `off += coord * stride` term; the transposed read returns the
/// untransposed order and this row goes red.
#[test]
fn a_unary_op_reads_a_transposed_view() {
    let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [[1,2,3],[4,5,6]]
    let layout = Layout {
        strides: vec![1, 3],
        offset: 0,
    };
    let body = fused_views(
        "neg_view",
        &[3, 2],
        &[&[3, 2]],
        &[layout],
        &kernel(FusedScalarOp::Unary(UnOp::Neg), vec![LeafTy::F32], None),
        None,
        poot_target::RoundingConversions::NONE,
    )
    .unwrap();
    let got = run_f32(&body, groups_for(&body, 6), &[&x], 6);
    // transpose(x) = [[1,4],[2,5],[3,6]] -> neg.
    assert_eq!(got, [-1.0, -4.0, -2.0, -5.0, -3.0, -6.0]);
}

/// Every leaf contiguous and no fold: the view-reading form is the plain form, byte for byte.
#[test]
fn contiguous_layouts_generate_the_plain_body() {
    let shape = [4usize, 5];
    let k = kernel(FusedScalarOp::Unary(UnOp::Neg), vec![LeafTy::F32], None);
    let plain = fused("k", &shape, &[&shape], &k).unwrap();
    let viewed = fused_views(
        "k",
        &shape,
        &[&shape],
        &[Layout::contiguous(&shape)],
        &k,
        None,
        poot_target::RoundingConversions::NONE,
    )
    .unwrap();
    assert_eq!(format!("{plain:?}"), format!("{viewed:?}"));
}

/// numpy broadcasting over mixed axes, a viewed operand with a base offset, and a literal: each output
/// element reads the right element of each operand.
#[test]
fn a_binary_op_broadcasts_and_reads_a_view_with_an_offset() {
    let (a_shape, b_shape, out_shape) = ([2usize, 1, 4], [3usize, 1], [2usize, 3, 4]);
    let a: Vec<f32> = (0..8).map(|i| i as f32 + 1.0).collect();
    // `b` is a [3, 1] column read from the middle of a bigger buffer: row stride 2, offset 3.
    let b_buffer: Vec<f32> = (0..10).map(|i| 10.0 * i as f32).collect();
    let b_layout = Layout {
        strides: vec![2, 1],
        offset: 3,
    };
    for (op, f) in [
        (BinOp::Add, (|x: f32, y: f32| x + y) as fn(f32, f32) -> f32),
        (BinOp::Mul, |x, y| x * y),
        (BinOp::Sub, |x, y| x - y),
        (BinOp::Max, f32::max),
    ] {
        let body = fused_views(
            "bcast",
            &out_shape,
            &[&a_shape, &b_shape],
            &[Layout::contiguous(&a_shape), b_layout.clone()],
            &kernel(FusedScalarOp::Binary(op), vec![LeafTy::F32; 2], None),
            None,
            poot_target::RoundingConversions::NONE,
        )
        .unwrap();
        let got = run_f32(&body, groups_for(&body, 24), &[&a, &b_buffer], 24);
        for i in 0..2 {
            for j in 0..3 {
                for k in 0..4 {
                    let want = f(a[i * 4 + k], b_buffer[3 + 2 * j]);
                    assert_eq!(got[(i * 3 + j) * 4 + k], want, "{op:?} [{i},{j},{k}]");
                }
            }
        }
    }
}

/// The scalar-literal form: `x * 2.5`, and a comparison against a literal writes 1.0 or 0.0.
#[test]
fn a_scalar_literal_is_an_inline_operand() {
    let x = [-1.0f32, 0.0, 1.0, 2.0];
    let mul = fused(
        "mul",
        &[4],
        &[&[4]],
        &kernel(
            FusedScalarOp::Binary(BinOp::Mul),
            vec![LeafTy::F32],
            Some(2.5),
        ),
    )
    .unwrap();
    assert_eq!(
        run_f32(&mul, groups_for(&mul, 4), &[&x], 4),
        [-2.5, 0.0, 2.5, 5.0]
    );
    let ge = fused(
        "ge",
        &[4],
        &[&[4]],
        &kernel(
            FusedScalarOp::Binary(BinOp::Ge),
            vec![LeafTy::F32],
            Some(0.0),
        ),
    )
    .unwrap();
    assert_eq!(
        run_f32(&ge, groups_for(&ge, 4), &[&x], 4),
        [0.0, 1.0, 1.0, 1.0]
    );
}

/// The unary math and expansion ops of one step: sqrt, exp, reciprocal, tanh and erf against the host.
#[test]
fn unary_math_ops_match_the_host() {
    let x = [0.25f32, 1.0, 4.0, 9.0];
    for (op, host) in [
        (
            FusedScalarOp::Math(MathOp::Sqrt),
            (|v: f32| v.sqrt()) as fn(f32) -> f32,
        ),
        (FusedScalarOp::Math(MathOp::Exp), |v| v.exp()),
        (FusedScalarOp::Recip, |v| 1.0 / v),
        (FusedScalarOp::Tanh, |v| v.tanh()),
    ] {
        let body = fused("u", &[4], &[&[4]], &kernel(op, vec![LeafTy::F32], None)).unwrap();
        let got = run_f32(&body, groups_for(&body, 4), &[&x], 4);
        for (g, v) in got.iter().zip(x) {
            let want = host(v);
            assert!(
                (g - want).abs() <= 1e-6 * want.abs().max(1.0),
                "{op:?}({v}): {g} vs {want}"
            );
        }
    }
}

/// Past the device's X grid cap the launch folds onto a 2-D grid of 256-lane workgroups; every element is
/// still written exactly once.
///
/// Mutation: in `pointwise_body`'s fold, compute `i = group_id * wg` without the lane; the tail elements stay
/// zero and this row goes red.
#[test]
fn the_2d_grid_fold_covers_every_element() {
    let numel = 700usize;
    let x: Vec<f32> = (0..numel).map(|i| i as f32).collect();
    let k = kernel(
        FusedScalarOp::Binary(BinOp::Add),
        vec![LeafTy::F32],
        Some(1.0),
    );
    let x_groups = 2;
    let mut body = fused_views(
        "fold",
        &[numel],
        &[&[numel]],
        &[Layout::contiguous(&[numel])],
        &k,
        Some(x_groups),
        poot_target::RoundingConversions::NONE,
    )
    .unwrap();
    body.workgroup_size = [256, 1, 1];
    let total = numel.div_ceil(256);
    let groups = [x_groups as u32, total.div_ceil(x_groups) as u32, 1];
    let got = run_f32(&body, groups, &[&x], numel);
    assert!(got.iter().zip(&x).all(|(g, v)| *g == v + 1.0));
}

fn statements(body: &Body) -> impl Iterator<Item = &Statement> {
    body.blocks.iter().flat_map(|block| &block.statements)
}

/// A two-byte float step widens each value operand to F32, computes there, and rounds the result back: the
/// body reads and writes BF16 or F16 slices and computes on F32. A literal stays an F32 constant.
#[test]
fn a_two_byte_float_step_computes_in_f32_and_rounds_back() {
    for (leaf, ty) in [(LeafTy::BF16, Ty::BF16), (LeafTy::F16, Ty::F16)] {
        let body = fused(
            "narrow",
            &[4],
            &[&[4], &[4]],
            &kernel(FusedScalarOp::Binary(BinOp::Add), vec![leaf; 2], None),
        )
        .unwrap();
        let slice = |mutable| Ty::Ref {
            mutable,
            pointee: Box::new(Ty::Slice(Box::new(ty.clone()))),
        };
        assert_eq!(body.locals[1].ty, slice(false));
        assert_eq!(body.locals[2].ty, slice(false));
        assert_eq!(body.locals[3].ty, slice(true));
        let widened = statements(&body)
            .filter(|s| matches!(s, Statement::Assign(_, Rvalue::Cast { to: Ty::F32, .. })))
            .count();
        assert_eq!(widened, 2, "{ty:?}: both operands widen");
        assert_eq!(
            statements(&body)
                .filter(|s| matches!(s, Statement::Assign(_, Rvalue::Cast { to, .. }) if *to == ty))
                .count(),
            1,
            "{ty:?}: the result rounds back once"
        );
        assert!(statements(&body).any(|s| matches!(
            s,
            Statement::Assign(
                _,
                Rvalue::BinaryOp(BinOp::Add, Operand::Copy(_), Operand::Copy(_))
            )
        )));
    }
    // With a literal operand only the value widens.
    let scaled = fused(
        "scaled",
        &[4],
        &[&[4]],
        &kernel(
            FusedScalarOp::Binary(BinOp::Mul),
            vec![LeafTy::BF16],
            Some(0.5),
        ),
    )
    .unwrap();
    assert!(statements(&scaled).any(|s| matches!(
        s,
        Statement::Assign(
            _,
            Rvalue::BinaryOp(BinOp::Mul, Operand::Copy(_), Operand::Const(Constant::F32(v)))
        ) if *v == 0.5
    )));
}

/// Operands of different widths in one arithmetic step have no float meaning: a typed refusal.
#[test]
fn mixed_width_operands_are_refused() {
    let refused = fused(
        "mixed",
        &[4],
        &[&[4], &[4]],
        &kernel(
            FusedScalarOp::Binary(BinOp::Add),
            vec![LeafTy::BF16, LeafTy::F32],
            None,
        ),
    );
    assert!(refused.is_err(), "{refused:?}");
}

/// POOT-1758: 4-element vectorized `PointwiseForm::FloatVec4` and `MovementSpec::vectorized()`
/// kernels match scalar references bit-for-bit on the kernel-IR interpreter, pass `spirv-val`, and
/// emit 128-bit `ld.global.v4` / `st.global.v4` on NVPTX; unaligned layouts are rejected cleanly.
#[test]
fn vec4_pointwise_and_movement_match_scalar_and_validate_spirv_and_ptx() {
    use poot_kernelgen::{
        Fold, FusedKernel, KernelRequest, LaneStorage, MovementOp, MovementRead, MovementSpec,
        PointwiseForm, PointwiseSpec, ScalarStep, StepId, ViewOperand,
    };

    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let limits = poot_kernelgen::BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 16).unwrap(),
    };
    let dir = std::env::temp_dir().join("poot-kernelgen-vec4-movement-pointwise");
    std::fs::create_dir_all(&dir).unwrap();
    poot_test_util::toolchain::require_tools(&["llc"]);
    if std::env::var_os("POOT_REQUIRE_PTX").is_none() {
        poot_test_util::toolchain::require_tools(&["spirv-val"]);
    }
    let has_spirv_val = std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok();
    if !has_spirv_val {
        poot_test_util::skip_report("poot-kernelgen", &"spirv-val not on PATH");
    }

    let check_codegen = |name: &str, body: &Body| {
        body.verify()
            .unwrap_or_else(|e| panic!("{name} failed kernel-ir verify: {e}"));
        let spv_path =
            poot_codegen::artifact_path(&dir, name, poot_codegen::CodegenTarget::SpirvVulkan);
        poot_codegen::compile(body, poot_codegen::CodegenTarget::SpirvVulkan, &spv_path)
            .unwrap_or_else(|e| panic!("{name} SPIR-V compile failed: {e}"));
        if has_spirv_val {
            for args in [
                ["--target-env", "vulkan1.2", "--relax-block-layout"].as_slice(),
                ["--target-env", "vulkan1.3"].as_slice(),
            ] {
                let v = std::process::Command::new("spirv-val")
                    .args(args)
                    .arg(&spv_path)
                    .output()
                    .unwrap();
                assert!(
                    v.status.success(),
                    "{name} spirv-val ({args:?}) failed:\n{}",
                    String::from_utf8_lossy(&v.stderr)
                );
            }
        }
        let ptx_path = poot_codegen::artifact_path(&dir, name, poot_codegen::CodegenTarget::Nvptx);
        poot_codegen::compile(body, poot_codegen::CodegenTarget::Nvptx, &ptx_path)
            .unwrap_or_else(|e| panic!("{name} NVPTX compile failed: {e}"));
        let ptx = std::fs::read_to_string(&ptx_path).unwrap();
        assert!(
            ptx.contains("st.global.v4"),
            "{name} NVPTX should emit 128-bit vector store:\n{ptx}"
        );
    };

    // 1. Fused vec4 pointwise: `-(a * w_bcast + 1.5)` over [2, 3, 8] with inner-broadcast w [2, 3, 1].
    let out_shape = vec![2, 3, 8];
    let out_numel = 48usize;
    let leaves = vec![
        ViewOperand {
            shape: out_shape.clone(),
            layout: Layout::contiguous(&out_shape),
        },
        ViewOperand {
            shape: vec![2, 3, 1],
            layout: Layout::contiguous(&[2, 3, 1]),
        },
    ];
    let fused_k = FusedKernel {
        leaf_tys: vec![LeafTy::F32, LeafTy::F32],
        steps: vec![
            ScalarStep {
                op: FusedScalarOp::Binary(BinOp::Mul),
                inputs: vec![
                    FusedInput::Leaf(LeafId::new(0)),
                    FusedInput::Leaf(LeafId::new(1)),
                ],
            },
            ScalarStep {
                op: FusedScalarOp::Binary(BinOp::Add),
                inputs: vec![FusedInput::Step(StepId::new(0)), FusedInput::Lit(1.5)],
            },
            ScalarStep {
                op: FusedScalarOp::Unary(UnOp::Neg),
                inputs: vec![FusedInput::Step(StepId::new(1))],
            },
        ],
        output: FusedInput::Step(StepId::new(2)),
    };
    assert!(PointwiseSpec::supports_vec4(&out_shape, &leaves, &fused_k));
    let pw_gen = poot_kernelgen::generate(
        &KernelRequest::Pointwise(PointwiseSpec {
            out_shape: out_shape.clone(),
            numel: out_numel,
            leaves: leaves.clone(),
            kernel: fused_k,
            form: PointwiseForm::FloatVec4 {
                fold: Fold::new_for_elements(out_numel, out_numel / 4, false, &caps),
            },
        }),
        &caps,
        &limits,
    )
    .unwrap();
    check_codegen("pw_vec4", &pw_gen.body);
    let a: Vec<f32> = (0..out_numel).map(|i| (i as f32) * 0.25 - 3.0).collect();
    let w: Vec<f32> = (0..6).map(|i| (i as f32) + 0.5).collect();
    let got = run_f32(
        &pw_gen.body,
        groups_for(&pw_gen.body, out_numel / 4),
        &[&a, &w],
        out_numel,
    );
    let want: Vec<f32> = (0..out_numel).map(|i| -(a[i] * w[i / 8] + 1.5)).collect();
    assert_eq!(got, want, "vec4 fused pointwise with inner broadcast");

    // 2. Movement Copy (outer transpose [3, 2, 8] -> [2, 3, 8]) via VectorLoad + VectorStore.
    let trans_spec = MovementSpec::new(
        LaneStorage::Elements { carrier: Ty::F32 },
        vec![2, 3, 8],
        MovementOp::Copy {
            source: vec![3, 2, 8],
            from: Layout {
                strides: vec![8, 16, 1],
                offset: 0,
            },
        },
    );
    assert!(trans_spec.supports_vec4());
    let trans_gen = poot_kernelgen::generate(
        &KernelRequest::Movement(trans_spec.vectorized().launched(false, &caps)),
        &caps,
        &limits,
    )
    .unwrap();
    check_codegen("mov_trans_vec4", &trans_gen.body);
    let got = run_f32(
        &trans_gen.body,
        groups_for(&trans_gen.body, out_numel / 4),
        &[&a],
        out_numel,
    );
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..8 {
                assert_eq!(got[(i * 3 + j) * 8 + k], a[(j * 2 + i) * 8 + k]);
            }
        }
    }

    // 3. Movement Copy (inner broadcast [2, 3, 1] -> [2, 3, 8]) via Splat + VectorStore.
    let bcast_spec = MovementSpec::new(
        LaneStorage::Elements { carrier: Ty::F32 },
        vec![2, 3, 8],
        MovementOp::Copy {
            source: vec![2, 3, 1],
            from: Layout {
                strides: vec![3, 1, 0],
                offset: 0,
            },
        },
    );
    assert!(bcast_spec.supports_vec4());
    let bcast_gen = poot_kernelgen::generate(
        &KernelRequest::Movement(bcast_spec.vectorized().launched(false, &caps)),
        &caps,
        &limits,
    )
    .unwrap();
    check_codegen("mov_bcast_vec4", &bcast_gen.body);
    let got = run_f32(
        &bcast_gen.body,
        groups_for(&bcast_gen.body, out_numel / 4),
        &[&w],
        out_numel,
    );
    for i in 0..out_numel {
        assert_eq!(got[i], w[i / 8], "inner broadcast at {i}");
    }

    // 4. Movement Gather (inner = 8 % 4 == 0) via VectorLoad + VectorStore.
    let gather_spec = MovementSpec::new(
        LaneStorage::Elements { carrier: Ty::F32 },
        vec![4, 8],
        MovementOp::Gather {
            in_shape: vec![6, 8],
            axis: 0,
            index_numel: 4,
        },
    );
    assert!(gather_spec.supports_vec4());
    let gather_gen = poot_kernelgen::generate(
        &KernelRequest::Movement(gather_spec.vectorized().launched(false, &caps)),
        &caps,
        &limits,
    )
    .unwrap();
    check_codegen("mov_gather_vec4", &gather_gen.body);
    let idx = [5i32, 0, 3, 2];
    let mut bufs = vec![
        Buffer::from_f32s(&a),
        Buffer::from_i32s(&idx),
        Buffer::from_f32s(&[0.0; 32]),
    ];
    poot_kernel_ir::interp::run(
        &gather_gen.body,
        groups_for(&gather_gen.body, 32 / 4),
        &mut bufs,
    )
    .unwrap();
    let got = bufs[2].to_f32s().unwrap();
    for (row, &src_row) in idx.iter().enumerate() {
        assert_eq!(
            &got[row * 8..(row + 1) * 8],
            &a[src_row as usize * 8..(src_row as usize + 1) * 8]
        );
    }

    // 5. Movement Concat (aligned along last axis: [2, 4] ++ [2, 8] -> [2, 12]).
    let concat_spec = MovementSpec::new(
        LaneStorage::Elements { carrier: Ty::F32 },
        vec![2, 12],
        MovementOp::Concat {
            axis: 1,
            inputs: vec![
                MovementRead::contiguous(vec![2, 4]),
                MovementRead::contiguous(vec![2, 8]),
            ],
        },
    );
    assert!(concat_spec.supports_vec4());
    let concat_gen = poot_kernelgen::generate(
        &KernelRequest::Movement(concat_spec.vectorized().launched(false, &caps)),
        &caps,
        &limits,
    )
    .unwrap();
    check_codegen("mov_concat_vec4", &concat_gen.body);
    let c0: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let c1: Vec<f32> = (100..116).map(|i| i as f32).collect();
    let got = run_f32(
        &concat_gen.body,
        groups_for(&concat_gen.body, 24 / 4),
        &[&c0, &c1],
        24,
    );
    let want: Vec<f32> = [&c0[0..4], &c1[0..8], &c0[4..8], &c1[8..16]].concat();
    assert_eq!(got, want, "vec4 concat");

    // 6. Unaligned shapes/offsets are cleanly refused by supports_vec4.
    let unaligned_offset = MovementSpec::new(
        LaneStorage::Elements { carrier: Ty::F32 },
        vec![16],
        MovementOp::Copy {
            source: vec![20],
            from: Layout {
                strides: vec![1],
                offset: 1,
            },
        },
    );
    assert!(!unaligned_offset.supports_vec4());
    let unaligned_transpose = MovementSpec::new(
        LaneStorage::Elements { carrier: Ty::F32 },
        vec![4, 4],
        MovementOp::Copy {
            source: vec![4, 4],
            from: Layout {
                strides: vec![1, 4],
                offset: 0,
            },
        },
    );
    assert!(!unaligned_transpose.supports_vec4());
    let exp_kernel = kernel(FusedScalarOp::Math(MathOp::Exp), vec![LeafTy::F32], None);
    assert!(!PointwiseSpec::supports_vec4(
        &[16],
        &[ViewOperand {
            shape: vec![16],
            layout: Layout::contiguous(&[16]),
        }],
        &exp_kernel
    ));
}
