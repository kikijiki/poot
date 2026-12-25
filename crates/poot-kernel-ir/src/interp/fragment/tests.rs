//! The fragment statements against the scalar serial matmul over the same tile, on integer-valued data.

use crate::interp::{Buffer, Fault, InterpError, run};
use crate::test_support::wmma_tile_of;
use crate::{
    BasicBlock, BinOp, BlockId, Body, Constant, FragmentMajor, FragmentRole, IndexAxis, Local,
    LocalDecl, Operand, Place, ProjectionElem, Rvalue, Statement, Terminator, Ty, VerifyErrorKind,
    WmmaDtype, WmmaMat, WmmaShape, WorkgroupLocalDecl,
};

/// `len` distinct-looking integers in `-128 ..= 127`, so every one is exact in bf16 and f16, every product is
/// exact in f32 and every partial sum of up to 512 of them is too. No transpose or role swap leaves a tile of
/// them unchanged.
fn integers(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) % 256) as f32 - 128.0
        })
        .collect()
}

/// `out[m, n] = a[m, k] @ b[k, n]`, row-major, accumulated one element at a time in `k` order.
fn serial_matmul(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            for l in 0..k {
                out[i * n + j] += a[i * k + l] * b[l * n + j];
            }
        }
    }
    out
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn element_ty(dtype: WmmaDtype) -> Ty {
    match dtype {
        WmmaDtype::F16 => Ty::F16,
        WmmaDtype::Bf16 => Ty::BF16,
        WmmaDtype::S8 => Ty::U32,
    }
}

fn dimensions(shape: WmmaShape) -> (usize, usize, usize) {
    (shape.m.into(), shape.n.into(), shape.k.into())
}

/// POOT-1664 SC-001: a `WmmaZero`/`WmmaLoad`/`WmmaMma`/`WmmaStore` body, over the one-core AIE tile and over
/// the subgroup-held GPU tile (whose 32 lanes run each op together), equals the scalar serial matmul over the
/// same tile bit for bit.
///
/// Mutation: swap the A and B roles in `wmma_mma` (`left`, `right` bound to `b`, `a`). The 16x16 tiles then
/// hold `B @ A` and the 4x8x8 tile faults on the operand's extents.
#[test]
fn a_fragment_tile_equals_the_serial_matmul_over_it() {
    for (dtype, shape) in [
        (WmmaDtype::Bf16, WmmaShape::M4N8K8),
        (WmmaDtype::Bf16, WmmaShape::M16N16K16),
        (WmmaDtype::F16, WmmaShape::M16N16K16),
    ] {
        let (m, n, k) = dimensions(shape);
        let body = wmma_tile_of("tile", dtype, shape);
        let (a, b) = (integers(m * k, 1), integers(k * n, 2));
        let mut buffers = [
            Buffer::from_halves(element_ty(dtype), &a),
            Buffer::from_halves(element_ty(dtype), &b),
            Buffer::from_f32s(&vec![f32::NAN; m * n]),
        ];
        run(&body, [1, 1, 1], &mut buffers).unwrap_or_else(|e| panic!("{dtype:?} {shape:?}: {e}"));
        let got = buffers[2].to_f32s().unwrap();
        assert_eq!(
            bits(&got),
            bits(&serial_matmul(m, n, k, &a, &b)),
            "{dtype:?} {shape:?}: {got:?}"
        );
    }
}

fn local(index: u32) -> Local {
    Local { index }
}

fn constant(value: u64) -> Operand {
    Operand::Const(Constant::Usize(value))
}

fn assign(target: u32, value: Rvalue) -> Statement {
    Statement::Assign(Place::local(local(target)), value)
}

fn index(target: u32, value: u64) -> Statement {
    assign(target, Rvalue::Use(constant(value)))
}

/// The one-tile fixture as a template: its statements are `[idx0 = 0, zero, load a, load b, mma, store]` over
/// the index local 4. `tile_at` rewrites the statement `at` of a copy to name element `idx` with `stride`.
fn tile_at(statement: &Statement, idx: u32, row_stride: u32) -> Statement {
    let mut statement = statement.clone();
    match &mut statement {
        Statement::WmmaLoad { tile, stride, .. } | Statement::WmmaStore { tile, stride, .. } => {
            tile.projection = vec![ProjectionElem::Deref, ProjectionElem::Index(local(idx))];
            *stride = row_stride;
        }
        other => panic!("not a fragment memory op: {other:?}"),
    }
    statement
}

/// Tiles at a base element of a buffer with rows wider than the tile, accumulated over two runs of the
/// contracted extent into one fragment, equal the serial matmul over both runs: the stride and the base are the
/// tile's, and `WmmaMma` adds to the accumulator it is given.
///
/// Mutation: ignore `stride` when indexing a tile (use the tile's own width); or start every `WmmaMma` sum at
/// zero instead of at the accumulator.
#[test]
fn strided_tiles_accumulate_over_two_runs_of_the_contracted_extent() {
    for shape in [WmmaShape::M4N8K8, WmmaShape::M16N16K16] {
        let dtype = WmmaDtype::Bf16;
        let (m, n, k) = dimensions(shape);
        let k_total = 2 * k;
        // A is [m, 2k] with 3 padding columns, so run j starts at column j k; B is [2k, n] with 5, so run j
        // starts at row j k; C starts 2 elements in, its rows 7 elements apart.
        let (a_stride, b_stride, c_stride, c_base) = (k_total + 3, n + 5, n + 7, 2usize);
        let a = integers(m * a_stride, 3);
        let b = integers(k_total * b_stride, 4);

        let mut body = wmma_tile_of("strided", dtype, shape);
        let template = body.blocks[0].statements.clone();
        for _ in 0..3 {
            body.locals.push(LocalDecl {
                ty: Ty::Usize,
                mutable: true,
            });
        }
        let (a_at, b_at, c_at) = (8, 9, 10);
        let mut statements = vec![template[1].clone()];
        for run_index in 0..2 {
            statements.extend([
                index(a_at, (run_index * k) as u64),
                index(b_at, (run_index * k * b_stride) as u64),
                tile_at(&template[2], a_at, a_stride as u32),
                tile_at(&template[3], b_at, b_stride as u32),
                template[4].clone(),
            ]);
        }
        statements.extend([
            index(c_at, c_base as u64),
            tile_at(&template[5], c_at, c_stride as u32),
        ]);
        body.blocks[0].statements = statements;

        let c_len = c_base + m * c_stride;
        let mut buffers = [
            Buffer::from_halves(Ty::BF16, &a),
            Buffer::from_halves(Ty::BF16, &b),
            Buffer::from_f32s(&vec![-7.0; c_len]),
        ];
        run(&body, [1, 1, 1], &mut buffers).unwrap_or_else(|e| panic!("{shape:?}: {e}"));

        let dense_a: Vec<f32> = (0..m)
            .flat_map(|r| a[r * a_stride..][..k_total].to_vec())
            .collect();
        let dense_b: Vec<f32> = (0..k_total)
            .flat_map(|r| b[r * b_stride..][..n].to_vec())
            .collect();
        let want = serial_matmul(m, n, k_total, &dense_a, &dense_b);
        let mut expected = vec![-7.0; c_len];
        for r in 0..m {
            expected[c_base + r * c_stride..][..n].copy_from_slice(&want[r * n..][..n]);
        }
        let got = buffers[2].to_f32s().unwrap();
        assert_eq!(bits(&got), bits(&expected), "{shape:?}: {got:?}");
    }
}

/// The 16x16 tile in a workgroup of `lanes`, where every lane's tile starts at element
/// `(x / divisor) * 256` of each buffer, `x` the lane's thread index.
fn tiles_per_run_of_lanes(lanes: u32, divisor: u64) -> Body {
    let mut body = wmma_tile_of("waves", WmmaDtype::F16, WmmaShape::M16N16K16);
    body.workgroup_size = [lanes, 1, 1];
    // 8: the thread index; 9: which tile the lane names.
    for _ in 0..2 {
        body.locals.push(LocalDecl {
            ty: Ty::Usize,
            mutable: true,
        });
    }
    let mut work = body.blocks[0].statements.split_off(1);
    let name_tile = [
        assign(
            9,
            Rvalue::BinaryOp(
                BinOp::Div,
                Operand::Copy(Place::local(local(8))),
                constant(divisor),
            ),
        ),
        assign(
            4,
            Rvalue::BinaryOp(
                BinOp::Mul,
                Operand::Copy(Place::local(local(9))),
                constant(256),
            ),
        ),
    ];
    work.splice(0..0, name_tile);
    body.blocks = vec![
        BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::ThreadIndexCall {
                destination: Place::local(local(8)),
                dim: IndexAxis::LocalX,
                target: BlockId { index: 1 },
            },
        },
        BasicBlock {
            statements: work,
            terminator: Terminator::Return,
        },
    ];
    body
}

fn fragment_fault(body: &Body, tiles: usize) -> Fault {
    let mut buffers = [
        Buffer::from_halves(Ty::F16, &integers(tiles * 256, 5)),
        Buffer::from_halves(Ty::F16, &integers(tiles * 256, 6)),
        Buffer::from_f32s(&vec![0.0; tiles * 256]),
    ];
    match run(body, [1, 1, 1], &mut buffers) {
        Err(InterpError::Fault { fault, .. }) => fault,
        other => panic!("expected a fault, got {other:?}"),
    }
}

/// Each 32-lane run of a workgroup is its own collective: two waves each compute the tile they name.
#[test]
fn each_subgroup_of_a_workgroup_computes_its_own_tile() {
    let body = tiles_per_run_of_lanes(64, 32);
    let (a, b) = (integers(512, 5), integers(512, 6));
    let mut buffers = [
        Buffer::from_halves(Ty::F16, &a),
        Buffer::from_halves(Ty::F16, &b),
        Buffer::from_f32s(&vec![f32::NAN; 512]),
    ];
    run(&body, [1, 1, 1], &mut buffers).unwrap();
    let got = buffers[2].to_f32s().unwrap();
    for wave in 0..2 {
        let tile = wave * 256..(wave + 1) * 256;
        let want = serial_matmul(16, 16, 16, &a[tile.clone()], &b[tile.clone()]);
        assert_eq!(bits(&got[tile]), bits(&want), "wave {wave}");
    }
}

/// A subgroup's fragment load is one load: the collective reads each element of the tile once, not once per
/// lane.
///
/// Mutation: run the load statement on every lane in `fragment_run` (delete its `WmmaLoad` arm): each element
/// of `A` and `B` is read 32 times.
#[test]
fn a_collective_fragment_load_reads_each_element_once() {
    let body = wmma_tile_of("once", WmmaDtype::F16, WmmaShape::M16N16K16);
    let mut buffers = [
        Buffer::from_halves(Ty::F16, &integers(256, 9)),
        Buffer::from_halves(Ty::F16, &integers(256, 10)),
        Buffer::from_f32s(&[0.0; 256]),
    ];
    run(&body, [1, 1, 1], &mut buffers).unwrap();
    for operand in &buffers[..2] {
        assert_eq!(operand.read_counts(), vec![1; 256]);
    }
}

/// A one-core fragment may be loaded from a private array, where a core stages the operands it rounds, and an
/// accumulator from an `f32` tile in memory, where a running sum continues: both equal the same sums over
/// buffers.
///
/// Mutation: read the private tile's element at `row * cols + col` in place of `row * stride + col` in
/// `tile_cell` (the stride of the staged tile is its width, so use `col` alone); or start a loaded
/// accumulator at zero.
#[test]
fn a_one_core_fragment_loads_from_a_private_tile_and_continues_an_accumulator() {
    let (m, n, k) = dimensions(WmmaShape::M4N8K8);
    let mut body = wmma_tile_of("staged", WmmaDtype::Bf16, WmmaShape::M4N8K8);
    // 8: a private copy of `A`; 9: its element index; 10: the value copied.
    body.locals.extend(
        [
            Ty::Array {
                elem: Box::new(Ty::BF16),
                len: (m * k) as u32,
            },
            Ty::Usize,
            Ty::BF16,
        ]
        .map(|ty| LocalDecl { ty, mutable: true }),
    );
    let template = body.blocks[0].statements.clone();
    let mut statements = vec![template[0].clone()];
    for element in 0..m * k {
        statements.extend([
            index(9, element as u64),
            assign(
                10,
                Rvalue::Use(Operand::Copy(Place {
                    local: local(1),
                    projection: vec![ProjectionElem::Deref, ProjectionElem::Index(local(9))],
                })),
            ),
            Statement::Assign(
                Place {
                    local: local(8),
                    projection: vec![ProjectionElem::Index(local(9))],
                },
                Rvalue::Use(Operand::Copy(Place::local(local(10)))),
            ),
        ]);
    }
    let Statement::WmmaLoad {
        dtype,
        shape,
        stride,
        dst,
        ..
    } = template[2]
    else {
        panic!("not the A load");
    };
    // The accumulator starts at the sums the output tile holds, then adds the product.
    statements.extend([
        Statement::WmmaLoad {
            role: FragmentRole::Accumulator,
            dtype,
            shape,
            tile: Place {
                local: local(3),
                projection: vec![ProjectionElem::Deref, ProjectionElem::Index(local(4))],
            },
            stride: n as u32,
            dst: local(7),
        },
        index(9, 0),
        Statement::WmmaLoad {
            role: FragmentRole::Matrix(WmmaMat::A),
            dtype,
            shape,
            tile: Place {
                local: local(8),
                projection: vec![ProjectionElem::Index(local(9))],
            },
            stride,
            dst,
        },
        template[3].clone(),
        template[4].clone(),
        template[5].clone(),
    ]);
    body.blocks[0].statements = statements;
    let (a, b) = (integers(m * k, 11), integers(k * n, 12));
    let held = integers(m * n, 13);
    let mut buffers = [
        Buffer::from_halves(Ty::BF16, &a),
        Buffer::from_halves(Ty::BF16, &b),
        Buffer::from_f32s(&held),
    ];
    run(&body, [1, 1, 1], &mut buffers).unwrap();
    let want: Vec<f32> = serial_matmul(m, n, k, &a, &b)
        .iter()
        .zip(&held)
        .map(|(product, held)| held + product)
        .collect();
    assert_eq!(bits(&buffers[2].to_f32s().unwrap()), bits(&want));
}

/// A subgroup's matrix unit loads from buffers: a private tile is refused when the body is verified, and an
/// accumulator tile that is not f32 is refused for every shape.
///
/// Mutation: drop the private-tile refusal in `fragment_tile`, or the f32 check on an accumulator load.
#[test]
fn a_fragment_load_the_unit_cannot_make_is_refused_by_the_verifier() {
    let mut private = wmma_tile_of("private", WmmaDtype::F16, WmmaShape::M16N16K16);
    private.locals.push(LocalDecl {
        ty: Ty::Array {
            elem: Box::new(Ty::F16),
            len: 256,
        },
        mutable: true,
    });
    let Statement::WmmaLoad { tile, .. } = &mut private.blocks[0].statements[2] else {
        panic!("not the A load");
    };
    *tile = Place {
        local: local(8),
        projection: vec![ProjectionElem::Index(local(4))],
    };
    let error = private.verify().unwrap_err();
    assert!(
        matches!(
            error.kind,
            VerifyErrorKind::MalformedPlace {
                reason: "a subgroup's fragment tile is a buffer element",
                ..
            }
        ),
        "{error}"
    );

    let mut narrow = wmma_tile_of("narrow", WmmaDtype::Bf16, WmmaShape::M4N8K8);
    // In place of the accumulator's zero, so the body is well formed but for the tile's element.
    narrow.blocks[0].statements[1] = Statement::WmmaLoad {
        role: FragmentRole::Accumulator,
        dtype: WmmaDtype::Bf16,
        shape: WmmaShape::M4N8K8,
        tile: Place {
            local: local(1),
            projection: vec![ProjectionElem::Deref, ProjectionElem::Index(local(4))],
        },
        stride: 8,
        dst: local(7),
    };
    let error = narrow.verify().unwrap_err();
    assert!(
        matches!(
            &error.kind,
            VerifyErrorKind::TypeMismatch {
                what: "fragment accumulator tile",
                expected: Ty::F32,
                found: Ty::BF16,
            }
        ),
        "{error}"
    );
}

/// A subgroup-held fragment op is the collective's: lanes that name different tiles, and a workgroup that does
/// not hold the 32 lanes, are faults and never a per-lane matmul.
///
/// Mutation: drop the tile agreement check in `fragment_run`, or its lane count check.
#[test]
fn a_fragment_op_needs_the_whole_collective_naming_one_tile() {
    assert_eq!(
        fragment_fault(&tiles_per_run_of_lanes(32, 1), 32),
        Fault::DivergentCollective {
            invariant: "the lanes name different tiles"
        }
    );
    assert_eq!(
        fragment_fault(&tiles_per_run_of_lanes(16, 16), 1),
        Fault::DivergentCollective {
            invariant: "the workgroup does not hold the whole collective"
        }
    );
}

/// The statements that expose a fragment's layout, which is per target, stay refused by name.
#[test]
fn the_layout_exposing_fragment_statements_are_refused_by_name() {
    let mut read_body = wmma_tile_of("element_read", WmmaDtype::F16, WmmaShape::M16N16K16);
    read_body.locals.push(LocalDecl {
        ty: Ty::F32,
        mutable: true,
    });
    read_body.blocks[0]
        .statements
        .push(Statement::WmmaElemRead {
            src: local(7),
            idx: 0,
            dst: local(8),
        });
    let mut buffers = [
        Buffer::from_halves(Ty::F16, &integers(256, 7)),
        Buffer::from_halves(Ty::F16, &integers(256, 8)),
        Buffer::from_f32s(&[0.0; 256]),
    ];
    let err = run(&read_body, [1, 1, 1], &mut buffers).unwrap_err();
    assert!(
        matches!(
            err,
            InterpError::Fault {
                fault: Fault::Unsupported {
                    statement: "WmmaElemRead"
                },
                ..
            }
        ),
        "{err}"
    );

    let mut write_body = wmma_tile_of("element_write", WmmaDtype::F16, WmmaShape::M16N16K16);
    write_body.blocks[0]
        .statements
        .push(Statement::WmmaElemWrite {
            dst: local(7),
            idx: 0,
            value: Operand::Const(Constant::F32(1.0)),
        });
    let err = run(&write_body, [1, 1, 1], &mut buffers).unwrap_err();
    assert!(
        matches!(
            err,
            InterpError::Fault {
                fault: Fault::Unsupported {
                    statement: "WmmaElemWrite"
                },
                ..
            }
        ),
        "{err}"
    );
}

/// A subgroup `WmmaLoadLds` requires every lane in the collective to name the same LDS `(array, base)`;
/// lanes passing divergent `base` indices fault with `Fault::DivergentCollective`.
///
/// Mutation: drop the `WmmaLoadLds` base-agreement check in `fragment_run`; lane 0 loads from base `0`
/// and broadcasts to all lanes without faulting.
#[test]
fn wmma_load_lds_with_divergent_base_faults_as_divergent_collective() {
    let mut body = wmma_tile_of("lds_divergent_base", WmmaDtype::F16, WmmaShape::M16N16K16);
    body.workgroup_locals.push(WorkgroupLocalDecl {
        elem_ty: Ty::F16,
        len: 512,
    });
    // Local 8 holds `LocalX`, so each lane names a distinct LDS base `0..32`.
    body.locals.push(LocalDecl {
        ty: Ty::Usize,
        mutable: false,
    });
    body.blocks = vec![
        BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::ThreadIndexCall {
                destination: Place::local(local(8)),
                dim: IndexAxis::LocalX,
                target: BlockId { index: 1 },
            },
        },
        BasicBlock {
            statements: vec![Statement::WmmaLoadLds {
                role: FragmentRole::Matrix(WmmaMat::A),
                dtype: WmmaDtype::F16,
                shape: WmmaShape::M16N16K16,
                array: 0,
                base: Operand::Copy(Place::local(local(8))),
                major: FragmentMajor::Row,
                stride: 16,
                dst: local(5),
            }],
            terminator: Terminator::Return,
        },
    ];
    assert_eq!(
        fragment_fault(&body, 1),
        Fault::DivergentCollective {
            invariant: "the lanes name different tiles"
        }
    );
}

/// FR-009: `Rvalue::Dot4I8Signed` verifier positive/negative cases, signed negative-byte dot product,
/// `i32` wrapping addition, and `serialize_grid` parity.
#[test]
fn dot4_i8_signed_verify_interp_and_serialize() {
    use crate::serialize::{Grid, serialize_grid};

    let slice_u32 = Ty::Ref {
        mutable: false,
        pointee: Box::new(Ty::Slice(Box::new(Ty::U32))),
    };
    let slice_i32 = Ty::Ref {
        mutable: false,
        pointee: Box::new(Ty::Slice(Box::new(Ty::I32))),
    };
    let slice_mut_i32 = Ty::Ref {
        mutable: true,
        pointee: Box::new(Ty::Slice(Box::new(Ty::I32))),
    };
    let build = |a_ty: Ty, b_ty: Ty, acc_ty: Ty, dst_ty: Ty| {
        let locals = vec![
            LocalDecl {
                ty: Ty::Unit,
                mutable: false,
            },
            LocalDecl {
                ty: slice_u32.clone(),
                mutable: false,
            },
            LocalDecl {
                ty: slice_u32.clone(),
                mutable: false,
            },
            LocalDecl {
                ty: slice_i32.clone(),
                mutable: false,
            },
            LocalDecl {
                ty: slice_mut_i32.clone(),
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Usize,
                mutable: false,
            },
            LocalDecl {
                ty: a_ty,
                mutable: false,
            },
            LocalDecl {
                ty: b_ty,
                mutable: false,
            },
            LocalDecl {
                ty: acc_ty,
                mutable: false,
            },
            LocalDecl {
                ty: dst_ty,
                mutable: false,
            },
        ];
        let idx = |p: u32| Place {
            local: local(p),
            projection: vec![ProjectionElem::Deref, ProjectionElem::Index(local(5))],
        };
        let mut body = Body::new(
            "dot4_test",
            4,
            locals,
            vec![
                BasicBlock {
                    statements: vec![],
                    terminator: Terminator::ThreadIndexCall {
                        destination: Place::local(local(5)),
                        dim: IndexAxis::X,
                        target: BlockId { index: 1 },
                    },
                },
                BasicBlock {
                    statements: vec![
                        Statement::Assign(
                            Place::local(local(6)),
                            Rvalue::Use(Operand::Copy(idx(1))),
                        ),
                        Statement::Assign(
                            Place::local(local(7)),
                            Rvalue::Use(Operand::Copy(idx(2))),
                        ),
                        Statement::Assign(
                            Place::local(local(8)),
                            Rvalue::Use(Operand::Copy(idx(3))),
                        ),
                        Statement::Assign(
                            Place::local(local(9)),
                            Rvalue::Dot4I8Signed {
                                a: Operand::Copy(Place::local(local(6))),
                                b: Operand::Copy(Place::local(local(7))),
                                acc: Operand::Copy(Place::local(local(8))),
                            },
                        ),
                        Statement::Assign(
                            idx(4),
                            Rvalue::Use(Operand::Copy(Place::local(local(9)))),
                        ),
                    ],
                    terminator: Terminator::Return,
                },
            ],
        );
        body.workgroup_size = [4, 1, 1];
        body
    };

    // Valid body verifies and executes signed negative bytes + i32 wrapping addition.
    let valid = build(Ty::U32, Ty::U32, Ty::I32, Ty::I32);
    valid.verify().unwrap();

    // Negative verifier cases: wrong `a`, wrong `b`, wrong `acc`, wrong `dst`.
    for (label, bad) in [
        ("a_i32", build(Ty::I32, Ty::U32, Ty::I32, Ty::I32)),
        ("b_f32", build(Ty::U32, Ty::F32, Ty::I32, Ty::I32)),
        ("acc_u32", build(Ty::U32, Ty::U32, Ty::U32, Ty::I32)),
        ("dst_u32", build(Ty::U32, Ty::U32, Ty::I32, Ty::U32)),
    ] {
        assert!(
            matches!(
                bad.verify().unwrap_err().kind,
                VerifyErrorKind::TypeMismatch { .. }
            ),
            "{label} should fail with TypeMismatch"
        );
    }

    let pack = |bytes: [i8; 4]| u32::from_le_bytes(bytes.map(|v| v as u8));
    let a = [
        pack([1, 2, 3, 4]),
        pack([-128, -1, 127, -50]),
        pack([127, 127, 127, 127]),
        pack([-128, -128, -128, -128]),
    ];
    let b = [
        pack([1, 1, 1, 1]),
        pack([2, -3, -1, 4]),
        pack([1, 0, 0, 0]),
        pack([-128, 127, -1, 1]),
    ];
    let acc = [1000i32, -100, i32::MAX, 0];
    let dot_ref = |x: [i8; 4], y: [i8; 4], c: i32| -> i32 {
        x.into_iter().zip(y).fold(c, |s, (xi, yi)| {
            s.wrapping_add(i32::from(xi) * i32::from(yi))
        })
    };
    let want = [
        dot_ref([1, 2, 3, 4], [1, 1, 1, 1], 1000),
        dot_ref([-128, -1, 127, -50], [2, -3, -1, 4], -100),
        dot_ref([127, 127, 127, 127], [1, 0, 0, 0], i32::MAX),
        dot_ref([-128, -128, -128, -128], [-128, 127, -1, 1], 0),
    ];

    let mut bufs = [
        Buffer::from_u32s(&a),
        Buffer::from_u32s(&b),
        Buffer::from_i32s(&acc),
        Buffer::from_i32s(&[0; 4]),
    ];
    run(&valid, [1, 1, 1], &mut bufs).unwrap();
    assert_eq!(bufs[3].to_i32s().unwrap(), want);

    // Grid serialization accepts Dot4I8Signed and agrees bit-for-bit.
    let serialized = serialize_grid(&valid, Grid { threads: [4, 1, 1] }).unwrap();
    let mut ser_bufs = [
        Buffer::from_u32s(&a),
        Buffer::from_u32s(&b),
        Buffer::from_i32s(&acc),
        Buffer::from_i32s(&[0; 4]),
    ];
    run(&serialized, [1, 1, 1], &mut ser_bufs).unwrap();
    assert_eq!(ser_bufs[3].to_i32s().unwrap(), want);
}

/// FR-012: `WmmaDtype::S8` + `Statement::WmmaPackS8` under both `LaneMap::Rdna3` and
/// `LaneMap::NvptxM16N8K16`: verifier positive/negative checks, `serialize_grid` refusal, and
/// interpreter end-to-end 16x16x16 signed-int8 matmul simulation.
#[test]
fn s8_wmma_pack_verify_serialize_and_interp_for_both_lane_maps() {
    use crate::serialize::{Grid, SerializeError, serialize_grid};
    use crate::{FragmentMajor, FragmentTy, LaneMap, WorkgroupLocalDecl};

    assert_eq!(WmmaDtype::S8.accumulator_ty(), Ty::I32);
    assert_eq!(WmmaDtype::F16.accumulator_ty(), Ty::F32);
    assert_eq!(WmmaDtype::Bf16.accumulator_ty(), Ty::F32);

    // Generate deterministic 16x16 signed int8 A and B tiles.
    let mut a_i8 = [0i8; 256];
    let mut b_i8 = [0i8; 256];
    for i in 0..256 {
        a_i8[i] = ((i as i32 * 37 - 111) % 255 - 127) as i8;
        b_i8[i] = ((i as i32 * 53 + 19) % 255 - 127) as i8;
    }
    let mut want = [0i32; 256];
    for r in 0..16 {
        for c in 0..16 {
            let mut sum = 0i32;
            for k in 0..16 {
                sum = sum.wrapping_add(i32::from(a_i8[r * 16 + k]) * i32::from(b_i8[k * 16 + c]));
            }
            want[r * 16 + c] = sum;
        }
    }

    // Pack A as row-major 16x4 u32 words and B as col-major 16x4 u32 words (column n, k_word 0..4).
    let mut a_words = vec![0u32; 64];
    let mut b_words = vec![0u32; 64];
    for r in 0..16 {
        for kw in 0..4 {
            a_words[r * 4 + kw] = u32::from_le_bytes([
                a_i8[r * 16 + kw * 4] as u8,
                a_i8[r * 16 + kw * 4 + 1] as u8,
                a_i8[r * 16 + kw * 4 + 2] as u8,
                a_i8[r * 16 + kw * 4 + 3] as u8,
            ]);
            b_words[r * 4 + kw] = u32::from_le_bytes([
                b_i8[(kw * 4) * 16 + r] as u8,
                b_i8[(kw * 4 + 1) * 16 + r] as u8,
                b_i8[(kw * 4 + 2) * 16 + r] as u8,
                b_i8[(kw * 4 + 3) * 16 + r] as u8,
            ]);
        }
    }

    for layout in [LaneMap::Rdna3, LaneMap::NvptxM16N8K16, LaneMap::CdnaMfma] {
        let slice_u32 = Ty::Ref {
            mutable: false,
            pointee: Box::new(Ty::Slice(Box::new(Ty::U32))),
        };
        let slice_mut_i32 = Ty::Ref {
            mutable: true,
            pointee: Box::new(Ty::Slice(Box::new(Ty::I32))),
        };
        let n_words = match layout {
            LaneMap::Rdna3 => 4,
            LaneMap::NvptxM16N8K16 => 2,
            LaneMap::CdnaMfma => 1,
        };
        let n_lanes = layout.subgroup_lanes() as usize;
        // Per-lane pre-indexed word buffers (n_lanes * n_words) so each lane loads its own words
        // and feeds them into `WmmaPackS8`.
        let mut lane_a = vec![0u32; n_lanes * n_words];
        let mut lane_b = vec![0u32; n_lanes * n_words];
        for lane in 0..n_lanes {
            match layout {
                LaneMap::Rdna3 => {
                    let rc = lane % 16;
                    for kw in 0..4 {
                        lane_a[lane * 4 + kw] = a_words[rc * 4 + kw];
                        lane_b[lane * 4 + kw] = b_words[rc * 4 + kw];
                    }
                }
                LaneMap::NvptxM16N8K16 => {
                    let group = lane / 4;
                    let tid = lane % 4;
                    lane_a[lane * 2] = a_words[group * 4 + tid];
                    lane_a[lane * 2 + 1] = a_words[(group + 8) * 4 + tid];
                    lane_b[lane * 2] = b_words[group * 4 + tid];
                    lane_b[lane * 2 + 1] = b_words[(group + 8) * 4 + tid];
                }
                LaneMap::CdnaMfma => {
                    let group = lane / 16;
                    let rc = lane % 16;
                    lane_a[lane] = a_words[rc * 4 + group];
                    lane_b[lane] = b_words[rc * 4 + group];
                }
            }
        }

        // Locals:
        // _0 unit, _1 a_buf &[u32], _2 b_buf &[u32], _3 out &mut [i32],
        // _4 lane usize, _5 base usize, _6 zero usize,
        // _7 frag_a, _8 frag_b, _9 frag_c,
        // _10..(_10+n_words) idx locals, then a_w locals, then b_w locals.
        let mut locals = vec![
            LocalDecl {
                ty: Ty::Unit,
                mutable: false,
            },
            LocalDecl {
                ty: slice_u32.clone(),
                mutable: false,
            },
            LocalDecl {
                ty: slice_u32,
                mutable: false,
            },
            LocalDecl {
                ty: slice_mut_i32,
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Usize,
                mutable: false,
            },
            LocalDecl {
                ty: Ty::Usize,
                mutable: false,
            },
            LocalDecl {
                ty: Ty::Usize,
                mutable: false,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::matrix_major(
                    WmmaMat::A,
                    WmmaDtype::S8,
                    WmmaShape::M16N16K16,
                    FragmentMajor::Row,
                )),
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::matrix_major(
                    WmmaMat::B,
                    WmmaDtype::S8,
                    WmmaShape::M16N16K16,
                    FragmentMajor::Col,
                )),
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::accumulator(WmmaDtype::S8, WmmaShape::M16N16K16)),
                mutable: true,
            },
        ];
        let mut stmts = vec![
            Statement::Assign(
                Place::local(local(5)),
                Rvalue::BinaryOp(
                    BinOp::Mul,
                    Operand::Copy(Place::local(local(4))),
                    Operand::Const(Constant::Usize(n_words as u64)),
                ),
            ),
            Statement::Assign(Place::local(local(6)), Rvalue::Use(constant(0))),
            Statement::WmmaZero {
                dtype: WmmaDtype::S8,
                shape: WmmaShape::M16N16K16,
                dst: local(9),
            },
        ];
        let mut a_ops = Vec::new();
        let mut b_ops = Vec::new();
        for w in 0..n_words {
            let idx_l = Local {
                index: locals.len() as u32,
            };
            locals.push(LocalDecl {
                ty: Ty::Usize,
                mutable: false,
            });
            let aw_l = Local {
                index: locals.len() as u32,
            };
            locals.push(LocalDecl {
                ty: Ty::U32,
                mutable: false,
            });
            let bw_l = Local {
                index: locals.len() as u32,
            };
            locals.push(LocalDecl {
                ty: Ty::U32,
                mutable: false,
            });
            stmts.push(Statement::Assign(
                Place::local(idx_l),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    Operand::Copy(Place::local(local(5))),
                    Operand::Const(Constant::Usize(w as u64)),
                ),
            ));
            stmts.push(Statement::Assign(
                Place::local(aw_l),
                Rvalue::Use(Operand::Copy(Place {
                    local: local(1),
                    projection: vec![ProjectionElem::Deref, ProjectionElem::Index(idx_l)],
                })),
            ));
            stmts.push(Statement::Assign(
                Place::local(bw_l),
                Rvalue::Use(Operand::Copy(Place {
                    local: local(2),
                    projection: vec![ProjectionElem::Deref, ProjectionElem::Index(idx_l)],
                })),
            ));
            a_ops.push(Operand::Copy(Place::local(aw_l)));
            b_ops.push(Operand::Copy(Place::local(bw_l)));
        }
        stmts.push(Statement::WmmaPackS8 {
            which: WmmaMat::A,
            layout,
            words: a_ops.into_boxed_slice(),
            dst: local(7),
        });
        stmts.push(Statement::WmmaPackS8 {
            which: WmmaMat::B,
            layout,
            words: b_ops.into_boxed_slice(),
            dst: local(8),
        });
        stmts.push(Statement::WmmaMma {
            dtype: WmmaDtype::S8,
            shape: WmmaShape::M16N16K16,
            a: local(7),
            b: local(8),
            c: local(9),
            dst: local(9),
        });
        stmts.push(Statement::WmmaStore {
            dtype: WmmaDtype::S8,
            shape: WmmaShape::M16N16K16,
            tile: Place {
                local: local(3),
                projection: vec![ProjectionElem::Deref, ProjectionElem::Index(local(6))],
            },
            stride: 16,
            src: local(9),
        });

        let mut body = Body::new(
            "s8_wmma",
            3,
            locals,
            vec![
                BasicBlock {
                    statements: vec![],
                    terminator: Terminator::ThreadIndexCall {
                        destination: Place::local(local(4)),
                        dim: IndexAxis::LocalX,
                        target: BlockId { index: 1 },
                    },
                },
                BasicBlock {
                    statements: stmts,
                    terminator: Terminator::Return,
                },
            ],
        );
        body.workgroup_size = [n_lanes as u32, 1, 1];
        body.verify().unwrap();

        // serialize_grid refuses WmmaPackS8 as Subgroup.
        assert_eq!(
            serialize_grid(
                &body,
                Grid {
                    threads: [n_lanes as u32, 1, 1]
                }
            )
            .unwrap_err(),
            SerializeError::Subgroup
        );

        let mut bufs = [
            Buffer::from_u32s(&lane_a),
            Buffer::from_u32s(&lane_b),
            Buffer::from_i32s(&[0; 256]),
        ];
        run(&body, [1, 1, 1], &mut bufs).unwrap();
        assert_eq!(bufs[2].to_i32s().unwrap(), want, "{layout:?}");

        // Negative verifier checks: wrong word count, non-U32 word, wrong WmmaElemRead dst type,
        // and non-U32 LDS array for S8 WmmaLoadLds.
        let mut wrong_count = body.clone();
        if let Some(Statement::WmmaPackS8 { words, .. }) = wrong_count.blocks[1]
            .statements
            .iter_mut()
            .find(|s| matches!(s, Statement::WmmaPackS8 { .. }))
        {
            *words = Vec::new().into_boxed_slice();
        }
        assert!(matches!(
            wrong_count.verify().unwrap_err().kind,
            VerifyErrorKind::WmmaPackWordCount { .. }
        ));

        let mut bad_elem_read = body.clone();
        let f32_dst = Local {
            index: bad_elem_read.locals.len() as u32,
        };
        bad_elem_read.locals.push(LocalDecl {
            ty: Ty::F32,
            mutable: true,
        });
        bad_elem_read.blocks[1]
            .statements
            .push(Statement::WmmaElemRead {
                src: local(9),
                idx: 0,
                dst: f32_dst,
            });
        assert!(matches!(
            bad_elem_read.verify().unwrap_err().kind,
            VerifyErrorKind::TypeMismatch {
                what: "fragment element",
                expected: Ty::I32,
                found: Ty::F32,
            }
        ));

        let mut bad_lds = body.clone();
        bad_lds.workgroup_locals.push(WorkgroupLocalDecl {
            elem_ty: Ty::F16,
            len: 64,
        });
        bad_lds.blocks[1].statements.push(Statement::WmmaLoadLds {
            role: FragmentRole::Matrix(WmmaMat::A),
            dtype: WmmaDtype::S8,
            shape: WmmaShape::M16N16K16,
            array: 0,
            base: constant(0),
            major: FragmentMajor::Row,
            stride: 4,
            dst: local(7),
        });
        assert!(matches!(
            bad_lds.verify().unwrap_err().kind,
            VerifyErrorKind::TypeMismatch {
                what: "S8 fragment matrix LDS array element",
                expected: Ty::U32,
                found: Ty::F16,
            }
        ));
    }
}

/// On `LaneMap::Rdna3`, `WmmaPackS8` requires lanes `16..32` to supply the exact same 4 words as
/// lanes `0..16`. Diverging in the upper half-wave must fault with `Fault::DivergentCollective`.
///
/// Mutation: drop the `lane_in_sub >= 16` comparison in `Workgroup::wmma_pack_s8`; the divergent
/// upper half-wave is silently ignored and this test fails.
#[test]
fn rdna3_wmma_pack_s8_faults_when_upper_half_wave_diverges() {
    use crate::{FragmentMajor, FragmentTy, LaneMap};

    let slice_u32 = Ty::Ref {
        mutable: false,
        pointee: Box::new(Ty::Slice(Box::new(Ty::U32))),
    };
    // Locals: _0 unit, _1 words &[u32], _2 lane usize, _3 base usize, _4 frag_a,
    // followed by 4 (idx, word) pairs.
    let mut locals = vec![
        LocalDecl {
            ty: Ty::Unit,
            mutable: false,
        },
        LocalDecl {
            ty: slice_u32,
            mutable: false,
        },
        LocalDecl {
            ty: Ty::Usize,
            mutable: false,
        },
        LocalDecl {
            ty: Ty::Usize,
            mutable: false,
        },
        LocalDecl {
            ty: Ty::Fragment(FragmentTy::matrix_major(
                WmmaMat::A,
                WmmaDtype::S8,
                WmmaShape::M16N16K16,
                FragmentMajor::Row,
            )),
            mutable: true,
        },
    ];
    let mut stmts = vec![Statement::Assign(
        Place::local(local(3)),
        Rvalue::BinaryOp(
            BinOp::Mul,
            Operand::Copy(Place::local(local(2))),
            Operand::Const(Constant::Usize(4)),
        ),
    )];
    let mut word_ops = Vec::with_capacity(4);
    for w in 0..4u64 {
        let idx_l = Local {
            index: locals.len() as u32,
        };
        locals.push(LocalDecl {
            ty: Ty::Usize,
            mutable: false,
        });
        let val_l = Local {
            index: locals.len() as u32,
        };
        locals.push(LocalDecl {
            ty: Ty::U32,
            mutable: false,
        });
        stmts.push(Statement::Assign(
            Place::local(idx_l),
            Rvalue::BinaryOp(
                BinOp::Add,
                Operand::Copy(Place::local(local(3))),
                Operand::Const(Constant::Usize(w)),
            ),
        ));
        stmts.push(Statement::Assign(
            Place::local(val_l),
            Rvalue::Use(Operand::Copy(Place {
                local: local(1),
                projection: vec![ProjectionElem::Deref, ProjectionElem::Index(idx_l)],
            })),
        ));
        word_ops.push(Operand::Copy(Place::local(val_l)));
    }
    stmts.push(Statement::WmmaPackS8 {
        which: WmmaMat::A,
        layout: LaneMap::Rdna3,
        words: word_ops.into_boxed_slice(),
        dst: local(4),
    });

    let mut body = Body::new(
        "rdna3_divergent_pack",
        1,
        locals,
        vec![
            BasicBlock {
                statements: vec![],
                terminator: Terminator::ThreadIndexCall {
                    destination: Place::local(local(2)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            },
            BasicBlock {
                statements: stmts,
                terminator: Terminator::Return,
            },
        ],
    );
    body.workgroup_size = [32, 1, 1];
    body.verify().unwrap();

    // Baseline: lanes 16..32 match lanes 0..16 -> succeeds.
    let mut words = vec![0u32; 32 * 4];
    for lane in 0..32 {
        let rc = (lane % 16) as u32;
        for kw in 0..4 {
            words[lane * 4 + kw] = rc * 10 + kw as u32;
        }
    }
    let mut ok_bufs = [Buffer::from_u32s(&words)];
    run(&body, [1, 1, 1], &mut ok_bufs).unwrap();

    // Diverge a single word on lane 21 (upper half-wave counterpart of lane 5).
    words[21 * 4 + 2] ^= 1;
    let mut bad_bufs = [Buffer::from_u32s(&words)];
    let err = run(&body, [1, 1, 1], &mut bad_bufs).unwrap_err();
    assert!(
        matches!(
            err,
            InterpError::Fault {
                lane: 21,
                fault: Fault::DivergentCollective {
                    invariant: "RDNA3 WmmaPackS8 lanes 16..32 must replicate lanes 0..16"
                },
                ..
            }
        ),
        "expected DivergentCollective on lane 21, got {err:?}"
    );
}
