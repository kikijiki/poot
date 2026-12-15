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
/// Mutation: ignore `stride` in `tile_index` (use the tile's own width); or start every `WmmaMma` sum at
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
