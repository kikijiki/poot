//! The fragment statements against the scalar serial matmul over the same tile, on integer-valued data.

use crate::interp::{Buffer, Fault, InterpError, run};
use crate::test_support::wmma_tile_of;
use crate::{
    BasicBlock, BinOp, BlockId, Body, Constant, IndexAxis, Local, LocalDecl, Operand, Place,
    ProjectionElem, Rvalue, Statement, Terminator, Ty, WmmaDtype, WmmaShape,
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

/// A subgroup-held fragment op is the collective's: lanes that name different tiles, and a workgroup that does
/// not hold the 32 lanes, are faults and never a per-lane matmul.
///
/// Mutation: drop the tile agreement check in `fragment_run`, or its lane count check.
#[test]
fn a_fragment_op_needs_the_whole_collective_naming_one_tile() {
    assert_eq!(
        fragment_fault(&tiles_per_run_of_lanes(32, 1), 32),
        Fault::DivergentCollective("the lanes name different tiles")
    );
    assert_eq!(
        fragment_fault(&tiles_per_run_of_lanes(16, 16), 1),
        Fault::DivergentCollective("the workgroup does not hold the whole collective")
    );
}

/// The statements that expose a fragment's layout, which is per target, stay refused by name.
#[test]
fn the_layout_exposing_fragment_statements_are_refused_by_name() {
    let mut body = wmma_tile_of("element", WmmaDtype::F16, WmmaShape::M16N16K16);
    body.locals.push(LocalDecl {
        ty: Ty::F32,
        mutable: true,
    });
    body.blocks[0].statements.push(Statement::WmmaElemRead {
        src: local(7),
        idx: 0,
        dst: local(8),
    });
    let mut buffers = [
        Buffer::from_halves(Ty::F16, &integers(256, 7)),
        Buffer::from_halves(Ty::F16, &integers(256, 8)),
        Buffer::from_f32s(&[0.0; 256]),
    ];
    let err = run(&body, [1, 1, 1], &mut buffers).unwrap_err();
    assert!(
        matches!(
            err,
            InterpError::Fault {
                fault: Fault::Unsupported("WmmaElemRead"),
                ..
            }
        ),
        "{err}"
    );
}
