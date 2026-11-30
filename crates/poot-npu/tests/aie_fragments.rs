//! POOT-1664: the AIE2p's bf16 matrix fragment on XDNA2, the real device. A fragment tile program is a
//! one-thread body of `Wmma*` statements over the 4x8x8 tile; the real Peano compiles it to the core's
//! `vmac.f`, the IRON driver links it and XRT runs it.
//!
//! No planned equation schedules fragments on an AIE core yet, so these rows hand the compiler their bodies.
//! The data is integer-valued and small, so every partial sum is exact and the unit's faithful adds must
//! give the serial matmul's bits. Rows take `/tmp/poot-npu.lock`; a box without the NPU or the toolchain
//! fails them under `POOT_REQUIRE_NPU=1`.

#![cfg(feature = "xdna")]

mod common;

use std::path::Path;

use poot_codegen::{CodegenTarget, compile};
use poot_eval::test_support::StepFixture;
use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_graph_ir::{Builder, FragmentDtype, OperandPrecision, Slot, TensorType};
use poot_kernel_ir::interp::{self, Buffer};
use poot_kernel_ir::test_support::wmma_tile_of;
use poot_kernel_ir::{
    Body, Constant, Local, LocalDecl, Operand, Place, ProjectionElem, Rvalue, Statement, Ty,
    WmmaDtype, WmmaShape,
};
use poot_npu::XdnaConfig;
use poot_quant::weights::WeightStore;
use poot_target::{AieElement, AieTargetId};
use poot_tensor::HostTensor;
use poot_tensor::float::f32_to_bf16;

use common::linked::{Loaded, Tile};
use common::{device, slot_key};

const M: usize = 4;
const N: usize = 8;
/// The contracted extent of one fragment.
const K: usize = 8;

/// `C[4, 8] = A[4, 8 blocks] @ B[8 blocks, 8]` on the AIE core: one `[4, 8] x [8, 8]` fragment tile per
/// block, all into one accumulator. One block is the plain tile fixture. With several, a block's `A` tile
/// starts `8 j` elements into rows `8 blocks` apart and its `B` tile at row `8 j`, so the loads are strided
/// and based.
fn program(blocks: usize) -> Body {
    let mut body = wmma_tile_of("poot_aie_kernel", WmmaDtype::Bf16, WmmaShape::M4N8K8);
    if blocks == 1 {
        return body;
    }
    // The fixture's statements: [idx0 = 0, zero, load a, load b, mma, store].
    let template = body.blocks[0].statements.clone();
    // 8: where the block's `A` tile starts; 9: where its `B` tile does.
    for _ in 0..2 {
        body.locals.push(LocalDecl {
            ty: Ty::Usize,
            mutable: true,
        });
    }
    let set = |local: u32, value: usize| {
        Statement::Assign(
            Place::local(Local { index: local }),
            Rvalue::Use(Operand::Const(Constant::Usize(value as u64))),
        )
    };
    let load_at = |statement: &Statement, local: u32, row_stride: usize| {
        let mut statement = statement.clone();
        let Statement::WmmaLoad { tile, stride, .. } = &mut statement else {
            panic!("not a fragment load: {statement:?}");
        };
        tile.projection = vec![
            ProjectionElem::Deref,
            ProjectionElem::Index(Local { index: local }),
        ];
        *stride = row_stride as u32;
        statement
    };
    let mut statements = vec![template[0].clone(), template[1].clone()];
    for block in 0..blocks {
        statements.extend([
            set(8, block * K),
            set(9, block * K * N),
            load_at(&template[2], 8, blocks * K),
            load_at(&template[3], 9, N),
            template[4].clone(),
        ]);
    }
    statements.push(template[5].clone());
    body.blocks[0].statements = statements;
    body
}

fn tile(blocks: usize) -> Tile {
    let dims = |rows: usize, cols: usize| vec![rows as u64, cols as u64];
    Tile {
        body: program(blocks),
        inputs: vec![
            (AieElement::Bf16, dims(M, blocks * K)),
            (AieElement::Bf16, dims(blocks * K, N)),
        ],
        out: (AieElement::F32, dims(M, N)),
    }
}

/// `len` integers in `-128 ..= 127` from `seed`: exact in bf16, and no transpose of a tile of them is itself.
fn integers(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) % 256) as f32 - 128.0
        })
        .collect()
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
        .collect()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The CPU oracle's `[4, k] @ [k, 8]` over operands read as bf16, accumulated in f32: the semantics a bf16
/// matrix unit implements.
fn oracle(k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let builder = Builder::for_tests();
    let x = builder
        .slot_named(Slot::Activation, "a", TensorType::f32(vec![M, k]))
        .unwrap();
    let y = builder
        .slot_named(Slot::Activation, "b", TensorType::f32(vec![k, N]))
        .unwrap();
    let product = builder
        .matmul_as(x, y, OperandPrecision::Narrow(FragmentDtype::Bf16))
        .unwrap();
    let graph = builder.finish(product).unwrap();
    let store = WeightStore::builder().build();
    let step = |name: &str, shape: Vec<usize>, values: &[f32]| StepFixture {
        key: slot_key(name),
        tensor: HostTensor::f32(shape, values.to_vec()),
    };
    let out = oracle_for(&graph, &store)(&[step("a", vec![M, k], a), step("b", vec![k, N], b)]);
    out.to_f32().unwrap().to_vec()
}

/// The reference interpreter's result of the same body the NPU runs.
fn interpreted(body: &Body, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut buffers = [
        Buffer::from_halves(Ty::BF16, a),
        Buffer::from_halves(Ty::BF16, b),
        Buffer::from_f32s(&[f32::NAN; M * N]),
    ];
    interp::run(body, [1, 1, 1], &mut buffers).expect("the interpreter runs the tile");
    buffers[2].to_f32s().unwrap()
}

/// How many `vmac.f` the real Peano's core object of `body` holds, by its own disassembler.
fn vmacs_in_the_core_object(body: &Body) -> usize {
    let dir = poot_test_util::unique_temp_path("npu-fragment-object");
    std::fs::create_dir_all(&*dir).unwrap();
    let object = dir.join("tile.o");
    compile(body, CodegenTarget::AieCore, &object).expect("Peano compiles the fragment tile");
    let llc = std::env::var("POOT_AIE_LLC").expect("the NPU shell names Peano's llc");
    let objdump = Path::new(&llc).with_file_name("llvm-objdump");
    let output = std::process::Command::new(&objdump)
        .arg("-d")
        .arg(&object)
        .output()
        .expect("Peano's llvm-objdump runs");
    assert!(output.status.success(), "{output:?}");
    String::from_utf8_lossy(&output.stdout)
        .matches("vmac.f")
        .count()
}

/// POOT-1664 SC-002: a `[4, 8] x [8, 8]` bf16 fragment tile program compiles for the AIE core to one
/// `vmac.f` per `k`, runs on XDNA2, and equals the CPU oracle bit for bit on integer-valued data; so does a
/// second tile of the same region that accumulates three such tiles, loaded strided out of wider operands,
/// into one accumulator. The device reports the matrix unit the lowering is for.
///
/// Mutation: transpose `B` in `emit_wmma_load_aie` (lane `col * rows + row` for the `B` fragment): the NPU
/// differs from the oracle (every element of the first tile, where the row stops).
#[test]
fn bf16_fragment_tile_programs_equal_the_oracle_on_the_npu() {
    let Some((_lock, mut device)) = device(XdnaConfig::default()) else {
        return;
    };
    assert_eq!(
        device.caps().matrix_units,
        AieTargetId::Xdna2.matrix_units()
    );
    let blocks = [1, 3];
    for blocks in blocks {
        assert_eq!(
            vmacs_in_the_core_object(&program(blocks)),
            8 * blocks,
            "{blocks} blocks"
        );
    }
    let tiles: Vec<Tile> = blocks.map(tile).into();
    let loaded = Loaded::new(&mut device, &tiles);
    for round in 0..4u32 {
        let operands: Vec<(Vec<f32>, Vec<f32>)> = blocks
            .iter()
            .map(|&blocks| {
                let seed = 100 * round + blocks as u32;
                (
                    integers(M * blocks * K, seed),
                    integers(blocks * K * N, seed + 50),
                )
            })
            .collect();
        let inputs: Vec<Vec<u8>> = operands
            .iter()
            .flat_map(|(a, b)| [bf16_bytes(a), bf16_bytes(b)])
            .collect();
        let got = loaded.run(&mut device, &inputs);
        for ((&blocks, tile), ((a, b), got)) in
            blocks.iter().zip(&tiles).zip(operands.iter().zip(&got))
        {
            let want = oracle(blocks * K, a, b);
            assert_eq!(
                bits(&interpreted(&tile.body, a, b)),
                bits(&want),
                "round {round}, {blocks} blocks: the interpreter"
            );
            let got = f32s(got);
            let differing = (0..M * N)
                .filter(|&i| got[i].to_bits() != want[i].to_bits())
                .count();
            assert!(
                differing == 0,
                "round {round}, {blocks} blocks: {differing} of {} elements differ from the oracle; \
                 NPU {:?}, oracle {:?}",
                M * N,
                &got[..8],
                &want[..8]
            );
        }
    }
}
