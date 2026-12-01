//! POOT-1663: BF16 on the XDNA2 core, on the real device. The core ABI moves BF16 buffers as stored, and every
//! core sets its rounding mode on entry, so a conversion to BF16 rounds to nearest, ties to even, as LLVM's
//! `fptrunc` means and the CPU oracle computes.
//!
//! No planned equation stores BF16 on an AIE core (a matrix-unit matmul rounds its F32 operands in its tile
//! program, `aie_contraction.rs`), so these rows hand the compiler their bodies: an ordinary
//! one-thread-per-element body, serialized into the core's loop as every AIE schedule is, then linked by the
//! real Peano and IRON driver and run through XRT.
//! Rows take `/tmp/poot-npu.lock`; a box without the NPU or the toolchain fails them under
//! `POOT_REQUIRE_NPU=1`.

#![cfg(feature = "xdna")]

mod common;

use poot_eval::test_support::StepFixture;
use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_graph_ir::{Builder, Slot, TensorType};
use poot_kernel_ir::serialize::{Grid, serialize_grid};
use poot_kernel_ir::{
    BasicBlock, BlockId, Body, IndexAxis, Local, LocalDecl, Operand, Place, ProjectionElem, Rvalue,
    Statement, Terminator, Ty,
};
use poot_npu::XdnaConfig;
use poot_quant::weights::WeightStore;
use poot_target::AieElement;
use poot_tensor::{DType, HostTensor};

use common::linked::{Loaded, Tile};
use common::{device, slot_key};

/// `out[i] = input[i]` (`convert` is `None`) or `out[i] = input[i] as convert`, over `n` elements, as the AIE
/// core's one-thread loop.
fn elementwise(n: usize, input: Ty, out: Ty, convert: Option<Ty>) -> Body {
    let slice = |mutable, element: Ty| Ty::Ref {
        mutable,
        pointee: Box::new(Ty::Slice(Box::new(element))),
    };
    let local = |index| Place::local(Local { index });
    let element = |param| Place {
        local: Local { index: param },
        projection: vec![
            ProjectionElem::Deref,
            ProjectionElem::Index(Local { index: 3 }),
        ],
    };
    let read = Operand::Copy(local(4));
    let value = match convert {
        Some(to) => Rvalue::Cast { to, operand: read },
        None => Rvalue::Use(read),
    };
    let body = Body {
        name: "poot_aie_kernel".into(),
        param_count: 2,
        locals: [
            Ty::Unit,
            slice(false, input.clone()),
            slice(true, out.clone()),
            Ty::Usize,
            input,
            out,
        ]
        .map(|ty| LocalDecl { ty, mutable: true })
        .into(),
        blocks: vec![
            BasicBlock {
                statements: Vec::new(),
                terminator: Terminator::ThreadIndexCall {
                    destination: local(3),
                    dim: IndexAxis::X,
                    target: BlockId { index: 1 },
                },
            },
            BasicBlock {
                statements: vec![
                    Statement::Assign(local(4), Rvalue::Use(Operand::Copy(element(1)))),
                    Statement::Assign(local(5), value),
                    Statement::Assign(element(2), Rvalue::Use(Operand::Copy(local(5)))),
                ],
                terminator: Terminator::Return,
            },
        ],
        workgroup_size: [1, 1, 1],
        workgroup_locals: Vec::new(),
        constant_tables: Vec::new(),
        index_width: Default::default(),
        unrolling: Default::default(),
    };
    let threads = u32::try_from(n).unwrap();
    serialize_grid(
        &body,
        Grid {
            threads: [threads, 1, 1],
        },
    )
    .expect("a per-element body serializes")
}

fn halves(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

/// F32 bit patterns whose BF16 rounding tells the modes apart, then a deterministic sample of other patterns,
/// 2048 cases in all: a sample of the 2^32, not every exponent or sign by construction. A BF16 keeps the top
/// 16 bits, so the low 16 bits decide the rounding: `0x8000` is a tie.
fn conversion_cases() -> Vec<u32> {
    let mut cases = vec![
        // Ties, the kept bits even then odd, of both signs: nearest-even goes down, then up.
        0x3F80_8000,
        0x3F81_8000,
        0xBF80_8000,
        0xBF81_8000,
        // Just above and just below a tie, of both signs.
        0x3F80_8001,
        0x3F80_7FFF,
        0xBF80_8001,
        0xBF80_7FFF,
        // A carry into the exponent, and the largest finite values: nearest-even overflows to infinity.
        0x3FFF_FFFF,
        0x7F7F_FFFF,
        0xFF7F_FFFF,
        0x7F7F_8000,
        0x7F7F_7FFF,
        // Exact values, signed zeros and infinities.
        0x3F80_0000,
        0xC2C8_0000,
        0x0000_0000,
        0x8000_0000,
        0x7F80_0000,
        0xFF80_0000,
        // Subnormals: kept, not flushed, and rounded the same way.
        0x0001_8000,
        0x8001_8000,
        0x0000_8000,
        0x0000_8001,
        0x8000_0001,
        0x007F_FFFF,
    ];
    // A linear congruential sample, skipping NaNs.
    let mut state = 0x1663_u32;
    while cases.len() < 2048 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        if !f32::from_bits(state).is_nan() {
            cases.push(state);
        }
    }
    cases
}

/// SC-001: a `Cast F32 -> BF16` over ties, negatives, overflow, subnormals and a sample of other patterns, run
/// on XDNA2 in a fresh hardware context, equals the CPU oracle (round to nearest, ties to even) bit for bit.
/// A fresh context's core rounds toward minus infinity until a body says otherwise.
///
/// Mutation: drop the `AIE_CORE_PROLOGUE` line from `emit_entry` in `poot-codegen`; the core rounds toward
/// minus infinity, so `0x3F818000` gives `0x3F81` where the oracle gives `0x3F82`.
#[test]
fn a_cast_to_bf16_rounds_to_nearest_even_on_the_npu() {
    let Some((_lock, mut device)) = device(XdnaConfig::default()) else {
        return;
    };
    let cases = conversion_cases();
    let n = cases.len();
    let values: Vec<f32> = cases.iter().map(|&bits| f32::from_bits(bits)).collect();

    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![n]))
        .unwrap();
    let narrowed = b.cast(x, DType::BF16).unwrap();
    let graph = b.finish(narrowed).unwrap();
    let store = WeightStore::builder().build();
    let want = oracle_for(&graph, &store)(&[StepFixture {
        key: slot_key("x"),
        tensor: HostTensor::f32(vec![n], values.clone()),
    }]);
    assert_eq!(want.dtype(), DType::BF16);
    let want = halves(want.view().bytes());

    let dims = vec![n as u64];
    let loaded = Loaded::new(
        &mut device,
        &[Tile {
            body: elementwise(n, Ty::F32, Ty::BF16, Some(Ty::BF16)),
            inputs: vec![(AieElement::F32, dims.clone())],
            out: (AieElement::Bf16, dims),
        }],
    );
    // The first run of a context this process just made.
    assert_eq!(device.kernel_runs(), 0);
    let input: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let got = halves(&loaded.run(&mut device, &[input])[0]);

    let wrong: Vec<String> = cases
        .iter()
        .zip(got.iter().zip(&want))
        .filter(|(_, (got, want))| got != want)
        .map(|(bits, (got, want))| format!("{bits:#010X}: NPU {got:#06X}, oracle {want:#06X}"))
        .collect();
    assert!(
        wrong.is_empty(),
        "{} of {n} conversions differ from the oracle; the first:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(16)].join("\n")
    );
    // The rows the card names, against literals, so the oracle is not the only witness.
    for (bits, expected) in [
        (0x3F81_8000_u32, 0x3F82_u16),
        (0xBF80_8001, 0xBF81),
        (0x7F7F_FFFF, 0x7F80),
    ] {
        let at = cases.iter().position(|&c| c == bits).unwrap();
        assert_eq!(got[at], expected, "{bits:#010X}");
    }
}

/// SC-002: BF16 bindings move as stored. A region that copies BF16 words runs on XDNA2 bit for bit over every
/// one of the 65536 patterns (NaN payloads and subnormals included), with a second tile copying a smaller
/// `[3, 4]` tensor, so each BF16 arena holds two tensors and the second sits at a BF16 element offset.
///
/// Mutation: map `Bf16` to `("float32", 4)` in `ELEMENTS` of `aie-link/poot-aie-link.py`; the link moves four
/// bytes per element, so the copy is not the input (or `aiecc` refuses the doubled buffers).
#[test]
fn bf16_bindings_move_as_stored_on_the_npu() {
    let Some((_lock, mut device)) = device(XdnaConfig::default()) else {
        return;
    };
    const CHUNK: usize = 4096;
    const SMALL: usize = 12;
    let copy = |n| elementwise(n, Ty::BF16, Ty::BF16, None);
    let tile = |n: usize, dims: Vec<u64>| Tile {
        body: copy(n),
        inputs: vec![(AieElement::Bf16, dims.clone())],
        out: (AieElement::Bf16, dims),
    };
    let tiles = [tile(CHUNK, vec![64, 64]), tile(SMALL, vec![3, 4])];
    let loaded = Loaded::new(&mut device, &tiles);
    let bytes = |words: &[u16]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
    for chunk in 0..(1 << 16) / CHUNK {
        let large: Vec<u16> = (0..CHUNK).map(|i| (chunk * CHUNK + i) as u16).collect();
        let small: Vec<u16> = (0..SMALL)
            .map(|i| (0x7F81 + chunk * SMALL + i) as u16)
            .collect();
        let got = loaded.run(&mut device, &[bytes(&large), bytes(&small)]);
        for (name, got, want) in [("[64, 64]", &got[0], &large), ("[3, 4]", &got[1], &small)] {
            let got = halves(got);
            if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                panic!(
                    "chunk {chunk}, tensor {name}, element {i}: the NPU copied {:#06X} as {:#06X}",
                    want[i], got[i]
                );
            }
        }
    }
}
