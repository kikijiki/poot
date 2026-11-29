//! Packed-linear payloads decode through the one scalar decoder.

use super::*;
use crate::decode::scalar::ScalarError;
use crate::format::{FloatFormat, ScaleEncoding};
use crate::test_support::formats::GGUF_FORMATS;

fn owner(bytes: &[u8]) -> StoredBytes {
    StoredBytes::from(bytes.to_vec())
}

fn payload(
    format: WeightFormat,
    shape: [usize; 2],
    weight_bytes: StoredBytes,
    scale_bytes: StoredBytes,
) -> PackedPayload {
    let weight = PackedWeight::try_new(format, shape).unwrap();
    PackedPayload::try_new(
        weight,
        [
            (SourceRole::Planar(PlanarRole::Codes), weight_bytes),
            (SourceRole::Planar(PlanarRole::Scale), scale_bytes),
        ],
    )
    .unwrap()
}

/// Logical row `row` of `payload`, through [`PackedPayload::decode_row`].
fn decoded_row(payload: &PackedPayload, row: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; payload.weight().shape()[1]];
    payload.decode_row(row, &mut out).unwrap();
    out
}

fn assert_decodes(payload: &PackedPayload, expected: &[([usize; 2], f32)]) {
    for &(coordinate, want) in expected {
        let got = decoded_row(payload, coordinate[0])[coordinate[1]];
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{coordinate:?}: {got:?} vs {want:?}"
        );
    }
}

/// A `[129, 130]` E4M3 weight with literal bytes at the 128x128 block corners and ragged edges
/// (every other byte zero), and one scale per block: 1, 2, 4, 8.
fn block_fp8_payload(format: WeightFormat, scales: &[u8]) -> PackedPayload {
    let mut weights = vec![0x00; 129 * 130];
    for (coordinate, byte) in [
        ([0, 0], 0x38),
        ([0, 127], 0x40),
        ([0, 128], 0x42),
        ([127, 129], 0xb8),
        ([128, 0], 0x01),
        ([128, 127], 0x30),
        ([128, 128], 0x3c),
        ([128, 129], 0x7e),
    ] {
        weights[coordinate[0] * 130 + coordinate[1]] = byte;
    }
    payload(
        format,
        [129, 130],
        StoredBytes::from(weights),
        owner(scales),
    )
}

#[test]
fn block_fp8_payload_decodes_block_corners_and_ragged_edges() {
    let expected = [
        ([0, 0], 1.0),
        ([0, 127], 2.0),
        ([0, 128], 5.0),
        ([127, 129], -2.0),
        ([128, 0], 1.0 / 128.0),
        ([128, 127], 2.0),
        ([128, 128], 12.0),
        ([128, 129], 3584.0),
    ];
    for (format, scales) in [
        (
            WeightFormat::E4m3Block128 {
                scale: ScaleEncoding::Bf16,
            },
            &[0x80, 0x3f, 0x00, 0x40, 0x80, 0x40, 0x00, 0x41][..],
        ),
        (
            WeightFormat::E4m3Block128 {
                scale: ScaleEncoding::F32,
            },
            &[
                0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x80, 0x40, 0x00, 0x00,
                0x00, 0x41,
            ][..],
        ),
        (
            WeightFormat::E4m3Block128 {
                scale: ScaleEncoding::E8m0,
            },
            &[0x7f, 0x80, 0x81, 0x82][..],
        ),
    ] {
        assert_decodes(&block_fp8_payload(format, scales), &expected);
    }
}

#[test]
fn block_fp8_payload_reads_one_byte_per_k_in_order() {
    let payload = payload(
        WeightFormat::E4m3Block128 {
            scale: ScaleEncoding::Bf16,
        },
        [1, 5],
        owner(&[0x38, 0x40, 0x42, 0xb8, 0x01]),
        owner(&[0x80, 0x3f]),
    );
    assert_decodes(
        &payload,
        &[
            ([0, 0], 1.0),
            ([0, 1], 2.0),
            ([0, 2], 2.5),
            ([0, 3], -1.0),
            ([0, 4], 1.0 / 512.0),
        ],
    );
}

#[test]
fn adjacent_e2m1_payload_decodes_nibble_order_and_ragged_blocks() {
    let mut weights = vec![0; 36];
    weights[0] = 0x51;
    weights[15] = 0xac;
    weights[16] = 0x62;
    weights[17] = 0x03;
    weights[18] = 0xe4;
    weights[33] = 0x19;
    weights[34] = 0xd5;
    weights[35] = 0x04;
    let payload = payload(
        WeightFormat::E2m1Row32,
        [2, 35],
        StoredBytes::from(weights),
        owner(&[0x7f, 0x80, 0x81, 0x7e]),
    );
    assert_decodes(
        &payload,
        &[
            ([0, 0], 0.5),
            ([0, 1], 3.0),
            ([0, 30], -2.0),
            ([0, 31], -1.0),
            ([0, 32], 2.0),
            ([0, 33], 8.0),
            ([0, 34], 3.0),
            ([1, 0], 8.0),
            ([1, 1], -16.0),
            ([1, 30], -2.0),
            ([1, 31], 2.0),
            ([1, 32], 1.5),
            ([1, 33], -1.5),
            ([1, 34], 1.0),
        ],
    );
}

/// The same byte `0x51` is K 0 and K 1 in the adjacent layout, but K 0 and K 16 in GGUF MXFP4's
/// half/half layout.
#[test]
fn adjacent_e2m1_is_not_gguf_mxfp4() {
    let mut weights = [0; 16];
    weights[0] = 0x51;
    let payload = payload(
        WeightFormat::E2m1Row32,
        [1, 32],
        owner(&weights),
        owner(&[0x7f]),
    );
    let mut mxfp4_block = [0; 17];
    mxfp4_block[0] = 0x7f;
    mxfp4_block[1] = 0x51;
    let mxfp4 = WeightFormat::Mxfp4.descriptor();
    assert_eq!(decoded_row(&payload, 0)[1], 3.0);
    assert_eq!(mxfp4.decode_block_value(&mxfp4_block, 1).unwrap(), 0.0);
    assert_eq!(mxfp4.decode_block_value(&mxfp4_block, 16).unwrap(), 3.0);
}

/// The byte offset of `format`'s `Scale` field, asserted byte-aligned (every block-32 scale is a
/// whole f16 or E8M0 byte, never a sub-byte piece).
fn scale_byte_offset(format: WeightFormat) -> usize {
    let OperandStorage::Blocks(layout) = format.descriptor().storage else {
        unreachable!("block-32 formats only")
    };
    let field = layout
        .field(OperandRole::Scale)
        .expect("every block-32 format has a Scale field");
    let bit = field.field.pieces[0].layout.bit(0);
    assert_eq!(
        bit % 8,
        0,
        "{format:?}: the Scale field must be byte-aligned"
    );
    (bit / 8) as usize
}

/// SC-003 (card 542a): `PackedPayload::try_new` refuses a non-finite `Float`-encoded field
/// (ADR-0101 decision 4) for every block-32 format, and accepts an all-zero block (zero
/// is a legitimate, not a refused, scale) of every one.
#[test]
fn block32_formats_refuse_non_finite_fields_and_accept_everything_else() {
    for format in GGUF_FORMATS.into_iter().filter(|format| {
        matches!(format.descriptor().storage, OperandStorage::Blocks(layout) if layout.values == 32)
    }) {
        let OperandStorage::Blocks(layout) = format.descriptor().storage else {
            unreachable!()
        };
        let weight = PackedWeight::try_new(format, [1, layout.values]).unwrap();
        let zero_block = vec![0u8; layout.bytes];
        PackedPayload::try_new(
            weight,
            [(SourceRole::Blocks, StoredBytes::from(zero_block))],
        )
        .unwrap_or_else(|error| panic!("{format:?}: an all-zero block must be valid: {error}"));
    }

    // MXFP4: `e` = 0xff (E8M0 NaN).
    let mxfp4 = PackedWeight::try_new(WeightFormat::Mxfp4, [1, 32]).unwrap();
    let mut mxfp4_block = vec![0u8; mxfp4.source_bytes(SourceRole::Blocks)];
    mxfp4_block[scale_byte_offset(WeightFormat::Mxfp4)] = 0xff;
    assert_eq!(
        PackedPayload::try_new(
            mxfp4,
            [(SourceRole::Blocks, StoredBytes::from(mxfp4_block))]
        )
        .unwrap_err(),
        PackedWeightError::NonFiniteField {
            format: WeightFormat::Mxfp4,
            role: SourceRole::Blocks,
            operand: OperandRole::Scale,
            element: 0,
        }
    );

    // Q8_0: `d` = f16 +infinity (0x7c00, scalar::tests::f16_decodes_normals_subnormals_and_specials_exactly).
    let q8_0 = PackedWeight::try_new(WeightFormat::Q8_0, [1, 32]).unwrap();
    let mut q8_0_block = vec![0u8; q8_0.source_bytes(SourceRole::Blocks)];
    let d = scale_byte_offset(WeightFormat::Q8_0);
    q8_0_block[d] = 0x00;
    q8_0_block[d + 1] = 0x7c;
    assert_eq!(
        PackedPayload::try_new(q8_0, [(SourceRole::Blocks, StoredBytes::from(q8_0_block))])
            .unwrap_err(),
        PackedWeightError::NonFiniteField {
            format: WeightFormat::Q8_0,
            role: SourceRole::Blocks,
            operand: OperandRole::Scale,
            element: 0,
        }
    );
}

/// card 542c: a stored act-order `g_idx` value that names no group - negative,
/// or `>= groups` - must be refused at `PackedPayload::try_new`, before any decoder (the CPU oracle
/// or a device kernel) ever reads it. `Codes`/`Zero`/`Scale` are all-zero (a legitimate payload for
/// every other field; only `GroupIndex` is under test here). Mutation: comment out the
/// `first_invalid_group_index` check in `validate_content` (`crates/poot-quant/src/lib.rs`); both
/// assertions below go red (`PackedPayload::try_new` builds instead of refusing). Reverted; see the
/// card's final report for the observed failure.
#[test]
fn gptq_act_order_refuses_negative_and_out_of_range_group_index() {
    let groups = 2usize;
    let format = WeightFormat::Gptq {
        groups: GroupMap::Indexed {
            groups: std::num::NonZeroUsize::new(groups).unwrap(),
        },
    };
    let weight = PackedWeight::try_new(format, [4, 8]).unwrap();

    let codes = vec![0u8; weight.source_bytes(SourceRole::Planar(PlanarRole::Codes))];
    let zero = vec![0u8; weight.source_bytes(SourceRole::Planar(PlanarRole::Zero))];
    let scale = vec![0u8; weight.source_bytes(SourceRole::Planar(PlanarRole::Scale))];
    let valid_g_idx: Vec<u8> = (0..8u32)
        .flat_map(|k| ((k % groups as u32) as i32).to_le_bytes())
        .collect();

    let build = |g_idx: Vec<u8>| {
        PackedPayload::try_new(
            weight,
            [
                (
                    SourceRole::Planar(PlanarRole::Codes),
                    StoredBytes::from(codes.clone()),
                ),
                (
                    SourceRole::Planar(PlanarRole::Zero),
                    StoredBytes::from(zero.clone()),
                ),
                (
                    SourceRole::Planar(PlanarRole::Scale),
                    StoredBytes::from(scale.clone()),
                ),
                (
                    SourceRole::Planar(PlanarRole::GroupIndex),
                    StoredBytes::from(g_idx),
                ),
            ],
        )
    };

    // Sanity: a valid g_idx (every value in 0..groups) is accepted.
    build(valid_g_idx.clone())
        .unwrap_or_else(|error| panic!("valid g_idx must be accepted: {error}"));

    // k=3 -> -1 (negative).
    let mut negative_g_idx = valid_g_idx.clone();
    negative_g_idx[3 * 4..3 * 4 + 4].copy_from_slice(&(-1i32).to_le_bytes());
    assert_eq!(
        build(negative_g_idx).unwrap_err(),
        PackedWeightError::GroupIndexOutOfRange {
            format,
            k: 3,
            value: -1,
            groups,
        }
    );

    // k=5 -> groups (out of range: valid values are 0..groups).
    let mut oob_g_idx = valid_g_idx;
    oob_g_idx[5 * 4..5 * 4 + 4].copy_from_slice(&(groups as i32).to_le_bytes());
    assert_eq!(
        build(oob_g_idx).unwrap_err(),
        PackedWeightError::GroupIndexOutOfRange {
            format,
            k: 5,
            value: groups as i64,
            groups,
        }
    );
}

/// Deterministic bytes for `rows` rows of whole `format` blocks, `row_values` values each, with a
/// distinct finite f16 super-scale `d` per row (and a finite `dmin` for Q4_K). ggml's `block_q8_0`
/// and `block_q4_K` both start with the f16 `d`; `block_q4_K`'s f16 `dmin` follows it. Every other
/// byte is xorshift noise: 8-bit and 4-bit codes and 6-bit sub-scales are finite at every value.
fn distinct_block_rows(format: WeightFormat, rows: usize, row_values: usize) -> Vec<u8> {
    let OperandStorage::Blocks(layout) = format.descriptor().storage else {
        unreachable!("block formats only")
    };
    let blocks_per_row = row_values / layout.values;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut bytes: Vec<u8> = (0..rows * blocks_per_row * layout.bytes)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect();
    // f16 1.0, 2.0, -0.5, 4.0, ...: one super-scale per row.
    const D: [u16; 4] = [0x3c00, 0x4000, 0xb800, 0x4400];
    for (index, block) in bytes.chunks_exact_mut(layout.bytes).enumerate() {
        let row = index / blocks_per_row;
        block[0..2].copy_from_slice(&D[row % D.len()].to_le_bytes());
        if format == WeightFormat::Q4_K {
            // dmin = f16 0.25.
            block[2..4].copy_from_slice(&0x3400u16.to_le_bytes());
        }
    }
    bytes
}

/// Mutant H0 (mutants-m4.md), now at `PackedPayload::decode_row`'s block-branch row offset
/// (`crates/poot-quant/src/lib.rs:638`, `let start = row * row_bytes;`): made `/`, every row below
/// `row_bytes` decodes row 0. Each row of a multi-row block payload must decode as that row's own
/// bytes through the one block decoder. (The per-element `PackedPayload::decode`, where the design
/// doc found H0, had no production caller and was deleted.)
#[test]
fn block_payload_decode_reads_the_addressed_row() {
    for (format, shape) in [
        (WeightFormat::Q8_0, [3, 64]),
        (WeightFormat::Q4_K, [3, 256]),
    ] {
        let weight = PackedWeight::try_new(format, shape).unwrap();
        let bytes = distinct_block_rows(format, shape[0], shape[1]);
        let row_bytes = bytes.len() / shape[0];
        let payload = PackedPayload::try_new(
            weight,
            [(SourceRole::Blocks, StoredBytes::from(bytes.clone()))],
        )
        .unwrap();
        let mut rows = Vec::new();
        for (row, row_source) in bytes.chunks_exact(row_bytes).enumerate() {
            let mut want = vec![0.0f32; shape[1]];
            format
                .descriptor()
                .decode_blocks(row_source, &mut want)
                .unwrap();
            let got = decoded_row(&payload, row);
            for (column, (got, want)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{format:?} [{row}, {column}]: {got:?} vs {want:?}"
                );
            }
            rows.push(want);
        }
        assert!(
            rows[0] != rows[1] && rows[1] != rows[2] && rows[0] != rows[2],
            "{format:?}: the fixture rows must decode differently"
        );
    }
}

/// Mutant M2 (mutants-m4.md) was `PackedPayload::decode`'s coordinate bounds check; that method is
/// deleted, and `decode_row` (`crates/poot-quant/src/lib.rs:620` `row >= shape[0]`, `:627`
/// `out.len() != shape[1]`) owns the same guard. A row past the end is `Coordinate`, and an output
/// one value short or long is `RowOutput`, never a slice panic or a partial decode.
#[test]
fn decode_row_refuses_a_row_or_output_outside_the_shape() {
    let q8_0 = WeightFormat::Q8_0;
    let block = PackedPayload::try_new(
        PackedWeight::try_new(q8_0, [3, 64]).unwrap(),
        [(
            SourceRole::Blocks,
            StoredBytes::from(distinct_block_rows(q8_0, 3, 64)),
        )],
    )
    .unwrap();
    let planar_format = WeightFormat::E4m3Block128 {
        scale: ScaleEncoding::E8m0,
    };
    let planar = block_fp8_payload(planar_format, &[0x7f, 0x80, 0x81, 0x82]);
    for (payload, format, shape) in [
        (&block, q8_0, [3, 64]),
        (&planar, planar_format, [129, 130]),
    ] {
        let mut row = vec![0.0f32; shape[1]];
        assert_eq!(
            payload.decode_row(shape[0], &mut row),
            Err(ScalarError::Coordinate {
                format,
                coordinate: [shape[0], 0],
                shape,
            }),
            "{format:?} row {}",
            shape[0]
        );
        for len in [shape[1] - 1, shape[1] + 1] {
            let mut out = vec![0.0f32; len];
            assert_eq!(
                payload.decode_row(0, &mut out),
                Err(ScalarError::RowOutput {
                    format,
                    k: shape[1],
                    len,
                }),
                "{format:?} output of {len}"
            );
        }
    }
}

/// A Q8_0 `[rows, 64]` payload built deferred (two 34-byte blocks a row), every block finite except the
/// `bad` ones, whose f16 scale is a NaN.
fn deferred_q8(rows: usize, bad: &[usize]) -> PackedPayload {
    let weight = PackedWeight::try_new(WeightFormat::Q8_0, [rows, 64]).unwrap();
    let mut bytes = vec![0u8; weight.source_bytes(SourceRole::Blocks)];
    for block in bad {
        bytes[block * 34..block * 34 + 2].copy_from_slice(&0x7e00u16.to_le_bytes());
    }
    PackedPayload::try_new_deferred(weight, [(SourceRole::Blocks, owner(&bytes))]).unwrap()
}

/// POOT-1416: the content check of a deferred payload runs on exactly the blocks a read touches, whatever
/// the read's alignment: a range that ends inside a bad block, starts inside one, or lies wholly inside one
/// is refused, and a range that stops one byte short of the bad block, or starts one byte past it, is clean
/// (an edge block is checked whole, never by the bytes of the range alone). The reported element is the
/// first element of the bad block.
///
/// Mutation: in `read_verified`, check only the whole blocks of the range (skip the `edges` loop); the
/// ranges that touch the bad block at an edge are admitted and this row goes red.
#[test]
fn a_deferred_read_checks_every_block_it_touches_at_any_alignment() {
    // Bad block 3 spans bytes 102..136 (rows of two blocks: block 3 is row 1's second block).
    let payload = deferred_q8(4, &[3]);
    let read = |range: std::ops::Range<usize>| {
        let mut out = vec![0u8; range.len()];
        payload.read_verified(SourceRole::Blocks, range, &mut out)
    };
    let refused = |range: std::ops::Range<usize>| match read(range.clone()) {
        Err(PayloadReadError::Content(PackedWeightError::NonFiniteField { element, .. })) => {
            assert_eq!(element, 3 * 32, "{range:?}");
        }
        other => panic!("{range:?}: expected NonFiniteField, got {other:?}"),
    };
    // Whole range, aligned or not: refused.
    refused(0..136);
    refused(0..137);
    refused(0..102 + 5);
    refused(105..110);
    refused(101 + 1..135);
    refused(135..136);
    refused(102..103);
    // Ranges that stop short of, or start past, the bad block's bytes: clean.
    read(0..102).expect("ends at the block's first byte");
    read(0..101).expect("ends inside the previous block");
    read(136..136 + 34).expect("starts at the next block");
    // A range inside blocks 0..2 only, unaligned at both ends.
    read(5..90).expect("good blocks only");
}

/// A deferred payload's `decode_row` refuses a bad row before it decodes, and decodes a good one; an eager
/// payload keeps refusing at construction. The refusal names the first element of the bad block (flat over the payload: row 1, column 32).
///
/// Mutation: drop the `content_pending` check in `PackedPayload::decode_row`; the bad row decodes NaN and
/// this row goes red.
#[test]
fn a_deferred_payload_refuses_a_bad_row_when_it_is_decoded() {
    let payload = deferred_q8(4, &[3]);
    let mut row = vec![0.0f32; 64];
    payload.decode_row(0, &mut row).expect("row 0 is finite");
    assert!(matches!(
        payload.decode_row(1, &mut row),
        Err(ScalarError::NonFiniteStored { element, .. }) if element == 96
    ));
    let weight = PackedWeight::try_new(WeightFormat::Q8_0, [1, 32]).unwrap();
    let mut eager = vec![0u8; 34];
    eager[0..2].copy_from_slice(&0x7e00u16.to_le_bytes());
    assert!(matches!(
        PackedPayload::try_new(weight, [(SourceRole::Blocks, owner(&eager))]),
        Err(PackedWeightError::NonFiniteField { .. })
    ));
}

/// A [`HalfEmbedding`] is exact: the binary16 a shift of the code builds, widened, times the rescale is the
/// scalar decoder's value, for every admitted code of every format that embeds and for both signs of zero.
/// Mutation: build the shift one position short (`10 - mantissa_bits + 1`) and every nonzero code is off.
#[test]
fn a_half_embedding_is_the_scalar_decode_up_to_its_rescale() {
    use crate::scalar::float_to_f32;
    use poot_tensor::float::f16_to_f32;
    let mut embedded = 0;
    for format in [
        FloatFormat::F32,
        FloatFormat::F16,
        FloatFormat::Bf16,
        FloatFormat::E4m3Fn,
        FloatFormat::E2m1,
        FloatFormat::E8m0,
    ] {
        let Some(embedding) = format.half_embedding() else {
            continue;
        };
        embedded += 1;
        assert_eq!(embedding.width, format.bits(), "{format:?}");
        for code in 0..1u32 << embedding.width {
            if format.non_finite().is_some_and(|n| n.matches(code)) {
                continue;
            }
            let sign = (code >> (embedding.width - 1)) & 1;
            let magnitude = code & ((1 << (embedding.width - 1)) - 1);
            let half = ((sign << 15) | (magnitude << (10 - embedding.mantissa_bits))) as u16;
            let got = f16_to_f32(half) * embedding.rescale();
            let want = float_to_f32(format, code);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{format:?} code {code:#04x}: {got} vs {want}"
            );
        }
    }
    assert_eq!(embedded, 2, "E4M3FN and E2M1 embed in binary16");
}
