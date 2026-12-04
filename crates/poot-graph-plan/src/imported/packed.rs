//! Packed-reader imported kernels (card 044): the packed BF16/E4M3FN embedding row gathers (cards 381,
//! 449 D1) and the BF16 const widening cast, which read checkpoint bytes as packed `u32` lanes. Authored in
//! Rust (`pootc/kernels/packed/*.rs`).

kernel_assets! {
    kind = ImportedKernel;
    family = body_packed;

    PackedBf16RowGather {
        name: "packed_bf16_row_gather",
        json: include_str!("../../assets/packed_bf16_row_gather.kir.json"),
        source: "packed_bf16_row_gather",
        entry: "__poot_kernel_packed_bf16_row_gather",
        params: 3,
    },
    PackedBf16ToF32 {
        name: "packed_bf16_to_f32",
        json: include_str!("../../assets/packed_bf16_to_f32.kir.json"),
        source: "packed_bf16_to_f32",
        entry: "__poot_kernel_packed_bf16_to_f32",
        params: 2,
    },
    PackedE4m3RowGather {
        name: "packed_e4m3_row_gather",
        json: include_str!("../../assets/packed_e4m3_row_gather.kir.json"),
        source: "packed_e4m3_row_gather",
        entry: "__poot_kernel_packed_e4m3_row_gather",
        params: 3,
    },
}
