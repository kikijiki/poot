//! On-device sampler imported kernels (card 551a, R472-007; card 447's original consolidation, deleted
//! with the old wgpu cached decode by card 546b and recreated on the contract path): one workgroup of 64
//! lanes per row for the three stochastic `SampleToken` bodies (shape-generic over `[rows, vocab]`, `dims =
//! [vocab]`), the greedy pick as two stages (`ArgmaxChunk` reduces each chunk of a row in its own
//! workgroup into a partial, `ArgmaxCombine` reduces a row's partials; POOT-1146), one thread per output
//! element for `RandomUniform` (shape-generic over `[rows, cols]`, `dims = [cols]`). Authored in Rust (`pootc/kernels/sampling/*.rs`); `poot-wgpu-device` lowers each to SPIR-V,
//! `poot-ptx-device` to NVPTX and `poot-rocm-device` to AMDGCN, so there is one kernel definition and one copy
//! of each asset. See `planner::sampling` for their metadata-launch lowering.

kernel_assets! {
    kind = ImportedKernel;
    family = body_sampling;

    ArgmaxChunk {
        name: "argmax_chunk",
        json: include_str!("../../assets/argmax_chunk.kir.json"),
        source: "argmax_chunk",
        entry: "__poot_kernel_argmax_chunk",
        params: 3,
    },
    ArgmaxCombine {
        name: "argmax_combine",
        json: include_str!("../../assets/argmax_combine.kir.json"),
        source: "argmax_combine",
        entry: "__poot_kernel_argmax_combine",
        params: 3,
    },
    SampleGumbelArgmaxBatched {
        name: "sample_gumbel_argmax_batched",
        json: include_str!("../../assets/sample_gumbel_argmax_batched.kir.json"),
        source: "sample_gumbel_argmax_batched",
        entry: "__poot_kernel_sample_gumbel_argmax_batched",
        params: 5,
    },
    SampleTruncatedGumbelArgmaxBatched {
        name: "sample_truncated_gumbel_argmax_batched",
        json: include_str!("../../assets/sample_truncated_gumbel_argmax_batched.kir.json"),
        source: "sample_truncated_gumbel_argmax_batched",
        entry: "__poot_kernel_sample_truncated_gumbel_argmax_batched",
        params: 6,
    },
    SampleToppGumbelArgmaxBatched {
        name: "sample_topp_gumbel_argmax_batched",
        json: include_str!("../../assets/sample_topp_gumbel_argmax_batched.kir.json"),
        source: "sample_topp_gumbel_argmax_batched",
        entry: "__poot_kernel_sample_topp_gumbel_argmax_batched",
        params: 6,
    },
    RandomUniform {
        name: "random_uniform",
        json: include_str!("../../assets/random_uniform.kir.json"),
        source: "random_uniform",
        entry: "__poot_kernel_random_uniform",
        params: 3,
    },
}
