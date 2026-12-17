---
id: quantized-checkpoints
title: Using quantized checkpoints
sidebar_position: 4
---

# Using quantized checkpoints

The library loads supported GGUF and safetensors weights in their packed format. Generated kernels decode projections and embedding rows as they consume them. A loadable format does not imply every architecture or execution path supports it; see [Supported models and formats](../develop/supported-models.md). A refusal names the equation and the missing capability.

## GGUF

`ModelHandle::load` loads a GGUF checkpoint (one file or a split shard set) with weights, metadata and tokenizer. This example generates through the driver on the first device that opens; it is not a benchmark:

```bash
hf download <org>/<model>-GGUF <file>.gguf --local-dir ~/models/<model>-gguf

cargo run -p poot-llm --release --example gguf_generate -- \
  ~/models/<model>-gguf/<file>.gguf
```

Accepted formats, all kept packed at load time:

- F32, F16 and BF16;
- legacy quants `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`;
- K-quants `Q2_K` through `Q6_K`;
- `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, and MXFP4;
- the ternary `TQ1_0` and `TQ2_0`.

`Q8_1` and `Q8_K` are activation formats with no weight decode in ggml, and no model file carries them; they are refused by name with that reason.

Real-checkpoint receipts: `Q8_0` and `Q4_K_M` library decode on wgpu, ROCm and PTX, plus `Q4_K_M` (`qwen3-4b-q4km`) on raw Vulkan. `Qwen4-35B-A3B` (`UD-Q6_K_XL` two-shard GGUF with its 20.27 GiB `Q8_0` `per_layer_token_embd.weight` hosted off-device) is verified on ROCm and PTX for greedy decode, built-in MTP speculative decode (`k = 2`) and `--mmproj` multimodal captioning; wgpu and Vulkan refuse it at plan time (`PackedSourceAddressing`). Receipts do not establish every family/format combination.

A mixed format such as `Q4_K_M` uses a higher bit width for some tensors; the loader preserves each tensor's stored format.

- **Packed MoE experts** stay packed. The routed projection reads only the blocks of the expert each row selects, so no expert table is decoded on the device.
- **Row limit:** each indexed launch covers one projection's rows. A very large row count (the experts of a long prompt chunk) is refused with a typed grid-limit error naming the equation, so long prompts run in smaller chunks.

## GPTQ and AWQ (safetensors, 4-bit)

`ModelHandle::load` packs quantized projections directly from their stored tensors, for every dense family the registry knows, with no dense f32 copy.

Supported: GPTQ 4-bit symmetric with `desc_act: false` in the v1 checkpoint format, and AWQ 4-bit GEMM with zero points. The weight-format table on [Supported models and formats](../develop/supported-models.md#weight-formats) includes an act-order payload because the lowering handles those bytes; the loader still refuses a checkpoint whose `quantization_config` sets `desc_act: true`.

Refused by name at load, with the config field and value:

- a GPTQModel `checkpoint_format: gptq_v2` checkpoint (its zeros would decode one unit off);
- AWQ with `zero_point: false`;
- a LoRA adapter whose `adapter_config.json` sets a non-empty `rank_pattern` or `alpha_pattern`, since poot applies one `r` and `lora_alpha` to every target module.

## FP8 safetensors

The `compressed-tensors` per-channel E4M3 projection path works for any dense family the registry knows. Projections stay packed at load time; generated kernels decode the stored values and apply their scales. Native FP8 tensor-core instructions are not required.

## MXFP4 safetensors (gpt-oss)

A Hugging Face checkpoint whose `quantization_config` names `quant_method: "mxfp4"` (`openai/gpt-oss-20b`) keeps its expert stacks packed: each stack's `_blocks` (two E2M1 codes per byte) and `_scales` (one E8M0 scale per 32 values) tensors become one packed weight per expert, read as stored, and the routed projection reads only the selected experts' blocks. Attention, router and embedding tensors stay BF16. Receipts: a synthetic gpt-oss checkpoint matches its bf16 dequantization on the CPU oracle, and the planned model runs on wgpu, Vulkan and ROCm; the real 20B checkpoint runs on Strix Halo across all three backends, with PTX pod verification pending.

## Memory

- Packed loading reduces weight storage. Activations, KV capacity and upload buffers still use memory, and temporary device allocations can exceed packed checkpoint size.
- A routed expert table is uploaded once, one buffer per source role, with each expert padded to whole 32-bit words.
- A checkpoint's size is not its peak memory. A model that fits on another stack can still run out here once activations, KV capacity, staging and temporaries are added.
- `poot-serve` fits rows and positions to the device through the engine plan; a library caller states the shape in `DriverOptions`.
- Other BF16/F16 weights stay BF16/F16 words in host memory, never widened to f32. The CPU reference reads them through casts in the graph at each step, which costs time, not resident memory.

Design: [Serving design](../architecture/serving-design.mdx).
