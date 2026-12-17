// The graph IR op reference; docs/architecture/graph-ir.mdx holds each category's heading and description and renders its ops with OpList.
// An op lists its inputs and its output as named fields: a name, a tensor shape or dtype where it has one, and what the value is in plain words
// (taken from the op's doc in poot-graph-ir's OpKind).

export type Field = {
  name: string;
  shape?: string;
  meaning: string;
};

export type Op = {
  name: string;
  inputs: Field[];
  output: Field;
  notes: string;
};

export type Category = {
  id: string;
  ops: Op[];
};

export const CATEGORIES: Category[] = [
  {
    "id": "elementwise",
    "ops": [
      {
        "name": "Unary(op)",
        "inputs": [
          {
            "name": "x",
            "shape": "[...]",
            "meaning": "the operand, transformed element by element"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[...]",
          "meaning": "same shape and dtype as x"
        },
        "notes": "Neg, Exp, Log, Sqrt, Recip, Tanh, Erf; Not on I32"
      },
      {
        "name": "Binary(op)",
        "inputs": [
          {
            "name": "a",
            "shape": "[...]",
            "meaning": "left operand"
          },
          {
            "name": "b",
            "shape": "[...]",
            "meaning": "right operand; broadcasts against a"
          }
        ],
        "output": {
          "name": "out",
          "shape": "broadcast([a], [b])",
          "meaning": "the elementwise result, at the broadcast of a and b"
        },
        "notes": "Add, Sub, Mul, Div, Max, Ge (indicator); GeU, And, Or, Xor, Shl, Shr on I32. Numpy broadcast rules"
      },
      {
        "name": "Select",
        "inputs": [
          {
            "name": "cond",
            "shape": "I32 [...]",
            "meaning": "condition; nonzero picks if_true"
          },
          {
            "name": "if_true",
            "meaning": "value taken where cond is nonzero"
          },
          {
            "name": "if_false",
            "meaning": "value taken where cond is zero"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[...] (same)",
          "meaning": "same shape and dtype as the branches"
        },
        "notes": "cond is I32, nonzero picks if_true; branches share one dtype. A native hardware select that moves the chosen element bit for bit, so a NaN or Inf in the unselected branch never reaches the output. I32, F32, F16 and BF16 branches; ROCm and PTX lower all four, while SPIR-V (wgpu, raw Vulkan) refuses F16 and BF16 with a typed DtypeLowering"
      },
      {
        "name": "Cast(to)",
        "inputs": [
          {
            "name": "x",
            "shape": "[...]",
            "meaning": "the tensor to convert"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[...]",
          "meaning": "same shape as x, stored in dtype to"
        },
        "notes": "Storage dtype change; f32 -> bf16 rounds to bf16 precision"
      }
    ]
  },
  {
    "id": "shape",
    "ops": [
      {
        "name": "Broadcast",
        "inputs": [
          {
            "name": "x",
            "shape": "[...]",
            "meaning": "the tensor to expand"
          },
          {
            "name": "shape",
            "meaning": "target shape, attribute: trailing axes align, extent-1 axes expand"
          }
        ],
        "output": {
          "name": "out",
          "shape": "shape",
          "meaning": "x expanded to the target shape"
        },
        "notes": "Expand dims"
      },
      {
        "name": "Reshape",
        "inputs": [
          {
            "name": "x",
            "shape": "[...]",
            "meaning": "the tensor to reinterpret"
          },
          {
            "name": "shape",
            "meaning": "target shape, attribute: same element count as x"
          }
        ],
        "output": {
          "name": "out",
          "shape": "shape",
          "meaning": "the same elements under the new shape"
        },
        "notes": "Same element count; lowers to a buffer alias (no dispatch)"
      },
      {
        "name": "Transpose",
        "inputs": [
          {
            "name": "x",
            "shape": "[...]",
            "meaning": "the tensor to reorder"
          },
          {
            "name": "perm",
            "meaning": "axis permutation, attribute: output axis i is input axis perm[i]"
          }
        ],
        "output": {
          "name": "out",
          "shape": "permuted [...]",
          "meaning": "x with its axes permuted"
        },
        "notes": "Reorder axes; may lower to a strided view"
      },
      {
        "name": "Slice",
        "inputs": [
          {
            "name": "x",
            "shape": "[...]",
            "meaning": "the tensor to cut"
          },
          {
            "name": "axis",
            "meaning": "axis to cut along, attribute"
          },
          {
            "name": "start",
            "meaning": "first index kept, attribute"
          },
          {
            "name": "end",
            "meaning": "one past the last index kept, attribute"
          }
        ],
        "output": {
          "name": "out",
          "shape": "sliced [...]",
          "meaning": "x restricted to start..end along axis"
        },
        "notes": "Contiguous subrange on one axis"
      },
      {
        "name": "Concat",
        "inputs": [
          {
            "name": "xs",
            "shape": "[[...]]",
            "meaning": "the operands; they agree on dtype and every axis but axis"
          },
          {
            "name": "axis",
            "meaning": "axis to join along, attribute"
          }
        ],
        "output": {
          "name": "out",
          "shape": "concatenated [...]",
          "meaning": "the operands joined end to end along axis"
        },
        "notes": "Fusion boundary"
      }
    ]
  },
  {
    "id": "data",
    "ops": [
      {
        "name": "Gather",
        "inputs": [
          {
            "name": "src",
            "shape": "[...]",
            "meaning": "the data to take rows from"
          },
          {
            "name": "idx",
            "shape": "I32",
            "meaning": "index of the row to take; scalar index only"
          },
          {
            "name": "axis",
            "meaning": "axis the row is taken along, attribute"
          }
        ],
        "output": {
          "name": "out",
          "shape": "indexed [...]",
          "meaning": "the selected row, with axis dropped"
        },
        "notes": "Embedding lookup, RoPE table row, paged KV read"
      },
      {
        "name": "ScatterUpdate",
        "inputs": [
          {
            "name": "base",
            "shape": "[P, ...]",
            "meaning": "the pool being written to"
          },
          {
            "name": "src",
            "shape": "[N, ...]",
            "meaning": "rows to write"
          },
          {
            "name": "slots",
            "shape": "[N]",
            "meaning": "pool slot each src row goes to, or -1 to write nothing"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[P, ...]",
          "meaning": "base with the named rows replaced; the rest pass through"
        },
        "notes": "Paged KV write: row t of src goes to pool slot slots[t] (-1 writes nothing), in place on the donated pool; cost follows N, not P"
      },
      {
        "name": "DynamicUpdateSlice",
        "inputs": [
          {
            "name": "operand",
            "meaning": "the tensor to update (the KV cache)"
          },
          {
            "name": "update",
            "meaning": "the block to write"
          },
          {
            "name": "index",
            "meaning": "scalar start position along axis"
          }
        ],
        "output": {
          "name": "out",
          "shape": "same as operand",
          "meaning": "operand with update written at index"
        },
        "notes": "Dense KV-cache slot write at a scalar index"
      },
      {
        "name": "ArgTopK(k)",
        "inputs": [
          {
            "name": "rank",
            "shape": "[..., E]",
            "meaning": "stable descending rank of each score; each row permutes 0..E"
          }
        ],
        "output": {
          "name": "out",
          "shape": "I32 [..., k]",
          "meaning": "per row, the index whose rank is r, for r in 0..k: the top-k expert ids"
        },
        "notes": "Expert ids from a stable rank tensor (MoE routing)"
      },
      {
        "name": "ExpertGroup(experts, block)",
        "inputs": [
          {
            "name": "ids",
            "shape": "[M]",
            "meaning": "expert id of each row"
          }
        ],
        "output": {
          "name": "out",
          "shape": "I32 [P + T]",
          "meaning": "the padded order (each expert's rows in row order, padded to whole tiles of block rows), then each tile's expert"
        },
        "notes": "Compiler-only: groups the rows of a tiled indexed contraction by expert so every tile is one expert's rows; an id outside the table lands in a last bucket whose rows the contraction makes NaN"
      },
      {
        "name": "Iota(len, dtype)",
        "inputs": [
          {
            "name": "len",
            "shape": "scalar",
            "meaning": "the number of elements, an attribute: the op has no tensor operand"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[len]",
          "meaning": "the range 0, 1, .., len - 1 in dtype (F32 or I32)"
        },
        "notes": "The compiler folds every Iota into a computed constant before planning, so no kernel runs it. An F32 range is exact only below 2^24"
      }
    ]
  },
  {
    "id": "reduce",
    "ops": [
      {
        "name": "Reduce(op, axis, keepdim)",
        "inputs": [
          {
            "name": "x",
            "shape": "[...]",
            "meaning": "the tensor to reduce"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[...] (axis reduced)",
          "meaning": "x with axis combined by op (extent 1 if keepdim)"
        },
        "notes": "Sum or Max over one axis; keepdim preserves rank"
      }
    ]
  },
  {
    "id": "compute",
    "ops": [
      {
        "name": "MatMul",
        "inputs": [
          {
            "name": "a",
            "shape": "[..., M, K]",
            "meaning": "left matrix; batch dims broadcast"
          },
          {
            "name": "b",
            "shape": "[..., K, N]",
            "meaning": "right matrix"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[..., M, N]",
          "meaning": "batched product, in a's dtype or the F32 tensor-core accumulator"
        },
        "notes": "Batched; B=1 (GEMV) and B>1 (GEMM) are one op; specialization at plan time"
      },
      {
        "name": "IndexedMatMul",
        "inputs": [
          {
            "name": "x",
            "shape": "[M, K]",
            "meaning": "activations, one row per token"
          },
          {
            "name": "W",
            "shape": "[E, K, N]",
            "meaning": "stacked expert weights"
          },
          {
            "name": "idx",
            "shape": "[M]",
            "meaning": "expert id for each row of x"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[M, N]",
          "meaning": "each row contracted against its own expert W[idx[m]]"
        },
        "notes": "Each row contracts against its own expert; no weight copy. For a tiled schedule the compiler replaces idx with the rows' ExpertGroup grouping"
      },
      {
        "name": "PackedDequant",
        "inputs": [
          {
            "name": "sources",
            "meaning": "opaque I8 byte carriers of the packed weight, one per source role"
          }
        ],
        "output": {
          "name": "out",
          "shape": "F32",
          "meaning": "the weight decoded to checkpoint order"
        },
        "notes": "Packed-weight decode primitive; format and shape from poot-quant"
      },
      {
        "name": "PackedContraction / PackedRowGather",
        "inputs": [
          {
            "name": "operand",
            "meaning": "activation to contract, or the row ids to gather"
          },
          {
            "name": "sources",
            "meaning": "opaque I8 carriers of the packed weight"
          }
        ],
        "output": {
          "name": "out",
          "meaning": "activation times the weight, or the gathered rows decoded to F32"
        },
        "notes": "Compiler-only; decode packed values while consuming them"
      },
      {
        "name": "QuantizeActivationQ8_1",
        "inputs": [
          {
            "name": "x",
            "shape": "[..., K]",
            "meaning": "F32, BF16, or F16 activation tensor with K > 0 and K a multiple of 32"
          }
        ],
        "output": {
          "name": "out",
          "shape": "I32 [..., words]",
          "meaning": "16-byte-aligned planar Q8_1 blocks of 32 int8 codes and binary16 scale and sub-block sums"
        },
        "notes": "Compiler-only; inserted once per shared activation for opt-in Q8_1 packed contractions. Non-finite inputs store a non-finite scale without clamping or zeroing"
      },
      {
        "name": "DenseContraction / DenseRowGather",
        "inputs": [
          {
            "name": "weight",
            "meaning": "bf16, f32 or f16 weight in checkpoint [N, K] order, or a bf16 table to gather from"
          }
        ],
        "output": {
          "name": "out",
          "shape": "F32",
          "meaning": "the contraction, or the gathered rows widened to F32"
        },
        "notes": "Compiler-only; contract a weight in checkpoint [N, K] order (bf16, f32, or f16 stored as two-byte words packed in u32) and gather rows of a bf16 table, with no transpose or widened copy"
      },
      {
        "name": "GroupedDenseContraction",
        "inputs": [
          {
            "name": "activation",
            "shape": "[G, M, K] f32",
            "meaning": "one activation block per group"
          },
          {
            "name": "weight",
            "shape": "bf16 [G*N, K]",
            "meaning": "G stacked [N, K] weight blocks in checkpoint order"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[G, M, N] f32",
          "meaning": "each group contracted against its own weight block"
        },
        "notes": "Compiler-only; contract a checkpoint [G*N, K] weight read as G blocks of N rows against a [G, M, K] activation, so a grouped projection keeps its bf16 weight resident with no transpose or widened copy"
      },
      {
        "name": "Rope(rot)",
        "inputs": [
          {
            "name": "x",
            "meaning": "per-head tensor; the first rot elements of the last axis rotate"
          },
          {
            "name": "cos",
            "meaning": "position-selected cosine table, width rot"
          },
          {
            "name": "sin",
            "meaning": "position-selected sine table, width rot"
          }
        ],
        "output": {
          "name": "out",
          "shape": "same as x",
          "meaning": "x with the leading rot elements rotated, the rest unchanged"
        },
        "notes": "Introduced by rope_fusion from the rotate-half chain"
      },
      {
        "name": "Attention",
        "inputs": [
          {
            "name": "q",
            "shape": "[B, Hq, Lq, D]",
            "meaning": "queries"
          },
          {
            "name": "k",
            "shape": "[B, Hkv, Lk, D]",
            "meaning": "keys; Hq/Hkv query heads share each"
          },
          {
            "name": "v",
            "shape": "[B, Hkv, Lk, D]",
            "meaning": "values"
          },
          {
            "name": "mask",
            "shape": "[B, Hm, Lq, Lk]",
            "meaning": "additive mask; Hm is 1 or Hq"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[B, Hq, Lq, D]",
          "meaning": "softmax(q k scaled + mask) times v"
        },
        "notes": "Introduced by the attention rewrite in compile, for decode and prefill; online softmax, no score matrix. The planner generates its kernel"
      },
      {
        "name": "Fused / FusedRow",
        "inputs": [
          {
            "name": "inputs",
            "meaning": "the region's external inputs, in order"
          }
        ],
        "output": {
          "name": "out",
          "meaning": "the value of the region's root"
        },
        "notes": "Pointwise and row-wise (reduction-rooted) fused regions"
      },
      {
        "name": "ContractionEpilogue",
        "inputs": [
          {
            "name": "a, b",
            "meaning": "the head contraction's two operands"
          },
          {
            "name": "extras",
            "meaning": "bias, residual or per-row scale, each broadcast to the output"
          }
        ],
        "output": {
          "name": "out",
          "shape": "head's shape",
          "meaning": "head result passed through the pointwise chain"
        },
        "notes": "Introduced by the epilogue fusion from a dense contraction and the single-use pointwise chain that consumes it. The head's result keeps its dtype (a BF16 head rounds to BF16 before the first step reads it) and every step rounds through it"
      },
      {
        "name": "SiblingContraction",
        "inputs": [
          {
            "name": "activation",
            "shape": "[..., M, K]",
            "meaning": "shared activation read by all siblings"
          },
          {
            "name": "weights",
            "meaning": "resident weights of the 2 to 8 sibling contractions, each in its own buffer"
          },
          {
            "name": "extras",
            "meaning": "optional broadcastable epilogue or combination inputs"
          }
        ],
        "output": {
          "name": "out",
          "shape": "F32 [..., M, N]",
          "meaning": "sibling 0 output (others via SideOutput), or the combined result in registers"
        },
        "notes": "Compiler-only horizontal fusion of 2 to 8 contractions sharing one activation and weight family, without copying or concatenating weights"
      },
      {
        "name": "AllReduce / AllGather",
        "inputs": [
          {
            "name": "x",
            "shape": "[...]",
            "meaning": "this rank's tensor"
          }
        ],
        "output": {
          "name": "out",
          "shape": "same shape",
          "meaning": "AllReduce: partials combined across ranks; AllGather: slices concatenated, axis grows by the world size"
        },
        "notes": "Tensor-parallel collectives. AllGather takes the number of ranks and multiplies the gather axis by it. A collective is a cut between stages: compiling one inside a stage graph is refused, and the reference evaluator refuses an AllGather over more than one rank"
      },
      {
        "name": "SideOutput",
        "inputs": [
          {
            "name": "region",
            "shape": "[...]",
            "meaning": "the multi-output FusedRow or SiblingContraction result that defines this value"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[...]",
          "meaning": "a value the region's kernel writes besides its result"
        },
        "notes": "Names a value; it computes nothing and plans no dispatch. Each side output of a FusedRow or SiblingContraction has exactly one projection"
      },
      {
        "name": "Scan",
        "inputs": [
          {
            "name": "operands",
            "shape": "[...]",
            "meaning": "the recurrence's inputs, in the order its family documents (the gated delta rule or the Mamba2 SSD)"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[1, H, L + S, W]",
          "meaning": "one packed result: rows up to L are the sequence output, the last S rows the carried state"
        },
        "notes": "A bounded recurrence over the sequence axis. Its definition is the family's chunked primitive chain; the CPU oracle evaluates one chunk window at a time and a planner schedule runs a loop of bounded dispatches"
      },
      {
        "name": "BlockTopK",
        "inputs": [
          {
            "name": "scores",
            "shape": "[R, 1, T, NB]",
            "meaning": "F32 score of each block of consecutive positions"
          },
          {
            "name": "positions",
            "shape": "[R, T]",
            "meaning": "I32 absolute position of each query"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[R, 1, T, K + NB]",
          "meaning": "I32: the K selected block ids in ascending order (-1 after the last), then a 0 or 1 keep indicator per block"
        },
        "notes": "A sparse-attention indexer's block selection. Only blocks the query's position has completed are eligible, ranked by score with ties to the lower block. A tracer never emits it: the selection pass of compile forms it"
      },
      {
        "name": "StableRank",
        "inputs": [
          {
            "name": "scores",
            "shape": "[..., E]",
            "meaning": "F32 scores, ranked along the last axis"
          },
          {
            "name": "eligible",
            "shape": "[..., E]",
            "meaning": "F32 eligibility, present only when the op is masked"
          }
        ],
        "output": {
          "name": "rank",
          "shape": "[..., E]",
          "meaning": "F32 integer-valued position of each element: score descending, lower index first on ties"
        },
        "notes": "The router's ranking contract. Every row is a permutation of 0 to E - 1, bit-identical on every executor. A tracer never emits it"
      },
      {
        "name": "SelectedAttention",
        "inputs": [
          {
            "name": "q",
            "shape": "[B, Hq, Lq, Dk]",
            "meaning": "queries"
          },
          {
            "name": "k",
            "shape": "[B, Hkv, Lk, Dk]",
            "meaning": "the key cache"
          },
          {
            "name": "v",
            "shape": "[B, Hkv, Lk, Dv]",
            "meaning": "the value cache"
          },
          {
            "name": "ids",
            "shape": "[B, 1, Lq, K]",
            "meaning": "I32 selected block ids: the ids half of a BlockTopK result"
          },
          {
            "name": "positions",
            "shape": "[B, Lq]",
            "meaning": "I32 absolute position of each query"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[B, Hq, Lq, Dv]",
          "meaning": "attention over the selected blocks and the query's own unfinished block"
        },
        "notes": "A query reads only its K selected blocks plus its own unfinished block, not all Lk positions. Its definition is dense Attention under the additive mask those blocks make. A tracer never emits it"
      },
      {
        "name": "RandomUniform(cols)",
        "inputs": [
          {
            "name": "seed",
            "shape": "[...]",
            "meaning": "I32 seed, the bits of a u32; one row of noise per seed element"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[..., cols]",
          "meaning": "F32 uniform noise in [2^-24, 1 - 2^-24]"
        },
        "notes": "One integer hash and a power-of-two multiply, bit-exact on every backend. A seed draws the same noise whichever row of a batch it rides in"
      },
      {
        "name": "SampleToken(rule)",
        "inputs": [
          {
            "name": "logits",
            "shape": "[..., V]",
            "meaning": "F32 logits, plus the operands the sampling rule lists"
          }
        ],
        "output": {
          "name": "out",
          "shape": "[..., 2]",
          "meaning": "I32 pair: the chosen token and the index of the first non-finite logit, or -1"
        },
        "notes": "Picks one token per row on the device. The rule is a closed set; ties go to the lower index. The token is 0 when a logit in the row is not finite"
      }
    ]
  }
];
