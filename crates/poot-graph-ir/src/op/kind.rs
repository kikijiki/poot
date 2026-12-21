//! The operation set, [`OpKind`].

use super::{
    AttentionAttrs, BlockTopKAttrs, ContractionHead, ContractionRows, DType, ElementwiseBinOp,
    ElementwiseUnOp, ExpertRows, FusedRegion, NonZeroU32, OperandPrecision, PackedWeight, RedOp,
    RowRegion, SampleRule, ScanAttrs, SelectedAttentionAttrs, SiblingKind, SiblingOutput,
    StableRankAttrs, TensorType,
};

/// Orthogonal tensor algebra. The whole transformer composes from these (graph-architecture.md 3.2).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum OpKind {
    /// Elementwise [`ElementwiseUnOp`] over one operand.
    Unary(ElementwiseUnOp),
    /// Elementwise [`ElementwiseBinOp`] over two operands with numpy broadcasting.
    Binary(ElementwiseBinOp),
    /// Pointwise select, `out = cond != 0 ? if_true : if_false`, as a bit-pattern select and never arithmetic:
    /// a NaN, Inf or `-0.0` in the unselected branch cannot reach `out`, and the selected one passes through bit
    /// for bit. Inputs are `cond` (I32), `if_true`, `if_false`; the branches share one I32, F32, F16 or BF16
    /// dtype, which is `out`'s. Every executor and the oracle share this one definition.
    Select,
    /// Reduce one axis with a [`RedOp`] combiner.
    Reduce {
        /// The reduction combiner.
        op: RedOp,
        /// The axis reduced.
        axis: usize,
        /// Whether the reduced axis stays as extent 1.
        keepdim: bool,
    },
    /// Broadcast the operand to `shape`: trailing axes align and extent-1 axes expand, never shrinking.
    Broadcast {
        /// The target shape.
        shape: Vec<usize>,
    },
    /// Cast a tensor to another storage dtype (same shape). f32 -> bf16 rounds to bf16 precision (bf16 is the top
    /// 16 bits of an f32); a widening/same-dtype cast is the identity. Feeds bf16 operands into the tensor-core
    /// matmul path (card 045).
    Cast {
        /// The dtype the operand is converted to.
        to: DType,
    },
    /// Reinterpret the operand's elements under a new shape of the same element count.
    Reshape {
        /// The target shape.
        shape: Vec<usize>,
    },
    /// Permute the operand's axes.
    Transpose {
        /// Output axis `i` is input axis `perm[i]`.
        perm: Vec<usize>,
    },
    /// Take `start..end` along one axis.
    Slice {
        /// The axis sliced.
        axis: usize,
        /// The first index kept.
        start: usize,
        /// One past the last index kept.
        end: usize,
    },
    /// Concatenate the operands along one axis; the operands agree on dtype and every other axis.
    Concat {
        /// The concatenation axis.
        axis: usize,
    },
    /// A nullary range `[0, 1, .., len)`, shape `[len]`, in `dtype` (F32 or I32): the explicit iota primitive that
    /// replaces the reserved named per-expert range graph constants (R466-019). Ranges are computed from
    /// this equation, not bound by a checkpoint binder. The compiler folds every `Iota` into a
    /// [`crate::Storage::Computed`] graph constant (`poot-graph-plan`'s `fold_iota` pass) before planning, so
    /// the planner never lowers an iota kernel; an unfolded `Iota` at the planner is a typed refusal.
    /// An I32 range is exact for every `len` an `i32` holds; an F32 one only below 2^24 (any other `dtype`,
    /// or an I32 `len` above `i32::MAX`, is a shape error).
    Iota {
        /// The number of elements.
        len: usize,
        /// The element dtype.
        dtype: DType,
    },
    /// Gather rows of `data` (input 0) along `axis` by an index (input 1). Scalar-index case only for now
    /// (embedding lookup, RoPE cos/sin row): drops `axis` from the result.
    Gather {
        /// The axis the rows are taken along.
        axis: usize,
    },
    /// Scatter-update rows into a base (the multi-token paged KV write): `out = base`, then
    /// `out[slots[t], ..] = src[t, ..]` for each source row `t` whose `slots[t] >= 0`. Inputs are
    /// `base [POOL, ..rest]`, `src [N, ..rest]`, and the forward map `slots [N]` (input 2, I32: the pool
    /// slot row `t` is written to, or `-1` for a row that writes nothing). Output the same shape as `base`.
    /// The cost is `O(N * rest)`, never `O(POOL * rest)`: one thread per source element.
    ///
    /// The kernel writes only the named rows, so the planner requires the output to be donated to `base`'s
    /// own buffer (a state pair whose old value nothing else reads), and refuses the graph otherwise. Two
    /// rows naming one slot would race; the map's single binder, [`crate::ForwardSlotMap`], refuses a
    /// repeated slot, and the oracle refuses one too. The unnamed rows pass through: the scattered analog of
    /// [`OpKind::DynamicUpdateSlice`].
    ScatterUpdate,
    /// Batched matmul A[..,M,K] x B[..,K,N] -> [..,M,N] in A's dtype, batch dims broadcast (numpy semantics).
    MatMul {
        /// How the two operands are read (POOT-1430).
        precision: OperandPrecision,
    },
    /// Decode one validated rank-2 packed payload into checkpoint-order `[out,K]` f32.
    /// Its `descriptor.sources()` I8 operands are opaque const byte carriers, not numeric tensors,
    /// one per named [`poot_quant::SourceRole`] in that order (no positional slots): a GGUF block
    /// format has one (`Blocks`), a registered E4M3/E2M1 cell has two (`Codes`, `Scale`), and GPTQ or
    /// AWQ have three or four (`Codes`, `Zero`, `Scale`, and `GroupIndex` for GPTQ act-order).
    PackedDequant {
        /// The packed weight whose payload is decoded.
        descriptor: PackedWeight,
    },
    /// Compiler-only replacement for activation matmul against a packed weight. Builders do not expose it; Card 356
    /// lowers it to an imported kernel.
    ///
    /// `rows` says how activation rows meet weight rows. [`ContractionRows::Blocks`] partitions the weight's `out`
    /// axis into that many contiguous, equal-width blocks and restricts each activation block to its own weight
    /// block (Card 385): `out[b, i, j] = sum over k of activation[b, i, k] * decode(weight[b * (out / blocks) + j,
    /// k])`, `b` ranging over `blocks`. `Blocks(1)` is the ordinary dense contraction (the activation may be any
    /// rank ending in `K`); `Blocks(n > 1)` requires a rank-3 `[n, M, K]` activation and produces `[n, M, out /
    /// n]`. See `packed_graphs::packed_linear` and `packed_graphs::packed_block_diagonal_linear`.
    /// [`ContractionRows::Indexed`] contracts each row of `x [M, K]` against its own expert of a stacked table
    /// (the routed MoE projection, `packed_graphs::packed_indexed_linear`); one field, not a second variant,
    /// because both are the same index map over the same descriptor-driven decode.
    PackedContraction {
        /// The packed weight the activation is contracted against.
        descriptor: PackedWeight,
        /// How activation rows meet weight rows.
        rows: ContractionRows,
        /// How the activation and the decoded weight are read (POOT-1430).
        precision: OperandPrecision,
    },
    /// Quantize contiguous 32-element blocks along the last axis of an `F32`, `BF16`, or `F16` activation
    /// tensor `[.., K]` (`K > 0`, `K % 32 == 0`) into a 16-byte-aligned planar-row `I32` buffer of shape
    /// `[.., q8_1_row_words(K)]` carrying 32 round-to-nearest-even `int8` codes (`[-127, 127]`) and binary16
    /// `(d_x, s_32, s_lo16, s_hi16)` metadata per 32-element block (POOT-1762).
    ///
    /// Non-finite inputs (`NaN`, `+-Inf`, or `amax / 127.0 > 65504.0`) store non-finite binary16 `d_x` without
    /// clamping or zeroing so downstream `Q8_1` contractions propagate non-finite values.
    QuantizeActivationQ8_1,
    /// Compiler-only replacement for an axis-0 `Gather` of a packed weight's rows (card 642/545a,
    /// quantized GGUF token embeddings): `out[.., :] = decode(ids[..], :)`. Inputs are the
    /// weight's `descriptor.sources()` I8 carriers, in that order, then the row ids (I32, any
    /// shape); the output is `ids.shape ++ [K]` F32. Builders do not expose it: the claim pass rewrites
    /// `Gather { axis: 0 }(PackedDequant(..), ids)` into it, so no `[out, K]` table is ever materialized.
    PackedRowGather {
        /// The packed weight whose rows are gathered.
        descriptor: PackedWeight,
    },
    /// Compiler-only replacement for an activation matmul against a dense weight (BF16, F32 or F16) held in checkpoint
    /// `[N, K]` order: `out[.., m, n] = sum over k of activation[.., m, k] * decode(weight[n, k])`. Inputs are the
    /// activation `[.., M, K]` (F32) and the weight `[N, K]` (`weight` dtype); the output is `[.., M, N]` F32.
    /// Under a narrowed precision the activation may also be stored in its fragment dtype (POOT-1448,
    /// [`OperandPrecision::stored_activation`]): the products read it unrounded, so they are the same.
    ///
    /// Card 380. Builders do not expose it; like [`OpKind::PackedContraction`], it exists so a recognizer can fold
    /// `MatMul(a, Transpose([1, 0], w))` into one equation that reads the weight in checkpoint order
    /// (`poot-graph-plan`'s `fold_dense_contractions` pass). Without the fold, lowering the Qwen3.5-27B LM head needs a
    /// transposed copy of a `[vocab, hidden]` matrix or widening it to F32, and the epic forbids both.
    ///
    /// `weight` is any arithmetic float dtype (BF16, F32 or F16); [`OpKind::infer`] rejects the rest. Which of
    /// them a target has a body for is the planner's refusal to make, never `infer`'s.
    ///
    /// A tracer cannot build one: the op is compiler-only, so `Builder` exposes no method for it, enforced by
    /// the type system:
    ///
    /// ```compile_fail,E0599
    /// use poot_graph_ir::Builder;
    ///
    /// let b = Builder::new();
    /// let _ = b.dense_contraction();
    /// ```
    DenseContraction {
        /// The weight's storage dtype, an arithmetic float.
        weight: DType,
        /// How the activation and the weight are read (POOT-1430).
        precision: OperandPrecision,
    },
    /// Compiler-only grouped sibling of [`OpKind::DenseContraction`]: `groups` independent contractions, each over
    /// its own block of rows of one checkpoint-order weight. Inputs are the activation `[G, M, K]` (F32,
    /// `G == groups`) and the weight `[G * N, K]` (`weight` dtype), whose rows `g * N .. (g + 1) * N` are group
    /// `g`'s `[N, K]` block; the output is `[G, M, N]` F32:
    /// `out[g, m, n] = sum over k of activation[g, m, k] * decode(weight[g * N + n, k])`.
    ///
    /// BF16 is the one admitted `weight` dtype ([`OpKind::infer`] rejects the rest): it is the only dtype with
    /// grouped device rows, and any other dtype keeps the traced chain. `fold_dense_contractions` forms it from `MatMul(a, Transpose([0, 2, 1], Reshape([G, N, K], w)))`, the
    /// spelling of a grouped projection (DeepSeek V4's `wo_a`), so the weight stays one resident const in its
    /// checkpoint dtype instead of a widened F32 copy.
    GroupedDenseContraction {
        /// The weight's storage dtype; BF16 is the only admitted one.
        weight: DType,
        /// The number of independent groups `G`.
        groups: usize,
        /// How the activation and the weight are read (POOT-1430).
        precision: OperandPrecision,
    },
    /// Gather rows from a dense narrow-float table along axis 0 and widen them to F32 in one equation:
    /// `out[s.., r] = decode(table[index[s..], r])`. Inputs are the table `[V, R]` (`source` dtype) and the index
    /// (`I32`, any shape `S`, including a scalar); the output is `S ++ [R]` F32.
    ///
    /// Card 381, the sibling of [`OpKind::DenseContraction`]. Builders do not expose it: it exists so a recognizer
    /// can fold `Cast(F32, Gather { axis: 0 })` into one equation (`poot-graph-plan`'s `fold_dense_bf16_row_gathers` pass).
    /// Without the fold, lowering the Qwen3.8-27B token embedding on wgpu means widening a `[vocab, hidden]` table
    /// to F32 and casting it back to BF16, and the epic forbids both copies.
    ///
    /// The gather and the widening are one equation on purpose: splitting them would leave a BF16 value between
    /// them, which wgpu can only represent as packed `u32` lanes, so every kernel producing one would write two
    /// elements per lane.
    ///
    /// `source` is any dtype with a defined decode to F32: an arithmetic float or E4M3FN. [`OpKind::infer`]
    /// rejects the rest. Which of them a target has a packed-lane body for is the planner's refusal to make.
    ///
    /// A tracer cannot build one: the op is compiler-only, so `Builder` exposes no method for it, enforced by
    /// the type system:
    ///
    /// ```compile_fail,E0599
    /// use poot_graph_ir::Builder;
    ///
    /// let b = Builder::new();
    /// let _ = b.dense_row_gather();
    /// ```
    DenseRowGather {
        /// The table's storage dtype, an arithmetic float or E4M3FN.
        source: DType,
    },
    /// A contraction followed by a pointwise chain: the head's result, then `region`'s steps with local 0 bound to
    /// the head's output. Inputs are the head's two operands, then the region's other external inputs (the region's
    /// locals `1..n_inputs`, in order): a bias `[N]`, a residual `[.., M, N]` or a per-row scale, each broadcasting to
    /// the head's output shape on read. The output has the head's shape; its dtype is the region's.
    ///
    /// Compiler-only: `fuse` forms it from a head and the single-use pointwise chain that consumes it, so there is
    /// one epilogue mechanism for every contraction head ([`ContractionHead`]) and every pointwise op the fused
    /// regions admit. A composite: its definition is the head op, then the region's steps ([`crate::decompose`]).
    /// The head's output keeps its declared dtype before the first step reads it, so a narrow head (BF16, F16)
    /// rounds once at the head, exactly as the unfused program stores it; a lowering keeps that rounding inside the
    /// kernel.
    ContractionEpilogue {
        /// The contraction that produces local 0.
        head: ContractionHead,
        /// Optional single-row reduction region evaluated in the GEMV workgroup prologue into shared memory.
        /// When `Some(pro)`, operands `0..pro.n_inputs` feed `pro` in place of the single activation operand.
        prologue: Option<Box<RowRegion>>,
        /// The pointwise chain applied to the head's result.
        region: FusedRegion,
    },
    /// Compiler-only horizontal fusion of `S` (`2..=8`) decode contractions sharing one exact F32 activation vector
    /// and one weight family ([`SiblingKind`]), with every weight remaining in its own resident buffer (ADR-0103).
    ///
    /// Operands are `[activation, W_0_sources.., ..., W_{S-1}_sources.., epilogue_extras..]`:
    /// - Under [`SiblingOutput::Separate`], sibling `0`'s F32 `[.., 1, N_0]` output is the equation's primary result
    ///   (`eqn.out`), and siblings `1..S` are projected via [`OpKind::SideOutput`] (`index = i - 1`), each over its
    ///   own `N_i` and optional pointwise epilogue.
    /// - Under [`SiblingOutput::Combined`], `S` equal-`N` siblings are contracted in the same workgroup and combined
    ///   in registers by `region` (locals `0..S` bound to the sibling sums, locals `S..` bound to extra broadcastable
    ///   leaves) into one F32 `[.., 1, N]` output (`0` [`OpKind::SideOutput`]s).
    ///
    /// A tracer cannot build one: `Builder` exposes no method for it, enforced by the type system:
    ///
    /// ```compile_fail,E0599
    /// use poot_graph_ir::Builder;
    ///
    /// let b = Builder::for_tests();
    /// let _ = b.sibling_contraction();
    /// ```
    SiblingContraction {
        /// The shared dense dtype or per-sibling packed descriptors.
        kind: SiblingKind,
        /// Optional single-row reduction region evaluated in the GEMV workgroup prologue into shared memory.
        /// When `Some(pro)`, operands `0..pro.n_inputs` feed `pro` in place of the single activation operand.
        prologue: Option<Box<RowRegion>>,
        /// Whether the siblings publish separate outputs (`SideOutput`) or combine in registers.
        output: SiblingOutput,
        /// How the activation and weights are read (exact only for decode GEMV).
        precision: OperandPrecision,
    },
    /// Batched argtop-k index extraction (spec 136, grouped-MoE prefill routing): `rank [..,E] -> [..,k]` expert
    /// ids. `out[..,r]` is the index `i` along the last axis with `rank[..,i] == r`, for `r` in `0..k`. One shared
    /// `[..,E]` stable rank tensor feeds this directly, with no per-row host loop. The ids are `I32`, the one
    /// index dtype (`IndexedMatMul`, `Gather` and the other index consumers read them as is). Precondition: each last-axis `rank` slice is a
    /// permutation of `0..E`; [`crate::ops::stable_descending_rank`] guarantees that even for tied scores. `k` is a
    /// trace-time constant (static shape, capture-safe). This op inverts rank and has no score-order or tie-break
    /// semantic of its own.
    ArgTopK {
        /// The number of indices extracted per row.
        k: usize,
    },
    /// Indexed matmul (card 088, sparse-MoE gather-free GEMM): `out[m,n] = sum_k x[m,k] * W[idx[m],k,n]`. Inputs are
    /// the activation `x [M,K]`, a stacked weight `W [E,K,N]`, and per-row expert ids `idx [M]` (I32). Each row `m`
    /// contracts against its own expert `W[idx[m]]` with no prior copy of the selected experts' weights (that copy
    /// made `moe_sparse` slower than dense). Output `[M,N]`, dtype = x's. One definition (the eager eval gathers
    /// per-row; the kernel reads the selected expert's rows in-kernel through `ContractionSpec::Indexed`). An id
    /// outside `0..E` is a typed oracle error and a NaN output row on every device.
    IndexedMatMul {
        /// How each row names its expert: the `idx [M]` operand above ([`ExpertRows::PerRow`]), or an
        /// [`OpKind::ExpertGroup`] grouping in its place ([`ExpertRows::Grouped`], compiler-formed, POOT-1451).
        rows: ExpertRows,
        /// How the activation and the stacked weight are read (POOT-1430).
        precision: OperandPrecision,
    },
    /// The block-aligned grouping of MoE rows by expert (POOT-1451, vLLM's `moe_align_block_size`): `ids [M]`
    /// (I32, the per-row expert ids of an indexed contraction) to the I32 vector [`ExpertGrouping`](crate::ExpertGrouping) lays out, the
    /// padded order (bucket by bucket, each bucket's rows in row order and its run padded with the sentinel `M` to
    /// whole tiles of `block` positions) and then each tile's bucket. A row whose id is outside `0..experts` falls
    /// in bucket `experts`, after every expert, whose tiles name no expert: the contraction that reads the grouping
    /// fails those rows closed (NaN), never drops or reroutes them.
    ///
    /// Compiler-only: the `group_expert_rows` pass forms it, with the block the planner's tiling of the
    /// contractions that read it wants, for a contraction the planner tiles ([`ExpertRows::Grouped`]).
    ExpertGroup {
        /// The expert count; ids in `0..experts` are valid.
        experts: usize,
        /// Positions per tile.
        block: usize,
    },
    /// Write `update` (input 1) into a copy of `operand` (input 0) starting at the scalar index `index` (input 2)
    /// along `axis`, leaving the rest unchanged (XLA DynamicUpdateSlice, single axis). The KV-cache slot write:
    /// `operand[.., index..index+update.shape[axis], ..] = update`. Result type == `operand`'s type. The index is
    /// typically an inline literal (the decode graph is pos-specialized).
    DynamicUpdateSlice {
        /// The axis the update is written along.
        axis: usize,
    },
    /// A fused elementwise region (G5): a composition of pointwise steps lowered to one kernel. The eqn's
    /// `inputs` are the region's external inputs in order; see [`FusedRegion`].
    Fused(FusedRegion),
    /// A row-wise (reduction-rooted) fused region (G5b): last-axis reductions + their pointwise feed and
    /// epilogue, lowered to one row-at-a-time kernel; see [`RowRegion`].
    FusedRow(RowRegion),
    /// Side output `index` of the multi-output [`OpKind::FusedRow`] or [`OpKind::SiblingContraction`] that defines its
    /// one operand (POOT-1456, POOT-1756): a value the producer's kernel writes besides its primary result, of type
    /// `ty`. It names a value; it computes nothing, and it plans no dispatch. The graph check holds the pairing: the
    /// operand is a multi-output producer result, `index` is one of its side outputs, `ty` is that output's type, and
    /// each side output has exactly one projection.
    SideOutput {
        /// Which of the region's side outputs this is.
        index: usize,
        /// The side output's type.
        ty: TensorType,
    },
    /// Fused attention, inputs `[q, k, v, mask]` with `q[B,Hq,Lq,D]`, `k`/`v[B,Hq/n_rep,Lk,D]` and
    /// `mask[B,Hm,Lq,Lk]` (`Hm` is 1 or Hq), all dense: `infer` rejects any other operand shape. Output
    /// `[B,Hq,Lq,D]` (== q's type). `Lq` and `Lk` are independent: decode is `Lq == 1` against a capacity-long cache, a
    /// first prefill `Lq == Lk`, a prefill into a cache `1 < Lq < Lk`; all one op. The op does GQA (`n_rep = Hq/Hkv`), the implicit transpose and an online (running max/sum)
    /// softmax over the keys internally, never materializing the `[B,Hq,Lq,Lk]` scores. Its definition is the
    /// `ops::masked_attention` decomposition. The planner chooses its kernel and schedule.
    Attention(AttentionAttrs),
    /// Fused RoPE (rotary position embedding), inputs `[x, cos, sin]`. `x[.., D]` is the per-head tensor;
    /// `cos`/`sin` are the position-selected tables of width `rot` (`rot <= D`; `rot == D` for full rotary,
    /// `rot < D` for phi3/qwen3next partial rotary where `[rot, D)` passes through unrotated). cos/sin broadcast
    /// into `x`'s leading dims (as in the decomposition's `Mul(xr, cos)`) without growing them; `infer` rejects a
    /// table that would broadcast `x` up. Output type == `x`'s type. The
    /// definition is the `ops::rope_partial` half-split-rotate decomposition
    /// (`out = xr*cos + rotate_half(xr)*sin`, `rotate_half(x) = concat(-x2, x1)` with `x1 = x[..half]`,
    /// `x2 = x[half..rot]`, `half = rot/2`); eval reproduces it exactly. Introduced by `poot-graph-plan`'s
    /// `rope_fusion` pass (structural match of that chain), lowered to the synthesized `kernelgen::rope` kernel:
    /// one dispatch replacing the slice/slice/neg/concat/mul/mul/add chain (~6-8 dispatches per rope call).
    /// Uses the GPT-NeoX / HF half-split pairing; architectures with interleaved RoPE either pair accordingly
    /// in the graph or keep the half-split weight layout.
    Rope {
        /// The rotary width: how many leading elements of the last axis are rotated, even and at most `D`.
        rot: usize,
    },
    /// A bounded recurrence over the sequence axis (POOT-634): the gated delta rule (GDN) or the Mamba2
    /// SSD, with ONE typed packed result `[1, H, L + S, W]`. Rows `..L` are the sequence output `y`, rows
    /// `L..L + S` the carried state `s_out` ([`ScanLayout`](crate::ScanLayout) names the ranges; [`crate::Builder::scan`]
    /// returns the two projections as a [`crate::ScanResult`]). The operands are [`ScanFamily::operands`](crate::ScanFamily::operands)
    /// long, in the order the family documents. Its definition is the family's chunked primitive chain
    /// (`ops::scan_delta_rule_packed` / `ops::scan_ssd_packed`), one chunk body per chunk; the CPU oracle evaluates one chunk window at a time with the state carried; a planner
    /// schedule runs the sequence in a loop of bounded dispatches instead. One source-admissible
    /// recurrence carrier, not a fusion or schedule choice.
    Scan(ScanAttrs),
    /// The per-query block selection of a sparse-attention indexer (POOT-1143): the best `k` of the blocks
    /// of `ratio` consecutive positions that a query's position has completed, ranked by score. Operands
    /// are the block scores `[R, 1, T, NB]` (F32) and the queries' absolute positions `[R, T]` (I32). The
    /// one typed result is I32 `[R, 1, T, K + NB]` ([`BlockTopKAttrs::layout`] names the halves): the
    /// first `K` entries are the selected block ids in ascending order, `-1` after the last when fewer than
    /// `K` blocks are eligible; the last `NB` are the `0`/`1` keep indicator of each block.
    ///
    /// Block `b` is eligible for a query at position `p` when every position of it is at or before `p`:
    /// `b * ratio + ratio - 1 <= p`. Eligible blocks rank by canonical score
    /// ([`crate::ops::canonical_router_scores`]) descending, ties to the lower block; ineligible blocks are
    /// never selected. Its definition is the primitive chain of [`crate::ops::block_top_k_packed`]: a stable
    /// rank over all `NB` blocks, quadratic in `NB`, so the CPU oracle refuses past a block-count bound
    /// and a device runs a linear selection kernel instead. The selected set is exact on every executor.
    ///
    /// A tracer never emits it: it states the composition above and `compile`'s selection pass forms the op.
    BlockTopK(BlockTopKAttrs),
    /// The stable descending rank along the last axis of F32 scores (POOT-1543), the router's contract:
    /// `rank[.., i]` is the position of element `i` under "canonical score descending, lower index first on equal
    /// scores" ([`crate::ops::canonical_router_scores`]), so every row is a permutation of `0..E`. Operands are
    /// the scores `[.., E]` and, when [`StableRankAttrs::masked`], the eligibility `[.., E]` (F32); the result is
    /// F32 `[.., E]`, integer valued. Eligible elements (`eligible >= 1`, NaN is not eligible) rank before
    /// ineligible ones. Its definition is [`crate::ops::stable_descending_rank`] /
    /// [`crate::ops::stable_descending_rank_masked`], quadratic in `E`; a device sorts the row's distinct
    /// `(key, index)` pairs instead, and the tuples are distinct, so the permutation is unique and bit-identical.
    ///
    /// A tracer never emits it: it states the composition above and `compile`'s selection pass forms the op.
    StableRank(StableRankAttrs),
    /// Attention over the blocks a [`OpKind::BlockTopK`] selected (POOT-1143): each query reads only the keys of
    /// its `K` selected blocks and of its own unfinished block, not all `Lk`. Operands `[q, k, v, ids, pos]`:
    /// `q [B,Hq,Lq,Dk]`, `k [B,Hkv,Lk,Dk]`, `v [B,Hkv,Lk,Dv]` (the cache, stored positions past `Lk` never
    /// read), `ids [B,1,Lq,K]` I32 (the selected block ids, ascending, `-1` after the last: the ids half of a
    /// `BlockTopK` result; the contract is that `ids` come from one: eligible, complete blocks, each once, none
    /// the query's own unfinished block, which a device kernel would otherwise read twice) and `pos [B,Lq]` I32 (the queries' absolute positions). Output `[B,Hq,Lq,Dv]`.
    ///
    /// Query `(b, i)` at position `p` reads key `j` when `j <= p` and either block `j / ratio` is among its
    /// `ids`, or `j >= ((p + 1) / ratio) * ratio` (the unfinished block, always visible, unscored); the
    /// scores are `q . k * scale`, softcapped if asked, and softmax runs over the visible keys only. Its
    /// definition is the dense [`OpKind::Attention`] under the additive mask those conditions make
    /// ([`crate::ops::selected_attention`]); a device kernel visits `(K + 1) * ratio` positions per query
    /// instead of `Lk`, so its sum is reassociated (ADR-0101 tier 2) while the keys it reads are exact.
    ///
    /// A tracer never emits it: it states [`crate::ops::selected_attention`] and `compile`'s selection pass forms
    /// the op.
    SelectedAttention(SelectedAttentionAttrs),
    /// A cross-replica collective reduce (card 049a, tensor-parallel). Each rank holds a same-shaped partial tensor;
    /// the collective combines them with `op` and distributes the result back to every rank. The output type is
    /// identical to the input type.
    ///
    /// `axis` is the shard axis (which logical dimension was split across ranks at the row-parallel matmul's weight
    /// sharding). It is metadata for the multi-device lowering (ring-allreduce, card 049b) and shard-shape checking;
    /// it does not index an axis that gets reduced here.
    ///
    /// The oracle evaluates one rank: the identity (`AllReduce(x)` over one replica is `x`). A collective is a cut
    /// point between stage programs, never an equation a stage program plans (`compile` refuses it).
    AllReduce {
        /// The combiner applied across replicas.
        op: RedOp,
        /// The shard (contraction) axis this collective collapses across replicas. Metadata only for this slice; the
        /// ring-allreduce lowering (card 049b) uses it for buffer sizing.
        axis: usize,
    },
    /// Cross-replica all-gather (column-parallel matmul). Each rank holds a slice of the output tensor along
    /// `axis`; the collective concatenates the slices of `world` ranks, so the output's `axis` dimension is
    /// `world` times the input's.
    ///
    /// A collective is a cut point between stage programs, never an equation a stage program plans: `compile`
    /// refuses one inside a stage graph, and the oracle refuses `world > 1` (there is no identity to fall
    /// back on once the axis has grown).
    AllGather {
        /// The output axis along which ranks are concatenated. In column-parallel matmul this is the last axis
        /// (the N / output-feature axis).
        axis: usize,
        /// The number of ranks whose slices are concatenated. `1` is the identity.
        world: NonZeroU32,
    },
    /// Exact uniform noise from an integer seed (card 551a, R472-007): one integer hash plus a
    /// power-of-two multiply, bit-exact on every backend (tier 1, ADR-0101). Input `seed [..]` I32 (u32
    /// bits); output `[.., cols]` F32. For row-major flat index `r` (the seed's own flat position) and
    /// column `i`, `x = fmix32(seed[r] XOR wrapping_mul(i, 0x9E3779B9))` (the column alone, so a seed
    /// draws the same noise whichever row of a batch it rides in), `u = (2 * (x >> 9) +
    /// 1) * 2^-24`: an exact I32->F32 conversion below `2^24` and a power-of-two multiply, so `u` is
    /// always in `[2^-24, 1 - 2^-24]` and a double `log` of it never diverges. See
    /// [`hash32`] and [`random_uniform_at`].
    RandomUniform {
        /// The number of noise columns per seed: the last extent of the output.
        cols: usize,
    },
    /// Pick one token per row (card 551a, R472-007, R-551a-2, deval.md section 8): fixes the three
    /// lane-order/NaN/sentinel bugs of the per-backend sampler bodies Card 447 consolidated, by making
    /// sampling a graph suffix with one semantic definition (ADR-0101, L7). `rule` selects the operand
    /// list (see [`SampleRule`]); every rule shares one row-max / non-finite pass over the raw `logits`
    /// (before any top-k/top-p truncation) and one `(value desc, index asc)` tie rule. Output `[.., 2]`
    /// I32 = `(token, non_finite_index)`: `non_finite_index` is the lowest index `i` with
    /// `!logits[i].is_finite()`, or `-1` when every logit in the row is finite; `token` is forced to `0`
    /// when `non_finite_index >= 0`, so the output is fully determined even though the driver (card
    /// 551b) never commits a faulted row's token. F32 logits only (every other dtype is a typed
    /// `ShapeError`); see `poot_blocks::sampling::sample_head`.
    ///
    /// A primitive with a closed rule set, not a composite: its top-k and top-p floors are value-threshold
    /// bisections over the row (a data-dependent search no elementwise or last-axis reduction composition
    /// states), and the contract's tiers are stated per rule (ADR-0114). The rule set is the
    /// [`SampleRule`] enum, exhaustively matched at every consumer, so a new rule is a compile error
    /// at each one rather than an open extension point. The exact host sampler is the reference for the
    /// distribution (`poot-llm`'s `Sampler`), never this op's evaluator.
    SampleToken {
        /// Which sampler the operand list and semantics follow.
        rule: SampleRule,
    },
}
