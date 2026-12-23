//! The [`super::Schedule::RegisterTiled`] loop nest: the one `M > 1` contraction body, for every operand load.
//! A front end supplies only how the weight tile is read ([`TiledWeight`]): runs of decoded values along a
//! weight row for an `[N, K]` weight (the dense loader in every storage, the packed descriptor decode), or the
//! elements of a `[K, N]` weight, staged along `N`. An indexed contraction (each row reading its own expert's
//! weight) is the same nest over its rows grouped by expert ([`GroupedRows`]): a tile is one expert's.
//!
//! A workgroup of `lanes x lanes` lanes owns a `(lanes * rows) x (lanes * cols)` output tile, and each lane
//! accumulates a `rows x cols` register tile of it ([`MicroTile::Scalar`], which owns the dot step, the owner map
//! and the element view the store chain is written against). The registers are the point: a lane that owns one
//! output decodes one weight element and reads two LDS values per FMA, so the decode and the LDS traffic bound
//! the kernel; a lane that owns a register tile decodes each staged weight element once for all the tile's rows
//! and reads `rows + cols` LDS values per `rows * cols` FMAs. `K` is staged a round (the launch's depth) at a
//! time. The activation (and an `[N, K]` weight) is staged as runs of consecutive `K` values: a lane loads `run`
//! activation values and decodes `run` weight values per slot, so a weight run's address chain, word loads and
//! shared scale are emitted once. A `[K, N]` weight is staged in blocks of adjacent columns with adjacent lanes
//! adjacent in `N`, its coalesced direction ([`ColumnBlock`]): one value per slot into a scalar tile, a 4 x 4 block
//! transposed into a fragment tile.

use poot_kernel_ir::{
    AsyncCopyCache, BasicBlock, BinOp, BlockId, Body, Constant, IndexAxis, Local, LocalDecl,
    Operand, Place, Rvalue, Statement, Terminator, Ty,
};

use super::epilogue::BoundEpilogue;
use super::indexed::{RowExpert, emit_poison, emit_row_expert};
use crate::emit::{Emit, bin, copy, cu, emit_read_meta};
use crate::helpers::{Alloc, WeightLane, WeightLayout, elem, guard};
use crate::microtile::{
    Acc, Elements, Geometry, MicroTile, ScratchLds, Staged, StagedMajor, StoreAt,
};
use crate::precision::{ProductRead, store_value};

mod async_ring;
mod layout;
mod staging;
use self::async_ring::{
    AsyncSlotCtx, emit_a_async_slots, emit_async_ring_pipeline, emit_b_async_slots,
};
pub(super) use layout::{
    ColumnBlock, LaunchShape, StagedTile, aliases_scratch, async_copy_width, combined_lds_bytes,
    combined_workgroup_locals, lds_bytes, stages_evenly, workgroup_locals,
};
pub(crate) use layout::{TiledExtents, TiledLaunch};
use staging::stage_round;
pub(super) use staging::{StagedWrite, stage_activation_round, stage_weight_round, write_staged};

/// The CFG [`tiled_body`] builds: the `GroupX`, `GroupY` and `LocalX` reads, the setup block, the pipelined `K`
/// loop (prologue, prefetch check, issue, dot, WAR barrier, decode+write), the drain (an `Opaque` fragment's
/// spill and barrier) and the finish (the element read), and then the store chain.
const GROUP_Y: u32 = 1;
const LANE: u32 = 2;
const SETUP: u32 = 3;
pub(super) const PROLOGUE: u32 = 4;
const FIRST_MULTIPLY: u32 = 5;
const USE: u32 = 6;
const WRITE: u32 = 7;
const ISSUE: u32 = 8;
const MULTIPLY: u32 = 9;
const SINGLE_PREFETCH_CHECK: u32 = 5;
const SINGLE_ISSUE: u32 = 6;
const SINGLE_DOT: u32 = 7;
const SINGLE_WAR: u32 = 8;
const SINGLE_WRITE: u32 = 9;
/// Blocks emitted by the software-pipelined `StagePipeline::Single` loop (`PROLOGUE..10`).
const SINGLE_PIPELINE_BLOCKS: u32 = 6;
/// Blocks emitted by the pure 2-stage `StagePipeline::DoubleAsync` ring (`PROLOGUE..15`).
const ASYNC_PIPELINE_BLOCKS: u32 = 11;
/// Blocks emitted by the hybrid 2-stage `StagePipeline::DoubleAsync` ring (`PROLOGUE..17`).
const ASYNC_HYBRID_PIPELINE_BLOCKS: u32 = 13;

/// The metadata words every [`tiled_body`] reads, in order. A grouped body ([`GroupedRows`]) reads its expert count
/// from a word of its own past these; a Split-K non-grouped body (`launch.split_k > 1`) reads its K-slice count
/// from [`META_SPLIT_K`].
pub(crate) const META_K: usize = 0;
pub(crate) const META_OUT_PER_BLOCK: usize = 1;
pub(crate) const META_M_PER_BLOCK: usize = 2;
pub(crate) const META_X_GROUPS: usize = 3;
pub(crate) const META_TILE_OFFSET: usize = 4;
pub(crate) const META_SPLIT_K: usize = 5;

/// The read of one run of an `[N, K]` weight row's values, as [`TiledWeight::Rows`] describes it.
pub(crate) type WeightRun<'f> =
    dyn FnMut(&mut Emit, &[Local], Local, Local, usize, Local, Local) -> Vec<Local> + 'f;

/// How [`tiled_body`] reads the weight tile, which must be the launch's [`WeightLayout`].
pub(crate) enum TiledWeight<'f> {
    /// An `[N, K]` weight: `run(e, step, weight_row, k0, count, k, weight_rows)` emits the `count` logical f32
    /// weight values `k0 .. k0 + count` of row `weight_row` of a weight with `weight_rows` rows of `k` values, `k0` a
    /// multiple of `count`; it is only ever called with the whole run inside `0..k` (`k` is a multiple of the
    /// launch's `run`, so a run is whole or wholly past the end). `step` is what the body's [`GroupedRows`] emitted
    /// for the tile's expert (empty without a grouping), and `weight_row` is then a row of that expert's `[N, K]`
    /// slab.
    Rows(&'f mut WeightRun<'f>),
    /// An `[N, K]` weight stored in two-halves-per-`u32` format (`Bf16Packed` / `F16Packed`) matching the fragment
    /// dtype, staged with whole rounds and packed `Ty::U32` LDS directly via aligned `u32` vector loads.
    PackedWords { weight: Local, word_align: usize },
    /// A `[K, N]` weight in `weight`, read through `lane`: block `b`'s `[K, out_per_block]` slab starts at element
    /// `b * K * out_per_block`, and under a [`GroupedRows`] the tile's expert's does.
    Columns { weight: Local, lane: WeightLane },
}

/// What a grouped tile emits for its `expert`: the weight state its runs read.
pub(crate) type ExpertStep<'f> = dyn FnMut(&mut Emit, Local) -> Vec<Local> + 'f;

/// The rows of an indexed contraction grouped by expert (POOT-1451, [`poot_graph_ir::ExpertGrouping`]): the grid's
/// rows are the grouping's `P` padded positions (`metadata` word [`META_M_PER_BLOCK`]) in one block, the output is
/// `[M, out_per_block]` in row order, and one output tile of rows is one tile of the grouping (the launch's tile
/// rows are the grouping's block), so all its rows read one expert's weight and the tile runs one `K` loop. Each
/// staged activation slot reads the row its position holds (a sentinel position re-reads a real row, whose output is
/// never stored), each store writes the row its position holds and skips a sentinel, and a tile whose first
/// position is the sentinel is past every bucket, so its workgroup returns before it stages anything. `metadata`
/// word `experts_word` is `E`; a tile whose expert word is outside `0..E` (the bucket of invalid ids) stores NaN in
/// each of its rows.
pub(crate) struct GroupedRows<'f> {
    /// The `I32` grouping: the padded order, then each tile's expert.
    pub(crate) groups: Local,
    /// The metadata word holding the expert count `E`.
    pub(crate) experts_word: usize,
    /// Activation row repeat divisor (`1` for 1:1 rows; `R >= 2` when routed row `m` reads `x[m / R, :]`).
    pub(crate) act_row_divisor: usize,
    /// What the tile's expert needs from the weight, emitted once and handed to every [`TiledWeight::Rows`] run (a
    /// packed stack's per-source slab offsets; the slab's first row for a dense one).
    pub(crate) step: &'f mut ExpertStep<'f>,
}

/// The body's buffers: the full parameter list (`unit`, the activation, the weight sources, the grouping of an
/// indexed contraction, epilogue leaves, `metadata`, `out`), where the ones the loop nest itself reads sit, the
/// epilogue each output runs through before its store, and the expert grouping of an indexed contraction.
pub(crate) struct TiledBody<'a> {
    pub(crate) name: &'a str,
    pub(crate) params: Vec<LocalDecl>,
    pub(crate) activation: Local,
    pub(crate) metadata: Local,
    pub(crate) out: Local,
    pub(crate) epilogue: Option<BoundEpilogue<'a>>,
    pub(crate) grouped: Option<GroupedRows<'a>>,
    /// How the two staged tiles are read: the declared operand precision, applied where each value is staged.
    pub(crate) read: ProductRead,
}

/// What the setup of a grouped body ([`GroupedRows`]) knows about its tile, loop-invariant.
#[derive(Clone, Copy)]
pub(super) struct GroupedTile {
    /// The grouping.
    pub(super) groups: Local,
    /// The last padded position, `P - 1`: every position read is clamped to it.
    pub(super) last_position: Local,
    /// The word of the tile's expert, `P + tile` (the tile clamped to the last).
    expert_at: Local,
    /// Whether the workgroup is a tile of the grid's one block, not a folded grid's padding.
    pub(super) in_grid: Local,
    /// Whether the tile holds a row: it is in the grid and its first position is not the sentinel.
    occupied: Local,
}

/// The row padded position `position` of `groups` holds, as an index: the sentinel reads as the row count.
pub(super) fn emit_grouped_row(e: &mut Emit, groups: Local, position: Local) -> Local {
    let word = e.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(groups, position))));
    e.let_(
        Ty::Usize,
        Rvalue::Cast {
            to: Ty::Usize,
            operand: copy(word),
        },
    )
}

/// One staged slot of one operand's tile: where its values land in LDS and where they come from.
pub(super) struct StagedSlot {
    /// The slot's first `K` offset within the round.
    k_offset: Local,
    /// The LDS slot of the first value; value `j` of a run is `j` rows (`stride` slots each) further.
    lds_idx: Local,
    /// The activation row's first element (A), the weight row (`[N, K]` B), or the weight column (`[K, N]` B).
    source: Local,
}

/// One `Statement::AsyncCopyGlobalToLds` slot of a `StagePipeline::DoubleAsync` operand tile.
pub(super) struct AsyncSlot {
    /// First `K` element offset within the round (`0..depth`, multiple of `bytes / 2`).
    pub(super) k_offset: Local,
    /// `k_offset / 2`: word offset for packed `Ty::U32` global weight sources.
    pub(super) k_word_offset: Local,
    /// Destination `Ty::U32` word index within `Stage[0]` of `SHARED_POOL_ARRAY`.
    pub(super) lds_word: Local,
    /// Global source element/word index of `k = 0` for this slot's row (`clamped_row * stride`).
    pub(super) src_row_base: Local,
    /// Loop-invariant row/column bounds check (`true` when inside `M`/`N` and `blocks`).
    pub(super) in_bounds: Local,
}

/// `Ty::U32` word offset into `SHARED_POOL_ARRAY` for a `StagePipeline::DoubleAsync` ring stage.
#[derive(Clone, Copy)]
pub(super) enum StageOffset {
    Zero,
    Const(usize),
    Dynamic(Local),
}

/// The [`super::Schedule::RegisterTiled`] loop nest, shared by every operand load.
///
/// `metadata` is `[K, out_per_block, m_per_block, x_groups, tile_offset]` ([`META_K`]..); `activation` is `[rows,
/// K]` and `out` is `[rows, out_per_block]` with `rows = blocks * m_per_block` (block-diagonal: block `b`'s rows read
/// weight rows `b * out_per_block ..` of an `[N, K]` weight, or the `b`th slab of a `[K, N]` one). A flat tile
/// index `g = tile_offset + GroupY * x_groups + GroupX` (`tile_offset` is the first tile of the range this dispatch
/// covers: a contraction over the device's watchdog budget or tiled-GEMM workgroup ceiling is several dispatches
/// over disjoint tile ranges, 0 when unsplit) is laid out block-major, so one workgroup's staged weight tile is
/// always one block's, and every edge read is clamped in range, never branched on inside the barrier'd loop: a
/// row or column past the block re-reads a real one (its output is never stored, and an output depends on its
/// own row and column alone), and a `K` tail re-reads the last run or element, which the weight tile zeroes. A
/// workgroup past the last tile of a folded grid reads the last real block and never stores.
///
/// The `K` tail is zeroed on the weight tile only, so an activation `Inf`/`NaN` in the last real run reaches the
/// tail slots as `Inf * 0 = NaN`; that output was already non-finite for any nonzero weight there.
///
/// With a [`GroupedRows`] the rows are the grouping's positions (see there): each stored output adds its tile's
/// poison (`0.0`, or NaN for an expert outside `0..E`) before the epilogue. The early return of an empty tile reads
/// the grouping at a tile-uniform index, so it is uniform control flow ahead of the loop's barriers.
pub(crate) fn tiled_body(
    spec: TiledBody<'_>,
    launch: TiledLaunch,
    mut weight: TiledWeight<'_>,
) -> Body {
    let TiledBody {
        name,
        params,
        activation,
        metadata,
        out,
        epilogue,
        grouped,
        read,
    } = spec;
    debug_assert_eq!(
        matches!(weight, TiledWeight::Columns { .. }),
        launch.layout == WeightLayout::Kn,
        "the weight read is the launch's layout"
    );
    let shape = launch.shape;
    let (owners, micro) = (shape.owners, shape.micro);
    // One LDS row of a staged tile is padded, so the cooperative stores (adjacent lanes adjacent in the tile's
    // rows or columns, or in a row's depth) and the dot reads (adjacent lanes adjacent in a register tile, or a
    // fragment lane reading its row) spread over the banks.
    let [a_tile, b_tile] = shape.tiles();
    let lane_count = shape.lane_count();
    let (edge_m, edge_n) = micro.output_tile(owners.0, owners.1);
    let a_async = if launch.is_double_async()
        && matches!(micro, MicroTile::Fragment(f) if read.activation_stored == Some(f.dtype))
    {
        async_copy_width(launch.extents_k, edge_m, shape.depth, lane_count)
    } else {
        None
    };
    let b_async = if launch.is_double_async()
        && matches!(weight, TiledWeight::PackedWords { .. })
        && matches!(micro, MicroTile::Fragment(f) if read.weight_stored == Some(f.dtype))
    {
        async_copy_width(launch.extents_k, edge_n, shape.depth, lane_count)
    } else {
        None
    };
    let pipeline_blocks = if launch.is_double_async() {
        if a_async.is_some() != b_async.is_some() {
            ASYNC_HYBRID_PIPELINE_BLOCKS
        } else {
            ASYNC_PIPELINE_BLOCKS
        }
    } else {
        SINGLE_PIPELINE_BLOCKS
    };
    let post_loop = PROLOGUE + pipeline_blocks;
    let stores_start = post_loop + micro.drain_block_count(launch.alias_pool());
    let ret = stores_start + 2 * micro.accumulators() as u32;
    let n_inputs = (params.len() - 1) as u32;
    let scratch = if launch.alias_pool() {
        Some(ScratchLds::u32(SHARED_POOL_ARRAY))
    } else if micro.needs_spill() {
        Some(ScratchLds::f32(SCRATCH_ARRAY))
    } else {
        None
    };
    let mut al = Alloc::new(params);
    let gx = al.add(Ty::Usize, false);
    let gy = al.add(Ty::Usize, false);
    let l = al.add(Ty::Usize, false);
    let kt = al.add(Ty::Usize, true);
    // The weight slab a `[K, N]` tile reads: its block's, or a grouped tile's expert's.
    let b_slab = al.add(Ty::Usize, true);
    let mut acc = micro.accumulator(&mut al);

    // --- setup: tile coordinates, the loop-invariant parts of every staged slot, the accumulators ---
    let (tile, mut setup_statements) = emit_grid_tile(
        &mut al,
        launch,
        TileSources {
            metadata,
            out,
            gx,
            gy,
            grouped: grouped.is_some(),
        },
    );
    let mut setup = Emit::new(&mut al);

    // The owner map: which tile row and column each of this lane's accumulator elements is.
    let geometry = micro.geometry(&mut setup, l, owners.0, owners.1);

    // A grouped tile: tile `tile_row` of the grouping, whose `edge_m` positions start at `row_base` (the grid's one
    // block; a folded grid's padding workgroup, past it, stores nothing and its reads are clamped in range).
    let act_row_divisor = grouped.as_ref().map_or(1, |g| g.act_row_divisor).max(1);
    let max_act_row = if act_row_divisor > 1 {
        let act_rows = bin(
            &mut setup,
            Ty::Usize,
            BinOp::Div,
            copy(tile.rows),
            cu(act_row_divisor),
        );
        bin(&mut setup, Ty::Usize, BinOp::Sub, copy(act_rows), cu(1))
    } else {
        tile.max_row
    };
    let grouped_tile = grouped
        .as_ref()
        .map(|grouped| emit_grouped_tile(&mut setup, &tile, grouped.groups));
    let row_map = grouped_tile.map(|tile| (tile.groups, tile.last_position));

    let lanes = LaneSlots { l, launch, b_slab };
    let b_word_offset = if launch.uses_shared_pool() {
        a_tile.len / 2
    } else {
        0
    };

    let a_runs = if a_async.is_none() {
        emit_run_slots_with_divisor(
            &mut setup,
            lanes,
            a_tile,
            0,
            launch.a_stage_run(read.activation_stored.is_some()),
            RunSource {
                edge: edge_m,
                base: tile.row_base,
                row0: tile.block_row0,
                max_row: max_act_row,
                row_stride: Some(tile.k),
                row_map,
            },
            act_row_divisor,
        )
    } else {
        Vec::new()
    };
    let b_slots = if b_async.is_none() {
        match weight {
            TiledWeight::Rows(_) | TiledWeight::PackedWords { .. } => emit_run_slots(
                &mut setup,
                lanes,
                b_tile,
                b_word_offset,
                launch.b_stage_run(read.weight_stored.is_some()),
                RunSource {
                    edge: edge_n,
                    base: tile.col_base,
                    row0: tile.block_weight_row0,
                    max_row: tile.max_weight_row,
                    row_stride: None,
                    row_map: None,
                },
            ),
            TiledWeight::Columns { .. } => {
                emit_column_slots(&mut setup, lanes, &tile, b_tile, b_word_offset)
            }
        }
    } else {
        Vec::new()
    };

    // A grouped tile's expert: its weight state, the `[K, N]` slab it reads, and the poison its stores add.
    let mut step_state = Vec::new();
    let poison = grouped_tile.map(|grouped_at| {
        let grouped = grouped.expect("a grouped tile has its grouping");
        let experts = emit_read_meta(&mut setup, metadata, grouped.experts_word);
        let RowExpert { expert, valid } =
            emit_row_expert(&mut setup, grouped_at.groups, grouped_at.expert_at, experts);
        step_state = (grouped.step)(&mut setup, expert);
        if matches!(weight, TiledWeight::Columns { .. }) {
            emit_slab(&mut setup, &tile, expert, b_slab);
        }
        emit_poison(&mut setup, valid)
    });

    let a_async_slots = match a_async {
        Some((bytes, _)) => emit_a_async_slots(
            &mut setup,
            AsyncSlotCtx {
                l,
                launch,
                tile: &tile,
                grouped_tile,
                bytes,
                act_row_divisor,
                max_act_row,
            },
            a_tile,
        ),
        None => Vec::new(),
    };
    let b_async_slots = match b_async {
        Some((bytes, _)) => emit_b_async_slots(
            &mut setup,
            AsyncSlotCtx {
                l,
                launch,
                tile: &tile,
                grouped_tile,
                bytes,
                act_row_divisor: 1,
                max_act_row: tile.max_row,
            },
            b_tile,
            b_word_offset,
            step_state.first().copied(),
        ),
        None => Vec::new(),
    };

    micro.zero(&mut setup, &mut acc);
    let kt_init = tile.split.map_or_else(|| cu(0), |s| copy(s.k_start));
    setup.assign(Place::local(kt), Rvalue::Use(kt_init));
    setup_statements.extend(setup.take());
    let setup_block = BasicBlock {
        statements: setup_statements,
        terminator: match grouped_tile {
            Some(tile) => guard(tile.occupied, ret, PROLOGUE),
            None => goto(PROLOGUE),
        },
    };

    let rounds = Rounds {
        launch,
        tile,
        read,
        activation,
        a_runs,
        b_slots,
        a_async,
        b_async,
        a_async_slots,
        b_async_slots,
        b_slab,
        step_state,
    };
    let mut dot = Dot {
        shape,
        packed_lds: launch.packed_lds(),
        geometry: &geometry,
        acc: &mut acc,
    };
    let pipeline = if launch.is_double_async() {
        emit_async_ring_pipeline(&mut al, &rounds, &mut weight, &mut dot, kt, post_loop)
    } else {
        emit_pipeline(&mut al, &rounds, &mut weight, &mut dot, kt, post_loop)
    };

    // --- post-loop drain and finish: `Opaque` fragments synchronize the final `K`-loop operand reads
    // (`PRE_DRAIN`) and drain one 16x16 fragment per wave at a time through `SHARED_POOL_ARRAY` with
    // workgroup barriers separating each store, read, and subsequent overwrite; non-spilling tiles keep
    // the zero-scratch, zero-barrier `elements` path ---
    let (drain_blocks, elements) = micro.drain_elements(
        &mut al,
        &geometry,
        acc,
        scratch,
        launch.alias_pool(),
        post_loop,
    );

    let mut blocks_out = vec![
        thread_index(gx, IndexAxis::GroupX, GROUP_Y),
        thread_index(gy, IndexAxis::GroupY, LANE),
        thread_index(l, IndexAxis::LocalX, SETUP),
        setup_block,
    ];
    blocks_out.extend(pipeline);
    blocks_out.extend(drain_blocks);
    debug_assert_eq!(blocks_out.len() as u32, stores_start);
    let stores = emit_stores(
        &mut al,
        stores_start,
        elements,
        OutputStores {
            out,
            tile,
            grouped_tile,
            poison,
            epilogue,
            read,
        },
    );
    blocks_out.extend(stores);
    debug_assert_eq!(blocks_out.len() as u32, ret);
    blocks_out.push(BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    });

    let mut body = Body::new(name, n_inputs, al.locals, blocks_out);
    body.workgroup_size = [lane_count as u32, 1, 1];
    body.workgroup_locals = workgroup_locals(shape, launch.packed_lds(), scratch.is_some());
    body
}

/// A block that reads one thread index into `destination` and goes to block `target`.
pub(super) fn thread_index(destination: Local, dim: IndexAxis, target: u32) -> BasicBlock {
    BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(destination),
            dim,
            target: BlockId { index: target },
        },
    }
}

pub(super) fn goto(target: u32) -> Terminator {
    Terminator::Goto {
        target: BlockId { index: target },
    }
}

pub(super) fn barrier(target: u32) -> Terminator {
    Terminator::Barrier {
        target: BlockId { index: target },
    }
}

/// The LDS array of the staged activation tile (when not aliased into [`SHARED_POOL_ARRAY`]).
const ACTIVATION_ARRAY: u8 = 0;
/// The LDS array of the staged weight tile (when not aliased into [`SHARED_POOL_ARRAY`]).
const WEIGHT_ARRAY: u8 = 1;
/// The dedicated f32 accumulator spill scratch array when `Opaque` fragments fit unaliased.
pub(super) const SCRATCH_ARRAY: u8 = 2;
/// The single shared `Ty::U32` LDS word pool used when `shape.alias_scratch` aliases `Opaque` scratch over
/// the dead `[activation, weight]` operand storage after the `K` loop exits.
pub(super) const SHARED_POOL_ARRAY: u8 = 0;

/// Where the grid tile's coordinates come from.
#[derive(Clone, Copy)]
struct TileSources {
    metadata: Local,
    out: Local,
    gx: Local,
    gy: Local,
    /// Whether the rows are grouped by expert ([`GroupedRows`]).
    grouped: bool,
}

/// Split-K coordinates derived in setup when `launch.split_k > 1`: each workgroup computes one slice's
/// `[k_start, k_end)` K-rounds and stores its FP32 partial tile into slice `safe_split` of `[split_k, rows, N]`.
#[derive(Clone, Copy)]
pub(super) struct SplitKTile {
    split_k: Local,
    split_idx: Local,
    safe_split: Local,
    pub(super) k_start: Local,
    pub(super) k_end: Local,
}

/// What the setup block knows about this workgroup's tile and the extents around it, loop-invariant.
#[derive(Clone, Copy)]
pub(super) struct GridTile {
    pub(super) k: Local,
    pub(super) out_per_block: Local,
    pub(super) m_per_block: Local,
    /// The output rows and the blocks they fall in.
    pub(super) rows: Local,
    pub(super) blocks: Local,
    pub(super) weight_rows: Local,
    pub(super) max_weight_row: Local,
    pub(super) max_row: Local,
    /// With a `K` tail, the start of the last whole run.
    pub(super) last_run: Option<Local>,
    /// The tile rows of a block's grid.
    pub(super) tiles_row: Local,
    /// The rounds `K` takes, and the last of them.
    pub(super) kt_count: Local,
    pub(super) last_round: Local,
    /// The tile's block, and its tile row within it.
    pub(super) block: Local,
    pub(super) tile_row: Local,
    /// The tile's first row and column within its block.
    pub(super) row_base: Local,
    pub(super) col_base: Local,
    /// The block's first output row and first weight row.
    pub(super) block_row0: Local,
    pub(super) block_weight_row0: Local,
    /// Split-K slice coordinates when `launch.split_k > 1`.
    pub(super) split: Option<SplitKTile>,
}

/// Read the metadata and the output's length, and place this workgroup's tile in the grid.
fn emit_grid_tile(
    al: &mut Alloc,
    launch: TiledLaunch,
    sources: TileSources,
) -> (GridTile, Vec<Statement>) {
    let TileSources {
        metadata,
        out,
        gx,
        gy,
        grouped,
    } = sources;
    let (shape, run) = (launch.shape, launch.run);
    let (edge_m, edge_n) = shape.micro.output_tile(shape.owners.0, shape.owners.1);
    let depth = shape.depth;
    let mut setup = Emit::new(al);
    let k = emit_read_meta(&mut setup, metadata, META_K);
    let out_per_block = emit_read_meta(&mut setup, metadata, META_OUT_PER_BLOCK);
    let m_per_block = emit_read_meta(&mut setup, metadata, META_M_PER_BLOCK);
    let x_groups = emit_read_meta(&mut setup, metadata, META_X_GROUPS);
    let g = bin(&mut setup, Ty::Usize, BinOp::Mul, copy(gy), copy(x_groups));
    let g = bin(&mut setup, Ty::Usize, BinOp::Add, copy(g), copy(gx));
    let tile_offset = emit_read_meta(&mut setup, metadata, META_TILE_OFFSET);
    let g = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Add,
        copy(g),
        copy(tile_offset),
    );

    // `rows` and `blocks` come from `out`'s own length, never a metadata word: `out` is `[rows, out_per_block]`
    // when unsplit or `[split_k, rows, out_per_block]` when Split-K (`launch.split_k > 1`). A grouped body is one
    // block whose `m_per_block` grid rows are the grouping's positions, not the output's rows.
    let split_k_local =
        (launch.split_k > 1).then(|| emit_read_meta(&mut setup, metadata, META_SPLIT_K));
    let out_len = setup.let_(Ty::Usize, Rvalue::Len(Place::local(out)));
    let total_out_rows = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Div,
        copy(out_len),
        copy(out_per_block),
    );
    let rows = match split_k_local {
        Some(split_k) => bin(
            &mut setup,
            Ty::Usize,
            BinOp::Div,
            copy(total_out_rows),
            copy(split_k),
        ),
        None => total_out_rows,
    };
    let blocks = match grouped {
        true => setup.let_(Ty::Usize, Rvalue::Use(cu(1))),
        false => bin(
            &mut setup,
            Ty::Usize,
            BinOp::Div,
            copy(rows),
            copy(m_per_block),
        ),
    };
    let weight_rows = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Mul,
        copy(blocks),
        copy(out_per_block),
    );
    let max_weight_row = bin(&mut setup, Ty::Usize, BinOp::Sub, copy(weight_rows), cu(1));
    let max_row = bin(&mut setup, Ty::Usize, BinOp::Sub, copy(rows), cu(1));
    // With a `K` tail, the last run start: `k` is a multiple of `run`, so every run is whole or wholly past the end,
    // and a run past the end re-reads the last whole one (its values are masked to zero). None with whole rounds.
    let last_run =
        (!launch.whole_rounds).then(|| bin(&mut setup, Ty::Usize, BinOp::Sub, copy(k), cu(run)));

    let ceil_div = |e: &mut Emit, value: Local, divisor: usize| {
        let padded = bin(e, Ty::Usize, BinOp::Add, copy(value), cu(divisor - 1));
        bin(e, Ty::Usize, BinOp::Div, copy(padded), cu(divisor))
    };
    let tiles_col = ceil_div(&mut setup, out_per_block, edge_n);
    let tiles_row = ceil_div(&mut setup, m_per_block, edge_m);
    let kt_count = ceil_div(&mut setup, k, depth);
    // The last round: the pipeline issues the reads of one round past it, never used, and reads the last round
    // again in its place, so no address of that round leaves `K` (one workgroup-uniform clamp, not one per value).
    let last_round = bin(&mut setup, Ty::Usize, BinOp::Sub, copy(kt_count), cu(1));
    let tiles_per_block = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Mul,
        copy(tiles_row),
        copy(tiles_col),
    );
    let (tile_mn, split) = match split_k_local {
        Some(split_k) => {
            let tiles_total_mn = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Mul,
                copy(blocks),
                copy(tiles_per_block),
            );
            let split_idx = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Div,
                copy(g),
                copy(tiles_total_mn),
            );
            let tile_mn = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Rem,
                copy(g),
                copy(tiles_total_mn),
            );
            let max_split = bin(&mut setup, Ty::Usize, BinOp::Sub, copy(split_k), cu(1));
            let safe_split = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Min,
                copy(split_idx),
                copy(max_split),
            );
            // Balanced partition of `kt_count` rounds across `split_k` slices (`kt_count >= split_k` is checked
            // by `TiledLaunch::of`, so every slice runs at least one full round and `[k_start, k_end)` partitions
            // `0..kt_count` with zero overlap and zero gaps):
            //   k_start(s) = s * (kt_count / split_k) + min(s, kt_count % split_k)
            //   k_end(s)   = (s + 1) * (kt_count / split_k) + min(s + 1, kt_count % split_k)
            let base_rounds = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Div,
                copy(kt_count),
                copy(split_k),
            );
            let rem_rounds = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Rem,
                copy(kt_count),
                copy(split_k),
            );
            let extra_before = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Min,
                copy(safe_split),
                copy(rem_rounds),
            );
            let start_base = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Mul,
                copy(safe_split),
                copy(base_rounds),
            );
            let k_start = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Add,
                copy(start_base),
                copy(extra_before),
            );
            let next_split = bin(&mut setup, Ty::Usize, BinOp::Add, copy(safe_split), cu(1));
            let extra_end = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Min,
                copy(next_split),
                copy(rem_rounds),
            );
            let end_base = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Mul,
                copy(next_split),
                copy(base_rounds),
            );
            let k_end = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Add,
                copy(end_base),
                copy(extra_end),
            );
            (
                tile_mn,
                Some(SplitKTile {
                    split_k,
                    split_idx,
                    safe_split,
                    k_start,
                    k_end,
                }),
            )
        }
        None => (g, None),
    };
    let block = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Div,
        copy(tile_mn),
        copy(tiles_per_block),
    );
    let tile_in_block = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Rem,
        copy(tile_mn),
        copy(tiles_per_block),
    );
    let tile_row = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Div,
        copy(tile_in_block),
        copy(tiles_col),
    );
    let tile_col = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Rem,
        copy(tile_in_block),
        copy(tiles_col),
    );
    let row_base = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Mul,
        copy(tile_row),
        cu(edge_m),
    );
    let col_base = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Mul,
        copy(tile_col),
        cu(edge_n),
    );
    let block_row0 = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Mul,
        copy(block),
        copy(m_per_block),
    );
    let block_weight_row0 = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Mul,
        copy(block),
        copy(out_per_block),
    );

    let grid = GridTile {
        k,
        out_per_block,
        m_per_block,
        rows,
        blocks,
        weight_rows,
        max_weight_row,
        max_row,
        last_run,
        tiles_row,
        kt_count,
        last_round,
        block,
        tile_row,
        row_base,
        col_base,
        block_row0,
        block_weight_row0,
        split,
    };
    (grid, setup.take())
}

/// Place a grouped tile: tile `tile_row` of the grouping, whether the workgroup is in the grid's one block, and
/// whether the tile holds a row.
fn emit_grouped_tile(setup: &mut Emit, grid: &GridTile, groups: Local) -> GroupedTile {
    let GridTile {
        m_per_block,
        tiles_row,
        tile_row,
        block,
        row_base,
        rows,
        ..
    } = *grid;
    let last_position = bin(setup, Ty::Usize, BinOp::Sub, copy(m_per_block), cu(1));
    let last_tile = bin(setup, Ty::Usize, BinOp::Sub, copy(tiles_row), cu(1));
    let tile = bin(
        setup,
        Ty::Usize,
        BinOp::Min,
        copy(tile_row),
        copy(last_tile),
    );
    let expert_at = bin(setup, Ty::Usize, BinOp::Add, copy(m_per_block), copy(tile));
    let in_grid = bin(setup, Ty::Bool, BinOp::Eq, copy(block), cu(0));
    let head_at = bin(
        setup,
        Ty::Usize,
        BinOp::Min,
        copy(row_base),
        copy(last_position),
    );
    let head = emit_grouped_row(setup, groups, head_at);
    let real = bin(setup, Ty::Bool, BinOp::Lt, copy(head), copy(rows));
    let occupied = bin(setup, Ty::Bool, BinOp::BitAnd, copy(in_grid), copy(real));
    GroupedTile {
        groups,
        last_position,
        expert_at,
        in_grid,
        occupied,
    }
}

/// What every staged slot is cut from: the lane, the launch and the slab a `[K, N]` tile reads.
#[derive(Clone, Copy)]
pub(super) struct LaneSlots {
    pub(super) l: Local,
    pub(super) launch: TiledLaunch,
    /// The weight slab a `[K, N]` tile reads: its block's, or a grouped tile's expert's.
    pub(super) b_slab: Local,
}

/// Where the runs of one run tile come from.
#[derive(Clone, Copy)]
pub(super) struct RunSource {
    /// The tile's rows.
    pub(super) edge: usize,
    /// The tile's first row in its block.
    pub(super) base: Local,
    /// The block's first buffer row, and the last real one.
    pub(super) row0: Local,
    pub(super) max_row: Local,
    /// The elements of one buffer row, when the slot's source is the row's first element and not the row.
    pub(super) row_stride: Option<Local>,
    /// A grouping and its last position, when the row is a padded position of the grouping.
    pub(super) row_map: Option<(Local, Local)>,
}

/// The lane's staged runs of one run tile: run `r = q * lane_count + l` is row `r / runs_per_row`, `K` offset
/// `(r % runs_per_row) * run` (adjacent lanes adjacent in `K`: the coalesced direction of a row-major operand).
/// The row becomes the buffer row the run reads, clamped to the last real one. A row past the block (or the
/// buffer) re-reads a real row: its output is never stored, and each output depends on its own row and column
/// alone, so no edge needs a mask. Under a `row_map` the row is a padded position, and the run reads the row that
/// position holds (a sentinel clamps to the last real row like any edge row).
pub(super) fn emit_run_slots(
    setup: &mut Emit,
    lanes: LaneSlots,
    staged: StagedTile,
    word_offset: usize,
    stage_run: usize,
    from: RunSource,
) -> Vec<StagedSlot> {
    emit_run_slots_with_divisor(setup, lanes, staged, word_offset, stage_run, from, 1)
}

/// [`emit_run_slots`] with an optional compile-time `row_divisor` (`>= 1`): when `row_divisor > 1`,
/// divides the resolved row index by `cu(row_divisor)` in `SETUP` before clamping to `max_source_row`.
pub(super) fn emit_run_slots_with_divisor(
    setup: &mut Emit,
    lanes: LaneSlots,
    staged: StagedTile,
    word_offset: usize,
    stage_run: usize,
    from: RunSource,
    row_divisor: usize,
) -> Vec<StagedSlot> {
    let LaneSlots { l, launch, .. } = lanes;
    let RunSource {
        edge,
        base,
        row0: source_row0,
        max_row: max_source_row,
        row_stride: source_stride,
        row_map,
    } = from;
    let StagedTile { major, stride, .. } = staged;
    let lane_count = launch.shape.lane_count();
    let runs_per_row = launch.shape.depth / stage_run;
    let slot_count = edge * runs_per_row / lane_count;
    let packed_lds = launch.packed_lds();
    (0..slot_count)
        .map(|q| {
            let r = bin(setup, Ty::Usize, BinOp::Add, copy(l), cu(q * lane_count));
            let k_chunk = bin(setup, Ty::Usize, BinOp::Rem, copy(r), cu(runs_per_row));
            let k_offset = bin(setup, Ty::Usize, BinOp::Mul, copy(k_chunk), cu(stage_run));
            let tile_idx = bin(setup, Ty::Usize, BinOp::Div, copy(r), cu(runs_per_row));
            let lds_idx = if packed_lds {
                debug_assert_eq!(major, StagedMajor::X);
                debug_assert_eq!(stride % 2, 0);
                debug_assert_eq!(stage_run % 2, 0);
                let k_word = bin(
                    setup,
                    Ty::Usize,
                    BinOp::Mul,
                    copy(k_chunk),
                    cu(stage_run / 2),
                );
                let within = staged_word(setup, major, stride / 2, k_word, tile_idx);
                if word_offset == 0 {
                    within
                } else {
                    bin(setup, Ty::Usize, BinOp::Add, copy(within), cu(word_offset))
                }
            } else {
                staged_word(setup, major, stride, k_offset, tile_idx)
            };

            let in_block = bin(setup, Ty::Usize, BinOp::Add, copy(base), copy(tile_idx));
            let row = bin(
                setup,
                Ty::Usize,
                BinOp::Add,
                copy(source_row0),
                copy(in_block),
            );
            let row = match row_map {
                Some((groups, last_position)) => {
                    let position =
                        bin(setup, Ty::Usize, BinOp::Min, copy(row), copy(last_position));
                    emit_grouped_row(setup, groups, position)
                }
                None => row,
            };
            let row = if row_divisor > 1 {
                bin(setup, Ty::Usize, BinOp::Div, copy(row), cu(row_divisor))
            } else {
                row
            };
            let source_row = bin(
                setup,
                Ty::Usize,
                BinOp::Min,
                copy(row),
                copy(max_source_row),
            );
            let source = match source_stride {
                Some(stride) => bin(setup, Ty::Usize, BinOp::Mul, copy(source_row), copy(stride)),
                None => source_row,
            };
            StagedSlot {
                k_offset,
                lds_idx,
                source,
            }
        })
        .collect()
}

/// The lane's staged blocks of a `[K, N]` tile ([`ColumnBlock`]: `cols` columns by `deep` `K` values): block
/// `r = q * lane_count + l` starts at column `(r % (edge_n / cols)) * cols` and `K` offset
/// `(r / (edge_n / cols)) * deep` (adjacent lanes adjacent in `N`). A slot's `source` is its first column, clamped
/// so the block ends at the block's last real column: `out_per_block` is a multiple of `cols`, so a block is
/// wholly in range or wholly past it, and one past it re-reads a real one (its outputs are never stored). The slab
/// it sits in is `b_slab`: the block's (a padding workgroup's block clamped to the last real one), set here, or
/// under a grouping the tile's expert's, set with the expert.
fn emit_column_slots(
    setup: &mut Emit,
    lanes: LaneSlots,
    tile: &GridTile,
    b_tile: StagedTile,
    word_offset: usize,
) -> Vec<StagedSlot> {
    let LaneSlots { l, launch, b_slab } = lanes;
    let GridTile {
        blocks,
        block,
        out_per_block,
        col_base,
        ..
    } = *tile;
    let shape = launch.shape;
    let (_, edge_n) = shape.micro.output_tile(shape.owners.0, shape.owners.1);
    let (depth, lane_count) = (shape.depth, shape.lane_count());
    let max_block = bin(setup, Ty::Usize, BinOp::Sub, copy(blocks), cu(1));
    let real_block = bin(setup, Ty::Usize, BinOp::Min, copy(block), copy(max_block));
    emit_slab(setup, tile, real_block, b_slab);
    let ColumnBlock { cols, deep } = launch.columns;
    let max_col = bin(setup, Ty::Usize, BinOp::Sub, copy(out_per_block), cu(cols));
    let groups = edge_n / cols;
    let packed_lds = launch.packed_lds();
    (0..groups * (depth / deep) / lane_count)
        .map(|q| {
            let setup = &mut *setup;
            let r = bin(setup, Ty::Usize, BinOp::Add, copy(l), cu(q * lane_count));
            let group = bin(setup, Ty::Usize, BinOp::Rem, copy(r), cu(groups));
            let col = bin(setup, Ty::Usize, BinOp::Mul, copy(group), cu(cols));
            let k_group = bin(setup, Ty::Usize, BinOp::Div, copy(r), cu(groups));
            let k_offset = bin(setup, Ty::Usize, BinOp::Mul, copy(k_group), cu(deep));
            let lds_idx = if packed_lds {
                debug_assert_eq!(b_tile.major, StagedMajor::X);
                debug_assert_eq!(b_tile.stride % 2, 0);
                debug_assert_eq!(deep % 2, 0);
                let k_word = bin(setup, Ty::Usize, BinOp::Mul, copy(k_group), cu(deep / 2));
                let within = staged_word(setup, b_tile.major, b_tile.stride / 2, k_word, col);
                if word_offset == 0 {
                    within
                } else {
                    bin(setup, Ty::Usize, BinOp::Add, copy(within), cu(word_offset))
                }
            } else {
                staged_word(setup, b_tile.major, b_tile.stride, k_offset, col)
            };
            let col = bin(setup, Ty::Usize, BinOp::Add, copy(col_base), copy(col));
            let source = bin(setup, Ty::Usize, BinOp::Min, copy(col), copy(max_col));
            StagedSlot {
                k_offset,
                lds_idx,
                source,
            }
        })
        .collect()
}

/// `b_slab = index * K * out_per_block`: the first element of block or expert `index`'s `[K, out_per_block]` slab.
fn emit_slab(setup: &mut Emit, tile: &GridTile, index: Local, b_slab: Local) {
    let slab = bin(setup, Ty::Usize, BinOp::Mul, copy(index), copy(tile.k));
    let slab = bin(
        setup,
        Ty::Usize,
        BinOp::Mul,
        copy(slab),
        copy(tile.out_per_block),
    );
    setup.assign(Place::local(b_slab), Rvalue::Use(copy(slab)));
}

/// What staging a round reads, the same for every round.
pub(super) struct Rounds {
    pub(super) launch: TiledLaunch,
    pub(super) tile: GridTile,
    pub(super) read: ProductRead,
    pub(super) activation: Local,
    pub(super) a_runs: Vec<StagedSlot>,
    pub(super) b_slots: Vec<StagedSlot>,
    pub(super) a_async: Option<(u8, AsyncCopyCache)>,
    pub(super) b_async: Option<(u8, AsyncCopyCache)>,
    pub(super) a_async_slots: Vec<AsyncSlot>,
    pub(super) b_async_slots: Vec<AsyncSlot>,
    pub(super) b_slab: Local,
    /// What a grouped tile emitted for its expert, handed to every weight run.
    pub(super) step_state: Vec<Local>,
}

impl Rounds {
    /// A run's start at `K` offset `k_offset` of the round starting at `kt_base`, unclamped and clamped. With a `K`
    /// tail it is clamped to the last whole run (a run past the end of `K` re-reads it), and the weight tile is
    /// zeroed there ([`Self::k_mask`]), so the activation tile needs no mask of its own; with whole rounds no run
    /// reaches past `K`.
    fn run_start(&self, load: &mut Emit, kt_base: Local, k_offset: Local) -> (Local, Local) {
        let start = bin(load, Ty::Usize, BinOp::Add, copy(kt_base), copy(k_offset));
        let clamped = match self.tile.last_run {
            Some(last_run) => bin(load, Ty::Usize, BinOp::Min, copy(start), copy(last_run)),
            None => start,
        };
        (start, clamped)
    }

    /// With a `K` tail, 1.0 while `k_at` is inside `K`, else 0.0: the mask of a weight value at `K` offset
    /// `k_at`. None with whole rounds.
    fn k_mask(&self, load: &mut Emit, k_at: Local) -> Option<Local> {
        self.tile.last_run.is_some().then(|| {
            let in_range = bin(load, Ty::Bool, BinOp::Lt, copy(k_at), copy(self.tile.k));
            load.let_(
                Ty::F32,
                Rvalue::Cast {
                    to: Ty::F32,
                    operand: copy(in_range),
                },
            )
        })
    }

    /// Mask and convert one decoded f32 weight value into the micro-tile's staged element type.
    fn stage_weight_scalar(&self, load: &mut Emit, value: Local, mask: Option<Local>) -> Local {
        let micro = self.launch.shape.micro;
        match micro {
            MicroTile::Scalar { .. } => {
                let part = self.read.stage_weight(load, micro, value);
                match mask {
                    Some(mask) => bin(load, Ty::F32, BinOp::Mul, copy(part), copy(mask)),
                    None => part,
                }
            }
            MicroTile::Fragment(_) => {
                let masked = match mask {
                    Some(mask) => bin(load, Ty::F32, BinOp::Mul, copy(value), copy(mask)),
                    None => value,
                };
                self.read.stage_weight(load, micro, masked)
            }
        }
    }

    /// The staged value of one weight value, masked and narrowed to the micro-tile's staged type, written at
    /// `slot` of the weight array.
    fn stage_weight_value(
        &self,
        load: &mut Emit,
        value: Local,
        mask: Option<Local>,
        slot: Local,
        writes: &mut Vec<StagedWrite>,
    ) {
        let value = self.stage_weight_scalar(load, value, mask);
        writes.push((WEIGHT_ARRAY, slot, value));
    }
}

/// A round's dot: the unrolled micro-tile steps over the two staged tiles into the lane's accumulator.
pub(super) struct Dot<'a> {
    pub(super) shape: LaunchShape,
    pub(super) packed_lds: bool,
    pub(super) geometry: &'a Geometry,
    pub(super) acc: &'a mut Acc,
}

impl Dot<'_> {
    pub(super) fn emit(&mut self, dot: &mut Emit) {
        let micro = self.shape.micro;
        let [a_tile, b_tile] = self.shape.tiles();
        let (staged_a, staged_b) = if self.shape.alias_scratch {
            (
                Staged::x_major_packed_u32(SHARED_POOL_ARRAY, 0, a_tile.stride),
                Staged::x_major_packed_u32(SHARED_POOL_ARRAY, a_tile.len / 2, b_tile.stride),
            )
        } else if self.packed_lds {
            (
                Staged::x_major_packed_u32(ACTIVATION_ARRAY, 0, a_tile.stride),
                Staged::x_major_packed_u32(WEIGHT_ARRAY, 0, b_tile.stride),
            )
        } else {
            (
                Staged {
                    array: ACTIVATION_ARRAY,
                    offset: 0,
                    dynamic_offset: None,
                    stride: a_tile.stride,
                    major: a_tile.major,
                    packed_u32: false,
                },
                Staged {
                    array: WEIGHT_ARRAY,
                    offset: 0,
                    dynamic_offset: None,
                    stride: b_tile.stride,
                    major: b_tile.major,
                    packed_u32: false,
                },
            )
        };
        for k in (0..self.shape.depth).step_by(micro.kappa()) {
            micro.step(dot, self.geometry, self.acc, staged_a, staged_b, k);
        }
    }

    /// Emit one round's dot reading from `stage_word_offset` of the 2-stage `SHARED_POOL_ARRAY` ring.
    pub(super) fn emit_at(&mut self, dot: &mut Emit, stage_word_offset: Local) {
        let micro = self.shape.micro;
        let [a_tile, b_tile] = self.shape.tiles();
        let staged_a = Staged::x_major_packed_u32(SHARED_POOL_ARRAY, 0, a_tile.stride)
            .with_dynamic_offset(stage_word_offset);
        let staged_b = Staged::x_major_packed_u32(SHARED_POOL_ARRAY, a_tile.len / 2, b_tile.stride)
            .with_dynamic_offset(stage_word_offset);
        for k in (0..self.shape.depth).step_by(micro.kappa()) {
            micro.step(dot, self.geometry, self.acc, staged_a, staged_b, k);
        }
    }
}

/// The software-pipelined `K` loop, blocks [`PROLOGUE`] to [`MULTIPLY`]; `kt` is the round being multiplied.
///
/// On `Declared(NvptxM16N8K16)` (where `Statement::SchedulingBoundary` is a no-op and LLVM `opt -O2` sinks
/// global loads out of the unguarded `FIRST_MULTIPLY`/`MULTIPLY` blocks into `USE` past `mma.sync`), delegates
/// to [`emit_guarded_single_pipeline`] so global loads stay ahead of the multiplies. On all other targets
/// (`Rdna3`, `Opaque`, `Scalar`), uses the branch-free 6-block pipeline (`PROLOGUE..MULTIPLY`) backed by
/// `Statement::SchedulingBoundary`.
fn emit_pipeline(
    al: &mut Alloc,
    rounds: &Rounds,
    weight: &mut TiledWeight<'_>,
    dot: &mut Dot<'_>,
    kt: Local,
    loop_done: u32,
) -> Vec<BasicBlock> {
    if matches!(
        rounds.launch.shape.micro,
        MicroTile::Fragment(tile)
            if tile.layout == poot_target::FragmentLayout::Declared(poot_target::LaneMap::NvptxM16N8K16)
    ) {
        return emit_guarded_single_pipeline(al, rounds, weight, dot, kt, loop_done);
    }
    let kt_end = rounds.tile.split.map_or(rounds.tile.kt_count, |s| s.k_end);
    // The round whose loads are in flight: `kt + 1`, set where they are issued.
    let ahead = al.add(Ty::Usize, true);
    let mut staged_e = Emit::new(al);
    let writes = stage_round(rounds, weight, &mut staged_e, ahead);
    let (issue, consume) = split_reads(staged_e.take());
    let issue: Vec<Statement> = std::iter::once(Statement::Assign(
        Place::local(ahead),
        Rvalue::BinaryOp(BinOp::Add, copy(kt), cu(1)),
    ))
    .chain(issue)
    .collect();
    // A scheduling boundary that keeps the issued loads ahead, round `kt`'s multiplies, and the way out while no
    // round `ahead` exists.
    let mut multiply = |al: &mut Alloc| {
        let mut e = Emit::new(al);
        e.push(Statement::SchedulingBoundary);
        dot.emit(&mut e);
        let more = bin(&mut e, Ty::Bool, BinOp::Lt, copy(ahead), copy(kt_end));
        BasicBlock {
            statements: e.take(),
            terminator: guard(more, loop_done, USE),
        }
    };
    let mut prologue_e = Emit::new(al);
    let first = stage_round(rounds, weight, &mut prologue_e, kt);
    write_staged(&mut prologue_e, &first);
    let prologue = BasicBlock {
        statements: prologue_e.take(),
        terminator: barrier(FIRST_MULTIPLY),
    };
    let mut first_multiply = multiply(al);
    first_multiply
        .statements
        .splice(0..0, issue.iter().cloned());
    let use_block = BasicBlock {
        statements: consume,
        terminator: barrier(WRITE),
    };
    let mut write_e = Emit::new(al);
    write_staged(&mut write_e, &writes);
    write_e.assign(Place::local(kt), Rvalue::Use(copy(ahead)));
    let write_block = BasicBlock {
        statements: write_e.take(),
        terminator: barrier(ISSUE),
    };
    let issue_block = BasicBlock {
        statements: issue,
        terminator: goto(MULTIPLY),
    };
    let multiply_block = multiply(al);
    vec![
        prologue,
        first_multiply,
        use_block,
        write_block,
        issue_block,
        multiply_block,
    ]
}

/// Guarded-issue 6-block `StagePipeline::Single` loop for NVPTX `Declared(NvptxM16N8K16)`: `SINGLE_PREFETCH_CHECK`
/// guards `ahead = kt + 1 < kt_end` so `SINGLE_ISSUE` issues the next round's loads ahead of `SINGLE_DOT` and
/// `SINGLE_WAR` (`bar.sync`) separates `SINGLE_ISSUE` from `SINGLE_WRITE` (`consume` + `write_staged`),
/// preventing LLVM `opt -O2` from sinking global loads past `mma.sync`.
fn emit_guarded_single_pipeline(
    al: &mut Alloc,
    rounds: &Rounds,
    weight: &mut TiledWeight<'_>,
    dot: &mut Dot<'_>,
    kt: Local,
    loop_done: u32,
) -> Vec<BasicBlock> {
    let kt_end = rounds.tile.split.map_or(rounds.tile.kt_count, |s| s.k_end);
    let ahead = al.add(Ty::Usize, true);
    let has_next = al.add(Ty::Bool, true);
    let mut staged_e = Emit::new(al);
    let writes = stage_round(rounds, weight, &mut staged_e, ahead);
    let (issue, consume) = split_reads_for_pipeline(staged_e.take());
    let init_crossing = zero_init_crossing_locals(al, &issue, &consume, &writes);

    let mut prologue_e = Emit::new(al);
    for stmt in init_crossing {
        prologue_e.push(stmt);
    }
    let first = stage_round(rounds, weight, &mut prologue_e, kt);
    write_staged(&mut prologue_e, &first);
    let prologue = BasicBlock {
        statements: prologue_e.take(),
        terminator: barrier(SINGLE_PREFETCH_CHECK),
    };

    let prefetch_check = {
        let mut e = Emit::new(al);
        let next = bin(&mut e, Ty::Usize, BinOp::Add, copy(kt), cu(1));
        e.assign(Place::local(ahead), Rvalue::Use(copy(next)));
        let more = bin(&mut e, Ty::Bool, BinOp::Lt, copy(ahead), copy(kt_end));
        e.assign(Place::local(has_next), Rvalue::Use(copy(more)));
        BasicBlock {
            statements: e.take(),
            terminator: guard(has_next, SINGLE_DOT, SINGLE_ISSUE),
        }
    };

    let issue_block = BasicBlock {
        statements: issue,
        terminator: goto(SINGLE_DOT),
    };

    let dot_block = {
        let mut e = Emit::new(al);
        e.push(Statement::SchedulingBoundary);
        dot.emit(&mut e);
        BasicBlock {
            statements: e.take(),
            terminator: guard(has_next, loop_done, SINGLE_WAR),
        }
    };

    let war_block = BasicBlock {
        statements: vec![],
        terminator: barrier(SINGLE_WRITE),
    };

    let write_block = {
        let mut e = Emit::new(al);
        for stmt in consume {
            e.push(stmt);
        }
        write_staged(&mut e, &writes);
        e.assign(Place::local(kt), Rvalue::Use(copy(ahead)));
        BasicBlock {
            statements: e.take(),
            terminator: barrier(SINGLE_PREFETCH_CHECK),
        }
    };

    vec![
        prologue,
        prefetch_check,
        issue_block,
        dot_block,
        war_block,
        write_block,
    ]
}

/// What the store chain writes, and what decides whether each element is stored and what it holds.
struct OutputStores<'a> {
    out: Local,
    tile: GridTile,
    grouped_tile: Option<GroupedTile>,
    /// What a grouped tile's outputs add: NaN for an expert outside `0..E`.
    poison: Option<Local>,
    epilogue: Option<BoundEpilogue<'a>>,
    read: ProductRead,
}

/// The store chain: one guarded store per accumulator element, through the row's poison under a walk and the
/// epilogue if any. A row or column past the block, or a block past the last (a folded grid's padding
/// workgroups), stores nothing.
fn emit_stores(
    al: &mut Alloc,
    stores_start: u32,
    elements: Elements,
    stores: OutputStores<'_>,
) -> Vec<BasicBlock> {
    let OutputStores {
        out,
        tile,
        grouped_tile,
        poison,
        epilogue,
        read,
    } = stores;
    let GridTile {
        row_base,
        col_base,
        block_row0,
        m_per_block,
        out_per_block,
        rows,
        split,
        ..
    } = tile;
    elements.store(
        al,
        stores_start,
        out,
        out_per_block,
        |cond, at| {
            let row_in_block = bin(cond, Ty::Usize, BinOp::Add, copy(row_base), copy(at.row));
            let col = bin(cond, Ty::Usize, BinOp::Add, copy(col_base), copy(at.col));
            let row = bin(
                cond,
                Ty::Usize,
                BinOp::Add,
                copy(block_row0),
                copy(row_in_block),
            );
            // A grouped position stores the row it holds; a sentinel's row is `rows`, out of range. A padding
            // workgroup past the grid's one block stores nothing.
            let (row, in_grid) = match grouped_tile {
                Some(tile) => {
                    let position = bin(
                        cond,
                        Ty::Usize,
                        BinOp::Min,
                        copy(row),
                        copy(tile.last_position),
                    );
                    (
                        emit_grouped_row(cond, tile.groups, position),
                        Some(tile.in_grid),
                    )
                }
                None => (row, None),
            };
            let row_ok = bin(
                cond,
                Ty::Bool,
                BinOp::Lt,
                copy(row_in_block),
                copy(m_per_block),
            );
            let col_ok = bin(cond, Ty::Bool, BinOp::Lt, copy(col), copy(out_per_block));
            let in_range = bin(cond, Ty::Bool, BinOp::Lt, copy(row), copy(rows));
            let tile_ok = bin(cond, Ty::Bool, BinOp::BitAnd, copy(row_ok), copy(col_ok));
            let ok = bin(cond, Ty::Bool, BinOp::BitAnd, copy(tile_ok), copy(in_range));
            let ok = match in_grid {
                Some(in_grid) => bin(cond, Ty::Bool, BinOp::BitAnd, copy(ok), copy(in_grid)),
                None => ok,
            };
            let (out_row, ok) = match split {
                Some(s) => {
                    let slice_row0 =
                        bin(cond, Ty::Usize, BinOp::Mul, copy(s.safe_split), copy(rows));
                    let out_row = bin(cond, Ty::Usize, BinOp::Add, copy(slice_row0), copy(row));
                    let split_ok = bin(
                        cond,
                        Ty::Bool,
                        BinOp::Lt,
                        copy(s.split_idx),
                        copy(s.split_k),
                    );
                    let ok = bin(cond, Ty::Bool, BinOp::BitAnd, copy(ok), copy(split_ok));
                    (out_row, ok)
                }
                None => (row, ok),
            };
            StoreAt {
                ok,
                row: out_row,
                col,
            }
        },
        |store, _row, out_idx, sum| {
            let sum = match poison {
                Some(poison) => bin(store, Ty::F32, BinOp::Add, copy(sum), copy(poison)),
                None => sum,
            };
            match epilogue {
                Some(epilogue) => {
                    let value = epilogue.emit(store, read.conversions, out_idx, sum);
                    store_value(store, epilogue.epilogue.store(), value)
                }
                None => sum,
            }
        },
    )
}

/// `statements` (one straight-line run) split into the part that issues its memory reads and the part that uses
/// what they read, each in its original order: the first holds every statement that reads no loaded value (the
/// address arithmetic and the reads themselves), the second everything that does (decode, rounding,
/// narrowing). Running the first part, other statements, then the second computes what `statements` computes: a
/// statement moves ahead of the second part only if it is a plain assignment of a local with no side effect,
/// reads no local the second part defines, and defines no local an earlier statement of the second part reads or
/// defines.
pub(crate) fn split_reads(statements: Vec<Statement>) -> (Vec<Statement>, Vec<Statement>) {
    use std::collections::HashSet;
    let (mut issue, mut consume) = (Vec::new(), Vec::new());
    // Locals holding a loaded value or one computed from it; locals the second part reads or defines.
    let mut loaded: HashSet<Local> = HashSet::new();
    let mut kept: HashSet<Local> = HashSet::new();
    for statement in statements {
        let mut reads_loaded = false;
        statement.for_each_read(|l| reads_loaded |= loaded.contains(&l));
        let mut redefines_kept = false;
        statement.for_each_def(|l| redefines_kept |= kept.contains(&l));
        let read = match &statement {
            Statement::Assign(place, rvalue) if place.projection.is_empty() => reads_memory(rvalue),
            _ => None,
        };
        match read {
            Some(loads) if !reads_loaded && !redefines_kept => {
                if loads {
                    statement.for_each_def(|l| {
                        loaded.insert(l);
                    });
                }
                issue.push(statement);
            }
            _ => {
                statement.for_each_def(|l| {
                    loaded.insert(l);
                    kept.insert(l);
                });
                statement.for_each_read(|l| {
                    kept.insert(l);
                });
                consume.push(statement);
            }
        }
    }
    (issue, consume)
}

/// Like [`split_reads`], but only moves global memory loads and their transitive backward address-calculation
/// slice into `issue`. Pure post-load work such as LDS write-slot offsets (`lds_idx + p`) and `VectorExtract`
/// stay in `consume` so LDS slots do not cross the guarded issue diamond via PHI nodes (keeping shared-memory
/// stores vectorized) and `Ty::Vec` loads stay packed in vector registers across `dot` (e.g. `<4 x half>`
/// legalizes to two 32-bit `half2` registers on NVPTX instead of four 16-bit registers).
pub(super) fn split_reads_for_pipeline(
    statements: Vec<Statement>,
) -> (Vec<Statement>, Vec<Statement>) {
    use std::collections::{HashMap, HashSet};
    let n = statements.len();
    let mut can_issue = vec![false; n];
    let mut is_load_root = vec![false; n];
    let mut def_at: HashMap<Local, usize> = HashMap::new();
    let mut loaded: HashSet<Local> = HashSet::new();
    let mut kept: HashSet<Local> = HashSet::new();
    for (i, statement) in statements.iter().enumerate() {
        let mut redefines_kept = false;
        statement.for_each_def(|l| redefines_kept |= kept.contains(&l));
        let mut reads_loaded = false;
        statement.for_each_read(|l| reads_loaded |= loaded.contains(&l));
        let read = match statement {
            Statement::Assign(place, rvalue) if place.projection.is_empty() => reads_memory(rvalue),
            _ => None,
        };
        match read {
            Some(loads) if !reads_loaded && !redefines_kept => {
                if loads {
                    statement.for_each_def(|l| {
                        loaded.insert(l);
                    });
                    is_load_root[i] = true;
                }
                statement.for_each_def(|l| {
                    def_at.insert(l, i);
                });
                can_issue[i] = true;
            }
            _ => {
                statement.for_each_def(|l| {
                    loaded.insert(l);
                    kept.insert(l);
                });
                statement.for_each_read(|l| {
                    kept.insert(l);
                });
            }
        }
    }

    // Keep in `issue` only load roots and the transitive backward slice of locals they read.
    let mut needed = is_load_root;
    let mut issued_defs: HashSet<Local> = HashSet::new();
    for i in (0..n).rev() {
        if !needed[i] {
            continue;
        }
        statements[i].for_each_read(|l| {
            if let Some(&j) = def_at.get(&l)
                && j < i
                && can_issue[j]
            {
                needed[j] = true;
            }
        });
        statements[i].for_each_def(|l| {
            issued_defs.insert(l);
        });
    }
    // Preserve order if a non-needed eligible statement reads a local redefined later by an issued statement
    // (defensive for any non-SSA input).
    for i in (0..n).rev() {
        if needed[i] || !can_issue[i] {
            continue;
        }
        let mut reads_redefined = false;
        statements[i].for_each_read(|l| reads_redefined |= issued_defs.contains(&l));
        if reads_redefined {
            needed[i] = true;
            statements[i].for_each_def(|l| {
                issued_defs.insert(l);
            });
        }
    }

    let (mut issue, mut consume) = (Vec::new(), Vec::new());
    for (i, statement) in statements.into_iter().enumerate() {
        if needed[i] {
            issue.push(statement);
        } else {
            consume.push(statement);
        }
    }
    (issue, consume)
}

/// Mark every local defined in `issue` and read in `consume` or `writes` as mutable, and return deterministic
/// zero-initialization statements for a dominating prologue block so the guarded issue diamond stays valid
/// under both SSA `mem2reg` and `poot_kernel_ir::interp`.
pub(super) fn zero_init_crossing_locals(
    al: &mut Alloc,
    issue: &[Statement],
    consume: &[Statement],
    writes: &[StagedWrite],
) -> Vec<Statement> {
    use std::collections::HashSet;
    let mut defined: HashSet<Local> = HashSet::new();
    for stmt in issue {
        stmt.for_each_def(|l| {
            defined.insert(l);
        });
    }
    let mut crossing_set: HashSet<Local> = HashSet::new();
    let mut crossing: Vec<Local> = Vec::new();
    let mut record = |l: Local| {
        if defined.contains(&l) && crossing_set.insert(l) {
            crossing.push(l);
        }
    };
    for stmt in consume {
        stmt.for_each_read(&mut record);
    }
    for &(_, slot, val) in writes {
        record(slot);
        record(val);
    }
    let mut inits = Vec::with_capacity(crossing.len());
    for l in crossing {
        let ty = {
            let decl = &mut al.locals[l.index as usize];
            decl.mutable = true;
            decl.ty.clone()
        };
        let rvalue = match ty {
            Ty::Bool => Rvalue::Use(Operand::Const(Constant::Bool(false))),
            Ty::Usize => Rvalue::Use(Operand::Const(Constant::Usize(0))),
            Ty::I32 => Rvalue::Use(Operand::Const(Constant::I32(0))),
            Ty::U32 => Rvalue::Use(Operand::Const(Constant::U32(0))),
            Ty::F32 => Rvalue::Use(Operand::Const(Constant::F32(0.0))),
            Ty::F64 => Rvalue::Use(Operand::Const(Constant::F64(0.0))),
            Ty::F16 => Rvalue::Narrow {
                to: Ty::F16,
                operand: Operand::Const(Constant::F32(0.0)),
            },
            Ty::BF16 => Rvalue::Narrow {
                to: Ty::BF16,
                operand: Operand::Const(Constant::F32(0.0)),
            },
            Ty::Vec { elem, .. } => {
                let zero_op = match *elem {
                    Ty::Bool => Operand::Const(Constant::Bool(false)),
                    Ty::Usize => Operand::Const(Constant::Usize(0)),
                    Ty::I32 => Operand::Const(Constant::I32(0)),
                    Ty::U32 => Operand::Const(Constant::U32(0)),
                    Ty::F32 => Operand::Const(Constant::F32(0.0)),
                    Ty::F64 => Operand::Const(Constant::F64(0.0)),
                    Ty::F16 => {
                        let tmp = al.add(Ty::F16, false);
                        inits.push(Statement::Assign(
                            Place::local(tmp),
                            Rvalue::Narrow {
                                to: Ty::F16,
                                operand: Operand::Const(Constant::F32(0.0)),
                            },
                        ));
                        copy(tmp)
                    }
                    Ty::BF16 => {
                        let tmp = al.add(Ty::BF16, false);
                        inits.push(Statement::Assign(
                            Place::local(tmp),
                            Rvalue::Narrow {
                                to: Ty::BF16,
                                operand: Operand::Const(Constant::F32(0.0)),
                            },
                        ));
                        copy(tmp)
                    }
                    other => unreachable!(
                        "pipeline crossing vector element must be scalar, got {other:?}"
                    ),
                };
                Rvalue::VectorSplat(zero_op)
            }
            other => {
                unreachable!("pipeline crossing local must be scalar or vector, got {other:?}")
            }
        };
        inits.push(Statement::Assign(Place::local(l), rvalue));
    }
    inits
}

/// The 32-bit registers the reads of `statements` hold until the rest of them runs (POOT-1505): split as a pipelined
/// round's staging is ([`split_reads`]), every local the issued part defines and the rest reads stays live across the
/// round's multiply. Each counts by its width ([`register_words`]); `locals` declares them.
pub(crate) fn held_registers(statements: Vec<Statement>, locals: &[LocalDecl]) -> u32 {
    use std::collections::HashSet;
    let (issue, consume) = split_reads(statements);
    // Only a read's value is held: the address arithmetic the issued part also computes is rebuilt from the round's
    // few base registers wherever the compiler needs the register, which a loaded value cannot be.
    let mut defined: HashSet<Local> = HashSet::new();
    for statement in &issue {
        if let Statement::Assign(place, rvalue) = statement
            && reads_memory(rvalue) == Some(true)
        {
            defined.insert(place.local);
        }
    }
    let mut held: HashSet<Local> = HashSet::new();
    for statement in &consume {
        statement.for_each_read(|l| {
            if defined.contains(&l) {
                held.insert(l);
            }
        });
    }
    held.into_iter()
        .map(|l| register_words(&locals[l.index as usize].ty))
        .sum()
}

/// The 32-bit registers the distinct `locals` of `declared` occupy.
pub(crate) fn register_words_of(locals: &[Local], declared: &[LocalDecl]) -> u32 {
    let distinct: std::collections::HashSet<Local> = locals.iter().copied().collect();
    distinct
        .into_iter()
        .map(|l| register_words(&declared[l.index as usize].ty))
        .sum()
}

/// The 32-bit registers a value of `ty` occupies: one for a scalar of at most 32 bits (a 16-bit value takes a whole
/// register), two for a 64-bit one, a vector's lanes packed, nothing for a type no register holds.
fn register_words(ty: &Ty) -> u32 {
    match ty {
        Ty::Bool | Ty::Usize | Ty::I32 | Ty::U32 | Ty::F32 | Ty::F16 | Ty::BF16 => 1,
        Ty::F64 => 2,
        Ty::Vec { elem, lanes } => match elem.as_ref() {
            Ty::F16 | Ty::BF16 => lanes.div_ceil(2),
            elem => lanes * register_words(elem),
        },
        _ => 0,
    }
}

/// Whether `rvalue` reads memory (a buffer or private array element, a vector of them, a constant table word or
/// a workgroup-local element): `Some(true)`, `Some(false)` for one that reads only its operands, `None` for one
/// with a side effect (an atomic), which never moves.
fn reads_memory(rvalue: &Rvalue) -> Option<bool> {
    match rvalue {
        Rvalue::Use(Operand::Copy(place) | Operand::Move(place)) => {
            Some(!place.projection.is_empty())
        }
        Rvalue::VectorLoad { .. }
        | Rvalue::ConstantTableRead { .. }
        | Rvalue::WorkgroupLocalRead { .. } => Some(true),
        Rvalue::WorkgroupLocalAtomic { .. }
        | Rvalue::GlobalAtomic { .. }
        | Rvalue::WorkgroupLocalCompareExchange { .. }
        | Rvalue::GlobalCompareExchange { .. } => None,
        _ => Some(false),
    }
}

/// The word of element `(k, x)` of a staged tile of `stride`: `k` and `x` are run-time locals ([`StagedMajor`]).
pub(super) fn staged_word(
    e: &mut Emit,
    major: StagedMajor,
    stride: usize,
    k: Local,
    x: Local,
) -> Local {
    let (outer, inner) = match major {
        StagedMajor::K => (k, x),
        StagedMajor::X => (x, k),
    };
    let row = bin(e, Ty::Usize, BinOp::Mul, copy(outer), cu(stride));
    bin(e, Ty::Usize, BinOp::Add, copy(row), copy(inner))
}

#[cfg(test)]
mod tests {
    use super::super::Schedule;
    use super::*;
    use poot_graph_ir::{FragmentDtype, OperandPrecision};
    use poot_kernel_ir::{AtomicOp, Constant, ProjectionElem};

    fn l(index: u32) -> Local {
        Local { index }
    }

    fn set(local: u32, rvalue: Rvalue) -> Statement {
        Statement::Assign(Place::local(l(local)), rvalue)
    }

    fn read(buffer: u32, index: u32) -> Rvalue {
        Rvalue::Use(Operand::Copy(Place {
            local: l(buffer),
            projection: vec![ProjectionElem::Deref, ProjectionElem::Index(l(index))],
        }))
    }

    fn add(a: u32, b: Operand) -> Rvalue {
        Rvalue::BinaryOp(BinOp::Add, copy(l(a)), b)
    }

    /// The split moves the address arithmetic and the reads ahead and keeps every use of a read value, in order:
    /// a value computed from a read stays, and so does a statement that would move ahead of a kept statement whose
    /// operand it overwrites (`_12`), and an atomic, which never moves. Mutation: drop the `redefines_kept` test
    /// in `split_reads`; the overwrite of `_12` moves ahead of the statement that reads it and this row goes red.
    #[test]
    fn a_split_moves_the_reads_ahead_and_keeps_their_uses() {
        // `_1` a buffer; `_10`.. locals.
        let one = Operand::Const(Constant::Usize(1));
        let statements = vec![
            set(10, Rvalue::Use(one.clone())), // address
            set(11, read(1, 10)),              // read
            set(12, add(11, one.clone())),     // use of the read
            set(13, add(10, one.clone())),     // address
            set(14, read(1, 13)),              // read
            set(15, add(12, copy(l(14)))),     // use
            set(12, Rvalue::Use(one.clone())), // overwrites an operand a kept statement read
            set(
                16,
                Rvalue::GlobalAtomic {
                    place: Place::local(l(1)),
                    value: one.clone(),
                    op: AtomicOp::Add,
                },
            ),
        ];
        let (issue, consume) = split_reads(statements.clone());
        let at = |indexes: &[usize]| {
            indexes
                .iter()
                .map(|&i| statements[i].clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(issue, at(&[0, 1, 3, 4]));
        assert_eq!(consume, at(&[2, 5, 6, 7]));
    }

    /// POOT-1505: the registers a round's reads hold are the read values its decode uses, by width: two reads of an
    /// f32 and a four-lane f32 vector that the decode reads hold six, an issued read nobody reads after the split
    /// and the address arithmetic the decode also reads (rebuilt where it is needed) hold none. Mutation: count every
    /// local the issued part defines (drop the `reads_memory` test in `held_registers`); the address `_10` is counted
    /// and the row reads 7.
    #[test]
    fn a_round_holds_the_reads_its_decode_uses() {
        let one = Operand::Const(Constant::Usize(1));
        let mut locals = vec![
            LocalDecl {
                ty: Ty::Unit,
                mutable: false,
            };
            20
        ];
        for (index, ty) in [
            (10, Ty::Usize),
            (11, Ty::F32),
            (12, Ty::F32),
            (13, Ty::F32),
            (14, Ty::F32),
            (15, Ty::F32),
            (17, Ty::F32),
        ] {
            locals[index].ty = ty;
        }
        locals[16].ty = Ty::Vec {
            elem: Box::new(Ty::F32),
            lanes: 4,
        };
        let statements = vec![
            set(10, Rvalue::Use(one.clone())), // address, read by the decode
            set(11, read(1, 10)),              // read, decoded
            set(12, read(1, 10)),              // read, never used
            set(16, read(2, 10)),              // vector read, decoded
            set(13, read(1, 10)),              // read, decoded
            set(14, add(11, copy(l(13)))),     // decode
            set(15, add(10, copy(l(14)))),     // decode reads the address
            set(17, add(16, one.clone())),     // decode of the vector
        ];
        assert_eq!(held_registers(statements, &locals), 1 + 4 + 1);
    }

    /// POOT-1757 & POOT-1780 (SC-001 & SC-002): every `Opaque` `FragmentTiled` body aliases its 1-fragment-per-wave
    /// drain scratch (`owners * 256` u32 words = `8,192` B for `8` waves) over the dead operand tiles in one
    /// `Ty::U32` LDS pool (`20,480` B on `4x2x2x4r4d32`, `23,040` B on `2x4x1x2r4d64`, `15,360` B on `4x2x2x2r4d32`),
    /// separates the final `K`-loop operand reads (`FIRST_MULTIPLY` / `MULTIPLY`) from the first fragment store with
    /// an explicit `PRE_DRAIN` workgroup barrier, drains one 16x16 fragment per wave at a time with inter-fragment
    /// barriers, and stages `F32 -> F16` with a direct `Rvalue::Cast` under `RoundingConversions::NONE`.
    ///
    /// Mutations:
    /// 1. Revert `drain_scratch_words` to `tile.rows * tile.cols * 256` or gate `aliases_scratch` on
    ///    LDS capacity overflow: LDS byte assertions fail.
    /// 2. Drop the `PRE_DRAIN` barrier or inter-fragment WAR barrier: barrier soundness assertions fail.
    #[test]
    fn opaque_fragment_aliases_scratch_lds_and_inserts_pre_drain_barrier() {
        use crate::contraction::{RunLength, TileSize};
        use crate::microtile::FragmentTile;
        use poot_target::{FragmentLayout, LaneMap, RoundingConversions};

        let micro = MicroTile::Fragment(FragmentTile {
            dtype: FragmentDtype::F16,
            layout: FragmentLayout::Opaque,
            rows: 2,
            cols: 4,
        });
        assert!(
            aliases_scratch((4, 2), micro, 65_536),
            "128x128 Opaque F16 must alias drain scratch onto SHARED_POOL_ARRAY"
        );
        // Even smaller Opaque tiles alias onto SHARED_POOL_ARRAY so LDS matches Declared; Declared never aliases.
        assert!(
            aliases_scratch((2, 2), micro, 49_152),
            "64x128 Opaque F16 must also alias drain scratch onto SHARED_POOL_ARRAY"
        );
        assert!(
            !aliases_scratch(
                (4, 2),
                MicroTile::Fragment(FragmentTile {
                    dtype: FragmentDtype::F16,
                    layout: FragmentLayout::Declared(LaneMap::Rdna3),
                    rows: 2,
                    cols: 4,
                }),
                65_536,
            ),
            "Declared layouts need no drain scratch and must not alias"
        );
        let shape = LaunchShape {
            owners: (4, 2),
            micro,
            depth: 32,
            alias_scratch: aliases_scratch((4, 2), micro, 65_536),
            pipeline: crate::StagePipeline::Single,
        };
        assert_eq!(shape.micro.output_tile(4, 2), (128, 128));
        assert_eq!(
            lds_bytes(shape),
            20_480,
            "4x2x2x4r4d32 Opaque F16 FragmentTiled must alias to 20,480 B (was 65,536 B)"
        );
        let d64 = LaunchShape { depth: 64, ..shape };
        assert_eq!(
            lds_bytes(d64),
            36_864,
            "4x2x2x4r4d64 Opaque F16 FragmentTiled must alias to 36,864 B (was 65,536 B)"
        );
        let shape_2x4_1x2_d64 = LaunchShape {
            owners: (2, 4),
            micro: MicroTile::Fragment(FragmentTile {
                dtype: FragmentDtype::F16,
                layout: FragmentLayout::Opaque,
                rows: 1,
                cols: 2,
            }),
            depth: 64,
            alias_scratch: true,
            pipeline: crate::StagePipeline::Single,
        };
        assert_eq!(lds_bytes(shape_2x4_1x2_d64), 23_040);
        let shape_4x2_2x2_d32 = LaunchShape {
            owners: (4, 2),
            micro: MicroTile::Fragment(FragmentTile {
                dtype: FragmentDtype::F16,
                layout: FragmentLayout::Opaque,
                rows: 2,
                cols: 2,
            }),
            depth: 32,
            alias_scratch: true,
            pipeline: crate::StagePipeline::Single,
        };
        assert_eq!(lds_bytes(shape_4x2_2x2_d32), 15_360);

        let schedule = Schedule::FragmentTiled {
            waves_m: TileSize::new(4).unwrap(),
            waves_n: TileSize::new(2).unwrap(),
            tile: FragmentTile {
                dtype: FragmentDtype::F16,
                layout: FragmentLayout::Opaque,
                rows: 2,
                cols: 4,
            },
            run: RunLength::dividing(2560),
            depth: 32,
            pipeline: crate::StagePipeline::Single,
        };
        let launch = TiledLaunch::of(
            schedule,
            WeightLayout::Nk,
            OperandPrecision::Narrow(FragmentDtype::F16),
            TiledExtents {
                k: 2560,
                out_per_block: 4096,
                split_k: 1,
            },
            65_536,
        )
        .expect("128x128 d32 launch");
        let params = vec![
            crate::helpers::ld(Ty::Unit, false),
            crate::helpers::ld(crate::helpers::slice_f32(false), false),
            crate::helpers::ld(crate::helpers::slice_f32(false), false),
            crate::helpers::ld(crate::helpers::slice_dtype(Ty::U32, false), false),
            crate::helpers::ld(crate::helpers::slice_f32(true), true),
        ];
        let weight_param = Local { index: 2 };
        let mut weight_run = |e: &mut Emit,
                              _step: &[Local],
                              row: Local,
                              k0: Local,
                              count: usize,
                              k: Local,
                              _rows: Local| {
            let base = bin(e, Ty::Usize, BinOp::Mul, copy(row), copy(k));
            let start = bin(e, Ty::Usize, BinOp::Add, copy(base), copy(k0));
            (0..count)
                .map(|j| {
                    let idx = bin(e, Ty::Usize, BinOp::Add, copy(start), cu(j));
                    e.let_(Ty::F32, Rvalue::Use(Operand::Copy(elem(weight_param, idx))))
                })
                .collect()
        };
        let body = tiled_body(
            TiledBody {
                name: "opaque_128x128_probe",
                params,
                activation: Local { index: 1 },
                metadata: Local { index: 3 },
                out: Local { index: 4 },
                epilogue: None,
                grouped: None,
                read: ProductRead::decoded(
                    OperandPrecision::Narrow(FragmentDtype::F16),
                    RoundingConversions::NONE,
                ),
            },
            launch,
            TiledWeight::Rows(&mut weight_run),
        );
        body.verify().expect("body verifies");

        // Single aliased U32 pool of 5,120 words = 20,480 B (matching Declared LDS identically).
        assert_eq!(body.workgroup_locals.len(), 1);
        assert_eq!(body.workgroup_locals[0].elem_ty, Ty::U32);
        assert_eq!(body.workgroup_locals[0].len, 5_120);
        let measured = crate::BodyUse::measure(&body).expect("measurable LDS");
        assert_eq!(measured.lds_bytes, 20_480);

        let post_loop = PROLOGUE + SINGLE_PIPELINE_BLOCKS;
        let first_store = post_loop + 1;
        // Post-K-loop barrier soundness: both K-loop exits go to PRE_DRAIN, PRE_DRAIN is a workgroup barrier
        // targeting the first fragment store, and each of the 8 fragments does WmmaStoreLds -> Barrier ->
        // 8 scalar reads -> Barrier (or Goto after the final fragment).
        for exit_block in [FIRST_MULTIPLY, MULTIPLY] {
            let Terminator::SwitchInt { targets, .. } =
                &body.blocks[exit_block as usize].terminator
            else {
                panic!("block {exit_block} must branch on loop continuation");
            };
            assert!(
                targets.branches.iter().any(|(_, b)| b.index == post_loop),
                "K-loop exit block {exit_block} must target post_loop (PRE_DRAIN)"
            );
        }
        assert_eq!(
            body.blocks[post_loop as usize].terminator,
            Terminator::Barrier {
                target: BlockId { index: first_store },
            },
            "PRE_DRAIN must synchronize all waves before fragment 0 overwrites the aliased LDS pool"
        );
        let n_frags = 8u32;
        for f in 0..n_frags {
            let store_bb = first_store + 2 * f;
            let read_bb = store_bb + 1;
            let next_bb = read_bb + 1;
            let store_count = body.blocks[store_bb as usize]
                .statements
                .iter()
                .filter(|s| {
                    matches!(
                        s,
                        Statement::WmmaStoreLds {
                            array: SHARED_POOL_ARRAY,
                            stride: 16,
                            ..
                        }
                    )
                })
                .count();
            assert_eq!(
                store_count, 1,
                "fragment {f} store block must emit exactly one WmmaStoreLds into SHARED_POOL_ARRAY"
            );
            assert_eq!(
                body.blocks[store_bb as usize].terminator,
                Terminator::Barrier {
                    target: BlockId { index: read_bb },
                },
                "fragment {f} store block must synchronize before scalar element reads"
            );
            let read_count = body.blocks[read_bb as usize]
                .statements
                .iter()
                .filter(|s| {
                    matches!(
                        s,
                        Statement::Assign(
                            _,
                            Rvalue::WorkgroupLocalRead {
                                array: SHARED_POOL_ARRAY,
                                ..
                            }
                        )
                    )
                })
                .count();
            assert_eq!(
                read_count, 8,
                "fragment {f} read block must read this lane's 8 elements from SHARED_POOL_ARRAY"
            );
            let want_term = if f + 1 < n_frags {
                Terminator::Barrier {
                    target: BlockId { index: next_bb },
                }
            } else {
                Terminator::Goto {
                    target: BlockId { index: next_bb },
                }
            };
            assert_eq!(
                body.blocks[read_bb as usize].terminator, want_term,
                "fragment {f} read block terminator must prevent WAR hazard before next store"
            );
        }

        // Direct F16 staging cast (no 47-op software round_f16_magnitude bit-manipulation in PROLOGUE/USE).
        for block_idx in [PROLOGUE, USE] {
            let stmts = &body.blocks[block_idx as usize].statements;
            let direct_casts = stmts
                .iter()
                .filter(|s| matches!(s, Statement::Assign(_, Rvalue::Cast { to: Ty::F16, .. })))
                .count();
            let software_round_selects = stmts
                .iter()
                .filter(|s| matches!(s, Statement::Assign(_, Rvalue::Select { .. })))
                .count();
            let packs = stmts
                .iter()
                .filter(|s| matches!(s, Statement::Assign(_, Rvalue::PackHalves { .. })))
                .count();
            assert!(
                direct_casts > 0,
                "block {block_idx} must emit direct F32 -> F16 casts"
            );
            assert_eq!(
                software_round_selects, 0,
                "block {block_idx} must not emit software round_f16_magnitude selects"
            );
            assert_eq!(
                packs * 2,
                direct_casts,
                "every pair of direct F16 casts packs into one U32 LDS word"
            );
        }
    }

    /// POOT-1762 (W4-7 Split-K): `dense_tiled_contraction` with `split_k >= 2` writes FP32 partial sums into
    /// `[split_k, blocks * m, n]` across aligned and unaligned `(K, M, N)`, `blocks > 1`, folded 2-D grids,
    /// `RegisterTiled` and `FragmentTiled`, and reducing the partials with `RowSpec::Fused` (`multi_row` +
    /// `RowOp::ScalarLeaf`) matches the exact reference including nonlinear + packed-BF16-bias + narrow-store
    /// epilogues.
    #[test]
    fn split_k_dense_tiled_and_scalar_leaf_reduce_match_oracle() {
        use crate::BodyLimits;
        use crate::contraction::{
            DenseTiledWeight, RegisterTiling, TiledRead, TiledShape, dense_tiled_contraction,
        };
        use crate::fused::{
            FusedInput, FusedScalarOp, LeafId, RowKernel, RowOp, RowReduce, RowValue, StepId,
        };
        use crate::request::{KernelRequest, RowSchedule, RowSpec, ViewOperand, generate};
        use poot_graph_ir::{FragmentDtype, OperandPrecision};
        use poot_kernel_ir::interp::{Buffer, run};
        use poot_target::{BufferStorage, DeviceCaps, RoundingConversions};
        use poot_tensor::float::{bf16_to_f32, f32_to_bf16};

        let fill = |seed: u64, count: usize| -> Vec<f32> {
            let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1;
            (0..count)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.4 - 0.2
                })
                .collect()
        };
        let pack_bf16 = |values: &[f32]| -> Vec<u32> {
            values
                .chunks(2)
                .map(|pair| {
                    let lo = f32_to_bf16(pair[0]) as u32;
                    let hi = pair.get(1).map_or(0, |&v| f32_to_bf16(v) as u32);
                    lo | (hi << 16)
                })
                .collect()
        };

        let caps = DeviceCaps::ptx_default();
        let cases = [
            // Aligned K, KnF32, blocks = 1, split_k = 3 (uneven round split across 3 slices)
            (
                1usize,
                19usize,
                21usize,
                64usize,
                3usize,
                DenseTiledWeight::KnF32,
                OperandPrecision::Exact,
                false,
            ),
            // Unaligned K (70 % 32 != 0), Nk F32, blocks = 2, split_k = 3, folded 2-D grid
            (
                2,
                17,
                23,
                70,
                3,
                DenseTiledWeight::Nk(BufferStorage::f32()),
                OperandPrecision::Exact,
                true,
            ),
            // Unaligned K (70 % 32 != 0), Nk Bf16Packed, Exact RegisterTiled, split_k = 3, folded 2-D grid
            (
                1,
                18,
                20,
                70,
                3,
                DenseTiledWeight::Nk(BufferStorage::bf16_packed()),
                OperandPrecision::Exact,
                true,
            ),
        ];

        for (blocks, m, n, k, split_k, weight, precision, fold_2d) in cases {
            let shape = TiledShape {
                blocks,
                m_per_block: m,
                out_per_block: n,
                k,
                layout: weight.layout(),
                rows: crate::TiledRows::Dense,
                narrowed: precision.fragment_dtype(),
                weight: crate::StagedWeight::Dense {
                    bits: weight.bits(),
                },
                activation_stored: None,
            };
            let tiling = RegisterTiling::tiling_of(shape, &caps, crate::Feasibility::Model)
                .expect("a tiling exists");
            let body = dense_tiled_contraction(
                "split_k_test",
                weight,
                tiling.schedule(),
                TiledExtents {
                    k,
                    out_per_block: n,
                    split_k,
                },
                None,
                TiledRead {
                    precision,
                    activation_stored: None,
                    conversions: caps.rounding_conversions,
                },
                caps.lds_bytes,
            )
            .expect("split_k tiled body generates");
            body.verify().expect("split_k tiled body verifies");

            let (tile_rows, tile_cols) = tiling.output_tile();
            let base_tiles = blocks * m.div_ceil(tile_rows) * n.div_ceil(tile_cols);
            let total_tiles = base_tiles * split_k;
            // Force a 2-D folded grid with padding workgroups when `fold_2d` is set.
            let (x_groups, y_groups) = if fold_2d && total_tiles > 2 {
                let x = (total_tiles - 1).div_ceil(2);
                (x, total_tiles.div_ceil(x))
            } else {
                (total_tiles, 1)
            };
            let act = fill(11 + k as u64, blocks * m * k);
            let w_raw = fill(29 + n as u64, blocks * n * k);
            let w_buf = match weight {
                DenseTiledWeight::Nk(storage) if storage == BufferStorage::bf16_packed() => {
                    Buffer::from_u32s(&pack_bf16(&w_raw))
                }
                _ => Buffer::from_f32s(&w_raw),
            };
            let out_numel = blocks * m * n;
            let meta = [
                k as u32,
                n as u32,
                m as u32,
                x_groups as u32,
                0,
                split_k as u32,
            ];
            let mut bufs = vec![
                Buffer::from_f32s(&act),
                w_buf,
                Buffer::from_u32s(&meta),
                Buffer::from_f32s(&vec![-999.0; split_k * out_numel]),
            ];
            run(&body, [x_groups as u32, y_groups as u32, 1], &mut bufs).expect("stage 1 runs");
            let partials = bufs.pop().unwrap().to_f32s().unwrap();

            // Reduce partials via RowSpec::Fused (multi_row + ScalarLeaf) with packed BF16 bias + SiLU + Narrow(F16).
            let bias_raw = fill(47, n);
            let bias_packed = pack_bf16(&bias_raw);
            let out_shape = vec![blocks, m, n];
            let mut row_shape = out_shape.clone();
            row_shape.push(split_k);
            let mut partial_strides = crate::helpers::row_major_strides(&out_shape);
            partial_strides.push(out_numel);
            let reduce_req = KernelRequest::Row(RowSpec::Fused {
                row_shape: row_shape.clone(),
                numel: out_numel * split_k,
                leaves: vec![
                    ViewOperand {
                        shape: row_shape,
                        layout: crate::helpers::Layout {
                            strides: partial_strides,
                            offset: 0,
                        },
                    },
                    ViewOperand {
                        shape: vec![n, 1],
                        layout: crate::helpers::Layout::contiguous(&[n, 1]),
                    },
                ],
                kernel: RowKernel {
                    n_leaves: 2,
                    leaf_storage: vec![BufferStorage::f32(), BufferStorage::bf16_packed()],
                    n_cols: split_k,
                    steps: vec![
                        RowOp::Reduce {
                            op: RowReduce::Sum,
                            input: FusedInput::Leaf(LeafId::new(0)),
                        },
                        RowOp::ScalarLeaf {
                            leaf: LeafId::new(1),
                        },
                        RowOp::Pointwise {
                            op: FusedScalarOp::Binary(BinOp::Add),
                            inputs: vec![
                                FusedInput::Step(StepId::new(0)),
                                FusedInput::Step(StepId::new(1)),
                            ],
                        },
                        RowOp::Pointwise {
                            op: FusedScalarOp::Unary(poot_kernel_ir::UnOp::Neg),
                            inputs: vec![FusedInput::Step(StepId::new(2))],
                        },
                        RowOp::Pointwise {
                            op: FusedScalarOp::Math(poot_kernel_ir::MathOp::Exp),
                            inputs: vec![FusedInput::Step(StepId::new(3))],
                        },
                        RowOp::Pointwise {
                            op: FusedScalarOp::Binary(BinOp::Add),
                            inputs: vec![FusedInput::Step(StepId::new(4)), FusedInput::Lit(1.0)],
                        },
                        RowOp::Pointwise {
                            op: FusedScalarOp::Binary(BinOp::Div),
                            inputs: vec![
                                FusedInput::Step(StepId::new(2)),
                                FusedInput::Step(StepId::new(5)),
                            ],
                        },
                    ],
                    output: RowValue::Step(StepId::new(6)),
                    side_outputs: Vec::new(),
                },
                width: 64,
                schedule: RowSchedule {
                    multi_row: true,
                    ..RowSchedule::SCALAR
                },
            });
            let limits = BodyLimits {
                max_instructions: std::num::NonZeroUsize::new(100_000).unwrap(),
                max_locals: std::num::NonZeroUsize::new(100_000).unwrap(),
            };
            let generated = generate(&reduce_req, &caps, &limits).expect("stage 2 generates");
            generated.body.verify().expect("stage 2 verifies");
            let wg = generated.body.workgroup_size;
            let groups = [
                generated.launch.grid[0].div_ceil(wg[0]),
                generated.launch.grid[1].div_ceil(wg[1]),
                1,
            ];
            let mut red_bufs = vec![
                Buffer::from_f32s(&partials),
                Buffer::from_u32s(&bias_packed),
                Buffer::from_f32s(&vec![0.0; out_numel]),
            ];
            run(&generated.body, groups, &mut red_bufs).expect("stage 2 runs");
            let got = red_bufs.pop().unwrap().to_f32s().unwrap();

            // Exact reference with optional BF16 rounding matching `precision` / `weight`.
            let silu = |x: f32| x / (1.0 + (-x).exp());
            for b in 0..blocks {
                for r in 0..m {
                    for c in 0..n {
                        let mut sum = 0.0f32;
                        for kk in 0..k {
                            let mut av = act[(b * m + r) * k + kk];
                            let mut wv = match weight {
                                DenseTiledWeight::KnF32 => w_raw[(b * k + kk) * n + c],
                                DenseTiledWeight::Nk(storage)
                                    if storage == BufferStorage::bf16_packed() =>
                                {
                                    bf16_to_f32(f32_to_bf16(w_raw[(b * n + c) * k + kk]))
                                }
                                DenseTiledWeight::Nk(_) => w_raw[(b * n + c) * k + kk],
                            };
                            if precision == OperandPrecision::Narrow(FragmentDtype::Bf16) {
                                av = bf16_to_f32(f32_to_bf16(av));
                                wv = bf16_to_f32(f32_to_bf16(wv));
                            }
                            sum += av * wv;
                        }
                        let bval = bf16_to_f32(f32_to_bf16(bias_raw[c]));
                        let want = silu(sum + bval);
                        let got_val = got[(b * m + r) * n + c];
                        let tol = 1e-3 + 1e-3 * want.abs();
                        assert!(
                            (got_val - want).abs() <= tol,
                            "blocks={blocks} m={m} n={n} k={k} split_k={split_k} ({b},{r},{c}): {got_val} vs {want}"
                        );
                    }
                }
            }
        }
        // Also verify FragmentTiled (Narrow Bf16) Split-K body generates and verifies cleanly.
        let frag_shape = TiledShape {
            blocks: 1,
            m_per_block: 128,
            out_per_block: 48,
            k: 256,
            layout: WeightLayout::Nk,
            rows: crate::TiledRows::Dense,
            narrowed: Some(FragmentDtype::Bf16),
            weight: crate::StagedWeight::Dense { bits: 16 },
            activation_stored: None,
        };
        let frag_tiling = RegisterTiling::tiling_of(frag_shape, &caps, crate::Feasibility::Model)
            .expect("FragmentTiled tiling exists");
        let frag_body = dense_tiled_contraction(
            "split_k_frag",
            DenseTiledWeight::Nk(BufferStorage::bf16_packed()),
            frag_tiling.schedule(),
            TiledExtents {
                k: 256,
                out_per_block: 48,
                split_k: 4,
            },
            None,
            TiledRead {
                precision: OperandPrecision::Narrow(FragmentDtype::Bf16),
                activation_stored: None,
                conversions: caps.rounding_conversions,
            },
            caps.lds_bytes,
        )
        .expect("FragmentTiled Split-K generates");
        frag_body.verify().expect("FragmentTiled Split-K verifies");
        let _ = RoundingConversions::NONE;
    }

    /// Split-K tiled generation refuses an epilogue on partial slices, `split_k == 0`, and `split_k > kt_count`.
    #[test]
    fn split_k_refuses_partial_epilogue_and_invalid_slice_counts() {
        use crate::contraction::{
            DenseTiledWeight, Epilogue, EpilogueInput, RegisterTiling, TiledRead, TiledShape,
            dense_tiled_contraction,
        };
        use poot_graph_ir::OperandPrecision;
        use poot_target::DeviceCaps;

        let caps = DeviceCaps::ptx_default();
        let shape = TiledShape {
            blocks: 1,
            m_per_block: 16,
            out_per_block: 16,
            k: 64,
            layout: WeightLayout::Kn,
            rows: crate::TiledRows::Dense,
            narrowed: None,
            weight: crate::StagedWeight::Dense { bits: 32 },
            activation_stored: None,
        };
        let tiling = RegisterTiling::choose(shape, &caps);
        let read = TiledRead {
            precision: OperandPrecision::Exact,
            activation_stored: None,
            conversions: caps.rounding_conversions,
        };
        let dummy_ep = Epilogue {
            dt: Ty::F32,
            out_shape: vec![16, 16],
            leaves: Vec::new(),
            steps: Vec::new(),
            output: EpilogueInput::Head,
        };
        assert!(matches!(
            dense_tiled_contraction(
                "bad_ep",
                DenseTiledWeight::KnF32,
                tiling.schedule(),
                TiledExtents {
                    k: 64,
                    out_per_block: 16,
                    split_k: 2,
                },
                Some(&dummy_ep),
                read,
                caps.lds_bytes,
            ),
            Err(crate::KernelGenError::Unsupported { .. })
        ));
        assert!(matches!(
            dense_tiled_contraction(
                "too_many_slices",
                DenseTiledWeight::KnF32,
                tiling.schedule(),
                TiledExtents {
                    k: 64,
                    out_per_block: 16,
                    split_k: 99,
                },
                None,
                read,
                caps.lds_bytes,
            ),
            Err(crate::KernelGenError::ExceedsBound { .. })
        ));
        assert!(matches!(
            TiledExtents::of_meta_split_k("zero_split", &[64, 16, 16, 1, 0, 0]),
            Err(crate::KernelGenError::BelowMinimum { .. })
        ));
    }
}
