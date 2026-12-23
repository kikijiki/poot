//! The indexed contraction: `out[m, n] = sum over k of x[m, k] * W[ids[m], k, n]` over a stacked `[E, K, N]`
//! weight, where output row `m` reads the expert slab `ids[m]` (the MoE expert matmul, and every per-row
//! adapter). Row selection is a property of the contraction's index map, not of a loader: both schedules read
//! the expert through [`emit_row_expert`], and the schedule only decides the loop order.
//!
//! - [`Schedule::Gemv`] (decode, few rows): the shared Gemv loop nest ([`gemv_body`]) with an indexed run
//!   read. Flat output column `m * N + n` is the "weight row"; its run read takes the expert slab of row `m`
//!   and the `[K, N]` weight at stride `N`.
//! - [`Schedule::RegisterTiled`] and [`Schedule::FragmentTiled`] (prefill, many rows) read the rows grouped by
//!   expert ([`poot_graph_ir::ExpertRows::Grouped`], [`GroupedRows`]): the expert operand is the grouping, a tile
//!   is one expert's rows, so it stages that expert's weight tile once for every row and runs one `K` loop, and the
//!   fragment micro-tile applies. The rows are read and stored in row order through the grouping's padded order.
//!
//! A [`WeightLayout::Nk`] weight is the same stack with each expert stored `[N, K]` (the checkpoint order): the
//! slab stride is still `K * N` and only the in-slab index swaps, so no transpose of the experts ever runs.
//!
//! An expert id outside `0..E` is not read: its output row is NaN on every
//! schedule (R-632-4), and the slab it would have addressed is clamped in range so no read leaves the buffer.

use poot_kernel_ir::{BinOp, Body, Constant, Local, Operand, Rvalue, Ty};

use poot_target::{BufferStorage, RoundingConversions};

use super::Schedule;
use super::epilogue::{BoundEpilogue, Epilogue};
use super::gemv::{ActivationSource, GemvLaunch, GemvParams, RunAt, RunRead, gemv_body};
use super::tiled::{
    ExpertStep, GroupedRows, TiledBody, TiledExtents, TiledLaunch, TiledWeight, tiled_body,
};
use crate::KernelGenError;
use crate::emit::{Emit, bin, c32, copy, cu, emit_read_meta, select_u32};
use crate::helpers::{Alloc, WeightLane, WeightLayout, elem, ld, local, slice_dtype, slice_f32};
use crate::precision::{ProductRead, require_exact};
use poot_graph_ir::OperandPrecision;

/// The launch metadata words of an indexed contraction, in order: the register-tiled body's own five (`K`, `N`, `M`
/// the activation rows, `x_groups` and `tile_offset`; [`super::tiled::META_K`]..), then `E` (the expert count). The
/// Gemv reads `K`, `N` and `E` and ignores the rest.
pub(crate) const META_N: usize = super::tiled::META_OUT_PER_BLOCK;
pub(crate) const META_EXPERTS: usize = 5;
/// Optional trailing word on dense indexed contractions: activation row repeat divisor (`>= 2`, omitted when `1`).
const META_INDEXED_ROW_DIVISOR: usize = 6;
/// The first word past the shared layout: a packed table's per-source slab strides start here.
pub(crate) const META_PACKED_SLAB_WORDS: usize = 6;

/// The IEEE-754 quiet NaN the fail-closed rows carry.
const NAN_BITS: u32 = 0x7FC0_0000;

/// The expert row `m`'s id names, checked.
pub(crate) struct RowExpert {
    /// The expert, clamped into `0..E` so an invalid id never addresses outside the weight.
    pub(crate) expert: Local,
    /// Whether the id is an integer in `0..E`.
    pub(crate) valid: Local,
}

/// What row `m`'s expert id selects: the slab it reads, and whether it may.
struct RowSlab {
    /// `expert * stride`: the element offset of the slab in the stacked weight.
    base: Local,
    /// `0.0` for a valid id and NaN otherwise; added to the row's sum so an invalid row's output is NaN.
    poison: Local,
}

/// `ids[row]` as an expert: valid when it is in `0..experts`, with the expert taken from the id clamped after
/// the cast, so whatever the cast of a negative id yields, the expert stays inside the table.
pub(crate) fn emit_row_expert(e: &mut Emit, ids: Local, row: Local, experts: Local) -> RowExpert {
    let id = e.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(ids, row))));
    let experts_i = e.let_(
        Ty::I32,
        Rvalue::Cast {
            to: Ty::I32,
            operand: copy(experts),
        },
    );
    let non_negative = bin(
        e,
        Ty::Bool,
        BinOp::Ge,
        copy(id),
        Operand::Const(Constant::I32(0)),
    );
    let in_range = bin(e, Ty::Bool, BinOp::Lt, copy(id), copy(experts_i));
    let valid = bin(
        e,
        Ty::Bool,
        BinOp::BitAnd,
        copy(non_negative),
        copy(in_range),
    );
    let raw = e.let_(
        Ty::Usize,
        Rvalue::Cast {
            to: Ty::Usize,
            operand: copy(id),
        },
    );
    let last = bin(e, Ty::Usize, BinOp::Sub, copy(experts), cu(1));
    let expert = bin(e, Ty::Usize, BinOp::Min, copy(raw), copy(last));
    RowExpert { expert, valid }
}

/// `0.0` for a valid expert id and NaN otherwise: added to the first term of a row's sum so an invalid row's
/// output is NaN (R-632-4), the one definition of the fail-closed row every indexed schedule shares.
pub(crate) fn emit_poison(e: &mut Emit, valid: Local) -> Local {
    let clean = e.let_(Ty::U32, Rvalue::Use(c32(0)));
    let nan = e.let_(Ty::U32, Rvalue::Use(c32(NAN_BITS)));
    let bits = select_u32(e, valid, clean, nan);
    e.let_(
        Ty::F32,
        Rvalue::Bitcast {
            to: Ty::F32,
            operand: copy(bits),
        },
    )
}

/// The one place a row's expert id is turned into a slab: [`emit_row_expert`] plus the slab base and the NaN
/// poison of an invalid id.
fn emit_row_slab(e: &mut Emit, ids: Local, row: Local, experts: Local, stride: Local) -> RowSlab {
    let RowExpert { expert, valid } = emit_row_expert(e, ids, row, experts);
    let base = bin(e, Ty::Usize, BinOp::Mul, copy(expert), copy(stride));
    let poison = emit_poison(e, valid);
    RowSlab { base, poison }
}

/// The element offset of weight element `(k, n)` inside one expert slab: `k * N + n` for a [`WeightLayout::Kn`]
/// slab and `n * K + k` for an [`WeightLayout::Nk`] one (the checkpoint's `[N, K]` expert, read in place). The
/// slab stride is `K * N` either way.
fn emit_in_slab(
    e: &mut Emit,
    layout: WeightLayout,
    (k_at, n_at): (Local, Local),
    (k, n): (Local, Local),
) -> Local {
    let (major, extent, minor) = match layout {
        WeightLayout::Kn => (k_at, n, n_at),
        WeightLayout::Nk => (n_at, k, k_at),
    };
    let row = bin(e, Ty::Usize, BinOp::Mul, copy(major), copy(extent));
    bin(e, Ty::Usize, BinOp::Add, copy(row), copy(minor))
}

/// The body of an indexed contraction over f32 activation and output and a stacked weight held in `weight`'s
/// storage (f32, or BF16 packed two per `u32` word and widened in-register: no f32 copy of an expert stack ever
/// exists) under `schedule`, with the weight's experts read as `layout` says, params `(x, w, ids, epilogue leaves..,
/// metadata, out)`; `ids` is `I32` and `metadata` is `[K, N, M, x_groups, tile_offset, E]`. `meta` is that
/// metadata as the request carries it: a tiled body's extents ([`TiledExtents::of_meta`]; `K` also decides whether
/// a packed row's runs start on a word boundary). `epilogue` (f32) runs over each output element's sum before its
/// store.
#[expect(
    clippy::too_many_arguments,
    reason = "the schedule, weight and epilogue of one body, and how it rounds"
)]
pub(crate) fn indexed_contraction(
    name: &str,
    schedule: Schedule,
    layout: WeightLayout,
    weight: BufferStorage,
    meta: &[u32],
    epilogue: Option<&Epilogue>,
    precision: OperandPrecision,
    conversions: RoundingConversions,
    lds_bytes: u32,
) -> Result<Body, KernelGenError> {
    let lane = match WeightLane::of("indexed_contraction", weight)? {
        WeightLane::F16Packed => {
            return Err(KernelGenError::Unsupported {
                request: "indexed_contraction",
                reason: "an indexed weight is read as f32 or bf16-packed storage only",
            });
        }
        lane => lane,
    };
    if let Some(epilogue) = epilogue {
        epilogue.require_f32("indexed_contraction")?;
        epilogue.refuse_narrow_store("indexed_contraction")?;
    }
    let act_row_divisor = match meta.get(META_INDEXED_ROW_DIVISOR).copied() {
        None => 1usize,
        Some(0) => {
            return Err(KernelGenError::BelowMinimum {
                generator: "indexed_contraction",
                what: "act_row_divisor".to_string(),
                value: 0,
                min: 1,
            });
        }
        Some(d) => d as usize,
    };
    match schedule {
        Schedule::Gemv {
            width,
            cols,
            unroll,
            activation,
            rows,
            depth,
        } => {
            require_exact(precision, "indexed_contraction")?;
            indexed_gemv(
                name,
                GemvLaunch::new(width, cols, unroll, activation, rows, depth)?,
                layout,
                lane,
                act_row_divisor,
                epilogue,
                conversions,
            )
        }
        Schedule::RegisterTiled { .. } | Schedule::FragmentTiled { .. } => {
            let extents = TiledExtents::of_meta("indexed_contraction", meta)?;
            indexed_register_tiled(
                name,
                TiledLaunch::of(schedule, layout, precision, extents, lds_bytes)?,
                layout,
                lane,
                extents.k,
                act_row_divisor,
                epilogue,
                ProductRead::dense(precision, lane, conversions),
            )
        }
    }
}

/// Loop-invariant per-lane expert slab state hoisted before the `K` loop of [`indexed_gemv`].
struct DenseIndexedState {
    n: Local,
    cols: Vec<Local>,
    base: Local,
}

struct DenseIndexedGemvRead {
    layout: WeightLayout,
    lane: WeightLane,
    conversions: RoundingConversions,
    weight: Local,
    ids: Local,
    metadata: Local,
    act_row_divisor: usize,
    state: Option<DenseIndexedState>,
}

impl RunRead for DenseIndexedGemvRead {
    fn setup(
        &mut self,
        e: &mut Emit,
        weight_rows: &[Local],
        k: Local,
        _out_total: Local,
    ) -> Option<Local> {
        let n_meta = emit_read_meta(e, self.metadata, META_N);
        // When `act_row_divisor > 1`, `metadata[META_N]` holds `N * act_row_divisor` so `gemv_body`
        // computes activation row `weight_rows[0] / (N * R) = m / R`; recover `N` here for `ids[m]`
        // and within-expert column `n`.
        let n = if self.act_row_divisor > 1 {
            bin(
                e,
                Ty::Usize,
                BinOp::Div,
                copy(n_meta),
                cu(self.act_row_divisor),
            )
        } else {
            n_meta
        };
        let experts = emit_read_meta(e, self.metadata, META_EXPERTS);
        let m = bin(e, Ty::Usize, BinOp::Div, copy(weight_rows[0]), copy(n));
        let cols: Vec<Local> = weight_rows
            .iter()
            .map(|&row| bin(e, Ty::Usize, BinOp::Rem, copy(row), copy(n)))
            .collect();
        let stride = bin(e, Ty::Usize, BinOp::Mul, copy(k), copy(n));
        let slab = emit_row_slab(e, self.ids, m, experts, stride);
        self.state = Some(DenseIndexedState {
            n,
            cols,
            base: slab.base,
        });
        Some(slab.poison)
    }

    fn load(&mut self, _e: &mut Emit, _at: RunAt) -> Vec<Local> {
        Vec::new()
    }

    fn decode(&mut self, e: &mut Emit, at: RunAt, _loaded: &[Local]) -> Vec<Local> {
        let state = self
            .state
            .as_ref()
            .expect("indexed_gemv setup runs before the K loop");
        let col = state.cols[at.row_index];
        (0..at.count)
            .map(|j| {
                let k_at = bin(e, Ty::Usize, BinOp::Add, copy(at.k0), cu(j));
                let in_slab = emit_in_slab(e, self.layout, (k_at, col), (at.k, state.n));
                let elem_at = bin(e, Ty::Usize, BinOp::Add, copy(state.base), copy(in_slab));
                self.lane
                    .emit_elem(e, self.conversions, self.weight, elem_at)
            })
            .collect()
    }
}

/// The indexed Gemv: [`gemv_body`] with hoisted per-lane expert slab selection for each flat output
/// column `m * N + n`, reading `W[slab + k * N + n]` (or `W[slab + n * K + k]` for `WeightLayout::Nk`)
/// inside the `K` loop with zero division, remainder, or `ids`/`metadata` loads per trip.
fn indexed_gemv(
    name: &str,
    launch: GemvLaunch,
    layout: WeightLayout,
    lane: WeightLane,
    act_row_divisor: usize,
    epilogue: Option<&Epilogue>,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let leaf_count = epilogue.map_or(0, Epilogue::leaf_count);
    let lanes = match epilogue {
        Some(epilogue) => epilogue.lanes("indexed_contraction")?,
        None => Vec::new(),
    };
    let mut params = vec![
        ld(Ty::Unit, false),
        ld(slice_f32(false), false),
        lane.param(),
        ld(slice_dtype(Ty::I32, false), false),
    ];
    if let Some(epilogue) = epilogue {
        params.extend(lanes.iter().map(|&lane| epilogue.leaf_param(lane)));
    }
    params.push(ld(slice_dtype(Ty::U32, false), false));
    params.push(ld(slice_f32(true), true));
    let al = Alloc::new(params);
    let (activation, weight, ids) = (local(1), local(2), local(3));
    let leaves: Vec<Local> = (0..leaf_count).map(|j| local(4 + j as u32)).collect();
    let (metadata, out) = (local(4 + leaf_count as u32), local(5 + leaf_count as u32));
    let read = DenseIndexedGemvRead {
        layout,
        lane,
        conversions,
        weight,
        ids,
        metadata,
        act_row_divisor,
        state: None,
    };
    let epilogue = epilogue.map(|epilogue| BoundEpilogue {
        epilogue,
        leaves: &leaves,
        lanes: &lanes,
    });
    gemv_body(
        name,
        GemvParams {
            al,
            count: 4 + leaf_count as u32 + 1,
            activation: ActivationSource::Global(activation),
            prologue: None,
            metadata,
            out,
        },
        launch,
        conversions,
        epilogue,
        read,
    )
}

/// The tiled indexed contraction (prefill, many rows): [`tiled_body`] over the grouping's padded positions in one
/// block of `N` weight rows ([`GroupedRows`]). Each tile reads its expert's slab: an `[N, K]` expert's rows
/// `expert * N ..` of the stack read as `[E * N, K]` rows, or a `[K, N]` one's slab at `expert * K * N`. Params as
/// [`indexed_gemv`]'s, the third the grouping.
#[expect(
    clippy::too_many_arguments,
    reason = "tiled indexed contraction takes name, launch, layout, weight lane, k, row divisor, epilogue, and read"
)]
fn indexed_register_tiled(
    name: &str,
    launch: TiledLaunch,
    layout: WeightLayout,
    lane: WeightLane,
    k: usize,
    act_row_divisor: usize,
    epilogue: Option<&Epilogue>,
    read: ProductRead,
) -> Result<Body, KernelGenError> {
    let leaf_count = epilogue.map_or(0, Epilogue::leaf_count);
    let lanes = match epilogue {
        Some(epilogue) => epilogue.lanes("indexed_contraction")?,
        None => Vec::new(),
    };
    let mut params = vec![
        ld(Ty::Unit, false),
        ld(slice_f32(false), false),
        lane.param(),
        ld(slice_dtype(Ty::I32, false), false),
    ];
    if let Some(epilogue) = epilogue {
        params.extend(lanes.iter().map(|&lane| epilogue.leaf_param(lane)));
    }
    params.push(ld(slice_dtype(Ty::U32, false), false));
    params.push(ld(slice_f32(true), true));
    let (weight, ids) = (local(2), local(3));
    let leaves: Vec<Local> = (0..leaf_count).map(|j| local(4 + j as u32)).collect();
    let metadata = local(4 + leaf_count as u32);
    // An `[N, K]` step reads from its expert's first weight row, `expert * N` of the stack read as `[E * N, K]`
    // rows; a `[K, N]` step's slab offset is the body's own.
    let mut first_row = |e: &mut Emit, expert: Local| {
        let n = emit_read_meta(e, metadata, META_N);
        vec![bin(e, Ty::Usize, BinOp::Mul, copy(expert), copy(n))]
    };
    let mut no_state = |_: &mut Emit, _: Local| Vec::new();
    let word_aligned = k.is_multiple_of(lane.per_word());
    let word_align = if word_aligned && launch.run().is_multiple_of(lane.per_word()) {
        let k_words = k / lane.per_word();
        let run_words = launch.run() / lane.per_word();
        let k_pow = 1usize << k_words.trailing_zeros().min(2);
        let run_pow = 1usize << run_words.trailing_zeros().min(2);
        k_pow.min(run_pow)
    } else {
        1
    };
    let direct_packed_words = layout == WeightLayout::Nk
        && launch.packed_lds()
        && (launch.whole_rounds() || launch.b_async_width().is_some())
        && word_aligned
        && launch.run().is_multiple_of(lane.per_word())
        && lane.per_word() == 2
        && matches!(
            launch.micro(),
            crate::microtile::MicroTile::Fragment(tile) if read.weight_stored == Some(tile.dtype)
        );
    let mut row_run = |e: &mut Emit,
                       step: &[Local],
                       row: Local,
                       k0: Local,
                       count: usize,
                       k: Local,
                       _weight_rows: Local| {
        let row = bin(e, Ty::Usize, BinOp::Add, copy(step[0]), copy(row));
        let row_base = bin(e, Ty::Usize, BinOp::Mul, copy(row), copy(k));
        let first = bin(e, Ty::Usize, BinOp::Add, copy(row_base), copy(k0));
        lane.emit_run(e, read.conversions, weight, first, count, word_aligned)
    };
    let (step, weight_read): (&mut ExpertStep<'_>, _) = match layout {
        WeightLayout::Nk if direct_packed_words => (
            &mut first_row,
            TiledWeight::PackedWords { weight, word_align },
        ),
        WeightLayout::Nk => (&mut first_row, TiledWeight::Rows(&mut row_run)),
        WeightLayout::Kn => (&mut no_state, TiledWeight::Columns { weight, lane }),
    };
    let spec = TiledBody {
        name,
        params,
        activation: local(1),
        metadata,
        out: local(5 + leaf_count as u32),
        epilogue: epilogue.map(|epilogue| BoundEpilogue {
            epilogue,
            leaves: &leaves,
            lanes: &lanes,
        }),
        grouped: Some(GroupedRows {
            groups: ids,
            experts_word: META_EXPERTS,
            act_row_divisor,
            step,
        }),
        read,
    };
    Ok(tiled_body(spec, launch, weight_read))
}
