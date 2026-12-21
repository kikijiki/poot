//! The [`super::Schedule::Gemv`] loop nest over a weight whose rows are the output columns (`[N, K]`, `K`
//! contiguous): one body for every operand load. The packed front ends and the dense loader
//! ([`super::dense`]) each supply only the read of a run of one row's weight values, in two phases
//! ([`RunRead`]) so the nest can issue a later trip's loads before this trip's decode.

use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, Constant, IndexAxis, Local, Operand, Place, Rvalue,
    Statement, Terminator, Ty,
};

use super::epilogue::{BoundEpilogue, emit_epilogue};
use super::prologue::{GemvPrologue, PrologueLdsPlan, emit_gemv_prologue};
use super::{GemvActivation, GemvRows, LoadDepth};
use crate::KernelGenError;
use crate::emit::{Emit, bin, c32, copy, cu, emit_read_meta};
use crate::helpers::{Alloc, WeightLane, elem, guard};
use poot_target::RoundingConversions;

/// Where a GEMV `K` loop reads its `F32` activation row from.
#[derive(Clone, Copy)]
pub(crate) enum ActivationSource {
    /// Global buffer parameter (`&[f32]`).
    Global(Local),
    /// Workgroup shared-memory array (`act_lds[0..K]`) populated by a [`GemvPrologue`].
    Lds(u8),
}

/// Validated workgroup prologue state handed to [`gemv_body`].
pub(crate) struct GemvPrologueEmit<'a> {
    pub(crate) prologue: &'a GemvPrologue,
    pub(crate) lanes: &'a [WeightLane],
    pub(crate) lds: PrologueLdsPlan,
}

/// A [`super::Schedule::Gemv`]'s launch shape, checked once before emission: every extent at least one,
/// `width` a multiple of `cols`, so each column group owns exactly `width / cols` lanes, and a vector activation
/// read only over runs of whole groups.
#[derive(Clone, Copy)]
pub(crate) struct GemvLaunch {
    pub(crate) width: usize,
    pub(super) cols: usize,
    pub(super) unroll: usize,
    pub(super) activation: GemvActivation,
    pub(crate) rows: usize,
    pub(super) depth: usize,
    pub(super) partial_tail: bool,
    pub(super) broadcast_activation: bool,
}

/// The lanes of one [`GemvActivation::Vec4`] group read.
const ACTIVATION_GROUP: usize = GemvActivation::VEC4_LANES;

/// The alignment, in bytes, of one f32 activation group: its address is a multiple of the group's size.
const ACTIVATION_GROUP_ALIGN: u32 = (ACTIVATION_GROUP * size_of::<f32>()) as u32;

/// The bits of the NaN a launch with rows that straddle two activation rows computes.
const POISON_BITS: u32 = 0x7fc0_0000;

impl GemvLaunch {
    pub(crate) fn new(
        width: u32,
        cols: u32,
        unroll: u32,
        activation: GemvActivation,
        rows: GemvRows,
        depth: LoadDepth,
    ) -> Result<Self, KernelGenError> {
        for (what, value) in [("width", width), ("cols", cols), ("unroll", unroll)] {
            if value == 0 {
                return Err(KernelGenError::BelowMinimum {
                    generator: "contraction_gemv",
                    what: what.to_string(),
                    value: 0,
                    min: 1,
                });
            }
        }
        if !width.is_multiple_of(cols) {
            return Err(KernelGenError::NotDivisible {
                generator: "contraction_gemv",
                dim: "width".to_string(),
                value: width as usize,
                divisor: cols as usize,
            });
        }
        if activation == GemvActivation::Vec4 && !(unroll as usize).is_multiple_of(ACTIVATION_GROUP)
        {
            return Err(KernelGenError::NotDivisible {
                generator: "contraction_gemv",
                dim: "unroll (vector activation)".to_string(),
                value: unroll as usize,
                divisor: ACTIVATION_GROUP,
            });
        }
        Ok(Self {
            width: width as usize,
            cols: cols as usize,
            unroll: unroll as usize,
            activation,
            rows: rows.get() as usize,
            depth: depth.get() as usize,
            partial_tail: true,
            broadcast_activation: false,
        })
    }

    /// Omit the one-element partial tail loop when `K` is statically known to be a positive multiple
    /// of `unroll`, so every `K` element is covered by full runs and planar vector-only source
    /// buffers retain pure vector resource bindings on SPIR-V.
    pub(crate) fn with_known_k(mut self, k_known: Option<usize>) -> Self {
        if k_known.is_some_and(|k| k > 0 && k.is_multiple_of(self.unroll)) {
            self.partial_tail = false;
        }
        self
    }

    /// Read activation row `0` (`act_row_base = 0`) for every output row `m` when the activation is
    /// a stride-0 broadcast of a single `[1, K]` token row.
    pub(crate) fn with_broadcast_activation(mut self, broadcast: bool) -> Self {
        self.broadcast_activation = broadcast;
        self
    }

    /// Lanes that share one output column.
    pub(crate) fn lanes_per_col(self) -> usize {
        self.width / self.cols
    }
}

/// Where one lane reads a run of one weight row: the `count` logical values `k0 .. k0 + count` of row `row`
/// (the lane's `row_index`-th row in `0..launch.rows`), over a contraction of depth `k` and `out_total` output
/// columns. `k0` is a multiple of `count` (a full run, or a one-element tail step).
#[derive(Clone, Copy)]
pub(crate) struct RunAt {
    pub(crate) row_index: usize,
    pub(crate) row: Local,
    pub(crate) k0: Local,
    pub(crate) count: usize,
    pub(crate) k: Local,
    pub(crate) out_total: Local,
}

/// How a front end reads a run, in the two phases [`gemv_body`] separates.
///
/// - `setup` optionally emits loop-invariant per-lane work once before the `K` loop (e.g., resolving
///   indexed expert slabs for `weight_rows`), returning an optional `F32` poison local (`0.0` or NaN)
///   that [`gemv_body`] combines into every row's partial sum once after the `K` loop.
/// - `load` emits the run's weight loads and whatever address and factor arithmetic they need, and returns the
///   locals holding what it read: the run's state in flight. It is called with the run it loads, which at a
///   [`super::LoadDepth`] above one is a later trip's than the one decoded next.
/// - `decode(at, loaded)` turns the state `load` returned for `at` into the run's `count` f32 values, in order.
///
/// A returned state is scalar locals (`Usize`, `U32`, `I32`, `F32`, `Bool`) of a number and types that depend only
/// on the run's `count`, so the loop can carry it across trips.
pub(crate) trait RunRead {
    fn setup(
        &mut self,
        _e: &mut Emit,
        _weight_rows: &[Local],
        _k: Local,
        _out_total: Local,
    ) -> Option<Local> {
        None
    }

    fn load(&mut self, e: &mut Emit, at: RunAt) -> Vec<Local>;
    fn decode(&mut self, e: &mut Emit, at: RunAt, loaded: &[Local]) -> Vec<Local>;
}

/// A front end that reads a run in two phases, each a closure.
pub(crate) struct Phased<Load, Decode> {
    pub(crate) load: Load,
    pub(crate) decode: Decode,
}

impl<Load, Decode> RunRead for Phased<Load, Decode>
where
    Load: FnMut(&mut Emit, RunAt) -> Vec<Local>,
    Decode: FnMut(&mut Emit, RunAt, &[Local]) -> Vec<Local>,
{
    fn load(&mut self, e: &mut Emit, at: RunAt) -> Vec<Local> {
        (self.load)(e, at)
    }

    fn decode(&mut self, e: &mut Emit, at: RunAt, loaded: &[Local]) -> Vec<Local> {
        (self.decode)(e, at, loaded)
    }
}

/// The parameters of a Gemv body: its locals with the parameters declared, how many are parameters, the
/// activation source (global buffer or LDS array), optional workgroup prologue, metadata, and output.
pub(crate) struct GemvParams<'a> {
    pub(crate) al: Alloc,
    pub(crate) count: u32,
    pub(crate) activation: ActivationSource,
    pub(crate) prologue: Option<GemvPrologueEmit<'a>>,
    pub(crate) metadata: Local,
    pub(crate) out: Local,
}

/// The zero a carried local starts as: the loop reads every slot of the rotation, so none may be unassigned when a
/// short row never loads it.
pub(super) fn zero(ty: &Ty) -> Constant {
    match ty {
        Ty::Usize => Constant::Usize(0),
        Ty::U32 => Constant::U32(0),
        Ty::I32 => Constant::I32(0),
        Ty::F32 => Constant::F32(0.0),
        Ty::Bool => Constant::Bool(false),
        other => panic!("a Gemv run carries scalars across trips, not {other:?}"),
    }
}

/// The [`super::Schedule::Gemv`] loop nest, shared by every operand load; `read` supplies the `count` logical
/// weight values `k0 .. k0 + count` of one row ([`RunRead`]).
///
/// Workgroup `g` owns `cols` column groups of `rows` adjacent output columns each, columns
/// `(g*cols + c)*rows + r`. Lane `lane` serves group `c = lane / L` (`L = width / cols` lanes per group) as
/// sub-lane `s = lane % L`, so a group's lanes are adjacent and read one contiguous run of each of its `rows` weight
/// rows per trip: sub-lane `s` reads the `unroll` elements `k0 .. k0 + unroll` with
/// `k0 = trip * L * unroll + s * unroll`, and meets each activation value once for all its rows. Full runs take the
/// unrolled body; the one partial run a `K` that is not a multiple of `L * unroll` leaves is finished element by
/// element, so no `K` is refused. A column past the output (the last workgroup's tail) reads the last real column
/// instead and never stores, keeping every lane at every barrier.
///
/// At depth `d` the loads of the next `d - 1` full runs of each row are in flight: a prologue loads the first
/// `d - 1`, and each trip loads the run `d - 1` trips ahead before it decodes the current one, so the loop
/// issues loads only for runs it will decode (a run that does not fit is not loaded). Every row's sum sees the
/// same products in the same order at any `rows` and `depth`.
///
/// Row `r`'s partials land in workgroup array `r` at `s * cols + c`, so the per-column fold is a tree of stride
/// `cols` over the `L` sub-lanes and leaves column `c`'s sum at `LDS[r][c]`; `epilogue`, when given, runs over
/// that sum (at output element `store_col`) before the store.
pub(crate) fn gemv_body<R: RunRead>(
    name: &str,
    params: GemvParams<'_>,
    launch: GemvLaunch,
    conversions: RoundingConversions,
    epilogue: Option<BoundEpilogue>,
    mut read: R,
) -> Result<Body, KernelGenError> {
    let GemvParams {
        mut al,
        count: param_count,
        activation,
        prologue,
        metadata,
        out,
    } = params;
    let GemvLaunch {
        width, rows, depth, ..
    } = launch;
    let ahead = depth - 1;
    let group = al.add(Ty::Usize, false);
    let lane = al.add(Ty::Usize, false);
    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(group),
            dim: IndexAxis::GroupX,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(lane),
            dim: IndexAxis::LocalX,
            target: BlockId { index: 2 },
        },
    };

    let mut blocks = vec![bb0, bb1];
    let extra_lds_decls = match prologue {
        Some(pro_emit) => {
            emit_gemv_prologue(
                pro_emit.prologue,
                pro_emit.lanes,
                &mut al,
                &mut blocks,
                lane,
                width,
                &pro_emit.lds,
                conversions,
            )?;
            pro_emit.lds.extra_decls
        }
        None => Vec::new(),
    };

    let setup_idx = blocks.len() as u32;
    let single_row_activation =
        launch.broadcast_activation || matches!(activation, ActivationSource::Lds(_));
    let (mut frame, mut init_stmts) = emit_lane_setup(
        &mut al,
        LaneIds { group, lane },
        launch,
        single_row_activation,
        metadata,
        out,
    );
    {
        let mut read_setup = Emit::new(&mut al);
        let read_poison = read.setup(
            &mut read_setup,
            &frame.weight_rows,
            frame.k,
            frame.out_total,
        );
        frame.poison = match (frame.poison, read_poison) {
            (Some(a), Some(b)) => Some(bin(&mut read_setup, Ty::F32, BinOp::Add, copy(a), copy(b))),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        init_stmts.extend(read_setup.take());
    }
    let run = RunLoop::new(&mut al, &frame, launch, activation, &mut init_stmts);

    let layout = LoopBlocks::of(setup_idx + 1, ahead, launch.partial_tail);
    // The carried runs are declared by the prologue's first load, and zeroed in the block before it.
    let mut carried = CarriedRuns::default();
    let prologue_blocks = emit_prologue(&mut al, &run, &mut read, &mut carried, layout);
    init_stmts.extend(carried.zeroes(&al));
    blocks.push(BasicBlock {
        statements: init_stmts,
        terminator: Terminator::Goto {
            target: BlockId {
                index: if ahead == 0 {
                    layout.head
                } else {
                    layout.prologue_start
                },
            },
        },
    });
    blocks.extend(prologue_blocks);
    blocks.extend(emit_full_runs(&mut al, &run, &mut read, &carried, layout));
    if launch.partial_tail {
        blocks.extend(emit_partial_run(&mut al, &run, &mut read, layout));
    }
    let lanes_per_col = launch.lanes_per_col();
    let final_branch = if lanes_per_col == 1 {
        debug_assert_eq!(blocks.len() as u32, layout.lds_write);
        layout.lds_write
    } else {
        blocks.push(emit_publish(&mut al, &run, layout));
        let round_start = layout.round_start;
        debug_assert_eq!(blocks.len() as u32, round_start);
        let final_branch = round_start + 3 * column_tree_rounds(lanes_per_col).len() as u32;
        emit_column_tree(
            &mut al,
            &mut blocks,
            lane,
            launch,
            round_start,
            final_branch,
        );
        final_branch
    };
    emit_column_stores(
        &mut al,
        &mut blocks,
        &run,
        launch,
        ColumnStores {
            out,
            conversions,
            epilogue,
            final_branch,
        },
    );

    let mut body = Body::new(name, param_count, al.locals, blocks);
    body.workgroup_size = [width as u32, 1, 1];
    let mut workgroup_locals = if lanes_per_col == 1 {
        Vec::new()
    } else {
        (0..rows)
            .map(|_| poot_kernel_ir::WorkgroupLocalDecl {
                elem_ty: Ty::F32,
                len: width as u32,
            })
            .collect()
    };
    workgroup_locals.extend(extra_lds_decls);
    body.workgroup_locals = workgroup_locals;
    Ok(body)
}

/// The workgroup and lane thread ids.
#[derive(Clone, Copy)]
struct LaneIds {
    group: Local,
    lane: Local,
}

/// What a lane's setup leaves for the loop nest: where its rows and their activation row are.
struct GemvLane {
    lane: Local,
    /// The contraction depth `K`.
    k: Local,
    /// The output columns.
    out_total: Local,
    /// The first column group of the workgroup, `group * cols`.
    group_base: Local,
    /// The weight rows the lane accumulates, each clamped to the last real one.
    weight_rows: Vec<Local>,
    /// The first element of the rows' activation row, or `None` when every row reads row `0`
    /// (stride-0 broadcast activation or single-row LDS prologue).
    act_row_base: Option<Local>,
    /// What each partial adds before it is published: NaN when the rows straddle two activation rows.
    poison: Option<Local>,
    /// The lane's slot in each row's workgroup array, when several sub-lanes reduce through LDS.
    lds_slot: Option<Local>,
    /// The first `K` offset the lane reads.
    first_k: Local,
}

/// The setup of one lane: the extents from the metadata and the lane's place, rows and slots.
fn emit_lane_setup(
    al: &mut Alloc,
    LaneIds { group, lane }: LaneIds,
    launch: GemvLaunch,
    single_row_activation: bool,
    metadata: Local,
    out: Local,
) -> (GemvLane, Vec<Statement>) {
    let GemvLaunch {
        cols, unroll, rows, ..
    } = launch;
    let lanes_per_col = launch.lanes_per_col();
    let mut setup = Emit::new(al);
    let k = emit_read_meta(&mut setup, metadata, 0);
    let out_per_block = emit_read_meta(&mut setup, metadata, 1);
    let out_total = setup.let_(Ty::Usize, Rvalue::Len(Place::local(out)));
    let col_in_group = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Div,
        copy(lane),
        cu(lanes_per_col),
    );
    let sub_lane = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Rem,
        copy(lane),
        cu(lanes_per_col),
    );
    let group_base = bin(&mut setup, Ty::Usize, BinOp::Mul, copy(group), cu(cols));
    let col_flat = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Add,
        copy(group_base),
        copy(col_in_group),
    );
    let last_col = bin(&mut setup, Ty::Usize, BinOp::Sub, copy(out_total), cu(1));
    // The lane's rows are the `rows` adjacent output columns of its group, each clamped to the last real one.
    let weight_rows: Vec<Local> = (0..rows)
        .map(|r| {
            let out_row = row_of(&mut setup, col_flat, rows, r);
            bin(
                &mut setup,
                Ty::Usize,
                BinOp::Min,
                copy(out_row),
                copy(last_col),
            )
        })
        .collect();
    let act_row_base = (!single_row_activation).then(|| {
        let b = bin(
            &mut setup,
            Ty::Usize,
            BinOp::Div,
            copy(weight_rows[0]),
            copy(out_per_block),
        );
        bin(&mut setup, Ty::Usize, BinOp::Mul, copy(b), copy(k))
    });
    // The rows share the activation row of the first, which holds only while they lie in one block.
    let poison = (rows > 1).then(|| {
        let remainder = bin(
            &mut setup,
            Ty::Usize,
            BinOp::Rem,
            copy(out_per_block),
            cu(rows),
        );
        let straddles = bin(&mut setup, Ty::Bool, BinOp::Ne, copy(remainder), cu(0));
        let flag = setup.let_(
            Ty::U32,
            Rvalue::Cast {
                to: Ty::U32,
                operand: copy(straddles),
            },
        );
        let mask = bin(&mut setup, Ty::U32, BinOp::Sub, c32(0), copy(flag));
        let bits = bin(
            &mut setup,
            Ty::U32,
            BinOp::BitAnd,
            copy(mask),
            c32(POISON_BITS),
        );
        setup.let_(
            Ty::F32,
            Rvalue::Bitcast {
                to: Ty::F32,
                operand: copy(bits),
            },
        )
    });
    let lds_slot = (lanes_per_col > 1).then(|| {
        let strided = bin(&mut setup, Ty::Usize, BinOp::Mul, copy(sub_lane), cu(cols));
        bin(
            &mut setup,
            Ty::Usize,
            BinOp::Add,
            copy(strided),
            copy(col_in_group),
        )
    });
    let first_k = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Mul,
        copy(sub_lane),
        cu(unroll),
    );
    let statements = setup.take();
    let frame = GemvLane {
        lane,
        k,
        out_total,
        group_base,
        weight_rows,
        act_row_base,
        poison,
        lds_slot,
        first_k,
    };
    (frame, statements)
}

/// The run loop of one lane: the rows it accumulates, the registers they accumulate into and the position in `K`
/// it has reached.
struct RunLoop<'a> {
    frame: &'a GemvLane,
    launch: GemvLaunch,
    activation: ActivationSource,
    /// One running sum per row.
    partials: Vec<Local>,
    k0: Local,
}

impl<'a> RunLoop<'a> {
    /// Declare the loop's registers and push their initial values: empty sums, and the lane's first offset.
    fn new(
        al: &mut Alloc,
        frame: &'a GemvLane,
        launch: GemvLaunch,
        activation: ActivationSource,
        init_stmts: &mut Vec<Statement>,
    ) -> Self {
        let partials: Vec<Local> = (0..launch.rows).map(|_| al.add(Ty::F32, true)).collect();
        let k0 = al.add(Ty::Usize, true);
        for &partial in &partials {
            init_stmts.push(Statement::Assign(
                Place::local(partial),
                Rvalue::Use(Operand::Const(Constant::F32(0.0))),
            ));
        }
        init_stmts.push(Statement::Assign(
            Place::local(k0),
            Rvalue::Use(copy(frame.first_k)),
        ));
        Self {
            frame,
            launch,
            activation,
            partials,
            k0,
        }
    }

    /// The elements of `K` one trip of a lane advances by.
    fn trip_stride(&self) -> usize {
        self.launch.lanes_per_col() * self.launch.unroll
    }

    /// The run of `count` elements of `row` (`row_index` in `0..launch.rows`) from `k0`.
    fn at(&self, row_index: usize, row: Local, k0: Local, count: usize) -> RunAt {
        RunAt {
            row_index,
            row,
            k0,
            count,
            k: self.frame.k,
            out_total: self.frame.out_total,
        }
    }

    /// Whether the full run from `run_k0` lies inside `K`.
    fn fits(&self, e: &mut Emit, run_k0: Local) -> Local {
        let run_end = bin(
            e,
            Ty::Usize,
            BinOp::Add,
            copy(run_k0),
            cu(self.launch.unroll),
        );
        bin(e, Ty::Bool, BinOp::Le, copy(run_end), copy(self.frame.k))
    }

    /// Load the `count` elements from `k0` of every row, returning each row's state in flight.
    fn load<R: RunRead>(
        &self,
        e: &mut Emit,
        read: &mut R,
        k0: Local,
        count: usize,
    ) -> Vec<Vec<Local>> {
        self.frame
            .weight_rows
            .iter()
            .enumerate()
            .map(|(row_index, &row)| read.load(e, self.at(row_index, row, k0, count)))
            .collect()
    }

    /// `partial += activation[b, k] * w[k]` over the `count` elements `k0 ..`, left to right, for each row. A full
    /// run under `GemvActivation::Vec4` reads its activation values in groups of four (`act_base` is a multiple of
    /// four there: `K`, `k0` and `unroll` all are); the values and the order they meet the weights are the same.
    /// Each activation value is read once and meets every row's weight.
    fn accumulate<R: RunRead>(
        &self,
        e: &mut Emit,
        read: &mut R,
        count: usize,
        loaded: &[Vec<Local>],
    ) {
        let values: Vec<Vec<Local>> = self
            .frame
            .weight_rows
            .iter()
            .enumerate()
            .zip(loaded)
            .map(|((row_index, &row), state)| {
                read.decode(e, self.at(row_index, row, self.k0, count), state)
            })
            .collect();
        let act_base = match self.frame.act_row_base {
            Some(row_base) => bin(e, Ty::Usize, BinOp::Add, copy(row_base), copy(self.k0)),
            None => self.k0,
        };
        let grouped: Option<Vec<Local>> = match self.activation {
            ActivationSource::Global(act_local)
                if self.launch.activation == GemvActivation::Vec4
                    && count == self.launch.unroll =>
            {
                Some(emit_activation_groups(e, act_local, act_base, count))
            }
            _ => None,
        };
        let mut sums = self.partials.clone();
        for j in 0..count {
            let act = match (&grouped, self.activation) {
                (Some(acts), _) => acts[j],
                (None, ActivationSource::Global(act_local)) => {
                    let act_idx = bin(e, Ty::Usize, BinOp::Add, copy(act_base), cu(j));
                    e.let_(
                        Ty::F32,
                        Rvalue::Use(Operand::Copy(elem(act_local, act_idx))),
                    )
                }
                (None, ActivationSource::Lds(array)) => {
                    let act_idx = if j == 0 {
                        act_base
                    } else {
                        bin(e, Ty::Usize, BinOp::Add, copy(act_base), cu(j))
                    };
                    e.read_lds(Ty::F32, array, copy(act_idx))
                }
            };
            for (sum, row_values) in sums.iter_mut().zip(&values) {
                let product = bin(e, Ty::F32, BinOp::Mul, copy(act), copy(row_values[j]));
                *sum = bin(e, Ty::F32, BinOp::Add, copy(*sum), copy(product));
            }
        }
        for (&partial, &sum) in self.partials.iter().zip(&sums) {
            e.assign(Place::local(partial), Rvalue::Use(copy(sum)));
        }
    }

    /// Move the loop `by` elements along `K`.
    fn advance(&self, e: &mut Emit, by: usize) {
        let next_k0 = bin(e, Ty::Usize, BinOp::Add, copy(self.k0), cu(by));
        e.assign(Place::local(self.k0), Rvalue::Use(copy(next_k0)));
    }
}

/// The `count` activation values from element `act_base`, read as vector groups of [`ACTIVATION_GROUP`].
pub(super) fn emit_activation_groups(
    e: &mut Emit,
    activation: Local,
    act_base: Local,
    count: usize,
) -> Vec<Local> {
    (0..count / ACTIVATION_GROUP)
        .flat_map(|g| {
            // The group starts at element `act_base + 4g`, a multiple of four; the activation binding starts on
            // `BUFFER_PARAM_ALIGN`, so the group's address is 16-byte aligned.
            let group_at = bin(
                e,
                Ty::Usize,
                BinOp::Add,
                copy(act_base),
                cu(g * ACTIVATION_GROUP),
            );
            let group = e.let_(
                Ty::Vec {
                    elem: Box::new(Ty::F32),
                    lanes: ACTIVATION_GROUP as u32,
                },
                Rvalue::VectorLoad {
                    place: elem(activation, group_at),
                    align_bytes: ACTIVATION_GROUP_ALIGN,
                },
            );
            (0..ACTIVATION_GROUP as u32)
                .map(|lane| {
                    e.let_(
                        Ty::F32,
                        Rvalue::VectorExtract {
                            vector: copy(group),
                            lane,
                        },
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Where the loop's blocks sit: after the setup, `ahead` prologue steps of two blocks (guard, load), the loop
/// head, a prefetch guard and load when the pipeline is deeper than one trip, the body, the tail and the fold.
#[derive(Clone, Copy)]
struct LoopBlocks {
    /// First block of the prefetch prologue (`setup_idx + 1`).
    prologue_start: u32,
    /// The runs in flight past the current one, `depth - 1`.
    ahead: usize,
    head: u32,
    prefetch: Option<(u32, u32)>,
    body: u32,
    tail_guard: u32,
    tail_block: u32,
    lds_write: u32,
    round_start: u32,
}

impl LoopBlocks {
    fn of(prologue_start: u32, ahead: usize, partial_tail: bool) -> Self {
        let head = prologue_start + 2 * ahead as u32;
        let (body, prefetch) = if ahead == 0 {
            (head + 1, None)
        } else {
            (head + 3, Some((head + 1, head + 2)))
        };
        let (tail_guard, tail_block, lds_write) = if partial_tail {
            (body + 1, body + 2, body + 3)
        } else {
            (body + 1, body + 1, body + 1)
        };
        Self {
            prologue_start,
            ahead,
            head,
            prefetch,
            body,
            tail_guard,
            tail_block,
            lds_write,
            round_start: lds_write + 1,
        }
    }
}

/// The carried runs: `slots[slot][row]` are the locals slot `slot`'s loaded state of row `row` rotates through,
/// declared when the first load shows their types.
#[derive(Default)]
struct CarriedRuns {
    slots: Vec<Vec<Vec<Local>>>,
}

impl CarriedRuns {
    /// Declare `depth` slots shaped like `loaded`, once.
    fn declare(&mut self, al: &mut Alloc, depth: usize, loaded: &[Vec<Local>]) {
        if self.slots.is_empty() {
            self.slots = (0..depth)
                .map(|_| {
                    loaded
                        .iter()
                        .map(|state| {
                            state
                                .iter()
                                .map(|local| {
                                    let ty = al.locals[local.index as usize].ty.clone();
                                    al.add(ty, true)
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect();
        }
    }

    /// The initial zero of every carried local.
    fn zeroes(&self, al: &Alloc) -> Vec<Statement> {
        self.slots
            .iter()
            .flatten()
            .flatten()
            .map(|state| {
                let ty = al.locals[state.index as usize].ty.clone();
                Statement::Assign(Place::local(*state), Rvalue::Use(Operand::Const(zero(&ty))))
            })
            .collect()
    }
}

/// Statements for the carried slot `slot` taking `loaded`.
fn store_slot(e: &mut Emit, slot: &[Vec<Local>], loaded: &[Vec<Local>]) {
    for (dst_row, src_row) in slot.iter().zip(loaded) {
        for (&dst, &src) in dst_row.iter().zip(src_row) {
            e.assign(Place::local(dst), Rvalue::Use(copy(src)));
        }
    }
}

/// The prologue: the first `ahead` runs, each loaded into its carried slot when it fits.
fn emit_prologue<R: RunRead>(
    al: &mut Alloc,
    run: &RunLoop<'_>,
    read: &mut R,
    carried: &mut CarriedRuns,
    layout: LoopBlocks,
) -> Vec<BasicBlock> {
    let LoopBlocks {
        prologue_start,
        ahead,
        head,
        ..
    } = layout;
    let (k0, unroll, trip_stride) = (run.k0, run.launch.unroll, run.trip_stride());
    let mut prologue_blocks = Vec::new();
    for step in 0..ahead {
        let guard_idx = prologue_start + 2 * step as u32;
        let next = if step + 1 < ahead {
            guard_idx + 2
        } else {
            head
        };
        let mut check = Emit::new(al);
        let run_k0 = if step == 0 {
            k0
        } else {
            bin(
                &mut check,
                Ty::Usize,
                BinOp::Add,
                copy(k0),
                cu(step * trip_stride),
            )
        };
        let run_fits = run.fits(&mut check, run_k0);
        prologue_blocks.push(BasicBlock {
            statements: check.take(),
            terminator: guard(run_fits, next, guard_idx + 1),
        });
        let mut issue = Emit::new(al);
        let loaded = run.load(&mut issue, read, run_k0, unroll);
        carried.declare(issue.parts().0, run.launch.depth, &loaded);
        store_slot(&mut issue, &carried.slots[step], &loaded);
        prologue_blocks.push(BasicBlock {
            statements: issue.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: next },
            },
        });
    }
    prologue_blocks
}

/// The full runs: the loop head, taking runs of `unroll` elements while `k0 + unroll <= K`, the prefetch of a
/// pipeline deeper than one trip, and the body.
fn emit_full_runs<R: RunRead>(
    al: &mut Alloc,
    run: &RunLoop<'_>,
    read: &mut R,
    carried: &CarriedRuns,
    layout: LoopBlocks,
) -> Vec<BasicBlock> {
    let LoopBlocks {
        ahead,
        head,
        body,
        prefetch,
        tail_guard,
        ..
    } = layout;
    let (k0, unroll, trip_stride) = (run.k0, run.launch.unroll, run.trip_stride());
    let carried = &carried.slots;
    let mut guard_e = Emit::new(al);
    let run_fits = run.fits(&mut guard_e, k0);
    let head_block = BasicBlock {
        statements: guard_e.take(),
        terminator: guard(
            run_fits,
            tail_guard,
            prefetch.map_or(body, |(guard_idx, _)| guard_idx),
        ),
    };
    // The prefetch: the run `ahead` trips on is loaded into the farthest slot when it fits.
    let prefetch_blocks = prefetch.map(|(guard_idx, load_idx)| {
        let mut check = Emit::new(al);
        let far_k0 = bin(
            &mut check,
            Ty::Usize,
            BinOp::Add,
            copy(k0),
            cu(ahead * trip_stride),
        );
        let far_fits = run.fits(&mut check, far_k0);
        let check_block = BasicBlock {
            statements: check.take(),
            terminator: guard(far_fits, body, load_idx),
        };
        let mut issue = Emit::new(al);
        let loaded = run.load(&mut issue, read, far_k0, unroll);
        store_slot(&mut issue, &carried[ahead], &loaded);
        debug_assert_eq!(guard_idx + 1, load_idx);
        let load_block = BasicBlock {
            statements: issue.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: body },
            },
        };
        [check_block, load_block]
    });
    // The body: one full run decoded and summed, the carried runs rotated down a slot.
    let mut body_e = Emit::new(al);
    if ahead == 0 {
        let loaded = run.load(&mut body_e, read, k0, unroll);
        run.accumulate(&mut body_e, read, unroll, &loaded);
    } else {
        run.accumulate(&mut body_e, read, unroll, &carried[0]);
        for slot in 0..ahead {
            let (current, next) = (&carried[slot], &carried[slot + 1]);
            store_slot(&mut body_e, current, next);
        }
    }
    run.advance(&mut body_e, trip_stride);
    let body_block = BasicBlock {
        statements: body_e.take(),
        terminator: Terminator::Goto {
            target: BlockId { index: head },
        },
    };

    let mut blocks = vec![head_block];
    blocks.extend(prefetch_blocks.into_iter().flatten());
    blocks.push(body_block);
    blocks
}

/// The partial run (fewer than `unroll` elements) past the last full one, if any: its guard and its one-element
/// steps.
fn emit_partial_run<R: RunRead>(
    al: &mut Alloc,
    run: &RunLoop<'_>,
    read: &mut R,
    layout: LoopBlocks,
) -> [BasicBlock; 2] {
    let LoopBlocks {
        tail_guard,
        tail_block,
        lds_write,
        ..
    } = layout;
    let (k0, k) = (run.k0, run.frame.k);
    let mut tail_check = Emit::new(al);
    let in_k = bin(&mut tail_check, Ty::Bool, BinOp::Lt, copy(k0), copy(k));
    let tail_guard_block = BasicBlock {
        statements: tail_check.take(),
        terminator: guard(in_k, lds_write, tail_block),
    };
    let mut tail = Emit::new(al);
    let loaded = run.load(&mut tail, read, k0, 1);
    run.accumulate(&mut tail, read, 1, &loaded);
    run.advance(&mut tail, 1);
    let tail_run_block = BasicBlock {
        statements: tail.take(),
        terminator: Terminator::Goto {
            target: BlockId { index: tail_guard },
        },
    };
    [tail_guard_block, tail_run_block]
}

/// Publish each row's partial into its workgroup array, ahead of the per-column fold.
fn emit_publish(al: &mut Alloc, run: &RunLoop<'_>, layout: LoopBlocks) -> BasicBlock {
    let poison = run.frame.poison;
    let lds_slot = run
        .frame
        .lds_slot
        .expect("publish runs only when multiple sub-lanes reduce through LDS");
    let mut publish = Emit::new(al);
    for (r, &partial) in run.partials.iter().enumerate() {
        let value = match poison {
            Some(poison) => bin(
                &mut publish,
                Ty::F32,
                BinOp::Add,
                copy(partial),
                copy(poison),
            ),
            None => partial,
        };
        publish.write_lds(r as u8, copy(lds_slot), copy(value));
    }
    BasicBlock {
        statements: publish.take(),
        terminator: Terminator::Barrier {
            target: BlockId {
                index: layout.round_start,
            },
        },
    }
}

/// What the stores after the fold write, and where their first block sits.
struct ColumnStores<'a> {
    out: Local,
    conversions: RoundingConversions,
    epilogue: Option<BoundEpilogue<'a>>,
    final_branch: u32,
}

/// From `final_branch`: lane `c < cols` stores column `(group*cols + c)*rows + r` for each row `r` that is a real
/// output. Per row a guard block then a store block; a guard that fails falls to the next row's. The last block
/// returns.
fn emit_column_stores(
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    run: &RunLoop<'_>,
    launch: GemvLaunch,
    stores: ColumnStores<'_>,
) {
    let ColumnStores {
        out,
        conversions,
        epilogue,
        final_branch,
    } = stores;
    let GemvLaunch { cols, rows, .. } = launch;
    let direct_lane = launch.lanes_per_col() == 1;
    let GemvLane {
        lane,
        group_base,
        out_total,
        poison,
        ..
    } = *run.frame;
    let returns = final_branch + 2 * rows as u32;
    for (r, &partial) in run.partials.iter().enumerate() {
        let guard_idx = final_branch + 2 * r as u32;
        let mut store_guard = Emit::new(al);
        let column = bin(
            &mut store_guard,
            Ty::Usize,
            BinOp::Add,
            copy(group_base),
            copy(lane),
        );
        let store_col = row_of(&mut store_guard, column, rows, r);
        let stores = if direct_lane {
            bin(
                &mut store_guard,
                Ty::Bool,
                BinOp::Lt,
                copy(store_col),
                copy(out_total),
            )
        } else {
            let is_column_lane = bin(&mut store_guard, Ty::Bool, BinOp::Lt, copy(lane), cu(cols));
            let in_out = bin(
                &mut store_guard,
                Ty::Bool,
                BinOp::Lt,
                copy(store_col),
                copy(out_total),
            );
            bin(
                &mut store_guard,
                Ty::Bool,
                BinOp::BitAnd,
                copy(is_column_lane),
                copy(in_out),
            )
        };
        let after = if r + 1 < rows { guard_idx + 2 } else { returns };
        blocks.push(BasicBlock {
            statements: store_guard.take(),
            terminator: guard(stores, after, guard_idx + 1),
        });
        let mut store = Emit::new(al);
        let sum = if direct_lane {
            match poison {
                Some(poison) => bin(&mut store, Ty::F32, BinOp::Add, copy(partial), copy(poison)),
                None => partial,
            }
        } else {
            store.read_lds(Ty::F32, r as u8, copy(lane))
        };
        let value = match epilogue {
            Some(BoundEpilogue {
                epilogue,
                leaves,
                lanes,
            }) => emit_epilogue(
                &mut store,
                epilogue,
                conversions,
                store_col,
                leaves,
                lanes,
                sum,
            ),
            None => sum,
        };
        store.assign(elem(out, store_col), Rvalue::Use(copy(value)));
        blocks.push(BasicBlock {
            statements: store.take(),
            terminator: if r + 1 < rows {
                Terminator::Goto {
                    target: BlockId { index: after },
                }
            } else {
                Terminator::Return
            },
        });
    }
    blocks.push(BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    });
}

/// Output column `column * rows + r`: row `r` of group-column `column`, as a local.
pub(super) fn row_of(e: &mut Emit, column: Local, rows: usize, r: usize) -> Local {
    if rows == 1 {
        return column;
    }
    let first = bin(e, Ty::Usize, BinOp::Mul, copy(column), cu(rows));
    if r == 0 {
        first
    } else {
        bin(e, Ty::Usize, BinOp::Add, copy(first), cu(r))
    }
}

/// The `(half, thresh)` rounds of a ceil-halving tree over `live` partials: round `i` folds
/// partial `p + half` into partial `p` for every `p < thresh`, leaving `half` live, until one is
/// left. Exact for any `live`, not just a power of two (the unpaired partial rides forward).
pub(super) fn column_tree_rounds(live: usize) -> Vec<(usize, usize)> {
    let mut rounds = Vec::new();
    let mut live = live;
    while live > 1 {
        let half = live.div_ceil(2);
        rounds.push((half, live - half));
        live = half;
    }
    rounds
}

/// [`gemv_body`]'s per-column fold: `cols` independent trees over the `L = width / cols` sub-lane
/// partials, which sit at LDS stride `cols` (`LDS[s * cols + c]`), so every column folds in the
/// same round with one shared barrier. Round `(half, thresh)` has thread `t < thresh * cols` add
/// `LDS[t + half * cols]` into `LDS[t]` (the same column, sub-lane `s + half`); after the last round
/// `LDS[c]` holds column `c`'s sum and control reaches `final_branch`. Each of a lane's `rows` rows folds in its own
/// workgroup array, in the same round. Three blocks per round (guard, combine, barrier); every lane reaches every
/// barrier.
fn emit_column_tree(
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    lane: Local,
    launch: GemvLaunch,
    round_start: u32,
    final_branch: u32,
) {
    let rounds = column_tree_rounds(launch.lanes_per_col());
    for (i, &(half, thresh)) in rounds.iter().enumerate() {
        let guard_idx = round_start + 3 * i as u32;
        let next = if i + 1 < rounds.len() {
            guard_idx + 3
        } else {
            final_branch
        };
        let mut check = Emit::new(al);
        let active = bin(
            &mut check,
            Ty::Bool,
            BinOp::Lt,
            copy(lane),
            cu(thresh * launch.cols),
        );
        blocks.push(BasicBlock {
            statements: check.take(),
            terminator: guard(active, guard_idx + 2, guard_idx + 1),
        });
        let mut combine = Emit::new(al);
        let other_idx = bin(
            &mut combine,
            Ty::Usize,
            BinOp::Add,
            copy(lane),
            cu(half * launch.cols),
        );
        for array in 0..launch.rows as u8 {
            let mine = combine.read_lds(Ty::F32, array, copy(lane));
            let other = combine.read_lds(Ty::F32, array, copy(other_idx));
            let sum = bin(&mut combine, Ty::F32, BinOp::Add, copy(mine), copy(other));
            combine.write_lds(array, copy(lane), copy(sum));
        }
        blocks.push(BasicBlock {
            statements: combine.take(),
            terminator: Terminator::Goto {
                target: BlockId {
                    index: guard_idx + 2,
                },
            },
        });
        blocks.push(BasicBlock {
            statements: vec![],
            terminator: Terminator::Barrier {
                target: BlockId { index: next },
            },
        });
    }
}
