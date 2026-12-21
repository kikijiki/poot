//! Horizontal sibling decode GEMV (`ContractionSpec::SiblingGemv`, POOT-1756):
//! - `SiblingGemvMode::Separate`: grid-partitioned multi-output GEMV writing `S` outputs (`out_0` as the final
//!   parameter and `side_out_1..side_out_{S-1}` before it). Cumulative workgroup bounds are compile-time constants,
//!   so `group < cu(cum_G[i])` is 100% workgroup-uniform with zero divergence, shared LDS (`0..rows`), and single-GEMV
//!   register pressure.
//! - `SiblingGemvMode::Combined`: co-located paired GEMV over `S` equal-`N` siblings sharing one activation load per
//!   `K`-loop trip, sequentially decoding and accumulating each sibling so per-sibling decode temporaries do not
//!   overlap, folding all `S * rows` accumulators across the same LDS tree barriers, and applying one combined
//!   in-register [`Epilogue`] before a single F32 store.

use poot_graph_ir::{MAX_SIBLINGS, MIN_SIBLINGS};
use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, Constant, IndexAxis, Local, Operand, Place, Rvalue,
    Statement, Terminator, Ty, WorkgroupLocalDecl,
};
use poot_quant::WeightFormat;
use poot_target::{BufferStorage, DeviceCaps, RoundingConversions};

use super::dense::row_run_start;
use super::epilogue::{BoundEpilogue, Epilogue, emit_combined_epilogue, emit_epilogue};
use super::gemv::{
    GemvLaunch, RunAt, RunRead, column_tree_rounds, emit_activation_groups, row_of, zero,
};
use super::{GemvActivation, Schedule, StagedWeight};
use crate::KernelGenError;
use crate::emit::{Emit, bin, c32, copy, cu, emit_read_meta};
use crate::helpers::{Alloc, WeightLane, elem, guard, ld, local, slice_dtype, slice_f32};
use crate::packed::{PackedSiblingPlan, PackedSiblingReader};

const GENERATOR: &str = "sibling_gemv";

/// Shared weight family across all siblings of a [`SiblingGemvSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SiblingGemvWeights {
    /// Each sibling has one `[N_i, K]` dense weight in `BufferStorage` (`f32()`, `f16_packed()`, or `bf16_packed()`).
    Dense(BufferStorage),
    /// Each sibling has its own resident packed weight source buffer(s) in `WeightFormat`.
    Packed(WeightFormat),
    /// Each sibling has its own expert-stacked packed weight source buffer(s) in `WeightFormat`
    /// (`experts` slabs, per-row `ids [M]` after the sibling weight buffers, `M >= 1` rows).
    PackedIndexed {
        /// Shared packed format across all siblings.
        format: WeightFormat,
        /// Number of experts stacked in every sibling's table.
        experts: usize,
        /// Number of activation rows `M` (`ids` length).
        m: usize,
    },
}

impl SiblingGemvWeights {
    /// Staged weight representation for register-budget and line-cost accounting.
    pub fn staged(self) -> StagedWeight {
        match self {
            Self::Dense(storage) => StagedWeight::Dense {
                bits: crate::dense_value_bits(storage),
            },
            Self::Packed(format) | Self::PackedIndexed { format, .. } => {
                StagedWeight::Packed(format)
            }
        }
    }
}

/// Output mode of a [`SiblingGemvSpec`].
#[derive(Clone, Debug, Hash)]
pub enum SiblingGemvMode {
    /// Grid-partitioned separate outputs of widths `ns[0..S]` with optional per-sibling epilogues.
    /// Params: `(activation, W_0.., ..., W_{S-1}.., extras_0.., ..., extras_{S-1}.., metadata, side_out_1.., out_0)`.
    Separate {
        /// Output column count `N_i` of each sibling `0..S`.
        ns: Vec<usize>,
        /// Optional pointwise epilogue for each sibling `0..S`.
        epilogues: Vec<Option<Epilogue>>,
    },
    /// Co-located equal-`N` siblings combined in registers by `epilogue` into one output.
    /// Params: `(activation, W_0.., ..., W_{S-1}.., extras.., metadata, out)`.
    Combined {
        /// Number of co-located siblings `S` (`2..=8`).
        siblings: usize,
        /// Shared output column count `N`.
        n: usize,
        /// Pointwise epilogue combining sibling accumulators `0..siblings` (`Head` / `Sibling(s)`).
        epilogue: Epilogue,
    },
}

/// Request specification for [`crate::ContractionSpec::SiblingGemv`].
#[derive(Clone, Debug, Hash)]
pub struct SiblingGemvSpec {
    /// Shared dense storage or packed format of all siblings' weights.
    pub weights: SiblingGemvWeights,
    /// Separate (grid-partitioned) or combined (co-located) output mode.
    pub mode: SiblingGemvMode,
    /// Shared GEMV loop schedule (`Schedule::Gemv`).
    pub schedule: Schedule,
    /// Shared contraction reduction length `K`.
    pub k: usize,
}

impl Schedule {
    /// The 32-bit registers one lane of a co-located `Combined` [`Schedule::Gemv`] holds across its `K` loop over
    /// `siblings` equal-`N` `weight`s, or `None` for a tiled schedule or unsupported format.
    pub fn sibling_gemv_loop_registers(self, weight: StagedWeight, siblings: usize) -> Option<u32> {
        let Schedule::Gemv {
            unroll,
            rows,
            depth,
            ..
        } = self
        else {
            return None;
        };
        let siblings_u32 = u32::try_from(siblings).ok()?;
        let effective_rows = siblings_u32.checked_mul(rows.get())?;
        let carried = weight.carried_run(unroll as usize)?;
        let in_flight = weight.in_flight_run(unroll as usize)?;
        let per_row = 1u32
            .checked_add(unroll)?
            .checked_add((depth.get() - 1).checked_mul(carried)?)?
            .checked_add(in_flight)?;
        effective_rows.checked_mul(per_row)?.checked_add(unroll)
    }

    /// Refuses a co-located `Combined` [`Schedule::Gemv`] whose lane would hold more registers than `caps` budgets for
    /// a loop ([`poot_target::RegisterBudget::loop_registers`]).
    pub fn require_sibling_gemv_registers(
        self,
        weight: StagedWeight,
        siblings: usize,
        caps: &DeviceCaps,
        generator: &'static str,
    ) -> Result<(), KernelGenError> {
        let (Some(held), Schedule::Gemv { width, .. }) =
            (self.sibling_gemv_loop_registers(weight, siblings), self)
        else {
            return Ok(());
        };
        let budget = caps.gemm_launch().register_budget.loop_registers(width);
        if held > budget {
            return Err(KernelGenError::ExceedsBound {
                generator,
                what: "registers a combined sibling Gemv lane holds across its K loop".to_string(),
                value: held as usize,
                bound: budget as usize,
            });
        }
        Ok(())
    }
}

impl SiblingGemvSpec {
    /// Total workgroups launched across X, or `None` if `schedule` is not `Schedule::Gemv` or arithmetic overflows.
    pub fn workgroups(&self) -> Option<usize> {
        let Schedule::Gemv { cols, rows, .. } = self.schedule else {
            return None;
        };
        let cols_per_wg = (cols as usize).checked_mul(rows.get() as usize)?;
        if cols_per_wg == 0 {
            return None;
        }
        match &self.mode {
            SiblingGemvMode::Separate { ns, .. } => ns
                .iter()
                .try_fold(0usize, |acc, &n| acc.checked_add(n.div_ceil(cols_per_wg))),
            SiblingGemvMode::Combined { n, .. } => {
                let outputs = match self.weights {
                    SiblingGemvWeights::PackedIndexed { m, .. } => m.checked_mul(*n)?,
                    SiblingGemvWeights::Dense(_) | SiblingGemvWeights::Packed(_) => *n,
                };
                Some(outputs.div_ceil(cols_per_wg))
            }
        }
    }

    /// Total threads launched across X (`workgroups * width`), or `None` on non-Gemv or overflow.
    pub fn grid_threads(&self) -> Option<usize> {
        let Schedule::Gemv { width, .. } = self.schedule else {
            return None;
        };
        self.workgroups()?.checked_mul(width as usize)
    }

    /// Metadata words bound to `metadata`:
    /// - `[K]` for `Separate`,
    /// - `[K, N]` for non-indexed `Combined`,
    /// - `[K, N, M, 0, 0, experts, slab_words..]` for `PackedIndexed` `Combined`.
    pub fn metadata(&self) -> Vec<u32> {
        match (&self.weights, &self.mode) {
            (
                SiblingGemvWeights::PackedIndexed { format, experts, m },
                SiblingGemvMode::Combined { n, .. },
            ) => {
                let mut meta = vec![self.k as u32, *n as u32, *m as u32, 0, 0, *experts as u32];
                if let Ok(weight) = poot_quant::PackedWeight::try_new(*format, [*n, self.k]) {
                    for role in weight.sources() {
                        meta.push(weight.slab_words(role) as u32);
                    }
                }
                meta
            }
            (_, SiblingGemvMode::Separate { .. }) => vec![self.k as u32],
            (_, SiblingGemvMode::Combined { n, .. }) => vec![self.k as u32, *n as u32],
        }
    }
}

enum WeightPlan {
    Dense {
        lane: WeightLane,
        k: usize,
        conversions: RoundingConversions,
    },
    Packed(Box<PackedSiblingPlan>),
}

impl WeightPlan {
    fn of(
        weights: SiblingGemvWeights,
        k: usize,
        conversions: RoundingConversions,
    ) -> Result<Self, KernelGenError> {
        match weights {
            SiblingGemvWeights::Dense(storage) => Ok(Self::Dense {
                lane: WeightLane::of(GENERATOR, storage)?,
                k,
                conversions,
            }),
            SiblingGemvWeights::Packed(format)
            | SiblingGemvWeights::PackedIndexed { format, .. } => Ok(Self::Packed(Box::new(
                PackedSiblingPlan::of(format, k, conversions)?,
            ))),
        }
    }

    fn sources_per_sibling(&self) -> usize {
        match self {
            Self::Dense { .. } => 1,
            Self::Packed(plan) => plan.sources_per_sibling(),
        }
    }

    fn push_sibling_params(&self, params: &mut Vec<poot_kernel_ir::LocalDecl>) {
        match self {
            Self::Dense { lane, .. } => params.push(lane.param()),
            Self::Packed(plan) => {
                for _ in 0..plan.sources_per_sibling() {
                    params.push(ld(slice_dtype(Ty::U32, false), false));
                }
            }
        }
    }

    fn constant_tables(&self) -> Vec<poot_kernel_ir::ConstantTableDecl> {
        match self {
            Self::Dense { .. } => Vec::new(),
            Self::Packed(plan) => plan.constant_tables(),
        }
    }

    fn reader(&self, first_param: u32) -> SiblingReader<'_> {
        match self {
            Self::Dense {
                lane,
                k,
                conversions,
            } => SiblingReader::Dense {
                lane: *lane,
                weight: local(first_param),
                k: *k,
                conversions: *conversions,
            },
            Self::Packed(plan) => SiblingReader::Packed(plan.reader(first_param)),
        }
    }
}

enum SiblingReader<'a> {
    Dense {
        lane: WeightLane,
        weight: Local,
        k: usize,
        conversions: RoundingConversions,
    },
    Packed(PackedSiblingReader<'a>),
}

impl RunRead for SiblingReader<'_> {
    fn load(&mut self, e: &mut Emit, at: RunAt) -> Vec<Local> {
        match self {
            Self::Dense {
                lane, weight, k, ..
            } => {
                let per_word = lane.per_word();
                let word_aligned = k.is_multiple_of(per_word) && at.count.is_multiple_of(per_word);
                let first = row_run_start(e, at.row, at.k0, at.k);
                lane.emit_run_load(e, *weight, first, at.count, word_aligned)
            }
            Self::Packed(reader) => reader.load(e, at),
        }
    }

    fn decode(&mut self, e: &mut Emit, at: RunAt, loaded: &[Local]) -> Vec<Local> {
        match self {
            Self::Dense {
                lane,
                weight,
                k,
                conversions,
            } => {
                let per_word = lane.per_word();
                let word_aligned = k.is_multiple_of(per_word) && at.count.is_multiple_of(per_word);
                lane.emit_run_decode(e, *conversions, *weight, at.count, word_aligned, loaded)
            }
            Self::Packed(reader) => reader.decode(e, at, loaded),
        }
    }
}

/// Generate the KIR [`Body`] for a [`SiblingGemvSpec`], enforcing sibling bounds, register budgets, and LDS limits.
pub(crate) fn sibling_contraction(
    name: &str,
    spec: &SiblingGemvSpec,
    caps: &DeviceCaps,
) -> Result<Body, KernelGenError> {
    if spec.k == 0 {
        return Err(KernelGenError::BelowMinimum {
            generator: GENERATOR,
            what: "k".to_string(),
            value: 0,
            min: 1,
        });
    }
    let Schedule::Gemv {
        width,
        cols,
        unroll,
        activation,
        rows,
        depth,
    } = spec.schedule
    else {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "a sibling contraction runs only on Schedule::Gemv",
        });
    };
    let launch =
        GemvLaunch::new(width, cols, unroll, activation, rows, depth)?.with_known_k(Some(spec.k));
    let conversions = caps.rounding_conversions;
    let indexed = matches!(spec.weights, SiblingGemvWeights::PackedIndexed { .. });
    if let SiblingGemvWeights::PackedIndexed { experts, m, .. } = spec.weights {
        if experts == 0 {
            return Err(KernelGenError::BelowMinimum {
                generator: GENERATOR,
                what: "experts".to_string(),
                value: 0,
                min: 1,
            });
        }
        if m == 0 {
            return Err(KernelGenError::BelowMinimum {
                generator: GENERATOR,
                what: "m".to_string(),
                value: 0,
                min: 1,
            });
        }
    }
    let weight_plan = WeightPlan::of(spec.weights, spec.k, conversions)?;

    match &spec.mode {
        SiblingGemvMode::Separate { ns, epilogues } => {
            if indexed {
                return Err(KernelGenError::Unsupported {
                    request: GENERATOR,
                    reason: "indexed packed sibling Gemv supports Combined mode only",
                });
            }
            let siblings = ns.len();
            if !(MIN_SIBLINGS..=MAX_SIBLINGS).contains(&siblings) || epilogues.len() != siblings {
                return Err(KernelGenError::Unsupported {
                    request: GENERATOR,
                    reason: "a separate sibling Gemv needs 2..=8 siblings with matching epilogue slots",
                });
            }
            for &n in ns {
                if n == 0 {
                    return Err(KernelGenError::BelowMinimum {
                        generator: GENERATOR,
                        what: "n".to_string(),
                        value: 0,
                        min: 1,
                    });
                }
            }
            for epilogue in epilogues.iter().flatten() {
                epilogue.require_f32(GENERATOR)?;
                epilogue.refuse_narrow_store(GENERATOR)?;
                epilogue.check_siblings(1, GENERATOR)?;
            }
            spec.schedule
                .require_gemv_registers(spec.weights.staged(), caps, GENERATOR)?;
            let lds_bytes = (launch.rows as u64)
                .saturating_mul(launch.width as u64)
                .saturating_mul(size_of::<f32>() as u64);
            if lds_bytes > u64::from(caps.lds_bytes) {
                return Err(KernelGenError::ExceedsBound {
                    generator: GENERATOR,
                    what: "workgroup LDS bytes for separate sibling Gemv".to_string(),
                    value: lds_bytes as usize,
                    bound: caps.lds_bytes as usize,
                });
            }
            emit_separate_body(name, &weight_plan, launch, ns, epilogues, conversions)
        }
        SiblingGemvMode::Combined {
            siblings,
            n,
            epilogue,
        } => {
            if !(MIN_SIBLINGS..=MAX_SIBLINGS).contains(siblings) {
                return Err(KernelGenError::Unsupported {
                    request: GENERATOR,
                    reason: "a combined sibling Gemv needs 2..=8 siblings",
                });
            }
            if *n == 0 {
                return Err(KernelGenError::BelowMinimum {
                    generator: GENERATOR,
                    what: "n".to_string(),
                    value: 0,
                    min: 1,
                });
            }
            epilogue.require_f32(GENERATOR)?;
            epilogue.refuse_narrow_store(GENERATOR)?;
            epilogue.check_siblings(*siblings, GENERATOR)?;
            spec.schedule.require_sibling_gemv_registers(
                spec.weights.staged(),
                *siblings,
                caps,
                GENERATOR,
            )?;
            let lds_arrays = siblings.saturating_mul(launch.rows);
            let lds_bytes = (lds_arrays as u64)
                .saturating_mul(launch.width as u64)
                .saturating_mul(size_of::<f32>() as u64);
            if lds_arrays > u8::MAX as usize || lds_bytes > u64::from(caps.lds_bytes) {
                return Err(KernelGenError::ExceedsBound {
                    generator: GENERATOR,
                    what: "workgroup LDS bytes for combined sibling Gemv".to_string(),
                    value: lds_bytes as usize,
                    bound: caps.lds_bytes as usize,
                });
            }
            let indexed_slab_strides: Option<Vec<u32>> = match spec.weights {
                SiblingGemvWeights::PackedIndexed { format, .. } => {
                    let strides = poot_quant::PackedWeight::try_new(format, [*n, spec.k])
                        .map(|weight| {
                            weight
                                .sources()
                                .into_iter()
                                .map(|role| weight.slab_words(role) as u32)
                                .collect()
                        })
                        .unwrap_or_default();
                    Some(strides)
                }
                SiblingGemvWeights::Dense(_) | SiblingGemvWeights::Packed(_) => None,
            };
            emit_combined_body(
                name,
                &weight_plan,
                launch,
                *siblings,
                indexed_slab_strides.as_deref(),
                epilogue,
                conversions,
            )
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Separate (grid-partitioned) multi-output GEMV
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ArmBlocks {
    prologue_start: u32,
    head: u32,
    prefetch: Option<(u32, u32)>,
    body: u32,
    tail_guard: u32,
    tail_block: u32,
    lds_write: u32,
    round_start: u32,
}

impl ArmBlocks {
    fn at(prologue_start: u32, ahead: usize, partial_tail: bool) -> Self {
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

struct ArmLane {
    lane: Local,
    k: Local,
    out_total: Local,
    group_base: Local,
    weight_rows: Vec<Local>,
    act_row_base: Option<Local>,
    poison: Option<Local>,
    lds_slot: Local,
    first_k: Local,
}

fn emit_arm_lane_setup(
    al: &mut Alloc,
    group: Local,
    wg_offset: usize,
    lane: Local,
    launch: GemvLaunch,
    metadata: Local,
    out: Local,
) -> (ArmLane, Vec<Statement>) {
    let GemvLaunch {
        cols, unroll, rows, ..
    } = launch;
    let lanes_per_col = launch.lanes_per_col();
    let mut setup = Emit::new(al);
    let local_group = if wg_offset == 0 {
        group
    } else {
        bin(
            &mut setup,
            Ty::Usize,
            BinOp::Sub,
            copy(group),
            cu(wg_offset),
        )
    };
    let k = emit_read_meta(&mut setup, metadata, 0);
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
    let group_base = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Mul,
        copy(local_group),
        cu(cols),
    );
    let col_flat = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Add,
        copy(group_base),
        copy(col_in_group),
    );
    let last_col = bin(&mut setup, Ty::Usize, BinOp::Sub, copy(out_total), cu(1));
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
    let lds_slot = {
        let strided = bin(&mut setup, Ty::Usize, BinOp::Mul, copy(sub_lane), cu(cols));
        bin(
            &mut setup,
            Ty::Usize,
            BinOp::Add,
            copy(strided),
            copy(col_in_group),
        )
    };
    let first_k = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Mul,
        copy(sub_lane),
        cu(unroll),
    );
    let statements = setup.take();
    (
        ArmLane {
            lane,
            k,
            out_total,
            group_base,
            weight_rows,
            act_row_base: None,
            poison: None,
            lds_slot,
            first_k,
        },
        statements,
    )
}

#[derive(Default)]
struct CarriedSingleRuns {
    slots: Vec<Vec<Vec<Local>>>,
}

impl CarriedSingleRuns {
    fn declare(&mut self, al: &mut Alloc, depth: usize, loaded: &[Vec<Local>]) {
        if self.slots.is_empty() {
            self.slots = (0..depth)
                .map(|_| {
                    loaded
                        .iter()
                        .map(|state| {
                            state
                                .iter()
                                .map(|l| {
                                    let ty = al.locals[l.index as usize].ty.clone();
                                    al.add(ty, true)
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect();
        }
    }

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

fn store_single_slot(e: &mut Emit, slot: &[Vec<Local>], loaded: &[Vec<Local>]) {
    for (dst_row, src_row) in slot.iter().zip(loaded) {
        for (&dst, &src) in dst_row.iter().zip(src_row) {
            e.assign(Place::local(dst), Rvalue::Use(copy(src)));
        }
    }
}

struct SingleArmLoop<'a> {
    frame: &'a ArmLane,
    launch: GemvLaunch,
    activation: Local,
    partials: Vec<Local>,
    k0: Local,
}

impl<'a> SingleArmLoop<'a> {
    fn new(
        al: &mut Alloc,
        frame: &'a ArmLane,
        launch: GemvLaunch,
        activation: Local,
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

    fn trip_stride(&self) -> usize {
        self.launch.lanes_per_col() * self.launch.unroll
    }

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
        // M == 1, Blocks(1): act_row_base is 0, so act_base is k0 directly.
        let grouped: Option<Vec<Local>> = (self.launch.activation == GemvActivation::Vec4
            && count == self.launch.unroll)
            .then(|| emit_activation_groups(e, self.activation, self.k0, count));
        let mut sums = self.partials.clone();
        for j in 0..count {
            let act = match &grouped {
                Some(acts) => acts[j],
                None => {
                    let act_idx = if j == 0 {
                        self.k0
                    } else {
                        bin(e, Ty::Usize, BinOp::Add, copy(self.k0), cu(j))
                    };
                    e.let_(
                        Ty::F32,
                        Rvalue::Use(Operand::Copy(elem(self.activation, act_idx))),
                    )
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

    fn advance(&self, e: &mut Emit, by: usize) {
        let next_k0 = bin(e, Ty::Usize, BinOp::Add, copy(self.k0), cu(by));
        e.assign(Place::local(self.k0), Rvalue::Use(copy(next_k0)));
    }
}

struct SeparateArmSpec<'a> {
    group: Local,
    wg_offset: usize,
    lane: Local,
    launch: GemvLaunch,
    activation: Local,
    metadata: Local,
    out: Local,
    conversions: RoundingConversions,
    epilogue: Option<BoundEpilogue<'a>>,
}

fn emit_separate_arm<R: RunRead>(
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    arm: SeparateArmSpec<'_>,
    read: &mut R,
) -> usize {
    let ahead = arm.launch.depth - 1;
    let setup_idx = blocks.len() as u32;
    let layout = ArmBlocks::at(setup_idx + 1, ahead, arm.launch.partial_tail);
    let (frame, mut init_stmts) = emit_arm_lane_setup(
        al,
        arm.group,
        arm.wg_offset,
        arm.lane,
        arm.launch,
        arm.metadata,
        arm.out,
    );
    let run = SingleArmLoop::new(al, &frame, arm.launch, arm.activation, &mut init_stmts);
    let mut carried = CarriedSingleRuns::default();

    // Prologue blocks (2 * ahead).
    let (k0, unroll, trip_stride) = (run.k0, run.launch.unroll, run.trip_stride());
    let mut prologue_blocks = Vec::with_capacity(2 * ahead);
    for step in 0..ahead {
        let guard_idx = layout.prologue_start + 2 * step as u32;
        let next = if step + 1 < ahead {
            guard_idx + 2
        } else {
            layout.head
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
        store_single_slot(&mut issue, &carried.slots[step], &loaded);
        prologue_blocks.push(BasicBlock {
            statements: issue.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: next },
            },
        });
    }
    init_stmts.extend(carried.zeroes(al));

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

    // Full runs: head, optional prefetch, body.
    let mut guard_e = Emit::new(al);
    let run_fits = run.fits(&mut guard_e, k0);
    blocks.push(BasicBlock {
        statements: guard_e.take(),
        terminator: guard(
            run_fits,
            layout.tail_guard,
            layout.prefetch.map_or(layout.body, |(g_idx, _)| g_idx),
        ),
    });
    if let Some((guard_idx, load_idx)) = layout.prefetch {
        let mut check = Emit::new(al);
        let far_k0 = bin(
            &mut check,
            Ty::Usize,
            BinOp::Add,
            copy(k0),
            cu(ahead * trip_stride),
        );
        let far_fits = run.fits(&mut check, far_k0);
        blocks.push(BasicBlock {
            statements: check.take(),
            terminator: guard(far_fits, layout.body, load_idx),
        });
        let mut issue = Emit::new(al);
        let loaded = run.load(&mut issue, read, far_k0, unroll);
        store_single_slot(&mut issue, &carried.slots[ahead], &loaded);
        debug_assert_eq!(guard_idx + 1, load_idx);
        blocks.push(BasicBlock {
            statements: issue.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: layout.body },
            },
        });
    }
    let mut body_e = Emit::new(al);
    if ahead == 0 {
        let loaded = run.load(&mut body_e, read, k0, unroll);
        run.accumulate(&mut body_e, read, unroll, &loaded);
    } else {
        run.accumulate(&mut body_e, read, unroll, &carried.slots[0]);
        for slot in 0..ahead {
            store_single_slot(&mut body_e, &carried.slots[slot], &carried.slots[slot + 1]);
        }
    }
    run.advance(&mut body_e, trip_stride);
    blocks.push(BasicBlock {
        statements: body_e.take(),
        terminator: Terminator::Goto {
            target: BlockId { index: layout.head },
        },
    });

    // Partial tail run (count = 1).
    if arm.launch.partial_tail {
        let mut tail_check = Emit::new(al);
        let in_k = bin(
            &mut tail_check,
            Ty::Bool,
            BinOp::Lt,
            copy(k0),
            copy(frame.k),
        );
        blocks.push(BasicBlock {
            statements: tail_check.take(),
            terminator: guard(in_k, layout.lds_write, layout.tail_block),
        });
        let mut tail = Emit::new(al);
        let loaded = run.load(&mut tail, read, k0, 1);
        run.accumulate(&mut tail, read, 1, &loaded);
        run.advance(&mut tail, 1);
        blocks.push(BasicBlock {
            statements: tail.take(),
            terminator: Terminator::Goto {
                target: BlockId {
                    index: layout.tail_guard,
                },
            },
        });
    }

    // Publish into shared LDS arrays 0..rows.
    let mut publish = Emit::new(al);
    for (r, &partial) in run.partials.iter().enumerate() {
        publish.write_lds(r as u8, copy(frame.lds_slot), copy(partial));
    }
    blocks.push(BasicBlock {
        statements: publish.take(),
        terminator: Terminator::Barrier {
            target: BlockId {
                index: layout.round_start,
            },
        },
    });

    let round_start = layout.round_start;
    debug_assert_eq!(blocks.len() as u32, round_start);
    let rounds = column_tree_rounds(arm.launch.lanes_per_col());
    let final_branch = round_start + 3 * rounds.len() as u32;
    emit_shared_column_tree(
        al,
        blocks,
        ColumnTree {
            lane: frame.lane,
            cols: arm.launch.cols,
            array_count: arm.launch.rows as u8,
            rounds: &rounds,
            round_start,
            final_branch,
        },
    );

    // Column stores for this sibling's output buffer, ending in Return.
    let rows = arm.launch.rows;
    let cols = arm.launch.cols;
    let returns = final_branch + 2 * rows as u32;
    for r in 0..rows {
        let guard_idx = final_branch + 2 * r as u32;
        let mut store_guard = Emit::new(al);
        let column = bin(
            &mut store_guard,
            Ty::Usize,
            BinOp::Add,
            copy(frame.group_base),
            copy(frame.lane),
        );
        let store_col = row_of(&mut store_guard, column, rows, r);
        let is_column_lane = bin(
            &mut store_guard,
            Ty::Bool,
            BinOp::Lt,
            copy(frame.lane),
            cu(cols),
        );
        let in_out = bin(
            &mut store_guard,
            Ty::Bool,
            BinOp::Lt,
            copy(store_col),
            copy(frame.out_total),
        );
        let stores = bin(
            &mut store_guard,
            Ty::Bool,
            BinOp::BitAnd,
            copy(is_column_lane),
            copy(in_out),
        );
        let after = if r + 1 < rows { guard_idx + 2 } else { returns };
        blocks.push(BasicBlock {
            statements: store_guard.take(),
            terminator: guard(stores, after, guard_idx + 1),
        });
        let mut store = Emit::new(al);
        let sum = store.read_lds(Ty::F32, r as u8, copy(frame.lane));
        let value = match arm.epilogue {
            Some(BoundEpilogue {
                epilogue,
                leaves,
                lanes,
            }) => emit_epilogue(
                &mut store,
                epilogue,
                arm.conversions,
                store_col,
                leaves,
                lanes,
                sum,
            ),
            None => sum,
        };
        store.assign(elem(arm.out, store_col), Rvalue::Use(copy(value)));
        blocks.push(BasicBlock {
            statements: store.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: after },
            },
        });
    }
    debug_assert_eq!(blocks.len() as u32, returns);
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return,
    });
    returns as usize
}

fn emit_separate_body(
    name: &str,
    weight_plan: &WeightPlan,
    launch: GemvLaunch,
    ns: &[usize],
    epilogues: &[Option<Epilogue>],
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let siblings = ns.len();
    let sources_per_sibling = weight_plan.sources_per_sibling();
    let mut per_sibling_lanes: Vec<Vec<Option<WeightLane>>> = Vec::with_capacity(siblings);
    for epilogue in epilogues {
        per_sibling_lanes.push(match epilogue {
            Some(ep) => ep.lanes(GENERATOR)?,
            None => Vec::new(),
        });
    }

    // Params: [Unit, activation, W_0.., ..., W_{S-1}.., extras_0.., ..., extras_{S-1}.., metadata, side_out_1.., out_0]
    let mut params = vec![ld(Ty::Unit, false), ld(slice_f32(false), false)];
    for _ in 0..siblings {
        weight_plan.push_sibling_params(&mut params);
    }
    let leaves_base = params.len() as u32;
    let mut sibling_leaf_locals: Vec<Vec<Local>> = Vec::with_capacity(siblings);
    for (epilogue, lanes) in epilogues.iter().zip(&per_sibling_lanes) {
        let start = params.len() as u32;
        if let Some(ep) = epilogue {
            params.extend(lanes.iter().map(|&lane| ep.leaf_param(lane)));
        }
        let end = params.len() as u32;
        sibling_leaf_locals.push((start..end).map(local).collect());
    }
    let _ = leaves_base;
    let metadata = local(params.len() as u32);
    params.push(ld(slice_dtype(Ty::U32, false), false));
    let side_outs_start = params.len() as u32;
    for _ in 1..siblings {
        params.push(ld(slice_f32(true), true));
    }
    let out_0 = local(params.len() as u32);
    params.push(ld(slice_f32(true), true));
    let param_count = (params.len() - 1) as u32;

    let mut al = Alloc::new(params);
    let activation = local(1);
    let group = al.add(Ty::Usize, false);
    let lane = al.add(Ty::Usize, false);

    let mut blocks = vec![
        BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::ThreadIndexCall {
                destination: Place::local(group),
                dim: IndexAxis::GroupX,
                target: BlockId { index: 1 },
            },
        },
        BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::ThreadIndexCall {
                destination: Place::local(lane),
                dim: IndexAxis::LocalX,
                target: BlockId { index: 2 },
            },
        },
    ];

    let cols_per_wg = launch.cols * launch.rows;
    let mut cum_wgs = 0usize;
    let mut arm_exits = Vec::with_capacity(siblings);
    for s in 0..siblings {
        let wg_offset = cum_wgs;
        let g_s = ns[s].div_ceil(cols_per_wg);
        cum_wgs += g_s;

        let dispatch_idx = (s + 1 < siblings).then(|| {
            let idx = blocks.len() as u32;
            let mut check = Emit::new(&mut al);
            let in_arm = bin(&mut check, Ty::Bool, BinOp::Lt, copy(group), cu(cum_wgs));
            blocks.push(BasicBlock {
                statements: check.take(),
                terminator: guard(in_arm, 0, idx + 1),
            });
            idx as usize
        });

        let first_weight_param = 2 + (s * sources_per_sibling) as u32;
        let mut reader = weight_plan.reader(first_weight_param);
        let out_s = if s == 0 {
            out_0
        } else {
            local(side_outs_start + (s - 1) as u32)
        };
        let bound_epilogue = epilogues[s].as_ref().map(|epilogue| BoundEpilogue {
            epilogue,
            leaves: &sibling_leaf_locals[s],
            lanes: &per_sibling_lanes[s],
        });
        let arm_exit = emit_separate_arm(
            &mut al,
            &mut blocks,
            SeparateArmSpec {
                group,
                wg_offset,
                lane,
                launch,
                activation,
                metadata,
                out: out_s,
                conversions,
                epilogue: bound_epilogue,
            },
            &mut reader,
        );
        arm_exits.push(arm_exit);

        if let Some(idx) = dispatch_idx {
            let next_arm = blocks.len() as u32;
            if let Terminator::SwitchInt { targets, .. } = &mut blocks[idx].terminator {
                targets.branches[0].1 = BlockId { index: next_arm };
            }
        }
    }

    // Route all sibling arms to one shared Return block so every dispatch SwitchInt has a real
    // post-dominator (< blocks.len()), allowing poot-codegen::structurize to insert private merge
    // blocks for nested selections and pass spirv-val (VUID-VkShaderModuleCreateInfo-pCode-08737).
    let exit_block = blocks.len() as u32;
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return,
    });
    for arm_exit in arm_exits {
        blocks[arm_exit].terminator = Terminator::Goto {
            target: BlockId { index: exit_block },
        };
    }

    let mut body = Body::new(name, param_count, al.locals, blocks);
    body.workgroup_size = [launch.width as u32, 1, 1];
    body.workgroup_locals = (0..launch.rows)
        .map(|_| WorkgroupLocalDecl {
            elem_ty: Ty::F32,
            len: launch.width as u32,
        })
        .collect();
    body.constant_tables = weight_plan.constant_tables();
    Ok(body)
}

// ---------------------------------------------------------------------------------------------
// Combined (co-located paired) GEMV
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct CarriedCombinedRuns {
    /// `slots[slot][sibling][row]` holds the carried loaded locals.
    slots: Vec<Vec<Vec<Vec<Local>>>>,
}

impl CarriedCombinedRuns {
    fn declare(&mut self, al: &mut Alloc, depth: usize, loaded: &[Vec<Vec<Local>>]) {
        if self.slots.is_empty() {
            self.slots = (0..depth)
                .map(|_| {
                    loaded
                        .iter()
                        .map(|sib| {
                            sib.iter()
                                .map(|state| {
                                    state
                                        .iter()
                                        .map(|l| {
                                            let ty = al.locals[l.index as usize].ty.clone();
                                            al.add(ty, true)
                                        })
                                        .collect()
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect();
        }
    }

    fn zeroes(&self, al: &Alloc) -> Vec<Statement> {
        self.slots
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .map(|state| {
                let ty = al.locals[state.index as usize].ty.clone();
                Statement::Assign(Place::local(*state), Rvalue::Use(Operand::Const(zero(&ty))))
            })
            .collect()
    }
}

fn store_combined_slot(e: &mut Emit, slot: &[Vec<Vec<Local>>], loaded: &[Vec<Vec<Local>>]) {
    for (dst_sib, src_sib) in slot.iter().zip(loaded) {
        for (dst_row, src_row) in dst_sib.iter().zip(src_sib) {
            for (&dst, &src) in dst_row.iter().zip(src_row) {
                e.assign(Place::local(dst), Rvalue::Use(copy(src)));
            }
        }
    }
}

struct CombinedLoop<'a> {
    frame: &'a ArmLane,
    launch: GemvLaunch,
    activation: Local,
    /// `partials[sibling][row]`
    partials: Vec<Vec<Local>>,
    k0: Local,
}

impl<'a> CombinedLoop<'a> {
    fn new(
        al: &mut Alloc,
        frame: &'a ArmLane,
        launch: GemvLaunch,
        siblings: usize,
        activation: Local,
        init_stmts: &mut Vec<Statement>,
    ) -> Self {
        let partials: Vec<Vec<Local>> = (0..siblings)
            .map(|_| (0..launch.rows).map(|_| al.add(Ty::F32, true)).collect())
            .collect();
        let k0 = al.add(Ty::Usize, true);
        for sib in &partials {
            for &partial in sib {
                init_stmts.push(Statement::Assign(
                    Place::local(partial),
                    Rvalue::Use(Operand::Const(Constant::F32(0.0))),
                ));
            }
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

    fn trip_stride(&self) -> usize {
        self.launch.lanes_per_col() * self.launch.unroll
    }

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

    fn load_all(
        &self,
        e: &mut Emit,
        readers: &mut [SiblingReader<'_>],
        k0: Local,
        count: usize,
    ) -> Vec<Vec<Vec<Local>>> {
        readers
            .iter_mut()
            .map(|reader| {
                self.frame
                    .weight_rows
                    .iter()
                    .enumerate()
                    .map(|(row_index, &row)| reader.load(e, self.at(row_index, row, k0, count)))
                    .collect()
            })
            .collect()
    }

    /// Load `activation[m, k0 .. k0 + count]` ONCE, then sequentially decode and FMA each sibling `s` into
    /// `partials[s][0..rows]` so decoded weight temporaries of sibling `s` die before sibling `s + 1`.
    fn accumulate_all(
        &self,
        e: &mut Emit,
        readers: &mut [SiblingReader<'_>],
        count: usize,
        loaded: &[Vec<Vec<Local>>],
    ) {
        let act_base = match self.frame.act_row_base {
            Some(row_base) => bin(e, Ty::Usize, BinOp::Add, copy(row_base), copy(self.k0)),
            None => self.k0,
        };
        let acts: Vec<Local> =
            if self.launch.activation == GemvActivation::Vec4 && count == self.launch.unroll {
                emit_activation_groups(e, self.activation, act_base, count)
            } else {
                (0..count)
                    .map(|j| {
                        let act_idx = if j == 0 {
                            act_base
                        } else {
                            bin(e, Ty::Usize, BinOp::Add, copy(act_base), cu(j))
                        };
                        e.let_(
                            Ty::F32,
                            Rvalue::Use(Operand::Copy(elem(self.activation, act_idx))),
                        )
                    })
                    .collect()
            };

        for ((reader, sib_loaded), sib_partials) in
            readers.iter_mut().zip(loaded).zip(&self.partials)
        {
            let values: Vec<Vec<Local>> = self
                .frame
                .weight_rows
                .iter()
                .enumerate()
                .zip(sib_loaded)
                .map(|((row_index, &row), state)| {
                    reader.decode(e, self.at(row_index, row, self.k0, count), state)
                })
                .collect();
            let mut sums = sib_partials.clone();
            for (j, &act) in acts.iter().enumerate() {
                for (sum, row_values) in sums.iter_mut().zip(&values) {
                    let product = bin(e, Ty::F32, BinOp::Mul, copy(act), copy(row_values[j]));
                    *sum = bin(e, Ty::F32, BinOp::Add, copy(*sum), copy(product));
                }
            }
            for (&partial, &sum) in sib_partials.iter().zip(&sums) {
                e.assign(Place::local(partial), Rvalue::Use(copy(sum)));
            }
        }
    }

    fn advance(&self, e: &mut Emit, by: usize) {
        let next_k0 = bin(e, Ty::Usize, BinOp::Add, copy(self.k0), cu(by));
        e.assign(Place::local(self.k0), Rvalue::Use(copy(next_k0)));
    }
}

fn emit_combined_body(
    name: &str,
    weight_plan: &WeightPlan,
    launch: GemvLaunch,
    siblings: usize,
    indexed_slab_strides: Option<&[u32]>,
    epilogue: &Epilogue,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let sources_per_sibling = weight_plan.sources_per_sibling();
    let leaf_lanes = epilogue.lanes(GENERATOR)?;
    let leaf_count = epilogue.leaf_count();

    // Params: [Unit, activation, W_0.., ..., W_{S-1}.., (ids if indexed), extras.., metadata, out]
    let mut params = vec![ld(Ty::Unit, false), ld(slice_f32(false), false)];
    for _ in 0..siblings {
        weight_plan.push_sibling_params(&mut params);
    }
    let ids_param = indexed_slab_strides.map(|slab_strides| {
        let id_local = local(params.len() as u32);
        params.push(ld(slice_dtype(Ty::I32, false), false));
        (id_local, slab_strides)
    });
    let leaves_start = params.len() as u32;
    params.extend(leaf_lanes.iter().map(|&lane| epilogue.leaf_param(lane)));
    let metadata = local(params.len() as u32);
    params.push(ld(slice_dtype(Ty::U32, false), false));
    let out = local(params.len() as u32);
    params.push(ld(slice_f32(true), true));
    let param_count = (params.len() - 1) as u32;

    let leaves: Vec<Local> = (0..leaf_count as u32)
        .map(|j| local(leaves_start + j))
        .collect();

    let mut al = Alloc::new(params);
    let activation = local(1);
    let group = al.add(Ty::Usize, false);
    let lane = al.add(Ty::Usize, false);

    let bb0 = BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(group),
            dim: IndexAxis::GroupX,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(lane),
            dim: IndexAxis::LocalX,
            target: BlockId { index: 2 },
        },
    };

    let ahead = launch.depth - 1;
    let layout = ArmBlocks::at(3, ahead, launch.partial_tail);
    let (mut frame, mut init_stmts) =
        emit_arm_lane_setup(&mut al, group, 0, lane, launch, metadata, out);
    let mut readers: Vec<SiblingReader<'_>> = match ids_param {
        Some((ids, slab_strides)) => {
            let WeightPlan::Packed(plan) = weight_plan else {
                unreachable!("indexed sibling Gemv uses a packed weight plan");
            };
            let mut idx_setup = Emit::new(&mut al);
            let (m_row, id_poison, indexed_readers) = plan.indexed_readers(
                &mut idx_setup,
                crate::packed::ExpertRows {
                    ids,
                    metadata,
                    slab_strides,
                },
                &frame.weight_rows,
                siblings,
                2,
            );
            frame.act_row_base = Some(bin(
                &mut idx_setup,
                Ty::Usize,
                BinOp::Mul,
                copy(m_row),
                copy(frame.k),
            ));
            let block_poison = (launch.rows > 1).then(|| {
                let n_meta = emit_read_meta(&mut idx_setup, metadata, super::META_N);
                let rem = bin(
                    &mut idx_setup,
                    Ty::Usize,
                    BinOp::Rem,
                    copy(n_meta),
                    cu(launch.rows),
                );
                let straddles = bin(&mut idx_setup, Ty::Bool, BinOp::Ne, copy(rem), cu(0));
                let flag = idx_setup.let_(
                    Ty::U32,
                    Rvalue::Cast {
                        to: Ty::U32,
                        operand: copy(straddles),
                    },
                );
                let mask = bin(&mut idx_setup, Ty::U32, BinOp::Sub, c32(0), copy(flag));
                let bits = bin(
                    &mut idx_setup,
                    Ty::U32,
                    BinOp::BitAnd,
                    copy(mask),
                    c32(0x7fc0_0000),
                );
                idx_setup.let_(
                    Ty::F32,
                    Rvalue::Bitcast {
                        to: Ty::F32,
                        operand: copy(bits),
                    },
                )
            });
            frame.poison = Some(match block_poison {
                Some(bp) => bin(
                    &mut idx_setup,
                    Ty::F32,
                    BinOp::Add,
                    copy(bp),
                    copy(id_poison),
                ),
                None => id_poison,
            });
            init_stmts.extend(idx_setup.take());
            indexed_readers
                .into_iter()
                .map(SiblingReader::Packed)
                .collect()
        }
        None => (0..siblings)
            .map(|s| weight_plan.reader(2 + (s * sources_per_sibling) as u32))
            .collect(),
    };
    let run = CombinedLoop::new(
        &mut al,
        &frame,
        launch,
        siblings,
        activation,
        &mut init_stmts,
    );
    let mut carried = CarriedCombinedRuns::default();

    let (k0, unroll, trip_stride) = (run.k0, run.launch.unroll, run.trip_stride());
    let mut prologue_blocks = Vec::with_capacity(2 * ahead);
    for step in 0..ahead {
        let guard_idx = layout.prologue_start + 2 * step as u32;
        let next = if step + 1 < ahead {
            guard_idx + 2
        } else {
            layout.head
        };
        let mut check = Emit::new(&mut al);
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
        let mut issue = Emit::new(&mut al);
        let loaded = run.load_all(&mut issue, &mut readers, run_k0, unroll);
        carried.declare(issue.parts().0, run.launch.depth, &loaded);
        store_combined_slot(&mut issue, &carried.slots[step], &loaded);
        prologue_blocks.push(BasicBlock {
            statements: issue.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: next },
            },
        });
    }
    init_stmts.extend(carried.zeroes(&al));

    let bb2 = BasicBlock {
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
    };

    let mut blocks = vec![bb0, bb1, bb2];
    blocks.extend(prologue_blocks);

    // Full runs: head, optional prefetch, body.
    let mut guard_e = Emit::new(&mut al);
    let run_fits = run.fits(&mut guard_e, k0);
    blocks.push(BasicBlock {
        statements: guard_e.take(),
        terminator: guard(
            run_fits,
            layout.tail_guard,
            layout.prefetch.map_or(layout.body, |(g_idx, _)| g_idx),
        ),
    });
    if let Some((guard_idx, load_idx)) = layout.prefetch {
        let mut check = Emit::new(&mut al);
        let far_k0 = bin(
            &mut check,
            Ty::Usize,
            BinOp::Add,
            copy(k0),
            cu(ahead * trip_stride),
        );
        let far_fits = run.fits(&mut check, far_k0);
        blocks.push(BasicBlock {
            statements: check.take(),
            terminator: guard(far_fits, layout.body, load_idx),
        });
        let mut issue = Emit::new(&mut al);
        let loaded = run.load_all(&mut issue, &mut readers, far_k0, unroll);
        store_combined_slot(&mut issue, &carried.slots[ahead], &loaded);
        debug_assert_eq!(guard_idx + 1, load_idx);
        blocks.push(BasicBlock {
            statements: issue.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: layout.body },
            },
        });
    }
    let mut body_e = Emit::new(&mut al);
    if ahead == 0 {
        let loaded = run.load_all(&mut body_e, &mut readers, k0, unroll);
        run.accumulate_all(&mut body_e, &mut readers, unroll, &loaded);
    } else {
        run.accumulate_all(&mut body_e, &mut readers, unroll, &carried.slots[0]);
        for slot in 0..ahead {
            store_combined_slot(&mut body_e, &carried.slots[slot], &carried.slots[slot + 1]);
        }
    }
    run.advance(&mut body_e, trip_stride);
    blocks.push(BasicBlock {
        statements: body_e.take(),
        terminator: Terminator::Goto {
            target: BlockId { index: layout.head },
        },
    });

    // Partial tail run (count = 1).
    if launch.partial_tail {
        let mut tail_check = Emit::new(&mut al);
        let in_k = bin(
            &mut tail_check,
            Ty::Bool,
            BinOp::Lt,
            copy(k0),
            copy(frame.k),
        );
        blocks.push(BasicBlock {
            statements: tail_check.take(),
            terminator: guard(in_k, layout.lds_write, layout.tail_block),
        });
        let mut tail = Emit::new(&mut al);
        let loaded = run.load_all(&mut tail, &mut readers, k0, 1);
        run.accumulate_all(&mut tail, &mut readers, 1, &loaded);
        run.advance(&mut tail, 1);
        blocks.push(BasicBlock {
            statements: tail.take(),
            terminator: Terminator::Goto {
                target: BlockId {
                    index: layout.tail_guard,
                },
            },
        });
    }

    // Publish all `siblings * rows` partials into their LDS arrays before one barrier.
    let rows = launch.rows;
    let mut publish = Emit::new(&mut al);
    for (s, sib_partials) in run.partials.iter().enumerate() {
        for (r, &partial) in sib_partials.iter().enumerate() {
            let value = match frame.poison {
                Some(poison) => bin(
                    &mut publish,
                    Ty::F32,
                    BinOp::Add,
                    copy(partial),
                    copy(poison),
                ),
                None => partial,
            };
            publish.write_lds((s * rows + r) as u8, copy(frame.lds_slot), copy(value));
        }
    }
    blocks.push(BasicBlock {
        statements: publish.take(),
        terminator: Terminator::Barrier {
            target: BlockId {
                index: layout.round_start,
            },
        },
    });

    let round_start = layout.round_start;
    debug_assert_eq!(blocks.len() as u32, round_start);
    let rounds = column_tree_rounds(launch.lanes_per_col());
    let final_branch = round_start + 3 * rounds.len() as u32;
    let total_arrays = (siblings * rows) as u8;
    emit_shared_column_tree(
        &mut al,
        &mut blocks,
        ColumnTree {
            lane: frame.lane,
            cols: launch.cols,
            array_count: total_arrays,
            rounds: &rounds,
            round_start,
            final_branch,
        },
    );

    // Combined column stores: read `[sum_0, .., sum_{S-1}]` for each row `r`, evaluate combined epilogue, store one F32.
    let cols = launch.cols;
    let returns = final_branch + 2 * rows as u32;
    for r in 0..rows {
        let guard_idx = final_branch + 2 * r as u32;
        let mut store_guard = Emit::new(&mut al);
        let column = bin(
            &mut store_guard,
            Ty::Usize,
            BinOp::Add,
            copy(frame.group_base),
            copy(frame.lane),
        );
        let store_col = row_of(&mut store_guard, column, rows, r);
        let is_column_lane = bin(
            &mut store_guard,
            Ty::Bool,
            BinOp::Lt,
            copy(frame.lane),
            cu(cols),
        );
        let in_out = bin(
            &mut store_guard,
            Ty::Bool,
            BinOp::Lt,
            copy(store_col),
            copy(frame.out_total),
        );
        let stores = bin(
            &mut store_guard,
            Ty::Bool,
            BinOp::BitAnd,
            copy(is_column_lane),
            copy(in_out),
        );
        let after = if r + 1 < rows { guard_idx + 2 } else { returns };
        blocks.push(BasicBlock {
            statements: store_guard.take(),
            terminator: guard(stores, after, guard_idx + 1),
        });
        let mut store = Emit::new(&mut al);
        let sums: Vec<Local> = (0..siblings)
            .map(|s| store.read_lds(Ty::F32, (s * rows + r) as u8, copy(frame.lane)))
            .collect();
        let value = emit_combined_epilogue(
            &mut store,
            epilogue,
            conversions,
            store_col,
            &leaves,
            &leaf_lanes,
            &sums,
        );
        store.assign(elem(out, store_col), Rvalue::Use(copy(value)));
        blocks.push(BasicBlock {
            statements: store.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: after },
            },
        });
    }
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return,
    });

    let mut body = Body::new(name, param_count, al.locals, blocks);
    body.workgroup_size = [launch.width as u32, 1, 1];
    body.workgroup_locals = (0..total_arrays)
        .map(|_| WorkgroupLocalDecl {
            elem_ty: Ty::F32,
            len: launch.width as u32,
        })
        .collect();
    body.constant_tables = weight_plan.constant_tables();
    Ok(body)
}

struct ColumnTree<'a> {
    lane: Local,
    cols: usize,
    array_count: u8,
    rounds: &'a [(usize, usize)],
    round_start: u32,
    final_branch: u32,
}

/// Tree reduction folding `tree.array_count` LDS arrays in parallel across the same `tree.rounds.len()` barriers.
fn emit_shared_column_tree(al: &mut Alloc, blocks: &mut Vec<BasicBlock>, tree: ColumnTree<'_>) {
    let ColumnTree {
        lane,
        cols,
        array_count,
        rounds,
        round_start,
        final_branch,
    } = tree;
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
            cu(thresh * cols),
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
            cu(half * cols),
        );
        for array in 0..array_count {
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
            statements: Vec::new(),
            terminator: Terminator::Barrier {
                target: BlockId { index: next },
            },
        });
    }
}

#[cfg(test)]
#[path = "sibling_tests.rs"]
mod tests;
